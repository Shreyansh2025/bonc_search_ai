# BONC Search AI

Standalone FastAPI microservice powering hybrid B2B company, B2B catalog product, and optional local brochure-product search for **BONC Network**.

Built for low-latency, in-memory hybrid retrieval combining **exact phrase matching**, **weighted partial-word matching**, **vocabulary-aware spelling correction**, and **FAISS semantic vector search** (`all-MiniLM-L6-v2`) directly over BONC's live SQL Server database in **read-only mode**.

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Project Structure](#2-project-structure)
3. [Prerequisites & Environment Variables](#3-prerequisites--environment-variables)
4. [Local Development Setup](#4-local-development-setup)
5. [API Reference](#5-api-reference)
6. [Running Tests](#6-running-tests)
7. [Production / VPS Deployment Notes](#7-production--vps-deployment-notes)

---

## 1. Overview & Architecture

### What BONC Search AI Does

`bonc-search-ai` exposes a unified search API (`POST /api/search`) that searches up to three in-memory indexes concurrently and merges results by `matchPercentage`:

- **`b2bCompanies`** — Verified B2B businesses from BONC's live `Company` catalog.
- **`b2bProducts`** — Published B2B products/services from verified businesses in `ProductsAndServices`.
- **`localProducts`** — Optional brochure-extracted products from a `Products` table (gracefully runs in `ready_empty` if the table is absent or empty).

### Service Boundary & Fit in the BONC Ecosystem

- **Search AI only:** Completely decoupled from BrochureIQ. Contains no PDF/OCR/image/background-removal dependencies (`PyMuPDF`, `pytesseract`, `Pillow`, `rembg`, `onnxruntime`, `openpyxl`), no file upload routes, and no frontend/admin UI.
- **Read-only database access, zero migrations:** Connects directly to BONC's SQL Server database (`RN_BoncNetwork_Prod`, staging, or local) using read-only `SELECT` queries. Does **not** require `[searchai].[SearchAISettings]`, `Brochures`, `B2BCompanies`, or `B2BProducts`.
- **Network placement:** Binds to loopback (`127.0.0.1:8002`) behind Nginx or the main BONC backend. If BrochureIQ runs on the same host and writes to the optional `Products` table, it can trigger an immediate local-product index rebuild via the loopback-only, bearer-token-protected `POST /internal/v1/indexes/local-products/refresh` endpoint.

### High-Level Architecture & Lifecycle

```text
                       +-------------------------------------------+
                       |           Nginx / BONC Backend            |
                       +---------------------+---------------------+
                                             | POST /api/search
                                             v
+-------------------+  loopback + Bearer  +--------------------------------------------------+
|    BrochureIQ     | ------------------> |          bonc-search-ai (FastAPI :8002)          |
| (optional caller) |  /internal/v1/...   |                                                  |
+-------------------+                     |  Startup Lifespan (background):                  |
                                          |    1. Connect SQL Server (SELECT 1)              |
                                          |    2. Warm up SentenceTransformer singleton      |
                                          |       (all-MiniLM-L6-v2, 384-dim)                |
                                          |    3. Build 3 in-memory snapshots concurrently:  |
                                          |       - docs list + inverted index + vocabulary  |
                                          |       - L2-normalized FAISS IndexFlatL2(384)     |
                                          |    4. Hourly background refresh (3600s,          |
                                          |       1 automatic retry after 60s on failure)    |
                                          |                                                  |
                                          |  Per Request (POST /api/search — ZERO SQL):      |
                                          |    Query -> clean -> spell-correct ->            |
                                          |    [Exact (100%) -> Partial -> FAISS Semantic]   |
                                          |    -> merge, sort by matchPercentage, paginate   |
                                          +------------------------+-------------------------+
                                                                   | Read-only SELECT
                                                                   | (startup + hourly + refresh)
                                                                   v
                                          +--------------------------------------------------+
                                          |            SQL Server (BONC Network)             |
                                          |  Company, ProductsAndServices, Industry,         |
                                          |  Category, SubCategory, BusinessType,            |
                                          |  AddressDetails, BoncUser, Media, [Products*]    |
                                          +--------------------------------------------------+
                                                                      * optional table
```

### How Indexing Works

1. **Non-blocking startup (`app/search_main.py`):** The FastAPI `lifespan` spawns `_initialize_search()` in the background so `/health/live` answers immediately (`200`) while `/health/ready` reports `503` until the database, embedding model, and all three indexes finish initializing.
2. **Shared embedding model (`app/search_ai/services/embedding_model.py`):** Loads `SentenceTransformer("all-MiniLM-L6-v2")` (384-dimensional embeddings) once per process behind `@lru_cache(maxsize=1)` so all three indexes share one model instance in RAM.
3. **Atomic snapshot builds:** Each search service (`b2b_search.py`, `b2b_product_search.py`, `product_search.py`) loads rows on a worker thread (`asyncio.to_thread`), encodes each document's combined searchable text, L2-normalizes the vectors (`faiss.normalize_L2`), populates a `faiss.IndexFlatL2(384)` index, and builds:
   - A catalog word-frequency `Counter` (`vocabulary`) for spell correction.
   - An inverted index (`word -> set[doc_position]`) to narrow lexical candidate scanning from `O(catalog)` to `O(matches)`.
   - All four structures are bundled into a frozen dataclass (`_CompanyState` or `_ProductState`) and swapped via a single atomic pointer assignment (`_state = ...`), ensuring in-flight search threads always read one internally consistent snapshot.
4. **Serialized refresh & failure resilience:** Startup builds, hourly rebuilds (`3600s`), and internal local-product refreshes all share `app.state.index_refresh_lock` so snapshots never activate out of order. If an hourly refresh fails, already-ready indexes continue serving their previous consistent snapshot and a single automatic retry runs after `60` seconds.

### How Search, Spell Correction & Ranking Work

Every `POST /api/search` request runs **entirely in memory with zero SQL queries**, executing requested sources concurrently on worker threads via `asyncio.to_thread` (`return_exceptions=True` isolates single-source failures):

1. **Cleaning & Catalog-Vocabulary Spell Correction (`app/search_ai/services/search_common.py`):**
   - `clean_term()` lowercases and strips non-alphanumeric/non-space characters.
   - `correct_query()` checks each word against the source index's vocabulary:
     - Leaves words untouched if `< 4` characters (`MIN_CORRECTABLE_LEN`), numeric, or already in the catalog vocabulary.
     - Preserves valid space-collapsed compounds of catalog words (`_is_compound_of_vocab`, minimum part length `3`, e.g., `"airconditioner"` -> `"air"` + `"conditioner"`).
     - Preserves valid English dictionary words using `pyspellchecker` (`SpellChecker(language="en")`) even when absent from the catalog (e.g., `"monitor"`, `"measure"`, `"making"`).
     - Corrects genuine typos toward catalog words via `difflib.get_close_matches(..., cutoff=0.75)` with a length-difference guard (`<= 1` char for words of length `<= 6`, `<= 2` otherwise), preferring highest spelling similarity first and catalog frequency second.
     - Uses a per-vocabulary bounded cache (`MAX_CORRECTION_CACHE = 5000`) scoped automatically to each index rebuild.
2. **Layer 1 — Exact Match (`100.0%`):**
   - Uses `candidate_indices()` from the inverted index and boundary-safe `contains_loose()` matching (supports singular/plural `s`/`es`/`ies` and compound spacing like `"air conditioner"` <-> `"airconditioner"` without false substring hits such as `"pan"` matching `"panel"`).
   - Exact fields checked:
     - **B2B Companies:** `businessName`, `businessSlug`, `industryName`, `categoryName`, `city`.
     - **B2B Products:** `productName`, `brandName`, `categoryName`, `industryName`, `city`.
     - **Local Products:** `productName`, `category`, `model`, `sourceFileName`.
3. **Layer 1.5 — Priority Partial-Word Match:**
   - Splits words of length `>= 2`, filtering out `STOP_WORDS` (`in`, `at`, `near`, `and`, `for`, `the`, `of`, `to`; plus company suffixes for local products) and `FILLER_WORDS` (`private`, `limited`, `ltd`, `pvt`, `llp`, `inc`, `incorporated`, `corp`, `corporation`, `enterprises`, `industries`, `group`, `co`, `company`, `companies`, `firm`, `concern`).
   - **B2B Companies & Products:** Evaluates each candidate across all query words using tiered field weights (e.g., name `90`, brand `87` [products], category/industry `85`, city `82`, state `80` [companies], business-type synonym `80`/`78`, country `75`/`74`, description `70` [companies]). Supports `BUSINESS_TYPE_SYNONYMS` (e.g., `supplier`, `dealer`, `trader`, `manufacturer`, `distributor`, `wholesaler`, `importer`, `exporter`, `reseller`). Requires at least one core non-location/non-role word match, a majority of query words matched (`len(matched) >= len(words) // 2 + 1`), and an average score `>= 10.0`.
   - **Local Products:** Scores hits across `productName` (`90`), `model` (`85`), `category` (`80`), `description` (`75`), and `specifications` (`70`) with `-2.0` per word position and a `+10.0` boost (capped at `99.0`) on the first word.
4. **Layer 2 — FAISS Semantic Fallback (`AI Similarity Match`):**
   - Runs whenever `len(exact + partial) < settings.lexical_result_threshold` (`20`) and a FAISS index is present.
   - Encodes the corrected query, L2-normalizes it, queries top `k = settings.semantic_candidate_limit` (`50`) neighbors from `IndexFlatL2`, and converts squared L2 distance on unit vectors to cosine similarity percentage: `max(0.0, round((1 - distance / 2) * 100, 2))`.
   - Enforces per-source minimum scores and middle-confidence shared-word safety nets (non-geographic core word check for companies; `shares_any_word` for B2B products) so loosely related same-domain records are filtered out unless similarity reaches the high-confidence threshold.
5. **Merge, Shape & Paginate (`app/search_ai/routes/search.py`):**
   - Shapes each item (`type` set to `"business"` or `"product"`, `imagePath` renamed to `image`, `slug` trimmed on products without regenerating it), sorts combined results descending by `matchPercentage`, clamps `PageNo` to `[1, total_pages]`, and returns the strict 5-field response envelope (`Success`, `Message`, `Type`, `Data`, `TotalCount`).

### Runtime Search Settings (`app/search_ai/settings.py`)

Search thresholds are defined as an immutable, strict (`extra="forbid"`, `frozen=True`) Pydantic v2 schema (`SearchRulesSettings`) instantiated as `DEFAULT_SEARCH_SETTINGS` in `app/search_ai/routes/search.py`:

| Setting | Default | Valid Bounds | Behavior |
|---|---:|---|---|
| `semantic_candidate_limit` | `50` | `10..100` | Top-`k` candidates requested from FAISS per semantic search. |
| `lexical_result_threshold` | `20` | `1..100` | Trigger FAISS semantic fallback when lexical results are below this count. |
| `company.semantic_min_score` | `35.0` | `0.0..100.0` | Minimum semantic score (%) to keep a B2B company match. |
| `company.semantic_high_confidence_score` | `60.0` | `0.0..100.0` (`> min`) | Score at/above which B2B company semantic matches no longer require a shared non-geo core word. |
| `b2b_product.semantic_min_score` | `40.0` | `0.0..100.0` | Minimum semantic score (%) to keep a B2B product match. |
| `b2b_product.semantic_high_confidence_score` | `65.0` | `0.0..100.0` (`> min`) | Score at/above which B2B product semantic matches no longer require a shared word. |
| `local_product.semantic_min_score` | `10.0` | `0.0..100.0` | Minimum semantic score (%) to keep a local brochure-product match. |

> **Note:** No database settings table and no HTTP settings endpoints (such as `/api/admin/search-settings`) are mounted in this standalone service. `SearchRulesSettings` provides validated immutable defaults out of the box and defines the schema for any future admin integration.

### Database Tables Used (Read-Only `SELECT`)

| Index | Primary Table & Filter | Joined Tables |
|---|---|---|
| `b2bCompanies` | `Company c` (`ISNULL(c.IsDeleted, 0) = 0 AND c.Status = 'Verified'`) | `LEFT JOIN Industry`, `Category`, `SubCategory` (`IsActive = 1`, not deleted), `BusinessType`, `AddressDetails` (`EntityType = 'Company'`), `BoncUser` (not deleted) |
| `b2bProducts` | `ProductsAndServices p` (`ISNULL(p.IsDeleted, 0) = 0 AND p.Status = 'Publish'`) | `Company c` (`c.Status = 'Verified'`, not deleted), `Industry`, `Category`, `SubCategory`, `BusinessType`, `AddressDetails` (`EntityType = 'Company'`), `BoncUser`, `Media` (`MediaType = 'image'`, earliest `CreatedOn` per product via `ROW_NUMBER()`) |
| `localProducts` | `Products` *(optional)* | None — reflected via SQLAlchemy only if `Products` exists in the database; omitted cleanly (`ready_empty`) otherwise |

---

## 2. Project Structure

```text
bonc-search-ai/
├── .env.example                           # Environment variable template (DB strings, server bind, CORS, internal token)
├── .gitignore                             # Ignores .env secrets, virtualenvs, Python caches, logs, and IDE files
├── CONTEXT.md                             # Concise technical context & operational quick reference
├── README.md                              # Developer setup, architecture, API reference, testing, and deployment guide
├── gunicorn.conf.py                       # Production Gunicorn config (UvicornWorker, 127.0.0.1:8002, 1 worker default)
├── requirements.txt                       # Pinned runtime Python dependencies
├── requirements-dev.txt                   # Development & test dependencies (-r requirements.txt + httpx)
├── start.sh                               # Production bash launcher: loads .env and execs Gunicorn from venv/.venv/PATH
├── app/
│   ├── __init__.py                        # Root application package marker
│   ├── search_main.py                     # FastAPI ASGI entrypoint (app.search_main:app), lifespan, hourly refresh, /health/*
│   ├── search_ai/
│   │   ├── __init__.py                    # Search AI package marker
│   │   ├── settings.py                    # Immutable Pydantic v2 SearchRulesSettings schema & validated defaults
│   │   ├── routes/
│   │   │   ├── __init__.py                # Routes package marker
│   │   │   ├── health.py                  # GET /api/debug/index-status route (counts & index_built per index)
│   │   │   ├── internal.py                # Loopback + Bearer POST /internal/v1/indexes/local-products/refresh route
│   │   │   └── search.py                  # POST /api/search unified route, shaping, sorting, and 5-field pagination
│   │   └── services/
│   │       ├── __init__.py                # Services package marker
│   │       ├── b2b_product_search.py      # B2B ProductsAndServices SQL loader, FAISS/lexical index builder, hybrid search
│   │       ├── b2b_search.py              # B2B Company SQL loader, FAISS/lexical index builder, hybrid search
│   │       ├── embedding_model.py         # Shared SentenceTransformer("all-MiniLM-L6-v2") singleton (384-dim)
│   │       ├── product_search.py          # Optional local Products table loader, FAISS/lexical index builder, hybrid search
│   │       └── search_common.py           # Text cleaning, boundary-safe contains_loose, inverted index, spell checker, synonyms
│   └── shared/
│       ├── __init__.py                    # Shared infrastructure package marker
│       ├── db.py                          # APP_ENV connection resolver, pooled SQLAlchemy engine, optional Products reflection
│       ├── logger.py                      # Stdout logger ("api-server") configured via LOG_LEVEL
│       └── serialize.py                   # PascalCase SQL row -> camelCase JSON serializer for optional Products rows
└── tests/
    ├── test_db_optional_products.py       # Optional Products table absence/presence/empty startup & indexing tests
    ├── test_internal_refresh.py           # Internal refresh auth, loopback IP, idempotency, and sanitized error tests
    ├── test_search_app.py                 # Lifespan readiness, health probes, /api/search contract, route allowlist, retry tests
    ├── test_search_common_spelling.py     # English preservation, catalog typo correction, compound & unknown word tests
    ├── test_search_runtime_settings.py    # Verifies SearchRulesSettings thresholds across all 3 indexes & zero-DB search
    └── test_search_settings_model.py      # Pydantic validation, bounds, cross-field ordering, and immutability tests
```

---

## 3. Prerequisites & Environment Variables

### Prerequisites

- **Python:** `3.11+` (uses PEP 604 `X | Y` type annotations and tested on Python `3.11.9`).
- **SQL Server ODBC Driver:** Microsoft **ODBC Driver 17** or **18 for SQL Server** installed on the host.
  - **Windows:** Install [Microsoft ODBC Driver 17/18 for SQL Server](https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server).
  - **Ubuntu / Debian:** Install `unixodbc`, `unixodbc-dev`, and Microsoft's `msodbcsql17` (or `msodbcsql18`) package.
- **Embedding Model Access (First Boot):** Outbound HTTPS access to Hugging Face on first startup to download `sentence-transformers/all-MiniLM-L6-v2` (~90 MB), or a pre-populated Hugging Face cache. No GPU is required (`faiss-cpu`).
- **OS Note for Gunicorn:** `gunicorn` is POSIX-only (Linux/macOS). For local development on Windows, run with `uvicorn` or `python -m app.search_main`.

### Environment Variables

All environment variables in `.env.example` and referenced anywhere in `app/`, `gunicorn.conf.py`, or `start.sh`:

| Variable | Required | Default | Description |
|---|---|---|---|
| `APP_ENV` | Recommended | `local` | Active environment (`local`, `staging`, or `production`). Uppercased to select the matching `SQL_SERVER_*_<ENV>` variable in `app/shared/db.py`. |
| `SQL_SERVER_ODBC_CONNECT_LOCAL` | Conditional* | — | Raw ODBC connection string used when `APP_ENV=local` (recommended when server names contain backslashes like `localhost\SQLEXPRESS`). |
| `SQL_SERVER_ODBC_CONNECT_STAGING` | Conditional* | — | Raw ODBC connection string used when `APP_ENV=staging`. |
| `SQL_SERVER_ODBC_CONNECT_PRODUCTION` | Conditional* | — | Raw ODBC connection string used when `APP_ENV=production`. |
| `SQL_SERVER_ODBC_CONNECT` | Optional fallback* | — | Unsuffixed raw ODBC connection string fallback checked if `SQL_SERVER_ODBC_CONNECT_<ENV>` is not set. |
| `SQL_SERVER_CONNECTION_STRING_<ENV>` | Optional alternative* | — | Full SQLAlchemy URL (`mssql+pyodbc://...`) for the active `APP_ENV` (e.g., `SQL_SERVER_CONNECTION_STRING_PRODUCTION`), checked if no ODBC string is set. |
| `SQL_SERVER_CONNECTION_STRING` | Optional fallback* | — | Unsuffixed SQLAlchemy URL fallback checked last if no other DB variable is set. |
| `HOST` | Optional | `127.0.0.1` | Bind interface used by `gunicorn.conf.py` and `start.sh`. *(Note: `python -m app.search_main` always binds `127.0.0.1`.)* |
| `PORT` | Optional | `8002` | TCP listen port used by `app/search_main.py` (`> 0`), `gunicorn.conf.py` (`1..65535`), and `start.sh`. |
| `WEB_CONCURRENCY` | Optional | `1` | Number of Gunicorn `UvicornWorker` processes (`gunicorn.conf.py`). Keep at `1` unless RAM and refresh semantics are accounted for (see [Section 7](#7-production--vps-deployment-notes)). |
| `GUNICORN_TIMEOUT` | Optional | `120` | Gunicorn worker timeout in seconds (`gunicorn.conf.py`). |
| `LOG_LEVEL` | Optional | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) for both `app/shared/logger.py` and `gunicorn.conf.py`. |
| `ALLOWED_ORIGINS` | Optional | `*` | Comma-separated CORS allowed origins passed to `CORSMiddleware` (`allow_credentials=False`, `allow_methods=["*"]`, `allow_headers=["*"]`). |
| `SEARCH_INTERNAL_API_TOKEN` | Conditional | `""` | Shared Bearer secret for `POST /internal/v1/indexes/local-products/refresh`. Leave blank to disable that endpoint (it will return `503`). |

**\*Database connection resolution order (`app/shared/db.py:build_engine_url`):**
1. `SQL_SERVER_ODBC_CONNECT_<APP_ENV>`
2. `SQL_SERVER_ODBC_CONNECT`
3. `SQL_SERVER_CONNECTION_STRING_<APP_ENV>`
4. `SQL_SERVER_CONNECTION_STRING`

At least one of these must be set for the active `APP_ENV`, or database initialization fails with `RuntimeError`.

---

## 4. Local Development Setup

### Windows (PowerShell)

```powershell
# 1. Navigate to the repository
cd D:\Study\Internships\Costipro\Project\bonc-search-ai

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
# Runtime only:
pip install -r requirements.txt
# Or runtime + test dependencies (recommended for local development):
pip install -r requirements-dev.txt

# 4. Create your local .env file from the template (never commit .env)
Copy-Item .env.example .env
# Edit .env and set APP_ENV=local plus SQL_SERVER_ODBC_CONNECT_LOCAL
# (and optionally SEARCH_INTERNAL_API_TOKEN)

# 5. Start the FastAPI server locally (choose one):
python -m app.search_main
# OR with uvicorn directly:
uvicorn app.search_main:app --host 127.0.0.1 --port 8002
# OR with auto-reload while editing code (note: restarts re-load the model & indexes):
uvicorn app.search_main:app --host 127.0.0.1 --port 8002 --reload
```

### Linux / macOS (Bash)

```bash
# 1. Navigate to the repository
cd /path/to/bonc-search-ai

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
# Runtime only:
pip install -r requirements.txt
# Or runtime + test dependencies (recommended for local development):
pip install -r requirements-dev.txt

# 4. Create your local .env file from the template (never commit .env)
cp .env.example .env
# Edit .env and set APP_ENV + matching SQL_SERVER_ODBC_CONNECT_<ENV>
# (and optionally SEARCH_INTERNAL_API_TOKEN)

# 5a. Start locally with Uvicorn (development):
python -m app.search_main
# OR:
uvicorn app.search_main:app --host 127.0.0.1 --port 8002 --reload

# 5b. Or run with Gunicorn (production-like on Linux/macOS):
chmod +x start.sh
./start.sh
# Equivalent direct command:
gunicorn -c gunicorn.conf.py app.search_main:app
```

> `start.sh` automatically loads `.env` (if present) and prefers `venv/bin/gunicorn`, then `.venv/bin/gunicorn`, then `gunicorn` on `PATH`.

### Verify Startup

```bash
# Immediate liveness check (returns 200 right away)
curl -s http://127.0.0.1:8002/health/live

# Readiness check (returns 503 while warming model/building indexes, then 200)
curl -i http://127.0.0.1:8002/health/ready
```

---

## 5. API Reference

### Registered Routes Summary

| Method | Path | Auth / Network Boundary | Purpose |
|---|---|---|---|
| `GET` | `/health/live` | Internal / probe | Process liveness check |
| `GET` | `/health/ready` | Internal / probe | Dependency & index readiness check (`200` or `503`) |
| `POST` | `/api/search` | Public (via Nginx / backend) | Unified hybrid search across businesses, B2B products, and local products |
| `GET` | `/api/debug/index-status` | Unauthenticated *(restrict at Nginx/gateway)* | Snapshot of in-memory record counts and FAISS build flags |
| `POST` | `/internal/v1/indexes/local-products/refresh` | **Loopback IP only** + `Bearer` token | Idempotent on-demand rebuild of the local `Products` index |

FastAPI's default OpenAPI routes (`/openapi.json`, `/docs`, `/redoc`) are also served by FastAPI; block them at Nginx in production if you do not want interactive API docs exposed publicly.

> **Settings Endpoints:** None. This standalone service intentionally exposes **no** `/api/admin/search-settings` or runtime settings routes (enforced by `tests/test_search_app.py`). Search thresholds use the validated immutable defaults in [`app/search_ai/settings.py`](app/search_ai/settings.py).

---

### `GET /health/live`

Lightweight liveness probe confirming the ASGI process is responsive. Always returns `200` even while startup indexing is still in progress.

**Request**
```bash
curl -s http://127.0.0.1:8002/health/live
```

**Response (`200 OK`)**
```json
{
  "status": "ok",
  "service": "search-ai"
}
```

---

### `GET /health/ready`

Readiness probe returning `200` only when SQL Server is connected, the `all-MiniLM-L6-v2` embedding model is warmed up, and all three indexes (`b2bCompanies`, `b2bProducts`, `localProducts`) are in status `"ready"` or `"ready_empty"`. Returns `503` otherwise (during initial warmup or if initialization/index building failed).

**Request**
```bash
curl -i http://127.0.0.1:8002/health/ready
```

**Response (`200 OK` — Ready)**
```json
{
  "status": "ready",
  "service": "search-ai",
  "checks": {
    "database": "ready",
    "embeddingModel": "ready",
    "indexes": {
      "b2bCompanies": {
        "status": "ready",
        "count": 412,
        "index_built": true
      },
      "b2bProducts": {
        "status": "ready",
        "count": 1840,
        "index_built": true
      },
      "localProducts": {
        "status": "ready_empty",
        "count": 0,
        "index_built": false
      }
    }
  },
  "initializationError": null
}
```

**Response (`503 Service Unavailable` — Starting or Failed)**
```json
{
  "status": "not_ready",
  "service": "search-ai",
  "checks": {
    "database": "ready",
    "embeddingModel": "ready",
    "indexes": {
      "b2bCompanies": {
        "status": "pending",
        "count": 0,
        "index_built": false
      },
      "b2bProducts": {
        "status": "pending",
        "count": 0,
        "index_built": false
      },
      "localProducts": {
        "status": "pending",
        "count": 0,
        "index_built": false
      }
    }
  },
  "initializationError": null
}
```

> If an index fails during initial build or refresh, its entry includes `"last_error": "<ExceptionClassName>"` (sanitized — no SQL details or secrets). If a previously ready index fails during a later hourly refresh, its `status` remains `"ready"`/`"ready_empty"` so traffic continues on the previous snapshot while recording `last_error`.

---

### `POST /api/search`

Unified hybrid search endpoint. Runs purely against in-memory indexes with zero database calls per request.

**Request Body (`application/json`)**

| Field | Type | Default | Constraints | Description |
|---|---|---|---|---|
| `SearchText` | `string` | `""` | `max_length=200` | Free-text search query. Empty/whitespace returns `200` with empty `Data`. |
| `PageNo` | `integer` | `1` | `>= 1` | 1-based page number (clamped to `[1, total_pages]` if it exceeds the last page). |
| `PageSize` | `integer` | `10` | `1..100` | Maximum items per page. |
| `Type` | `string` | `"all"` | `"business" \| "product" \| "all"` | Filter sources: `"business"` queries `b2bCompanies`; `"product"` queries `b2bProducts` + `localProducts`; `"all"` queries all three. |

**Request Example**
```bash
curl -s -X POST http://127.0.0.1:8002/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "SearchText": "steel pipes in pune",
    "PageNo": 1,
    "PageSize": 10,
    "Type": "all"
  }'
```

**Response (`200 OK` — Strict 5-Field Envelope)**
```json
{
  "Success": true,
  "Message": "Search results fetched successfully",
  "Type": "success",
  "Data": [
    {
      "businessId": "3f9a1c20-0000-0000-0000-000000000001",
      "businessName": "Deccan Steel Pipes Pvt Ltd",
      "businessSlug": "deccan-steel-pipes-pvt-ltd",
      "categoryId": "11111111-1111-1111-1111-111111111111",
      "industryId": "22222222-2222-2222-2222-222222222222",
      "subCategoryId": "33333333-3333-3333-3333-333333333333",
      "categoryName": "Steel Pipes & Tubes",
      "industryName": "Metals & Alloys",
      "subCategoryName": "Seamless Pipes",
      "businessTypeName": "Manufacturer",
      "businessDescription": "Industrial carbon and stainless steel pipes.",
      "tagline": "Precision tubing since 2004",
      "aboutBrief": "ISO-certified steel pipe manufacturer in Pune.",
      "description": "Manufacturer and exporter of seamless carbon steel pipes.",
      "vision": null,
      "whyChooseUs": null,
      "websiteUrl": "https://example.com",
      "companyUniqueId": "BONC-CMP-001",
      "isAllowRfqRfiFromBusiness": true,
      "userSlug": "deccan-steel",
      "city": "Pune",
      "state": "Maharashtra",
      "country": "India",
      "pincode": "411001",
      "latitude": "18.5204",
      "longitude": "73.8567",
      "matchType": "Partial Word Match",
      "matchPercentage": 87.33,
      "matchedKeyword": "Steel, Pipes, Pune",
      "type": "business",
      "image": "https://cdn.example.com/logos/deccan.png"
    },
    {
      "productsAndServicesId": "9a1b2c30-0000-0000-0000-000000000042",
      "productUniqueId": "BONC-PRD-042",
      "productName": "Seamless Carbon Steel Pipe",
      "itemType": "Product",
      "productType": "Standard",
      "description": "High-pressure seamless steel pipes.",
      "keyWords": "steel pipe, seamless, industrial",
      "brandName": "DeccanSteel",
      "manufacturerName": "Deccan Steel Pipes Pvt Ltd",
      "countryOfOrigin": "India",
      "customizationAvailability": true,
      "exportCapabilities": true,
      "shipsGlobally": false,
      "hazardousGoods": false,
      "gstPercentage": 18,
      "averageDeliveryTime": "7 days",
      "processingTime": "3 days",
      "minimumOrderQuantity": "100",
      "customizedPrice": false,
      "minPrice": 1200.0,
      "maxPrice": 2400.0,
      "status": "Publish",
      "publishDate": "2026-01-15T10:30:00",
      "createdOn": "2026-01-10T08:00:00",
      "slug": "seamless-carbon-steel-pipe",
      "categoryId": "11111111-1111-1111-1111-111111111111",
      "industryId": "22222222-2222-2222-2222-222222222222",
      "subCategoryId": "33333333-3333-3333-3333-333333333333",
      "businessId": "3f9a1c20-0000-0000-0000-000000000001",
      "industryName": "Metals & Alloys",
      "categoryName": "Steel Pipes & Tubes",
      "subCategoryName": "Seamless Pipes",
      "businessName": "Deccan Steel Pipes Pvt Ltd",
      "businessSlug": "deccan-steel-pipes-pvt-ltd",
      "isAllowRfqRfiFromBusiness": true,
      "businessTypeName": "Manufacturer",
      "userSlug": "deccan-steel",
      "city": "Pune",
      "state": "Maharashtra",
      "country": "India",
      "pincode": "411001",
      "latitude": "18.5204",
      "longitude": "73.8567",
      "matchType": "Partial Word Match",
      "matchPercentage": 87.33,
      "matchedKeyword": "Steel, Pipes, Pune",
      "type": "product",
      "image": "https://cdn.example.com/media/pipe-01.jpg"
    }
  ],
  "TotalCount": 2
}
```

- **Local brochure product items** (when the optional `Products` table is populated) also appear with `"type": "product"` and carry serialized fields `_id`, `productName`, `category`, `model`, `description`, `price`, `features`, `specifications`, `images`, `slug`, `sourceFileName`, `createdDate`, `image`, `matchType`, `matchPercentage`, and `matchedKeyword`.
- **Empty / whitespace query (`200 OK`):**
  ```json
  {
    "Success": true,
    "Message": "No search query provided",
    "Type": "success",
    "Data": [],
    "TotalCount": 0
  }
  ```
- **Validation error (`422 Unprocessable Entity`):** Standard FastAPI/Pydantic validation payload (e.g., `SearchText` > 200 chars, `PageNo < 1`, `PageSize > 100`, or invalid `Type`).
- **Unexpected internal error (`500 Internal Server Error`):**
  ```json
  {
    "Success": false,
    "Message": "Search failed",
    "Type": "error",
    "Data": [],
    "TotalCount": 0
  }
  ```

---

### `GET /api/debug/index-status`

Returns the live in-memory document count and FAISS index build flag for all three indexes.

> **Security Note:** This route is unauthenticated at the application level. Keep it restricted to internal traffic or block it at Nginx in production.

**Request**
```bash
curl -s http://127.0.0.1:8002/api/debug/index-status
```

**Response (`200 OK`)**
```json
{
  "b2bCompanies": {
    "count": 412,
    "index_built": true
  },
  "b2bProducts": {
    "count": 1840,
    "index_built": true
  },
  "localProducts": {
    "count": 0,
    "index_built": false
  }
}
```

---

### `POST /internal/v1/indexes/local-products/refresh`

Protected service-to-service endpoint called by BrochureIQ after committing local product writes or deletes. Rebuilds and atomically activates the `localProducts` index while holding `app.state.index_refresh_lock` (serialized with startup and hourly full rebuilds).

**Auth & Network Requirements**
- **Client IP:** Must be a loopback address (`127.0.0.1` or `::1`), checked via `ipaddress.ip_address(request.client.host).is_loopback`.
- **Header:** `Authorization: Bearer <SEARCH_INTERNAL_API_TOKEN>` (validated with constant-time `hmac.compare_digest`).

**Request Body (`application/json`)**

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `event_id` | `string` | Yes | `1..128` chars | Idempotency key for the refresh event (last 512 completed events cached in memory). |
| `reason` | `string` | Yes | `"products_saved" \| "product_deleted"` | Reason for triggering the rebuild. |

**Request Example**
```bash
curl -s -X POST http://127.0.0.1:8002/internal/v1/indexes/local-products/refresh \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $SEARCH_INTERNAL_API_TOKEN" \
  -d '{
    "event_id": "brochure-job-2026-11-30-001",
    "reason": "products_saved"
  }'
```

**Responses**

- **`200 OK` (Fresh rebuild completed):**
  ```json
  {
    "status": "ok",
    "scope": "local_products",
    "event_id": "brochure-job-2026-11-30-001"
  }
  ```
- **`200 OK` (Idempotent replay with identical `event_id` and `reason`):**
  ```json
  {
    "status": "ok",
    "scope": "local_products",
    "event_id": "brochure-job-2026-11-30-001",
    "duplicate": true
  }
  ```
- **Error Status Codes:**
  - `401 Unauthorized` — Missing or malformed `Authorization: Bearer <token>` header.
  - `403 Forbidden` — Caller is not on a loopback IP, or the Bearer token does not match `SEARCH_INTERNAL_API_TOKEN`.
  - `409 Conflict` — `event_id` was already completed with a different `reason`.
  - `422 Unprocessable Entity` — Invalid `event_id` length or unsupported `reason`.
  - `500 Internal Server Error` — Index rebuild raised an exception (returns sanitized detail `"Local product index refresh failed"`; `event_id` is not marked completed so the caller may safely retry).
  - `503 Service Unavailable` — `SEARCH_INTERNAL_API_TOKEN` is unset/blank, SQL Server is not ready, or the embedding model is not ready.

---

## 6. Running Tests

The test suite uses Python's standard-library `unittest` framework (with FastAPI's `TestClient`, which requires `httpx` from `requirements-dev.txt`). **No live SQL Server, GPU, or outbound network access is required** — database connections, model loading, and FAISS calls are mocked or stubbed.

### Run the Full Test Suite

Make sure dev dependencies (`pip install -r requirements-dev.txt`) are installed in your active virtual environment, then run:

```bash
# Run all 30 tests across tests/ (works in both PowerShell and Bash)
python -B -m unittest discover -s tests -v
```

### Run a Single Test Module

```bash
python -B -m unittest tests.test_search_app -v
python -B -m unittest tests.test_internal_refresh -v
```

*(If you also have `pytest` installed in your environment, `pytest -v` can discover and run the `unittest` suite as well, though `pytest` is not required by `requirements-dev.txt`.)*

### What the Test Suite Covers (30 Tests across 6 Modules)

| Test File | Tests | Coverage |
|---|---:|---|
| `tests/test_search_app.py` | 6 | FastAPI lifespan readiness transition, `/health/live` & `/health/ready` (`200`/`503`), `/api/search` 5-field response envelope & empty query contract, zero DB calls during search, exact allowlist of 5 registered routes (ensuring no BrochureIQ or admin settings routes exist), and hourly auto-refresh single 60-second retry behavior. |
| `tests/test_internal_refresh.py` | 5 | Valid Bearer refresh execution, rejection of missing (`401`) and invalid (`403`) tokens, rejection of non-loopback client IPs (`403`) even with a valid token, concurrent duplicate `event_id` deduplication via `index_refresh_lock`, and sanitized `500` errors leaving failed events retryable. |
| `tests/test_db_optional_products.py` | 4 | Graceful startup (`ready_empty` & `/health/ready` `200`) when the optional `Products` table is absent or empty, and selective reflection of only `Products` when present. |
| `tests/test_search_common_spelling.py` | 4 | Preservation of valid English words absent from the catalog, correction of genuine catalog typos (`chiar` -> `chair`), preservation of space-collapsed catalog compounds (`airconditioner`), and preservation of unknown words without close candidates. |
| `tests/test_search_runtime_settings.py` | 5 | Proves `semantic_candidate_limit`, `lexical_result_threshold`, per-index `semantic_min_score`, and `semantic_high_confidence_score` control all three search services, and verifies `/api/search` passes `SearchRulesSettings()` defaults with zero DB queries. |
| `tests/test_search_settings_model.py` | 6 | Validates default threshold constants, min/max bounds, `0..100` score range, `semantic_high_confidence_score > semantic_min_score` invariant, unknown-field rejection (`extra="forbid"`), and immutability (`frozen=True`). |

---

## 7. Production / VPS Deployment Notes

### Process Architecture (Ubuntu + `systemd` + Gunicorn + Nginx)

In production, `bonc-search-ai` runs as a `systemd` service executing `./start.sh` (which runs `gunicorn -c gunicorn.conf.py app.search_main:app` using `uvicorn.workers.UvicornWorker`), listening on loopback **`127.0.0.1:8002`** behind Nginx.

### Critical Operational Considerations

1. **Keep `WEB_CONCURRENCY=1` (Default):**
   - **RAM footprint:** Each Gunicorn worker loads its own copy of `SentenceTransformer("all-MiniLM-L6-v2")` (~90 MB+ weights plus PyTorch/FAISS runtime memory) **and** its own in-memory copies of all three catalogs, vocabularies, inverted indexes, and FAISS `IndexFlatL2` indexes. Only increase `WEB_CONCURRENCY` after measuring actual RSS per worker on the VPS.
   - **Per-worker refresh state:** `index_refresh_lock`, `completed_refresh_events`, the hourly refresh task, and the in-memory indexes live **per worker process**. If `WEB_CONCURRENCY > 1`, an on-demand `POST /internal/v1/indexes/local-products/refresh` call only refreshes the single worker that handles the request (other workers will wait for their next hourly rebuild). Keep `WEB_CONCURRENCY=1` if using BrochureIQ instant refreshes.
2. **Startup Time & Readiness Probes:**
   - First boot downloads `all-MiniLM-L6-v2` from Hugging Face (unless cached) and encodes all verified companies and published products.
   - `GET /health/live` returns `200` immediately; poll `GET /health/ready` during deploys/restarts and wait for `200` (`"status": "ready"`) before considering the deploy healthy.
   - `GUNICORN_TIMEOUT` defaults to `120` seconds (`keepalive = 5`), and Gunicorn logs access/error streams to stdout/stderr (`-`) for `journalctl`.
3. **Hourly Index Refresh Behavior:**
   - Every `3600` seconds (1 hour), the service rebuilds `b2bCompanies`, `b2bProducts`, and `localProducts` concurrently under `index_refresh_lock` and atomically swaps each index snapshot.
   - If any index fails to rebuild (e.g., transient SQL Server blip), the previously built index keeps serving uninterrupted and a single automatic retry runs `60` seconds later.
   - If an index fails during *initial* startup, `/health/ready` stays `503`, while the hourly loop still starts so the service can self-heal once SQL Server recovers.
4. **System Dependencies on Ubuntu:**
   - Ensure Microsoft ODBC Driver 17 or 18 for SQL Server (`msodbcsql17` / `msodbcsql18`) and `unixodbc` are installed, and match the `DRIVER={...}` name in `SQL_SERVER_ODBC_CONNECT_PRODUCTION`.
   - Set `APP_ENV=production`, populate `SQL_SERVER_ODBC_CONNECT_PRODUCTION`, restrict `ALLOWED_ORIGINS` to your production frontend origin(s) (or keep server-to-server behind Nginx), and set a strong random `SEARCH_INTERNAL_API_TOKEN` if BrochureIQ refresh is enabled.

### Example `systemd` Unit (`/etc/systemd/system/bonc-search-ai.service`)

```ini
[Unit]
Description=BONC Search AI FastAPI Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=www-data
Group=www-data
WorkingDirectory=/opt/bonc-search-ai
ExecStart=/opt/bonc-search-ai/start.sh
Restart=always
RestartSec=5
TimeoutStopSec=30

# Logs go to systemd journal (gunicorn accesslog/errorlog = "-")
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

Enable and manage the service:

```bash
chmod +x /opt/bonc-search-ai/start.sh
sudo systemctl daemon-reload
sudo systemctl enable --now bonc-search-ai
sudo systemctl status bonc-search-ai
sudo journalctl -u bonc-search-ai -f
```

### Example Nginx Reverse Proxy Snippet

Expose only the public search endpoint through Nginx. Keep `/api/debug/index-status`, `/internal/*`, `/health/*`, and FastAPI OpenAPI docs (`/docs`, `/redoc`, `/openapi.json`) private to the host or internal monitoring:

```nginx
location = /api/search {
    proxy_pass http://127.0.0.1:8002;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 60s;
}

# Do not expose internal/debug/OpenAPI routes publicly
location ~ ^/(internal|api/debug|health|docs|redoc|openapi\.json) {
    return 404;
}
```

### Post-Deploy Verification Checklist

```bash
# 1. Confirm process is live
curl -sf http://127.0.0.1:8002/health/live

# 2. Wait for DB, model, and all 3 indexes to report ready / ready_empty
curl -sf http://127.0.0.1:8002/health/ready

# 3. Inspect loaded record counts
curl -sf http://127.0.0.1:8002/api/debug/index-status

# 4. Run a smoke search query
curl -sf -X POST http://127.0.0.1:8002/api/search \
  -H "Content-Type: application/json" \
  -d '{"SearchText": "steel", "PageNo": 1, "PageSize": 5, "Type": "all"}'
```
