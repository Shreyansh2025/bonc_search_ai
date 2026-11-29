# BONC Search AI — Technical Context

## 1. Purpose & Service Boundary

`bonc-search-ai` is the standalone FastAPI backend powering hybrid B2B company, B2B product, and optional local-product search for BONC Network.

**Strict scope boundary:**
- **Search AI only.** Contains zero BrochureIQ routes, upload mounts, PDF/OCR/image/background-removal code (`PyMuPDF`, `pytesseract`, `Pillow`, `rembg`, `onnxruntime`), Excel importers (`openpyxl`), or frontend/admin UI code.
- **Zero SQL schema migrations required.** Runs directly against `RN_BoncNetwork_Prod` (or staging/local SQL Server) in **read-only** mode. Does **not** depend on `[searchai].[SearchAISettings]`, `Brochures`, `B2BCompanies`, or `B2BProducts`.
- Search thresholds use immutable, validated in-memory defaults (`app/search_ai/settings.py:SearchRulesSettings`), matching live production (`5097116`):
  - `semantic_candidate_limit = 50`, `lexical_result_threshold = 20`
  - Company semantic min / high-confidence: `35.0` / `60.0`
  - B2B product semantic min / high-confidence: `40.0` / `65.0`
  - Local product semantic min: `10.0`

---

## 2. Entry Point & Runtime Architecture

- **ASGI Entry Point:** `app.search_main:app` (defined in `app/search_main.py`)
- **Production Server:** `gunicorn -c gunicorn.conf.py app.search_main:app` (or `./start.sh`)
- **Startup & Index Lifecycle:**
  1. Connects to SQL Server (`app/shared/db.py`), verifies connectivity (`SELECT 1`), and checks whether optional table `Products` exists.
  2. Warms up the shared `SentenceTransformer("all-MiniLM-L6-v2")` singleton (384-dim embeddings).
  3. Concurrently builds in-memory lexical inverted indexes, vocabularies, and FAISS `IndexFlatL2` indexes for `b2bCompanies`, `b2bProducts`, and `localProducts` (atomic state swaps).
  4. Runs an hourly background index refresh (`3600s`) with a single automatic retry after `60s` if any index refresh fails.
- **Query Pipeline (`POST /api/search`):**
  - Purely in-memory per request (zero SQL queries during search).
  - Applies catalog-vocabulary spelling correction with English-dictionary protection (`pyspellchecker`) so valid English terms absent from the catalog are preserved.
  - Executes exact match → weighted partial-word match → FAISS semantic fallback concurrently across requested sources (`business`, `product`, or `all`), merges results by `matchPercentage`, and paginates into the 5-field response envelope (`Success`, `Message`, `Type`, `Data`, `TotalCount`).

---

## 3. Exposed API Routes

| Method | Path | Auth / Network Boundary | Description |
|---|---|---|---|
| `POST` | `/api/search` | Public (via Nginx / backend) | Unified hybrid search (`SearchText` max 200, `PageNo >= 1`, `PageSize 1..100`, `Type`: `"business" \| "product" \| "all"`). |
| `GET` | `/api/debug/index-status` | Unauthenticated *(keep private/gateway-gated)* | Returns `{count, index_built}` for `b2bCompanies`, `b2bProducts`, and `localProducts`. |
| `GET` | `/health/live` | Internal / probe | Liveness check (`200 {"status": "ok", "service": "search-ai"}`). |
| `GET` | `/health/ready` | Internal / probe | Readiness check (`200` when DB, embedding model, and all 3 indexes are `ready` or `ready_empty`; `503` otherwise). |
| `POST` | `/internal/v1/indexes/local-products/refresh` | **Loopback IP only** + `Authorization: Bearer <SEARCH_INTERNAL_API_TOKEN>` | Idempotent local-product index rebuild (`event_id`, `reason`: `"products_saved" \| "product_deleted"`). Returns `503` if token is unset. |

*(FastAPI default OpenAPI routes `/openapi.json`, `/docs`, `/redoc` are also mounted; restrict at Nginx in production if not intended for public access.)*

---

## 4. Environment Variables (Names Only)

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `APP_ENV` | Yes (recommended) | `local` | Selects connection string suffix (`local`, `staging`, or `production`). |
| `SQL_SERVER_ODBC_CONNECT_<ENV>` | Yes (one DB var) | — | Raw ODBC connection string for active `APP_ENV` (e.g., `SQL_SERVER_ODBC_CONNECT_PRODUCTION`). Falls back to `SQL_SERVER_ODBC_CONNECT`, `SQL_SERVER_CONNECTION_STRING_<ENV>`, or `SQL_SERVER_CONNECTION_STRING`. |
| `SEARCH_INTERNAL_API_TOKEN` | Only if refresh used | `""` | Bearer secret for `POST /internal/v1/indexes/local-products/refresh`. |
| `HOST` | No | `127.0.0.1` | Gunicorn bind host (`gunicorn.conf.py`). |
| `PORT` | No | `8002` | Server listen port (`gunicorn.conf.py` & `app/search_main.py`). |
| `WEB_CONCURRENCY` | No | `1` | Gunicorn worker count (keep `1` unless RAM supports multiple model/FAISS copies). |
| `GUNICORN_TIMEOUT` | No | `120` | Gunicorn worker timeout in seconds. |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS origins (`allow_credentials=False`). |
| `LOG_LEVEL` | No | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

---

## 5. SQL Server Tables Accessed (Read-Only)

Search AI performs **read-only `SELECT` queries only**:
- **B2B Company Index (`app/search_ai/services/b2b_search.py`):** `Company` (`Status = 'Verified'`, `ISNULL(IsDeleted, 0) = 0`), left-joined with `Industry`, `Category`, `SubCategory`, `BusinessType`, `AddressDetails` (`EntityType = 'Company'`), and `BoncUser`.
- **B2B Product Index (`app/search_ai/services/b2b_product_search.py`):** `ProductsAndServices` (`Status = 'Publish'`, `ISNULL(IsDeleted, 0) = 0`) joined with `Company` (`Status = 'Verified'`, `ISNULL(c.IsDeleted, 0) = 0`), plus `Industry`, `Category`, `SubCategory`, `BusinessType`, `AddressDetails`, `BoncUser`, and `Media` (`MediaType = 'image'`).
- **Optional Local Product Index (`app/search_ai/services/product_search.py`):** `Products` (reflected only if present in the database; if absent or empty, startup succeeds and `localProducts` reports `ready_empty`).

---

## 6. Local Run, Production Run & Tests

**Prerequisites:** Python 3.11+ and Microsoft ODBC Driver 17/18 for SQL Server.

```bash
# Install runtime dependencies (or requirements-dev.txt for running tests)
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # Dev/CI: pip install -r requirements-dev.txt

# Configure environment (never commit .env)
cp .env.example .env

# Local development server
python -m app.search_main
# or: uvicorn app.search_main:app --host 127.0.0.1 --port 8002

# Production server (Linux/Contabo)
chmod +x start.sh
./start.sh

# Run full unit & API test suite (no live SQL Server or GPU required)
python -B -m unittest discover -s tests -v
```
