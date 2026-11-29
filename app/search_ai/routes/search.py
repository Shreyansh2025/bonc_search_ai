import asyncio
from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.shared.logger import logger
from app.search_ai.services import b2b_product_search, b2b_search
from app.search_ai.services.product_search import search_products_sync as search_local_products_sync
from app.search_ai.settings import SearchRulesSettings

router = APIRouter()

# Validated in-memory baseline defaults matching production thresholds.
# POST /api/search runs entirely against in-memory indexes with zero DB calls.
DEFAULT_SEARCH_SETTINGS = SearchRulesSettings()


# ─── 1. Request Body Schema ──────────────────────────────────────────────
# Accepts pagination parameters from user payload. max_length on SearchText
# caps how much text a single request can push through the vocabulary
# spell-correction pass (difflib.get_close_matches over the whole catalog
# vocabulary for every uncached word) -- without a cap, one very long query
# string is an easy way to burn a disproportionate amount of CPU per request.
class SearchRequest(BaseModel):
    SearchText: str = Field(default="", max_length=200)
    PageNo: int = Field(default=1, ge=1)
    PageSize: int = Field(default=10, ge=1, le=100)
    Type: Literal["business", "product", "all"] = "all"


# ─── 2. Shaping Helpers ──────────────────────────────────────────────────
def _shape_company(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["type"] = "business"
    row["image"] = row.pop("imagePath", None) or None
    return row


def _shape_product(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["type"] = "product"
    row["image"] = row.pop("imagePath", None) or None

    # Every path through the three search_*_sync() functions always sets
    # matchPercentage explicitly; keep a defensive 0.0 fallback so an unscored
    # row sorts last rather than pinning to the top.
    if row.get("matchPercentage") is None:
        row["matchPercentage"] = 0.0

    # B2B catalog rows (have "productsAndServicesId" — set in
    # b2b_product_search.py) come straight from ProductsAndServices.Slug.
    # Local brochure-extracted rows (from optional Products table) never get a
    # regenerated slug.
    slug = (row.get("slug") or "").strip()
    if not slug and "productsAndServicesId" in row:
        logger.warning(
            f"B2B product {row.get('productsAndServicesId')} "
            f"({row.get('productName')!r}) has no Slug set upstream"
        )
    row["slug"] = slug
    return row


# ─── 3. Response Formatter (Strict 5-Field Envelope) ─────────────────────
def _paginate(items: list[dict[str, Any]], page_no: int, page_size: int) -> dict[str, Any]:
    total_count = len(items)
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page_no = max(1, min(page_no, total_pages))
    offset = (page_no - 1) * page_size

    # Returns ONLY Success, Message, Type, Data, TotalCount
    return {
        "Success": True,
        "Message": "Search results fetched successfully",
        "Type": "success",
        "Data": items[offset : offset + page_size],
        "TotalCount": total_count,
    }


def _empty_result() -> dict[str, Any]:
    return {
        "Success": True,
        "Message": "No search query provided",
        "Type": "success",
        "Data": [],
        "TotalCount": 0,
    }


# ─── 4. POST /search Route ───────────────────────────────────────────────
@router.post("/search")
async def search_unified(body: SearchRequest):
    q = body.SearchText.strip()
    if not q:
        return _empty_result()

    try:
        runtime_settings = DEFAULT_SEARCH_SETTINGS

        # Each source's search is CPU-bound (regex + FAISS), so it's run
        # concurrently via asyncio.to_thread on the default thread pool.
        # return_exceptions=True ensures one source failing never takes down
        # the other sources.
        tasks: list[asyncio.Future] = []
        task_kinds: list[str] = []  # "company" or "product", parallel to tasks

        if body.Type in ("business", "all"):
            tasks.append(asyncio.to_thread(b2b_search.search_companies_sync, q, runtime_settings))
            task_kinds.append("company")

        if body.Type in ("product", "all"):
            tasks.append(asyncio.to_thread(b2b_product_search.search_products_sync, q, runtime_settings))
            task_kinds.append("product")
            tasks.append(asyncio.to_thread(search_local_products_sync, q, runtime_settings))
            task_kinds.append("product")

        results = await asyncio.gather(*tasks, return_exceptions=True) if tasks else []

        combined: list[dict[str, Any]] = []
        for kind, result in zip(task_kinds, results):
            if isinstance(result, Exception):
                logger.error(f"{kind} search failed: {result}")
                continue
            shape_fn = _shape_company if kind == "company" else _shape_product
            combined.extend(shape_fn(r) for r in result)

        # Dynamic sort by match percentage
        combined.sort(key=lambda r: r.get("matchPercentage") or 0, reverse=True)

        # Dynamic slicing based on incoming user PageNo and PageSize
        return _paginate(combined, body.PageNo, body.PageSize)

    except Exception as err:
        logger.error("Unified search error (exception_type=%s)", type(err).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "Success": False,
                "Message": "Search failed",
                "Type": "error",
                "Data": [],
                "TotalCount": 0,
            },
        )
