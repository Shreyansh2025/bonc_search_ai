"""Tests for the standalone Search AI application and public/internal contracts."""
from __future__ import annotations

import asyncio
import sys
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

# Allow contract tests to run even if FAISS is not installed in a lightweight CI image.
try:
    import faiss  # noqa: F401
except ModuleNotFoundError:
    fake_faiss = types.ModuleType("faiss")
    fake_faiss.Index = object
    fake_faiss.IndexFlatL2 = object
    sys.modules["faiss"] = fake_faiss

from fastapi.testclient import TestClient


class ClientHostOverrideMiddleware:
    """Set an explicit ASGI client host without newer TestClient kwargs."""

    def __init__(self, app, client_host: str):
        self.app = app
        self.client_host = client_host

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            scope = dict(scope)
            scope["client"] = (self.client_host, 12345)
        await self.app(scope, receive, send)


def _test_client(app, client_host: str = "127.0.0.1") -> TestClient:
    app.add_middleware(ClientHostOverrideMiddleware, client_host=client_host)
    return TestClient(app)


from app import search_main  # noqa: E402
from app.search_ai.routes import search as search_route_module  # noqa: E402


class SearchAppTestCase(unittest.TestCase):
    def _startup_patches(self):
        return (
            patch("app.search_main.connect_sql_server"),
            patch("app.search_main.warm_up_model"),
            patch("app.search_main.b2b_search.build_index", new_callable=AsyncMock),
            patch("app.search_main.b2b_product_search.build_index", new_callable=AsyncMock),
            patch("app.search_main.product_search.build_index", new_callable=AsyncMock),
        )

    def test_app_lifespan_reaches_ready_when_all_indexes_build(self):
        patches = self._startup_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            with _test_client(search_main.create_app()) as client:
                deadline = time.monotonic() + 2
                response = client.get("/health/ready")
                while response.status_code == 503 and time.monotonic() < deadline:
                    time.sleep(0.01)
                    response = client.get("/health/ready")
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(data["service"], "search-ai")
                self.assertEqual(data["checks"]["database"], "ready")
                self.assertEqual(data["checks"]["embeddingModel"], "ready")
                self.assertTrue(
                    all(
                        item["status"] == "ready_empty"
                        for item in data["checks"]["indexes"].values()
                    )
                )

    def test_readiness_is_not_ready_before_indexes_finish(self):
        patches = self._startup_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            client = _test_client(search_main.create_app())
            with client:
                response = client.get("/health/live")
                self.assertEqual(response.status_code, 200)
                client.app.state.index_states["b2bCompanies"]["status"] = "pending"
                response = client.get("/health/ready")
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["status"], "not_ready")

    def test_public_search_empty_contract_has_existing_five_fields(self):
        patches = self._startup_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            with _test_client(search_main.create_app()) as client:
                response = client.post("/api/search", json={"SearchText": "   "})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json(),
                    {
                        "Success": True,
                        "Message": "No search query provided",
                        "Type": "success",
                        "Data": [],
                        "TotalCount": 0,
                    },
                )

    def test_public_search_works_without_settings_db_table_and_preserves_contract(self):
        """POST /api/search must work out of the box with zero DB settings queries."""
        patches = self._startup_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
             patch("app.shared.db.get_engine", side_effect=AssertionError("DB must not be queried by POST /api/search")), \
             patch.object(search_route_module.b2b_search, "search_companies_sync", return_value=[
                 {"businessName": "Acme", "imagePath": "/company.png", "matchPercentage": 90}
             ]), \
             patch.object(search_route_module.b2b_product_search, "search_products_sync", return_value=[]), \
             patch.object(search_route_module, "search_local_products_sync", return_value=[]):
            with _test_client(search_main.create_app()) as client:
                response = client.post(
                    "/api/search",
                    json={"SearchText": "acme", "PageNo": 1, "PageSize": 10, "Type": "business"},
                )
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(set(data), {"Success", "Message", "Type", "Data", "TotalCount"})
                self.assertEqual(data["Success"], True)
                self.assertEqual(data["TotalCount"], 1)
                self.assertEqual(data["Data"][0]["type"], "business")
                self.assertEqual(data["Data"][0]["image"], "/company.png")
                self.assertNotIn("imagePath", data["Data"][0])

    def test_search_app_exposes_only_search_ai_routes(self):
        app = search_main.create_app()
        openapi_paths = set(app.openapi()["paths"].keys())
        self.assertEqual(
            openapi_paths,
            {
                "/api/search",
                "/api/debug/index-status",
                "/health/live",
                "/health/ready",
                "/internal/v1/indexes/local-products/refresh",
            },
        )
        all_paths = {route.path for route in app.routes if hasattr(route, "path")}
        self.assertNotIn("/api/process", all_paths)
        self.assertNotIn("/api/preview", all_paths)
        self.assertNotIn("/api/uploads", all_paths)
        self.assertNotIn("/api/admin/search-settings", all_paths)

    def test_hourly_refresh_retries_once_after_60_seconds_on_failure(self):
        app = search_main.create_app()
        search_main._initialize_state(app)

        sleep_calls: list[int] = []
        rebuild_calls: list[str] = []

        async def fake_sleep(seconds: int):
            sleep_calls.append(seconds)
            if len(sleep_calls) >= 3:
                raise asyncio.CancelledError

        async def fake_rebuild(_app, verb: str) -> bool:
            rebuild_calls.append(verb)
            # First scheduled refresh fails; retry succeeds.
            return verb == "refresh"

        async def run_loop():
            with patch.object(search_main.asyncio, "sleep", side_effect=fake_sleep), \
                 patch.object(search_main, "_rebuild_all_indexes", side_effect=fake_rebuild):
                with self.assertRaises(asyncio.CancelledError):
                    await search_main._auto_refresh_indexes(app)

        asyncio.run(run_loop())
        self.assertEqual(sleep_calls, [3600, 60, 3600])
        self.assertEqual(rebuild_calls, ["refresh", "retry refresh"])


if __name__ == "__main__":
    unittest.main()
