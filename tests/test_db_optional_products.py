"""Tests verifying optional Products table handling during startup and indexing."""
from __future__ import annotations

import asyncio
import sys
import time
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

try:
    import faiss  # noqa: F401
except ModuleNotFoundError:
    fake_faiss = types.ModuleType("faiss")
    fake_faiss.Index = object
    fake_faiss.IndexFlatL2 = object
    sys.modules["faiss"] = fake_faiss

from fastapi.testclient import TestClient

from app import search_main
from app.search_ai.services import product_search
from app.shared import db


class OptionalProductsTableTests(unittest.TestCase):
    def setUp(self):
        self._orig_engine = db._engine
        self._orig_products = db.products
        self._orig_state = product_search._state
        db._engine = None
        db.products = None
        product_search._state = product_search._ProductState()

    def tearDown(self):
        db._engine = self._orig_engine
        db.products = self._orig_products
        product_search._state = self._orig_state

    def _mock_engine(self):
        fake_conn = MagicMock()
        fake_engine = MagicMock()
        fake_engine.connect.return_value.__enter__.return_value = fake_conn
        return fake_engine, fake_conn

    def test_connect_succeeds_when_products_table_is_absent(self):
        fake_engine, fake_conn = self._mock_engine()
        fake_inspector = MagicMock()
        fake_inspector.has_table.return_value = False

        with patch.object(db, "build_engine_url", return_value="mssql+pyodbc://fake"), \
             patch.object(db, "create_engine", return_value=fake_engine), \
             patch.object(db, "inspect", return_value=fake_inspector), \
             patch.object(db.metadata, "reflect") as reflect_mock:
            db.connect_sql_server()

        fake_conn.execute.assert_called_once()
        fake_inspector.has_table.assert_called_once_with("Products")
        reflect_mock.assert_not_called()
        self.assertIsNone(db.products_table())

        # Local product index build succeeds and stays cleanly ready_empty.
        asyncio.run(product_search.build_index())
        snapshot = search_main._snapshot_status(product_search)
        self.assertEqual(snapshot, {"status": "ready_empty", "count": 0, "index_built": False})
        self.assertEqual(product_search.search_products_sync("chair"), [])

    def test_connect_reflects_only_products_table_when_present(self):
        fake_engine, _fake_conn = self._mock_engine()
        fake_inspector = MagicMock()
        fake_inspector.has_table.return_value = True
        fake_products_table = MagicMock(name="ProductsTable")
        fake_metadata = MagicMock()
        fake_metadata.tables = {}

        def fake_reflect(*, bind, only):
            self.assertEqual(only, ["Products"])
            fake_metadata.tables["Products"] = fake_products_table

        fake_metadata.reflect.side_effect = fake_reflect

        with patch.object(db, "build_engine_url", return_value="mssql+pyodbc://fake"), \
             patch.object(db, "create_engine", return_value=fake_engine), \
             patch.object(db, "inspect", return_value=fake_inspector), \
             patch.object(db, "metadata", fake_metadata):
            db.connect_sql_server()

        fake_metadata.reflect.assert_called_once()
        self.assertIs(db.products_table(), fake_products_table)

    def test_startup_readiness_is_200_when_products_table_is_absent(self):
        fake_engine, _fake_conn = self._mock_engine()
        fake_inspector = MagicMock()
        fake_inspector.has_table.return_value = False

        with patch.object(db, "build_engine_url", return_value="mssql+pyodbc://fake"), \
             patch.object(db, "create_engine", return_value=fake_engine), \
             patch.object(db, "inspect", return_value=fake_inspector), \
             patch("app.search_main.warm_up_model"), \
             patch("app.search_main.b2b_search.build_index", new_callable=AsyncMock), \
             patch("app.search_main.b2b_product_search.build_index", new_callable=AsyncMock):
            with TestClient(search_main.create_app()) as client:
                deadline = time.monotonic() + 2
                response = client.get("/health/ready")
                while response.status_code == 503 and time.monotonic() < deadline:
                    time.sleep(0.01)
                    response = client.get("/health/ready")

                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["status"], "ready")
                self.assertEqual(body["checks"]["database"], "ready")
                self.assertEqual(body["checks"]["indexes"]["localProducts"]["status"], "ready_empty")
                self.assertEqual(body["checks"]["indexes"]["localProducts"]["count"], 0)

    def test_empty_products_table_produces_ready_empty(self):
        fake_engine, fake_conn = self._mock_engine()
        fake_conn.execute.return_value.mappings.return_value.all.return_value = []
        db._engine = fake_engine
        db.products = MagicMock(name="ProductsTable")

        with patch("app.search_ai.services.product_search.select", return_value="SELECT * FROM Products"):
            asyncio.run(product_search.build_index())

        snapshot = search_main._snapshot_status(product_search)
        self.assertEqual(snapshot, {"status": "ready_empty", "count": 0, "index_built": False})


if __name__ == "__main__":
    unittest.main()
