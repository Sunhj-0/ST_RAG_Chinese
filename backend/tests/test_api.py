import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main
from base.config import Settings
from rag.core import process_documents, vector_store


class ApiTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), root / "config.ini")
        self.config = Settings(root)
        for module in (main, process_documents, vector_store):
            self.enterContext(patch.object(module, "Config", self.config))
        self.enterContext(patch.object(main, "job", main.job.copy()))
        self.store = self.enterContext(patch.object(main, "get_vector_store")).return_value
        self.client = self.enterContext(TestClient(main.app))

    def test_config(self):
        config = self.client.get("/api/config").json()
        self.assertEqual(set(config), {"retrieval", "device", "rerank_available"})
        options = dict(config["retrieval"], retrieval_k=8, dense_weight=0.4, nprobe=12)
        self.assertEqual(self.client.put("/api/config", json=options).status_code, 200)
        self.assertEqual(Settings(self.config.root).RETRIEVAL_K, 8)
        for bad in [dict(dense_weight=0, sparse_weight=0), dict(nprobe=129),
                    dict(candidate_m=9), dict(chunk_overlap=300), dict(password="test"),
                    dict(sparse_drop_ratio=1), dict(rerank_enabled=True)]:
            self.assertEqual(self.client.put("/api/config", json=options | bad).status_code, 422)
        self.assertEqual(self.client.get("/api/config").json()["retrieval"], options)

    def test_recall(self):
        def recall(**data):
            return self.client.post("/api/recall", json=data)

        self.assertEqual(recall(query="  ").status_code, 422)
        self.assertEqual(recall(query="唐三", source="other", collection="book").status_code, 422)
        search = self.store.hybrid_search_with_rerank
        self.store.collection_name = "book"
        search.return_value = [Document(page_content="片段", metadata={"source": "旧分类"})]
        for params in ({"source": "book"}, {"collection": "book"}, {"collection": "book", "source": "book"}):
            with patch.object(main, "get_vector_store", return_value=self.store) as load:
                self.assertEqual(recall(query="唐三", **params).json(),
                                 {"items": [{"text": "片段", "source": "book"}]})
                load.assert_called_once_with("book", create=False)
                search.assert_called_with("唐三", progress_min=0, progress_max=1)

    def test_ingest(self):
        folder = Path(self.config.DATA_DIR)
        folder.mkdir(parents=True)
        for name in ["a.txt", "b.txt"]:
            (folder / name).write_text("相同段落", encoding="utf8")
        rows = {}
        def write(batch):
            for doc in batch:
                key = main.document_id(doc)
                rows[key] = {"id": key, "parent_id": doc.metadata["parent_id"]}
        self.store.add_documents.side_effect = write
        self.store.client.get.side_effect = lambda *args, **kwargs: list(rows.values())
        for _ in range(2):
            self.assertEqual(self.client.post("/api/index", json={}).status_code, 202)
            job = self.client.get("/api/index").json()
            self.assertEqual((job["state"], job["done"], len(rows)), ("success", 2, 2))
        with main.operation:
            self.assertEqual(self.client.post("/api/index", json={}).status_code, 409)
            self.assertEqual(self.client.post("/api/recall", json={"query": "测试"}).status_code, 409)
        with patch.object(main, "logger"):
            self.store.client.get.side_effect = lambda *args, **kwargs: []
            self.client.post("/api/index", json={})
            self.assertEqual(self.client.get("/api/index").json()["state"], "error")
        self.assertFalse(main.operation.locked())

    def test_cors(self):
        for host, expected in [
            ("http://localhost:8000", 200),
            ("http://192.168.31.1", 200),
            ("http://192.168.31.53:8000", 200),
            ("https://192.168.31.254:8443", 200),
            ("http://192.168.31.256", 400),
            ("http://192.168.32.53:8000", 400),
            ("http://192.168.31.53.example.org", 400),
            ("https://example.org", 400),
        ]:
            result = self.client.options("/api/config", headers={
                "Origin": host, "Access-Control-Request-Method": "PUT",
            })
            self.assertEqual(result.status_code, expected)
            self.assertEqual(result.headers.get("access-control-allow-origin"),
                             host if expected == 200 else None)

    def test_collection_controls(self):
        with patch.object(main, "database_client") as client:
            client.return_value.list_collections.return_value = ["book"]
            client.return_value.list_indexes.return_value = ["dense_vector"]
            client.return_value.describe_index.return_value = {"index_type": "HNSW"}
            self.assertEqual(self.client.get("/api/collections").json()["indexes"], {"book": "HNSW"})
        with patch.object(main, "drop_collection") as drop:
            path = "/api/collections/book"
            for suffix in ("", "?confirm=other"):
                self.assertEqual(self.client.delete(path + suffix).status_code, 422)
            with main.operation:
                self.assertEqual(self.client.delete(path + "?confirm=book").status_code, 409)
            drop.assert_not_called()
            self.assertEqual(self.client.delete(path + "?confirm=book").status_code, 200)
            drop.assert_called_once_with("book")
        self.assertEqual(self.client.post("/api/index", json={"collection": "1bad"}).status_code, 422)

    def test_progress_filter(self):
        data = {"query": "问题", "collection": "book"}
        for lo, hi in [(-1, 1), (0, 1.1), (0.8, 0.2)]:
            response = self.client.post("/api/recall", json=dict(data, progress_min=lo, progress_max=hi))
            self.assertEqual(response.status_code, 422)
        self.store.hybrid_search_with_rerank.return_value = []
        response = self.client.post("/api/recall", json=dict(data, progress_min=0.2, progress_max=0.8))
        self.assertEqual(response.status_code, 200)
        self.store.hybrid_search_with_rerank.assert_called_once_with(
            "问题", progress_min=0.2, progress_max=0.8)

    def test_separate_settings(self):
        options = self.client.get("/api/config").json()["retrieval"]
        changed = dict(options, hybrid_mode="dense", dense_index="HNSW", parent_chunk_size=900)
        self.assertEqual(self.client.put("/api/config?scope=index", json=changed).status_code, 200)
        self.assertEqual(self.config.HYBRID_MODE, options["hybrid_mode"])
        self.assertEqual(self.config.DENSE_INDEX, "HNSW")
        changed["parent_chunk_size"] = 1000
        self.assertEqual(self.client.put("/api/config?scope=search", json=changed).status_code, 200)
        self.assertEqual(self.config.PARENT_CHUNK_SIZE, 900)
        self.assertEqual(self.config.HYBRID_MODE, "dense")
