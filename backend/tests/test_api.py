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
        self.assertEqual(set(config), {"retrieval", "sources", "device", "rerank_available"})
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
        self.assertEqual(recall(query="唐三", source="other").status_code, 422)
        search = self.store.hybrid_search_with_rerank
        search.return_value = [Document(page_content="片段", metadata={"source": "memory"})]
        self.assertEqual(recall(query="唐三", source="memory").json(),
                         {"items": [{"text": "片段", "source": "memory"}]})
        search.assert_called_once_with("唐三", source_filter="memory")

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
        for host, expected in [("http://localhost:8000", 200), ("https://example.org", 400)]:
            result = self.client.options("/api/config", headers={
                "Origin": host, "Access-Control-Request-Method": "PUT",
            })
            self.assertEqual(result.status_code, expected)
