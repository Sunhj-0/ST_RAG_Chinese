"""通过真实 HTTP 路由和临时 SQLite 验证聊天同步，向量和重排使用固定值。"""

import hashlib
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from base.config import Settings
from rag.core import embedding_provider, sqlite_store, vector_store
from rag.core.model_api import ModelAPIError


def message(floor, text="湖边"):
    return {"floor": floor, "role": "assistant", "name": "小明", "text": text}


class ChatMemoryTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), root / "config.ini")
        self.config = Settings(root)
        self.config.update({"retrieval": {"dense_index": "FLAT", "hybrid_mode": "dense_sparse"}})
        for module in (main, vector_store):
            self.enterContext(patch.object(module, "Config", self.config))
        self.enterContext(patch.object(vector_store, "MilvusClient", side_effect=AssertionError("禁止连接")))
        self.encoder = self.enterContext(patch.object(vector_store, "get_embeddings"))
        self.model = self.encoder.return_value
        self.model.dim = {"dense": 2}
        self.model.encode_documents.side_effect = lambda texts: {"dense": [[1, 0] for _ in texts]}
        self.model.encode_queries.return_value = {"dense": [[1, 0]]}
        self.client = self.enterContext(TestClient(main.app, client=("127.0.0.1", 50000)))
        self.path = "/api/chat-memory"
        self.body = {
            "storage": "sqlite",
            "chat_id": "角色:对话/甲",
            "action": "recall",
            "messages": [message(0, "你好"), message(2), message(3)],
            "query": "湖边",
        }
        self.name = "chat_" + hashlib.sha256(self.body["chat_id"].encode()).hexdigest()

    def post(self, status=200, **params):
        response = self.client.post(self.path, json=self.body | params, headers={"X-ST-RAG": "index"})
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def rows(self):
        with closing(sqlite_store.SQLiteStore(self.config, self.name, export=True)) as store:
            return list(store.export_rows())

    def test_validation_lock_and_empty_history(self):
        self.assertTrue(self.client.get("/api/config").json()["chat_memory"])
        self.assertEqual(self.client.post(self.path, json=self.body).status_code, 422)
        for params in (
            {"chat_id": " "},
            {"collection": "book"},
            {"chunk_size": 0},
            {"overlap": 1},
            {"query": "字" * 4097},
            {"messages": [message(1), message(1)]},
            {"messages": [message(2), message(0)]},
            {"messages": [message(1, " ")]},
            {"messages": [message(0) | {"role": "system"}]},
            {"search": {"embedding_api": "other"}},
            {"search": {"candidate_m": 11}},
            {"search": {"dense_weight": 0, "sparse_weight": 0}},
        ):
            self.post(422, **params)
        with main.operation:
            self.post(409)
        self.assertEqual(self.post(messages=[])["chunks"], 0)
        self.assertEqual(self.post(action="preview")["items"], [])
        self.assertEqual(sqlite_store.catalog(self.config)["names"], [])
        self.encoder.assert_not_called()

    def test_incremental_tail_edit_overlap_delete_and_retention(self):
        self.body.update(chunk_size=3, overlap=1)
        first = self.post(action="sync")
        self.assertEqual(first, {"collection": self.name, "chunks": 1, "updated": 1, "items": []})
        self.model.encode_queries.assert_not_called()
        self.model.encode_documents.reset_mock()
        self.assertEqual(self.post()["items"], [{"start_floor": 0, "end_floor": 3}])
        self.model.encode_documents.assert_not_called()
        messages = self.body["messages"]
        messages.append(message(5, "公园"))
        self.assertEqual(self.post()["updated"], 1)
        self.model.encode_documents.assert_called_once_with(["小明：湖边\n小明：公园"])
        messages.append(message(6, "小路"))
        self.assertEqual(self.post()["updated"], 1)
        self.assertEqual({(r["start_floor"], r["end_floor"]) for r in self.rows()}, {(0, 3), (3, 6)})
        messages[2]["text"] = "新回复"
        self.assertEqual(self.post()["updated"], 2)
        self.assertTrue(all("新回复" in r["text"] for r in self.rows()))
        self.assertEqual(self.post(chunk_size=1, overlap=0)["updated"], 5)
        self.assertEqual(len(self.rows()), 5)
        self.assertEqual(self.post(messages=messages[:2], query="")["chunks"], 1)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.post(messages=[])["items"], [])
        self.assertEqual(self.rows(), [])

    def test_preview_filters_before_rerank_and_never_syncs(self):
        self.post(action="sync")
        path = sqlite_store.collection_path(self.config, self.name)
        before = path.read_bytes()
        self.model.encode_documents.reset_mock()
        self.body["messages"][0] = message(0, "编辑")
        search = {"hybrid_mode": "dense", "rerank_enabled": True, "candidate_m": 1}
        with patch.object(vector_store, "_reranker") as ranker:
            predict = ranker.return_value.predict
            predict.return_value = [0.1, 0.9]
            result = self.post(action="preview", search=search)
            self.assertEqual(len(result["items"]), 1)
            self.assertIn(result["items"][0]["start_floor"], [2, 3])
            predict.assert_called_once_with([["湖边", "小明：湖边"]] * 2)
        self.model.encode_documents.assert_not_called()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.config.HYBRID_MODE, "dense_sparse")
        self.assertFalse(self.config.RERANK_ENABLED)
        self.assertEqual(self.post()["updated"], 1)
        self.encoder.reset_mock()
        matches = self.post(search={"hybrid_mode": "bm25"})["items"]
        self.assertEqual({item["start_floor"] for item in matches}, {2, 3})
        self.encoder.assert_not_called()

    def test_isolation_default_limits_and_oversize_parent(self):
        self.body["messages"] = [message(i) for i in range(8)]
        first = self.post()
        self.assertEqual(first["chunks"], 8)
        self.assertEqual(len(first["items"]), 5)
        self.assertEqual(len({item["start_floor"] for item in first["items"]}), 5)
        other = self.post(chat_id="角色:对话/乙", messages=[message(9, "雨" * 17000)])
        self.assertNotEqual(other["collection"], self.name)
        self.assertGreater(other["updated"], 1)
        self.assertEqual(other["items"], [{"start_floor": 9, "end_floor": 9}])
        self.assertEqual(self.post()["updated"], 0)
        info = self.client.get("/api/collections?storage=sqlite").json()["details"][self.name]
        self.assertEqual(info["kind"], "chat")
        self.assertFalse(info["progress"])
        doc_query = {"storage": "sqlite", "collection": self.name, "query": "湖边"}
        self.assertEqual(self.client.post("/api/recall", json=doc_query).status_code, 422)

    def test_shared_model_and_bm25_without_key_until_new_text(self):
        self.config.update(
            {
                "model": {
                    "embedding_provider": "api",
                    "embedding_dimensions": 2,
                    "embedding_base_url": "https://example.invalid/v1",
                }
            }
        )
        self.config.save_key("embedding", "synthetic-key")
        self.post(action="sync", search={"hybrid_mode": "dense_sparse"})
        info = sqlite_store.catalog(self.config)["details"][self.name]
        self.assertEqual(info["embedding"]["provider"], "api")
        self.assertEqual(info["mode"], "dense_bm25")
        self.config.save_key("embedding", None)
        self.config.update({"model": {"embedding_provider": "local"}})
        self.encoder.reset_mock()
        self.encoder.side_effect = embedding_provider.get_embeddings
        self.body.update(search={"hybrid_mode": "bm25"})
        with patch.object(embedding_provider, "Config", self.config):
            self.assertEqual(len(self.post()["items"]), 2)
            self.encoder.assert_not_called()
            self.body["messages"].append(message(5))
            self.assertIn("密钥", self.post(422)["detail"])
        self.assertEqual(len(self.rows()), 3)

    def test_manual_sparse_index_independent_of_document_search(self):
        self.config.update({"retrieval": {"hybrid_mode": "dense_bm25"}})
        self.model.encode_documents.side_effect = lambda texts: {
            "dense": [[1, 0] for _ in texts],
            "sparse": [{i: 1.0} for i in range(len(texts))],
        }
        self.post(action="sync", search={"hybrid_mode": "dense_sparse"})
        self.assertEqual(sqlite_store.catalog(self.config)["details"][self.name]["mode"], "dense_sparse")
        self.model.encode_queries.return_value = {"sparse": [{1: 1.0}]}
        self.assertEqual(
            self.post(search={"hybrid_mode": "sparse"})["items"], [{"start_floor": 2, "end_floor": 2}]
        )

    def test_failed_batch_does_not_recall_or_delete_and_retry_repairs(self):
        self.post(action="sync")
        self.body["messages"] = [message(i, "更改") for i in range(35)]
        encode = self.model.encode_documents.side_effect
        self.model.encode_documents.side_effect = [{"dense": [[1, 0]] * 32}, ModelAPIError("模拟中断")]
        self.post(502)
        self.assertFalse(main.operation.locked())
        self.model.encode_queries.assert_not_called()
        self.assertEqual(len(self.rows()), 35)
        self.assertTrue(any("你好" in r["text"] for r in self.rows()))
        self.model.encode_documents.side_effect = encode
        self.assertEqual(self.post()["updated"], 3)
        self.assertEqual(len(self.rows()), 35)
        self.assertTrue(all("更改" in r["text"] for r in self.rows()))
