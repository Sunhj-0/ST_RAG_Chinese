import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main
from base.config import Settings
from rag.core import embedding_provider, model_api, vector_store
from rag.text_spliter.semantic import SemanticSplitter


class ModelAPITest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), root / "config.ini")
        self.cfg = Settings(root)
        for module in (main, embedding_provider, vector_store):
            self.enterContext(patch.object(module, "Config", self.cfg))
        self.cfg.update(
            {
                "model": {
                    "embedding_provider": "api",
                    "embedding_dimensions": 2,
                    "dashscope_api_key": "private",
                    "rerank_provider": "api",
                    "rerank_api_key": "private-rank",
                }
            }
        )
        self.requests = []
        client = self.enterContext(httpx.Client(transport=httpx.MockTransport(self.respond)))
        self.enterContext(patch.object(model_api, "_http", return_value=client))
        self.enterContext(
            patch.object(embedding_provider, "_client", side_effect=AssertionError("加载了本地向量模型"))
        )
        self.enterContext(
            patch.object(vector_store, "_reranker", side_effect=AssertionError("加载了本地重排模型"))
        )
        self.client = self.enterContext(TestClient(main.app, client=("127.0.0.1", 50000)))

    def respond(self, request):
        data = json.loads(request.content)
        self.requests.append((request.url.path, data))
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.host, "cn-beijing.maas.qianwenaiapi.com")
        if request.url.path == "/compatible-api/v1/reranks":
            self.assertEqual(request.headers["authorization"], "Bearer private-rank")
            self.assertEqual(
                data,
                {
                    "model": "qwen3-rerank",
                    "query": "问题",
                    "documents": ["甲", "乙"],
                    "top_n": 2,
                    "return_documents": False,
                },
            )
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.2},
                    ]
                },
            )
        self.assertEqual(request.headers["authorization"], "Bearer private")
        self.assertEqual(data["model"], "text-embedding-v4")
        if request.url.path == "/compatible-mode/v1/embeddings":
            self.assertEqual(data["dimensions"], 2)
            self.assertEqual(data["encoding_format"], "float")
            return httpx.Response(
                200,
                json={
                    "data": [{"index": i, "embedding": [i, 1]} for i in reversed(range(len(data["input"])))]
                },
            )
        self.assertEqual(request.url.path, "/api/v1/services/embeddings/text-embedding/text-embedding")
        self.assertEqual(data["parameters"]["output_type"], "dense&sparse")
        return httpx.Response(
            200,
            json={
                "output": {
                    "embeddings": [
                        {"index": 0, "embedding": [0, 1], "sparse_embedding": [{"index": 12, "value": 0.7}]}
                    ]
                }
            },
        )

    def test_batch_order_and_semantic(self):
        encoder = embedding_provider.get_embeddings()
        vectors = encoder.encode_documents([str(i) for i in range(21)])
        self.assertEqual([len(data["input"]) for _, data in self.requests], [10, 10, 1])
        self.assertEqual(vectors["dense"], [[i % 10, 1] for i in range(21)])
        SemanticSplitter("甲。乙。丙。", 3, 1)
        self.assertEqual(self.requests[-1][1]["input"], ["甲。", "乙。", "丙。"])

    def test_config_and_modes(self):
        response = self.client.get("/api/config")
        self.assertNotIn("private", response.text)
        self.assertNotIn("private", repr(self.cfg.read()))
        self.assertNotIn("private", repr(self.cfg.RERANK_API))
        info = response.json()
        self.assertTrue(info["rerank_available"])
        self.assertEqual(info["models"]["index_mode"], "dense_bm25")
        self.assertEqual(info["retrieval"]["hybrid_mode"], "dense_sparse")
        options = dict(info["retrieval"], rerank_enabled=True)
        self.assertEqual(self.client.put("/api/config", json=options).status_code, 200)
        for mode in ("dense_sparse", "sparse"):
            options["hybrid_mode"] = mode
            self.assertEqual(self.client.put("/api/config", json=options).status_code, 200)
        res = self.client.post("/api/index", json={"collection": "book", "mode": "dense_sparse"})
        self.assertEqual(res.status_code, 422)
        self.assertFalse(main.operation.locked())
        self.cfg.update(
            {"model": {"embedding_env_key": "MISSING_ST_RAG_KEY", "rerank_env_key": "MISSING_ST_RAG_KEY"}}
        )
        self.assertFalse(main.settings()["rerank_available"])
        self.assertEqual(self.client.post("/api/index", json={"collection": "book"}).status_code, 422)
        vector_store.validate_embedding_mode("bm25")
        self.assertFalse(self.requests)

    def test_write_recall_rerank_and_model_guard(self):
        self.cfg.update({"retrieval": {"rerank_enabled": True, "candidate_m": 3}})
        milvus = vector_store.MilvusClient
        db = self.enterContext(patch.object(vector_store, "MilvusClient")).return_value
        db.has_collection.return_value = False
        db.create_schema = milvus.create_schema
        db.prepare_index_params = milvus.prepare_index_params
        store = vector_store.get_vector_store("book", create=True)
        schema = db.create_collection.call_args.kwargs["schema"]
        schema.verify()
        self.assertEqual(json.loads(schema.description)["embedding"]["model"], "text-embedding-v4")
        self.assertNotIn("private", schema.description)
        store.add_documents(
            [
                Document(
                    page_content="片段",
                    metadata={
                        "parent_id": "1",
                        "parent_content": "甲",
                        "progress": 0.1,
                    },
                )
            ]
        )
        row = db.upsert.call_args.kwargs["data"][0]
        self.assertNotIn("sparse_vector", row)
        self.assertEqual(row["dense_vector"].tolist(), [0, 1])
        db.hybrid_search.return_value = [
            [{"entity": {"parent_id": text, "parent_content": text}} for text in "甲甲乙"]
        ]
        docs = store.hybrid_search_with_rerank("问题")
        self.assertEqual([doc.page_content for doc in docs], ["乙", "甲"])
        self.assertEqual([data.get("input") for _, data in self.requests], [["片段"], ["问题"], None])
        db.has_collection.return_value = True
        db.describe_collection.return_value = schema.to_dict()
        db.describe_index.side_effect = lambda name, field: (
            {"index_type": "IVF_FLAT", "metric_type": "IP"}
            if field == "dense_vector"
            else {"metric_type": "BM25"}
        )
        vector_store.get_vector_store("book")
        self.cfg.update({"model": {"embedding_model": "other", "embedding_dimensions": 2048}})
        for write in (True, False):
            reopened = vector_store.get_vector_store("book", create=write, update=write)
            self.assertEqual(reopened.embedding_function.api.model, "text-embedding-v4")
            self.assertEqual(reopened.embedding_function.dim["dense"], 2)
        self.cfg.update({"model": {"embedding_base_url": "https://changed.example/v1"}})
        with self.assertRaisesRegex(ValueError, "原服务"):
            vector_store.get_vector_store("book")
        db.search.return_value = [[]]
        vector_store.get_vector_store("book", mode="bm25").hybrid_search_with_rerank("测试")
        self.assertEqual(len(self.requests), 3)

    def test_native_sparse(self):
        self.cfg.update({"model": {"embedding_provider": "dashscope"}})
        model = embedding_provider.get_embeddings()
        for encode, kind in [(model.encode_queries, "query"), (model.encode_documents, "document")]:
            result = encode(["句子"])
            self.assertEqual(list(embedding_provider.sparse_rows(result["sparse"])), [{12: 0.7}])
            self.assertEqual(self.requests[-1][1]["parameters"]["text_type"], kind)
            self.assertEqual(self.requests[-1][1]["input"], {"texts": ["句子"]})

    def test_native_text_index(self):
        self.cfg.update({"model": {"embedding_provider": "dashscope"}})
        model = embedding_provider.get_embeddings()
        rows = [
            {"text_index": n, "embedding": [n, 1], "sparse_embedding": [{"index": n, "value": 1}]}
            for n in (1, 0)
        ]
        with patch.object(model_api, "_post", return_value={"output": {"embeddings": rows}}):
            self.assertEqual(model.encode_documents(["甲", "乙"])["dense"], [[0, 1], [1, 1]])
            rows[0]["text_index"] = 0
            with self.assertRaises(model_api.ModelAPIError):
                model.encode_documents(["甲", "乙"])

    def test_api_error_propagation_and_unlock(self):
        self.enterContext(patch.object(main, "job", main.job.copy()))
        self.enterContext(patch.object(main, "logger"))
        self.enterContext(
            patch.object(main, "database_client")
        ).return_value.list_collections.return_value = []
        error = model_api.ModelAPIError("模型 API 请求失败（HTTP 429）")
        store = self.enterContext(patch.object(main, "get_vector_store")).return_value
        store.hybrid_search_with_rerank.side_effect = error
        response = self.client.post("/api/recall", json={"collection": "book", "query": "问题"})
        self.assertEqual(response.status_code, 502)
        self.assertIn("429", response.json()["detail"])
        self.enterContext(patch("rag.core.ingestion.get_vector_store", return_value=store))
        store.add_documents.side_effect = error
        folder = Path(self.cfg.DATA_DIR)
        folder.mkdir(parents=True)
        (folder / "sample.txt").write_text("正文", encoding="utf8")
        self.assertEqual(self.client.post("/api/index", json={"collection": "book"}).status_code, 202)
        status = self.client.get("/api/index").json()
        self.assertEqual((status["state"], status["message"]), ("error", str(error)))
        self.assertFalse(main.operation.locked())

    def test_failures_do_not_echo_credentials(self):
        model = embedding_provider.get_embeddings()
        post = self.enterContext(patch.object(model_api._http(), "post"))
        for response in [
            httpx.Response(401, text="private"),
            httpx.Response(200, text="private"),
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1]}]}),
            httpx.Response(200, json={"data": [{"index": 1, "embedding": [1, 2]}]}),
            httpx.Response(200, json={"data": []}),
            httpx.Response(200, text='{"data":[{"index":0,"embedding":[1,NaN]}]}'),
        ]:
            post.return_value = response
            with self.assertRaises(model_api.ModelAPIError) as error:
                model.encode_queries(["问题"])
            self.assertNotIn("private", str(error.exception))
        post.return_value = httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}] * 2})
        with self.assertRaises(model_api.ModelAPIError):
            model_api.rerank_scores(self.cfg.RERANK_API, "问题", ["甲", "乙"])
        post.side_effect = httpx.ReadTimeout("private")
        with self.assertRaisesRegex(model_api.ModelAPIError, "超时"):
            model.encode_queries(["问题"])

    def test_invalid_settings(self):
        for change in [
            {"embedding_provider": "other"},
            {"rerank_provider": "dashscope"},
            {"embedding_dimensions": 0},
            {"embedding_batch_size": 0},
            {"api_timeout": -1},
            {"embedding_base_url": "file:///tmp"},
            {"rerank_url": "https://abc:secret@host/api"},
        ]:
            with self.assertRaises(ValueError):
                self.cfg.update({"model": change})
