import json
import shutil
import tempfile
import unittest
from contextlib import closing
from copy import copy
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from pymilvus import MilvusClient

import main
from base.config import Settings
from rag.core import collection_metadata as metadata
from rag.core import embedding_provider, model_api, process_documents, vector_store


class CollectionTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), root / "config.ini")
        cfg = self.cfg = Settings(root)
        cfg.local_path.parent.mkdir(exist_ok=True)
        cfg.local_path.write_text(
            "[embedding_service:second]\nbase_url = https://second.example/v1\nmodels = historical\n",
            encoding="utf8",
        )
        cfg.update(
            {
                "model": {
                    "embedding_provider": "api",
                    "embedding_dimensions": 2,
                    "embedding_service": "second",
                    "embedding_model": "historical",
                },
                "retrieval": {"dense_index": "FLAT", "hybrid_mode": "dense_bm25"},
            }
        )
        cfg.save_key("embedding", "test-second", service="second")
        cfg.save_key("embedding", "test-default")
        for module in (main, vector_store, embedding_provider, process_documents):
            self.enterContext(patch.object(module, "Config", cfg))
        self.enterContext(patch.object(main, "job", main.job.copy()))
        self.client = self.enterContext(
            TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 50000))
        )
        self.db = db = self.enterContext(patch.object(vector_store, "MilvusClient")).return_value
        db.create_schema = MilvusClient.create_schema
        db.prepare_index_params = MilvusClient.prepare_index_params
        db.has_collection.return_value = False
        vector_store.get_vector_store("book", create=True)
        self.schema = db.create_collection.call_args.kwargs["schema"].to_dict()
        db.describe_collection.return_value = self.schema
        db.has_collection.return_value = True
        db.list_collections.return_value = ["book"]
        db.get_collection_stats.return_value = {"row_count": 1}
        db.list_indexes.return_value = ["dense_vector", "sparse_vector"]
        self.metric = "BM25"
        db.describe_index.side_effect = lambda name, field: (
            {"index_type": "FLAT", "metric_type": "IP"}
            if field == "dense_vector"
            else {"metric_type": self.metric}
        )
        db.hybrid_search.return_value = db.search.return_value = [[]]
        self.local = self.enterContext(patch.object(embedding_provider, "_client"))
        self.local.return_value.dim = {"dense": 1024}
        self.local.return_value.encode_queries.return_value = {"dense": [[0] * 1024], "sparse": [{2: 1}]}
        self.calls = []
        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(self.respond)))
        self.enterContext(patch.object(model_api, "_http", return_value=http))
        self.headers = {"X-ST-RAG": "models"}
        self.route = "/api/collections/book/metadata"

    def respond(self, request):
        body = json.loads(request.content)
        self.calls.append((request.url.host, request.headers["authorization"], body))
        if "texts" in body.get("input", {}):
            return httpx.Response(
                200,
                json={
                    "output": {
                        "embeddings": [
                            {
                                "text_index": 0,
                                "embedding": [1, 0],
                                "sparse_embedding": [{"index": 1, "value": 1}],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": [1, 0]} for i in range(len(body["input"]))]}
        )

    def recall(self):
        return self.client.post("/api/recall", json={"collection": "book", "query": "问题"})

    def details(self):
        result = self.client.get("/api/collections")
        self.assertNotIn("test-second", result.text)
        return result.json()["details"]["book"]

    def set_dimensions(self, dim):
        next(f for f in self.schema["fields"] if f["name"] == "dense_vector")["params"]["dim"] = dim

    def test_mode_compatibility(self):
        for requested in ("dense", "dense_sparse", "sparse", "dense_bm25", "bm25"):
            for bm25 in (True, False):
                with self.subTest(mode=requested, bm25=bm25):
                    actual = metadata.adapt_mode(requested, bm25)
                    if requested == "dense" or ("bm25" in requested) == bm25:
                        self.assertEqual(actual, requested)
                    else:
                        self.assertEqual(actual, "dense_bm25" if bm25 else "dense_sparse")

    def test_chat_identity_even_for_bm25_and_request_search_options(self):
        identity = "a" * 64
        with self.assertRaisesRegex(ValueError, "聊天标识"):
            vector_store.get_vector_store("book", mode="bm25", chat_id=identity)
        self.db.has_collection.return_value = False
        vector_store.get_vector_store("book", create=True, chat_id=identity).close()
        schema = self.db.create_collection.call_args.kwargs["schema"].to_dict()
        self.db.describe_collection.return_value = schema
        self.db.has_collection.return_value = True
        self.assertEqual(self.details()["kind"], "chat")
        self.assertEqual(self.details()["chat_id"], identity)
        self.assertFalse(self.details()["progress"])
        for wrong in (None, "b" * 64):
            with self.assertRaisesRegex(ValueError, "聊天标识"):
                vector_store.get_vector_store("book", mode="bm25", chat_id=wrong)
            with self.assertRaisesRegex(ValueError, "聊天标识"):
                vector_store.get_vector_store("book", create=True, update=True, chat_id=wrong)
        self.assertFalse(self.calls)
        options = copy(self.cfg)
        vars(options).update(DENSE_K=18, SPARSE_K=8, DENSE_WEIGHT=0.4, SPARSE_WEIGHT=0.6)
        with closing(vector_store.get_vector_store("book", config=options, chat_id=identity)) as reader:
            reader.hybrid_search_with_rerank("湖边")
        params = self.db.hybrid_search.call_args.kwargs
        self.assertEqual([request.limit for request in params["reqs"]], [18, 8])
        self.assertEqual(params["ranker"].dict()["params"]["weights"], [0.4, 0.6])
        self.assertEqual(params["consistency_level"], "Strong")
        self.assertIn("start_floor", params["output_fields"])
        self.assertNotIn("progress", params["output_fields"])
        schema["fields"] = [f for f in schema["fields"] if f["name"] != "end_floor"]
        with self.assertRaisesRegex(ValueError, "不兼容"):
            vector_store.get_vector_store("book", mode="bm25", chat_id=identity)

    def test_ambiguous_old_service_refuses_to_choose_credentials(self):
        self.schema["description"] = metadata.API_PREFIX + metadata.fingerprint(self.cfg.EMBEDDING_API, 2)
        self.cfg.update({"model": {"embedding_base_url": "https://second.example/v1"}})
        self.assertIn("唯一", self.details()["error"])
        self.assertEqual(self.recall().status_code, 422)
        self.assertEqual(
            self.client.put(self.route, json={"confirm": "book"}, headers=self.headers).status_code, 422
        )
        self.db.alter_collection_properties.assert_not_called()
        self.assertFalse(self.calls)

    def test_restore_exact_service_after_restart_and_key_rotation(self):
        self.assertNotIn("second.example", self.schema["description"])
        self.assertNotIn("test-second", self.schema["description"])
        for provider, size in [("api", 2), ("dashscope", 2048), ("local", 1024)]:
            self.cfg.update(
                {
                    "model": {
                        "embedding_provider": provider,
                        "embedding_service": "default",
                        "embedding_model": "changed",
                        "embedding_dimensions": size,
                    },
                    "retrieval": {"hybrid_mode": "dense_sparse", "dense_index": "HNSW"},
                }
            )
            self.cfg.reload()
            details = self.details()
            self.assertEqual(details["embedding"]["service_id"], "second")
            self.assertEqual(details["mode"], "dense_bm25")
            self.assertEqual(self.recall().status_code, 200)
            self.assertEqual(self.cfg.HYBRID_MODE, "dense_sparse")
            self.assertEqual(self.cfg.EMBEDDING_SERVICE, "default")
        self.local.assert_not_called()
        self.assertEqual(self.db.hybrid_search.call_count, 3)
        for host, key, body in self.calls:
            self.assertEqual(
                (host, key, body["model"], body["dimensions"]),
                ("second.example", "Bearer test-second", "historical", 2),
            )
        self.cfg.save_key("embedding", "replacement", service="second")
        self.assertEqual(self.recall().status_code, 200)
        self.assertEqual(self.calls[-1][1], "Bearer replacement")
        self.cfg.save_key("embedding", None, service="second")
        self.assertFalse(self.details()["embedding"]["available"])
        self.assertEqual(self.recall().status_code, 422)
        self.cfg.update({"retrieval": {"hybrid_mode": "bm25"}})
        self.assertEqual(self.recall().status_code, 200)
        self.assertEqual(len(self.calls), 4)

    def test_update_inherits_encoder_before_semantic_split(self):
        self.cfg.update(
            {
                "model": {"embedding_provider": "local", "embedding_service": "default"},
                "retrieval": {
                    "chunk_strategy": "semantic",
                    "child_chunk_size": 4,
                    "parent_chunk_size": 8,
                    "chunk_overlap": 0,
                    "dense_index": "HNSW",
                },
            }
        )
        path = Path(self.cfg.DATA_DIR)
        path.mkdir(parents=True)
        (path / "a.txt").write_text("湖边。明天。山顶。", encoding="utf8")
        self.db.get.side_effect = lambda *args, **kwargs: self.db.upsert.call_args.kwargs["data"]
        request = {"collection": "book", "confirm_update": "book", "mode": "dense_sparse"}
        self.assertEqual(self.client.post("/api/index", json=request).status_code, 202)
        self.assertEqual(main.job["state"], "success", main.job)
        self.assertEqual(self.calls[0][2]["input"], ["湖边。", "明天。", "山顶。"])
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(
            all(host == "second.example" and body["model"] == "historical" for host, _, body in self.calls)
        )
        self.assertNotIn("sparse_vector", self.db.upsert.call_args.kwargs["data"][0])
        self.local.assert_not_called()

    def test_local_and_native_collection_override_api_default(self):
        self.metric = "IP"
        api = self.cfg.embedding_api("second", "dashscope", "other")
        self.schema["description"] = metadata.build_metadata(
            self.cfg, 2, False, api=api, service_id="second"
        ).serialize()
        self.assertEqual(self.recall().status_code, 200)
        self.assertEqual(self.calls[0][2]["parameters"]["text_type"], "query")
        self.assertEqual(self.calls[0][2]["model"], "other")
        self.set_dimensions(1024)
        self.schema["description"] = metadata.LOCAL_TAG
        self.assertEqual(self.details()["metadata"], "legacy_local")
        self.assertEqual(self.recall().status_code, 200)
        self.local.return_value.encode_queries.assert_called_once_with(["问题"])
        self.assertEqual(len(self.calls), 1)
        self.schema["description"] = metadata.build_metadata(self.cfg, 1024, False, api=None).serialize()
        self.cfg.update({"model": {"embedding_local_revision": "new"}})
        self.assertEqual(self.recall().status_code, 422)

    def test_metadata_mismatch_fails_before_sending_text(self):
        original = json.loads(self.schema["description"])
        for modified in [
            {"dimensions": 8},
            {"model": "other"},
            {"service_id": "missing"},
            {"service_id": "default"},
            {"url": "https://external.example"},
            {"provider": "unknown"},
        ]:
            data = original | {"embedding": original["embedding"] | modified}
            self.schema["description"] = json.dumps(data)
            self.assertIn("error", self.details())
            self.assertEqual(self.recall().status_code, 422)
            with self.assertRaises(ValueError):
                vector_store.get_vector_store("book", create=True, update=True)
        for text in ["{", "unrelated", metadata.API_PREFIX + "0" * 64, json.dumps(original | {"version": 3})]:
            self.schema["description"] = text
            self.assertEqual(self.recall().status_code, 422)
        self.schema["description"] = json.dumps(original)
        self.metric = "IP"
        self.assertEqual(self.recall().status_code, 422)
        self.assertFalse(self.calls)
        self.local.assert_not_called()

    def test_legacy_api_match_and_manual_completion(self):
        api = self.cfg.EMBEDDING_API
        self.schema["description"] = metadata.API_PREFIX + metadata.fingerprint(api, 2)
        self.cfg.update({"model": {"embedding_model": "changed", "embedding_service": "default"}})
        self.assertEqual(self.details()["metadata"], "legacy_api")
        self.assertEqual(self.recall().status_code, 200)
        self.assertEqual(self.calls[0][2]["model"], "historical")
        self.complete()
        self.assertEqual(self.details()["embedding"]["service_id"], "second")
        self.schema["description"] = metadata.LOCAL_TAG
        self.assertIn("冲突", self.details()["error"])

    def test_unmarked_collection_requires_local_confirmation(self):
        self.set_dimensions(1024)
        self.schema["description"] = ""
        self.assertEqual(self.details()["metadata"], "unmarked")
        self.assertEqual(self.recall().status_code, 422)
        self.assertEqual(self.client.put(self.route, json={"confirm": "book"}).status_code, 403)
        self.assertEqual(
            self.client.put(self.route, json={"confirm": "wrong"}, headers=self.headers).status_code, 422
        )
        self.db.alter_collection_properties.assert_not_called()
        self.complete()
        self.assertEqual(self.details()["embedding"]["provider"], "local")
        self.assertEqual(self.recall().status_code, 200)
        self.assertFalse(self.calls)

    def complete(self):
        def write(name, properties):
            self.schema["properties"] = properties

        self.db.alter_collection_properties.side_effect = write
        before = self.schema["description"]
        for code in [200, 422]:
            response = self.client.put(self.route, json={"confirm": "book"}, headers=self.headers)
            self.assertEqual(response.status_code, code, response.text)
        self.assertEqual(self.schema["description"], before)
        self.assertEqual(self.details()["metadata"], "v2")
        self.db.alter_collection_properties.assert_called_once()
        self.db.upsert.assert_not_called()
        self.db.drop_collection.assert_not_called()

    def test_failed_completion_is_not_reported_as_success(self):
        self.set_dimensions(1024)
        self.schema["description"] = metadata.LOCAL_TAG
        response = self.client.put(self.route, json={"confirm": "book"}, headers=self.headers)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.details()["metadata"], "legacy_local")
        self.assertEqual(self.recall().status_code, 200)
        self.db.drop_collection.assert_not_called()
