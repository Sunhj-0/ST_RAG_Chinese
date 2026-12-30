import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from base.config import Settings
from model_settings import default_index_mode, model_status

SERVICES = """[embedding_service:shop]
base_url = https://workspace.example.com/compatible-mode/v1
env_key = ST_RAG_TEST_SHOP
models = previous-v3, previous-v2

[embedding_service:other]
base_url = https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1
"""


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copyfile(Path(__file__).resolve().parents[1] / "config.ini", self.root / "config.ini")
        self.enterContext(patch.dict(os.environ, AliApiKey="", ST_RAG_TEST_SHOP="environment-token"))
        self.cfg = Settings(self.root)
        self.cfg.local_path.parent.mkdir()
        self.cfg.local_path.write_text(SERVICES, encoding="utf8")
        self.cfg.reload()

    def test_service_selection_and_legacy_candidates(self):
        self.assertIsNone(self.cfg.EMBEDDING_API)
        self.assertEqual(self.cfg.EMBEDDING_SERVICE, "default")
        native = self.cfg.embedding_api("shop", "dashscope", "custom-v3")
        self.assertEqual(native.key, "environment-token")
        self.assertEqual(native.model, "custom-v3")
        self.assertEqual(
            native.url,
            "https://workspace.example.com/api/v1/services/embeddings/text-embedding/text-embedding",
        )
        self.cfg.update(
            {
                "model": {
                    "embedding_service": "shop",
                    "embedding_provider": "api",
                    "embedding_model": "latest",
                    "embedding_models": "old",
                    "embedding_local_revision": "2026.1-zh_v1",
                }
            }
        )
        self.assertEqual(self.cfg.EMBEDDING_LOCAL_REVISION, "2026.1-zh_v1")
        self.assertEqual(self.cfg.EMBEDDING_API.model, "latest")
        self.assertEqual(
            self.cfg.EMBEDDING_API.url, "https://workspace.example.com/compatible-mode/v1/embeddings"
        )
        self.assertEqual(self.cfg.HYBRID_MODE, "dense_sparse")
        self.assertEqual(default_index_mode(self.cfg), "dense_bm25")
        self.assertEqual(model_status(self.cfg)["embedding_host"], "workspace.example.com")
        candidates = {
            (service, api.provider, api.model) for service, api in Settings(self.root).embedding_candidates()
        }
        for protocol in ("api", "dashscope"):
            self.assertIn(("shop", protocol, "previous-v3"), candidates)
            self.assertIn(("shop", protocol, "previous-v2"), candidates)
            self.assertIn(("default", protocol, "old"), candidates)
            self.assertIn(("default", protocol, "latest"), candidates)
            self.assertIn(("other", protocol, "text-embedding-v4"), candidates)
            self.assertNotIn(("other", protocol, "old"), candidates)

    def test_separate_credentials_and_host_binding(self):
        self.cfg.save_key("shared", "default-token")
        self.cfg.save_key("embedding", "shop-token", service="shop")
        self.assertIsNone(self.cfg.embedding_api("other", "api", "m").key)
        self.cfg.save_key("embedding", "other-token", service="other")
        status = model_status(self.cfg)
        self.assertFalse(status["saved_keys"]["embedding"])
        self.assertTrue(status["embedding_services"]["shop"]["saved_key"])
        for value in (self.cfg.read(), status, self.cfg.embedding_candidates()):
            self.assertNotIn("-token", repr(value))
        cfg = Settings(self.root)
        self.assertEqual(cfg.embedding_api("default", "api", "m").key, "default-token")
        self.assertEqual(cfg.embedding_api("other", "api", "m").key, "other-token")
        self.assertEqual(cfg.embedding_api("shop", "dashscope", "m").key, "shop-token")
        cfg.local_path.write_text(SERVICES.replace("workspace", "changed"), encoding="utf8")
        cfg.reload()
        self.assertIsNone(cfg.embedding_api("shop", "api", "m").key)
        cfg.save_key("embedding", None, service="shop")
        self.assertEqual(cfg.embedding_api("shop", "api", "m").key, "environment-token")
        self.assertEqual(cfg.embedding_api("other", "api", "m").key, "other-token")

    def test_reject_untrusted_options(self):
        for service, scope in [("shop", "shared"), ("shop", "rerank"), ("unknown", "embedding")]:
            with self.assertRaises(ValueError):
                self.cfg.save_key(scope, "bad-token", service=service)
        self.assertFalse(self.cfg.secret_path.exists())
        for service, protocol in [("unknown", "api"), ("shop", "local")]:
            with self.assertRaises(ValueError):
                self.cfg.embedding_api(service, protocol, "model")
        for changes in [
            {"embedding_service": "unknown"},
            {"embedding_local_revision": "a" * 129},
            {"embedding_local_revision": "folder/name"},
        ]:
            with self.assertRaises(ValueError):
                self.cfg.update({"model": changes})
        self.assertEqual(self.cfg.local_path.read_text(encoding="utf8"), SERVICES)
        for invalid in [
            SERVICES.replace(":shop]", ":default]"),
            SERVICES.replace(":shop]", ":bad id]"),
            SERVICES.replace("https://workspace", "https://user:key@workspace"),
            SERVICES.replace("env_key", "api_key"),
        ]:
            self.cfg.local_path.write_text(invalid, encoding="utf8")
            with self.assertRaises(ValueError):
                self.cfg.reload()
            self.assertEqual(self.cfg.embedding_api("shop", "api", "m").key, "environment-token")

    def test_http_service_credentials_and_default_selection(self):
        self.enterContext(patch.object(main, "Config", self.cfg))
        client = self.enterContext(
            TestClient(main.app, base_url="http://127.0.0.1:8001", client=("127.0.0.1", 50000))
        )
        headers = {"X-ST-RAG": "models", "Origin": "http://localhost:8000"}
        path = "/api/model-keys/embedding?service=shop"
        self.assertEqual(client.put(path, content="test-token").status_code, 403)
        response = client.put(path, content="test-token", headers=headers)
        self.assertEqual(response.status_code, 200)
        info = response.json()["models"]
        self.assertTrue(info["embedding_services"]["shop"]["saved_key"])
        self.assertEqual(info["embedding_service"], "default")
        self.assertNotIn("test-token", response.text)
        options = {
            "embedding_provider": "api",
            "embedding_service": "shop",
            "embedding_model": "new-model",
            "embedding_dimensions": 2048,
            "rerank_provider": "local",
            "rerank_model": "qwen3-rerank",
        }
        response = client.put("/api/models", json=options, headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["models"]["embedding_service"], "shop")
        self.assertEqual(self.cfg.EMBEDDING_API.key, "test-token")
        self.assertNotIn("test-token", response.text)
        invalid = options | {"embedding_service": "unknown"}
        self.assertEqual(client.put("/api/models", json=invalid, headers=headers).status_code, 422)
        self.assertEqual(self.cfg.EMBEDDING_SERVICE, "shop")
        self.assertEqual(client.delete(path, headers=headers).status_code, 200)
        self.assertEqual(self.cfg.EMBEDDING_API.key, "environment-token")
