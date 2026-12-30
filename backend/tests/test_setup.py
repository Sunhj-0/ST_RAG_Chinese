import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import launcher
import main
from base.config import Settings

OPTIONS = {
    "embedding_provider": "api",
    "embedding_model": "text-embedding-v4",
    "embedding_dimensions": 1024,
    "rerank_provider": "api",
    "rerank_model": "qwen3-rerank",
}


class SetupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), self.root / "config.ini")
        self.enterContext(patch.dict(os.environ, AliApiKey=""))
        self.cfg = Settings(self.root)
        self.enterContext(patch.object(main, "Config", self.cfg))
        self.client = self.enterContext(
            TestClient(main.app, base_url="http://127.0.0.1:8001", client=("127.0.0.1", 50000))
        )
        self.headers = {"X-ST-RAG": "models", "Origin": "http://localhost:8000"}

    def test_save_rotate_remove(self):
        path = "/api/model-keys/shared"
        save = self.client.put(path, headers=self.headers, content="personal-key")
        self.assertEqual(save.status_code, 200)
        self.assertTrue(save.json()["models"]["saved_keys"]["shared"])
        self.assertNotIn("personal-key", save.text)
        self.cfg.update({"retrieval": {"hybrid_mode": "dense_sparse"}})
        updated = self.client.put("/api/models", headers=self.headers, json=OPTIONS)
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["retrieval"]["hybrid_mode"], "dense_sparse")
        self.assertEqual(updated.json()["models"]["index_mode"], "dense_bm25")
        self.assertNotIn("personal-key", self.cfg.local_path.read_text(encoding="utf8"))
        self.assertNotIn("personal-key", updated.text)
        self.assertEqual(self.cfg.EMBEDDING_API.key, "personal-key")
        self.assertEqual(Settings(self.root).RERANK_API.key, "personal-key")
        self.client.put(path, headers=self.headers, content="replacement")
        self.client.put("/api/model-keys/rerank", headers=self.headers, content="special")
        self.assertEqual(self.cfg.RERANK_API.key, "special")
        self.assertEqual(self.cfg.EMBEDDING_API.key, "replacement")
        self.assertEqual(self.client.delete(path, headers=self.headers).status_code, 200)
        self.assertFalse(Settings(self.root).EMBEDDING_API.key)
        self.assertEqual(self.cfg.RERANK_API.key, "special")
        self.assertNotIn("replacement", self.cfg.secret_path.read_text(encoding="utf8"))

    def test_reject_key_echo_and_remote_editing(self):
        path = "/api/model-keys/shared"
        for headers in [
            {},
            self.headers | {"Origin": "https://other.example"},
            self.headers | {"Host": "other.example"},
        ]:
            self.assertEqual(self.client.put(path, headers=headers, content="hidden").status_code, 403)
            self.assertEqual(self.client.put("/api/models", headers=headers, json=OPTIONS).status_code, 403)
        for value in ["", "hidden space", "hidden\nnew", "hidden" * 400]:
            reply = self.client.put(path, headers=self.headers, content=value)
            self.assertEqual(reply.status_code, 422)
            self.assertNotIn("hidden", reply.text)
        with main.operation:
            self.assertEqual(self.client.put(path, headers=self.headers, content="hidden").status_code, 409)
        self.assertFalse(self.cfg.secret_path.exists())
        invalid = OPTIONS | {"embedding_base_url": "https://example.org"}
        self.assertEqual(self.client.put("/api/models", headers=self.headers, json=invalid).status_code, 422)

    def test_keys_bound_to_origin(self):
        self.cfg.update({"model": OPTIONS | {"dashscope_api_key": "legacy"}})
        self.cfg.save_key("shared", "original")
        self.cfg.save_key("embedding", "special")
        self.cfg.update({"model": {"embedding_base_url": "https://other.example/v1"}})
        self.assertFalse(self.cfg.EMBEDDING_API.key)
        self.assertFalse(self.cfg.RERANK_API.key)
        self.assertFalse(main.settings()["models"]["shared_key_allowed"])
        reply = self.client.put("/api/model-keys/shared", headers=self.headers, content="new")
        self.assertEqual(reply.status_code, 422)
        self.cfg.save_key("embedding", "new")
        self.assertEqual(self.cfg.EMBEDDING_API.key, "new")
        self.cfg.update({"model": {"rerank_url": "https://other.example/reranks"}})
        self.assertFalse(self.cfg.RERANK_API.key)
        self.cfg.save_key("shared", None)
        self.assertFalse(self.cfg.RERANK_API.key)
        self.cfg.save_key("shared", "other")
        self.assertEqual(self.cfg.RERANK_API.key, "other")

    def test_private_directory_and_missing_dependencies(self):
        public = self.root / "public/scripts/extensions/third-party/backend"
        public.mkdir(parents=True)
        shutil.copyfile(self.root / "config.ini", public / "config.ini")
        unsafe = Settings(public)
        with self.assertRaisesRegex(ValueError, "public"):
            unsafe.save_key("shared", "hidden")
        self.assertFalse(unsafe.secret_path.exists())
        folder = Path(self.cfg.EMBEDDING_MODEL_PATH)
        folder.mkdir(parents=True)
        (folder / "sparse_linear.pt").touch()
        Path(self.cfg.RERANK_MODEL_PATH).mkdir(parents=True)
        with patch("model_settings.find_spec", return_value=None):
            status = self.client.get("/api/config").json()
            self.assertFalse(status["models"]["embedding_available"])
            self.assertFalse(status["rerank_available"])

    def test_frontend_only_install(self):
        extensions = self.root / "public/scripts/extensions"
        extensions.mkdir(parents=True)
        launcher.install_extension(self.root)
        dest = extensions / "third-party/ST_RAG_Chinese"
        self.assertEqual({p.name for p in dest.iterdir()}, {"frontend", "manifest.json"})
        self.assertTrue((dest / "frontend/models.js").is_file())
        launcher.install_extension(self.root)
        manifest = dest / "manifest.json"
        manifest.write_text("用户内容", encoding="utf8")
        with self.assertRaises(ValueError):
            launcher.install_extension(self.root)
        self.assertEqual(manifest.read_text(encoding="utf8"), "用户内容")

    @patch("launcher.MilvusClient")
    @patch("launcher.subprocess.run")
    @patch("launcher.socket.create_connection", side_effect=OSError)
    def test_first_launch(self, connect, run, client):
        db = client.return_value
        db.list_databases.return_value = ["default"]
        launcher.prepare_database(self.cfg)
        run.assert_not_called()
        client.assert_not_called()
        self.assertTrue((self.root / "data/sqlite").is_dir())
        launcher.prepare_database(self.cfg, start_milvus=True)
        self.assertIn("--no-recreate", run.call_args.args[0])
        db.create_database.assert_called_once_with("strag", timeout=10)
        db.reset_mock()
        connect.side_effect = None
        connect.return_value = Mock()
        connect.return_value.__enter__ = Mock()
        connect.return_value.__exit__ = Mock(return_value=False)
        db.list_databases.return_value = ["strag"]
        launcher.prepare_database(self.cfg)
        run.assert_called_once()
        db.create_database.assert_not_called()
