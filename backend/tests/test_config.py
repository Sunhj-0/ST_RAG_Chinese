import importlib
import logging
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from base.config import Settings


class SettingsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.default = self.root / "config.ini"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "config.ini", self.default)
        self.cfg = Settings(self.root)

    def test_local_cors_origins(self):
        self.assertEqual(self.cfg.LISTEN_HOST, "127.0.0.1")
        self.assertEqual(self.cfg.ALLOWED_CLIENTS, ())
        self.assertEqual(self.cfg.CORS_ORIGINS, [])
        self.cfg.update({"app": {"cors_origins": "http://raspberrypi:8001 https://st.local"}})
        self.cfg.reload()
        self.assertEqual(self.cfg.CORS_ORIGINS, ["http://raspberrypi:8001", "https://st.local"])

    def test_overlay_reset_and_reload(self):
        original = self.default.read_bytes()
        self.assertFalse(self.cfg.RERANK_ENABLED)
        self.assertFalse(self.cfg.local_path.exists())
        self.cfg.update({"retrieval": {"rerank_enabled": True}})
        self.assertNotIn("retrieval_k", self.cfg.local_path.read_text(encoding="utf8"))
        self.assertTrue(self.cfg.RERANK_ENABLED)
        self.cfg.update({"retrieval": {"rerank_enabled": None}})
        self.assertFalse(self.cfg.RERANK_ENABLED)
        self.cfg.local_path.write_text("[retrieval]\nretrieval_k=8\n", encoding="utf8")
        self.cfg.reload()
        self.assertEqual(self.cfg.RETRIEVAL_K, 8)
        self.assertEqual(self.default.read_bytes(), original)

    def test_prompts_and_invalid_updates(self):
        template = "100% {context}\n# 消息\n{question}"
        self.cfg.update({"prompts": {"rag": template}})
        self.assertEqual(Settings(self.root).PROMPTS["rag"], template)
        old = self.cfg.local_path.read_bytes()
        for changes in (
            {"prompts": {"rag": "{unknown}"}},
            {"retrieval": {"rerank_enabled": "x"}},
            {"app": {"valid_sources": "not_json"}},
            {"log": {"bad": 1}},
        ):
            with self.assertRaises(ValueError):
                self.cfg.update(changes)
            self.assertEqual(self.cfg.local_path.read_bytes(), old)
        self.assertEqual(self.cfg.PROMPTS["rag"], template)

    def test_log_switch(self):
        module = importlib.import_module("base.logger")
        handler = module.ConfiguredHandler()
        self.addCleanup(handler.close)
        record = logging.makeLogRecord({"name": "test", "levelno": 20, "msg": "日志"})
        with patch.object(module, "Config", self.cfg), patch.object(handler.console, "emit") as emit:
            self.cfg.update({"log": {"enabled": False}})
            handler.emit(record)
            emit.assert_not_called()
            self.assertFalse((self.root / "logs").exists())
            self.cfg.update({"log": {"enabled": True}})
            handler.emit(record)
            emit.assert_called_once()
            self.assertTrue(list((self.root / "logs").glob("*.log")))

    def test_invalid_retrieval_settings(self):
        for fields in (
            {"hybrid_mode": "other"},
            {"dense_weight": 0, "sparse_weight": 0},
            {"dense_k": -1},
            {"nprobe": 129},
            {"sparse_drop_ratio": 1},
        ):
            with self.assertRaises(ValueError):
                self.cfg.update({"retrieval": fields})
            self.assertFalse(self.cfg.local_path.exists())

    def test_read_hides_secrets(self):
        snapshot = self.cfg.update({"model": {"dashscope_api_key": "private"}})
        self.assertNotIn("dashscope_api_key", snapshot["model"])
        self.assertNotIn("password", snapshot["mysql"])
        self.assertEqual(self.cfg.DASHSCOPE_API_KEY, "private")

    def test_ignore_obsolete_defaults(self):
        self.cfg.local_path.parent.mkdir(exist_ok=True)
        self.cfg.local_path.write_text(
            "[milvus]\ncollection_name=book\nbm25_collection_name=book\n[app]\nvalid_sources=invalid\n",
            encoding="utf8",
        )
        self.cfg.reload()
        self.assertFalse(hasattr(self.cfg, "MILVUS_COLLECTION"))
        self.assertFalse(hasattr(self.cfg, "VALID_SOURCES"))
        self.cfg.update({"retrieval": {"candidate_m": 2}})
        self.assertNotIn("collection_name", self.cfg.local_path.read_text(encoding="utf8"))
