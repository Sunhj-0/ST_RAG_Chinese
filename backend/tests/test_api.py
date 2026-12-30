import json
import os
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
        self.load_store = self.enterContext(patch.object(main, "get_vector_store"))
        self.enterContext(patch("rag.core.ingestion.get_vector_store", self.load_store))
        self.store = self.load_store.return_value
        self.db = self.enterContext(patch.object(main, "database_client")).return_value
        self.db.list_collections.return_value = []
        self.client = self.enterContext(TestClient(main.app, client=("127.0.0.1", 50000)))

    def test_client_ip_allowlist(self):
        def check(address, expected):
            with self.subTest(address=address), TestClient(main.app, client=(address, 50001)) as client:
                response = client.get("/api/config", headers={"X-Forwarded-For": "127.0.0.1"})
                self.assertEqual(response.status_code, expected)
                preflight = client.options(
                    "/api/config",
                    headers={
                        "Origin": "http://localhost",
                        "Access-Control-Request-Method": "PUT",
                    },
                )
                self.assertEqual(preflight.status_code, expected)

        check("::1", 200)
        check("192.168.31.61", 403)
        self.config.update({"app": {"allowed_clients": "192.168.31.0/24 10.0.0.7"}})
        check("127.0.0.1", 200)
        check("192.168.31.61", 200)
        check("192.168.32.1", 403)
        check("10.0.0.7", 200)
        check("10.0.0.8", 403)

    def test_config(self):
        config = self.client.get("/api/config").json()
        self.assertEqual(
            set(config), {"retrieval", "device", "rerank_available", "models", "storage_types", "chat_memory"}
        )
        self.assertEqual(config["models"]["embedding_provider"], "local")
        options = dict(config["retrieval"], retrieval_k=8, dense_weight=0.4, nprobe=12)
        self.assertEqual(self.client.put("/api/config", json=options).status_code, 200)
        self.assertEqual(Settings(self.config.root).RETRIEVAL_K, 8)
        for bad in [
            {"dense_weight": 0, "sparse_weight": 0},
            {"nprobe": 129},
            {"candidate_m": 9},
            {"chunk_overlap": 300},
            {"password": "test"},
            {"sparse_drop_ratio": 1},
            {"rerank_enabled": True},
        ]:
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
        for invalid in ({}, {"collection": ""}, {"source": "memory"}):
            self.assertEqual(recall(query="唐三", **invalid).status_code, 422)
        with patch.object(main, "get_vector_store", return_value=self.store) as load:
            self.assertEqual(
                recall(query="唐三", collection="book").json(),
                {"items": [{"text": "片段", "source": "book", "progress": None}]},
            )
            load.assert_called_once_with("book", storage="milvus", create=False)
            search.assert_called_once_with("唐三", progress_min=0, progress_max=1)
            search.return_value[0].metadata["progress"] = 0.007
            self.assertEqual(recall(query="唐三", collection="book").json()["items"][0]["progress"], 0.007)

    def test_progress_preview(self):
        def preview(lo, hi):
            return self.client.post(
                "/api/progress-preview",
                json={
                    "collection": "book",
                    "progress_min": lo,
                    "progress_max": hi,
                },
            )

        for lo, hi in [(-1, 1), (0, 1.1), (0.8, 0.2)]:
            self.assertEqual(preview(lo, hi).status_code, 422)
        schema = self.db.describe_collection.return_value = {"fields": []}
        self.assertEqual(preview(0, 1).status_code, 422)
        schema["fields"] = [{"name": k} for k in ("id", "progress", "text", "parent_id", "parent_content")]
        iterator = self.db.query_iterator.return_value
        left = {"id": "a", "progress": 0.2}
        right = {"id": "b", "progress": 0.78}
        iterator.next.side_effect = [[{"id": "z", "progress": 0.5}], [right, left], []]
        self.db.get.return_value = [dict(right, text="右"), dict(left, text="左")]
        self.assertEqual(
            preview(0.2, 0.8).json(),
            {
                "left": {"progress": 0.2, "text": "左"},
                "right": {"progress": 0.78, "text": "右"},
            },
        )
        self.assertEqual(
            self.db.query_iterator.call_args.kwargs["filter"], "progress >= 0.2 and progress <= 0.8"
        )
        iterator.close.assert_called_once()
        iterator.next.side_effect = [[left], [], []]
        result = preview(0.2, 0.2).json()
        self.assertEqual(result["left"], result["right"])
        self.assertEqual(self.db.get.call_args.kwargs["ids"], ["a"])
        self.assertEqual(preview(0.9, 1).json(), {"left": None, "right": None})
        self.assertEqual(self.db.get.call_count, 2)

    def test_update_requires_target_confirmation(self):
        self.assertEqual(self.client.post("/api/index", json={}).status_code, 422)
        self.db.list_collections.return_value = ["book"]
        for data in (
            {"collection": "book"},
            {"collection": "book", "confirm_update": "another"},
            {"collection": "missing", "confirm_update": "missing"},
        ):
            self.assertEqual(self.client.post("/api/index", json=data).status_code, 409)
            self.assertFalse(main.operation.locked())
        self.store.add_documents.assert_not_called()

    def test_update_validates_before_semantic_split(self):
        self.db.list_collections.return_value = ["book"]
        self.config.update({"retrieval": {"chunk_strategy": "semantic"}})
        self.load_store.side_effect = ValueError("模型不匹配")
        with patch.object(process_documents, "process_documents") as process, patch.object(main, "logger"):
            self.client.post("/api/index", json={"collection": "book", "confirm_update": "book"})
            self.assertEqual(self.client.get("/api/index").json()["message"], "模型不匹配")
            process.assert_not_called()
            self.assertFalse(main.operation.locked())

    def selected(self, documents=(), uploads=(), **options):
        # 与浏览器 FormData 一样，只有后端文档时也使用 multipart。
        payload = json.dumps({"collection": "book", "documents": documents, **options})
        return self.client.post(
            "/api/index/selected",
            headers={"X-ST-RAG": "index"},
            files=[("options", (None, payload)), *uploads],
        )

    def test_mixed_selection_isolated_and_stable(self):
        folder = Path(self.config.DATA_DIR)
        (folder / "子目录").mkdir(parents=True)
        original = folder / "子目录/文档.TXT"
        original.write_text("后端原件", encoding="utf8")
        (folder / "文档.TXT").write_text("未选中", encoding="utf8")
        (folder / "跳过.bin").touch()
        self.assertEqual(self.client.get("/api/documents").json()["files"], ["文档.TXT", "子目录/文档.TXT"])
        temporary = main.staging_root(self.config)
        other = temporary / "unrelated"
        other.mkdir(parents=True)
        ids = []

        def write(batch):
            self.assertEqual([d.page_content for d in batch], ["后端原件", "资料库", "本机甲", "本机乙"])
            self.assertEqual(batch[0].metadata["file_path"], str(original))
            self.assertEqual(len(list(temporary.glob("*/*"))), 4)
            ids.append([d.metadata["parent_id"] for d in batch])
            self.store.parent_ids.return_value = [
                {"id": vector_store.document_id(d), "parent_id": d.metadata["parent_id"]} for d in batch
            ]

        self.store.add_documents.side_effect = write
        uploads = [
            ("files", ("文档.TXT", "本机甲")),
            ("files", ("文档.TXT", "本机乙")),
            ("attachments", ("文档.TXT", "资料库")),
        ]
        for options in [{}, {"confirm_update": "book"}]:
            self.assertEqual(self.selected(["子目录/文档.TXT"], uploads, **options).status_code, 202)
            self.assertEqual(self.client.get("/api/index").json()["state"], "success")
            self.assertEqual(list(temporary.iterdir()), [other])
            self.assertEqual(original.read_text(encoding="utf8"), "后端原件")
            self.db.list_collections.return_value = ["book"]
        self.assertEqual(len(set(ids[0])), 4)
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(self.selected(["文档.TXT"]).status_code, 409)
        self.assertFalse(main.operation.locked())

    def test_invalid_selection_and_cleanup(self):
        folder = Path(self.config.DATA_DIR)
        folder.mkdir(parents=True)
        original = folder / "a.txt"
        original.write_text("保留", encoding="utf8")
        temporary = main.staging_root(self.config)
        for paths in [[], ["a.txt", "a.txt"], ["../a.txt"], [str(original)], ["a.txt", "missing.txt"]]:
            self.assertEqual(self.selected(paths).status_code, 422)
        for field, name in [("files", "../a.txt"), ("files", "a.exe"), ("attachments", "a.pdf")]:
            self.assertEqual(self.selected(["a.txt"], [(field, (name, b"text"))]).status_code, 422)
        self.store.add_documents.assert_not_called()
        self.assertFalse(main.operation.locked())
        self.assertEqual(list(temporary.iterdir()), [])
        with patch.object(main, "logger"), patch.object(process_documents, "logger"):
            for data in [b"", b"new"]:
                self.store.add_documents.side_effect = RuntimeError("写入失败")
                self.assertEqual(self.selected(["a.txt"], [("files", ("b.txt", data))]).status_code, 202)
                self.assertEqual(self.client.get("/api/index").json()["state"], "error")
                self.assertFalse(main.operation.locked())
                self.assertEqual(list(temporary.iterdir()), [])
                self.assertEqual(original.read_text(encoding="utf8"), "保留")

    def test_ingest(self):
        folder = Path(self.config.DATA_DIR)
        folder.mkdir(parents=True)
        for name in ["a.txt", "b.txt"]:
            (folder / name).write_text("相同段落", encoding="utf8")
        rows = {}

        def write(batch):
            for doc in batch:
                key = vector_store.document_id(doc)
                rows[key] = {"id": key, "parent_id": doc.metadata["parent_id"]}

        self.store.add_documents.side_effect = write
        self.store.parent_ids.side_effect = lambda *args, **kwargs: list(rows.values())
        data = {"collection": "book", "mode": "dense_bm25"}
        for update in (False, True):
            if update:
                self.db.list_collections.return_value = ["book"]
                data["confirm_update"] = "book"
            self.assertEqual(self.client.post("/api/index", json=data).status_code, 202)
            self.load_store.assert_called_with(
                "book", storage="milvus", create=True, mode="dense_bm25", update=update
            )
            job = self.client.get("/api/index").json()
            self.assertEqual((job["state"], job["done"], len(rows)), ("success", 2, 2))
        with main.operation:
            self.assertEqual(self.client.post("/api/index", json=data).status_code, 409)
            self.assertEqual(
                self.client.post("/api/recall", json={"query": "测试", "collection": "book"}).status_code, 409
            )
        with patch.object(main, "logger"):
            self.store.parent_ids.side_effect = lambda *args, **kwargs: []
            self.client.post("/api/index", json=data)
            self.assertEqual(self.client.get("/api/index").json()["state"], "error")
        self.assertFalse(main.operation.locked())

    def test_cors(self):
        preflight = self.client.options(
            "/api/index/selected",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-st-rag",
            },
        )
        self.assertEqual(preflight.status_code, 200)
        self.assertIn("x-st-rag", preflight.headers["access-control-allow-headers"].lower())
        # 普通跨站表单没有自定义请求头，不能启动入库。
        response = self.client.post(
            "/api/index/selected",
            data={"options": '{"collection":"book"}'},
            files={"files": ("a.txt", "sample")},
        )
        self.assertEqual(response.status_code, 422)
        self.db.list_collections.assert_not_called()

    def check_origins(self, allowed, denied, env=""):
        # 为每组配置重新构造中间件，避免读取开发机的本地白名单。
        with patch.dict(os.environ, ST_RAG_ORIGINS=env), patch.object(main.app, "middleware_stack", None):
            for origin in allowed + denied:
                with self.subTest(origin=origin):
                    result = self.client.options(
                        "/api/config",
                        headers={
                            "Origin": origin,
                            "Access-Control-Request-Method": "PUT",
                        },
                    )
                    self.assertEqual(result.status_code, 200 if origin in allowed else 400)
                    response = self.client.get("/api/config", headers={"Origin": origin})
                    for reply in (result, response):
                        self.assertEqual(
                            reply.headers.get("access-control-allow-origin"),
                            origin if origin in allowed else None,
                        )

    def test_cors_defaults(self):
        self.check_origins(
            allowed=["http://localhost:8000", "https://127.0.0.1", "http://[::1]:8080"],
            denied=["http://192.168.31.53:8000", "https://example.org", "http://localhost.example.org"],
        )

    def test_cors_configured_origins(self):
        self.config.update({"app": {"cors_origins": "http://raspberrypi:8001 192.168.31.0/24"}})
        self.check_origins(
            allowed=[
                "http://localhost",
                "http://raspberrypi:8001",
                "http://192.168.31.0",
                "http://192.168.31.53:8000",
                "https://192.168.31.255:8443",
                "https://st.local",
                "http://10.0.0.7:9000",
                "https://[fd00::1]",
            ],
            denied=[
                "http://raspberrypi:8000",
                "http://192.168.31.256",
                "http://192.168.32.53:8000",
                "http://192.168.31.53.example.org",
                "http://192.168.31.53@evil.org",
                "http://[192.168.31.53]",
                "http://192.168.31.53:65536",
                "ftp://192.168.31.53",
                "http://10.0.0.8",
                "https://[fd01::1]",
            ],
            env="https://st.local 10.0.0.7 fd00::/64",
        )

    def test_cors_invalid_network(self):
        with (
            patch.dict(os.environ, ST_RAG_ORIGINS="192.168.31.0/33"),
            self.assertRaisesRegex(ValueError, "无效的跨域白名单配置"),
        ):
            main.OriginMiddleware(main.app)

    def test_collection_controls(self):
        self.assertEqual(self.client.get("/api/collections").json()["names"], [])
        self.db.list_collections.return_value = ["other", "book"]
        self.db.get_collection_stats.side_effect = [{"row_count": 12}, RuntimeError("不可读取")]
        self.db.describe_collection.return_value = {"fields": [{"name": "progress"}]}
        self.db.list_indexes.return_value = ["dense_vector"]
        self.db.describe_index.return_value = {"index_type": "HNSW"}
        with patch.object(main, "logger"):
            info = self.client.get("/api/collections").json()
        self.assertEqual(info["database"], "strag")
        self.assertEqual(info["names"], ["book", "other"])
        self.assertEqual(info["indexes"], {"book": "HNSW"})
        book = info["details"]["book"]
        self.assertEqual((book["rows"], book["progress"], book["metadata"]), (12, True, "incompatible"))
        self.assertNotIn("defaults", info)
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
            "问题", progress_min=0.2, progress_max=0.8
        )

    def test_separate_settings(self):
        options = self.client.get("/api/config").json()["retrieval"]
        changed = dict(
            options, hybrid_mode="dense", dense_index="HNSW", parent_chunk_size=900, chunk_strategy="semantic"
        )
        self.assertEqual(self.client.put("/api/config?scope=index", json=changed).status_code, 200)
        self.assertEqual(self.config.HYBRID_MODE, options["hybrid_mode"])
        self.assertEqual(self.config.DENSE_INDEX, "HNSW")
        changed["chunk_strategy"] = "recursive"
        changed["parent_chunk_size"] = 1000
        self.assertEqual(self.client.put("/api/config?scope=search", json=changed).status_code, 200)
        self.assertEqual(self.config.PARENT_CHUNK_SIZE, 900)
        self.assertEqual(self.config.CHUNK_STRATEGY, "semantic")
        changed["chunk_strategy"] = "other"
        self.assertEqual(self.client.put("/api/config?scope=index", json=changed).status_code, 422)
        self.assertEqual(self.config.HYBRID_MODE, "dense")
