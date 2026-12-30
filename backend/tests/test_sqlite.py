"""不依赖 Docker、模型权重、网络或用户数据的存储回归。"""

import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main
from base.config import Settings
from rag.core import embedding_provider, process_documents, sqlite_store, vector_store
from rag.core.sqlite_store import SQLiteStore, collection_path


class SQLiteTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="测试 SQLite ")))
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), self.root / "config.ini")
        self.cfg = cfg = Settings(self.root)
        cfg.update({"retrieval": {"dense_index": "FLAT", "rerank_enabled": False, "candidate_m": 3}})
        for module in (main, vector_store, embedding_provider, process_documents):
            self.enterContext(patch.object(module, "Config", cfg))
        self.enterContext(patch.object(main, "job", main.job.copy()))
        self.db = self.enterContext(
            patch.object(vector_store, "MilvusClient", side_effect=AssertionError("不应连接 Milvus"))
        )
        self.encoder = self.enterContext(patch.object(vector_store, "get_embeddings"))
        model = self.encoder.return_value
        model.dim = {"dense": 2}
        model.encode_documents.side_effect = lambda texts: {
            "dense": [[1, 0] if "湖边" in t else [0, 1] for t in texts],
            "sparse": [{1: 0.9, 2: 0.2} if "湖边" in t else {3: 1.0} for t in texts],
        }
        model.encode_queries.return_value = {"dense": [[1, 0]], "sparse": [{1: 1.0, 3: 0.01}]}
        self.docs = [
            Document(page_content=t, metadata={"parent_content": t, "parent_id": str(i), "progress": i / 2})
            for i, t in enumerate(("星期三约好在湖边散步", "山顶日出", "湖边小屋"))
        ]
        self.client = self.enterContext(TestClient(main.app, client=("127.0.0.1", 50000)))
        threads = faiss.omp_get_max_threads()
        self.addCleanup(faiss.omp_set_num_threads, threads)
        faiss.omp_set_num_threads(1)

    def write(self, name="book", mode="dense_bm25"):
        with closing(SQLiteStore(self.cfg, name, create=True, mode=mode)) as store:
            store.add_documents(self.docs)
            store.flush()

    def test_modes_filters_reopen_and_rebuild(self):
        for index in ("FLAT", "HNSW", "IVF_FLAT"):
            self.cfg.update({"retrieval": {"dense_index": index}})
            for kind in ("bm25", "sparse"):
                name = f"{index}_{kind}"
                self.write(name, "dense_" + kind)
                with closing(SQLiteStore(self.cfg, name, create=True, update=True)) as store:
                    store.add_documents(self.docs)
                    store.flush()
                    with store.client:
                        store.client.execute("UPDATE cache SET payload=x'00'")
                for mode in ("dense", kind, "dense_" + kind):
                    with (
                        self.subTest(index=index, mode=mode),
                        closing(SQLiteStore(self.cfg, name, mode=mode)) as store,
                    ):
                        docs = store.hybrid_search_with_rerank("湖边", progress_min=1, progress_max=1)
                        self.assertEqual([d.page_content for d in docs], ["湖边小屋"])
                        self.assertEqual(
                            store.hybrid_search_with_rerank("湖边", progress_min=0.3, progress_max=0.4), []
                        )
                        self.assertEqual(store.index, index)
                self.assertEqual(sqlite_store.catalog(self.cfg)["details"][name]["rows"], 3)
        self.assertEqual(len(list((self.root / "data/sqlite").iterdir())), 6)
        self.db.assert_not_called()

    def test_narrow_ivf_and_no_duplicate_parent(self):
        self.cfg.update(
            {"retrieval": {"dense_index": "IVF_FLAT", "nprobe": 1, "retrieval_k": 5, "candidate_m": 5}}
        )
        self.write()
        with closing(SQLiteStore(self.cfg, "book", create=True, update=True, mode="dense")) as store:
            rng = np.random.default_rng(7)
            store.write_rows(
                [
                    {
                        "dense_vector": v,
                        "id": str(i),
                        "parent_id": str(100 + i),
                        "parent_content": "内容",
                        "timestamp": "now",
                        "text": "甲",
                        "source": "book",
                        "progress": i / 1000,
                    }
                    for i, v in enumerate(rng.normal(size=(220, 2)))
                ]
            )
            store.flush()
            hits = store.hybrid_search_with_rerank("湖边", progress_min=0.1, progress_max=0.104)
            self.assertEqual(len(hits), 5)
            self.assertTrue(all(0.1 <= h.metadata["progress"] <= 0.104 for h in hits))

    def test_chat_compaction_keeps_dense_and_sparse_ids_in_sync(self):
        from rag.core import migration

        identity = "a" * 64
        name = "chat_" + identity
        for i, doc in enumerate(self.docs):
            doc.metadata.pop("progress")
            doc.metadata.update(start_floor=i * 2, end_floor=i * 2 + 1, duplicate_id=f"c{i}")
        with closing(
            SQLiteStore(self.cfg, name, create=True, mode="dense_sparse", chat_id=identity)
        ) as store:
            store.add_documents(self.docs)
            store.flush()
            store.delete_chat_rows(["c0", "missing"])
            self.assertEqual(store.chat_rows(), {"c1": "1", "c2": "2"})
            self.assertEqual(store.client.execute("SELECT count(*) FROM cache").fetchone()[0], 0)
            rows = list(store.export_rows())
            self.assertEqual(rows[0]["id"], "c2")
            self.assertNotIn("progress", rows[0])
            self.assertNotEqual(migration._digest(rows[0]), migration._digest(rows[0] | {"end_floor": 8}))

        path = collection_path(self.cfg, name)
        before = path.read_bytes()
        for mode in ("dense", "sparse", "dense_sparse"):
            with closing(SQLiteStore(self.cfg, name, mode=mode, chat_id=identity)) as reader:
                result = reader.hybrid_search_with_rerank("湖边")
                self.assertEqual(result[0].page_content, "湖边小屋")
                self.assertEqual(result[0].metadata["start_floor"], 4)
                self.assertEqual(result[0].metadata["end_floor"], 5)
                with self.assertRaises(ValueError):
                    reader.delete_chat_rows(["c1"])
        for wrong in (None, "b" * 64):
            with self.assertRaisesRegex(ValueError, "聊天标识"):
                SQLiteStore(self.cfg, name, chat_id=wrong, create=True, update=True)
        self.assertEqual(path.read_bytes(), before)

    def test_bm25_no_model_and_update_rollback(self):
        self.write()
        self.encoder.reset_mock()
        with closing(SQLiteStore(self.cfg, "book", mode="bm25")) as store:
            self.assertEqual(len(store.hybrid_search_with_rerank("湖边")), 2)
            self.assertEqual(store.hybrid_search_with_rerank("？"), [])
            self.encoder.assert_not_called()
        with closing(SQLiteStore(self.cfg, "book", create=True, update=True)) as store:
            old = next(store.export_rows())
            with self.assertRaises(ValueError):
                store.write_rows([old | {"text": "覆盖"}, old | {"dense_vector": [1]}])
            self.assertEqual(next(store.export_rows())["text"], old["text"])
            store.write_rows([old | {"text": "北京"}])
        with closing(SQLiteStore(self.cfg, "book", mode="bm25")) as store:
            self.assertEqual(len(store.hybrid_search_with_rerank("湖边")), 1)
            self.assertEqual(len(store.hybrid_search_with_rerank("北京")), 1)

    def test_selection_preview_delete_and_offline(self):
        with patch("main.socket.create_connection", side_effect=OSError):
            self.assertFalse(self.client.get("/api/storage").json()["milvus"])
        data = {"storage": "sqlite", "collection": "book", "mode": "dense_bm25"}

        def submit(options):
            return self.client.post(
                "/api/index/selected",
                headers={"X-ST-RAG": "index"},
                files=[("options", (None, json.dumps(options))), ("files", ("a.txt", "湖边晚风"))],
            )

        self.assertEqual(submit(data).status_code, 202)
        self.assertEqual(main.job["state"], "success", main.job)
        self.assertEqual(submit(data).status_code, 409)
        self.assertEqual(submit(data | {"confirm_update": "book"}).status_code, 202)
        self.assertEqual(main.job["state"], "success", main.job)
        self.assertEqual(self.client.get("/api/collections?storage=sqlite").json()["names"], ["book"])
        body = {"storage": "sqlite", "collection": "book"}
        p = self.client.post("/api/progress-preview", json=body).json()
        self.assertEqual(p["left"], {"text": "湖边晚风", "progress": 0})
        self.assertEqual(p["left"], p["right"])
        self.assertEqual(
            self.client.post("/api/recall", json=body | {"query": "湖边"}).json()["items"][0]["text"],
            "湖边晚风",
        )
        url = "/api/collections/book?storage=sqlite&confirm="
        self.assertEqual(self.client.delete(url + "other").status_code, 422)
        self.assertEqual(self.client.delete(url + "book").status_code, 200)
        self.assertFalse(collection_path(self.cfg, "book").exists())
        self.db.assert_not_called()

    def test_files_and_model_binding(self):
        for name in ("book", "Book", "con", "x" * 255):
            self.write(name)
        self.assertEqual(len(sqlite_store.catalog(self.cfg)["names"]), 4)
        with self.assertRaises(ValueError):
            collection_path(self.cfg, "../wrong")
        foreign = collection_path(self.cfg, "foreign")
        foreign.write_bytes(b"unrelated")
        with self.assertRaises(sqlite3.DatabaseError):
            sqlite_store.drop(self.cfg, "foreign")
        self.assertEqual(foreign.read_bytes(), b"unrelated")
        self.encoder.return_value.dim = {"dense": 3}
        with self.assertRaisesRegex(ValueError, "维度"):
            SQLiteStore(self.cfg, "book", create=True, update=True)

    def test_sparse_drop_and_parent_progress(self):
        self.docs[2].metadata.update(self.docs[0].metadata | {"progress": 1.0})
        self.write(mode="dense_sparse")
        self.cfg.update({"retrieval": {"sparse_drop_ratio": 0.5}})
        with closing(SQLiteStore(self.cfg, "book", mode="sparse")) as store:
            docs = store.hybrid_search_with_rerank("湖边")
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["progress"], 1.0)

    def test_metadata_mismatch_and_empty_collection(self):
        with closing(SQLiteStore(self.cfg, "empty", create=True, mode="dense_sparse")) as store:
            store.flush()
            self.assertEqual(store.hybrid_search_with_rerank("空库"), [])
            with store.client:
                store.client.execute("UPDATE collection SET dim=3")
        self.encoder.reset_mock()
        with self.assertRaisesRegex(ValueError, "维度"):
            SQLiteStore(self.cfg, "empty", create=True, update=True)
        self.encoder.assert_not_called()

    def test_copy_failure_preserves_source_and_never_overwrites(self):
        from rag.core import migration

        self.write()
        body = {"storage": "sqlite", "collection": "book", "target": "b", "confirm": "book"}
        path = "/api/collections/copy"
        headers = {"X-ST-RAG": "index"}
        self.assertEqual(self.client.post(path, json=body).status_code, 422)
        self.assertEqual(
            self.client.post(path, headers=headers, json=body | {"confirm": "x"}).status_code, 422
        )
        with (
            patch("main.database_client") as connection,
            patch.object(migration, "database_client", connection),
            patch.object(main, "logger"),
        ):
            db = connection.return_value
            db.list_collections.return_value = []
            db.has_collection.side_effect = [False, True]
            db.insert.side_effect = RuntimeError("插入中断")
            with patch.object(migration, "create_milvus_collection") as create:
                self.assertEqual(self.client.post(path, headers=headers, json=body).status_code, 202)
            self.assertEqual(main.job["state"], "error")
            stage = create.call_args.args[1]
            self.assertTrue(stage.startswith("strag_copy_"))
            db.drop_collection.assert_called_once_with(stage)
            db.rename_collection.assert_not_called()
            self.assertFalse(main.operation.locked())
            self.assertEqual(sqlite_store.catalog(self.cfg)["details"]["book"]["rows"], 3)
            db.list_collections.return_value = ["b"]
            body.update(storage="milvus", collection="b", confirm="b", target="book")
            self.assertEqual(self.client.post(path, headers=headers, json=body).status_code, 409)
            body.update(target="other")
            with closing(SQLiteStore(self.cfg, "book", export=True)) as source:
                spec = (source.index, source.metadata, True)
            with (
                patch.object(migration, "_spec", return_value=spec),
                patch.object(migration, "_milvus_rows", return_value=iter(())),
                patch.object(migration, "_copy", side_effect=ValueError("损坏")),
            ):
                self.assertEqual(self.client.post(path, headers=headers, json=body).status_code, 202)
            self.assertEqual(main.job["state"], "error")
            self.assertEqual(
                list(sqlite_store.folder(self.cfg).iterdir()), [collection_path(self.cfg, "book")]
            )
            self.assertFalse(main.operation.locked())

    def test_weights_and_independent_route_limits(self):
        self.write(mode="dense_sparse")
        self.encoder.return_value.encode_queries.return_value = {"dense": [[0, 1]], "sparse": [{1: 1.0}]}
        for dense, expected in [(0.9, "山顶日出"), (0.1, "星期三约好在湖边散步")]:
            self.cfg.update(
                {
                    "retrieval": {
                        "dense_k": 1,
                        "sparse_k": 1,
                        "dense_weight": dense,
                        "sparse_weight": 1 - dense,
                    }
                }
            )
            with closing(SQLiteStore(self.cfg, "book", mode="dense_sparse")) as store:
                hits = store.hybrid_search_with_rerank("湖边")
                self.assertEqual(len(hits), 2)
                self.assertEqual(hits[0].page_content, expected)
