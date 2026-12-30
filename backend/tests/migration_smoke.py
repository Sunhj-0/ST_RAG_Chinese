"""真实 Milvus 和临时 SQLite 双向复制，不加载模型、不使用外部 API。"""

import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main
from base.config import Settings
from rag.core import migration, vector_store
from rag.core.sqlite_store import SQLiteStore, catalog
from tests.api_smoke import isolated_api


def chat_roundtrip(cfg, name, kind, docs, encoder):
    chat_id = "1" * 64
    for i, doc in enumerate(docs):
        doc.metadata.pop("progress")
        doc.metadata.update(start_floor=2 * i, end_floor=2 * i + 1, duplicate_id=f"child_{i}")
    with closing(SQLiteStore(cfg, name, create=True, mode=kind, chat_id=chat_id)) as writer:
        writer.add_documents(docs)
        writer.flush()
        expected = writer.chat_rows()
    encoder.reset_mock()
    migration.migrate(cfg, "sqlite", name, name, {}.update)
    encoder.assert_not_called()
    with closing(
        vector_store.get_vector_store(name, mode=kind, chat_id=chat_id, create=True, update=True)
    ) as store:
        assert store.chat_rows() == expected
        store.delete_chat_rows(["child_0", "child_31"])
        expected.pop("child_0")
        expected.pop("child_31")
        store.add_documents(
            [
                Document(
                    page_content="湖边",
                    metadata={
                        "parent_id": "new",
                        "parent_content": "湖边",
                        "duplicate_id": "child_new",
                        "start_floor": 160,
                        "end_floor": 163,
                    },
                )
            ]
        )
        expected["child_new"] = "new"
        store.flush()
        assert store.chat_rows() == expected
        hits = store.hybrid_search_with_rerank("湖边")
        assert hits and all(h.metadata["parent_id"] in expected.values() for h in hits)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), root / "config.ini")
        dest = Settings(root)
        encoder.reset_mock()
        migration.migrate(dest, "milvus", name, name, {}.update)
        encoder.assert_not_called()
        assert catalog(dest)["details"][name]["chat_id"] == chat_id
        assert catalog(cfg)["details"][name]["rows"] == len(docs)
        with closing(SQLiteStore(dest, name, chat_id=chat_id, mode=kind)) as reader:
            assert reader.chat_rows() == expected
            row = next(r for r in reader.export_rows() if r["parent_id"] == "new")
            assert (row["start_floor"], row["end_floor"]) == (160, 163) and "progress" not in row
            assert reader.hybrid_search_with_rerank("湖边")
    print("Chat copy round trip passed", kind)


def run(kind, chat=False):
    with isolated_api() as name, TestClient(main.app, client=("127.0.0.1", 50000)) as client:
        cfg = main.Config
        cfg.update(
            {
                "model": {"embedding_provider": "local"},
                "retrieval": {"dense_index": "HNSW", "rerank_enabled": False},
            }
        )
        assert client.get("/api/storage").json()["milvus"]
        docs = [
            Document(
                page_content=f"在湖边散步 {i}",
                metadata={"progress": i / 69, "parent_id": str(i), "parent_content": f"湖边 {i}"},
            )
            for i in range(70)
        ]
        with patch.object(vector_store, "get_embeddings") as encoder:
            model = encoder.return_value
            model.dim = {"dense": 2}
            model.encode_documents.side_effect = lambda texts: {
                "dense": [[1.0, 0.1]] * len(texts),
                "sparse": [{1: 0.7, 3: 0.2}] * len(texts),
            }
            model.encode_queries.return_value = {"dense": [[1.0, 0.1]], "sparse": [{1: 0.7}]}
            if chat:
                return chat_roundtrip(cfg, name, kind, docs, encoder)
            with closing(SQLiteStore(cfg, name, create=True, mode=kind)) as writer:
                writer.add_documents(docs)
                writer.flush()
            encoder.reset_mock()
            for source, target in [("sqlite", name), ("milvus", "returned")]:
                payload = {"collection": name, "target": target, "storage": source, "confirm": name}
                headers = {"X-ST-RAG": "index"}
                client.post("/api/collections/copy", headers=headers, json=payload).raise_for_status()
                status = client.get("/api/index").json()
                assert status["state"] == "success" and status["done"] == 70, status
                assert client.post("/api/collections/copy", headers=headers, json=payload).status_code == 409
            encoder.assert_not_called()
            assert catalog(cfg)["details"]["returned"]["rows"] == 70
            for storage, collection in [("sqlite", name), ("milvus", name), ("sqlite", "returned")]:
                resp = client.post(
                    "/api/recall",
                    json={
                        "storage": storage,
                        "query": "湖边",
                        "collection": collection,
                        "progress_min": 1,
                        "progress_max": 1,
                    },
                )
                assert resp.raise_for_status().json()["items"] == [
                    {"source": collection, "text": "湖边 69", "progress": 1}
                ], resp.text
            print("Copy round trip passed", kind)


if __name__ == "__main__":
    run("dense_bm25")
    run("dense_sparse")
    run("dense_bm25", chat=True)
    run("dense_sparse", chat=True)
