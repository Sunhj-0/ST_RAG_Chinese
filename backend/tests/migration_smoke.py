"""真实 Milvus 和临时 SQLite 双向复制，不加载模型、不使用外部 API。"""

from contextlib import closing
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main
from rag.core import vector_store
from rag.core.sqlite_store import SQLiteStore, catalog
from tests.api_smoke import isolated_api


def run(kind):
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
