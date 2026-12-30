"""真实 Milvus、本地 BGE-M3 与模拟 API 交替检索。只使用内置样例和临时集合。"""

from contextlib import closing
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from base import Config
from rag.core import collection_metadata as metadata
from rag.core import vector_store
from rag.core.ingestion import ingest
from tests.api_smoke import isolated_api


def run():
    with isolated_api() as cloud, closing(vector_store.database_client()) as db:
        cfg = main.Config
        local = cloud + "_local"
        if db.has_collection(local):
            raise RuntimeError("测试集合名称已存在")
        try:
            cfg.save_key("embedding", "synthetic-key")
            cfg.update(
                {
                    "device": {"device": "cpu"},
                    "model": {"embedding_provider": "api", "embedding_path": Config.EMBEDDING_MODEL_PATH},
                    "retrieval": {"dense_index": "FLAT", "hybrid_mode": "dense_sparse"},
                }
            )
            directory = cfg.root / "sample"
            directory.mkdir()
            (directory / "湖边.txt").write_text("星期三我们约好在湖边散步。", encoding="utf8")
            # 用旧摘要建一个真实集合，验证原描述保留及补全后跨连接读取。
            original = metadata.API_PREFIX + metadata.fingerprint(cfg.EMBEDDING_API, 1024)
            with patch.object(metadata.Metadata, "serialize", return_value=original):
                ingest(cloud, str(directory), mode="dense_bm25", update=False)
            cfg.update({"model": {"embedding_provider": "local"}})
            ingest(local, str(directory), mode="dense_sparse", update=False)
            with TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:

                def check(name):
                    response = client.post("/api/recall", json={"collection": name, "query": "湖边"})
                    items = response.raise_for_status().json()["items"]
                    assert items and "湖边" in items[0]["text"] and items[0]["source"] == name, items

                check(cloud)
                client.put(
                    f"/api/collections/{cloud}/metadata",
                    json={"confirm": cloud},
                    headers={"X-ST-RAG": "models"},
                ).raise_for_status()
                schema = vector_store.collection_schema(db, cloud)
                assert schema["description"] == original and metadata.PROPERTY in schema["properties"]
                cfg.update(
                    {
                        "model": {
                            "embedding_provider": "api",
                            "embedding_model": "different",
                            "embedding_dimensions": 2048,
                        },
                        "retrieval": {"hybrid_mode": "dense_bm25", "dense_index": "HNSW"},
                    }
                )
                cfg.reload()
                for name in (local, cloud, local):
                    check(name)
                cfg.update(
                    {
                        "model": {"embedding_provider": "local"},
                        "retrieval": {
                            "chunk_strategy": "semantic",
                            "child_chunk_size": 10,
                            "chunk_overlap": 1,
                        },
                    }
                )
                (directory / "山顶.txt").write_text("周四在山顶看日出。周五回家。", encoding="utf8")
                ingest(cloud, str(directory), mode="dense_sparse", update=True)
                check(cloud)
                count = db.query(cloud, filter="", output_fields=["count(*)"], consistency_level="Strong")
                assert count[0]["count(*)"] > 1
                print("Collection switching, migration and semantic update passed", local, cloud)
        finally:
            if db.has_collection(local):
                db.drop_collection(local)


if __name__ == "__main__":
    run()
