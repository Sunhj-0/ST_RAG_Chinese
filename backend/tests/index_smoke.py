"""在 backend 运行 python -m tests.index_smoke，用临时集合验证本机 Milvus。"""

from unittest.mock import patch
from uuid import uuid4

from langchain_core.documents import Document
from scipy.sparse import csr_array

from base import Config
from rag.core.vector_store import VectorStore, database_client, drop_collection


def main():
    docs = [
        Document(
            page_content=f"湖边风景 {i}",
            metadata={
                "progress": i / 4,
                "parent_id": str(i),
                "parent_content": f"湖边 {i}",
                "source": "memory",
            },
        )
        for i in range(4)
    ]
    with (
        patch.object(Config, "EMBEDDING_API", None),
        patch.object(Config, "RERANK_ENABLED", False),
        patch("rag.core.vector_store.get_embeddings") as embeddings,
    ):
        model = embeddings.return_value
        model.dim = {"dense": 2}
        model.encode_documents.return_value = {
            "dense": [[1.0, 0.0]] * 4,
            "sparse": csr_array([[0.0, 1.0]] * 4),
        }
        model.encode_queries.return_value = {"dense": [[1.0, 0.0]], "sparse": csr_array([[0.0, 1.0]])}
        for index, kind in [("FLAT", "sparse"), ("IVF_FLAT", "bm25"), ("HNSW", "sparse")]:
            name = "strag_test_" + uuid4().hex
            client = database_client()
            if client.has_collection(name):
                raise RuntimeError("测试名称已存在")
            try:
                writer = VectorStore(collection_name=name, mode="dense_" + kind, index=index, create=True)
                writer.add_documents(docs)
                client.flush(name, timeout=60)
                updater = VectorStore(
                    collection_name=name, mode="dense_" + kind, index=index, create=True, update=True
                )
                updater.add_documents(docs)
                client.flush(name, timeout=60)
                rows = client.query(
                    name, filter="", output_fields=["source"], limit=4, consistency_level="Strong"
                )
                assert [row["source"] for row in rows] == [name] * 4
                for mode in ("dense", kind, "dense_" + kind):
                    reader = VectorStore(collection_name=name, mode=mode, create=False)
                    assert reader.index == index
                    hits = reader.hybrid_search_with_rerank("湖边", progress_min=0.5, progress_max=0.5)
                    assert [hit.metadata["parent_id"] for hit in hits] == ["2"], (mode, hits)
                    assert hits[0].metadata["source"] == name
                    print(index, mode, "OK")
            finally:
                if client.has_collection(name):
                    drop_collection(name)
                client.close()


if __name__ == "__main__":
    main()
