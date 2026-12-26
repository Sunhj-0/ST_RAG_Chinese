"""在 backend 下运行 python -m tests.milvus_smoke，使用独立集合测试本地 TXT。"""

from pathlib import Path
from uuid import uuid4

from base import Config
from rag.core.process_documents import process_documents
from rag.core.vector_store import VectorStore, drop_collection


def main():
    chunks = process_documents(Config.DATA_DIR)
    if not chunks:
        raise RuntimeError(f"未读取到文档，请检查 {Path(Config.DATA_DIR)}")
    sample = chunks[:: max(1, len(chunks) // 16)][:16]
    query = sample[0].page_content[:40]
    dense_only = Config.EMBEDDING_API and Config.EMBEDDING_API.provider == "api"
    for mode in ("dense_bm25",) if dense_only else ("dense_sparse", "dense_bm25"):
        name = f"smoke_{mode}_{uuid4().hex}"
        store = VectorStore(collection_name=name, mode=mode, create=True)
        try:
            store.add_documents(sample)
            store.client.flush(name, timeout=60)
            count = store.client.query(
                name, filter="", output_fields=["count(*)"], consistency_level="Strong"
            )[0]["count(*)"]
            results = store.hybrid_search_with_rerank(query)
            if not results or results[0].metadata["parent_id"] != sample[0].metadata["parent_id"]:
                raise AssertionError(f"{mode} 首条结果未命中原文")
            print(f"{name} 共 {count} 条，返回 {len(results)} 个父块，首条命中原文")
        finally:
            store.client.close()
            drop_collection(name)


if __name__ == "__main__":
    main()
