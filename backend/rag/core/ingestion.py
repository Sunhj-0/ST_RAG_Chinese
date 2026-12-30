"""HTTP 和命令行共用入库、更新校验与进度统计。"""

from contextlib import ExitStack

from rag.core.vector_store import document_id, get_vector_store


def verify(store, documents):
    for start in range(0, len(documents), 512):
        batch = documents[start : start + 512]
        ids = [document_id(d) for d in batch]
        rows = store.client.get(
            store.collection_name, ids=ids, output_fields=["id", "parent_id"], consistency_level="Strong"
        )
        parents = {row["id"]: row["parent_id"] for row in rows}
        if any(parents.get(key) != d.metadata["parent_id"] for key, d in zip(ids, batch)):
            raise ValueError("部分子块未正确写入，请重新向量化")


def ingest(collection, directory, *, mode, update, source_paths=None, strict=True, progress=None):
    from rag.core.process_documents import process_documents

    def report(**values):
        if progress is not None:
            progress(**values)

    with ExitStack() as resources:
        # 已有集合在语义切分前校验，避免向不匹配的模型发送文档。新集合等解析成功后创建。
        store = None
        if update:
            store = get_vector_store(collection, create=True, mode=mode, update=True)
            resources.callback(store.client.close)
        docs = process_documents(
            directory,
            strict=strict,
            source_paths=source_paths,
            encoder=store.embedding_function if store is not None else None,
        )
        if not docs:
            raise ValueError("未提取到可入库的文档")
        report(total=len(docs), message="正在写入")
        if store is None:
            store = get_vector_store(collection, create=True, mode=mode, update=False)
            resources.callback(store.client.close)
        for start in range(0, len(docs), 32):
            batch = docs[start : start + 32]
            store.add_documents(batch)
            report(done=start + len(batch))
        report(message="正在核对主键和父块")
        store.client.flush(store.collection_name)
        verify(store, docs)
        return len(docs)
