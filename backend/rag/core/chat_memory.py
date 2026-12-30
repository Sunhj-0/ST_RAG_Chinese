"""按本次请求的窗口外历史同步聊天索引。原文与楼层始终由 SillyTavern 提供。"""

import hashlib
from contextlib import closing
from copy import copy

from langchain_core.documents import Document

from rag.core.ingestion import verify
from rag.core.vector_store import collection_exists, get_vector_store


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _chunks(messages, size, overlap):
    # 楼层、发言人、角色、文本共同决定身份。同一正文在不同楼层不能相互覆盖。
    fingerprints = [_digest(m.model_dump_json()) for m in messages]
    for start in range(0, len(messages), size - overlap):
        group = messages[start : start + size]
        parent = _digest("".join(fingerprints[start : start + size]))
        content = "\n".join(f"{m.name or m.role}：{m.text}" for m in group)
        # 超长块分段编码，仍按一个父块返回。超出 Milvus 字段上限时用命中段重排。
        for offset in range(0, len(content), 2048):
            part = content[offset : offset + 2048]
            yield Document(
                page_content=part,
                metadata={
                    "duplicate_id": f"{parent}_{offset}",
                    "parent_id": parent,
                    "parent_content": content if len(content) <= 16000 else part,
                    "start_floor": group[0].floor,
                    "end_floor": group[-1].floor,
                },
            )
        # 未满的尾块在下次收到新消息时替换，不单独生成仅含重叠部分的尾块。
        if start + size >= len(messages):
            break


def _sync(store, data):
    existing = store.chat_rows()
    expected, incomplete, batch = {}, set(), []
    updated = 0

    def write_batch():
        store.add_documents(batch)
        verify(store, batch)
        batch.clear()

    for doc in _chunks(data.messages, data.chunk_size, data.overlap):
        key, parent = doc.metadata["duplicate_id"], doc.metadata["parent_id"]
        expected[key] = parent
        if existing.get(key) == parent:
            continue
        if data.action == "preview":
            incomplete.add(parent)
            continue
        batch.append(doc)
        updated += 1
        if len(batch) == 32:
            write_batch()
    parents = set(expected.values())
    if data.action == "preview":
        # 同步中断后同一个父块可能只写入了部分段。预览仅使用当前完整且未变的父块。
        return parents - incomplete, 0
    stale = existing.keys() - expected.keys()
    if updated or stale:
        # 新内容回读成功才删除旧项。中断时不继续召回，下次按实际主键补全。
        if batch:
            write_batch()
        if stale:
            store.delete_chat_rows(list(stale))
        store.flush()
        if store.chat_rows() != expected:
            raise ValueError("聊天记忆同步校验失败，请重试")
    return parents, updated


def process_chat(config, data):
    if data.overlap >= data.chunk_size:
        raise ValueError("重叠消息数必须小于每块消息数")
    if any(a.floor >= b.floor for a, b in zip(data.messages, data.messages[1:])):
        raise ValueError("聊天消息楼层必须严格递增")
    if data.search.candidate_m > data.search.retrieval_k:
        raise ValueError("召回切块数不能超过候选数")
    if not (data.search.dense_weight or data.search.sparse_weight):
        raise ValueError("融合权重不能同时为 0")

    identity = _digest(data.chat_id)
    name = "chat_" + identity
    preview = data.action == "preview"
    exists = collection_exists(name, data.storage)
    if not exists and (preview or not data.messages):
        return {"collection": name, "chunks": 0, "updated": 0, "items": []}

    # 仅覆盖请求级检索参数。保持已有集合的模型绑定，不改写普通检索配置。
    options = copy(config)
    vars(options).update({k.upper(): v for k, v in data.search.model_dump().items()})
    store = get_vector_store(
        name,
        storage=data.storage,
        create=not preview,
        update=exists and not preview,
        chat_id=identity,
        config=options,
    )
    with closing(store):
        parents, updated = _sync(store, data)
        items = []
        query = data.query.strip()
        if data.action != "sync" and query and parents:
            docs = store.hybrid_search_with_rerank(query, allowed_parents=parents)
            items = [
                {"start_floor": doc.metadata["start_floor"], "end_floor": doc.metadata["end_floor"]}
                for doc in docs
            ]
        return {"collection": name, "chunks": len(parents), "updated": updated, "items": items}
