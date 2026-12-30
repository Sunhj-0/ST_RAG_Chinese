"""双向复制原始数据和模型绑定。校验通过后才发布新集合，源集合只读。"""

import hashlib
import json
import os
from contextlib import closing
from itertools import islice
from uuid import uuid4

import numpy as np

from rag.core.collection_metadata import check_structure, read_metadata
from rag.core.sqlite_store import SQLiteStore, collection_path
from rag.core.vector_store import create_milvus_collection, database_client


def _spec(config, client, name):
    schema = client.describe_collection(name)
    dense = client.describe_index(name, "dense_vector")
    dim, bm25 = check_structure(schema, dense, client.describe_index(name, "sparse_vector"))
    _, meta = read_metadata(config, schema, dim, bm25)
    return dense["index_type"], meta, any(f["name"] == "progress" for f in schema["fields"])


def _milvus_rows(client, name, spec):
    _, meta, progress = spec
    fields = ["id", "text", "parent_id", "parent_content", "source", "timestamp", "dense_vector"]
    if progress:
        fields.append("progress")
    if meta.chat_id:
        fields.extend(["start_floor", "end_floor"])
    if meta.retrieval.sparse_type == "model":
        fields.append("sparse_vector")
    client.load_collection(name)
    expected = client.query(name, filter="", output_fields=["count(*)"], consistency_level="Strong")[0][
        "count(*)"
    ]
    seen = 0
    with closing(
        client.query_iterator(
            collection_name=name, batch_size=64, output_fields=fields, consistency_level="Strong"
        )
    ) as iterator:
        while batch := iterator.next():
            for row in batch:
                seen += 1
                yield {field: row[field] for field in fields}
    if seen != expected:
        raise ValueError("集合行数发生变化或读取不完整，请停止其他写入后重试")


def _digest(row):
    fields = [
        row.get(k)
        for k in (
            "id",
            "text",
            "parent_id",
            "parent_content",
            "source",
            "timestamp",
            "progress",
            "start_floor",
            "end_floor",
        )
    ]
    digest = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode())
    digest.update(np.asarray(row["dense_vector"], dtype="<f4").tobytes())
    for token, weight in sorted(row.get("sparse_vector", {}).items()):
        digest.update(int(token).to_bytes(4, "little"))
        digest.update(np.float32(weight).tobytes())
    return digest.digest()


def _copy(rows, write, report):
    hashes = {}
    with closing(rows):
        while batch := list(islice(rows, 64)):
            for row in batch:
                if row["id"] in hashes:
                    raise ValueError("源集合包含重复主键，已停止复制")
                hashes[row["id"]] = _digest(row)
            write(batch)
            report(done=len(hashes))
    report(total=len(hashes), message="正在重建索引并校验向量和正文")
    return hashes


def _verify(rows, hashes):
    with closing(rows):
        for row in rows:
            if hashes.pop(row["id"], None) != _digest(row):
                raise ValueError("复制后数据校验不一致")
    if hashes:
        raise ValueError("目标集合缺少记录")


def migrate(config, storage, name, target, report):
    with closing(database_client()) as client:
        if storage == "milvus":
            spec = _spec(config, client, name)
            if spec[1].chat_id and target != name:
                raise ValueError("聊天集合由会话自动绑定，只能同名复制")
            path = collection_path(config, target)
            if path.exists():
                raise ValueError("SQLite 目标已存在，请更换名称")
            temp = path.with_name(f".copy-{uuid4().hex}.sqlite3")
            dest = SQLiteStore(config, target, create=True, incoming=spec, staging=temp)
            try:
                with closing(dest):
                    hashes = _copy(_milvus_rows(client, name, spec), dest.write_rows, report)
                    dest.flush()
                    _verify(dest.export_rows(), hashes)
                # Windows 和 Linux 都不能覆盖已有目标文件。
                os.link(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        else:
            if client.has_collection(target):
                raise ValueError("Milvus 目标已存在，请更换名称")
            with closing(SQLiteStore(config, name, export=True)) as source:
                if source.chat_id and target != name:
                    raise ValueError("聊天集合由会话自动绑定，只能同名复制")
                spec = source.index, source.metadata, source.has_progress
                stage = "strag_copy_" + uuid4().hex
                create_milvus_collection(client, stage, *spec)
                try:
                    hashes = _copy(source.export_rows(), lambda batch: client.insert(stage, batch), report)
                    client.flush(stage)
                    if _spec(config, client, stage) != spec:
                        raise ValueError("复制后集合模型或索引校验不一致")
                    _verify(_milvus_rows(client, stage, spec), hashes)
                    client.rename_collection(stage, target)
                except Exception:
                    if client.has_collection(stage):
                        client.drop_collection(stage)
                    raise
