"""SQLite 中的稠密索引是可丢弃的缓存。向量正文始终取自 chunks。"""

import hashlib
import hmac
import os
from pathlib import Path

import faiss
import numpy as np


def _key(root: Path):
    # 仅反序列化本机生成的 FAISS 数据。用户拷入的文件在新机器上从原向量重建。
    path = root / "data" / "faiss.key"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(os.urandom(32))
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("本机索引缓存密钥无效，请移走 data/faiss.key 后重建索引")
    return key


def _signature(key, kind, dim, payload):
    mac = hmac.new(key, f"{faiss.__version__}/{kind}/{dim}/".encode(), hashlib.sha256)
    mac.update(payload)
    return mac.digest()


def _matrix(rows, dim):
    data = np.frombuffer(b"".join(row[0] for row in rows), dtype="<f4")
    return data.reshape(-1, dim)


def build(db, root, kind, dim, *, persist=True):
    count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    # 固定 128 个聚类至少需要 128 条训练样本。小集合直接精确计算。
    if kind == "IVF_FLAT" and count >= 128:
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, 128, faiss.METRIC_INNER_PRODUCT)
        index.train(_matrix(db.execute("SELECT dense FROM chunks ORDER BY rowid LIMIT 32768"), dim))
    elif kind == "HNSW":
        index = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
    else:
        index = faiss.IndexFlatIP(dim)
    # rowid 从 1 连续递增。删除聊天子块时由 SQLiteStore 补齐空位。
    cursor = db.execute("SELECT dense FROM chunks ORDER BY rowid")
    while rows := cursor.fetchmany(512):
        index.add(_matrix(rows, dim))
    if not persist:
        return index
    payload = faiss.serialize_index(index).data
    signature = _signature(_key(root), kind, dim, payload)
    with db:
        # 分片写入，避免大型索引触及 SQLite 单个 BLOB 的长度上限。
        db.execute("DELETE FROM cache")
        size = 16 * 1024 * 1024
        db.executemany(
            "INSERT INTO cache VALUES (?,?,?)",
            ((offset, payload[offset : offset + size], signature) for offset in range(0, len(payload), size)),
        )
    return index


def _load(db, root, kind, dim, persist):
    row = db.execute("SELECT signature FROM cache WHERE id=0").fetchone()
    if row and (persist or (root / "data" / "faiss.key").is_file()):
        payload = b"".join(r[0] for r in db.execute("SELECT payload FROM cache ORDER BY id"))
        if hmac.compare_digest(row[0], _signature(_key(root), kind, dim, payload)):
            index = faiss.deserialize_index(np.frombuffer(payload, dtype=np.uint8))
            if index.ntotal == db.execute("SELECT count(*) FROM chunks").fetchone()[0]:
                return index
    return build(db, root, kind, dim, persist=persist)


def search(db, config, kind, dim, vector, k, lower, upper, *, persist=True):
    query = np.asarray(vector, dtype=np.float32).reshape(1, dim)
    allowed = None
    if lower != 0 or upper != 1:
        allowed = np.fromiter(
            (
                r[0] - 1
                for r in db.execute("SELECT rowid FROM chunks WHERE progress BETWEEN ? AND ?", (lower, upper))
            ),
            dtype=np.int64,
        )
        if not len(allowed):
            return {}
    index = _load(db, config.root, kind, dim, persist)
    params = faiss.SearchParameters()
    if isinstance(index, faiss.IndexIVFFlat):
        params = faiss.SearchParametersIVF()
        params.nprobe = config.NPROBE
    elif isinstance(index, faiss.IndexHNSWFlat):
        params = faiss.SearchParametersHNSW(efSearch=max(k, config.EF))  # pyright: ignore[reportAttributeAccessIssue]
    if allowed is not None:
        selector = faiss.IDSelectorBatch(allowed)
        params.sel = selector
    scores, ids = index.search(query, k, params=params)
    result = {int(i) + 1: float(score) for i, score in zip(ids[0], scores[0]) if i >= 0}
    # 窄进度范围可能只命中少量近似邻居，按原始向量精确补查。
    expected = min(k, index.ntotal if allowed is None else len(allowed))
    if len(result) < expected:
        rows = (
            db.execute("SELECT rowid,dense FROM chunks")
            if allowed is None
            else db.execute("SELECT rowid,dense FROM chunks WHERE progress BETWEEN ? AND ?", (lower, upper))
        )
        result = {}
        while batch := rows.fetchmany(512):
            scores = _matrix([(r[1],) for r in batch], dim) @ query[0]
            result.update((r[0], float(score)) for r, score in zip(batch, scores))
            result = dict(sorted(result.items(), key=lambda pair: -pair[1])[:k])
    return result
