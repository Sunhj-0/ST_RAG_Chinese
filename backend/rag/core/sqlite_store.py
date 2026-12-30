"""一个集合一个 SQLite 文件。原始向量、倒排表、可重建的 FAISS 索引均在库内。"""

import hashlib
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache

import numpy as np

from rag.core import sqlite_index
from rag.core.collection_metadata import adapt_mode, describe_embedding, read_metadata
from rag.core.embedding_provider import sparse_rows
from rag.core.vector_store import COLLECTION_PATTERN, BaseStore

SCHEMA = """
PRAGMA user_version=1;
CREATE TABLE collection(name TEXT PRIMARY KEY, kind TEXT, metadata TEXT, progress INTEGER, dim INTEGER, bm25 INTEGER);
CREATE TABLE chunks(
    rowid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, text TEXT NOT NULL, parent_id TEXT NOT NULL, parent_content TEXT NOT NULL,
    source TEXT NOT NULL, timestamp TEXT NOT NULL, progress REAL CHECK(progress BETWEEN 0 AND 1),
    dense BLOB NOT NULL, length INTEGER NOT NULL
);
CREATE INDEX positions ON chunks(progress,id);
CREATE TABLE postings(token NOT NULL, chunk INTEGER NOT NULL, weight REAL NOT NULL,
                      PRIMARY KEY(token,chunk)) WITHOUT ROWID;
CREATE INDEX by_chunk ON postings(chunk);
CREATE TABLE cache(id INTEGER PRIMARY KEY, payload BLOB NOT NULL, signature BLOB NOT NULL);
"""


def folder(config):
    config.check_private_directory()
    root = config.sqlite_dir
    if root.resolve() != config.root.resolve() / "data" / "sqlite" or root.is_symlink():
        raise ValueError("SQLite 目录不能指向其他位置")
    root.mkdir(parents=True, exist_ok=True)
    return root


def collection_path(config, name):
    if not re.fullmatch(COLLECTION_PATTERN, name):
        raise ValueError("无效的集合名")
    # 避免 Windows 设备名、超长文件名和不区分大小写的同名冲突。
    filename = name
    if len(name) > 64 or name != name.lower() or re.fullmatch(r"con|prn|aux|nul|com\d|lpt\d", name):
        filename = name[:16] + "-" + hashlib.sha256(name.encode()).hexdigest()[:32]
    path = folder(config) / (filename + ".sqlite3")
    if path.is_symlink() or path.resolve().parent != path.parent.resolve():
        raise ValueError("不支持链接文件")
    return path


def _connect(path, writable=False):
    if not path.is_file() or path.is_symlink():
        raise ValueError("SQLite 集合不存在")
    db = sqlite3.connect(path.resolve().as_uri() + ("?mode=rw" if writable else "?mode=ro"), uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def _info(db):
    if db.execute("PRAGMA user_version").fetchone()[0] != 1:
        raise ValueError("不支持的 SQLite 集合版本")
    row = db.execute("SELECT name,kind,metadata,progress,dim,bm25 FROM collection").fetchone()
    if (
        not row
        or not isinstance(row["name"], str)
        or not isinstance(row["metadata"], str)
        or not row["metadata"].startswith("{")
        or row["kind"] not in ("FLAT", "HNSW", "IVF_FLAT")
    ):
        raise ValueError("SQLite 集合信息或索引无效")
    _, meta = read_metadata(None, {"description": row["metadata"]}, row["dim"], bool(row["bm25"]))
    return row["name"], row["kind"], meta, bool(row["progress"])


def catalog(config):
    indexes, details = {}, {}
    for path in folder(config).glob("*.sqlite3"):
        if path.name.startswith("."):
            continue
        try:
            with closing(_connect(path)) as db:
                name, index, metadata, progress = _info(db)
                if collection_path(config, name) != path:
                    continue
                rows = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        except (ValueError, sqlite3.Error, OSError):
            # 无关文件不列出，也不允许用同名新集合覆盖。
            continue
        indexes[name] = index
        bm25 = metadata.retrieval.sparse_type == "bm25"
        info = details[name] = {
            "rows": rows,
            "progress": progress,
            "metadata": "v2",
            "mode": "dense_bm25" if bm25 else "dense_sparse",
            "sparse_metric": "BM25" if bm25 else "IP",
        }
        try:
            describe_embedding(config, info, metadata)
        except ValueError as exc:
            info["error"] = str(exc)
    return {"database": "SQLite", "names": sorted(indexes), "indexes": indexes, "details": details}


def drop(config, name):
    path = collection_path(config, name)
    with closing(_connect(path)) as db:
        if _info(db)[0] != name:
            raise ValueError("集合名与文件不符")
    path.unlink()


def preview(config, name, lower, upper):
    result = {}
    with closing(_connect(collection_path(config, name))) as db:
        actual, _, _, progress = _info(db)
        if actual != name or not progress:
            raise ValueError("集合不匹配或缺少进度字段，无法预览")
        for key, order in (("left", "ASC"), ("right", "DESC")):
            row = db.execute(
                "SELECT text,progress FROM chunks WHERE progress BETWEEN ? AND ? "
                f"ORDER BY progress {order},id {order} LIMIT 1",
                (lower, upper),
            ).fetchone()
            result[key] = dict(row) if row else None
    return result


@lru_cache(maxsize=1)
def _tokenizer():
    import jieba

    return jieba.Tokenizer()


def _tokens(text):
    return Counter(t.lower() for t in _tokenizer().cut(text) if t.isalnum())


def _fuse(dense, sparse, bm25, config, k):
    scores = {i: config.DENSE_WEIGHT * (0.5 + math.atan(v) / math.pi) for i, v in dense.items()}
    for i, v in sparse.items():
        norm = 2 * math.atan(v) / math.pi if bm25 else 0.5 + math.atan(v) / math.pi
        scores[i] = scores.get(i, 0) + config.SPARSE_WEIGHT * norm
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


class SQLiteStore(BaseStore):
    def __init__(
        self,
        config,
        name,
        *,
        mode=None,
        create=False,
        update=False,
        incoming=None,
        export=False,
        staging=None,
    ):
        super().__init__(name, mode, None, create, config=config)
        path = staging or collection_path(config, name)
        new = create and not update
        if new:
            if path.exists():
                raise ValueError("目标集合或文件已存在，不允许覆盖")
            if incoming:
                self.index, self.metadata, self.has_progress = incoming
            else:
                self.metadata = self._new_metadata()
            path.touch(exist_ok=False)
        try:
            self.client = db = _connect(path, writable=not export)
            if new:
                db.executescript(SCHEMA)
                db.execute(
                    "INSERT INTO collection VALUES (?,?,?,?,?,?)",
                    (
                        name,
                        self.index,
                        self.metadata.serialize(),
                        self.has_progress,
                        self.metadata.embedding.dimensions,
                        self.metadata.retrieval.sparse_type == "bm25",
                    ),
                )
                db.commit()
            actual, self.index, self.metadata, self.has_progress = _info(db)
            if actual != name:
                raise ValueError("SQLite 集合名称不符")
            self.bm25 = self.metadata.retrieval.sparse_type == "bm25"
            self.dim = self.metadata.embedding.dimensions
            self.mode = adapt_mode(self.mode, self.bm25)
            if update and not self.has_progress:
                raise ValueError("旧集合缺少进度字段，请使用新名称重新入库")
            if not new and not export and (update or self.mode != "bm25"):
                self._use_metadata(self.metadata)
        except Exception:
            if hasattr(self, "client"):
                self.close()
            if new:
                path.unlink(missing_ok=True)
            raise

    def write_rows(self, rows):
        if not self.writable:
            raise ValueError("检索连接不允许写入集合")
        with self.client as db:
            db.execute("DELETE FROM cache")
            for row in rows:
                dense = np.asarray(row["dense_vector"], dtype="<f4")
                if dense.shape != (self.dim,) or not np.isfinite(dense).all():
                    raise ValueError("稠密向量维度或数值无效")
                terms = _tokens(row["text"]) if self.bm25 else row["sparse_vector"]
                length = sum(terms.values()) if self.bm25 else 0
                position = row["progress"] if self.has_progress else None
                if self.has_progress and (position is None or not 0 <= position <= 1):
                    raise ValueError("子块进度无效")
                chunk = db.execute(
                    """
                    INSERT INTO chunks VALUES (NULL,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET text=excluded.text, parent_id=excluded.parent_id,
                    parent_content=excluded.parent_content, source=excluded.source, timestamp=excluded.timestamp,
                    progress=excluded.progress, dense=excluded.dense, length=excluded.length RETURNING rowid
                """,
                    (
                        row["id"],
                        row["text"],
                        row["parent_id"],
                        row["parent_content"],
                        row["source"],
                        row["timestamp"],
                        position,
                        dense.tobytes(),
                        length,
                    ),
                ).fetchone()[0]
                db.execute("DELETE FROM postings WHERE chunk=?", (chunk,))
                db.executemany(
                    "INSERT INTO postings VALUES (?,?,?)",
                    ((t if self.bm25 else int(t), chunk, float(w)) for t, w in terms.items()),
                )

    def flush(self):
        sqlite_index.build(self.client, self.config.root, self.index, self.dim)

    def parent_ids(self, ids):
        marks = ",".join("?" for _ in ids)
        return self.client.execute(f"SELECT id,parent_id FROM chunks WHERE id IN ({marks})", ids)

    def export_rows(self):
        cursor = self.client.execute("SELECT rowid,* FROM chunks ORDER BY rowid")
        for r in cursor:
            row = dict(r)
            chunk = row.pop("rowid")
            row.pop("length")
            if not self.has_progress:
                row.pop("progress")
            row["dense_vector"] = np.frombuffer(row.pop("dense"), dtype="<f4")
            if not self.bm25:
                row["sparse_vector"] = dict(
                    self.client.execute("SELECT token,weight FROM postings WHERE chunk=?", (chunk,))
                )
            yield row

    def _sparse(self, terms, k, lower, upper):
        db = self.client
        if self.bm25:
            total, avg = db.execute("SELECT count(*),avg(length) FROM chunks").fetchone()
            if not avg:
                return {}

            # BM25 以整个集合为语料，进度过滤只限制候选，不改变 IDF。
            def bm25(tf, size, df):
                idf = math.log1p((total - df + 0.5) / (df + 0.5))
                return idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * size / avg))

            db.create_function("bm25_score", 3, bm25)
            score = "q.w*bm25_score(p.weight,c.length,q.df)"
        else:
            ordered = sorted(terms.items(), key=lambda item: abs(item[1]))
            terms = dict(ordered[int(len(ordered) * self.config.SPARSE_DROP_RATIO) :])
            score = "q.w*p.weight"
        db.execute("CREATE TEMP TABLE IF NOT EXISTS query_terms(token PRIMARY KEY,w,df) WITHOUT ROWID")
        with db:
            db.execute("DELETE FROM query_terms")
            db.executemany(
                "INSERT INTO query_terms VALUES (?,?,0)",
                ((t if self.bm25 else int(t), float(w)) for t, w in terms.items()),
            )
            if self.bm25:
                db.execute(
                    "UPDATE query_terms SET df=(SELECT count(*) FROM postings WHERE token=query_terms.token)"
                )
            return dict(
                db.execute(
                    f"""
                SELECT p.chunk,sum({score}) AS score FROM query_terms q
                JOIN postings p ON p.token=q.token JOIN chunks c ON c.rowid=p.chunk
                WHERE coalesce(c.progress,0) BETWEEN ? AND ?
                GROUP BY p.chunk ORDER BY score DESC,p.chunk LIMIT ?
            """,
                    (lower, upper, k),
                )
            )

    def search(self, query, vectors, k, lower, upper):
        dense, sparse = {}, {}
        if self.mode.startswith("dense"):
            limit = k if self.mode == "dense" else self.config.DENSE_K or k
            dense = sqlite_index.search(
                self.client, self.config, self.index, self.dim, vectors["dense"], limit, lower, upper
            )
        if self.mode != "dense":
            limit = k if self.mode in ("sparse", "bm25") else self.config.SPARSE_K or k
            terms = _tokens(query) if self.bm25 else next(sparse_rows(vectors["sparse"]))
            sparse = self._sparse(terms, limit, lower, upper)
        if self.mode.startswith("dense_"):
            ids = _fuse(dense, sparse, self.bm25, self.config, k)
        else:
            ids = list(dense or sparse)
        fields = "parent_id,parent_content,timestamp,progress"
        return [
            {
                "entity": dict(
                    self.client.execute(f"SELECT {fields} FROM chunks WHERE rowid=?", (i,)).fetchone()
                )
            }
            for i in ids
        ]
