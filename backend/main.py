"""本地 SillyTavern RAG 服务。使用单个 Uvicorn worker。"""
import os
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from base import Config, logger
from rag.core.vector_store import document_id, get_vector_store

app = FastAPI(title="ST RAG 中文检索")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ST_RAG_ORIGINS", "").split(),
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?",
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
)
operation = Lock()
job = dict(state="idle", done=0, total=0, message="等待向量化")


class Retrieval(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    hybrid_mode: Literal["dense_sparse", "dense_bm25"]
    retrieval_k: int = Field(ge=1, le=100)
    candidate_m: int = Field(ge=1, le=100)
    dense_k: int = Field(ge=0, le=200)
    sparse_k: int = Field(ge=0, le=200)
    dense_weight: float = Field(ge=0, le=1)
    sparse_weight: float = Field(ge=0, le=1)
    nprobe: int = Field(ge=1, le=128)
    sparse_drop_ratio: float = Field(ge=0, lt=1)
    rerank_enabled: bool
    parent_chunk_size: int = Field(ge=1, le=16000)
    child_chunk_size: int = Field(ge=1, le=16000)
    chunk_overlap: int = Field(ge=0, le=15999)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=4096)
    source: str | None = None


@contextmanager
def exclusive():
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "检索或入库进行中，请稍后重试")
    try:
        yield
    finally:
        operation.release()


@app.get("/api/config")
def settings():
    return {
        "retrieval": {key: getattr(Config, key.upper()) for key in Retrieval.model_fields},
        "sources": Config.VALID_SOURCES,
        "device": Config.DEVICE,
        "rerank_available": Path(Config.RERANK_MODEL_PATH).is_dir(),
    }


@app.put("/api/config")
def configure(data: Retrieval):
    with exclusive():
        if data.rerank_enabled and not Path(Config.RERANK_MODEL_PATH).is_dir():
            raise HTTPException(422, "未安装重排模型")
        if data.child_chunk_size > data.parent_chunk_size:
            raise HTTPException(422, "子块不能大于父块")
        if data.candidate_m > data.retrieval_k:
            raise HTTPException(422, "返回父块数不能超过召回数")
        try:
            Config.update({"retrieval": data.model_dump()})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return settings()


@app.post("/api/recall")
def recall(data: Query):
    with exclusive():
        if data.source and data.source not in Config.VALID_SOURCES:
            raise HTTPException(422, "来源无效")
        try:
            docs = get_vector_store().hybrid_search_with_rerank(data.query, source_filter=data.source)
        except Exception as exc:
            logger.exception("召回失败")
            raise HTTPException(503, "召回失败，请检查模型和 Milvus 日志") from exc
        return {"items": [{"text": d.page_content, "source": d.metadata["source"]} for d in docs]}


def verify(store, documents):
    for start in range(0, len(documents), 512):
        batch = documents[start:start + 512]
        ids = [document_id(d) for d in batch]
        rows = store.client.get(store.collection_name, ids=ids, output_fields=["id", "parent_id"],
                                consistency_level="Strong")
        parents = {row["id"]: row["parent_id"] for row in rows}
        if any(parents.get(key) != d.metadata["parent_id"] for key, d in zip(ids, batch)):
            raise ValueError("部分子块未正确写入，请重新向量化")


def ingest():
    from rag.core.process_documents import process_documents

    docs = process_documents(Config.DATA_DIR, strict=True)
    if not docs:
        raise ValueError("文档目录为空")
    job.update(total=len(docs), message="正在写入")
    store = get_vector_store()
    for start in range(0, len(docs), 32):
        batch = docs[start:start + 32]
        store.add_documents(batch)
        job.update(done=start + len(batch))
    job.update(message="正在核对主键和父块")
    store.client.flush(store.collection_name)
    verify(store, docs)


def run_job():
    try:
        ingest()
        job.update(state="success", message="已入库并校验")
    except Exception as exc:
        logger.exception("向量化失败")
        job.update(state="error", message=str(exc) if isinstance(exc, ValueError) else "入库失败，请检查后端日志")
    finally:
        operation.release()


@app.get("/api/index")
def progress():
    return job.copy()


@app.post("/api/index", status_code=202)
def start(tasks: BackgroundTasks, request: dict):
    if request:
        raise HTTPException(422, "只允许处理配置的文档目录")
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "已有任务正在执行")
    job.update(state="running", done=0, total=0, message="正在读取文档")
    tasks.add_task(run_job)
    return progress()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("ST_RAG_HOST", "127.0.0.1"), port=int(os.getenv("ST_RAG_PORT", "8001")))
