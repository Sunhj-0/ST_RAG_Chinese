"""本地 SillyTavern RAG 服务。使用单个 Uvicorn worker。"""
import os
import re
from contextlib import ExitStack, closing, contextmanager
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, Json

from base import Config, logger
from index_files import available_documents, stage_files, staging_root
from rag.core.vector_store import (
    COLLECTION_PATTERN, database_client, document_id, drop_collection, get_vector_store, preview_children,
)


class ClientIPMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            client = scope.get("client")
            try:
                address = ip_address(client[0]) if client else None
            except ValueError:
                address = None
            if address is None or not (address.is_loopback or any(address in net for net in Config.ALLOWED_CLIENTS)):
                response = JSONResponse({"detail": "客户端 IP 未获授权"}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class OriginMiddleware(CORSMiddleware):
    def __init__(self, app):
        origins = []
        self.networks = [ip_network("127.0.0.1"), ip_network("::1")]
        for entry in Config.CORS_ORIGINS + os.getenv("ST_RAG_ORIGINS", "").split():
            if "://" in entry:
                origins.append(entry)
            else:
                try:
                    self.networks.append(ip_network(entry))
                except ValueError as exc:
                    raise ValueError(f"无效的跨域白名单配置：{entry}") from exc
        super().__init__(
            app,
            allow_origins=origins,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Content-Type", "X-ST-RAG"],
        )

    def is_allowed_origin(self, origin: str) -> bool:
        if super().is_allowed_origin(origin):
            return True
        # 网段只匹配来源中的 IP 字面量，不解析域名。
        match = re.fullmatch(r"https?://(localhost|[0-9.]+|\[[0-9a-fA-F:.]+\])(?::([0-9]{1,5}))?", origin)
        if not match:
            return False
        host, port = match.groups()
        if port and int(port) > 65535:
            return False
        if host == "localhost":
            return True
        try:
            address = IPv6Address(host[1:-1]) if host.startswith("[") else IPv4Address(host)
        except ValueError:
            return False
        return any(address in network for network in self.networks)


app = FastAPI(title="ST RAG 中文检索")
app.add_middleware(OriginMiddleware)
app.add_middleware(ClientIPMiddleware)
operation = Lock()
job = dict(state="idle", done=0, total=0, message="等待向量化")


class Retrieval(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    hybrid_mode: Literal["dense_sparse", "dense_bm25", "dense", "sparse", "bm25"]
    dense_index: Literal["FLAT", "IVF_FLAT", "HNSW"] = "IVF_FLAT"
    ef: int = Field(default=128, ge=1, le=32768)
    retrieval_k: int = Field(ge=1, le=100)
    candidate_m: int = Field(ge=1, le=100)
    dense_k: int = Field(ge=0, le=200)
    sparse_k: int = Field(ge=0, le=200)
    dense_weight: float = Field(ge=0, le=1)
    sparse_weight: float = Field(ge=0, le=1)
    nprobe: int = Field(ge=1, le=128)
    sparse_drop_ratio: float = Field(ge=0, lt=1)
    rerank_enabled: bool
    chunk_strategy: Literal["auto", "recursive", "semantic"] = "auto"
    parent_chunk_size: int = Field(ge=1, le=16000)
    child_chunk_size: int = Field(ge=1, le=16000)
    chunk_overlap: int = Field(ge=0, le=15999)


CollectionName = Annotated[str, Field(pattern=COLLECTION_PATTERN)]


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    collection: CollectionName
    mode: Literal["dense_sparse", "dense_bm25"] = "dense_sparse"
    confirm_update: CollectionName | None = None


class SelectedIndexRequest(IndexRequest):
    documents: list[str] = Field(default_factory=list)


@app.get("/api/documents")
def documents():
    try:
        return {"files": list(available_documents(Config))}
    except OSError as exc:
        logger.exception("读取文档目录失败")
        raise HTTPException(503, "无法读取文档目录") from exc


class ProgressRange(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    collection: CollectionName
    progress_min: float = Field(default=0, ge=0, le=1)
    progress_max: float = Field(default=1, ge=0, le=1)

    def model_post_init(self, context):
        if self.progress_min > self.progress_max:
            raise ValueError("进度起点不能超过终点")


class Query(ProgressRange):
    query: str = Field(min_length=1, max_length=4096)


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
        "device": Config.DEVICE,
        "rerank_available": Path(Config.RERANK_MODEL_PATH).is_dir(),
    }


@app.put("/api/config")
def configure(data: Retrieval, scope: Literal["all", "index", "search"] = "all"):
    with exclusive():
        index_fields = {"chunk_strategy", "parent_chunk_size", "child_chunk_size", "chunk_overlap", "dense_index"}
        changes = data.model_dump()
        if scope != "all":
            changes = {k: v for k, v in changes.items() if (k in index_fields) == (scope == "index")}
        if scope != "index" and data.rerank_enabled and not Path(Config.RERANK_MODEL_PATH).is_dir():
            raise HTTPException(422, "未安装重排模型")
        if scope != "search" and data.child_chunk_size > data.parent_chunk_size:
            raise HTTPException(422, "子块不能大于父块")
        if scope != "index" and data.candidate_m > data.retrieval_k:
            raise HTTPException(422, "返回父块数不能超过召回数")
        try:
            Config.update({"retrieval": changes})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return settings()


@app.get("/api/collections")
def collections():
    try:
        with closing(database_client()) as client:
            names = sorted(client.list_collections())
            indexes = {}
            details = {}
            for name in names:
                # 单个外部集合缺少索引或元数据不可读时，仍应显示所有真实名称。
                info = details[name] = {}
                try:
                    info["rows"] = client.get_collection_stats(name)["row_count"]
                    fields = client.describe_collection(name)["fields"]
                    info["progress"] = any(f["name"] == "progress" for f in fields)
                    available = client.list_indexes(name)
                    if "dense_vector" in available:
                        indexes[name] = client.describe_index(name, "dense_vector")["index_type"]
                    if "sparse_vector" in available:
                        info["sparse_metric"] = client.describe_index(name, "sparse_vector")["metric_type"]
                except Exception:
                    logger.warning("集合 %s 的部分信息无法读取", name, exc_info=True)
            return {"database": Config.MILVUS_DATABASE, "names": names, "indexes": indexes, "details": details}
    except Exception as exc:
        logger.exception("读取集合失败")
        raise HTTPException(503, "无法读取 Milvus 集合") from exc


@app.delete("/api/collections/{name}")
def delete_collection(name: CollectionName, confirm: CollectionName):
    with exclusive():
        if confirm != name:
            raise HTTPException(422, "请确认要删除的集合名称")
        try:
            drop_collection(name)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        except Exception as exc:
            logger.exception("删除集合失败")
            raise HTTPException(503, "删除集合失败，请检查 Milvus 日志") from exc
        return {"deleted": name}


@app.post("/api/progress-preview")
def progress_preview(data: ProgressRange):
    # 独立的只读连接，拖动滑条不会占用聊天召回的互斥锁。
    if job["state"] == "running":
        raise HTTPException(409, "入库期间暂停预览")
    try:
        with closing(database_client()) as client:
            return preview_children(client, data.collection, data.progress_min, data.progress_max)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("进度预览失败")
        raise HTTPException(503, "进度预览失败，请检查 Milvus 日志") from exc


@app.post("/api/recall")
def recall(data: Query):
    with exclusive():
        try:
            store = get_vector_store(data.collection, create=False)
            docs = store.hybrid_search_with_rerank(data.query,
                                                   progress_min=data.progress_min, progress_max=data.progress_max)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logger.exception("召回失败")
            raise HTTPException(503, "召回失败，请检查模型和 Milvus 日志") from exc
        return {"items": [{"text": d.page_content, "source": store.collection_name,
                           "progress": d.metadata.get("progress")} for d in docs]}


def verify(store, documents):
    for start in range(0, len(documents), 512):
        batch = documents[start:start + 512]
        ids = [document_id(d) for d in batch]
        rows = store.client.get(store.collection_name, ids=ids, output_fields=["id", "parent_id"],
                                consistency_level="Strong")
        parents = {row["id"]: row["parent_id"] for row in rows}
        if any(parents.get(key) != d.metadata["parent_id"] for key, d in zip(ids, batch)):
            raise ValueError("部分子块未正确写入，请重新向量化")


def ingest(request, directory, source_paths):
    from rag.core.process_documents import process_documents

    docs = process_documents(directory, strict=True, source_paths=source_paths)
    if not docs:
        raise ValueError("文档目录为空")
    job.update(total=len(docs), message="正在写入")
    store = get_vector_store(request.collection, create=True, mode=request.mode,
                             update=request.confirm_update is not None)
    with closing(store.client):
        for start in range(0, len(docs), 32):
            batch = docs[start:start + 32]
            store.add_documents(batch)
            job.update(done=start + len(batch))
        job.update(message="正在核对主键和父块")
        store.client.flush(store.collection_name)
        verify(store, docs)


def run_job(request, directory, source_paths, resources):
    try:
        with resources:
            ingest(request, directory, source_paths)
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
def start(tasks: BackgroundTasks, request: IndexRequest):
    return schedule(tasks, request)


@app.post("/api/index/selected", status_code=202)
def start_selected(tasks: BackgroundTasks, options: Annotated[Json[SelectedIndexRequest], Form()],
                   x_st_rag: Annotated[Literal["index"], Header()],
                   files: Annotated[list[UploadFile], File()] = [],
                   attachments: Annotated[list[UploadFile], File()] = []):
    return schedule(tasks, options, files, attachments)


def schedule(tasks, request, files=(), attachments=()):
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "已有任务正在执行")
    try:
        with closing(database_client()) as client:
            exists = request.collection in client.list_collections()
        if exists and request.confirm_update != request.collection:
            raise HTTPException(409, "集合已存在，请再次确认按主键更新")
        if not exists and request.confirm_update is not None:
            raise HTTPException(409, "待更新集合已不存在，请刷新后重新确认")
        directory, sources = Config.DATA_DIR, None
        with ExitStack() as resources:
            if isinstance(request, SelectedIndexRequest):
                root = staging_root(Config)
                root.mkdir(parents=True, exist_ok=True)
                directory = resources.enter_context(TemporaryDirectory(dir=root))
                sources = stage_files(Config, Path(directory), request.documents, files, attachments)
            job.update(state="running", done=0, total=0, collection=request.collection, message="正在读取文档")
            # 响应结束后上传流可能已关闭，后台任务只接收副本并负责清理。
            tasks.add_task(run_job, request, directory, sources, resources.pop_all())
        return progress()
    except HTTPException:
        operation.release()
        raise
    except Exception as exc:
        operation.release()
        logger.exception("准备向量化任务失败")
        raise HTTPException(503, "无法检查集合或暂存文件，请检查后端日志") from exc


if __name__ == "__main__":
    import uvicorn

    # 按实际 TCP 对端执行 IP 白名单，忽略请求中的转发地址。
    uvicorn.run(app, host=os.getenv("ST_RAG_HOST", Config.LISTEN_HOST),
                port=int(os.getenv("ST_RAG_PORT", "8001")), proxy_headers=False)
