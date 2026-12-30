"""本地 SillyTavern RAG 服务。使用单个 Uvicorn worker。"""

import os
import re
import socket
from contextlib import ExitStack, closing, contextmanager
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, Json, field_validator
from pymilvus.exceptions import MilvusException

from base import Config, logger
from index_files import available_documents, stage_files, staging_root
from model_settings import (
    KeyScope,
    ModelSettings,
    default_index_mode,
    local_rerank_available,
    model_status,
    require_local,
)
from rag.core import sqlite_store
from rag.core.chat_memory import process_chat
from rag.core.collection_metadata import collection_info, complete_metadata
from rag.core.ingestion import ingest
from rag.core.migration import migrate
from rag.core.model_api import ModelAPIError
from rag.core.vector_store import (
    COLLECTION_PATTERN,
    collection_exists,
    collection_names,
    collection_schema,
    database_client,
    drop_collection,
    get_vector_store,
    preview_children,
    validate_embedding_mode,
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
            if address is None or not (
                address.is_loopback or any(address in net for net in Config.ALLOWED_CLIENTS)
            ):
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
job = {"state": "idle", "done": 0, "total": 0, "message": "等待向量化"}


class SearchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    hybrid_mode: Literal["dense_sparse", "dense_bm25", "dense", "sparse", "bm25"]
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


class Retrieval(SearchOptions):
    dense_index: Literal["FLAT", "IVF_FLAT", "HNSW"] = "IVF_FLAT"
    chunk_strategy: Literal["auto", "recursive", "semantic"] = "auto"
    parent_chunk_size: int = Field(ge=1, le=16000)
    child_chunk_size: int = Field(ge=1, le=16000)
    chunk_overlap: int = Field(ge=0, le=15999)


Storage = Literal["milvus", "sqlite"]
CollectionName = Annotated[str, Field(pattern=COLLECTION_PATTERN)]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    floor: int = Field(ge=0, le=2**53 - 1)
    name: str
    role: Literal["user", "assistant"]
    text: str = Field(pattern=r"\S")


CHAT_DEFAULTS = SearchOptions(
    hybrid_mode="dense_bm25",
    retrieval_k=10,
    candidate_m=5,
    dense_k=0,
    sparse_k=0,
    dense_weight=0.7,
    sparse_weight=0.3,
    nprobe=16,
    sparse_drop_ratio=0,
    rerank_enabled=False,
)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    storage: Storage
    chat_id: str = Field(pattern=r"\S")
    action: Literal["sync", "recall", "preview"]
    messages: list[ChatMessage]
    chunk_size: int = Field(default=1, ge=1, le=100)
    overlap: int = Field(default=0, ge=0, le=99)
    query: str = Field(default="", max_length=4096)
    search: SearchOptions = CHAT_DEFAULTS

    @field_validator("search", mode="before")
    @classmethod
    def search_defaults(cls, value):
        return CHAT_DEFAULTS.model_dump() | value if isinstance(value, dict) else value


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    storage: Storage = "milvus"
    collection: CollectionName
    mode: Literal["dense_sparse", "dense_bm25"] = Field(default_factory=lambda: default_index_mode(Config))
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
    storage: Storage = "milvus"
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


def rerank_available():
    if Config.RERANK_API:
        return bool(Config.RERANK_API.key)
    return local_rerank_available(Config)


@app.get("/api/config")
def settings():
    return {
        "storage_types": ["sqlite", "milvus"],
        "chat_memory": True,
        "retrieval": {key: getattr(Config, key.upper()) for key in Retrieval.model_fields},
        "device": Config.DEVICE,
        "rerank_available": rerank_available(),
        "models": model_status(Config),
    }


@app.put("/api/models")
def configure_models(request: Request, data: ModelSettings):
    require_local(request)
    with exclusive():
        changes = {"model": data.model_dump()}
        retrieval = {}
        if data.rerank_provider == "local" and not local_rerank_available(Config):
            retrieval["rerank_enabled"] = False
        if retrieval:
            changes["retrieval"] = retrieval
        try:
            Config.update(changes)
        except ValueError as exc:
            raise HTTPException(422, "无法保存模型参数，请检查后端配置") from exc
        except OSError as exc:
            raise HTTPException(503, "无法写入后端配置，请检查目录权限") from exc
        return settings()


@app.put("/api/model-keys/{scope}")
@app.delete("/api/model-keys/{scope}")
async def manage_key(request: Request, scope: KeyScope, service: str = "default"):
    require_local(request)
    # 不交给 Pydantic 解析密钥，避免自动的 422 错误回显原始输入。
    value = None
    if request.method == "PUT":
        if scope == "shared" and not Config.SHARED_KEY_ALLOWED:
            raise HTTPException(422, "服务来源不同，请分别保存向量与重排密钥")
        raw = bytearray()
        async for chunk in request.stream():
            if not chunk.isascii() or len(raw) + len(chunk) > 2048:
                raise HTTPException(422, "无效的 API 密钥")
            raw.extend(chunk)
        value = raw.decode("ascii").strip()
    with exclusive():
        try:
            Config.save_key(scope, value, service=service)
        except ValueError as exc:
            raise HTTPException(422, "请检查密钥或后端密钥文件格式") from exc
        except OSError as exc:
            raise HTTPException(503, "无法写入后端密钥文件，请检查目录权限") from exc
        return settings()


@app.put("/api/config")
def configure(data: Retrieval, scope: Literal["all", "index", "search"] = "all"):
    with exclusive():
        index_fields = {
            "chunk_strategy",
            "parent_chunk_size",
            "child_chunk_size",
            "chunk_overlap",
            "dense_index",
        }
        changes = data.model_dump()
        if scope != "all":
            changes = {k: v for k, v in changes.items() if (k in index_fields) == (scope == "index")}
        if scope != "index" and data.rerank_enabled and not rerank_available():
            raise HTTPException(422, "未配置重排 API 密钥" if Config.RERANK_API else "未安装重排模型")
        if scope != "search" and data.child_chunk_size > data.parent_chunk_size:
            raise HTTPException(422, "子块不能大于父块")
        if scope != "index" and data.candidate_m > data.retrieval_k:
            raise HTTPException(422, "返回父块数不能超过召回数")
        try:
            Config.update({"retrieval": changes})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "无法写入后端配置，请检查目录权限") from exc
        return settings()


@app.get("/api/storage")
def storage_status():
    try:
        with socket.create_connection((Config.MILVUS_HOST, Config.MILVUS_PORT), timeout=1):
            pass
        with closing(database_client()) as client:
            _ = client.list_collections(timeout=2)
        available = True
    except (MilvusException, OSError, RuntimeError, ValueError):
        available = False
    return {"milvus": available}


@app.get("/api/collections")
def collections(storage: Storage = "milvus"):
    try:
        if storage == "sqlite":
            return sqlite_store.catalog(Config)
        with closing(database_client()) as client:
            names = sorted(collection_names(client))
            indexes = {}
            details = {}
            for name in names:
                # 单个外部集合缺少索引或元数据不可读时，仍应显示所有真实名称。
                info = details[name] = {}
                try:
                    info["rows"] = client.get_collection_stats(name)["row_count"]
                    schema = collection_schema(client, name)
                    fields = schema["fields"]
                    info["progress"] = any(f["name"] == "progress" for f in fields)
                    available = client.list_indexes(name)
                    dense = sparse = None
                    if "dense_vector" in available:
                        dense = client.describe_index(name, "dense_vector")
                        indexes[name] = dense["index_type"]
                    if "sparse_vector" in available:
                        sparse = client.describe_index(name, "sparse_vector")
                        info["sparse_metric"] = sparse["metric_type"]
                    info.update(collection_info(Config, schema, dense, sparse))
                except (MilvusException, RuntimeError, OSError, KeyError, TypeError, ValueError):
                    info.update(metadata="incompatible", error="无法读取集合的字段或索引信息")
                    logger.warning("集合 %s 的部分信息无法读取", name, exc_info=True)
            return {
                "database": Config.MILVUS_DATABASE,
                "names": names,
                "indexes": indexes,
                "details": details,
            }
    except Exception as exc:
        logger.exception("读取集合失败")
        raise HTTPException(503, f"无法读取 {storage} 集合") from exc


class MetadataConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm: CollectionName


@app.put("/api/collections/{name}/metadata")
def confirm_metadata(
    request: Request, name: CollectionName, data: MetadataConfirmation, storage: Literal["milvus"] = "milvus"
):
    require_local(request)
    with exclusive():
        if data.confirm != name:
            raise HTTPException(422, "请确认要补全模型信息的集合名称")
        try:
            with closing(database_client()) as client:
                if name not in collection_names(client):
                    raise HTTPException(404, "集合不存在")
                complete_metadata(client, name, Config)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (MilvusException, RuntimeError, OSError, KeyError, TypeError) as exc:
            logger.exception("无法补全集合的模型信息")
            raise HTTPException(503, "无法补全模型信息，请刷新集合并检查 Milvus 是否支持自定义属性") from exc
        return {"collection": name, "metadata": "v2"}


@app.delete("/api/collections/{name}")
def delete_collection(name: CollectionName, confirm: CollectionName, storage: Storage = "milvus"):
    with exclusive():
        if confirm != name:
            raise HTTPException(422, "请确认要删除的集合名称")
        try:
            if storage == "sqlite":
                sqlite_store.drop(Config, name)
            else:
                drop_collection(name)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        except Exception as exc:
            logger.exception("删除集合失败")
            raise HTTPException(503, "删除集合失败，请检查后端日志") from exc
        return {"deleted": name}


@app.post("/api/progress-preview")
def progress_preview(data: ProgressRange):
    # 独立的只读连接，拖动滑条不会占用聊天召回的互斥锁。
    if job["state"] == "running":
        raise HTTPException(409, "入库期间暂停预览")
    try:
        if data.storage == "sqlite":
            return sqlite_store.preview(Config, data.collection, data.progress_min, data.progress_max)
        with closing(database_client()) as client:
            return preview_children(client, data.collection, data.progress_min, data.progress_max)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("进度预览失败")
        raise HTTPException(503, "进度预览失败，请检查后端日志") from exc


@app.post("/api/recall")
def recall(data: Query):
    with exclusive():
        try:
            store = get_vector_store(data.collection, storage=data.storage, create=False)
            with closing(store):
                docs = store.hybrid_search_with_rerank(
                    data.query, progress_min=data.progress_min, progress_max=data.progress_max
                )
        except ModelAPIError as exc:
            raise HTTPException(502, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logger.exception("召回失败")
            raise HTTPException(503, "召回失败，请检查模型和后端日志") from exc
        return {
            "items": [
                {
                    "text": d.page_content,
                    "source": store.collection_name,
                    "progress": d.metadata.get("progress"),
                }
                for d in docs
            ]
        }


@app.post("/api/chat-memory")
def chat_memory(data: ChatRequest, x_st_rag: Annotated[Literal["index"], Header()]):
    # 同步及召回在同一次加锁中完成，避免其他请求在中间改写对应聊天或模型。
    with exclusive():
        try:
            return process_chat(Config, data)
        except ModelAPIError as exc:
            raise HTTPException(502, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logger.exception("聊天记忆处理失败")
            raise HTTPException(503, "聊天记忆处理失败，请检查模型和后端日志") from exc


class CopyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    storage: Storage
    collection: CollectionName
    target: CollectionName
    confirm: CollectionName


def run_copy(data):
    try:
        migrate(Config, data.storage, data.collection, data.target, job.update)
        job.update(state="success", message="复制并校验完成，原集合已保留")
    except Exception as exc:  # noqa: BLE001 - 后台任务必须报告终态并释放锁。
        logger.exception("复制集合失败")
        job.update(
            state="error", message=str(exc) if isinstance(exc, ValueError) else "复制失败，请检查后端日志"
        )
    finally:
        operation.release()


@app.post("/api/collections/copy", status_code=202)
def copy_collection(
    tasks: BackgroundTasks, data: CopyRequest, x_st_rag: Annotated[Literal["index"], Header()]
):
    if data.confirm != data.collection:
        raise HTTPException(422, "请确认要复制的集合名称")
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "已有任务正在执行")
    try:
        target = "milvus" if data.storage == "sqlite" else "sqlite"
        if not collection_exists(data.collection, data.storage, database_client):
            raise HTTPException(404, "源集合不存在")
        if collection_exists(data.target, target, database_client):
            raise HTTPException(409, "目标已存在，请更换名称")
        job.update(
            state="running", done=0, total=0, storage=target, collection=data.target, message="正在复制集合"
        )
        tasks.add_task(run_copy, data)
        return progress()
    except HTTPException:
        operation.release()
        raise
    except Exception as exc:
        operation.release()
        raise HTTPException(503, "无法检查源集合或目标数据库") from exc


def run_job(request, directory, source_paths, resources):
    try:
        with resources:
            ingest(
                request.collection,
                directory,
                storage=request.storage,
                mode=request.mode,
                update=request.confirm_update is not None,
                source_paths=source_paths,
                progress=job.update,
            )
        job.update(state="success", message="已入库并校验")
    except Exception as exc:  # noqa: BLE001 - 后台任务必须将任意加载器异常转换为终态并释放互斥锁。
        logger.exception("向量化失败")
        job.update(
            state="error",
            message=str(exc) if isinstance(exc, (ValueError, ModelAPIError)) else "入库失败，请检查后端日志",
        )
    finally:
        operation.release()


@app.get("/api/index")
def progress():
    return job.copy()


@app.post("/api/index", status_code=202)
def start(tasks: BackgroundTasks, request: IndexRequest):
    return schedule(tasks, request)


@app.post("/api/index/selected", status_code=202)
def start_selected(
    tasks: BackgroundTasks,
    options: Annotated[Json[SelectedIndexRequest], Form()],
    x_st_rag: Annotated[Literal["index"], Header()],
    files: Annotated[list[UploadFile] | None, File()] = None,
    attachments: Annotated[list[UploadFile] | None, File()] = None,
):
    return schedule(tasks, options, files or (), attachments or ())


def schedule(tasks, request, files=(), attachments=()):
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "已有任务正在执行")
    try:
        if request.confirm_update is None:
            try:
                validate_embedding_mode(request.mode, create=True)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        exists = collection_exists(request.collection, request.storage, database_client)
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
            job.update(
                state="running",
                done=0,
                total=0,
                storage=request.storage,
                collection=request.collection,
                message="正在读取文档",
            )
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


def serve():
    import uvicorn

    Config.check_private_directory()
    # 按实际 TCP 对端执行 IP 白名单，忽略请求中的转发地址。
    uvicorn.run(
        app,
        host=os.getenv("ST_RAG_HOST", Config.LISTEN_HOST),
        port=int(os.getenv("ST_RAG_PORT", "8001")),
        proxy_headers=False,
    )


if __name__ == "__main__":
    serve()
