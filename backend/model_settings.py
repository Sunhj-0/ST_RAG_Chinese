"""扩展菜单可修改的模型设置。服务地址和环境变量名只允许后端管理员配置。"""

import re
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from base.config import MODEL_NAME_PATTERN, SERVICE_ID_PATTERN

ModelName = Annotated[str, Field(min_length=1, max_length=160, pattern=MODEL_NAME_PATTERN)]
KeyScope = Literal["shared", "embedding", "rerank"]


class ModelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    embedding_provider: Literal["local", "api", "dashscope"]
    embedding_service: str = Field(default="default", pattern=SERVICE_ID_PATTERN)
    embedding_model: ModelName
    embedding_dimensions: int = Field(ge=2, le=32768)
    rerank_provider: Literal["local", "api"]
    rerank_model: ModelName


def require_local(request: Request):
    # 管理操作仅限后端所在机器。反向代理不得转发这两类路由。
    local = ("localhost", "127.0.0.1", "::1")
    origin = request.headers.get("origin")
    if (
        not request.client
        or request.client.host not in local
        or request.url.hostname not in local
        or (origin and not re.fullmatch(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?", origin))
        or request.headers.get("x-st-rag") != "models"
    ):
        raise HTTPException(403, "模型和密钥管理仅允许本机 SillyTavern 访问")


def default_index_mode(config):
    dense_only = config.EMBEDDING_API and config.EMBEDDING_API.provider == "api"
    return "dense_bm25" if dense_only or config.HYBRID_MODE in ("dense_bm25", "bm25") else "dense_sparse"


def local_rerank_available(config):
    return find_spec("sentence_transformers") is not None and Path(config.RERANK_MODEL_PATH).is_dir()


def model_status(config):
    model = config.read()["model"]
    embedding = config.EMBEDDING_API
    rerank = config.RERANK_API
    return {
        "embedding": embedding.model if embedding else "BGE-M3",
        "embedding_provider": embedding.provider if embedding else "local",
        "embedding_available": bool(embedding.key)
        if embedding
        else find_spec("milvus_model") is not None
        and (Path(config.EMBEDDING_MODEL_PATH) / "sparse_linear.pt").is_file(),
        "rerank": rerank.model if rerank else "CrossEncoder",
        "rerank_provider": "api" if rerank else "local",
        "index_mode": default_index_mode(config),
        "embedding_model": model["embedding_model"],
        "embedding_dimensions": config.EMBEDDING_DIMENSIONS,
        "rerank_model": model["rerank_model"],
        "embedding_service": config.EMBEDDING_SERVICE,
        "embedding_services": config.EMBEDDING_SERVICES,
        "embedding_host": config.EMBEDDING_SERVICES[config.EMBEDDING_SERVICE]["host"],
        "rerank_host": urlsplit(model["rerank_url"]).hostname,
        "saved_keys": config.SAVED_KEYS,
        "shared_key_allowed": config.SHARED_KEY_ALLOWED,
    }
