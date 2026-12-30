"""集合的向量空间标识。仅从本机配置获取服务地址和密钥。"""

import hashlib
from importlib.util import find_spec
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pymilvus import DataType

from base.config import MODEL_NAME_PATTERN, SERVICE_ID_PATTERN, ModelAPI

PROPERTY = "st_rag_metadata"
LOCAL_TAG = "st-rag:local:bge-m3"
API_PREFIX = "st-rag:api:"
LOCAL_MODEL = "BAAI/bge-m3"
REQUIRED = {
    "id",
    "text",
    "source",
    "timestamp",
    "parent_id",
    "parent_content",
    "dense_vector",
    "sparse_vector",
}


def fingerprint(api: ModelAPI, dimensions: int):
    identity = f"{api.provider}\0{api.url}\0{api.model}\0{dimensions}"
    return hashlib.sha256(identity.encode()).hexdigest()


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Embedding(Record):
    provider: Literal["local", "api", "dashscope"]
    model: str = Field(pattern=MODEL_NAME_PATTERN)
    dimensions: int = Field(ge=2, le=32768)
    service_id: str | None = Field(default=None, pattern=SERVICE_ID_PATTERN)
    fingerprint: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    revision: str = Field(default="", pattern=r"^[a-zA-Z0-9_.-]{0,128}$")

    def resolve(self, config) -> ModelAPI | None:
        if self.provider == "local":
            if self.revision != config.EMBEDDING_LOCAL_REVISION:
                raise ValueError("本地 BGE-M3 权重版本与集合不符，请恢复原模型和版本标识")
            return None
        api = config.embedding_api(self.service_id, self.provider, self.model)
        if self.fingerprint != fingerprint(api, self.dimensions):
            raise ValueError(f"向量服务 {self.service_id} 的地址或模型与建库时不符，请恢复原服务配置")
        return api


class Retrieval(Record):
    sparse_type: Literal["bm25", "model"]
    metric_type: Literal["IP"]


class Metadata(Record):
    app: Literal["st-rag"]
    version: Literal[2]
    embedding: Embedding
    retrieval: Retrieval
    chat_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    def serialize(self):
        return self.model_dump_json(exclude_none=True)


def build_metadata(config, dimensions, bm25, *, api, service_id=None, chat_id=None):
    if api:
        embedding = Embedding(
            provider=api.provider,
            model=api.model,
            service_id=service_id,
            dimensions=dimensions,
            fingerprint=fingerprint(api, dimensions),
        )
    else:
        embedding = Embedding(
            provider="local",
            model=LOCAL_MODEL,
            dimensions=dimensions,
            revision=config.EMBEDDING_LOCAL_REVISION,
        )
    return Metadata(
        app="st-rag",
        version=2,
        embedding=embedding,
        retrieval=Retrieval(sparse_type="bm25" if bm25 else "model", metric_type="IP"),
        chat_id=chat_id,
    )


def check_structure(schema, dense, sparse):
    fields = {f["name"]: f for f in schema["fields"]}
    floors = {"start_floor", "end_floor"}
    if (
        not REQUIRED <= fields.keys()
        or schema.get("auto_id")
        or not fields["id"].get("is_primary")
        or fields["dense_vector"]["type"] != DataType.FLOAT_VECTOR
        or fields["sparse_vector"]["type"] != DataType.SPARSE_FLOAT_VECTOR
        or any(
            fields[key]["type"] != DataType.VARCHAR for key in REQUIRED - {"dense_vector", "sparse_vector"}
        )
        or ("progress" in fields and fields["progress"]["type"] != DataType.DOUBLE)
        or (
            floors.intersection(fields)
            and ("progress" in fields or any(fields.get(k, {}).get("type") != DataType.INT64 for k in floors))
        )
    ):
        raise ValueError("所选集合与本扩展的字段或主键不兼容")
    if (
        not dense
        or not sparse
        or dense.get("index_type") not in ("FLAT", "IVF_FLAT", "HNSW")
        or dense.get("metric_type") != "IP"
        or sparse.get("metric_type") not in ("BM25", "IP")
    ):
        raise ValueError("不支持的集合索引")
    return int(fields["dense_vector"]["params"]["dim"]), sparse["metric_type"] == "BM25"


def adapt_mode(mode, bm25):
    if mode == "dense" or mode in (("bm25", "dense_bm25") if bm25 else ("sparse", "dense_sparse")):
        return mode
    return "dense_bm25" if bm25 else "dense_sparse"


def read_metadata(config, schema, dimensions, bm25, *, confirm_local=False):
    tag = schema.get("description") or ""
    extra = (schema.get("properties") or {}).get(PROPERTY)
    has_floors = any(f["name"] == "start_floor" for f in schema.get("fields", []))
    if extra is not None or tag.startswith("{"):
        try:
            raw = extra if extra is not None else tag
            data = Metadata.model_validate_json(raw)
        except ValidationError:
            raise ValueError("无法识别集合元数据，请检查格式与版本") from None
        if "fields" in schema and bool(data.chat_id) != has_floors:
            raise ValueError("聊天标识与消息楼层字段不匹配")
        emb = data.embedding
        if emb.provider == "local":
            if emb.model != LOCAL_MODEL or emb.service_id or emb.fingerprint:
                raise ValueError("不支持的本地模型标识")
            original = LOCAL_TAG
        else:
            if not emb.service_id or not emb.fingerprint or emb.revision:
                raise ValueError("集合缺少有效的服务或模型标识")
            original = API_PREFIX + emb.fingerprint
        if extra is not None and tag not in (original, raw) and not (not tag and emb.provider == "local"):
            raise ValueError("集合描述与补全的模型信息冲突")
        if emb.dimensions != dimensions or (data.retrieval.sparse_type == "bm25") != bm25:
            raise ValueError("集合元数据与向量维度或稀疏索引不匹配")
        if emb.provider == "api" and not bm25:
            raise ValueError("兼容向量 API 与模型稀疏索引不兼容")
        return "v2", data
    if has_floors:
        raise ValueError("聊天集合缺少聊天标识")
    if tag == LOCAL_TAG or not tag:
        if dimensions != 1024:
            raise ValueError("历史集合维度不符合 BGE-M3，无法确认原模型")
        if not tag and not confirm_local:
            raise ValueError("集合没有模型标记，请确认原模型为本地 BGE-M3 后补全模型信息")
        return "legacy_local", build_metadata(config, dimensions, bm25, api=None)
    if tag.startswith(API_PREFIX):
        matches = [
            (sid, api)
            for sid, api in config.embedding_candidates()
            if API_PREFIX + fingerprint(api, dimensions) == tag
        ]
        if len(matches) != 1:
            raise ValueError("无法唯一匹配旧集合的向量模型，请检查原服务地址和历史模型列表")
        service_id, api = matches[0]
        if api.provider == "api" and not bm25:
            raise ValueError("原向量模型不支持稀疏索引")
        return "legacy_api", build_metadata(config, dimensions, bm25, api=api, service_id=service_id)
    raise ValueError("集合描述不属于本扩展，无法识别向量模型")


def collection_info(config, schema, dense, sparse):
    info: dict = {"metadata": "incompatible"}
    try:
        dim, bm25 = check_structure(schema, dense, sparse)
        info["mode"] = "dense_bm25" if bm25 else "dense_sparse"
        if not schema.get("description") and PROPERTY not in (schema.get("properties") or {}) and dim == 1024:
            info["metadata"] = "unmarked"
        info["metadata"], data = read_metadata(config, schema, dim, bm25)
        describe_embedding(config, info, data)
    except ValueError as exc:
        info["error"] = str(exc)
    return info


def describe_embedding(config, info, data):
    if data.chat_id:
        info.update(kind="chat", chat_id=data.chat_id)
    emb = data.embedding
    status = emb.model_dump(include={"provider", "model", "service_id", "dimensions"})
    status.update(host=None, available=False)
    info["embedding"] = status
    api = emb.resolve(config)
    if api:
        status.update(host=urlsplit(api.url).hostname, available=bool(api.key))
    else:
        status["available"] = (
            find_spec("milvus_model") is not None
            and (Path(config.EMBEDDING_MODEL_PATH) / "sparse_linear.pt").is_file()
        )


def complete_metadata(client, name, config):
    schema = client.describe_collection(name)
    dim, bm25 = check_structure(
        schema, client.describe_index(name, "dense_vector"), client.describe_index(name, "sparse_vector")
    )
    kind, data = read_metadata(config, schema, dim, bm25, confirm_local=True)
    if kind == "v2":
        raise ValueError("集合已有模型信息，不允许重新绑定")
    data.embedding.resolve(config)
    # 属性不会覆盖旧描述或改动向量，旧服务仍可读取原标记。
    client.alter_collection_properties(name, properties={PROPERTY: data.serialize()})
    updated = client.describe_collection(name)
    if (
        updated.get("collection_id") != schema.get("collection_id")
        or (updated.get("properties") or {}).get(PROPERTY) != data.serialize()
    ):
        raise ValueError("未能确认模型信息已保存，请刷新集合并检查 Milvus 版本")
