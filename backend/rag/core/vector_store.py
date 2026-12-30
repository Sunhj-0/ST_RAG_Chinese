import hashlib
import re
from abc import ABC, abstractmethod
from contextlib import closing
from functools import cached_property, lru_cache
from typing import Any

import numpy as np
from langchain_core.documents import Document
from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    WeightedRanker,
)

from base import Config, logger
from rag.core.collection_metadata import REQUIRED, adapt_mode, build_metadata, check_structure, read_metadata
from rag.core.embedding_provider import get_embeddings, sparse_rows
from rag.core.model_api import rerank_scores


def document_id(doc):
    # 固定的旧主键前缀，仅用于兼容历史记录。
    key = f"memory\0{doc.page_content}"
    return doc.metadata.get("duplicate_id") or hashlib.sha256(key.encode()).hexdigest()


COLLECTION_PATTERN = r"^[a-zA-Z_][a-zA-Z_0-9]{0,254}$"


def database_client():
    return MilvusClient(
        uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}", db_name=Config.MILVUS_DATABASE, timeout=5
    )


def collection_exists(name, storage, client_factory=database_client):
    if storage == "sqlite":
        from rag.core.sqlite_store import collection_path

        return collection_path(Config, name).exists()
    with closing(client_factory()) as client:
        return name in collection_names(client)


def collection_names(client) -> list[str]:
    # pymilvus 同步、异步客户端共用部分类型声明，此处只使用同步接口。
    return client.list_collections()


def collection_schema(client, name) -> dict:
    return client.describe_collection(name)


def preview_children(client, collection, lower, upper):
    fields = {f["name"] for f in collection_schema(client, collection)["fields"]}
    if "progress" not in fields:
        raise ValueError("旧集合缺少进度字段，无法预览")
    if not {"id", "text", "parent_id", "parent_content"} <= fields:
        raise ValueError("集合缺少父子块字段，无法预览")
    client.load_collection(collection)
    # 分批读取位置，避免普通 query 的行数上限，只为端点读取正文。
    left = right = None
    with closing(
        client.query_iterator(
            collection_name=collection,
            batch_size=4096,
            output_fields=["id", "progress"],
            filter=f"progress >= {lower} and progress <= {upper}",
            consistency_level="Strong",
        )
    ) as iterator:
        while batch := iterator.next():
            for row in batch:
                point = (row["progress"], row["id"])
                if left is None or point < left:
                    left = point
                if right is None or point > right:
                    right = point
    if left is None or right is None:
        return {"left": None, "right": None}
    rows = client.get(
        collection,
        ids=list(dict.fromkeys([left[1], right[1]])),
        output_fields=["id", "text", "progress"],
        consistency_level="Strong",
    )
    items = {(r["progress"], r["id"]): {"text": r["text"], "progress": r["progress"]} for r in rows}
    return {"left": items.get(left), "right": items.get(right)}


def drop_collection(name):
    client = database_client()
    try:
        if name not in collection_names(client):
            raise ValueError("集合不存在")
        client.drop_collection(name)
    finally:
        client.close()


def validate_embedding_mode(mode, *, create=False):
    api = Config.EMBEDDING_API
    if not api or (mode == "bm25" and not create):
        return
    if api.provider == "api" and mode in ("dense_sparse", "sparse"):
        raise ValueError("兼容向量 API 仅提供稠密向量，请选择 dense_bm25 或 dense，或使用 DashScope 原生接口")
    if not api.key:
        raise ValueError("未配置向量 API 密钥，请检查后端配置和环境变量")


def get_vector_store(
    collection, *, storage="milvus", create=False, mode=None, update=False, chat_id=None, config=None
):
    # 每次打开都复核集合身份和当前密钥，模型权重、HTTP 连接池仍独立缓存。
    if storage == "sqlite":
        from rag.core.sqlite_store import SQLiteStore

        return SQLiteStore(
            config or Config, collection, mode=mode, create=create, update=update, chat_id=chat_id
        )
    if storage != "milvus":
        raise ValueError("未知存储方式")
    return VectorStore(
        collection_name=collection, mode=mode, create=create, update=update, config=config, chat_id=chat_id
    )


@lru_cache(maxsize=1)
def _reranker(path, device):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ValueError("本地重排需要完整后端环境，请改用 API 或按 docs/models.md 安装本地版") from exc

    return CrossEncoder(path, device=device)


def _rank_parents(query, hits, config=None):
    config = config or Config
    parents = {}
    for hit in hits:
        entity = hit["entity"]
        key = entity["parent_id"]
        if key not in parents:
            parents[key] = Document(page_content=entity["parent_content"], metadata=dict(entity))
        elif entity.get("progress") is not None:
            meta = parents[key].metadata
            if meta.get("progress") is None or entity["progress"] > meta["progress"]:
                meta["progress"] = entity["progress"]
    docs = list(parents.values())
    limit = config.CANDIDATE_M
    if config.RERANK_ENABLED and len(docs) > 1:
        if config.RERANK_API:
            scores = rerank_scores(config.RERANK_API, query, [doc.page_content for doc in docs])
        else:
            model = _reranker(config.RERANK_MODEL_PATH, config.DEVICE)
            scores = model.predict([[query, doc.page_content] for doc in docs])
        docs = [
            doc for _, doc in sorted(zip(scores, docs, strict=True), key=lambda pair: pair[0], reverse=True)
        ]
    return docs[:limit]


def create_milvus_collection(client, name, index, metadata, has_progress=True):
    dim = metadata.embedding.dimensions
    bm25 = metadata.retrieval.sparse_type == "bm25"
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=metadata.serialize())
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dim)
    for field, size in (("parent_id", 100), ("parent_content", 65535), ("source", 255), ("timestamp", 50)):
        schema.add_field(field, DataType.VARCHAR, max_length=size)
    if metadata.chat_id:
        schema.add_field("start_floor", DataType.INT64)
        schema.add_field("end_floor", DataType.INT64)
    elif has_progress:
        schema.add_field("progress", DataType.DOUBLE)
    params = {"IVF_FLAT": {"nlist": 128}, "HNSW": {"M": 16, "efConstruction": 200}, "FLAT": {}}
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="dense_vector", index_type=index, metric_type="IP", params=params[index])
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    if bm25:
        schema.add_field(
            "text",
            DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            analyzer_params={"type": "chinese"},
        )
        schema.add_function(
            Function(
                name="text_bm25",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse_vector"],
            )
        )
    else:
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
    indexes.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25" if bm25 else "IP",
    )
    client.create_collection(collection_name=name, schema=schema, index_params=indexes)


class BaseStore(ABC):
    client: Any

    @abstractmethod
    def write_rows(self, rows): ...

    @abstractmethod
    def search(self, query, vectors, k, lower, upper, /) -> list: ...

    @abstractmethod
    def flush(self): ...

    @abstractmethod
    def parent_ids(self, ids): ...

    def __init__(
        self, collection_name, mode, index, create, path=None, device=None, *, config=None, chat_id=None
    ):
        self.config = config or Config
        if not collection_name or not re.fullmatch(COLLECTION_PATTERN, collection_name):
            raise ValueError("请明确指定有效的集合名称")
        self.writable = create
        self.mode = mode or self.config.HYBRID_MODE
        self.index = index or self.config.DENSE_INDEX
        if chat_id is not None and not re.fullmatch(r"[a-f0-9]{64}", chat_id):
            raise ValueError("无效的聊天标识")
        self.chat_id = chat_id
        self.has_progress = chat_id is None
        self.embedding = None
        self.collection_name = collection_name
        self.path, self.device = path, device

    def close(self):
        self.client.close()

    def _new_metadata(self):
        api = self.config.EMBEDDING_API
        if api and api.provider == "api" and self.mode in ("dense_sparse", "sparse"):
            self.mode = "dense_bm25"
        validate_embedding_mode(self.mode, create=True)
        self.bm25 = self.mode in ("dense_bm25", "bm25") or (self.mode == "dense" and bool(api))
        dim = int(self.embedding_function.dim["dense"])
        return build_metadata(
            self.config,
            dim,
            self.bm25,
            api=api,
            service_id=self.config.EMBEDDING_SERVICE,
            chat_id=self.chat_id,
        )

    def _check_chat(self, metadata):
        if metadata.chat_id != self.chat_id:
            raise ValueError("聊天标识不符，文档与不同聊天的集合不能混用")

    def _require_chat_write(self):
        if not self.writable or not self.chat_id:
            raise ValueError("只允许在当前聊天的写入连接上同步消息")

    def _use_metadata(self, metadata):
        self._check_chat(metadata)
        self.embedding = metadata.embedding
        # 只读 BM25 预览、无新增消息的同步都无需加载向量模型。
        if not self.chat_id or self.mode != "bm25":
            _ = self.embedding_function

    @cached_property
    def embedding_function(self):
        model = get_embeddings(self.path, self.device, embedding=self.embedding)
        if self.embedding is not None and int(model.dim["dense"]) != self.embedding.dimensions:
            raise ValueError("已有集合向量维度与原模型不匹配")
        return model

    def add_documents(self, documents):
        if not self.writable:
            raise ValueError("检索连接不允许写入集合")
        for start in range(0, len(documents), 32):
            batch = documents[start : start + 32]
            texts = [doc.page_content for doc in batch]
            vectors = self.embedding_function.encode_documents(texts)
            rows = []
            for doc, vector in zip(batch, vectors["dense"], strict=True):
                meta = doc.metadata
                rows.append(
                    {
                        "id": document_id(doc),
                        **(
                            {"start_floor": meta["start_floor"], "end_floor": meta["end_floor"]}
                            if self.chat_id
                            else {"progress": meta["progress"]}
                        ),
                        "text": doc.page_content,
                        "dense_vector": np.asarray(vector, dtype=np.float32),
                        "parent_id": meta["parent_id"],
                        "parent_content": meta["parent_content"],
                        "source": self.collection_name,
                        "timestamp": meta.get("timestamp", "unknown"),
                    }
                )
            if not self.bm25:
                for row, sparse in zip(rows, sparse_rows(vectors["sparse"]), strict=True):
                    row["sparse_vector"] = sparse
            self.write_rows(rows)
        logger.info("已写入 %d 个文档块", len(documents))

    def hybrid_search_with_rerank(
        self,
        query,
        k=None,
        *,
        progress_min: float = 0,
        progress_max: float = 1,
        allowed_parents: set[str] | None = None,
    ):
        k = self.config.RETRIEVAL_K if k is None else k
        if (progress_min != 0 or progress_max != 1) and not self.has_progress:
            raise ValueError("旧集合不支持进度筛选，请重新入库")
        vectors = {} if self.mode == "bm25" else self.embedding_function.encode_queries([query])
        hits = self.search(query, vectors, k, progress_min, progress_max)
        if allowed_parents is not None:
            # 预览不能同步库，编辑或删除的旧消息也不能发送给重排服务。
            hits = [hit for hit in hits if hit["entity"]["parent_id"] in allowed_parents]
        docs = _rank_parents(query, hits, self.config)
        for doc in docs:
            doc.metadata["source"] = self.collection_name
        return docs


class VectorStore(BaseStore):
    def __init__(
        self,
        host=None,
        port=None,
        database=None,
        collection_name=None,
        mode=None,
        path=None,
        device=None,
        index=None,
        create=False,
        update=False,
        config=None,
        chat_id=None,
    ):
        super().__init__(collection_name, mode, index, create, path, device, config=config, chat_id=chat_id)
        self.client = MilvusClient(
            uri=f"http://{host or Config.MILVUS_HOST}:{port or Config.MILVUS_PORT}",
            db_name=database or Config.MILVUS_DATABASE,
            timeout=5,
        )
        try:
            self._open(create, update)
        except Exception:
            self.client.close()
            raise

    def _open(self, create, update):
        name = self.collection_name
        if not self.client.has_collection(name):
            if not create or update:
                raise ValueError("集合不存在，请刷新列表后重试")
            create_milvus_collection(self.client, name, self.index, self._new_metadata())
        else:
            if create and not update:
                raise ValueError("集合已存在，请再次确认按主键更新")
            schema = collection_schema(self.client, name)
            fields = {f["name"]: f for f in schema["fields"]}
            if not REQUIRED <= fields.keys():
                raise ValueError("所选集合与本扩展的字段不兼容")
            dense = self.client.describe_index(name, "dense_vector")
            sparse = self.client.describe_index(name, "sparse_vector")
            dim, self.bm25 = check_structure(schema, dense, sparse)
            self.has_progress = "progress" in fields
            self.index = dense["index_type"]
            self.mode = adapt_mode(self.mode, self.bm25)
            if create:
                if not self.has_progress and "start_floor" not in fields and not self.chat_id:
                    raise ValueError("旧集合缺少进度字段，请使用新名称重新入库")
                if int(fields["source"]["params"]["max_length"]) < len(name):
                    raise ValueError("已有集合来源字段长度不足，请更换集合")
            if create or self.mode != "bm25" or self.chat_id or "start_floor" in fields:
                _, metadata = read_metadata(self.config, schema, dim, self.bm25)
                self._use_metadata(metadata)
        self.client.load_collection(name)

    def write_rows(self, rows):
        if not self.writable:
            raise ValueError("检索连接不允许写入集合")
        self.client.upsert(collection_name=self.collection_name, data=rows)

    def chat_rows(self):
        if not self.chat_id:
            raise ValueError("当前集合不属于聊天记录")
        rows = {}
        with closing(
            self.client.query_iterator(
                collection_name=self.collection_name,
                batch_size=4096,
                output_fields=["id", "parent_id"],
                consistency_level="Strong",
            )
        ) as iterator:
            while batch := iterator.next():
                rows.update((row["id"], row["parent_id"]) for row in batch)
        return rows

    def delete_chat_rows(self, ids):
        self._require_chat_write()
        for start in range(0, len(ids), 512):
            self.client.delete(self.collection_name, ids=ids[start : start + 512])

    def flush(self):
        self.client.flush(self.collection_name)

    def parent_ids(self, ids):
        return self.client.get(
            self.collection_name, ids=ids, output_fields=["id", "parent_id"], consistency_level="Strong"
        )

    def search(self, query, vectors, k, progress_min, progress_max):
        config = self.config
        filters = []
        if progress_min != 0 or progress_max != 1:
            filters.extend([f"progress >= {progress_min}", f"progress <= {progress_max}"])
        expr = " and ".join(filters)
        fields = ["parent_id", "parent_content", "timestamp"]
        if self.chat_id:
            fields.extend(["start_floor", "end_floor"])
        consistency = {"consistency_level": "Strong"} if self.chat_id else {}
        if self.has_progress:
            fields.append("progress")
        routes = []
        if self.mode in ("dense", "dense_sparse", "dense_bm25"):
            limit = k if self.mode == "dense" else config.DENSE_K or k
            params = {
                "IVF_FLAT": {"nprobe": config.NPROBE},
                "FLAT": {},
                "HNSW": {"ef": max(config.EF, limit)},
            }
            routes.append(
                (
                    "dense_vector",
                    np.asarray(vectors["dense"], dtype=np.float32),
                    {"metric_type": "IP", "params": params[self.index]},
                    limit,
                )
            )
        if self.mode != "dense":
            data = [query] if self.bm25 else list(sparse_rows(vectors["sparse"]))
            param = (
                {"metric_type": "BM25", "params": {}}
                if self.bm25
                else {"metric_type": "IP", "params": {"drop_ratio_search": config.SPARSE_DROP_RATIO}}
            )
            routes.append(("sparse_vector", data, param, config.SPARSE_K or k))
        if len(routes) == 1:
            field, data, param, _ = routes[0]
            results = self.client.search(
                collection_name=self.collection_name,
                data=data,
                anns_field=field,
                filter=expr,
                search_params=param,
                limit=k,
                output_fields=fields,
                **consistency,
            )
        else:
            requests = [
                AnnSearchRequest(data=data, anns_field=field, expr=expr, limit=limit, param=param)
                for field, data, param, limit in routes
            ]
            results = self.client.hybrid_search(
                collection_name=self.collection_name,
                reqs=requests,
                ranker=WeightedRanker(config.DENSE_WEIGHT, config.SPARSE_WEIGHT),
                limit=k,
                output_fields=fields,
                **consistency,
            )
        return results[0]
