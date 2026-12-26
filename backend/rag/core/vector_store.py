import hashlib
import re
from contextlib import closing
from functools import lru_cache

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
from rag.core.embedding_provider import get_embeddings, sparse_rows
from rag.core.model_api import rerank_scores


def document_id(doc):
    # 固定的旧主键前缀，仅用于兼容历史记录。
    key = f"memory\0{doc.page_content}"
    return doc.metadata.get("duplicate_id") or hashlib.sha256(key.encode()).hexdigest()


COLLECTION_PATTERN = r"^[a-zA-Z_][a-zA-Z_0-9]{0,254}$"


def database_client():
    return MilvusClient(
        uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}", db_name=Config.MILVUS_DATABASE
    )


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
        _store.cache_clear()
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


def _embedding_tag():
    api = Config.EMBEDDING_API
    if not api:
        return "st-rag:local:bge-m3"
    # 区分维度相同但向量空间不同的模型，集合描述中不保存服务地址和密钥。
    identity = f"{api.provider}\0{api.url}\0{api.model}\0{Config.EMBEDDING_DIMENSIONS}"
    return "st-rag:api:" + hashlib.sha256(identity.encode()).hexdigest()


def get_vector_store(collection, *, create=False, mode=None, update=False):
    mode = mode or Config.HYBRID_MODE
    if create:
        # 每次写入都重新核对目标和结构，不能复用上一次确认的写入权限。
        _store.cache_clear()
        return VectorStore(collection_name=collection, mode=mode, create=True, update=update)
    return _store(
        Config.MILVUS_HOST,
        Config.MILVUS_PORT,
        Config.MILVUS_DATABASE,
        collection,
        mode,
        Config.EMBEDDING_MODEL_PATH,
        Config.DEVICE,
        _embedding_tag(),
    )


@lru_cache(maxsize=1)
def _store(host, port, database, collection, mode, path, device, embedding_tag):
    return VectorStore(host, port, database, collection, mode, path, device)


@lru_cache(maxsize=1)
def _reranker(path, device):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ValueError("本地重排需要完整后端环境，请改用 API 或按 docs/models.md 安装本地版") from exc

    return CrossEncoder(path, device=device)


def _rank_parents(query, hits):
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
    limit = Config.CANDIDATE_M
    if Config.RERANK_ENABLED and len(docs) > 1:
        if Config.RERANK_API:
            scores = rerank_scores(Config.RERANK_API, query, [doc.page_content for doc in docs])
        else:
            model = _reranker(Config.RERANK_MODEL_PATH, Config.DEVICE)
            scores = model.predict([[query, doc.page_content] for doc in docs])
        docs = [
            doc for _, doc in sorted(zip(scores, docs, strict=True), key=lambda pair: pair[0], reverse=True)
        ]
    return docs[:limit]


class VectorStore:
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
    ):
        if not collection_name or not re.fullmatch(COLLECTION_PATTERN, collection_name):
            raise ValueError("请明确指定有效的集合名称")
        self.writable = create
        self.mode = mode or Config.HYBRID_MODE
        validate_embedding_mode(self.mode, create=create)
        self.bm25 = self.mode in ("dense_bm25", "bm25") or (
            self.mode == "dense" and bool(Config.EMBEDDING_API)
        )
        self.index = index or Config.DENSE_INDEX
        self.has_progress = True
        self.collection_name = collection_name
        self.path, self.device = path, device
        self.client = MilvusClient(
            uri=f"http://{host or Config.MILVUS_HOST}:{port or Config.MILVUS_PORT}",
            db_name=database or Config.MILVUS_DATABASE,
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
            self._create_collection(self.embedding_function.dim["dense"])
        else:
            if create and not update:
                raise ValueError("集合已存在，请再次确认按主键更新")
            schema = collection_schema(self.client, name)
            fields = {f["name"]: f for f in schema["fields"]}
            required = {
                "id",
                "text",
                "source",
                "timestamp",
                "parent_id",
                "parent_content",
                "dense_vector",
                "sparse_vector",
            }
            if not required <= fields.keys():
                raise ValueError("所选集合与本扩展的字段不兼容")
            if create or self.mode != "bm25":
                tag = schema.get("description") or ""
                if (tag.startswith("st-rag:") or Config.EMBEDDING_API) and tag != _embedding_tag():
                    raise ValueError("集合向量模型与当前配置不匹配，请切回原模型或用新集合重新入库")
                if int(fields["dense_vector"]["params"]["dim"]) != self.embedding_function.dim["dense"]:
                    raise ValueError("已有集合向量维度与当前模型不匹配")
            self.has_progress = "progress" in fields
            if create and not self.has_progress:
                raise ValueError("旧集合缺少进度字段，请使用新名称重新入库")
            dense = self.client.describe_index(name, "dense_vector")
            sparse = self.client.describe_index(name, "sparse_vector")
            if (
                not dense
                or not sparse
                or dense["index_type"] not in ("FLAT", "IVF_FLAT", "HNSW")
                or dense["metric_type"] != "IP"
            ):
                raise ValueError("不支持的集合索引")
            if create and dense["index_type"] != self.index:
                raise ValueError("已有集合索引不同，请更换名称或匹配原索引")
            self.index = dense["index_type"]
            if (create or self.mode != "dense") and sparse["metric_type"] != ("BM25" if self.bm25 else "IP"):
                raise ValueError("稀疏类型不匹配，请切换集合或模式")
            if create and (
                schema.get("auto_id")
                or not fields["id"].get("is_primary")
                or fields["progress"]["type"] != DataType.DOUBLE
                or fields["dense_vector"]["type"] != DataType.FLOAT_VECTOR
                or fields["sparse_vector"]["type"] != DataType.SPARSE_FLOAT_VECTOR
                or any(
                    fields[key]["type"] != DataType.VARCHAR
                    for key in required - {"dense_vector", "sparse_vector"}
                )
                or int(fields["source"]["params"]["max_length"]) < len(name)
            ):
                raise ValueError("已有集合字段类型或主键不兼容，请更换集合")
        self.client.load_collection(name)

    @property
    def embedding_function(self):
        return get_embeddings(self.path, self.device)

    def _create_collection(self, dim):
        schema = self.client.create_schema(
            auto_id=False, enable_dynamic_field=False, description=_embedding_tag()
        )
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dim)
        for name, size in (("parent_id", 100), ("parent_content", 65535), ("source", 255), ("timestamp", 50)):
            schema.add_field(name, DataType.VARCHAR, max_length=size)
        schema.add_field("progress", DataType.DOUBLE)
        params = {"IVF_FLAT": {"nlist": 128}, "HNSW": {"M": 16, "efConstruction": 200}, "FLAT": {}}
        indexes = self.client.prepare_index_params()
        indexes.add_index(
            field_name="dense_vector", index_type=self.index, metric_type="IP", params=params[self.index]
        )
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
        if self.bm25:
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
            metric_type="BM25" if self.bm25 else "IP",
        )
        self.client.create_collection(
            collection_name=self.collection_name, schema=schema, index_params=indexes
        )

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
                        "progress": meta["progress"],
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
            self.client.upsert(collection_name=self.collection_name, data=rows)
        logger.info("已写入 %d 个文档块", len(documents))

    def hybrid_search_with_rerank(self, query, k=None, *, progress_min: float = 0, progress_max: float = 1):
        k = Config.RETRIEVAL_K if k is None else k
        filters = []
        if progress_min != 0 or progress_max != 1:
            if not self.has_progress:
                raise ValueError("旧集合不支持进度筛选，请重新入库")
            filters.extend([f"progress >= {progress_min}", f"progress <= {progress_max}"])
        expr = " and ".join(filters)
        fields = ["parent_id", "parent_content", "timestamp"]
        if self.has_progress:
            fields.append("progress")
        vectors = {} if self.mode == "bm25" else self.embedding_function.encode_queries([query])
        routes = []
        if self.mode in ("dense", "dense_sparse", "dense_bm25"):
            limit = k if self.mode == "dense" else Config.DENSE_K or k
            params = {
                "IVF_FLAT": {"nprobe": Config.NPROBE},
                "FLAT": {},
                "HNSW": {"ef": max(Config.EF, limit)},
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
                else {"metric_type": "IP", "params": {"drop_ratio_search": Config.SPARSE_DROP_RATIO}}
            )
            routes.append(("sparse_vector", data, param, Config.SPARSE_K or k))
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
            )
        else:
            requests = [
                AnnSearchRequest(data=data, anns_field=field, expr=expr, limit=limit, param=param)
                for field, data, param, limit in routes
            ]
            results = self.client.hybrid_search(
                collection_name=self.collection_name,
                reqs=requests,
                ranker=WeightedRanker(Config.DENSE_WEIGHT, Config.SPARSE_WEIGHT),
                limit=k,
                output_fields=fields,
            )
        docs = _rank_parents(query, results[0])
        for doc in docs:
            doc.metadata["source"] = self.collection_name
        return docs
