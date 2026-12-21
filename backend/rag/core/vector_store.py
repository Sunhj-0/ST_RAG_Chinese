import hashlib
import json
from functools import lru_cache

import numpy as np
from langchain_core.documents import Document
from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, WeightedRanker

from base import Config, logger
from rag.core.embedding_provider import get_embeddings, sparse_rows


def document_id(doc):
    key = f"{doc.metadata.get('source', 'unknown')}\0{doc.page_content}"
    return doc.metadata.get("duplicate_id") or hashlib.sha256(key.encode()).hexdigest()


def database_client():
    return MilvusClient(uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}",
                        db_name=Config.MILVUS_DATABASE)


def drop_collection(name):
    client = database_client()
    try:
        if name not in client.list_collections():
            raise ValueError("集合不存在")
        client.drop_collection(name)
        _store.cache_clear()
    finally:
        client.close()


def get_vector_store(collection=None, *, create=True, mode=None):
    mode = mode or Config.HYBRID_MODE
    default = Config.MILVUS_BM25_COLLECTION if mode in ("bm25", "dense_bm25") else Config.MILVUS_COLLECTION
    return _store(Config.MILVUS_HOST, Config.MILVUS_PORT, Config.MILVUS_DATABASE,
                  collection or default, mode, Config.EMBEDDING_MODEL_PATH, Config.DEVICE,
                  Config.DENSE_INDEX, create)


@lru_cache(maxsize=1)
def _store(host, port, database, collection, mode, path, device, index, create):
    return VectorStore(host, port, database, collection, mode, path, device, index, create)


@lru_cache(maxsize=1)
def _reranker(path, device):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(path, device=device)


def _rank_parents(query, hits):
    parents = {}
    for hit in hits:
        entity = hit["entity"]
        key = entity["parent_id"]
        if key not in parents:
            parents[key] = Document(page_content=entity["parent_content"], metadata=dict(entity))
    docs = list(parents.values())
    limit = Config.CANDIDATE_M
    if Config.RERANK_ENABLED and len(docs) >= max(2, limit):
        model = _reranker(Config.RERANK_MODEL_PATH, Config.DEVICE)
        scores = model.predict([[query, doc.page_content] for doc in docs])
        docs = [doc for _, doc in sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)]
    return docs[:limit]


class VectorStore:
    def __init__(self, host=None, port=None, database=None, collection_name=None,
                 mode=None, path=None, device=None, index=None, create=True):
        self.mode = mode or Config.HYBRID_MODE
        self.bm25 = self.mode in ("dense_bm25", "bm25")
        self.index = index or Config.DENSE_INDEX
        self.has_progress = True
        self.collection_name = collection_name or (
            Config.MILVUS_BM25_COLLECTION if self.bm25 else Config.MILVUS_COLLECTION
        )
        self.path, self.device = path, device
        self.client = MilvusClient(
            uri=f"http://{host or Config.MILVUS_HOST}:{port or Config.MILVUS_PORT}",
            db_name=database or Config.MILVUS_DATABASE,
        )
        if not self.client.has_collection(self.collection_name):
            if not create:
                raise ValueError("集合不存在，请先向量化或选择其他集合")
            self._create_collection(self.embedding_function.dim["dense"])
        else:
            name = self.collection_name
            fields = {f["name"] for f in self.client.describe_collection(name)["fields"]}
            required = {"id", "text", "source", "timestamp", "parent_id", "parent_content",
                        "dense_vector", "sparse_vector"}
            if not required <= fields:
                raise ValueError("所选集合与本扩展的字段不兼容")
            self.has_progress = "progress" in fields
            if create and not self.has_progress:
                raise ValueError("旧集合缺少进度字段，请使用新名称重新入库")
            dense = self.client.describe_index(name, "dense_vector")
            sparse = self.client.describe_index(name, "sparse_vector")
            if not dense or not sparse or dense["index_type"] not in ("FLAT", "IVF_FLAT", "HNSW"):
                raise ValueError("不支持的集合索引")
            if create and dense["index_type"] != self.index:
                raise ValueError("已有集合索引不同，请更换名称或匹配原索引")
            self.index = dense["index_type"]
            if (create or self.mode != "dense") and sparse["metric_type"] != ("BM25" if self.bm25 else "IP"):
                raise ValueError("稀疏类型不匹配，请切换集合或模式")
        self.client.load_collection(self.collection_name)

    @property
    def embedding_function(self):
        return get_embeddings(self.path, self.device)

    def _create_collection(self, dim):
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dim)
        for name, size in (("parent_id", 100), ("parent_content", 65535), ("source", 50), ("timestamp", 50)):
            schema.add_field(name, DataType.VARCHAR, max_length=size)
        schema.add_field("progress", DataType.DOUBLE)
        params = {"IVF_FLAT": {"nlist": 128}, "HNSW": {"M": 16, "efConstruction": 200}, "FLAT": {}}
        indexes = self.client.prepare_index_params()
        indexes.add_index(field_name="dense_vector", index_type=self.index,
                          metric_type="IP", params=params[self.index])
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
        if self.bm25:
            schema.add_field("text", DataType.VARCHAR, max_length=65535, enable_analyzer=True,
                             analyzer_params={"type": "chinese"})
            schema.add_function(Function(
                name="text_bm25", function_type=FunctionType.BM25,
                input_field_names=["text"], output_field_names=["sparse_vector"],
            ))
        else:
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
        indexes.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX",
                          metric_type="BM25" if self.bm25 else "IP")
        self.client.create_collection(collection_name=self.collection_name, schema=schema, index_params=indexes)

    def add_documents(self, documents):
        for start in range(0, len(documents), 32):
            batch = documents[start:start + 32]
            texts = [doc.page_content for doc in batch]
            vectors = self.embedding_function.encode_documents(texts)
            rows = []
            for doc, vector in zip(batch, vectors['dense'], strict=True):
                meta = doc.metadata
                source = meta.get("source", "unknown")
                rows.append({
                    "id": document_id(doc),
                    "progress": meta["progress"],
                    "text": doc.page_content,
                    "dense_vector": np.asarray(vector, dtype=np.float32),
                    "parent_id": meta["parent_id"],
                    "parent_content": meta["parent_content"],
                    "source": source,
                    "timestamp": meta.get("timestamp", "unknown"),
                })
            if not self.bm25:
                for row, sparse in zip(rows, sparse_rows(vectors["sparse"]), strict=True):
                    row["sparse_vector"] = sparse
            self.client.upsert(collection_name=self.collection_name, data=rows)
        logger.info("已写入 %d 个文档块", len(documents))

    def hybrid_search_with_rerank(self, query, k=None, source_filter=None, progress_min=0, progress_max=1):
        k = Config.RETRIEVAL_K if k is None else k
        filters = []
        if source_filter:
            filters.append(f"source == {json.dumps(source_filter, ensure_ascii=False)}")
        if progress_min != 0 or progress_max != 1:
            if not self.has_progress:
                raise ValueError("旧集合不支持进度筛选，请重新入库")
            filters.extend([f"progress >= {progress_min}", f"progress <= {progress_max}"])
        expr = " and ".join(filters)
        fields = ["parent_id", "parent_content", "source", "timestamp"]
        if self.has_progress:
            fields.append("progress")
        vectors = None if self.mode == "bm25" else self.embedding_function.encode_queries([query])
        routes = []
        if self.mode in ("dense", "dense_sparse", "dense_bm25"):
            limit = k if self.mode == "dense" else Config.DENSE_K or k
            params = {"IVF_FLAT": {"nprobe": Config.NPROBE}, "FLAT": {},
                      "HNSW": {"ef": max(Config.EF, limit)}}
            routes.append(("dense_vector", np.asarray(vectors["dense"], dtype=np.float32),
                           {"metric_type": "IP", "params": params[self.index]}, limit))
        if self.mode != "dense":
            data = [query] if self.bm25 else list(sparse_rows(vectors["sparse"]))
            param = ({"metric_type": "BM25", "params": {}} if self.bm25 else
                     {"metric_type": "IP", "params": {"drop_ratio_search": Config.SPARSE_DROP_RATIO}})
            routes.append(("sparse_vector", data, param, Config.SPARSE_K or k))
        if len(routes) == 1:
            field, data, param, _ = routes[0]
            results = self.client.search(collection_name=self.collection_name, data=data, anns_field=field,
                                         filter=expr, search_params=param, limit=k, output_fields=fields)
        else:
            requests = [AnnSearchRequest(data=data, anns_field=field, expr=expr, limit=limit, param=param)
                        for field, data, param, limit in routes]
            results = self.client.hybrid_search(
                collection_name=self.collection_name, reqs=requests,
                ranker=WeightedRanker(Config.DENSE_WEIGHT, Config.SPARSE_WEIGHT),
                limit=k, output_fields=fields,
            )
        return _rank_parents(query, results[0])
