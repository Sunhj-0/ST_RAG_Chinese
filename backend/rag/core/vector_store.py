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


def get_vector_store():
    mode = Config.HYBRID_MODE
    collection = Config.MILVUS_BM25_COLLECTION if mode == "dense_bm25" else Config.MILVUS_COLLECTION
    return _store(Config.MILVUS_HOST, Config.MILVUS_PORT, Config.MILVUS_DATABASE,
                  collection, mode, Config.EMBEDDING_MODEL_PATH, Config.DEVICE)


@lru_cache(maxsize=1)
def _store(host, port, database, collection, mode, path, device):
    return VectorStore(host, port, database, collection, mode, path, device)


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
                 mode=None, path=None, device=None):
        self.bm25 = (mode or Config.HYBRID_MODE) == "dense_bm25"
        self.collection_name = collection_name or (
            Config.MILVUS_BM25_COLLECTION if self.bm25 else Config.MILVUS_COLLECTION
        )
        self.embedding_function = get_embeddings(path, device)
        self.client = MilvusClient(
            uri=f"http://{host or Config.MILVUS_HOST}:{port or Config.MILVUS_PORT}",
            db_name=database or Config.MILVUS_DATABASE,
        )
        if not self.client.has_collection(self.collection_name):
            self._create_collection(self.embedding_function.dim["dense"])
        self.client.load_collection(self.collection_name)

    def _create_collection(self, dim):
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dim)
        for name, size in (("parent_id", 100), ("parent_content", 65535), ("source", 50), ("timestamp", 50)):
            schema.add_field(name, DataType.VARCHAR, max_length=size)
        indexes = self.client.prepare_index_params()
        indexes.add_index(field_name="dense_vector", index_type="IVF_FLAT",
                          metric_type="IP", params={"nlist": 128})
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

    def hybrid_search_with_rerank(self, query, k=None, source_filter=None):
        k = Config.RETRIEVAL_K if k is None else k
        vectors = self.embedding_function.encode_queries([query])
        expr = f"source == {json.dumps(source_filter, ensure_ascii=False)}" if source_filter else ""
        fields = ["parent_id", "parent_content", "source", "timestamp"]
        dense = AnnSearchRequest(
            data=np.asarray(vectors["dense"], dtype=np.float32), anns_field="dense_vector", expr=expr, limit=Config.DENSE_K or k,
            param={"metric_type": "IP", "params": {"nprobe": Config.NPROBE}},
        )
        sparse = AnnSearchRequest(
            data=[query] if self.bm25 else list(sparse_rows(vectors["sparse"])),
            anns_field="sparse_vector", expr=expr, limit=Config.SPARSE_K or k,
            param={"metric_type": "BM25", "params": {}} if self.bm25 else {
                "metric_type": "IP", "params": {"drop_ratio_search": Config.SPARSE_DROP_RATIO},
            },
        )
        results = self.client.hybrid_search(
            collection_name=self.collection_name, reqs=[dense, sparse],
            ranker=WeightedRanker(Config.DENSE_WEIGHT, Config.SPARSE_WEIGHT),
            limit=k, output_fields=fields,
        )
        return _rank_parents(query, results[0])
