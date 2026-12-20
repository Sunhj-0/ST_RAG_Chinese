from functools import lru_cache

from langchain_ollama import OllamaEmbeddings

from base import Config


@lru_cache(maxsize=1)
def _client(base_url, model):
    return OllamaEmbeddings(base_url=base_url, model=model)


def get_embeddings(base_url=None, model=None):
    """由 Ollama 服务管理模型文件。"""
    return _client(base_url or Config.OLLAMA_BASE_URL, model or Config.EMBEDDING_MODEL)


def sparse_vectors(texts):
    raise RuntimeError("dense_sparse 尚未绑定稀疏向量服务，Ollama 仅提供稠密向量")
