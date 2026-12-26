from functools import lru_cache
from pathlib import Path

from base import Config
from rag.core.model_api import APIEmbeddings


@lru_cache(maxsize=1)
def _client(path, device):
    try:
        from milvus_model.hybrid import BGEM3EmbeddingFunction
    except ImportError as exc:
        raise ValueError("本地向量化需要完整后端环境，请改用 API 或按 docs/models.md 安装本地版") from exc

    directory = Path(path)
    sparse = directory / "sparse_linear.pt"
    if not sparse.is_file():
        raise ValueError("BGE-M3 缺少 sparse_linear.pt，请检查本地模型或改用 API")
    encoder = BGEM3EmbeddingFunction(path, use_fp16=device == "cuda", device=device)
    # FlagEmbedding 1.4 仅在两个投影层文件齐备时自动加载稀疏权重。
    if not (directory / "colbert_linear.pt").is_file():
        import torch

        weights = torch.load(sparse, map_location="cpu", weights_only=True)
        encoder.model.model.sparse_linear.load_state_dict(weights)
    return encoder


def get_embeddings(path=None, device=None):
    if Config.EMBEDDING_API:
        return APIEmbeddings(Config.EMBEDDING_API, Config.EMBEDDING_DIMENSIONS, Config.EMBEDDING_BATCH_SIZE)
    return _client(path or Config.EMBEDDING_MODEL_PATH, device or Config.DEVICE)


def sparse_rows(matrix):
    """兼容 DashScope 的逐行字典和 BGE-M3 返回的 CSR 矩阵。"""
    if isinstance(matrix, list):
        yield from matrix
        return
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        yield dict(zip(matrix.indices[start:end].tolist(), matrix.data[start:end].tolist()))
