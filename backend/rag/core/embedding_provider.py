from functools import lru_cache
from pathlib import Path

from base import Config


@lru_cache(maxsize=1)
def _client(path, device):
    from milvus_model.hybrid import BGEM3EmbeddingFunction

    directory = Path(path)
    sparse = directory / "sparse_linear.pt"
    if not sparse.is_file():
        raise FileNotFoundError(f"BGE-M3 缺少稀疏权重文件 {sparse}")
    encoder = BGEM3EmbeddingFunction(path, use_fp16=device == "cuda", device=device)
    # FlagEmbedding 1.4 仅在两个投影层文件齐备时自动加载稀疏权重。
    if not (directory / "colbert_linear.pt").is_file():
        import torch

        weights = torch.load(sparse, map_location="cpu", weights_only=True)
        encoder.model.model.sparse_linear.load_state_dict(weights)
    return encoder


def get_embeddings(path=None, device=None):
    return _client(path or Config.EMBEDDING_MODEL_PATH, device or Config.DEVICE)


def sparse_rows(matrix):
    """将 BGE-M3 返回的 CSR 矩阵转换为 Milvus 的逐行稀疏字典。"""
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        yield dict(zip(matrix.indices[start:end].tolist(), matrix.data[start:end].tolist()))
