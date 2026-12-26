from importlib import import_module
from typing import TYPE_CHECKING

from langchain_text_splitters import MarkdownTextSplitter

from rag.text_spliter._chinese_recursive_text_splitter import (
    ChineseRecursiveTextSplitter,
    RecursiveCharacterTextSplitter,
)

if TYPE_CHECKING:
    from rag.text_spliter._model_text_spliter import AliTextSplitter, SimpleAliTextSplitter


def __getattr__(name):
    # 仅旧版调用方显式导入 BERT 分段器时才加载 transformers。
    if name in ("AliTextSplitter", "SimpleAliTextSplitter"):
        return getattr(import_module("._model_text_spliter", __name__), name)
    raise AttributeError(name)


__all__ = [
    "AliTextSplitter",
    "ChineseRecursiveTextSplitter",
    "MarkdownTextSplitter",
    "RecursiveCharacterTextSplitter",
    "SimpleAliTextSplitter",
]
