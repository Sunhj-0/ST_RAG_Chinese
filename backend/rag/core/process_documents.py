import hashlib
import os
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

from base import Config, logger
from rag.document_loaders import (
    OCRDOCLoader,
    OCRIMGLoader,
    OCRPDFLoader,
    OCRPPTLoader,
    TextLoader,
)
from rag.text_spliter import ChineseRecursiveTextSplitter, MarkdownTextSplitter
from rag.text_spliter.semantic import SemanticSplitter

document_loaders = {
    ".txt": TextLoader,
    ".md": TextLoader,
    ".pdf": OCRPDFLoader,
    ".docx": OCRDOCLoader,
    ".pptx": OCRPPTLoader,
    ".jpg": OCRIMGLoader,
    ".jpeg": OCRIMGLoader,
    ".png": OCRIMGLoader,
}


def load_documents_from_directory(directory_path, *, strict=False, source_paths=None):
    documents = []

    def fail(error):
        raise error

    # 整目录入库也要跳过链接及 Windows 目录联接，避免把目录外的内容送给模型。
    for root, folders, files in os.walk(directory_path, onerror=fail if strict else None):
        parent = Path(root).resolve()
        files.sort()
        folders[:] = sorted(name for name in folders if (parent / name).resolve() == parent / name)
        for file in files:
            if (parent / file).is_symlink() or not (parent / file).is_file():
                continue
            file_path = os.path.join(root, file)
            # 暂存文件使用内部编号，分块和主键仍使用稳定的原始路径。
            source = source_paths[file] if source_paths is not None else file_path
            file_extension = os.path.splitext(file_path)[1].lower()
            if file_extension in document_loaders:
                try:
                    loader_class = document_loaders[file_extension]
                    loaded_docs = loader_class(file_path).load()
                    if strict and not any(d.page_content.strip() for d in loaded_docs):
                        raise ValueError("文件没有可提取的文本")
                    for doc in loaded_docs:
                        doc.metadata.pop("source", None)
                        doc.metadata["file_path"] = source
                        doc.metadata["timestamp"] = datetime.now().isoformat()
                    documents.extend(loaded_docs)
                    logger.info(f"成功加载文件: {file_path}")
                except Exception as e:
                    logger.error(f"加载文件 {file_path} 失败: {e!s}")
                    if strict:
                        raise ValueError(f"加载失败：{os.path.basename(source)}") from e
            else:
                if strict:
                    raise ValueError(f"不支持的文件：{file}")
                logger.warning(f"不支持的文件类型: {file_path}")
    return documents


def process_documents(
    directory_path,
    parent_chunk_size=None,
    child_chunk_size=None,
    chunk_overlap=None,
    *,
    strict=False,
    source_paths=None,
    encoder=None,
) -> list[Document]:
    parent_chunk_size = parent_chunk_size if parent_chunk_size is not None else Config.PARENT_CHUNK_SIZE
    child_chunk_size = child_chunk_size if child_chunk_size is not None else Config.CHILD_CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else Config.CHUNK_OVERLAP
    documents = load_documents_from_directory(directory_path, strict=strict, source_paths=source_paths)
    logger.info(f"加载的文档数量: {len(documents)}")

    if not 0 <= chunk_overlap < min(parent_chunk_size, child_chunk_size):
        raise ValueError("重叠字数必须非负且小于父块和子块大小")
    strategy = Config.CHUNK_STRATEGY

    # 同一文件可能由加载器分成多页，按原始提取文本累计字符位置。
    lengths = {}
    for doc in documents:
        path = doc.metadata["file_path"]
        doc.metadata["file_offset"] = lengths.get(path, 0)
        lengths[path] = doc.metadata["file_offset"] + len(doc.page_content)

    child_chunks = []
    for doc in documents:
        path = doc.metadata["file_path"]
        logger.info("处理文档: %s, 切块策略: %s", path, strategy)
        if strategy == "semantic":
            child_splitter = SemanticSplitter(
                doc.page_content, child_chunk_size, chunk_overlap, encoder=encoder
            )
            parent_docs = child_splitter.split(doc, parent_chunk_size)
        else:
            markdown = strategy == "auto" and os.path.splitext(path)[1].lower() == ".md"
            splitter = MarkdownTextSplitter if markdown else ChineseRecursiveTextSplitter
            parent_splitter = splitter(
                chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
            )
            parent_docs = parent_splitter.split_documents([doc])
            child_splitter = splitter(
                chunk_size=child_chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
            )
        for j, parent_doc in enumerate(parent_docs):
            # 保持历史主键哈希的固定前缀，避免同名更新产生重复记录。
            identity = ("memory", doc.metadata["file_path"], j, parent_doc.page_content)
            if doc.metadata["file_offset"]:
                identity += (doc.metadata["file_offset"],)
            parent_id = hashlib.sha256(repr(identity).encode()).hexdigest()
            parent_doc.metadata["parent_id"] = parent_id
            parent_doc.metadata["parent_content"] = parent_doc.page_content

            parent_start = parent_doc.metadata["start_index"]
            sub_chunks = (
                child_splitter.split(parent_doc, child_chunk_size, parent_start)
                if isinstance(child_splitter, SemanticSplitter)
                else child_splitter.split_documents([parent_doc])
            )
            for k, sub_chunk in enumerate(sub_chunks):
                child_start = sub_chunk.metadata["start_index"]
                if min(parent_start, child_start) < 0:
                    raise ValueError("无法定位语块起点，请检查分块设置")
                offset = doc.metadata["file_offset"] + parent_start + child_start
                sub_chunk.metadata["progress"] = offset / lengths[doc.metadata["file_path"]]
                sub_chunk.metadata["parent_id"] = parent_id
                sub_chunk.metadata["parent_content"] = parent_doc.page_content
                sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"
                child_chunks.append(sub_chunk)

    # 保留原来的内容主键，同时为其他位置的相同文本分配独立主键。
    seen = set()
    for chunk in child_chunks:
        key = chunk.page_content
        if key in seen:
            chunk.metadata["duplicate_id"] = chunk.metadata["id"]
        seen.add(key)
    logger.info(f"子块数量: {len(child_chunks)}")
    return child_chunks
