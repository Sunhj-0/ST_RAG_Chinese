import hashlib
import os
from datetime import datetime
from base import Config, logger
from langchain_core.documents import Document

from rag.document_loaders import (
    OCRDOCLoader, OCRPDFLoader, OCRIMGLoader,
    OCRPPTLoader, TextLoader, UnstructuredMarkdownLoader
)
from rag.text_spliter import (
    ChineseRecursiveTextSplitter, MarkdownTextSplitter
)


document_loaders = {
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".pdf": OCRPDFLoader,
    ".docx": OCRDOCLoader,
    ".ppt": OCRPPTLoader,
    ".pptx": OCRPPTLoader,
    ".jpg": OCRIMGLoader,
    ".jpeg": OCRIMGLoader,
    ".png": OCRIMGLoader,
}

def load_documents_from_directory(directory_path, *, strict=False):
    documents = []
    sources = Config.VALID_SOURCES
    def fail(error):
        raise error

    for root, folders, files in os.walk(directory_path, onerror=fail if strict else None):
        files.sort()
        folders.sort()
        folder = os.path.relpath(root, directory_path).split(os.sep)[0]
        source = folder if folder in sources else folder.removesuffix("_data")
        if source not in sources:
            source = sources[0]
        for file in files:
            file_path = os.path.join(root, file)
            file_extension = os.path.splitext(file_path)[1].lower()
            if file_extension in document_loaders:
                try:
                    loader_class = document_loaders[file_extension]
                    if file_extension == ".txt":
                        try:
                            loaded_docs = loader_class(file_path, encoding="utf-8-sig").load()
                        except RuntimeError as exc:
                            if not isinstance(exc.__cause__, UnicodeDecodeError):
                                raise
                            loaded_docs = loader_class(file_path, encoding="gb18030").load()
                    else:
                        loaded_docs = loader_class(file_path).load()
                    if strict and not any(d.page_content.strip() for d in loaded_docs):
                        raise ValueError("文件没有可提取的文本")
                    for doc in loaded_docs:
                        doc.metadata["source"] = source
                        doc.metadata["file_path"] = file_path
                        doc.metadata["timestamp"] = datetime.now().isoformat()
                    documents.extend(loaded_docs)
                    logger.info(f"成功加载文件: {file_path}")
                except Exception as e:
                    logger.error(f"加载文件 {file_path} 失败: {str(e)}")
                    if strict:
                        raise ValueError(f"加载失败：{file}") from e
            else:
                if strict:
                    raise ValueError(f"不支持的文件：{file}")
                logger.warning(f"不支持的文件类型: {file_path}")
    return documents

def process_documents(directory_path, parent_chunk_size=None, child_chunk_size=None, chunk_overlap=None, *, strict=False) -> list[Document]:
    parent_chunk_size = parent_chunk_size if parent_chunk_size is not None else Config.PARENT_CHUNK_SIZE
    child_chunk_size = child_chunk_size if child_chunk_size is not None else Config.CHILD_CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else Config.CHUNK_OVERLAP
    documents = load_documents_from_directory(directory_path, strict=strict)
    logger.info(f"加载的文档数量: {len(documents)}")

    parent_splitter = ChineseRecursiveTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap
    )
    child_splitter = ChineseRecursiveTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap
    )

    markdown_parent_splitter = MarkdownTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap
    )
    markdown_child_splitter = MarkdownTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap
    )

    child_chunks = []
    for doc in documents:
        file_extension = os.path.splitext(
            doc.metadata.get("file_path", "")
        )[1].lower()

        is_markdown = (file_extension == ".md")
        parent_splitter_to_use = markdown_parent_splitter if is_markdown else parent_splitter
        child_splitter_to_use = markdown_child_splitter if is_markdown else child_splitter

        logger.info(f"处理文档: {doc.metadata['file_path']}, 使用切分器: {'Markdown' if is_markdown else 'ChineseRecursive'}")

        parent_docs = parent_splitter_to_use.split_documents([doc])
        for j, parent_doc in enumerate(parent_docs):
            identity = (doc.metadata["source"], doc.metadata["file_path"], j, parent_doc.page_content)
            parent_id = hashlib.sha256(repr(identity).encode()).hexdigest()
            parent_doc.metadata["parent_id"] = parent_id
            parent_doc.metadata["parent_content"] = parent_doc.page_content

            sub_chunks = child_splitter_to_use.split_documents([parent_doc])
            for k, sub_chunk in enumerate(sub_chunks):
                sub_chunk.metadata["parent_id"] = parent_id
                sub_chunk.metadata["parent_content"] = parent_doc.page_content
                sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"
                child_chunks.append(sub_chunk)

    # 保留原来的内容主键，同时为其他位置的相同文本分配独立主键。
    seen = set()
    for chunk in child_chunks:
        key = (chunk.metadata["source"], chunk.page_content)
        if key in seen:
            chunk.metadata["duplicate_id"] = chunk.metadata["id"]
        seen.add(key)
    logger.info(f"子块数量: {len(child_chunks)}")
    return child_chunks
