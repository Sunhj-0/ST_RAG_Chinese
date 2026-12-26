"""文件列表和单次入库任务的暂存区。"""

import hashlib
import os
import shutil
from pathlib import Path

from fastapi import HTTPException


def staging_root(config):
    return config.root / "data" / "index_tmp"


def available_documents(config):
    from rag.core.process_documents import document_loaders

    root = Path(config.DATA_DIR).resolve()
    temporary = staging_root(config).resolve()
    if not root.exists() or root.is_relative_to(temporary):
        return {}

    def fail(error):
        raise error

    def regular_path(path):
        return not path.is_symlink() and path.resolve() == path

    result = {}
    for folder, directories, files in os.walk(root, onerror=fail):
        parent = Path(folder)
        # 同时跳过符号链接、Windows 目录联接和暂存目录。
        directories[:] = sorted(
            name for name in directories if parent / name != temporary and regular_path(parent / name)
        )
        for name in sorted(files):
            path = parent / name
            if path.suffix.lower() in document_loaders and regular_path(path) and path.is_file():
                result[path.relative_to(root).as_posix()] = path
    return result


def stage_files(config, directory, documents, files, attachments):
    from rag.core.process_documents import document_loaders

    if not (documents or files or attachments):
        raise HTTPException(422, "请至少选择一个文件")
    if len(set(documents)) != len(documents):
        raise HTTPException(422, "文档选择重复")
    available = available_documents(config) if documents else {}
    sources = {}

    def destination(suffix):
        # 客户端传来的路径和文件名绝不作为写入路径。
        return directory / f"{len(sources):08d}{suffix}"

    for name in documents:
        path = available.get(name)
        if not path or path.is_symlink() or path.resolve() != path:
            raise HTTPException(422, "所选文档已失效，请刷新文件列表")
        target = destination(path.suffix.lower())
        shutil.copyfile(path, target)
        # 与旧整目录入库时的路径拼写一致（包括 Windows 盘符、目录大小写）。
        sources[target.name] = str(Path(config.DATA_DIR) / name)

    for kind, uploads in (("databank", attachments), ("local", files)):
        for upload in uploads:
            name = upload.filename or ""
            suffix = Path(name).suffix.lower()
            if (
                any(c in name for c in "/\\\0")
                or suffix not in document_loaders
                or (kind == "databank" and suffix != ".txt")
            ):
                raise HTTPException(422, "上传的文件名或格式不受支持")
            target = destination(suffix)
            digest = hashlib.sha256()
            with upload.file as stream, target.open("xb") as output:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    output.write(chunk)
            # 浏览器不提供本地目录，同名文件按内容区分。
            sources[target.name] = f"{kind}/{digest.hexdigest()}/{name}"
    if len(set(sources.values())) != len(sources):
        raise HTTPException(422, "请勿重复上传同名且内容相同的文件")
    return sources
