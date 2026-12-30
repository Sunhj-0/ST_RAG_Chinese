"""Windows 和 Linux 共用的 API 版启动入口。"""

import argparse
import shutil
import socket
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

from base import Config

ROOT = Path(__file__).resolve().parents[1]


def install_extension(tavern: Path):
    """只复制清单和前端文件。已有且不同的文件保留，避免覆盖用户修改。"""
    extensions = tavern.resolve() / "public/scripts/extensions"
    if not extensions.is_dir():
        raise ValueError("找不到 public/scripts/extensions，请指定 SillyTavern 根目录")
    dest = extensions / "third-party/ST_RAG_Chinese"
    files = [Path("manifest.json")]
    files.extend(
        path.relative_to(ROOT) for path in (ROOT / "frontend").iterdir() if path.suffix in (".js", ".css")
    )
    for name in files:
        target = dest / name
        if target.exists() and (not target.is_file() or target.read_bytes() != (ROOT / name).read_bytes()):
            raise ValueError(f"{target} 已存在且内容不同。请先备份并移走旧扩展，再执行安装。")
    for name in files:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(ROOT / name, target)
    print(f"前端已就绪，请刷新 SillyTavern。扩展目录 {dest}")


def prepare_database(config, *, start_milvus=False):
    from rag.core.sqlite_store import folder

    print(f"SQLite 目录 {folder(config)}")
    try:
        prepare_milvus(config, start_milvus)
    except (MilvusException, OSError, RuntimeError, ValueError) as exc:
        print(f"Milvus 不可用，仅使用 SQLite。{exc}")


def prepare_milvus(config, start_milvus):
    address = (config.MILVUS_HOST, config.MILVUS_PORT)
    local = address[0] in ("127.0.0.1", "localhost")
    try:
        with socket.create_connection(address, timeout=2):
            pass
    except OSError as exc:
        if not start_milvus or not local or address[1] != 19530:
            raise RuntimeError(f"无法连接已配置的 Milvus {address}，请检查服务和端口") from exc
        print("正在通过 Docker Compose 启动 Milvus，首次拉取镜像需要一些时间。")
        try:
            subprocess.run(
                ["docker", "compose", "-f", "docker-compose.yml", "up", "-d", "--no-recreate", "milvus"],
                cwd=ROOT / "backend/docker",
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                "请安装并启动 Docker Desktop 或 Docker Engine 和 Compose，再重新运行"
            ) from error

    deadline = time.monotonic() + 120
    while True:
        try:
            with closing(MilvusClient(uri=f"http://{address[0]}:{address[1]}", timeout=4)) as client:
                names = client.list_databases(timeout=5)
                break
        except (MilvusException, OSError) as exc:
            if not start_milvus or time.monotonic() >= deadline:
                raise RuntimeError("Milvus 未能就绪，请检查 Docker 日志和端口") from exc
            time.sleep(2)
    database = config.MILVUS_DATABASE
    if database not in names:
        if not local or database != "strag":
            raise RuntimeError(f"自定义数据库 {database} 不存在，请先在 Milvus 创建")
        with closing(MilvusClient(uri=f"http://{address[0]}:{address[1]}", timeout=5)) as client:
            client.create_database(database, timeout=10)
    print(f"Milvus 已就绪，数据库 {database}")


def main():
    parser = argparse.ArgumentParser(description="ST RAG 中文检索 · API 版")
    parser.add_argument("--install", type=Path, help="SillyTavern 根目录")
    parser.add_argument("--check", action="store_true", help="检查环境和数据库后退出")
    parser.add_argument(
        "--start-milvus", action="store_true", help="未检测到本机 Milvus 时尝试调用 Docker Compose"
    )
    args = parser.parse_args()
    Config.check_private_directory()
    from main import serve

    if args.install:
        install_extension(args.install)
    elif not args.check and not Config.local_path.exists() and sys.stdin.isatty():
        path = input("可将 SillyTavern 根目录拖入此处安装前端，已安装请直接回车：").strip().strip('"')
        if path:
            install_extension(Path(path))

    prepare_database(Config, start_milvus=args.start_milvus)
    if not args.check:
        print("在 SillyTavern 右下角打开菜单 → 模型与 API 密钥 → 应用阿里云预设。按 Ctrl+C 停止。")
        serve()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, MilvusException) as error:
        sys.exit(f"启动失败：{error}")
