import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from base import Config, logger


def main(query_mode=True, data_path=None):
    if not query_mode:
        from rag.core.process_documents import process_documents
        from rag.core.vector_store import get_vector_store

        directory = Path(data_path or Config.DATA_DIR).expanduser().resolve()
        if not directory.is_dir():
            logger.warning("文档目录不存在：%s", directory)
            return
        documents = process_documents(str(directory))
        if documents:
            get_vector_store().add_documents(documents)
        logger.info("入库完成，共 %d 个文档块", len(documents))
        return

    from rag.core.rag_system import RAGSystem

    system = RAGSystem()
    print("ST RAG 聊天记忆查询")
    while True:
        query = input("\n请输入消息（输入 exit 退出）：").strip()
        if query.lower() == "exit":
            return
        if not query:
            continue
        source = input(f"选择来源 {Config.VALID_SOURCES}，回车查询全部：").strip()
        if source and source not in Config.VALID_SOURCES:
            print("来源无效，请重新输入。")
            continue
        print(system.generate_answer(query, source_filter=source or None))


def cmd_run():
    parser = argparse.ArgumentParser(description="ST RAG 聊天记忆查询和文档入库")
    parser.add_argument("--data", action="store_true", help="将文档写入向量库")
    parser.add_argument("--dir", help="指定入库文档目录，默认使用配置中的 data_dir")
    args = parser.parse_args()
    main(query_mode=not args.data, data_path=args.dir)


if __name__ == "__main__":
    cmd_run()
