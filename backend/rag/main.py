import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from base import Config, logger


def main(query_mode=True, data_path=None, collection=None):
    if not query_mode:
        from rag.core.process_documents import process_documents
        from rag.core.vector_store import database_client, get_vector_store

        directory = Path(data_path or Config.DATA_DIR).expanduser().resolve()
        if not directory.is_dir():
            logger.warning("文档目录不存在：%s", directory)
            return
        client = database_client()
        try:
            exists = collection in client.list_collections()
        finally:
            client.close()
        if exists and input(f"将按主键更新已有集合 {collection}，请再次输入集合名确认：").strip() != collection:
            print("已取消写入")
            return
        documents = process_documents(str(directory))
        if documents:
            store = get_vector_store(collection, create=True, update=exists)
            try:
                store.add_documents(documents)
            finally:
                store.client.close()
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
        print(system.generate_answer(query, collection=collection))


def cmd_run():
    parser = argparse.ArgumentParser(description="ST RAG 聊天记忆查询和文档入库")
    parser.add_argument("--data", action="store_true", help="将文档写入向量库")
    parser.add_argument("--dir", help="指定入库文档目录，默认使用配置中的 data_dir")
    parser.add_argument("--collection", required=True, help="写入或检索的 Milvus 集合名称")
    args = parser.parse_args()
    main(query_mode=not args.data, data_path=args.dir, collection=args.collection)


if __name__ == "__main__":
    cmd_run()
