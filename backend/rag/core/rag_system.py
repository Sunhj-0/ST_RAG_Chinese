import sqlite3
from contextlib import closing

from pymilvus.exceptions import MilvusException

from base import Config, logger
from rag.core.llm_provider import LLM_ERRORS, get_llm, message_text
from rag.core.prompts import RAGPrompts
from rag.core.strategy_selector import StrategySelector
from rag.core.vector_store import get_vector_store


class RAGSystem:
    def __init__(self, storage="milvus"):
        self.storage = storage
        self.strategy_selector = StrategySelector()

    def _retrieve_entry(self, query, collection, strategy=None):
        strategy = strategy or self.strategy_selector.select_strategy(query)
        templates = {
            "回溯问题检索": RAGPrompts.backtracking_prompt,
            "子查询检索": RAGPrompts.subquery_prompt,
            "假设问题检索": RAGPrompts.hyde_prompt,
        }
        try:
            queries = [query]
            k = Config.RETRIEVAL_K
            if strategy in templates:
                prompt = templates[strategy]().format(query=query)
                result = message_text(get_llm().invoke(prompt).content).strip()
                if strategy == "子查询检索":
                    queries = [q.strip() for q in result.splitlines() if q.strip()]
                    k = max(1, k // 2)
                else:
                    queries = [result]

            store = get_vector_store(collection, storage=self.storage, create=False)
            unique = {}
            with closing(store):
                for text in queries:
                    docs = store.hybrid_search_with_rerank(text, k=k)
                    for doc in docs:
                        unique.setdefault(doc.page_content, doc)
            return list(unique.values())[: Config.CANDIDATE_M]
        except (*LLM_ERRORS, MilvusException, sqlite3.Error):
            logger.exception("记忆检索失败")
            return []

    def _context(self, query, collection, history=None):
        strategy = self.strategy_selector.select_strategy(query)
        if history:
            query = "\n\n".join([turn["question"] for turn in history] + [query])
        docs = self._retrieve_entry(query, collection, strategy)
        return "\n\n".join(doc.page_content for doc in docs)

    def generate_answer(self, query, collection):
        context = self._context(query, collection)
        prompt = RAGPrompts.rag_prompt().format(context=context, question=query)
        try:
            return message_text(get_llm().invoke(prompt).content).strip()
        except LLM_ERRORS:
            logger.exception("生成回答失败")
            return "生成回答失败，请稍后重试。"

    def generate_answer_withhistory(self, query, collection, history=None):
        recent = history[-5:] if isinstance(history, list) else []
        turn = RAGPrompts.history_turn_prompt()
        dialogue = "\n".join(turn.format(question=h["question"], answer=h["answer"]) for h in recent)
        context = self._context(query, collection, recent)
        prompt = RAGPrompts.rag_prompt_withhistory().format(context=context, question=query, history=dialogue)
        try:
            for chunk in get_llm().stream(prompt):
                yield message_text(chunk.content)
        except LLM_ERRORS:
            logger.exception("流式回答失败")
            yield "生成回答失败，请稍后重试。"
