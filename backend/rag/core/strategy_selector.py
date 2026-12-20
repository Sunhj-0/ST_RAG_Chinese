from base import logger
from rag.core.llm_provider import get_llm
from rag.core.prompts import RAGPrompts


class StrategySelector:
    def select_strategy(self, query):
        prompt = RAGPrompts.strategy_prompt().format(query=query)
        try:
            return get_llm().invoke(prompt).content.strip()
        except Exception:
            logger.exception("策略选择失败，使用直接检索")
            return "直接检索"
