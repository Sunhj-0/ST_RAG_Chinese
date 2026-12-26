from base import logger
from rag.core.llm_provider import LLM_ERRORS, get_llm, message_text
from rag.core.prompts import RAGPrompts


class StrategySelector:
    def select_strategy(self, query):
        prompt = RAGPrompts.strategy_prompt().format(query=query)
        try:
            return message_text(get_llm().invoke(prompt).content).strip()
        except LLM_ERRORS:
            logger.exception("策略选择失败，使用直接检索")
            return "直接检索"
