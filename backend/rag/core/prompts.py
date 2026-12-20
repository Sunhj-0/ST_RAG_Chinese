from langchain_core.prompts import PromptTemplate

from base import Config


class RAGPrompts:
    """每次调用读取当前模板，避免缓存旧配置。"""

    @staticmethod
    def rag_prompt():
        return PromptTemplate.from_template(Config.PROMPTS["rag"])

    @staticmethod
    def rag_prompt_withhistory():
        return PromptTemplate.from_template(Config.PROMPTS["rag_with_history"])

    @staticmethod
    def strategy_prompt():
        return PromptTemplate.from_template(Config.PROMPTS["strategy"])

    @staticmethod
    def hyde_prompt():
        return PromptTemplate.from_template(Config.PROMPTS["hyde"])

    @staticmethod
    def subquery_prompt():
        return PromptTemplate.from_template(Config.PROMPTS["subquery"])

    @staticmethod
    def backtracking_prompt():
        return PromptTemplate.from_template(Config.PROMPTS["backtracking"])

    @staticmethod
    def history_turn_prompt():
        return PromptTemplate.from_template(Config.PROMPTS["history_turn"])
