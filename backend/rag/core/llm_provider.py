from functools import lru_cache

from langchain_openai import ChatOpenAI

from base import Config


@lru_cache(maxsize=1)
def _client(model, api_key, base_url):
    return ChatOpenAI(model=model, api_key=api_key, base_url=base_url, temperature=0.1)


def get_llm():
    return _client(Config.LLM_MODEL, Config.DASHSCOPE_API_KEY, Config.DASHSCOPE_BASE_URL)
