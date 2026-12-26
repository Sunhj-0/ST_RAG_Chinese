from functools import lru_cache

from langchain_openai import ChatOpenAI
from openai import OpenAIError

from base import Config

LLM_ERRORS = (OpenAIError, ValueError, RuntimeError, OSError)


def message_text(content):
    """兼容纯文本和 OpenAI 兼容接口返回的多段文本。"""
    if isinstance(content, str):
        return content
    return "".join(part if isinstance(part, str) else part.get("text", "") for part in content)


@lru_cache(maxsize=1)
def _client(model, api_key, base_url):
    return ChatOpenAI(model=model, api_key=api_key, base_url=base_url, temperature=0.1)


def get_llm():
    return _client(Config.LLM_MODEL, Config.DASHSCOPE_API_KEY, Config.DASHSCOPE_BASE_URL)
