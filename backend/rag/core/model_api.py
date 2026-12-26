"""向量和重排 API 客户端。异常只包含可安全展示的诊断信息。"""

from functools import lru_cache
from math import isfinite

import httpx

from base.config import ModelAPI


class ModelAPIError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _http():
    return httpx.Client(follow_redirects=False)


def _post(api: ModelAPI, body):
    if not api.key:
        raise ValueError("未配置模型 API 密钥，请检查后端配置和环境变量")
    try:
        response = _http().post(
            api.url,
            headers={"Authorization": f"Bearer {api.key}"},
            json={"model": api.model, **body},
            timeout=api.timeout,
        )
        if not response.is_success:
            raise ModelAPIError(
                f"模型 API 请求失败（HTTP {response.status_code}），请检查地址、密钥和模型限制"
            )
        data = response.json()
    except httpx.TimeoutException:
        raise ModelAPIError("模型 API 请求超时") from None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        raise ModelAPIError("模型 API 连接失败或响应不是有效 JSON") from None
    if not isinstance(data, dict) or "error" in data:
        raise ModelAPIError("模型 API 返回错误，请检查模型和接口配置")
    return data


def _ordered(items, count, *, native=False):
    # 返回顺序并不总是输入顺序。缺项、重复或越界都不能继续入库。
    by_index = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                raise ModelAPIError("模型 API 返回的结果格式无效")
            index = item.get("index")
            if native and "text_index" in item:
                if "index" in item and item["text_index"] != index:
                    raise ModelAPIError("向量 API 返回的结果序号冲突")
                index = item["text_index"]
            if type(index) is not int or not 0 <= index < count or index in by_index:
                raise ModelAPIError("模型 API 返回的结果序号无效")
            by_index[index] = item
    if len(by_index) != count:
        raise ModelAPIError("模型 API 返回的结果数量与输入不符")
    return [by_index[i] for i in range(count)]


def _number(value):
    return type(value) in (int, float) and abs(value) <= 3.4028235e38 and isfinite(value)


def _sparse(entries):
    row = {}
    if not isinstance(entries, list) or not entries:
        raise ModelAPIError("向量 API 未返回稀疏向量，请检查模型是否支持")
    for entry in entries:
        index = entry.get("index") if isinstance(entry, dict) else None
        if (
            type(index) is not int
            or not 0 <= index < 2**32 - 1
            or index in row
            or not _number(entry.get("value"))
        ):
            raise ModelAPIError("向量 API 返回的稀疏向量无效")
        row[index] = entry["value"]
    return row


class APIEmbeddings:
    def __init__(self, api: ModelAPI, dimensions: int, batch_size: int):
        self.api = api
        self.dim = {"dense": dimensions}
        self.batch_size = batch_size

    def encode_documents(self, texts):
        return self._encode(texts, "document")

    def encode_queries(self, texts):
        return self._encode(texts, "query")

    def _encode(self, texts, text_type):
        dense, sparse = [], []
        size = self.dim["dense"]
        native = self.api.provider == "dashscope"
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if native:
                data = _post(
                    self.api,
                    {
                        "input": {"texts": batch},
                        "parameters": {
                            "text_type": text_type,
                            "dimension": size,
                            "output_type": "dense&sparse",
                        },
                    },
                )
                output = data.get("output")
                items = output.get("embeddings") if isinstance(output, dict) else None
            else:
                data = _post(self.api, {"input": batch, "dimensions": size, "encoding_format": "float"})
                items = data.get("data")
            for item in _ordered(items, len(batch), native=native):
                vector = item.get("embedding")
                if not isinstance(vector, list) or len(vector) != size or not all(map(_number, vector)):
                    raise ModelAPIError("向量 API 返回的维度或数值无效，请检查 embedding_dimensions")
                dense.append(vector)
                if native:
                    sparse.append(_sparse(item.get("sparse_embedding")))
        return {"dense": dense, "sparse": sparse}


def rerank_scores(api: ModelAPI, query, documents):
    data = _post(
        api, {"query": query, "documents": documents, "top_n": len(documents), "return_documents": False}
    )
    items = _ordered(data.get("results"), len(documents))
    scores = [item.get("relevance_score") for item in items]
    if not all(map(_number, scores)):
        raise ModelAPIError("重排 API 返回的相关性分数无效")
    return scores
