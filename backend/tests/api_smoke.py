"""用真实 Milvus、临时后端配置和模拟厂商 HTTP 响应验证 API 版完整流程。"""

import json
import shutil
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

import main
from base import Config
from base.config import Settings
from rag.core import embedding_provider, model_api, process_documents, vector_store
from tests.test_setup import OPTIONS


def provider(request):
    body = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer synthetic-key"
    if request.url.path.endswith("/embeddings"):
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "index": i,
                        "embedding": ([1, 0] if "湖边" in text else [0, 1]) + [0] * (body["dimensions"] - 2),
                    }
                    for i, text in enumerate(body["input"])
                ]
            },
        )
    assert request.url.path.endswith("/reranks")
    assert len(body["documents"]) == 2
    return httpx.Response(
        200,
        json={
            "results": [
                {"index": i, "relevance_score": 1 if "山顶" in text else 0}
                for i, text in enumerate(body["documents"])
            ]
        },
    )


@contextmanager
def isolated_api():
    name = "strag_api_test_" + uuid4().hex
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory()))
        shutil.copyfile(Path(main.__file__).with_name("config.ini"), root / "config.ini")
        cfg = Settings(root)
        cfg.update(
            {
                "milvus": {
                    "host": Config.MILVUS_HOST,
                    "port": Config.MILVUS_PORT,
                    "database_name": Config.MILVUS_DATABASE,
                }
            }
        )
        for module in (main, embedding_provider, process_documents, vector_store):
            stack.enter_context(patch.object(module, "Config", cfg))
        http = stack.enter_context(httpx.Client(transport=httpx.MockTransport(provider)))
        stack.enter_context(patch.object(model_api, "_http", return_value=http))
        with closing(vector_store.database_client()) as db:
            if db.has_collection(name):
                raise RuntimeError("测试名称已存在")
            try:
                yield name
            finally:
                if db.has_collection(name):
                    vector_store.drop_collection(name)


def main_test():
    with isolated_api() as name, ExitStack() as stack:
        client = stack.enter_context(
            TestClient(main.app, base_url="http://127.0.0.1:8001", client=("127.0.0.1", 50000))
        )
        headers = {"X-ST-RAG": "models", "Origin": "http://localhost:8000"}
        client.put("/api/model-keys/shared", headers=headers, content="synthetic-key").raise_for_status()
        response = client.put("/api/models", headers=headers, json=OPTIONS | {"embedding_dimensions": 2})
        options = response.raise_for_status().json()["retrieval"]
        client.put(
            "/api/config", json=options | {"dense_index": "FLAT", "rerank_enabled": True}
        ).raise_for_status()
        reply = client.post(
            "/api/index/selected",
            headers={"X-ST-RAG": "index"},
            files=[
                ("options", (None, json.dumps({"collection": name}))),
                ("files", ("a.txt", "湖边散步")),
                ("files", ("b.md", "# 山顶日出")),
            ],
        )
        reply.raise_for_status()
        status = client.get("/api/index").json()
        assert status["state"] == "success" and status["done"] == 2, status
        response = client.post("/api/recall", json={"collection": name, "query": "湖边"})
        result = response.raise_for_status().json()["items"]
        assert len(result) == 2 and "山顶" in result[0]["text"], result
        print("API smoke passed", name)


if __name__ == "__main__":
    main_test()
