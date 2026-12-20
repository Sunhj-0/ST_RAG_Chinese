import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from base.config import Settings
from rag.core import embedding_provider, prompts, rag_system, strategy_selector, vector_store


class RagTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "config.ini", root / "config.ini")
        self.cfg = Settings(root)
        for module in (embedding_provider, prompts, rag_system, vector_store):
            self.enterContext(patch.object(module, "Config", self.cfg))

    def test_ollama_config(self):
        with patch.object(embedding_provider, "OllamaEmbeddings") as client:
            self.addCleanup(embedding_provider._client.cache_clear)
            embedding_provider.get_embeddings()
            client.assert_called_with(base_url="http://127.0.0.1:11434", model="bge-m3")
            self.cfg.update({"model": {"ollama_base_url": "http://localhost:1234"}})
            embedding_provider.get_embeddings()
            client.assert_called_with(base_url="http://localhost:1234", model="bge-m3")

    def test_rerank_switch(self):
        hits = [{"entity": {"parent_id": s, "parent_content": s}} for s in "aabc"]
        with patch.object(vector_store, "_reranker") as load:
            def result():
                return [d.page_content for d in vector_store._rank_parents("q", hits)]
            self.assertEqual(result(), ["a", "b"])
            load.assert_not_called()
            self.cfg.update({"retrieval": {"rerank_enabled": True}})
            load.return_value.predict.return_value = [0, 1, 1]
            self.assertEqual(result(), ["b", "c"])
            self.cfg.update({"retrieval": {"rerank_enabled": False, "candidate_m": 1}})
            self.assertEqual(result(), ["a"])
            load.assert_called_once()

    def test_live_prompts_and_history(self):
        llm = Mock()
        self.enterContext(patch.object(strategy_selector, "get_llm", return_value=llm))
        self.enterContext(patch.object(rag_system, "get_llm", return_value=llm))
        store = self.enterContext(patch.object(rag_system, "get_vector_store")).return_value
        store.hybrid_search_with_rerank.return_value = [Mock(page_content="雨天")]
        llm.invoke.return_value.content = "直接检索"
        llm.stream.return_value = [Mock(content="好")]
        system = rag_system.RAGSystem()
        self.cfg.update({"prompts": {"strategy": "选择 {query}", "rag": "{context} / {question}"}})
        system.generate_answer("今天")
        self.assertEqual(llm.invoke.call_args_list[0].args, ("选择 今天",))
        llm.invoke.assert_called_with("雨天 / 今天")
        history = [{"question": "去哪", "answer": "湖边"}]
        self.assertEqual(list(system.generate_answer_withhistory("几点", history=history)), ["好"])
        self.assertIn("湖边", llm.stream.call_args.args[0])
        self.assertEqual(store.hybrid_search_with_rerank.call_args.args[0], "去哪\n\n几点")

    def test_hybrid_modes(self):
        model = self.enterContext(patch.object(vector_store, "get_embeddings")).return_value
        model.embed_query.return_value = [0.1, 0.2]
        model.embed_documents.return_value = [[0.1, 0.2]]
        self.enterContext(patch.object(vector_store, 'logger'))
        self.enterContext(patch.object(vector_store, 'sparse_vectors', return_value=[{1: 0.5}]))
        client_class = vector_store.MilvusClient
        client = self.enterContext(patch.object(vector_store, "MilvusClient")).return_value
        client.has_collection.return_value = False
        client.create_schema = client_class.create_schema
        client.prepare_index_params = client_class.prepare_index_params
        client.hybrid_search.return_value = [[]]
        doc = Mock(page_content="下周三", metadata={"parent_id": "1", "parent_content": "下周三去湖边"})
        self.addCleanup(vector_store._store.cache_clear)
        for mode in ("dense_sparse", "dense_bm25"):
            self.cfg.update({"retrieval": {"hybrid_mode": mode}})
            store = vector_store.get_vector_store()
            schema = client.create_collection.call_args.kwargs["schema"]
            schema.verify()
            self.assertEqual(bool(schema.functions), mode == "dense_bm25")
            store.add_documents([doc])
            row = client.upsert.call_args.kwargs["data"][0]
            self.assertEqual("sparse_vector" in row, mode == "dense_sparse")
            self.cfg.update({"retrieval": {"dense_weight": 0.3, "sparse_weight": 0.9,
                                           "dense_k": 8, "sparse_k": 6, "nprobe": 4}})
            store.hybrid_search_with_rerank("下周三", source_filter="memory")
            args = client.hybrid_search.call_args.kwargs
            dense, sparse = args["reqs"]
            self.assertEqual((dense.limit, sparse.limit), (8, 6))
            self.assertEqual(dense.param["params"]["nprobe"], 4)
            self.assertEqual(args["ranker"].dict()["params"]["weights"], [0.3, 0.9])
            if mode == "dense_sparse":
                self.assertEqual(sparse.data, [row["sparse_vector"]])
            else:
                self.assertEqual(sparse.data, ["下周三"])
                self.assertEqual(sparse.param["metric_type"], "BM25")
