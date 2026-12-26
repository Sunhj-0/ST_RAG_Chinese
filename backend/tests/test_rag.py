import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scipy.sparse import csr_array

from base.config import Settings
from rag.core import (
    embedding_provider,
    prompts,
    rag_system,
    strategy_selector,
    vector_store,
)


class RagTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "config.ini", root / "config.ini")
        self.cfg = Settings(root)
        for module in (embedding_provider, prompts, rag_system, vector_store):
            self.enterContext(patch.object(module, "Config", self.cfg))

    def test_txt_encodings(self):
        from rag.core import process_documents

        folder = Path(self.cfg.DATA_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        for encoding in ("utf-8-sig", "gb18030"):
            (folder / f"{encoding}.txt").write_text("巴蜀与唐门", encoding=encoding)
        with patch.object(process_documents, "logger"), patch.object(process_documents, "Config", self.cfg):
            docs = process_documents.process_documents(str(folder))
        self.assertEqual([d.page_content for d in docs], ["巴蜀与唐门"] * 2)
        self.assertEqual(len({d.metadata["parent_id"] for d in docs}), 2)

    @patch("torch.cuda.is_available")
    def test_local_model_config(self, cuda_available):
        with patch.object(embedding_provider, "_client") as client:
            cuda_available.return_value = False
            self.cfg.reload()
            embedding_provider.get_embeddings()
            client.assert_called_with(str(self.cfg.root / "rag/models/bge_m3"), "cpu")
            self.assertEqual(self.cfg.read()["device"]["device"], "cuda")

            cuda_available.return_value = True
            self.cfg.reload()
            embedding_provider.get_embeddings()
            client.assert_called_with(self.cfg.EMBEDDING_MODEL_PATH, "cuda")

            self.cfg.update({"device": {"device": "cpu"}})
            embedding_provider.get_embeddings()
            client.assert_called_with(self.cfg.EMBEDDING_MODEL_PATH, "cpu")

    def test_sparse_rows(self):
        matrix = csr_array([[0, 0.5, 0], [1, 0, 2]])
        self.assertEqual(list(embedding_provider.sparse_rows(matrix)), [{1: 0.5}, {0: 1, 2: 2}])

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
            load.assert_called_once_with(self.cfg.RERANK_MODEL_PATH, self.cfg.DEVICE)

    def test_max_child_progress_preserves_parent_order(self):
        hits = [
            {"entity": {"parent_id": key, "parent_content": key, "progress": progress}}
            for key, progress in [("a", 0.1), ("b", 0), ("a", 0.77), ("a", 0.25)]
        ]
        docs = vector_store._rank_parents("q", hits)
        self.assertEqual([(d.page_content, d.metadata["progress"]) for d in docs], [("a", 0.77), ("b", 0)])

    def test_semantic_boundaries_and_offsets(self):
        from rag.core import process_documents
        from rag.text_spliter import semantic

        text = "甲。乙。丙。丁。戊。己。庚。辛。"
        pages = [
            vector_store.Document(page_content=s, metadata={"file_path": "book.md"})
            for s in (text, "重复" * 10)
        ]
        self.cfg.update({"retrieval": {"chunk_strategy": "semantic"}})
        with (
            patch.object(process_documents, "Config", self.cfg),
            patch.object(process_documents, "load_documents_from_directory", return_value=pages),
            patch.object(semantic, "get_embeddings") as model,
        ):
            encode = model.return_value.encode_documents
            encode.return_value = {"dense": [[1, 0]] * 3 + [[0, 1]] * 5}
            docs = process_documents.process_documents(".", 10, 5, 1)
            encode.assert_called_once()
            self.assertEqual(docs[0].metadata["parent_content"], "甲。乙。丙。")
            original = "".join(p.page_content for p in pages)
            for doc in docs:
                start = round(doc.metadata["progress"] * len(original))
                self.assertEqual(original[start : start + len(doc.page_content)], doc.page_content)
                self.assertLessEqual(len(doc.page_content), 5)
                self.assertLessEqual(len(doc.metadata["parent_content"]), 10)
            self.assertEqual(docs[-1].metadata["progress"], 34 / 36)
            self.cfg.update({"retrieval": {"chunk_strategy": "recursive"}})
            with patch.object(process_documents, "MarkdownTextSplitter") as markdown:
                self.assertTrue(process_documents.process_documents(".", 10, 5, 1))
                markdown.assert_not_called()
                encode.assert_called_once()

    def test_live_prompts_and_history(self):
        llm = Mock()
        self.enterContext(patch.object(strategy_selector, "get_llm", return_value=llm))
        self.enterContext(patch.object(rag_system, "get_llm", return_value=llm))
        store = self.enterContext(patch.object(rag_system, "get_vector_store")).return_value
        store.hybrid_search_with_rerank.return_value = [Mock(page_content="雨天")]
        llm.invoke.return_value.content = "直接检索"
        llm.stream.return_value = [Mock(content=[{"type": "text", "text": "好"}])]
        system = rag_system.RAGSystem()
        self.cfg.update({"prompts": {"strategy": "选择 {query}", "rag": "{context} / {question}"}})
        system.generate_answer("今天", "book")
        self.assertEqual(llm.invoke.call_args_list[0].args, ("选择 今天",))
        llm.invoke.assert_called_with("雨天 / 今天")
        history = [{"question": "去哪", "answer": "湖边"}]
        self.assertEqual(list(system.generate_answer_withhistory("几点", "book", history=history)), ["好"])
        self.assertIn("湖边", llm.stream.call_args.args[0])
        self.assertEqual(store.hybrid_search_with_rerank.call_args.args[0], "去哪\n\n几点")

    def test_hybrid_modes(self):
        model = self.enterContext(patch.object(vector_store, "get_embeddings")).return_value
        model.dim = {"dense": 2}
        model.encode_queries.return_value = model.encode_documents.return_value = {
            "dense": [[0.1, 0.2]],
            "sparse": csr_array([[0, 0.5]]),
        }
        self.enterContext(patch.object(vector_store, "logger"))
        client_class = vector_store.MilvusClient
        client = self.enterContext(patch.object(vector_store, "MilvusClient")).return_value
        client.has_collection.return_value = False
        client.create_schema = client_class.create_schema
        client.prepare_index_params = client_class.prepare_index_params
        client.hybrid_search.return_value = [[]]
        doc = Mock(
            page_content="下周三",
            metadata={"progress": 0.25, "parent_id": "1", "parent_content": "下周三去湖边"},
        )
        self.addCleanup(vector_store._store.cache_clear)
        for mode in ("dense_sparse", "dense_bm25"):
            self.cfg.update({"retrieval": {"hybrid_mode": mode}})
            store = vector_store.get_vector_store("book", create=True)
            schema = client.create_collection.call_args.kwargs["schema"]
            schema.verify()
            self.assertEqual(bool(schema.functions), mode == "dense_bm25")
            store.add_documents([doc])
            row = client.upsert.call_args.kwargs["data"][0]
            self.assertEqual(row["source"], store.collection_name)
            self.assertEqual("sparse_vector" in row, mode == "dense_sparse")
            self.cfg.update(
                {
                    "retrieval": {
                        "dense_weight": 0.3,
                        "sparse_weight": 0.9,
                        "dense_k": 8,
                        "sparse_k": 6,
                        "nprobe": 4,
                    }
                }
            )
            store.hybrid_search_with_rerank("下周三")
            args = client.hybrid_search.call_args.kwargs
            dense, sparse = args["reqs"]
            self.assertEqual((dense.expr, sparse.expr), ("", ""))
            self.assertEqual((dense.limit, sparse.limit), (8, 6))
            self.assertEqual(dense.param["params"]["nprobe"], 4)
            self.assertEqual(args["ranker"].dict()["params"]["weights"], [0.3, 0.9])
            if mode == "dense_sparse":
                self.assertEqual(sparse.data, [row["sparse_vector"]])
            else:
                self.assertEqual(sparse.data, ["下周三"])
                self.assertEqual(sparse.param["metric_type"], "BM25")

    def test_chunk_progress(self):
        from rag.core import process_documents

        pages = [
            vector_store.Document(page_content=text, metadata={"source": "memory", "file_path": "a.txt"})
            for text in ("甲乙丙丁戊己庚辛", "甲乙丙丁")
        ]
        with patch.object(process_documents, "load_documents_from_directory", return_value=pages):
            docs = process_documents.process_documents(".", 6, 4, 1)
        self.assertEqual([d.metadata["progress"] for d in docs], [0, 3 / 12, 5 / 12, 8 / 12])

    def test_no_implicit_create_or_update(self):
        with patch.object(vector_store, "MilvusClient") as client:
            with self.assertRaises(ValueError):
                vector_store.get_vector_store("")
            client.return_value.has_collection.return_value = False
            with self.assertRaisesRegex(ValueError, "集合不存在"):
                vector_store.get_vector_store("book")
            with self.assertRaisesRegex(ValueError, "集合不存在"):
                vector_store.get_vector_store("book", create=True, update=True)
            client.return_value.create_collection.assert_not_called()
            client.return_value.has_collection.return_value = True
            with self.assertRaisesRegex(ValueError, "确认"):
                vector_store.get_vector_store("book", create=True)
            client.return_value.describe_collection.return_value = {"fields": []}
            with self.assertRaisesRegex(ValueError, "不兼容"):
                vector_store.get_vector_store("book", create=True, update=True)
            client.return_value.upsert.assert_not_called()
