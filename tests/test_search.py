import os
import unittest
from unittest.mock import patch

from langchain_core.embeddings import DeterministicFakeEmbedding

import rag


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, EMBEDDING_PROVIDER="ollama"))
        rag.get_embeddings.cache_clear()
        self.addCleanup(rag.get_embeddings.cache_clear)

    def test_split_preserves_each_source(self):
        files = [
            {"path": "src/app.py", "content": "print('hello')\n" * 250},
            {"path": "README.md", "content": "Setup instructions"},
        ]
        chunks = rag.split_documents(rag.create_documents(files))
        self.assertGreater(len(chunks), 2)
        for chunk in chunks[:-1]:
            self.assertEqual(chunk.metadata["source"], "src/app.py")
            self.assertLessEqual(len(chunk.page_content), 1500)
        self.assertEqual(chunks[-1].metadata["source"], "README.md")
        self.assertEqual(chunks[-1].page_content, "Setup instructions")

    def test_empty_index(self):
        with self.assertRaisesRegex(ValueError, "No chunks"):
            rag.build_vector_store([])

    def test_faiss_returns_four_matches_with_exact_match_first(self):
        files = [{"path": f"{i}.py", "content": f"print({i})"} for i in range(6)]
        chunks = rag.split_documents(rag.create_documents(files))
        # Keep FAISS real while making this test independent of Ollama.
        with patch(
            "rag.OllamaEmbeddings", return_value=DeterministicFakeEmbedding(size=16)
        ):
            index = rag.build_vector_store(chunks)
        results = rag.search_codebase(index, "print(5)")
        self.assertEqual(index.index.ntotal, len(chunks))
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0].metadata["source"], "5.py")

    def test_search_preserves_repository_metadata(self):
        repository = {
            "metadata": {"name": "demo", "default_branch": "dev"},
            "files": [{"path": "src/main.py", "content": "print(42)"}],
        }
        chunks = rag.split_documents(rag.create_documents(repository))
        with patch(
            "rag.OllamaEmbeddings", return_value=DeterministicFakeEmbedding(size=16)
        ):
            index = rag.build_vector_store(chunks)
        results = rag.search_codebase(index, "print(42)")
        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].metadata,
            {"source": "src/main.py", "repository": "demo", "branch": "dev"},
        )

    def test_search_only_reuses_index_and_skips_chat(self):
        files = [{"path": "demo.py", "content": "print(42)"}]
        with (
            patch("sys.argv", ["rag.py", "--search-only"]),
            patch("builtins.input", side_effect=["url", "", "one", "two", "quit"]),
            patch("rag.load_repository", return_value={"files": files}),
            patch("rag.build_vector_store") as build,
            patch("rag.build_qa_chain") as chat,
            patch("builtins.print"),
        ):
            rag.main()
        build.assert_called_once()
        self.assertEqual(build.return_value.similarity_search.call_count, 2)
        chat.assert_not_called()
