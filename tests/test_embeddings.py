import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

import rag


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(os.environ, EMBEDDING_PROVIDER="huggingface", GROQ_API_KEY="")
        )
        rag.get_embeddings.cache_clear()
        self.addCleanup(rag.get_embeddings.cache_clear)

    def test_local_default_and_invalid_setting(self):
        del os.environ["EMBEDDING_PROVIDER"]
        self.assertEqual(rag.embedding_provider(), "ollama")
        os.environ["EMBEDDING_PROVIDER"] = "unknown"
        with self.assertRaises(rag.ConfigurationError):
            rag.embedding_provider()

    def test_cloud_never_falls_back_to_ollama(self):
        with patch("rag.ChatOllama") as local, patch("rag.ChatGroq") as groq:
            with self.assertRaises(rag.ConfigurationError):
                rag.get_llm()
            os.environ["GROQ_API_KEY"] = "test-key"
            self.assertIs(rag.get_llm(), groq.return_value)
            local.assert_not_called()

    def test_reuse_embedding_model_but_not_index(self):
        with (
            patch("langchain_huggingface.HuggingFaceEmbeddings") as model,
            patch("rag.OllamaEmbeddings") as local,
            patch("rag.FAISS.from_documents") as build,
        ):
            for text in ("first", "second"):
                rag.build_vector_store([Document(page_content=text)])
        model.assert_called_once()
        self.assertEqual(model.call_args.kwargs["model_kwargs"]["device"], "cpu")
        self.assertEqual(build.call_count, 2)
        local.assert_not_called()

    def test_cloud_splitter(self):
        with (
            patch("rag.get_tokenizer") as tokenizer,
            patch.object(
                rag.RecursiveCharacterTextSplitter, "from_huggingface_tokenizer"
            ) as factory,
        ):
            rag.split_documents([Document(page_content="sample")])
            factory.assert_called_once_with(
                tokenizer.return_value, chunk_size=220, chunk_overlap=30
            )

    def test_model_download_failure(self):
        with (
            patch("rag.get_tokenizer", side_effect=OSError("private details")),
            self.assertRaisesRegex(rag.EmbeddingError, "MiniLM"),
        ):
            rag.split_documents([])

    def test_large_cloud_index_rejected_before_embedding(self):
        with patch("rag.get_embeddings") as model:
            with self.assertRaises(rag.ConfigurationError):
                rag.build_vector_store([Document(page_content="file")] * 501)
            model.assert_not_called()
