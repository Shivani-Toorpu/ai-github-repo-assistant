import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import rag


class QuestionAnsweringTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            Document(page_content="print(42)", metadata={"source": "src/app.py"}),
            Document(
                page_content="Run python app.py", metadata={"source": "README.md"}
            ),
        ]

    def test_question_uses_retrieved_context_and_actual_paths(self):
        store = Mock()
        store.similarity_search.return_value = self.docs
        chain = Mock()
        chain.invoke.return_value = "Run the app [2]. It prints 42 [1]. See [2]."
        answer = rag.answer_question(store, chain, "How do I run it?")
        chain.invoke.assert_called_once_with(
            {
                "question": "How do I run it?",
                "context": "[1] src/app.py\nprint(42)\n\n[2] README.md\nRun python app.py",
            }
        )
        self.assertEqual(
            answer,
            chain.invoke.return_value + "\n\nSources\n[1] src/app.py\n[2] README.md",
        )

    def test_no_results_skips_generation(self):
        store, chain = Mock(), Mock()
        store.similarity_search.return_value = []
        self.assertEqual(rag.answer_question(store, chain, "Why?"), rag.NO_EVIDENCE)
        chain.invoke.assert_not_called()

    def test_unanswered_question_has_no_sources(self):
        for text in ("", "  ", rag.NO_EVIDENCE):
            self.assertEqual(rag.format_answer(text, self.docs), rag.NO_EVIDENCE)

    def test_missing_or_invalid_citations(self):
        for text in ("No citation", "Bad [0]", "Bad [1] [3]", "Uses items[1]"):
            with self.subTest(text=text):
                self.assertIn("invalid citations", rag.format_answer(text, self.docs))

    def test_array_index_is_not_a_citation(self):
        answer = rag.format_answer("Reads items[0] [2].", self.docs)
        self.assertTrue(answer.endswith("Sources\n[2] README.md"))

    def test_provider_selection_without_network(self):
        for key in ("", "test-key"):
            with (
                self.subTest(key=key),
                patch.dict("os.environ", {"GROQ_API_KEY": key}),
                patch("rag.ChatOllama") as local,
                patch("rag.ChatGroq") as cloud,
                patch("builtins.print"),
            ):
                selected, unused = (cloud, local) if key else (local, cloud)
                selected.return_value = RunnableLambda(lambda prompt: "Answer [1]")
                chain = rag.build_qa_chain()
                self.assertEqual(
                    chain.invoke({"context": "code", "question": "?"}), "Answer [1]"
                )
                selected.assert_called_once()
                unused.assert_not_called()
