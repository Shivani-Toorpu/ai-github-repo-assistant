import os
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError
from requests import RequestException
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, EMBEDDING_PROVIDER="ollama"))
        self.load = self.enterContext(patch("github_loader.load_repository"))
        self.load.return_value = {
            "metadata": {"name": "demo", "default_branch": "main", "stars": 2},
            "files": [{"path": "main.py", "content": "print(42)"}],
        }
        self.index = self.enterContext(patch("rag.build_vector_store"))
        self.agent = self.enterContext(patch("agent.build_agent")).return_value
        self.agent.invoke.side_effect = self.reply
        self.overview = self.enterContext(
            patch("rag.generate_overview", return_value="Summary")
        )
        self.readme = self.enterContext(
            patch("rag.generate_readme", return_value="# Demo")
        )
        self.ui = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20
        ).run()
        self.assertFalse(self.ui.exception)

    @staticmethod
    def reply(inputs, config):
        tool = AIMessage(
            content="", tool_calls=[{"id": "1", "name": "read_file", "args": {}}]
        )
        return {
            "messages": [*inputs["messages"], tool, AIMessage(content="It prints 42.")]
        }

    def click(self, label):
        next(b for b in self.ui.button if b.label == label).click().run()
        self.assertFalse(self.ui.exception)

    def analyze(self, name="demo"):
        self.ui.text_input[0].set_value(f"https://github.com/example/{name}")
        self.click("Analyze repository")

    def ask(self, question):
        self.ui.chat_input[0].set_value(question).run()
        self.assertFalse(self.ui.exception)

    def test_repository_controls_are_on_the_main_page(self):
        self.assertEqual(self.ui.main.text_input[0].label, "Public GitHub URL")
        self.assertFalse(self.ui.sidebar.text_input)
        self.analyze()
        self.assertFalse(self.ui.sidebar.button)
        buttons = [button.label for button in self.ui.main.button]
        for label in ("Analyze repository", "Reset repository", "Clear chat"):
            self.assertIn(label, buttons)
        self.assertEqual(self.ui.main.expander[0].label, "Indexed files")

    def test_memory_window_and_index_reuse(self):
        self.analyze()
        for i in range(7):
            self.ask(f"Question {i}")
        history = self.agent.invoke.call_args.args[0]["messages"]
        self.assertEqual(len(history), 11)
        self.assertEqual(history[0].content, "Question 1")
        self.assertEqual(history[-1].content, "Question 6")
        self.assertEqual(len(self.ui.chat_message), 14)
        self.assertEqual(self.ui.session_state["messages"][-1]["tools"], ["read_file"])
        self.click("Clear chat")
        self.assertFalse(self.ui.chat_message)
        self.ask("New topic")
        self.assertEqual(len(self.agent.invoke.call_args.args[0]["messages"]), 1)
        self.index.assert_called_once()
        self.load.assert_called_once()

    def test_documents_download_and_reset(self):
        self.analyze()
        self.click("Generate overview")
        self.click("Generate README")
        self.ask("What does main.py do?")
        self.click("Clear chat")
        self.assertEqual(self.ui.session_state["overview"], "Summary")
        self.assertEqual(self.ui.session_state["readme"], "# Demo")
        self.assertEqual(self.ui.get("download_button")[0].label, "Download README.md")
        self.assertIn("# Demo", [block.value for block in self.ui.code])
        self.overview.assert_called_once()
        self.readme.assert_called_once()
        self.click("Reset repository")
        self.assertEqual(self.ui.text_input[0].value, "")
        for key in ("repository", "agent", "vector_store", "readme", "overview"):
            self.assertIsNone(self.ui.session_state[key])

    def test_failed_then_successful_switch(self):
        self.analyze()
        self.ask("Hello")
        self.click("Generate README")
        self.load.side_effect = RequestException("offline")
        self.analyze("other")
        self.assertTrue(self.ui.error)
        self.assertEqual(len(self.ui.chat_message), 2)
        self.assertTrue(self.ui.session_state["repo_url"].endswith("/demo"))
        self.load.side_effect = None
        self.analyze("other")
        self.assertFalse(self.ui.chat_message)
        self.assertIsNone(self.ui.session_state["readme"])
        self.assertTrue(self.ui.session_state["repo_url"].endswith("/other"))

    def test_agent_error_does_not_enter_history(self):
        self.analyze()
        self.agent.invoke.side_effect = GraphRecursionError("loop")
        self.ask("Loop")
        self.assertTrue(self.ui.error)
        self.assertEqual(self.ui.session_state["messages"], [])

    def test_invalid_url_and_empty_repository(self):
        self.click("Analyze repository")
        self.assertTrue(self.ui.error)
        self.load.assert_not_called()
        self.load.return_value["files"] = []
        self.analyze()
        self.assertTrue(self.ui.error)
        self.index.assert_not_called()

    def test_cloud_missing_key(self):
        with patch.dict(os.environ, EMBEDDING_PROVIDER="huggingface", GROQ_API_KEY=""):
            self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertIn("GROQ_API_KEY", self.ui.error[0].value)
        self.load.assert_not_called()

    def test_session_isolation(self):
        self.index.side_effect = [object(), object()]
        self.analyze("first")
        self.ask("First session")
        first = self.ui
        self.ui = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20
        ).run()
        self.analyze("second")
        self.assertIsNot(
            first.session_state["vector_store"], self.ui.session_state["vector_store"]
        )
        self.assertEqual(self.ui.session_state["messages"], [])
        self.click("Reset repository")
        first.run()
        self.assertEqual(first.session_state["messages"][0]["content"], "First session")
        self.assertTrue(first.session_state["repo_url"].endswith("/first"))

    def test_cloud_cooldown(self):
        with (
            patch.dict(
                os.environ, EMBEDDING_PROVIDER="huggingface", GROQ_API_KEY="test"
            ),
            patch("rag.split_documents", return_value=["chunk"]),
        ):
            self.analyze()
            self.click("Generate overview")
            self.click("Generate README")
            self.overview.assert_called_once()
            self.readme.assert_not_called()
            self.assertTrue(self.ui.warning)
