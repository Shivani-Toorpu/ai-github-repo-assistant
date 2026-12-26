import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from requests import RequestException

import agent
from rag import create_documents
from tools import create_tools


def request(name, args, call_id="1"):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.repo = {"files": [{"path": "src/app.py", "content": "print(42)"}]}
        self.index = Mock()
        self.index.similarity_search.return_value = create_documents(self.repo)
        self.tools = create_tools(self.repo, self.index, "demo", "project")
        self.by_name = {tool.name: tool for tool in self.tools}

    def test_read_is_limited_to_loaded_files(self):
        read = self.by_name["read_file"]
        for path in ["../.env", "missing.py", "agent.py"]:
            self.assertIn("not found", read.invoke({"file_path": path}))
        self.assertIn("print(42)", read.invoke({"file_path": "src/app.py"}))

    def test_long_file(self):
        repo = {"files": [{"path": "main.py", "content": "a" * 8000 + "tail"}]}
        read = create_tools(repo, self.index, "demo", "project")[1]
        output = read.invoke({"file_path": "main.py"})
        self.assertIn("truncated", output)
        self.assertNotIn("tail", output)

    @patch("github_loader.github_get")
    def test_commit_coverage(self, get):
        commit = {
            "sha": "abc",
            "commit": {"message": "Fix", "author": {"name": "A", "date": "today"}},
        }
        file = {
            "filename": "demo.py",
            "status": "added",
            "additions": 1,
            "deletions": 0,
        }
        get.side_effect = [
            [commit],
            {"files": [file, dict(file, patch="a" * 1200)] + [file] * 5},
        ]
        data = json.loads(self.by_name["get_recent_commits"].invoke({}))
        changes = data["latest_commit_changes"]
        self.assertEqual(len(changes), 5)
        self.assertIsNone(changes[0]["patch"])
        self.assertEqual(len(changes[1]["patch"]), 1000)
        self.assertTrue(changes[1]["truncated"])
        get.assert_called_with("/repos/demo/project/commits/abc")

    def test_commit_failures(self):
        history = self.by_name["get_recent_commits"]
        with patch("github_loader.github_get", side_effect=RequestException):
            self.assertIn("unavailable", history.invoke({}))
        with patch("github_loader.github_get", return_value=[]):
            self.assertIn("No commits", history.invoke({}))
        with (
            patch("tools.fetch_recent_commits", return_value=[{"sha": "abc"}]),
            patch("tools.fetch_commit_details", side_effect=RequestException),
        ):
            self.assertIn("abc", history.invoke({}))

    @patch("agent.get_llm")
    def test_search_then_read(self, get_llm):
        model = get_llm.return_value.bind_tools.return_value
        model.invoke.side_effect = [
            request("search_codebase", {"query": "output"}),
            request("read_file", {"file_path": "src/app.py"}, "2"),
            AIMessage(content="src/app.py prints 42."),
        ]
        graph = agent.build_agent(self.tools, self.repo)
        messages = graph.invoke({"messages": [("user", "Explain the output")]})[
            "messages"
        ]
        replies = [m for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual([m.name for m in replies], ["search_codebase", "read_file"])
        self.assertTrue(all("print(42)" in m.content for m in replies))
        self.assertEqual(messages[-1].content, "src/app.py prints 42.")
        self.index.similarity_search.assert_called_once_with("output", k=4)

    @patch("agent.get_llm")
    def test_explicit_file_read_reaches_model_before_search(self, get_llm):
        model = get_llm.return_value.bind_tools.return_value
        model.invoke.return_value = AIMessage(content="src/app.py prints 42.")
        graph = agent.build_agent(self.tools, self.repo)
        for prompt in ("Read src/app.py and explain it", "Please read `src/app.py`."):
            graph.invoke({"messages": [("user", prompt)]})
            evidence = model.invoke.call_args.args[0][-1]
            self.assertIsInstance(evidence, ToolMessage)
            self.assertEqual(evidence.name, "read_file")
            self.assertIn("print(42)", evidence.content)
        self.index.similarity_search.assert_not_called()

    @patch("agent.get_llm")
    def test_limit_stops_loop(self, get_llm):
        model = get_llm.return_value.bind_tools.return_value
        model.invoke.side_effect = lambda messages: request(
            "search_codebase", {"query": "loop"}
        )
        graph = agent.build_agent(self.tools, self.repo)
        with self.assertRaises(GraphRecursionError):
            graph.invoke(
                {"messages": [("user", "loop")]}, config={"recursion_limit": 8}
            )
