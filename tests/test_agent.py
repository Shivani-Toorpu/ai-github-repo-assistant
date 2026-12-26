import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from requests import RequestException

import agent
from rag import create_documents
from tools import create_tools


def request(name, args, call_id="1"):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


class AgentTests(unittest.TestCase):
    def test_direct_module_lookup_requires_one_match(self):
        question = "Explain the RAG pipeline implemented in this project."
        paths = ["src/rag.py", "app.py"]
        self.assertEqual(agent.first_read(question, paths), "src/rag.py")
        self.assertIsNone(agent.first_read(question, paths + ["other/rag.py"]))
        self.assertIsNone(agent.first_read("Explain recent changes to RAG", paths))
        self.assertIsNone(agent.first_read("How is JWT validated?", paths))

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
    def test_repeat_finishes_with_existing_evidence(self, get_llm):
        llm = get_llm.return_value
        model = llm.bind_tools.return_value
        model.invoke.side_effect = [
            request("search_codebase", {"query": "RAG pipeline"}),
            request("search_codebase", {"query": " rag  Pipeline "}, "2"),
        ]
        llm.invoke.return_value = AIMessage(content="See src/app.py.")
        graph = agent.build_agent(self.tools, self.repo)
        messages = graph.invoke(
            {
                "messages": [
                    ("user", "Explain the RAG pipeline implemented in this project.")
                ]
            },
            config={"recursion_limit": 8},
        )["messages"]
        self.index.similarity_search.assert_called_once_with("RAG pipeline", k=4)
        self.assertEqual(llm.invoke.call_args.args[0][1:], messages[:-1])
        self.assertIn("print(42)", messages[-2].content)
        self.assertEqual(messages[-1].text, "See src/app.py.")

    @patch("agent.get_llm")
    def test_distinct_searches_stay_within_graph_limit(self, get_llm):
        llm = get_llm.return_value
        model = llm.bind_tools.return_value
        model.invoke.side_effect = [
            request("search_codebase", {"query": str(i)}, str(i)) for i in range(4)
        ]
        llm.invoke.return_value = AIMessage(content="Done.")
        graph = agent.build_agent(self.tools, self.repo)
        messages = graph.invoke(
            {"messages": [("user", "loop")]}, config={"recursion_limit": 8}
        )["messages"]
        self.assertEqual(self.index.similarity_search.call_count, 3)
        self.assertEqual(model.invoke.call_count, 3)
        self.assertEqual(messages[-1].text, "Done.")

    @patch("tools.fetch_recent_commits", return_value=[])
    @patch("agent.get_llm")
    def test_parallel_calls_filtered_per_question(self, get_llm, fetch):
        llm = get_llm.return_value
        calls = [
            request("read_file", {"file_path": "src/app.py"}, "1"),
            request("get_recent_commits", {}, "2"),
            request("get_recent_commits", {}, "3"),
            request("search_codebase", {"query": "output"}, "4"),
            request("search_codebase", {"query": "extra"}, "5"),
        ]
        llm.bind_tools.return_value.invoke.return_value = AIMessage(
            content="", tool_calls=[m.tool_calls[0] for m in calls]
        )
        llm.invoke.return_value = AIMessage(content="Done.")
        graph = agent.build_agent(self.tools, self.repo)
        history = []
        for _ in range(2):
            history = graph.invoke(
                {"messages": [*history, ("user", "Read src/app.py and check changes")]},
                config={"recursion_limit": 8},
            )["messages"]
            self.assertEqual(
                [m.tool_call_id for m in history[-6:] if isinstance(m, ToolMessage)],
                ["explicit_read", "2", "4"],
            )
            self.assertEqual(history[-1].text, "Done.")
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(self.index.similarity_search.call_count, 2)
