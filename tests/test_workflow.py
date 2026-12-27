from unittest.mock import Mock

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, ToolMessage

import agent
import rag
from tools import create_tools


def test_rag_agent_pipeline(monkeypatch):
    code = "print(42)"
    repo = {
        "files": [
            {"path": "main.py", "content": code},
            {"path": "lib.py", "content": "x = 1"},
        ]
    }
    monkeypatch.setattr(
        rag, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16)
    )
    # Each short file already fits in one chunk.
    index = rag.build_vector_store(rag.create_documents(repo))
    llm = Mock()
    monkeypatch.setattr(agent, "get_llm", lambda: llm)
    llm.bind_tools.return_value.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_codebase", "args": {"query": code}, "id": "lookup"}
            ],
        ),
        AIMessage(content="main.py prints 42."),
    ]
    graph = agent.build_agent(create_tools(repo, index, "demo", "project"), repo)
    messages = graph.invoke({"messages": [("user", "What does the program print?")]})[
        "messages"
    ]
    evidence = messages[-2]
    assert isinstance(evidence, ToolMessage)
    assert evidence.tool_call_id == "lookup"
    assert evidence.text.startswith("[1] main.py\nprint(42)")
    assert llm.bind_tools.return_value.invoke.call_args.args[0][-1] == evidence
    assert messages[-1].text == "main.py prints 42."
    assert not messages[-1].tool_calls
