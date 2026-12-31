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
    get_llm = Mock(return_value=llm)
    monkeypatch.setattr(agent, "get_llm", get_llm)
    llm.bind_tools.return_value.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_codebase", "args": {"query": code}, "id": "lookup"}
            ],
        ),
        AIMessage(content="It prints 42.\n\nSources: main.py"),
    ]
    graph = agent.build_agent(create_tools(repo, index, "demo", "project"), repo)
    get_llm.assert_called_once_with()
    messages = graph.invoke({"messages": [("user", "What does the program print?")]})[
        "messages"
    ]
    evidence = messages[-2]
    assert isinstance(evidence, ToolMessage)
    assert evidence.tool_call_id == "lookup"
    assert evidence.text.startswith("[1] main.py\nprint(42)")
    assert llm.bind_tools.return_value.invoke.call_args.args[0][-1] == evidence
    assert messages[-1].text == "It prints 42.\n\nSources: main.py"
    assert not messages[-1].tool_calls
    unsupported = AIMessage(content="It prints 42.\n\nSources: invented.py")
    filtered = agent.checked_answer(unsupported, messages).text
    assert "It prints 42." in filtered and "invented.py" not in filtered
    assert "could not be verified" in filtered
    for text in (
        "It prints 42.\n\n**Sources:**\n- [1] `main.py`\n- invented.py",
        "It prints 42.\n\nSources: [main.py](main.py)",
        "It prints 42. Sources: [1]",
    ):
        assert (
            agent.checked_answer(AIMessage(content=text), messages).text
            == messages[-1].text
        )
    inline = AIMessage(content="See `main.py`.\n\nSources: [1]")
    assert agent.checked_answer(inline, messages).text.endswith("Sources: main.py")
    assert not agent.mentioned_sources("domain.py src/main.py main.py.bak", {"main.py"})
