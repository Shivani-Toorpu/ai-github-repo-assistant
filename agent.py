import re
import sys
from typing import Annotated, TypedDict

from groq import APIError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from ollama import ResponseError
from requests import RequestException

from github_loader import load_repository, parse_github_url
from prompts import AGENT_SYSTEM_PROMPT
from rag import (
    EmbeddingError,
    build_vector_store,
    create_documents,
    get_llm,
    split_documents,
    validate_generation,
)
from tools import create_tools


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_agent(tools: list[BaseTool], repository: dict):
    """Route requests between the chat model and repository tools."""
    model = get_llm().bind_tools(tools)
    paths = "\n".join(file["path"] for file in repository["files"])
    system = SystemMessage(content=f"{AGENT_SYSTEM_PROMPT}\nAvailable files:\n{paths}")

    def chatbot(state: AgentState) -> dict:
        # Honor explicit "read <path>" requests before any semantic search.
        # After ToolNode runs, the last message is a tool result, so this runs once.
        latest = state["messages"][-1]
        if isinstance(latest, HumanMessage):
            for file in repository["files"]:
                path = file["path"]
                pattern = r"(?i:^(?:please )?read (?:the file )?)`?" + re.escape(path)
                if re.match(pattern + r"`?(?:\s|[,.?!:]?$)", latest.text):
                    request = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "read_file",
                                "args": {"file_path": path},
                                "id": "explicit_read",
                            }
                        ],
                    )
                    return {"messages": [request]}
        response = model.invoke([system, *state["messages"]])
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("chatbot", chatbot)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chatbot")
    graph.add_conditional_edges("chatbot", tools_condition)
    graph.add_edge("tools", "chatbot")
    return graph.compile()


def display_tool_calls(messages: list[BaseMessage]) -> None:
    """Show the names of requested tools without printing repository contents."""
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"Tool requested: {call['name']}")


def main() -> None:
    validate_generation()
    url = input("Enter GitHub repository URL: ")
    owner, repo = parse_github_url(url)
    repository = load_repository(url)
    chunks = split_documents(create_documents(repository))
    if not chunks:
        print("No supported files available.")
        return

    print("Creating vector store...")
    index = build_vector_store(chunks)
    agent = build_agent(create_tools(repository, index, owner, repo), repository)
    print("Agent ready. Type quit to exit.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        try:
            response = agent.invoke(
                {"messages": [("user", question)]},
                config={"recursion_limit": 8},
            )
            messages = response["messages"]
            display_tool_calls(messages)
            print("Assistant:", messages[-1].content)
        except GraphRecursionError:
            print("Agent execution limit reached. Please rephrase your question.")
        except APIError as error:
            print(
                f"Groq request failed ({type(error).__name__}). Check your key and quota."
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    try:
        main()
    except EmbeddingError as error:
        raise SystemExit(str(error)) from error
    except (ValueError, RequestException) as error:
        raise SystemExit(f"Could not process repository: {error}") from error
    except (ConnectionError, ResponseError) as error:
        raise SystemExit(f"Check Ollama and the installed models: {error}") from error
