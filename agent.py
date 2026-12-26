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
from prompts import AGENT_SYSTEM_PROMPT, NO_EVIDENCE
from rag import (
    EmbeddingError,
    build_vector_store,
    create_documents,
    get_llm,
    split_documents,
    validate_generation,
)
from tools import create_tools

# Three model/tool rounds plus a final answer fit within eight graph steps.
MAX_TOOL_CALLS = 3


def call_key(call: dict) -> tuple:
    """Compare effective arguments, ignoring provider IDs and extra fields."""
    name = call["name"]
    args = call["args"]
    if name == "search_codebase":
        return name, " ".join(str(args.get("query", "")).casefold().split())
    if name == "read_file":
        return name, str(args.get("file_path", ""))
    return (name,)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_agent(tools: list[BaseTool], repository: dict):
    """Route requests between the chat model and repository tools."""
    llm = get_llm()
    model = llm.bind_tools(tools)
    paths = "\n".join(file["path"] for file in repository["files"])
    system = SystemMessage(content=f"{AGENT_SYSTEM_PROMPT}\nAvailable files:\n{paths}")

    def finish(messages: list[BaseMessage]) -> AIMessage:
        # Use the model without tools so the next response ends the graph.
        instruction = SystemMessage(
            content=system.text + "\nTool use is complete. "
            "Answer now using the evidence already gathered for this question. "
            "Cite paths or commit SHAs and explain any gaps."
        )
        answer = llm.invoke([instruction, *messages])
        return AIMessage(content=answer.text.strip() or NO_EVIDENCE)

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
        messages = state["messages"]
        seen = set()
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, AIMessage):
                seen.update(call_key(call) for call in message.tool_calls)

        if len(seen) < MAX_TOOL_CALLS:
            response = model.invoke([system, *messages])
            if not response.tool_calls:
                return {"messages": [response]}

            fresh = []
            for call in response.tool_calls:
                key = call_key(call)
                if key not in seen:
                    fresh.append(call)
                    seen.add(key)
                if len(seen) == MAX_TOOL_CALLS:
                    break
            if fresh:
                # Keep only requests that will have matching tool results.
                return {
                    "messages": [AIMessage(content=response.content, tool_calls=fresh)]
                }

        return {"messages": [finish(messages)]}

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
