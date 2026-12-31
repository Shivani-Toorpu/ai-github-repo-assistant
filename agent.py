import re
import sys
from pathlib import PurePosixPath
from typing import Annotated, TypedDict

from groq import APIError, BadRequestError
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from requests import RequestException

from github_loader import load_repository, parse_github_url
from prompts import AGENT_SYSTEM_PROMPT, ANSWER_RULES, NO_EVIDENCE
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


def first_read(question: str, paths: list[str]) -> str | None:
    """Skip model routing for explicit reads or one unambiguous module name."""
    for path in paths:
        pattern = r"(?i:^(?:please )?read (?:the file )?)`?" + re.escape(path)
        if re.match(pattern + r"`?(?:\s|[,.?!:]?$)", question):
            return path

    if not re.match(r"(?i)^(?:please )?(?:explain|how|describe)\b", question):
        return None
    if re.search(r"(?i)\b(?:commit[s]?|changes|latest|recent)\b", question):
        return None
    # An acronym like JWT can identify jwt.py without a vector search.
    acronyms = {word.lower() for word in re.findall(r"\b[A-Z]{3,}\b", question)}
    matches = [path for path in paths if PurePosixPath(path).stem.lower() in acronyms]
    return matches[0] if len(matches) == 1 else None


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def generation_failed(error: BadRequestError) -> bool:
    """Recover from rejected model output, never unrelated HTTP 400 errors."""
    body = error.body or {}
    if not isinstance(body, dict):
        return False
    detail = body.get("error", body)
    return isinstance(detail, dict) and (
        detail.get("code") == "tool_use_failed"
        or str(detail.get("message", "")).startswith(
            "Parsing failed. The model generated output"
        )
    )


def mentioned_sources(text: str, sources: set[str]) -> list[str]:
    """Match full paths or commit IDs, including Markdown and sentence punctuation."""
    return sorted(
        path
        for path in sources
        if re.search(r"(?<![\w/.-])" + re.escape(path) + r"(?![\w/-]|\.\w)", text)
    )


def checked_answer(answer: AIMessage, messages: list[BaseMessage]) -> AIMessage:
    """Keep the answer and filter its source footer against this turn's evidence."""
    sources = set()
    searches = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.status != "error":
            sources.update(message.artifact or [])
            if message.name == "search_codebase":
                searches.append(message.artifact or [])
    text = answer.text.strip()
    if not text or text == NO_EVIDENCE or not sources:
        return AIMessage(content=NO_EVIDENCE)
    footer = re.search(
        r"(?im)(?:^[ \t#*]*sources?\**[ \t]*(?::|$)|\s+\**sources?\**:)", text
    )
    body = text[: footer.start()].rstrip() if footer else text
    if not body or body == NO_EVIDENCE:
        return AIMessage(content=NO_EVIDENCE)
    verified = set(mentioned_sources(text, sources))
    # Each search restarts numbering at 1. Never guess between searches.
    if footer and len(searches) == 1:
        for number in re.findall(r"\[([1-9]\d?)\](?!\()", text[footer.end() :]):
            if int(number) <= len(searches[0]):
                verified.add(searches[0][int(number) - 1])
    if verified:
        return AIMessage(content=body + "\n\nSources: " + ", ".join(sorted(verified)))
    return AIMessage(content=body + "\n\n_Source references could not be verified._")


def build_agent(tools: list[BaseTool], repository: dict):
    """Route requests between the chat model and repository tools."""
    llm = get_llm()
    model = llm.bind_tools(tools)
    file_paths = [file["path"] for file in repository["files"]]
    paths = "\n".join(file_paths)
    system = SystemMessage(content=f"{AGENT_SYSTEM_PROMPT}\nAvailable files:\n{paths}")

    def finish(messages: list[BaseMessage]) -> AIMessage:
        # Start a plain Q&A request. Replaying tool calls can prompt another
        # tool request even when the final model has no tools bound.
        turn = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        evidence = "\n\n".join(
            m.text
            for m in messages[turn:]
            if isinstance(m, ToolMessage) and m.status != "error"
        )
        if not evidence.strip():
            return AIMessage(content=NO_EVIDENCE)
        history = [
            m
            for m in messages[:turn]
            if isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and not m.tool_calls)
        ]
        question = HumanMessage(
            content=f"Repository evidence:\n{evidence}\n\nQuestion: {messages[turn].text}"
        )
        try:
            answer = llm.invoke(
                [SystemMessage(content=ANSWER_RULES), *history, question]
            )
        except BadRequestError as error:
            if not generation_failed(error):
                raise
            return AIMessage(
                content="I couldn't verify an answer from the available evidence."
            )
        return checked_answer(answer, messages)

    def chatbot(state: AgentState) -> dict:
        # After ToolNode runs, the last message is a tool result, so this runs once.
        latest = state["messages"][-1]
        if isinstance(latest, HumanMessage):
            path = first_read(latest.text, file_paths)
            if path:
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
            try:
                response = model.invoke([system, *messages])
            except BadRequestError as error:
                if not generation_failed(error):
                    raise
                if seen:
                    return {"messages": [finish(messages)]}
                # A rejected initial request has no evidence yet. Search once.
                response = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_codebase",
                            "args": {"query": latest.text},
                            "id": "fallback_search",
                        }
                    ],
                )
            if not response.tool_calls:
                if not response.text.strip() or response.invalid_tool_calls:
                    return {"messages": [finish(messages)]}
                return {"messages": [checked_answer(response, messages)]}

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
    print("Groq receives your questions and selected repository content.")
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
