"""Run with python -m streamlit run app.py."""

import os

import streamlit as st
from groq import APIError
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from ollama import ResponseError
from requests import RequestException

from agent import build_agent
from github_loader import MAX_FILES, load_repository, parse_github_url
from rag import (
    build_vector_store,
    create_documents,
    generate_overview,
    generate_readme,
    split_documents,
)
from tools import create_tools

state = st.session_state
MODEL_ERRORS = (APIError, ConnectionError, ResponseError, GraphRecursionError)


def reset_repository() -> None:
    state.update(
        repository=None,
        repo_url="",
        vector_store=None,
        agent=None,
        chunk_count=0,
        messages=[],
        overview=None,
        readme=None,
        url_input="",
    )


def clear_chat() -> None:
    state.messages = []


def model_error(error: Exception) -> None:
    if isinstance(error, GraphRecursionError):
        st.error("The agent reached its step limit. Try a more specific question.")
    elif isinstance(error, APIError):
        st.error("Groq request failed. Check your connection, API key and quota.")
    else:
        st.error("Check that Ollama is running and the required models are installed.")


def analyze_repository(url: str) -> None:
    """Only replace the active session after the entire new index is ready."""
    owner, repo = parse_github_url(url)
    with st.status("Analyzing repository…") as status:
        st.write("Fetching public files from GitHub…")
        repository = load_repository(url)
        st.write("Splitting files into searchable chunks…")
        chunks = split_documents(create_documents(repository))
        if not chunks:
            raise ValueError("No supported source files found.")
        st.write("Generating local embeddings…")
        index = build_vector_store(chunks)
        st.write("Preparing the repository agent…")
        agent = build_agent(create_tools(repository, index, owner, repo), repository)
        state.update(
            repository=repository,
            repo_url=f"https://github.com/{owner}/{repo}",
            vector_store=index,
            agent=agent,
            chunk_count=len(chunks),
            messages=[],
            overview=None,
            readme=None,
        )
        status.update(label="Repository ready", state="complete", expanded=False)


def display_repository_info() -> None:
    info = state.repository["metadata"]
    files = state.repository["files"]
    st.divider()
    st.caption("ACTIVE REPOSITORY")
    st.subheader(state.repo_url.removeprefix("https://github.com/"))
    if info.get("description"):
        st.text(info["description"])
    st.caption(
        f"{info.get('language') or 'Unknown'} · {info['default_branch']} · {info['stars']} stars"
    )
    left, right = st.columns(2)
    left.metric("Files", len(files))
    right.metric("Chunks", state.chunk_count)
    with st.expander("Indexed files"):
        st.code("\n".join(file["path"] for file in files), language=None)
    st.button("Clear chat", on_click=clear_chat, width="stretch")
    st.button("Reset repository", on_click=reset_repository, width="stretch")


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Repository")
        with st.form("load"):
            url = st.text_input(
                "Public GitHub URL",
                key="url_input",
                placeholder="https://github.com/owner/repo",
            )
            submit = st.form_submit_button(
                "Analyze repository", type="primary", width="stretch"
            )
        st.caption(
            f"Up to {MAX_FILES} eligible files · Local embeddings with nomic-embed-text"
        )
        if os.getenv("GROQ_API_KEY", "").strip():
            st.info(
                "Groq receives your questions, recent chat history and selected repository content."
            )
        else:
            st.caption("Local generation · Ollama / llama3.2")
        if submit:
            try:
                analyze_repository(url.strip())
            except RequestException as error:
                code = (
                    error.response.status_code if error.response is not None else None
                )
                if code in (403, 429):
                    st.error(
                        "GitHub denied access or reached a rate limit. Check your token or try later."
                    )
                else:
                    st.error(
                        "Could not load this public repository. Check the URL and connection."
                    )
            except MODEL_ERRORS as error:
                model_error(error)
            except ValueError as error:
                st.error(str(error))
        if state.repository is not None:
            display_repository_info()


def get_chat_history() -> list:
    """Send at most five completed exchanges, excluding past tool payloads."""
    history = []
    for message in state.messages[-10:]:
        cls = HumanMessage if message["role"] == "user" else AIMessage
        history.append(cls(content=message["content"]))
    return history


def ask_agent(question: str) -> tuple[str, list[str]]:
    messages = [*get_chat_history(), HumanMessage(content=question)]
    result = state.agent.invoke({"messages": messages}, config={"recursion_limit": 8})
    new_messages = result["messages"][len(messages) :]
    tools = [
        call["name"]
        for message in new_messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    return new_messages[-1].text, tools


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("tools"):
            st.caption("Tools requested · " + ", ".join(message["tools"]))


def render_chat() -> None:
    st.caption(
        "Check generated explanations against the source. Only selected files are indexed."
    )
    conversation = st.container()
    question = st.chat_input("Ask about the codebase…")
    with conversation:
        render_conversation(question)


def render_conversation(question: str | None) -> None:
    """Render the current turn above the input, including on submission."""
    if not state.messages and not question:
        st.caption(
            "Try “Where does the application start?” or “What changed in the latest commit?”"
        )
    for message in state.messages:
        render_message(message)
    if not question or not question.strip():
        return
    user = {"role": "user", "content": question.strip()}
    render_message(user)
    try:
        with st.spinner("Exploring the repository…"):
            answer, tools = ask_agent(user["content"])
    except MODEL_ERRORS as error:
        model_error(error)
        return
    assistant = {"role": "assistant", "content": answer, "tools": tools}
    state.messages.extend([user, assistant])
    render_message(assistant)


def render_document(key: str, label: str, generate) -> None:
    """Generate on demand and retain the previous result across reruns."""
    if st.button(f"Generate {label}", type="primary"):
        try:
            with st.spinner(f"Generating {label}…"):
                state[key] = generate(state.repository)
        except MODEL_ERRORS as error:
            model_error(error)
    content = state[key]
    if not content:
        return
    if key == "overview":
        st.markdown(content)
        return
    st.download_button(
        "Download README.md",
        data=content,
        file_name="README.md",
        mime="text/markdown",
        on_click="ignore",
    )
    preview, raw = st.tabs(["Preview", "Raw Markdown"])
    preview.markdown(content)
    raw.code(content, language="markdown")


def render_welcome() -> None:
    st.subheader("Start with a public repository")
    st.write("Paste its GitHub URL in the sidebar and select **Analyze repository**.")
    features = [
        ("Chat", "Find implementations, inspect files and explore recent commits."),
        (
            "Overview",
            "Understand the project structure, dependencies and entry points.",
        ),
        ("README", "Preview Markdown documentation and download a copy."),
    ]
    for column, (title, description) in zip(st.columns(3), features):
        with column.container(border=True):
            st.subheader(title)
            st.write(description)


def main() -> None:
    st.set_page_config(
        page_title="GitHub Repository Assistant",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if "repository" not in state:
        reset_repository()
    render_sidebar()
    st.title("GitHub Repository Assistant")
    if state.repository is None:
        render_welcome()
        return
    st.caption(f"Active · {state.repo_url} · Chat history lasts for this session.")
    chat, overview, readme = st.tabs(["Chat", "Overview", "README"])
    with chat:
        render_chat()
    with overview:
        render_document("overview", "overview", generate_overview)
    with readme:
        render_document("readme", "README", generate_readme)


if __name__ == "__main__":
    main()
