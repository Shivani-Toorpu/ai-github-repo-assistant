import json

from langchain_community.vectorstores import FAISS
from langchain_core.tools import BaseTool, tool
from requests import RequestException

from github_loader import fetch_commit_details, fetch_recent_commits
from rag import format_context
from rag import search_codebase as retrieve_chunks


def create_tools(
    repository: dict, vector_store: FAISS, owner: str, repo: str
) -> list[BaseTool]:
    """Bind tools to one repository. The model supplies only search text or paths."""
    files = {file["path"]: file["content"] for file in repository["files"]}

    # Tool artifacts keep the real source IDs separate from model-generated text.
    @tool(response_format="content_and_artifact")
    def search_codebase(query: str) -> tuple[str, list[str]]:
        """Find relevant code snippets and paths for an implementation question."""
        results = retrieve_chunks(vector_store, query)
        paths = [doc.metadata["source"] for doc in results]
        return format_context(results) or "No relevant code found.", paths

    @tool(response_format="content_and_artifact")
    def read_file(file_path: str) -> tuple[str, list[str]]:
        """Inspect a loaded file by its exact repository-relative path."""
        if file_path not in files:
            return "File not found in the loaded repository.", []
        content = files[file_path]
        if len(content) > 8000:
            content = content[:8000] + "\n[File content truncated]"
        return f"File: {file_path}\n{content}", [file_path]

    @tool(response_format="content_and_artifact")
    def get_recent_commits() -> tuple[str, list[str]]:
        """Get the three latest commits and partial changes for the newest commit."""
        try:
            commits = fetch_recent_commits(owner, repo, repository.get("revision"))
        except RequestException:
            return "GitHub commit history unavailable. Do not retry.", []
        if not commits:
            return "No commits found.", []
        try:
            changes = fetch_commit_details(owner, repo, commits[0]["sha"])
        except RequestException as error:
            changes = "Changed files unavailable. Only summarize the commit message."
            if error.response is not None and error.response.status_code == 429:
                changes += " GitHub rate limit reached (HTTP 429)."
        sources = [commit["sha"] for commit in commits]
        if isinstance(changes, list):
            sources.extend(change["filename"] for change in changes)
        return json.dumps(
            {
                "recent_commits": commits,
                "latest_commit_changes": changes,
                "application_limits": "This assistant shows 500 characters per message, up to five files from "
                "the latest commit, 1000 characters per patch. Null means unavailable.",
            }
        ), sources

    return [search_codebase, read_file, get_recent_commits]
