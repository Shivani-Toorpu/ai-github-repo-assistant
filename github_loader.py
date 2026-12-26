import base64
import os
import re
from pathlib import PurePosixPath
from urllib.parse import quote, urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.github.com"
MAX_FILE_SIZE = 100_000
MAX_FILES = 30
ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".html",
    ".css",
    ".md",
    ".sql",
    ".go",
    ".cpp",
    ".c",
}
IMPORTANT_FILES = {
    "readme",
    "readme.md",
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "dockerfile",
    "pom.xml",
    "main.py",
    "app.py",
    "server.js",
    "index.js",
    "app.js",
    "app.jsx",
    "main.jsx",
    "index.ts",
    "main.ts",
    "app.tsx",
}
EXCLUDED_DIRECTORIES = {
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".git",
    ".next",
    "vendor",
}

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

HEADERS = {"Accept": "application/vnd.github+json"}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"


def parse_github_url(url: str) -> tuple[str, str]:
    """Extract the owner and repository name from a GitHub URL."""

    parsed_url = urlparse(url.strip())

    if parsed_url.scheme != "https" or parsed_url.netloc != "github.com":
        raise ValueError("Invalid GitHub URL")

    parts = parsed_url.path.strip("/").split("/")

    if len(parts) != 2:
        raise ValueError("Enter a repository URL")

    owner, repo = parts
    repo = repo.removesuffix(".git")

    if (
        not re.fullmatch(r"[A-Za-z0-9-]+", owner)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo)
        or repo in {".", ".."}
    ):
        raise ValueError("Invalid repository name or owner")

    return owner, repo


# Understand urlparse()
# parsed_url = urlparse("https://github.com/facebook/react")
# Attribute         | Value
# ------------------------------------
# parsed_url.scheme | https
# parsed_url.netloc | github.com
# parsed_url.path   | /facebook/react


def github_get(endpoint: str) -> dict | list[dict]:
    """Send a GET request to the GitHub API."""

    response = requests.get(
        f"{BASE_URL}{endpoint}",
        headers=HEADERS,
        timeout=20,
    )

    response.raise_for_status()

    return response.json()


def fetch_recent_commits(owner: str, repo: str) -> list[dict]:
    """List the latest three commits on the default branch."""
    data = github_get(f"/repos/{owner}/{repo}/commits?per_page=3")
    commits = []
    for item in data:
        commit = item["commit"]
        author = commit.get("author") or {}
        commits.append(
            {
                "sha": item["sha"],
                "message": commit["message"][:500],
                "author": author.get("name"),
                "date": author.get("date"),
            }
        )
    return commits


def fetch_commit_details(owner: str, repo: str, sha: str) -> list[dict]:
    """Return bounded patch excerpts from up to five changed files."""
    data = github_get(f"/repos/{owner}/{repo}/commits/{sha}")
    changes = []
    for file in data.get("files", [])[:5]:
        patch = file.get("patch") or ""
        changes.append(
            {
                "filename": file["filename"],
                "status": file["status"],
                "additions": file["additions"],
                "deletions": file["deletions"],
                "patch": patch[:1000] or None,
                "truncated": len(patch) > 1000,
            }
        )
    return changes


def get_repo_metadata(owner: str, repo: str) -> dict:
    """Fetch basic repository information."""

    endpoint = f"/repos/{owner}/{repo}"

    data = github_get(endpoint)

    if data.get("private"):
        raise ValueError("Only public repositories are supported")

    return {
        "name": data["name"],
        "description": data["description"],
        "language": data["language"],
        "default_branch": data["default_branch"],
        "stars": data["stargazers_count"],
    }


def get_repo_tree(
    owner: str,
    repo: str,
    branch: str,
) -> list[dict]:
    """Fetch the repository directory structure."""

    branch = quote(branch, safe="")
    endpoint = f"/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"

    data = github_get(endpoint)

    if data.get("truncated"):
        raise ValueError("Repository tree is too large to process")

    return data["tree"]


def is_valid_file(item: dict) -> bool:
    """Keep small source and documentation files, skipping symbolic links."""
    if item["type"] != "blob" or item.get("mode") == "120000":
        return False

    path = PurePosixPath(item["path"])
    if any(part in EXCLUDED_DIRECTORIES for part in path.parts):
        return False
    if path.name.startswith(".env") or path.name.endswith((".min.js", ".min.css")):
        return False
    if item.get("size", 0) > MAX_FILE_SIZE:
        return False

    return (
        path.suffix.lower() in ALLOWED_EXTENSIONS
        or path.name.lower() in IMPORTANT_FILES
    )


def file_priority(item: dict) -> int:
    """Prefer root documentation, manifests and entry points over nested copies."""
    path = PurePosixPath(item["path"])
    if path.name.lower() in IMPORTANT_FILES:
        return 0 if len(path.parts) == 1 else 1
    return 2


def filter_files(tree: list[dict]) -> list[dict]:
    """Limit the number of individual GitHub blob requests."""
    files = [item for item in tree if is_valid_file(item)]
    if len(files) > MAX_FILES:
        files.sort(key=file_priority)
        print(
            f"Selecting {MAX_FILES} of {len(files)} eligible files, prioritizing key files."
        )
    return files[:MAX_FILES]


def get_file_content(owner: str, repo: str, sha: str) -> str:
    """Decode a GitHub blob into UTF-8 text."""
    data = github_get(f"/repos/{owner}/{repo}/git/blobs/{sha}")
    if data.get("encoding") != "base64":
        raise ValueError("Unexpected GitHub file encoding")
    return base64.b64decode(data["content"]).decode("utf-8")


def load_repository(url: str) -> dict:
    """Return repository metadata and file contents for the RAG pipeline."""
    owner, repo = parse_github_url(url)
    metadata = get_repo_metadata(owner, repo)
    tree = get_repo_tree(owner, repo, metadata["default_branch"])
    files = []

    for item in filter_files(tree):
        try:
            content = get_file_content(owner, repo, item["sha"])
        except UnicodeDecodeError:
            print(f"Skipping non-UTF-8 file: {item['path']}")
            continue

        if content.strip():
            files.append({"path": item["path"], "content": content})

    return {"metadata": metadata, "files": files}


def main() -> None:
    url = input("Enter GitHub repository URL: ")
    try:
        repository = load_repository(url)
    except (ValueError, requests.RequestException) as error:
        raise SystemExit(f"Could not load repository: {error}") from error

    for key, value in repository["metadata"].items():
        print(f"{key}: {value}")

    files = repository["files"]
    print(f"\nFiles loaded: {len(files)}")
    for file in files:
        print(file["path"])

    if files:
        print(f"\nPreview of {files[0]['path']} (first 500 characters)")
        print(files[0]["content"][:500])
    else:
        print("No supported non-empty UTF-8 files found.")


if __name__ == "__main__":
    main()
