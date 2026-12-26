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
ALLOWED_FILENAMES = {
    "README",
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "Dockerfile",
    "pom.xml",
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


def github_get(endpoint: str) -> dict:
    """Send a GET request to the GitHub API."""

    response = requests.get(
        f"{BASE_URL}{endpoint}",
        headers=HEADERS,
        timeout=20,
    )

    response.raise_for_status()

    return response.json()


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

    return path.suffix.lower() in ALLOWED_EXTENSIONS or path.name in ALLOWED_FILENAMES


def filter_files(tree: list[dict]) -> list[dict]:
    """Limit the number of individual GitHub blob requests."""
    files = [item for item in tree if is_valid_file(item)]
    if len(files) > MAX_FILES:
        print(f"Selecting the first {MAX_FILES} of {len(files)} eligible files.")
    return files[:MAX_FILES]


if __name__ == "__main__":
    url = input("Enter GitHub repository URL: ")

    owner, repo = parse_github_url(url)

    metadata = get_repo_metadata(owner, repo)

    for key, value in metadata.items():
        print(f"{key}: {value}")

    tree = get_repo_tree(owner, repo, metadata["default_branch"])
    for file in filter_files(tree):
        print(file["path"])
