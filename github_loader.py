import os
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.github.com"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

HEADERS = {
    "Accept": "application/vnd.github+json"
}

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

    if not owner or not repo:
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

    return {
        "name": data["name"],
        "description": data["description"],
        "language": data["language"],
        "default_branch": data["default_branch"],
        "stars": data["stargazers_count"],
    }


if __name__ == "__main__":
    url = input("Enter GitHub repository URL: ")

    owner, repo = parse_github_url(url)

    metadata = get_repo_metadata(owner, repo)

    for key, value in metadata.items():
        print(f"{key}: {value}")