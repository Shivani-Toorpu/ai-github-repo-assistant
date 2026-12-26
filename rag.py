from langchain_core.documents import Document
from requests import RequestException

from github_loader import load_repository


def create_documents(repository: dict | list[dict[str, str]]) -> list[Document]:
    """Convert a loaded repository or a standalone file list into documents."""
    metadata = {}
    if isinstance(repository, list):
        files = repository
    else:
        files = repository["files"]
        if "metadata" in repository:
            info = repository["metadata"]
            metadata = {"repository": info["name"], "branch": info["default_branch"]}

    documents = []

    for file in files:
        document = Document(
            page_content=file["content"],
            metadata={"source": file["path"], **metadata},
        )
        documents.append(document)

    return documents


def preview_documents(documents: list[Document]) -> None:
    """List source paths and show a short preview of the first file."""
    if not documents:
        print("No supported files to index.")
        return

    for document in documents:
        source = document.metadata["source"]
        print(f"{source} ({len(document.page_content)} characters)")

    print("\nSample document metadata:", documents[0].metadata)
    print("\nFirst document preview (up to 500 characters)")
    print(documents[0].page_content[:500])


def main() -> None:
    url = input("Enter GitHub repository URL: ")
    try:
        repository = load_repository(url)
    except (ValueError, RequestException) as error:
        raise SystemExit(f"Could not load repository: {error}") from error

    documents = create_documents(repository)
    print(f"Documents created: {len(documents)}")

    preview_documents(documents)


if __name__ == "__main__":
    main()
