import argparse

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError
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


def split_documents(documents: list[Document]) -> list[Document]:
    """Split each file separately, keeping its source path on every chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks: list[Document]) -> FAISS:
    """Embed the chunks locally and index them in memory."""
    if not chunks:
        raise ValueError("No chunks to index.")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.from_documents(chunks, embeddings)


def search_codebase(vector_store: FAISS, question: str) -> list[Document]:
    """Retrieve up to four chunks relevant to the question."""
    return vector_store.similarity_search(question, k=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore a public GitHub repository.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--documents-only",
        action="store_true",
        help="Preview Phase 2 documents and stop before splitting and embedding.",
    )
    mode.add_argument(
        "--search-only",
        action="store_true",
        help="Show matching chunks (the default for Phase 3).",
    )
    args = parser.parse_args()

    url = input("Enter GitHub repository URL: ")
    try:
        repository = load_repository(url)
    except (ValueError, RequestException) as error:
        raise SystemExit(f"Could not load repository: {error}") from error

    documents = create_documents(repository)
    print(f"Documents created: {len(documents)}")

    if args.documents_only:
        preview_documents(documents)
        return

    if not documents:
        print("No supported files to index.")
        return

    chunks = split_documents(documents)
    if not chunks:
        print("No chunks to index.")
        return
    print(f"Chunks created: {len(chunks)}")
    print("Generating embeddings with Ollama...")
    vector_store = build_vector_store(chunks)
    print(f"Vectors stored: {vector_store.index.ntotal}")

    while True:
        question = input("\nSearch (or type quit): ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        results = search_codebase(vector_store, question)
        for number, chunk in enumerate(results, start=1):
            print(f"\n[{number}] {chunk.metadata['source']}")
            print(chunk.page_content[:500])


if __name__ == "__main__":
    try:
        main()
    except (ConnectionError, ResponseError) as error:
        raise SystemExit(
            f"Ollama error: {error}\nCheck that Ollama is running and "
            "use 'ollama list' to check for nomic-embed-text."
        ) from error
