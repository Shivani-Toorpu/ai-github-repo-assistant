import argparse
import os
import re

from groq import APIError
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError
from requests import RequestException

from github_loader import load_repository
from prompts import NO_EVIDENCE, QA_PROMPT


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


def format_context(results: list[Document]) -> str:
    """Give each retrieved chunk a number the model can cite."""
    snippets = []
    for number, document in enumerate(results, start=1):
        path = document.metadata["source"]
        snippets.append(f"[{number}] {path}\n{document.page_content}")
    return "\n\n".join(snippets)


def build_qa_chain() -> Runnable:
    """Use Groq if configured, otherwise generate answers locally."""
    if os.getenv("GROQ_API_KEY", "").strip():
        print("Groq will receive your questions and retrieved code snippets.")
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    else:
        print("Using local Ollama (llama3.2) for answers.")
        llm = ChatOllama(model="llama3.2", temperature=0)

    return QA_PROMPT | llm | StrOutputParser()


def format_answer(answer: str, results: list[Document]) -> str:
    """Resolve citation numbers against the actual retrieved file paths."""
    answer = answer.strip()
    if not answer or answer == NO_EVIDENCE:
        return NO_EVIDENCE

    # A citation stands alone. Array indexes like items[0] are source code.
    citations = set(re.findall(r"(?<!\w)\[(\d+)\]", answer))
    valid_numbers = {str(n) for n in range(1, len(results) + 1)}
    if not citations or not citations.issubset(valid_numbers):
        return "Missing or invalid citations. Please rephrase your question."

    sources = []
    for number in sorted(map(int, citations)):
        path = results[number - 1].metadata["source"]
        sources.append(f"[{number}] {path}")
    return answer + "\n\nSources\n" + "\n".join(sources)


def answer_question(vector_store: FAISS, chain: Runnable, question: str) -> str:
    """Retrieve evidence, generate an answer and attach file references."""
    results = search_codebase(vector_store, question)
    if not results:
        return NO_EVIDENCE

    context = format_context(results)
    answer = chain.invoke({"context": context, "question": question})
    return format_answer(answer, results)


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
        help="Show matching chunks without generating an answer.",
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
    chain = None if args.search_only else build_qa_chain()
    prompt = "Search" if args.search_only else "Ask about the codebase"

    while True:
        question = input(f"\n{prompt} (or type quit): ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        if args.search_only:
            results = search_codebase(vector_store, question)
            for number, chunk in enumerate(results, start=1):
                print(f"\n[{number}] {chunk.metadata['source']}")
                print(chunk.page_content[:500])
            continue

        try:
            answer = answer_question(vector_store, chain, question)
            print("\nAssistant:")
            print(answer)
        except APIError as error:
            print(
                f"Groq request failed ({type(error).__name__}). Check your key and quota."
            )


if __name__ == "__main__":
    try:
        main()
    except (ConnectionError, ResponseError) as error:
        raise SystemExit(
            f"Ollama error: {error}\nCheck that Ollama is running and "
            "use 'ollama list' to check for nomic-embed-text. "
            "Only local answer generation also requires llama3.2."
        ) from error
