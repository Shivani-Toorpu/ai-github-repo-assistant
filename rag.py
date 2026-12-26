import argparse
import os
import re
import sys
from functools import lru_cache
from pathlib import Path, PurePosixPath

from groq import APIError
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError
from requests import RequestException

from github_loader import file_priority, load_repository
from prompts import NO_EVIDENCE, OVERVIEW_PROMPT, QA_PROMPT, README_PROMPT

MAX_CHARS_PER_FILE = 2000
MAX_CONTEXT_CHARS = 12000
HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class ConfigurationError(ValueError):
    """A missing or invalid provider setting."""


class EmbeddingError(RuntimeError):
    """A model could not be loaded or run."""


def embedding_provider() -> str:
    provider = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
    if provider not in {"ollama", "huggingface"}:
        raise ConfigurationError("Set EMBEDDING_PROVIDER to ollama or huggingface.")
    return provider


def validate_generation() -> None:
    if (
        embedding_provider() == "huggingface"
        and not os.getenv("GROQ_API_KEY", "").strip()
    ):
        raise ConfigurationError(
            "Generation is unavailable. Configure GROQ_API_KEY in the app secrets."
        )


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(HF_MODEL)


@lru_cache(maxsize=2)
def get_embeddings(provider: str) -> Embeddings:
    """Reuse model weights across reruns, keeping each FAISS index separate."""
    if provider == "ollama":
        return OllamaEmbeddings(model="nomic-embed-text")
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=HF_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
        )
    raise ConfigurationError("Unknown embedding provider.")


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
    if embedding_provider() == "huggingface":
        try:
            splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
                get_tokenizer(), chunk_size=220, chunk_overlap=30
            )
            return splitter.split_documents(documents)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise EmbeddingError("Could not prepare the MiniLM tokenizer.") from error
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks: list[Document]) -> FAISS:
    """Embed the chunks locally and index them in memory."""
    if not chunks:
        raise ValueError("No chunks to index.")

    provider = embedding_provider()
    if provider == "huggingface" and len(chunks) > 500:
        raise ConfigurationError(
            "This repository exceeds the CPU demo limit of 500 chunks. Try a smaller repository."
        )
    try:
        return FAISS.from_documents(chunks, get_embeddings(provider))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        if provider == "ollama":
            raise
        raise EmbeddingError(
            "Could not run MiniLM. Check the model download and available memory."
        ) from error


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


def get_llm() -> BaseChatModel:
    """Use the same provider for questions and documentation."""
    validate_generation()
    if os.getenv("GROQ_API_KEY", "").strip():
        print("Groq will receive the prompt and selected repository content.")
        return ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    print("Using local Ollama (llama3.2).")
    return ChatOllama(model="llama3.2", temperature=0)


def build_qa_chain() -> Runnable:
    return QA_PROMPT | get_llm() | StrOutputParser()


def build_repo_context(repository: dict) -> str:
    """Combine metadata, paths and bounded excerpts without building an index."""
    info = repository["metadata"]
    files = sorted(repository["files"], key=file_priority)
    sections = [
        f"Project name: {info['name']}",
        f"Description: {info.get('description') or 'Unknown'}",
        f"Primary language: {info.get('language') or 'Unknown'}",
        f"Default branch: {info['default_branch']}",
        "Available files:\n" + "\n".join(file["path"] for file in files),
    ]
    # Include a few source samples when there are no recognized entry points.
    selected = [file for file in files if file_priority(file) < 2]
    for file in selected or files[:3]:
        sections.append(f"File: {file['path']}\n{file['content'][:MAX_CHARS_PER_FILE]}")
    return "\n\n".join(sections)[:MAX_CONTEXT_CHARS]


def setup_notes(repository: dict) -> str:
    """Quote common install/run commands only when present in a source README."""
    notes = ["## Installation and usage"]
    for file in repository["files"]:
        if PurePosixPath(file["path"]).name.lower() not in {"readme", "readme.md"}:
            continue
        for line in file["content"].splitlines():
            command = line.strip().strip("`").removeprefix("$ ")
            if re.fullmatch(
                r"npm (install|ci|start|run [\w-]+)|"
                r"(python -m )?pip install -r requirements\.txt|"
                r"(python3?|node|(?:python -m )?streamlit run) [\w./-]+\.(py|js)",
                command,
            ):
                notes.append(f"- `{command}` (from `{file['path']}`)")
    if len(notes) == 1:
        notes.append(
            "No recognized setup or usage commands found in the available README files."
        )
    return "\n".join(notes)


def finish_document(text: str, repository: dict) -> str:
    """Keep command examples separate from model-generated prose."""
    lines = []
    in_block = False
    for line in text.splitlines():
        if line.strip().startswith(("```", "~~~")):
            in_block = not in_block
        elif not in_block and not re.search(
            r"git clone|\./[\w-]+\.sh|\b(npm|pip|python3?|node|cd) [\w./-]+\b", line
        ):
            lines.append(line)
    return "\n".join(lines).strip() + "\n\n" + setup_notes(repository)


def generate_overview(repository: dict) -> str:
    chain = OVERVIEW_PROMPT | get_llm() | StrOutputParser()
    return finish_document(
        chain.invoke({"context": build_repo_context(repository)}), repository
    )


def generate_readme(repository: dict) -> str:
    chain = README_PROMPT | get_llm() | StrOutputParser()
    return finish_document(
        chain.invoke({"context": build_repo_context(repository)}), repository
    )


def save_readme(content: str) -> Path:
    """Save documentation without replacing an existing file."""
    path = Path("generated_README.md")
    with path.open("x", encoding="utf-8") as output:
        output.write(content)
    return path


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
    mode.add_argument("--overview", action="store_true", help="Explain the project.")
    mode.add_argument(
        "--readme", action="store_true", help="Generate a Markdown README."
    )
    args = parser.parse_args()

    url = input("Enter GitHub repository URL: ")
    try:
        repository = load_repository(url)
    except (ValueError, RequestException) as error:
        raise SystemExit(f"Could not load repository: {error}") from error

    if args.overview or args.readme:
        if not repository["files"]:
            print("No supported files available.")
            return
        try:
            if args.overview:
                print(generate_overview(repository))
            else:
                readme = generate_readme(repository)
                print(readme)
                print(f"README saved to {save_readme(readme)}")
        except FileExistsError:
            raise SystemExit(
                "generated_README.md already exists. No file was overwritten."
            ) from None
        except APIError as error:
            raise SystemExit(f"Groq request failed: {type(error).__name__}") from error
        except OSError as error:
            raise SystemExit(f"Documentation generation failed: {error}") from error
        return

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
    print(f"Generating embeddings with {embedding_provider()}...")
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
    # Windows output pipes may not support every character in Markdown.
    sys.stdout.reconfigure(errors="replace")
    try:
        main()
    except (ConfigurationError, EmbeddingError) as error:
        raise SystemExit(str(error)) from error
    except (ConnectionError, ResponseError) as error:
        raise SystemExit(
            f"Ollama error: {error}\nCheck that Ollama is running and "
            "use 'ollama list' to check for nomic-embed-text. "
            "Only local answer generation also requires llama3.2."
        ) from error
