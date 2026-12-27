from unittest.mock import Mock

import pytest
from transformers import PreTrainedTokenizerBase

import rag
from github_loader import filter_files, parse_github_url


def test_valid_github_url():
    assert parse_github_url("https://github.com/demo/project.git") == (
        "demo",
        "project",
    )


def test_invalid_github_url():
    for url in ("", "https://example.org/a/b", "https://github.com/a/b/tree/main"):
        with pytest.raises(ValueError):
            parse_github_url(url)


def test_file_filtering():
    paths = ["src/app.py", "node_modules/lib.js", ".git/hook.py", "logo.png", ".env.md"]
    tree = [{"type": "blob", "path": name} for name in paths]
    tree.append({"type": "blob", "path": "large.py", "size": 100_001})
    assert filter_files(tree) == [tree[0]]


def test_file_priority():
    paths = [f"lib/{n}.py" for n in range(31)] + ["src/main.py", "README.md"]
    selected = filter_files([{"type": "blob", "path": p} for p in paths])
    assert len(selected) == 30
    assert [f["path"] for f in selected[:2]] == ["README.md", "src/main.py"]


def test_document_chunking(monkeypatch):
    # Count characters as tokens to exercise the real splitter without downloading a model.
    tokenizer = Mock(spec=PreTrainedTokenizerBase)
    tokenizer.tokenize.side_effect = list
    monkeypatch.setattr(rag, "get_tokenizer", lambda: tokenizer)
    code = "".join(f"line_{n}\n" for n in range(100))
    docs = rag.create_documents([{"path": "src/main.py", "content": code}])
    chunks = rag.split_documents(docs)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "src/main.py" for c in chunks)
    assert all(0 < len(c.page_content) <= 220 for c in chunks)
    assert (
        chunks[0].page_content.splitlines()[-1] in chunks[1].page_content.splitlines()
    )
