import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from rag import create_documents, main, preview_documents


class DocumentTests(unittest.TestCase):
    def test_repository_metadata_applies_to_every_file(self):
        files = [
            {"path": "src/main.py", "content": "print('Hello')\n"},
            {"path": "docs/main.py", "content": "# Example\n"},
        ]
        documents = create_documents(
            {"files": files, "metadata": {"name": "demo", "default_branch": "dev"}}
        )
        for file, document in zip(files, documents, strict=True):
            self.assertEqual(
                document.metadata,
                {"source": file["path"], "repository": "demo", "branch": "dev"},
            )

    def test_empty_file_list_in_repository(self):
        self.assertEqual(create_documents({"files": []}), [])

    def test_preserves_code_and_full_paths(self):
        files = [
            {"path": "backend/app.py", "content": "def hello():\n    return 'Hi'\n"},
            {"path": "frontend/app.py", "content": "print('Welcome')\n"},
        ]

        documents = create_documents(files)

        self.assertEqual(len(documents), len(files))
        for file, document in zip(files, documents):
            self.assertIsInstance(document, Document)
            self.assertEqual(document.page_content, file["content"])
            self.assertEqual(document.metadata["source"], file["path"])

    def test_empty_repository(self):
        self.assertEqual(create_documents([]), [])
        with patch("builtins.print") as output:
            preview_documents([])
        output.assert_called_once_with("No supported files to index.")

    def test_preview_keeps_complete_document(self):
        code = "x" * 501
        documents = create_documents([{"path": "main.py", "content": code}])
        with patch("builtins.print") as output:
            preview_documents(documents)
        output.assert_called_with(code[:500])
        self.assertEqual(documents[0].page_content, code)

    def test_preview_stops_before_chunking(self):
        files = [{"path": "src/app.py", "content": "print(42)"}]
        with (
            patch("sys.argv", ["rag.py", "--documents-only"]),
            patch("builtins.input", return_value="url"),
            patch("rag.load_repository", return_value={"files": files}),
            patch("rag.split_documents") as split,
            patch("builtins.print") as output,
        ):
            main()
        output.assert_any_call("src/app.py (9 characters)")
        output.assert_any_call("print(42)")
        split.assert_not_called()
