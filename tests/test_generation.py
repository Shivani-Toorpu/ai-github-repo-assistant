import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

import github_loader
import rag


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.repo = {
            "metadata": {"name": "demo", "default_branch": "main"},
            "files": [{"path": "src/demo.py", "content": "print(42)"}],
        }

    def test_important_files_survive_loader_limit(self):
        paths = [f"src/{i}.py" for i in range(35)]
        paths += ["README.md", "frontend/package.json", "requirements.txt"]
        with patch("builtins.print"):
            files = github_loader.filter_files(
                [{"path": p, "type": "blob"} for p in paths]
            )
        self.assertEqual(len(files), github_loader.MAX_FILES)
        self.assertEqual({file["path"] for file in files[:3]}, set(paths[-3:]))

    def test_context_budget_and_priority(self):
        self.repo["files"] = [
            {"path": f"src/{i}/app.py", "content": "x" * 3000} for i in range(10)
        ]
        self.repo["files"].append({"path": "README.md", "content": "Introduction"})
        context = rag.build_repo_context(self.repo)
        self.assertIn("Introduction", context)
        self.assertIn("src/9/app.py", context)
        self.assertNotIn("x" * 2001, context)
        self.assertEqual(len(context), 12000)

    def test_no_recognized_files_uses_source_sample(self):
        self.assertIn("print(42)", rag.build_repo_context(self.repo))

    def test_save_protects_existing_files(self):
        with TemporaryDirectory() as folder, chdir(folder):
            Path("README.md").write_text("Original", encoding="utf-8")
            output = rag.save_readme("# Demo")
            with self.assertRaises(FileExistsError):
                rag.save_readme("Replacement")
            self.assertEqual(output.read_text(encoding="utf-8"), "# Demo")
            self.assertEqual(Path("README.md").read_text(encoding="utf-8"), "Original")

    def test_streamlit_launch_command_from_readme(self):
        self.repo["files"] = [
            {"path": "README.md", "content": "python -m streamlit run app.py"}
        ]
        self.assertIn("python -m streamlit run app.py", rag.setup_notes(self.repo))

    def test_modes_bypass_index_and_only_readme_saves(self):
        for mode in ["--overview", "--readme"]:
            with (
                self.subTest(mode=mode),
                patch("sys.argv", ["rag.py", mode]),
                patch("builtins.input", return_value="url"),
                patch("builtins.print") as output,
                patch("rag.load_repository", return_value=self.repo),
                patch(
                    "rag.get_llm", return_value=RunnableLambda(lambda prompt: "# Demo")
                ),
                patch("rag.build_vector_store") as index,
                patch("rag.save_readme") as save,
            ):
                rag.main()
                index.assert_not_called()
                expected = "# Demo\n\n" + rag.setup_notes(self.repo)
                output.assert_any_call(expected)
                if mode == "--readme":
                    save.assert_called_once_with(expected)
                else:
                    save.assert_not_called()

    def test_commands_come_from_readme(self):
        self.repo["files"].append({"path": "README.md", "content": "npm ci\nnpm start"})
        text = rag.finish_document(
            "# Demo\n```bash\n./run.sh\n```\nTry `git clone fake`", self.repo
        )
        self.assertNotIn("run.sh", text)
        self.assertNotIn("git clone", text)
        self.assertIn("npm ci", text)
        self.assertIn("npm start", text)

    def test_empty_repository_skips_generation(self):
        with (
            patch("sys.argv", ["rag.py", "--overview"]),
            patch("builtins.input", return_value="url"),
            patch("builtins.print"),
            patch("rag.load_repository", return_value={"files": []}),
            patch("rag.get_llm") as model,
        ):
            rag.main()
            model.assert_not_called()
