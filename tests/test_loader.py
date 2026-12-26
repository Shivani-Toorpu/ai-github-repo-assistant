import unittest
from unittest.mock import patch

from github_loader import (
    get_repo_metadata,
    get_repo_tree,
    is_valid_file,
    parse_github_url,
)


class LoaderTests(unittest.TestCase):
    def test_repository_urls(self):
        for suffix in ("", "/", ".git"):
            self.assertEqual(
                parse_github_url("https://github.com/demo/example" + suffix),
                ("demo", "example"),
            )
        for url in ("", "https://example.org/a/b", "https://github.com/a/b/tree/main"):
            with self.assertRaises(ValueError):
                parse_github_url(url)

    def test_filter_unsupported_files(self):
        for path in (
            "node_modules/a.js",
            ".ENV.md",
            ".env/app.py",
            "bundle.MIN.JS",
            "image.png",
        ):
            self.assertFalse(is_valid_file({"type": "blob", "path": path}))
        self.assertFalse(
            is_valid_file({"type": "blob", "path": "big.py", "size": 100001})
        )

    @patch("github_loader.github_get")
    def test_private_and_incomplete_repositories(self, get):
        get.return_value = {"private": True}
        with self.assertRaisesRegex(ValueError, "public"):
            get_repo_metadata("demo", "example")
        get.return_value = {"truncated": True}
        with self.assertRaisesRegex(ValueError, "too large"):
            get_repo_tree("demo", "example", "main")
