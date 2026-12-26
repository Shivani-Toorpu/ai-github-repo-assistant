# AI GitHub Repository Assistant

The goal is to answer questions about a GitHub repository using its source code.
Phase 1 provides a command-line loader for small public repositories.

## Run the loader in PowerShell

From the project directory, create the environment once and install dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python github_loader.py
```

Enter `https://github.com/octocat/Hello-World` to try it. The loader prints
repository metadata, selected paths and a preview of the first file.
No token is required. For repeated runs, you can set an optional
`GITHUB_TOKEN` in a local, ignored `.env` file.

## What gets loaded

`load_repository(url)` reads the default branch and returns a dictionary with
`metadata` and `files`. Each file contains its repository-relative `path` and
decoded `content`. The files stay in memory.

The loader selects the first 30 eligible files in GitHub's tree order, up to
100,000 bytes each. It skips empty and non-UTF-8 files. Each run uses two
GitHub API requests plus one per selected file. The selection may cover only
part of a repository.
