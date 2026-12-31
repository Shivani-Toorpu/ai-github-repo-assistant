# AI GitHub Repository Assistant

Explore a small public GitHub repository from a Streamlit chat. Ask where a feature lives, open a file by path, or inspect the latest commit. The same workspace generates a project overview and a downloadable README.

**[Open the live app](https://ai-app-repo-assistant.streamlit.app/)** · [Examples](#try-it) · [Architecture](#how-it-works) · [Evaluation results](#evaluation-results) · [Local setup](#run-locally) · [Cloud setup](#deploy-on-streamlit-community-cloud)

## Run locally

These PowerShell commands use Python 3.13 on Windows. Install [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/). Get a [Groq API key](https://console.groq.com/keys) for chat and documentation generation.

```powershell
git clone https://github.com/Shivani-Toorpu/ai-github-repo-assistant.git
cd ai-github-repo-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `GROQ_API_KEY` in `.env`, save the file and start the app.

```powershell
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Hugging Face MiniLM runs on your CPU and FAISS stores the index in memory. Groq's `openai/gpt-oss-120b` receives questions, recent chat history and selected repository content for generation.

Keep `.env` private. Optionally add `GITHUB_TOKEN` for authenticated GitHub API requests. Restart Streamlit after changing keys.

## Deploy on Streamlit Community Cloud

1. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app** and choose the GitHub repository. Set the branch to `main` and the entry point to `app.py`.
2. In **Advanced settings**, select Python 3.13 and enter the following root-level secrets. Replace the placeholder in the dashboard only.

```toml
GROQ_API_KEY = "replace-with-your-key"
```

3. Optionally add a read-only `GITHUB_TOKEN` for public repositories. Deploy and try the sample below. Never commit keys or `.streamlit/secrets.toml`.

The first analysis downloads [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Model weights are reused across sessions. Each session keeps its own index and messages. The app caps indexing at 500 chunks and spaces generation requests five seconds apart per session. Public visitors share the configured API quotas. Set provider-side spending limits before sharing the link.

## Try it

1. Paste `https://github.com/pypa/sampleproject` into **Public GitHub URL** at the top of the page and click **Analyze repository**. Open **Indexed files** to check coverage.
2. Ask **What does add_one(7) return in src/sample/simple.py?** Compare the answer with [the source](https://github.com/pypa/sampleproject/blob/main/src/sample/simple.py).
3. Ask **How would the result change if I passed 10 instead?** The agent receives the last five completed exchanges for follow-up questions.
4. Open **Overview** or **README** and click the generation button. Review the Markdown before downloading it. The download does not modify the repository.

**Clear chat** keeps the index and documentation. **Reset repository** clears them. A successful repository switch starts a fresh conversation.

### Screenshots from the previous layout

![GitHub Repository Assistant start screen](docs/screenshots/home.png)

The chat example reads a file in [octocat/Hello-World](https://github.com/octocat/Hello-World). The overview and README examples show the assistant analyzing its own repository.

| Chat and tool usage | Project overview | Markdown preview and download |
| --- | --- | --- |
| [![Chat](docs/screenshots/chat.png)](docs/screenshots/chat.png) | [![Overview](docs/screenshots/overview.png)](docs/screenshots/overview.png) | [![README](docs/screenshots/readme.png)](docs/screenshots/readme.png) |

## How it works

[![Architecture of the GitHub Repository Assistant showing indexing, LangGraph chat and documentation generation](docs/architecture.png)](docs/architecture.png)

[View the full-size diagram](docs/architecture.png)

### Loading a repository

When you select **Analyze repository**, the app fetches the default branch and file list through the GitHub API. It downloads up to 30 eligible files, giving priority to documentation, dependency manifests and entry points. Open **Indexed files** to see which files the assistant can read.

### Finding relevant code

The app splits each file into overlapping snippets and keeps the original path with each one. An embedding model converts each snippet into a numerical vector that represents its meaning. FAISS stores these vectors in memory for the current session.

Suppose you ask, **Where does the app load files from GitHub?** The search tool converts your question into a vector and retrieves up to four similar snippets. The language model uses those snippets to explain the code and cite the relevant files. This combination of retrieval and answer generation is called retrieval-augmented generation (RAG).

### Choosing a tool

LangGraph coordinates the model and three tools. The agent can search by meaning, read a file by its exact path or fetch recent commits. For example, **Read tools.py and explain the three tools** opens the file directly. **What changed in the latest commit?** uses GitHub's commit history and available patch excerpts.

The chat shows which tools ran. Each question allows up to three distinct calls. If the model requests only duplicates or uses all three calls, it answers using the evidence already collected.

### Generating documentation

**Overview** and **README** use repository metadata, the file list and excerpts from key files to describe the project as a whole. The app extracts setup commands it recognizes from the original README. You can preview the generated Markdown and download it without modifying the source repository.

### Code structure

| Module | Responsibility |
| --- | --- |
| [app.py](app.py) | Streamlit controls, session memory, chat and Markdown downloads |
| [github_loader.py](github_loader.py) | Public repository metadata, Git trees, file contents and commit patches |
| [rag.py](rag.py) | Document conversion, embeddings, retrieval, citations and documentation generation |
| [agent.py](agent.py) | LangGraph loop between the chat model and tool execution |
| [tools.py](tools.py) | Semantic search, exact path lookup and recent commit tools |
| [prompts.py](prompts.py) | Instructions for Q&A, agent chat, overviews and READMEs |

## Command-line modes

Run these from the repository root with the virtual environment active. Each command prompts for a public repository URL.

| Command | Result |
| --- | --- |
| `python github_loader.py` | List selected paths and preview a file |
| `python rag.py --documents-only` | Inspect document metadata before indexing |
| `python rag.py --search-only` | Search chunks without generating an answer |
| `python rag.py` | Ask questions with numbered snippet references mapped to paths |
| `python rag.py --overview` | Generate an overview without indexing |
| `python rag.py --readme` | Create `generated_README.md` without overwriting an existing file |
| `python agent.py` | Run the tool-calling agent in the terminal |

## Limitations

- The loader selects up to 30 supported files of at most 100,000 bytes each, prioritizing documentation, manifests and entry points. Empty and non-UTF-8 files are skipped. Missing evidence may indicate incomplete indexing.
- File inspection returns up to 8,000 characters. Commit history covers three recent commits with patch excerpts for at most five files in the latest commit. GitHub may omit patches or rate-limit requests.
- The FAISS index and conversation are session-based. Reloading the page can clear them.
- Models can misinterpret conditions or invent details. The agent checks its source list against tool results from the same turn. Review the cited code to confirm the explanation.

Future improvements could include persistent indexes, incremental updates and language-aware code splitting.

## Evaluation Results

The assistant answered **15 single-turn questions across three public repositories** in one local run. Each repository contributed four implementation questions and one question about a missing feature. The [dataset](evals/external_dataset.json) fixes the commits, expected files and facts for each question.

| Metric | Result | What counted |
| --- | ---: | --- |
| **Overall success rate** | **13/15 (86.7%)** | The assistant answered 10 implementation questions correctly and acknowledged missing evidence on all 3 missing-feature questions. Each question counted equally. |
| File retrieval Hit@4 | 12/12 (100%) | The expected file appeared in the top four chunks from a separate search using the original question. |
| Answer accuracy | 10/12 (83.3%) | The answer covered all expected facts and made no material implementation errors. |
| Faithfulness | 10/12 (83.3%) | Tool results supported every material claim. |
| Citation validity | 12/12 (100%) | The answer cited at least one source and every citation appeared in successful tool results for that question. |
| Missing-feature questions | 3/3 (100%) | The assistant acknowledged missing evidence without inventing an implementation. |

**Median response time was 1.36 s and mean response time was 6.13 s** across all 15 questions. Timing includes model calls and tool execution. It excludes indexing, the separate retrieval check, scheduled pauses and the Streamlit interface.

| Repository | Accuracy | Faithfulness | Median response time |
| --- | ---: | ---: | ---: |
| [ItsDangerous](https://github.com/pallets/itsdangerous/tree/672971d66a2ef9f85151e53283113f33d642dabd) · Python | 3/4 | 3/4 | 1.36 s |
| [CORS](https://github.com/expressjs/cors/tree/5317ebe670db2aaebc1d496eb5d33493deefb3ed) · JavaScript | 3/4 | 3/4 | 20.09 s |
| [Spring REST service](https://github.com/spring-guides/gs-rest-service/tree/331517b6d0d187f470523a4386d3ad915cdd5408) · Java | 4/4 | 4/4 | 0.86 s |

Finding the right file did not guarantee a correct explanation. On Q3, the assistant quoted the correct compression check but said saving one byte was enough. The code requires at least two. The [question-by-question review](evals/external_review.md) explains every grade.

This small benchmark covers repository Q&A. It does not measure documentation generation, commit analysis, follow-up conversations or performance on large repositories.

### Reproduce the checks

From the repository root, activate the virtual environment and run the following commands.

```powershell
python -m pip install -r requirements-dev.txt
pytest -q
python evals/evaluate.py --external --retrieval-only
python evals/evaluate.py --external
```

The five unit tests and one LangGraph smoke test run offline with simulated model responses. The retrieval check uses MiniLM and downloads missing Git snapshots. The full run also needs `GROQ_API_KEY` and uses API quota.

The evaluator saves progress locally in `evals/external_results.json`. Use `python evals/evaluate.py --external --resume` to retry unanswered questions. Review answers against the [grading rubric](evals/README.md) and recorded tool evidence. Omitting `--external` selects the separate 25-question internal dataset.
