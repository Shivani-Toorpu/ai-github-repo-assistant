# AI GitHub Repository Assistant

Explore a small public GitHub repository from a Streamlit chat. Ask where a feature lives, open a file by path, or inspect the latest commit. The same workspace generates a project overview and a downloadable README.

**[Open the live app](https://ai-app-repo-assistant.streamlit.app/)** · [Examples](#try-it) · [How it works](#how-it-works) · [Local setup](#run-locally) · [Cloud setup](#deploy-on-streamlit-community-cloud)

## Run locally

These PowerShell commands use Python 3.13 on Windows. Install [Git](https://git-scm.com/downloads), [Python](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download). Start Ollama before loading a repository.

```powershell
git clone https://github.com/Shivani-Toorpu/ai-github-repo-assistant.git
cd ai-github-repo-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The default setup uses local models. GitHub requests still require internet access.

### Optional configuration

Copy `.env.example` to `.env` if you want to configure a provider. Keep the file private and restart Streamlit after editing it.

| Variable | Effect |
| --- | --- |
| `EMBEDDING_PROVIDER` | Defaults to `ollama`. Set to `huggingface` to embed with MiniLM on the CPU. |
| `GITHUB_TOKEN` | Authenticates GitHub API requests. A token with read access to public repositories is sufficient. |
| `GROQ_API_KEY` | Selects Groq's `openai/gpt-oss-120b` for generation. Questions, recent conversation and selected repository content are sent to Groq. Leave empty for local `llama3.2`. |

You can skip pulling `llama3.2` when using Groq. With Hugging Face embeddings and Groq generation, no Ollama service is needed.

## Deploy on Streamlit Community Cloud

1. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app** and choose the GitHub repository. Set the branch to `main` and the entry point to `app.py`.
2. In **Advanced settings**, select Python 3.13 and enter the following root-level secrets. Replace the placeholder in the dashboard only.

```toml
EMBEDDING_PROVIDER = "huggingface"
GROQ_API_KEY = "replace-with-your-key"
```

3. Optionally add a read-only `GITHUB_TOKEN` for public repositories. Deploy and try the sample below. Never commit keys or `.streamlit/secrets.toml`.

The first analysis downloads [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Model weights are reused across sessions. Each session keeps its own index and messages. Cloud mode caps indexing at 500 chunks and spaces generation requests five seconds apart per session. Public visitors share the configured API quotas. Set provider-side spending limits before sharing the link.

## Try it

1. Paste `https://github.com/pypa/sampleproject` into **Public GitHub URL** at the top of the page and click **Analyze repository**. Open **Indexed files** to check coverage.
2. Ask **What does add_one(7) return in src/sample/simple.py?** Compare the answer with [the source](https://github.com/pypa/sampleproject/blob/main/src/sample/simple.py).
3. Ask **How would the result change if I passed 10 instead?** The agent receives the last five completed exchanges for follow-up questions.
4. Open **Overview** or **README** and click the generation button. Review the Markdown before downloading it. The download does not modify the repository.

**Clear chat** keeps the index and documentation. **Reset repository** clears them. A successful repository switch starts a fresh conversation.

### Screenshots from the previous layout

![GitHub Repository Assistant start screen](docs/screenshots/home.png)

The chat example reads a file in [octocat/Hello-World](https://github.com/octocat/Hello-World). The overview and README examples show the assistant analyzing its own repository using local Ollama.

| Chat and tool usage | Project overview | Markdown preview and download |
| --- | --- | --- |
| [![Chat](docs/screenshots/chat.png)](docs/screenshots/chat.png) | [![Overview](docs/screenshots/overview.png)](docs/screenshots/overview.png) | [![README](docs/screenshots/readme.png)](docs/screenshots/readme.png) |

## How it works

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
- Models can misinterpret conditions or invent details. The direct Q&A mode validates citation numbers, not the truth of claims. Agent references depend on the model. Verify answers against the linked files.

Future improvements could include persistent indexes, incremental updates and language-aware code splitting.
