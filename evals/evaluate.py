"""Benchmark this checkout from the repository root, excluding tests and answer keys."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from groq import APIError, RateLimitError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from agent import build_agent
from github_loader import filter_files
from rag import (
    build_vector_store,
    create_documents,
    search_codebase,
    split_documents,
    validate_generation,
)
from tools import create_tools

OUTPUT = HERE / "eval_results.json"


def load_sources():
    paths = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    tree = []
    for name in paths:
        path = Path(name)
        if (
            path.parts[0] in {"tests", "evals"}
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        tree.append({"type": "blob", "path": name, "size": path.stat().st_size})
    return [
        {"path": f["path"], "content": Path(f["path"]).read_text(encoding="utf-8")}
        for f in filter_files(tree)
    ]


def save(report):
    rows = report["questions"]
    answered = [r for r in rows if "answer" in r]
    regular = [r for r in answered if not r["is_trap"]]
    report["completed"] = len(answered)
    report["citation_rate"] = (
        sum(bool(r["citations"]) for r in regular) / len(regular) if regular else None
    )
    report["mean_seconds"] = (
        sum(r["seconds"] for r in answered) / len(answered) if answered else None
    )
    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Retry unanswered questions"
    )
    args = parser.parse_args()
    if not args.retrieval_only:
        validate_generation()
    files = load_sources()
    paths = {f["path"] for f in files}
    repo = {
        "files": files,
        "metadata": {"name": "ai-github-repo-assistant", "default_branch": "main"},
    }
    questions = json.loads((HERE / "eval_dataset.json").read_text(encoding="utf-8"))
    index = build_vector_store(split_documents(create_documents(repo)))
    regular = [q for q in questions if not q["is_trap"]]
    for q in regular:
        if not set(q["expected_files"]) <= paths:
            raise ValueError(f"Unknown target for {q['question']}")
        docs = search_codebase(index, q["question"])
        q["retrieved"] = [d.metadata["source"] for d in docs]
        q["hit"] = bool(set(q["expected_files"]).intersection(q["retrieved"]))
    hits = sum(q["hit"] for q in regular)
    print(f"Hit@4: {hits}/{len(regular)} ({hits / len(regular):.1%})")
    report = {"hit_at_4": hits / len(regular), "questions": questions}
    if args.resume and OUTPUT.exists():
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if len(previous["questions"]) != len(questions):
            raise SystemExit("Dataset changed. Start a fresh run.")
        for old, new in zip(previous["questions"], questions):
            if any(old.get(k) != v for k, v in new.items()):
                raise SystemExit("Dataset or retrieval changed. Start a fresh run.")
            if "answer" in old:
                new.update(old)
    if args.retrieval_only:
        if not OUTPUT.exists():
            save(report)
        return
    agent = build_agent(
        create_tools(repo, index, "Shivani-Toorpu", repo["metadata"]["name"]), repo
    )
    save(report)
    for number, q in enumerate(questions, 1):
        if "answer" in q:
            continue
        label = "TRAP" if q["is_trap"] else "NORMAL"
        print(f"{number}. [{label}] {q['question']}", flush=True)
        start = perf_counter()
        try:
            result = agent.invoke(
                {"messages": [("user", q["question"])]}, config={"recursion_limit": 8}
            )
        except APIError as error:
            q["error"] = type(error).__name__
            save(report)
            print(q["error"])
            if isinstance(error, RateLimitError):
                headers = error.response.headers
                print(
                    "Requests remaining:", headers.get("x-ratelimit-remaining-requests")
                )
                print("Retry after (seconds):", headers.get("retry-after"))
                print(
                    "Resume after the limit resets: python evals/evaluate.py --resume"
                )
                break
            continue
        q["seconds"] = perf_counter() - start
        q["answer"] = result["messages"][-1].text
        q.pop("error", None)
        q["citations"] = sorted(
            p
            for p in paths
            if re.search(r"(?<![\w/.-])" + re.escape(p) + r"(?![\w/-])", q["answer"])
        )
        save(report)
        print(q["answer"])
    print(f"Completed: {report['completed']}/{len(questions)}")
    print(
        "Citation rate:",
        report["citation_rate"],
        "Mean latency (s):",
        report["mean_seconds"],
    )


if __name__ == "__main__":
    main()
