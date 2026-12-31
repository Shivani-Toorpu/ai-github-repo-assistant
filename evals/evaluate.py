"""Run the current assistant against pinned internal or external snapshots."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from uuid import uuid4

from groq import APIError, RateLimitError
from langchain_core.callbacks import BaseCallbackHandler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from agent import build_agent, mentioned_sources
from github_loader import filter_files
from rag import (
    build_vector_store,
    create_documents,
    search_codebase,
    split_documents,
    validate_generation,
)
from tools import create_tools

SNAPSHOT = "ffa70ca1c84760fd194c6692bbec2cdb662f3f80"


def assistant_version():
    """Identify the actual source, including uncommitted changes."""
    digest = hashlib.sha256()
    for path in sorted(HERE.parent.glob("*.py")) + [HERE.parent / "requirements.txt"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def error_details(error):
    body = getattr(error, "body", None)
    detail = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(detail, dict):
        detail = {}
    # Keep diagnostics local and omit raw model output and request headers.
    return {
        "type": type(error).__name__,
        "status": getattr(error, "status_code", None),
        "code": detail.get("code"),
        "reason": str(detail.get("message", ""))[:200],
    }


class Trace(BaseCallbackHandler):
    """Count model calls and keep the evidence returned by each tool."""

    def __init__(self):
        self.llm_calls = 0
        self.tools = []
        self.errors = []

    def on_llm_error(self, error, **kwargs):
        self.errors.append(error_details(error))

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.llm_calls += 1

    def on_tool_end(self, output, **kwargs):
        self.tools.append(
            {
                "name": output.name,
                "sources": output.artifact or [],
                "evidence": output.text,
                "status": output.status,
            }
        )

    def record(self, row):
        if self.errors:
            row.setdefault("model_errors", []).extend(self.errors)
        row.update(
            llm_call_count=self.llm_calls,
            tool_call_count=len(self.tools),
            tools=self.tools,
        )


def git(*args, cwd=HERE.parent):
    return subprocess.check_output(["git", *args], cwd=cwd, encoding="utf-8")


def load_sources(revision=SNAPSHOT, cwd=HERE.parent):
    def read(*args):
        return git(*args, cwd=cwd)

    tree = []
    for line in read("ls-tree", "-rl", revision).splitlines():
        info, name = line.split("\t", 1)
        mode, kind, sha, size = info.split()
        if kind != "blob" or (
            cwd == HERE.parent and name.startswith(("tests/", "evals/"))
        ):
            continue
        tree.append(
            {"type": kind, "mode": mode, "path": name, "size": int(size), "sha": sha}
        )
    return [
        {"path": f["path"], "content": read("cat-file", "blob", f["sha"])}
        for f in filter_files(tree)
    ]


def external_sources(slug, revision):
    """Cache only Git objects. Never check out or run third-party code."""
    if (
        not re.fullmatch(r"[\w-]+/[\w.-]+", slug)
        or slug.endswith(("/.", "/.."))
        or not re.fullmatch(r"[a-f0-9]{40}", revision)
    ):
        raise ValueError("Invalid repository or commit")
    folder = HERE / ".repos" / slug
    if not folder.exists():
        git("init", "--bare", "--quiet", str(folder))
    if not (folder / "HEAD").is_file():
        raise ValueError("Invalid Git cache")
    if subprocess.run(
        ["git", "cat-file", "-e", revision], cwd=folder, check=False
    ).returncode:
        git(
            "fetch",
            "--quiet",
            "--depth=1",
            f"https://github.com/{slug}.git",
            revision,
            cwd=folder,
        )
    return load_sources(revision, folder)


def datasets(external):
    if external:
        groups = json.loads(
            (HERE / "external_dataset.json").read_text(encoding="utf-8")
        )
        for group in groups:
            for question in group["questions"]:
                question["split"] = group["repository"]
        return groups
    return [
        {
            "repository": "Shivani-Toorpu/ai-github-repo-assistant",
            "revision": SNAPSHOT,
            "branch": "main",
            "questions": json.loads(
                (HERE / "eval_dataset.json").read_text(encoding="utf-8")
            ),
        }
    ]


def check_citations(row, paths):
    evidence = {
        source
        for tool in row["tools"]
        if tool["status"] == "success"
        for source in tool["sources"]
    }
    refs = mentioned_sources(row["answer"], paths | evidence)
    row["citations"] = refs
    row["verified_citations"] = sorted(evidence.intersection(refs))
    row["all_citations_retrieved"] = bool(refs) and set(refs) <= evidence


def invoke_with_retry(agent, question, trace):
    for attempt in range(3):
        try:
            return agent.invoke(
                {"messages": [("user", question)]},
                config={"recursion_limit": 8, "callbacks": [trace]},
            )
        except RateLimitError as error:
            headers = error.response.headers
            reason = str(error).lower()
            if (
                attempt == 2
                or headers.get("x-ratelimit-remaining-requests") == "0"
                or not ("tokens per minute" in reason or "tpm" in reason)
            ):
                raise
            try:
                delay = float(headers.get("retry-after", "60"))
            except ValueError:
                delay = 60
            if not 0 <= delay <= 90:
                raise
            print(f"Temporary token limit. Retrying in {delay + 1:.1f}s.", flush=True)
            sleep(delay + 1)
            # A restarted turn must cite evidence from its own attempt.
            trace.tools.clear()


def summarize(rows):
    answered = [r for r in rows if "answer" in r]
    regular = [r for r in answered if not r["is_trap"]]
    hits = [r["hit"] for r in rows if not r["is_trap"]]
    return {
        "completed": len(answered),
        "total": len(rows),
        "failed": sum("error" in r for r in rows),
        "median_seconds": median(r["seconds"] for r in answered) if answered else None,
        "hit_at_4": sum(hits) / len(hits),
        "all_citations_retrieved_rate": sum(
            r["all_citations_retrieved"] for r in regular
        )
        / len(regular)
        if regular
        else None,
        "citation_rate": sum(bool(r["citations"]) for r in regular) / len(regular)
        if regular
        else None,
        "mean_seconds": sum(r["seconds"] for r in answered) / len(answered)
        if answered
        else None,
        "mean_llm_calls": sum(r["llm_call_count"] for r in answered) / len(answered)
        if answered
        else None,
    }


def save(report, output):
    report["splits"] = {
        split: summarize([q for q in report["questions"] if q["split"] == split])
        for split in dict.fromkeys(q["split"] for q in report["questions"])
    }
    report["overall"] = summarize(report["questions"])
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Retry unanswered questions"
    )
    parser.add_argument(
        "--external", action="store_true", help="Use three external snapshots"
    )
    args = parser.parse_args()
    if not args.retrieval_only:
        validate_generation()
    output = HERE / ("external_results.json" if args.external else "eval_results.json")
    groups = datasets(args.external)
    snapshots = {g["repository"]: g["revision"] for g in groups}
    questions = []
    agents = {}
    paths_by_split = {}
    for group in groups:
        slug, revision = group["repository"], group["revision"]
        owner, name = slug.split("/")
        files = external_sources(slug, revision) if args.external else load_sources()
        paths = {f["path"] for f in files}
        repo = {
            "files": files,
            "revision": revision,
            "metadata": {"name": name, "default_branch": group["branch"]},
        }
        index = build_vector_store(split_documents(create_documents(repo)))
        if not args.retrieval_only:
            agent = build_agent(create_tools(repo, index, owner, name), repo)
        for q in group["questions"]:
            questions.append(q)
            paths_by_split[q["split"]] = paths
            if not args.retrieval_only:
                agents[q["split"]] = agent
            if q["is_trap"]:
                continue
            if not set(q["expected_files"]) <= paths:
                raise ValueError(f"Unknown target for {q['question']}")
            docs = search_codebase(index, q["question"])
            q["retrieved"] = [d.metadata["source"] for d in docs]
            q["hit"] = bool(set(q["expected_files"]).intersection(q["retrieved"]))
    regular = [q for q in questions if not q["is_trap"]]
    for split in paths_by_split:
        hits = [q["hit"] for q in regular if q["split"] == split]
        print(f"{split} Hit@4: {sum(hits)}/{len(hits)}")
    report = {
        "snapshot": snapshots if args.external else SNAPSHOT,
        "assistant": assistant_version(),
        "run_id": uuid4().hex,
        "questions": questions,
    }
    if args.resume and output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if (
            previous.get("snapshot") != report["snapshot"]
            or previous.get("assistant") != report["assistant"]
        ):
            raise SystemExit("Different snapshot or assistant. Start a fresh run.")
        report["run_id"] = previous["run_id"]
        if len(previous["questions"]) != len(questions):
            raise SystemExit("Dataset changed. Start a fresh run.")
        for old, new in zip(previous["questions"], questions):
            if any(old.get(k) != v for k, v in new.items()):
                raise SystemExit("Dataset or retrieval changed. Start a fresh run.")
            new.update(old)
            if "answer" in new:
                check_citations(new, paths_by_split[new["split"]])
    if args.retrieval_only:
        if not output.exists():
            save(report, output)
        return
    save(report, output)
    first = True
    for number, q in enumerate(questions, 1):
        if "answer" in q:
            continue
        if not first:
            sleep(12)
        first = False
        label = "TRAP" if q["is_trap"] else q["split"]
        print(f"{number}. [{label}] {q['question']}", flush=True)
        trace = Trace()
        start = perf_counter()
        try:
            result = invoke_with_retry(agents[q["split"]], q["question"], trace)
        except APIError as error:
            q["error"] = type(error).__name__
            q.setdefault("failed_attempts", []).append(
                {
                    **error_details(error),
                    "seconds": perf_counter() - start,
                    "llm_calls": trace.llm_calls,
                }
            )
            trace.record(q)
            save(report, output)
            print(q["error"])
            if isinstance(error, RateLimitError):
                headers = error.response.headers
                print(
                    "Requests remaining:", headers.get("x-ratelimit-remaining-requests")
                )
                print("Retry after (seconds):", headers.get("retry-after"))
                print(
                    "Resume after the limit resets: python evals/evaluate.py --resume"
                    + (" --external" if args.external else "")
                )
                break
            continue
        q["seconds"] = perf_counter() - start
        trace.record(q)
        q["answer"] = result["messages"][-1].text
        q.pop("error", None)
        check_citations(q, paths_by_split[q["split"]])
        save(report, output)
        print(f"Completed in {q['seconds']:.2f}s")
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
