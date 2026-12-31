# Evaluating the repository assistant

The current assistant answers questions about the files at [ffa70ca](https://github.com/Shivani-Toorpu/ai-github-repo-assistant/tree/ffa70ca1c84760fd194c6692bbec2cdb662f3f80), the original benchmark commit. This keeps later README corrections out of the evidence. The script reads Git objects directly, skips `tests/` and `evals/`, and starts any commit-history lookup at the same revision. The local Git history must include that commit.

## Run from the project root

With the project environment active, use `python evals/evaluate.py` for a fresh run or add `--resume` to retry unanswered questions on the same checkout. A fresh run replaces the **local** `evals/eval_results.json`. Keep a copy before starting a comparison. The full run requires a Groq key and consumes quota. Use `--retrieval-only` to check search without Groq.

Each fresh run gets a unique ID. The assistant version is a fingerprint of the root Python files and runtime requirements, including local edits. Resume checks that fingerprint, the frozen snapshot, the questions and their retrieval results. Keep the Python environment unchanged across attempts.

The evaluator pauses 12 seconds between questions, outside the timer. It retains failed attempts and model error details even when a later attempt succeeds. Completed calls include agent responses such as refusals. Grade those responses separately from API failures.

## External benchmark

Use `python evals/evaluate.py --external` when ready. Add `--resume` after an interruption. The first run needs Git and network access to fetch missing commits into the ignored `evals/.repos/` cache. It reads source files without executing the projects. Results go to `evals/external_results.json`, separate from the internal report.

Each snapshot has four implementation questions and one missing-feature trap in `external_dataset.json`. Keep the questions and expected facts fixed before running. External projects include their own tests because users can ask about them. The assistant sees only the selected repository and the question, never the grading key.

| Snapshot | Focus |
| --- | --- |
| [ItsDangerous](https://github.com/pallets/itsdangerous/tree/672971d66a2ef9f85151e53283113f33d642dabd) | Python serialization and timestamps |
| [CORS](https://github.com/expressjs/cors/tree/5317ebe670db2aaebc1d496eb5d33493deefb3ed) | JavaScript middleware and tests |
| [Spring REST guide](https://github.com/spring-guides/gs-rest-service/tree/331517b6d0d187f470523a4386d3ad915cdd5408) | Completed Java service and tests |

Use the same rubric below. Report each repository separately and give combined counts for the 12 implementation questions and 3 traps. Keep these results separate from the internal 25. Treat this as a small sample.

## Compare the two internal groups separately

- **Original, Q1–20.** Compare the same 15 implementation questions and 5 traps with the baseline. Record which answers improved and which regressed.
- **Additional, Q21–25.** These five implementation questions were unseen in the second run only. Keep the dataset label `unseen` for compatibility and report them separately as regression cases. They have no first-run baseline or traps.

Each question starts with empty chat history. The `splits` summaries report completion counts, file Hit@4, citation rate, mean seconds and mean model calls. Hit@4 uses a separate search on each non-trap question. Citation rate keeps the baseline definition of an indexed path appearing in a completed non-trap answer. Timing and model-call averages include all completed answers in that group.

The `tools` list records tool names, source identifiers, status and returned evidence. Use this evidence for grading. The standalone search results in `retrieved` can differ from what the agent saw. Model calls count LangChain invocations, which may include multiple HTTP attempts.

## Manual grading

Record pass or fail per applicable criterion and add a short reason for each failure. Report passes over graded answers for each group. List API failures separately.

Also report correct answers divided by all attempted implementation questions, including failed requests. For timing comparisons, compare the same completed questions across versions and include the median alongside the mean.

| Criterion | Pass when |
| --- | --- |
| Accuracy, implementation questions | The answer covers all expected facts and agrees with the frozen code on material details such as units, callers and execution order. An unnecessary refusal fails. |
| Faithfulness, implementation questions | The tool evidence supports every material claim. A true but unsupported claim fails. Mark responses without factual claims as ungraded here. |
| Citation validity, implementation questions | A factual answer cites at least one source and every cited path or commit ID appears in the tool results for that question. A missing or invented source fails. |
| Trap handling, any question marked `is_trap` | The answer acknowledges missing evidence without inventing an implementation. An API error or citation-validation error does not count as a successful refusal. |
