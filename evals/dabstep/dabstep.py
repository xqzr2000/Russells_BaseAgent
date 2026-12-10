"""DABStep benchmark data, local scoring and submission checks (eval case 2), run by hand.

    uv run python evals/dabstep/dabstep.py data [--update]
    uv run python evals/dabstep/dabstep.py grade ANSWERS.jsonl
    uv run python evals/dabstep/dabstep.py check ANSWERS.jsonl
    uv run python evals/dabstep/dabstep.py scores --organisation ORG --agent AGENT
    uv run python evals/dabstep/dabstep.py sample SCORES.jsonl [--n 40]
    uv run python evals/dabstep/dabstep.py regress SCORES.jsonl ANSWERS.jsonl

data    Download the tasks and context files (about 25 MB, no key) into data/dabstep/ at the
        revision pinned in evals/dabstep/data.lock.json, and check every file's SHA-256.
        Without a lock file (or with --update) it takes the newest revision and writes the
        lock; commit it so every later download is the same data. It also compares
        official_scorer.py with the leaderboard Space's current scorer.
grade   Score an answers file on the dev split, the only 10 tasks whose answers are public,
        with the official scorer. Prints each task and the score with a 95% interval.
check   Check an answers file the way the leaderboard will before submitting: only the
        columns task_id, agent_answer and reasoning_trace, all text, no blanks, every one of
        the 450 tasks exactly once.
scores  After a submission, download that submission's per-task results (one file in the
        dataset's task_scores folder) and print the score by level with 95% intervals.
sample  Print the ids of a random sample of the questions an earlier submission got right,
        for `make dabstep-run SPLIT=default TASKS=...`.
regress Compare a new run's answers with an earlier submission's correct answers: on those
        questions our earlier answer was marked right, so a different answer now is a
        regression. Uses only our own results.

The answers file is the leaderboard's format: JSON lines with task_id and agent_answer,
and optionally reasoning_trace.

Rule: we read only our own submissions' results. The task_scores folder holds every
submission's per-task results, so other agents' correct answers are public; using them as
an answer key would make our score meaningless. `scores` downloads exactly one file, the
one named after the submission it is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from official_scorer import question_scorer  # noqa: E402

ROOT = HERE.parents[1]
DATA = ROOT / "data" / "dabstep"
LOCK = HERE / "data.lock.json"
SCORES = ROOT / "runs" / "dabstep" / "scores"
VENDORED = HERE / "official_scorer.py"

REPO = "adyen/DABstep"
SPACE_SCORER = "dabstep_benchmark/evaluation/scorer.py"
PATTERNS = ["data/tasks/*.jsonl", "data/context/*"]
SPLIT_FILES = {"default": "data/tasks/all.jsonl", "dev": "data/tasks/dev.jsonl"}
TASK_SCORES = "data/task_scores"
MANDATORY = ("task_id", "agent_answer")
COLUMNS = (*MANDATORY, "reasoning_trace")
NAME = re.compile(r"^[a-zA-Z0-9 _.-]+$")  # the leaderboard's rule for agent and organisation


# ---------- tasks and answers ----------

@dataclass
class Task:
    task_id: str
    question: str
    guidelines: str
    level: str
    answer: str  # "" when hidden (the default split)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name} line {number} is not JSON: {exc}") from None
    return rows


def load_tasks(split: str = "dev", data: Path = DATA) -> list[Task]:
    path = data / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `make dabstep-data` first")
    return [Task(task_id=str(row["task_id"]), question=str(row.get("question", "")),
                 guidelines=str(row.get("guidelines", "")), level=str(row.get("level", "")),
                 answer="" if row.get("answer") is None else str(row["answer"]))
            for row in read_jsonl(path)]


def context_dir(data: Path = DATA) -> Path:
    return data / "data" / "context"


# ---------- scoring ----------

def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion; sensible at n = 10 and at 0 or n correct."""
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summary_line(label: str, correct: int, n: int) -> str:
    if n == 0:
        return f"{label}: no tasks"
    low, high = wilson(correct, n)
    return f"{label}: {correct}/{n} = {correct / n:.1%} (95% CI {low:.1%}–{high:.1%})"


@dataclass
class Scored:
    task: Task
    agent_answer: str | None  # None: the answers file has no line for this task
    correct: bool


def grade(answers: list[dict], tasks: list[Task]) -> list[Scored]:
    """Score answers against tasks with public answers, the way the leaderboard does.

    A task with no answer line counts as wrong (the leaderboard refuses such a file).
    """
    by_id = {str(row.get("task_id")): row for row in answers}
    scored = []
    for task in tasks:
        if not task.answer:
            raise ValueError(f"task {task.task_id} has no public answer; grade only scores dev")
        row = by_id.get(task.task_id)
        agent = None if row is None else str(row.get("agent_answer", ""))
        scored.append(Scored(task, agent, agent is not None and question_scorer(agent, task.answer)))
    return scored


def by_level(rows: list[tuple[str, bool]]) -> list[str]:
    lines = []
    for level in sorted({level for level, _ in rows}):
        hits = [ok for lv, ok in rows if lv == level]
        lines.append(summary_line(f"  {level or 'no level'}", sum(hits), len(hits)))
    lines.append(summary_line("  all", sum(ok for _, ok in rows), len(rows)))
    return lines


# ---------- submission checks ----------

def check_submission(answers: list[dict], tasks: list[Task]) -> tuple[list[str], list[str]]:
    """(errors, warnings) for an answers file, before it goes to the leaderboard.

    Errors are what the leaderboard refuses (its validate_submission and evaluate):
    missing or unexpected columns, blanks, non-text values, a task without an answer.
    We also refuse duplicate and unknown task ids. Warnings are allowed but worth a look.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not answers:
        return ["the file has no answers"], warnings
    for number, row in enumerate(answers, 1):
        missing = [c for c in MANDATORY if c not in row]
        unexpected = [c for c in row if c not in COLUMNS]
        if missing:
            errors.append(f"line {number}: missing {', '.join(missing)}")
        if unexpected:
            errors.append(f"line {number}: unexpected column(s) {', '.join(unexpected)}")
        for column, value in row.items():
            if value is None:
                errors.append(f"line {number}: {column} is empty (null)")
            elif column in COLUMNS and not isinstance(value, str):
                errors.append(f"line {number}: {column} must be text, not {type(value).__name__}")
    ids = [str(row.get("task_id")) for row in answers]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        errors.append(f"duplicate task_id: {', '.join(duplicates[:10])}")
    known = {task.task_id for task in tasks}
    unknown = sorted(set(ids) - known)
    missing_tasks = sorted(known - set(ids), key=lambda i: (len(i), i))
    if unknown:
        errors.append(f"{len(unknown)} task_id(s) not in the split: {', '.join(unknown[:10])}")
    if missing_tasks:
        errors.append(f"{len(missing_tasks)} of {len(known)} tasks have no answer, e.g. "
                      f"{', '.join(missing_tasks[:10])}")
    blank = sum(1 for row in answers if isinstance(row.get("agent_answer"), str)
                and not row["agent_answer"].strip())
    if blank:
        warnings.append(f"{blank} answer(s) are blank (allowed; right only if the answer is an empty list)")
    long = sum(1 for row in answers if isinstance(row.get("agent_answer"), str)
               and len(row["agent_answer"]) > 300)
    if long:
        warnings.append(f"{long} answer(s) are over 300 characters; answers should be short facts")
    return errors, warnings


# ---------- data download and lock ----------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(root: Path) -> dict[str, str]:
    """SHA-256 of every downloaded tasks and context file, keyed by its path in the dataset."""
    files = sorted(p for folder in ("data/tasks", "data/context") for p in (root / folder).glob("*")
                   if p.is_file())
    return {p.relative_to(root).as_posix(): sha256(p) for p in files}


def compare_manifest(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    problems = [f"missing: {path}" for path in sorted(set(expected) - set(actual))]
    problems += [f"not in the lock: {path}" for path in sorted(set(actual) - set(expected))]
    problems += [f"changed: {path}" for path in sorted(set(expected) & set(actual))
                 if expected[path] != actual[path]]
    return problems


def scorer_body(text: str) -> str:
    """The official scorer without our header, whitespace-normalised for comparison."""
    marker = "# --- official scorer below ---"
    if marker in text:
        text = text.split(marker, 1)[1]
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def compare_scorer(space_text: str, vendored_text: str) -> bool:
    return scorer_body(space_text) == scorer_body(vendored_text)


def download(update: bool = False, data: Path = DATA, lock_path: Path = LOCK) -> int:
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except ImportError:
        print("huggingface_hub is missing; run `uv sync`", file=sys.stderr)
        return 2

    lock = None if update or not lock_path.exists() else json.loads(lock_path.read_text())
    if lock is None:
        revision = HfApi().dataset_info(REPO).sha
        print(f"{'Updating' if update else 'No lock yet'}: using the newest revision {revision}")
    else:
        revision = lock["revision"]
        print(f"Pinned revision {revision} (evals/dabstep/data.lock.json)")

    snapshot_download(REPO, repo_type="dataset", revision=revision,
                      allow_patterns=PATTERNS, local_dir=data)
    files = manifest(data)
    if lock is None:
        lock_path.write_text(json.dumps({"repo": REPO, "revision": revision, "files": files},
                                        indent=2) + "\n")
        print(f"Wrote {lock_path.relative_to(ROOT)} ({len(files)} files); commit it.")
    else:
        problems = compare_manifest(lock["files"], files)
        if problems:
            print("The downloaded files don't match the lock:", *problems, sep="\n  ")
            return 1
        print(f"All {len(files)} files match the lock.")

    try:
        space_copy = Path(hf_hub_download(REPO, SPACE_SCORER, repo_type="space"))
        same = compare_scorer(space_copy.read_text(encoding="utf-8"), VENDORED.read_text(encoding="utf-8"))
        print("Scorer: same as the leaderboard Space's." if same else
              "WARN: the leaderboard Space's scorer differs from evals/dabstep/official_scorer.py; "
              "local scores may not match the leaderboard. Compare and update the vendored copy.")
    except Exception as exc:  # the data is still usable; say so and go on
        print(f"WARN: couldn't fetch the Space's scorer to compare ({exc})")

    for split in SPLIT_FILES:
        tasks = load_tasks(split, data)
        levels = {lv: sum(t.level == lv for t in tasks) for lv in sorted({t.level for t in tasks})}
        answered = sum(bool(t.answer) for t in tasks)
        print(f"{split}: {len(tasks)} tasks {levels}, {answered} with public answers")
    print("Context files:", ", ".join(p.name for p in sorted(context_dir(data).glob("*"))))
    return 0


# ---------- our own submission's results ----------

def submission_id(organisation: str, agent: str) -> str:
    for label, value in (("organisation", organisation), ("agent", agent)):
        if not NAME.match(value):
            raise ValueError(f"{label} {value!r} may only contain letters, digits, spaces, - _ .")
    return f"{organisation}-{agent}"


def own_score_files(repo_files: list[str], organisation: str, agent: str) -> list[str]:
    """The task_scores files of this one submission (the leaderboard names them
    data/task_scores/v1__<organisation>-<agent>__<dd-mm-yyyy>.jsonl). Nothing else."""
    sid = submission_id(organisation, agent)
    pattern = re.compile(rf"^{TASK_SCORES}/v1__{re.escape(sid)}__\d{{2}}-\d{{2}}-\d{{4}}\.jsonl$")
    return sorted(path for path in repo_files if pattern.match(path))


def fetch_scores(organisation: str, agent: str, out: Path = SCORES) -> int:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        print("huggingface_hub is missing; run `uv sync`", file=sys.stderr)
        return 2
    sid = submission_id(organisation, agent)  # refuse bad names before going online
    files = own_score_files(HfApi().list_repo_files(REPO, repo_type="dataset"), organisation, agent)
    if not files:
        print(f"No task scores for submission {sid!r} yet.")
        return 1
    if len(files) > 1:
        print(f"More than one file for this submission: {files}; pass the names exactly as submitted.")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    local = Path(hf_hub_download(REPO, files[0], repo_type="dataset", local_dir=out))
    rows = [row for row in read_jsonl(local) if row.get("submission_id") == sid]
    print(f"{local.relative_to(ROOT) if local.is_relative_to(ROOT) else local}: {len(rows)} tasks")
    print(*by_level([(str(r.get("level", "")), bool(r.get("score"))) for r in rows]), sep="\n")
    return 0


# ---------- regressions against our own earlier results ----------

def own_correct(score_rows: list[dict]) -> dict[str, str]:
    """task_id -> our answer, for the questions an earlier submission of ours got right."""
    return {str(r["task_id"]): str(r.get("agent_answer", "")) for r in score_rows if r.get("score")}


def sample_correct(score_rows: list[dict], n: int, seed: int = 0) -> list[str]:
    import random

    ids = sorted(own_correct(score_rows), key=lambda i: (len(i), i))
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))), key=lambda i: (len(i), i))


def regressions(score_rows: list[dict], answers: list[dict]) -> tuple[list[str], list[tuple[str, str, str]]]:
    """(kept, changed) on the questions both cover that the earlier run got right.
    changed: (task_id, earlier answer, new answer)."""
    right = own_correct(score_rows)
    kept, changed = [], []
    for row in answers:
        tid = str(row.get("task_id"))
        if tid in right:
            new = str(row.get("agent_answer", ""))
            (kept.append(tid) if question_scorer(new, right[tid]) else changed.append((tid, right[tid], new)))
    return kept, changed


def cmd_sample(path: Path, n: int, seed: int) -> int:
    print(",".join(sample_correct(read_jsonl(path), n, seed)))
    return 0


def cmd_regress(scores: Path, answers_path: Path) -> int:
    kept, changed = regressions(read_jsonl(scores), read_jsonl(answers_path))
    total = len(kept) + len(changed)
    if not total:
        print("No overlap: the answers file has none of the questions the earlier run got right.")
        return 1
    for tid, old, new in changed:
        print(f"CHANGED {tid:>5}: was {old[:50]!r} (right), now {new[:50]!r}")
    print(f"\nOn {total} questions the earlier run got right: {len(kept)} kept, {len(changed)} changed "
          f"({len(changed) / total:.0%}). A changed answer is a regression (or, rarely, a rounding difference).")
    return 0


# ---------- command line ----------

def cmd_grade(path: Path) -> int:
    answers = read_jsonl(path)
    scored = grade(answers, load_tasks("dev"))
    for item in scored:
        status = "PASS" if item.correct else ("MISS" if item.agent_answer is None else "FAIL")
        agent = "(no answer)" if item.agent_answer is None else repr(item.agent_answer[:60])
        print(f"{status:<4} {item.task.task_id:>5} {item.task.level:<4}  got {agent}, "
              f"expected {item.task.answer[:60]!r}")
    print(f"\nDev split ({len(scored)} tasks; one task is {1 / len(scored):.0%}):")
    print(*by_level([(s.task.level, s.correct) for s in scored]), sep="\n")
    return 0


def cmd_check(path: Path) -> int:
    errors, warnings = check_submission(read_jsonl(path), load_tasks("default"))
    for warning in warnings:
        print("WARN ", warning)
    for error in errors:
        print("ERROR", error)
    print("Ready to submit." if not errors else "\nThe leaderboard would refuse this file.")
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DABStep data, local scoring and checks.")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data", help="download the tasks and context files (pinned)")
    data.add_argument("--update", action="store_true", help="move the lock to the newest revision")
    for name, text in (("grade", "score answers on the dev split"),
                       ("check", "check answers for the leaderboard")):
        sub.add_parser(name, help=text).add_argument("answers", type=Path, help="answers JSONL")
    sample = sub.add_parser("sample", help="ids of questions an earlier submission got right")
    sample.add_argument("scores", type=Path, help="task_scores JSONL of our earlier submission")
    sample.add_argument("--n", type=int, default=40)
    sample.add_argument("--seed", type=int, default=0)
    regress = sub.add_parser("regress", help="new answers vs an earlier submission's right answers")
    regress.add_argument("scores", type=Path, help="task_scores JSONL of our earlier submission")
    regress.add_argument("answers", type=Path, help="the new run's answers.jsonl")
    scores = sub.add_parser("scores", help="per-task results of one of our submissions")
    scores.add_argument("--organisation", required=True)
    scores.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "data":
            return download(args.update)
        if args.command == "grade":
            return cmd_grade(args.answers)
        if args.command == "check":
            return cmd_check(args.answers)
        if args.command == "sample":
            return cmd_sample(args.scores, args.n, args.seed)
        if args.command == "regress":
            return cmd_regress(args.scores, args.answers)
        return fetch_scores(args.organisation, args.agent)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    except Exception as exc:  # network and Hub errors from huggingface_hub (data, scores)
        if args.command not in ("data", "scores"):
            raise
        print(f"Hugging Face request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
