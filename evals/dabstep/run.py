"""Run the data analyst over DABStep questions unattended: the batch runner.

    uv run python evals/dabstep/run.py --split dev                  # the 10 dev questions
    uv run python evals/dabstep/run.py --split default --tag v1     # all 450
    uv run python evals/dabstep/run.py --run runs/dabstep/<run>     # resume a stopped run

Each question gets a fresh ``AnalystAgent`` (its own Python session and workspace), the
question and its guidelines as the message, and the model's usual tools. Questions run
``--workers`` at a time (default 3).

Written as it goes, in ``runs/dabstep/<tag>-<split>-<time>/``:

* ``run.json``       what was run: split, tag, model, settings, git commit, data revision, and
                     the conditions ``--run`` checks before continuing (evals/manifest.py)
* ``results.jsonl``  one line per finished question: answer, summary, status, flags,
                     steps, tokens, cost, seconds
* ``logs/<id>.<attempt>.json`` the agent's full log for each question (attempt 2 after an error)
* ``answers.jsonl``  the leaderboard file (task_id, agent_answer, reasoning_trace), written
                     when every question has a result
* ``summary.json``   the totals, also printed at the end

Status per question: ``answered`` (submit_answer was called), or ``no_answer`` (step or
time limit, or an error that came back on its one retry). An unanswered question goes in
the leaderboard file as an empty answer: it scores as wrong, and says the agent gave up.

Stops cleanly at ``--cap`` dollars (default $5): no new question starts once the total
reaches it. Ctrl+C stops too. Either way, rerun with ``--run <folder>`` to continue: the
questions with a result are skipped. One line is printed per finished question, which
also keeps a Codespace from timing out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dabstep  # noqa: E402  (evals/dabstep/dabstep.py)
import manifest  # noqa: E402  (evals/manifest.py: what a run ran on)

ROOT = HERE.parents[1]
RUNS = ROOT / "runs" / "dabstep"

# USD per 1M tokens: (input, cached input, output). Output includes reasoning tokens.
# GPT-6 Luna: OpenAI's list price as reported Sep-Nov 2026 (developers.openai.com pricing page).
# Add a model here, with its prices, before running it.
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.50)}

QUESTION_SECONDS = 600  # a question's time limit, all steps included
WORKERS = 3
CAP_USD = 5.0


def cost_of(usage: dict, model: str) -> float:
    """USD for one question's usage. ``prompt_tokens`` includes the cached ones."""
    price_in, price_cached, price_out = PRICES[model]
    cached = usage.get("cached_tokens", 0)
    fresh = max(0, usage.get("prompt_tokens", 0) - cached)
    return (fresh * price_in + cached * price_cached + usage.get("completion_tokens", 0) * price_out) / 1e6


def rel(path: Path) -> str:
    """A path as typed in this repo: relative to it when inside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def message_for(task: "dabstep.Task") -> str:
    return f"{task.question.strip()}\n\nGuidelines: {task.guidelines.strip()}"


# ---------------------------------------------------------------- one question

@dataclass
class Runner:
    run_dir: Path
    model: str
    make_llm: object  # () -> LLMClient
    settings: dict = field(default_factory=dict)
    seconds: float = QUESTION_SECONDS

    async def attempt(self, task: "dabstep.Task", attempt: int) -> dict:
        from baseagent.agents.analyst import AnalystAgent
        from baseagent.core.workspace import Workspace

        workspace = Workspace(self.run_dir / "ws" / task.task_id)
        agent = AnalystAgent(self.make_llm(), AnalystAgent.make_settings(model=self.model, **self.settings),
                             log_dir=self.run_dir / "logs", session_id=f"{task.task_id}.{attempt}",
                             workspace=workspace)
        started = time.monotonic()
        stop_reason, error = "final", None
        try:
            result = await asyncio.wait_for(agent.run(message_for(task)), self.seconds)
            stop_reason = result.stop_reason
            if result.stop_reason == "error":
                error = result.final_text
        except asyncio.TimeoutError:
            stop_reason, error = "time_limit", f"no answer after {self.seconds:g} s"
            agent.save_log()
        finally:
            await agent.close()
            shutil.rmtree(workspace.root, ignore_errors=True)  # links and scratch files only
        submission = agent.state.get("submission")
        steps = sum(1 for event in agent.transcript if event.get("type") == "step_start")
        return {
            "stop_reason": stop_reason, "steps": steps, "error": error, "submission": submission,
            "usage": agent.total_usage.model_dump(),
            "seconds": round(time.monotonic() - started, 1),
        }

    async def question(self, task: "dabstep.Task") -> dict:
        """One question, with one retry after an error (not after a step or time limit)."""
        first = await self.attempt(task, 1)
        attempts = [first]
        if first["submission"] is None and first["stop_reason"] == "error":
            attempts.append(await self.attempt(task, 2))
        last = attempts[-1]
        usage: dict = {}
        for a in attempts:
            for key, value in a["usage"].items():
                usage[key] = usage.get(key, 0) + value
        submission = last["submission"]
        record = {
            "task_id": task.task_id, "level": task.level,
            "status": "answered" if submission else "no_answer",
            "answer": submission["answer"] if submission else "",
            "summary": submission["summary"] if submission else "",
            "flags": submission["flags"] if submission else [],
            "refusals": submission["refusals"] if submission else None,
            "not_applicable": bool(submission and submission["not_applicable"]),
            "stop_reason": last["stop_reason"], "error": last["error"],
            "attempts": len(attempts), "steps": sum(a["steps"] for a in attempts),
            "usage": usage, "cost": round(cost_of(usage, self.model), 6),
            "seconds": round(sum(a["seconds"] for a in attempts), 1),
        }
        return record


# ---------------------------------------------------------------- the run

_revision = manifest.revision  # moved to evals/manifest.py, shared with the Spider runner


def git_commit() -> str:
    return _revision(ROOT) or "unknown"


def skills_commit() -> str | None:
    """The commit of the knowledge/ submodule (the skills the analyst loads), if it is there,
    marked dirty the same way when its files have uncommitted changes."""
    return manifest.skills_revision(ROOT)


def current_conditions(model: str, settings: dict | None = None) -> dict:
    """What a run on this checkout runs on (see evals/manifest.py): code, skills, the data
    files' contents, and the analyst's prompt, tools and settings."""
    from baseagent.agents.analyst import AnalystAgent

    files = dabstep.manifest(dabstep.DATA) if dabstep.DATA.exists() else {}
    agent = asyncio.run(manifest.fingerprint_of(
        AnalystAgent, AnalystAgent.make_settings(model=model, **(settings or {}))))
    return manifest.conditions(ROOT, manifest.digest(files) if files else None, agent)


def changed_since(run: dict, commit: str, skills: str | None) -> list[str]:
    """What differs between a run's recorded code and the code now. Continuing a run on other
    code would mix two versions under one name and one set of metadata. Skills the run had
    and the checkout no longer has (an empty knowledge/ submodule) count as a change: the
    rest of the run would go without them."""
    changes = []
    if run.get("commit") not in (None, "unknown") and commit != "unknown" and run["commit"] != commit:
        changes.append(f"commit {run['commit']} -> {commit}")
    if run.get("skills_commit") and run["skills_commit"] != skills:
        changes.append(f"skills {run['skills_commit']} -> {skills or 'missing'}")
    return changes


def read_results(run_dir: Path) -> list[dict]:
    path = run_dir / "results.jsonl"
    return dabstep.read_jsonl(path) if path.exists() else []


def select(tasks: list, ids: list[str] | None, limit: int | None) -> list:
    if ids:
        known = {t.task_id: t for t in tasks}
        missing = [i for i in ids if i not in known]
        if missing:
            raise ValueError(f"not in the split: {', '.join(missing)}")
        tasks = [known[i] for i in ids]
    return tasks[:limit] if limit else tasks


def summarize(run: dict, tasks: list, results: list[dict]) -> dict:
    by_id = {r["task_id"]: r for r in results}
    done = [by_id[t.task_id] for t in tasks if t.task_id in by_id]
    summary = {
        "run": run["name"], "split": run["split"], "tag": run["tag"], "model": run["model"],
        "questions": len(tasks), "finished": len(done),
        "answered": sum(r["status"] == "answered" for r in done),
        "no_answer": sum(r["status"] == "no_answer" for r in done),
        "not_applicable": sum(r["not_applicable"] for r in done),
        "flagged": sum(bool(r["flags"]) for r in done),
        "refused_once": sum(bool(r["refusals"]) for r in done),
        "cost_usd": round(sum(r["cost"] for r in done), 4),
        "tokens": sum(r["usage"].get("total_tokens", 0) for r in done),
        "cached_tokens": sum(r["usage"].get("cached_tokens", 0) for r in done),
        "steps_mean": round(sum(r["steps"] for r in done) / len(done), 1) if done else 0,
        "seconds_total": round(sum(r["seconds"] for r in done)),
        "stop_reasons": {},
    }
    for r in done:
        if r["status"] == "no_answer":
            summary["stop_reasons"][r["stop_reason"]] = summary["stop_reasons"].get(r["stop_reason"], 0) + 1
    if run["split"] == "dev" and done and all(t.answer for t in tasks):
        scored = dabstep.grade([{"task_id": r["task_id"], "agent_answer": r["answer"]} for r in done],
                               [t for t in tasks if t.task_id in by_id])
        summary["dev_correct"] = sum(s.correct for s in scored)
        summary["dev_by_level"] = dabstep.by_level([(s.task.level, s.correct) for s in scored])
        summary["dev_wrong"] = [s.task.task_id for s in scored if not s.correct]
    return summary


def write_answers(run_dir: Path, tasks: list, results: list[dict]) -> Path:
    by_id = {r["task_id"]: r for r in results}
    path = run_dir / "answers.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for task in tasks:
            r = by_id[task.task_id]
            out.write(json.dumps({"task_id": task.task_id, "agent_answer": r["answer"],
                                  "reasoning_trace": r["summary"]}, ensure_ascii=False) + "\n")
    return path


def print_summary(summary: dict) -> None:
    print("\n" + "=" * 60)
    print(f"Run {summary['run']}: {summary['finished']}/{summary['questions']} questions finished")
    print(f"  answered {summary['answered']}, no answer {summary['no_answer']} {summary['stop_reasons'] or ''}")
    print(f"  'Not Applicable' {summary['not_applicable']}, flagged {summary['flagged']}, "
          f"refused once {summary['refused_once']}")
    print(f"  cost ${summary['cost_usd']:.4f}, {summary['tokens']:,} tokens "
          f"({summary['cached_tokens']:,} cached), {summary['steps_mean']} steps per question")
    if "dev_correct" in summary:
        print(f"  dev score: wrong on {', '.join(summary['dev_wrong']) or 'none'}")
        print(*summary["dev_by_level"], sep="\n")


async def run_all(run_dir: Path, run: dict, tasks: list, runner: Runner, workers: int, cap: float) -> str:
    """Run every task without a result yet. Returns why it stopped: done, cap or interrupted."""
    results = read_results(run_dir)
    finished = {r["task_id"] for r in results}
    todo = [t for t in tasks if t.task_id not in finished]
    spent = sum(r["cost"] for r in results)
    lock = asyncio.Lock()
    queue: asyncio.Queue = asyncio.Queue()
    for task in todo:
        queue.put_nowait(task)
    reason = {"value": "done"}
    started = time.monotonic()
    count = {"n": len(results)}
    total = len(tasks)
    print(f"{len(todo)} of {total} questions to run, {workers} at a time; spent so far ${spent:.4f}, "
          f"cap ${cap:.2f}.\nTo continue after a stop: make dabstep-run RUN={rel(run_dir)}\n",
          flush=True)

    async def worker() -> None:
        nonlocal spent
        while True:
            async with lock:
                if spent >= cap:
                    reason["value"] = "cap"
                    return
                try:
                    task = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
            record = await runner.question(task)
            async with lock:
                with (run_dir / "results.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                spent += record["cost"]
                count["n"] += 1
                done_now = count["n"] - len(results)
                left = (time.monotonic() - started) / done_now * (total - count["n"]) / 60
                shown = record["answer"] if record["status"] == "answered" else f"(no answer: {record['stop_reason']})"
                print(f"[{count['n']:>3}/{total}] {record['task_id']:>5} {record['level']:<4} "
                      f"{shown[:40]:<40} {record['steps']:>2} steps {record['seconds']:>5.0f}s "
                      f"${record['cost']:.4f}  total ${spent:.4f}  ~{left:.0f} min left", flush=True)

    jobs = [asyncio.create_task(worker()) for _ in range(workers)]
    try:
        await asyncio.gather(*jobs)
    except asyncio.CancelledError:
        reason["value"] = "interrupted"
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
    return reason["value"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the data analyst over DABStep questions.")
    parser.add_argument("--split", choices=["dev", "default"], default="dev")
    parser.add_argument("--tag", default="v1", help="harness version, e.g. v1, v2")
    parser.add_argument("--tasks", help="comma-separated task ids (default: all in the split)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--model", default="gpt-6-luna", choices=sorted(PRICES))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--cap", type=float, default=CAP_USD, help="stop at this many dollars")
    parser.add_argument("--run", type=Path, help="continue the run in this folder")
    parser.add_argument("--allow-changed", action="store_true",
                        help="continue a run although the code or skills changed (recorded in run.json)")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from baseagent.core.llm import OpenAIClient

    if args.run:
        run_dir = args.run if args.run.is_absolute() else ROOT / args.run
        run = json.loads((run_dir / "run.json").read_text())
        if "conditions" in run:
            changes, unchecked = manifest.differences(run["conditions"], current_conditions(run["model"]))
        else:  # a run from before evals/manifest.py: only the commits were recorded
            changes = changed_since(run, git_commit(), skills_commit())
            unchecked = ["data, agent prompt, tools and settings (not recorded by this run)"]
        if unchecked:
            print("Not checked: " + "; ".join(unchecked))
        if changes and not args.allow_changed:
            print(f"Not continuing {run['name']}: what it runs on changed since it started ({'; '.join(changes)}).\n"
                  "Its answers would mix two versions. Start a new run, check out the run's commit, "
                  "or pass --allow-changed to continue anyway (the change is then recorded in run.json).")
            return 2
        if changes:
            run.setdefault("continued_on", []).append(
                {"at": datetime.now().isoformat(timespec="seconds"), "changes": changes})
            (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    else:
        name = f"{args.tag}-{args.split}-{datetime.now():%Y%m%d-%H%M}"
        run_dir = RUNS / name
        run_dir.mkdir(parents=True, exist_ok=False)
        lock = json.loads(dabstep.LOCK.read_text()) if dabstep.LOCK.exists() else {}
        run = {"name": name, "split": args.split, "tag": args.tag, "model": args.model,
               "tasks": args.tasks.split(",") if args.tasks else None, "limit": args.limit,
               "commit": git_commit(), "skills_commit": skills_commit(),
               "data_revision": lock.get("revision"),
               "conditions": current_conditions(args.model),
               "started": datetime.now().isoformat(timespec="seconds"),
               "question_seconds": QUESTION_SECONDS}
        (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    tasks = select(dabstep.load_tasks(run["split"]), run["tasks"], run["limit"])
    clients: list = []

    def make_llm():
        if not clients:
            clients.append(OpenAIClient())
        return clients[0]

    runner = Runner(run_dir, run["model"], make_llm)
    print(f"Run {run['name']} · {run['model']} · commit {run['commit']} · {len(tasks)} questions")
    try:
        reason = asyncio.run(run_all(run_dir, run, tasks, runner, args.workers, args.cap))
    except KeyboardInterrupt:
        reason = "interrupted"
    shutil.rmtree(run_dir / "ws", ignore_errors=True)  # per-question scratch folders
    results = read_results(run_dir)
    summary = summarize(run, tasks, results)
    summary["stopped"] = reason
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_summary(summary)
    if summary["finished"] == summary["questions"]:
        path = write_answers(run_dir, tasks, results)
        print(f"\nLeaderboard file: {rel(path)}")
        if run["split"] == "default":
            print(f"Check it: make dabstep-check ANSWERS={rel(path)}")
    else:
        why = {"cap": f"the ${args.cap:.2f} spend cap", "interrupted": "Ctrl+C"}.get(reason, reason)
        print(f"\nStopped by {why}. Continue: make dabstep-run RUN={rel(run_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
