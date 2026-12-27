"""Run the data analyst over Spider 2.0-Lite's SQLite questions unattended, then score them.

    uv run python evals/spider/run.py --split dev --tag v1          # the 45 dev questions
    uv run python evals/spider/run.py --split held_out --tag v1     # the 90 held-out questions
    uv run python evals/spider/run.py --run runs/spider/<run>       # resume (or re-score) a run

Each question gets a fresh ``AnalystAgent`` with the "sql" tool set (``describe_table``,
``profile_column``, ``run_sql``, ``submit_sql``) on its database, read-only, and the knowledge
skills of the ``sql`` area only (``SETTINGS``; v1 ran with skills off). The message is the question, plus its external-knowledge document when it
has one, as the benchmark gives it. The agent never gets a path: no file tools, no Python,
and the connection refuses ATTACH, so it can't reach the gold results or another database.

Written as it goes, in ``runs/spider/<tag>-<split>-<time>/``:

* ``run.json``            split, tag, model, settings, and the conditions ``--run`` checks
                          (evals/manifest.py: code, skills, data, agent prompt, tools, settings)
* ``results.jsonl``       one line per finished question: SQL, summary, status, flags, rows,
                          refusals, steps, tokens, cost, seconds
* ``logs/<id>.<n>.json``  the agent's full log per question (attempt 2 after an error)
* ``sql/<id>.sql``        each submitted query
* ``exec_result/<id>.csv`` its full result, run again by the runner the way the official
                          evaluator reads a query (``pd.read_sql_query``)
* ``scores.jsonl``        the official evaluator's verdict per question (0 or 1)
* ``summary.json``        the totals, also printed

Scoring uses Spider2's own ``evaluate.py`` in ``--mode exec_result`` on those CSVs: its table
comparison (numbers within 0.01, the question's ``condition_cols`` and ``ignore_order``). We
run the SQL ourselves because its ``--mode sql`` looks for the databases under
``resource/databases/`` while its README puts them in ``spider2-localdb/``. A question
without an answer has no CSV and counts as wrong.

Held-out runs print totals only, and their logs are not read until the final write-up.
The run refuses to start when the data differs from ``evals/spider/data.lock.json``
(``--unlocked`` to try the runner on unlocked data: recorded in run.json, not for a
measured run). Spend cap and Ctrl+C stop cleanly, as in the DABStep runner.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import manifest  # noqa: E402  (evals/manifest.py)
import spider  # noqa: E402  (evals/spider/spider.py)
from pricing import PRICES, cost_of  # noqa: E402  (evals/pricing.py)

ROOT = HERE.parents[1]
RUNS = ROOT / "runs" / "spider"
SPLITS = {"dev": "dev", "held_out": "held_out"}

# The agent: SQL tools, and since v2 the knowledge skills of the "sql" area only (the DABStep
# skills are fee rules; they stay off). v1 ran with {"tools": "sql", "use_skills": False}.
# Recorded in run.json through the manifest.
SETTINGS = {"tools": "sql", "use_skills": True, "skill_areas": ["sql"]}
QUESTION_SECONDS = 600
WORKERS = 3
CAP_USD = 5.0
RESULT_SECONDS = 120  # running a submitted query again for its full CSV
EVALUATOR_SECONDS = 600


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


@dataclass
class Example:
    instance_id: str
    db: str
    question: str
    external_knowledge: str | None = None


def load_examples(split: str, spider2: Path) -> list[Example]:
    ids = spider.load_split()[split]["questions"]
    by_id = {e["instance_id"]: e for e in spider.load_examples(spider2)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"Not in the Spider2 question list: {', '.join(missing)}")
    return [Example(i, by_id[i]["db"], by_id[i]["question"], by_id[i].get("external_knowledge"))
            for i in ids]


def message_for(example: Example, spider2: Path) -> str:
    from baseagent.agents.analyst.sql import KNOWLEDGE_MARK

    text = example.question.strip()
    if example.external_knowledge:
        doc = spider.knowledge_text(example.external_knowledge, spider2).strip()
        text += f"{KNOWLEDGE_MARK}{example.external_knowledge}):\n\n{doc}"  # the agent cuts here
    return text


def database_for(example: Example, spider2: Path):
    from baseagent.agents.analyst.sql import Database

    paths = spider.database_paths(spider2)
    k = spider.key(example.db)
    if k not in paths:
        raise FileNotFoundError(f"no .sqlite file for {example.db} in {spider2 / spider.DATABASES}")
    return Database(name=example.db, path=paths[k], schema_dir=spider.schema_dirs(spider2).get(k))


# ---------------------------------------------------------------- one question

@dataclass
class Runner:
    run_dir: Path
    model: str
    make_llm: object  # () -> LLMClient
    spider2: Path
    settings: dict = field(default_factory=lambda: dict(SETTINGS))
    seconds: float = QUESTION_SECONDS
    sql_backend: str = "direct"  # or "mcp": the tools go through the SQLite MCP server

    async def attempt(self, example: Example, attempt: int) -> dict:
        from baseagent.agents.analyst import AnalystAgent
        from baseagent.core.workspace import Workspace

        workspace = Workspace(self.run_dir / "ws" / example.instance_id)
        agent = AnalystAgent(self.make_llm(), AnalystAgent.make_settings(model=self.model, **self.settings),
                             log_dir=self.run_dir / "logs", session_id=f"{example.instance_id}.{attempt}",
                             workspace=workspace)
        started = time.monotonic()
        stop_reason, error = "final", None
        try:
            database = database_for(example, self.spider2)
            if self.sql_backend == "mcp":
                from baseagent.agents.analyst.sql_mcp import McpDatabase

                database = await McpDatabase(database).connect()  # agent.close() stops it
            agent.use_database(database)
            result = await asyncio.wait_for(agent.run(message_for(example, self.spider2)), self.seconds)
            stop_reason = result.stop_reason
            if result.stop_reason == "error":
                error = result.final_text
        except asyncio.TimeoutError:
            stop_reason, error = "time_limit", f"no answer after {self.seconds:g} s"
            agent.save_log()
        finally:
            await agent.close()
            shutil.rmtree(workspace.root, ignore_errors=True)
        steps = sum(1 for event in agent.transcript if event.get("type") == "step_start")
        return {
            "stop_reason": stop_reason, "steps": steps, "error": error,
            "submission": agent.state.get("submission"),
            "described": len(set(agent.state.get("described", []))),
            "queries": len(agent.state.get("queries", [])),
            "usage": agent.total_usage.model_dump(), "seconds": round(time.monotonic() - started, 1),
        }

    async def question(self, example: Example) -> dict:
        """One question, with one retry after an error (not after a step or time limit)."""
        first = await self.attempt(example, 1)
        attempts = [first]
        if first["submission"] is None and first["stop_reason"] == "error":
            attempts.append(await self.attempt(example, 2))
        last = attempts[-1]
        usage: dict = {}
        for a in attempts:
            for k, value in a["usage"].items():
                usage[k] = usage.get(k, 0) + value
        sub = last["submission"]
        return {
            "instance_id": example.instance_id, "db": example.db,
            "external_knowledge": bool(example.external_knowledge),
            "status": "answered" if sub else "no_answer",
            "sql": sub["sql"] if sub else "", "summary": sub["summary"] if sub else "",
            "rows": sub["rows"] if sub else None, "flags": sub["flags"] if sub else [],
            "refusals": sub["refusals"] if sub else None,
            "other_reading": sub.get("other_reading") if sub else None,
            "notes": sub.get("notes") if sub else None,
            "sql_errors": sub["sql_errors"] if sub else None,
            "tables_described": last["described"], "queries": last["queries"],
            "stop_reason": last["stop_reason"], "error": last["error"],
            "attempts": len(attempts), "steps": sum(a["steps"] for a in attempts),
            "usage": usage, "cost": round(cost_of(usage, self.model), 6),
            "seconds": round(sum(a["seconds"] for a in attempts), 1),
        }


# ---------------------------------------------------------------- scoring

def write_predictions(run_dir: Path, examples: list[Example], results: list[dict], spider2: Path) -> dict[str, str]:
    """``sql/<id>.sql`` and ``exec_result/<id>.csv`` for every answered question. Returns the
    questions whose query failed when run again (they get no CSV: scored wrong)."""
    from baseagent.agents.analyst.sql import result_frame

    by_id = {r["instance_id"]: r for r in results}
    (run_dir / "sql").mkdir(exist_ok=True)
    out = run_dir / "exec_result"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    failed: dict[str, str] = {}
    for example in examples:
        r = by_id.get(example.instance_id)
        if not r or r["status"] != "answered":
            continue
        (run_dir / "sql" / f"{example.instance_id}.sql").write_text(r["sql"] + "\n", encoding="utf-8")
        try:
            frame = result_frame(database_for(example, spider2).path, r["sql"], RESULT_SECONDS)
        except Exception as exc:  # noqa: BLE001  any failure means no scorable result
            failed[example.instance_id] = str(exc)
            continue
        frame.to_csv(out / f"{example.instance_id}.csv", index=False)
    return failed


STUB = {  # Spider2's evaluate.py imports BigQuery at the top; the SQLite part never calls it
    "google/__init__.py": "",
    "google/cloud/__init__.py": "",
    "google/cloud/bigquery.py": "Client = None  # stub: BigQuery is not used for local (SQLite) examples\n",
}


def official_scores(pred_dir: Path, spider2: Path, log_path: Path) -> dict[str, int]:
    """Run Spider2's evaluate.py (``--mode exec_result``) on ``pred_dir``; returns 0/1 per CSV.

    It reads the gold from Spider2's own folder; nothing of it is copied here. It writes
    ``log.txt`` in its working directory (a temporary one; kept as ``log_path``) and the
    ids it got right in ``<pred_dir>-ids.csv``.
    """
    evaluator = spider2 / spider.EVALUATOR
    gold = spider2 / spider.GOLD
    if not evaluator.is_file() or not gold.is_dir():
        raise FileNotFoundError(f"Spider2's evaluator or gold folder is missing under {spider2}")
    predicted = sorted(p.stem for p in pred_dir.glob("*.csv"))
    if not predicted:
        return {}
    ids_file = pred_dir.parent / f"{pred_dir.name}-ids.csv"
    ids_file.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="spider-eval-") as tmp:
        work = Path(tmp)
        for name, text in STUB.items():
            (work / "stub" / name).parent.mkdir(parents=True, exist_ok=True)
            (work / "stub" / name).write_text(text)
        env = {**os.environ, "PYTHONPATH": str(work / "stub")}
        proc = subprocess.run(
            [sys.executable, str(evaluator), "--mode", "exec_result", "--result_dir", str(pred_dir),
             "--gold_dir", str(gold), "--max_workers", "4", "--temp_dir", str(work / "temp")],
            cwd=work, env=env, capture_output=True, text=True, timeout=EVALUATOR_SECONDS)
        log = work / "log.txt"
        log_path.write_text((log.read_text() if log.exists() else "") + proc.stdout + proc.stderr)
    if proc.returncode != 0 or not ids_file.exists():
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
        raise RuntimeError(f"Spider2's evaluate.py failed (exit {proc.returncode}):\n{tail}")
    with ids_file.open(newline="") as handle:
        correct = {row["instance_id"].removeprefix("sf_") for row in csv.DictReader(handle)}
    return {i: int(i in correct) for i in predicted}


def score_run(run_dir: Path, examples: list[Example], results: list[dict], spider2: Path) -> dict:
    """Predictions, official scores, ``scores.jsonl``. Every question of the split gets a line:
    no answer, or an answer whose query failed when run again, scores 0."""
    failed = write_predictions(run_dir, examples, results, spider2)
    verdicts = official_scores(run_dir / "exec_result", spider2, run_dir / "evaluator.log")
    by_id = {r["instance_id"]: r for r in results}
    lines = []
    for example in examples:
        r = by_id.get(example.instance_id)
        if r is None:
            continue  # not run yet
        reason = (None if example.instance_id in verdicts else
                  "no answer" if r["status"] != "answered" else
                  f"query failed when run again: {failed.get(example.instance_id, 'unknown')}")
        lines.append({"instance_id": example.instance_id, "db": example.db,
                      "score": verdicts.get(example.instance_id, 0), "unscored": reason})
    with (run_dir / "scores.jsonl").open("w", encoding="utf-8") as out:
        for line in lines:
            out.write(json.dumps(line) + "\n")
    return {line["instance_id"]: line["score"] for line in lines}


# ---------------------------------------------------------------- the run

def read_results(run_dir: Path) -> list[dict]:
    path = run_dir / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select(examples: list[Example], ids: list[str] | None, limit: int | None) -> list[Example]:
    if ids:
        known = {e.instance_id: e for e in examples}
        missing = [i for i in ids if i not in known]
        if missing:
            raise ValueError(f"not in the split: {', '.join(missing)}")
        examples = [known[i] for i in ids]
    return examples[:limit] if limit else examples


def summarize(run: dict, examples: list[Example], results: list[dict], scores: dict[str, int] | None) -> dict:
    by_id = {r["instance_id"]: r for r in results}
    done = [by_id[e.instance_id] for e in examples if e.instance_id in by_id]
    summary = {
        "run": run["name"], "split": run["split"], "tag": run["tag"], "model": run["model"],
        "questions": len(examples), "finished": len(done),
        "answered": sum(r["status"] == "answered" for r in done),
        "no_answer": sum(r["status"] == "no_answer" for r in done),
        "flagged": sum(bool(r["flags"]) for r in done),
        "refused_once": sum(bool(r["refusals"]) for r in done),
        "with_sql_errors": sum(bool(r["sql_errors"]) for r in done),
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
    if scores is not None:
        summary["correct"] = sum(scores.values())
        summary["score"] = round(summary["correct"] / len(examples), 4) if examples else 0.0
        knowledge = [e.instance_id for e in examples if e.external_knowledge and e.instance_id in scores]
        summary["correct_with_external_knowledge"] = f"{sum(scores[i] for i in knowledge)}/{len(knowledge)}"
        if run["split"] == "dev":  # held out: totals only
            summary["wrong"] = sorted(i for i, s in scores.items() if not s)
            per_db: dict[str, list[int]] = {}
            for e in examples:
                if e.instance_id in scores:
                    per_db.setdefault(e.db, []).append(scores[e.instance_id])
            summary["by_database"] = {db: f"{sum(v)}/{len(v)}" for db, v in sorted(per_db.items())}
    return summary


def print_summary(summary: dict) -> None:
    print("\n" + "=" * 60)
    print(f"Run {summary['run']}: {summary['finished']}/{summary['questions']} questions finished")
    print(f"  answered {summary['answered']}, no answer {summary['no_answer']} {summary['stop_reasons'] or ''}")
    print(f"  flagged {summary['flagged']}, refused once {summary['refused_once']}, "
          f"had a failing submission {summary['with_sql_errors']}")
    print(f"  cost ${summary['cost_usd']:.4f}, {summary['tokens']:,} tokens "
          f"({summary['cached_tokens']:,} cached), {summary['steps_mean']} steps per question")
    if "correct" in summary:
        print(f"  score: {summary['correct']}/{summary['questions']} = {summary['score']:.1%} "
              f"(with external knowledge: {summary['correct_with_external_knowledge']})")
    if "wrong" in summary:
        print(f"  wrong: {', '.join(summary['wrong']) or 'none'}")
        for db, value in summary["by_database"].items():
            print(f"    {db:<24} {value}")


async def run_all(run_dir: Path, examples: list[Example], runner: Runner, workers: int, cap: float,
                  show: bool = True) -> str:
    """Run every question without a result yet. Returns why it stopped: done, cap or interrupted.
    ``show=False`` (held out) prints progress without the queries."""
    results = read_results(run_dir)
    finished = {r["instance_id"] for r in results}
    todo = [e for e in examples if e.instance_id not in finished]
    spent = sum(r["cost"] for r in results)
    lock = asyncio.Lock()
    queue: asyncio.Queue = asyncio.Queue()
    for example in todo:
        queue.put_nowait(example)
    reason = {"value": "done"}
    started = time.monotonic()
    count = {"n": len(results)}
    total = len(examples)
    print(f"{len(todo)} of {total} questions to run, {workers} at a time; spent so far ${spent:.4f}, "
          f"cap ${cap:.2f}.\nTo continue after a stop: make spider-run RUN={rel(run_dir)}\n", flush=True)

    async def worker() -> None:
        nonlocal spent
        while True:
            async with lock:
                if spent >= cap:
                    reason["value"] = "cap"
                    return
                try:
                    example = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
            record = await runner.question(example)
            async with lock:
                with (run_dir / "results.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                spent += record["cost"]
                count["n"] += 1
                done_now = count["n"] - len(results)
                left = (time.monotonic() - started) / done_now * (total - count["n"]) / 60
                if record["status"] != "answered":
                    shown = f"(no answer: {record['stop_reason']})"
                elif show:
                    shown = " ".join(record["sql"].split())
                else:
                    shown = f"answered, {record['rows']} rows"
                print(f"[{count['n']:>3}/{total}] {record['instance_id']:>8} {shown[:48]:<48} "
                      f"{record['steps']:>2} steps {record['seconds']:>5.0f}s ${record['cost']:.4f}  "
                      f"total ${spent:.4f}  ~{left:.0f} min left", flush=True)

    jobs = [asyncio.create_task(worker()) for _ in range(workers)]
    try:
        await asyncio.gather(*jobs)
    except asyncio.CancelledError:
        reason["value"] = "interrupted"
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
    return reason["value"]


def skill_problems(settings: dict, root: Path = ROOT) -> list[str]:
    """Skill areas the settings ask for that aren't checked out: the agent would skip them
    silently (the knowledge folder is optional), so a measured run refuses to start."""
    if not settings.get("use_skills"):
        return []
    base = root / "knowledge" / "skills"
    return [f"knowledge/skills/{area} has no skills (git submodule update --init knowledge)"
            for area in settings.get("skill_areas") or []
            if not any((base / area).glob("*/SKILL.md"))]


def current_conditions(model: str, spider2: Path, settings: dict | None = None) -> dict:
    """What a run on this checkout runs on: code, skills, the locked data's contents, and the
    analyst's prompt (the SQL prompt's template: each database's table list is data, covered
    by the data hash), tools and settings."""
    from baseagent.agents.analyst import AnalystAgent

    agent = asyncio.run(manifest.fingerprint_of(
        AnalystAgent, AnalystAgent.make_settings(model=model, **(settings or SETTINGS))))
    return manifest.conditions(ROOT, spider.data_digest(spider2), agent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the data analyst over Spider 2.0-Lite (SQLite).")
    parser.add_argument("--split", choices=sorted(SPLITS), default="dev")
    parser.add_argument("--tag", default="v1", help="harness version, e.g. v1, v1r (a repeat run)")
    parser.add_argument("--tasks", help="comma-separated instance ids (default: all in the split)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--model", default="gpt-6-luna", choices=sorted(PRICES))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--cap", type=float, default=CAP_USD, help="stop at this many dollars")
    parser.add_argument("--run", type=Path, help="continue (or re-score) the run in this folder")
    parser.add_argument("--allow-changed", action="store_true",
                        help="continue a run although what it runs on changed (recorded in run.json)")
    parser.add_argument("--unlocked", action="store_true",
                        help="start although the data doesn't match data.lock.json (recorded; not for measured runs)")
    parser.add_argument("--mcp", action="store_true",
                        help="the SQL tools go through the SQLite MCP server (baseagent.mcp_servers.sqlite)")
    args = parser.parse_args(argv)
    spider2 = spider.SPIDER2

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from baseagent.core.llm import OpenAIClient

    if args.run:
        run_dir = args.run if args.run.is_absolute() else ROOT / args.run
        run = json.loads((run_dir / "run.json").read_text())
        changes, unchecked = manifest.differences(run["conditions"], current_conditions(run["model"], spider2))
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
        missing = skill_problems(SETTINGS)
        if missing:
            print("Not starting: " + "; ".join(missing))
            return 2
        problems = spider.verify(spider2)
        if problems and not args.unlocked:
            print("The data doesn't match evals/spider/data.lock.json:\n  " + "\n  ".join(problems[:10]) +
                  "\nFix it (make spider-check), or pass --unlocked to try the runner anyway.")
            return 2
        name = f"{args.tag}-{args.split}-{datetime.now():%Y%m%d-%H%M}"
        run_dir = RUNS / name
        run_dir.mkdir(parents=True, exist_ok=False)
        run = {"name": name, "split": args.split, "tag": args.tag, "model": args.model,
               "tasks": args.tasks.split(",") if args.tasks else None, "limit": args.limit,
               "settings": SETTINGS, "sql_backend": "mcp" if args.mcp else "direct",
               "unlocked": bool(problems), "data_problems": problems[:20],
               "conditions": current_conditions(args.model, spider2),
               "started": datetime.now().isoformat(timespec="seconds"),
               "question_seconds": QUESTION_SECONDS}
        (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    examples = select(load_examples(run["split"], spider2), run["tasks"], run["limit"])
    clients: list = []

    def make_llm():
        if not clients:
            clients.append(OpenAIClient())
        return clients[0]

    backend = run.get("sql_backend", "direct")  # runs before the MCP round were direct
    runner = Runner(run_dir, run["model"], make_llm, spider2, settings=dict(run.get("settings", SETTINGS)),
                    sql_backend=backend)
    via = " · via MCP" if backend == "mcp" else ""
    print(f"Run {run['name']} · {run['model']} · code {run['conditions']['code']}{via} · {len(examples)} questions")
    try:
        reason = asyncio.run(run_all(run_dir, examples, runner, args.workers, args.cap,
                                     show=run["split"] == "dev"))
    except KeyboardInterrupt:
        reason = "interrupted"
    shutil.rmtree(run_dir / "ws", ignore_errors=True)
    results = read_results(run_dir)
    scores = None
    try:
        scores = score_run(run_dir, examples, results, spider2)
    except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"\nNot scored: {exc}")
    summary = summarize(run, examples, results, scores)
    summary["stopped"] = reason
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_summary(summary)
    if summary["finished"] < summary["questions"]:
        why = {"cap": f"the ${args.cap:.2f} spend cap", "interrupted": "Ctrl+C"}.get(reason, reason)
        print(f"\nStopped by {why}. Continue: make spider-run RUN={rel(run_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
