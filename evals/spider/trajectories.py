"""Read a Spider round's trajectories: what the analyst did on each question, run by run.

    uv run python evals/spider/trajectories.py --round v1                    # every finished dev run of v1
    uv run python evals/spider/trajectories.py runs/spider/<a> runs/spider/<b> --out report.md

A round is the repeat runs of one version on dev (v1, v1r, v1c, v1d; or v2a ... v2d): see
``rounds.py``. A run's summary is the agent's own account; its log is what it did. This
report puts the evidence for every question that wasn't right in every run on one page:

* **Runs:** score, cost, steps, the code commit and model of each run.
* **Pass rate:** for each question, how many runs got it right. Questions right in no run
  come first (steady misses), then the flips (right in some runs).
* **Tools:** steps, ``describe_table`` / ``run_sql`` calls, failing queries, refusals.
* **Each question not right in every run:** the question, the gold table(s) with the columns
  the evaluator checks (``condition_cols``), and per run: verdict, tables described, failing
  queries, refusals, the submitted SQL, our table, and the agent's summary.

* **Health:** whether our own tools worked, over all the logs (``health.py``).

A held-out run is refused until the held-out set is spent (``held_out.json``): its trajectories
stay unread until the final result is recorded. The gold *tables* are shown (Spider2's ``evaluation_suite/gold/exec_result``,
the answers the evaluator compares with); the gold SQL is never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spider  # noqa: E402  (evals/spider/spider.py)

ROOT = HERE.parents[1]
RUNS = ROOT / "runs" / "spider"
SHOW_ROWS = 8
CELL = 32


# ---------------------------------------------------------------- reading a run

@dataclass
class Trajectory:
    """One question's last attempt, from ``logs/<id>.<n>.json``."""
    steps: int = 0
    tools: Counter = field(default_factory=Counter)
    described: list[str] = field(default_factory=list)
    query_errors: int = 0
    refusals: list[str] = field(default_factory=list)  # submit_sql refusals (the message)


def load_trajectory(path: Path) -> Trajectory:
    data = json.loads(path.read_text(encoding="utf-8"))
    t = Trajectory()
    for e in data.get("events", []):
        kind = e.get("type")
        if kind == "step_start":
            t.steps = max(t.steps, e.get("step", 0))
        elif kind == "tool_start":
            name = e.get("name", "")
            t.tools[name] += 1
            if name == "describe_table":
                try:
                    t.described.append(str(json.loads(e.get("arguments") or "{}").get("table", "?")))
                except json.JSONDecodeError:
                    t.described.append("?")
        elif kind == "tool_end" and e.get("is_error"):
            if e.get("name") == "run_sql":
                t.query_errors += 1
            elif e.get("name") == "submit_sql":
                t.refusals.append(" ".join(str(e.get("content", "")).split())[:160])
    return t


@dataclass
class Run:
    path: Path
    name: str
    tag: str
    split: str
    model: str
    code: str
    tasks: list | None
    results: dict[str, dict]
    scores: dict[str, int]
    finished: bool

    @property
    def score(self) -> int:
        return sum(self.scores.values())

    @property
    def cost(self) -> float:
        return sum(r.get("cost", 0) for r in self.results.values())

    def log(self, iid: str) -> Path | None:
        logs = sorted((self.path / "logs").glob(f"{iid}.*.json"))
        return logs[-1] if logs else None  # attempt 2 after an error

    def trajectory(self, iid: str) -> Trajectory | None:
        path = self.log(iid)
        return load_trajectory(path) if path else None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_run(path: Path) -> Run:
    meta = json.loads((path / "run.json").read_text())
    summary = json.loads((path / "summary.json").read_text()) if (path / "summary.json").exists() else {}
    results = {r["instance_id"]: r for r in read_jsonl(path / "results.jsonl")}
    scores = {s["instance_id"]: int(s["score"]) for s in read_jsonl(path / "scores.jsonl")}
    finished = bool(summary) and summary.get("finished") == summary.get("questions") and bool(scores)
    return Run(path=path, name=meta["name"], tag=meta["tag"], split=meta["split"], model=meta["model"],
               code=str(meta.get("conditions", {}).get("code", "?")), tasks=meta.get("tasks") or None,
               results=results, scores=scores, finished=finished)


def may_read(runs: list[Run]) -> None:
    """Refuse held-out runs until the held-out set is spent, and a mix of dev and held-out."""
    held = [r.name for r in runs if r.split != "dev"]
    if held and not spider.held_out_spent():
        raise SystemExit(f"Refused: {', '.join(held)} {'is' if len(held) == 1 else 'are'} not dev. Held-out "
                         "trajectories stay unread until the final result is recorded and "
                         "evals/spider/held_out.json says the set is spent.")
    if held and len(held) < len(runs):
        raise SystemExit("Refused: dev and held-out runs in one report.")


# ---------------------------------------------------------------- gold (dev tables only)

def gold_tables(iid: str, spider2: Path) -> list[Path]:
    """The accepted gold result tables: ``<id>.csv`` or ``<id>_a.csv``, ``<id>_b.csv`` ..."""
    folder = spider2 / spider.GOLD / "exec_result"
    return sorted([*folder.glob(f"{iid}.csv"), *folder.glob(f"{iid}_?.csv")])


def gold_rules(spider2: Path) -> dict[str, dict]:
    """instance_id -> condition_cols and ignore_order, from spider2lite_eval.jsonl."""
    rows = read_jsonl(spider2 / spider.GOLD / "spider2lite_eval.jsonl")
    return {r["instance_id"]: r for r in rows}


def condition_cols(rule: dict, k: int, variants: int) -> set[int]:
    """The gold columns the evaluator compares for gold table ``k`` of ``variants``, read the way
    Spider2's evaluate.py reads ``condition_cols``: empty means all columns; a list of lists
    has one list per gold table (``local002``: ``[[1], [0], [0]]``); a flat list applies to
    every gold table."""
    cols = rule.get("condition_cols")
    if cols in (None, [], [[]], [None]):
        return set()
    if all(isinstance(c, list) for c in cols):
        return set(cols[k]) if k < len(cols) and cols[k] else set()
    return {c for c in cols if isinstance(c, int)}


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        rows = list(csv.reader(handle))
    return (rows[0], rows[1:]) if rows else ([], [])


def cell(value: str) -> str:
    value = value.replace("|", "\\|").replace("\n", " ")
    return value if len(value) <= CELL else value[:CELL - 1] + "…"


def table_md(columns: list[str], rows: list[list[str]], mark: set[int] = frozenset()) -> list[str]:
    if not columns:
        return ["(empty file)"]
    head = [f"**{cell(c)}**" if i in mark else cell(c) for i, c in enumerate(columns)]
    out = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(columns)]
    for row in rows[:SHOW_ROWS]:
        out.append("| " + " | ".join(cell(v) for v in row) + " |")
    if len(rows) > SHOW_ROWS:
        out.append(f"\n… {len(rows) - SHOW_ROWS} more rows ({len(rows)} in all)")
    return out


# ---------------------------------------------------------------- the report

def pass_rates(runs: list[Run], ids: list[str]) -> dict[str, int]:
    return {i: sum(r.scores.get(i, 0) for r in runs) for i in ids}


def question_ids(runs: list[Run]) -> list[str]:
    ids: set[str] = set()
    for r in runs:
        ids |= set(r.scores) | set(r.results)
    return sorted(ids)


def runs_section(runs: list[Run]) -> list[str]:
    out = ["## Runs", "", "| Run | Model | Code | Score | Cost | Steps / question |", "| --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        steps = [x.get("steps", 0) for x in r.results.values()]
        mean = sum(steps) / len(steps) if steps else 0
        note = "" if r.finished else " (not finished)"
        out.append(f"| {r.name}{note} | {r.model} | {r.code} | {r.score}/{len(r.scores) or len(r.results)} "
                   f"| ${r.cost:.4f} | {mean:.1f} |")
    codes = {r.code for r in runs}
    if len(codes) > 1:
        out += ["", f"**Warning:** the runs are on different code ({', '.join(sorted(codes))}): "
                "not one version's repeat runs."]
    return out + [""]


def rate_section(runs: list[Run], rates: dict[str, int], dbs: dict[str, str]) -> list[str]:
    n = len(runs)
    out = ["## Pass rate", ""]
    counts = Counter(rates.values())
    out.append(" · ".join(f"{k}/{n} right: {counts.get(k, 0)}" for k in range(n, -1, -1)))
    out.append("")
    steady = [i for i, k in rates.items() if k == 0]
    flips = sorted((i for i, k in rates.items() if 0 < k < n), key=lambda i: rates[i])
    out.append(f"- **Steady misses** (0/{n}): " + (", ".join(f"{i} ({dbs.get(i, '?')})" for i in steady) or "none"))
    out.append("- **Flips:** " + (", ".join(f"{i} {rates[i]}/{n}" for i in flips) or "none"))
    mean = sum(r.score for r in runs) / n if n else 0
    out += [f"- Mean score {mean:.1f} of {len(rates)}; right in every run: {counts.get(n, 0)}; "
            f"right in at least one: {len(rates) - counts.get(0, 0)}", ""]
    return out


def tools_section(runs: list[Run], ids: list[str]) -> list[str]:
    tools: Counter = Counter()
    errors = refused = with_errors = logs = 0
    for r in runs:
        for i in ids:
            t = r.trajectory(i)
            if not t:
                continue
            logs += 1
            tools.update(t.tools)
            errors += t.query_errors
            with_errors += bool(t.query_errors)
            refused += bool(t.refusals)
    if not logs:
        return ["## Tools", "", "No logs found.", ""]
    per = {k: v / logs for k, v in tools.items()}
    means = ", ".join(f"{k} {v:.1f}" for k, v in sorted(per.items()))
    return ["## Tools", "",
            f"Per question (mean over {logs} logs): {means}",
            f"Failing `run_sql` queries: {errors} in {with_errors} questions. "
            f"Questions with a `submit_sql` refusal: {refused}.", ""]


def question_section(iid: str, runs: list[Run], rate: int, example: dict, rule: dict,
                     spider2: Path) -> list[str]:
    n = len(runs)
    knowledge = example.get("external_knowledge")
    head = f"### {iid} · {example.get('db', '?')} · {rate}/{n} right"
    if knowledge:
        head += f" · external knowledge: {knowledge}"
    out = [head, "",
           "> " + " ".join(str(example.get("question", "")).split()), ""]
    out.append(f"**Gold** (the evaluator checks the bold columns: each must match some column of ours, "
               f"by values, not by name; ignore_order {rule.get('ignore_order', '?')}; "
               "any one gold table matching is right):")
    tables = gold_tables(iid, spider2)
    if not tables:
        out += ["", "(no gold table found)"]
    for k, path in enumerate(tables):
        columns, rows = read_table(path)
        cols = condition_cols(rule, k, len(tables))
        checked = f"checks columns {sorted(cols)}" if cols else "checks all columns"
        out += ["", f"`{path.name}`: {len(rows)} rows × {len(columns)} columns, {checked}", ""]
        out += table_md(columns, rows, cols)
    for r in runs:
        res = r.results.get(iid, {})
        verdict = "right" if r.scores.get(iid) else "wrong"
        t = r.trajectory(iid)
        line = f"**{r.name}: {verdict}**, {res.get('steps', '?')} steps, {res.get('rows', '?')} rows"
        if res.get("flags"):
            line += f", flags: {'; '.join(res['flags'])}"
        out += ["", line]
        if res.get("status") != "answered":
            out.append(f"- No answer: {res.get('stop_reason')} {res.get('error') or ''}".rstrip())
        if t:
            out.append(f"- Described: {', '.join(t.described) or 'none'}; `run_sql` calls "
                       f"{t.tools.get('run_sql', 0)}, failing {t.query_errors}")
            for msg in t.refusals:
                out.append(f"- Refused: {msg}")
        if res.get("summary"):
            out.append(f"- Its summary: {' '.join(res['summary'].split())}")
        if res.get("sql"):
            out += ["", "```sql", res["sql"].strip(), "```"]
        ours = r.path / "exec_result" / f"{iid}.csv"
        if ours.exists():
            columns, rows = read_table(ours)
            out += ["", f"Ours: {len(rows)} rows × {len(columns)} columns", ""] + table_md(columns, rows)
    return out + [""]


def report(runs: list[Run], spider2: Path) -> str:
    import health  # noqa: PLC0415  (evals/spider/health.py, which reads runs through this module)
    may_read(runs)
    ids = question_ids(runs)
    examples = {e["instance_id"]: e for e in spider.load_examples(spider2)}
    dbs = {i: examples.get(i, {}).get("db", "?") for i in ids}
    rates = pass_rates(runs, ids)
    rules = gold_rules(spider2)
    n = len(runs)
    title = runs[0].tag if len({r.tag for r in runs}) == 1 else ", ".join(r.tag for r in runs)
    out = [f"# Spider trajectories: {title} ({n} {runs[0].split.replace('_', '-')} run{'s' if n != 1 else ''})", ""]
    out += health.section(health.health(runs))
    out += runs_section(runs) + rate_section(runs, rates, dbs) + tools_section(runs, ids)
    out += ["## Questions not right in every run", ""]
    todo = sorted((i for i in ids if rates[i] < n), key=lambda i: (rates[i], i))
    if not todo:
        out.append("None.")
    for i in todo:
        out += question_section(i, runs, rates[i], examples.get(i, {}), rules.get(i, {}), spider2)
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spider trajectories, one page per round.")
    parser.add_argument("runs", nargs="*", type=Path, help="run folders (or use --round)")
    parser.add_argument("--round", help="a round's name: every finished dev run tagged NAME, NAMEr, NAMEa ...")
    parser.add_argument("--held-out", action="store_true", help="the round's held-out runs, once held-out is spent")
    parser.add_argument("--out", type=Path, help="also write the report here")
    args = parser.parse_args(argv)
    if args.round:
        import rounds  # noqa: PLC0415  (evals/spider/rounds.py)
        split = "held_out" if args.held_out else "dev"
        paths = rounds.find_round(args.round, split=split)
        if not paths:
            print(f"No finished {split} run of round {args.round} in {RUNS}.")
            return 1
    else:
        paths = args.runs
    if not paths:
        parser.error("give run folders or --round")
    text = report([load_run(p) for p in paths], spider.SPIDER2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
