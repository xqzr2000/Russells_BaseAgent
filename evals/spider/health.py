"""Did our own tools work? A health summary over *every* log of a round.

    uv run python evals/spider/health.py v4                # a dev round
    uv run python evals/spider/health.py final --held-out  # held-out: counts only until it is spent

The trajectory report shows the questions that weren't right in every run, so a failure of our own
on the other questions goes unseen. This reads all the logs and keeps two things apart:

* **Our side:** the database server or a tool failed, a tool timed out, the read-only guard refused
  a query, a check broke, a question was refused more than once, no answer, a log is missing. Any
  of these is worth a look before the score is read.
* **The model's side:** failing or too slow queries, wrong table or column names. Normal work.

It also counts what each ``submit_sql`` check did (same query sent again, or changed) and which
skills were opened. In Spider's final held-out run the column check failed on one database and
refused every answer there; here that is 140 server failures at the top of the page.

For held-out runs that aren't spent (``held_out.json``) it prints counts only: no question, no
query, no right or wrong.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spider  # noqa: E402
import trajectories as traj  # noqa: E402

# Errors of our side, by the message the agent got. The rest is the model's own work.
OURS = [
    ("the database server failed", re.compile(r"The database server (failed|is not connected)")),
    ("a tool timed out", re.compile(r"^`\w+` timed out")),
    ("the read-only guard refused a query",
     re.compile(r"not allowed: the database is read-only|vtable constructor failed")),
    # An exception no tool turned into a message ("OperationalError: ..."); "Error: ..." is run_sql's own.
    ("a tool crashed", re.compile(r"^[A-Za-z_.]+(Error|Exception|Warning): ")),
]
MODELS = [
    ("query stopped at the time limit", re.compile(r"the query was stopped after")),
    ("submitted query failed", re.compile(r"^Answer not accepted: the query failed")),
    ("no such table or column", re.compile(r"^No (table|column) ")),
    ("bad arguments", re.compile(r"^Invalid arguments|^Give a summary|^sql is empty")),
]
# What a submit_sql refusal asked about (one refusal may give several reasons).
CHECKS = [
    ("no rows", re.compile(r"the query returns no rows")),
    ("many rows", re.compile(r"the query returns (more than )?[\d,]+ rows")),
    ("current date", re.compile(r"the real current date")),
    ("column check", re.compile(r"the question (names|says) ")),
    ("mixed units", re.compile(r" mixes units \(")),
    ("unused join", re.compile(r"gives no column the query uses")),  # v5 only: a note since then
    ("spellings", re.compile(r"the query counts the spellings of ")),
]


@dataclass
class Health:
    logs: int = 0
    ours: Counter = field(default_factory=Counter)
    where: dict[str, set[str]] = field(default_factory=dict)  # our problem -> the questions it hit
    models: Counter = field(default_factory=Counter)
    checks: dict[str, Counter] = field(default_factory=dict)  # check -> same / changed / right / wrong
    skills: Counter = field(default_factory=Counter)  # skill -> logs that opened it
    no_skill: int = 0

    def problem(self, what: str, iid: str) -> None:
        self.ours[what] += 1
        self.where.setdefault(what, set()).add(iid)


def kind(name: str, content: str) -> tuple[str, str]:
    """("ours" | "model", what) for a failed tool call's message."""
    text = content.removeprefix("Error: ")
    for side, table in (("ours", OURS), ("model", MODELS)):
        for what, pattern in table:
            if pattern.search(text):
                return side, what
    return "model", f"other `{name}` errors"


def one_query(sql: str) -> str:
    return " ".join(sql.split()).rstrip("; ").lower()


def read_log(h: Health, iid: str, path: Path, right: bool) -> None:
    h.logs += 1
    submits: list[str] = []
    asked: list[tuple[int, str]] = []  # (which submit, the refusal's message)
    opened: set[str] = set()
    for e in json.loads(path.read_text(encoding="utf-8")).get("events", []):
        name = e.get("name", "")
        if e.get("type") == "tool_start":
            try:
                args = json.loads(e.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "submit_sql":
                submits.append(one_query(str(args.get("sql", ""))))
            elif name == "invoke_skill":
                opened.add(str(args.get("name", "?")))
        elif e.get("type") == "tool_end" and e.get("is_error"):
            content = str(e.get("content", ""))
            if name == "submit_sql" and "Answer not accepted yet" in content:
                asked.append((len(submits), content))
                continue
            side, what = kind(name, content)
            if side == "ours":
                h.problem(what, iid)
            else:
                h.models[what] += 1
    h.skills.update(opened)
    h.no_skill += not opened
    if len(asked) > 1:  # the rule is one refusal per question
        h.problem("a question refused more than once", iid)
    for n, content in asked[:1]:
        same = len(submits) > n and submits[-1] == submits[n - 1]
        for check, pattern in CHECKS:
            if pattern.search(content):
                h.checks.setdefault(check, Counter()).update(
                    ["asked", "same" if same else "changed", "right" if right else "wrong"])


def health(runs: list[traj.Run]) -> Health:
    h = Health()
    for r in runs:
        for iid, result in sorted(r.results.items()):
            if result.get("status") != "answered":
                h.problem("no answer", iid)
            if any("check failed" in f for f in result.get("flags") or []):
                h.problem("a check failed (the answer went through)", iid)
            path = r.log(iid)
            if path is None:
                h.problem("no log", iid)
            else:
                read_log(h, iid, path, bool(r.scores.get(iid)))
    return h


def verdict(h: Health) -> str:
    if not h.logs:
        return "Health: no logs found."
    if not h.ours:
        return f"Health: nothing failed on our side in {h.logs} logs."
    return (f"Health: LOOK FIRST. {sum(h.ours.values())} problems on our side in {h.logs} logs: "
            + "; ".join(f"{what} ×{n}" for what, n in h.ours.most_common()) + ".")


def section(h: Health, details: bool = True) -> list[str]:
    """The summary as Markdown. ``details=False`` leaves out questions and right / wrong."""
    out = ["## Health", "", f"**{verdict(h)}**", ""]
    if h.ours and details:
        for what, n in h.ours.most_common():
            hit = sorted(h.where[what])
            shown = ", ".join(hit[:12]) + (f" and {len(hit) - 12} more" if len(hit) > 12 else "")
            out.append(f"- {what}: {n} times, on {len(hit)} questions ({shown})")
        out.append("")
    if h.models:
        out += ["The model's own errors: " + "; ".join(f"{w} ×{n}" for w, n in h.models.most_common()) + ".", ""]
    if h.checks:
        head = ["Check", "Asked", "Same query again", "Query changed"] + (["Right / wrong in the end"] if details else [])
        out += ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        for check, _ in CHECKS:
            if c := h.checks.get(check):
                row = [check, c["asked"], c["same"], c["changed"]] + ([f"{c['right']} / {c['wrong']}"] if details else [])
                out.append("| " + " | ".join(str(x) for x in row) + " |")
        out.append("")
    else:
        out += ["No `submit_sql` check asked anything.", ""]
    if h.logs:
        opened = ", ".join(f"{s} {n}" for s, n in h.skills.most_common()) or "none"
        out += [f"Skills opened (logs, of {h.logs}): {opened}. No skill opened: {h.no_skill}.", ""]
    return out


def main(argv: list[str] | None = None) -> int:
    import rounds  # noqa: PLC0415  (rounds.py uses this module)
    parser = argparse.ArgumentParser(description="Did our own tools work? All logs of a Spider round.")
    parser.add_argument("name", help="the round (v4, final ...)")
    parser.add_argument("--held-out", action="store_true", help="the round's held-out runs")
    parser.add_argument("--partial", action="store_true", help="also runs on some questions only (a rerun)")
    args = parser.parse_args(argv)
    split = "held_out" if args.held_out else "dev"
    paths = rounds.find_round(args.name, split=split, partial=args.partial)
    if not paths:
        print(f"No finished {split} run of round {args.name} in {traj.RUNS}.")
        return 1
    runs = [traj.load_run(p) for p in paths]
    print("\n".join([f"{args.name}: " + ", ".join(r.name for r in runs), ""]
                    + section(health(runs), details=split == "dev" or bool(spider.held_out_spent()))).rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
