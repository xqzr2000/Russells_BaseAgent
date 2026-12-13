"""Read a run's trajectories: what the analyst did, step by step, not just what it answered.

    uv run python evals/dabstep/traj.py runs/dabstep/<run>                      # one run
    uv run python evals/dabstep/traj.py RUN_A RUN_B --scores SCORES_A SCORES_B  # compare two

A run's summaries are the agent's own account; its logs (``logs/<id>.<attempt>.json``) are
what it did. After v3 the logs showed what no summary did: ``submit_answer`` refused a right
400-ID list for its length, and the agent switched to a method that gave a short, wrong list,
then wrote a reason for it. This report puts that kind of evidence on one page, every round.

Sections:

* **Steps and tools:** steps per question, tool calls, skills loaded.
* **Refusals:** every ``submit_answer`` refusal, by reason, with the refused answer, the final
  answer, and (with scores) which of the two was right. A right answer that was refused and
  then changed is a harness bug.
* **Rule-table helpers:** on questions that load the rule table (e.g. ``fees.json``), how many
  used the tested matching helpers (``filter_rules``, ``match_pairs``, ``matches``, ...), how
  many used ``add_monthly_metrics``, how many wrote their own matcher, and how many filtered
  the rule table with plain comparisons: with no matching helper, or alongside one ("mixed").
  The monthly helper is counted on its own line and never as matching: it computes inputs and
  matches nothing, so a question that calls it and then filters the rules by hand is still a
  plain filter (review II, finding 5).
* **Flips** (two runs with scores): questions right in one run and wrong in the other, with
  both answers, step counts, refusals and helper use side by side: where to read logs first.

"Right" comes only from our own leaderboard results (``make dabstep-scores``): an answer is
known right when one of the given score files marked it right. Nothing here looks at other
teams' answers.

``--out report.md`` also writes the report to a file.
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
from official_scorer import question_scorer

MATCHING_HELPERS = ("filter_rules", "match_pairs", "matches", "in_range", "is_any")
MONTHLY_HELPERS = ("add_monthly_metrics",)
HELPERS = MATCHING_HELPERS + MONTHLY_HELPERS
CALL = re.compile(r"\b(\w+)\s*\(")
DEFINED = re.compile(r"\bdef\s+(\w+)\s*\(")
OWN_MATCHER = re.compile(r"def\s+\w*(match|wild|allow|contain|accept|applies|applicable|cond|ok)\w*\s*\(", re.IGNORECASE)
RULE_TABLE_HINT = re.compile(r"fees\.json|rule", re.IGNORECASE)  # code that loads or talks about a rule table
# A rule table filtered with plain comparisons (rules[rules.flag == True], .eq(), .isin()): rows whose
# field is empty (a wildcard) are dropped. v4: 1278 and 1296 averaged 95 rules where 109 applied.
PLAIN_FILTER = re.compile(r"\b\w*(?:fee|rule)\w*(?:\.loc)?\[[^\n]*?(?:==|\.eq\(|\.isin\()", re.IGNORECASE)
# fees[fees.ID.isin(ids)] after match_pairs selects rules by ID: no wildcard is involved. Left out of
# the "mixed" count only, so the no-helper count stays the one v4 / v4r were measured with.
ID_LOOKUP = re.compile(r"""(?:\.ID\b|\[["']ID["']\])\s*(?:==|\.eq\(|\.isin\()""")


@dataclass
class Trajectory:
    task_id: str
    steps: int = 0
    tools: Counter = field(default_factory=Counter)
    skills: list[str] = field(default_factory=list)
    submits: list[tuple[str, bool, str]] = field(default_factory=list)  # (answer, refused, message)
    code: list[str] = field(default_factory=list)

    @property
    def refusals(self) -> list[tuple[str, bool, str]]:
        return [s for s in self.submits if s[1]]

    @property
    def final(self) -> str | None:
        accepted = [s for s in self.submits if not s[1]]
        return accepted[-1][0] if accepted else None

    @property
    def rule_table(self) -> bool:
        return any(RULE_TABLE_HINT.search(c) for c in self.code) or "rule-table-matching" in self.skills

    def _called(self, names: tuple[str, ...]) -> bool:
        """Called one of ``names`` (not a function of its own with the same name: v1-v3 agents
        often wrote their own ``matches``)."""
        defined = {name for c in self.code for name in DEFINED.findall(c)}
        called = {name for c in self.code for name in CALL.findall(c)}
        return any(h in called and h not in defined for h in names)

    @property
    def used_helpers(self) -> bool:
        """Called any tested helper, matching or monthly."""
        return self._called(HELPERS)

    @property
    def used_matching_helpers(self) -> bool:
        """Called a tested matching helper. The figure v4 / v4r's "used the helpers" counts
        measured: ``add_monthly_metrics`` did not exist then."""
        return self._called(MATCHING_HELPERS)

    @property
    def used_monthly_helper(self) -> bool:
        return self._called(MONTHLY_HELPERS)

    @property
    def own_matcher(self) -> bool:
        return any(OWN_MATCHER.search(c) for c in self.code)

    @property
    def plain_filter(self) -> bool:
        """Filtered a rule table with plain comparisons and never called a matching helper:
        empty (wildcard) fields may have been dropped. A hint to read the log, not a verdict."""
        return not self.used_matching_helpers and any(PLAIN_FILTER.search(c) for c in self.code)

    @property
    def mixed_filter(self) -> bool:
        """Called a matching helper and also filtered a rule table with plain comparisons on a
        condition field (ID lookups left out): the helper may not be what made the answer."""
        return self.used_matching_helpers and any(
            PLAIN_FILTER.search(line) and not ID_LOOKUP.search(line)
            for c in self.code for line in c.splitlines())


def load_trajectory(path: Path) -> Trajectory:
    data = json.loads(path.read_text(encoding="utf-8"))
    t = Trajectory(task_id=path.name.split(".")[0])
    pending: dict[str, str] = {}
    for e in data.get("events", []):
        kind = e.get("type")
        if kind == "step_start":
            t.steps = max(t.steps, e.get("step", 0))
        elif kind == "tool_start":
            name = e.get("name", "")
            t.tools[name] += 1
            try:
                args = json.loads(e.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "invoke_skill":
                t.skills.append(str(args.get("name", "?")))
            elif name == "run_python":
                t.code.append(str(args.get("code", "")))
            elif name == "submit_answer":
                pending[e.get("call_id", "")] = str(args.get("answer", "")).strip()
        elif kind == "tool_end" and e.get("name") == "submit_answer":
            t.submits.append((pending.get(e.get("call_id", ""), "?"), bool(e.get("is_error")),
                              str(e.get("content", ""))))
    return t


def load_run(run: Path) -> dict[str, Trajectory]:
    """task id -> its last attempt's trajectory."""
    out: dict[str, Trajectory] = {}
    for path in sorted((run / "logs").glob("*.json"), key=lambda p: p.name):
        out[path.name.split(".")[0]] = load_trajectory(path)  # attempt 2 sorts after attempt 1
    return out


def load_scores(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {str(r["task_id"]): r for r in rows}


def known_right(score_files: list[dict[str, dict]]) -> dict[str, str]:
    """task id -> an answer one of our own submissions got right."""
    right: dict[str, str] = {}
    for scores in score_files:
        for tid, row in scores.items():
            if row.get("score"):
                right.setdefault(tid, str(row.get("agent_answer", "")))
    return right


def reason_of(message: str) -> str:
    """A refusal message without its numbers and quoted values, to group refusals by kind."""
    text = message.removeprefix("Error: ").removeprefix("Answer not accepted").lstrip(".: ")
    text = text.split(" Expected:")[0].removeprefix("Format: ")
    text = re.sub(r"\b(got|not) ('.*?'|\".*?\")(?=[.;]|$)", r"\1 …", text)
    return re.sub(r"\d[\d,.]*\d|\d", "N", text)[:100]


def short(text: str | None, n: int = 40) -> str:
    if text is None:
        return "(none)"
    text = text.replace("|", "/")
    return text if len(text) <= n else text[: n - 1] + "…"


def mark(answer: str | None, right: str | None) -> str:
    if answer is None or right is None:
        return "?"
    return "right" if question_scorer(answer, right) else "wrong"


def run_section(name: str, trajs: dict[str, Trajectory], right: dict[str, str]) -> list[str]:
    n = len(trajs) or 1
    steps = sorted(t.steps for t in trajs.values())
    tools = sum((t.tools for t in trajs.values()), Counter())
    skills = Counter(s for t in trajs.values() for s in set(t.skills))
    lines = [f"## {name}", "",
             (f"- {len(trajs)} questions; steps per question: mean {sum(steps) / n:.1f}, "
              f"median {steps[len(steps) // 2] if steps else 0}, max {steps[-1] if steps else 0}"),
             "- tool calls: " + ", ".join(f"{k} {v}" for k, v in tools.most_common()),
             "- skills loaded (questions): " + (", ".join(f"{k} {v}" for k, v in skills.most_common()) or "none"),
             ""]

    refused = {tid: t for tid, t in trajs.items() if t.refusals}
    reasons = Counter(reason_of(r[2]) for t in refused.values() for r in t.refusals)
    lines += [f"### Refusals: {len(refused)} questions", ""]
    if reasons:
        lines += [f"- {c} × {r}" for r, c in reasons.most_common()] + [""]
        lines += ["| task | refused answer | was it right? | final answer | final right? | changed? |",
                  "| --- | --- | --- | --- | --- | --- |"]
        harmful = 0
        for tid in sorted(refused, key=lambda x: int(x) if x.isdigit() else x):
            t = refused[tid]
            first, final = t.refusals[0][0], t.final
            first_mark, final_mark = mark(first, right.get(tid)), mark(final, right.get(tid))
            changed = "no" if final is not None and question_scorer(first, final) else "yes"
            harmful += first_mark == "right" and final_mark == "wrong"
            lines.append(f"| {tid} | {short(first)} | {first_mark} | {short(final)} | {final_mark} | {changed} |")
        lines += ["", (f"**Right answers refused and then changed to wrong ones: {harmful}.** "
                       "Each is a harness bug: the check, not the analysis, cost the question."), ""]

    rule_qs = [t for t in trajs.values() if t.rule_table]
    helpers = sum(t.used_matching_helpers for t in rule_qs)
    monthly = sum(t.used_monthly_helper for t in rule_qs)
    own = sum(t.own_matcher and not t.used_matching_helpers for t in rule_qs)
    mixed = sorted((t.task_id for t in rule_qs if t.mixed_filter),
                   key=lambda x: int(x) if x.isdigit() else x)
    lines += ["### Rule-table helpers", "",
              f"- questions that work with a rule table: {len(rule_qs)}",
              f"- used the tested matching helpers: {helpers}",
              f"- used add_monthly_metrics: {monthly}",
              f"- wrote their own matcher instead: {own}",
              ("- no matching helper, plain comparison filter on the rule table (may drop wildcards): "
               f"{sum(t.plain_filter and not t.own_matcher for t in rule_qs)}"),
              ("- mixed: a matching helper and a plain comparison filter on a rule field: "
               f"{len(mixed)}" + (f" ({', '.join(mixed)})" if mixed else "")), ""]
    return lines


def flips_section(name_a: str, a: dict[str, Trajectory], sa: dict[str, dict],
                  name_b: str, b: dict[str, Trajectory], sb: dict[str, dict]) -> list[str]:
    both = sorted(set(sa) & set(sb), key=lambda x: int(x) if x.isdigit() else x)
    broke = [t for t in both if sa[t].get("score") and not sb[t].get("score")]
    fixed = [t for t in both if not sa[t].get("score") and sb[t].get("score")]
    lines = [f"## Flips: {name_a} → {name_b}", "",
             f"- fixed (wrong → right): {len(fixed)}; broke (right → wrong): {len(broke)}", ""]

    def row(tid: str) -> str:
        ta, tb = a.get(tid), b.get(tid)

        def cell(t: Trajectory | None) -> str:
            if t is None:
                return "(no log)"
            bits = [f"{t.steps} steps"]
            if t.refusals:
                bits.append(f"refused {len(t.refusals)}×")
            if t.rule_table:
                bits.append(("helpers + plain filter" if t.mixed_filter else "helpers")
                            if t.used_matching_helpers else
                            ("own matcher" if t.own_matcher else
                             "plain filter" if t.plain_filter else "no matcher"))
                if t.used_monthly_helper:
                    bits.append("monthly helper")
            return ", ".join(bits)

        return (f"| {tid} | {short(sa[tid].get('agent_answer'), 30)} | {cell(ta)} | "
                f"{short(sb[tid].get('agent_answer'), 30)} | {cell(tb)} |")

    for title, ids in (("Broke", broke), ("Fixed", fixed)):
        if ids:
            lines += [f"### {title}", "", f"| task | {name_a} answer | {name_a} | {name_b} answer | {name_b} |",
                      "| --- | --- | --- | --- | --- |"] + [row(t) for t in ids] + [""]
    return lines


def report(runs: list[Path], scores: list[Path]) -> str:
    trajs = [load_run(r) for r in runs]
    score_rows = [load_scores(s) for s in scores]
    right = known_right(score_rows)
    lines = ["# Trajectory report", "",
             "Runs: " + ", ".join(f"`{r.name}`" for r in runs) +
             (". Scores: " + ", ".join(f"`{s.name}`" for s in scores) if scores else ". No scores given: "
              "refusals can't be marked right or wrong."), ""]
    for run, t in zip(runs, trajs):
        lines += run_section(run.name, t, right)
    if len(runs) >= 2 and len(scores) >= 2:
        lines += flips_section(runs[-2].name, trajs[-2], score_rows[-2], runs[-1].name, trajs[-1], score_rows[-1])
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DABStep trajectory report.")
    parser.add_argument("runs", nargs="+", type=Path, help="run folders (runs/dabstep/<run>)")
    parser.add_argument("--scores", nargs="*", type=Path, default=[],
                        help="our task_scores files, in the same order as the runs")
    parser.add_argument("--out", type=Path, help="also write the report here")
    args = parser.parse_args(argv)
    for run in args.runs:
        if not (run / "logs").is_dir():
            parser.error(f"{run} has no logs/ folder")
    text = report(args.runs, args.scores)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
