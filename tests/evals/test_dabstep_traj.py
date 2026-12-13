"""The trajectory report: refusals that changed right answers, helper use, and flips.

Logs are written the way the agent writes them (events with tool_start / tool_end); the
questions and answers are made up.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "dabstep"))
import traj


def events(*calls: tuple[str, dict, bool, str]) -> list[dict]:
    """(tool, arguments, is_error, content) -> step / tool_start / tool_end events."""
    out = []
    for i, (name, args, is_error, content) in enumerate(calls, start=1):
        cid = f"c{i}"
        out += [{"type": "step_start", "step": i},
                {"type": "tool_start", "step": i, "call_id": cid, "name": name, "arguments": json.dumps(args)},
                {"type": "tool_end", "step": i, "call_id": cid, "name": name, "is_error": is_error, "content": content}]
    return out


def write_run(root: Path, name: str, logs: dict[str, list[dict]]) -> Path:
    run = root / name
    (run / "logs").mkdir(parents=True)
    for tid, evs in logs.items():
        (run / "logs" / f"{tid}.1.json").write_text(json.dumps({"events": evs}))
    return run


def write_scores(path: Path, rows: dict[str, tuple[str, bool]]) -> Path:
    path.write_text("".join(json.dumps({"task_id": t, "agent_answer": a, "score": s, "level": "hard"}) + "\n"
                            for t, (a, s) in rows.items()))
    return path


REFUSED = "Error: Answer not accepted. Format: the answer is 2,023 characters, longer than any answer of this shape."


def test_a_refused_right_answer_that_was_changed_is_counted(tmp_path):
    a = write_run(tmp_path, "a", {
        "1": events(("invoke_skill", {"name": "rule-table-matching"}, False, "..."),
                    ("run_python", {"code": "fees = json.load(open('fees.json'))\nprint(filter_rules(fees, kind='S'))"}, False, "[1, 2]"),
                    ("submit_answer", {"answer": "1, 2", "summary": "s"}, False, "ok")),
        "2": events(("run_python", {"code": "def matches(r):\n    return True\nrules = json.load(open('fees.json'))"}, False, ""),
                    ("submit_answer", {"answer": "1, 2, 3", "summary": "s"}, True, REFUSED),
                    ("submit_answer", {"answer": "3", "summary": "s"}, False, "ok")),
    })
    b = write_run(tmp_path, "b", {
        "1": events(("submit_answer", {"answer": "9", "summary": "s"}, False, "ok")),
        "2": events(("submit_answer", {"answer": "1, 2, 3", "summary": "s"}, False, "ok")),
    })
    sa = write_scores(tmp_path / "sa.jsonl", {"1": ("1, 2", True), "2": ("3", False)})
    sb = write_scores(tmp_path / "sb.jsonl", {"1": ("9", False), "2": ("1, 2, 3", True)})
    text = traj.report([a, b], [sa, sb])

    assert "| 2 | 1, 2, 3 | right | 3 | wrong | yes |" in text  # right in run b, so known right
    assert "Right answers refused and then changed to wrong ones: 1." in text
    assert "used the tested matching helpers: 1" in text  # question 1 called filter_rules
    assert "wrote their own matcher instead: 1" in text  # question 2's own matches() isn't the helper
    assert "fixed (wrong → right): 1; broke (right → wrong): 1" in text
    assert "1 × the answer is N characters, longer than any answer of this shape." in text


def test_without_scores_refusals_are_listed_but_not_judged(tmp_path):
    run = write_run(tmp_path, "r", {"7": events(
        ("submit_answer", {"answer": "[E]", "summary": "s"}, True,
         "Error: Answer not accepted: expected one capital letter, e.g. B; got '[E]'. Expected: one capital letter."),
        ("submit_answer", {"answer": "E", "summary": "s"}, False, "ok"))})
    text = traj.report([run], [])
    assert "| 7 | [E] | ? | E | ? | no |" in text
    assert "1 × expected one capital letter, e.g. B; got …." in text
    assert "No scores given" in text


def test_a_plain_comparison_filter_on_a_rule_table_is_counted(tmp_path):
    # v4 1278: rules[rules.flag == True] drops the rules whose flag is empty; no matcher function,
    # so the report used to call it "no matcher"
    run = write_run(tmp_path, "a", {
        "1": events(("run_python", {"code": "rules = pd.DataFrame(json.load(open('fees.json')))\n"
                                            "sel = rules[(rules.scheme == 'X') & (rules.flag == True)]"}, False, "95"),
                    ("submit_answer", {"answer": "0.35", "summary": "s"}, False, "ok")),
        "2": events(("run_python", {"code": "fees = json.load(open('fees.json'))\n"
                                            "sel = filter_rules(fees, scheme='X', flag=True)"}, False, "109"),
                    ("submit_answer", {"answer": "0.36", "summary": "s"}, False, "ok")),
        "3": events(("run_python", {"code": "df = pd.read_csv('payments.csv')\nprint(df[df.year == 2023].shape)"}, False, "1"),
                    ("submit_answer", {"answer": "1", "summary": "s"}, False, "ok")),
    })
    text = traj.report([run], [])
    assert "no matching helper, plain comparison filter on the rule table (may drop wildcards): 1" in text
    assert "used the tested matching helpers: 1" in text


def test_the_monthly_helper_does_not_hide_a_plain_filter(tmp_path):
    # review II, finding 5: add_monthly_metrics computes inputs and matches nothing; a question that
    # calls it and then filters the rules by hand is still a plain filter, as it was in v4
    run = write_run(tmp_path, "a", {
        "1": events(("run_python", {"code": "fees = pd.DataFrame(json.load(open('fees.json')))\n"
                                            "tx = add_monthly_metrics(p, 'merchant', 'eur_amount', 'f', rate_by='value')\n"
                                            "sel = fees[fees.is_credit == True]"}, False, "95"),
                    ("submit_answer", {"answer": "0.35", "summary": "s"}, False, "ok")),
        "2": events(("run_python", {"code": "fees = json.load(open('fees.json'))\n"
                                            "tx = add_monthly_metrics(p, 'merchant', 'eur_amount', 'f', rate_by='value')\n"
                                            "pairs = match_pairs(tx, fees, F, rule_id='ID')"}, False, "1"),
                    ("submit_answer", {"answer": "0.36", "summary": "s"}, False, "ok")),
    })
    text = traj.report([run], [])
    assert "used the tested matching helpers: 1" in text
    assert "used add_monthly_metrics: 2" in text
    assert "no matching helper, plain comparison filter on the rule table (may drop wildcards): 1" in text
    t = traj.load_trajectory(run / "logs" / "1.1.json")
    assert t.used_helpers and not t.used_matching_helpers and t.plain_filter


def test_a_plain_filter_beside_a_matching_helper_is_counted_as_mixed(tmp_path):
    run = write_run(tmp_path, "a", {
        # matched with the helper, then narrowed the rules by hand on a condition field: mixed
        "7": events(("run_python", {"code": "fees = pd.DataFrame(json.load(open('fees.json')))\n"
                                            "ok = filter_rules(fees, aci='C')\n"
                                            "sel = fees[fees.card_scheme == 'X']"}, False, "3"),
                    ("submit_answer", {"answer": "1", "summary": "s"}, False, "ok")),
        # selecting the matched rules by ID is not a wildcard filter: not mixed
        "8": events(("run_python", {"code": "fees = pd.DataFrame(json.load(open('fees.json')))\n"
                                            "pairs = match_pairs(tx, fees.to_dict('records'), F, rule_id='ID')\n"
                                            "used = fees[fees.ID.isin(pairs.ID)]\n"
                                            "one = fees[fees['ID'] == 5]"}, False, "2"),
                    ("submit_answer", {"answer": "2", "summary": "s"}, False, "ok")),
    })
    text = traj.report([run], [])
    assert "- mixed: a matching helper and a plain comparison filter on a rule field: 1 (7)" in text
    assert "no matching helper, plain comparison filter on the rule table (may drop wildcards): 0" in text
