"""Spider rounds (evals/spider/rounds.py) and the trajectory report (evals/spider/trajectories.py) on
fake run folders and a fake Spider2 folder: finding a round's runs, the report's sections, the
held-out refusal until the set is spent, the noise threshold, the health summary, and the review
bundle pushed to a local git remote.
No network, no model.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "evals" / "spider"))
import health  # noqa: E402
import pricing  # noqa: E402
import rounds  # noqa: E402
import spider  # noqa: E402
import trajectories as traj  # noqa: E402

DEV = ["local001", "local002", "local003", "local004"]
QUESTIONS = {"local001": "Shop", "local002": "Shop", "local003": "Zoo", "local004": "Zoo"}


@pytest.fixture
def spider2(tmp_path: Path) -> Path:
    base = tmp_path / "Spider2"
    lite = base / spider.LITE
    lite.mkdir(parents=True)
    (lite / "spider2-lite.jsonl").write_text("".join(
        json.dumps({"instance_id": i, "db": db, "question": f"question {i}",
                    "external_knowledge": "defs.md" if i == "local002" else None}) + "\n"
        for i, db in QUESTIONS.items()))
    gold = base / spider.GOLD
    (gold / "exec_result").mkdir(parents=True)
    rules = {"local001": [1], "local002": [[1], [0]], "local003": [], "local004": [1]}  # real shapes
    (gold / "spider2lite_eval.jsonl").write_text("".join(
        json.dumps({"instance_id": i, "condition_cols": rules[i], "ignore_order": True}) + "\n" for i in DEV))
    (gold / "exec_result" / "local001.csv").write_text("name,n\nAnn,3\n")
    (gold / "exec_result" / "local002_a.csv").write_text("name,n\nAnn,7\n")
    (gold / "exec_result" / "local002_b.csv").write_text("name,n\nAnn,7.0\n")
    (gold / "exec_result" / "local003.csv").write_text("name,n\nBo,1\n")
    (gold / "exec_result" / "local004.csv").write_text("name,n\nCy,2\n")
    (gold / "sql").mkdir()
    (gold / "sql" / "local001.sql").write_text("SELECT 'the gold query must never be shown'")
    return base


def log_events(iid: str, refused: bool, query_error: bool) -> list[dict]:
    events = [{"type": "step_start", "step": 1},
              {"type": "tool_start", "name": "describe_table", "call_id": "a", "arguments": json.dumps({"table": "people"})},
              {"type": "tool_end", "name": "describe_table", "call_id": "a", "is_error": False, "content": "..."},
              {"type": "step_start", "step": 2},
              {"type": "tool_start", "name": "run_sql", "call_id": "b", "arguments": json.dumps({"sql": "SELECT 1"})},
              {"type": "tool_end", "name": "run_sql", "call_id": "b", "is_error": query_error, "content": "no such column"}]
    if refused:
        events += [{"type": "tool_start", "name": "submit_sql", "call_id": "c", "arguments": "{}"},
                   {"type": "tool_end", "name": "submit_sql", "call_id": "c", "is_error": True,
                    "content": "Answer not accepted yet: the query returns no rows."}]
    events += [{"type": "step_start", "step": 3},
               {"type": "tool_start", "name": "submit_sql", "call_id": "d", "arguments": "{}"},
               {"type": "tool_end", "name": "submit_sql", "call_id": "d", "is_error": False, "content": "ok"}]
    return events


def make_run(runs: Path, name: str, tag: str, scores: dict[str, int], split: str = "dev",
             code: str = "abc", tasks: list | None = None, finished: bool = True, model: str = "gpt-6-luna") -> Path:
    folder = runs / name
    (folder / "logs").mkdir(parents=True)
    (folder / "exec_result").mkdir()
    (folder / "sql").mkdir()
    (folder / "run.json").write_text(json.dumps({
        "name": name, "split": split, "tag": tag, "model": model, "tasks": tasks, "limit": None,
        "conditions": {"code": code}}))
    results = []
    for iid, score in scores.items():
        sql = f"SELECT name, n FROM t /* {iid} */"
        results.append({"instance_id": iid, "db": QUESTIONS[iid], "status": "answered", "sql": sql,
                        "summary": f"summary of {iid}", "rows": 1, "flags": [], "steps": 3, "cost": 0.001})
        (folder / "sql" / f"{iid}.sql").write_text(sql + "\n")
        (folder / "exec_result" / f"{iid}.csv").write_text(f"name,n\nAnn,{3 if score else 9}\n")
        (folder / "logs" / f"{iid}.1.json").write_text(json.dumps(
            {"events": log_events(iid, refused=iid == "local004", query_error=iid == "local003")}))
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (folder / "scores.jsonl").write_text("".join(
        json.dumps({"instance_id": i, "db": QUESTIONS[i], "score": s, "unscored": None}) + "\n"
        for i, s in scores.items()))
    n = len(scores)
    (folder / "summary.json").write_text(json.dumps({"finished": n if finished else n - 1, "questions": n}))
    return folder


V1 = [  # local001 right in all, local002 right in 2 of 4, local003 never, local004 right in 1 of 4
    ("v1-dev-20261217-0525", "v1", {"local001": 1, "local002": 1, "local003": 0, "local004": 1}),
    ("v1r-dev-20261217-0531", "v1r", {"local001": 1, "local002": 0, "local003": 0, "local004": 0}),
    ("v1c-dev-20261217-0610", "v1c", {"local001": 1, "local002": 1, "local003": 0, "local004": 0}),
    ("v1d-dev-20261217-0620", "v1d", {"local001": 1, "local002": 0, "local003": 0, "local004": 0}),
]


@pytest.fixture
def runs(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "runs" / "spider"
    for name, tag, scores in V1:
        make_run(root, name, tag, scores)
    # not part of round v1:
    make_run(root, "v10-dev-20261218-0100", "v10", {i: 1 for i in DEV})
    make_run(root, "v1-held_out-20261217-0538", "v1", {i: 1 for i in DEV}, split="held_out")
    make_run(root, "smoke-dev-20261216-0300", "v1", {"local001": 1}, tasks=["local001"])
    make_run(root, "v1e-dev-20261217-0700", "v1e", {i: 1 for i in DEV}, finished=False)
    monkeypatch.setattr(traj, "RUNS", root)
    return root


@pytest.fixture
def not_spent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(spider, "HELD_OUT", tmp_path / "no_such_file.json")


@pytest.fixture
def spent(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "held_out.json").write_text('{"spent": "2026-12-21"}')
    monkeypatch.setattr(spider, "HELD_OUT", tmp_path / "held_out.json")


def test_find_round_takes_only_the_rounds_full_finished_dev_runs(runs: Path) -> None:
    found = [p.name for p in rounds.find_round("v1")]
    assert found == ["v1-dev-20261217-0525", "v1c-dev-20261217-0610", "v1d-dev-20261217-0620",
                     "v1r-dev-20261217-0531"]
    assert [p.name for p in rounds.find_round("v10")] == ["v10-dev-20261218-0100"]
    assert rounds.find_round("v3") == []


def test_trajectory_counts_failing_queries_and_refusals(runs: Path) -> None:
    run = traj.load_run(runs / "v1-dev-20261217-0525")
    t3, t4 = run.trajectory("local003"), run.trajectory("local004")
    assert t3.query_errors == 1 and not t3.refusals and t3.described == ["people"] and t3.steps == 3
    assert t4.query_errors == 0 and t4.refusals == ["Answer not accepted yet: the query returns no rows."]


def test_report_puts_steady_misses_first_with_gold_and_ours(runs: Path, spider2: Path) -> None:
    text = traj.report([traj.load_run(p) for p in rounds.find_round("v1")], spider2)
    assert "4/4 right: 1 · 3/4 right: 0 · 2/4 right: 1 · 1/4 right: 1 · 0/4 right: 1" in text
    assert "**Steady misses** (0/4): local003 (Zoo)" in text
    assert "**Flips:** local004 1/4, local002 2/4" in text
    sections = [line for line in text.splitlines() if line.startswith("### ")]
    assert [s.split(" · ")[0] for s in sections] == ["### local003", "### local004", "### local002"]
    assert "local001 · " not in text.split("## Questions not right")[1]  # right in every run: no section
    assert "external knowledge: defs.md" in text
    assert "`local002_a.csv`" in text and "`local002_b.csv`" in text  # every accepted gold variant
    assert "| name | **n** |" in text  # the evaluator's columns in bold
    local002 = text.split("### local002")[1]
    assert "`local002_a.csv`: 1 rows × 2 columns, checks columns [1]" in local002  # one list per gold table
    assert "`local002_b.csv`: 1 rows × 2 columns, checks columns [0]" in local002
    assert "| **name** | n |" in local002
    assert "checks all columns" in text.split("### local003")[1].split("###")[0]
    assert "SELECT name, n FROM t /* local003 */" in text
    assert "Refused: Answer not accepted yet" in text
    assert "never be shown" not in text  # gold SQL is never read


def test_report_refuses_held_out_runs_until_spent(runs: Path, spider2: Path, not_spent) -> None:
    held = traj.load_run(runs / "v1-held_out-20261217-0538")
    with pytest.raises(SystemExit, match="not dev"):
        traj.report([held], spider2)


def test_report_reads_held_out_runs_once_spent_but_never_mixed_with_dev(runs: Path, spider2: Path, spent) -> None:
    held = traj.load_run(runs / "v1-held_out-20261217-0538")
    assert "(1 held-out run)" in traj.report([held], spider2)
    with pytest.raises(SystemExit, match="dev and held-out"):
        traj.report([held, traj.load_run(runs / "v1-dev-20261217-0525")], spider2)


def test_the_committed_marker_says_held_out_is_spent() -> None:
    assert spider.held_out_spent() == "2026-12-21"


def test_find_round_by_split_and_partial_runs(runs: Path) -> None:
    assert [p.name for p in rounds.find_round("v1", split="held_out")] == ["v1-held_out-20261217-0538"]
    assert "smoke-dev-20261216-0300" in [p.name for p in rounds.find_round("v1", partial=True)]


def test_report_warns_when_runs_are_on_different_code(tmp_path: Path, spider2: Path) -> None:
    root = tmp_path / "other"
    a = make_run(root, "v2a-dev-1", "v2a", {"local001": 1}, code="aaa")
    b = make_run(root, "v2b-dev-2", "v2b", {"local001": 1}, code="bbb")
    text = traj.report([traj.load_run(a), traj.load_run(b)], spider2)
    assert "different code" in text


def test_compare_same_round_is_within_noise(runs: Path) -> None:
    v1 = rounds.load_round("v1")
    c = rounds.compare(v1, v1)
    assert c["difference"] == 0 and not c["beyond_noise"] and c["gained"] == c["lost"] == []
    # noise from the pass rates: local002 at 2/4 and local004 at 1/4 vary, the others don't
    expected = (2 * (0.5 * 0.5 + 0.25 * 0.75) / 3) ** 0.5  # over runs - 1
    assert c["noise_se"] == round(expected, 2)


def test_one_run_has_no_measurable_noise(runs: Path) -> None:
    one = [traj.load_run(runs / "v1-dev-20261217-0525")]
    c = rounds.compare(one, rounds.load_round("v10"))
    assert c["difference"] == 1 and c["threshold"] is None and not c["beyond_noise"]
    assert "noise unknown" in rounds.compare_text("a", "b", c)


def test_compare_without_details_names_no_question(runs: Path) -> None:
    v1 = rounds.load_round("v1")
    text = rounds.compare_text("v1", "v10", rounds.compare(v1, rounds.load_round("v10")), details=False)
    assert "Questions better: 3, worse: 0" in text and "local" not in text


def test_compare_counts_moved_questions_and_noise(runs: Path) -> None:
    for name, tag, _ in V1:
        make_run(runs, name.replace("v1", "v2", 1), tag.replace("v1", "v2", 1),
                 {"local001": 1, "local002": 1, "local003": 1, "local004": 1})
    c = rounds.compare(rounds.load_round("v1"), rounds.load_round("v2"))
    assert c["a"]["mean"] == 1.75 and c["b"]["mean"] == 4.0 and c["difference"] == 2.25
    assert [g[0] for g in c["gained"]] == ["local002", "local003", "local004"] and c["lost"] == []
    assert c["beyond_noise"]
    text = rounds.compare_text("v1", "v2", c)
    assert "local003 0/4→4/4" in text and "BEYOND noise" in text


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def skills_repo(tmp_path: Path) -> Path:
    remote = tmp_path / "jack-knows-it-all.git"
    git("init", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    clone = tmp_path / "jack-knows-it-all"
    git("clone", str(remote), str(clone), cwd=tmp_path)
    git("config", "user.email", "t@example.com", cwd=clone)
    git("config", "user.name", "t", cwd=clone)
    (clone / "README.md").write_text("skills\n")
    git("add", ".", cwd=clone)
    git("commit", "-m", "start", cwd=clone)
    git("push", "-u", "origin", "main", cwd=clone)
    return clone


def test_bundle_pushes_the_round_to_a_branch(runs: Path, spider2: Path, skills_repo: Path) -> None:
    out = rounds.bundle("v1", skills_repo, push=True, spider2=spider2)
    assert "Pushed" in out and "runs/spider-v1" in out
    assert git("rev-parse", "--abbrev-ref", "HEAD", cwd=skills_repo).strip() == "main"  # left as it was
    files = git("ls-tree", "-r", "--name-only", "origin/runs/spider-v1", cwd=skills_repo).split()
    base = "eval-runs/spider/v1/"
    assert base + "trajectories.md" in files and base + "round.json" in files
    run = base + "v1-dev-20261217-0525/"
    for name in ("run.json", "summary.json", "results.jsonl", "scores.jsonl", "sql/local001.sql",
                 "exec_result/local001.csv"):
        assert run + name in files
    logs = sorted(f.rsplit("/", 1)[1] for f in files if f.startswith(run + "logs/"))
    assert logs == ["local002.1.json", "local003.1.json", "local004.1.json"]  # not local001: right in all 4
    assert not any("held_out" in f or "v10" in f for f in files)
    record = json.loads(git("show", f"origin/runs/spider-v1:{base}round.json", cwd=skills_repo))
    assert record["pass_rate"] == {"local001": "4/4", "local002": "2/4", "local003": "0/4", "local004": "1/4"}


def test_bundled_logs_leave_out_the_encrypted_reasoning(runs: Path, spider2: Path, skills_repo: Path) -> None:
    log = runs / "v1-dev-20261217-0525" / "logs" / "local003.1.json"
    data = json.loads(log.read_text())
    data["history"] = [{"role": "assistant", "content": "é", "response_items": [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA"}]}]
    log.write_text(json.dumps(data))
    rounds.bundle("v1", skills_repo, push=False, spider2=spider2)
    kept = json.loads(git("show", "runs/spider-v1:eval-runs/spider/v1/v1-dev-20261217-0525/logs/local003.1.json",
                          cwd=skills_repo))
    assert kept["events"] == data["events"]
    assert kept["history"][0]["response_items"] == [{"type": "reasoning", "id": "rs_1"}]
    assert "gAAAA" in log.read_text()  # the run's own log is untouched


def test_bundle_takes_held_out_only_once_spent(runs: Path, spider2: Path, skills_repo: Path, tmp_path: Path,
                                               monkeypatch) -> None:
    monkeypatch.setattr(spider, "HELD_OUT", tmp_path / "held_out.json")
    with pytest.raises(SystemExit, match="not dev"):
        rounds.bundle("v1", skills_repo, push=False, spider2=spider2, split="held_out")
    (tmp_path / "held_out.json").write_text('{"spent": "2026-12-21"}')
    out = rounds.bundle("v1", skills_repo, push=False, spider2=spider2, split="held_out")
    assert "runs/spider-v1-held-out" in out and "Health:" in out
    record = json.loads(git("show", "runs/spider-v1-held-out:eval-runs/spider/v1-held-out/round.json", cwd=skills_repo))
    assert record["split"] == "held_out" and len(record["runs"]) == 1


# ---------------------------------------------------------------- the health summary

def submit(iid_events: list[dict], sql: str, error: str | None) -> None:
    iid_events += [{"type": "tool_start", "name": "submit_sql", "arguments": json.dumps({"sql": sql})},
                   {"type": "tool_end", "name": "submit_sql", "is_error": error is not None, "content": error or "ok"}]


def run_with(root: Path, events: dict[str, list[dict]], scores: dict[str, int], **result) -> traj.Run:
    folder = make_run(root, "v9-dev-1", "v9", scores)
    for iid, evs in events.items():
        (folder / "logs" / f"{iid}.1.json").write_text(json.dumps({"events": evs}))
    if result:
        rows = [json.loads(line) | result for line in (folder / "results.jsonl").read_text().splitlines()]
        (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return traj.load_run(folder)


def test_health_tells_our_failures_from_the_models_errors(tmp_path: Path) -> None:
    errors = {"local001": ("submit_sql", "Error: The database server failed: Error executing tool columns"),
              "local002": ("run_sql", "Error: not allowed: the database is read-only, and only SELECT queries run"),
              "local003": ("run_sql", "Error: Error: no such column: rowid"),
              "local004": ("profile_column", "Error: OperationalError: disk I/O error")}
    run = run_with(tmp_path, {i: [{"type": "tool_end", "name": n, "is_error": True, "content": c}]
                              for i, (n, c) in errors.items()}, dict.fromkeys(errors, 0))
    h = health.health([run])
    assert h.ours == {"the database server failed": 1, "the read-only guard refused a query": 1, "a tool crashed": 1}
    assert h.models == {"other `run_sql` errors": 1}
    assert "LOOK FIRST" in health.verdict(h) and "3 problems" in health.verdict(h)


def test_health_counts_unanswered_questions_missing_logs_and_failed_checks(tmp_path: Path) -> None:
    run = run_with(tmp_path, {"local001": []}, {"local001": 0}, status="no_answer",
                   flags=["column check failed (RuntimeError)"])
    (run.path / "logs" / "local001.1.json").unlink()
    assert set(health.health([run]).ours) == {"no answer", "no log", "a check failed (the answer went through)"}


def test_health_follows_what_each_check_did(tmp_path: Path) -> None:
    column = ("Error: Answer not accepted yet: the question names 'loss rate', and t.loss_rate matches it, but the "
              "query doesn't use loss_rate.")
    kept: list[dict] = [{"type": "tool_start", "name": "invoke_skill", "arguments": '{"name": "answer-table-shape"}'}]
    submit(kept, "SELECT 1", column)
    submit(kept, "select  1;", None)  # the same query, written another way
    changed: list[dict] = []
    submit(changed, "SELECT 1", "Error: Answer not accepted yet: the query returns 2,000 rows. Check whether ...")
    submit(changed, "SELECT 2", None)
    twice: list[dict] = []
    submit(twice, "SELECT 1", column)
    submit(twice, "SELECT 2", column)
    run = run_with(tmp_path, {"local001": kept, "local002": changed, "local003": twice},
                   {"local001": 1, "local002": 0, "local003": 0})
    h = health.health([run])
    assert h.checks["many rows"] == {"asked": 1, "changed": 1, "wrong": 1}
    assert h.checks["column check"]["asked"] == 2 and h.checks["column check"]["same"] == 1
    assert h.ours == {"a question refused more than once": 1}
    assert h.skills == {"answer-table-shape": 1} and h.no_skill == 2


def test_health_of_unspent_held_out_runs_is_counts_only(runs: Path, not_spent, capsys) -> None:
    assert health.main(["v1", "--held-out"]) == 0
    text = capsys.readouterr().out
    assert "in 4 logs" in text and "local0" not in text and "Right / wrong" not in text


def test_report_shows_the_health_first(runs: Path, spider2: Path) -> None:
    text = traj.report(rounds.load_round("v1"), spider2)
    assert text.index("## Health") < text.index("## Runs")


def test_bundle_refuses_the_knowledge_submodule_and_a_dirty_clone(runs: Path, spider2: Path, skills_repo: Path) -> None:
    with pytest.raises(SystemExit, match="inside BaseAgent"):
        rounds.bundle("v1", ROOT / "knowledge", push=False, spider2=spider2)
    (skills_repo / "README.md").write_text("changed\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        rounds.bundle("v1", skills_repo, push=False, spider2=spider2)


def test_bundle_leaves_out_big_tables(runs: Path, spider2: Path, skills_repo: Path, monkeypatch) -> None:
    monkeypatch.setattr(rounds, "MAX_TABLE_BYTES", 5)
    out = rounds.bundle("v1", skills_repo, push=False, spider2=spider2)
    assert "left out (too big)" in out


def test_check_finds_a_dirty_tree(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "base"
    repo.mkdir()
    git("init", "-b", "main", cwd=repo)
    git("config", "user.email", "t@example.com", cwd=repo)
    git("config", "user.name", "t", cwd=repo)
    (repo / "a.py").write_text("x = 1\n")
    git("add", ".", cwd=repo)
    git("commit", "-m", "a", cwd=repo)
    monkeypatch.setattr(spider, "verify", lambda *a, **k: [])
    assert rounds.check(repo) == []
    (repo / "a.py").write_text("x = 2\n")
    assert any("uncommitted" in p for p in rounds.check(repo))


def test_sol_is_priced() -> None:
    usage = {"prompt_tokens": 1_000_000, "cached_tokens": 500_000, "completion_tokens": 100_000}
    assert pricing.cost_of(usage, "gpt-6.2-sol") == pytest.approx(0.5 * 2.00 + 0.5 * 0.10 + 0.1 * 10.00)


def test_condition_cols_read_like_the_evaluator() -> None:
    assert traj.condition_cols({"condition_cols": [0, 2]}, 1, 3) == {0, 2}  # flat: every gold table
    assert traj.condition_cols({"condition_cols": [[1], [0], [0]]}, 0, 3) == {1}
    assert traj.condition_cols({"condition_cols": [[1], [0], [0]]}, 2, 3) == {0}
    for empty in (None, [], [[]], [None]):
        assert traj.condition_cols({"condition_cols": empty}, 0, 1) == set()
    assert traj.condition_cols({}, 0, 1) == set()


def test_a_failed_bundle_leaves_no_files(runs: Path, spider2: Path, skills_repo: Path, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise TypeError("boom")
    monkeypatch.setattr(traj, "report", broken)
    with pytest.raises(TypeError):
        rounds.bundle("v1", skills_repo, push=False, spider2=spider2)
    assert git("status", "--porcelain", cwd=skills_repo) == ""
    assert git("rev-parse", "--abbrev-ref", "HEAD", cwd=skills_repo).strip() == "main"
