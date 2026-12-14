"""The DABStep batch runner (evals/dabstep/run.py) with a fake model: answers, limits,
retries, resume, the spend cap and the leaderboard file. No network, no kernel."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from baseagent.agents.analyst import agent as analyst_module
from baseagent.core.events import Usage
from baseagent.core.llm import LLMResponse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals" / "dabstep"))
SPEC = importlib.util.spec_from_file_location("dabstep_run", ROOT / "evals" / "dabstep" / "run.py")
run = importlib.util.module_from_spec(SPEC)
sys.modules["dabstep_run"] = run
SPEC.loader.exec_module(run)
Task = run.dabstep.Task

NA = "If a question does not have a relevant or applicable answer for the task, please respond with 'Not Applicable'"


class FakeModel:
    """Acts on the question's text: 'none' -> Not Applicable, 'loop' -> never submits,
    'flaky' -> an API error the first time only, 'slow' -> hangs."""

    calls: dict[str, int] = {}

    async def chat(self, messages, settings, tools=None, on_text=None):
        question = next(m["content"] for m in messages if m["role"] == "user")
        key = question.split()[0]
        FakeModel.calls[key] = FakeModel.calls.get(key, 0) + 1
        usage = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100, cached_tokens=800)
        if key == "flaky" and FakeModel.calls[key] == 1:
            raise RuntimeError("Connection reset by peer")
        if key == "slow":
            await asyncio.sleep(30)
        if key == "loop":
            return LLMResponse({"role": "assistant", "content": "Still thinking."}, usage)
        call = {"id": "c1", "type": "function", "function": {"name": "submit_answer", "arguments": json.dumps(
            {"answer": "Not Applicable", "summary": f"No data in the files answers the {key} question."})}}
        return LLMResponse({"role": "assistant", "content": "", "tool_calls": [call]}, usage)


def task(task_id: str, word: str, level: str = "hard", answer: str = "") -> Task:
    return Task(task_id=task_id, question=f"{word} question about payments?",
                guidelines=f"Answer must be just the country code. {NA}", level=level, answer=answer)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(analyst_module, "ROOT", tmp_path)  # no datasets to link
    FakeModel.calls = {}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return run.Runner(run_dir, "gpt-6-luna", FakeModel, settings={"max_steps": 3}, seconds=2.0)


def info(split: str = "default") -> dict:
    return {"name": "v1-test", "split": split, "tag": "v1", "model": "gpt-6-luna"}


def test_cost_of_counts_cached_tokens_at_their_own_price():
    usage = {"prompt_tokens": 1_000_000, "cached_tokens": 800_000, "completion_tokens": 100_000}
    # 200k fresh x $0.10 + 800k cached x $0.01 + 100k out x $0.50, per million
    assert run.cost_of(usage, "gpt-6-luna") == pytest.approx(0.02 + 0.008 + 0.05)


def test_message_for_ends_with_the_guidelines_line():
    message = run.message_for(task("1", "none"))
    assert message.endswith(f"Guidelines: Answer must be just the country code. {NA}")
    assert analyst_module.guidelines_in(message).startswith("Answer must be just the country code.")


async def test_runs_every_question_and_records_how_each_ended(runner, capsys):
    tasks = [task("1", "none", "easy"), task("2", "loop"), task("3", "flaky"), task("4", "slow")]
    reason = await run.run_all(runner.run_dir, info(), tasks, runner, workers=2, cap=5.0)
    assert reason == "done"
    results = {r["task_id"]: r for r in run.read_results(runner.run_dir)}
    assert results["1"]["status"] == "answered" and results["1"]["answer"] == "Not Applicable"
    assert results["1"]["not_applicable"] and results["1"]["attempts"] == 1
    assert results["2"]["status"] == "no_answer" and results["2"]["stop_reason"] == "step_limit"
    assert results["2"]["attempts"] == 1  # no retry after a step limit
    assert results["3"]["status"] == "answered" and results["3"]["attempts"] == 2  # retried after the error
    assert results["4"]["status"] == "no_answer" and results["4"]["stop_reason"] == "time_limit"
    assert results["1"]["cost"] == pytest.approx(run.cost_of(results["1"]["usage"], "gpt-6-luna"))
    assert sorted(p.name for p in (runner.run_dir / "logs").iterdir())[:2] == ["1.1.json", "2.1.json"]
    assert not (runner.run_dir / "ws").exists() or not any((runner.run_dir / "ws").iterdir())
    out = capsys.readouterr().out
    assert "[  4/4]" in out and "(no answer: time_limit)" in out and "make dabstep-run RUN=" not in out[:0]

    summary = run.summarize(info(), tasks, list(results.values()))
    assert (summary["answered"], summary["no_answer"], summary["not_applicable"]) == (2, 2, 2)
    assert summary["stop_reasons"] == {"step_limit": 1, "time_limit": 1}

    path = run.write_answers(runner.run_dir, tasks, list(results.values()))
    lines = run.dabstep.read_jsonl(path)
    assert [line["task_id"] for line in lines] == ["1", "2", "3", "4"]
    assert lines[1] == {"task_id": "2", "agent_answer": "", "reasoning_trace": ""}  # gave up: empty
    assert run.dabstep.check_submission(lines, tasks)[0] == []  # the leaderboard would take it


async def test_resume_skips_finished_questions(runner):
    tasks = [task("1", "none"), task("2", "none"), task("3", "none")]
    await run.run_all(runner.run_dir, info(), tasks[:2], runner, workers=1, cap=5.0)
    calls = dict(FakeModel.calls)
    await run.run_all(runner.run_dir, info(), tasks, runner, workers=1, cap=5.0)
    # only task 3 ran again: two model calls (its 'Not Applicable' is questioned once)
    assert FakeModel.calls["none"] == calls["none"] + 2
    assert [r["task_id"] for r in run.read_results(runner.run_dir)] == ["1", "2", "3"]


async def test_spend_cap_stops_new_questions(runner):
    tasks = [task(str(i), "none") for i in range(1, 6)]
    call = run.cost_of({"prompt_tokens": 1000, "cached_tokens": 800, "completion_tokens": 100}, "gpt-6-luna")
    one = 2 * call  # two model calls per question: 'Not Applicable' is questioned once
    reason = await run.run_all(runner.run_dir, info(), tasks, runner, workers=1, cap=one * 2.5)
    assert reason == "cap" and len(run.read_results(runner.run_dir)) == 3


def test_dev_summary_scores_with_the_official_scorer():
    tasks = [task("5", "x", "easy", answer="NL"), task("6", "y", "hard", answer="E:13.57")]
    results = [{"task_id": "5", "level": "easy", "status": "answered", "answer": "NL", "summary": "",
                "flags": [], "refusals": 0, "not_applicable": False, "stop_reason": "final",
                "steps": 4, "usage": {}, "cost": 0.001, "seconds": 30},
               {"task_id": "6", "level": "hard", "status": "answered", "answer": "B:63.83", "summary": "",
                "flags": [], "refusals": 0, "not_applicable": False, "stop_reason": "final",
                "steps": 10, "usage": {}, "cost": 0.004, "seconds": 90}]
    summary = run.summarize(info("dev"), tasks, results)
    assert summary["dev_correct"] == 1 and summary["dev_wrong"] == ["6"]
    assert summary["dev_by_level"][0].startswith("  easy: 1/1")


def test_select_by_ids_and_limit():
    tasks = [task(str(i), "none") for i in range(1, 5)]
    assert [t.task_id for t in run.select(tasks, ["3", "1"], None)] == ["3", "1"]
    assert [t.task_id for t in run.select(tasks, None, 2)] == ["1", "2"]
    with pytest.raises(ValueError, match="not in the split: 9"):
        run.select(tasks, ["9"], None)


def test_changed_since_names_what_differs():
    started = {"name": "v5", "commit": "abc1234", "skills_commit": "9ba702e"}
    assert run.changed_since(started, "abc1234", "9ba702e") == []
    assert run.changed_since(started, "def5678", "9ba702e") == ["commit abc1234 -> def5678"]
    assert run.changed_since(started, "abc1234-dirty", "1111111") == [
        "commit abc1234 -> abc1234-dirty", "skills 9ba702e -> 1111111"]
    # runs from before the skills commit was recorded, and checkouts without git, are not blocked
    assert run.changed_since({"commit": "abc1234"}, "abc1234", "9ba702e") == []
    assert run.changed_since({"commit": "unknown"}, "abc1234", None) == []
    # review II, finding 6: skills the run had and the checkout lost are a change, not a match
    assert run.changed_since(started, "abc1234", None) == ["skills 9ba702e -> missing"]


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_revision_tells_different_edits_and_new_files_apart(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / ".gitignore").write_text("runs/\n")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    clean = run._revision(repo)
    assert clean and "dirty" not in clean
    (repo / "runs").mkdir()
    (repo / "runs" / "out.json").write_text("{}")         # ignored output: still clean
    assert run._revision(repo) == clean
    (repo / "a.py").write_text("x = 2\n")
    first = run._revision(repo)
    (repo / "a.py").write_text("x = 3\n")
    second = run._revision(repo)
    assert first.startswith(clean + "-dirty-") and second.startswith(clean + "-dirty-") and first != second
    (repo / "a.py").write_text("x = 1\n")
    (repo / "helper.py").write_text("def f(): pass\n")  # a new, untracked file the code may import
    assert run._revision(repo).startswith(clean + "-dirty-")
    assert run._revision(tmp_path / "not-a-repo") is None


def test_skills_commit_is_none_without_a_checked_out_submodule(tmp_path, monkeypatch):
    # an empty knowledge/ inside the main checkout used to report the main repo's commit
    (tmp_path / "knowledge").mkdir()
    monkeypatch.setattr(run, "ROOT", tmp_path)
    assert run.skills_commit() is None


def test_continuing_a_run_on_other_code_is_refused(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "v5-dev"
    run_dir.mkdir()
    meta = {"name": "v5-dev", "split": "dev", "tag": "v5", "model": "gpt-6-luna", "tasks": None,
            "limit": None, "commit": "abc1234", "skills_commit": "9ba702e"}
    (run_dir / "run.json").write_text(json.dumps(meta))
    monkeypatch.setattr(run, "git_commit", lambda: "def5678")
    monkeypatch.setattr(run, "skills_commit", lambda: "9ba702e")
    assert run.main(["--run", str(run_dir)]) == 2
    assert "what it runs on changed since it started (commit abc1234 -> def5678)" in capsys.readouterr().out
    assert "continued_on" not in json.loads((run_dir / "run.json").read_text())
