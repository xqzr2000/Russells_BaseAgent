"""The DABStep eval tools (evals/dabstep/) on small hand-made files; no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("dabstep_eval", ROOT / "evals" / "dabstep" / "dabstep.py")
dabstep = importlib.util.module_from_spec(SPEC)
sys.modules["dabstep_eval"] = dabstep  # dataclasses look the module up
SPEC.loader.exec_module(dabstep)
Task = dabstep.Task


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


DEV = [
    {"task_id": 5, "question": "Which issuing country has the highest number of transactions?",
     "answer": "NL", "guidelines": "Answer must be just the country code.", "level": "easy"},
    {"task_id": 49, "question": "Top country for fraud?", "answer": "B. BE",
     "guidelines": "Answer must be one of the options.", "level": "easy"},
    {"task_id": 1871, "question": "What delta would the merchant pay?", "answer": "-0.94810300000017",
     "guidelines": "Answer must be just a number rounded to 14 decimals.", "level": "hard"},
]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "dabstep"
    write_jsonl(root / "data/tasks/dev.jsonl", DEV)
    write_jsonl(root / "data/tasks/all.jsonl",
                [{**row, "answer": ""} for row in DEV] + [
                    {"task_id": 1, "question": "q", "answer": "", "guidelines": "", "level": "easy"}])
    (root / "data/context").mkdir(parents=True)
    (root / "data/context/manual.md").write_text("# Manual\n")
    (root / "data/context/payments.csv").write_text("psp_reference,eur_amount\n1,2.5\n")
    return root


# ---------- the vendored official scorer ----------

@pytest.mark.parametrize("agent, truth, expected", [
    ("NL", "NL", True),
    ("Netherlands", "NL", False),
    ("10,765", "10765", True),
    ("$0.10", "$0.10 per retry", True),
    ("0.731495413640441", "0.731495", True),
    ("73.15%", "73.1495", True),
    ("25.0", "0.250", False),
    ("uber, spotify, nike", "Nike, Uber, Spotify", True),
    ("1, 2", "1, 2, 3", False),
    ("B", "B. BE", True),
])
def test_official_scorer_matches_the_leaderboards_own_cases(agent, truth, expected):
    assert dabstep.question_scorer(agent, truth) is expected


def test_vendored_scorer_compares_equal_to_the_space_copy_without_our_header():
    vendored = (ROOT / "evals/dabstep/official_scorer.py").read_text()
    space = vendored.split("# --- official scorer below ---", 1)[1]
    assert dabstep.compare_scorer(space + "\n\n", vendored)
    assert not dabstep.compare_scorer(space.replace("rel_tol=1e-4", "rel_tol=1e-2"), vendored)


# ---------- tasks and grading ----------

def test_load_tasks_makes_ids_text_and_keeps_hidden_answers_empty(data: Path):
    dev = dabstep.load_tasks("dev", data)
    assert [t.task_id for t in dev] == ["5", "49", "1871"]
    assert dev[2].level == "hard" and dev[2].answer == "-0.94810300000017"
    assert all(t.answer == "" for t in dabstep.load_tasks("default", data))


def test_load_tasks_says_how_to_get_the_data(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="make dabstep-data"):
        dabstep.load_tasks("dev", tmp_path)


def test_grade_scores_each_task_and_counts_a_missing_answer_as_wrong(data: Path):
    answers = [{"task_id": "5", "agent_answer": "NL"},
               {"task_id": "1871", "agent_answer": "-0.948103"}]
    scored = dabstep.grade(answers, dabstep.load_tasks("dev", data))
    assert [(s.task.task_id, s.correct) for s in scored] == [("5", True), ("49", False), ("1871", True)]
    assert scored[1].agent_answer is None


def test_grade_refuses_tasks_without_public_answers(data: Path):
    with pytest.raises(ValueError, match="only scores dev"):
        dabstep.grade([], dabstep.load_tasks("default", data))


def test_wilson_interval_is_wide_at_ten_tasks_and_stays_in_bounds():
    low, high = dabstep.wilson(5, 10)
    assert 0.23 < low < 0.24 and 0.76 < high < 0.77
    assert dabstep.wilson(0, 10)[0] == 0.0 and dabstep.wilson(10, 10)[1] == 1.0
    assert dabstep.wilson(0, 0) == (0.0, 1.0)


def test_by_level_reports_each_level_and_the_total():
    lines = dabstep.by_level([("easy", True), ("easy", False), ("hard", False)])
    assert lines[0].startswith("  easy: 1/2 = 50.0%")
    assert lines[1].startswith("  hard: 0/1 = 0.0%")
    assert lines[2].startswith("  all: 1/3 = 33.3%")


# ---------- submission checks ----------

def full_answers(data: Path) -> list[dict]:
    return [{"task_id": t.task_id, "agent_answer": "1"} for t in dabstep.load_tasks("default", data)]


def test_check_passes_a_complete_file_with_optional_trace(data: Path):
    answers = full_answers(data)
    answers[0]["reasoning_trace"] = "Counted rows by issuing_country."
    assert dabstep.check_submission(answers, dabstep.load_tasks("default", data)) == ([], [])


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows.pop(), "have no answer"),
    (lambda rows: rows.append(dict(rows[0])), "duplicate task_id"),
    (lambda rows: rows.append({"task_id": "99999", "agent_answer": "x"}), "not in the split"),
    (lambda rows: rows[0].update(agent_answer=0.5), "must be text"),
    (lambda rows: rows[0].update(agent_answer=None), "empty (null)"),
    (lambda rows: rows[0].pop("agent_answer"), "missing agent_answer"),
    (lambda rows: rows[0].update(num_steps="3"), "unexpected column"),
])
def test_check_refuses_what_the_leaderboard_refuses(data: Path, change, message):
    answers = full_answers(data)
    change(answers)
    errors, _ = dabstep.check_submission(answers, dabstep.load_tasks("default", data))
    assert any(message in error for error in errors), errors


def test_check_warns_about_blank_and_long_answers(data: Path):
    answers = full_answers(data)
    answers[0]["agent_answer"] = " "
    answers[1]["agent_answer"] = "x" * 301
    errors, warnings = dabstep.check_submission(answers, dabstep.load_tasks("default", data))
    assert not errors
    assert any("blank" in w for w in warnings) and any("300 characters" in w for w in warnings)


def test_read_jsonl_names_the_bad_line(tmp_path: Path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"task_id": "5", "agent_answer": "NL"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        dabstep.read_jsonl(path)


# ---------- data lock ----------

def test_manifest_hashes_tasks_and_context_and_ignores_the_download_cache(data: Path):
    (data / ".cache/huggingface").mkdir(parents=True)
    (data / ".cache/huggingface/x.lock").write_text("")
    files = dabstep.manifest(data)
    assert sorted(files) == ["data/context/manual.md", "data/context/payments.csv",
                             "data/tasks/all.jsonl", "data/tasks/dev.jsonl"]
    assert all(len(digest) == 64 for digest in files.values())


def test_compare_manifest_names_missing_extra_and_changed_files(data: Path):
    locked = dabstep.manifest(data)
    (data / "data/context/manual.md").write_text("# Manual, edited\n")
    (data / "data/context/payments.csv").unlink()
    (data / "data/context/new.csv").write_text("a\n")
    problems = dabstep.compare_manifest(locked, dabstep.manifest(data))
    assert problems == ["missing: data/context/payments.csv", "not in the lock: data/context/new.csv",
                        "changed: data/context/manual.md"]


# ---------- only our own submission's results ----------

REPO_FILES = [
    "data/task_scores/v1__Russell-Jack-v1__12-01-2027.jsonl",
    "data/task_scores/v1__Russell-Jack-v1-retry__13-01-2027.jsonl",
    "data/task_scores/v1__Other Org-Jack-v1__12-01-2027.jsonl",
    "data/task_scores/v1__SomeLab-TopAgent__01-06-2026.jsonl",
    "data/submissions/v1__Russell-Jack-v1__12-01-2027.jsonl",
]


def test_own_score_files_picks_exactly_our_submission():
    assert dabstep.own_score_files(REPO_FILES, "Russell", "Jack-v1") == [
        "data/task_scores/v1__Russell-Jack-v1__12-01-2027.jsonl"]
    assert dabstep.own_score_files(REPO_FILES, "Russell", "Jack-v2") == []


@pytest.mark.parametrize("organisation, agent", [("Russell", "*"), ("Russell", "Jack.*"),
                                                  ("Russell/..", "x"), ("", "Jack")])
def test_own_score_files_refuses_names_the_leaderboard_would_refuse(organisation, agent):
    with pytest.raises(ValueError):
        dabstep.own_score_files(REPO_FILES, organisation, agent)


# ---------- regressions against our own earlier results ----------

SCORES = [{"submission_id": "xqzr2000-Jack-v1", "task_id": str(i), "score": i % 2 == 0, "level": "hard",
           "agent_answer": f"{i}.50"} for i in range(1, 21)]


def test_sample_takes_only_questions_we_got_right_and_is_repeatable():
    picked = dabstep.sample_correct(SCORES, 5, seed=1)
    assert len(picked) == 5 and all(int(i) % 2 == 0 for i in picked)
    assert picked == dabstep.sample_correct(SCORES, 5, seed=1)
    assert len(dabstep.sample_correct(SCORES, 99)) == 10


def test_regress_counts_kept_and_changed_answers_on_our_right_ones():
    answers = [{"task_id": "2", "agent_answer": "2.5"},      # same value: kept
               {"task_id": "4", "agent_answer": "4.80"},     # different: a regression
               {"task_id": "3", "agent_answer": "anything"}]  # v1 got it wrong: not counted
    kept, changed = dabstep.regressions(SCORES, answers)
    assert kept == ["2"] and changed == [("4", "4.50", "4.80")]
