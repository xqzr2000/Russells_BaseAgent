"""The Spider batch runner (evals/spider/run.py) on a fake Spider2 folder with a fake model:
answers, the files a run writes, scoring through the evaluator, the held-out view, the data
lock, resume. No network.

The fake evaluator stands in for Spider2's evaluate.py with the same command line and
output files. When a real Spider2 clone is next to the repo (or SPIDER2_DIR), the last test
runs the real evaluator on a made-up example.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from baseagent.core.events import Usage
from baseagent.core.llm import LLMResponse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "evals" / "spider"))
SPEC = importlib.util.spec_from_file_location("spider_run", ROOT / "evals" / "spider" / "run.py")
run = importlib.util.module_from_spec(SPEC)
sys.modules["spider_run"] = run
SPEC.loader.exec_module(run)
spider = run.spider

FAKE_EVALUATOR = '''\
import argparse, csv, os, sys
from google.cloud import bigquery  # the stub must make this import work
import pandas as pd
sys.stdout = open("log.txt", "w")
p = argparse.ArgumentParser()
for a in ("--mode", "--result_dir", "--gold_dir", "--max_workers", "--temp_dir"):
    p.add_argument(a)
args = p.parse_args()
assert args.mode == "exec_result"
right = []
for name in sorted(os.listdir(args.result_dir)):
    iid = name[:-4]
    pred = pd.read_csv(os.path.join(args.result_dir, name))
    gold = pd.read_csv(os.path.join(args.gold_dir, "exec_result", iid + ".csv"))
    if pred.values.tolist() == gold.values.tolist():
        right.append("sf_" + iid)
print("Final score:", len(right))
pd.DataFrame({"instance_id": right}).to_csv(args.result_dir + "-ids.csv", index=False)
'''

QUESTIONS = {  # id -> (db, question, external knowledge)
    "local001": ("Shop", "count customers", None),
    "local002": ("Shop", "count invoices", "defs.md"),
    "local003": ("Shop", "loop forever", None),
    "local004": ("Zoo", "count animals", None),
}
ANSWERS = {"count customers": "SELECT COUNT(*) AS n FROM customers",
           "count invoices": "SELECT COUNT(*) AS n FROM customers",  # wrong on purpose
           "count animals": "SELECT COUNT(*) AS n FROM animals"}


class FakeModel:
    """Describes a table, then submits the query for the question's words; 'loop' never submits."""

    async def chat(self, messages, settings, tools=None, on_text=None):
        question = next(m["content"] for m in messages if m["role"] == "user")
        usage = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100, cached_tokens=800)
        if question.startswith("loop"):
            return LLMResponse({"role": "assistant", "content": "Thinking."}, usage)
        system = messages[0]["content"]
        assert "External knowledge" not in system
        done_describe = any(m["role"] == "tool" for m in messages)
        key = question.split("\n")[0]
        if not done_describe:
            table = "animals" if "Zoo" in system else "customers"
            call = {"id": "d", "type": "function", "function": {"name": "describe_table",
                                                                   "arguments": json.dumps({"table": table})}}
        else:
            call = {"id": "s", "type": "function", "function": {"name": "submit_sql", "arguments": json.dumps(
                {"sql": ANSWERS[key], "summary": f"Counted rows for '{key}' with COUNT(*)."})}}
        return LLMResponse({"role": "assistant", "content": "", "tool_calls": [call]}, usage)


def make_db(path: Path, script: str) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()


@pytest.fixture
def spider2(tmp_path, monkeypatch):
    base = tmp_path / "Spider2"
    lite = base / spider.LITE
    lite.mkdir(parents=True)
    (lite / "spider2-lite.jsonl").write_text("".join(
        json.dumps({"instance_id": i, "db": db, "question": q, "external_knowledge": k}) + "\n"
        for i, (db, q, k) in QUESTIONS.items()))
    dbs = base / spider.DATABASES
    dbs.mkdir(parents=True)
    make_db(dbs / "SHOP.sqlite", "CREATE TABLE customers (id INTEGER, name TEXT);"
                                 "INSERT INTO customers VALUES (1, 'a'), (2, 'b'), (3, 'c');")
    make_db(dbs / "zoo.sqlite", "CREATE TABLE animals (id INTEGER); INSERT INTO animals VALUES (1), (2);")
    docs = base / spider.DOCUMENTS
    docs.mkdir(parents=True)
    (docs / "defs.md").write_text("An invoice is a bill.")
    schema = base / spider.SCHEMA_DOCS / "shop"
    schema.mkdir(parents=True)
    (schema / "customers.json").write_text(json.dumps({
        "table_name": "customers", "column_names": ["id", "name"], "description": ["customer number", ""],
        "sample_rows": [{"id": 1, "name": "a"}]}))
    gold = base / spider.GOLD / "exec_result"
    gold.mkdir(parents=True)
    (gold / "local001.csv").write_text("n\n3\n")
    (gold / "local002.csv").write_text("n\n0\n")
    (gold / "local003.csv").write_text("n\n1\n")
    (gold / "local004.csv").write_text("n\n2\n")
    (base / spider.EVALUATOR).write_text(FAKE_EVALUATOR)
    split = {"dev": {"questions": ["local001", "local002", "local003"]}, "held_out": {"questions": ["local004"]}}
    monkeypatch.setattr(spider, "load_split", lambda path=None: split)
    monkeypatch.setattr(spider, "SPIDER2", base)
    monkeypatch.setattr(spider, "LOCK", tmp_path / "data.lock.json")
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(run, "current_conditions", lambda model, s2, settings=None: {"code": "abc", "data": "d1"})
    monkeypatch.setattr(run, "skill_problems", lambda settings, root=None: [])  # no knowledge/ checkout here
    monkeypatch.setattr("baseagent.core.llm.OpenAIClient", lambda: FakeModel())
    return base


def lock(spider2: Path) -> None:
    files = spider.locked_files(spider2, spider.load_examples(spider2))
    spider.LOCK.write_text(json.dumps({"repo": "x", "commit": None, "files": spider.file_hashes(spider2, files)}))


def the_run(tmp_path) -> Path:
    (folder,) = (tmp_path / "runs").iterdir()
    return folder


def test_a_dev_run_answers_writes_and_scores(spider2, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run, "QUESTION_SECONDS", 30)
    lock(spider2)
    assert run.main(["--split", "dev", "--tag", "v1", "--workers", "2"]) == 0
    folder = the_run(tmp_path)
    results = {r["instance_id"]: r for r in run.read_results(folder)}
    assert results["local001"]["status"] == "answered" and results["local001"]["rows"] == 1
    assert results["local001"]["tables_described"] == 1
    assert results["local003"]["status"] == "no_answer" and results["local003"]["stop_reason"] == "step_limit"
    assert (folder / "sql" / "local001.sql").read_text().startswith("SELECT COUNT(*)")
    assert (folder / "exec_result" / "local001.csv").read_text() == "n\n3\n"
    assert not (folder / "exec_result" / "local003.csv").exists()
    lines = [json.loads(line) for line in (folder / "scores.jsonl").read_text().splitlines()]
    scores = {s["instance_id"]: s for s in lines}
    assert {i: s["score"] for i, s in scores.items()} == {"local001": 1, "local002": 0, "local003": 0}
    assert scores["local003"]["unscored"] == "no answer"
    summary = json.loads((folder / "summary.json").read_text())
    assert (summary["correct"], summary["questions"], summary["wrong"]) == (1, 3, ["local002", "local003"])
    assert summary["by_database"] == {"Shop": "1/3"}
    assert summary["correct_with_external_knowledge"] == "0/1"
    assert (folder / "evaluator.log").read_text().startswith("Final score: 1")
    assert json.loads((folder / "run.json").read_text())["settings"] == {"tools": "sql", "use_skills": True, "skill_areas": ["sql"]}
    out = capsys.readouterr().out
    assert "SELECT COUNT(*) AS n FROM customers" in out and "score: 1/3" in out


def test_a_run_through_the_mcp_server_answers_the_same(spider2, tmp_path, capsys, monkeypatch):
    """The MCP round's premise: the same run, direct and through the SQLite MCP server."""
    pytest.importorskip("mcp")
    monkeypatch.setattr(run, "QUESTION_SECONDS", 30)
    lock(spider2)
    assert run.main(["--split", "dev", "--tag", "d1", "--workers", "2"]) == 0
    assert run.main(["--split", "dev", "--tag", "m1", "--workers", "2", "--mcp"]) == 0
    folders = {json.loads((f / "run.json").read_text())["tag"]: f for f in (tmp_path / "runs").iterdir()}
    assert json.loads((folders["m1"] / "run.json").read_text())["sql_backend"] == "mcp"
    assert json.loads((folders["d1"] / "run.json").read_text())["sql_backend"] == "direct"
    keep = ("status", "sql", "rows", "flags", "refusals", "sql_errors", "tables_described", "queries",
            "stop_reason", "steps")

    def answers(folder):
        return {r["instance_id"]: {k: r[k] for k in keep} for r in run.read_results(folder)}

    assert answers(folders["m1"]) == answers(folders["d1"])
    assert ((folders["m1"] / "scores.jsonl").read_text().splitlines()
            == (folders["d1"] / "scores.jsonl").read_text().splitlines())
    assert "via MCP" in capsys.readouterr().out


def test_the_knowledge_document_comes_with_the_question(spider2):
    example = run.Example("local002", "Shop", "count invoices", "defs.md")
    expected = "count invoices\n\nExternal knowledge (defs.md):\n\nAn invoice is a bill."
    assert run.message_for(example, spider2) == expected
    db = run.database_for(example, spider2)
    assert db.path.name == "SHOP.sqlite" and db.schema_dir.name == "shop"


def test_held_out_shows_totals_only(spider2, tmp_path, capsys):
    lock(spider2)
    assert run.main(["--split", "held_out", "--tag", "v1"]) == 0
    out = capsys.readouterr().out
    summary = json.loads((the_run(tmp_path) / "summary.json").read_text())
    assert summary["correct"] == 1 and "wrong" not in summary and "by_database" not in summary
    assert "SELECT" not in out and "answered, 1 rows" in out


def test_no_run_starts_on_data_that_differs_from_the_lock(spider2, tmp_path, capsys):
    assert run.main(["--split", "dev"]) == 2  # no lock yet
    lock(spider2)
    (spider2 / spider.DOCUMENTS / "defs.md").write_text("changed")
    assert run.main(["--split", "dev"]) == 2
    assert "changed: spider2-lite/resource/documents/defs.md" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()
    assert run.main(["--split", "dev", "--tasks", "local001", "--unlocked"]) == 0
    assert json.loads((the_run(tmp_path) / "run.json").read_text())["unlocked"] is True


def test_resume_skips_finished_questions_and_refuses_changed_conditions(spider2, tmp_path, monkeypatch):
    lock(spider2)
    assert run.main(["--split", "dev", "--tasks", "local001,local002"]) == 0
    folder = the_run(tmp_path)
    assert run.main(["--run", str(folder)]) == 0
    assert len(run.read_results(folder)) == 2  # nothing ran twice
    monkeypatch.setattr(run, "current_conditions", lambda model, s2, settings=None: {"code": "new", "data": "d1"})
    assert run.main(["--run", str(folder)]) == 2


def test_an_answer_whose_query_fails_when_run_again_scores_zero(spider2, tmp_path):
    example = run.Example("local001", "Shop", "count customers")
    folder = tmp_path / "r"
    folder.mkdir()
    results = [{"instance_id": "local001", "status": "answered", "sql": "SELECT nope FROM customers"}]
    scores = run.score_run(folder, [example], results, spider2)
    assert scores == {"local001": 0}
    line = json.loads((folder / "scores.jsonl").read_text())
    assert line["unscored"].startswith("query failed when run again")


REAL = spider.SPIDER2


@pytest.mark.skipif(not (REAL / spider.EVALUATOR).is_file(), reason="no Spider2 clone next to the repo")
def test_the_real_evaluator_scores_a_made_up_example(tmp_path):
    """Spider2's own evaluate.py, its gold folder replaced by a made-up one: the stub lets it
    import, and its ids file is read the way the runner reads it."""
    base = tmp_path / "Spider2"
    lite = base / spider.LITE
    (lite / "evaluation_suite" / "gold" / "exec_result").mkdir(parents=True)
    (lite / "evaluation_suite" / "evaluate.py").write_bytes((REAL / spider.EVALUATOR).read_bytes())
    (lite / "spider2-lite.jsonl").write_text(json.dumps({"instance_id": "local901", "db": "x"}) + "\n" +
                                            json.dumps({"instance_id": "local902", "db": "x"}) + "\n")
    gold = lite / "evaluation_suite" / "gold"
    (gold / "spider2lite_eval.jsonl").write_text(
        json.dumps({"instance_id": "local901", "condition_cols": [], "ignore_order": True}) + "\n" +
        json.dumps({"instance_id": "local902", "condition_cols": [], "ignore_order": True}) + "\n")
    (gold / "exec_result" / "local901.csv").write_text("name,total\nAnn,12.5\nBo,3.0\n")
    (gold / "exec_result" / "local902.csv").write_text("n\n7\n")
    pred = tmp_path / "run" / "exec_result"
    pred.mkdir(parents=True)
    (pred / "local901.csv").write_text("customer,total\nBo,3.004\nAnn,12.5\n")  # names and order may differ
    (pred / "local902.csv").write_text("n\n8\n")
    assert run.official_scores(pred, base, tmp_path / "eval.log") == {"local901": 1, "local902": 0}


def test_a_run_needs_the_skill_areas_it_asks_for(tmp_path):
    settings = {"tools": "sql", "use_skills": True, "skill_areas": ["sql"]}
    assert run.skill_problems(settings, tmp_path) == [
        "knowledge/skills/sql has no skills (git submodule update --init knowledge)"]
    skill = tmp_path / "knowledge" / "skills" / "sql" / "answer-table-shape"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: answer-table-shape\ndescription: d\n---\n")
    assert run.skill_problems(settings, tmp_path) == []
    assert run.skill_problems({"tools": "sql", "use_skills": False}, tmp_path / "nowhere") == []
    assert run.SETTINGS == settings  # v2's agent: sql skills on, the DABStep ones off
