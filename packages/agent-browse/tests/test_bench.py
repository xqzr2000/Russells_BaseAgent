"""The fixed-page browsing benchmark: grading, run logs and the report (no network)."""

import asyncio
import json

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agent_browse import bench
from agent_browse.agent import BrowseResult, Source
from agent_browse.core import Element, PageSnapshot
from agent_browse.traj import load_runs, report

TASK = bench.BenchTask(
    id="demo-metric",
    start_url="https://www.kaggle.com/competitions/demo",
    question="What metric does this competition use?",
    expect=(("rmse", "root mean squared error"), ("log",)),
    site="kaggle.com",
)
EVAL_URL = "https://www.kaggle.com/competitions/demo/overview/evaluation"


def result(summary, urls=(EVAL_URL,), stop="answered", opened=None, data=None):
    return BrowseResult(stop_reason=stop, summary=summary,
                        sources=[Source(title="t", url=u) for u in urls],
                        opened=list(urls) if opened is None else list(opened), data=data)


def test_task_ids_are_unique_and_every_task_has_answers():
    ids = [t.id for t in bench.TASKS]
    assert len(ids) == len(set(ids)) == 9
    assert sum(1 for t in bench.TASKS if t.must_open) == 5
    assert sum(1 for t in bench.TASKS if t.output == "brief") == 2
    assert all(t.expect and all(group for group in t.expect) for t in bench.TASKS)
    assert all(t.start_url.startswith("https://") for t in bench.TASKS)


def test_grade_passes_with_every_group_and_a_page_on_the_site():
    verdict = bench.grade(TASK, result("Scored by Root Mean Squared Error on the log of the price."))
    assert verdict["passed"] and verdict["reasons"] == []


def test_grade_lists_every_reason_a_run_failed():
    verdict = bench.grade(TASK, result("It uses accuracy.", urls=("https://elsewhere.example/x",),
                                       stop="step_cap"))
    assert not verdict["passed"]
    assert verdict["reasons"] == ["stopped: step_cap", "answer missing: rmse, log",
                                  "no cited page on kaggle.com that the browser opened"]


def test_subdomains_count_as_the_site_but_lookalikes_do_not():
    assert bench._host_matches("https://www.kaggle.com/x", "kaggle.com")
    assert not bench._host_matches("https://kaggle.com.evil.example/x", "kaggle.com")
    assert not bench._host_matches("https://notkaggle.com/x", "kaggle.com")


class Provider:
    name, label, quota_notice = "zai", "Z.ai", "quota"


class Client:
    provider, model, reasoning_effort, api_key = Provider(), "glm-test", None, "sk-test-key-123"

    def prices(self, model=None):
        return 0.15, 0.50

    def pydantic_model(self, model=None):
        def answer(messages, info):
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart("click", {"ref": 1})])
            return ModelResponse(parts=[TextPart(f"Root mean squared error on the log price. {EVAL_URL}")])
        return FunctionModel(answer)

    def pydantic_settings(self):
        return None


class KaggleBrowser:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def open(self, url):
        return PageSnapshot(url=url, title="Demo | Kaggle", text="Overview " * 20,
                            elements=[Element(ref=1, role="link", name="Evaluation", href=EVAL_URL)],
                            total_elements=1, total_text_chars=180)

    async def click(self, ref):
        return PageSnapshot(url=EVAL_URL, title="Evaluation | Kaggle",
                            text="Submissions are evaluated on RMSE between the log of the predicted "
                                 "and observed price.", total_text_chars=90)


def test_a_bench_run_writes_its_grade_into_the_run_log_and_the_report(tmp_path, monkeypatch):
    monkeypatch.setenv("BROWSE_RUNS_DIR", str(tmp_path))
    lines = []
    verdict, recorder = asyncio.run(bench.run_task(
        TASK, client=Client(), step_cap=4, price_source="test", out=lines.append,
        browser_factory=KaggleBrowser))
    assert verdict["passed"], verdict
    assert lines[0] == "demo-metric> … opening the given page: www.kaggle.com"
    saved = json.loads(recorder.path.read_text())
    assert saved["bench"]["task"] == "demo-metric" and saved["bench"]["passed"] is True
    assert saved["settings"]["agent"] == "browse-bench"
    assert "-bench-demo-metric-" in saved["session"]
    assert "sk-test-key-123" not in recorder.path.read_text()
    assert bench.verdict_line(verdict, recorder).startswith("PASS demo-metric: 2 steps, 2 tools")
    text = report([tmp_path])
    assert "Bench: 1/1 passed." in text and "| PASS demo-metric |" in text
    assert load_runs([tmp_path])[0].bench_passed is True


def test_list_needs_no_key(capsys):
    assert bench.main(["--list"]) == 0
    assert "kaggle-titanic-metric" in capsys.readouterr().out


def test_unknown_task_ids_are_refused(capsys):
    assert bench.main(["--task", "nope"]) == 2
    assert "Unknown task: nope" in capsys.readouterr().out


def test_multi_tab_tasks_fail_if_the_data_tab_was_never_reached():
    task = next(t for t in bench.TASKS if t.id == "kaggle-titanic-data-size")
    overview = "https://www.kaggle.com/competitions/titanic"
    stayed = bench.grade(task, result("The files total 93.08 kB.", urls=(overview,)))
    assert not stayed["passed"]
    assert stayed["reasons"] == ["never reached /competitions/titanic/data"]
    went = bench.grade(task, result("The files total 93.08 kB.", urls=(overview + "/data",),
                                    opened=(overview, overview + "/data")))
    assert went["passed"] and went["reached"] == [overview + "/data"]
    short_link = bench.grade(task, result("93.08 kB", urls=("https://www.kaggle.com/c/titanic/data",)))
    assert short_link["passed"]


BRIEF = {"competition": "Titanic", "task": "Predict survival", "metric": "accuracy",
         "data_files": ["train.csv", "test.csv", "gender_submission.csv"],
         "submission_format": "PassengerId,Survived as in gender_submission.csv", "rules": [],
         "sources": ["https://www.kaggle.com/competitions/titanic/data"]}


def test_brief_tasks_need_a_structured_brief_with_its_fields():
    task = next(t for t in bench.TASKS if t.id == "kaggle-titanic-competition-brief")
    data_url = "https://www.kaggle.com/competitions/titanic/data"
    text = "accuracy train.csv test.csv gender_submission.csv"
    plain = bench.grade(task, result(text, urls=(data_url,)))
    assert plain["reasons"] == ["no structured brief (answered in plain text)"]
    thin = bench.grade(task, result(text, urls=(data_url,), data={**BRIEF, "metric": "", "task": ""}))
    assert thin["reasons"] == ["brief fields empty: task, metric"]
    full = bench.grade(task, result(text, urls=(data_url,), data=BRIEF))
    assert full["passed"]
    assert "Kaggle competition brief" not in bench.task_prompt(task)
    assert bench.task_prompt(task).startswith("Write a competition brief")
