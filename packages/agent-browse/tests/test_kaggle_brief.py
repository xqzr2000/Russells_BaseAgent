"""The fixed-field Kaggle briefs and the note argument, with a scripted model (no network)."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agent_browse import kaggle
from agent_browse.agent import run_browse
from agent_browse.core import Element, PageSnapshot
from agent_browse.runlog import RunRecorder

OVERVIEW = "https://www.kaggle.com/competitions/demo"
DATA = OVERVIEW + "/data"


class TabBrowser:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def open(self, url):
        return PageSnapshot(url=url, title="Demo | Kaggle", text="Evaluation: accuracy. " * 5,
                            elements=[Element(ref=1, role="tab", name="Data, 2 of 7")],
                            total_elements=1, total_text_chars=110)

    async def click(self, ref):
        return PageSnapshot(url=DATA, title="Demo data | Kaggle",
                            text="Files: train.csv, test.csv, sample_submission.csv", total_text_chars=50)


def brief_model(seen):
    def model(messages, info):
        seen.append(info.instructions or "")
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart("click", {"ref": 1, "note": "Metric: accuracy"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "competition": "Demo", "task": "Predict y", "metric": "accuracy",
            "data_files": ["train.csv", "test.csv", "sample_submission.csv"],
            "submission_format": "Like sample_submission.csv", "rules": [],
            "sources": [OVERVIEW, DATA, "https://elsewhere.example/x"]})])
    return model


def test_a_brief_run_returns_fields_and_keeps_notes_across_pages(tmp_path):
    seen = []
    rec = RunRecorder(task="brief", runs_dir=tmp_path)
    result = asyncio.run(run_browse(kaggle.brief_prompt(OVERVIEW), model=FunctionModel(brief_model(seen)),
                                    recorder=rec, browser_factory=TabBrowser, start_urls=(OVERVIEW,),
                                    output_type=kaggle.CompetitionBrief, step_cap=4))
    assert result.answered
    assert "Your notes so far" not in seen[0]
    assert "- Metric: accuracy" in seen[1]  # the note is in view after leaving the overview
    assert result.notes == ["Metric: accuracy"]
    assert result.data["metric"] == "accuracy" and result.data["data_files"][0] == "train.csv"
    assert result.summary.startswith("## Demo\n- Task: Predict y\n- Metric: accuracy")
    assert "- Rules:\n  - (not read)" in result.summary
    assert [s.url for s in result.sources] == [OVERVIEW, DATA]
    click = [e for e in rec.events if e["type"] == "tool_start" and e["name"] == "click"][0]
    assert click["arguments"] == {"ref": 1, "note": "Metric: accuracy"}
    import json
    saved = json.loads(rec.path.read_text())
    answer = [e for e in saved["events"] if e["type"] == "run_end"][0]["answer"]
    assert answer["data"]["metric"] == "accuracy" and answer["notes"] == ["Metric: accuracy"]


def test_missing_fields_and_markdown():
    brief = kaggle.CompetitionBrief(competition="X", task="", metric="rmse")
    assert brief.missing() == ["task", "data_files", "submission_format"]
    assert "- Data files: (not read)" in brief.to_markdown()


def test_the_command_refuses_pages_that_are_not_kaggle(capsys):
    assert kaggle.main(["https://example.com/competitions/x"]) == 2
    assert "kaggle.com competition page or dataset page" in capsys.readouterr().out


def test_a_brief_without_sources_gets_the_pages_the_browser_opened(tmp_path):
    def model(messages, info):
        if len([m for m in messages if getattr(m, "kind", "") == "response"]) == 0:
            return ModelResponse(parts=[ToolCallPart("click", {"ref": 1})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "competition": "Demo", "task": "Predict y", "metric": "accuracy",
            "data_files": ["train.csv"], "submission_format": "id,y", "sources": []})])

    rec = RunRecorder(task="brief", runs_dir=tmp_path)
    result = asyncio.run(run_browse("brief", model=FunctionModel(model), recorder=rec,
                                    browser_factory=TabBrowser, start_urls=(OVERVIEW,),
                                    output_type=kaggle.CompetitionBrief, step_cap=4))
    assert [s.url for s in result.sources] == [OVERVIEW, DATA]
    assert result.data["sources"] == [OVERVIEW, DATA]
    import json
    answer = [e for e in json.loads(rec.path.read_text())["events"] if e["type"] == "run_end"][0]["answer"]
    assert answer["sources_from_opened"] is True


def test_instructions_say_not_to_search_to_confirm_a_given_page():
    from agent_browse.agent import BROWSE_INSTRUCTIONS

    assert "Don't search the web to confirm what a page you were given already says." in BROWSE_INSTRUCTIONS


CARDS = "https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification"


@pytest.mark.parametrize("url, expected", [
    ("https://www.kaggle.com/competitions/titanic/data", ("competition", "https://www.kaggle.com/competitions/titanic")),
    ("https://kaggle.com/c/titanic", ("competition", "https://www.kaggle.com/competitions/titanic")),
    (CARDS, ("dataset", CARDS)),
    (f" {CARDS}/data?select=cards.csv#top ", ("dataset", CARDS)),
])
def test_competition_and_dataset_links_are_told_apart(url, expected):
    assert kaggle.kaggle_page(url) == expected


@pytest.mark.parametrize("url", ["https://www.kaggle.com/datasets", "https://www.kaggle.com/datasets/gpiosenka",
                                 "https://www.kaggle.com/competitions", "https://www.kaggle.com/code/x/y",
                                 "http://www.kaggle.com/datasets/x/y", "https://kaggle.com.evil.example/datasets/x/y",
                                 "not a link"])
def test_lists_and_other_pages_are_refused(url):
    with pytest.raises(ValueError):
        kaggle.kaggle_page(url)


def test_a_dataset_page_gives_a_dataset_brief_in_one_step(tmp_path, monkeypatch):
    monkeypatch.setenv("BROWSE_RUNS_DIR", str(tmp_path))
    prompts = []

    class DatasetPage(TabBrowser):
        async def open(self, url):
            return PageSnapshot(url=url, title="Cards", text="53 classes 7624 train, 265 test", total_text_chars=31)

    def model(messages, info):
        prompts.append(str(messages[0].parts[0].content))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "dataset": "Cards", "about": "Photos of single cards", "files": ["train", "test", "cards.csv"],
            "splits": "7624 train, 265 test", "labels": "53 classes",
            "trained_models": ["53cards.h5: named 100.00"], "sources": [CARDS + "/data"]})])

    client = SimpleNamespace(prices=lambda: (0.0, 0.0), provider=SimpleNamespace(name="test"), model="m",
                             reasoning_effort=None, api_key="", pydantic_model=lambda: FunctionModel(model),
                             pydantic_settings=lambda: None)
    result, recorder = asyncio.run(kaggle.read_kaggle_page(
        CARDS + "/data", client=client, step_cap=4, price_source="test", out=lambda text: None,
        browser_factory=DatasetPage))
    assert result.answered and len(prompts) == 1
    assert prompts[0].startswith("Write a brief of this Kaggle dataset")
    assert result.data["labels"] == "53 classes"
    assert "- Trained models in the dataset:\n  - 53cards.h5: named 100.00" in result.summary
    assert "- Licence: (not stated)" in result.summary
    assert json.loads(recorder.path.read_text())["settings"]["page"] == "dataset"


def test_missing_dataset_fields():
    assert kaggle.DatasetBrief(dataset="X", about="").missing() == ["about", "files", "labels"]


def test_a_linked_dataset_is_kept_in_the_competition_brief():
    brief = kaggle.CompetitionBrief(competition="X", task="t", metric="m", linked_datasets=[CARDS])
    assert f"- Linked datasets: {CARDS}\n" in brief.to_markdown()
    assert "Linked datasets" not in kaggle.CompetitionBrief(competition="X", task="t", metric="m").to_markdown()
