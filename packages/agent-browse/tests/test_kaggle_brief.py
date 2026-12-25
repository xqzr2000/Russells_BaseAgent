"""The fixed-field Kaggle brief and the note argument, with a scripted model (no network)."""

import asyncio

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
    assert "kaggle.com competition page" in capsys.readouterr().out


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
