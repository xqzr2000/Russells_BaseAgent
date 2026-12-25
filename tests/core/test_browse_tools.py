"""Jack's read_competition tool, with the browsing run faked (no browser, no API calls)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from baseagent.core.browse_tools import competition_url, read_competition
from baseagent.core.events import ToolProgress
from baseagent.core.tools import ToolContext, ToolError

TITANIC = "https://www.kaggle.com/competitions/titanic"
BRIEF = {"competition": "Titanic", "task": "Predict survival", "metric": "accuracy",
         "data_files": ["train.csv", "test.csv", "gender_submission.csv"],
         "submission_format": "Like gender_submission.csv", "rules": ["Maximum team size is 10."],
         "sources": [TITANIC, TITANIC + "/data"]}


def context():
    events = []

    async def emit(event):
        events.append(event)

    return ToolContext(SimpleNamespace(state={}, emit=emit), "call-1"), events


@pytest.fixture
def fake_read(monkeypatch):
    calls = {}

    async def read(url, *, client, step_cap, price_source, progress, **kwargs):
        calls.update(url=url, model=client.model, step_cap=step_cap)
        progress("opening the given page: www.kaggle.com")
        progress("step 1/8: clicking [25] (noted)")
        result = SimpleNamespace(answered=True, stop_reason="answered", error="", data=BRIEF,
                                 summary="## Titanic\n- Metric: accuracy",
                                 sources=[SimpleNamespace(url=u) for u in BRIEF["sources"]])
        recorder = SimpleNamespace(path="runs/browse/2026-12-25/x.json",
                                   summary_line=lambda: "browse run x: 2 steps, answered")
        return result, recorder

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("BROWSE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr("agent_browse.kaggle.read_competition", read)
    return calls


@pytest.mark.parametrize("url", [TITANIC, "https://kaggle.com/c/titanic",
                                 TITANIC + "/data", " " + TITANIC + " "])
def test_competition_links_are_accepted(url):
    assert competition_url(url) == url.strip()


@pytest.mark.parametrize("url", ["http://www.kaggle.com/competitions/titanic",
                                 "https://www.kaggle.com/datasets/x/y",
                                 "https://www.kaggle.com/competitions",
                                 "https://kaggle.com.evil.example/competitions/titanic",
                                 "https://example.com/competitions/titanic"])
def test_other_links_are_refused(url):
    with pytest.raises(ToolError):
        competition_url(url)


async def test_the_brief_comes_back_with_progress_and_is_kept_for_delegation(fake_read):
    ctx, events = context()
    result = await read_competition.handler(url=TITANIC, ctx=ctx)
    assert fake_read == {"url": TITANIC, "model": "gpt-6-luna", "step_cap": 8}
    assert [e.message for e in events if isinstance(e, ToolProgress)] == [
        "opening the given page: www.kaggle.com", "step 1/8: clicking [25] (noted)"]
    assert result.content.startswith("## Titanic\n- Metric: accuracy")
    assert "Pages read: https://www.kaggle.com/competitions/titanic, " in result.content
    assert "Run log: runs/browse/2026-12-25/x.json" in result.content
    assert ctx.state["kaggle_briefs"][TITANIC]["metric"] == "accuracy"


async def test_a_missing_key_is_a_tool_error_not_a_crash(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ctx, _ = context()
    with pytest.raises(ToolError, match="OPENAI_API_KEY"):
        await read_competition.handler(url=TITANIC, ctx=ctx)


def test_jack_has_the_tool_and_is_told_to_read_first():
    from baseagent.agents.coordinator import SYSTEM_PROMPT, CoordinatorAgent

    assert "read_competition" in [t.name for t in CoordinatorAgent.get_tools(SimpleNamespace(
        subagents=SimpleNamespace(available=lambda: {})))]
    assert "call `read_competition` with it first" in SYSTEM_PROMPT
