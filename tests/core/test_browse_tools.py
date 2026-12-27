"""Jack's read_kaggle_page tool, with the browsing run faked (no browser, no API calls)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from baseagent.core.browse_tools import read_kaggle_page
from baseagent.core.delegation import PROMPT_SHOWN_TURN, SubAgentPool, delegate
from baseagent.core.events import ToolProgress
from baseagent.core.tools import ToolContext, ToolError

TITANIC = "https://www.kaggle.com/competitions/titanic"
CARDS = "https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification"
BRIEF = {"competition": "Titanic", "task": "Predict survival", "metric": "accuracy",
         "data_files": ["train.csv", "test.csv", "gender_submission.csv"],
         "submission_format": "Like gender_submission.csv", "rules": ["Maximum team size is 10."],
         "sources": [TITANIC, TITANIC + "/data"]}


DATASET = {"dataset": "Cards", "about": "Photos of single cards", "files": ["train", "cards.csv"],
           "labels": "53 classes", "trained_models": ["53cards.h5"], "sources": [CARDS]}


def context(turn=1):
    events = []

    async def emit(event):
        events.append(event)

    return ToolContext(SimpleNamespace(state={}, emit=emit), "call-1", turn=turn), events


@pytest.fixture
def fake_read(monkeypatch):
    calls = {}

    async def read(url, *, client, step_cap, price_source, progress, **kwargs):
        calls.update(url=url, model=client.model, step_cap=step_cap)
        progress("opening the given page: www.kaggle.com")
        progress("step 1/8: clicking [25] (noted)")
        result = SimpleNamespace(answered=True, stop_reason="answered", error="", data=DATASET if "/datasets/" in url else BRIEF,
                                 summary="## Titanic\n- Metric: accuracy",
                                 sources=[SimpleNamespace(url=u) for u in BRIEF["sources"]])
        recorder = SimpleNamespace(path="runs/browse/2026-12-25/x.json",
                                   summary_line=lambda: "browse run x: 2 steps, answered")
        return result, recorder

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("BROWSE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr("agent_browse.kaggle.read_kaggle_page", read)
    return calls


@pytest.mark.parametrize("url", ["http://www.kaggle.com/competitions/titanic",
                                 "https://www.kaggle.com/datasets",
                                 "https://www.kaggle.com/competitions",
                                 "https://kaggle.com.evil.example/competitions/titanic",
                                 "https://example.com/datasets/x/y"])
async def test_other_links_are_refused_and_hold_nothing_back(url, fake_read):
    ctx, _ = context()
    with pytest.raises(ToolError):
        await read_kaggle_page.handler(url=url, ctx=ctx)
    assert fake_read == {} and PROMPT_SHOWN_TURN not in ctx.state


async def test_the_brief_comes_back_with_progress_and_is_kept_for_delegation(fake_read):
    ctx, events = context()
    result = await read_kaggle_page.handler(url=TITANIC, ctx=ctx)
    assert fake_read == {"url": TITANIC, "model": "gpt-6-luna", "step_cap": 8}
    assert [e.message for e in events if isinstance(e, ToolProgress)] == [
        "opening the given page: www.kaggle.com", "step 1/8: clicking [25] (noted)"]
    assert result.content.startswith("## Titanic\n- Metric: accuracy")
    assert "Pages read: https://www.kaggle.com/competitions/titanic, " in result.content
    assert "Run log: runs/browse/2026-12-25/x.json" in result.content
    assert "Not found on the page" not in result.content
    assert "ask the user to attach them to the chat" in result.content  # no account, so no competition files


async def test_a_dataset_link_brings_its_download_link_and_the_rules_for_the_prompt(fake_read):
    ctx, _ = context()
    result = await read_kaggle_page.handler(url=CARDS + "/data", ctx=ctx)
    assert fake_read["url"] == CARDS + "/data"
    assert f"- Data: {CARDS} (keep this link in the prompt" in result.content
    rules = " ".join(result.content.split())
    assert "it is checked, not trusted" in rules
    # First live run: the test images were to pick the model and then to score it.
    assert "score it on the validation data first" in rules
    assert "Only the chosen model is then tested, once, on the test data" in rules
    # ... a rank-only model was named for a 53-class goal, and the page's pixel range was dropped.
    assert "whose classes or target match the goal" in rules and "pixel range" in rules
    assert '"Choices I made"' in result.content


async def test_what_the_page_did_not_say_is_named(fake_read, monkeypatch):
    monkeypatch.setitem(DATASET, "labels", "")
    ctx, _ = context()
    result = await read_kaggle_page.handler(url=CARDS, ctx=ctx)
    assert "Not found on the page: labels." in result.content


async def test_delegating_waits_for_the_users_next_message(fake_read, monkeypatch):
    """The user approves the prompt first: refused in the reply that read the page, open after it."""
    ctx, _ = context(turn=3)
    ctx.agent.subagents = SubAgentPool(ctx.agent)
    await read_kaggle_page.handler(url=CARDS, ctx=ctx)
    with pytest.raises(ToolError, match="approves the task prompt"):
        await delegate("data_scientist", "Train a model", ctx)

    reached = []
    monkeypatch.setattr(SubAgentPool, "get", lambda self, name: reached.append(name) or (_ for _ in ()).throw(ToolError("stop")))
    later = ToolContext(ctx.agent, "call-2", turn=4)
    with pytest.raises(ToolError, match="stop"):
        await delegate("data_scientist", "Train a model", later)
    assert reached == ["data_scientist"]


async def test_a_missing_key_is_a_tool_error_not_a_crash(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ctx, _ = context()
    with pytest.raises(ToolError, match="OPENAI_API_KEY"):
        await read_kaggle_page.handler(url=TITANIC, ctx=ctx)


def test_jack_has_the_tool_and_is_told_to_read_first():
    from baseagent.agents.coordinator import SYSTEM_PROMPT, CoordinatorAgent

    assert "read_kaggle_page" in [t.name for t in CoordinatorAgent.get_tools(SimpleNamespace(
        subagents=SimpleNamespace(available=lambda: {})))]
    prompt = SYSTEM_PROMPT.replace("\n", " ")
    assert "call `read_kaggle_page` with it first" in prompt and "only after the user approves" in prompt
