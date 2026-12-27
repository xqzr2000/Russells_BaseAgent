"""Progress lines from the browsing loop, and Pydantic AI's banner kept quiet."""

import asyncio
import os

from agent_browse.agent import describe_action, run_browse
from agent_browse.runlog import RunRecorder
from test_browse_agent import FakeBrowser, scripted


def test_pydantic_ai_banner_and_version_check_are_off():
    import agent_browse  # noqa: F401

    assert os.environ.get("PYDANTIC_AI_NO_BANNER") == "1"
    assert os.environ.get("PYDANTIC_AI_NO_VERSION_CHECK") == "1"


def test_browse_loop_reports_each_step(tmp_path):
    lines = []
    model, _ = scripted(("web_search", {"query": "acme x1"}), ("click", {"ref": 1}), "answer")
    asyncio.run(run_browse("Research Acme X1", model=model, recorder=RunRecorder(task="t", runs_dir=tmp_path),
                           browser_factory=FakeBrowser, step_cap=8, progress=lines.append))
    assert lines == [
        "step 1/8: thinking",
        'step 1/8: searching "acme x1"',
        "step 2/8: deciding what to do next",
        "step 2/8: clicking [1]",
        "step 3/8: deciding what to do next",
    ]


def test_a_broken_progress_callback_does_not_break_the_run(tmp_path):
    def boom(text):
        raise RuntimeError("terminal gone")

    model, _ = scripted(("web_search", {"query": "acme x1"}), "answer")
    result = asyncio.run(run_browse("t", model=model, recorder=RunRecorder(task="t", runs_dir=tmp_path),
                                    browser_factory=FakeBrowser, progress=boom))
    assert result.answered


def test_describe_action():
    assert describe_action("open_page", {"url": "https://www.example.com/a?b=1"}) == "opening www.example.com"
    assert describe_action("type_text", {"ref": 3, "text": "x"}) == "typing into [3]"
    assert describe_action("read_page", {}) == "rereading the page"
