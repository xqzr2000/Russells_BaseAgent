"""evals/manifest.py: what a benchmark run ran on, checked before a run is continued."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from baseagent import BaseAgent, tool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
import manifest  # noqa: E402

SPEC = importlib.util.spec_from_file_location("dabstep_run_m", ROOT / "evals" / "dabstep" / "run.py")
run = importlib.util.module_from_spec(SPEC)
sys.modules["dabstep_run_m"] = run
SPEC.loader.exec_module(run)


@tool
def ping() -> str:
    """Answer pong."""
    return "pong"


@tool
def pong() -> str:
    """Answer ping."""
    return "ping"


class Small(BaseAgent):
    name = "manifest-test"
    prompt = "You are small."
    tools_ = [ping]

    def system_prompt(self) -> str:
        return self.prompt

    def get_tools(self):
        return self.tools_


BASE = {"code": "abc1234", "skills": "9ba702e", "data": "d1", "agent_prompt": "p1",
        "agent_tools": "t1", "agent_settings": {"model": "gpt-6-luna", "max_steps": 30}}


def test_same_conditions_have_no_differences():
    assert manifest.differences(BASE, dict(BASE)) == ([], [])


def test_each_change_is_named():
    now = {**BASE, "data": "d2", "agent_prompt": "p2",
           "agent_settings": {"model": "gpt-6-luna", "max_steps": 40}}
    changes, unchecked = manifest.differences(BASE, now)
    assert changes == ["data d1 -> d2", "agent_prompt p1 -> p2", "setting max_steps: 30 -> 40"]
    assert unchecked == []


def test_lost_skills_or_data_are_changes():
    changes, _ = manifest.differences(BASE, {**BASE, "skills": None, "data": None})
    assert changes == ["skills 9ba702e -> missing", "data d1 -> missing"]


def test_what_cannot_be_compared_is_reported_not_passed_silently():
    assert manifest.differences(None, BASE) == ([], ["all conditions (the run started before they were recorded)"])
    old = {k: v for k, v in BASE.items() if k not in ("agent_prompt", "agent_tools")}
    assert manifest.differences(old, BASE) == ([], ["agent_prompt", "agent_tools"])
    assert manifest.differences({**BASE, "code": "unknown"}, BASE) == ([], ["code"])


async def test_fingerprint_changes_with_the_prompt_tools_and_settings():
    first = await manifest.fingerprint_of(Small, Small.make_settings(model="gpt-6-luna"))
    again = await manifest.fingerprint_of(Small, Small.make_settings(model="gpt-6-luna"))
    assert first == again

    class OtherPrompt(Small):
        prompt = "You are small and careful."

    class OtherTools(Small):
        tools_ = [ping, pong]

    prompt = await manifest.fingerprint_of(OtherPrompt, Small.make_settings(model="gpt-6-luna"))
    tools = await manifest.fingerprint_of(OtherTools, Small.make_settings(model="gpt-6-luna"))
    steps = await manifest.fingerprint_of(Small, Small.make_settings(model="gpt-6-luna", max_steps=7))
    assert prompt["agent_prompt"] != first["agent_prompt"] and prompt["agent_tools"] == first["agent_tools"]
    assert tools["agent_tools"] != first["agent_tools"] and tools["agent_prompt"] == first["agent_prompt"]
    assert steps["agent_settings"]["max_steps"] == 7 and steps["agent_prompt"] == first["agent_prompt"]


def test_dabstep_conditions_are_stable_without_a_model_call():
    first = run.current_conditions("gpt-6-luna")
    assert set(first) == {"code", "skills", "data", "agent_prompt", "agent_tools", "agent_settings"}
    assert run.current_conditions("gpt-6-luna") == first
    assert first["agent_settings"]["max_steps"] == 30  # the analyst's own default


def test_dabstep_refuses_to_continue_when_a_condition_changed(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "v6-dev"
    run_dir.mkdir()
    meta = {"name": "v6-dev", "split": "dev", "tag": "v6", "model": "gpt-6-luna", "tasks": None,
            "limit": None, "commit": "abc1234", "skills_commit": "9ba702e", "conditions": BASE}
    (run_dir / "run.json").write_text(json.dumps(meta))
    monkeypatch.setattr(run, "current_conditions", lambda model: {**BASE, "agent_prompt": "p2"})
    assert run.main(["--run", str(run_dir)]) == 2
    assert "agent_prompt p1 -> p2" in capsys.readouterr().out
    assert "continued_on" not in json.loads((run_dir / "run.json").read_text())
