"""The data analyst's lessons: the draw, the answer check, the one-step pace and the handoff.

Offline: a real Python kernel runs, the model is scripted (no API calls).
"""

from __future__ import annotations

import json
from collections import Counter

import pytest
from fastapi.testclient import TestClient

from baseagent import ScriptedLLM
from baseagent.agents.analyst import agent as analyst_module
from baseagent.agents.analyst import benchmark_tasks
from baseagent.agents.analyst.agent import AnalystAgent
from baseagent.agents.analyst.lesson import AnalystLessonAgent, fenced
from baseagent.core.workspace import Workspace
from baseagent.server.app import create_app

COUNTRY = "Answer must be just the country code. If there is no answer, respond with 'Not Applicable'."
DEV = [{"task_id": "5", "question": "Which issuing country has the most transactions?", "guidelines": COUNTRY,
        "level": "easy", "answer": "NL"}]
HIDDEN = [
    {"task_id": "5", "question": "Which issuing country has the most transactions?", "guidelines": COUNTRY,
     "level": "easy", "answer": ""},
    {"task_id": "60", "question": "Which country is second?", "guidelines": COUNTRY, "level": "hard", "answer": ""},
    {"task_id": "61", "question": "Which country is last?", "guidelines": COUNTRY, "level": "hard", "answer": ""},
    {"task_id": "62", "question": "Which country is new?", "guidelines": COUNTRY, "level": "hard", "answer": ""},
]
COUNT = "df = pd.read_csv('datasets/dabstep/payments.csv')\nprint(df.issuing_country.value_counts())"


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A small DABStep download and two of our scored runs, in a folder standing in for the repo."""
    root = tmp_path / "repo"
    data = root / "data" / "dabstep" / "data"
    jsonl(data / "tasks" / "dev.jsonl", DEV)
    jsonl(data / "tasks" / "all.jsonl", HIDDEN)
    (data / "context").mkdir()
    (data / "context" / "payments.csv").write_text(
        "psp_reference,issuing_country,eur_amount\n1,NL,10.0\n2,NL,20.5\n3,BE,7.25\n")
    (data / "context" / "manual.md").write_text("# Manual\nAsk run_python for the rest.\n")
    scores = root / "runs" / "dabstep" / "scores" / "data" / "task_scores"

    def scored(agent, answers):
        sid = f"xqzr2000-{agent}"
        jsonl(scores / f"v1__{sid}__13-12-2026.jsonl",
              [{"submission_id": sid, "task_id": t, "agent_answer": a, "score": s} for t, a, s in answers])

    scored("Jack-v4", [("60", "BE", True), ("61", "FR", False)])
    scored("Jack-v5", [("60", "NL", False), ("61", "IT", False)])
    # Another team's file must never be used, wherever it came from.
    jsonl(scores / "v1__someone-else__13-12-2026.jsonl",
          [{"submission_id": "someone-else", "task_id": "61", "agent_answer": "SE", "score": True}])
    monkeypatch.setattr(analyst_module, "ROOT", root)
    monkeypatch.setattr(benchmark_tasks, "ROOT", root)
    return root


def call(name, args=None, call_id="c0"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args or {})}}]}


def say(text):
    return {"role": "assistant", "content": text}


def step(code=COUNT, title="Count the payments"):
    return call("show_step", {"title": title, "why": "The question asks for a count.", "code": code})


def submit(answer="NL"):
    return call("submit_answer", {"answer": answer, "summary": "Counted payments.csv rows by issuing_country."})


# ---------------------------------------------------------------- draw and check

def test_every_question_is_in_the_pool_once_and_the_answer_isnt(repo):
    tasks = benchmark_tasks.all_tasks()
    assert [t.task_id for t in tasks] == ["5", "60", "61", "62"]  # 5 is in both files
    assert not any(hasattr(t, "answer") for t in tasks)


def test_the_draw_reaches_every_question(repo):
    drawn = Counter(benchmark_tasks.draw().task_id for _ in range(400))
    assert set(drawn) == {"5", "60", "61", "62"} and max(drawn.values()) < 200


@pytest.mark.parametrize("wanted", ["60", "DABStep 60", "task 60, please"])
def test_find_a_question_by_number(repo, wanted):
    assert benchmark_tasks.find(wanted).task_id == "60"


def test_unknown_number_and_missing_data(repo):
    with pytest.raises(KeyError, match="no DABStep question"):
        benchmark_tasks.find("999")
    (repo / "data" / "dabstep" / "data" / "tasks" / "all.jsonl").unlink()
    with pytest.raises(benchmark_tasks.TasksMissing, match="make lesson-data"):
        benchmark_tasks.draw()


@pytest.mark.parametrize("task_id, answer, status", [
    ("5", "NL", "right"), ("5", "BE", "wrong"),  # published answer
    ("60", "BE", "right"), ("60", "be ", "right"),  # our own right answer
    ("60", "NL", "wrong"), ("60", "FR", "wrong"),  # marked wrong before; differs from the right one
    ("61", "FR", "wrong"),  # never right: only a repeated wrong answer is known
    ("61", "SE", "unchecked"),  # another team got it right: not our business
    ("62", "NL", "unchecked"),  # in none of our files
])
def test_check(repo, task_id, answer, status):
    verdict = benchmark_tasks.check(benchmark_tasks.find(task_id), answer)
    assert verdict.status == status
    if task_id == "60" and status == "wrong":
        assert "BE" not in verdict.how  # the right answer never leaves the module


# ---------------------------------------------------------------- the lesson

@pytest.fixture
def lesson(repo, tmp_path):
    def make(script):
        return AnalystLessonAgent(ScriptedLLM(script), log_dir=tmp_path / "runs", session_id="s1",
                                  workspace=Workspace(repo / "workspace" / "s1"))
    return make


def tool_ends(agent, turn=None):
    return [e for e in agent.transcript if e["type"] == "tool_end" and turn in (None, e["turn"])]


async def test_a_whole_lesson(lesson, tmp_path):
    agent = lesson([
        call("draw_task", {"task": "5"}), say("We need the country with the most payments. Shall I start?"),
        step(), say("**What this tells us:** NL leads."),
        say("My answer is NL. Say submit when you're ready."),
        submit(), say("It was right."),
    ])
    try:
        opened = await agent.run("Show me DABStep 5")
        assert opened.final_text.endswith("Shall I start?")  # a plain reply ends the message
        await agent.run("next")
        await agent.run("next")
        done = await agent.run("ok, submit it")
    finally:
        await agent.close()
    assert done.final_text == "It was right."
    question, shown, verdict = [e["attachments"][0]["data"] for e in tool_ends(agent)]
    assert question.startswith("**The one you asked for: DABStep 5 (easy)**") and "> Guidelines:" in question
    assert shown.startswith("**Step 1 · Count the payments**") and "```python\ndf = pd.read_csv" in shown
    assert "NL    2" in shown.split("**Result**")[1]
    # The evidence from an earlier message still counts, so NL isn't refused as unseen.
    assert verdict.startswith("**Submitted: Right**") and "`NL`" in verdict
    assert agent.state["submission"]["refusals"] == 0

    saved = list((tmp_path / "runs" / "lessons").glob("*-dabstep-5.json"))
    assert len(saved) == 1
    record = json.loads(saved[0].read_text())
    assert record["verdict"]["status"] == "right" and record["submission"]["answer"] == "NL"
    assert record["drawn_at_random"] is False and [s["title"] for s in record["steps"]] == ["Count the payments"]
    assert record["events"][-1]["final_text"] == "It was right."


async def test_one_step_per_message_and_none_while_presenting(lesson):
    agent = lesson([
        call("draw_task"), step(), say("Here is the question."),
        step(), step(title="Too fast"), say("One step."),
        step(title="Second"), say("Two."),
    ])
    try:
        await agent.run("Show me a task")
        await agent.run("next")
        await agent.run("next")
    finally:
        await agent.close()
    errors = [e["content"] for e in tool_ends(agent) if e["is_error"]]
    assert len(errors) == 2 and "only explains the question" in errors[0] and "One step per message" in errors[1]
    assert [s["title"] for s in agent.lesson["steps"]] == ["Count the payments", "Second"]
    assert agent.lesson["drawn"] is True


async def test_a_failed_step_can_be_fixed_in_the_same_message(lesson):
    agent = lesson([call("draw_task"), say("The question."), step("print(nothing)"), step(), say("Fixed.")])
    try:
        await agent.run("Show me a task")
        await agent.run("next")
    finally:
        await agent.close()
    failed, fixed = tool_ends(agent, turn=2)
    assert failed["is_error"] and "NameError" in failed["content"] and not failed["attachments"]
    assert not fixed["is_error"] and fixed["attachments"][0]["title"] == "Step 1"


async def test_submitting_needs_the_users_word_and_happens_once(lesson):
    agent = lesson([
        call("draw_task", {"task": "60"}), say("The question."),
        step(), submit("NL"), say("Say submit."),
        submit("NL"), submit("BE"), say("It was wrong."),
    ])
    try:
        await agent.run("DABStep 60")
        await agent.run("next")
        assert agent.lesson["verdict"] is None
        await agent.run("submit")
    finally:
        await agent.close()
    early = tool_ends(agent, turn=2)[-1]
    assert early["is_error"] and "hasn't said" in early["content"]
    verdict, again = tool_ends(agent, turn=3)
    assert "Verdict: wrong" in verdict["content"] and "BE" not in json.dumps(verdict)
    assert again["is_error"] and "only once" in again["content"]
    assert agent.lesson["submission"]["answer"] == "NL"


async def test_a_new_question_starts_clean(lesson, tmp_path):
    agent = lesson([
        call("draw_task", {"task": "5"}), say("One."), step("secret = 1\nprint('NL')"), say("Step."),
        call("draw_task", {"task": "60"}), say("Two."),
        step("print('secret' in globals())"), say("Step."),
        submit("NL"), submit("BE"), say("Closed."),
    ])
    try:
        for message in ("5", "next", "another", "next", "submit"):
            await agent.run(message)
    finally:
        await agent.close()
    assert agent.lesson["steps"][0]["result"] == "False"  # a new Python session
    refused, _ = tool_ends(agent, turn=5)
    assert refused["is_error"] and "not in any tool output" in refused["content"]  # no old evidence
    assert len(list((tmp_path / "runs" / "lessons").glob("*.json"))) == 2


async def test_answer_files_network_and_programs_are_off_limits(lesson, repo):
    tries = {
        "dev answers": f"open({str(repo / 'data/dabstep/data/tasks/dev.jsonl')!r}).read()",
        "through the link": "open('datasets/dabstep/../../../../data/dabstep/data/tasks/dev.jsonl').read()",
        "pandas": f"pd.read_json({str(repo / 'data/dabstep/data/tasks/dev.jsonl')!r}, lines=True)",
        "scores": f"import os; os.listdir({str(repo / 'runs/dabstep/scores/data/task_scores')!r})",
        "a program": "import subprocess; subprocess.run(['ls'])",
        "a shell": "import os; os.system('ls')",
        "the network": "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9')",
    }
    agent = lesson([])
    try:
        await agent.ensure_ready()
        await agent.ensure_kernel()
        for name, code in tries.items():
            result = await agent.kernel.execute(code)
            assert "PermissionError" in (result.error or "") or "without the network" in (result.error or ""), name
        fine = await agent.kernel.execute(COUNT + "\nopen('notes.txt', 'w').write('x'); print(open('notes.txt').read())")
        assert fine.ok, fine.text()
    finally:
        await agent.close()


async def test_shared_tools_name_the_lessons_own_tool(lesson):
    agent = lesson([call("draw_task"), call("read_file", {"path": "datasets/dabstep/manual.md"}), say("Read.")])
    try:
        await agent.run("Show me a task")
    finally:
        await agent.close()
    assert "Ask show_step for the rest" in tool_ends(agent)[-1]["content"]


def test_the_unattended_analyst_is_unchanged():
    assert not issubclass(AnalystAgent, AnalystLessonAgent)
    analyst = AnalystAgent(ScriptedLLM([]))
    assert [t.name for t in analyst.get_tools()] == ["read_file", "run_python", "submit_answer"]
    assert "show_step" not in analyst.system_prompt() and not AnalystAgent.handoff_target


def test_the_lesson_prompt_keeps_the_question_and_the_helpers(lesson):
    agent = lesson([])
    assert "No question has been drawn yet" in agent.system_prompt()
    agent.start_lesson(benchmark_tasks.find("60"), True, turn=1)
    prompt = agent.system_prompt()
    assert "Which country is second?" in prompt and "match_pairs(records, rules, {rule_field" in prompt
    assert "run_python" not in prompt and "{" not in prompt.replace("{rule_field: record_column}", "")


def test_fences_survive_backticks():
    assert fenced("a\n```\nb").startswith("````\n")


# ---------------------------------------------------------------- from Jack, over the server

def events_of(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_jack_draws_a_question_and_hands_over(repo, tmp_path):
    llm = ScriptedLLM([
        call("draw_task"),  # Jack
        say("Here is what it asks. Shall I start?"),  # the analyst, in the same reply
        step(), say("**What this tells us:** NL leads."),
        call("draw_task", {"task": "60"}), say("A new one."),  # he keeps the chat for the next question
    ])
    app = create_app(llm=llm, log_dir=tmp_path / "runs", workspace_dir=repo / "workspace")
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"agent": "coordinator"}).json()["id"]

        def send(text):
            return events_of(client.post(f"/api/sessions/{sid}/messages", json={"content": text}))

        first = send("Show me a data analyst task")
        jack, analyst = [e for e in first if e["type"] == "turn_end"]
        assert jack["final_text"].startswith("**Drawn at random: DABStep ") and "> Guidelines:" in jack["final_text"]
        assert analyst["final_text"].endswith("Shall I start?")
        handoff = next(e for e in first if e["type"] == "handoff")
        assert handoff["to_agent"] == "analyst_lesson" and handoff["title"] == "Data analyst (lesson)"
        assert "payload" not in handoff

        second = send("next")
        assert {e["agent"] for e in second if e["type"] == "turn_start"} == {"analyst_lesson"}
        card = next(e for e in second if e["type"] == "tool_end")
        assert not card["is_error"] and card["attachments"][0]["title"] == "Step 1"

        third = send("another one")
        assert third[-1]["final_text"] == "A new one."

    jack_tools = [t["function"] for t in llm.requests[0]["tools"]]
    assert "draw_task" in [t["name"] for t in jack_tools]
    assert "analyst_lesson" not in next(t for t in jack_tools if t["name"] == "handoff")["description"]


def test_jack_says_how_to_get_the_data(repo, tmp_path):
    (repo / "data" / "dabstep" / "data" / "tasks" / "dev.jsonl").unlink()
    llm = ScriptedLLM([call("draw_task"), say("The questions aren't here yet: run make lesson-data.")])
    app = create_app(llm=llm, log_dir=tmp_path / "runs", workspace_dir=repo / "workspace")
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"agent": "coordinator"}).json()["id"]
        events = events_of(client.post(f"/api/sessions/{sid}/messages", json={"content": "Show me a task"}))
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["is_error"] and "make lesson-data" in end["content"]
    assert not any(e["type"] == "handoff" for e in events)


@pytest.mark.parametrize("agent", ["analyst", "analyst_lesson"])
def test_changing_settings_keeps_an_analyst_chat_working(repo, tmp_path, agent):
    app = create_app(llm=ScriptedLLM([say("Hello.")]), log_dir=tmp_path / "runs", workspace_dir=repo / "workspace")
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"agent": agent}).json()["id"]
        assert client.patch(f"/api/sessions/{sid}/settings", json={"max_steps": 9}).status_code == 200
        events = events_of(client.post(f"/api/sessions/{sid}/messages", json={"content": "hi"}))
    assert events[-1]["stop_reason"] == "final", events[-1]
