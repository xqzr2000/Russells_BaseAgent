"""The data analyst's lessons: the draw, the answer check, the pace, SQL questions and the handoff.

Offline: a real Python kernel runs, the model is scripted (no API calls).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections import Counter
from pathlib import Path

import nbformat
import pytest
from fastapi.testclient import TestClient

from baseagent import ScriptedLLM
from baseagent.agents.analyst import agent as analyst_module
from baseagent.agents.analyst import benchmark_tasks
from baseagent.agents.analyst import lesson as lesson_module
from baseagent.agents.analyst import lesson_notebook
from baseagent.agents.analyst.cards import query_blocks, table_block
from baseagent.agents.analyst.agent import AnalystAgent
from baseagent.agents.analyst.lesson import AnalystLessonAgent
from baseagent.agents.analyst.sql import QueryResult
from baseagent.agents.data_science.kernel import KernelSandbox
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
    tasks = benchmark_tasks.dabstep_tasks()
    assert [t.task_id for t in tasks] == ["5", "60", "61", "62"]  # 5 is in both files
    assert not any(hasattr(t, "answer") for t in tasks)


def test_the_draw_reaches_every_question(repo):
    drawn = Counter(benchmark_tasks.draw()[0].task_id for _ in range(400))
    assert set(drawn) == {"5", "60", "61", "62"} and max(drawn.values()) < 200


@pytest.mark.parametrize("wanted", ["60", "DABStep 60", "task 60, please"])
def test_find_a_question_by_number(repo, wanted):
    assert benchmark_tasks.find(wanted).task_id == "60"


def test_unknown_number_and_missing_data(repo):
    with pytest.raises(KeyError, match="no question '999'"):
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


def card_of(event):
    assert [a["kind"] for a in event["attachments"]] in (["card"], ["card", "file"])  # file: the notebook
    return json.loads(event["attachments"][0]["data"])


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
    question, shown, verdict = [card_of(e) for e in tool_ends(agent)]
    assert question["type"] == "question" and question["label"] == "DABStep 5 (easy)"
    assert question["how"] == "The one you asked for" and question["guidelines"] == COUNTRY
    assert (shown["type"], shown["number"], shown["title"]) == ("step", 1, "Count the payments")
    assert shown["code"] == COUNT and shown["language"] == "python"
    assert shown["result"][0]["type"] == "text" and "NL    2" in shown["result"][0]["text"]
    # The evidence from an earlier message still counts, so NL isn't refused as unseen.
    assert (verdict["type"], verdict["status"], verdict["answer"]) == ("verdict", "right", "NL")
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
    assert all(e["quiet"] for e in tool_ends(agent) if e["is_error"])  # nothing happened: not shown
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
    failed, fixed = tool_ends(agent, turn=3)
    assert failed["is_error"] and "NameError" in failed["content"] and not failed["attachments"]
    assert not failed["quiet"]  # code that really failed stays on screen
    assert not fixed["is_error"] and card_of(fixed)["number"] == 1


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
    early = tool_ends(agent, turn=3)[-1]
    assert early["is_error"] and early["quiet"] and "give your answer in a message first" in early["content"]
    verdict, again = tool_ends(agent, turn=4)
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
    refused, _ = tool_ends(agent, turn=7)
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
            error = result.error or ""
            # pandas 3.0 reports any refused open as a missing file; the file is there, and stays unread.
            refused = "PermissionError" in error or "without the network" in error
            assert refused or (name == "pandas" and "FileNotFoundError" in error), name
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


async def test_the_prompt_stays_the_same_for_the_whole_question(lesson):
    """It counted the steps at first, so the model paid full price for the whole lesson after each."""
    agent = lesson([call("draw_task", {"task": "5"}), say("Q."), step(), say("S."), submit(), say("Done.")])
    try:
        for message in ("DABStep 5", "next", "submit"):
            await agent.run(message)
    finally:
        await agent.close()
    prompts = [r["messages"][0]["content"] for r in agent.llm.requests]
    assert len(set(prompts[1:])) == 1 and "Which issuing country" in prompts[1]


# ---------------------------------------------------------------- what a viewer can read

async def test_tables_charts_and_plain_numbers_become_blocks(lesson):
    code = (f"{COUNT}\nprint([np.float64(1.5)])\n"
            "display(df[df.issuing_country == 'NL'][['issuing_country', 'eur_amount']])\n"
            "display(df.groupby('issuing_country').eur_amount.sum().to_frame())\n"
            "import matplotlib.pyplot as plt\ndf.eur_amount.plot.bar(); plt.show()")
    agent = lesson([call("draw_task"), say("Q."), step(code), say("S.")])
    try:
        await agent.run("Show me a task")
        await agent.run("next")
    finally:
        await agent.close()
    done = tool_ends(agent, turn=3)[0]
    text, plain, named, chart = card_of(done)["result"]
    assert "[1.5]" in text["text"] and "np.float64" not in text["text"]
    # Row numbers say nothing, so they're left out; a named index is a column like any other.
    assert plain == {"type": "table", "columns": ["issuing_country", "eur_amount"],
                     "rows": [["NL", "10.0"], ["NL", "20.5"]], "more": 0}
    assert named["columns"] == ["issuing_country", "eur_amount"] and named["rows"][0] == ["BE", "7.25"]
    assert chart["type"] == "image" and chart["data"].startswith("iVBOR")
    assert "shown on the card" in done["content"] and "iVBOR" not in done["content"]


async def test_a_result_too_wide_to_read_is_sent_back_once(lesson):
    wide = "display(pd.DataFrame([range(21)], columns=[f'c{i}' for i in range(21)]))"
    agent = lesson([call("draw_task"), say("Q."), step(wide), step(), say("S."), step(wide), step(wide), say("S.")])
    try:
        for message in ("Show me a task", "next", "next"):
            await agent.run(message)
    finally:
        await agent.close()
    refused, shown = tool_ends(agent, turn=3)
    assert refused["is_error"] and refused["quiet"] and "a table with 21 columns" in refused["content"]
    assert "c20" in refused["content"]  # he can see the columns to choose from
    assert card_of(shown)["number"] == 1
    again, accepted = tool_ends(agent, turn=4)
    assert again["is_error"] and card_of(accepted)["number"] == 2  # never blocks the lesson


async def test_code_too_long_to_follow_is_sent_back_once_before_it_runs(lesson):
    long = "\n".join(f"x{i} = {i}" for i in range(16))
    wide = "ran = 1; print('" + "a" * 90 + "')"
    agent = lesson([call("draw_task"), say("Q."), step(wide), step("print('ran' in globals())"), say("S."),
                    step(long), step(long), say("S.")])
    try:
        for message in ("Show me a task", "next", "next"):
            await agent.run(message)
    finally:
        await agent.close()
    refused, shown = tool_ends(agent, turn=3)
    assert refused["quiet"] and "longest line has 108 characters" in refused["content"]
    assert card_of(shown)["result"][0]["text"] == "False"  # the refused code never ran
    again, accepted = tool_ends(agent, turn=4)
    assert "has 16 lines" in again["content"] and card_of(accepted)["number"] == 2  # never blocks the lesson


async def test_long_text_in_a_table_isnt_cut_off(lesson):
    text = " + ".join(["merchant_category_code"] * 4)
    agent = lesson([call("draw_task"), say("Q."), step("name = ' + '.join(['merchant_category_code'] * 4)\n"
                                                       "display(pd.DataFrame({'why': [name], 'n': [3]}))"), say("S.")])
    try:
        await agent.run("Show me a task")
        await agent.run("next")
    finally:
        await agent.close()
    assert card_of(tool_ends(agent, turn=3)[0])["result"][0]["rows"] == [[text, "3"]]


async def test_one_long_list_is_fine(lesson):
    agent = lesson([call("draw_task"), say("Q."), step("print(', '.join(map(str, range(400))))"), say("S.")])
    try:
        await agent.run("Show me a task")
        await agent.run("next")
    finally:
        await agent.close()
    assert not tool_ends(agent, turn=3)[0]["is_error"]


def test_table_cells_stay_text_and_merged_cells_are_left_to_the_text_view():
    html = ("<table><thead><tr><th></th><th>a</th></tr></thead><tbody>"
            "<tr><th>0</th><td>&lt;img src=x onerror=alert(1)&gt;</td></tr></tbody></table>")
    assert table_block(html) == {"type": "table", "columns": ["a"], "rows": [["<img src=x onerror=alert(1)>"]], "more": 0}
    assert table_block(html.replace("<th>a</th>", '<th colspan="1">a</th>')) is None


def test_skill_text_never_reaches_the_browser(repo, tmp_path, monkeypatch):
    folder = tmp_path / "skills" / "secret-method"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: secret-method\ndescription: A method.\n---\nPRIVATE STEPS\n")
    monkeypatch.setattr(AnalystLessonAgent, "optional_skills_dirs", (tmp_path / "skills",))
    llm = ScriptedLLM([call("invoke_skill", {"name": "secret-method"}), say("I read it.")])
    app = create_app(llm=llm, log_dir=tmp_path / "runs", workspace_dir=repo / "workspace")
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"agent": "analyst_lesson"}).json()["id"]
        streamed = client.post(f"/api/sessions/{sid}/messages", json={"content": "hi"}).text
        reopened = client.get(f"/api/sessions/{sid}").text
    assert "PRIVATE STEPS" in json.dumps(llm.requests[1]["messages"])  # the model has it
    assert "PRIVATE STEPS" in (tmp_path / "runs" / f"{sid}.json").read_text()  # and so does the log
    for sent in (streamed, reopened):
        assert "PRIVATE STEPS" not in sent and "text is private" in sent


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
        assert handoff["to_agent"] == "analyst_lesson" and handoff["title"] == "Data analyst"
        assert "payload" not in handoff

        second = send("next, one step at a time")
        assert {e["agent"] for e in second if e["type"] == "turn_start"} == {"analyst_lesson"}
        card = next(e for e in second if e["type"] == "tool_end")
        assert not card["is_error"] and card_of(card)["number"] == 1

        third = send("another one")
        assert third[-1]["final_text"] == "A new one."
        # The new question starts a turn of its own, without the chat changing hands.
        assert [e["via"] for e in third if e["type"] == "turn_start"] == [None, "analyst_lesson"]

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


# ---------------------------------------------------------------- it runs by itself after a yes

LAST = "**What this tells us:** NL leads.\n\n**My answer:** `NL`, the Netherlands. Ready to submit."


@pytest.fixture
def chat(repo, tmp_path, monkeypatch):
    """A lesson chat over the server; ``send`` returns the events of one reply."""
    monkeypatch.setattr(lesson_module, "PAUSE_SECONDS", 0)
    clients = []

    def make(script):
        app = create_app(llm=ScriptedLLM(script), log_dir=tmp_path / "runs", workspace_dir=repo / "workspace")
        client = TestClient(app).__enter__()
        clients.append(client)
        sid = client.post("/api/sessions", json={"agent": "coordinator"}).json()["id"]
        return lambda text: events_of(client.post(f"/api/sessions/{sid}/messages", json={"content": text}))

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def turns(events):
    return [(e["user_message"], e["auto"]) for e in events if e["type"] == "turn_start"]


def test_one_yes_runs_the_whole_lesson(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"),
                 step(), say("**Next:** check it."), step(title="Check"), say(LAST), submit(), say("It was right.")])
    opened = send("Show me DABStep 5")
    assert len(turns(opened)) == 2  # it waits for the yes
    lesson = send("yes")
    assert turns(lesson) == [("yes", False), ("next", True), ("submit", True)]
    assert lesson[-1]["final_text"] == "It was right."
    assert [e["turn"] for e in lesson if e["type"] == "turn_start"] == [3, 4, 5]
    verdict = [e for e in lesson if e["type"] == "tool_end"][-1]
    assert card_of(verdict)["status"] == "right"


def test_a_question_pauses_and_go_on_resumes(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"),
                 say("ACI is how the payment was made."),
                 step(), say(LAST), submit(), say("It was right.")])
    send("Show me DABStep 5")
    assert len(turns(send("ok, but what is ACI?"))) == 1  # answered, and nothing more
    assert turns(send("Go on, please.")) == [("Go on, please.", False), ("submit", True)]


def test_go_on_submits_an_answer_already_given(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"),
                 step(), say(LAST), submit(), say("It was right."), say("Another?")])
    send("Show me DABStep 5")
    assert len(turns(send("next, one step at a time"))) == 1
    done = send("go on")
    assert len(turns(done)) == 1 and done[-1]["final_text"] == "It was right."
    assert len(turns(send("ok"))) == 1  # after the verdict nothing runs by itself


def test_one_step_at_a_time_until_told_to_run_the_rest(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"), step(), say("One."), step(), say("Two."),
                 step(), say(LAST), submit(), say("Done.")])
    send("Show me DABStep 5")
    assert len(turns(send("yes, one step at a time"))) == 1
    assert len(turns(send("next"))) == 1
    assert len(turns(send("run the rest"))) == 2


def test_it_never_runs_on_without_an_end(chat, monkeypatch):
    monkeypatch.setattr(lesson_module, "WRAP_UP_STEPS", 2)
    monkeypatch.setattr(lesson_module, "MAX_AUTO_TURNS", 3)
    more = [reply for i in range(4) for reply in (step(title=f"Step {i}"), say("More to do."))]
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"), *more])
    send("Show me DABStep 5")
    said = [message for message, _ in turns(send("yes"))]
    assert len(said) == 4 and said[1] == "next" and "last step" in said[2]


def test_two_turns_without_a_step_hand_back_to_the_user(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"), say("Hm."), say("Hm again.")])
    send("Show me DABStep 5")
    assert len(turns(send("yes"))) == 2


def test_a_question_from_our_own_check_is_not_a_verdict(chat, tmp_path):
    """Spider local355, Dec 23: "Answer not accepted yet" was reported as "It was wrong"; no verdict, no notebook."""
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"), step(), say(LAST),
                 submit("France"), say("It was wrong."), submit(), say("It was right.")])
    send("Show me DABStep 5")
    lesson = send("yes")
    refused, verdict = [e for e in lesson if e["type"] == "tool_end" and e["name"] == "submit_answer"]
    assert refused["is_error"] and "NO verdict yet" in refused["content"] and "France" in refused["content"]
    assert [message for message, _ in turns(lesson)] == ["yes", "submit", lesson_module.SUBMIT_AGAIN]
    assert card_of(verdict)["status"] == "right"
    assert len(list((tmp_path / "runs" / "lessons").glob("*.ipynb"))) == 1


def test_without_a_verdict_it_stops_after_a_second_try(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"), step(), say(LAST), say("Hm."), say("Hm again."),
                 submit(), say("It was right.")])
    send("Show me DABStep 5")
    assert len(turns(send("yes"))) == 3
    assert any(e["type"] == "tool_end" and card_of(e)["status"] == "right" for e in send("go on"))


def test_an_error_ends_the_run(chat):
    send = chat([call("draw_task", {"task": "5"}), say("Shall I start?"), step()])  # then the model fails
    send("Show me DABStep 5")
    lesson = send("yes")
    assert len(turns(lesson)) == 1 and lesson[-1]["stop_reason"] == "error"


async def test_stop_works_during_the_pause(repo, tmp_path):
    from baseagent.server.sessions import SessionManager

    store = SessionManager(llm=ScriptedLLM([call("draw_task", {"task": "5"}), say("Shall I start?"), step(),
                                          say("**Next:** more."), say("Because."), step(), say(LAST)]),
                         log_dir=tmp_path / "runs", workspace_root=repo / "workspace")
    session = store.create("analyst_lesson")
    seen = []

    async def emit(event):
        seen.append(event)

    try:
        await session.run_message("DABStep 5", emit)
        session.task = asyncio.create_task(session.run_message("yes", emit))
        while not (seen[-1].type == "turn_end" and seen[-1].turn == 3):
            await asyncio.sleep(0.02)
        assert session.busy  # the pause: Stop is there, the next step isn't
        session.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await session.task
        await session.run_message("why that filter?", emit)
        assert seen[-1].final_text == "Because."
        assert session.agent.follow_up() is None
        assert seen[-1].turn == 4
    finally:
        await session.agent.close()


@pytest.mark.parametrize("message, goes_on", [
    ("yes", True), ("Yes, go on please!", True), ("ok next", True), ("let's go", True), ("run the rest", True),
    ("continue by yourself", True), ("yes?", True), ("ok, but why?", False), ("what is next?", False),
    ("go back one step", False), ("no", False), ("yes, but use 2023 only", False), ("one step at a time", False),
])
def test_what_counts_as_go_on(lesson, message, goes_on):
    assert lesson([]).goes_on(message) is goes_on


# ---------------------------------------------------------------- Spider: SQL on screen

FAKE_EVALUATOR = '''\
import argparse, os
import pandas as pd
p = argparse.ArgumentParser()
for a in ("--mode", "--result_dir", "--gold_dir", "--max_workers", "--temp_dir"):
    p.add_argument(a)
args = p.parse_args()
right = []
for name in os.listdir(args.result_dir):
    pred = pd.read_csv(os.path.join(args.result_dir, name))
    gold = pd.read_csv(os.path.join(args.gold_dir, "exec_result", name))
    if pred.values.tolist() == gold.values.tolist():
        right.append(name[:-4])
pd.DataFrame({"instance_id": right}).to_csv(args.result_dir + "-ids.csv", index=False)
'''
TOTALS = "SELECT name, SUM(amount) AS total\nFROM orders JOIN customers USING (customer_id)\nGROUP BY name ORDER BY name"


@pytest.fixture
def spider2(repo):
    """A small Spider2 clone next to the repo: two questions, one of them without its database."""
    lite = repo.parent / "Spider2" / "spider2-lite"
    jsonl(lite / "spider2-lite.jsonl", [
        {"instance_id": "local029", "db": "Shop-A", "question": "Give each customer's name and total amount.",
         "external_knowledge": "total.md"},
        {"instance_id": "local030", "db": "Missing", "question": "Gone.", "external_knowledge": None},
        {"instance_id": "bq001", "db": "Cloud", "question": "Not SQLite.", "external_knowledge": None}])
    databases = lite / "resource" / "databases" / "spider2-localdb"
    documents = lite / "resource" / "documents"
    gold = lite / "evaluation_suite" / "gold" / "exec_result"
    for folder in (databases, documents, gold):
        folder.mkdir(parents=True)
    conn = sqlite3.connect(databases / "SHOP_A.sqlite")
    conn.executescript("""CREATE TABLE customers (customer_id INTEGER, name TEXT);
        INSERT INTO customers VALUES (1, 'Ann'), (2, 'Bo');
        CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, amount REAL);
        INSERT INTO orders VALUES (1, 1, 10.5), (2, 1, 4.5), (3, 2, NULL), (4, 2, 7);""")
    conn.close()
    (documents / "total.md").write_text("The total amount is the SUM of amount.")
    (gold / "local029.csv").write_text("name,total\nAnn,15.0\nBo,7.0\n")
    (lite / "evaluation_suite" / "evaluate.py").write_text(FAKE_EVALUATOR)
    return repo.parent / "Spider2"


def query(sql=TOTALS, title="Add up each customer's orders"):
    return call("show_step", {"title": title, "why": "The question asks for a total.", "sql": sql})


def hand_in(sql=TOTALS):
    return call("submit_answer", {"sql": sql, "summary": "Joined orders to customers and summed amount."})


def test_the_draw_takes_either_benchmark_half_the_time(spider2):
    drawn = Counter(benchmark_tasks.draw()[0].label.split()[0] for _ in range(400))
    assert 140 < drawn["Spider"] < 260 and set(drawn) == {"Spider", "DABStep"}  # one question against four
    assert [t.task_id for t in benchmark_tasks.spider_tasks()] == ["local029"]  # only with its database
    assert benchmark_tasks.draw()[1] == []


def test_without_the_databases_the_draw_says_so(repo):
    task, missing = benchmark_tasks.draw()
    assert task.benchmark == "DABStep" and missing == ["Spider"]
    assert "Spider questions aren't on this machine" in lesson_module.pick("")[2]


@pytest.mark.parametrize("wanted", ["local029", "Spider 29", "spider local29"])
def test_find_a_spider_question(spider2, wanted):
    task = benchmark_tasks.find(wanted)
    assert task.label == "Spider local029" and "SUM of amount" in task.message
    assert "SUM of amount" not in task.shown and "total.md" in task.shown and "Shop-A" in task.shown


def test_a_spider_lesson_from_jack(spider2, chat):
    send = chat([call("draw_task", {"task": "Spider 29"}),
                 call("describe_table", {"table": "orders"}), say("Shall I start?"),
                 query("SELECT price FROM orders"), query("SELECT * FROM orders", "Look"), say("**Next:** add up."),
                 query(), say("**My answer:** Ann 15, Bo 7. Ready to submit."), hand_in(), say("It was right.")])
    first = send("Show me Spider 29")
    assert "Database: Shop-A" in next(e for e in first if e["type"] == "turn_end")["final_text"]
    looked = [e for e in first if e["type"] == "tool_end"][-1]
    assert not looked["is_error"] and "amount REAL" in looked["content"]
    lesson = send("yes")
    failed, look, total, verdict = [e for e in lesson if e["type"] == "tool_end"]
    assert failed["is_error"] and "no such column" in failed["content"]
    assert card_of(look)["result"][0]["rows"][2] == ["3", "2", "NULL"]
    shown = card_of(total)
    assert shown["language"] == "sql" and shown["number"] == 2 and shown["code"] == TOTALS
    table = {"type": "table", "columns": ["name", "total"], "rows": [["Ann", "15.0"], ["Bo", "7.0"]], "more": 0}
    assert shown["result"] == [table]
    done = card_of(verdict)
    assert done["status"] == "right" and done["code"] == TOTALS and done["result"] == [table]
    assert lesson[-1]["final_text"] == "It was right."


LARGEST = TOTALS.replace("SUM", "MAX")


def test_only_an_answer_the_viewer_has_seen_is_handed_in(spider2, chat):
    """Spider local355, Dec 23: after a question from our check, a right answer on screen was swapped for a
    query nobody had seen."""
    send = chat([call("draw_task", {"task": "Spider 29"}), say("Start?"), query(LARGEST), say("**My answer:** 10.5 and 7."),
                 hand_in(TOTALS.replace("SUM", "MIN")), hand_in(TOTALS), query(), hand_in(),
                 say("**What this tells us:** sums differ.\n\n**My answer:** 15 and 7."), hand_in(), say("It was right.")])
    send("Show me Spider 29")
    events = send("yes")
    assert [m for m, _ in turns(events)] == ["yes", "submit", "submit"]
    ends = [e for e in events if e["type"] == "tool_end"]
    assert [("hasn't seen" in e["content"], "first explain" in e["content"]) for e in ends[1:5]] == [
        (True, False), (True, False), (False, False), (False, True)]
    assert card_of(ends[-1])["status"] == "right" and card_of(ends[-1])["code"] == TOTALS


async def test_a_message_that_is_complete_ends_there(lesson):
    """He wrote the teaching part and called the next step at once: the text isn't asked for twice."""
    def also(text, reply):
        return {**reply, "content": text}
    taught = "**What this tells us:** NL leads.\n\n**Next:** check it."
    agent = lesson([call("draw_task", {"task": "5"}), say("Start?"), step(), also(taught, step(title="Too fast")),
                    step(title="Check"), also(LAST, submit()), submit(), say("It was right.")])
    try:
        await agent.run("5")
        first = await agent.run("next")
        assert first.final_text == taught and first.stop_reason == "final"
        last = await agent.run("next")
        assert last.final_text == LAST and agent.lesson["verdict"] is None and agent.lesson["answered"]
        assert (await agent.run("go on")).final_text == "It was right."
        assert [s["title"] for s in agent.lesson["steps"]] == ["Count the payments", "Check"]
        assert sum(e["content"].startswith("Not run: it comes with") and e["quiet"] for e in tool_ends(agent)) == 2
    finally:
        await agent.close()


async def test_a_query_our_check_asks_about_can_be_handed_in_again(spider2, lesson, monkeypatch):
    monkeypatch.setattr("baseagent.agents.analyst.sql.column_hints", lambda *_: ["the question names 'x', not used"])
    agent = lesson([call("draw_task", {"task": "Spider 29"}), say("Start?"), query(), say("**My answer:** Ann 15."),
                    hand_in(), hand_in(), say("It was right.")])
    try:
        for message in ("Spider 29", "next", "submit"):
            await agent.run(message)
        refused, verdict = tool_ends(agent, agent.turn)
        assert "NO verdict yet" in refused["content"] and "submit the same query again" in refused["content"]
        assert card_of(verdict)["status"] == "right"
    finally:
        await agent.close()


@pytest.mark.parametrize("sql, status", [
    (TOTALS, "right"), (TOTALS.replace("SUM", "MAX"), "wrong"), ("SELECT broken", "unchecked"),
])
def test_check_a_query(spider2, sql, status):
    verdict = benchmark_tasks.check(benchmark_tasks.find("Spider 29"), sql)
    assert verdict.status == status and "15" not in verdict.how


async def test_each_question_gets_its_own_tools(spider2, lesson, monkeypatch, tmp_path):
    monkeypatch.setattr(analyst_module, "KNOWLEDGE_SKILLS", tmp_path / "skills")
    agent = lesson([call("draw_task", {"task": "Spider 29"}), say("Q."), query("SELECT 1 AS one"), say("S."),
                    call("draw_task", {"task": "DABStep 5"}), say("Q."), step(), say("S.")])
    try:
        await agent.run("Spider 29")
        assert set(agent.tools) == {"describe_table", "profile_column", "draw_task", "show_step", "submit_answer"}
        assert agent.optional_skills_dirs == (tmp_path / "skills" / "sql",)
        prompt = agent.system_prompt()
        assert "Database: Shop-A" in prompt and "customers, orders" in prompt and "Python" not in prompt
        assert "SUM of amount" in prompt and "{" not in prompt and str(spider2) not in prompt
        await agent.run("next")
        await agent.run("another, DABStep 5")
        assert "read_file" in agent.tools and "describe_table" not in agent.tools
        assert agent.optional_skills_dirs == AnalystLessonAgent.optional_skills_dirs
        await agent.run("next")
    finally:
        await agent.close()
    assert card_of(tool_ends(agent)[-1])["language"] == "python"
    # Nothing the model sees names the folder with the answers.
    assert str(spider2) not in json.dumps([r["messages"] for r in agent.llm.requests])


def test_numbers_on_a_sql_card_have_no_rounding_noise():
    result = QueryResult(columns=["a", "b", "c", "d"], total=1, rows=[(58.61799999999999, 130.29555555555555, 7, 1234567890.25)])
    assert query_blocks(result)[0]["rows"] == [["58.618", "130.295555556", "7", "1234567890.25"]]


async def test_a_sql_step_that_cant_be_read_is_sent_back_once(spider2, lesson):
    wide = "SELECT " + ",\n".join(f"{i} AS c{i}" for i in range(12))
    long = "SELECT 1 AS one\n" + "\n".join(f"-- {i}" for i in range(31))
    agent = lesson([call("draw_task", {"task": "Spider 29"}), say("Q."), query(wide), query(wide), say("S."),
                    query(long), query(long), say("S."), query("DELETE FROM orders"), say("S.")])
    try:
        for message in ("Spider 29", "next", "next", "next"):
            await agent.run(message)
    finally:
        await agent.close()
    refused, shown = tool_ends(agent, turn=3)
    assert refused["quiet"] and "12 columns" in refused["content"] and card_of(shown)["number"] == 1
    refused, shown = tool_ends(agent, turn=4)
    assert refused["quiet"] and "at most 30 lines" in refused["content"] and card_of(shown)["number"] == 2
    denied = tool_ends(agent, turn=5)[0]
    assert denied["is_error"] and "read-only" in denied["content"]


# ---------------------------------------------------------------- the notebook

def saved_notebook(tmp_path, name):
    path, = (tmp_path / "runs" / "lessons").glob(f"*-{name}.ipynb")
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    return notebook


def shown_in(cell):
    """A code cell's outputs as text."""
    return "".join(o.get("text") or o.get("evalue") or o.get("data", {}).get("text/plain", "")
                   for o in cell.outputs).strip()


async def rerun(notebook, folder):
    """Run the notebook from the top in ``folder``: the outputs of every cell that ran in the lesson."""
    kernel, again = KernelSandbox(), []
    await kernel.start(folder)
    try:
        for cell in notebook.cells:
            if cell.cell_type == "code":
                result = await kernel.execute(cell.source, timeout=60)
                if not cell.source.startswith("%%expect_error"):
                    assert result.ok, result.text()
                if cell.execution_count:
                    again.append(shown_in(nbformat.v4.new_code_cell("", outputs=result.outputs)))
    finally:
        await kernel.shutdown()
    return again


FAILS = "df = pd.read_csv('datasets/dabstep/payments.csv')\nseen = 3\nprint(oops)"
WIDE = "w = pd.DataFrame([range(21)], columns=[f'c{i}' for i in range(21)])\ndisplay(w)"
USES_BOTH = ("print(seen, w.shape[1])\ndisplay(df[['issuing_country', 'eur_amount']])\n"
             "print(len(filter_rules([{'aci': []}, {'aci': ['B']}], aci='A')))")


async def test_the_notebook_holds_the_whole_lesson_and_runs_again(repo, chat, tmp_path):
    send = chat([call("draw_task", {"task": "5"}), call("read_file", {"path": "datasets/dabstep/manual.md"}),
                 say("## The plan\nIt costs $5, or $6. Shall I start?"), say("MCC is a code."),
                 step(FAILS, title="A typo"), step(WIDE), step(USES_BOTH, title="Look"), say("**Next:** count."),
                 step(title="Count"), say(LAST), submit(), say("It was right.\n\n**What to remember:** look first."),
                 say("Because."), call("draw_task", {"task": "60"}), say("A new one.")])
    send("Show me DABStep 5")
    send("what is an MCC?")
    end = [e for e in send("yes") if e["type"] == "tool_end"][-1]
    link = next(a for a in end["attachments"] if a["kind"] == "file")
    assert link["title"] == "DABStep_5_lesson.ipynb" and link["url"].endswith("-dabstep-5/DABStep_5_lesson.ipynb")
    send("why?")
    send("another, DABStep 60")

    notebook = saved_notebook(tmp_path, "dabstep-5")
    text = "\n\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    order = ["# DABStep 5 (easy), step by step", "**Right.** His answer: `NL`", "## The question\n",
             "> Which issuing country", "## The question explained", "*Looked at first: `manual.md`.*",
             "### The plan\nIt costs \\$5, or \\$6.", "> what is an MCC?", "MCC is a code.",
             "### This try failed · A typo", "wasn't shown", "## Step 1 · Look", "**Next:** count.",
             "## Step 2 · Count", "## Submitted: right", "**What to remember:** look first.", "> why?", "Because.",
             "## How this lesson was run", "asked for by number"]
    positions = [text.find(part) for part in order]
    assert -1 not in positions and positions == sorted(positions), dict(zip(order, positions))
    assert "A new one" not in text and "another, DABStep 60" not in text  # the next lesson isn't in it

    setup, failed, hidden, look, count = [c for c in notebook.cells if c.cell_type == "code"]
    assert setup.execution_count is None and not setup.outputs  # it didn't run in the lesson
    assert "from rule_tables import filter_rules\n" in setup.source and "/blob/" not in setup.source
    assert failed.source == "%%expect_error\n" + FAILS and shown_in(failed) == "name 'oops' is not defined"
    assert hidden.source == "%%capture\n" + WIDE and not hidden.outputs
    assert look.source == USES_BOTH and count.source == COUNT

    folder = tmp_path / "reader"
    (folder / "datasets").mkdir(parents=True)
    (folder / "datasets" / "dabstep").symlink_to(repo / "data" / "dabstep" / "data" / "context")
    helpers = Path(lesson_notebook.__file__).parents[2] / "datatools" / "rule_tables.py"
    assert helpers.as_posix().endswith(lesson_notebook.HELPERS_FILE)
    (folder / "rule_tables.py").write_text(helpers.read_text())
    assert await rerun(notebook, folder) == [shown_in(c) for c in (failed, hidden, look, count)]


@pytest.mark.parametrize("submitted, cells", [(TOTALS + ";", 1), (TOTALS.replace("total", "sum_of_amounts"), 2)])
async def test_a_sql_lesson_as_a_notebook(spider2, chat, tmp_path, submitted, cells):
    send = chat([call("draw_task", {"task": "Spider 29"}), call("describe_table", {"table": "orders"}), say("Start?"),
                 query("SELECT price FROM orders", "A typo"), query(), say("**My answer:** the table."),
                 hand_in(submitted), say("Closed.")])
    send("Show me Spider 29")
    send("yes")
    notebook = saved_notebook(tmp_path, "spider-local029")
    text = "\n\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    assert "Database: `Shop-A`" in text and "the table `orders`" in text
    assert "```sql\nSELECT price FROM orders\n```" in text and "no such column: price" in text
    assert ("is the one in step 1" in text) == (cells == 1)
    code = [c for c in notebook.cells if c.cell_type == "code"]
    assert len(code) == 1 + cells and code[1].source == "%%query\n" + TOTALS
    assert shown_in(code[1]).startswith("2 rows") and "Ann" in shown_in(code[1])
    everything = json.dumps(notebook)
    assert str(spider2) not in everything and "evaluation_suite" not in everything  # no path to the answers
    folder = tmp_path / "reader"
    folder.mkdir()
    database, = spider2.rglob("*.sqlite")
    (folder / database.name).write_bytes(database.read_bytes())
    assert await rerun(notebook, folder) == [shown_in(c) for c in code[1:]]


def test_no_notebook_before_the_verdict_and_a_problem_with_it_doesnt_end_the_lesson(chat, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(lesson_notebook, "build", broken)
    send = chat([call("draw_task", {"task": "5"}), say("Start?"), step(), say(LAST), submit(), say("It was right.")])
    send("Show me DABStep 5")
    assert not list(tmp_path.rglob("*.ipynb"))
    lesson = send("yes")
    assert lesson[-1]["final_text"] == "It was right." and lesson[-1]["stop_reason"] == "final"
    verdict = [e for e in lesson if e["type"] == "tool_end"][-1]
    assert [a["kind"] for a in verdict["attachments"]] == ["card"] and not list(tmp_path.rglob("*.ipynb"))


def test_skill_text_stays_out_of_the_notebook(chat, tmp_path, monkeypatch):
    folder = tmp_path / "skills" / "secret-method"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: secret-method\ndescription: A method.\n---\nPRIVATE STEPS\n")
    monkeypatch.setattr(AnalystLessonAgent, "optional_skills_dirs", (tmp_path / "skills",))
    send = chat([call("draw_task", {"task": "5"}), call("invoke_skill", {"name": "secret-method"}), say("Start?"),
                 step(), say(LAST), submit(), say("Done.")])
    send("Show me DABStep 5")
    send("yes")
    everything = json.dumps(saved_notebook(tmp_path, "dabstep-5"))
    assert "his notes on secret method" in everything and "PRIVATE STEPS" not in everything


# ---------------------------------------------------------------- the next question in the same chat

async def test_the_next_question_is_in_the_conversation_and_drawn_once(spider2, lesson):
    """Live, Dec 23: "Explain this question" alone, after an earlier lesson, made him draw again, twice."""
    agent = lesson([call("draw_task", {"task": "5"}), say("Start?"),
                    call("draw_task", {"task": "Spider 29"}), call("draw_task"), say("The total. Start?"),
                    query(), say("S.")])
    try:
        await agent.run("DABStep 5")
        opened = await agent.run("another")
        assert opened.final_text == "The total. Start?" and agent.lesson["task"].task_id == "local029"
        await agent.run("next")
    finally:
        await agent.close()
    first, second = [r["messages"][-1]["content"] for r in (agent.llm.requests[1], agent.llm.requests[3])]
    assert "Which issuing country has the most transactions?" in first
    assert "Give each customer's name and total amount." in second and "Shop-A" in second
    again = [e for e in tool_ends(agent, turn=4)][0]
    assert again["is_error"] and again["quiet"] and "already drawn, Spider local029" in again["content"]
    assert "new_question" not in agent.state and len(agent.lesson["steps"]) == 1


async def test_a_question_that_says_submit_doesnt_allow_submitting(repo, lesson, monkeypatch):
    task = benchmark_tasks.BenchmarkTask("DABStep", "5", "easy", "Which country should submit first?", COUNTRY)
    monkeypatch.setattr(benchmark_tasks, "find", lambda wanted: task)
    agent = lesson([call("draw_task", {"task": "5"}), submit(), say("Start?")])
    try:
        await agent.run("DABStep 5")
    finally:
        await agent.close()
    assert tool_ends(agent, turn=2)[0]["is_error"] and agent.lesson["verdict"] is None
