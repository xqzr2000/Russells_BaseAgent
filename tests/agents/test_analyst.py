"""The data analyst: answer-format rules, evidence checks, dataset links and the agent loop.

Offline: a real Python kernel runs, the model is scripted (no API calls).
"""

from __future__ import annotations

import json
import os
import stat

import pytest

from baseagent import ScriptedLLM
from baseagent.agents.analyst import agent as analyst_module
from baseagent.agents.analyst.agent import AnalystAgent, guidelines_in, link_datasets
from baseagent.agents.analyst.answer_format import (
    NOT_APPLICABLE,
    check_format,
    missing_evidence,
    rule_for,
)
from baseagent.core.delegation import SubAgentPool
from baseagent.core.tools import ToolContext, ToolError, ToolResult
from baseagent.core.workspace import Workspace

NA = " If a question does not have a relevant or applicable answer for the task, please respond with 'Not Applicable'"

# The 38 guideline patterns of DABStep's 450 tasks (N written as 2), with the shape each asks for.
GUIDELINES = [
    ("Answer must be just a number rounded to 2 decimals." + NA, "number", 2),
    ("Answer must be a list of values in comma separated list, eg: A, B, C. If the answer is an empty list, reply with an empty string." + NA, "list", None),
    ("Answer must be just a number expressed in EUR rounded to 2 decimals." + NA, "number", 2),
    ("Answer must be just the selected card scheme and the associated cost rounded to 2 decimals in this format: {card_scheme}:{fee}." + NA, "name_fee", 2),
    ("Answer must be just the selected ACI to incentive and the associated cost rounded to 2 decimals in this format: {card_scheme}:{fee}." + NA, "name_fee", 2),
    ("Present your results broken down by grouping and sorted in ascending order. The final answer should be a list of this format: [grouping_i: amount_i, ]. When grouping by country use the country_code. The elements of the list are sorted in ascending order by the amount. All amounts should be rounded to 2 decimal places.." + NA, "grouped", 2),
    ("Answer must be just one letter." + NA, "letter", None),
    ("Answer must be just the name of the card scheme." + NA, "name", None),
    ("Answer must be just a number." + NA + ".", "number", None),
    ("Answer must be just the name of the merchant." + NA + ".", "name", None),
    ("Answer must be just either yes or no." + NA + ".", "yes_no", None),
    ("Answer must be just a number expressed as a percentage rounded to 2 decimal places." + NA + ".", "number", 2),
    ("Answer must be just a number rounded to 2 decimal places." + NA + ".", "number", 2),
    ("Answer must either yes or no." + NA + ".", "yes_no", None),
    ("Answer must be just the name of the device category." + NA + ".", "name", None),
    ("Answer must be just a number representing the hour of the day." + NA + ".", "number", None),
    ("Answer must be just the country code." + NA + ".", "country_code", None),
    ("Answer must be a list of values in comma delimited list, eg: A, B, C." + NA + ".", "list", None),
    ("Answer must be either yes or no." + NA + ".", "yes_no", None),
    ("Answer must be a comma separated list of country codes." + NA + ".", "list", None),
    ("Answer must be just a number of unique merchants." + NA + ".", "number", None),
    ("Answer must be a comma separated list with this format: '[merchant], [issuer_country], [card_scheme], [shopper_interaction]'." + NA + ".", "list", None),
    ("Answer must be just the string representing the volume as described in the context provided." + NA + ".", "name", None),
    ("Answer must be just the name of the shopper interaction." + NA + ".", "name", None),
    ("Answer must be a number rounded to 2 decimals." + NA + ".", "number", 2),
    ("Answer must be a comma separated list of the merchant names." + NA + ".", "list", None),
    ("Answer must be in the form 'X. Y' where X is the option's letter chosen and Y is the option's description." + NA + ".", "option", None),
    ("Answer must be the exact number." + NA + ".", "number", None),
    ("Answer must be just a number expressed as a percentage rounded to 2 decimals." + NA + ".", "number", 2),
    ("Answer must be just a country code." + NA + ".", "country_code", None),
    ("Answer must be just the name of the column." + NA + ".", "name", None),
    ("Answer must be just a number of the day of the year." + NA + ".", "number", None),
    ("Answer must be just the column's name." + NA + ".", "name", None),
    ("Answer must be in the form 'X. Y' where X is the option's letter chosen and Y is the option's country code." + NA + ".", "option", None),
]


@pytest.mark.parametrize("guidelines, kind, decimals", GUIDELINES)
def test_rule_for_covers_every_dabstep_guideline_pattern(guidelines, kind, decimals):
    rule = rule_for(guidelines)
    assert rule is not None and (rule.kind, rule.decimals) == (kind, decimals)


def test_rule_details_and_the_unruled_pattern():
    assert rule_for(GUIDELINES[1][0]).empty_ok and not rule_for(GUIDELINES[17][0]).empty_ok
    assert rule_for(GUIDELINES[19][0]).item == "country_code"
    assert rule_for(GUIDELINES[11][0]).percent
    assert rule_for("Answer must the number of cost in dollars per retry or 'Not Applicable'." + NA) is None
    assert rule_for(None) is None and rule_for("") is None


@pytest.mark.parametrize("answer, index, ok", [
    ("0.53", 0, True), ("0.5", 0, True), ("12", 0, True), ("0.531", 0, False), ("€0.53", 2, False),
    ("1,234.50", 0, False), ("about 0.53", 0, False), ("73.15%", 11, True), ("73.15%", 0, False),
    ("NL, BE, FR", 1, True), ("", 1, True), ("", 17, False), ("[NL, BE]", 1, False), ("NL,, BE", 1, False),
    ("NL, BE", 19, True), ("NL, Belgium", 19, False),
    ("GlobalCard:0.13", 3, True), ("GlobalCard: 0.13", 3, True), ("GlobalCard:0.134", 3, False), ("GlobalCard", 3, False),
    ("[GR: 1.20, NL: 3.45]", 5, True), ("[]", 5, True), ("[NL: 3.45, GR: 1.20]", 5, False),
    ("GR: 1.20, NL: 3.45", 5, False), ("[GR: 1.204]", 5, False),
    ("B", 6, True), ("b", 6, False), ("B. BE", 6, False), ("B. BE", 26, True), ("B", 26, False),
    ("yes", 10, True), ("No", 13, True), ("maybe", 10, False),
    ("NL", 16, True), ("Netherlands", 16, False), ("nl", 29, False),
    ("GlobalCard", 7, True), ("The card scheme is GlobalCard.", 7, False), ("Crossfit_Hanna", 9, True),
    (NOT_APPLICABLE, 0, True), ("not applicable", 0, False), ("N/A", 6, False),
    ("0.53\nbecause", 0, False),
])
def test_check_format(answer, index, ok):
    problems = check_format(answer, rule_for(GUIDELINES[index][0]))
    assert (problems == []) is ok, problems


def test_check_format_without_a_rule_only_checks_basics():
    assert check_format("anything at all", None) == []
    assert check_format("two\nlines", None)


EVIDENCE = """issuing_country
NL    29622
BE    23040
mean fee 0.5312449
share 0.7314954
merchants: Crossfit_Hanna, Rafa_AI
GlobalCard    0.1349
1,234 rows"""


@pytest.mark.parametrize("answer, index, missing", [
    ("NL", 16, []), ("FR", 16, ["FR"]), ("0.53", 0, []), ("0.54", 0, ["0.54"]), ("29622", 8, []),
    ("1234", 8, []), ("73.15", 11, []), ("73.15%", 11, []), ("Crossfit_Hanna, Rafa_AI", 1, []),
    ("Crossfit_Hanna, Martinis", 1, ["Martinis"]), ("GlobalCard:0.13", 3, []),
    ("NexPay:0.13", 3, ["NexPay"]), ("[BE: 23040, NL: 29622]", 5, []), ("[BE: 23041]", 5, ["23041"]),
    ("yes", 10, []), ("C", 6, []), (NOT_APPLICABLE, 0, []), ("", 1, []),
])
def test_missing_evidence(answer, index, missing):
    assert missing_evidence(answer, rule_for(GUIDELINES[index][0]), EVIDENCE) == missing


def test_text_evidence_matches_whole_tokens_only():
    assert missing_evidence("NL", rule_for(GUIDELINES[16][0]), "shopping online") == ["NL"]
    assert missing_evidence("1.5e-05", None, "value 1.5e-05") == []


def test_guidelines_in():
    assert guidelines_in("Which country?\n\nGuidelines: Answer must be just the country code.") == \
        "Answer must be just the country code."
    assert guidelines_in("Q?\n**Guidelines:** Answer must be just one letter.") == "Answer must be just one letter."
    assert guidelines_in("How many rows are there?") is None


# ---------------------------------------------------------------- dataset links

def make_dabstep(root):
    context = root / "dabstep" / "data" / "context"
    context.mkdir(parents=True)
    (context / "payments.csv").write_text(PAYMENTS)
    (context / "manual.md").write_text("# Manual\nA fraudulent transaction has has_fraudulent_dispute = True.\n")
    tasks = root / "dabstep" / "data" / "tasks"
    tasks.mkdir()
    (tasks / "dev.jsonl").write_text('{"task_id": "5", "answer": "NL"}\n')
    return context


PAYMENTS = "psp_reference,issuing_country,eur_amount\n1,NL,10.0\n2,NL,20.5\n3,BE,7.25\n"


def test_link_datasets_links_only_the_question_files_read_only(tmp_path):
    data = tmp_path / "data"
    context = make_dabstep(data)
    workspace = Workspace(tmp_path / "ws")
    workspace.ensure()
    assert link_datasets(workspace, data) == {"dabstep": ["manual.md", "payments.csv"]}
    linked = workspace.root / "datasets" / "dabstep"
    assert sorted(p.name for p in linked.iterdir()) == ["manual.md", "payments.csv"]
    assert (linked / "payments.csv").read_text() == PAYMENTS
    assert not os.access(context / "payments.csv", os.W_OK) or os.geteuid() == 0
    assert not (stat.S_IMODE((context / "manual.md").stat().st_mode) & 0o222)
    assert link_datasets(workspace, data)  # a second chat start is fine
    assert link_datasets(Workspace(tmp_path / "ws2"), tmp_path / "nothing") == {}


# ---------------------------------------------------------------- the agent

def call(name: str, args: dict, call_id: str = "c0") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def act(*calls: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


QUESTION = ("Which issuing country has the highest number of transactions?\n\n"
            "Guidelines: Answer must be just the country code." + NA + ".")
COUNT = ("df = pd.read_csv('datasets/dabstep/payments.csv')\n"
         "print(df.issuing_country.value_counts())")


@pytest.fixture
def analyst(tmp_path, monkeypatch):
    make_dabstep(tmp_path / "data")
    monkeypatch.setattr(analyst_module, "ROOT", tmp_path)

    def make(script):  # each test closes its agent (stops the kernel) in a finally
        return AnalystAgent(ScriptedLLM(script), workspace=Workspace(tmp_path / "ws"))

    return make


async def test_answers_with_the_exact_answer_and_summary(analyst):
    agent = analyst([
        act(call("read_file", {"path": "datasets/dabstep/manual.md"}, "c1")),
        act(call("run_python", {"code": COUNT}, "c2")),
        act(call("submit_answer", {"answer": "NL", "summary": "Counted payments.csv rows by issuing_country; NL has 2 of 3."}, "c3")),
    ])
    try:
        result = await agent.run(QUESTION)
    finally:
        await agent.close()
    assert result.stop_reason == "final" and result.steps == 3
    # Live run 1 (Dec 9): read_file refused every linked dataset file; the tests didn't look.
    tool_ends = [e for e in agent.transcript if e.get("type") == "tool_end"]
    assert [e["is_error"] for e in tool_ends] == [False, False, False], tool_ends
    assert "has_fraudulent_dispute" in tool_ends[0]["content"]
    assert result.final_text.startswith("**Answer:** `NL`") and "How I got it" in result.final_text
    submission = agent.state["submission"]
    assert submission == {"answer": "NL", "summary": "Counted payments.csv rows by issuing_country; NL has 2 of 3.",
                          "flags": [], "rule": "country_code", "refusals": 0, "not_applicable": False}
    assert "datasets/dabstep/: manual.md, payments.csv" in agent.full_system_prompt()


async def test_refuses_a_bad_format_once_then_takes_the_fixed_answer(analyst):
    agent = analyst([
        act(call("run_python", {"code": COUNT}, "c1")),
        act(call("submit_answer", {"answer": "Netherlands", "summary": "Counted rows by issuing_country."}, "c2")),
        act(call("submit_answer", {"answer": "NL", "summary": "Counted rows by issuing_country."}, "c3")),
    ])
    try:
        result = await agent.run(QUESTION)
    finally:
        await agent.close()
    refusal = agent.llm.requests[2]["messages"][-1]["content"]
    assert "Answer not accepted" in refusal and "two-letter country code" in refusal
    assert agent.state["submission"]["flags"] == [] and agent.state["submission"]["refusals"] == 1
    assert result.final_text.startswith("**Answer:** `NL`")


async def test_an_unseen_number_is_refused_once_then_accepted_with_a_flag(analyst):
    question = "What is the average eur_amount?\n\nGuidelines: Answer must be just a number rounded to 2 decimals." + NA
    agent = analyst([
        act(call("run_python", {"code": "df = pd.read_csv('datasets/dabstep/payments.csv')\ndf.describe()"}, "c1")),
        act(call("submit_answer", {"answer": "13.10", "summary": "Mean of eur_amount over all payments."}, "c2")),
        act(call("submit_answer", {"answer": "13.10", "summary": "Mean of eur_amount over all payments."}, "c3")),
    ])
    try:
        result = await agent.run(question)
    finally:
        await agent.close()
    refusal = agent.llm.requests[2]["messages"][-1]["content"]
    assert "not in any tool output" in refusal and "13.10" in refusal
    assert agent.state["submission"]["flags"] == ["evidence (13.10 not seen in an output)"]
    assert "_Not verified: evidence" in result.final_text


async def test_with_guidelines_a_plain_reply_doesnt_end_the_turn(analyst):
    agent = analyst([
        act(call("run_python", {"code": COUNT}, "c1")),
        {"role": "assistant", "content": "The answer is NL."},
        act(call("submit_answer", {"answer": "NL", "summary": "Counted rows by issuing_country."}, "c2")),
    ])
    try:
        result = await agent.run(QUESTION)
    finally:
        await agent.close()
    assert "Continue by calling one of the available tools" in agent.llm.requests[2]["messages"][-1]["content"]
    assert agent.state["submission"]["answer"] == "NL" and result.steps == 3


async def test_without_guidelines_it_can_just_reply(analyst):
    agent = analyst([{"role": "assistant", "content": "I can answer questions about payments.csv and manual.md."}])
    try:
        result = await agent.run("What data do you have?")
    finally:
        await agent.close()
    assert result.final_text.startswith("I can answer") and "submission" not in agent.state


async def test_not_applicable_needs_no_evidence_and_state_resets_per_question(analyst):
    agent = analyst([
        act(call("submit_answer", {"answer": "Bogus", "summary": "Looked for the merchant in the data."}, "c1")),
        act(call("submit_answer", {"answer": NOT_APPLICABLE, "summary": "No merchant called Zed exists in the data."}, "c2")),
        act(call("run_python", {"code": COUNT}, "c3")),
        act(call("submit_answer", {"answer": "NL", "summary": "Counted rows by issuing_country."}, "c4")),
    ])
    try:
        first = await agent.run("Which country is merchant Zed in?\n\nGuidelines: Answer must be just the country code." + NA)
        assert agent.state["submission"]["not_applicable"] and agent.state["submission"]["refusals"] == 1
        second = await agent.run(QUESTION)
    finally:
        await agent.close()
    assert first.final_text.startswith("**Answer:** `Not Applicable`")
    assert agent.state["submission"]["refusals"] == 0 and second.final_text.startswith("**Answer:** `NL`")


async def test_a_missing_summary_is_refused(analyst):
    agent = analyst([
        act(call("run_python", {"code": COUNT}, "c1")),
        act(call("submit_answer", {"answer": "NL", "summary": "done"}, "c2")),
        act(call("submit_answer", {"answer": "NL", "summary": "Counted rows by issuing_country."}, "c3")),
    ])
    try:
        await agent.run(QUESTION)
    finally:
        await agent.close()
    assert "Give a summary" in agent.llm.requests[2]["messages"][-1]["content"]
    assert agent.state["submission"]["refusals"] == 0  # a missing summary isn't the one refusal


def test_jack_can_delegate_to_the_analyst():
    from baseagent.agents.coordinator import CoordinatorAgent

    jack = CoordinatorAgent(ScriptedLLM([]))
    assert "analyst" in SubAgentPool(jack).available()


async def test_read_file_reaches_linked_datasets_but_nothing_else_outside(analyst, tmp_path):
    (tmp_path / "secret.txt").write_text("not for the agent")
    agent = analyst([])
    try:
        await agent.ensure_ready()
        ctx = ToolContext(agent, "c1")
        assert "has_fraudulent_dispute" in agent.tools["read_file"].handler(path="datasets/dabstep/manual.md", ctx=ctx)
        (agent.workspace.root / "notes.md").write_text("line 1\nline 2\n")
        assert agent.tools["read_file"].handler(path="notes.md", ctx=ctx).startswith("line 1")
        for path in ("../secret.txt", "datasets/../../secret.txt", "/etc/hostname"):
            with pytest.raises(ToolError, match="outside the workspace"):
                agent.readable(path)
        (agent.workspace.root / "sneaky.txt").symlink_to(tmp_path / "secret.txt")
        with pytest.raises(ToolError, match="links outside"):
            agent.readable("sneaky.txt")
        (agent.workspace.root / "datasets" / "dabstep" / "tasks.jsonl").symlink_to(
            tmp_path / "data" / "dabstep" / "data" / "tasks" / "dev.jsonl")
        with pytest.raises(ToolError, match="links outside"):  # only the linked context folder
            agent.readable("datasets/dabstep/tasks.jsonl")
    finally:
        await agent.close()


async def test_read_file_pages_fit_and_data_files_go_to_python(analyst, tmp_path):
    # Hard dev question, Dec 9: a 400-line page of the 22 kB manual was cut at 10,000
    # characters, so the agent re-read it from three places; fees.json was paged as text.
    agent = analyst([])
    try:
        await agent.ensure_ready()
        ctx = ToolContext(agent, "c1")
        read = agent.tools["read_file"].handler
        manual = "\n".join(f"Line {i}: " + "fee rules and definitions " * 3 for i in range(1, 251))
        (agent.workspace.root / "manual.md").write_text(manual)
        assert 21_000 < len(manual) < 23_000  # the size of DABStep's manual.md
        page = read(path="manual.md", ctx=ctx)
        assert "Line 1:" in page and "Line 250:" in page and page.endswith("end of file]")
        assert agent.format_observation(ToolResult(page)) == page  # not cut by the loop

        long_doc = "\n".join(f"Row {i} " + "x" * 200 for i in range(1, 501))  # about 105 kB
        (agent.workspace.root / "long.md").write_text(long_doc)
        first = read(path="long.md", ctx=ctx)
        next_line = int(first.rsplit("start_line=", 1)[1].rstrip("]"))
        assert len(first) < 25_000 and f"Row {next_line - 1} " in first
        assert read(path="long.md", start_line=next_line, ctx=ctx).startswith(f"Row {next_line} ")

        (agent.workspace.root / "fees.json").write_text(json.dumps([{"ID": i, "fixed_amount": 0.1}
                                                                   for i in range(2000)], indent=2))
        with pytest.raises(ToolError, match=r"load it with run_python \(json.load\)"):
            read(path="fees.json", ctx=ctx)
        (agent.workspace.root / "small.json").write_text('{"a": 1}')
        assert read(path="small.json", ctx=ctx).startswith('{"a": 1}')
    finally:
        await agent.close()


def test_selected_aci_answers_must_start_with_an_aci_letter():
    aci_rule = rule_for(GUIDELINES[4][0])  # "just the selected ACI ... {card_scheme}:{fee}"
    assert aci_rule.item == "aci" and rule_for(GUIDELINES[3][0]).item is None
    assert check_format("E:13.57", aci_rule) == []
    assert any("ACI's letter" in p for p in check_format("NexPay:0.20", aci_rule))
    assert check_format("NexPay:0.20", rule_for(GUIDELINES[3][0])) == []  # card scheme questions keep names


async def test_not_applicable_is_questioned_once_then_accepted(analyst):
    question = "Which country is merchant Zed in?\n\nGuidelines: Answer must be just the country code." + NA
    agent = analyst([
        act(call("submit_answer", {"answer": NOT_APPLICABLE, "summary": "No merchant called Zed in the data."}, "c1")),
        act(call("submit_answer", {"answer": NOT_APPLICABLE,
                                   "summary": "Searched merchant names case-insensitively: no Zed in any table."}, "c2")),
    ])
    try:
        result = await agent.run(question)
    finally:
        await agent.close()
    refusal = agent.llm.requests[1]["messages"][-1]["content"]
    assert "empty or null field means any value" in refusal
    assert result.final_text.startswith("**Answer:** `Not Applicable`")
    assert agent.state["submission"]["refusals"] == 1 and agent.state["submission"]["flags"] == []


# ---------------------------------------------------------------- v4: refusals that don't change right answers

LIST_RULE = ("Answer must be a list of values in comma separated list, eg: A, B, C. If the answer is "
             "an empty list, reply with an empty string." + NA)


def test_long_lists_are_not_refused_for_their_length():
    # v1-v3 (1465, 1472, 1493): a right 414-ID list (about 2,000 characters) was refused as too
    # long, and the agent "fixed" it by switching to a method that gave a short, wrong list.
    rule = rule_for(LIST_RULE)
    long_list = ", ".join(str(i) for i in range(1, 600))
    assert len(long_list) > 2000 and check_format(long_list, rule) == []
    assert any("characters" in p for p in check_format("x" * 25_000, rule))  # runaway text still caught
    assert any("characters" in p for p in check_format("word " * 500, rule_for("Answer must be just a number." + NA)))


@pytest.mark.parametrize("answer", ["E", "[E]", "['E']", '["E"]', "[ E ]"])
def test_one_letter_may_be_written_as_a_one_item_list(answer):
    # The questions say "provide the response in a list even if there is only one value"; the
    # guidelines say "just one letter". Both are scored right, so neither is refused.
    assert check_format(answer, rule_for("Answer must be just one letter." + NA)) == []


@pytest.mark.parametrize("answer", ["[E, A]", "e", "EA", "[]"])
def test_not_one_letter(answer):
    assert check_format(answer, rule_for("Answer must be just one letter." + NA))


def test_a_format_refusal_says_the_value_can_stay():
    format_only = analyst_module.refusal_message(["the number 1.234 has 3 decimals; round to 2"], [],
                                                 rule_for("Answer must be just a number rounded to 2 decimals." + NA))
    assert format_only.startswith("Answer not accepted. Format:") and analyst_module.FORMAT_ONLY in format_only
    assert "Expected: a number, at most 2 decimals." in format_only
    content_only = analyst_module.refusal_message([], ["not in any tool output this turn: 9.99"], None)
    assert analyst_module.FORMAT_ONLY not in content_only and "9.99" in content_only


async def test_rule_table_helpers_are_ready_in_the_python_session(analyst):
    code = ("rules = [{'ID': 1, 'kind': [], 'code': [5]}, {'ID': 2, 'kind': ['S'], 'code': []}, "
            "{'ID': 3, 'kind': ['R'], 'code': [5]}]\n"
            "print([r['ID'] for r in filter_rules(rules, kind='S', code=5)])")
    agent = analyst([
        act(call("run_python", {"code": code}, "c1")),
        act(call("submit_answer", {"answer": "1, 2", "summary": "filter_rules with empty fields as wildcards."}, "c2")),
    ])
    try:
        result = await agent.run("Which rules apply to kind S and code 5?\n\nGuidelines: " + LIST_RULE)
    finally:
        await agent.close()
    outputs = [e["content"] for e in agent.transcript if e.get("type") == "tool_end"]
    assert outputs[0].strip() == "[1, 2]", outputs
    assert result.final_text.startswith("**Answer:** `1, 2`")
    assert "filter_rules(rules, field=value" in agent.full_system_prompt()
