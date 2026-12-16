"""The analyst's "sql" tool set: the read-only connection, the three tools, the refusal rules
and the agent loop on a small SQLite database. Offline: the model is scripted."""

from __future__ import annotations

import json
import sqlite3

import pytest

from baseagent import ScriptedLLM
from baseagent.agents.analyst import agent as analyst_module
from baseagent.agents.analyst import sql as sql_module
from baseagent.agents.analyst.agent import SYSTEM_PROMPT, AnalystAgent, AnalystSettings
from baseagent.agents.analyst.answer_format import NOT_APPLICABLE
from baseagent.agents.analyst.sql import Database, format_result, result_frame, run_query
from baseagent.core.agent import AgentSettings
from baseagent.core.tools import ToolContext, ToolError
from baseagent.core.workspace import Workspace


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE customers (CustomerId INTEGER PRIMARY KEY, Name TEXT, Country TEXT);
        CREATE TABLE invoices (InvoiceId INTEGER PRIMARY KEY,
                               CustomerId INTEGER REFERENCES customers(CustomerId), Total REAL);
        INSERT INTO customers VALUES (1, 'Ann', 'CA'), (2, 'Bo', 'US'), (3, 'Cy', 'CA');
        INSERT INTO invoices VALUES (10, 1, 5.0), (11, 1, 7.5), (12, 2, 3.0), (13, 3, 1.25);
        CREATE TABLE big (n INTEGER);
    """)
    conn.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(2_500)])
    conn.commit()
    conn.close()
    (tmp_path / "other.sqlite").write_bytes(b"")
    return path


@pytest.fixture
def schema_dir(tmp_path):
    folder = tmp_path / "schema" / "shop"
    folder.mkdir(parents=True)
    (folder / "customers.json").write_text(json.dumps({
        "table_name": "customers", "column_names": ["CustomerId", "Name", "Country"],
        "column_types": ["INTEGER", "TEXT", "TEXT"],
        "description": ["", "full name", "ISO country code of the billing address"],
        "sample_rows": [{"CustomerId": 3, "Name": "Cy", "Country": "CA"}],
    }))
    return folder


# ---------------------------------------------------------------- the connection

@pytest.mark.parametrize("sql", [
    "INSERT INTO customers VALUES (4, 'Di', 'MX')",
    "DELETE FROM invoices",
    "DROP TABLE customers",
    "CREATE TABLE t (x)",
    "PRAGMA query_only = OFF",
    "PRAGMA journal_mode = WAL",
])
def test_the_connection_refuses_writes_and_setting_pragmas(db_path, sql):
    result = run_query(db_path, sql)
    assert not result.ok and "read-only" in result.error
    assert run_query(db_path, "SELECT COUNT(*) FROM customers").rows == [(3,)]


def test_attach_is_refused_so_no_other_database_is_reachable(db_path, tmp_path):
    other = tmp_path / "held_out.sqlite"
    sqlite3.connect(other).executescript("CREATE TABLE answers (x); INSERT INTO answers VALUES (42);")
    result = run_query(db_path, f"ATTACH DATABASE '{other}' AS h")
    assert not result.ok and "read-only" in result.error


def test_schema_pragmas_and_ctes_still_run(db_path):
    assert run_query(db_path, "PRAGMA table_info(customers)").total == 3
    assert run_query(db_path, "SELECT name FROM pragma_table_info('invoices')").total == 3
    cte = "WITH t AS (SELECT CustomerId, SUM(Total) s FROM invoices GROUP BY 1) SELECT MAX(s) FROM t"
    assert run_query(db_path, cte).rows == [(12.5,)]


def test_one_statement_at_a_time(db_path):
    result = run_query(db_path, "SELECT 1; SELECT 2")
    assert not result.ok and "one statement" in result.error


def test_a_runaway_query_is_stopped_at_the_deadline(db_path):
    endless = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT COUNT(*) FROM r"
    result = run_query(db_path, endless, seconds=0.5)
    assert result.timed_out and "stopped after 0.5 s" in result.error


def test_the_agent_sees_the_first_rows_and_the_count(db_path):
    result = run_query(db_path, "SELECT n FROM big", view_rows=200)
    assert result.total == 2_500 and len(result.rows) == 200 and not result.more
    assert format_result(result).startswith("2,500 rows (first 200 shown)")
    capped = run_query(db_path, "SELECT n FROM big", count_limit=1_000)
    assert capped.more and capped.count_text() == "more than 1,000"
    empty = run_query(db_path, "SELECT * FROM customers WHERE Country = 'FR'")
    assert format_result(empty) == "0 rows. Columns: CustomerId, Name, Country"


def test_result_frame_is_the_full_result(db_path):
    frame = result_frame(db_path, "SELECT n FROM big")
    assert len(frame) == 2_500 and list(frame.columns) == ["n"]
    with pytest.raises(RuntimeError, match="read-only"):
        result_frame(db_path, "DELETE FROM big")


# ---------------------------------------------------------------- the database

def test_describe_uses_the_schema_docs_and_the_keys(db_path, schema_dir):
    db = Database("shop", db_path, schema_dir)
    assert db.tables() == ["big", "customers", "invoices"]
    text = db.describe("CUSTOMERS")
    assert "- Country TEXT: ISO country code of the billing address" in text
    assert "- CustomerId INTEGER PRIMARY KEY" in text
    assert "Sample rows (1):" in text and "3 | Cy | CA" in text
    invoices = db.describe("invoices")  # no doc: columns and samples from the database
    assert "- CustomerId -> customers.CustomerId" in invoices and "10 | 1 | 5.0" in invoices


def test_an_unknown_table_lists_the_real_ones(db_path):
    with pytest.raises(ToolError, match="Tables: big, customers, invoices"):
        Database("shop", db_path).describe("orders")


# ---------------------------------------------------------------- submit_sql

def sql_agent(tmp_path, db_path, script=(), **settings):
    agent = AnalystAgent(ScriptedLLM(list(script)), AnalystAgent.make_settings(tools="sql", **settings),
                         workspace=Workspace(tmp_path / "ws"))
    agent.use_database(Database("shop", db_path))
    return agent


async def submit(agent, sql, summary="Summed invoice totals per customer from invoices."):
    return await sql_module.submit_sql.handler(sql=sql, summary=summary, ctx=ToolContext(agent, "c"))


async def test_a_failing_query_is_refused_every_time(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    for _ in range(3):
        with pytest.raises(ToolError, match="the query failed"):
            await submit(agent, "SELECT nope FROM customers")
    assert agent.state["sql_errors"] == 3 and "submission" not in agent.state


async def test_an_empty_result_is_refused_once_then_accepted_and_flagged(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    query = "SELECT Name FROM customers WHERE Country = 'FR'"
    with pytest.raises(ToolError, match="returns no rows"):
        await submit(agent, query)
    result = await submit(agent, query)
    assert result.end_turn
    assert agent.state["submission"]["flags"] == ["empty result"]
    assert agent.state["submission"]["refusals"] == 1


async def test_a_large_result_is_refused_once(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    with pytest.raises(ToolError, match="2,500 rows"):
        await submit(agent, "SELECT n FROM big")
    await submit(agent, "SELECT n FROM big")
    assert agent.state["submission"]["flags"] == ["large result (2,500 rows)"]


async def test_a_good_query_is_accepted_at_once(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    query = "SELECT c.Name, SUM(i.Total) AS total FROM customers c JOIN invoices i USING (CustomerId) GROUP BY 1"
    result = await submit(agent, query)
    assert result.end_turn and "Ann | 12.5" in result.content and "```sql" in result.content
    sub = agent.state["submission"]
    assert (sub["rows"], sub["columns"], sub["flags"], sub["refusals"]) == (3, ["Name", "total"], [], 0)


async def test_submit_needs_a_summary(tmp_path, db_path):
    with pytest.raises(ToolError, match="summary"):
        await submit(sql_agent(tmp_path, db_path), "SELECT 1", summary="done")


# ---------------------------------------------------------------- the agent

def call(name, **args):
    return {"tool_calls": [{"id": f"c-{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


async def test_sql_mode_tools_prompt_and_no_skills(tmp_path, db_path, monkeypatch):
    skills = tmp_path / "knowledge" / "skills" / "x"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: x\ndescription: a skill\n---\nbody\n")
    monkeypatch.setattr(AnalystAgent, "optional_skills_dirs", (tmp_path / "knowledge" / "skills",))
    agent = sql_agent(tmp_path, db_path, use_skills=False)
    await agent.ensure_ready()
    assert sorted(agent.tools) == ["describe_table", "run_sql", "submit_sql"]
    prompt = agent.full_system_prompt()
    assert "Database: shop, read-only. Tables (3): big, customers, invoices" in prompt
    assert "invoke_skill" not in agent.tools and "a skill" not in prompt
    with_skills = sql_agent(tmp_path, db_path)  # use_skills defaults to True
    await with_skills.ensure_ready()
    assert "invoke_skill" in with_skills.tools


async def test_python_mode_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(analyst_module, "ROOT", tmp_path)
    agent = AnalystAgent(ScriptedLLM([]), workspace=Workspace(tmp_path / "ws"))
    assert agent.settings.tools == "python" and agent.settings.use_skills
    await agent.ensure_ready()
    assert {"read_file", "run_python", "submit_answer"} <= set(agent.tools)
    assert agent.system_prompt() == SYSTEM_PROMPT.format(
        datasets="- No shared datasets are linked in this chat.", na=NOT_APPLICABLE)
    await agent.close()


def test_plain_agent_settings_become_analyst_settings():
    agent = AnalystAgent(ScriptedLLM([]), AgentSettings(max_steps=7))
    assert isinstance(agent.settings, AnalystSettings) and agent.settings.max_steps == 7


async def test_the_loop_describes_queries_and_submits(tmp_path, db_path):
    query = "SELECT Country, COUNT(*) AS n FROM customers GROUP BY Country ORDER BY n DESC"
    agent = sql_agent(tmp_path, db_path, script=[
        call("describe_table", table="customers"),
        call("run_sql", sql="SELECT DISTINCT Country FROM customers"),
        {"content": "CA has the most customers."},  # a plain reply: nudged, not final
        call("submit_sql", sql=query, summary="Counted customers per Country in customers."),
    ])
    result = await agent.run("Which country has the most customers? Give each country's count.")
    assert agent.state["submission"]["sql"] == query and agent.state["submission"]["rows"] == 2
    assert result.stop_reason == "final" and "CA | 2" in result.final_text
    assert agent.state["described"] == ["customers"] and len(agent.state["queries"]) == 1
    # the next question starts clean
    agent.llm.script = [call("submit_sql", sql="SELECT 1 AS one", summary="A constant, for the test.")]
    await agent.run("Another question?")
    assert "described" not in agent.state and agent.state["submission"]["sql"] == "SELECT 1 AS one"


def test_use_database_needs_the_file(tmp_path):
    agent = AnalystAgent(ScriptedLLM([]), AnalystAgent.make_settings(tools="sql"))
    with pytest.raises(FileNotFoundError):
        agent.use_database(Database("x", tmp_path / "missing.sqlite"))
