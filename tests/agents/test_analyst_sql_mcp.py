"""The SQLite MCP server and the analyst's MCP client (the Spider MCP round).

The round is a refactor check: through MCP the agent must see exactly what the direct tools
show. So most tests run the same call both ways and compare. Each test starts a real server
process over stdio (connect and close in the test's own task, as the client requires)."""

from __future__ import annotations

import json
import sqlite3

import pytest

pytest.importorskip("mcp")

from baseagent import ScriptedLLM
from baseagent.agents.analyst import sql as sql_module
from baseagent.agents.analyst.agent import AnalystAgent
from baseagent.agents.analyst.sql import Database, QueryResult
from baseagent.agents.analyst.sql_mcp import (
    McpDatabase,
    decode_result,
    encode_result,
)
from baseagent.core.tools import ToolContext, ToolError
from baseagent.core.workspace import Workspace


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE customers (CustomerId INTEGER PRIMARY KEY, Name TEXT, Country TEXT);
        CREATE TABLE invoices (InvoiceId INTEGER PRIMARY KEY,
                               CustomerId INTEGER REFERENCES customers(CustomerId), Total REAL, Note BLOB);
        CREATE TABLE activity_log (session TEXT, stamp TEXT, path TEXT);
        INSERT INTO customers VALUES (1, 'Ann', 'CA'), (2, 'Bo', 'US'), (3, 'Cy', NULL);
        INSERT INTO invoices VALUES (10, 1, 5.0, x'00ff'), (11, 1, 0.1, NULL), (12, 2, 1e-7, NULL),
                                    (13, 3, 1.25, NULL);
        CREATE TABLE big (n INTEGER);
    """)
    conn.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(2_500)])
    conn.executemany("INSERT INTO activity_log VALUES (?, ?, ?)",
                     [("s1", "t", "/detail")] * 5 + [("s2", "t", "/detail/")] * 3 + [("s3", "t", "Line\nbreak|pipe")])
    conn.commit()
    conn.close()
    schema = tmp_path / "schema"
    schema.mkdir()
    (schema / "customers.json").write_text(json.dumps({
        "table_name": "customers", "column_names": ["CustomerId", "Name", "Country"],
        "description": ["", "full name", "ISO country code"],
        "sample_rows": [{"CustomerId": 3, "Name": "Cy", "Country": None}]}))
    return Database("shop", path, schema_dir=schema)


QUERIES = [
    "SELECT * FROM customers",
    "SELECT InvoiceId, Total, Note FROM invoices",  # floats keep their repr, bytes survive
    "SELECT n FROM big",  # more rows than the view, and the count
    "SELECT nope FROM customers",  # an error
    "DELETE FROM customers",  # a write: refused by the authorizer
    "ATTACH DATABASE 'other.sqlite' AS o",  # refused too
    "SELECT path, COUNT(*) FROM activity_log GROUP BY path",
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5) SELECT x FROM c",
]


def test_results_survive_the_json_trip():
    result = QueryResult(columns=["a", "b", "c"], rows=[(1, 0.1, b"\x00\xff"), (None, 1e-7, "x|y")],
                         total=2, more=False)
    assert decode_result(json.loads(json.dumps(encode_result(result)))) == result


async def test_every_source_method_answers_the_same_through_mcp(db):
    mcp_db = await McpDatabase(db).connect()
    try:
        assert mcp_db.tables() == db.tables()
        assert await mcp_db.all_columns() == await db.all_columns()
        for sql in QUERIES:
            assert await mcp_db.query(sql) == await db.query(sql), sql
        for table in ("customers", "INVOICES", '"big"'):
            assert await mcp_db.describe_table(table) == await db.describe_table(table)
        for table, column in (("activity_log", "path"), ("invoices", "total"), ("customers", "Country")):
            assert await mcp_db.profile_column(table, column) == await db.profile_column(table, column)
        for call in (lambda d: d.describe_table("nope"), lambda d: d.profile_column("customers", "nope")):
            with pytest.raises(ToolError) as direct:
                await call(db)
            with pytest.raises(ToolError) as through:
                await call(mcp_db)
            assert str(through.value) == str(direct.value)  # the same message for the model
    finally:
        await mcp_db.close()
    assert not mcp_db.connected


def agent_with(tmp_path, database, name):
    agent = AnalystAgent(ScriptedLLM([]), AnalystAgent.make_settings(tools="sql"),
                         workspace=Workspace(tmp_path / name))
    agent.use_database(database)
    return agent


async def outcome(tool, agent, **kwargs):
    """What the model sees from one tool call: (content, is_error, end_turn) or the error."""
    try:
        r = await tool.handler(**kwargs, ctx=ToolContext(agent, "c"))
    except ToolError as exc:
        return ("error", str(exc))
    r = r if not isinstance(r, str) else sql_module.ToolResult(r)
    return (r.content, r.is_error, r.end_turn)


async def test_the_tools_show_the_model_the_same_text(tmp_path, db):
    mcp_db = await McpDatabase(db).connect()
    try:
        direct, through = agent_with(tmp_path, db, "a"), agent_with(tmp_path, mcp_db, "b")
        assert direct.system_prompt() == through.system_prompt()  # the table list included
        for agent in (direct, through):
            agent.state["question"] = "Count invoices per Customer Id"  # the column check runs
        calls = [(sql_module.describe_table, {"table": "customers"}),
                 (sql_module.describe_table, {"table": "missing"}),
                 (sql_module.profile_column, {"table": "activity_log", "column": "path"})]
        calls += [(sql_module.run_sql, {"sql": q}) for q in QUERIES]
        calls += [(sql_module.submit_sql, {"sql": "SELECT n FROM big", "summary": "All the numbers in big."}),
                  (sql_module.submit_sql, {"sql": "SELECT InvoiceId FROM invoices",
                                           "summary": "Invoice ids, without the customer."})]
        for tool, kwargs in calls:
            assert await outcome(tool, through, **kwargs) == await outcome(tool, direct, **kwargs), (tool.name, kwargs)
        for key in ("described", "queries", "profiled", "refusals", "submission"):
            assert through.state.get(key) == direct.state.get(key), key
        # the first submission was refused (large result, and the column check: the question
        # names "Customer Id"); the second was accepted and flagged — the same both ways
        assert through.state["refusals"] == 1 and through.state["submission"]["flags"] == ["column check"]
    finally:
        await mcp_db.close()


async def test_the_agent_loop_runs_through_mcp_and_close_stops_the_server(tmp_path, db):
    def call(name, **args):
        return {"tool_calls": [{"id": f"c-{name}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}

    query = "SELECT Country, COUNT(*) AS n FROM customers GROUP BY Country ORDER BY n DESC"
    mcp_db = await McpDatabase(db).connect()
    agent = AnalystAgent(ScriptedLLM([
        call("describe_table", table="customers"),
        call("run_sql", sql="SELECT DISTINCT Country FROM customers"),
        call("submit_sql", sql=query, summary="Counted customers per Country in customers."),
    ]), AnalystAgent.make_settings(tools="sql"), workspace=Workspace(tmp_path / "ws"))
    agent.use_database(mcp_db)
    try:
        result = await agent.run("How many customers per country?")
    finally:
        await agent.close()  # always: an open stdio session would hang the test's event loop
    assert result.stop_reason == "final" and agent.state["submission"]["rows"] == 3
    assert agent.state["described"] == ["customers"]
    assert not mcp_db.connected
    with pytest.raises(ToolError, match="not connected"):
        await mcp_db.query("SELECT 1")


async def test_connect_needs_the_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        await McpDatabase(Database("x", tmp_path / "missing.sqlite")).connect()


@pytest.mark.parametrize("through_mcp", [False, True])
async def test_a_view_that_no_longer_runs_does_not_block_submitting(tmp_path, db, through_mcp):
    """Spider's oracle_sql has a view over columns that don't exist: reading its columns fails,
    and the column check then failed every submit_sql on that database (final held-out run)."""
    conn = sqlite3.connect(db.path)
    conn.execute("CREATE VIEW hire_periods AS SELECT ehp.start_date FROM customers ehp")
    conn.commit()
    conn.close()
    source = await McpDatabase(db).connect() if through_mcp else db
    try:
        agent = agent_with(tmp_path, source, "ws")
        agent.state["question"] = "How many customers are there?"
        result = await sql_module.submit_sql.handler(
            sql="SELECT COUNT(*) FROM customers", summary="Counted the rows of customers.",
            ctx=ToolContext(agent, "c"))
        assert result.end_turn
        columns = await source.all_columns()
        assert "hire_periods" not in columns and columns["customers"] == ["CustomerId", "Name", "Country"]
    finally:
        if through_mcp:
            await source.close()
