"""The analyst's "sql" tool set: the read-only connection, the four tools, the refusal rules
and the agent loop on a small SQLite database. Offline: the model is scripted."""

from __future__ import annotations

import json
import sqlite3

import pytest

from baseagent import ScriptedLLM
from baseagent.agents.analyst import agent as analyst_module
from baseagent.agents.analyst import sql as sql_module
from baseagent.agents.analyst.agent import SQL_PROMPT, SYSTEM_PROMPT, AnalystAgent, AnalystSettings
from baseagent.agents.analyst.answer_format import NOT_APPLICABLE
from baseagent.agents.analyst.sql import (KNOWLEDGE_MARK, Database, column_hints, format_result, near_duplicates,
                                          profile, result_frame, run_query, spelling_key, stem,
                                          uses_current_date, value_shape)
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


@pytest.mark.parametrize("sql, rows", [
    # On SQLite 3.40 the first use of a table function on a connection was refused ("read-only").
    ("SELECT name FROM pragma_table_info('customers') ORDER BY cid LIMIT 1", [("CustomerId",)]),
    ("SELECT COUNT(*) FROM pragma_foreign_key_list('customers')", [(0,)]),
    ("SELECT value FROM json_each('[7, 8]')", [(7,), (8,)]),
])
def test_table_functions_that_only_read_run(db_path, sql, rows):
    result = run_query(db_path, sql)
    assert result.error is None and result.rows == rows


@pytest.mark.parametrize("sql", [
    "UPDATE sqlite_master SET sql = ''",
    "PRAGMA writable_schema = ON",
    "SELECT * FROM pragma_journal_mode",  # a table function outside the list
])
def test_loading_table_functions_leaves_the_guard_as_strict(db_path, sql):
    assert not run_query(db_path, sql).ok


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


# ---------------------------------------------------------------- the "now" guard (v2)

@pytest.mark.parametrize("sql", [
    "SELECT strftime('%Y', 'now') - strftime('%Y', birth) FROM t",  # local358 v1c
    "SELECT date('now')", "SELECT julianday(\"now\")", "SELECT CURRENT_DATE", "select current_timestamp",
    "SELECT date()", "SELECT julianday( )", "SELECT strftime('%Y')",
])
def test_queries_that_read_the_current_date(sql):
    assert uses_current_date(sql)


@pytest.mark.parametrize("sql", [
    "SELECT strftime('%Y', birth_date) FROM t", "SELECT date(order_date, '+1 day') FROM t",
    "SELECT julianday(MAX(stamp)) - julianday(MIN(stamp)) FROM t", "SELECT known_now FROM t",
    "SELECT 1 -- not 'now'", "SELECT 1 /* CURRENT_DATE */", "SELECT nowhere FROM t",
])
def test_queries_on_the_datas_own_dates_pass(sql):
    assert not uses_current_date(sql)


async def test_the_current_date_is_refused_once_then_flagged(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    query = "SELECT Name, CAST(strftime('%Y', 'now') AS INTEGER) - 1990 AS age FROM customers"
    with pytest.raises(ToolError, match="real current date"):
        await submit(agent, query)
    await submit(agent, query)
    assert agent.state["submission"]["flags"] == ["uses the current date"]


async def test_one_refusal_per_question_in_all(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    query = "SELECT Name FROM customers WHERE Country = 'FR' AND date('now') > '2000-01-01'"
    with pytest.raises(ToolError) as refused:
        await submit(agent, query)
    assert "no rows" in str(refused.value) and "current date" in str(refused.value)  # both reasons at once
    await submit(agent, query)
    assert agent.state["submission"]["flags"] == ["empty result", "uses the current date"]


# ---------------------------------------------------------------- the column check (v4)

# The two slips the check is for, from the v3 logs (Brazilian_E_Commerce), and look-alikes it must
# leave alone. Replayed over v1-v3's 540 dev submissions it fired 21 times, all on wrong answers.
OLIST = {
    "olist_customers": ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city"],
    "olist_orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                     "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date",
                     "order_estimated_delivery_date"],
    "olist_order_items": ["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"],
}
Q032 = ("Could you help me find the sellers who excel in the following categories, considering only "
        "delivered orders: the seller with the highest number of distinct customer unique IDs, ...")
Q028 = ("Could you generate a report that shows the number of delivered orders for each month in the "
        "years 2016, 2017, and 2018? Each column represents a year, and each row represents a month")


def test_stems_match_across_word_forms():
    assert stem("delivered") == stem("delivery") == stem("deliver")
    assert stem("IDs") == stem("id") and stem("orders") == stem("order")
    assert stem("purchased") == stem("purchase")


def test_a_named_column_left_unused_is_noticed():  # local032 v3b/c/d: 1819 customers instead of 1790
    sql = ("SELECT i.seller_id, COUNT(DISTINCT o.customer_id) FROM olist_order_items i "
           "JOIN olist_orders o USING (order_id) WHERE o.order_status = 'delivered' GROUP BY 1")
    [hint] = column_hints(Q032, sql, OLIST)
    assert "'customer unique IDs'" in hint and "olist_customers.customer_unique_id" in hint
    assert "(it uses customer_id)" in hint


def test_the_named_column_in_use_passes():  # local032 v3a: right
    sql = ("SELECT i.seller_id, COUNT(DISTINCT c.customer_unique_id) FROM olist_order_items i "
           "JOIN olist_orders o USING (order_id) JOIN olist_customers c ON c.customer_id = o.customer_id "
           "WHERE o.order_status = 'delivered' GROUP BY 1")
    assert column_hints(Q032, sql, OLIST) == []


def test_records_dated_by_another_event_are_noticed():  # local028 v3a/b/d: purchase month
    sql = ("SELECT strftime('%m', order_purchase_timestamp) AS m, COUNT(*) FROM olist_orders "
           "WHERE order_status = 'delivered' GROUP BY m")
    [hint] = column_hints(Q028, sql, OLIST)
    assert "'delivered'" in hint and "order_delivered_customer_date" in hint
    assert hint.endswith("dates the records by order_purchase_timestamp")


@pytest.mark.parametrize("sql", [
    # local028 v3c (right): dated by the delivery
    ("SELECT strftime('%m', order_delivered_customer_date), COUNT(*) FROM olist_orders "
     "WHERE order_status = 'delivered' GROUP BY 1"),
    # no date in use: nothing to compare
    "SELECT COUNT(*) FROM olist_orders WHERE order_status = 'delivered'",
])
def test_the_events_own_date_passes(sql):
    assert column_hints(Q028, sql, OLIST) == []


def test_short_words_and_one_word_columns_are_not_names():
    dims = {"legislation_date_dim": ["date", "month_name", "day_of_month", "year"],
            "people": ["name", "id"]}
    question = "How many legislators by the day of the month, and their name?"  # 'of' in day_of_month
    assert column_hints(question, "SELECT date, COUNT(*) FROM legislation_date_dim GROUP BY 1", dims) == []
    assert column_hints("", "SELECT 1", OLIST) == []


VEG = {"loss_rates": ["item_code", "item_name", "loss_rate_%"], "sales": ["item_code", "Unit Price", "qty"]}


@pytest.mark.parametrize("sql", [  # held-out local284, local285: asked about a column in use
    'SELECT AVG("loss_rate_%") FROM loss_rates',
    "SELECT AVG(l.`loss_rate_%`) FROM loss_rates l",
    "SELECT AVG([Loss_Rate_%]) FROM loss_rates",
])
def test_a_quoted_name_with_other_characters_counts_as_used(sql):
    assert column_hints("What is the average loss rate?", sql, VEG) == []


def test_a_quoted_name_left_unused_is_still_noticed():
    [hint] = column_hints("What is the average loss rate?", "SELECT COUNT(*) FROM loss_rates", VEG)
    assert "loss_rates.loss_rate_%" in hint
    [hint] = column_hints("Total by unit price", 'SELECT SUM(qty) FROM sales', VEG)
    assert "sales.Unit Price" in hint
    assert column_hints("Total by unit price", 'SELECT "Unit Price", SUM(qty) FROM sales GROUP BY 1', VEG) == []


async def test_a_failing_column_check_lets_the_answer_through(tmp_path, db_path, monkeypatch):
    async def broken(self):
        raise RuntimeError("no columns today")
    monkeypatch.setattr(Database, "all_columns", broken)
    agent = sql_agent(tmp_path, db_path)
    agent.state["question"] = "How many customers are there?"
    await submit(agent, "SELECT COUNT(*) FROM customers")
    assert agent.state["submission"]["flags"] == ["column check failed (RuntimeError)"]


async def test_the_other_checks_still_ask_when_the_column_check_fails(tmp_path, db_path, monkeypatch):
    async def broken(self):
        raise RuntimeError("no columns today")
    monkeypatch.setattr(Database, "all_columns", broken)
    agent = sql_agent(tmp_path, db_path)
    agent.state["question"] = "Which customers are in France?"
    with pytest.raises(ToolError, match="no rows"):
        await submit(agent, "SELECT Name FROM customers WHERE Country = 'FR'")


async def test_the_column_check_asks_once_then_flags(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path)
    agent.state["question"] = "List each customer's Name and their invoice total"
    query = "SELECT c.Name, SUM(i.Total) FROM customers c JOIN invoices i USING (CustomerId) GROUP BY 1"
    await submit(agent, query)  # 'Name' is one word: no question
    assert agent.state["submission"]["flags"] == []
    agent = sql_agent(tmp_path, db_path)
    agent.state["question"] = "Count invoices per Customer Id"
    query = "SELECT c.Name, COUNT(*) FROM customers c JOIN invoices i USING (CustomerId) GROUP BY 1"
    await submit(agent, query)  # CustomerId is in the query (USING): no question
    assert agent.state["submission"]["flags"] == []
    agent = sql_agent(tmp_path, db_path)
    agent.state["question"] = "Count invoices per Customer Id"
    query = "SELECT i.InvoiceId FROM invoices i"
    with pytest.raises(ToolError, match=r"'Customer Id'.*customers.CustomerId.*Check which column"):
        await submit(agent, query)
    await submit(agent, query)
    assert agent.state["submission"]["flags"] == ["column check"]


async def test_the_question_is_kept_without_its_external_knowledge(tmp_path, db_path):
    agent = sql_agent(tmp_path, db_path, script=[
        call("submit_sql", sql="SELECT 1 AS one", summary="A constant, for the test.")])
    await agent.run("How many users?" + KNOWLEDGE_MARK + "users.md):\n\nA user_id is a person.")
    assert agent.state["question"] == "How many users?"


# ---------------------------------------------------------------- profile_column (v2)

@pytest.fixture
def log_db(tmp_path):
    """Spellings of one page (local330) and years with a prefix (local097)."""
    path = tmp_path / "log.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE activity_log (session TEXT, stamp TEXT, path TEXT);
        CREATE TABLE movie ("Title" TEXT, year TEXT, rating REAL);
    """)
    rows = ([("s1", "t", "/detail")] * 55 + [("s1", "t", "/detail/")] * 24 + [("s2", "t", "/search_list")] * 50
            + [("s2", "t", "/search_list/")] * 22 + [("s3", "t", "")] * 12 + [("s3", "t", "/")] * 16
            + [("s4", "t", "/Complete")] * 3 + [("s4", "t", " /complete ")] * 2 + [("s5", "t", None)] * 4)
    conn.executemany("INSERT INTO activity_log VALUES (?, ?, ?)", rows)
    conn.executemany("INSERT INTO movie VALUES (?, ?, ?)",
                     [("a", "2009", 7.0), ("b", "I 2009", 6.5), ("c", "2010", None), ("d", "II 2011", 8.0)])
    conn.commit()
    conn.close()
    return path


def test_spelling_keys_and_shapes():
    assert spelling_key("/Detail/") == spelling_key(" /detail ") == "/detail"
    assert spelling_key("/") == "/" and spelling_key("") == ""  # a lone slash isn't merged with empty
    assert value_shape("I 2009") == "a 9999" and value_shape("2017-01-09 12:19") == "9999-99-99 99:99"
    groups = near_duplicates({"/detail": 55, "/detail/": 24, "/x": 1, "/Complete": 3, " /complete ": 2})
    assert groups == [[("/detail", 55), ("/detail/", 24)], [("/Complete", 3), (" /complete ", 2)]]


def test_profile_shows_spellings_of_one_page(log_db):
    text = profile(log_db, "activity_log", "path")
    assert "188 rows, 8 distinct values, 4 NULL, 12 empty strings"  # COUNT(DISTINCT) skips NULL in text
    assert 'Spellings of the same value' in text and "3 groups" in text
    assert '- "/detail" (55), "/detail/" (24)' in text  # the local330 miss, in one call
    assert '- "/search_list" (50), "/search_list/" (22)' in text
    assert '"/Complete" (3), " /complete " (2)' in text
    assert '"/" (16), "" (12)' not in text


def test_profile_shows_formats_of_dirty_years_and_number_ranges(log_db):
    text = profile(log_db, "movie", "year")
    assert "9999 | 2 | 2 | 2009" in text and "a 9999 | 1 | 1 | I 2009" in text  # the local097 miss
    assert "No two text values differ" in text
    numbers = profile(log_db, "movie", "rating")
    assert "Numbers range from 6.5 to 8.0" in numbers and "1 NULL" in numbers and "Text formats" not in numbers


async def test_profile_column_tool_resolves_names_and_lists_columns(tmp_path, log_db):
    agent = sql_agent(tmp_path, log_db)
    ctx = ToolContext(agent, "c")
    text = await sql_module.profile_column.handler(table="MOVIE", column='"title"', ctx=ctx)
    assert text.startswith("movie.Title: 4 rows") and agent.state["profiled"] == ["movie.Title"]
    with pytest.raises(ToolError, match="Columns: Title, year, rating"):
        await sql_module.profile_column.handler(table="movie", column="genre", ctx=ctx)
    with pytest.raises(ToolError, match="No table named"):
        await sql_module.profile_column.handler(table="films", column="year", ctx=ctx)


# ---------------------------------------------------------------- prompt and skills (v2)

def test_the_prompt_asks_for_the_columns_a_checker_needs():
    assert "no explanatory columns" not in SQL_PROMPT  # v1's line: the agent dropped checked columns
    for part in ("a column naming each entity", "a column for every value the question asks for",
                 "the number behind any ranking, label", "grouped by exactly the keys", "profile_column",
                 "answered by its last step",  # v3: local055 returned one row per customer
                 "Repeated records count as they are"):  # v3: local040 / local358 deduplicated rows
        assert part in SQL_PROMPT


async def test_skill_areas_load_only_those_areas(tmp_path, db_path, monkeypatch):
    base = tmp_path / "knowledge" / "skills"
    for area, name in (("sql", "answer-table-shape"), ("data-analysis", "rule-table-matching")):
        folder = base / area / name
        folder.mkdir(parents=True)
        (base / area / "GROUP.md").write_text(f"---\ntitle: {area}\ndescription: d\n---\n")
        (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: about {name}\n---\nbody\n")
    monkeypatch.setattr(analyst_module, "KNOWLEDGE_SKILLS", base)
    monkeypatch.setattr(AnalystAgent, "optional_skills_dirs", (base,))
    only_sql = sql_agent(tmp_path, db_path, skill_areas=["sql"])
    await only_sql.ensure_ready()
    prompt = only_sql.full_system_prompt()
    assert "about answer-table-shape" in prompt and "rule-table-matching" not in prompt
    every = sql_agent(tmp_path, db_path)  # skill_areas None: every area, as before
    await every.ensure_ready()
    assert "rule-table-matching" in every.full_system_prompt()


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
    assert sorted(agent.tools) == ["describe_table", "profile_column", "run_sql", "submit_sql"]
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
