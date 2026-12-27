"""The units and spelling checks, the note on an unused join, and the second reading shown with an answer."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from baseagent import ScriptedLLM
from baseagent.agents.analyst import sql as sql_module
from baseagent.agents.analyst.agent import AnalystAgent
from baseagent.agents.analyst.lesson import close_lesson
from baseagent.agents.analyst.sql import Database, sql_code
from baseagent.agents.analyst.sql_checks import (NO_UNIT, join_hints, mixed_units, spelling_hint, spellings_in,
                                                 units_hint, units_in, units_line)
from baseagent.agents.analyst.sql_mcp import McpDatabase
from baseagent.core.tools import ToolContext, ToolError
from baseagent.core.workspace import Workspace


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "work.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE pay (id INTEGER, company TEXT, salary TEXT);
        INSERT INTO pay VALUES (1, 'A', '₹4,65,001/yr'), (2, 'A', '₹30,147/mo'),
                               (3, 'B', '₹9,00,000/yr'), (4, 'B', '₹50,000/mo');
        CREATE TABLE matches (match_id INTEGER, season TEXT);
        INSERT INTO matches VALUES (1, 's1'), (2, 's1');
        CREATE TABLE balls (match_id INTEGER, over_id INTEGER, runs INTEGER);
        INSERT INTO balls VALUES (1, 1, 4), (1, 2, 6), (2, 1, 1), (3, 1, 30);
        CREATE TABLE overs (match_id INTEGER, over_id INTEGER, bowler TEXT);
        INSERT INTO overs VALUES (1, 1, 'x'), (1, 2, 'y'), (2, 1, 'x'), (3, 1, 'z');
        CREATE TABLE log (session TEXT, path TEXT);
        INSERT INTO log VALUES ('a', '/detail'), ('a', '/detail/'), ('b', '/detail/'), ('b', '/');
    """)
    conn.commit()
    conn.close()
    return Database("work", path)


def agent_for(tmp_path, db, name="ws"):
    agent = AnalystAgent(ScriptedLLM([]), AnalystAgent.make_settings(tools="sql"), workspace=Workspace(tmp_path / name))
    agent.use_database(db)
    return agent


async def submit(agent, sql, **other):
    return await sql_module.submit_sql.handler(
        sql=sql, summary="Worked out from the tables of this database.", ctx=ToolContext(agent, "c"), **other)


async def profile_salary(agent):
    result = await sql_module.profile_column.handler(table="pay", column="salary", ctx=ToolContext(agent, "c"))
    return result if isinstance(result, str) else result.content


# ---------------------------------------------------------------- mixed units

@pytest.mark.parametrize("values, units", [
    (["₹4,65,001/yr", "₹3,000/yr", "₹30,147/mo", "₹1/mo"], {"₹/mo": 2, "₹/yr": 2}),
    (["3 kg", "2kg", "500 g", "20 g", "7"], {"g": 2, "kg": 2, NO_UNIT: 1}),
    (["$40", "$5", "€3", "€9.50"], {"$": 2, "€": 2}),
])
def test_amounts_in_different_units_are_found(values, units):
    found = mixed_units(dict.fromkeys(values, 1))
    assert found == units
    assert units_in("Rows: 4\n" + units_line(found) + "\nmore") == units


@pytest.mark.parametrize("values", [
    ["32 minutes", "20 mins", "25mins", "40", "15 minute", "10 minutes"],  # one unit, spelled four ways
    ["20km", "13.4km", "23.4", "10"],  # a missing unit isn't a second one
    ["1st", "2nd", "3rd", "4th", "21st", "22nd"],
    ["10am", "11am", "2pm", "3pm"],
    ["12A", "12B", "14A", "14B", "9F", "8F"],  # seats
    ["2019-01-02", "2019-01-03"], ["Ann", "Bo"], ["", " "],
    ["5 kg", "6 kg", "3 g"],  # one odd value
    ["10 High St", "12 Low Rd", "3 kg", "4 kg", "5 g", "6 g"],  # mostly amounts, but not a column of them
])
def test_other_text_is_not_mixed_units(values):
    assert mixed_units(dict.fromkeys(values, 1)) == {}


STRIP = "CAST(REPLACE(REPLACE(salary, '₹', ''), ',', '') AS REAL)"


@pytest.mark.parametrize("sql, asks", [
    (f"SELECT AVG({STRIP}) FROM pay", True),
    (f"SELECT AVG(CASE WHEN salary LIKE '%/mo' THEN 12 ELSE 1 END * {STRIP}) FROM pay", False),
    ("SELECT AVG(CAST(REPLACE(REPLACE(salary, '/yr', ''), '/mo', '') AS REAL)) FROM pay", True),  # stripped only
    ("SELECT AVG(CAST(REPLACE(salary, '/mo', '') AS REAL) * IIF(salary LIKE '%/mo', 12, 1)) FROM pay", False),
    ("SELECT AVG(salary) AS monthly FROM pay WHERE company = 'A'", True),  # "mo" in a name is no mention
    ("SELECT salary FROM pay", False),
    ("SELECT AVG(id) FROM pay", False),
])
def test_the_units_question(sql, asks):
    assert bool(units_hint(sql, sql_code(sql), "pay.salary", {"₹/mo": 2, "₹/yr": 2})) is asks


@pytest.mark.parametrize("through_mcp", [False, True])
async def test_a_query_that_mixes_units_is_asked_about_once(tmp_path, db, through_mcp):
    source = await McpDatabase(db).connect() if through_mcp else db
    try:
        agent = agent_for(tmp_path, source)
        assert 'Different units in this column: {"₹/mo": 2, "₹/yr": 2}' in await profile_salary(agent)
        with pytest.raises(ToolError, match="pay.salary mixes units"):
            await submit(agent, f"SELECT AVG({STRIP}) FROM pay")
        assert (await submit(agent, f"SELECT AVG({STRIP}) FROM pay")).end_turn
        assert agent.state["submission"]["flags"] == ["mixed units"]
    finally:
        if through_mcp:
            await source.close()


async def test_units_seen_in_one_question_are_forgotten_in_the_next(tmp_path, db):
    agent = agent_for(tmp_path, db)
    await profile_salary(agent)
    await sql_module.profile_column.handler(table="log", column="path", ctx=ToolContext(agent, "c"))
    assert agent.state["units"] and agent.state["spellings"]
    agent.llm = ScriptedLLM(["done"])
    await agent.run("Another question")
    assert "units" not in agent.state and "spellings" not in agent.state


# ---------------------------------------------------------------- joins that only lose rows

LOSES = ("SELECT o.bowler, SUM(b.runs) AS runs FROM balls b JOIN matches m ON m.match_id = b.match_id "
         "JOIN overs o ON o.match_id = b.match_id AND o.over_id = b.over_id GROUP BY o.bowler")


@pytest.mark.parametrize("through_mcp", [False, True])
async def test_a_join_that_only_loses_rows_is_noted_and_never_sent_back(tmp_path, db, through_mcp):
    source = await McpDatabase(db).connect() if through_mcp else db
    try:
        agent = agent_for(tmp_path, source)
        result = await submit(agent, LOSES)
        assert result.end_turn and "**Note:** The query joins matches without using any" in result.content
        assert "(2 rows with it, 3 without)" in result.content
        submission = agent.state["submission"]
        assert submission["rows"] == 2 and len(submission["notes"]) == 1
        assert submission["flags"] == [] and submission["refusals"] == 0
    finally:
        if through_mcp:
            await source.close()


async def test_every_join_to_the_table_is_opened_together(tmp_path, db):
    """local025 joined it in two CTEs: opening one would still lose the rows in the other."""
    sql = ("WITH a AS (SELECT b.match_id, SUM(b.runs) r FROM balls b JOIN matches m ON m.match_id = b.match_id "
           "GROUP BY 1), c AS (SELECT o.match_id, COUNT(*) n FROM overs o JOIN matches m USING (match_id) GROUP BY 1) "
           "SELECT a.match_id, a.r, c.n FROM a JOIN c ON c.match_id = a.match_id")
    assert "(2 rows with it, 3 without)" in (await submit(agent_for(tmp_path, db), sql)).content


@pytest.mark.parametrize("sql", [
    "SELECT m.season, SUM(b.runs) FROM balls b JOIN matches m ON m.match_id = b.match_id GROUP BY 1",  # used
    "SELECT season, SUM(runs) FROM balls JOIN matches USING (match_id) GROUP BY 1",  # used, no table name
    "SELECT SUM(b.runs) FROM balls b JOIN matches m ON m.match_id = b.match_id WHERE m.season = 's1'",  # a filter
    "SELECT SUM(b.runs) FROM balls b JOIN matches m ON m.match_id = b.match_id AND m.season = 's1'",
    "SELECT * FROM balls b JOIN matches m ON m.match_id = b.match_id",
    "SELECT SUM(b.runs) FROM balls b LEFT JOIN matches m ON m.match_id = b.match_id",
    "SELECT SUM(b.runs) FROM balls b JOIN overs o ON o.match_id = b.match_id AND o.over_id = b.over_id",  # loses nothing
    "WITH m AS (SELECT match_id FROM matches) SELECT SUM(b.runs) FROM balls b JOIN m ON m.match_id = b.match_id",
])
async def test_other_joins_get_no_note(tmp_path, db, sql):
    assert "**Note:**" not in (await submit(agent_for(tmp_path, db), sql)).content


async def test_a_query_the_parser_cannot_read_passes(db):
    async def query(sql):
        raise AssertionError("nothing to run")
    result = await db.query("SELECT 1")
    assert await join_hints("SELECT ((( FROM JOIN", result, await db.all_columns(), query) == []


async def test_a_failing_join_check_lets_the_answer_through(tmp_path, db, monkeypatch):
    async def broken(*args):
        raise RuntimeError("no")
    monkeypatch.setattr(sql_module, "join_hints", broken)
    agent = agent_for(tmp_path, db)
    assert (await submit(agent, LOSES)).end_turn
    assert agent.state["submission"]["flags"] == ["join check failed (RuntimeError)"]


async def test_a_slow_query_is_not_run_again(tmp_path, db, monkeypatch):
    monkeypatch.setattr(sql_module, "FAST_SECONDS", -1.0)
    assert "**Note:**" not in (await submit(agent_for(tmp_path, db), LOSES)).content


def test_a_lesson_tells_the_viewer_about_the_join():
    agent = SimpleNamespace(lesson={}, notebook_attachment=lambda: None)
    verdict = SimpleNamespace(status="right", how="the answer table")
    assert "Tell the viewer this too: 2 rows with it." in close_lesson(agent, {"notes": ["2 rows with it."]}, verdict).content
    assert "Tell the viewer" not in close_lesson(agent, {"answer": "NL"}, verdict).content


# ---------------------------------------------------------------- spellings counted apart

PATHS = [["/detail", "/detail/"]]


@pytest.mark.parametrize("sql", [
    "SELECT path, COUNT(*) FROM log GROUP BY path",
    "SELECT path AS page, COUNT(*) FROM log GROUP BY 1",
    "SELECT COUNT(DISTINCT path) FROM log",
    "WITH p AS (SELECT session, l.path AS page FROM log l) SELECT page, COUNT(*) FROM p GROUP BY page",
    "SELECT path, COUNT(*) FROM log WHERE COALESCE(path, '') <> '' GROUP BY path",  # changes no spelling
])
def test_spellings_counted_apart_are_noticed(sql):
    assert "the spellings of log.path apart" in spelling_hint(sql, "log.path", PATHS)


@pytest.mark.parametrize("sql", [
    "SELECT RTRIM(path, '/') AS page, COUNT(*) FROM log GROUP BY page",
    "SELECT CASE WHEN path <> '/' THEN RTRIM(path, '/') ELSE path END AS page, COUNT(*) FROM log GROUP BY 1",
    "WITH p AS (SELECT path AS page FROM log) SELECT LOWER(page), COUNT(*) FROM p GROUP BY LOWER(page)",
    "SELECT CASE path WHEN '/detail/' THEN '/detail' ELSE path END AS page, COUNT(*) FROM log GROUP BY 1",
    "SELECT session, COUNT(path) FROM log GROUP BY session",  # not grouped by it
    "SELECT path FROM log",
    "SELECT path, COUNT(*) FROM other GROUP BY path",  # another table's column
    "SELECT ((( FROM log GROUP BY path",
])
def test_other_queries_pass_the_spelling_check(sql):
    assert spelling_hint(sql, "log.path", PATHS) == ""


@pytest.mark.parametrize("through_mcp", [False, True])
async def test_spellings_counted_apart_are_asked_about_once(tmp_path, db, through_mcp):
    source = await McpDatabase(db).connect() if through_mcp else db
    try:
        agent = agent_for(tmp_path, source)
        sql = "SELECT path, COUNT(DISTINCT session) FROM log GROUP BY path"
        assert (await submit(agent, sql)).end_turn  # nothing profiled: nothing to ask
        shown = await sql_module.profile_column.handler(table="log", column="path", ctx=ToolContext(agent, "c"))
        assert spellings_in(shown if isinstance(shown, str) else shown.content) == [["/detail/", "/detail"]]
        with pytest.raises(ToolError, match="the spellings of log.path apart"):
            await submit(agent, sql)
        assert (await submit(agent, sql)).end_turn
        assert agent.state["submission"]["flags"] == ["spellings counted apart"]
    finally:
        if through_mcp:
            await source.close()


# ---------------------------------------------------------------- the other reading

async def test_the_other_reading_is_run_and_shown(tmp_path, db):
    agent = agent_for(tmp_path, db)
    result = await submit(agent, "SELECT COUNT(*) AS n FROM balls", other_reading="Count matches, not balls.",
                          other_sql="SELECT COUNT(DISTINCT match_id) AS n FROM balls")
    text = result.content
    assert "**Another way to read the question:** Count matches, not balls. Its result (1 row):" in text
    assert text.index("4") < text.index("Another way") and "3" in text.split("Another way")[1]
    assert agent.state["submission"]["rows"] == 1 and agent.state["submission"]["other_reading"]["table"]


@pytest.mark.parametrize("other_sql, note", [
    ("SELECT nope FROM balls", "Its query failed"),
    ("SELECT COUNT(match_id) FROM balls", "It gives the same result."),
    ("", "Its result wasn't worked out."),
])
async def test_the_other_reading_never_blocks(tmp_path, db, other_sql, note):
    agent = agent_for(tmp_path, db)
    result = await submit(agent, "SELECT COUNT(*) FROM balls", other_reading="Count matches.", other_sql=other_sql)
    assert result.end_turn and note in result.content
    assert agent.state["submission"]["flags"] == []


async def test_no_other_reading_means_no_extra_text(tmp_path, db):
    result = await submit(agent_for(tmp_path, db), "SELECT COUNT(*) FROM balls")
    assert "Another way" not in result.content
