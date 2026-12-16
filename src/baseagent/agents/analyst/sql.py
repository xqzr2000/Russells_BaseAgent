"""The analyst's SQL tool set: a read-only SQLite database and three tools.

Used with ``tools="sql"`` (``AnalystSettings``), first for Spider 2.0-Lite's SQLite part:

* ``describe_table(table)``: a table's columns (type, description) and a few sample rows,
  from the benchmark's schema files when there are any, else from the database itself.
* ``run_sql(sql)``: one read-only query; the agent sees the first ``VIEW_ROWS`` rows and
  the total count.
* ``submit_sql(sql, summary)``: the final answer *is* the query: we run it, and its output
  is what gets scored. Refusals, as agreed for the Spider baseline (2026-12-15):

  - a query that fails (SQL error, timeout, a write) is refused every time: it can't be right;
  - a query that returns no rows, or more than ``LARGE_ROWS``, is refused once with the
    reason; submitting again is accepted and flagged (DABStep's rule: a wrong check can't
    block a right answer forever).

The connection can only read: the file is opened with ``mode=ro``, ``query_only`` is on, and
an authorizer refuses ATTACH (which could open another database file, such as a held-out
one), writes, and every PRAGMA outside a short list of schema look-ups. A query runs in a
worker thread and is interrupted after ``seconds``; it never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

if TYPE_CHECKING:
    from baseagent.agents.analyst.agent import AnalystAgent

VIEW_ROWS = 200  # rows of a result the agent sees
COUNT_LIMIT = 100_000  # rows counted past the view; more is reported as "more than"
LARGE_ROWS = 1_000  # a submitted result this big is questioned once
QUERY_SECONDS = 30.0
CELL_CHARS = 80  # a long text cell is cut in what the agent sees (never in the answer)
SAMPLE_ROWS = 3
MIN_SUMMARY_CHARS = 20

# PRAGMAs that only read the schema. Anything else (writes, journal or cache settings,
# loading extensions) is refused by the authorizer.
READ_PRAGMAS = {"table_info", "table_xinfo", "index_list", "index_info", "index_xinfo",
                "foreign_key_list", "table_list"}
_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                 sqlite3.SQLITE_RECURSIVE}


def _authorize(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
    """For a PRAGMA, ``arg1`` is its name and ``arg2`` its argument (a table name here)."""
    if action in _READ_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in READ_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect_readonly(path: Path) -> sqlite3.Connection:
    """A connection that can only read ``path``; see the module docstring."""
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True,
                           check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_authorize)
    return conn


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)  # the first VIEW_ROWS rows
    total: int = 0  # rows counted, up to COUNT_LIMIT
    more: bool = False  # True when there are more than ``total`` rows
    error: str | None = None
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None

    def count_text(self) -> str:
        return f"more than {self.total:,}" if self.more else f"{self.total:,}"


def _with_deadline(conn: sqlite3.Connection, seconds: float) -> dict[str, bool]:
    """Interrupt the connection's running statement once ``seconds`` have passed."""
    deadline = time.monotonic() + seconds
    flag = {"hit": False}

    def check() -> int:
        if time.monotonic() > deadline:
            flag["hit"] = True
            return 1
        return 0

    conn.set_progress_handler(check, 10_000)
    return flag


def _error_text(exc: Exception, timed_out: bool, seconds: float) -> str:
    if timed_out:
        return (f"the query was stopped after {seconds:g} s. Make it cheaper: filter early, "
                "check the joins for a missing condition (a join that multiplies rows), "
                "avoid correlated subqueries over large tables")
    text = str(exc)
    if "not authorized" in text:
        return "not allowed: the database is read-only, and only SELECT queries (WITH ... SELECT) run"
    return text


def run_query(path: Path, sql: str, seconds: float = QUERY_SECONDS, view_rows: int = VIEW_ROWS,
              count_limit: int = COUNT_LIMIT) -> QueryResult:
    """Run one read-only statement; keep the first ``view_rows`` rows and count the rest."""
    try:
        conn = connect_readonly(path)
    except (OSError, sqlite3.Error) as exc:
        return QueryResult(error=f"the database could not be opened: {exc}")
    flag = _with_deadline(conn, seconds)
    try:
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        rows: list[tuple] = []
        total, more = 0, False
        while True:
            batch = cursor.fetchmany(1_000)
            if not batch:
                break
            for row in batch:
                if total < view_rows:
                    rows.append(row)
                total += 1
            if total >= count_limit:
                more = cursor.fetchone() is not None
                break
        if cursor.description is None:
            return QueryResult(error="the statement returned no table: submit a SELECT query")
        return QueryResult(columns=columns, rows=rows, total=total, more=more)
    except (sqlite3.Error, ValueError, OverflowError) as exc:  # ValueError: e.g. two statements
        return QueryResult(error=_error_text(exc, flag["hit"], seconds), timed_out=flag["hit"])
    finally:
        conn.close()


def result_frame(path: Path, sql: str, seconds: float = 120.0):
    """The full result of ``sql`` as a pandas DataFrame, the way the official evaluator reads
    a query's output (``pd.read_sql_query``). For writing the scored CSV."""
    import pandas as pd

    conn = connect_readonly(path)
    flag = _with_deadline(conn, seconds)
    try:
        return pd.read_sql_query(sql, conn)
    except Exception as exc:
        raise RuntimeError(_error_text(exc, flag["hit"], seconds)) from exc
    finally:
        conn.close()


def _cell(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    text = str(value).replace("\n", " ").replace("|", "\\|")
    return text if len(text) <= CELL_CHARS else text[:CELL_CHARS - 1] + "…"


def format_table(columns: list[str], rows: list[tuple] | list[list]) -> str:
    """A small pipe table, as the agent sees results and sample rows."""
    if not columns:
        return "(no columns)"
    lines = [" | ".join(columns), " | ".join("---" for _ in columns)]
    lines += [" | ".join(_cell(v) for v in row) for row in rows]
    return "\n".join(lines)


def format_result(result: QueryResult) -> str:
    if not result.ok:
        return f"Error: {result.error}"
    shown = len(result.rows)
    head = f"{result.count_text()} row{'s' if result.total != 1 else ''}"
    if shown < result.total or result.more:
        head += f" (first {shown} shown)"
    if result.total == 0:
        return f"0 rows. Columns: {', '.join(result.columns)}"
    return head + "\n" + format_table(result.columns, result.rows)


# ---------------------------------------------------------------- the database

def table_key(name: str) -> str:
    return name.lower()


@dataclass
class Database:
    """One SQLite database the analyst may query, with its schema files if it has any.

    ``schema_dir`` holds one JSON file per table (``table_name``, ``column_names``,
    ``column_types``, ``description``, ``sample_rows``), as Spider 2.0-Lite ships them.
    """

    name: str
    path: Path
    schema_dir: Path | None = None
    _docs: dict[str, dict] | None = field(default=None, repr=False)

    def tables(self) -> list[str]:
        """The database's own tables, without SQLite's internal ones."""
        conn = connect_readonly(self.path)
        try:
            rows = conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                                "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        finally:
            conn.close()
        return [r[0] for r in rows]

    def docs(self) -> dict[str, dict]:
        if self._docs is None:
            docs: dict[str, dict] = {}
            if self.schema_dir and self.schema_dir.is_dir():
                for file in sorted(self.schema_dir.glob("*.json")):
                    try:
                        doc = json.loads(file.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    name = doc.get("table_name") or file.stem
                    docs[table_key(name)] = doc
            self._docs = docs
        return self._docs

    def resolve(self, table: str) -> str:
        """The table's real name; matching ignores case and surrounding quotes."""
        wanted = table_key(table.strip().strip('"`[]'))
        for name in self.tables():
            if table_key(name) == wanted:
                return name
        raise ToolError(f"No table named {table!r}. Tables: {', '.join(self.tables())}")

    def describe(self, table: str) -> str:
        name = self.resolve(table)
        conn = connect_readonly(self.path)
        try:
            info = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            keys = conn.execute(f'PRAGMA foreign_key_list("{name}")').fetchall()
            doc = self.docs().get(table_key(name))
            sample_columns: list[str] = []
            sample: list[list] = []
            if doc and doc.get("sample_rows"):
                sample_columns = list(doc["sample_rows"][0].keys())
                sample = [[r.get(c) for c in sample_columns] for r in doc["sample_rows"][:SAMPLE_ROWS]]
            if not sample:
                cursor = conn.execute(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}')
                sample_columns = [d[0] for d in cursor.description]
                sample = [list(r) for r in cursor.fetchall()]
        finally:
            conn.close()
        descriptions: dict[str, str] = {}
        if doc:
            for column, text in zip(doc.get("column_names", []), doc.get("description", [])):
                if text and str(text).strip():
                    descriptions[column] = str(text).strip()
        lines = [f"Table {name} ({len(info)} columns)"]
        for _, column, kind, notnull, _, pk in info:
            line = f"- {column} {kind or '(no type)'}"
            if pk:
                line += " PRIMARY KEY"
            if column in descriptions:
                line += f": {descriptions[column]}"
            lines.append(line)
        if keys:
            lines.append("Foreign keys:")
            for key in keys:  # (id, seq, table, from, to, on_update, on_delete, match)
                lines.append(f"- {key[3]} -> {key[2]}.{key[4]}")
        lines.append(f"Sample rows ({len(sample)}):")
        lines.append(format_table(sample_columns, sample))
        return "\n".join(lines)


# ---------------------------------------------------------------- tools

def _database(ctx: ToolContext) -> tuple["AnalystAgent", Database]:
    agent: AnalystAgent = ctx.agent
    if agent.database is None:
        raise ToolError("No database is attached to this chat.")
    return agent, agent.database


@tool(name="describe_table")
async def describe_table(table: str, ctx: ToolContext = None) -> str:
    """Show a table's columns (type and description) and a few sample rows. Call it for each
    table you might use before writing queries on it; several calls can go in one response.

    Args:
        table: The table's name, as listed in the system prompt.
    """
    agent, db = _database(ctx)
    text = await asyncio.to_thread(db.describe, table)
    agent.state.setdefault("described", []).append(db.resolve(table))
    return text


@tool(name="run_sql", timeout=QUERY_SECONDS + 15)  # run_query stops the query itself at QUERY_SECONDS
async def run_sql(sql: str, ctx: ToolContext = None) -> ToolResult:
    """Run one read-only SQLite query (SELECT or WITH ... SELECT) and see its result: the
    first rows and the total row count. Use it to look at values and to check each step.

    Args:
        sql: One SQLite statement.
    """
    agent, db = _database(ctx)
    if not sql.strip():
        raise ToolError("sql is empty.")
    result = await asyncio.to_thread(run_query, db.path, sql)
    agent.state.setdefault("queries", []).append(sql)
    return ToolResult(format_result(result), is_error=not result.ok)


def submission_reply(sql: str, summary: str, result: QueryResult, flags: list[str]) -> str:
    text = f"**Answer:** the result of this query ({result.count_text()} rows)\n\n```sql\n{sql.strip()}\n```"
    if result.rows:
        text += "\n\n" + format_table(result.columns, result.rows[:10])
    text += f"\n\n**How I got it:** {summary.strip()}"
    if flags:
        text += "\n\n_Not verified: " + "; ".join(flags) + "._"
    return text


@tool(name="submit_sql", exclusive=True, timeout=QUERY_SECONDS + 15)
async def submit_sql(sql: str, summary: str, ctx: ToolContext = None) -> ToolResult:
    """Give the final answer and end the question. The answer is the result of your query:
    it is run on the database, and its output table is what counts. Submit the query you
    checked with run_sql.

    Args:
        sql: One SQLite query whose output is the answer: the rows and columns the question
            asks for.
        summary: One to three sentences on how you got it: which tables, joins, filters and
            definitions. Required.
    """
    agent, db = _database(ctx)
    if len(summary.strip()) < MIN_SUMMARY_CHARS:
        raise ToolError("Give a summary of how you got the answer (one to three sentences).")
    if not sql.strip():
        raise ToolError("sql is empty.")
    result = await asyncio.to_thread(run_query, db.path, sql)
    if not result.ok:
        agent.state["sql_errors"] = agent.state.get("sql_errors", 0) + 1
        raise ToolError(f"Answer not accepted: the query failed ({result.error}). A query that "
                        "fails can't be the answer: fix it, check it with run_sql, and call "
                        "submit_sql again.")
    problems = []
    if result.total == 0:
        problems.append("the query returns no rows. Check the filters (the data's real spelling "
                        "and coding of each value) and the joins")
    elif result.total > LARGE_ROWS or result.more:
        problems.append(f"the query returns {result.count_text()} rows. Check whether an "
                        "aggregation, a GROUP BY or a LIMIT the question implies is missing")
    refusals = agent.state.get("refusals", 0)
    if problems and refusals == 0:
        agent.state["refusals"] = 1
        raise ToolError("Answer not accepted yet: " + "; ".join(problems) + ". If the result is "
                        "right as it is, submit the same query again and say why in the summary.")
    flags = []
    if result.total == 0:
        flags.append("empty result")
    elif result.total > LARGE_ROWS or result.more:
        flags.append(f"large result ({result.count_text()} rows)")
    agent.state["submission"] = {
        "sql": sql.strip(), "summary": summary.strip(), "flags": flags, "refusals": refusals,
        "rows": result.total, "more_rows": result.more, "columns": result.columns,
        "sql_errors": agent.state.get("sql_errors", 0),
    }
    return ToolResult(submission_reply(sql, summary, result, flags), end_turn=True)


SQL_TOOLS = [describe_table, run_sql, submit_sql]
