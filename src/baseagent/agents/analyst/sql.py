"""The analyst's SQL tool set: a read-only SQLite database and three tools.

Used with ``tools="sql"`` (``AnalystSettings``), first for Spider 2.0-Lite's SQLite part:

* ``describe_table(table)``: a table's columns (type, description) and a few sample rows,
  from the benchmark's schema files when there are any, else from the database itself.
* ``run_sql(sql)``: one read-only query; the agent sees the first ``VIEW_ROWS`` rows and
  the total count.
* ``profile_column(table, column)``: counts, top values, types, value formats and the
  near-duplicate spellings of one column (``/detail`` and ``/detail/``; Spider v2).
* ``submit_sql(sql, summary)``: the final answer *is* the query: we run it, and its output
  is what gets scored. Refusals, as agreed for the Spider baseline (2026-12-15):

  - a query that fails (SQL error, timeout, a write) is refused every time: it can't be right;
  - a query that returns no rows, or more than ``LARGE_ROWS``, or that uses the real current
    date (``'now'``, ``CURRENT_DATE``: the database is a snapshot; Spider v2), is refused once
    with the reason; submitting again is accepted and flagged (DABStep's rule: a wrong check
    can't block a right answer forever). One refusal per question in all.
  - the column check (Spider v4): a column the question names word for word that the query
    doesn't use, or records dated by one event while the question names another that a date
    column records, is asked about once in the same way (``column_hints``). If the check itself
    fails, the submission goes through and is flagged: a broken check says nothing about the
    answer (Spider's final held-out run, where it blocked every answer on one database).
  - the units check and the spelling check (2026-12-26, ``sql_checks.py``) ask in the same way.
    The join check there only adds a note under the answer.

  A second way to read the question can come with the answer (``other_reading``, ``other_sql``):
  its query is run too, and the reply shows both results. It never changes the answer.

The connection can only read: the file is opened with ``mode=ro``, ``query_only`` is on, and
an authorizer refuses ATTACH (which could open another database file, such as a held-out
one), writes, and every PRAGMA outside a short list of schema look-ups. A query runs in a
worker thread and is interrupted after ``seconds``; it never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from baseagent.agents.analyst.sql_checks import (SPELLINGS_LINE, join_hints, mixed_units, spelling_hint,
                                                 spellings_in, units_hint, units_in, units_line)
from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

if TYPE_CHECKING:
    from baseagent.agents.analyst.agent import AnalystAgent
    from baseagent.agents.analyst.sql_mcp import McpDatabase

VIEW_ROWS = 200  # rows of a result the agent sees
COUNT_LIMIT = 100_000  # rows counted past the view; more is reported as "more than"
LARGE_ROWS = 1_000  # a submitted result this big is questioned once
QUERY_SECONDS = 30.0
FAST_SECONDS = 10.0  # submit_sql runs more queries (the join check) only after a query this fast
SUBMIT_SECONDS = 5 * QUERY_SECONDS + 15  # the answer, the join check's three queries and the other reading
CELL_CHARS = 80  # a long text cell is cut in what the agent sees (never in the answer)
SAMPLE_ROWS = 3
MIN_SUMMARY_CHARS = 20
OTHER_ROWS = 5  # rows shown of the other reading's result
PROFILE_TOP = 15  # most frequent values shown by profile_column
PROFILE_PATTERNS = 8
PROFILE_GROUPS = 10  # near-duplicate groups shown
PROFILE_DISTINCT = 50_000  # distinct values read for patterns and near-duplicates

# The real current date in SQLite: 'now', CURRENT_DATE / TIME / TIMESTAMP, and the date
# functions called with no time value (date(), strftime('%Y')).
NOW = re.compile(
    r"""['"]now['"]"""
    r"|\bcurrent_(?:date|time|timestamp)\b"
    r"|\b(?:date|datetime|julianday|time|unixepoch)\s*\(\s*\)"
    r"|\bstrftime\s*\(\s*'[^']*'\s*\)",
    re.IGNORECASE)


def uses_current_date(sql: str) -> bool:
    """Whether ``sql`` reads the real current date (outside comments)."""
    return bool(NOW.search(sql_code(sql)))


def sql_code(sql: str) -> str:
    """``sql`` without its comments."""
    return re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.DOTALL)


# ---------------------------------------------------------------- the column check (Spider v4)
#
# Two slips the skill text alone didn't stop (v3 logs): a column the question names almost word
# for word left unused ("distinct customer unique IDs" counted on customer_id), and records dated
# by one event while the question names another ("delivered orders" by purchase date). Both are
# questioned once, through the same one-refusal slot as the other checks.

KNOWLEDGE_MARK = "\n\nExternal knowledge ("  # where a Spider message's external knowledge starts
DATE_WORDS = {"date", "time", "timestamp", "datetime", "dt", "at", "day", "week", "month", "quarter",
              "year", "hour", "minute"}
MIN_EVENT_CHARS = 4  # an event word ("delivered") is longer than "of", "in" or "by"
# Words that say nothing about which column is meant on their own.
GENERIC_WORDS = {"id", "key", "code", "name", "value", "number", "num", "no", "type"}
PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # a column name SQL can use without quotes


def stem(word: str) -> str:
    """A crude stem, the same on both sides: delivered / delivery -> deliver, IDs -> id."""
    word = word.lower()
    for suffix in ("ing", "ies", "ed", "es", "y"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    else:
        if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
            word = word[:-1]
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def name_words(name: str) -> list[str]:
    """A column or table name's words, stemmed: order_delivered_customer_date, CustomerId."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [stem(w) for w in re.split(r"[^A-Za-z0-9]+", spaced) if w]


def text_words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[A-Za-z0-9]+", text)]


_DATE_STEMS = {stem(w) for w in DATE_WORDS}
_GENERIC_STEMS = {stem(w) for w in GENERIC_WORDS}


def _is_date(column: str) -> bool:
    return bool(set(name_words(column)) & _DATE_STEMS)


def phrase_in(question: str, words: list[str]) -> str:
    """The question's own words for a run of stemmed ``words`` ("customer unique IDs")."""
    raw = re.findall(r"[A-Za-z0-9]+", question)
    stems = [stem(w) for w in raw]
    for i in range(len(stems) - len(words) + 1):
        if stems[i:i + len(words)] == words:
            return " ".join(raw[i:i + len(words)])
    return " ".join(words)


def column_hints(question: str, sql: str, columns: dict[str, list[str]]) -> list[str]:
    """What the query may have missed about the columns the question names, as reasons to ask
    once. ``columns``: each table's column names (every table of the database, so a column in
    a table the agent never opened still counts)."""
    if not question.strip():
        return []
    q_words = text_words(question)
    q_text, q_set = f" {' '.join(q_words)} ", set(q_words)
    code = sql_code(sql).lower()
    used = set(re.findall(r"[a-z_][a-z0-9_]*", code))
    # A name with other characters ("loss_rate_%", "Order Date") is one quoted name in the query,
    # not one word. Looked up as text: at worst it is found by accident, and nothing is asked.
    used |= {c.lower() for cols in columns.values() for c in cols
             if not PLAIN_NAME.fullmatch(c) and c.lower() in code}
    entity = {w for table in columns for w in name_words(table)}  # customer, order, seller ...
    hints: list[str] = []

    # 1. A column the question names word for word (two words or more), not used.
    named: dict[str, list[str]] = {}
    for table, cols in columns.items():
        for col in cols:
            words = name_words(col)
            if len(words) < 2 or not set(words) - _GENERIC_STEMS - _DATE_STEMS:
                continue
            if f" {' '.join(words)} " in q_text and col.lower() not in used:
                named.setdefault(col, []).append(table)
    for col, tables in named.items():
        used_alike = [c for t in tables for c in columns[t]
                      if c.lower() in used and c != col and set(name_words(c)) & set(name_words(col))
                      - _GENERIC_STEMS]
        hint = (f"the question names {phrase_in(question, name_words(col))!r}, and {tables[0]}.{col} "
                f"matches it, but the query doesn't use {col}")
        if used_alike:
            hint += f" (it uses {', '.join(sorted(set(used_alike)))})"
        hints.append(hint)

    # 2. Records dated by one event while the question names another a date column records.
    for table, cols in columns.items():
        dates = [c for c in cols if _is_date(c)]
        for x in (c for c in dates if c.lower() in used):
            x_events = set(name_words(x)) - _DATE_STEMS - _GENERIC_STEMS - entity
            if x_events & q_set:
                continue  # the date in use already names an event of the question
            events: dict[str, list[str]] = {}
            for y in dates:
                if y.lower() in used:
                    continue
                for e in (set(name_words(y)) - set(name_words(x)) - _DATE_STEMS - _GENERIC_STEMS - entity) & q_set:
                    if len(e) >= MIN_EVENT_CHARS:
                        events.setdefault(e, []).append(y)
            for e, others in sorted(events.items()):
                word = next((w for w in re.findall(r"[A-Za-z0-9]+", question) if stem(w) == e), e)
                hints.append(f"the question says '{word}', and {table} has {', '.join(others)} for "
                             f"that, but the query dates the records by {x}")
    return hints

# PRAGMAs that only read the schema. Anything else (writes, journal or cache settings,
# loading extensions) is refused by the authorizer.
READ_PRAGMAS = {"table_info", "table_xinfo", "index_list", "index_info", "index_xinfo",
                "foreign_key_list", "table_list"}
_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                 sqlite3.SQLITE_RECURSIVE}
# SQLite's built-in table functions that only read: pragma_table_info('t'), json_each(...).
_TABLE_FUNCTIONS = [*(f"pragma_{name}" for name in sorted(READ_PRAGMAS)), "json_each", "json_tree"]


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
    _load_table_functions(conn)
    conn.set_authorizer(_authorize)
    return conn


def _load_table_functions(conn: sqlite3.Connection) -> None:
    """Use each built-in table function once, before the authorizer is set. On first use, some
    SQLite versions (3.40, in the Codespace) ask the authorizer for an update of
    ``sqlite_master`` while they set the function up, though nothing is written. The authorizer
    refuses that, so the query failed. Once set up they only read, and the authorizer stays as
    strict as it was."""
    for name in _TABLE_FUNCTIONS:
        try:
            conn.execute(f"SELECT 1 FROM {name} LIMIT 0").fetchall()
        except sqlite3.Error:
            continue  # not in this SQLite: a query that uses it gets SQLite's own message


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

    def columns(self) -> dict[str, list[str]]:
        """Every table's column names (for the column check). A view that no longer runs (its
        query names a column that doesn't exist) is left out: SQLite can't read its columns."""
        conn = connect_readonly(self.path)
        found: dict[str, list[str]] = {}
        try:
            for name in self.tables():
                try:
                    rows = conn.execute(f"PRAGMA table_info({_quote(name)})").fetchall()
                except sqlite3.Error:
                    continue
                found[name] = [r[1] for r in rows]
        finally:
            conn.close()
        return found

    def resolve_column(self, table: str, column: str) -> tuple[str, str]:
        """(table, column) by their real names; matching ignores case and quotes."""
        name = self.resolve(table)
        conn = connect_readonly(self.path)
        try:
            columns = [r[1] for r in conn.execute(f"PRAGMA table_info({_quote(name)})").fetchall()]
        finally:
            conn.close()
        wanted = column.strip().strip('"`[]').lower()
        for real in columns:
            if real.lower() == wanted:
                return name, real
        raise ToolError(f"No column {column!r} in {name}. Columns: {', '.join(columns)}")

    # The async methods the tools call. An ``McpDatabase`` (sql_mcp.py) has the same ones and
    # gets the same answers from the SQLite MCP server; the tools can't tell them apart.

    async def describe_table(self, table: str) -> tuple[str, str]:
        """(the table's real name, its description)."""
        text = await asyncio.to_thread(self.describe, table)
        return self.resolve(table), text

    async def query(self, sql: str) -> QueryResult:
        return await asyncio.to_thread(run_query, self.path, sql)

    async def profile_column(self, table: str, column: str) -> tuple[str, str]:
        """("table.column" by their real names, the profile)."""
        name, real = self.resolve_column(table, column)
        text = await asyncio.to_thread(profile, self.path, name, real)
        return f"{name}.{real}", text

    async def all_columns(self) -> dict[str, list[str]]:
        return await asyncio.to_thread(self.columns)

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


# ---------------------------------------------------------------- profiling a column

def value_shape(value: str) -> str:
    """A value's format: digits become 9, letters a, other characters stay (``I 2009`` ->
    ``a 9999``); long shapes are cut."""
    shape = re.sub(r"[0-9]", "9", value)
    shape = re.sub(r"[^\W\d_]", "a", shape)
    return shape if len(shape) <= 30 else shape[:29] + "…"


def spelling_key(value: str) -> str:
    """What two spellings of one value share: case, surrounding and repeated spaces, and
    trailing slashes ignored (``/Detail/`` and ``/detail`` -> ``/detail``)."""
    key = " ".join(value.split()).lower()
    stripped = key.rstrip("/")
    return stripped if stripped else key


def near_duplicates(counts: dict[str, int]) -> list[list[tuple[str, int]]]:
    """Groups of two or more distinct text values with the same ``spelling_key``, biggest
    first; each group's spellings by count."""
    groups: dict[str, list[tuple[str, int]]] = {}
    for value, n in counts.items():
        groups.setdefault(spelling_key(value), []).append((value, n))
    found = [sorted(g, key=lambda vn: (-vn[1], vn[0])) for g in groups.values() if len(g) > 1]
    return sorted(found, key=lambda g: (-sum(n for _, n in g), g[0][0]))


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def profile(path: Path, table: str, column: str, seconds: float = QUERY_SECONDS) -> str:
    """The text ``profile_column`` shows for ``table.column`` (both real names)."""
    conn = connect_readonly(path)
    flag = _with_deadline(conn, seconds)
    t, c = _quote(table), _quote(column)
    try:
        total, nulls, empty, distinct = conn.execute(
            f"SELECT COUNT(*), SUM({c} IS NULL), SUM({c} = ''), COUNT(DISTINCT {c}) FROM {t}").fetchone()
        types = conn.execute(f"SELECT typeof({c}), COUNT(*) FROM {t} GROUP BY 1 ORDER BY 2 DESC").fetchall()
        top = conn.execute(f"SELECT {c}, COUNT(*) FROM {t} GROUP BY {c} ORDER BY 2 DESC, 1 LIMIT {PROFILE_TOP}").fetchall()
        texts = conn.execute(f"SELECT {c}, COUNT(*) FROM {t} WHERE typeof({c}) = 'text' "
                             f"GROUP BY {c} LIMIT {PROFILE_DISTINCT + 1}").fetchall()
        lengths = conn.execute(f"SELECT MIN(LENGTH({c})), MAX(LENGTH({c})) FROM {t} "
                               f"WHERE typeof({c}) = 'text'").fetchone()
        numbers = conn.execute(f"SELECT MIN({c}), MAX({c}) FROM {t} "
                               f"WHERE typeof({c}) IN ('integer', 'real')").fetchone()
    except sqlite3.Error as exc:
        raise ToolError(_error_text(exc, flag["hit"], seconds)) from exc
    finally:
        conn.close()
    total, nulls, empty = total or 0, nulls or 0, empty or 0
    lines = [f"{table}.{column}: {total:,} rows, {distinct:,} distinct values, {nulls:,} NULL, "
             f"{empty:,} empty strings",
             "Types: " + ", ".join(f"{kind} {n:,}" for kind, n in types)]
    if numbers and numbers[0] is not None:
        lines.append(f"Numbers range from {numbers[0]} to {numbers[1]}")
    if lengths and lengths[0] is not None:
        lines.append(f"Text length {lengths[0]} to {lengths[1]} characters")
    share = f" (top {len(top)} of {distinct:,})" if distinct > len(top) else ""
    lines.append(f"Most frequent values{share}:")
    lines.append(format_table(["value", "rows"], [list(r) for r in top]))
    counts = {str(v): n for v, n in texts[:PROFILE_DISTINCT]}
    partial = " (from the first {:,} distinct text values)".format(PROFILE_DISTINCT) if len(texts) > PROFILE_DISTINCT else ""
    if counts:
        shapes: dict[str, list] = {}
        for value, n in counts.items():
            entry = shapes.setdefault(value_shape(value), [0, 0, value])
            entry[0] += n
            entry[1] += 1
        ordered = sorted(shapes.items(), key=lambda kv: -kv[1][0])
        lines.append(f"Text formats{partial} (9 = digit, a = letter): {len(shapes)}")
        lines.append(format_table(["format", "rows", "distinct", "example"],
                                  [[k, v[0], v[1], v[2]] for k, v in ordered[:PROFILE_PATTERNS]]))
        if units := mixed_units(counts):
            lines.append(units_line(units))
        groups = near_duplicates(counts)
        if groups:
            lines.append(f"{SPELLINGS_LINE}{partial} (equal ignoring case, spaces and a "
                         f"trailing slash): {len(groups)} group{'s' if len(groups) != 1 else ''}. "
                         "Decide whether each group is one thing before grouping or filtering on it.")
            for g in groups[:PROFILE_GROUPS]:
                lines.append("- " + ", ".join(f"{json.dumps(v, ensure_ascii=False)} ({n:,})" for v, n in g))
            if len(groups) > PROFILE_GROUPS:
                lines.append(f"- ... {len(groups) - PROFILE_GROUPS} more groups")
        else:
            lines.append("No two text values differ only by case, spaces or a trailing slash.")
    return "\n".join(lines)


# ---------------------------------------------------------------- tools

def _database(ctx: ToolContext) -> tuple[AnalystAgent, Database | McpDatabase]:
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
    name, text = await db.describe_table(table)
    agent.state.setdefault("described", []).append(name)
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
    result = await db.query(sql)
    agent.state.setdefault("queries", []).append(sql)
    return ToolResult(format_result(result), is_error=not result.ok)


@tool(name="profile_column", timeout=QUERY_SECONDS + 15)
async def profile_column(table: str, column: str, ctx: ToolContext = None) -> str:
    """Profile one column before you filter, group or cast on it: row, NULL and distinct
    counts, its types, the most frequent values, its text formats (to spot prefixes or mixed
    date formats), amounts in different units, and values that are spellings of the same thing
    (case, spaces, a trailing slash). Several calls can go in one response.

    Args:
        table: The table's name.
        column: The column's name.
    """
    agent, db = _database(ctx)
    key, text = await db.profile_column(table, column)
    agent.state.setdefault("profiled", []).append(key)
    if units := units_in(text):
        agent.state.setdefault("units", {})[key] = units
    if groups := spellings_in(text):
        agent.state.setdefault("spellings", {})[key] = groups
    return text


async def run_other_reading(reading: str, sql: str, answer: QueryResult, db: Database | McpDatabase) -> dict[str, Any]:
    """The other way to read the question, with what its own query really returns."""
    other: dict[str, Any] = {"reading": reading.strip(), "sql": sql.strip(), "table": "", "note": ""}
    if not sql.strip():
        other["note"] = "Its result wasn't worked out."
        return other
    result = await db.query(sql)
    if not result.ok:
        other["note"] = "Its query failed, so there is no result to compare."
    elif result.columns and (result.total, result.rows) == (answer.total, answer.rows):
        other["note"] = "It gives the same result."
    else:
        other["note"] = f"Its result ({result.count_text()} row{'s' if result.total != 1 else ''}):"
        other["table"] = format_table(result.columns, result.rows[:OTHER_ROWS])
    return other


def submission_reply(sql: str, summary: str, result: QueryResult, flags: list[str],
                     other: dict[str, Any] | None = None, notes: Sequence[str] = ()) -> str:
    text = f"**Answer:** the result of this query ({result.count_text()} rows)\n\n```sql\n{sql.strip()}\n```"
    if result.rows:
        text += "\n\n" + format_table(result.columns, result.rows[:10])
    text += f"\n\n**How I got it:** {summary.strip()}"
    if other:
        text += f"\n\n**Another way to read the question:** {other['reading']} {other['note']}"
        if other["table"]:
            text += "\n\n" + other["table"]
    for note in notes:
        text += f"\n\n**Note:** {note}"
    if flags:
        text += "\n\n_Not verified: " + "; ".join(flags) + "._"
    return text


@tool(name="submit_sql", exclusive=True, timeout=SUBMIT_SECONDS)
async def submit_sql(sql: str, summary: str, other_reading: str = "", other_sql: str = "",
                     ctx: ToolContext = None) -> ToolResult:
    """Give the final answer and end the question. The answer is the result of your query:
    it is run on the database, and its output table is what counts. Submit the query you
    checked with run_sql.

    Args:
        sql: One SQLite query whose output is the answer: the rows and columns the question
            asks for.
        summary: One to three sentences on how you got it: which tables, joins, filters and
            definitions. Required.
        other_reading: Only when the question's wording really allows a second reading that would
            change the answer: that reading, in one plain sentence. Otherwise leave it empty.
        other_sql: The query for that second reading. It is run too, and its result is shown next to
            the answer. It doesn't change the answer.
    """
    agent, db = _database(ctx)
    if len(summary.strip()) < MIN_SUMMARY_CHARS:
        raise ToolError("Give a summary of how you got the answer (one to three sentences).")
    if not sql.strip():
        raise ToolError("sql is empty.")
    started = time.monotonic()
    result = await db.query(sql)
    fast = time.monotonic() - started <= FAST_SECONDS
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
    if uses_current_date(sql):
        problems.append("the query uses the real current date ('now', CURRENT_DATE or a date "
                        "function without a date). The database is a snapshot: measure ages, "
                        "durations and 'recent' from its own dates (e.g. its latest date) or a "
                        "date the question gives")
    question = agent.state.get("question", "")
    flags: list[str] = []
    asked: list[str] = []  # the checks that asked something: flagged when the answer is accepted
    broken: list[str] = []
    # The query ran, so a broken check must not block the answer: it is flagged instead.
    try:
        hints = column_hints(question, sql, await db.all_columns()) if question else []
        problems += [hint + ". Check which column the question means" for hint in hints]
        asked += ["column check"] if hints else []
    except Exception as error:
        broken.append(f"column check failed ({type(error).__name__})")
    try:
        code = sql_code(sql)
        mixed = [h for c, units in agent.state.get("units", {}).items() if (h := units_hint(sql, code, c, units))]
        problems += mixed
        asked += ["mixed units"] if mixed else []
    except Exception as error:
        broken.append(f"units check failed ({type(error).__name__})")
    try:
        apart = [h for c, groups in agent.state.get("spellings", {}).items() if (h := spelling_hint(sql, c, groups))]
        problems += apart
        asked += ["spellings counted apart"] if apart else []
    except Exception as error:
        broken.append(f"spelling check failed ({type(error).__name__})")
    refusals = agent.state.get("refusals", 0)
    if problems and refusals == 0:
        agent.state["refusals"] = 1
        raise ToolError("Answer not accepted yet: " + "; ".join(problems) + ". If the result is "
                        "right as it is, submit the same query again and say why in the summary.")
    if result.total == 0:
        flags.append("empty result")
    elif result.total > LARGE_ROWS or result.more:
        flags.append(f"large result ({result.count_text()} rows)")
    if uses_current_date(sql):
        flags.append("uses the current date")
    notes: list[str] = []  # for the reader; they never send the query back
    if fast and "join" in sql.lower():
        try:
            notes = await join_hints(sql, result, await db.all_columns(), db.query)
        except Exception as error:
            broken.append(f"join check failed ({type(error).__name__})")
    flags += asked + broken
    other = await run_other_reading(other_reading, other_sql, result, db) if other_reading.strip() else None
    agent.state["submission"] = {
        "sql": sql.strip(), "summary": summary.strip(), "flags": flags, "refusals": refusals,
        "rows": result.total, "more_rows": result.more, "columns": result.columns,
        "sql_errors": agent.state.get("sql_errors", 0), "other_reading": other,
        "notes": notes,
    }
    return ToolResult(submission_reply(sql, summary, result, flags, other, notes), end_turn=True)


SQL_TOOLS = [describe_table, profile_column, run_sql, submit_sql]
