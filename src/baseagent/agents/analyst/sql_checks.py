"""Two ``submit_sql`` checks for mistakes that look like a normal result.

Both come from Spider's held-out questions that were never right in any run (2026-12-26):

* **Mixed units** (local253): salaries stored as ``₹4,65,001/yr`` and ``₹30,147/mo`` were
  stripped to digits and averaged together. ``mixed_units`` finds number-like text with
  different units; ``profile_column`` shows it, and ``units_hint`` asks when the submitted query
  calculates with the column and does nothing about the units.
* **A join that only loses rows** (local025): a table was joined, none of its columns was used,
  and one match that isn't in it dropped out. ``join_hints`` runs the query again with that
  join as a LEFT JOIN and asks when the result changes. Of 1,350 saved queries 28 have such a
  join, so it rarely runs.

They only ask, through ``submit_sql``'s single refusal, and a check that can't judge says nothing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from baseagent.agents.analyst.sql import QueryResult

# ---------------------------------------------------------------- mixed units

# "₹4,65,001/yr", "30 kg", "12.5%", "$40": a number with at most a symbol before it and one word after.
AMOUNT = re.compile(r"^\s*(?P<before>[^\w\s.,+\-/#]{0,2})\s*[-+]?\d[\d.,]*\s*(?P<after>/?\s?[^\W\d_]{1,10}|[%°‰][A-Za-z]?)?\.?\s*$")
NOT_UNITS = {"st", "nd", "rd", "th", "am", "pm"}  # 1st, 10am
ONE_LETTER_UNITS = set("kmbgltshdwyc")  # 5k, 3m, 2h; any other single letter is part of a code (12A)
MIN_SHARE = 0.8  # of the text rows must read as amounts, or it isn't a column of amounts
MAX_KINDS = 8  # more kinds than this are codes, not units
NO_UNIT = "no unit"
UNITS_LINE = "Different units in this column: "
STRING = re.compile(r"'(?:[^']|'')*'")
STRIPPED = re.compile(r",\s*'(?:[^']|'')*'\s*,\s*''(?!')")  # the end of REPLACE(x, '...', '')
CALCULATES = re.compile(r"\b(avg|sum|total|min|max|cast)\s*\(", re.IGNORECASE)


def _merge_spellings(kinds: dict[str, int]) -> dict[str, int]:
    """"min", "mins" and "minutes" are one unit."""
    merged: dict[str, int] = {}
    for unit, n in sorted(kinds.items(), key=lambda kv: (len(kv[0]), kv[0])):
        unit = unit[:-1] if unit.endswith("s") and len(unit) > 2 else unit
        same = next((u for u in merged if len(u) >= 3 and unit.startswith(u)), unit)
        merged[same] = merged.get(same, 0) + n
    return merged


def mixed_units(counts: dict[str, int]) -> dict[str, int]:
    """Unit -> rows for a text column whose amounts carry two or more units, else ``{}``. Amounts
    without a unit are counted too, but "20" next to "20km" alone isn't a second unit."""
    rows = amounts = 0
    kinds: dict[str, int] = {}
    for value, n in counts.items():
        if not value.strip():
            continue
        rows += n
        match = AMOUNT.match(value)
        if not match:
            continue
        after = "".join((match["after"] or "").split()).lower()
        word = after.lstrip("/")
        if word in NOT_UNITS or (len(word) == 1 and word.isalpha() and word not in ONE_LETTER_UNITS):
            continue
        amounts += n
        unit = match["before"] + after
        kinds[unit] = kinds.get(unit, 0) + n
    bare = kinds.pop("", 0)
    kinds = {unit: n for unit, n in _merge_spellings(kinds).items() if n > 1}  # one odd value is dirt, not a unit
    if not rows or amounts < MIN_SHARE * rows or not 2 <= len(kinds) <= MAX_KINDS:
        return {}
    if bare:
        kinds[NO_UNIT] = bare
    return dict(sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0])))


def units_line(units: dict[str, int]) -> str:
    """The line ``profile_column`` adds. The units are JSON, so ``units_in`` can read them back from
    the text, which is all the MCP client gets."""
    return (UNITS_LINE + json.dumps(units, ensure_ascii=False) + " (unit: rows). Convert to one unit before you "
            "add, average or compare these values, and say in the summary how you did.")


def units_in(text: str) -> dict[str, int]:
    """The units in a ``profile_column`` text (``units_line``), or ``{}``."""
    for line in text.splitlines():
        if line.startswith(UNITS_LINE):
            return json.JSONDecoder().raw_decode(line[len(UNITS_LINE):])[0]
    return {}


def units_hint(sql: str, code: str, column: str, units: dict[str, int]) -> str:
    """Why ``sql`` may mix the units of ``column`` ("Table.column"), or "". ``code`` is the query
    without its strings and comments."""
    name = column.split(".", 1)[-1].lower()
    if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", code.lower()) or not CALCULATES.search(code):
        return ""
    # A unit in a string of the query (LIKE '%/mo') means it was dealt with; REPLACE(x, '/mo', '')
    # only strips it (both v1 answers to local253). "%" alone is LIKE's wildcard.
    strings = " ".join(STRING.findall(STRIPPED.sub("", sql))).lower()
    names = {re.sub(r"^[^\w/%°‰]+(?=[\w/%°‰])", "", unit).lstrip("/") for unit in units if unit != NO_UNIT}
    if any(name != "%" and name in strings for name in names):
        return ""
    return (f"{column} mixes units ({', '.join(units)}) and the query doesn't convert them, so amounts in "
            "different units are calculated with as if they were the same. Convert them to one unit first, or say "
            "in the summary why that isn't needed")


# ---------------------------------------------------------------- joins that only lose rows

def unused_joins(tree: Any, columns: dict[str, list[str]]) -> dict[str, list[Any]]:
    """Table name -> its inner joins that give the query no column: nothing of the table is used
    outside the join's own condition, and the condition doesn't filter on a fixed value."""
    from sqlglot import exp

    named = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    known = {table.lower(): {c.lower() for c in cols} for table, cols in columns.items()}
    found: dict[str, list[Any]] = {}
    for select in tree.find_all(exp.Select):
        if any(isinstance(e, exp.Star) or isinstance(e, exp.Column) and isinstance(e.this, exp.Star)
               for e in select.expressions):
            continue  # SELECT * uses every table
        for join in select.args.get("joins") or []:
            table = join.this
            condition, using = join.args.get("on"), join.args.get("using") or []
            if (not isinstance(table, exp.Table) or table.name.lower() in named or table.name.lower() not in known
                    or join.side or (join.kind or "INNER").upper() != "INNER" or not (condition or using)
                    or condition is not None and condition.find(exp.Literal)):
                continue
            alias, shared = table.alias_or_name.lower(), {u.name.lower() for u in using}
            own = {id(node) for node in join.walk()}
            used = any(c.table.lower() == alias if c.table
                       else c.name.lower() in known[table.name.lower()] and c.name.lower() not in shared
                       for c in select.find_all(exp.Column) if id(c) not in own)
            if not used:
                found.setdefault(table.name, []).append(join)
    return found


def _comparable(result: QueryResult) -> list[str]:
    """The rows in an order-free form; sums added up in another order still match."""
    return sorted(repr([float(f"{v:.9g}") if isinstance(v, float) else v for v in row]) for row in result.rows)


def _differs(a: QueryResult, b: QueryResult) -> bool:
    if a.total != b.total or a.more != b.more:
        return True
    return len(a.rows) == a.total and _comparable(a) != _comparable(b)  # a cut-off view can't be compared


async def join_hints(sql: str, result: QueryResult, columns: dict[str, list[str]],
                     query: Callable[[str], Awaitable[QueryResult]]) -> list[str]:
    """What an unused join does to the result, as reasons to ask once. At most three more queries,
    and none for a query without such a join."""
    import sqlglot
    from sqlglot.errors import SqlglotError

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        unused = unused_joins(tree, columns)
    except (SqlglotError, RecursionError):
        return []  # SQLite ran it; a parser that can't read it can't judge it
    hints: list[str] = []
    for table, joins in list(unused.items())[:2]:
        for join in joins:  # every join to it at once: another one would still drop the rows
            join.set("side", "LEFT")
            join.set("kind", None)
        without = await query(tree.sql(dialect="sqlite"))
        for join in joins:
            join.set("side", None)
        if not without.ok or not _differs(result, without):
            continue
        same = await query(tree.sql(dialect="sqlite"))  # the parser's own version of the query, unchanged
        if not same.ok or _differs(result, same):
            return hints
        change = (f"{result.count_text()} rows with it, {without.count_text()} without"
                  if result.total != without.total else "the same number of rows, but other values")
        hints.append(f"the join to {table} gives no column the query uses, but it changes the result ({change}). "
                     f"If {table} isn't meant as a filter, leave it out; if it is, say so in the summary")
        break
    return hints
