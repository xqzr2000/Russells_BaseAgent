"""What a lesson shows on screen: the question, a step and the verdict, as data for the chat room.

A card is an attachment of kind "card" whose ``data`` is JSON; ``web/src/components/LessonCards.tsx``
draws it. A step's result is a list of blocks, taken from the kernel's outputs in order:

* ``{"type": "text", "text": ..., "more": n}``: printed output (n further lines were left out)
* ``{"type": "table", "columns": [...], "rows": [[...]], "more": n}``: a table shown with ``display(df)``
* ``{"type": "image", "data": base64}``: a chart

Tables are sent as plain cells, never as HTML, so nothing in the data can run in the browser.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Any

from baseagent.agents.analyst.sql import QueryResult
from baseagent.agents.data_science.kernel import CellResult
from baseagent.core.events import Attachment

MAX_ROWS = 12
MAX_LINES = 25
MAX_TEXT = 3_000
MAX_COLUMNS = 8  # more than this doesn't fit the card
WIDE_LINE = 110  # characters that fit on one line of the card
CODE_LINES = 15  # a step's code: this many lines (blank ones not counted) of this many characters
CODE_WIDTH = 90
SQL_LINES = 30  # a query can't be split into parts that run on their own, so it gets more lines
CELL_CHARS = 80
WIDE_LINES = 3  # this many wide lines is a wide table or a dump; one or two is just a long list


def card(kind: str, **data: Any) -> Attachment:
    return Attachment(kind="card", mime="application/json", title=kind,
                      data=json.dumps({"type": kind, **data}, ensure_ascii=False, default=str))


class _Table(HTMLParser):
    """The cells of the first table in pandas' HTML. ``simple`` is False for merged cells."""

    def __init__(self) -> None:
        super().__init__()
        self.head: list[list[str]] = []
        self.body: list[list[str]] = []
        self.index_cells = 0  # leading <th> cells of a body row
        self.simple = True
        self._rows = self.body
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "thead":
            self._rows = self.head
        elif tag == "tbody":
            self._rows = self.body
        elif tag == "tr":
            self._rows.append([])
        elif tag in ("th", "td"):
            self._cell = []
            if any(name in ("colspan", "rowspan") for name, _ in attrs):
                self.simple = False
            if tag == "th" and self._rows is self.body and len(self.body) == 1:
                self.index_cells += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("th", "td") and self._cell is not None and self._rows:
            self._rows[-1].append("".join(self._cell).strip())
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def table_block(html: str) -> dict[str, Any] | None:
    """A table block from a DataFrame's HTML, or None when it can't be shown as plain rows."""
    parser = _Table()
    parser.feed(html)
    head, rows = parser.head, parser.body
    if not parser.simple or not head or not rows or len({len(r) for r in [*head, *rows]}) != 1:
        return None
    # pandas puts the index's name in a second header row.
    columns = [" ".join(dict.fromkeys(filter(None, cells))) for cells in zip(*head)]
    # A nameless whole-number index is only the row's position: leave it out.
    if (parser.index_cells == 1 and len(columns) > 1 and not columns[0]
            and all(re.fullmatch(r"\d+|\.\.\.", row[0]) for row in rows)):
        columns, rows = columns[1:], [row[1:] for row in rows]
    return {"type": "table", "columns": columns, "rows": rows[:MAX_ROWS], "more": max(0, len(rows) - MAX_ROWS)}


def text_block(text: str) -> dict[str, Any]:
    lines = text.rstrip().split("\n")
    shown = "\n".join(lines[:MAX_LINES])
    if len(shown) > MAX_TEXT:
        shown = shown[:MAX_TEXT] + " ..."
    return {"type": "text", "text": shown, "more": max(0, len(lines) - MAX_LINES)}


def result_blocks(result: CellResult) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    printed: list[str] = []

    def flush() -> None:
        text = "".join(printed)
        printed.clear()
        if text.strip():
            blocks.append(text_block(text))

    for out in result.outputs:
        if out.get("output_type") == "stream":
            printed.append(out.get("text", ""))
            continue
        if out.get("output_type") not in ("execute_result", "display_data"):
            continue
        data = out.get("data", {})
        table = table_block(str(data["text/html"])) if "<table" in str(data.get("text/html", "")) else None
        if "image/png" in data:
            flush()
            blocks.append({"type": "image", "data": str(data["image/png"]).replace("\n", "")})
        elif table:
            flush()
            blocks.append(table)
        elif "text/plain" in data:
            printed.append(str(data["text/plain"]).rstrip("\n") + "\n")
    flush()
    return blocks


def query_blocks(result: QueryResult) -> list[dict[str, Any]]:
    """The first rows of a query's result, as a table block. For the screen only: the model and the
    answer check get the full values."""
    def cell(value: Any) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bytes):
            return f"<{len(value)} bytes>"
        if isinstance(value, float):  # 58.618, not 58.61799999999999
            return str(float(f"{value:.12g}"))
        text = " ".join(str(value).split())
        return text if len(text) <= CELL_CHARS else text[:CELL_CHARS - 1] + "…"

    if not result.rows:
        return [text_block("0 rows")]
    rows = [[cell(value) for value in row] for row in result.rows[:MAX_ROWS]]
    blocks = [{"type": "table", "columns": list(result.columns), "rows": rows, "more": result.total - len(rows)}]
    if result.more:  # counting stopped there
        blocks.append(text_block(f"{result.count_text()} rows in total"))
    return blocks


def code_problem(code: str, most_lines: int = CODE_LINES) -> str | None:
    """Why a viewer couldn't follow this code on the card, or None when it fits."""
    lines = [line.rstrip() for line in code.splitlines() if line.strip()]
    longest = max((len(line) for line in lines), default=0)
    problems = []
    if len(lines) > most_lines:
        problems.append(f"the code has {len(lines)} lines")
    if longest > CODE_WIDTH:
        problems.append(f"its longest line has {longest} characters")
    return " and ".join(problems) or None


def too_wide(blocks: list[dict[str, Any]]) -> str | None:
    """Why a viewer couldn't read this result on the card, or None when it fits."""
    for block in blocks:
        if block["type"] == "table" and len(block["columns"]) > MAX_COLUMNS:
            return f"a table with {len(block['columns'])} columns"
        if block["type"] == "text":
            wide = [line for line in block["text"].split("\n") if len(line) > WIDE_LINE]
            if len(wide) >= WIDE_LINES:
                return f"{len(wide)} lines longer than {WIDE_LINE} characters"
    return None
