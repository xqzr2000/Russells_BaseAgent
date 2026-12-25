"""The two lesson tools for a Spider question: a step that runs SQL, and handing in the query.

They have the same names as the Python ones (``show_step``, ``submit_answer``), so the lesson's
rules, the chat room and the saved file are the same for both benchmarks.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from baseagent.agents.analyst import benchmark_tasks, sql as unattended
from baseagent.agents.analyst.cards import MAX_COLUMNS, SQL_LINES, query_blocks, too_wide
from baseagent.agents.analyst.lesson import (
    add_run, add_step, close_lesson, finished_message, not_handed_in, not_seen, step_allowed, submitting_allowed,
)
from baseagent.agents.analyst.lesson_notebook import query_outputs, same_query
from baseagent.agents.analyst.sql import QUERY_SECONDS, format_result
from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

if TYPE_CHECKING:
    from baseagent.agents.analyst.lesson import AnalystLessonAgent

CHECK_SECONDS = 900  # the query runs again for its full result, then Spider2's evaluator starts


def rows_of(text: str) -> list[str]:
    """A formatted result without its column names, which a query can change and still be the same answer."""
    lines = text.splitlines()
    return lines[:1] + lines[3:]


@tool(name="show_step", exclusive=True, timeout=QUERY_SECONDS + 15)
async def show_query(title: str, why: str, sql: str, ctx: ToolContext = None) -> ToolResult:
    """Do one step of the lesson on screen: runs one SELECT query on the database and shows a card
    with the title, the reason, the query and its result. Once per message.

    Args:
        title: The step in a few words, e.g. "Keep the delivered orders".
        why: One or two plain sentences: what you are about to do and why.
        sql: One SQLite query (SELECT or WITH ... SELECT), laid out over short lines, with a
            comment where a viewer needs one.
    """
    agent: AnalystLessonAgent = ctx.agent
    lesson = agent.lesson
    if done := finished_message(ctx):
        return done
    step_allowed(lesson, ctx.turn, sql, SQL_LINES)
    result = await agent.database.query(sql)
    agent.state.setdefault("queries", []).append(sql)
    text = format_result(result)
    if not result.ok:  # shown as a failed call; the step isn't used up, so he can fix it now
        add_run(lesson, ctx.turn, title, why, sql, "sql", [], result.error, again=False)
        return ToolResult(result.error, is_error=True)
    add_run(lesson, ctx.turn, title, why, sql, "sql", query_outputs(result))
    blocks = query_blocks(result)
    problem = too_wide(blocks)
    if problem and lesson["too_wide_turn"] != ctx.turn:  # asked once per message, then shown as it is
        lesson["too_wide_turn"] = ctx.turn
        raise ToolError(f"Not shown yet: {problem} can't be read on the card. Select only the columns this step is "
                        f"about, at most {MAX_COLUMNS}, and call show_step again. (Only if the question itself asks "
                        "for that many, show it as it is.)", quiet=True)
    shown = add_step(lesson, ctx.turn, title, why, sql, "sql", text, blocks)
    return ToolResult(text, attachments=[shown])


@tool(name="submit_answer", exclusive=True, timeout=CHECK_SECONDS)
async def submit_query(sql: str, summary: str, ctx: ToolContext = None) -> ToolResult:
    """Submit the final query and get the verdict: it is run on the database, and its output table
    is the answer. Only on "submit", or "go on" when your answer is already given. It can be done
    once per question.

    Args:
        sql: The query of your last step: the rows and columns the question asks for.
        summary: One to three sentences on how you got it: which tables, joins, filters and
            definitions. Required.
    """
    agent: AnalystLessonAgent = ctx.agent
    if done := finished_message(ctx, answer=True):
        return done
    lesson = submitting_allowed(agent)
    if not any(same_query(step["code"], sql) for step in lesson["steps"]):
        result = await agent.database.query(sql)
        if result.ok and rows_of(format_result(result)) not in [rows_of(step["result"]) for step in lesson["steps"]]:
            raise not_seen()
    # The same checks as in the unattended runs; a problem is refused once.
    try:
        await unattended.submit_sql.handler(sql=sql, summary=summary, ctx=ctx)
    except ToolError as problem:
        raise not_handed_in(problem) from None
    submission = agent.state["submission"]
    result = await agent.database.query(submission["sql"])
    if result.total == 1:
        submission["only_row"] = list(result.rows[0])
    agent.lesson["submitted_outputs"] = query_outputs(result)
    verdict = await asyncio.to_thread(benchmark_tasks.check, lesson["task"], submission["sql"])
    return close_lesson(agent, submission, verdict, answer="", code=submission["sql"], language="sql",
                        result=query_blocks(result))
