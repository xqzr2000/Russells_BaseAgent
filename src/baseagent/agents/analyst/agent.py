"""The data analyst: one precise question about data files, one short checked answer.

Where the data scientist builds notebooks, the analyst answers a question like
"Which issuing country has the most transactions?" with just "NL", in the format the
question's guidelines ask for, plus a short summary of how it got there. It is built for
benchmark questions (DABStep first) and runs unattended, so it is lean on tokens: a Python
session that isn't recorded as a notebook, documents read in pages, and outputs kept short.

Two tool sets, chosen by the ``tools`` setting (``AnalystSettings``):

* ``"python"`` (default; DABStep): ``read_file``, ``run_python`` and ``submit_answer``.
* ``"sql"`` (Spider): ``describe_table``, ``run_sql`` and ``submit_sql`` on one read-only
  SQLite database attached with ``use_database`` (``sql.py``). No Python and no file access.

One agent for both, not two: real questions mix SQL and pandas, and the harness around
them (checked submissions, refusals, summaries, run logs) is the same. Decided 2026-12-15.

The Python session starts with
pandas, numpy, json and the rule-table helpers of ``baseagent.datatools.rule_tables``. ``submit_answer`` ends the turn
with the answer exactly as given, after two checks:

* format: the answer fits the shape the guidelines ask for (``answer_format.rule_for``);
* evidence: every number and name in it appeared in a tool output this turn.

A failed check refuses the answer once, with the reason. A second submission is accepted
and flagged, so a wrong checker can't block a question forever; flags go in the run log.
When the message has guidelines, the turn can only end through ``submit_answer``.

Datasets downloaded into ``data/<name>/`` by make commands (e.g. ``make dabstep-data``)
appear read-only in each chat's workspace as ``datasets/<name>/``. Only the files the
questions are about are linked, never a benchmark's task files with their answers.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from baseagent.agents import register_agent
from baseagent.agents.analyst.answer_format import (
    NOT_APPLICABLE,
    Rule,
    check_format,
    missing_evidence,
    rule_for,
)
from baseagent.agents.analyst.sql import KNOWLEDGE_MARK, SQL_TOOLS, VIEW_ROWS, Database
from baseagent.agents.data_science.kernel import KernelSandbox
from baseagent.core.agent import AgentSettings, BaseAgent, TurnResult
from baseagent.core.memory import truncate
from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool
from baseagent.core.workspace import Workspace

if TYPE_CHECKING:
    from baseagent.agents.analyst.sql_mcp import McpDatabase

ROOT = Path(__file__).resolve().parents[4]
KNOWLEDGE_SKILLS = ROOT / "knowledge" / "skills"  # private submodule; absent for public users
DATASETS_DIR = "datasets"
# name -> the folder (under the repo's data/) whose files the questions are about.
DATASETS = {"dabstep": Path("dabstep") / "data" / "context"}

SETUP_CODE = """\
import json
import numpy as np
import pandas as pd
from baseagent.datatools.rule_tables import (add_monthly_metrics, filter_rules, in_range, is_any,
                                           match_pairs, matches)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 40)"""

READ_PAGE_CHARS = 24_000  # a read_file page: a whole 22 kB manual in one step
OBSERVATION_CHARS = 26_000  # what the model sees of one tool result (the base loop keeps 10,000)
READ_MAX_BYTES = 2_000_000  # bigger files: use run_python
DATA_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".parquet", ".xlsx", ".xls"}
DATA_READ_MAX_BYTES = 30_000  # bigger tables and JSON: load them with run_python
OUTPUT_CHARS = 6_000  # run_python output the model sees (head and tail kept)
MIN_SUMMARY_CHARS = 20
NOT_APPLICABLE_CHECK = (
    "'Not Applicable' claims the data can't answer the question. Check first: in rule or lookup "
    "tables, an empty or null field means any value: did you count those rows as matches? Does the "
    "entity really not exist in the data, under any spelling? If it still can't be answered, submit "
    "'Not Applicable' again and say in the summary what you checked")
GUIDELINES = re.compile(r"^\s*\**\s*guidelines\s*\**\s*:\s*\**\s*", re.IGNORECASE | re.MULTILINE)

SYSTEM_PROMPT = """\
You are a data analyst. You answer one precise question about data files with a short, exact \
answer, computed with code, in the format the question's guidelines ask for.

Environment
- Tools: read_file (documents, in pages), run_python (a persistent Python session: variables, \
imports and loaded tables persist between calls) and submit_answer.
- Already imported in run_python: pandas as pd, numpy as np, json. The working directory is \
the chat workspace; files the user uploads, if any, are in data/.
- Also imported: tested helpers for rule tables (fees, prices, eligibility rules whose fields \
can be empty, lists or ranges): filter_rules(rules, field=value, ...) for "which rules allow \
these values", match_pairs(records, rules, {{rule_field: record_column}}, rule_id=..., \
rule_cols=[...], record_cols=[...]) for every matching (record, rule) pair, with the rule and \
record columns you name carried into the result (a rule's ID is not its position in the list: \
never index the rules with it), plus matches, in_range and is_any. In them, None, NaN and [] mean "any \
value". Use them rather than writing your own matcher, also for a one-field lookup: a plain \
pandas filter such as rules[rules.flag == True] drops the rows whose field is empty, which also \
apply. help(match_pairs) shows the details.
- For monthly figures a rule table conditions on (monthly volume, monthly fraud level): \
add_monthly_metrics(records, by, amount, flag, rate_by="value" or "count") adds each record's \
calendar-month volume and flagged rate for its group, the rate in percent. Call it on the full \
table before filtering; take rate_by from the documentation's definition. Percent conditions \
("<7.2%") take percentages (8.08, not 0.0808): the helpers raise an error for a fraction.
{datasets}

How to work
1. Read the documentation that comes with the data (readme, manual, data dictionary) with \
read_file before computing; its definitions override what a column name suggests. Load tables \
and JSON data with run_python and print their structure (keys, columns, a few records).
2. Look before you filter: print columns, dtypes and the distinct values of the columns you \
filter on, so your filters match the data's real spelling and coding. List every condition the \
question names (who, which period, which category or type) and apply each one, printing the \
row count after each: a condition left out still gives a plausible number.
3. Compute the answer with code. Load each table once and reuse it. Keep outputs short \
(head(), value_counts().head(20), small tables); never print a whole large table.
4. Print the final value itself with print() at full precision (pandas tables round to 6 \
digits), and check it: counts before and after each filter or join, and a second route to the \
number when one is cheap.
5. Call submit_answer with the answer in exactly the required format and a summary of one to \
three sentences: which files, columns, filters and rules gave the answer.

Answering
- Round only at the end, to the number of decimals the guidelines ask for.
- Answer '{na}' only when the data can't answer the question (e.g. the entity doesn't \
exist), and say why in the summary. It is not a way out of a hard question; submit_answer \
asks you to confirm it once.
- Every number and name in your answer must appear in a tool output first: submit_answer \
checks this, and the format, and explains any problem.
- When cells don't depend on each other, you may call run_python several times in one \
response."""


SQL_PROMPT = """\
You are a data analyst. You answer one question about a SQLite database with one SQL query \
whose result is the answer.

Environment
- Database: {database}, read-only. Tables ({count}): {tables}
- Tools: describe_table (a table's columns, their descriptions and sample rows), \
profile_column (a column's counts, top values, formats and spellings of the same value), \
run_sql (one read-only SQLite query; you see the first {view_rows} rows and the row count) \
and submit_sql (your final query: it is run, and its output table is the answer).
- The question may come with an external knowledge document: definitions and formulas to \
use. Where it defines a term, its definition overrides what a column name suggests.

How to work
1. Read the question and list what it asks for: the output columns, and every condition \
(who, which period, which category or type, which ranking or limit).
2. Describe the tables that might hold them before querying, and follow the keys between \
them: a column's description and the sample rows say more than its name.
3. Look before you filter, group or cast: profile_column (or a query of distinct values) on \
those columns, so your conditions match the data's real spelling, coding and date format, \
and spellings of the same value are counted as one.
4. Build the query step by step with run_sql and check each step: row counts before and \
after each join (a join on a non-unique key multiplies rows) and filter, and a second way \
to a number when one is cheap.
5. Call submit_sql with the final query and a summary of one to three sentences: which \
tables, joins, filters and definitions gave the answer.
6. If the wording really allows two readings that give different answers, answer the closest one, \
say in the summary which one that is, and hand in the other with it: other_reading in one plain \
sentence and other_sql, its query. Most questions have one reading: then leave both empty.

Answering
- The submitted query's output is the answer. Before submit_sql, check it against the \
question: (1) a column naming each entity (its ID or name, as the question names it); (2) a \
column for every value the question asks for in its final result (a question written as \
steps is answered by its last step; "first calculate X for each customer" is a step, not \
rows of the answer); (3) the number behind any ranking, label, threshold or top N (the grade \
next to its quintile, the count next to its rank); (4) grouped by exactly the keys the \
question names, one row per entity or group. A column that shows how the answer was reached \
is fine; a missing one makes it wrong. No extra rows: "the top 3" is three rows, and "the \
champion" or "which month" is one row (one per group, if it asks per group). When others tie for \
it, pick one by ID, name or date and say in the summary who tied; keep all of them only if the \
question asks for ranks or for everyone who ties. Repeated records count as they are unless the \
question asks for distinct ones.
- Join a table only for a column or a filter you need: an inner join drops the rows it has no match for.
- One meaning per word: if two columns count the same thing (a ball, a customer, a sale), count it \
the same way in both.
- Don't round unless the question asks for it.
- SQLite: integer / integer is integer division (use 1.0 * a / b); dates are usually text, \
so check their format before comparing them (strftime, date); window functions work for \
rankings and running totals.
- When calls don't depend on each other, you may call describe_table, profile_column or \
run_sql several times in one response."""

NO_DATABASE = "(none attached)"


class AnalystSettings(AgentSettings):
    """The analyst's settings: the agent's own plus which tool set it gets, whether it loads
    the knowledge skills (off for a baseline that measures the harness alone), and which of
    their areas."""

    tools: Literal["python", "sql"] = "python"
    use_skills: bool = True
    # Only these area folders of the knowledge skills (e.g. ["sql"] for Spider, so the
    # DABStep rule-table skills stay out); None loads every area.
    skill_areas: list[str] | None = None


def guidelines_in(message: str) -> str | None:
    """The text after a "Guidelines:" line in a task message, if there is one."""
    match = GUIDELINES.search(message)
    if match is None:
        return None
    return message[match.end():].strip() or None


def clip(text: str, limit: int = OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    keep = (limit - 100) // 2
    return (f"{text[:keep]}\n[... {len(text) - 2 * keep} characters omitted: print less, "
            f"e.g. head() or a summary ...]\n{text[-keep:]}")


FORMAT_ONLY = (
    "This is only about how the answer is written, not whether it is right: keep the value and "
    "the method that gave it, and change only the writing")


def refusal_message(format_problems: list[str], other_problems: list[str], rule: Rule | None) -> str:
    """Why submit_answer refused, saying which kind of problem it is. v1-v3: a format refusal
    ("too long") read as "wrong answer" made the agent change a right method; a format problem
    now says plainly that the value can stay."""
    parts = []
    if format_problems:
        expected = f" Expected: {rule.describe()}." if rule else ""
        parts.append("Format: " + "; ".join(format_problems) + "." + expected + " " + FORMAT_ONLY + ".")
    if other_problems:
        parts.append("; ".join(other_problems) + ".")
    return "Answer not accepted. " + " ".join(parts) + " Then call submit_answer again."


def answer_reply(answer: str, summary: str, flags: list[str]) -> str:
    shown = answer if answer else "(empty: no items)"
    text = f"**Answer:** `{shown}`\n\n**How I got it:** {summary.strip()}"
    if flags:
        text += "\n\n_Not verified: " + "; ".join(flags) + "._"
    return text


@tool(name="read_file")
def read_file(path: str, start_line: int = 1, ctx: ToolContext = None) -> str:
    """Read a document in the workspace (a manual, a readme, notes) a page at a time.
    Load tables and JSON data with run_python instead (pd.read_csv, json.load).

    Args:
        path: Workspace-relative path, e.g. "datasets/dabstep/manual.md" or "data/notes.txt".
        start_line: First line to read (1-based). The reply says where the next page starts.
    """
    agent: AnalystAgent = ctx.agent
    if agent.workspace is None:
        raise ToolError("This chat has no workspace.")
    file = agent.readable(path)
    if not file.is_file():
        raise ToolError(f"{path} is not a file. Use run_python to list folders.")
    size = file.stat().st_size
    if size > READ_MAX_BYTES or (file.suffix.lower() in DATA_SUFFIXES and size > DATA_READ_MAX_BYTES):
        loader = "json.load" if file.suffix.lower() == ".json" else "pandas"
        raise ToolError(f"{path} is {size:,} bytes of data: load it with run_python ({loader}) "
                        "and print its structure, not the whole file.")
    try:
        lines = file.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        raise ToolError(f"{path} isn't a text file; open it with run_python.") from None
    start = max(1, start_line)
    end, chars = start - 1, 0
    while end < len(lines) and (end == start - 1 or chars + len(lines[end]) + 1 <= READ_PAGE_CHARS):
        chars += len(lines[end]) + 1
        end += 1
    page = "\n".join(lines[start - 1:end])[:READ_PAGE_CHARS]
    more = (f"\n[lines {start}-{end} of {len(lines)}; next: start_line={end + 1}]"
            if end < len(lines) else f"\n[lines {start}-{end} of {len(lines)}; end of file]")
    text = page + more
    ctx.agent.record_output(text)
    return text


@tool(name="run_python", timeout=3600)  # the kernel enforces settings.tool_timeout and interrupts
async def run_python(code: str, ctx: ToolContext = None) -> ToolResult:
    """Run Python in the persistent session, like a notebook cell: variables, imports and
    loaded tables persist between calls. Print what you need to see.

    Args:
        code: Python source.
    """
    agent: AnalystAgent = ctx.agent
    if not code.strip():
        raise ToolError("code is empty.")
    await agent.ensure_kernel()
    result = await agent.kernel.execute(code, timeout=agent.settings.tool_timeout)
    if result.status == "restarted":
        await agent.kernel.execute(SETUP_CODE, timeout=120)
        agent.state["restarts"] = agent.state.get("restarts", 0) + 1
    text = result.text() or "(no output: print what you need to see)"
    agent.record_output(text)
    agent.state.setdefault("code", []).append(code)
    return ToolResult(clip(text), is_error=not result.ok)


@tool(name="submit_answer", exclusive=True)
def submit_answer(answer: str, summary: str, ctx: ToolContext = None) -> ToolResult:
    """Give the final answer and end the question.

    Args:
        answer: Exactly the answer, in the format the guidelines ask for: e.g. "NL", "0.53",
            "A, B, C", or "Not Applicable". Nothing else: no units, quotes or explanation.
        summary: One to three sentences on how you got it: which files, columns, filters and
            rules. Required.
    """
    agent: AnalystAgent = ctx.agent
    answer = answer.strip()
    if len(summary.strip()) < MIN_SUMMARY_CHARS:
        raise ToolError("Give a summary of how you got the answer (one to three sentences).")
    rule: Rule | None = agent.state.get("rule")
    format_problems = check_format(answer, rule)
    unseen = [] if format_problems else missing_evidence(answer, rule, agent.evidence())
    problems = list(format_problems)
    if answer == NOT_APPLICABLE and not format_problems:
        # v1: 'Not Applicable' was right 1 time in 18; most came from reading empty rule
        # fields as "matches nothing". It's a claim that needs a check, so it is questioned once.
        problems.append(NOT_APPLICABLE_CHECK)
    if unseen:
        problems.append("not in any tool output this turn: " + ", ".join(unseen[:8]) +
                        " (print the final value itself, at full precision, before submitting)")
    refusals = agent.state.get("refusals", 0)
    if problems and refusals == 0:
        agent.state["refusals"] = 1
        raise ToolError(refusal_message(format_problems, problems[len(format_problems):], rule))
    flags = []
    if format_problems:
        flags.append("format (" + "; ".join(format_problems) + ")")
    if unseen:
        flags.append("evidence (" + ", ".join(unseen[:8]) + " not seen in an output)")
    if rule is None and agent.state.get("guidelines"):
        flags.append("format (no rule for these guidelines)")
    agent.state["submission"] = {
        "answer": answer, "summary": summary.strip(), "flags": flags,
        "rule": rule.kind if rule else None, "refusals": refusals,
        "not_applicable": answer == NOT_APPLICABLE,
    }
    return ToolResult(answer_reply(answer, summary, flags), end_turn=True)


@register_agent
class AnalystAgent(BaseAgent):
    name = "analyst"
    title = "Data analyst"
    description = (
        "Answers a precise question about data files (tables plus their documentation) with a "
        "short, exact answer in the required format, computed in Python, and says how it got "
        "it. Paste a question and its answer guidelines, e.g. a DABStep question."
    )
    brief = ("Answers one precise question about data files with a short, exact answer in a "
             "required format, and says how. Give it the question and any format guidelines.")
    delegatable = True
    optional_skills_dirs = (KNOWLEDGE_SKILLS,)
    examples = [
        "Which issuing country has the highest number of transactions in the DABStep payments "
        "data?\n\nGuidelines: Answer must be just the country code. If a question does not have "
        "a relevant or applicable answer for the task, please respond with 'Not Applicable'.",
    ]
    default_settings = {"max_steps": 30, "tool_timeout": 120, "compact_threshold_tokens": 60_000,
                        "max_output_tokens": 16_000}

    @classmethod
    def make_settings(cls, **overrides: Any) -> AnalystSettings:
        return AnalystSettings(**{**cls.default_settings, **overrides})

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.settings, AnalystSettings):  # plain AgentSettings from a caller
            self.settings = AnalystSettings(**self.settings.model_dump())
        if not self.settings.use_skills:
            self.optional_skills_dirs = ()  # read by ensure_ready
        elif self.settings.skill_areas is not None:
            self.optional_skills_dirs = tuple(KNOWLEDGE_SKILLS / area for area in self.settings.skill_areas)
        self.kernel = KernelSandbox()
        self.datasets: dict[str, list[str]] = {}  # linked dataset -> its file names
        self.dataset_roots: set[Path] = set()  # the real folders those links point into
        self.database: Database | McpDatabase | None = None  # the "sql" tool set's database

    @property
    def sql_mode(self) -> bool:
        return self.settings.tools == "sql"

    def use_database(self, database: Database | McpDatabase) -> None:
        """Attach the database the "sql" tools query: a ``Database`` (direct) or a connected
        ``McpDatabase`` (through the SQLite MCP server). Call before the first turn: its table
        list is part of the system prompt."""
        if not database.path.is_file():
            raise FileNotFoundError(database.path)
        self.database = database

    # ------------------------------------------------------------ resources

    async def setup(self) -> None:
        if self.workspace is None:  # running outside the server (scripts, tests)
            self.workspace = Workspace(ROOT / "workspace" / self.session_id)
        self.workspace.ensure()
        if self.sql_mode:  # no file tools: nothing to link
            return
        self.datasets = link_datasets(self.workspace, ROOT / "data")
        self.dataset_roots = {(ROOT / "data" / DATASETS[name]).resolve() for name in self.datasets}

    async def ensure_kernel(self) -> None:
        if not self.kernel.running:
            await self.kernel.start(self.workspace.root)
            result = await self.kernel.execute(SETUP_CODE, timeout=120)
            if not result.ok:
                raise ToolError(f"The Python session failed to start: {result.error or result.text()}")

    async def close(self) -> None:
        await self.kernel.shutdown()
        if hasattr(self.database, "close"):  # an McpDatabase: stop its server
            await self.database.close()

    # ------------------------------------------------------------ prompt and turn

    def system_prompt(self) -> str:
        if self.sql_mode:
            if self.database is None:
                return SQL_PROMPT.format(database=NO_DATABASE, count=0, tables="", view_rows=VIEW_ROWS)
            tables = self.database.tables()
            return SQL_PROMPT.format(database=self.database.name, count=len(tables),
                                     tables=", ".join(tables), view_rows=VIEW_ROWS)
        return SYSTEM_PROMPT.format(datasets=self.dataset_lines(), na=NOT_APPLICABLE)

    def dataset_lines(self) -> str:
        """The linked datasets and their files, for the prompt."""
        if not self.datasets:
            return "- No shared datasets are linked in this chat."
        return "\n".join(["- Datasets (read-only):",
                          *(f"  - {DATASETS_DIR}/{name}/: " + ", ".join(files)
                            for name, files in self.datasets.items())])

    def get_tools(self):
        if self.sql_mode:
            return list(SQL_TOOLS)
        return [read_file, run_python, submit_answer]

    async def run(self, user_message: str, via: str | None = None) -> TurnResult:
        guidelines = guidelines_in(user_message)
        # Per-question state: the previous question's evidence and refusals don't carry over.
        for key in ("outputs", "code", "refusals", "submission", "restarts", "queries",
                    "described", "sql_errors", "units", "spellings"):
            self.state.pop(key, None)
        # The question without its external knowledge, for submit_sql's column check.
        self.state["question"] = user_message.split(KNOWLEDGE_MARK, 1)[0]
        self.state["guidelines"] = guidelines
        self.state["rule"] = rule_for(guidelines)
        return await super().run(user_message, via)

    def is_final(self, message: dict[str, Any]) -> bool:
        """With guidelines, only submit_answer ends the turn, and with a database only
        submit_sql: a plain reply gets a nudge."""
        if message.get("tool_calls"):
            return False
        if self.sql_mode and self.database is not None:
            return False
        return not self.state.get("guidelines")

    def readable(self, path: str) -> Path:
        """The file ``path`` names, if this agent may read it: inside the workspace, or a
        file of a linked dataset reached through ``datasets/`` (its links point outside the
        workspace, so ``Workspace.resolve``, which follows links, would refuse it)."""
        root = self.workspace.root
        lexical = Path(os.path.normpath(root / path))
        if lexical != root and root not in lexical.parents:
            raise ToolError(f"{path} is outside the workspace")
        file = lexical.resolve()
        if file == root or root in file.parents:
            return file
        if (root / DATASETS_DIR) in lexical.parents and file.parent in self.dataset_roots:
            return file
        raise ToolError(f"{path} links outside the workspace")

    def format_observation(self, result: ToolResult) -> str:
        """Tool results up to OBSERVATION_CHARS: a read_file page fits whole (run_python clips
        its own output to OUTPUT_CHARS). The base loop's 10,000 cut a 22 kB manual page in
        half, and the agent re-read it three times."""
        text = f"Error: {result.content}" if result.is_error else result.content
        return truncate(text, OBSERVATION_CHARS)

    # ------------------------------------------------------------ evidence

    def record_output(self, text: str) -> None:
        self.state.setdefault("outputs", []).append(text)

    def evidence(self) -> str:
        return "\n".join(self.state.get("outputs", []))


def link_datasets(workspace: Workspace, data_root: Path) -> dict[str, list[str]]:
    """Link each downloaded dataset's question files into ``datasets/<name>/`` (read-only).

    Each file is linked one by one, so nothing else in the download (such as a benchmark's
    task files, which hold answers) is reachable through the link folder.
    """
    linked: dict[str, list[str]] = {}
    for name, relative in DATASETS.items():
        source = data_root / relative
        if not source.is_dir():
            continue
        target = workspace.root / DATASETS_DIR / name
        target.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in source.iterdir() if p.is_file())
        for file in files:
            file.chmod(0o444)  # read-only: checked against data.lock.json, never edited
            link = target / file.name
            if link.is_symlink() or link.exists():
                if link.is_symlink() and link.resolve() == file.resolve():
                    continue
                link.unlink()
            link.symlink_to(file.resolve())
        linked[name] = [file.name for file in files]
    return linked
