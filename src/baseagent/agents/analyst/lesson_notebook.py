"""A finished lesson as a Jupyter notebook, for checking the work at your own pace.

On screen the steps go by quickly. The notebook holds the same lesson: the question, the
analyst's explanation, every step with its code, its real result and what it teaches, the steps
that failed, what the viewer asked, the answer and the verdict, and how the lesson was run.

It is put together by this code from the recorded lesson, not written by the model, so it can't
differ from what happened. The words are the agent's, unedited; the results are the ones his code
returned. It is made to be run from the top too:

* A first cell gets the data. For DABStep it downloads the public files; Spider's database has
  to be downloaded by hand (Colab asks for it). That cell didn't run in the lesson, so it
  has no output.
* Code that failed is kept with its error, under ``%%expect_error``, so "Run all" goes on.
* Code whose result was too wide for a card was never on screen, but later steps may use its
  variables, so it is kept under ``%%capture``, which runs it silently.

Skills are named, never quoted: their text can be private.
"""

from __future__ import annotations

import json
import re
from typing import Any

import nbformat

from baseagent.agents.analyst.sql import QueryResult

REPO = "https://github.com/xqzr2000/Russells_BaseAgent"
RAW = "https://raw.githubusercontent.com/xqzr2000/Russells_BaseAgent"
HELPERS_FILE = "src/baseagent/datatools/rule_tables.py"
HELPERS = ("add_monthly_metrics", "filter_rules", "in_range", "is_any", "match_pairs", "matches")
SHOWN_WHOLE = {"display.max_columns": 50, "display.width": 160, "display.max_colwidth": 200}
QUERY_ROWS = 20  # rows of a query's result shown under its cell
VERDICTS = {"right": "Right", "wrong": "Wrong", "unchecked": "Can't be checked"}

INTRO = """\
*A lesson by the data analyst in [Russell's BaseAgent]({repo}): an AI agent solves one benchmark \
question step by step and explains each step. This is the lesson as it ran. The words are the agent's, \
unedited, and the results are the ones his code returned. The notebook was put \
together from the recorded lesson by a program, not written by the agent afterwards.*

One lesson shows how he works, not how often he is right. For that, see the \
[scores]({repo}/tree/main/showcase/{showcase})."""

RUN_IT = "## Run it yourself\n\n{how} You don't need this to read on: every result is saved in the notebook."

RUN_DABSTEP = ("The next cell downloads DABStep's data files from Hugging Face (public, about 25 MB, no key) and "
               "loads the libraries. It works in Google Colab too.")
RUN_SPIDER = ("The queries run on `{file}`, one of the databases of the Spider 2.0-Lite benchmark. Download them as "
              "its [README](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite) says, and put this file beside "
              "the notebook. In Google Colab the next cell asks you to upload it.")

DABSTEP_SETUP = """\
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.core.magic import register_cell_magic
from IPython.display import display

if not Path("datasets/dabstep/payments.csv").exists():
    %pip install -q huggingface_hub
    from huggingface_hub import snapshot_download

    files = snapshot_download("adyen/DABstep", repo_type="dataset", allow_patterns=["data/context/*"],
                              revision="{revision}")  # the version the agent used
    shutil.copytree(Path(files) / "data" / "context", "datasets/dabstep", dirs_exist_ok=True)

np.set_printoptions(legacy="1.25")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 40)
pd.set_option("display.max_colwidth", 200)
"""

EXPECT_ERROR = '''

@register_cell_magic
def expect_error(line, cell):
    """Run a cell that failed in the lesson: show the error and go on."""
    shell = get_ipython()
    shell.InteractiveTB.set_mode("Minimal")  # the error in one line, as in the lesson
    try:
        shell.run_cell(cell)
    finally:
        shell.InteractiveTB.set_mode("Context")
'''

HELPERS_SETUP = """

# The agent's tested helpers for rule tables, from this project
if not Path("rule_tables.py").exists():
    from urllib.request import urlretrieve

    urlretrieve("{raw}/{commit}/{file}", "rule_tables.py")
from rule_tables import {names}
"""

SPIDER_SETUP = '''\
import sqlite3
from pathlib import Path

import pandas as pd
from IPython.core.magic import register_cell_magic
from IPython.display import display

DATABASE = Path("{file}")
if not DATABASE.exists():
    try:
        from google.colab import files  # only in Google Colab
        files.upload()
    except ImportError:
        pass
if not DATABASE.exists():
    raise FileNotFoundError(f"Put {{DATABASE}} beside this notebook (see above).")
connection = sqlite3.connect(f"file:{{DATABASE}}?mode=ro", uri=True)  # read-only
{options}


@register_cell_magic
def query(line, cell):
    """Run a cell of SQL and show its first {rows} rows."""
    result = pd.read_sql_query(cell, connection)
    print(f"{{len(result):,}} row{{'' if len(result) == 1 else 's'}}")
    display(result.head({rows}))
'''


def query_outputs(result: QueryResult) -> list[Any]:
    """A query's result the way the notebook's ``%%query`` shows it."""
    import pandas as pd

    frame = pd.DataFrame(result.rows[:QUERY_ROWS], columns=result.columns)
    with pd.option_context(*(item for pair in SHOWN_WHOLE.items() for item in pair)):  # as set in SPIDER_SETUP
        html, plain = frame._repr_html_(), repr(frame)
    return [
        nbformat.v4.new_output("stream", name="stdout",
                               text=f"{result.count_text()} row{'' if result.total == 1 else 's'}\n"),
        nbformat.v4.new_output("display_data", data={"text/html": html, "text/plain": plain}),
    ]


# ---------------------------------------------------------------- text

_CODE = re.compile(r"(```.*?```|`[^`\n]+`)", re.DOTALL)


def prose(text: str) -> str:
    """The agent's Markdown inside a notebook: his headings go below ours, and a dollar sign is
    money, not the start of a formula."""
    parts = _CODE.split(text.strip())
    for i in range(0, len(parts), 2):  # odd parts are code
        parts[i] = re.sub(r"(?<!\\)\$", r"\\$", parts[i])
        parts[i] = re.sub(r"^#{1,2} ", "### ", parts[i], flags=re.MULTILINE)
    return "".join(parts)


def quoted(text: str) -> str:
    return "\n".join(f"> {line}".rstrip() for line in prose(text).splitlines())


def same_query(a: str, b: str) -> bool:
    return a.strip().rstrip(";").split() == b.strip().rstrip(";").split()


def looked_at(calls: list[dict[str, Any]]) -> str:
    """What he read before a message, in one line."""
    seen: dict[str, None] = {}
    for call in calls:
        try:
            args = json.loads(call["arguments"] or "{}")
        except ValueError:
            continue
        name = call["name"]
        if name == "read_file":
            seen[f"`{str(args.get('path', '')).split('/')[-1]}`"] = None
        elif name == "describe_table":
            seen[f"the table `{args.get('table')}`"] = None
        elif name == "profile_column":
            seen[f"the column `{args.get('table')}.{args.get('column')}`"] = None
        elif name == "invoke_skill":
            seen[f"his notes on {str(args.get('name', '')).replace('-', ' ')}"] = None
    return f"*Looked at first: {', '.join(seen)}.*" if seen else ""


# ---------------------------------------------------------------- the notebook

class _Builder:
    def __init__(self) -> None:
        self.cells: list[Any] = []
        self.count = 0

    def text(self, *parts: str) -> None:
        text = "\n\n".join(p.strip() for p in parts if p and p.strip())
        if text:
            self.cells.append(nbformat.v4.new_markdown_cell(text))

    def code(self, source: str, outputs: list[Any] | None = None, ran: bool = True) -> None:
        self.count += ran
        self.cells.append(nbformat.v4.new_code_cell(
            source.strip("\n"), outputs=outputs or [], execution_count=self.count if ran else None))


def _setup(record: dict[str, Any], runs: list[dict[str, Any]], database_file: str, revision: str) -> tuple[str, str]:
    """(how to run the notebook, the setup cell)."""
    if database_file:
        return RUN_SPIDER.format(file=database_file), SPIDER_SETUP.format(
            file=database_file, rows=QUERY_ROWS,
            options="\n".join(f'pd.set_option("{name}", {value})' for name, value in SHOWN_WHOLE.items()))
    code = "\n".join(run["code"] for run in runs)
    source = DABSTEP_SETUP.format(revision=revision)
    used = [name for name in HELPERS if re.search(rf"\b{name}\b", code)]
    if used:
        source += HELPERS_SETUP.format(raw=RAW, commit=record.get("commit") or "main", file=HELPERS_FILE,
                                       names=", ".join(used))
    if any(run["kind"] == "failed" and run["again"] for run in runs):
        source += EXPECT_ERROR
    else:
        source = source.replace("from IPython.core.magic import register_cell_magic\n", "")
    return RUN_DABSTEP, source


def _add_run(nb: _Builder, run: dict[str, Any]) -> None:
    sql = run["language"] == "sql"
    if run["kind"] == "hidden":
        if not sql:  # a query leaves nothing behind
            nb.text("*A first version of the next step printed more than fits on the screen, so it wasn't shown. It is "
                    "kept, without its output, because later steps may use its variables.*")
            nb.code("%%capture\n" + run["code"])
        return
    heading = f"## Step {run['step']} · {run['title']}" if run["kind"] == "step" else f"### This try failed · {run['title']}"
    nb.text(heading, prose(run["why"]))
    if run["kind"] == "step":
        nb.code(("%%query\n" if sql else "") + run["code"], run["outputs"])
    elif run["again"]:
        nb.code("%%expect_error\n" + run["code"], run["outputs"])
    else:
        nb.text(f"```{run['language']}\n{run['code'].strip()}\n```", "The error:", f"```text\n{run['error']}\n```")


def _details(record: dict[str, Any], when: str, cost: float | None) -> str:
    version = record.get("code_version") or ""
    commit = record.get("commit") or ""
    rows = [
        ("Question", f"{record['benchmark']} {record['task_id']}, "
                     + ("drawn at random" if record["drawn_at_random"] else "asked for by number")),
        ("Model", record["model"]),
        ("Date", when),
        ("Code version", f"[`{version}`]({REPO}/tree/{commit})" if commit else version),
        ("Steps", str(len(record["steps"]))),
        ("Cost", f"${cost:.3f} of model use".replace("$", "\\$") if cost else ""),
    ]
    return "\n".join(["## How this lesson was run", "", "| | |", "| --- | --- |",
                      *(f"| {name} | {value} |" for name, value in rows if value)])


def build(record: dict[str, Any], runs: list[dict[str, Any]], *, database_file: str = "", revision: str = "main",
          when: str = "", cost: float | None = None, submitted_outputs: list[Any] | None = None,
          is_question: Any = lambda message: True) -> nbformat.NotebookNode:
    """The lesson as a notebook.

    ``record`` is the saved lesson (``AnalystLessonAgent.lesson_record``), ``runs`` every piece of
    code that ran, in order, with its outputs. ``is_question`` tells a viewer's question from a
    plain "go on".
    """
    nb = _Builder()
    verdict, submission = record["verdict"], record["submission"]
    is_sql = "sql" in submission
    level = f" ({record['level']})" if record.get("level") else ""
    if not is_sql:
        answer = f"`{submission['answer'] or '(empty)'}`"
    elif len(submission.get("only_row") or []) in range(1, 7):
        values = (f"{v:.12g}" if isinstance(v, float) else str(v) for v in submission["only_row"])
        answer = ", ".join(f"{name} `{value}`" for name, value in zip(submission["columns"], values))
    else:
        answer = f"a table with {submission['rows']} row{'' if submission['rows'] == 1 else 's'} (at the end)"
    nb.text(f"# {record['benchmark']} {record['task_id']}{level}, step by step",
            f"**{VERDICTS[verdict['status']]}.** His answer: {answer}. Checked by: {verdict['how']}.",
            INTRO.format(repo=REPO, showcase="03-spider" if is_sql else "02-dabstep"))
    nb.text("## The question", quoted(record["question"]),
            quoted(f"Guidelines: {record['guidelines']}") if record["guidelines"] else "",
            f"Database: `{record['database']}`" if record.get("database") else "",
            f"The benchmark gives definitions with it: `{record['knowledge']}`." if record.get("knowledge") else "")
    how, setup = _setup(record, runs, database_file, revision)
    nb.text(RUN_IT.format(how=how))
    nb.code(setup, ran=False)

    turns: dict[int, dict[str, Any]] = {}
    for event in record["events"]:
        turn = turns.setdefault(event["turn"], {"message": "", "auto": False, "calls": [], "text": "", "verdict": False})
        if event["type"] == "turn_start":
            turn.update(message=event["user_message"], auto=event.get("auto", False))
        elif event["type"] == "tool_start":
            turn["calls"].append(event)
        elif event["type"] == "tool_end" and event["name"] == "submit_answer" and not event["is_error"]:
            turn["verdict"] = True
        elif event["type"] == "turn_end" and event["stop_reason"] == "final":
            turn["text"] = event["final_text"]

    for index, (number, turn) in enumerate(turns.items()):
        if {call["name"] for call in turn["calls"]} & {"draw_task", "handoff_back"}:
            continue  # the next question, or back to Jack: not part of this lesson
        if index == 0:
            nb.text("## The question explained", looked_at(turn["calls"]), prose(turn["text"]))
            continue
        if not turn["auto"] and is_question(turn["message"]):
            nb.text("### A question from the viewer", quoted(turn["message"]))
        for run in runs:
            if run["turn"] == number:
                _add_run(nb, run)
        if turn["verdict"]:
            nb.text(f"## Submitted: {VERDICTS[verdict['status']].lower()}", f"Checked by: {verdict['how']}.",
                    "" if is_sql else f"His answer: {answer}", f"How he got it, in his words: {prose(submission['summary'])}")
            if is_sql:
                same = [r["step"] for r in runs if r["kind"] == "step" and same_query(r["code"], submission["sql"])]
                if same:
                    nb.text(f"The query he submitted is the one in step {same[-1]}.")
                else:
                    nb.text("The query he submitted:")
                    nb.code("%%query\n" + submission["sql"], submitted_outputs)
        nb.text(prose(turn["text"]))
    nb.text(_details(record, when, cost))

    notebook = nbformat.v4.new_notebook(cells=nb.cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"},
        "language_info": {"name": "python"}})
    for i, cell in enumerate(notebook.cells):  # random ids would make every save a different file
        cell["id"] = f"cell-{i}"
    return notebook
