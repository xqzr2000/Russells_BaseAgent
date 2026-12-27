# Data analyst

The data analyst answers one precise question about data files with a short, exact answer
in the format the question asks for, plus a sentence or two on how it got there. It is
built for benchmark questions (DABStep first) and to run unattended, so it is lean on
tokens. It doesn't record a notebook. The data scientist does notebooks; the analyst
does answers.

Code: [`src/baseagent/agents/analyst/`](../../src/baseagent/agents/analyst/).
Tests: [`tests/agents/test_analyst.py`](../../tests/agents/test_analyst.py),
[`tests/agents/test_analyst_sql.py`](../../tests/agents/test_analyst_sql.py).

It has two tool sets, picked by the `tools` setting: `"python"` (the default, used for
DABStep) and `"sql"` (Spider: one read-only SQLite database, no Python, no files). One agent
rather than a pandas agent and a SQL agent: real questions mix the two, and the harness around
them (checked submissions, refusals, summaries, run logs) is the same. Modelling, inference and
notebooks stay with the data scientist.

## Try it

1. `make dabstep-data` (once), then start the chat room.
2. Pick **Data analyst** in the agent picker, or ask Jack, who can delegate to it.
3. Paste a question with its guidelines, for example:

   > Which issuing country has the highest number of transactions?
   >
   > Guidelines: Answer must be just the country code. If a question does not have a
   > relevant or applicable answer for the task, please respond with 'Not Applicable'.

The reply is `**Answer:** \`NL\`` and **How I got it:** with the files, columns and
filters used.

## Tools

| Tool | What it does |
| --- | --- |
| `read_file` | Reads a text file in pages of 400 lines (a manual, a readme) |
| `run_python` | Runs code in a persistent Python session (pandas, numpy); the model sees at most 6,000 characters of output |
| `invoke_skill` | Loads a skill: a short method document for one kind of problem (`rule-table-matching`, `metric-definitions`) |
| `submit_answer` | The answer and a summary; ends the question |

With `tools="sql"`:

| Tool | What it does |
| --- | --- |
| `describe_table` | A table's columns (type, description), foreign keys and three sample rows, from the benchmark's schema files when it has them |
| `profile_column` | One column's row, NULL and distinct counts, types, top 15 values, text formats (`I 2009` is `a 9999`) and spellings of the same value (equal ignoring case, spaces and a trailing slash: `/detail` and `/detail/`), and amounts in different units (`₹30,147/mo` next to `₹4,65,001/yr`) |
| `run_sql` | One read-only query; the model sees the first 200 rows and the total row count. Stopped after 30 s |
| `submit_sql` | The final query and a summary; the query's output table is the answer. When the question can be read two ways, also the other reading and its query (`other_reading`, `other_sql`) |

The system prompt lists the database's tables by name only, so the agent decides which to
describe. There is no schema search: Spider's largest database has 38 tables, and no dev miss
was a wrong table. The connection can only
read: the file opens read-only, and ATTACH, writes and setting PRAGMAs are refused, so no
other database file (a held-out one) is reachable.

`submit_sql` runs the query and refuses it every time it fails (a failing query can't be the
answer), and once when it returns no rows or more than 1,000, or uses the real current date
(`'now'`, `CURRENT_DATE`, `date()` with no date: the database is a snapshot), or leaves out a
column the question names (the column check). Two more checks ask in the same way
([`sql_checks.py`](../../src/baseagent/agents/analyst/sql_checks.py)):

- **Mixed units:** the query calculates with a column that `profile_column` showed in several
  units, and names none of them, or only strips them (`REPLACE(pay, '/mo', '')`).
- **Spellings counted apart:** the query groups by a column that `profile_column` showed with
  several spellings of one value (`/detail` and `/detail/`), and never merges them.

A joined table that gives the query no column is only noted. When the result changes if that join
keeps every row, a line under the answer says how many rows there are with and without it, and in
a lesson he tells the viewer. Many such joins are filters on purpose, so the query isn't sent back.
This runs up to three more queries, and none when the submitted one took over 10 seconds.

If a check itself fails, the answer goes through and is flagged. One refusal per question in all; submitting the same query again
is accepted and flagged. Before submitting, the prompt has the agent check the result: an
entity column, every asked value, the number behind any ranking or label, and the question's
grouping keys.

The other reading never changes the answer or gets it refused. Its query is run too, so the reply
shows the number it really gives, next to the answer's.

The knowledge skills can be switched off with `use_skills=False` (the Spider v1 baseline) or
limited to some areas with `skill_areas` (Spider v2 on: `["sql"]`, so the DABStep rule-table
skills stay out).

## Lessons: a question solved on screen

Scores say how often the analyst is right; a lesson shows how he works. Say *show me a data
analyst task* to Jack: he draws a random question and hands the chat over. The analyst explains
the question and his plan, and asks for a yes. Then he works through it by himself: a card per step
with what he does and why, the code and the real result, followed by what it tells us, the easy
mistake at that point, and what comes next. At the end he submits, and the answer is checked.

There are about six seconds to read between two cards. To ask something, press *Stop*, ask, then
say *go on*. Say *one step at a time* to have him wait after every card, and *run the rest* to let
him go again.

Before the first lesson, run `make lesson-data` once (DABStep and our own scored runs, about 30 MB).
Spider questions also need its databases ([how to get them](../../evals/spider/README.md)); without
them, every question comes from DABStep, and Jack says so.

Code: [`lesson.py`](../../src/baseagent/agents/analyst/lesson.py) (`AnalystLessonAgent`),
[`lesson_prompt.py`](../../src/baseagent/agents/analyst/lesson_prompt.py),
[`lesson_sql.py`](../../src/baseagent/agents/analyst/lesson_sql.py),
[`lesson_notebook.py`](../../src/baseagent/agents/analyst/lesson_notebook.py),
[`benchmark_tasks.py`](../../src/baseagent/agents/analyst/benchmark_tasks.py),
[`lesson_guard.py`](../../src/baseagent/agents/analyst/lesson_guard.py),
[`cards.py`](../../src/baseagent/agents/analyst/cards.py), [`LessonCards.tsx`](../../web/src/components/LessonCards.tsx),
[tests](../../tests/agents/test_analyst_lesson.py). It is a subclass, so the unattended
benchmark runs keep exactly the prompt and tools they were measured with. In the chat room both are
called *Data analyst*. The one in the agent list answers questions about your files; lessons
start by asking Jack.

- **The draw** is done by code: first the benchmark, half and half, then one of its questions: all 454
  different DABStep questions and all 135 Spider ones, including those he has never got right. *Show me
  DABStep 1305* or *Spider 29* opens one by number, for looking into a mistake.
- **The check, DABStep.** Ten questions have a published answer. For the others the key is our own
  results: the leaderboard marked each answer of our seven runs right or wrong. That settles 362 of the
  other 444. On the 82 we have never got right, a repeated wrong answer is known to be wrong, and
  anything else shows as *can't be checked*. Other teams' results are never used.
- **The check, Spider.** Spider's own evaluator compares the full result of his final query with the
  expected table, as in the benchmark runs.
- **The cards.** Python: printed numbers, tables (`display(df)`) and charts. SQL: the query and the first 12
  rows of its result. A result too wide to read (more than 8 columns, or several very long lines) goes
  back to him once, to pick what matters; so does Python longer than 15 lines, SQL longer than 30, or a line
  wider than 90 characters, before it runs. Code that really failed stays on screen; a reminder from the
  harness ("one step per message") doesn't.
- **Running by itself.** After a turn, the chat asks the agent for a `follow_up()`: the next message and a
  pause. The lesson answers "next" until an answer is on screen, then "submit". It stops at the verdict, an
  error, a question, two turns without a step, or 20 turns.
- **A check isn't a verdict.** Before an answer goes in, the unattended checks can come back with a question
  (a format, a column named like the question's words). In a lesson that says plainly that nothing was handed
  in. If he stops there anyway, he is told once more to submit.
- **What is submitted has been on screen.** A SQL answer has to be the query of a step, or give the same result.
  To change his mind he shows the other query as a step, compares the two and answers again.
- **He doesn't know the answer.** The check returns only the verdict. His Python session can't open
  the repo's answer files, use the network or start programs. This stops him looking something
  up; it isn't a full sandbox. For a Spider question he has no Python and no files, only that question's
  database, read-only.
- **One submission per question.** Every lesson is saved in `runs/lessons/` as one file with the
  question, the steps, the answer, the verdict and the log. A wrong answer is traced from that file.
- **The notebook.** Under the verdict there is a download: the lesson as an `.ipynb`, right or wrong (also in
  `runs/lessons/`, under the same name). It holds the question, every step with its real result and what
  it teaches, the steps that failed, your questions and his replies, the verdict, and how the lesson was
  run. Our code builds it from the recording; the model doesn't write it. It runs from the top: a first
  cell downloads DABStep's data, or asks for the Spider database. Skills are named, never quoted.

In every chat, a skill's text goes to the model and the log but never to the browser: skills can be private.

Lessons are not benchmark results and never count as such. Three recorded ones, with their notebooks, are in
the [showcase](../../showcase/04-lessons/).

## Rule-table helpers

Tested functions are already imported in the Python session
([`rule_tables.py`](../../src/baseagent/datatools/rule_tables.py),
[tests](../../tests/datatools/test_rule_tables.py)). They match records against a table of
conditional rules (fees, prices, eligibility) where an empty field means "any value":

| Helper | What it does |
| --- | --- |
| `filter_rules(rules, **values)` | The rules whose conditions allow these values |
| `match_pairs(records, rules, fields, rule_id=, rule_cols=, record_cols=)` | Every (record, rule) pair that matches, with the rule's fields and the record's columns carried along |
| `add_monthly_metrics(records, by, amount, flag, rate_by)` | Each record's monthly volume and flagged rate for its group, the rate in percent |
| `matches`, `in_range`, `is_any` | The pieces, for one record or one condition |

They exist because the agent, writing a new matcher for every question, got a wildcard wrong
now and then. Each wrong use seen in the logs is now an error with a message the agent can
act on, never a silent wrong match: a fraction against a percent condition, two output
columns with one name, a list where a record has one value, repeated row labels.

## The checks in `submit_answer`

- **Format.** The guidelines (the text after a `Guidelines:` line) are matched to an
  answer shape: a number with at most N decimals, a comma-separated list, `name:fee`, a
  `[group: amount, ]` list sorted by amount, one letter, `X. Y`, yes/no, a name or a
  country code. These shapes cover all 38 guideline patterns in DABStep's 450 questions.
  A list may be long: only its format is checked, not its length. `Not Applicable` must be spelled exactly. For "the selected ACI ... `{card_scheme}:{fee}`",
  the part before the colon must be an ACI letter (v1 once answered `NexPay:0.20`).
- **Not Applicable.** Questioned once: are empty rule fields (meaning *any value*) counted as
  matches, and is the entity really missing? In v1 it was right 1 time in 18.
- **Evidence.** Every number and name in the answer must have appeared in a tool output
  this question. A number counts if some printed number rounds to it.
- **Summary.** At least a sentence on how the answer was found. It becomes the
  `reasoning_trace` of a leaderboard submission.

A failed check refuses the answer once, with the reason. The second try is accepted and
flagged ("Not verified: ..."), so a wrong checker can't block a question forever. The
flags go in the run log for the failure report. When the message has guidelines, the
question can only end through `submit_answer`: a plain reply gets a nudge to call it.

## Data

Datasets downloaded by make commands are linked read-only into each chat as
`datasets/<name>/`. Only the files the questions are about are linked: for DABStep, the
seven context files, never the task files with answers. The Python session isn't
sandboxed, so code could still find the repo's `data/` folder on purpose. That could
only affect the 10 dev questions; the 450 scored answers aren't on disk.

## How well it does

On DABStep's 450 scored questions: 51.1% with tools and checks alone; 78.7% and 80.0% in
the two runs of the fifth version, with the same result in both runs on 434 of the 450
questions. How it got there, and what it still gets wrong, is in
[`showcase/02-dabstep/`](../../showcase/02-dabstep/).
