# Task 03: Spider 2.0-Lite, SQLite part

## The task

- **Benchmark:** [Spider 2.0-Lite](https://github.com/xlang-ai/Spider2), text-to-SQL questions
  over real databases. We use its SQLite part: **135 questions over 30 databases** (shops,
  sport, film, traffic collisions, banking), pinned at commit `cafb867`.
- **Question:** plain English, sometimes with a document that defines a term or a formula (13 of
  the 135).
- **Answer:** one SQL query. Its output table is compared with the benchmark's result tables:
  numbers within 0.01, on the columns the benchmark says matter, right or wrong.
- **Scoring:** the benchmark's own `evaluate.py`, run locally. Reported as "Spider 2.0-Lite,
  SQLite subset (135), local official evaluator"; it is not a leaderboard score.
- **How it is run:** the analyst answers every question unattended, three at a time, with at
  most 30 steps and 10 minutes each. It sees the table names and opens the rest itself.

## Why this task

[DABStep](../02-dabstep/) left one question open: all seven runs used the same 450 questions, so
it could not show whether the improvements hold on data the agent has not met. Here every answer
is public, so we could make a held-out set of our own and find out.

## The split

Made once, by a rule fixed before any run ([`split.json`](../../evals/spider/split.json)): the 30
databases in a random order join **dev** while dev has at most 45 questions, and the rest are
**held out**. That gives 45 questions on 11 databases, and 90 on 19. It splits by database, not
by question, so nothing learned about a dev database can help on a held-out one.

## The rules we kept

- **Held-out is run at the start and at the end, twice each.** Until the final comparison was
  recorded, only its totals were looked at: no log, query or answer table.
- **The benchmark's 24 gold SQL queries were never read**, by the agent or by us. Dev mistakes
  were diagnosed from the result tables.
- **The agent can't reach the answers.** Its database connection is read-only and can't open
  another file, and it has no Python.
- **Skills hold general SQL habits**, nothing about one database or question.
- **A round is four runs of the same code**, compared question by question.
- **Predict before the run, with numbers**, and score the prediction afterwards.
- **An end point fixed in advance:** at most v4, then the MCP round, then held-out.

One rule was broken, on purpose and in writing: "no rerun on held-out". See
[the crash](RESULTS.md#the-crash) for why, and for the rules the rerun followed.

## Who ran it

Russell chose the task, made the design decisions, ran every run in a Codespace, and reviewed and
merged every pull request. Claude wrote most of the code as pull requests, analysed the logs, and
drafted the write-up. The agent under test is Jack's data analyst: GPT-6 Luna inside the BaseAgent
harness. Its model is never fine-tuned.
