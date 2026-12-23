# Task 03: Spider 2.0-Lite, a SQL analyst tested on databases it never saw

**Closed 2026-12-23 after four versions, an MCP round and a final held-out test.**

[Spider 2.0-Lite](https://github.com/xlang-ai/Spider2) asks questions about real databases,
each answered with one SQL query. Jack's data analyst worked on the SQLite part: 135 questions
over 30 databases, scored on our machine with the benchmark's own evaluator. Before the first
run we split it by database: **45 dev questions** to learn from, and **90 held-out questions**
on 19 other databases, to be run only at the start and at the end.

## The result

![Dev went from 78.3% to 89.4%; held-out from 59.4% to 56.7% as scored, 62.2% after the crash rerun](figures/dev-vs-held-out.png)

| | v1, baseline | v4, final | Difference | Noise |
| --- | --- | --- | --- | --- |
| Dev, of 45 (4 runs each) | 35.25 | 40.25 | **+5.0** | ±2.2 |
| **Held-out, of 90, as scored** (2 runs each) | 53.5 | 51.0 | **−2.5** | ±5.0 |
| Held-out, after rerunning one crashed database | 53.5 | 56.0 | **+2.5** | ±5.0 |

**The agent got better on the databases we worked on. We could not show that it got better on
new ones.** That is what the held-out set was for, and the reason to build one: with the dev
score alone, this page would claim eleven points.

- **A crash of our own cost the final run a database.** A check we had added in v4 failed on a
  database with a broken view, and blocked all 8 of its questions in both runs. We report the
  score with the crash first. The rerun of those 8 followed rules written before it.
- **A general habit carried over; a rule learned from one database did not.** Reading the logs
  of all 26 held-out questions that moved: five of the 15 gains come from better-shaped answers
  (the ID, the count behind a ratio). One loss comes from following our own skill on which date
  to count by, which was right on the dev database it was written from.
- **The same tools behind an MCP server gave the same score** (40.25 and 40.25), with no server
  failure in 180 answers. The SQL tools can now be reused outside this agent.
- **A model 13 times the price did no better** on dev: GPT-6.2 Sol 39.0, GPT-6 Luna 40.25, on a
  harness tuned with Luna.

All the runs together cost about $5.40 in model tokens, $2.48 of it for the two Sol runs.

## More on this task

| File | What's in it |
| --- | --- |
| [`TASK.md`](TASK.md) | The benchmark, why this task, the split, and the rules we kept |
| [`HARNESS.md`](HARNESS.md) | What we built so the agent could do it, each change with the failure it answered and its PR |
| [`RESULTS.md`](RESULTS.md) | Every run, the predictions scored, the crash, why the held-out answers moved, what the evidence does not show, and what I learned |
| [`scores-dev.csv`](scores-dev.csv), [`scores-held-out.csv`](scores-held-out.csv) | Right or wrong for every question in every run. The 8 rerun questions have their own columns |
| [`figures/make.py`](figures/make.py) | Computes every score, difference and noise level here from those two files, and draws the chart |

The code is in [`evals/spider/`](../../evals/spider/) (split, runner, trajectory report, round
comparison), [`src/baseagent/agents/analyst/`](../../src/baseagent/agents/analyst/) (the agent)
and [`src/baseagent/mcp_servers/`](../../src/baseagent/mcp_servers/) (the SQLite MCP server).
