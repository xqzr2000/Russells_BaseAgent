# Showcase

How this agent was built, one task at a time. Each task is a real piece of data-science
work given to Jack in the chat room. Each failure on it became a change to the harness,
a skill or an eval check, never a one-off patch for one dataset.

Pick a task you're interested in and open its folder:

| # | Task | What it shows | Status |
| --- | --- | --- | --- |
| 01 | [Card classifier](01-card-cnn/): a small CNN on a Kaggle image dataset, trained on a Colab T4 | Building the harness: dataset probe, smoke run before the GPU, skills, a grader | closed 2026-12-05 |
| 02 | [DABStep benchmark](02-dabstep/): 450 data-analysis questions, 51.1% → 79.3% (mean of two runs) over five versions | Improving an agent in a way that can be measured: failure analysis, skills, tested tools, repeat runs, predictions written before each run | closed 2026-12-13 |
| 03 | [Spider 2.0-Lite](03-spider/), SQLite part: 135 text-to-SQL questions over 30 databases | Testing on data the agent never saw: dev 78% → 89%, not shown to carry over to 19 new databases (59% → 57% as scored, 62% after rerunning one crashed database) | closed 2026-12-23 |
| 04 | [Lessons](04-lessons/): the data analyst solves random benchmark questions on video, one step at a time | How he works, next to the scores that say how often he is right: three questions as drawn, one wrong, one stopped, one right | recorded 2026-12-24 |
| | Lab judgment: questions about laboratory data | What Russell's own judgment adds: the analyst without and with skills written from it, with some questions held back | planned, next |
| — | DABStep, new version | Our newest data analyst on unseen questions, then improvement rounds | planned, when released |

## In each task folder

| File | What's in it |
| --- | --- |
| `README.md` | The task in brief, the final run's results and a screen recording of it |
| `TASK.md` | The task as given: data, goal, metric, constraints, and why this task |
| `HARNESS.md` | What we built so the agent could do it: tools, guards, prompts, skills (named, not quoted) and evals, each with the failure it answered and its PR |
| `RESULTS.md` | Each run's scores with their uncertainty, what went wrong, what changed, and what's still open |
| `deliverables/` | What Jack returned in the final run, unchanged: the executed notebook and its output files (task 01) |
| `DABStep_Walkthrough.ipynb`, `traces/`, `figures/` | Task 02: a notebook that walks through the whole task with real questions, excerpts of the agent's logs, and the charts |
| `assets/` | 04: the video, and each finished lesson as a notebook that can be rerun |
| `scores-dev.csv`, `scores-held-out.csv`, `figures/` | Task 03: right or wrong for every question in every run, and the script that computes the page's numbers and chart from them |

[`BUILD_LOG.md`](BUILD_LOG.md) is the dated history of the whole project and links each
task. [A reflection](../docs/review-and-reflection-20261223.md) looks back over the first three tasks, with a dated prediction
for DABStep's next version.

## Earlier work this builds on

Before BaseAgent, Russell worked through the three CMU 11-768 (*Agents*) assignments as
independent, non-credit reproductions. Two of them feed this showcase directly:

- [Assignment 1](https://github.com/xqzr2000/cmu-11-768-assignment-1): the agent harness. BaseAgent's ReAct core was carried over and
  generalized from it.
- [Assignment 2](https://github.com/xqzr2000/cmu-11-768-assignment-2): evaluating an agent's work. Task 02 reuses its method (measure the
  repeat-run spread, decide with code what code can decide, check the checker), and
  [`02-dabstep/RESULTS.md`](02-dabstep/RESULTS.md) compares the two.

## Who did what

Russell chooses the tasks, makes the design decisions, tests every change in the chat
room, reviews and merges every PR. Coding agents (Claude and Codex) write most of the
code; Claude also reviews the runs. Jack's model is never fine-tuned: he improves only
through changes to BaseAgent and through skills.

The skills themselves live in a private repo. These folders name them and say what they
changed, without reproducing them.
