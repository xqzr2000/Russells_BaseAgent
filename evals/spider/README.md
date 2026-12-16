# Spider 2.0-Lite, SQLite part (eval case 3)

Text-to-SQL over real databases: the 135 SQLite examples (`local001` …) of
[Spider 2.0-Lite](https://github.com/xlang-ai/Spider2), over 30 databases, scored locally with
the benchmark's own `evaluation_suite/evaluate.py`. The aim is the same as DABStep's: a better
agent, not a score. This time a held-out set checks whether the improvements carry over to
databases the agent never saw.

## Data

The benchmark lives in a clone of Spider2 next to this repo (`../Spider2`, or set
`SPIDER2_DIR`), never inside it, because its `evaluation_suite/gold/` holds every answer.

```bash
git clone https://github.com/xlang-ai/Spider2.git ../Spider2   # then check out the locked commit
# download the SQLite zip (link in ../Spider2/spider2-lite/README.md) and unzip the .sqlite files into
# ../Spider2/spider2-lite/resource/databases/spider2-localdb/
make spider-lock ZIP=path/to/local_sqlite.zip   # first time: writes data.lock.json (commit it)
make spider-check                                # every later time: the data matches the lock
```

## The split

`split.json` was made once, before any run, by a rule fixed in advance: the 30 databases in a
random order (seed 20261214) join **dev** while dev has at most 45 questions; the rest are
**held out**. Result: 45 dev questions over 11 databases, 90 held-out questions over 19.

- Dev: iterate freely: read trajectories, fix tools and skills.
- Held-out: run at the baseline and at the end, twice each. Reports show totals only; nobody
  reads held-out trajectories before the final write-up.

## Rules

- The agent gets the databases (read-only) and the schema and knowledge documents only. No
  path to the gold results, and no Python at baseline (`run_python` runs on the host and could
  open any file).
- The 24 gold SQL queries are not used anywhere, including our own prompt-writing.
- `external_knowledge` is given with its question, as in the benchmark.
- Every measured round: a prediction written first, two runs, a paired comparison.
- Reported as "Spider 2.0-Lite, SQLite subset (135), local official evaluator". No leaderboard
  submission.

## Running

```bash
make spider-run SPLIT=dev TAG=v1                  # 45 dev questions, then scored
make spider-run SPLIT=held_out TAG=v1             # 90 held-out questions (totals only)
make spider-run RUN=runs/spider/<folder>          # continue a stopped run, or score it again
```

`run.py` gives each question a fresh data analyst with the SQL tool set (`describe_table`,
`run_sql`, `submit_sql`; see [the analyst](../../docs/agents/analyst.md)) on its database, and
the knowledge skills off. The message is the question plus its external-knowledge document.
Settings as for DABStep: GPT-6 Luna, 30 steps, 10 minutes per question, 3 at a time, a $5 spend
cap; a query is stopped after 30 s and the agent sees at most 200 rows of a result.

A run refuses to start when the data differs from `data.lock.json` (`--unlocked` to try the
runner before the lock exists; recorded in `run.json`, not for measured runs), and a stopped
run refuses to continue when the code, skills, data or the agent's prompt, tools or settings
changed (`evals/manifest.py`).

In `runs/spider/<tag>-<split>-<time>/`: `run.json`, `results.jsonl` (per question: SQL,
summary, rows, flags, refusals, steps, cost), `logs/`, `sql/<id>.sql`, `exec_result/<id>.csv`,
`scores.jsonl` and `summary.json`.

**Scoring** is Spider2's own `evaluation_suite/evaluate.py`, in `--mode exec_result`: the runner
runs each submitted query again for its full result (the way the evaluator reads a query,
`pd.read_sql_query`) and the evaluator compares the CSVs with the gold tables. Not `--mode sql`,
because that mode looks for the databases in `resource/databases/` while the README puts them
in `spider2-localdb/`. The evaluator imports BigQuery at the top, which the SQLite part never
uses; the runner gives it a stub module so the BaseAgent environment needs no Google packages.
A question without an answer has no CSV and scores 0.
