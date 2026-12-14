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

Coming next: the runner (`run.py`) with `describe_table`, `run_sql` and `submit_sql`, on
`evals/manifest.py` like the DABStep runner.
