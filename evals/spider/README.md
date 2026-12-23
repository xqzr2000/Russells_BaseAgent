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
  reads held-out trajectories before the final write-up. **Spent on 2026-12-21**: the final runs are
  done, their logs have been read, and a new score on these questions would not be a held-out
  score. Results: [`showcase/03-spider/`](../../showcase/03-spider/).

## Rules

- The agent gets the databases (read-only) and the schema and knowledge documents only. No
  path to the gold results, and no Python at baseline (`run_python` runs on the host and could
  open any file).
- The 24 gold SQL queries are not used anywhere, including our own prompt-writing.
- `external_knowledge` is given with its question, as in the benchmark.
- Every measured round: a prediction written first, four dev runs, a paired comparison by
  question (see Rounds).
- Reported as "Spider 2.0-Lite, SQLite subset (135), local official evaluator". No leaderboard
  submission.

## Running

```bash
make spider-run SPLIT=dev TAG=v1                  # 45 dev questions, then scored
make spider-run SPLIT=held_out TAG=v1             # 90 held-out questions (totals only)
make spider-run RUN=runs/spider/<folder>          # continue a stopped run, or score it again
make spider-run SPLIT=dev TAG=sol1 MODEL=gpt-6.2-sol   # another model (priced in evals/pricing.py)
```

`run.py` gives each question a fresh data analyst with the SQL tool set (`describe_table`,
`profile_column`, `run_sql`, `submit_sql`; see [the analyst](../../docs/agents/analyst.md)) on
its database, and the knowledge skills of the `sql` area only (since v2; v1 ran with skills
off). A run refuses to start when that area isn't checked out (`git submodule update --init
knowledge`), because the agent would otherwise run without it silently. The message is the question plus its external-knowledge document.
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

## Rounds

A round is one version run four times on dev with nothing changed between the runs. Two runs
weren't enough: in v1, 7 of 45 dev questions flipped between two identical runs, about as
many as a fix moves. So rounds are compared question by question, on each question's pass rate
(right in 0 to 4 of the 4 runs).

```bash
make spider-round TAG=v2          # check, 4 dev runs (v2a..v2d), report, bundle pushed for review
make spider-compare A=v1 B=v2     # pass rate per question, and whether the mean moved beyond noise
make spider-traj ROUND=v2         # the trajectory report alone (runs/spider/trajectories-v2.md)
make spider-bundle TAG=v1         # bundle a round that was run by hand (v1, v1r, v1c, v1d)
make spider-health ROUND=v2       # did our own tools work? all logs, one page
```

A round's runs are the finished, full dev runs tagged with its name plus at most one letter
(round `v1` is v1, v1r, v1c, v1d; round `v2` is v2a..v2d). `rounds.py check` runs first: a clean
tree, `knowledge/` at its pinned commit, and the data lock.

**The trajectory report** (`trajectories.py`) shows each run's score and cost, the pass rate of every
question (steady misses first, then flips), tool use, and for every question not right in all
runs: the question, the gold table(s) with the columns the evaluator checks, and per run the
verdict, tables described, failing queries, refusals, the submitted SQL, our table and the
agent's summary. It starts with the health summary. It refuses held-out runs until the set is
spent. It shows gold *tables* only; the gold SQL is never read.

**The health summary** (`health.py`) reads *every* log, because the report above leaves out the
questions that went well. It separates our side (a server or tool failure, the read-only guard, a
broken check, a second refusal, no answer) from the model's own errors (failing or slow
queries), says what each `submit_sql` check did, and counts the skills opened. If its first line says
LOOK FIRST, fix or explain that before reading the score. It works on held-out runs too: until
the set is spent it prints counts only, with no question, query, or right or wrong.

**The noise threshold** (`spider-compare`): each question counts as a coin with its round's
pass rate, so a round's mean score varies by `sum p(1-p) / (runs - 1)`. Up to Spider v4 this
divided by `runs`, which made the threshold about 13% too small with four runs and 29% with two;
no reading changed. With a single run the noise is unknown, and it says so. A change in the mean is
beyond noise when it is more than twice the standard error of the difference. The questions
that moved, and a Wilcoxon test on their pass-rate changes, are printed with it.

**Getting a round to review.** `spider-bundle` copies the round into a separate clone of the
skills repo, `../jack-knows-it-all` (never BaseAgent's `knowledge/` submodule: that would move
the skills commit a run records), as `eval-runs/spider/<round>/` on a branch
`runs/spider-<round>`, and pushes it; merge it like a PR. It holds the trajectory report,
`round.json`, each run's small files and submitted tables (one over 1 MB is left out) and the
logs of the questions not right in every run, without the model's encrypted reasoning (a third of
a log, and unreadable). No databases.

**Held-out runs** stay out until the set is spent. That is recorded in
[`held_out.json`](held_out.json), a committed file, so opening held-out is a reviewed decision
and not a flag on a command. Then the same commands take `SPLIT=held_out`:

```bash
make spider-health ROUND=final SPLIT=held_out                 # allowed before too: counts only
make spider-compare A=v1 B=final SPLIT=held_out               # allowed before too: totals only
make spider-bundle TAG=final SPLIT=held_out                   # -> eval-runs/spider/final-held-out/
make spider-bundle TAG=fix SPLIT=held_out PARTIAL=1           # a rerun of some questions only
```

### Through the SQLite MCP server (`MCP=1`)

```bash
make spider-round TAG=mcp MCP=1   # the MCP round: mcpa..mcpd, tools through the MCP server
make spider-compare A=v4 B=mcp    # should be within noise: the agent sees the same text
```

With `--mcp` (`MCP=1`), each question starts the SQLite MCP server (`python -m
baseagent.mcp_servers.sqlite --db ...`) as a child process over stdio, and the analyst's tools
call it through `McpDatabase` (`analyst/sql_mcp.py`). The server owns the read-only connection
(authorizer, `query_only`, the per-query deadline); the harness keeps its policy client-side
(`submit_sql`'s refusals, the column check, the agent's state). Tool outputs are rebuilt from
the server's JSON, so the agent sees the same text as without MCP
(`tests/agents/test_analyst_sql_mcp.py` checks every tool both ways). `run.json` records
`sql_backend`; the scorer still re-runs the submitted SQL directly for the CSV it scores.

### Pushing a round

The Codespace's own token (`GITHUB_TOKEN`) may only *read* jack-knows-it-all
(`.devcontainer/devcontainer.json`). Codespaces made after the change to `write` ask for write
access when they are created. In an older Codespace, if the push is refused, sign in once with
your own account and push without the Codespace's token:

```bash
git clone https://github.com/xqzr2000/jack-knows-it-all ../jack-knows-it-all   # once
env -u GITHUB_TOKEN gh auth login                # once per Codespace (gh ignores its store while GITHUB_TOKEN is set)
env -u GITHUB_TOKEN gh auth setup-git            # git then asks gh for github.com credentials
env -u GITHUB_TOKEN make spider-bundle TAG=v1    # bundle and push
```
