# Eval case 2: DABStep

[DABStep](https://huggingface.co/datasets/adyen/DABstep) (Data Agent Benchmark for
Multi-step Reasoning, Adyen and Hugging Face) is 450 data-analysis questions about one
payments business. Seven context files hold the data: a 23.6 MB payments table, a fees file, a
manual, merchant data and three small lookups. Each question asks for a short factual answer
in a stated format, for example "just the country code" or "a number rounded to 14 decimals".
The questions are marked easy or hard.

Only the 10 questions in the `dev` split have published answers. The other 450 are scored by
the [leaderboard](https://huggingface.co/spaces/adyen/DABstep), which publishes each
submission's per-question results.

## Commands

```bash
make dabstep-data                              # tasks + context files into data/dabstep/ (about 25 MB, no key)
make eval-dabstep ANSWERS=path/answers.jsonl   # score on the 10 dev questions
make dabstep-check ANSWERS=path/answers.jsonl  # would the leaderboard accept this file?
make dabstep-scores ORG=Russell AGENT=Jack-v1  # after submitting: that submission's per-question results
make dabstep-traj RUNS="runs/dabstep/<a> runs/dabstep/<b>" SCORES="..."  # what the analyst did, step by step
```

## Running the analyst over the benchmark

```bash
make dabstep-run                          # the 10 dev questions, scored at the end
make dabstep-run SPLIT=default TAG=v1     # all 450 (3 at a time; about 1-1.5 hours, about $1.40)
make dabstep-run TASKS=5,2697             # chosen dev questions
make dabstep-run RUN=runs/dabstep/<run>   # continue a stopped run
```

Each question gets a fresh data analyst (`AnalystAgent`) with its own Python session.
Results go to `runs/dabstep/<tag>-<split>-<time>/` (not committed) as they finish:
`run.json` (model, git commit, data revision), `results.jsonl` (answer, summary,
status, flags, steps, tokens, cost, seconds per question), `logs/` (each agent's full
log), and at the end `summary.json` and `answers.jsonl`, the leaderboard file.

- **Status:** `answered`, or `no_answer` after a step limit (30), a time limit (10 min) or
  an error that came back on its one retry. An unanswered question goes in the
  leaderboard file as an empty answer: scored wrong, and honest that the agent gave up.
- **Spend cap:** `CAP=5` dollars by default. Cost is computed from each question's tokens
  at GPT-6 Luna's list price ($0.10 / $0.01 cached / $0.50 output per 1M tokens). No new
  question starts once the total reaches the cap.
- **Stops:** the cap, Ctrl+C or a Codespace restart. Rerun with `RUN=` and the finished
  questions are skipped.
- **Overnight:** start it in a terminal (one line per finished question keeps the
  Codespace from timing out), keep the browser tab open and the Mac awake
  (`caffeinate -i`, plugged in, lid open).

## Regression check between submissions

For the questions an earlier submission got right, our answer is known to be right. Rerun
a sample of them with the new harness and compare:

```bash
make dabstep-regress SCORES=runs/dabstep/scores/data/task_scores/v1__xqzr2000-Jack-v1__10-12-2026.jsonl
# 40 questions by default (N=...), about 10 minutes and $0.15; TASKS=1274,1275 picks them yourself
```

It prints every changed answer and the share kept. A changed answer is a regression (or,
rarely, a rounding difference). It can't tell whether a wrong answer became right: only
the leaderboard can.

## Trajectory report

A run's summaries are the agent's own account; its logs are what it did. Read them every
round, after the scores arrive:

```bash
D=runs/dabstep/scores/data/task_scores
make dabstep-traj RUNS="runs/dabstep/<previous run> runs/dabstep/<new run>" \
  SCORES="$D/v1__xqzr2000-Jack-v3__12-12-2026.jsonl $D/v1__xqzr2000-Jack-v4__<date>.jsonl"
```

It writes `trajectories.md` into the newer run's folder (and prints it):

- steps, tool calls and skills loaded per run;
- every `submit_answer` refusal, with the refused answer, the final answer and which was right.
  **A right answer refused and then changed is a harness bug.** That is how the v3 review found
  the length check that turned right 400-ID lists into wrong ones;
- on rule-table questions, how many used the tested matching helpers, how many used
  `add_monthly_metrics` (counted on its own: it matches nothing), how many wrote their own
  matcher, and how many filtered the rule table by hand, with no matching helper or alongside
  one ("mixed", listed by question);
- the questions that flipped between the two runs, side by side: where to read logs first.

"Right" comes only from our own score files. Scores are optional; without them the refusals
are listed but not judged.

An answers file is the leaderboard's format, one JSON line per question:
`{"task_id": "5", "agent_answer": "NL", "reasoning_trace": "..."}` (`reasoning_trace` is
optional).

**`dabstep-data`** downloads at the revision pinned in `data.lock.json` and checks each
file's SHA-256 against the lock. The first download, with no lock yet, takes the newest
revision and writes the lock: commit it, so every later download is the same data.
`--update` (run the script directly) moves the lock. It also compares `official_scorer.py`
with the Space's current scorer and warns if they differ.

**`eval-dabstep`** prints each dev question as PASS, FAIL or MISS (no answer), then the score
by level with a 95% Wilson interval. With 10 questions, one question is 10 points, so dev is
for catching breakage, not for measuring progress.

**`dabstep-check`** refuses what the leaderboard refuses: columns other than `task_id`,
`agent_answer` and `reasoning_trace`, blanks (null), values that aren't text, and any of
the 450 questions without an answer. It also refuses duplicate and unknown ids. It warns
about blank or very long answers.

**`dabstep-scores`** downloads one file: the per-question results of the submission named
by `ORG` and `AGENT`. It prints the score by level with 95% intervals. The file goes in
`runs/dabstep/scores/`.

## Rules

- **Only our own results.** The dataset's `task_scores` folder has every submission's
  per-question results, so other agents' correct answers are public. We never use them as
  an answer key: that would make our score meaningless. `dabstep-scores` downloads only the
  file named after our submission.
- **The official scorer, unchanged.** `official_scorer.py` is the leaderboard's
  `question_scorer` (CC BY 4.0, credited in the file), so local and leaderboard scores
  agree. Its own test cases pass on our copy.
- **One submission per name.** The leaderboard accepts each organisation and agent name
  pair once, and only with all 450 answers. Each measured version gets its own agent name
  (`Jack-v1`, `Jack-v2`, ...).

## Results

Five versions and seven full runs, December 10–13, 2026: 230 of 450 (51.1%) for the baseline,
354 and 360 (78.7% and 80.0%) for the two runs of v5. The write-up, with the noise level and
the prediction scored, is in [`showcase/02-dabstep/`](../../showcase/02-dabstep/).

**Run every version twice.** The same commit run twice changed the result of 42 of 450
questions (v4) and of 16 (v5). Compare pair against pair (mean, right in both runs, questions
that changed), not one total against another:

```bash
make dabstep-run SPLIT=default TAG=v6     # then submit and fetch the scores
make dabstep-run SPLIT=default TAG=v6r    # the same commit; the runner records it
```
