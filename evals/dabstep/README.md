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
```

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
