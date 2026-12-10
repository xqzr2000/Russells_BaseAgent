# Data analyst

The data analyst answers one precise question about data files with a short, exact answer
in the format the question asks for, plus a sentence or two on how it got there. It is
built for benchmark questions (DABStep first) and to run unattended, so it is lean on
tokens. It doesn't record a notebook. The data scientist does notebooks; the analyst
does answers.

Code: [`src/baseagent/agents/analyst/`](../../src/baseagent/agents/analyst/).
Tests: [`tests/agents/test_analyst.py`](../../tests/agents/test_analyst.py).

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
| `submit_answer` | The answer and a summary; ends the question |

## The checks in `submit_answer`

- **Format.** The guidelines (the text after a `Guidelines:` line) are matched to an
  answer shape: a number with at most N decimals, a comma-separated list, `name:fee`, a
  `[group: amount, ]` list sorted by amount, one letter, `X. Y`, yes/no, a name or a
  country code. These shapes cover all 38 guideline patterns in DABStep's 450 questions.
  `Not Applicable` must be spelled exactly. For "the selected ACI ... `{card_scheme}:{fee}`",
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
