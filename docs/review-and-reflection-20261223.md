# Reflection after three tasks

*2026-12-23. "We" is Russell and the coding agents he works with; the decisions are his.*

A pause between tasks: what the first three have shown, what we take from other people's agents,
and what we expect next, written down before we can know.

## What we've shown so far

| Task | What it shows | What it doesn't show |
| --- | --- | --- |
| [01 Card classifier](../showcase/01-card-cnn/) | The agent can deliver a finished piece of work once the harness checks each stage | A more accurate model: accuracy moved within its noise |
| [02 DABStep](../showcase/02-dabstep/) | We can improve an agent and measure it: 51% → 79% | That it holds on new questions. Every run used the same 450 |
| [03 Spider 2.0-Lite](../showcase/03-spider/) | We can test whether a gain is real: 78% → 89% on dev, not shown on new databases | That there was no gain there. A small one would look the same |

We can build, we can improve, and we can now tell when an improvement isn't proven.

## Ideas from other agents

We read how other data agents work and asked one question of each idea: does it fix a failure we
have actually seen?

| Idea | From | Decision |
| --- | --- | --- |
| A strong model writes tested helpers, a small one uses them | [NVIDIA Data Explorer](https://huggingface.co/blog/nvidia/nemo-agent-toolkit-data-explorer-dabstep-1st-place) | We already do this |
| Describe the data files before planning | [Google DS-STAR](https://research.google/blog/ds-star-a-state-of-the-art-versatile-data-science-agent/) | We already do this |
| Compare several answers and look into the ones that disagree, with no answer key | NVIDIA, for similar questions; we would ask the same question more than once | **Test**, with DABStep's next version |
| A second model judges whether the plan is good enough | DS-STAR | **Test after that.** It could catch misread questions, but a check can also turn a right answer wrong, as ours did on Spider |
| Many cooperating agents and long-term memory | [DataAgent](https://arxiv.org/pdf/2609.24137) | Skip: no failure of ours needs it |

We read methods only. For any benchmark we still plan to run, we don't read other teams' helper
code, prompts or answers.

## DABStep's next version: the plan and the prediction

DABStep never had a held-out set, so its next version is the test it is missing. v5 is frozen
at its commit for it.

- **The comparison:** v1, v5 with its skills off, and v5, twice each, all on the new questions. v5
  against v1 says whether the development worked. The run in the middle separates the harness from
  the skills. The old 51% and 79% are not the yardstick, because the questions will be different.
- **Russell's prediction, 2026-12-23:** v5 scores below 79%, and beats v1 by 15 points. On the old
  questions the gap was 28.

*Changed later the same day: v5 isn't frozen. The analyst keeps being developed, and the next version is
run with our newest one ([roadmap](roadmap.md)). The plan and the prediction above stay as written, for v5.*

## What we'd change about a held-out test

Our Spider split gave 45 questions to learn from and 90 to test on. We would turn that round and
repeat the test runs more often. By our own noise estimate, 60 held-out questions run four times
measure a difference to about ±4.8 points, and the 90 we ran twice to ±5.6. So it would have been a
sharper test, though on fewer databases, and it would have left 30 more questions to learn from.
The rule that went wrong on Spider had come from a single database.

## Taken to Kaggle

1. Lock a holdout from the training data before the first model, and use it once.
2. Fix the cross-validation split in advance, with one idea per experiment.
3. Predict before each submission, and count every submission as a look at the test set.
