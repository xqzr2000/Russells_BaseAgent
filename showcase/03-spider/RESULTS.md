# Task 03: results

Status: **closed 2026-12-23.** Four versions and an MCP round on dev, a baseline and a final test on
held-out. Every score, difference and noise level below is computed by
[`figures/make.py`](figures/make.py) from the two score files.

## Dev: 45 questions, 11 databases

| Version | What changed | Runs | Mean | Rate |
| --- | --- | --- | --- | --- |
| v1 (Dec 16) | Baseline: SQL tools, no skills | 35, 34, 37, 35 | 35.25 | 78.3% |
| v2 (Dec 17) | Three SQL skills, `profile_column`, the date guard, an answer checklist | 38, 38, 36, 37 | 37.25 | 82.8% |
| v3 (Dec 19) | Two v2 instructions narrowed | 41, 40, 40, 39 | 40.0 | 88.9% |
| **v4 (Dec 19), frozen** | A wider skill description, the column check | 42, 40, 39, 40 | **40.25** | 89.4% |
| MCP round (Dec 21) | v4's tools behind an MCP server | 43, 39, 40, 39 | 40.25 | 89.4% |
| v4 with GPT-6.2 Sol (Dec 19) | Another model, 13 times the price | 40, 38 | 39.0 | 86.7% |

| | Difference | Noise | Reading |
| --- | --- | --- | --- |
| v1 → v2 | +2.0 | ±2.5 | Not shown |
| v2 → v3 | +2.75 | ±2.3 | Beyond noise |
| v3 → v4 | +0.25 | ±2.0 | Not shown; the prediction said this round couldn't show one |
| **v1 → v4** | **+5.0** | ±2.2 | **Beyond noise** |
| v4 → MCP | 0.0 | ±1.9 | The refactor holds |
| Luna → Sol, on v4 | −1.25 | ±2.0 | Not shown either way |

**How the noise is measured.** Each question is a coin with its own pass rate, so identical runs
give a range of scores. A difference counts when it is more than twice its standard error. During
the rounds our tool divided by the number of runs; these pages divide by one less, which is right
for so few runs and a little stricter. No reading changed.

## Held-out: 90 questions, 19 new databases

| | v1 | v4 | Difference | Noise | Questions better / worse |
| --- | --- | --- | --- | --- | --- |
| **As scored (the headline)** | 55, 52 (53.5) | 54, 48 (**51.0**) | **−2.5** | ±5.0 | 14 / 15 |
| After rerunning the crashed database | 55, 52 (53.5) | 59, 53 (**56.0**) | **+2.5** | ±5.0 | 15 / 11 |
| The 82 questions the crash didn't touch | 51, 48 (49.5) | 54, 48 (51.0) | +1.5 | ±5.0 | 14 / 11 |

**The dev gain is not shown to carry over.** All three differences are inside the noise.

- The gain on dev, at the same rate, would be +10 here. After the rerun we got +2.5, and the gap
  between the two is itself just beyond the noise (7.5 against ±6.7). So if something carried over,
  it is smaller than what we saw on dev.
- A small real gain can't be told apart from none with two runs a side. The rule was fixed before
  the runs: no extra runs to push it over the line.
- By the reading we wrote down in advance, the as-scored result means "the dev gain was mostly
  fitting dev", and the rerun result means "not shown either way". Both are here.

## The crash

v4's column check reads the columns of every table and view. One held-out database has a view that
no longer runs, so the check failed there, and each failure refused the answer. All 8 questions on it
ended at the step limit with no answer, in both runs. v1 had 4 of the 8 right each time.

It was our bug, in a check that had not fired once on dev, and no dev database has a broken view.

The rule was "no rerun on held-out". It was meant to stop us from tuning on held-out or trying again
for a better score, and it had not foreseen a crash. So we made one dated exception, with its own
rules and prediction written before the rerun:

1. Fix only the crash. Nothing else in the agent changes.
2. Rerun only those 8 questions, once for each final run.
3. Report the score with the crash first.
4. Stop there, whatever the numbers say.

The rerun gave 5 of 8 both times (predicted 3 to 6). Held-out has not been run since.

## Why the held-out answers moved

After the final comparison was recorded, we read the logs of all 26 questions whose result changed
between v1 and v4 (with the 8 rerun questions): 15 better, 11 worse.

| 15 better | |
| --- | --- |
| **Better-shaped answer:** the ID, the count behind a ratio, one row per division, one overall percentage | 5 |
| One v1 run slipped: home and away goals not added together, the wrong table, players left out, no answer attempted | 4 |
| An open question, which one v4 run read the scorer's way | 4 |
| Kept to the months asked for; a forecast following its document | 2 |

| 11 worse | |
| --- | --- |
| **Caused by our changes:** one by a skill, one by the column check | 2 |
| Right values, written another way than the benchmark's table (a date format, a label) | 2 |
| More rows than asked | 2 |
| An open question, on which identical runs disagree | 3 |
| A misread term; a date and a distinct count | 2 |

- **What carried over is general.** Naming each entity, and showing the number behind a ratio,
  helps on any database. v4 opened the skill about it on almost every question, so this is
  consistent with the skill working; the runs can't prove it.
- **What didn't carry over came from one database.** On dev, delivered orders are counted in the
  month of delivery, and a skill says to count an event in its own month. On a held-out delivery
  company, finished orders are counted by the month they were *created*. The agent followed the
  skill and lost the question (local210). Both readings are reasonable; the rule was too sure.
- **We left that rule as it is.** Changing it now would be tuning on held-out.
- **The scorer reads text strictly.** On three questions (local015, 157, 220) some of the zeros had
  the right numbers with another label or date format. Counting those as right for both versions
  would give +4.0, still inside the noise. That count was made after the fact, so it is a note, not
  a score.

## The predictions, scored

Each round had a prediction with numbers, written before its runs.

| Round | Predicted | Result | |
| --- | --- | --- | --- |
| v1, dev | 14–22 of 45 | 35.25 | miss: the baseline was far better than we thought |
| v2 | 39–43 | 37.25 | miss: the fixes hit their targets, and two side effects took back about 9 answers |
| v3 | 38.5–41.5 | 40.0 | hit |
| v4 | 40.5–42.0 | 40.25 | miss, just below. Both target questions fixed, but by the skill and not by the check |
| Sol | 40–43 | 39.0 | miss |
| MCP | 38.5–42.0, 0 server failures | 40.25, 0 failures | hit |
| **Final held-out** | **55–63 of 90** | **51.0; 56.0 after the rerun** | **miss as scored** |

Four of the five misses expected more from our fixes, or from a better model, than we got.

## Known costs, left in

- **local073** fell from 3 to 1 of 4 on dev in v4. A line that fixed two questions misleads the agent
  when a question uses a generic name such as "row ID". v4 was frozen with it.
- **local003** and **local331** were never right on dev with Luna. For the first, the scoring the
  benchmark expects is not stated; for the second, its own result tables disagree.
- **21 held-out questions** were not right in any run. We have not sorted them by cause.

## What the evidence does not show

- **That there was no gain on new databases.** Two runs a side can't see a small one.
- **Which change did what.** Skills and harness changed together in each round.
- **Other splits.** The noise covers repeated runs, not which databases happened to be held out.
  Dev also turned out easier from the start (78% against 59% at v1).
- **That harness work beats a better model.** Sol ran only on dev, on a harness tuned with Luna.
- **The effect of [#66](https://github.com/xqzr2000/Russells_BaseAgent/pull/66).** It came after the
  final test.

## What we'd carry to the next task

1. Hold out data before the first run. It is the only number here that surprised us usefully.
2. Expect less on new data than on the data you learned from, and say so in the prediction.
3. A check that has never fired has not been tested. Try it on data that should break it.
4. Checks fail open: if the check breaks, the answer goes through, flagged.
5. Before writing a rule into a skill, ask whether it comes from the subject or from one database.
6. Write the rules for an exception before making it, and report the number without it first.

## What I learned

*Russell drafted, Claude polished, written when the task closed.*

I build BaseAgent to show future employers that I can design an experiment and build the tools to
carry it out. It isn't a startup idea, and we aren't trying to replace human analysts. But it would
be great to have this agent do the kind of work my data science program trained me for.

To show that our development improves the agent, we decided to use public benchmarks. The absolute
score is not what we are chasing; the improvement across versions is. And the agent did one thing
that I, as a human analyst, can't count on myself to do: keep a skill and get the same task right the
next time. I might not remember the lesson, or fix it on the next task.

On the held-out questions we couldn't repeat the improvement, so the result there is not convincing.
The progress still has value. With the skills we write, the agent is able to learn and improve. That
is encouraging, and it makes the agent a helper I want in my own future work.

Two things put this result in context. We developed the analyst through DABStep, so it was already on
a stronger base when it started Spider. And DABStep had no held-out set, so that improvement still
has to be checked, when its next version is out. I expect a score below 79% there. If v5 beats v1 on
the new questions, I can say the development worked.

The decision I'm most glad about is splitting the questions by database before the first run. That
comes from my data science training.

If I started again, I'd put more of the questions into dev and fewer into held-out. A small
improvement on the held-out set doesn't prove much, and part of those questions could have helped us
improve the agent instead.
