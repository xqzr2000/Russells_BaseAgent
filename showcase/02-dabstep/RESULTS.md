# Task 02: results

Status: **closed 2026-12-13 after v5.** Five versions, seven full runs on the same 450
questions, all with GPT-6 Luna. v5 was agreed in advance as the last DABStep round. The
[walkthrough notebook](DABStep_Walkthrough.ipynb) computes every number below from our
public score files.

## Runs

| | v1 | v2 | v3 | v4 | v4r | v5 | v5r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Date (2026) | Dec 10 | Dec 11 | Dec 12 | Dec 12 | Dec 12 | Dec 13 | Dec 13 |
| Commit | 2185c8a | 097c270 | 394d16a | 5758678 | 5758678 | 3c686fc | 3c686fc |
| Easy, of 72 | 62 | 61 | 64 | 63 | 64 | 67 | 64 |
| Hard, of 378 | 168 | 280 | 283 | 276 | 285 | 287 | 296 |
| **All, of 450** | **230** | **341** | **347** | **339** | **349** | **354** | **360** |
| Rate | 51.1% | 75.8% | 77.1% | 75.3% | 77.6% | 78.7% | 80.0% |
| 95% interval | 46.5–55.7 | 71.6–79.5 | 73.0–80.8 | 71.1–79.1 | 73.5–81.2 | 74.6–82.2 | 76.1–83.4 |
| Cost | $1.60 | $1.42 | $1.41 | $1.35 | $1.36 | $1.37 | $1.39 |

v4r and v5r are the same code as v4 and v5, run again. Submitted as `xqzr2000-Jack-v1` to
`xqzr2000-Jack-v5r`.

## Version against version

The same 450 questions every time, so the comparison is question by question: *fixed*
(wrong, then right) against *broke* (right, then wrong), with McNemar's exact test.

| | Fixed | Broke | p | Reading |
| --- | --- | --- | --- | --- |
| v1 → v2 | 124 | 13 | 7e-24 | +24.7 points (20.1 to 29.2): the rule-matching skill |
| v2 → v3 | 21 | 15 | 0.41 | Noise in the total; the targeted fraud-rate questions went 14 → 18 of 22 |
| v3 → v4 | 14 | 22 | 0.24 | Noise: all 22 were right again in v4r |
| **v4 → v4r (nothing changed)** | 26 | 16 | 0.16 | **The noise level: 42 questions change** |
| v4 → v5 | 24 | 9 | 0.014 | |
| v4r → v5r | 16 | 5 | 0.027 | |

## The noise level, and what replaced the single score

With nothing changed, 42 of 450 questions changed result and the total moved by 10. A
one-run difference under about 15 is evidence of nothing, and no round between v2 and v4 had
a measurable effect on the total. From then on a version is two runs:

| | v4 and v4r | v5 and v5r |
| --- | --- | --- |
| Mean score | 344 | **357** |
| Right in both runs | 323 | **349** |
| Changed between the runs | 42 | **16** |
| Wrong in both runs | 85 | 85 |
| Right in at least one run | 365 | 365 |

Each question scored 0, ½ or 1 per version: v5 is better on 38, worse on 13, the same on
399 (Wilcoxon signed-rank, p = 0.0004). No question right in both v4 runs is wrong in both
v5 runs.

**v5 did not extend what the agent can do (365 and 365). It made the agent do it
consistently (323 → 349).**

## The v5 prediction, scored

Written before the runs, with a dated addendum also before the runs. 18 of its 24 rows held.

| Predicted | Result (v5, v5r) | |
| --- | --- | --- |
| 28 target questions by ID: 24–27 right in each run (v4, v4r: 10, 22; v3: 21) | 24, 26 | hit |
| Rules list indexed with a rule ID: 0–2 questions (v4, v4r: 8, 6) | 0, 0 | hit |
| A fraction matched against a percent condition: 0 | 0, 0 | hit |
| Plain rule filter with no helper: 4 or fewer (10, 9) | 1, 2 | hit |
| Matching helpers on rule questions: at least 330 (333, 327) | 350, 345 | hit |
| Monthly helper used where a monthly level is set: at least 70% | 75%, 71% | hit |
| Refusals 6 or fewer; right answers refused and then changed: 0 | 3, 3; 0, 0 | hit |
| Cost $1.35–1.60 | $1.37, $1.39 | hit |
| Right in both runs: at least 328 | 349 | hit |
| Mean 346–356 | 357 | miss, one above |
| Questions changing between the runs: 28–42 | 16 | miss, far fewer |
| Steps per question 9–10.5 | 8.4, 8.6 | miss, fewer |
| Percent-guard errors in up to 40 questions | none | the helper removed the mistake before the guard could see it |
| Name-clash errors in 0–5 questions, each recovering | 7, 6; all recovered | miss on the count |
| The eight "open reading" flip questions stay coin flips | stable in both runs | miss: five other questions of the same kind flipped instead |

None of the outcomes defined in advance as a failure happened.

## What the logs showed, round by round

- **v1** (answers and summaries): five causes. The two largest: one rule picked by an
  invented tie-break when several apply, and empty rule fields read as "no match".
- **v3** (all 1,351 trajectories of v1–v3): our own length check refused right 414-ID lists
  and the agent then changed its method; and it wrote a new matcher for every question. The
  summaries had blamed the manual's wording.
- **v4 against v4r** (the 42 flips): a rule ID read as a list position; a fraud level passed
  as a fraction; a year's figures used as a month's; wildcards dropped by a plain filter;
  two misreadings. Each fixed cause was first reproduced. Our first guess at the biggest
  cause was wrong, and a reference calculation showed it.
- **v5 against v5r** (the 16 flips): one silent input (a list where one value belongs,
  question 1744, fixed after the runs). The other 15 are readings of the question: five on
  the "average scenario" convention we left open, four on "steer traffic" (the agent printed
  the right total and submitted another), and six single cases.

## Still open

| What | Questions | Why it stays |
| --- | --- | --- |
| ACI steering (month and year) | 25, at 0 in every run | The agent picks the published ACI on the dev example, but no reading of the documentation gives the published fee. Finding the convention would be tuning on dev or on the test set |
| Most expensive ACI for a credit transaction | 18 of 20 wrong in both v5 runs | A consistent method; the wording leaves "most expensive" open |
| "What if this fee's rate changed" (month and year) | 23 wrong in both v5 runs | **Not explained.** Cause 3 of the v1 analysis; no round moved it. The clearest unfinished work |
| Most expensive MCC | 10, at 0 in every run | Not explained |
| "Average scenario" questions | flip between runs | A convention; choosing it from our scores would be tuning on the test set |
| "Steer traffic" and a dropped option | 5 of the v5 flips | The loaded skill already gives the method. If it recurs on new data, the fix is a tool for the comparison, not more wording |

83 questions were never right in any of the seven runs.

## What the evidence does not show

- **Transfer.** All seven runs used the same 450 questions, and each round after v1 was
  designed from the last round's failures on them. Task 03 (Spider 2.0-Lite) and DABStep's
  next version are the tests on unseen data.
- **Which v5 change did what.** Two skill edits and several harness changes went in together.
- **Other models.** Every run used GPT-6 Luna.

## The same method, one project earlier

This task reused the habits of an earlier project: an independent reproduction of
[CMU 11-768 Assignment 2](https://github.com/xqzr2000/cmu-11-768-assignment-2), which builds and measures a *validator* that judges
charts made by agents. The roles are reversed. There we built the judge, and human labels
scored it; here an outside scorer judged our agent. The walkthrough notebook is modelled on
[that project's notebook](https://github.com/xqzr2000/cmu-11-768-assignment-2/blob/main/notebooks/CMU_11_768_Assignment_2_Project_Walkthrough.ipynb).

| Idea | Assignment 2 (Nov 2026): judging an agent's charts | DABStep (Dec 2026): improving an agent's answers |
| --- | --- | --- |
| Know the repeat-run spread before claiming a gain | Two passes of one validator gave macro-MCC 0.8657 and 0.8747, so a 0.0021 change was not reported as a gain | Two runs of one agent gave 339 and 349, with 42 answers changed. **Applied late:** only in round four; the first three rounds were read from single scores |
| Decide with code whatever code can decide | A file check took `execution_failure` MCC from 0.59 to 1.00 with no model call | The rule-matching method moved from a skill into tested helpers: hand-written matchers went from about 180 per run to 0 |
| An automated check must itself be checked | A deterministic verifier accepted a planted unreadable chart | Our own answer check refused right 414-ID lists; our own report's "own matcher: 0" hid filters that drop wildcards |
| Plant a known mistake to test the checker | Mutant solutions: a wrong sum rejected, unrotated labels accepted | A reference calculation with one planted mistake reproduced wrong answers to the cent before any fix was written; each slip became a test |
| Judge a fix on the larger set, not the cases it was built for | An overlay check fixed all 5 misses on our 15 runs and raised false positives on the 110 seed runs from 2 to 12; it shipped switched off | The 28 target questions were picked because they had failed, so the fair baseline was v3's 21, and versions were compared over all 450 |
| The answer key is for scoring only | No seed IDs or label lookups in the validator | No other team's answers; no tuning on the dev split |
| Say what the evidence does not show | The 110 seed runs were read to design the changes: no held-out set | The same 450 questions across five rounds: transfer not shown |
| Set the budget first and log every call | $10 cap; $4.84 for the judge, under $1 for the agents | A cost cap per run; about $10 for seven runs |

What this task added: the last two versions each run twice, a prediction written before each run, paired
tests question by question, and reading both logs of every question that flipped. What is
still missing in both projects: a held-out set.

The repeat-run row is the uncomfortable one. Assignment 2 had already measured its own
repeat-run spread and refused to report a gain inside it. Here the same check came three
rounds late: until then each round was read from a single score.

## What we'd carry to the next task

1. Read the logs, not the summaries.
2. Run the same code twice before believing a difference.
3. A skill gives knowledge; the harness gives reliability. When the log shows the knowledge
   was there and the agent slipped, change the tool.
4. A tested tool fails at its edges: the unit of an input, the meaning of an output, the
   shape of an input. Make each wrong use an error the agent can read.
5. Our own checks are part of the system: count whether each refused answer was right.
6. Reproduce a cause before fixing it.
7. Predict before the run; a miss is a finding.
8. Know which questions not to chase, and say so.

Russell's own account is §13 of the [notebook](DABStep_Walkthrough.ipynb).
