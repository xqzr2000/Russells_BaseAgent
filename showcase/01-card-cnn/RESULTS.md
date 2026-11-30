# Task 01: results

Status: **in progress.** Run 7 (GPT-6 Luna) passed all 11 grader checks on the first
try, but Jack couldn't report the accuracies: the Colab result the agent read cut each
cell's output to its first 800 characters, before the metrics. Fixed in round 7; one more
run should close the task.

Runs 1–6 used gpt-5-mini on Chat Completions. From 2026-11-30 BaseAgent uses only GPT-6
models on the Responses API, so the confirming run (run 7) also changes the model: it
tests the round-6 harness fixes together with GPT-6 Luna and reasoning between steps.

## Runs

| Test set (260 cards) | Run 1 (2026-11-25) | Run 2 (2026-11-26) | Run 7 (2026-11-30, Luna) |
| --- | --- | --- | --- |
| Exact card | 92.3% | 93.1% | 90.8% ± 3.5 |
| Rank | 93.5% | 94.6% | 92.3% |
| Suit | 98.1% | 97.3% | 97.3% |
| Best validation exact | 95.0% (epoch 21 of 25) | 95.4% (epoch 58 of 70) | in the notebook |
| Epoch time | ~14 s | 4.5–4.9 s | in the notebook |
| Smoke runs / Colab runs | 5 / 3 (1 failed on data) | 3 / 2 (none failed on data) | 1 Colab run, 790 s delegation in total |
| Grader | 9/9 after grader fixes | 9/9 after grader fixes | **11/11, no grader fixes** |

Run 7 is the first on GPT-6 Luna with reasoning carried between steps. Its scores are
within the ±3.5-point interval of runs 1–2, so the model change didn't move accuracy.
The data scientist used 474k input tokens (89% cached) and 9.6k reasoning tokens.

**The two runs score the same.** With 260 test cards, each accuracy is good to about ±3
points (95%), so 92.3% and 93.1% can't be told apart. What changed is how the agent got
there: 2.8× the epochs in the same time budget, a steadier validation curve, every
fitting skill loaded, no Colab failure from the data, and Jack reporting the numbers.
Validation levelled off at about 0.93–0.95 from epoch ~40, so this model at 128 px is now
limited by its own size or the resolution, not by training time. Accuracy is not the
next lever for this task; the harness is.

## What went wrong, and what changed

| Run | Problem | Change |
| --- | --- | --- |
| 1 | A bad row the probe had reported broke the first Colab run | Full-table smoke rule ([#19](https://github.com/xqzr2000/Russells_BaseAgent/pull/19)) |
| 1 | A fallback for `OUTPUT_DIR` pointed at Colab's path | Reassigning harness variables is refused ([#19](https://github.com/xqzr2000/Russells_BaseAgent/pull/19)); in run 2 it caught one, fixed on the next try |
| 1 | Only one skill loaded; two heads chosen without reading `composite-labels` | Load every fitting skill first ([#21](https://github.com/xqzr2000/Russells_BaseAgent/pull/21)) |
| 1 | ~14 s epochs from per-image conversion; loss still falling at the end | GPU batch augmentation and a time-budget LR schedule in the skill |
| 1 | Jack gave no numbers | Jack restates results ([#20](https://github.com/xqzr2000/Russells_BaseAgent/pull/20)) |
| 2 | Smoke runs 1–2: predictions table built from every test path while the tensors held the smoke subset | Caught by the smoke run, as designed |
| 6 | An empty reply ended the specialist's turn; Jack invented a full result | Empty replies retried, failed delegations reported, Jack's numbers checked ([#31](https://github.com/xqzr2000/Russells_BaseAgent/pull/31)) |
| 7 | The Colab result kept only the first 800 characters of each cell's output, so the metrics printed after the training log never reached the agent. The agent and Jack both declined to state numbers they couldn't see, as the run-6 checks intend | Each cell keeps its start and mostly its end; cells named in the Outputs checklist get more room (round 7) |

## Round 3 fixes

The browser-disconnect fix and the first three fixes below have merged.
[#25](https://github.com/xqzr2000/Russells_BaseAgent/pull/25),
[#26](https://github.com/xqzr2000/Russells_BaseAgent/pull/26)

1. Files written to `OUTPUT_DIR` but not declared as outputs never came back, and Jack
   still listed them as downloads. The harness should report the difference.
2. Skills' "Outputs" sections were ignored: no mistake breakdown, no interval on the test
   metrics.
3. The notebook title was chosen before the design and no longer matches the model.
4. A dropped browser connection cancels a long turn. Only an explicit Stop should.

## Latest harness changes

- The Colab runner has separate time limits for startup, GPU checks, and notebook execution.
  [#27](https://github.com/xqzr2000/Russells_BaseAgent/pull/27)
- The harness checks skill outputs before a Colab run, and the grader handles more forms of
  rank metrics, joker counts, and notebook setup. [#28](https://github.com/xqzr2000/Russells_BaseAgent/pull/28),
  [#29](https://github.com/xqzr2000/Russells_BaseAgent/pull/29),
  [#30](https://github.com/xqzr2000/Russells_BaseAgent/pull/30)
- Agents retry empty model replies once. Jack checks reported percentages and filenames
  against the user's message and tool results after delegation.
  [#31](https://github.com/xqzr2000/Russells_BaseAgent/pull/31)

## What I learned

*Russell's own words, written when the task closes.*
