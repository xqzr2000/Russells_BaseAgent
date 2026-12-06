# Task 01: results

Status: **closed 2026-12-05 after run 8.** Run 8 (GPT-6 Luna) passed all 11 grader checks,
and for the first time Jack reported the test accuracies himself, each one traced to the
notebook. Run 8 was agreed in advance as the last run whatever it found; what it found goes
to the next task. Run 8's notebook, weights, label map and screen recording are in
[`deliverables/`](deliverables/), described in the [task README](README.md).

Runs 1–6 used gpt-5-mini on Chat Completions. From 2026-11-30 BaseAgent uses only GPT-6
models on the Responses API, so the confirming run (run 7) also changes the model: it
tests the round-6 harness fixes together with GPT-6 Luna and reasoning between steps.

## Runs

| Test set (260 cards) | Run 1 (2026-11-25) | Run 2 (2026-11-26) | Run 7 (2026-11-30, Luna) | Run 8 (2026-12-05, Luna) |
| --- | --- | --- | --- | --- |
| Exact card | 92.3% | 93.1% | 90.8% ± 3.5 | 88.8% (85.0–92.7%) |
| Rank | 93.5% | 94.6% | 92.3% | 90.0% |
| Suit | 98.1% | 97.3% | 97.3% | 98.1% |
| Best validation exact | 95.0% (epoch 21 of 25) | 95.4% (epoch 58 of 70) | in the notebook | 96.2% (epoch 43) |
| Epoch time | ~14 s | 4.5–4.9 s | in the notebook | ~7 s; 350 s training |
| Smoke runs / Colab runs | 5 / 3 (1 failed on data) | 3 / 2 (none failed on data) | 1 Colab run, 790 s delegation in total | 2 / 1, 681 s delegation in total |
| Grader | 9/9 after grader fixes | 9/9 after grader fixes | **11/11, no grader fixes** | **11/11** (one grader fix, below) |
| Jack's reply | no numbers | the numbers | counts only: metrics never reached him | the three accuracies; no interval |

Run 7 is the first on GPT-6 Luna with reasoning carried between steps. Its scores are
within the ±3.5-point interval of runs 1–2, so the model change didn't move accuracy.
The data scientist used 474k input tokens (89% cached) and 9.6k reasoning tokens.

Run 8's 88.8% is the lowest of the good runs but inside the same noise: its 95% interval,
85.0–92.7%, covers runs 1 and 7, and its 4.3-point gap to run 2 is under two standard
errors of the difference. Its best validation score (96.2%) is higher than its
test score because the checkpoint was chosen on those same 260 validation cards, so the
test number is the honest one.

**Runs 1 and 2 score the same.** With 260 test cards, each accuracy is good to about ±3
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
| 7 | The Colab result kept only the first 800 characters of each cell's output, so the metrics printed after the training log never reached the agent. The agent and Jack both declined to state numbers they couldn't see, as the run-6 checks intend | Each cell keeps its start and mostly its end; cells named in the Outputs checklist get more room ([#37](https://github.com/xqzr2000/Russells_BaseAgent/pull/37)); in run 8 the metrics reached both agents |
| 8 | The grader's interval check passed on a line of class counts, `{'test': (5, 5)}`, read as a range | A bracketed range counts only if it holds accuracies; a `85.0%–92.7%` range is also accepted (this PR) |
| 8 | Jack dropped the data scientist's interval and rounded 88.85% (231/260 = 88.846%) to 88.9% | Not fixed here: goes to the Kaggle task |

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

## Carried to the next task

- Jack restates the interval along with the accuracies, and rounds from the exact count.
- The data scientist picks the notebook compute from the task, instead of Russell switching
  Settings to Colab T4 by hand.
- Optional modelling experiment, outside the harness work: a wider CNN or 160 px images.

## What I learned

*Russell drafted, Claude polished, written when the task closes.*

The Kaggle playing-card classifier is a computer vision task my study group practised in summer 2026. When I started building the data scientist agent for Jack to delegate to, it was the natural first task.

Before building it, I had three worries. Could the data scientist create a Jupyter notebook? How would it get a GPU to train a convolutional neural network and run inference? And most importantly, would the .ipynb it returned be good enough to use?

This task cleared all three. The building process also taught me how important evaluation is, and how to check the agent's trajectory from its logs in the Codespace. I'll carry both into the next tasks.

To build a capable agent, the harness comes first, and skills, MCP and RAG should be built alongside it:

- **Skills** were written up from this task as we went: data splitting, composite labels and an image-classification baseline. The agent loaded all three before writing a cell.
- **MCP:** we looked at Colab MCP and decided to keep our own Colab tools. Those tools enforce the smoke run, the declared outputs and the time limits. If the agent could run code on Colab directly through MCP, it could get around those checks.
- **RAG** isn't needed yet. GPT-6 already knew the data science this task called for, and the skills hold what we learned from it.

What I'd improve next is having Jack write the task prompt himself. We wrote it by hand (see TASK.md). A real data scientist starts from the Kaggle page, so Jack still needs to read the description, find the dataset link and write the task prompt on his own.
