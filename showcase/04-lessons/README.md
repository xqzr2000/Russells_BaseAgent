# 04: Lessons, the data analyst at work

**Recorded 2026-12-24.**

The benchmark pages say how often Jack's data analyst is right. They don't show what he does.
Here you can watch him: Jack draws a benchmark question at random and hands the chat over. The
analyst explains the question, solves it one step at a time, says what each result means, and
submits. The benchmark's check then says right or wrong, on screen.

Watch the 30-second video: Jack draws a question and the data analyst solves it.

https://github.com/user-attachments/assets/85cbf800-5620-4aa4-88c7-8f37f54aef5c

A 30-second cut of all three questions, including the wrong answer ([`Analyst_Demo_20261225.mp4`](assets/Analyst_Demo_20261225.mp4)).
Most steps are cut or go by quickly; the notebooks below hold the complete lessons.

## What you see

Three questions, drawn one after another in one chat. All three are here, whatever the outcome.

| | Question | Result | Steps | The whole lesson |
| --- | --- | --- | --- | --- |
| 1 | **Spider local299**, SQL: monthly totals of each bank customer's best 30-day average balance | **Wrong** | 7 | [notebook](assets/Spider_local299_lesson.ipynb) |
| 2 | **Spider local017**, SQL: the year whose two most common accident causes differ from other years | Stopped, no answer | 0 | |
| 3 | **DABStep 54** (easy), Python: the merchant with the highest total payment amount | **Right** | 4 | [notebook](assets/DABStep_54_lesson.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/Russells_BaseAgent/blob/main/showcase/04-lessons/assets/DABStep_54_lesson.ipynb) |

Russell stopped the second one on purpose, before the explanation: to show that a lesson can be stopped at any
time, and because he had just shown a Spider question and wanted a DABStep one next. The draw stayed random.

Jack appears at the start only: once the analyst has the chat, he draws the next question himself.
The model is GPT-6 Luna. The two finished lessons cost about 2.4 cents in model use.

**The wrong one.** The steps run and his own cross-check agrees, but the totals don't match the expected table:

| 2020 | His answer | Expected |
| --- | --- | --- |
| February | 290,091 | 286,194 |
| March | 337,746 | 314,141 |
| April | 316,178 | 170,304 |

The cause is one choice: he carried every customer's balance forward to the last day in the database, April 28.
The benchmark stops at each customer's own last transaction. We reran his query with only that changed and got
the expected totals, to within 0.1. April moves most, because that is where the added days are. The question
doesn't say which one it means, and he didn't name it as a choice he had made.

He got this question wrong in all four of our benchmark runs too. It was one of the held-out questions, so we
didn't change the agent to get it right.

**The right one** is an easy question. His cross-check in step 3 adds up the merchant's yearly totals, but
all payments are from 2023, so it could not have failed. He says so himself on screen.

## The notebooks

A video goes by quickly, so every finished lesson can be downloaded as a notebook to check the work: the
question, his explanation, each step with its code and real result, the verdict, and how it was run. Our
code builds it from the recording of the lesson; the model doesn't write it.

- **DABStep 54** runs from the top in Colab and downloads its own data. Russell reran it there: every step
  gave the same result.
- **Spider local299** needs the benchmark's database, `bank_sales_trading.sqlite`; the notebook says
  where to get it. It hasn't been rerun yet.

The notebooks are dated 2026-12-25 because the server's clock is in UTC.

## How to read this

- **These are not test results.** One lesson shows how he works, not how often he is right. For that:
  [DABStep](../02-dabstep/), 79.3% of 450 questions (mean of two runs), and [Spider 2.0-Lite](../03-spider/),
  89% on the databases we worked on and 57% on new ones as scored (62% after rerunning one crashed database).
- **He has met these benchmarks before.** The draw covers all 454 DABStep and 135 Spider questions we
  developed and tested on, including those he has never got right.
- **He isn't told the answer.** He submits once per question and gets back only the verdict.

## How it works

Say *show me a data analyst task* to Jack. After one *yes* the lesson runs by itself, with about six
seconds to read each card. Press *Stop* to ask something, and *go on* to continue.

The design, the checks and the code: [data analyst, lessons](../../docs/agents/analyst.md#lessons-a-question-solved-on-screen).
What the first live lessons got wrong and what we changed: [build log](../BUILD_LOG.md).

<!-- ## What I learned: Russell drafts, Claude polishes -->
