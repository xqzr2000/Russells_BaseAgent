# Task 02: DABStep

## The task

- **Benchmark:** [DABStep](https://huggingface.co/datasets/adyen/DABstep), the Data Agent
  Benchmark for Multi-step Reasoning, from Adyen and Hugging Face
  ([paper](https://arxiv.org/abs/2506.23719)).
- **Data:** seven files about one fictional payments company: a 138,236-row payments table,
  1,000 fee rules, a manual, merchant data and three lookups (24.4 MB, CC BY 4.0). Pinned at
  one revision for every run ([`data.lock.json`](../../evals/dabstep/data.lock.json)).
- **Questions:** 450 scored questions (72 easy, 378 hard) with hidden answers, and 10 *dev*
  questions with published answers. About a hundred templates: the same question with
  another merchant, month or fee ID.
- **Answer:** one short value in a stated format ("just the country code", "a number
  rounded to 6 decimals", `{card_scheme}:{fee}`). The leaderboard scores it right or wrong
  and publishes each submission's per-question results.
- **How it is run:** the analyst answers every question unattended, three at a time, with at
  most 30 steps and 10 minutes each. Nobody reads or corrects an answer before it is
  submitted.

## Why this task

Task 01 showed the agent could build something. This task asks whether we can **improve an
agent in a way that can be measured and explained**:

- The answers are scored by someone else, so we can't grade our own work.
- The questions need several steps over documents and tables. Most need the manual's
  definitions and the fee rules' conventions before any arithmetic.
- 450 questions are enough to tell a real change from noise, if the comparison is done with
  care.
- A full run costs under $2, so a round can be repeated.

The score was never the goal. A benchmark is a test bench: it shows whether a change to the
harness or a skill makes the agent better.

## The rules we kept

- **No one else's answers.** The leaderboard publishes every team's per-question results, so
  other teams' right answers are public. Our tools download only our own files.
- **No tuning on the dev split.** The 10 dev questions catch breakage. They never shape a fix.
- **Fixes are general.** A skill or helper is written for any rule table and any company's
  data. None names a DABStep question.
- **No trying readings against the leaderboard.** Where a question's wording allows several
  methods, we did not submit each until one scored. Those templates stayed wrong, and the
  write-up says so.
- **Predict before the run** (from v4): what each fix should change is written down with
  numbers before the run and scored afterwards.
- **Run it twice** (from v4): a version is two runs on one commit, compared pair against pair.

## Who ran it

Russell chose the task, made the design decisions, ran every full run in a Codespace,
submitted to the leaderboard, and reviewed and merged every pull request. Claude wrote most
of the code as pull requests, analysed the failures and the logs, and drafted the write-up.
The agent under test is Jack's data analyst: GPT-6 Luna inside the BaseAgent harness. Its
model is never fine-tuned.
