# Build log

Newest first. Task entries link their folder; PR numbers link the code.

## 2026-12-27 · Plan change: lab judgment next

- The Kaggle Playground competition and the public launch are dropped. The next task teaches the analyst how
  Russell judges laboratory data, and measures what that adds.
- → [roadmap](../docs/roadmap.md)

## 2026-12-24 · Lessons recorded for the showcase

- Three questions drawn one after another in one chat: Spider local299 (wrong), Spider local017 (stopped before
  the explanation) and DABStep 54 (right). All three are on the page, with a notebook for each finished one.
- Before recording: every finished lesson ends with a verdict and a notebook, only an answer the viewer has
  seen can be handed in ([#76](https://github.com/xqzr2000/Russells_BaseAgent/pull/76)), and viewers see one
  *Data analyst* ([#77](https://github.com/xqzr2000/Russells_BaseAgent/pull/77)).
- → [04-lessons](04-lessons/)

## 2026-12-23 · Lessons: the data analyst solves a question on screen

- Jack draws a random DABStep question and hands over to the data analyst, who explains it, does one
  step per message with the code, the result and what it teaches, and submits when told to.
- The answer is checked against the published answer or our own scored runs. He gets only the
  verdict, and every lesson is saved so a wrong answer can be traced
  ([#71](https://github.com/xqzr2000/Russells_BaseAgent/pull/71)).
- The first live lesson (DABStep 1681, right in 7 steps, about 2 cents) showed what a viewer can't follow: a
  21-column table, long code, unexplained terms, a doubt checked on one case of 21, and a "second check"
  that reused the first one's code. The next version has step cards and teaching rules for each of these
  ([#72](https://github.com/xqzr2000/Russells_BaseAgent/pull/72)).
- The second live lesson (DABStep 1290) was wrong: asked what a card scheme *would* charge on average for a
  made-up payment, he repriced past payments instead of averaging over the price list. The same slip was in
  two of our benchmark runs. A skill now starts with "records, or the rule table itself?", and the first
  message of a lesson has to say what is being averaged.
- The third (DABStep 2697) was wrong on a kind of question none of our runs has got right. His numbers were
  correct and his reading can be defended, so it was left alone: we don't tune to a published answer.
  But he recommended "ACI C" without saying that it means a card stored on a phone. Every code now has to
  be explained, and the answer said in plain words.
- One yes is now enough: the steps and the submission follow by themselves, with a pause to read each card.
  Stop, a question and "go on" work at any point. Spider questions are in the draw too, with the SQL and
  its real result on the cards, checked by Spider's own evaluator.
- The first live SQL lesson (Spider local029) ran by itself to the end and was wrong: asked for the top three
  customers, he returned five, because three tie for third. A skill of ours told him to keep ties. Now a
  "top 3" is three rows, and he says who else was tied.
- After the verdict, the lesson can be downloaded as a notebook. A video shows how he works; the notebook lets
  a reader check it. It is built from the recording, and rerunning a DABStep and a SQL one from the top gave
  the same results in every cell.
- → [data analyst](../docs/agents/analyst.md#lessons-a-question-solved-on-screen)

## 2026-12-14 – 12-23 · Task 03: Spider 2.0-Lite, with a held-out set

- 135 text-to-SQL questions, split by database before the first run: 45 dev, 90 held out
  ([#56](https://github.com/xqzr2000/Russells_BaseAgent/pull/56)).
- **Dev: 35.25 → 40.25 of 45** over four versions, four runs each, beyond noise. SQL tools and a
  scored runner ([#57](https://github.com/xqzr2000/Russells_BaseAgent/pull/57)), three SQL skills, and guards on the submitted query
  ([#60](https://github.com/xqzr2000/Russells_BaseAgent/pull/60)–[#62](https://github.com/xqzr2000/Russells_BaseAgent/pull/62)).
- **Held-out: 53.5 → 51.0 of 90 as scored, 56.0 after rerunning one crashed database**; noise ±5.0.
  The dev gain is not shown to carry over to new databases.
- The crash was ours: v4's column check failed on a database with a broken view and refused every
  answer there ([#65](https://github.com/xqzr2000/Russells_BaseAgent/pull/65)). Checks now fail open ([#66](https://github.com/xqzr2000/Russells_BaseAgent/pull/66), after the final test).
- The SQL tools moved behind a read-only SQLite MCP server with no change in the score
  ([#63](https://github.com/xqzr2000/Russells_BaseAgent/pull/63)).
- Schema search (RAG) was dropped: no dev miss was a wrong table, and no database has more than 38 tables.
- Review tooling for the next benchmark: a health summary over every log, and a stricter noise estimate
  ([#68](https://github.com/xqzr2000/Russells_BaseAgent/pull/68)).
- → [03-spider](03-spider/), and a [reflection](../docs/review-and-reflection-20261223.md) on the first three tasks.

## 2026-12-13 · DABStep closed: v5, run twice

- `Jack-v5` and `Jack-v5r` (the same code twice) scored **354 and 360 of 450** (78.7% and
  80.0%). Against the v4 pair: mean 344 → 357, questions right in both runs 323 → 349,
  questions that change between two identical runs **42 → 16** (paired test over all four
  runs, p = 0.0004).
- v5 changed the tools, not the wording ([#51](https://github.com/xqzr2000/Russells_BaseAgent/pull/51), [#52](https://github.com/xqzr2000/Russells_BaseAgent/pull/52)): a helper
  that returns the monthly figures in percent from the right rows, a matcher that carries
  the rule's amounts so nothing is looked up by position, and errors where there used to be
  silent wrong matches. Rule IDs read as list positions went from 8 and 6 questions to 0 and 0.
- The prediction written before the runs held on 18 of 24 rows. The percent guard never
  fired: with the new helper the agent had no fraction to pass.
- The logs of the 16 remaining flips: one more silent input (a list where one value belongs;
  the helpers now refuse it, [#53](https://github.com/xqzr2000/Russells_BaseAgent/pull/53)), and 15 readings of the question.
- What didn't move: the questions right in at least one of two runs are 365 for v4 and v5
  alike, and 83 questions were never right in any of the seven runs.
- The showcase folder is complete: [`02-dabstep/`](02-dabstep/) with the walkthrough
  notebook (v1 to v5), TASK, HARNESS and RESULTS. Next: Spider 2.0-Lite (Dec 14 – Mar 28),
  then DABStep's new version when it is released, with a Kaggle Playground competition back
  in the plan to fill the wait.

## 2026-12-12 · v4: tested helpers, and the same code twice

- `Jack-v4` scored **339**, eight below v3. The same commit run again (`Jack-v4r`) scored
  **349**. With nothing changed, **42 of 450 questions changed result**: the noise level
  for every comparison, and larger than any difference since v2.
- The targeted fixes held in both runs: of 13 questions lost in v3 to the length check or a
  hand-written matcher, 11 were right in v4 and 13 in v4r. Refusals fell from 15 questions
  to 3; rule questions called the tested helpers 91% of the time (none before).
- Reading both logs of the 42 flips gave the v5 list: a rule ID read as a list position, a
  fraud level passed as a fraction, a year's figures used as a month's, wildcards dropped by
  a plain filter. From here a version is two runs, and a prediction is written before each.

## 2026-12-12 · v3: one more skill, and what the logs showed

- `Jack-v2` scored **341/450 = 75.8%** (Dec 11): +24.7 points over v1 (95% interval 20.1 to
  29.2), 124 questions fixed against 13 broken.
- `Jack-v3` added one skill, `metric-definitions` (compute a rate the way the documentation
  defines it: fraud is fraudulent volume over total volume). Fraud-rate questions went from
  14 to 18 of 22, but the total, **347/450 = 77.1%**, is +1.3 points (−1.3 to +3.9): noise.
- Reading all 1,351 trajectories from the three runs (not just answers and summaries) found
  why: `submit_answer` refused right 414-ID lists for being over 2,000 characters, and the
  agent then changed its method to make the list shorter; and it wrote a new rule matcher
  for every question, sometimes dropping a wildcard in one field. The skill had the method;
  the harness made it unreliable.
- Fixes for v4 ([#49](https://github.com/xqzr2000/Russells_BaseAgent/pull/49)): no length cap on
  lists and refusals that say "keep the value, fix only the writing"; tested rule-table
  helpers (`filter_rules`, `match_pairs`) in the agent's Python session; `make dabstep-traj`, a
  trajectory report for every round. On 40 questions v3 got right, v4 kept all 40, and 30 of
  32 rule questions used the helpers. The full v4 run is next.

## 2026-12-10 · v1 baseline: 51.1%, and the first fixes

- `Jack-v1` scored **230/450 = 51.1%** (easy 86.1%, hard 44.4%) for $1.60. The wrong
  answers cluster in about ten question templates at 0–2 of 20, all about computing money
  from the fee rules. Questions that only ask which rules apply scored 18/20.
- Four causes: picking one rule when several apply (an invented tie-break); reading empty
  rule fields as "matches nothing" (17 of 18 'Not Applicable' answers wrong); checking only
  some of a rule's conditions; inventing conditions the question didn't ask for.
- Fixes for v2: a general `rule-table-matching` skill with a tested matcher to copy
  (jack-knows-it-all #3); `submit_answer` questions 'Not Applicable' once and checks that
  an ACI answer starts with an ACI letter; `make dabstep-regress` reruns questions v1 got
  right, to catch regressions before submitting.

## 2026-12-09 · The batch runner

- `make dabstep-run` runs the data analyst over DABStep questions unattended, 3 at a time,
  a fresh agent per question. Each result is written as it finishes (answer, summary,
  flags, steps, tokens, cost), so a stopped run continues where it left off.
- A $5 spend cap, priced from each question's tokens. The first hard dev question cost
  about half a cent on GPT-6 Luna, so a full 450-question run is about $2–3.
- A question that ends without an answer (step limit, time limit, an error twice) is
  recorded as `no_answer` and submitted empty: it counts as wrong, and the summary says
  how many there were and why.
- Found while testing the analyst live: Jack's 10-step limit had been saved as the
  browser default for every agent (fixed in #44), and `read_file` couldn't reach the
  linked dataset files (fixed in #43).

## 2026-12-09 · The data analyst

- A new delegate specialist, the **data analyst** ([`agents/analyst/`](../src/baseagent/agents/analyst/)),
  for DABStep: one precise question, one short answer in the required format, and a
  summary of how it was found. No notebook: a Python session, documents read in pages,
  outputs kept short, because a full run is 450 questions.
- `submit_answer` checks the answer's **format** against the question's guidelines (all
  38 DABStep guideline patterns map to 8 answer shapes) and its **evidence** (every number
  and name must have appeared in a tool output). A failed check refuses once, then accepts
  with a flag: enforced, but a wrong checker can't block a question forever.
- The benchmark's context files are linked read-only into each chat; the task files with
  the dev answers are not.

## 2026-12-09 · DABStep starts; Kaggle Playground dropped

- The Kaggle Playground task is dropped: starting from a competition's web page needs a
  browser, and browsing costs too many tokens on a paid API for now. DABStep, the flagship,
  starts now instead of late January.
- Eval case 2, [`evals/dabstep/`](../evals/dabstep/): a pinned, checksummed download of the
  tasks and context files; the leaderboard's own scorer for the 10 dev questions; a check
  that an answers file will be accepted; and a command that fetches only our own
  submissions' per-question results, never other agents' answers.

## 2026-12-05 · Card classifier closed (run 8)

- Task 01 closes after run 8, agreed beforehand as the last run: 11/11 grader checks, one
  delegation in 681 s, and Jack reported the exact, rank and suit test accuracies (88.8%,
  90.0%, 98.1%) from the notebook. The grader no longer reads a pair of class counts as an
  interval. Jack still leaves out the interval; that goes to the Kaggle task.
  [Task 01 results](01-card-cnn/RESULTS.md)
- Run 8's deliverables (executed notebook, weights, label map) and a screen recording of the
  run are in the task folder. [Task 01](01-card-cnn/)

## 2026-11-30 · Card classifier run 7

- First run on GPT-6 Luna: 11/11 grader checks on the first try, scores in line with runs
  1–2, and Jack reported only verified numbers. The accuracies didn't reach him because the
  Colab result cut each cell's output to its first 800 characters; now it keeps the end of
  each cell, where results print. [Task 01 results](01-card-cnn/RESULTS.md)

## 2026-11-30 · GPT-6 only

- BaseAgent now uses only GPT-6 Luna, GPT-6.2 Sol and GPT-6.2 Astra. The server refuses any
  other model, `OPENAI_MODEL` can only pick among the three, and `fake-echo` stays for
  offline use. Task 01's confirming run therefore runs on Luna.

## 2026-11-30 · Chess coach explains cleared boards

- Testing as a beginner, the rook drill (a lone rook on a1) looked like a broken board: the
  coach only explained the missing pieces in a later message. The coach's prompt now says to
  explain a partial board in the same message, before the instruction.

## 2026-11-30 · Responses API

- The OpenAI client moved from Chat Completions to the Responses API. On Chat Completions,
  Luna could only call tools with reasoning effort `none`, so every agent step ran without
  reasoning. Now each step reasons at the chosen effort, and its encrypted reasoning is
  sent back with the next step (`store: false`, nothing kept by OpenAI).
- The agents' history keeps the chat format; the client translates at the boundary, so
  memory, compaction, the offline models and the logs are unchanged.
- Default output limit raised to 16k tokens (reasoning counts toward it); compaction
  summaries ask for low effort. Removed the unused `/api/models` route.

## 2026-11-30 · GPT-6 in the chat room

- Settings offers GPT-6 Luna, GPT-6.2 Sol, and GPT-6.2 Astra using the same
  segmented buttons as Local CPU and Colab T4. Saving a choice also sets the
  default for new chats in that browser.
- New chats default to Luna when an OpenAI key is configured and to `fake-echo`
  without a key. Luna uses `reasoning_effort: none` for Chat Completions requests
  with tools, so Jack and the specialists can still call their tools.

## 2026-11-29 – 11-30 · Card classifier harness

- The harness now retries empty replies, surfaces failed delegations, and checks the
  percentages and filenames Jack reports. The next milestone is a confirming Colab T4 run.
  [Task 01 results and harness changes](01-card-cnn/RESULTS.md)

## 2026-11-28 · New plan, reorganized repo

- Plan reset: one Kaggle Playground competition, then DABStep as the flagship, Spider
  2.0-Lite as the flex item, then deploy, monitor and A/B test. See
  [the roadmap](../docs/roadmap.md).
- Removed the OpenCode code agent; its locked-down runner stays in
  `src/baseagent/sandbox/` for a future Claude Code sandbox.
- Reorganized the repo: `core/` for the framework, one package per agent, tests mirroring
  `src/`, one folder per eval, docs by topic, and this showcase
  ([#23](https://github.com/xqzr2000/Russells_BaseAgent/pull/23),
  [#24](https://github.com/xqzr2000/Russells_BaseAgent/pull/24)).

## 2026-11-24 – 11-26 · Task 01: card classifier

Two graded runs on Colab T4 and two rounds of harness changes
([#11](https://github.com/xqzr2000/Russells_BaseAgent/pull/11)–[#22](https://github.com/xqzr2000/Russells_BaseAgent/pull/22)):
dataset probe, smoke run before Colab, private skills, a 9-check grader. Same accuracy
both runs (93% exact, ±3 points), much better process. →
[01-card-cnn](01-card-cnn/)

## 2026-11-23 · Stockfish and Colab T4 runs

- The chess coach plays and hints with Stockfish, and hands back to Jack on request
  ([#8](https://github.com/xqzr2000/Russells_BaseAgent/pull/8),
  [#9](https://github.com/xqzr2000/Russells_BaseAgent/pull/9)).
- The data scientist can run a notebook on a Colab T4 from the chat
  ([#10](https://github.com/xqzr2000/Russells_BaseAgent/pull/10)).

## 2026-11-22 · New chat room look

The meadow UI was replaced with a flat dark workspace and Jack's portrait
([#6](https://github.com/xqzr2000/Russells_BaseAgent/pull/6),
[#7](https://github.com/xqzr2000/Russells_BaseAgent/pull/7)).

## 2026-11-16 · Notebooks that run anywhere

Downloaded notebooks run from the top in Google Colab
([#5](https://github.com/xqzr2000/Russells_BaseAgent/pull/5)).

## 2026-10-22 – 10-24 · Code agent (since removed)

Jack's `fix_code`: OpenCode with a free model fixed and explained pasted code in a
read-only container, and ran it in a second container with no network
([#4](https://github.com/xqzr2000/Russells_BaseAgent/pull/4)). Removed on 2026-11-28 to
make room for a Claude Code sandbox; the runner was kept.

## 2026-10-15 – 10-17 · Chess coach

A handoff agent that teaches beside a board: the board above the chat, board tools for
the coach, then a beginner pass after Russell tried it as someone who has never played
(Black replies by itself, rewind, plain-English narration)
([#3](https://github.com/xqzr2000/Russells_BaseAgent/pull/3)). →
[chess coach](../docs/agents/chess-coach.md)

## 2026-10-11 · Meadow chat room

A meadow background with Jack, the dog the coordinator is named after
([#2](https://github.com/xqzr2000/Russells_BaseAgent/pull/2)). Replaced on 2026-11-22.

## 2026-10-05 – 10-10 · BaseAgent core and the first specialist

The ReAct core, carried over and generalized from the CMU 11-768 Assignment 1 harness,
with a web chat room. Then the data scientist (EDA in a Jupyter kernel, returned as an
`.ipynb`) and the coordinator that delegates to it
([#1](https://github.com/xqzr2000/Russells_BaseAgent/pull/1)).
