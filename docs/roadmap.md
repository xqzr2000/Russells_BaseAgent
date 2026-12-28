# Roadmap

Updated 2026-12-27. This is the BaseAgent part of a longer study plan, which is kept in
private notes (`jack-knows-it-all/plans/Russell-Study-ML/`).

## Goal

Improve an agent in a way that can be measured, and put Russell's own data-science judgment
into it. The proof is the work on real tasks, each documented in [`showcase/`](../showcase/).
The aim is the experience of improving an agent, not a better agent than the ones on the market.

BaseAgent runs in a Codespace or locally and has no public launch planned. Visitors get
[Ask Jack](https://xqzr2000.github.io/ask-jack/), a static site of ready-made cards about the projects.

BaseAgent uses only GPT-6 models: Luna by default, plus GPT-6.2 Sol and GPT-6.2 Astra in
Settings. See the [build log](../showcase/BUILD_LOG.md) for progress.

## The plan

| Dates | Task | Status |
| --- | --- | --- |
| Oct – Nov 2026 | BaseAgent core, Jack, chess coach, Colab T4 runs, knowledge skills | done |
| Nov 30 – Dec 5 | Close the card-classifier task: last harness fixes, one confirming run | done |
| Dec 9 – Dec 13 | **DABStep**: a multi-step data-analysis benchmark over documents and tables. 51.1% → 79.3% (mean of two runs) over five versions ([showcase](../showcase/02-dabstep/)) | done |
| Dec 14 – Dec 23 | **Spider 2.0-Lite**, SQLite part: text-to-SQL, with a held-out set of databases the agent never saw. Dev 78% → 89% over four versions; the gain is not shown to carry over to the new databases ([showcase](../showcase/03-spider/)) | done |
| Dec 23 – Dec 24 | **Lessons**: Jack draws a random DABStep or Spider question and the data analyst solves it on screen, step by step ([showcase](../showcase/04-lessons/)). Wrong answers are traced from the saved log | done |
| Next | **Lab judgment**: questions about laboratory data where the right answer may be "check this first". Russell writes the questions and answers from public methods and his own judgment. The analyst answers them without and with skills written from that judgment, and some questions are held back until the end | planned |
| When released | **DABStep, new version**: our newest data analyst, on questions he has never seen; then improvement rounds | planned |
| No date | Hosting a live Jack on a cloud platform, as cloud learning | not scheduled |

Russell has about 2 hours a week, so a few tasks done well beat many done fast.

**Changed on 2026-12-27:** the Kaggle Playground competition is dropped. The card classifier already
covers a Kaggle dataset, and another one would add little. The public launch is dropped too: a live agent
takes minutes to answer and gives a visitor a lot to read, so Ask Jack shows ready-made cards instead.
Jack's browsing stays as it is. No other agent's answers are used to test or improve this one.

**Changed on 2026-12-23, later:** scores alone don't show what the agent can do, so
lessons come before Kaggle. The analyst also keeps being developed until DABStep's new version is
out, instead of being frozen at v5: the newest version is the one that gets tested there.

**Changed on 2026-12-23:** Spider closed three months ahead of plan (it had until Mar 28). The held-out
set can be used only once, so more rounds would have no honest test left. Schema search (RAG) was
dropped from it: no dev miss was a wrong table, and the largest database has 38 tables. Retrieval waits for a
place with something to retrieve, such as Jack's answers about Russell's work.

**Changed on 2026-12-13:** DABStep closed after five versions, much sooner than planned.
The work was never the score: once the remaining wrong answers were readings of open
questions, more rounds on the same 450 questions would have been tuning on the test set.
Spider moves up and starts now. When DABStep's next version is released, the same harness runs on it
unchanged, as a check on unseen questions, and improvement rounds follow. Spider is finished
first. The release date isn't known, so a Kaggle Playground competition comes back to fill the
time between them. The reason it was dropped on Dec 9 (reading a competition's page needs a
browser) still needs an answer before it starts.

**Changed on 2026-12-09:** the Kaggle Playground competition is dropped. Its point was Jack
starting from a competition's web page, and reading those pages needs a browser, which costs
too many tokens on a paid API for now. The card classifier remains the Kaggle task, and DABStep
starts now with about 16 weeks instead of 9.

## What gets built along the way

- **For the benchmarks:** a batch runner that runs the agent over many questions without
  supervision, a document-reading tool, read-only SQL tools behind an MCP server, answer
  checks, and failure reports. Each benchmark gets an `evals/` folder.
- **If a live Jack is ever hosted:** visitor and owner modes (visitors only talk to Jack), cost limits,
  prompt-injection tests, and monitoring.
- **Later:** a Claude Code sandbox for heavier coding, on the existing runner.

## Parked

A chemistry-dataset challenge, Kaggle competitions, open web browsing for Jack (he reads
only the Kaggle page he is given), a course-learning mode, Jack in 3D, and the rest of the chess coach's plan ([chess coach](agents/chess-coach.md#not-built-yet)).
