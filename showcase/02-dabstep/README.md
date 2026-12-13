# Task 02: DABStep, a data-analyst agent on a public benchmark

**Closed 2026-12-13 after five versions and seven full runs.**

[DABStep](https://huggingface.co/datasets/adyen/DABstep) (Adyen and Hugging Face) is 450
data-analysis questions about one fictional payments company, answered from seven files and
scored right or wrong by a public leaderboard. Jack's data analyst answered all 450
unattended. After each run we studied the wrong answers and the agent's logs, changed the
agent, and ran all 450 again.

## The result

| Version | What changed | Right, of 450 | Rate (95% interval) |
| --- | --- | --- | --- |
| Jack-v1 (Dec 10) | Baseline: tools and answer checks, no skills | 230 | 51.1% (46.5–55.7) |
| Jack-v2 (Dec 11) | A skill for matching records to a rule table; two answer checks | 341 | 75.8% (71.6–79.5) |
| Jack-v3 (Dec 12) | A skill for computing a metric as the documentation defines it | 347 | 77.1% (73.0–80.8) |
| Jack-v4, run twice (Dec 12) | Harness: tested rule-matching helpers; answer checks that stop refusing right answers | 339, 349 | 75.3% (71.1–79.1), 77.6% (73.5–81.2) |
| Jack-v5, run twice (Dec 13) | Harness: helpers that take away three silent mistakes; two skills touched up | **354, 360** | 78.7% (74.6–82.2), 80.0% (76.1–83.4) |

![Questions right in each of the seven runs, with 95% intervals](figures/scores.png)

- **A skill gave the agent the method.** v1 → v2 fixed 124 answers and broke 13: +24.7
  points (95% interval 20.1 to 29.2).
- **A single score turned out to be mostly noise.** The same code run twice (v4) changed the
  result of 42 of the 450 questions and moved the total by 10.
- **The harness made the agent reliable.** v5 changed the tools so that the slips seen in
  the logs could no longer happen silently. Run twice, it changed result on 16 questions
  instead of 42, and was right in both runs on 349 instead of 323 (paired test over all four
  runs, p = 0.0004).

![The same code run twice: v4 against v5](figures/pairs.png)

- **What didn't change.** The questions right in at least one of two runs number 365 for
  both v4 and v5: v5 made the agent do consistently what it could already do sometimes.
  83 questions were never right in any run; most sit in six templates that no round moved,
  and we did not try answers against the leaderboard to move them.

Each full run cost $1.35 to $1.60 in model tokens (GPT-6 Luna): about $10 for all seven.

## Start with the notebook

[`DABStep_Walkthrough.ipynb`](DABStep_Walkthrough.ipynb) is the full account, with every
number computed from our public score files.
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/Russells_BaseAgent/blob/main/showcase/02-dabstep/DABStep_Walkthrough.ipynb)

| If you have | Read in the notebook |
| --- | --- |
| 5 minutes | The result, the chart in §6, the two-run comparison in §8–§9, and §11, "Did the agent get better?" |
| 15 minutes | Add the two task specifications in §1 and the three log excerpts in §2, §7 and §10 |
| 45 minutes | Everything, running the cells; try a question yourself in §1 |

It runs in Colab with no key: it downloads the public benchmark data and our own seven
score files, nothing else.

## More on this task

| File | What's in it |
| --- | --- |
| [`TASK.md`](TASK.md) | The benchmark, why this task, and the rules we kept |
| [`HARNESS.md`](HARNESS.md) | What we built so the agent could do it, each change with the failure it answered and its PR |
| [`RESULTS.md`](RESULTS.md) | All seven runs, the noise level, the v5 prediction scored, what's left, and what we'd do next |
| [`traces/`](traces/) | Excerpts of the agent's own logs on six questions, used in the notebook. Skill text is left out; right answers to scored questions are withheld |
| [`figures/`](figures/) | The two charts above, as the notebook draws them |

The method was first used a month earlier, on judging an agent's charts instead of improving
an agent's answers: [CMU 11-768 Assignment 2](https://github.com/xqzr2000/cmu-11-768-assignment-2), an independent reproduction. `RESULTS.md`
sets the two side by side, including the lesson that had to be learned twice.

The code is in [`evals/dabstep/`](../../evals/dabstep/) (runner, scorer, trajectory report),
[`src/baseagent/agents/analyst/`](../../src/baseagent/agents/analyst/) (the agent) and
[`src/baseagent/datatools/rule_tables.py`](../../src/baseagent/datatools/rule_tables.py)
(the tested helpers).
