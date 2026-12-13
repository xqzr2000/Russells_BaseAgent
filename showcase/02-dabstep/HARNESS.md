# Task 02: what we built so the agent could do it

Each change answers a failure seen on this task, but is written for any dataset. PR links
are to this repo; skills are in the private knowledge repo and are named, not quoted.

## Running a benchmark unattended

| Change | Why | PR |
| --- | --- | --- |
| Data download at a pinned revision, the leaderboard's scorer vendored unchanged, a submission check, and a download of our own per-question results only | Every run must use the same data, and other teams' right answers are one folder away | [#41](https://github.com/xqzr2000/Russells_BaseAgent/pull/41) |
| The data analyst: `read_file`, `run_python` in a persistent session, `submit_answer` | The data scientist writes notebooks; a benchmark needs one short exact answer per question, cheaply | [#42](https://github.com/xqzr2000/Russells_BaseAgent/pull/42)–[#44](https://github.com/xqzr2000/Russells_BaseAgent/pull/44) |
| The batch runner: three questions at a time, a cost cap, resumable, one log per question | 450 questions take over an hour; a stopped run must continue, not restart | [#45](https://github.com/xqzr2000/Russells_BaseAgent/pull/45) |
| A run records the commit of the code and of the skills, and refuses to continue on changed code or lost skills | A resumed run on other code would mix two versions under one name. A checkout without the skills submodule used to record the main repo's commit as the skills commit | [#51](https://github.com/xqzr2000/Russells_BaseAgent/pull/51), [#52](https://github.com/xqzr2000/Russells_BaseAgent/pull/52) |

## Checking an answer before it leaves

`submit_answer` refuses an answer once, with the reason; the second try is accepted and
flagged, so a wrong check can't block a question forever.

| Change | Why | PR |
| --- | --- | --- |
| Format check from the question's guidelines; every number and name in the answer must have been printed by the agent's own code | Answers in the wrong shape score zero; answers from thin air shouldn't be submitted | [#42](https://github.com/xqzr2000/Russells_BaseAgent/pull/42)–[#44](https://github.com/xqzr2000/Russells_BaseAgent/pull/44) |
| "Not Applicable" is questioned once; an ACI answer must start with an ACI letter | v1: "Not Applicable" was right 1 time in 18 | [#46](https://github.com/xqzr2000/Russells_BaseAgent/pull/46) |
| Lists are not refused for their length; a format refusal says it is about the writing only; `[E]` is accepted for a one-letter answer | v3: a right list of 414 IDs was refused for being 2,023 characters, and the agent changed its method to make the list shorter. **Our own check cost those questions** | [#49](https://github.com/xqzr2000/Russells_BaseAgent/pull/49) |

## Tools that can't be used wrongly in silence

The method was in a skill from v2. The logs showed the agent knew it and still slipped in
code it wrote fresh for each question, so the method moved into tested functions that are
already imported in the agent's Python session
([`rule_tables.py`](../../src/baseagent/datatools/rule_tables.py)).

| Change | Why | PR |
| --- | --- | --- |
| `filter_rules` and `match_pairs`: records against a rule table, with null, NaN and `[]` all meaning "any value" | v1–v3: a new matcher for every question, about 180 per run, with a wildcard dropped in one field now and then | [#49](https://github.com/xqzr2000/Russells_BaseAgent/pull/49) |
| `add_monthly_metrics`: a group's monthly volume and flagged rate, computed on the full table, the rate **in percent**; a fraction against a `%` condition raises an error | v4: a fraud level of 0.08 compared with `<7.2%` was true and matched the wrong rules; a year's figures were used as a month's | [#51](https://github.com/xqzr2000/Russells_BaseAgent/pull/51) |
| `match_pairs` names its rule column after the rule's ID and carries rule fields and record columns into its output | v4: rule IDs used as list positions, so every amount came from the next rule (8 and 6 questions in the two runs) | [#51](https://github.com/xqzr2000/Russells_BaseAgent/pull/51) |
| `match_pairs` refuses to make two output columns with one name | Found in review before v5: the record's value silently replaced the rule's | [#52](https://github.com/xqzr2000/Russells_BaseAgent/pull/52) |
| The helpers refuse a list where a record has one value; the name-clash error names every column to copy | v5: `account_type` passed as `['H']` matched only the wildcard rules, 68 fee IDs for 86, with no error. Added after the v5 runs; in no scored result | [#PRNUM](https://github.com/xqzr2000/Russells_BaseAgent/pull/PRNUM) |

The percent guard never fired in v5: with the monthly helper, the agent no longer had a
fraction to pass. The name-clash error fired in 13 questions; the agent recovered every time.

## Knowing what to do

| Change | Why | PR |
| --- | --- | --- |
| Skill `rule-table-matching`: check every condition field, empty means any, apply every matching rule, add no conditions | v1: one rule picked by an invented tie-break; empty fields read as "no match" | [#46](https://github.com/xqzr2000/Russells_BaseAgent/pull/46), knowledge repo |
| Skill `metric-definitions`: compute a rate the way the documentation defines it | v2: fraud "rates" counted payments where the manual defines a share of volume | knowledge repo |
| Both skills touched up: what "affected" means in a what-if; a "percentage of transactions" counts transactions | v4: each misreading appeared in one of two identical runs | knowledge repo |

## Seeing what the agent did

| Change | Why | PR |
| --- | --- | --- |
| `make dabstep-regress`: rerun questions our last submission got right | A fix must not break what worked | [#46](https://github.com/xqzr2000/Russells_BaseAgent/pull/46) |
| `make dabstep-traj`: every refusal with the refused and final answers and which was right; helper use; the questions that flipped between two runs | Up to v3 we read answers and summaries. The logs told a different story | [#49](https://github.com/xqzr2000/Russells_BaseAgent/pull/49) |
| The report counts plain filters on the rule table, counts the monthly helper apart from the matching helpers, and lists questions that mix a helper with a hand filter | "Own matcher: 0" had hidden filters that drop wildcards; counting a new helper as "helper use" would have flattered v5 | [#51](https://github.com/xqzr2000/Russells_BaseAgent/pull/51), [#52](https://github.com/xqzr2000/Russells_BaseAgent/pull/52) |

Two of these were fixes to our own measuring. As in task 01, checking the checker was part
of the work.
