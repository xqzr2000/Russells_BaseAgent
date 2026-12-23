# Task 03: what we built so the agent could do it

Each change answers a failure seen on this task, but is written for any database. PR links are to
this repo; skills are in the private knowledge repo and are named, not quoted.

## Running it so the numbers can be trusted

| Change | Why | PR |
| --- | --- | --- |
| The dev / held-out split by database, a lock on the data, and a manifest of what each run ran on (code, skills, data, prompt, tools, settings) | A run must not continue on changed code, and a split made after seeing results is not a held-out set | [#56](https://github.com/xqzr2000/Russells_BaseAgent/pull/56) |
| The runner, scored by the benchmark's own evaluator | We shouldn't grade our own work | [#57](https://github.com/xqzr2000/Russells_BaseAgent/pull/57) |
| Rounds: four runs in one command, a comparison question by question with its noise level, a trajectory report that refuses held-out runs | In v1, 7 of 45 dev questions changed between two identical runs, about as many as a fix moves | [#58](https://github.com/xqzr2000/Russells_BaseAgent/pull/58) |
| Each round's logs and tables pushed to the private skills repo | A review reads the logs, not pasted output | [#58](https://github.com/xqzr2000/Russells_BaseAgent/pull/58), [#59](https://github.com/xqzr2000/Russells_BaseAgent/pull/59) |

## The SQL tools

One analyst with two tool sets, not two agents: Python for DABStep, SQL here.

| Change | Why | PR |
| --- | --- | --- |
| `describe_table`, `run_sql`, `submit_sql` on a read-only connection with a time limit. The submitted query's output *is* the answer, and a query that fails is always refused | The answer can't differ from what the query returns, and a runaway query can't stop a run | [#57](https://github.com/xqzr2000/Russells_BaseAgent/pull/57) |
| `profile_column`: a column's counts, top values, text formats, and spellings of the same value | v1: `/detail` and `/detail/` counted as two pages; years stored with a prefix dropped by a strict cast | [#60](https://github.com/xqzr2000/Russells_BaseAgent/pull/60) |
| The same tools behind a **read-only SQLite MCP server**. The server owns the connection and its limits; the agent keeps its own checks | Tools that other agents can use. Checked as a refactor: the agent sees the same text both ways, and the score did not move | [#63](https://github.com/xqzr2000/Russells_BaseAgent/pull/63) |

## Checking an answer before it leaves

`submit_sql` questions a doubtful answer once, with the reason; the same query sent again is
accepted and flagged.

| Change | Why | What it did |
| --- | --- | --- |
| No rows, or more than 1,000 ([#57](https://github.com/xqzr2000/Russells_BaseAgent/pull/57)) | Usually a filter that doesn't match the data, or a missing step | Rarely needed; right answers came through on the second try |
| The query uses today's date ([#60](https://github.com/xqzr2000/Russells_BaseAgent/pull/60)) | v1: ages computed from the real current date in an old dataset | Never fired, in the v2 round it was added for or in the final runs |
| **The column check** ([#62](https://github.com/xqzr2000/Russells_BaseAgent/pull/62)): the question names a column the query doesn't use, or another date | v3: customers counted by the wrong one of two IDs; delivered orders dated by the purchase | Mixed. Never fired on dev. On held-out: [below](#the-check-that-had-to-be-checked) |

## Knowing what to do

| Change | Why |
| --- | --- |
| Skill `answer-table-shape`, with a short checklist in the prompt | v1: 8 of 39 wrong answers left out an ID or the number behind a ranking, or grouped by a key the question didn't ask for |
| Skill `ties-and-duplicates` | v1: 9 of 39. Tied customers split across score groups; spellings of one value counted apart |
| Skill `choosing-the-column` | v1: 15 of 39. The wrong identifier, date, measure or definition when a table offers several |
| v3: two of those instructions narrowed ([#61](https://github.com/xqzr2000/Russells_BaseAgent/pull/61)) | v2's own side effects. "Duplicates" was read as *remove repeated records*, and "every value asked for" as *return the intermediate steps*. Together they cost about nine answers |
| v4: a wider description for `choosing-the-column` | v3: the skill was right, but was not opened on the questions that needed it. With the new description it was, and both target questions went to 4 of 4 |

A skill's description decides whether it is read at all. In v4, that one text did what the new
check had been built for.

## The check that had to be checked

The column check never fired in v4's four dev runs, so dev showed neither a benefit nor a risk.
Then came databases it had not been tried on:

- It **crashed** on one database with a broken view, and each crash refused the answer
  ([the crash](RESULTS.md#the-crash)). Fixed in [#65](https://github.com/xqzr2000/Russells_BaseAgent/pull/65).
- On the others it questioned 21 submissions. It fixed the values twice (on one
  question, still scored 0 for its labels), turned a right answer wrong once, and 11 times the agent sent the same query again. The other seven changed the query:
  four kept the same values, and three can't be told.
- Four of the 21 were false alarms: it didn't recognise a quoted name such as `"loss_rate_%"`.

[#66](https://github.com/xqzr2000/Russells_BaseAgent/pull/66) fixes the last point, makes the check fail open (if the check itself breaks, the
answer goes through, flagged), and repairs table functions on SQLite 3.40. **It came after the final
test, so its effect on the score is not measured.**
