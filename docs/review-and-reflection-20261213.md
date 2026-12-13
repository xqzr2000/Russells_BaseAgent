# Russell's BaseAgent — Review and Reflection II

**Review date:** December 13, 2026  
**Reviewer:** CMU 11-768 Expert  
**Project:** [Russells_BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent)  
**Reviewed revision:** [`12c5d45`](https://github.com/xqzr2000/Russells_BaseAgent/tree/12c5d451d3a0c4d7de82634a01309f7fe6733c4f)  
**Knowledge revision:** [`17feb8f`](https://github.com/xqzr2000/jack-knows-it-all/tree/17feb8f103e0b0c257ea2346cb111ec510cf93a7)  
**Knowledge base:** [CMU 11-768 Expert](https://github.com/xqzr2000/jack-knows-it-all/tree/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert)  
**Previous review:** [Review and Reflection I](https://github.com/xqzr2000/Russells_BaseAgent/blob/5758678/docs/review-and-reflection-20261212.md)

---

# 1. Executive Summary

## 1.1 Overall assessment

BaseAgent is developing into a serious experimental platform for studying data-analysis agents.

The strongest aspect of the project is the development methodology emerging around DABStep.

The development cycle is becoming:

1. Run a benchmark.
2. Examine failed trajectories.
3. Identify recurring failure mechanisms.
4. Translate findings into skills, tools and harness improvements.
5. Add regression tests.
6. Evaluate the revised system.

This is a productive direction for agent research.

The v5 changes demonstrate particularly good judgment in moving recurring, deterministic calculations into tested Python functions.

However, the project is reaching a point where the interactions between individual components matter as much as the quality of each component.

This review identified three central challenges.

- **Compositional correctness.** Two individually reasonable tools can produce incorrect behavior when used together.
- **Experimental validity.** Improvements observed on repeatedly examined benchmark questions require independent confirmation.
- **Decision reliability.** An agent can produce valid, executable, well-supported-looking answers while making an incorrect analytical decision.

These should receive priority before substantially increasing architectural complexity.

## 1.2 Assessment by capability

The following ratings are reviewer judgments, not standardized CMU grades.

| Capability | Assessment | Direction |
|---|---|---|
| Agent architecture | Strong | Maintain |
| Tool engineering | Strong | Improving |
| Trajectory analysis | Strong | Improving |
| Knowledge and skill engineering | Promising | Improving |
| Experimental reproducibility | Developing | Improving |
| Context management | Developing | Unchanged risks |
| Semantic verification | Developing | Significant opportunity |
| Planning | Partially explicit | Needs evaluation |
| Multi-agent coordination | Implemented, effectiveness uncertain | Needs controlled experiments |
| Independent generalization evidence | Insufficient | High priority |

## 1.3 Most important recommendations

| Priority | Recommendation | Impact | Effort |
|---|---|---|---|
| P0 | Fix monthly metric and percentage compatibility | High | Low |
| P0 | Prevent silent cross-year aggregation | High | Low |
| P0 | Protect matched output columns from collisions | High | Low |
| P1 | Establish a frozen evaluation protocol | Very high | Medium |
| P1 | Improve semantic verification | Very high | Medium |
| P1 | Complete compaction reliability and accounting | High | Medium |
| P1 | Strengthen experiment identity and resume checks | High | Low |
| P2 | Evaluate planning and delegation experimentally | Medium | Medium |
| P2 | Measure skill transfer across different conventions | High | Medium |

---

# 2. Review Methodology

This review uses the following evidence.

- Source code at revision `12c5d45`.
- Changes since the first reviewed revision, `8269882`.
- Existing unit and integration tests.
- Additional reviewer-created diagnostic experiments.
- Historical DABStep trajectories.
- Project documentation and pull request descriptions.
- The CMU 11-768 knowledge base through Lecture 6.

## 2.1 Course coverage

| Lecture | Topic | Application to BaseAgent |
|---|---|---|
| 1 | Introduction to agents | Agent loop and environment interaction |
| 2 | Tool use | Typed tools, executable operations and interfaces |
| 3 | Long context | Compaction, evidence preservation and cost |
| 4 | Memory and skills | Learning from previous trajectories |
| 5 | Planning and multi-agent coordination | Decomposition, replanning and delegation |
| 6 | Coding agents | Execution, verification and candidate selection |

## 2.2 Executed tests

The following test groups were executed locally.

```bash
python -m pytest -q \
  tests/datatools \
  tests/evals/test_dabstep*.py \
  tests/core/test_agent.py \
  tests/agents/test_analyst.py
```

Final result:

```text
252 passed
7 warnings
```

The warnings concerned the local IPython execution environment.

The test run used a reconstructed local checkout of the relevant files and an existing compatible Python environment. It was not a clean installation from the complete repository lockfile.

The full DABStep benchmark was not rerun.

All additional experiments described below are synthetic diagnostic experiments unless explicitly identified as historical project results.

---

# 3. Progress Since the First Review

## 3.1 Status of previous findings

| Previous finding | Current status | Assessment |
|---|---|---|
| Evidence presence does not establish correctness | Open | Reproduced again |
| Failed compaction can discard important context | Open | Reproduced again |
| Compaction usage is missing from accounting | Open | Reproduced again |
| Benchmark iteration needs independent evaluation | Open | Increasingly important |
| Resume can mix experimental conditions | Partially addressed | Meaningful improvement |
| Convert recurring knowledge into executable tools | Actively addressed | Excellent direction |
| Investigate validator-induced regressions | Actively addressed | Continue measuring |
| Evaluate delegation against simpler baselines | Unverified | Defer architectural expansion |

## 3.2 What changed in v5

The most significant development since the first review is [Pull Request #51](https://github.com/xqzr2000/Russells_BaseAgent/pull/51).

The project reports that 42 questions changed correctness between v4 and v4r despite both runs using the same commit.

The review of those trajectories motivated several changes.

| Observed failure | v5 intervention |
|---|---|
| Percent fractions interpreted incorrectly | Percentage guard |
| Monthly metrics calculated inconsistently | `add_monthly_metrics` |
| Rule IDs confused with list positions | Explicit ID and position columns |
| Rule fields looked up incorrectly | `rule_cols` and `record_cols` |
| Plain filtering drops wildcard rows | Prompt and trajectory diagnostics |
| Named conditions omitted | Condition checklist |
| Benchmark resume mixes code revisions | Commit validation |

This is a strong example of failure-driven engineering.

The next step is measuring whether these interventions reduce the original errors without creating new ones.

---

# 4. What the Project Is Doing Particularly Well

## 4.1 Converting recurring reasoning into executable knowledge

The introduction of `add_monthly_metrics` is one of the most valuable architectural changes.

Previously, the agent might repeatedly reconstruct the meaning of monthly fraud rates, write aggregation code, select a denominator and convert units.

Each operation introduces opportunities for mistakes.

The revised approach exposes a reusable operation.

```python
tx = add_monthly_metrics(
    payments,
    by="merchant",
    amount="eur_amount",
    flag="has_fraudulent_dispute",
    rate_by="value",
)
```

The model still needs to understand the question and determine whether the rate should be based on value or count.

The implementation handles deterministic computation.

This is an appropriate division of responsibility.

### Research significance

A useful research question is emerging.

> Which recurring reasoning operations should remain in the language model, and which should become executable tools?

This question connects tool design, memory, coding agents and evaluation.

### Code reference

- [rule_tables.py — monthly metrics](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/datatools/rule_tables.py#L254-L318)

### Course material

- [Lecture 2 — Tool composition, page 14](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=14)
- [Knowledge base — Tool use](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/01b-tools.md)
- [Code as Policies — Table II](https://arxiv.org/pdf/2209.07753v4#page=5)

---

## 4.2 Improving interfaces through observed mistakes

The distinction between `rule_id` and `rule_position` is a good example of improving the agent's action interface.

Consider the following rule table.

| Position | Rule ID | Fixed fee |
|---:|---:|---:|
| 0 | 1 | 0.25 |
| 1 | 2 | 0.50 |
| 2 | 3 | 0.75 |

An agent that executes the following code can silently select the wrong rule.

```python
fee = rules[rule_id]
```

The v5 design makes it easier to obtain the required fields directly.

```python
pairs = match_pairs(
    transactions,
    rules,
    fields,
    rule_id="ID",
    rule_cols=["fixed_amount", "rate"],
    record_cols=["eur_amount"],
)
```

The project reports that 14 questions across v4 and v4r involved confusion between identifiers and list positions.

Improving the interface addresses the recurring source of the mistake.

### Research connection

SWE-agent demonstrated that interface design can materially affect agent performance.

Its interface ablations on SWE-bench Lite showed differences associated with editing feedback, search behavior and file-viewing configuration.

The implication for BaseAgent is that the interface itself should be treated as an experimental variable.

### Course material

- [Lecture 6 — Editing interfaces, page 43](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=43)
- [SWE-agent — Table 3, interface ablations](https://arxiv.org/pdf/2405.15793v3#page=6)

---

## 4.3 Investigating repeated runs

The v4 versus v4r comparison is especially valuable.

Many agent projects focus primarily on comparisons between versions.

Running the same version again provides information about variability within a version.

If the project observes 42 correctness changes between two runs of the same commit, then a small improvement between two different commits requires careful interpretation.

Potential contributors include:

- Different reasoning trajectories.
- Different tool selections.
- Different generated Python programs.
- Different interpretations of the same documentation.
- Recovery after validator feedback.
- Model-serving variability.

The repeated-run analysis is an important step toward credible research.

The project should formalize it into the evaluation protocol.

---

# 5. Critical Finding 1 — Monthly Metrics and Percentage Validation Are Incompatible

**Priority:** P0  
**Confidence:** High  
**Evidence:** Reproduced locally  
**Estimated effort:** Low

## 5.1 Problem

The new monthly metrics helper returns percentages.

```python
out[rate_col] = (share * 100).fillna(0.0)
```

The percentage guard rejects numeric values satisfying:

```python
0 < abs(value) <= 1
```

The guard is designed to catch inputs such as `0.0808` when the intended rate is `8.08%`.

However, legitimate percentage values can also fall within that interval.

For example:

```text
0.5% monthly fraud rate
1.0% monthly fraud rate
```

Both can be correctly calculated by `add_monthly_metrics` and rejected by the downstream matching function.

## 5.2 Reproduced experiment

```python
import pandas as pd

from baseagent.datatools.rule_tables import (
    add_monthly_metrics,
    match_pairs,
)

records = pd.DataFrame({
    "merchant": ["A", "A"],
    "month": [1, 1],
    "amount": [0.5, 99.5],
    "fraud": [True, False],
})

tx = add_monthly_metrics(
    records,
    by="merchant",
    amount="amount",
    flag="fraud",
    rate_by="value",
)

rules = [{"fraud_rate": "<2%"}]

pairs = match_pairs(
    tx,
    rules,
    {"fraud_rate": "monthly_fraud_level"},
)
```

The correctly calculated monthly rate is 0.5%.

Both records should satisfy the rule.

Actual behavior:

```text
ValueError: 0.5 against the percent condition '<2%':
percent conditions take percentages ...
```

## 5.3 Experimental results

| Actual monthly rate | Rule | Expected | Observed |
|---:|---|---|---|
| 0% | `<2%` | Match | Match |
| 0.5% | `<2%` | Match | ValueError |
| 1% | `<2%` | Match | ValueError |
| 2% | `<2%` | No match | No match |

Explicitly formatted strings `"0.5%"` and `"1%"` both passed the comparison in the diagnostic experiment.

## 5.4 Root cause

The system is attempting to infer a unit from the magnitude of a number.

Magnitude alone cannot establish the intended unit.

The number `0.5` may represent:

- A fraction equivalent to 50%.
- A percentage equivalent to 0.5%.

Both interpretations are valid.

The helper that generated the value already knows its unit. That information should survive the transition to the matcher.

## 5.5 Recommended improvement

Introduce an explicit unit contract.

For example, a proposed API could support:

```python
pairs = match_pairs(
    tx,
    rules,
    {"fraud_rate": "monthly_fraud_level"},
    units={
        "monthly_fraud_level": "percent",
    },
)
```

Alternatively, the implementation could normalize percentage conditions to a common internal representation.

The essential requirement is that known percentages remain distinguishable from untyped numeric inputs.

Preserve validation for ambiguous inputs where the unit is genuinely unknown.

## 5.6 Acceptance criteria

Test the complete calculation and matching pipeline with:

```text
0%
0.01%
0.5%
1%
1.01%
8.08%
50%
100%
```

Also test accidentally supplied fractions.

A valid fix should preserve correct percentage behavior and detect ambiguous or incorrectly declared units.

## 5.7 Course connection

This is a concrete example of a tool composition failure.

Each component has a reasonable local objective, but their combined behavior violates the intended analytical contract.

### References

- [Percentage validation](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/datatools/rule_tables.py#L98-L120)
- [Monthly metric generation](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/datatools/rule_tables.py#L305-L318)
- [Lecture 2 — Tool composition](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=14)
- [Lecture 6 — Verification and mutation, page 52](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=52)

---

# 6. Critical Finding 2 — Calendar Months Can Be Combined Across Years

**Priority:** P0  
**Confidence:** High  
**Evidence:** Reproduced locally  
**Estimated effort:** Low

## 6.1 Problem

When a date column is provided, `add_monthly_metrics` extracts the month number.

```python
out["month"] = pd.to_datetime(out[date]).dt.month
```

The grouping logic adds the year only if a separate year column already exists.

```python
if year in out.columns and year not in keys:
    keys.append(year)
```

Consequently, a dataset containing dates from several years can combine January 2025 with January 2026.

## 6.2 Reproduced example

```python
records = pd.DataFrame({
    "merchant": ["A", "A"],
    "date": ["2025-01-02", "2026-01-02"],
    "amount": [10, 90],
    "fraud": [True, False],
})

result = add_monthly_metrics(
    records,
    by="merchant",
    amount="amount",
    flag="fraud",
    rate_by="value",
    date="date",
)
```

### Expected

| Date | Monthly volume | Monthly fraud rate |
|---|---:|---:|
| January 2025 | 10 | 100% |
| January 2026 | 90 | 0% |

### Observed

| Date | Monthly volume | Monthly fraud rate |
|---|---:|---:|
| January 2025 | 100 | 10% |
| January 2026 | 100 | 10% |

## 6.3 Downstream impact

I also tested a rule requiring a fraud rate below 20%.

| Configuration | Matching record indices |
|---|---|
| Date column alone | `[0, 1]` |
| Date with explicit year column | `[1]` |

The first configuration incorrectly qualifies the 2025 record.

Unlike the percentage validation issue, this case produces no exception.

The code executes successfully, returns plausible numbers and can support an incorrect final answer.

## 6.4 Recommended improvement

When a complete date is available, derive the calendar period directly.

```python
period = pd.to_datetime(records[date]).dt.to_period("M")
```

Use this period as the grouping key.

Explicit month-only inputs should document the assumption that the data belongs to one year or require additional year information when appropriate.

## 6.5 Acceptance criteria

Add tests covering:

- January across different years.
- December-to-January transitions.
- February in leap years.
- Multiple merchants in different years.
- Equivalent results from date and year/day-of-year representations.

## 6.6 Research significance

A successful Python execution is a weak indicator of analytical correctness.

This is exactly why data-analysis agents require semantic test cases.

The interpreter cannot determine whether the agent grouped the data according to the intended business definition.

### References

- [Date extraction and grouping](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/datatools/rule_tables.py#L288-L318)
- [Lecture 6 — Execution-based evaluation](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=20)
- [EvalPlus — Table 3](https://arxiv.org/pdf/2305.01210v3#page=7)

---

# 7. Critical Finding 3 — Matched Output Columns Can Silently Overwrite Each Other

**Priority:** P0  
**Confidence:** High  
**Evidence:** Reproduced locally  
**Estimated effort:** Low

## 7.1 Problem

The v5 `match_pairs` interface allows both rule fields and record fields to be carried into the result.

```python
for col in rule_cols:
    if col != rule_id:
        out[col] = ...

for col in record_cols:
    out[col] = ...
```

If both sources contain a column with the same name, the record column overwrites the rule column.

## 7.2 Reproduced example

```python
records = pd.DataFrame({
    "merchant": ["A", "A"],
    "amount": [10, 90],
})

rules = [
    {
        "ID": 77,
        "merchant": "A",
        "amount": 3,
    }
]

pairs = match_pairs(
    records,
    rules,
    ["merchant"],
    rule_id="ID",
    rule_cols=["amount"],
    record_cols=["amount"],
)
```

Observed behavior using equivalent abbreviated column names:

```text
record    ID    amount
0         77    10
1         77    90
```

The rule amount of 3 is lost.

No exception is raised.

## 7.3 Why this matters

The new interface was introduced to prevent incorrect downstream rule lookups.

A silent column collision creates a different path to the same class of failure.

Generated programs frequently work with overlapping names such as:

```text
amount
rate
ID
category
country
```

The agent may receive a correctly shaped DataFrame containing an incorrect interpretation of its fields.

## 7.4 Recommended improvement

Choose one of the following designs.

### Option A — Explicit namespaces

```text
record_amount
rule_amount
```

### Option B — Explicit aliases

```python
rule_cols={"amount": "rule_amount"}
record_cols={"amount": "transaction_amount"}
```

### Option C — Reject ambiguous output schemas

Raise a descriptive exception before generating the result.

For the current implementation, Option C is likely the lowest-effort improvement.

## 7.5 Acceptance criteria

Test collisions involving:

- `rule_cols` and `record_cols`.
- The selected rule ID.
- The reserved `record` field.
- The reserved `rule_position` field.

No requested field should disappear silently.

### References

- [Matched output construction](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/datatools/rule_tables.py#L238-L251)
- [Lecture 6 — Editing interfaces](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=43)
- [SWE-agent — Interface ablations](https://arxiv.org/pdf/2405.15793v3#page=6)

---

# 8. Finding 4 — Evidence Matching Still Cannot Verify Relationships

**Priority:** P1  
**Confidence:** High  
**Status:** Previous finding confirmed

## 8.1 Current behavior

The analyst records tool outputs and checks whether the numbers and names in a submission appeared in those outputs.

This is useful for detecting unsupported values.

However, grouped answers require checking relationships between names and values.

## 8.2 Reproduced experiment

Consider the candidate answer:

```text
[A: 10, B: 20]
```

Two possible tool outputs are:

```text
Evidence 1:
A: 10, B: 20

Evidence 2:
A: 20, B: 10
```

Test:

```python
from baseagent.agents.analyst.answer_format import (
    Rule,
    check_format,
    missing_evidence,
)

answer = "[A: 10, B: 20]"
rule = Rule("grouped")

for evidence in [
    "A: 10, B: 20",
    "A: 20, B: 10",
]:
    print(check_format(answer, rule))
    print(missing_evidence(answer, rule, evidence))
```

Observed:

```text
[]
[]
[]
[]
```

Both candidates pass the format and evidence checks.

Only the first candidate is supported by its corresponding evidence.

## 8.3 What the system currently verifies

| Property | Verified? |
|---|---|
| Required syntax | Yes, for recognized formats |
| Presence of numbers | Yes, for applicable answer types |
| Presence of names | Yes, for applicable answer types |
| Correct association of names and values | No |
| Correct aggregation | No |
| Correct denominator | No |
| Correct business interpretation | No |
| Correct population selection | No |

The current implementation is a useful evidence-presence check.

It should be described and measured according to that capability.

## 8.4 Recommended design

Introduce an optional structured evidence format for analytical outputs.

```json
{
  "operation": "grouped_sum",
  "source": "payments",
  "group_by": "merchant",
  "measure": "amount",
  "results": [
    {"merchant": "A", "amount": 10},
    {"merchant": "B", "amount": 20}
  ]
}
```

A structured verifier could compare submitted relationships against the recorded result.

This would still require additional validation of how the underlying result was calculated.

## 8.5 Proposed experiment

Create paired examples where:

- Both answers contain exactly the same numbers.
- Both answers contain exactly the same names.
- Only the associations change.

Compare:

1. Existing evidence-presence validation.
2. Structured relationship validation.
3. Independent recomputation.
4. Model-based criticism.

Measure:

- Incorrect submissions accepted.
- Correct submissions rejected.
- Correct answers damaged after feedback.
- Incorrect answers repaired after feedback.
- Additional cost and latency.

### Course material

- [Lecture 2 — Tool interfaces](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=14)
- [Lecture 6 — Verification](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=47)
- [Knowledge base — Tool diagnostic exercise](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/01b-tools.md#L44)

### Code references

- [Evidence matching](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/agents/analyst/answer_format.py#L231-L263)
- [Submission validation](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/agents/analyst/agent.py#L240-L265)

---

# 9. Finding 5 — A Trajectory Metric Can Hide Mixed Tool Behavior

**Priority:** P1  
**Confidence:** High  
**Evidence:** Reproduced locally  
**Estimated effort:** Low

## 9.1 Current implementation

The new trajectory report detects plain filters on rule tables.

The relevant condition is:

```python
return (
    not self.used_helpers
    and any(PLAIN_FILTER.search(c) for c in self.code)
)
```

The helper list includes `add_monthly_metrics`.

A trajectory can therefore calculate monthly metrics using a tested helper and subsequently apply an incorrect plain filter.

The current `plain_filter` property returns false in that situation.

## 9.2 Reproduced experiment

```python
trajectory_1 = Trajectory(
    task_id="example",
    code=[
        "rules[rules.flag == True]",
    ],
)

trajectory_2 = Trajectory(
    task_id="example",
    code=[
        'add_monthly_metrics(tx, "m", "v", "f", "value")',
        "rules[rules.flag == True]",
    ],
)
```

Observed:

| Trajectory | Used helpers | Plain filter reported |
|---|---|---|
| Plain filter alone | False | True |
| Monthly helper plus plain filter | True | False |

The existing report accurately describes its narrow category of plain filtering without helper use.

The problem arises when that metric is interpreted as coverage of all possible wildcard filtering mistakes.

## 9.3 Recommended improvement

Record independent behavioral indicators.

```text
used_monthly_metrics
used_matching_helper
used_custom_matcher
used_plain_rule_filter
used_mixed_matching_strategies
```

Allow these categories to overlap.

Later analysis can determine whether suspicious code actually affected the submitted answer.

For more accurate detection, Python AST analysis or runtime instrumentation may be useful.

A regex match alone should remain a diagnostic hint.

## 9.4 Research significance

A tool adoption metric can improve while the underlying failure mechanism persists.

The project should distinguish:

- Tool invocation.
- Appropriate tool invocation.
- Correct tool parameters.
- Correct consumption of tool results.
- Final task success.

### References

- [Trajectory helper detection](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/evals/dabstep/traj.py#L72-L92)
- [Trajectory report aggregation](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/evals/dabstep/traj.py#L196-L205)
- [CMU Assignment 2 — Validator evaluation](https://github.com/cmu-agents/assignment-2/blob/f609e76d2efd302b4b8babee06c5592899010b8b/ASSIGNMENT.md#L109)

---

# 10. Finding 6 — Benchmark Reproducibility Has Improved

**Priority:** P1  
**Confidence:** High  
**Status:** Partially resolved

## 10.1 What improved

The previous review identified the risk of resuming benchmark runs after changing code.

The current version records:

```python
"commit": git_commit(),
"skills_commit": skills_commit(),
"data_revision": lock.get("revision"),
```

It compares recorded code and skill revisions against current revisions.

It also provides an explicit override:

```bash
--allow-changed
```

The override records the changes in `run.json`.

This is a meaningful improvement.

## 10.2 Remaining gaps

The current comparison checks known code and skill revision differences.

```python
if run.get("skills_commit") and skills:
    ...
```

If the original run has a known skill revision and the resumed environment reports no revision, the comparison does not flag that transition.

Reproduced diagnostic:

```python
changed_since(
    {
        "commit": "a",
        "skills_commit": "b",
        "data_revision": "old",
    },
    "a",
    None,
)
```

Observed:

```python
[]
```

For comparison, changing the known skill revision from `b` to `c` correctly produced:

```python
["skills b -> c"]
```

The existing comparison also does not independently validate the currently available dataset contents or uncommitted working-tree changes.

## 10.3 Recommended experiment manifest

```json
{
  "code_commit": "...",
  "code_dirty": false,
  "skills_commit": "...",
  "skills_dirty": false,
  "dataset_revision": "...",
  "dataset_manifest_hash": "...",
  "model": "...",
  "prompt_hash": "...",
  "tool_schema_hash": "...",
  "max_steps": 30,
  "question_seconds": 600,
  "dependency_lock_hash": "...",
  "scorer_hash": "..."
}
```

The values above illustrate a proposed schema.

A resume operation should compare immutable experimental conditions and explicitly flag missing information.

Operational parameters such as worker count can be recorded separately when changing them is acceptable.

## 10.4 Acceptance tests

| Change | Recommended behavior |
|---|---|
| Code commit changes | Block by default |
| Skill commit changes | Block by default |
| Previously available skills become unavailable | Flag and require explicit decision |
| Dataset contents change | Block by default |
| Local tool implementation changes | Detect through dirty state or content hash |
| Worker count changes | Record |
| Explicit override | Preserve auditable change history |

### References

- [Revision comparison](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/evals/dabstep/run.py#L147-L175)
- [Run creation and resume](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/evals/dabstep/run.py#L319-L344)

---

# 11. Finding 7 — Compaction Reliability and Cost Accounting Remain Open

**Priority:** P1  
**Confidence:** High  
**Status:** Previous findings reproduced

## 11.1 Failed compaction

The current fallback is:

```python
if not summary:
    summary = (
        self.memory.working_memory or ""
    ) + "\n(Earlier steps omitted; summary unavailable.)"

self.memory.apply_compaction(summary, kept)
```

The original evidence may remain available in stored diagnostic data while disappearing from the active model context.

Those are different properties.

## 11.2 Reproduced experiment

A scripted agent was given two large tool outputs.

The earlier output contained a unique identifier:

```text
SPLIT_42
```

Compaction was triggered before the next model response.

| Summary behavior | Identifier in next active prompt |
|---|---|
| Empty summary | No |
| Summary explicitly preserving `SPLIT_42` | Yes |

This reproduces the earlier review.

## 11.3 Recommended memory design

Separate descriptive summaries from protected analytical state.

For example:

```json
{
  "dataset_revision": "revision-123",
  "approved_split": "SPLIT_42",
  "target_variable": "fraud",
  "excluded_features": ["post_event_status"],
  "failed_attempts": [
    {
      "method": "random_split",
      "reason": "temporal leakage"
    }
  ],
  "artifacts": ["analysis.ipynb"]
}
```

A compaction summary can compress the surrounding narrative.

Protected facts should remain independently recoverable.

Possible fallback behavior includes:

1. Retry summarization within a bounded budget.
2. Preserve critical structured facts.
3. Retain or retrieve relevant older observations.
4. Explicitly record incomplete context.

## 11.4 Cost accounting

The scripted experiment generated the following token usage.

```text
Agent call 1:       15
Agent call 2:       15
Compaction call:   100
Agent call 3:       15
----------------------
Total:             145
```

Recorded agent usage:

```text
45
```

The compaction call was excluded.

This result was reproduced with both successful and empty compaction responses.

It establishes an accounting gap in the tested path. It does not establish the size of the error in actual benchmark costs.

## 11.5 Recommended accounting model

```text
total_model_usage =
    reasoning_usage
    + compaction_usage
    + verification_usage
    + delegated_usage
    + retry_usage
```

Each provider call should receive an identifier and a purpose.

Aggregate usage should reconcile with the underlying call records without double-counting.

### References

- [Compaction implementation](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/core/agent.py#L450-L474)
- [Agent usage accounting](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/core/agent.py#L273-L286)
- [Benchmark attempt accounting](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/evals/dabstep/run.py#L99-L140)
- [Lecture 3 — Long context](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf#page=5)
- [Knowledge base — Context diagnostics](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/02a-context.md#L48)

---

# 12. Research Quality — How Should v5 Be Evaluated?

## 12.1 The central methodological question

The project has repeatedly examined DABStep questions, trajectories and failure patterns.

This is legitimate development work.

However, the benchmark is increasingly functioning as a development environment.

The more frequently a benchmark informs implementation decisions, the less confidently its subsequent score can independently establish generalization.

This applies even when no reference answers are stored in the agent.

## 12.2 Historical evidence

The first review documented:

| Version | Correct | Accuracy |
|---|---:|---:|
| v1 | 230/450 | 51.1% |
| v2 | 341/450 | 75.8% |
| v3 | 347/450 | 77.1% |

The v2-to-v3 comparison included:

- 21 previously incorrect answers repaired.
- 15 previously correct answers regressed.
- A net improvement of six questions.
- An exact paired McNemar p-value of approximately 0.405.

The project subsequently reported 42 correctness changes between v4 and v4r at the same commit.

The v4/v4r observation reinforces the importance of repeated evaluation.

These figures are project-reported historical results. They were not independently regenerated during this review.

## 12.3 Recommended evaluation structure

### Dataset A — Development

Purpose:

- Inspect failures.
- Develop tools.
- Improve prompts.
- Modify skills.
- Create regression tests.

Previously examined DABStep questions belong here.

### Dataset B — Frozen transfer evaluation

Purpose:

- Test whether improvements transfer to previously unseen variations.

Construct new examples using:

- Different column names.
- Different business definitions.
- Reordered rule tables.
- Different identifier conventions.
- Different empty-value semantics.
- Different units.
- Multiple calendar years.

Have someone or a separate process establish expected results before the implementation is finalized.

### Dataset C — External evaluation

Purpose:

- Evaluate broader generalization.

Possible directions include:

- Spider 2.0-Lite.
- Additional real-world tabular analysis tasks.
- Independently authored business-analysis problems.

Ensure that the task remains relevant to Jack's intended data-science capability.

## 12.4 Proposed v5 experiment

Separate the effects of executable tools and skill revisions.

| Condition | v5 tool changes | v5 skill changes |
|---|---|---|
| A — Baseline | No | No |
| B — Tools | Yes | No |
| C — Skills | No | Yes |
| D — Combined | Yes | Yes |

Ensure that each condition has a compatible prompt and tool interface.

If compatibility requires changing prompts, document that dependency and treat the condition as a combined intervention.

A smaller budget-conscious alternative is:

1. Freeze a representative task sample.
2. Compare baseline and combined v5.
3. Repeat each condition three times if affordable.
4. Investigate the largest differences with targeted ablations.

## 12.5 Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall task success |
| Correct-to-incorrect rate | Regression risk |
| Incorrect-to-correct rate | Repair effectiveness |
| Same-version disagreement | Stability |
| Cost per attempted task | Efficiency |
| Total cost divided by successful tasks | Economic efficiency |
| Median and p95 latency | User experience |
| Tool parameter error rate | Interface quality |
| Semantic error rate | Analytical reliability |
| Validator-induced regression rate | Feedback quality |

Report uncertainty and preserve task-level pairing.

When repeated runs are available, account for the fact that several observations belong to the same underlying question.

## 12.6 Important experimental rule

Freeze the evaluation protocol before inspecting the final comparison.

If a new failure motivates another implementation change, record it as the next development iteration.

### Course references

- [CMU Assignment 2 — Evaluation methodology](https://github.com/cmu-agents/assignment-2/blob/f609e76d2efd302b4b8babee06c5592899010b8b/ASSIGNMENT.md#L109)
- [Knowledge base — Assignment study](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/LABS.md)
- [Lecture 6 — Evaluation and sampling](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=26)

---

# 13. Lecture 5 Reflection — Does Jack Need Better Planning?

## 13.1 Observation

The current AnalystAgent has a useful procedural structure.

It can inspect files, execute Python, examine results and submit answers.

Its instructions encourage a number of analytical checks.

However, the reviewed DABStep path does not expose a complete machine-checkable representation of the analytical plan and its dependencies.

This is an opportunity to investigate.

## 13.2 Proposed analytical plan

For a complex fee calculation, an explicit plan might look like:

```json
{
  "objective": "Calculate applicable transaction fees",
  "constraints": [
    "merchant = A",
    "calendar month = January 2026",
    "account type = S"
  ],
  "dependencies": [
    {
      "id": "monthly_metrics",
      "requires": ["full_transaction_table"]
    },
    {
      "id": "target_population",
      "requires": ["monthly_metrics"]
    },
    {
      "id": "applicable_rules",
      "requires": [
        "target_population",
        "merchant_attributes"
      ]
    },
    {
      "id": "fee_calculation",
      "requires": ["applicable_rules"]
    }
  ]
}
```

This representation would make an important dependency explicit.

Monthly metrics must be calculated before filtering to a particular target day.

## 13.3 Why this matters

Consider this analytical workflow.

```text
Full transaction table
        |
        v
Calculate monthly metrics
        |
        v
Filter target transactions
        |
        v
Match applicable fee rules
        |
        v
Calculate fees
        |
        v
Validate final answer
```

An agent can produce a syntactically valid program that performs these operations in the wrong order.

A structured plan could provide a mechanism for detecting invalid dependencies.

## 13.4 Avoid assuming planning automatically helps

The Plan-and-Act paper provides an important caution.

In its WebArena-Lite comparison with the synthetic-trajectory executor:

| Planner configuration | Task success |
|---|---:|
| No planner | 36.97% |
| Base planner | 23.63% |
| Planner after targeted augmentation | 43.63% |
| Dynamic replanning | 53.94% |
| Dynamic replanning with CoT | 57.58% |

These results belong to a web-agent experiment and should not be transferred numerically to BaseAgent.

The important observation is that introducing a weak planner can reduce performance.

## 13.5 Recommended experiment

Compare three configurations.

### A — Existing AnalystAgent

Use the current workflow as the baseline.

### B — Lightweight explicit plan

Ask the agent to record:

- Target population.
- Definitions.
- Required calculations.
- Dependencies.
- Verification conditions.

### C — Adaptive plan

Allow the agent to revise the plan when tool observations contradict its assumptions.

Hold total token and tool budgets as consistently as possible.

Measure whether planning reduces:

- Forgotten conditions.
- Incorrect calculation order.
- Repeated work.
- Incorrect denominators.
- Unnecessary tool calls.

If explicit planning adds cost without improving these outcomes, retain the simpler workflow.

### Course material

- [Lecture 5 — Workflow and adaptive planning, page 16](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=16)
- [Lecture 5 — Replanning and interaction, page 23](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=23)
- [Plan-and-Act — Table 1](https://arxiv.org/pdf/2503.09572v3#page=8)
- [Thinking vs. Doing — Figure 3](https://arxiv.org/pdf/2506.07976v2#page=6)
- [Knowledge base — Planning and coordination](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/03a-planning.md)

---

# 14. Lecture 5 Reflection — When Should Jack Delegate?

BaseAgent already supports multiple agents and delegation.

The existence of specialized agents is an architectural capability.

Whether delegation improves task outcomes remains an empirical question.

## 14.1 A useful delegation scenario

A complex data-analysis task might involve:

```text
Coordinator
    |
    +-- Documentation analysis
    |
    +-- Dataset profiling
    |
    +-- Independent validation
    |
    +-- Final synthesis
```

Documentation analysis and dataset profiling may be partially independent.

Final synthesis depends on both.

The coordinator must retain shared constraints, definitions and the overall objective.

## 14.2 A poor delegation scenario

A simple question such as:

> What is the mean transaction amount for merchant A?

may require only one short Python execution.

Delegating that operation to several agents could introduce unnecessary:

- Model calls.
- Handoff errors.
- Context duplication.
- Coordination latency.
- Cost.

## 14.3 Relevant research

The Multi-Agent Computer Use paper provides a useful comparison.

With Qwen3.6-27B as both worker and manager:

| Benchmark | Single-agent success | Multi-agent success | Single time | Multi time |
|---|---:|---:|---:|---:|
| OSWorld | 43.8% | 44.9% | 26.6 min | 14.2 min |
| WebTailBench-v2 | 20.8% | 23.8% | 39.0 min | 61.0 min |

The direction of the latency effect differs across environments.

This supports evaluating delegation by task structure.

## 14.4 Proposed experiment

Compare:

1. A single analyst.
2. Sequential specialists.
3. Parallel specialists.
4. A single analyst followed by independent verification.

Use matched model versions, tasks and total resource budgets.

Record:

- Accuracy.
- Total tokens.
- Total cost.
- Wall-clock time.
- Missing constraints during handoff.
- Conflicting intermediate conclusions.
- Duplicate work.

My current recommendation is to investigate independent verification before adding more specialist roles.

### References

- [BaseAgent delegation](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/core/delegation.py)
- [BaseAgent handoff](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/src/baseagent/core/handoff.py)
- [Lecture 5 — Coordination checklist, page 46](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=46)
- [MACU — Table 1](https://arxiv.org/pdf/2606.01533v1#page=6)

---

# 15. Lecture 6 Reflection — Passing Tests Is Insufficient Evidence of Correctness

This review provides a direct example.

The targeted test suite passed all 252 tests.

Additional diagnostic experiments still revealed:

- Valid percentages rejected by downstream matching.
- Different years silently combined.
- Rule fields silently overwritten.
- Incorrect relationships accepted by evidence validation.
- Mixed matching strategies missed by a trajectory indicator.

The existing tests establish useful properties.

The next opportunity is improving the diversity of properties being tested.

## 15.1 Research connection

EvalPlus expanded the test coverage of HumanEval.

For GPT-4 greedy generation, reported pass@1 changed from 88.4% on HumanEval to 76.2% with additional HumanEval+ tests.

The model remained the same while the evaluation became more demanding.

This is directly relevant to BaseAgent's testing strategy.

## 15.2 Add metamorphic tests

Metamorphic testing verifies relationships between related inputs and outputs.

It is particularly useful for analytical software because expected relationships can often be established without manually calculating every answer.

### Test A — Rule permutation

Shuffle the order of rules.

Expected:

```text
The final calculated fees remain unchanged
when rule order has no semantic meaning.
```

### Test B — Identifier reassignment

Replace sequential identifiers with arbitrary unique identifiers.

Expected:

```text
The matched rule properties and calculated fees remain unchanged.
```

### Test C — Unit conversion

Represent the same percentage as a declared fraction and a declared percentage.

Expected:

```text
Both representations produce equivalent matching results.
```

### Test D — Temporal isolation

Add unrelated transactions from January of another year.

Expected:

```text
The original January's metrics remain unchanged.
```

### Test E — Population isolation

Add transactions from an unrelated merchant.

Expected:

```text
The target merchant's monthly metrics remain unchanged.
```

### Test F — Duplicate transaction population

Duplicate every transaction within the same group.

Expected for value-based rates:

```text
Monthly volume doubles.
Monthly fraud percentage remains unchanged.
```

These tests can uncover unexpected interactions between otherwise well-tested functions.

## 15.3 Add mutation testing

Intentionally introduce controlled implementation changes in a test environment.

| Mutation | Expected detection |
|---|---|
| Replace calendar month with month number alone | Cross-year test fails |
| Divide percentage by 100 twice | Unit test fails |
| Interpret rule ID as position | Rule permutation test fails |
| Calculate metrics after filtering | Population-dependency test fails |
| Remove wildcard handling | Wildcard test fails |
| Swap two grouped values | Relationship verifier fails |

Measure how many incorrect implementations the test suite rejects.

### Course material

- [Lecture 6 — Injecting and checking a bug, page 52](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=52)
- [EvalPlus — Table 3](https://arxiv.org/pdf/2305.01210v3#page=7)
- [SWT-Bench — Test generation, Table 2](https://arxiv.org/pdf/2406.12952v3#page=8)
- [Knowledge base — Coding agents](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/03b-coding.md)

---

# 16. Research Opportunity — Generation Versus Selection

An important lesson from coding-agent research is the distinction between generating a correct candidate and successfully selecting it.

Suppose an analyst generates three alternative solutions.

| Candidate | Behavior |
|---|---|
| A | Calculates the wrong denominator |
| B | Calculates the correct denominator |
| C | Filters before calculating monthly totals |

If a verifier selects candidate A, the task fails even though a correct candidate existed.

## 16.1 Relevant metric

Given `n` candidates, of which `c` are correct, the probability that a uniform sample of `k` candidates contains a correct solution is:

```text
pass@k = 1 - C(n-c, k) / C(n, k)
```

Here `C` is the combination function.

With three candidates and one correct answer:

| Metric | Value |
|---|---:|
| pass@1 | 33.3% |
| pass@2 | 66.7% |
| pass@3 | 100% |

A system that always selects the wrong candidate can still achieve perfect pass@3.

## 16.2 Proposed BaseAgent evaluation

Measure:

```text
Candidate coverage:
Did any generated candidate solve the task?

Selected accuracy:
Did the system return a correct candidate?

Selection efficiency:
How frequently did the selector choose correctly
when a correct candidate was available?
```

## 16.3 Recommended comparison

Freeze the candidate pool.

Compare:

- First generated answer.
- Existing submission checks.
- Structured evidence matching.
- Independent Python verification.
- Model-based critic.

Then perform a cost-matched comparison against generating additional candidates.

This would help determine whether the next research investment should focus on generation, verification or selection.

### Study material

- [Lecture 6 — pass@k, page 26](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=26)
- [Lecture 6 — Candidate rejection risk, page 76](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=76)
- [Knowledge base — Executable selection exercise](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/retry_lab.py)

---

# 17. Research Opportunity — Can Jack Learn Rules That Transfer?

The runtime knowledge repository contains useful operational knowledge derived from previous failures.

One example is the convention that empty lists in rule tables represent unrestricted applicability.

This convention is useful for the relevant DABStep tasks.

However, different datasets may define the same representation differently.

## 17.1 Transfer experiment

Construct three datasets.

| Dataset | Meaning of an empty list |
|---|---|
| A | All values allowed |
| B | No values allowed |
| C | Unknown applicability requiring further evidence |

Provide explicit documentation for each dataset.

Keep the underlying table structures similar.

Evaluate whether Jack follows the current documentation or automatically applies the previously learned convention.

## 17.2 Proposed skill representation

A reusable skill could distinguish between:

```yaml
operation: rule_table_matching

assumptions:
  empty_list_semantics: must_be_verified
  percentage_units: must_be_verified
  multiple_match_policy: must_be_verified

procedure:
  - inspect_documentation
  - establish_field_semantics
  - normalize_units
  - apply_matching_rules
  - verify_match_counts
```

Dataset-specific conventions could then be stored separately.

## 17.3 Experimental conditions

1. No previous skill.
2. Existing skill.
3. Skill with explicit assumptions.
4. Skill with executable validation of assumptions.

Measure performance on both familiar and unfamiliar conventions.

The strongest result would be an improvement on familiar tasks without increasing errors on unfamiliar tasks.

### References

- [Runtime rule-table matching skill](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/skills/data-analysis/rule-table-matching/SKILL.md)
- [Historical task 1493 trajectory](https://github.com/xqzr2000/Russells_BaseAgent/blob/12c5d451d3a0c4d7de82634a01309f7fe6733c4f/showcase/02-dabstep/traces/1493-v3.json#L49-L82)
- [Knowledge base — Memory and reusable skills](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/02b-memory.md#L50)

---

# 18. Recommended Development Roadmap

The project roadmap estimates approximately three hours of development time per week.

The following schedule is a reviewer proposal designed around that constraint.

## Week 1 — Correctness

- [ ] Add a regression test for legitimate percentages below 1%.
- [ ] Add a regression test for exactly 1%.
- [ ] Fix percentage unit compatibility.
- [ ] Prevent cross-year aggregation.
- [ ] Detect output column collisions.

**Deliverable:** A v5.1 correctness update with regression tests.

## Week 2 — Measurement

- [ ] Separate monthly helper use from matching helper use.
- [ ] Detect mixed filtering strategies.
- [ ] Extend resume validation.
- [ ] Record immutable experiment metadata.
- [ ] Freeze the next evaluation protocol.

**Deliverable:** Reproducible experiment configuration and improved behavioral metrics.

## Week 3 — Evaluation

- [ ] Construct independent transfer examples.
- [ ] Add metamorphic tests.
- [ ] Run a paired baseline and revised comparison.
- [ ] Repeat selected questions to estimate instability.
- [ ] Record regressions and repairs.

**Deliverable:** A comparison that distinguishes improvements from ordinary variability.

## Week 4 — Verification

- [ ] Construct paired semantic evidence examples.
- [ ] Prototype relationship-aware validation.
- [ ] Compare validation against the existing baseline.
- [ ] Measure correct answers damaged by feedback.

**Deliverable:** A small controlled verifier study.

## Subsequent work

- [ ] Repair compaction accounting.
- [ ] Preserve protected analytical state.
- [ ] Evaluate lightweight planning.
- [ ] Evaluate independent verification.
- [ ] Investigate delegation on tasks with separable dependencies.

The schedule can expand if experiments require additional development time or model budget.

---

# 19. Prioritized Personal Study Plan

## Priority 1 — Tool composition and contracts

**Study**

- [Lecture 2, page 14](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=14)
- [Code as Policies, Table II](https://arxiv.org/pdf/2209.07753v4#page=5)

**Exercise**

Trace a monthly rate from its original transaction records through calculation, unit conversion, matching and final answer generation.

Document the assumptions at each transition.

**Question to answer**

What information is lost when a correctly calculated percentage becomes an ordinary floating-point number?

---

## Priority 2 — Verification and testing

**Study**

- [Lecture 6, pages 47–54](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf#page=47)
- [EvalPlus, Table 3](https://arxiv.org/pdf/2305.01210v3#page=7)
- [SWT-Bench, Table 2](https://arxiv.org/pdf/2406.12952v3#page=8)

**Exercise**

Implement five metamorphic tests and introduce five controlled mutations.

Measure how many mutations the tests detect.

**Question to answer**

Which incorrect analytical implementations remain consistent with every existing test?

---

## Priority 3 — Experimental validity

**Study**

- [CMU Assignment 2](https://github.com/cmu-agents/assignment-2/blob/f609e76d2efd302b4b8babee06c5592899010b8b/ASSIGNMENT.md#L109)
- [Knowledge base — Laboratory and evaluation notes](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/LABS.md)

**Exercise**

Write the v5 evaluation protocol before running the next benchmark comparison.

Define hypotheses, conditions, metrics and stopping criteria.

**Question to answer**

How much observed improvement is attributable to the implementation change, and how much could arise from ordinary run-to-run variability?

---

## Priority 4 — Planning and replanning

**Study**

- [Lecture 5, pages 16–29](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=16)
- [Plan-and-Act, Table 1](https://arxiv.org/pdf/2503.09572v3#page=8)
- [Thinking vs. Doing, Figure 3](https://arxiv.org/pdf/2506.07976v2#page=6)

**Exercise**

Select ten historical failures involving omitted conditions or incorrect calculation order.

Determine whether an explicit dependency plan could have prevented each failure.

**Question to answer**

Which failures require planning, and which are better addressed through deterministic tools?

---

## Priority 5 — Memory and transfer

**Study**

- [Knowledge base — Memory and skills](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/02b-memory.md)
- [Knowledge base — Context management](https://github.com/xqzr2000/jack-knows-it-all/blob/17feb8f103e0b0c257ea2346cb111ec510cf93a7/11-768-expert/study/02a-context.md)

**Exercise**

Reverse a previously learned dataset convention and evaluate whether Jack adapts to the new documentation.

**Question to answer**

Has Jack learned a reusable procedure or memorized a particular environment's conventions?

---

# 20. Potential Research Contributions

The following are research directions requiring further literature review and experimental evidence.

## 20.1 From trajectories to executable skills

**Research question**

When should recurring agent failures be addressed through natural-language skills, executable tools or a combination of both?

**Potential contribution**

A controlled comparison of different mechanisms for transferring experience into future agent behavior.

**Existing foundation**

- Historical DABStep trajectories.
- Runtime skill repository.
- Rule-table matching helpers.
- Monthly metric tools.
- Repeated benchmark evaluations.

This is currently the research direction most closely aligned with the project's existing work.

## 20.2 When validators make agents worse

**Research question**

Under what conditions does feedback from a validator cause an agent to abandon a correct solution?

**Potential contribution**

An evaluation framework separating repair, regression and unchanged outcomes after feedback.

**Existing foundation**

The historical task 1493 trajectory provides a motivating example.

A length-related refusal preceded a change from 414 matching IDs to 27.

A controlled experiment would be needed to establish causality and frequency.

## 20.3 Compositional reliability of analytical agents

**Research question**

How frequently do individually correct tools produce incorrect outcomes through interface mismatches?

**Potential contribution**

A benchmark for tool composition involving:

- Units.
- Column identities.
- Temporal boundaries.
- Population definitions.
- Aggregation order.
- Semantic conventions.

The three new correctness findings in this review provide initial motivating examples.

## 20.4 Decision-preserving memory

**Research question**

Can structured preservation of critical analytical facts reduce errors caused by context compaction?

**Potential contribution**

An evaluation of memory systems based on downstream decision correctness, cost and recovery behavior.

---

# 21. What I Would Defer

Given the current project goals and available development time, I would postpone:

- A large autonomous multi-agent organization.
- Additional specialist roles without measurable hypotheses.
- Complex recursive planning.
- Automatic promotion of every successful trajectory into memory.
- A general-purpose model critic without an independent evaluation set.
- Large-scale model training or reinforcement learning infrastructure.

Each could become valuable later.

The current project already provides enough functionality to investigate meaningful research questions about agent reliability.

---

# 22. Final Reflection

The most important improvement since the first review is the project's growing ability to learn from its own failures at the engineering level.

The v5 development cycle demonstrates several valuable capabilities.

- Observing repeated agent behavior.
- Identifying systematic mistakes.
- Separating deterministic operations from model reasoning.
- Revising agent interfaces.
- Maintaining reusable operational knowledge.
- Adding targeted tests.
- Improving experimental reproducibility.

These are meaningful engineering skills for building agent systems.

The next level is establishing reliable evidence that the proposed solutions work beyond the specific failures that motivated them.

Three questions should guide the next development phase.

1. **Does the intervention repair the intended failure?**
2. **Does it introduce new failures elsewhere?**
3. **Does the improvement transfer to previously unseen tasks?**

If BaseAgent can answer these questions consistently, its development history could become a compelling research portfolio.

The most promising long-term direction is studying how a data-analysis agent improves through a combination of experience, executable knowledge, verification and carefully designed interfaces.

---

# Appendix A — Review Evidence

## A.1 Repository comparison

[Changes from the first reviewed revision to the second](https://github.com/xqzr2000/Russells_BaseAgent/compare/82698820b9375e646c746a8d8c9b37d84da18678...12c5d451d3a0c4d7de82634a01309f7fe6733c4f)

Relevant changes include:

- `src/baseagent/datatools/rule_tables.py`
- `src/baseagent/agents/analyst/agent.py`
- `evals/dabstep/run.py`
- `evals/dabstep/traj.py`
- Related test files.
- Knowledge submodule revision.

## A.2 Executed diagnostic experiments

| Experiment | Result |
|---|---|
| Existing targeted tests | 252 passed |
| Monthly rate of 0.5% | Incorrectly rejected |
| Monthly rate of 1% | Incorrectly rejected |
| Explicit percentage strings | Correctly accepted |
| January across different years | Incorrectly aggregated |
| Cross-year rule eligibility | Incorrect record included |
| Duplicate output column names | Rule value silently overwritten |
| Swapped grouped evidence | Incorrect relationship passed presence checks |
| Monthly helper plus plain filtering | Plain-filter indicator suppressed |
| Known skill revision becomes unavailable | No change reported by comparison function |
| Known skill revision changes | Correctly detected |
| Empty compaction response | Earlier identifier absent from active prompt |
| Successful compaction response | Earlier identifier preserved |
| Compaction accounting | 145 simulated tokens, 45 recorded |

## A.3 Limitations

- The complete DABStep benchmark was not independently rerun.
- The reviewed v5 changes have not been credited with an unverified accuracy improvement.
- Historical benchmark results were obtained from project records.
- The 42 v4/v4r correctness changes were reported by the project.
- Synthetic examples establish reachable failure cases, not their frequency in production.
- The compaction experiments used a scripted model.
- The executed tests cover selected project components.
- The course knowledge base remains under development.
- Lecture 6 supplementary references have been studied selectively.
- Proposed architectural changes and research directions remain hypotheses until experimentally evaluated.

---

*End of Review and Reflection II.*
