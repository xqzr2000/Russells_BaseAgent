# Russell's BaseAgent — CMU 11-768 Research Review

**Review date:** December 12, 2026
**Project:** [Russells_BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent)
**Reviewed commit:** [8269882](https://github.com/xqzr2000/Russells_BaseAgent/tree/82698820b9375e646c746a8d8c9b37d84da18678)
**Academic foundation:** [CMU 11-768 AI Agents](https://www.cmu-agents.com/#/schedule)
**Knowledge base:** [11-768-expert](https://github.com/xqzr2000/jack-knows-it-all/tree/main/11-768-expert)

---

# 1. Executive Summary

Russell's BaseAgent demonstrates a strong understanding of practical agent
engineering, particularly in tool execution, agent specialization,
trajectory analysis, and iterative benchmark-driven development.

The most impressive aspect of the project is its development methodology.
The DABStep experiments demonstrate an ability to investigate failures,
identify their underlying causes, modify the harness, and measure subsequent
performance.

The project would benefit most from advancing in five directions:

1. Semantic verification of agent outputs.
2. Reliability of long-context memory.
3. Controlled experimental methodology.
4. Complete resource accounting and observability.
5. Evidence-based agent coordination.

The immediate recommendation is to consolidate the reliability of the
existing architecture before introducing more sophisticated agent mechanisms.

## 1.1 Overall assessment

These ratings are qualitative engineering judgments based on the inspected
revision. They are not official CMU grades or standardized benchmark scores.

| Dimension | Assessment | Confidence |
|---|---|---|
| Agent architecture | Strong | High |
| ReAct implementation | Strong | High |
| Tool-use engineering | Strong | High |
| Context management | Intermediate | High |
| Memory and skills | Intermediate–Strong | Medium |
| Planning and coordination | Intermediate | Medium |
| Evaluation methodology | Strong, with gaps | High |
| Observability | Strong, with gaps | High |
| Semantic verification | Developing | High |
| Research reproducibility | Intermediate | High |
| Public deployment readiness | Requires further assessment | Medium |
| Agent training | Outside current implementation focus | High |

## 1.2 Review methodology

The review included:

- Static inspection of the agent runtime and specialist implementations.
- Inspection of the DABStep evaluation harness.
- Review of the published DABStep walkthrough and example trajectories.
- Execution of 156 focused repository tests.
- Two additional controlled context-compaction experiments.
- A synthetic test of the analyst's evidence checker.
- Comparison with relevant CMU 11-768 lecture materials.

All 156 selected repository tests passed.

The review did not independently reproduce the complete DABStep benchmark,
perform a production deployment assessment, or execute a live model evaluation.

---

# 2. What the Project Does Well

## 2.1 A well-separated agent architecture

The framework separates responsibilities among the base agent, specialist
agents, tools, memory, model interface and surrounding infrastructure.

This makes it possible to improve individual components without redesigning
the entire system.

Particularly useful design choices include:

- A reusable BaseAgent abstraction.
- Specialist-specific system prompts and tools.
- Typed tool definitions.
- Explicit agent lifecycle management.
- Structured event emission.
- Separate conversation memory.
- Pluggable model clients.
- Scripted models for offline testing.

### Why this matters

The architecture provides a foundation for controlled experiments.

For example, the same agent can be evaluated with different memory
strategies while keeping the model and tool implementation fixed.

This makes the framework useful both as an application platform and as
an experimental environment.

### Code references

- [BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/agent.py)
- [Tool implementation](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/tools.py)
- [Model interface](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/llm.py)

### Course material

- [Lecture 1, p. 14 — An agent is a model in a loop](https://www.cmu-agents.com/slides/lecture-01-agents.pdf#page=14)
- [Lecture 1, p. 26 — Agent engineering as a system](https://www.cmu-agents.com/slides/lecture-01-agents.pdf#page=26)

---

## 2.2 Strong practical understanding of tool use

The runtime handles several problems that simplistic ReAct implementations
frequently overlook.

- Invalid tool arguments.
- Unknown tools.
- Tool exceptions.
- Repeated tool-call identifiers.
- Exclusive actions.
- Execution limits.
- Interrupted conversations.
- Large observations.
- Empty model responses.

The offline tests provide meaningful coverage of these behaviors.

The distinction between general tools and exclusive tools is particularly
useful when actions change persistent state.

### Recommendation

Preserve this architecture.

Future improvements should focus on understanding whether a successfully
executed action actually contributes to task correctness.

### Course material

- [Lecture 2, p. 32 — Grammar constraints](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=32)
- [Lecture 2, p. 50 — Tool-call dependencies](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=50)
- [Lecture 2, p. 56 — Operational tool failures](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=56)

---

## 2.3 Excellent use of trajectory analysis

The DABStep investigation is the strongest research component of this
project.

Task 1493 provides an especially valuable example.

The recorded trajectory shows the following sequence:

1. The agent calculated 414 matching rules.
2. The submission validator rejected the answer because of its length.
3. The agent reconsidered its interpretation of the matching rules.
4. The agent calculated 27 matching rules instead.
5. The shorter answer was accepted.

The project identified that a formatting restriction had changed the
agent's reasoning and ultimately damaged correctness.

This demonstrates an important agent-engineering principle.

Feedback from the environment influences subsequent decisions. Incorrect
feedback can move an agent away from a correct solution.

The v4 changes address this through clearer feedback, relaxed list-length
constraints and reusable rule-matching helpers.

This is good engineering.

### Recommendation

Turn this individual investigation into a systematic evaluation category
called validator-induced regressions.

Measure how frequently a correct intermediate answer becomes incorrect
following a validator intervention.

### Project references

- [DABStep walkthrough, sections 6 and 7](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/showcase/02-dabstep/DABStep_Walkthrough.ipynb)
- [Task 1493 trajectory](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/showcase/02-dabstep/traces/1493-v3.json#L49-L82)

### Course material

- [Lecture 20, p. 20 — Limits of refinement](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf#page=20)
- [How to Trust Your AI Agents, p. 20 — Scoring the whole trajectory](https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf#page=20)

---

# 3. Critical Findings and Recommendations

## Finding 1 — Evidence checking establishes presence, but cannot establish correctness

**Priority:** High
**Category:** Answer verification
**Confidence:** High
**Status:** Confirmed limitation

### Current implementation

The analyst records tool outputs during a question.

Before accepting an answer, it checks whether the submitted numbers and
names appeared in those outputs.

This is a useful protection against unsupported values.

However, a value can appear in an observation while representing a
completely different quantity.

### Reproduced example

Suppose a Python tool produces:

    qualifying rules: 414
    excluded: 27

The question asks for the number of qualifying rules.

The agent submits:

    27

I tested the current evidence-checking function with this example.

The function returned an empty list of missing evidence.

That behavior is consistent with its implementation. The value exists in
the observation, even though it answers the wrong question.

A second limitation is that the submission mechanism intentionally accepts
an answer with flags following its first refusal.

Consequently, the submission gate provides guidance and diagnostics.
It does not guarantee answer correctness.

### Why this matters

Data-analysis agents frequently encounter multiple plausible values:

- Numerators and denominators.
- Training and validation results.
- Filtered and unfiltered counts.
- Gross and net amounts.
- Percentages and proportions.
- Current and previous experimental results.

Checking whether a number appeared somewhere in the trajectory cannot
distinguish these cases.

### Recommended improvement

Introduce structured evidence for important numerical answers.

An example representation:

    {
      "value": 414,
      "metric": "matching_rule_count",
      "source": "fees.json",
      "operation": "count",
      "filters": {
        "account_type": "S",
        "aci": "C"
      },
      "wildcard_policy": "empty_matches_any",
      "tool_call_id": "call_5"
    }

Where practical, the execution tool should produce this record directly.

Allow the agent to reference an existing calculation when submitting its
answer.

For high-value decisions, independently verify the calculation or its
relationship to the requested metric.

Structured metadata alone can still be incorrect. The strongest evidence
comes from independently executable checks.

### Proposed experiment

Construct a small adversarial evaluation set containing:

- Correct values associated with incorrect labels.
- Correct calculations using incorrect filters.
- Incorrect denominators.
- Stale results from earlier calculations.
- Correct values presented in different numerical formats.

Compare three approaches:

| Variant | Verification method |
|---|---|
| A | Existing evidence-presence check |
| B | Structured evidence references |
| C | Structured references and independent computation |

Measure:

- Incorrect-answer acceptance rate.
- Correct-answer rejection rate.
- Final task accuracy.
- Additional model calls.
- Additional execution cost.

Retain the simpler implementation if stronger verification fails to
improve reliability enough to justify its cost.

### Code references

- [Evidence matching](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/agents/analyst/answer_format.py#L204-L262)
- [Submission validation](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/agents/analyst/agent.py#L228-L258)

### Course material

- [Lecture 2, p. 59 — Tool use as a layered system](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf#page=59)
- [How to Trust Your AI Agents, p. 20](https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf#page=20)
- [CMU Assignment 2 — Evaluating an agent](https://github.com/cmu-agents/assignment-2/blob/main/ASSIGNMENT.md#L109)

---

## Finding 2 — Failed context compaction can discard important information

**Priority:** High
**Category:** Memory reliability
**Confidence:** High
**Status:** Reproduced

### Current implementation

The memory implementation has several good properties.

- It preserves the latest user message.
- It retains recent assistant steps.
- It preserves tool-call and result relationships.
- It incorporates previous working memory into subsequent summaries.

However, when the summarization model returns an empty response, the
runtime falls back to previous working memory and an omission notice.

It then applies compaction and removes the older messages from the
active conversation.

The retired information is available in diagnostic records, but it is
no longer present in the active prompt.

### Reproduced experiment

I constructed an offline conversation containing a unique identifier
called SPLIT_42.

The identifier appeared in an older tool interaction.

I then forced context compaction.

| Condition | Identifier in next model prompt |
|---|---|
| Successful summary retaining SPLIT_42 | Yes |
| Empty summary response | No |

Both runs completed normally.

The empty-summary condition therefore demonstrates silent loss of
decision-relevant state from the model's active context.

### Why this matters

Consider a data science agent that previously established:

- A particular column contains target leakage.
- A dataset split must remain unchanged.
- A previous experiment exhausted available memory.
- A feature transformation produced invalid results.
- A competition prohibits a particular source of external data.

Losing one of these constraints could invalidate subsequent work.

### Recommended improvement

Treat compaction as a transactional state update.

1. Generate a candidate summary.
2. Validate that a usable summary exists.
3. Verify preservation of critical state.
4. Confirm that the new representation satisfies the context budget.
5. Replace the old working state only after validation succeeds.

If summarization fails, retain the previous recoverable state and use
a bounded fallback strategy.

Possible fallbacks include deterministic extraction of critical fields,
a limited retry or a controlled stop when the remaining context cannot
safely support another model call.

### Suggested memory architecture

    Conversation history
        |
        +-- Exact task constraints
        +-- Persistent experiment records
        +-- Generated working summary
        +-- Recent interaction window
        +-- References to historical evidence

Use the language model for summarization while preserving exact
identifiers and important constraints programmatically.

### Proposed experiment

Evaluate the following conditions:

| Strategy | Description |
|---|---|
| A | Full conversation history |
| B | Current generated summary |
| C | Generated summary with protected state |
| D | Protected state with historical retrieval |

Run each through one, three and five compaction cycles.

Measure:

- Constraint preservation.
- Final task accuracy.
- Repeated failed experiments.
- Dataset identity preservation.
- Token consumption.
- Recovery from empty summaries.

The primary outcome should be downstream decision correctness.

### Code references

- [Compaction fallback](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/agent.py#L450-L475)
- [Memory replacement](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/memory.py#L106-L146)
- [Existing compaction test](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/tests/core/test_agent.py#L196-L215)

### Course material

- [Lecture 3, p. 47 — Compaction as state estimation](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf#page=47)
- [Lecture 3, p. 50 — Repeated compaction drift](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf#page=50)
- [CMU Assignment 1, Part 2](https://github.com/cmu-agents/assignment-1/blob/main/ASSIGNMENT.md#L176)

---

## Finding 3 — Compaction model calls are missing from usage accounting

**Priority:** High
**Category:** Observability and evaluation
**Confidence:** High
**Status:** Reproduced

### Current implementation

Normal model responses contribute to the agent's recorded token usage.

The compaction method makes an additional model request but does not
add that response's usage to the same accounting path.

### Reproduced experiment

I used a scripted model with explicitly assigned token counts.

| Model request | Tokens |
|---|---:|
| First agent step | 15 |
| Second agent step | 15 |
| Compaction | 100 |
| Final agent step | 15 |
| Actual simulated total | 145 |
| Recorded total | 45 |

The recorded usage omitted all 100 simulated compaction tokens.

This experiment demonstrates the accounting defect. It does not establish
the magnitude of any error in historical benchmark costs.

### Why this matters

The DABStep evaluation runner calculates cost using recorded agent usage.

Incomplete usage accounting can affect:

- Reported cost per task.
- Cost comparisons between memory strategies.
- Estimated operating expenses.
- Budget enforcement.
- Cost versus accuracy analysis.

The issue is especially important when evaluating long-running agents.

### Recommended improvement

Centralize usage accounting for every model interaction.

Record a purpose for each request:

- Main reasoning.
- Context compaction.
- Planning.
- Verification.
- Specialist delegation.
- Retry.

Maintain separate component-level and end-to-end totals.

Ensure that nested agent usage can be reconciled without double counting.

### Acceptance criteria

- The simulated 145-token conversation reports 145 tokens.
- A failed summary still records its reported usage.
- A delegated run exposes its attributable usage.
- Aggregated usage reconciles with individual request records.
- Benchmark cost reports distinguish estimated and provider-billed costs.

### Code references

- [Main model accounting](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/agent.py#L273-L286)
- [Compaction request](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/agent.py#L450-L475)
- [DABStep cost aggregation](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/evals/dabstep/run.py#L112-L140)

### Course material

- [Lecture 3, p. 44 — Measuring context efficiency](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf#page=44)
- [Lecture 15 — Orchestration and monitoring](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf)

---

## Finding 4 — Benchmark iteration needs an independent evaluation set

**Priority:** High
**Category:** Research methodology
**Confidence:** High
**Status:** Methodological limitation

### Current results

The repository reports the following DABStep performance:

| Version | Correct | Accuracy |
|---|---:|---:|
| v1 | 230 / 450 | 51.1% |
| v2 | 341 / 450 | 75.8% |
| v3 | 347 / 450 | 77.1% |

The improvement from v1 to v2 is substantial.

The v2-to-v3 comparison is more interesting.

| Outcome | Questions |
|---|---:|
| Previously wrong, now correct | 21 |
| Previously correct, now wrong | 15 |
| Net improvement | 6 |

The paired improvement is approximately 1.33 percentage points.

An independent calculation of the exact two-sided McNemar test using
these discordant counts gives approximately p = 0.405.

The project's cautious interpretation of this result is appropriate.

### The methodological concern

The project repeatedly examines question-level outcomes on the same
450-question benchmark and uses those observations to guide improvements.

This is useful for engineering.

However, repeated adaptation to the same evaluation set makes it
increasingly difficult to estimate performance on genuinely unseen tasks.

The benchmark is gradually becoming part of the development process.

The existing results remain valuable as measurements of performance on
the known benchmark.

Claims about generalization require fresh evidence.

### The v4 retention experiment

The walkthrough reports:

- 40 previously correct questions remained correct.
- 30 of 32 relevant rule-table questions used the new helpers.

This provides encouraging evidence about retention and helper adoption.

Because the sample was selected from previously correct questions,
it cannot establish how many previously incorrect questions v4 fixes.

It also cannot establish the overall improvement.

### Recommended evaluation structure

| Dataset | Purpose |
|---|---|
| Development set | Diagnose errors and design changes |
| Regression suite | Protect previously solved failure cases |
| Validation set | Compare candidate implementations |
| Fresh holdout | Estimate generalization after decisions are frozen |
| External benchmark | Evaluate transfer across domains |

Since the current DABStep outcomes have already influenced development,
create new tasks or use a separate benchmark for the strongest
generalization claims.

### Suggested additional evaluations

- New questions over the same tables.
- Equivalent questions with altered schemas.
- Different datasets sharing similar analytical operations.
- Questions containing ambiguous metric definitions.
- Tasks requiring different wildcard conventions.
- Spider 2.0-Lite for cross-domain transfer.

### Reporting requirements

For each major version, report:

- Accuracy.
- Paired improvement.
- Confidence intervals.
- Number of regressions.
- Cost per correct answer.
- Median and tail latency.
- Multiple-run variability.
- Performance by task family.
- Whether the evaluation set influenced development.

### Course material

- [CMU Assignment 2 — Agent evaluation](https://github.com/cmu-agents/assignment-2/blob/main/ASSIGNMENT.md)
- [CMU research project guidance](https://www.cmu-agents.com/#/project)
- [How to Trust Your AI Agents](https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf)

---

## Finding 5 — Resuming a benchmark can mix experimental conditions

**Priority:** Medium–High
**Category:** Reproducibility
**Confidence:** High
**Status:** Identified through code inspection

### Current implementation

The DABStep runner records useful metadata when starting a run,
including the Git commit, model and data revision.

When resuming, the runner reads the previous metadata and skips questions
with existing results.

The inspected resume path does not enforce equality between the recorded
Git revision and the currently executing code.

It also reconstructs the runner using current implementation defaults.

### Potential failure scenario

1. Start a 450-question evaluation on version A.
2. Complete 200 questions.
3. Interrupt the run.
4. Modify the agent prompt or validation logic.
5. Resume the original run using version B.

The final result could contain 200 answers from version A and 250
answers from version B while retaining the original run metadata.

I did not establish that this occurred in any published result.

### Recommended improvement

Create an immutable experiment manifest containing:

- Git commit.
- Dirty working-tree status.
- Effective model settings.
- System prompt hash.
- Tool-schema hash.
- Skill-content hashes.
- Dataset revision and checksums.
- Evaluation-code revision.
- Runtime dependency versions.
- Time and step limits.

Validate the manifest before resuming.

If experimental conditions differ, create a separate run or explicitly
record the run as containing multiple conditions.

### Acceptance test

Start a partially completed run, modify a prompt and attempt to resume.

The runner should detect the difference before executing another question.

### Code references

- [Run creation and resume logic](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/evals/dabstep/run.py#L297-L322)
- [Completed-question tracking](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/evals/dabstep/run.py#L227-L255)

### Course material

- [Lecture 15, p. 17 — Checkpointing and resuming](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf#page=17)
- [Lecture 15, p. 20 — Unit testing workflow components](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf#page=20)

---

# 4. Research Opportunities

## 4.1 When should knowledge become a tool?

This is one of the most promising research questions emerging from
Russell's project.

During DABStep development, the project observed that an agent could
understand a rule while implementing it inconsistently.

The response was to move repeated operations into tested Python helpers.

This suggests a useful distinction.

| Knowledge type | Suitable representation |
|---|---|
| Conceptual judgment | Markdown skill |
| Exact repeated computation | Tested function |
| Fixed business rule | Deterministic implementation |
| Experiment history | Structured persistent memory |
| Task-dependent strategy | Retrieved experience |
| Ambiguous user preference | Clarification or explicit user state |

### Research question

Under what conditions should natural-language procedural knowledge
be converted into executable tools?

### Proposed experiment

Use a factorial design.

| Variant | Written skill | Executable helper |
|---|---|---|
| A | No | No |
| B | Yes | No |
| C | No | Yes |
| D | Yes | Yes |

Control the following variables:

- Model.
- Dataset.
- Question set.
- Reasoning settings.
- Step budget.
- Other prompt content.
- Environmental conditions.

Measure:

- Overall accuracy.
- Accuracy on applicable tasks.
- Performance on unrelated tasks.
- Incorrect helper invocation.
- Helper adoption.
- Token consumption.
- Execution cost.
- Failure rates across repeated runs.

The important question is whether executable knowledge improves
reliability and whether any gain transfers to unfamiliar tasks.

### Course material

- [Lecture 4, p. 5 — Memory versus skill](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf#page=5)
- [Lecture 4, p. 29 — Skills as text versus code](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf#page=29)
- [Lecture 4, p. 41 — Cost of over-retrieval](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf#page=41)

### Related research

- [Agent Workflow Memory](https://arxiv.org/abs/2409.07429)
- [Toolformer](https://arxiv.org/abs/2302.04761)
- [ReAct](https://arxiv.org/abs/2210.03629)

---

## 4.2 Does Jack benefit from delegation?

The coordinator and specialist architecture creates a natural
opportunity to study multi-agent systems.

Delegation can provide:

- Specialized instructions.
- Reduced context interference.
- Different tool access.
- Separation of responsibilities.
- Independent execution environments.

It also introduces:

- Additional model calls.
- Information loss during handoff.
- Coordination overhead.
- Potential misunderstanding of the original task.
- Additional failure points.

### Recommended experiment

Compare three architectures:

| Variant | Architecture |
|---|---|
| A | Direct specialist execution |
| B | Jack delegates to a specialist |
| C | Jack delegates and verifies the result |

Evaluate each on:

- Simple single-step tasks.
- Complex analytical tasks.
- Ambiguous user requests.
- Tasks requiring multiple domains.
- Tasks involving recovery from errors.

Maintain comparable total budgets.

Measure the final result received by the user.

The specialist can produce a correct answer while the coordinator
misrepresents it during summarization.

### Key metrics

- Routing accuracy.
- Specialist success rate.
- End-to-end success rate.
- Information lost during handoff.
- Coordinator-induced errors.
- Total token consumption.
- Total task latency.

### Recommendation

Allow delegation complexity to grow only when the measurements
demonstrate a meaningful advantage.

### Code reference

- [Delegation implementation](https://github.com/xqzr2000/Russells_BaseAgent/blob/82698820b9375e646c746a8d8c9b37d84da18678/src/baseagent/core/delegation.py#L107-L154)

### Course material

- [Lecture 5, p. 17 — Reasons to add planning structure](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=17)
- [Lecture 5, p. 23 — Replanning on feedback](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=23)
- [Lecture 5, p. 29 — Execution horizon](https://www.cmu-agents.com/slides/lecture-05-planning.pdf#page=29)

---

## 4.3 Introduce behavioral evaluation alongside final-answer evaluation

The current trajectory collection infrastructure provides an opportunity
to evaluate how the agent solves a task.

For a data science agent, two identical final answers can come from
very different methods.

One may use an appropriate calculation.

The other may accidentally obtain the correct value through an invalid
filter, data leakage or an unjustified assumption.

### Suggested behavioral metrics

| Metric | What it measures |
|---|---|
| Evidence coverage | Whether important claims have supporting observations |
| Evidence correctness | Whether observations support the claimed meaning |
| Repeated-action rate | Unproductive repetition |
| Recovery rate | Successful correction after a failure |
| Validator-induced regression | Correct answers damaged by feedback |
| Constraint preservation | Retention of important task requirements |
| Unnecessary tool use | Avoidable execution overhead |
| Reproducibility | Whether the result can be regenerated |
| Method validity | Whether the analytical procedure is appropriate |

### Suggested failure taxonomy

    Failure
    ├── Task misunderstanding
    ├── Missing knowledge
    ├── Incorrect knowledge application
    ├── Incorrect tool selection
    ├── Invalid tool arguments
    ├── Execution failure
    ├── Context loss
    ├── Calculation error
    ├── Incorrect interpretation
    ├── Validator-induced regression
    ├── Coordination failure
    └── Resource exhaustion

Allow multiple labels per trajectory where appropriate.

Validate automated classifications against independently reviewed traces.

### Course material

- [Lecture 15 — Orchestration and monitoring](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf)
- [How to Trust Your AI Agents, p. 20](https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf#page=20)

---

## 4.4 Evaluate search and candidate selection before adding a critic

The current project could benefit from investigating whether its
remaining failures come from candidate generation or candidate selection.

### Important distinction

An agent might generate the correct solution in one of five attempts
but consistently select an incorrect candidate.

A different agent might fail to generate a correct solution in any attempt.

These problems require different interventions.

### Proposed experiment

For a representative subset of difficult questions:

1. Generate several independent candidate solutions.
2. Execute each candidate in an isolated environment.
3. Record whether any solution is correct.
4. Compare candidate selection mechanisms.
5. Measure the final selected answer.

Compare:

- First answer.
- Majority answer.
- Execution-result consensus.
- Independent verifier.
- Model-based critic.
- Oracle selection for diagnostic purposes only.

Report both pass@k and selected-answer accuracy.

A large gap between these measurements suggests an opportunity to
improve selection.

A small gap alongside low pass@k suggests a capability or knowledge
problem.

### Course material

- [Lecture 20, p. 5 — Coverage and pass@k](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf#page=5)
- [Lecture 20, p. 14 — Execution consensus](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf#page=14)
- [Lecture 20, p. 20 — Limits of refinement](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf#page=20)

---

# 5. Recommended Development Roadmap

## Phase A — Reliability and measurement

Complete these before relying heavily on additional benchmark results.

- [ ] Include compaction requests in usage accounting.
- [ ] Add a failed-compaction regression test.
- [ ] Preserve exact task constraints during compaction.
- [ ] Validate benchmark manifests before resuming.
- [ ] Separate evidence presence from semantic verification.
- [ ] Track validator-induced regressions.

## Phase B — DABStep research quality

- [ ] Complete the full v4 evaluation.
- [ ] Report paired changes against v3.
- [ ] Separate formatting improvements from helper improvements.
- [ ] Run the skill-versus-helper factorial experiment.
- [ ] Measure repeated-run variability.
- [ ] Construct fresh analytical questions.
- [ ] Evaluate generalization outside the original benchmark.

## Phase C — Agent architecture research

- [ ] Compare direct specialist execution with delegation.
- [ ] Evaluate information preservation across handoffs.
- [ ] Introduce structured experiment memory.
- [ ] Measure context-compaction drift.
- [ ] Investigate candidate coverage and selection.
- [ ] Introduce critics only where measurable selection errors exist.

## Phase D — Public-facing Jack

Before public deployment, evaluate:

- [ ] Correct representation of Russell's experience.
- [ ] Appropriate uncertainty when information is unavailable.
- [ ] Separation of public information and private data.
- [ ] Authorization for external actions.
- [ ] Resource limits per conversation.
- [ ] Reliable handling of interrupted tasks.
- [ ] Human review for consequential actions.
- [ ] Monitoring and incident recovery.

Public deployment requires a separate readiness assessment.

---

# 6. Prioritized Study Plan

The following materials have the highest immediate relevance to
Russell's current implementation.

| Priority | Material | What to study | Apply it to |
|---|---|---|---|
| 1 | [Lecture 3, pp. 47–50](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf#page=47) | State estimation and summary drift | Memory reliability |
| 2 | [Assignment 2](https://github.com/cmu-agents/assignment-2/blob/main/ASSIGNMENT.md) | Validator evaluation | Submission correctness |
| 3 | [Lecture 4, pp. 29–41](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf#page=29) | Skills, executable knowledge and retrieval | DABStep helpers |
| 4 | [Trust lecture, p. 20](https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf#page=20) | Trajectory evaluation | Behavioral scoring |
| 5 | [Lecture 15, pp. 17–20](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf#page=17) | Checkpointing and testing | Benchmark reproducibility |
| 6 | [Lecture 20](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf) | Candidate generation and selection | Difficult analytical questions |
| 7 | [Lecture 5](https://www.cmu-agents.com/slides/lecture-05-planning.pdf) | Planning and decomposition | Jack's delegation |
| 8 | [ReAct](https://arxiv.org/abs/2210.03629) | Reasoning and environmental feedback | Agent loop |
| 9 | [Toolformer](https://arxiv.org/abs/2302.04761) | Learning useful tool invocation | Tool-selection research |
| 10 | [Agent Workflow Memory](https://arxiv.org/abs/2409.07429) | Reusable procedural experience | Future memory architecture |

---

# 7. Potential Research Contributions

The existing project could develop into several interesting empirical
research projects.

## Research direction A

### When Should Agent Skills Become Executable Tools?

Investigate the trade-off between natural-language procedural knowledge
and deterministic implementations.

DABStep provides a natural environment for this study.

Potential contributions:

- A taxonomy of procedural agent failures.
- Controlled comparisons of skills and functions.
- Measurements of knowledge transfer.
- Evidence about when tool specialization improves reliability.
- Analysis of performance on unfamiliar schemas.

## Research direction B

### When Validators Make Agents Worse

Study how incorrect, ambiguous or overly restrictive feedback changes
agent behavior.

Task 1493 is an excellent motivating example.

Possible research questions:

- How frequently do validators reject correct solutions?
- How frequently does rejection change the underlying analytical method?
- Can feedback wording reduce these regressions?
- Should an agent preserve its original answer during formatting repairs?
- How does validator accuracy affect end-to-end performance?

This is particularly promising because the project already contains
real examples of the phenomenon.

## Research direction C

### Decision-Preserving Context Compaction for Data Science Agents

Investigate the difference between preserving conversational information
and preserving the ability to make correct future decisions.

Potential evaluation tasks:

- Remembering unsuccessful experiments.
- Preserving dataset identity.
- Maintaining train-test separation.
- Avoiding repeated analytical mistakes.
- Preserving assumptions and constraints.
- Recovering evidence from historical computations.

Of these three directions, research direction B currently has the
strongest concrete motivating evidence in the project.

A literature review would still be required to establish research novelty.

---

# 8. What I Would Defer

The following capabilities are interesting, but their immediate
engineering value has not yet been established.

- Large-scale multi-agent expansion.
- Autonomous skill generation without validation.
- Complex tree-search infrastructure.
- Reinforcement learning infrastructure.
- Fine-tuning a dedicated model.
- Additional agent framework dependencies.
- A persistent vector database for every conversation.

Each should be justified by a measurable failure of the current system.

For example, if the model repeatedly understands a procedure but implements
it inconsistently, a tested helper may provide a more direct intervention
than training a new model.

If the model generates correct candidates but selects poorly, a verifier
may be appropriate.

If correct candidates are never generated, additional knowledge,
better representations or model improvements may be warranted.

---

# 9. Final Assessment

Russell's BaseAgent has a credible engineering foundation and an
increasingly strong experimental development process.

The project already demonstrates several qualities expected in serious
agent research:

- Iterative evaluation.
- Failure investigation.
- Quantitative comparison.
- Trajectory inspection.
- Separation of model behavior and harness behavior.
- Willingness to investigate regressions.

The next stage of development should establish stronger evidence that
the system behaves reliably under changing conditions.

The three most important questions are:

1. Can the agent establish that its answer is correct?
2. Can it preserve important knowledge throughout long tasks?
3. Can improvements be demonstrated on genuinely unfamiliar problems?

Answering these questions convincingly would substantially improve both
the engineering quality of Jack and the research value of the project.

---

# Appendix A — Review Evidence

## Executed tests

| Test module | Result |
|---|---|
| tests/core/test_agent.py | Passed |
| tests/evals/test_dabstep_run.py | Passed |
| tests/agents/test_analyst.py | Passed |
| Combined | 156 passed |

## Additional reviewer experiments

| Experiment | Result |
|---|---|
| Empty compaction response | Older unique identifier disappeared from the active prompt |
| Successful compaction response | Identifier retained |
| Compaction token accounting | 145 simulated tokens, 45 recorded |
| Evidence-presence check | Incorrectly associated numerical value passed presence check |
| Exact paired McNemar calculation | p ≈ 0.405 for 21 fixes and 15 regressions |

## Limitations

- Published benchmark scores were taken from the project's walkthrough.
- The full benchmark was not independently rerun.
- The compaction experiments used a scripted model.
- Findings about generalization require additional experiments.
- Architecture recommendations are reviewer judgments.
- The CMU knowledge base remains under development.
- This review covers the pinned revision and may become outdated as
  the project evolves.
