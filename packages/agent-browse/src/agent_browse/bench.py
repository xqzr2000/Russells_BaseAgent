"""A small fixed-page benchmark for the browsing agent, outside the chat room.

Each task starts from a public page, asks one question with a known answer and
is graded pass or fail. Every run writes the usual run log, with a ``bench``
block that holds the grade, so ``python -m agent_browse.traj`` and
``python -m agent_browse.push_runs`` work on bench runs as on chat runs.

    python -m agent_browse.bench                 # all tasks
    python -m agent_browse.bench --task sklearn-rf-default
    python -m agent_browse.bench --list

A task passes when the run ends with an answer, the answer contains every
expected phrase (any one of each group's alternatives, case-insensitive), at
least one source it cites is a page the browser opened on the task's site, and,
for multi-tab tasks, the browser reached the page the answer is on. Brief
tasks must also return a structured CompetitionBrief with its fields filled.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from agent_browse.agent import DEFAULT_STEP_CAP, BrowseAnswer, BrowseResult, QuotaError, run_browse
from agent_browse.runlog import Pricing, RunRecorder, scrub


@dataclass(frozen=True)
class BenchTask:
    id: str
    start_url: str
    question: str
    expect: tuple[tuple[str, ...], ...]  # every group must match; any alternative in a group counts
    site: str  # a cited, opened page must be on this host (or a subdomain)
    must_open: tuple[str, ...] = ()  # if set, the browser must have shown a page whose path has one of these
    output: str = "answer"  # "answer" (free text) or "brief" (a fixed-field CompetitionBrief)


TITANIC_DATA = ("/competitions/titanic/data", "/c/titanic/data")
HOUSE_PRICES = "house-prices-advanced-regression-techniques"

TASKS: tuple[BenchTask, ...] = (
    BenchTask(
        id="kaggle-titanic-metric",
        start_url="https://www.kaggle.com/competitions/titanic/overview/evaluation",
        question="What evaluation metric does this Kaggle competition use to score submissions?",
        expect=(("accuracy",),),
        site="kaggle.com",
    ),
    BenchTask(
        id="kaggle-titanic-files",
        start_url="https://www.kaggle.com/competitions/titanic/data",
        question="Which data files does this Kaggle competition provide? List their file names.",
        expect=(("train.csv",), ("test.csv",), ("gender_submission.csv",)),
        site="kaggle.com",
    ),
    BenchTask(
        id="kaggle-house-prices-metric",
        start_url=(
            "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques"
            "/overview/evaluation"
        ),
        question="How are submissions to this Kaggle competition evaluated? Name the metric exactly.",
        expect=(("rmse", "root mean squared error", "root-mean-squared-error",
                 "root mean square error"), ("log",)),
        site="kaggle.com",
    ),
    BenchTask(
        id="sklearn-rf-default",
        start_url=(
            "https://scikit-learn.org/stable/modules/generated/"
            "sklearn.ensemble.RandomForestClassifier.html"
        ),
        question="What is the default value of n_estimators for this scikit-learn estimator?",
        expect=(("100",),),
        site="scikit-learn.org",
    ),
    # Multi-tab tasks: they start on the competition's overview page, and the answer is only on
    # its Data tab, so the agent has to get there (checked with must_open).
    BenchTask(
        id="kaggle-titanic-data-size",
        start_url="https://www.kaggle.com/competitions/titanic",
        question="How large are this Kaggle competition's data files in total?",
        expect=(("93.08",),),
        site="kaggle.com",
        must_open=TITANIC_DATA,
    ),
    BenchTask(
        id="kaggle-titanic-embarked",
        start_url="https://www.kaggle.com/competitions/titanic",
        question=(
            "In this Kaggle competition's data dictionary, what do the codes C, Q and S "
            "in the embarked column stand for?"
        ),
        expect=(("cherbourg",), ("queenstown",), ("southampton",)),
        site="kaggle.com",
        must_open=TITANIC_DATA,
    ),
    BenchTask(
        id="kaggle-titanic-brief",
        start_url="https://www.kaggle.com/competitions/titanic",
        question=(
            "Write a short brief of this Kaggle competition for a data scientist: the evaluation "
            "metric, the names of the data files, and what the example submission file assumes."
        ),
        expect=(("accuracy",), ("train.csv",), ("test.csv",), ("gender_submission.csv",),
                ("female",)),
        site="kaggle.com",
        must_open=TITANIC_DATA,
    ),
    # Fixed-field briefs (agent_browse.kaggle): the same pages, but the answer must fill the
    # CompetitionBrief fields, which is what Jack would hand to the data-science agents.
    BenchTask(
        id="kaggle-titanic-competition-brief",
        start_url="https://www.kaggle.com/competitions/titanic",
        question="",  # the brief's own task text is used
        expect=(("accuracy",), ("train.csv",), ("test.csv",), ("gender_submission.csv",)),
        site="kaggle.com",
        must_open=TITANIC_DATA,
        output="brief",
    ),
    BenchTask(
        id="kaggle-house-prices-competition-brief",
        start_url=f"https://www.kaggle.com/competitions/{HOUSE_PRICES}",
        question="",
        expect=(("rmse", "root mean squared error", "root-mean-squared-error",
                 "root mean square error"), ("log",), ("train.csv",), ("sample_submission.csv",)),
        site="kaggle.com",
        must_open=(f"/competitions/{HOUSE_PRICES}/data", f"/c/{HOUSE_PRICES}/data"),
        output="brief",
    ),
)


def task_prompt(task: BenchTask) -> str:
    if task.output == "brief":
        from agent_browse.kaggle import brief_prompt

        return brief_prompt(task.start_url)
    return f"{task.question}\nStarting page: {task.start_url}"


def output_type_for(task: BenchTask):
    if task.output == "brief":
        from agent_browse.kaggle import CompetitionBrief

        return CompetitionBrief
    return BrowseAnswer


def _host_matches(url: str, site: str) -> bool:
    host = urlparse(url).netloc.lower().split(":")[0]
    return host == site or host.endswith("." + site)


def grade(task: BenchTask, result: BrowseResult) -> dict[str, Any]:
    """Pass or fail, with the reasons a run failed."""
    text = " ".join(result.summary.lower().split())
    missing = [group[0] for group in task.expect
               if not any(" ".join(alt.lower().split()) in text for alt in group)]
    cited_on_site = [s.url for s in result.sources if _host_matches(s.url, task.site)]
    reasons = []
    if not result.answered:
        reasons.append(f"stopped: {result.stop_reason}")
    if missing:
        reasons.append("answer missing: " + ", ".join(missing))
    if not cited_on_site:
        reasons.append(f"no cited page on {task.site} that the browser opened")
    reached = [u for u in result.opened if any(p in urlparse(u).path for p in task.must_open)]
    if task.must_open and not reached:
        reasons.append(f"never reached {task.must_open[0]}")
    missing_fields: list[str] = []
    if task.output == "brief":
        from agent_browse.kaggle import CompetitionBrief

        if result.data is None:
            reasons.append("no structured brief (answered in plain text)")
        else:
            missing_fields = CompetitionBrief(**result.data).missing()
            if missing_fields:
                reasons.append("brief fields empty: " + ", ".join(missing_fields))
    return {
        "task": task.id,
        "start_url": task.start_url,
        "passed": not reasons,
        "reasons": reasons,
        "expected": [list(g) for g in task.expect],
        "cited_on_site": cited_on_site,
        "must_open": list(task.must_open),
        "reached": reached,
        "opened": list(result.opened),
        "notes": list(result.notes),
        "data": result.data,
    }


def write_grade(path: Path | None, verdict: dict[str, Any], secrets: tuple[str, ...] = ()) -> None:
    """Add the grade to the run log the recorder already wrote (scrubbed like the rest)."""
    if path is None or not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data["bench"] = verdict
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    path.write_text(scrub(text, secrets) + "\n", encoding="utf-8")


def step_cap_from_env() -> int:
    try:
        return max(1, int(os.getenv("BROWSE_STEPS", DEFAULT_STEP_CAP)))
    except ValueError:
        return DEFAULT_STEP_CAP


async def run_task(task: BenchTask, *, client: Any, step_cap: int, price_source: str,
                   out=print, **browse_kwargs) -> tuple[dict[str, Any], RunRecorder]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    input_price, output_price = client.prices()
    recorder = RunRecorder(
        task=task_prompt(task),
        run_id=f"{stamp}-bench-{task.id}-{uuid4().hex[:6]}",
        settings={
            "agent": "browse-bench",
            "bench_task": task.id,
            "provider": client.provider.name,
            "model": client.model,
            "reasoning_effort": client.reasoning_effort,
            "step_cap": step_cap,
            "start_url": task.start_url,
            "search_query": task.id,
        },
        pricing=Pricing(input_price, output_price, price_source),
        secrets=(client.api_key,),
    )
    result = await run_browse(
        task_prompt(task),
        model=client.pydantic_model(),
        recorder=recorder,
        step_cap=step_cap,
        model_settings=client.pydantic_settings(),
        progress=lambda text: out(f"{task.id}> … {text}"),
        start_urls=(task.start_url,),
        output_type=output_type_for(task),
        **browse_kwargs,
    )
    verdict = grade(task, result)
    verdict["answer"] = result.summary[:500]
    write_grade(recorder.path, verdict, recorder.secrets)
    return verdict, recorder


def verdict_line(verdict: dict[str, Any], recorder: RunRecorder) -> str:
    s = recorder.summary
    mark = "PASS" if verdict["passed"] else "FAIL"
    why = "" if verdict["passed"] else "  (" + "; ".join(verdict["reasons"]) + ")"
    return (f"{mark} {verdict['task']}: {s.get('steps', 0)} steps, {s.get('tool_calls', 0)} tools, "
            f"{s.get('input_tokens', 0):,} in / {s.get('output_tokens', 0):,} out, "
            f"${s.get('cost_usd', 0):.4f}, {s.get('seconds', 0):.0f}s{why}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the fixed-page browsing benchmark.")
    parser.add_argument("--task", action="append", default=[], help="run only this task id")
    parser.add_argument("--list", action="store_true", help="list the tasks and exit")
    args = parser.parse_args(argv)

    if args.list:
        for task in TASKS:
            question = task.question or "(fixed-field competition brief)"
            print(f"{task.id}: {question}\n    {task.start_url}")
        return 0
    known = {t.id: t for t in TASKS}
    unknown = [t for t in args.task if t not in known]
    if unknown:
        print("Unknown task: " + ", ".join(unknown) + ". Use --list.")
        return 2
    tasks = [known[t] for t in args.task] if args.task else list(TASKS)

    from dotenv import load_dotenv

    from agent_browse.models import PRICE_SOURCE, BrowseModel, ModelError

    load_dotenv()
    try:
        client = BrowseModel.from_env()
    except ModelError as exc:
        print(f"Setup error: {exc}")
        return 2
    step_cap = step_cap_from_env()
    print(f"bench> Using {client.provider.label} with {client.model}, {step_cap} steps per task.")

    passed = 0
    for task in tasks:
        try:
            verdict, recorder = asyncio.run(
                run_task(task, client=client, step_cap=step_cap, price_source=PRICE_SOURCE))
        except QuotaError as exc:
            print(f"bench> Stopped: {exc}. {client.provider.quota_notice}")
            break
        passed += verdict["passed"]
        print(verdict_line(verdict, recorder))
        if recorder.path:
            print(f"    saved {recorder.path}")
    print(f"bench> {passed}/{len(tasks)} passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
