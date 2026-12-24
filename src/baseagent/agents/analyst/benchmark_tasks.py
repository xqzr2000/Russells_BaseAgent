"""Benchmark questions for the lessons: draw one at random, and check one answer.

The draw is done by code, not by a model: a language model asked to "pick at random" keeps
picking the same few. It picks the benchmark first (DABStep or Spider, half and half), then the
question. Every question is in the pool, including the ones the analyst has never got right, so
a lesson shows what he does on whatever comes up.

**DABStep** publishes only ten answers. For the other 444 questions the key is **our own
results**: the leaderboard marked every answer of our own submissions right or wrong
(``make lesson-data`` downloads those files, and no other team's).

* the same as an answer of ours that was marked right -> right
* different from it -> wrong (rarely, a rounding difference)
* never right in any of our runs -> wrong if it repeats an answer marked wrong, else it can't
  be checked

**Spider** (the 135 SQLite questions of Spider 2.0-Lite) is checked with the benchmark's own
evaluator, on the result of the submitted query.

``Verdict`` never carries the right answer, and neither does anything else the agent sees.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal

from baseagent.agents.analyst.sql import KNOWLEDGE_MARK, Database, result_frame

ROOT = Path(__file__).resolve().parents[4]  # data/ and runs/ are here
EVALS = ROOT / "evals"
OUR_SUBMISSIONS = "xqzr2000-Jack-"  # submission ids start with this; anything else is ignored
DATA_HINT = "Run `make lesson-data` in the terminal (about 30 MB, no key needed), then ask again."
SPIDER_HINT = "`evals/spider/README.md` says how to get its databases."
DABSTEP, SPIDER = "DABStep", "Spider"

_random = random.SystemRandom()


@dataclass(frozen=True)
class BenchmarkTask:
    """One question, as the analyst gets it. No answer: that stays in this module."""

    benchmark: str  # DABSTEP or SPIDER
    task_id: str
    level: str
    question: str
    guidelines: str = ""  # DABStep: the answer's format
    database: str = ""  # Spider: the database the question is about
    knowledge_name: str = ""  # Spider: a document with definitions, for some questions
    knowledge: str = ""

    @property
    def label(self) -> str:
        return f"{self.benchmark} {self.task_id}" + (f" ({self.level})" if self.level else "")

    @property
    def message(self) -> str:
        """The question as the benchmark runs send it."""
        text = self.question
        if self.guidelines:
            text += f"\n\nGuidelines: {self.guidelines}"
        if self.knowledge:
            text += f"{KNOWLEDGE_MARK}{self.knowledge_name}):\n\n{self.knowledge}"
        return text

    @property
    def shown(self) -> str:
        """The question for the screen: the knowledge document is only named."""
        text = self.question
        if self.guidelines:
            text += f"\n\nGuidelines: {self.guidelines}"
        if self.database:
            text += f"\n\nDatabase: {self.database}"
        if self.knowledge:
            text += f"\n\nComes with definitions: {self.knowledge_name}"
        return text


@dataclass(frozen=True)
class Verdict:
    status: Literal["right", "wrong", "unchecked"]
    how: str  # how it was checked, for the screen


class TasksMissing(Exception):
    """A benchmark isn't on this machine; the message says how to get it."""


def _module(name: str, path: Path) -> ModuleType:
    """A module of ``evals/``, which lives outside the package."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up while it loads
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _dabstep() -> ModuleType:
    """The DABStep loader and the official scorer."""
    return _module("baseagent_evals_dabstep", EVALS / "dabstep" / "dabstep.py")


def _spider() -> ModuleType:
    """The Spider runner: the databases, and the benchmark's own evaluator."""
    return _module("baseagent_evals_spider_run", EVALS / "spider" / "run.py")


def spider2_dir() -> Path:
    """The Spider2 clone next to the repo (it holds the answers, so the agent never gets the path)."""
    return Path(os.environ.get("SPIDER2_DIR") or ROOT.parent / "Spider2")


def dabstep_revision() -> str:
    """The version of the DABStep data every run uses."""
    return json.loads((EVALS / "dabstep" / "data.lock.json").read_text())["revision"]


def cost(usage: list[dict], model: str) -> float | None:
    """USD for these turns, or None for a model without a price in ``evals/pricing.py``."""
    pricing = _module("baseagent_evals_pricing", EVALS / "pricing.py")
    if model not in pricing.PRICES:
        return None
    return sum(pricing.cost_of(turn, model) for turn in usage)


# ---------------------------------------------------------------- the pool

def _load() -> list:
    """Every DABStep question once: six of the ten dev questions are also among the 450 (dev,
    which has the answer, comes first), so there are 454."""
    dabstep, data = _dabstep(), ROOT / "data" / "dabstep"
    try:
        tasks = [*dabstep.load_tasks("dev", data), *dabstep.load_tasks("default", data)]
    except FileNotFoundError:
        raise TasksMissing(f"The DABStep questions aren't downloaded yet. {DATA_HINT}") from None
    unique: dict[str, object] = {}
    for task in tasks:
        unique.setdefault(task.task_id, task)
    return list(unique.values())


def dabstep_tasks() -> list[BenchmarkTask]:
    return [BenchmarkTask(DABSTEP, t.task_id, t.level, t.question.strip(), t.guidelines.strip()) for t in _load()]


def spider_tasks() -> list[BenchmarkTask]:
    """The SQLite questions whose database is on this machine."""
    spider, folder = _spider().spider, spider2_dir()
    if not (folder / spider.QUESTIONS).is_file():
        raise TasksMissing(f"The Spider questions aren't on this machine. {SPIDER_HINT}")
    databases = spider.database_paths(folder)
    tasks = []
    for row in spider.load_examples(folder):
        if spider.key(row["db"]) in databases:
            name = row.get("external_knowledge") or ""
            tasks.append(BenchmarkTask(
                SPIDER, row["instance_id"], "", row["question"].strip(), database=row["db"], knowledge_name=name,
                knowledge=spider.knowledge_text(name, folder).strip() if name else ""))
    if not tasks:
        raise TasksMissing(f"The Spider databases aren't on this machine. {SPIDER_HINT}")
    return tasks


def draw() -> tuple[BenchmarkTask, list[str]]:
    """(any question, the benchmarks missing here). Each benchmark is as likely as the other, and
    within it each question."""
    pools: list[list[BenchmarkTask]] = []
    missing: dict[str, str] = {}
    for name, load in ((DABSTEP, dabstep_tasks), (SPIDER, spider_tasks)):
        try:
            pools.append(load())
        except TasksMissing as exc:
            missing[name] = str(exc)
    if not pools:
        raise TasksMissing(" ".join(missing.values()))
    return _random.choice(_random.choice(pools)), list(missing)


def find(wanted: str) -> BenchmarkTask:
    """The question a user names: "DABStep 1305", "1305", "local029", "Spider 29"."""
    number = re.search(r"\d+", wanted)
    if number and re.search(r"local|spider", wanted, re.IGNORECASE):
        task_id, tasks = f"local{int(number.group()):03d}", spider_tasks()
    else:
        task_id, tasks = number.group() if number else "", dabstep_tasks()
    for task in tasks:
        if task.task_id == task_id:
            return task
    raise KeyError(f"There is no question {wanted.strip()!r}.")


def database_of(task: BenchmarkTask) -> Database:
    """A Spider question's database, with its schema files, to be opened read-only."""
    spider, folder = _spider().spider, spider2_dir()
    key = spider.key(task.database)
    return Database(name=task.database, path=spider.database_paths(folder)[key],
                    schema_dir=spider.schema_dirs(folder).get(key))


# ---------------------------------------------------------------- checking

def _same(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


def _our_results(task_id: str) -> tuple[list[str], list[str]]:
    """(answers marked right, answers marked wrong) for this question in our own submissions."""
    right: list[str] = []
    wrong: list[str] = []
    folder = ROOT / "runs" / "dabstep" / "scores" / "data" / "task_scores"
    for path in sorted(folder.glob(f"v1__{OUR_SUBMISSIONS}*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("task_id")) != task_id or not str(row.get("submission_id", "")).startswith(OUR_SUBMISSIONS):
                continue
            (right if row.get("score") else wrong).append(str(row.get("agent_answer") or ""))
    return right, wrong


def check(task: BenchmarkTask, answer: str) -> Verdict:
    """Right, wrong or can't be checked, with the benchmark's official scorer. ``answer`` is the
    answer itself for DABStep, and the query for Spider."""
    if task.benchmark == SPIDER:
        return _check_query(task, answer)
    scorer = _dabstep().question_scorer
    key = next((t.answer for t in _load() if t.task_id == task.task_id), "")
    if key:
        return Verdict("right" if scorer(answer, key) else "wrong",
                       "DABStep's official scorer, against its published answer")
    right, wrong = _our_results(task.task_id)
    if not right and not wrong:
        return Verdict("unchecked", "DABStep doesn't publish this answer, and our own scored runs aren't on this "
                                    "machine (`make lesson-data` downloads them)")
    # Word-for-word matches first: the scorer allows small differences, in both directions.
    if any(_same(answer, a) for a in right):
        return Verdict("right", "the same as an answer of ours that the DABStep leaderboard marked right")
    if any(_same(answer, a) for a in wrong):
        return Verdict("wrong", "the same as an answer of ours that the DABStep leaderboard marked wrong")
    if any(scorer(answer, a) for a in right):
        return Verdict("right", "DABStep's official scorer, against an answer of ours that the leaderboard marked right")
    if right:
        return Verdict("wrong", "DABStep's official scorer, against an answer of ours that the leaderboard marked right")
    return Verdict("unchecked", "DABStep doesn't publish this answer, and none of our scored runs has got this question right")


def _check_query(task: BenchmarkTask, sql: str) -> Verdict:
    """The way the benchmark runs are scored: run the query again for its full result, and let
    Spider2's evaluator compare it with the expected table. Only 0 or 1 comes back."""
    runner = _spider()
    try:
        frame = result_frame(database_of(task).path, sql, runner.RESULT_SECONDS)
        with tempfile.TemporaryDirectory(prefix="lesson-check-") as tmp:
            results = Path(tmp) / "exec_result"
            results.mkdir()
            frame.to_csv(results / f"{task.task_id}.csv", index=False)
            score = runner.official_scores(results, spider2_dir(), Path(tmp) / "evaluator.log")[task.task_id]
    except Exception as exc:  # noqa: BLE001  a broken check says nothing about the answer
        return Verdict("unchecked", f"Spider's evaluator couldn't run ({type(exc).__name__})")
    return Verdict("right" if score else "wrong", "Spider's official evaluator, on the result of his query")
