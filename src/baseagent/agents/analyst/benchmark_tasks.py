"""Benchmark questions for the lessons: draw one at random, and check one answer.

The draw is done by code, not by a model: a language model asked to "pick at random" keeps
picking the same few. Every question is in the pool, including the ones the analyst has never
got right, so a lesson shows what he does on whatever comes up.

Checking one answer needs an answer key, and DABStep publishes only ten answers. For the other
444 questions the key is **our own results**: the leaderboard marked every answer of our own
submissions right or wrong (``make lesson-data`` downloads those files, and no other team's).

* the same as an answer of ours that was marked right -> right
* different from it -> wrong (rarely, a rounding difference)
* never right in any of our runs -> wrong if it repeats an answer marked wrong, else it can't
  be checked

``Verdict`` never carries the right answer, and neither does anything else the agent sees.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal

ROOT = Path(__file__).resolve().parents[4]  # data/ and runs/ are here
EVALS = ROOT / "evals"
OUR_SUBMISSIONS = "xqzr2000-Jack-"  # submission ids start with this; anything else is ignored
DATA_HINT = "Run `make lesson-data` in the terminal (about 30 MB, no key needed), then ask again."

_random = random.SystemRandom()


@dataclass(frozen=True)
class BenchmarkTask:
    """One question, as the analyst gets it. No answer: that stays in this module."""

    benchmark: str  # "DABStep"
    task_id: str
    level: str
    question: str
    guidelines: str

    @property
    def label(self) -> str:
        return f"{self.benchmark} {self.task_id}" + (f" ({self.level})" if self.level else "")

    @property
    def message(self) -> str:
        """The question as the benchmark runs send it."""
        return f"{self.question}\n\nGuidelines: {self.guidelines}"


@dataclass(frozen=True)
class Verdict:
    status: Literal["right", "wrong", "unchecked"]
    how: str  # how it was checked, for the screen


class TasksMissing(Exception):
    """The benchmark isn't on this machine; the message says how to get it."""


def _dabstep() -> ModuleType:
    """``evals/dabstep/dabstep.py`` (the loader and the official scorer), which lives outside
    the package."""
    name = "baseagent_evals_dabstep"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, EVALS / "dabstep" / "dabstep.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up while it loads
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _load() -> list:
    """Every question once: six of the ten dev questions are also among the 450 (dev, which
    has the answer, comes first), so there are 454."""
    dabstep, data = _dabstep(), ROOT / "data" / "dabstep"
    try:
        tasks = [*dabstep.load_tasks("dev", data), *dabstep.load_tasks("default", data)]
    except FileNotFoundError:
        raise TasksMissing(f"The DABStep questions aren't downloaded yet. {DATA_HINT}") from None
    unique: dict[str, object] = {}
    for task in tasks:
        unique.setdefault(task.task_id, task)
    return list(unique.values())


def _public(task) -> BenchmarkTask:
    return BenchmarkTask("DABStep", task.task_id, task.level, task.question.strip(), task.guidelines.strip())


def all_tasks() -> list[BenchmarkTask]:
    return [_public(task) for task in _load()]


def draw() -> BenchmarkTask:
    """Any question, each as likely as the others."""
    return _random.choice(all_tasks())


def find(wanted: str) -> BenchmarkTask:
    """The question a user names, e.g. "DABStep 1305", "task 1305" or "1305"."""
    number = re.search(r"\d+", wanted)
    if number:
        for task in all_tasks():
            if task.task_id == number.group():
                return task
    raise KeyError(f"There is no DABStep question {wanted.strip()!r}.")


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
    """Right, wrong or can't be checked, with the benchmark's official scorer."""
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
