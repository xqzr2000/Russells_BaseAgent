"""The data analyst as a teacher: one benchmark question, solved on screen step by step.

Scores say how often the analyst is right; a lesson shows how he works. Jack draws a random
question (``draw_task``) and hands the chat over. The analyst explains the question and asks
for a yes. Then the lesson runs by itself: a card (``cards.py``) per step with what he does and
why, the code and its real result, followed by what it teaches; at the end he submits, and the
answer is checked.

``AnalystLessonAgent`` is a subclass, not a setting of ``AnalystAgent``, so the unattended
benchmark runs keep exactly the prompt and tools they were measured with.

What differs from the unattended analyst:

* A plain reply ends the turn, so every step is a message of its own. After the user's yes, the
  lesson says "next" and "submit" itself, after a short pause (``follow_up``). Stop ends that; a
  question is answered and nothing more; "go on" resumes. "One step at a time" makes it wait.
* The question's evidence, code and checks last for the whole lesson, not for one message.
* The tools depend on the question. DABStep: ``show_step`` runs Python in place of ``run_python``.
  Spider: it runs one SQL query, next to the unattended ``describe_table`` and ``profile_column``
  (``lesson_sql.py``). It runs once per message, never in the one that presents the question.
* ``submit_answer`` works only once the answer is on screen or the user says submit, runs the
  same checks as in the unattended runs, then gets a verdict from ``benchmark_tasks.check``. The
  verdict never includes the right answer, and ``lesson_guard`` keeps the answer files out of
  the Python session; the SQL tools reach nothing but the question's database.

Each lesson is saved as one file, ``runs/lessons/<time>-<benchmark>-<id>.json``: the question,
every step, the answer, the verdict and the full event log. A wrong answer is traced from it.
After the verdict there is also ``....ipynb`` with the same name, and a download in the chat: the
lesson as a notebook a reader can check and rerun (``lesson_notebook.py``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import nbformat

from baseagent.agents import register_agent
from baseagent.agents.analyst import agent as analyst
from baseagent.agents.analyst import benchmark_tasks, lesson_notebook
from baseagent.agents.analyst.agent import AnalystAgent, clip, read_file
from baseagent.agents.analyst.answer_format import rule_for
from baseagent.agents.analyst.benchmark_tasks import BenchmarkTask, TasksMissing, Verdict
from baseagent.agents.analyst.cards import CODE_LINES, CODE_WIDTH, card, code_problem, result_blocks, too_wide
from baseagent.agents.analyst.lesson_prompt import python_prompt, sql_prompt
from baseagent.agents.analyst.sql import describe_table, profile_column
from baseagent.agents.data_science.notebook import NOTEBOOK_MIME
from baseagent.core.agent import FollowUp, TurnResult
from baseagent.core.events import Attachment
from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

log = logging.getLogger(__name__)

LESSON_AGENT = "analyst_lesson"
QUESTION_KEYS = ("outputs", "code", "refusals", "submission", "restarts", "queries", "described", "profiled",
                 "sql_errors")
SAYS_SUBMIT = re.compile(r"\bsubmit|\bhand (?:it|that) in\b|\bcheck (?:it|(?:the|your|that) answer)\b", re.IGNORECASE)
# On top of the analyst's setup: numbers print as 10.3, not np.float64(10.3), and text in a table
# isn't cut off at 50 characters.
READABLE = "np.set_printoptions(legacy='1.25')\npd.set_option('display.max_colwidth', 200)"
START_MESSAGE = "Explain this question to me first: what it asks, the data, what makes it tricky, and your plan."

# The lesson's own pace. After the user's yes, these messages come by themselves.
PAUSE_SECONDS = 6.0  # time to read a card before the next one starts
NEXT, SUBMIT = "next", "submit"
SUBMIT_AGAIN = ("submit. Nothing has been handed in yet, so there is no verdict. Call submit_answer now, with the "
                "answer you stand by.")
WRAP_UP = "next. Make this the last step: work out the final answer in it, then give it."
WRAP_UP_STEPS = 8
MAX_AUTO_TURNS = 20
# A whole message that only says to carry on, e.g. "yes", "ok, go on please", "run the rest".
GO_ON = re.compile(
    r"\W*(?:(?:yes|yeah|yep|yup|sure|ok|okay|please|start|begin|next|continue|resume|proceed|carry on|keep going|"
    r"go on|go ahead|go|let'?s go|do it|do the rest|run it|run the rest|the rest|then|now|it|by yourself|on your own|"
    r"automatically)\b\W*)+", re.IGNORECASE)
ONE_AT_A_TIME = re.compile(r"\bone (?:step |card )?(?:at a time|by one)\b|\bwait (?:for me|after each)\b", re.IGNORECASE)
BY_ITSELF = re.compile(r"\bthe rest\b|\bby yourself\b|\bon your own\b|\bautomatic", re.IGNORECASE)
TEACHES = re.compile(r"\*\*what this tells us\b", re.IGNORECASE)
GIVES_ANSWER = re.compile(r"\*\*my answer\b|^my answer\s*:", re.IGNORECASE | re.MULTILINE)

VERDICTS = {"right": "right", "wrong": "wrong", "unchecked": "can't be checked"}

NO_TASK = ("No question has been drawn yet. When the user wants one, call draw_task. It picks at random; "
           "pass a question only when the user names one.")


def quoted(text: str) -> str:
    return "\n".join(f"> {line}".rstrip() for line in text.splitlines())


def pick(task: str) -> tuple[BenchmarkTask, bool, str]:
    """(the question, whether it was drawn, a note for the user): the one named in ``task``, else
    a random one."""
    try:
        if re.search(r"\d", task):
            return benchmark_tasks.find(task), False, ""
        chosen, missing = benchmark_tasks.draw()
    except (TasksMissing, KeyError) as exc:
        raise ToolError(str(exc.args[0])) from None
    note = f"(Only from {chosen.benchmark}: the {missing[0]} questions aren't on this machine.)" if missing else ""
    return chosen, True, note


def start_message(task: BenchmarkTask) -> str:
    """The message that opens a lesson. It names the question although the instructions have it too: with
    "this question" alone, after an earlier lesson, he thought he had been given none, drew another and
    handed the chat back (first random second question, Dec 23)."""
    return f"{START_MESSAGE}\n\n{task.label}:\n{quoted(task.shown)}"


def how_chosen(drawn: bool) -> str:
    return "Drawn at random" if drawn else "The one you asked for"


# ---------------------------------------------------------------- tools

@tool(name="draw_task", exclusive=True)
def hand_over_task(task: str = "", ctx: ToolContext = None) -> ToolResult:
    """Start a data-analyst lesson: draws a random benchmark question (DABStep in Python, or Spider
    in SQL) and hands the chat to the data analyst, who solves it on screen step by step.

    Args:
        task: Only when the user names a question: "DABStep 1305" or "Spider 29". Otherwise leave
            it empty: the question is drawn at random.
    """
    chosen, drawn, note = pick(task)
    ctx.agent.state["handoff"] = {"to": LESSON_AGENT, "message": start_message(chosen),
                                  "payload": {"task": chosen, "drawn": drawn}}
    parts = [f"**{how_chosen(drawn)}: {chosen.label}**", quoted(chosen.shown), note,
             "This is one for the data analyst. He'll explain it and ask you for a yes. Then he works through it by "
             "himself, step by step, and submits. To ask something, press Stop; \"go on\" lets him continue."]
    return ToolResult("\n\n".join(p for p in parts if p), end_turn=True)


@tool(exclusive=True)
def draw_task(task: str = "", ctx: ToolContext = None) -> ToolResult:
    """Start a new lesson with a random benchmark question.

    Args:
        task: Only when the user names a question: "DABStep 1305" or "Spider 29". Otherwise leave
            it empty: the question is drawn at random.
    """
    lesson = ctx.agent.lesson
    if lesson and lesson["started_turn"] == ctx.turn:
        raise ToolError(f"The question is already drawn, {lesson['task'].label}: it is in the user's message and in "
                        "your instructions. Explain that one now.", quiet=True)
    chosen, drawn, note = pick(task)
    # The new question may need the other tools (SQL or Python), so it starts in a turn of its own.
    ctx.agent.state["new_question"] = (chosen, drawn)
    shown = card("question", how=how_chosen(drawn), label=chosen.label, question=chosen.question,
                 guidelines=chosen.guidelines, database=chosen.database, knowledge=chosen.knowledge_name)
    return ToolResult(note or "A new question. First I'll explain it.", attachments=[shown], end_turn=True)


def finished_message(ctx: ToolContext, *, answer: bool = False) -> ToolResult | None:
    """He wrote the whole message and called the next tool in one go. End the message there: sent back, he
    wrote the same text again, and it vanished from the screen and reappeared (5 of 8 steps, Dec 23)."""
    lesson, history = ctx.agent.lesson, ctx.agent.memory.history
    written = (history[-1].get("content") or "") if history and history[-1].get("role") == "assistant" else ""
    if lesson is None or lesson["step_turn"] != ctx.turn or lesson["verdict"]:
        return None
    if not (GIVES_ANSWER.search(written) or (TEACHES.search(written) and not answer)):
        return None
    return ToolResult(written.strip(), end_turn=True, quiet=True)


def step_allowed(lesson: dict[str, Any] | None, turn: int, code: str, most_lines: int) -> None:
    """Raise the reason a step can't run now: too early, a second one, or code too long to read."""
    if lesson is None:
        raise ToolError("There is no question yet: call draw_task first.")
    if lesson["started_turn"] == turn:
        raise ToolError("Not yet: this message only explains the question and your plan. Write that, then wait.",
                        quiet=True)
    if lesson["step_turn"] == turn:
        raise ToolError("One step per message: write the teaching part for the step you just showed, then stop.",
                        quiet=True)
    if not code.strip():
        raise ToolError("There is no code to run.")
    problem = code_problem(code, most_lines)
    if problem and lesson["long_code_turn"] != turn:  # asked once per message, then run as it is
        lesson["long_code_turn"] = turn
        raise ToolError(f"Not run yet: {problem}. Rewrite it to fit the card: at most {most_lines} lines of at most "
                        f"{CODE_WIDTH} characters. Break long lines, show less, or leave part of it for the next "
                        "step.", quiet=True)


def add_run(lesson: dict[str, Any], turn: int, title: str, why: str, code: str, language: str, outputs: list[Any],
            error: str = "", again: bool = True) -> None:
    """Keep code that ran, with its outputs, for the notebook. ``add_step`` marks it as a step once it
    is on screen. ``again``: whether running failed code once more is safe (not after a timeout)."""
    lesson["runs"].append({"kind": "failed" if error else "hidden", "turn": turn, "title": title.strip(),
                           "why": why.strip(), "code": code.strip("\n"), "language": language, "outputs": outputs,
                           "error": error, "again": again})


def add_step(lesson: dict[str, Any], turn: int, title: str, why: str, code: str, language: str, text: str,
             blocks: list[dict[str, Any]]) -> Attachment:
    """Record a step that ran, and draw its card."""
    number = len(lesson["steps"]) + 1
    lesson["runs"][-1].update(kind="step", step=number)
    lesson["steps"].append({"step": number, "turn": turn, "title": title.strip(), "why": why.strip(),
                            "code": code, "result": text})
    lesson.update(step_turn=turn, answered=False)
    return card("step", number=number, title=title.strip(), why=why.strip(), code=code.strip("\n"),
                language=language, result=blocks)


def submitting_allowed(agent: AnalystLessonAgent) -> dict[str, Any]:
    """The lesson, if the answer may be handed in now."""
    lesson = agent.lesson
    if lesson is None:
        raise ToolError("There is no question yet: call draw_task first.")
    if lesson["verdict"]:
        raise ToolError("This question was already submitted, and it can be done only once.")
    message = agent.state.get("user_message", "")
    if not SAYS_SUBMIT.search(message) and not (lesson["answered"] and GO_ON.fullmatch(message)):
        raise ToolError("Not yet: give your answer in a message first (**My answer:**), and end it there.", quiet=True)
    if lesson["step_turn"] == agent.turn:
        raise ToolError("Not yet: first explain the step you just showed and give your answer (**My answer:**). It is "
                        "handed in with the next message.", quiet=True)
    return lesson


def not_handed_in(problem: ToolError) -> ToolError:
    """A refusal by the unattended checks, in words that can't be taken for the verdict. He once told the
    viewer "It was wrong" on "Answer not accepted yet" and stopped: no verdict, no notebook (Dec 23)."""
    return ToolError(f"Not handed in, so there is NO verdict yet. This is only a check of ours with a question: it "
                     f"compares names and formats, and doesn't know whether the answer is right. {problem} Decide now, "
                     "in this same message. If your answer holds, call submit_answer again with it: a column with a "
                     "matching name is no reason to drop a result you have checked. If you think it is wrong, don't "
                     "swap it unseen: show the other way with show_step, compare the two results for the viewer, and "
                     "give **My answer:** again.")


def not_seen() -> ToolError:
    """The answer on screen is the one that counts. After a question from our check he once replaced it with a
    query nobody had seen, not even he its result; the one on screen had been right (Dec 23)."""
    return ToolError("Not handed in, so there is NO verdict yet: the viewer hasn't seen this query's result. Submit the "
                     "query of a step you showed. If you now think this one is right, show it with show_step, compare "
                     "its result with your earlier answer, say which is right and why, and give **My answer:** again.",
                     quiet=True)


def close_lesson(agent: AnalystLessonAgent, submission: dict[str, Any], verdict: Verdict, **shown: Any) -> ToolResult:
    agent.lesson.update(submission=submission, verdict={"status": verdict.status, "how": verdict.how})
    notebook = agent.notebook_attachment()
    notes = "".join(f" Tell the viewer this too: {note}" for note in submission.get("notes") or [])
    return ToolResult(f"Verdict: {VERDICTS[verdict.status]}. Checked by: {verdict.how}.{notes} Now close the lesson.",
                      attachments=[card("verdict", status=verdict.status, how=verdict.how, **shown),
                                   *([notebook] if notebook else [])])


@tool(exclusive=True, timeout=3600)  # the kernel enforces settings.tool_timeout and interrupts
async def show_step(title: str, why: str, code: str, ctx: ToolContext = None) -> ToolResult:
    """Do one step of the lesson on screen: runs the code in the persistent Python session and
    shows a card with the title, the reason, the code and its result. Once per message.

    Args:
        title: The step in a few words, e.g. "Keep the rules that apply".
        why: One or two plain sentences: what you are about to do and why.
        code: Python source: short lines, few of them, with a comment where a viewer needs one. Show
            what they should see with print, or display(df) for a small table.
    """
    agent: AnalystLessonAgent = ctx.agent
    lesson = agent.lesson
    if done := finished_message(ctx):
        return done
    step_allowed(lesson, ctx.turn, code, CODE_LINES)
    await agent.ensure_kernel()
    result = await agent.kernel.execute(code, timeout=agent.settings.tool_timeout)
    if result.status == "restarted":
        await agent.prepare_kernel()
        agent.state["restarts"] = agent.state.get("restarts", 0) + 1
    text = result.text() or "(no output: print what the viewer needs to see)"
    text = text.replace("[figure saved to the notebook; you cannot view it]", "[chart: shown on the card; you can't see it]")
    agent.record_output(text)
    agent.state.setdefault("code", []).append(code)
    if not result.ok:  # shown as a failed call; the step isn't used up, so he can fix it now
        error = result.error or result.status
        output = nbformat.v4.new_output("error", ename=error.split(":")[0], evalue=error.partition(": ")[2],
                                        traceback=[error])
        add_run(lesson, ctx.turn, title, why, code, "python", [output], error, again=result.status == "error")
        return ToolResult(clip(text), is_error=True)
    add_run(lesson, ctx.turn, title, why, code, "python", result.outputs)
    blocks = result_blocks(result)
    problem = too_wide(blocks)
    if problem and lesson["too_wide_turn"] != ctx.turn:  # asked once per message, then shown as it is
        lesson["too_wide_turn"] = ctx.turn
        raise ToolError(f"Not shown yet: {problem} can't be read on the card. The code ran and its variables are "
                        "kept. Call show_step again and show only what this step is about: at most 6 columns with "
                        f"display(df[[...]]), or a few labelled numbers. What it returned:\n{clip(text, 3_000)}", quiet=True)
    shown = add_step(lesson, ctx.turn, title, why, code, "python", text, blocks)
    return ToolResult(clip(text), attachments=[shown])


@tool(exclusive=True)
def submit_answer(answer: str, summary: str, ctx: ToolContext = None) -> ToolResult:
    """Submit the final answer and get the verdict. Only on "submit", or "go on" when your answer
    is already given. It can be done once per question.

    Args:
        answer: Exactly the answer, in the format the guidelines ask for: e.g. "NL", "0.53",
            "A, B, C", or "Not Applicable". Nothing else: no units, quotes or explanation.
        summary: One to three sentences on how you got it: which files, columns, filters and
            rules. Required.
    """
    agent: AnalystLessonAgent = ctx.agent
    if done := finished_message(ctx, answer=True):
        return done
    lesson = submitting_allowed(agent)
    # The same format and evidence checks as in the unattended runs; a problem is refused once.
    try:
        analyst.submit_answer.handler(answer=answer, summary=summary, ctx=ctx)
    except ToolError as problem:
        raise not_handed_in(problem) from None
    submission = agent.state["submission"]
    verdict = benchmark_tasks.check(lesson["task"], submission["answer"])
    return close_lesson(agent, submission, verdict, answer=submission["answer"])


# ---------------------------------------------------------------- the agent

def git(root: Path, *command: str) -> str | None:
    try:
        done = subprocess.run(["git", *command], cwd=root, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() or None


def code_version(root: Path) -> str | None:
    """The commit a lesson ran on, with "-dirty" for uncommitted changes."""
    return git(root, "describe", "--always", "--dirty", "--exclude", "*")


@register_agent
class AnalystLessonAgent(AnalystAgent):
    name = LESSON_AGENT
    title = "Data analyst"  # to a viewer he is the same analyst, so one name and one entry in the list
    spoken_name = "the data analyst"
    description = (
        "Solves a random benchmark question on screen, in Python or SQL: what he does and why, the "
        "code, the real result and what each step teaches. Say yes and he works through it by "
        "himself, then has his answer checked. Press Stop to ask something."
    )
    brief = "Solves a random benchmark question on screen, step by step, explaining each step."
    delegatable = False
    handoff_target = True
    listed = False
    examples = ["Show me a data analyst task.", "Show me DABStep 1305.", "Show me Spider 29."]
    # The analyst's limit is for one question. A chat can hold several lessons, and his notes on the tables
    # were summarized away in the middle of the second one.
    default_settings = {**AnalystAgent.default_settings, "max_steps": 15, "compact_threshold_tokens": 150_000}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lesson: dict[str, Any] | None = None
        self._new_session = False  # a new question starts with a clean Python session
        self._all_skills = self.optional_skills_dirs
        self.auto = False  # after this turn, go on without the user
        self.one_at_a_time = False  # the user asked for "next" after every step
        self._auto_turns = 0  # since the user's last message
        self._idle = 0  # auto turns in a row without a step or a verdict
        self._last: TurnResult | None = None

    # ------------------------------------------------------------ the lesson

    def receive_handoff(self, payload: dict[str, Any]) -> None:
        self.start_lesson(payload["task"], payload["drawn"], turn=self.turn + 1)

    def start_lesson(self, task: BenchmarkTask, drawn: bool, turn: int) -> None:
        for key in QUESTION_KEYS:
            self.state.pop(key, None)
        self.state["question"] = task.question  # for submit_sql's column check
        self.state["guidelines"] = task.guidelines
        self.state["rule"] = rule_for(task.guidelines)
        self._new_session = True
        self.database = benchmark_tasks.database_of(task) if task.database else None
        # The tools, and the skills (only the SQL ones for a SQL question), depend on the question.
        self.optional_skills_dirs = self._all_skills
        if task.database and self._all_skills:
            self.optional_skills_dirs = (analyst.KNOWLEDGE_SKILLS / "sql",)
        self._ready = False
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{task.benchmark.lower()}-{task.task_id}.json"
        self.lesson = {"task": task, "drawn": drawn, "started_turn": turn, "step_turn": None, "too_wide_turn": None,
                       "long_code_turn": None, "answered": False, "steps": [], "submission": None, "verdict": None,
                       "file": name, "first_event": len(self.transcript), "code_version": code_version(analyst.ROOT),
                       "commit": git(analyst.ROOT, "rev-parse", "HEAD"), "runs": [], "when": time.strftime("%Y-%m-%d")}

    def lesson_record(self) -> dict[str, Any]:
        lesson = self.lesson
        task: BenchmarkTask = lesson["task"]
        return {
            "benchmark": task.benchmark, "task_id": task.task_id, "level": task.level,
            "question": task.question, "guidelines": task.guidelines, "database": task.database,
            "knowledge": task.knowledge_name, "drawn_at_random": lesson["drawn"],
            "verdict": lesson["verdict"], "submission": lesson["submission"], "steps": lesson["steps"],
            "model": self.settings.model, "code_version": lesson["code_version"], "commit": lesson["commit"],
            "session": self.session_id,
            "events": self.transcript[lesson["first_event"]:],
        }

    def save_log(self) -> None:
        """The chat's log as usual, plus the lesson's own file, after every message."""
        super().save_log()
        if self.log_dir and self.lesson:
            folder = self.log_dir / "lessons"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / self.lesson["file"]).write_text(
                json.dumps(self.lesson_record(), indent=2, ensure_ascii=False, default=str) + "\n")
        if self.lesson and self.lesson["verdict"]:
            self.save_notebook()  # again after every message: with his closing words, and later questions

    # ------------------------------------------------------------ the notebook

    def save_notebook(self) -> Path | None:
        """Write the lesson as a notebook: in the workspace, for the download, and beside its log. A
        problem here must not end the lesson, so it is logged and there is no download."""
        lesson = self.lesson
        name = Path(lesson["file"]).with_suffix(".ipynb").name
        try:
            record = self.lesson_record()
            usage = [e["usage"] for e in record["events"] if e["type"] == "turn_end"]
            notebook = lesson_notebook.build(
                record, lesson["runs"], database_file=self.database.path.name if self.database else "",
                revision=benchmark_tasks.dabstep_revision(), when=lesson["when"],
                cost=benchmark_tasks.cost(usage, self.settings.model),
                submitted_outputs=lesson.get("submitted_outputs"),
                is_question=lambda message: not (GO_ON.fullmatch(message.strip()) or SAYS_SUBMIT.search(message)
                                                 or ONE_AT_A_TIME.search(message) or BY_ITSELF.search(message)))
            # A folder per lesson: the download keeps the readable name, also for the same question twice.
            task: BenchmarkTask = lesson["task"]
            path = self.workspace.resolve(f"lessons/{Path(name).stem}/{task.benchmark}_{task.task_id}_lesson.ipynb")
            targets = [path, *([self.log_dir / "lessons" / name] if self.log_dir else [])]
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(f".{target.name}.part")
                nbformat.write(notebook, str(part))
                os.replace(part, target)  # a download never sees half a file
            return path
        except Exception:  # noqa: BLE001
            log.exception("The lesson's notebook could not be written")
            return None

    def notebook_attachment(self) -> Attachment | None:
        path = self.save_notebook()
        url = self.workspace.url(path) if path else None
        return Attachment(kind="file", mime=NOTEBOOK_MIME, title=path.name, url=url) if url else None

    # ------------------------------------------------------------ the Python session

    async def ensure_kernel(self) -> None:
        if self._new_session and self.kernel.running:
            await self.kernel.shutdown()
        self._new_session = False
        if not self.kernel.running:
            await self.kernel.start(self.workspace.root)
            await self.prepare_kernel()

    async def prepare_kernel(self) -> None:
        """The analyst's usual imports, then the guard that keeps answer files closed."""
        root = analyst.ROOT
        blocked = [root, Path(os.environ.get("SPIDER2_DIR") or root.parent / "Spider2"),
                   Path.home() / ".cache" / "huggingface"]
        allowed = [self.workspace.root, *self.dataset_roots, root / "src", root / "packages", root / ".venv"]
        guard = (f"from baseagent.agents.analyst import lesson_guard as _g\n"
                 f"_g.install({[str(p) for p in blocked]!r}, {[str(p) for p in allowed]!r})\ndel _g")
        result = await self.kernel.execute(f"{analyst.SETUP_CODE}\n{READABLE}\n{guard}", timeout=120)
        if not result.ok:
            await self.kernel.shutdown()
            raise ToolError(f"The Python session failed to start: {result.error or result.text()}")

    # ------------------------------------------------------------ prompt and tools

    @property
    def sql_mode(self) -> bool:
        return self.database is not None

    def system_prompt(self) -> str:
        """The same text for the whole question (see ``lesson_prompt``)."""
        task = NO_TASK
        if self.lesson is not None:
            shown: BenchmarkTask = self.lesson["task"]
            task = f"The question ({shown.label}), word for word:\n<question>\n{shown.message}\n</question>"
        if self.sql_mode:
            return sql_prompt(task, self.database.name, self.database.tables())
        return python_prompt(task, self.dataset_lines())

    def get_tools(self):
        if self.sql_mode:
            from baseagent.agents.analyst.lesson_sql import show_query, submit_query

            return [describe_table, profile_column, draw_task, show_query, submit_query]
        return [read_file, draw_task, show_step, submit_answer]

    def is_final(self, message: dict[str, Any]) -> bool:
        return not message.get("tool_calls")

    def format_observation(self, result: ToolResult) -> str:
        """Shared tools and skills call the lesson's tools by their unattended names."""
        if result.end_turn and result.quiet:  # finished_message
            return "Not run: it comes with the next message. This one ends with what you wrote."
        text = super().format_observation(result)
        for name, here in (("run_python", "show_step"), ("run_sql", "show_step"), ("submit_sql", "submit_answer")):
            text = text.replace(name, here)
        return text

    # ------------------------------------------------------------ the pace

    async def run(self, user_message: str, via: str | None = None) -> TurnResult:
        if not self.auto_turn:
            self.auto = via is None and self.goes_on(user_message)
            self._auto_turns = self._idle = 0
        self._last = None  # stays None when the turn is stopped
        self.state.pop("new_question", None)  # one from a turn that was stopped
        result = await self.one_turn(user_message, via)
        if "new_question" in self.state:
            task, drawn = self.state.pop("new_question")
            self.start_lesson(task, drawn, turn=self.turn + 1)
            self.auto = self.auto_turn = False
            result = await self.one_turn(start_message(task), via=self.name)
        self._last = result
        return result

    async def one_turn(self, message: str, via: str | None) -> TurnResult:
        self.state["user_message"] = "" if via else message  # the user's own words: they allow submitting
        # Not AnalystAgent.run, which starts every message as a new question.
        result = await super(AnalystAgent, self).run(message, via)
        if self.lesson and result.stop_reason == "final" and GIVES_ANSWER.search(result.final_text):
            self.lesson["answered"] = True
        return result

    def goes_on(self, message: str) -> bool:
        """Whether the user's message lets the lesson run by itself. Anything but a plain "go on"
        (a question, a remark) gets its answer and nothing more."""
        if ONE_AT_A_TIME.search(message):
            self.one_at_a_time = True
        elif BY_ITSELF.search(message):
            self.one_at_a_time = False
        return not self.one_at_a_time and GO_ON.fullmatch(message.strip()) is not None

    def follow_up(self) -> FollowUp | None:
        lesson, last = self.lesson, self._last
        if not self.auto or lesson is None or lesson["verdict"] or last is None or last.stop_reason != "final":
            return None
        if self._auto_turns >= MAX_AUTO_TURNS:
            return None
        # Asked to submit, and neither a verdict nor another step came of it.
        submitted = self.state.get("user_message") in (SUBMIT, SUBMIT_AGAIN) and lesson["step_turn"] != self.turn
        if lesson["answered"]:
            message = SUBMIT_AGAIN if submitted else SUBMIT
        elif len(lesson["steps"]) >= WRAP_UP_STEPS:
            message = WRAP_UP
        else:
            message = NEXT
        # A turn with nothing to show for it gets one more try, then the user decides.
        stuck = submitted if lesson["answered"] else lesson["step_turn"] != self.turn
        self._idle = self._idle + 1 if stuck else 0
        if self._idle > 1:
            return None
        self._auto_turns += 1
        return FollowUp(message, PAUSE_SECONDS)
