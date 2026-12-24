"""The data analyst as a teacher: one benchmark question, solved on screen step by step.

Scores say how often the analyst is right; a lesson shows how he works. Jack draws a random
question (``draw_task``) and hands the chat over. The analyst explains the question, then does
one step per message: a card with what he does and why, the code and its real result, followed
by what it teaches. When the user says "submit", the answer is checked and the lesson ends.

``AnalystLessonAgent`` is a subclass, not a setting of ``AnalystAgent``, so the unattended
benchmark runs keep exactly the prompt and tools they were measured with.

What differs from the unattended analyst:

* A plain reply ends the turn: he stops and waits for the user after every step.
* The question's evidence, code and checks last for the whole lesson, not for one message.
* ``show_step`` replaces ``run_python`` and runs once per message, never in the one that
  presents the question.
* ``submit_answer`` needs the user's word, runs the same format and evidence checks, then gets a
  verdict from ``benchmark_tasks.check``. The verdict never includes the right answer, and
  ``lesson_guard`` keeps the answer files out of the Python session.

Each lesson is saved as one file, ``runs/lessons/<time>-<benchmark>-<id>.json``: the question,
every step, the answer, the verdict and the full event log. A wrong answer is traced from it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from baseagent.agents import register_agent
from baseagent.agents.analyst import agent as analyst
from baseagent.agents.analyst import benchmark_tasks
from baseagent.agents.analyst.agent import AnalystAgent, clip, read_file
from baseagent.agents.analyst.answer_format import NOT_APPLICABLE, rule_for
from baseagent.agents.analyst.benchmark_tasks import BenchmarkTask, TasksMissing
from baseagent.core.agent import TurnResult
from baseagent.core.events import Attachment
from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

LESSON_AGENT = "analyst_lesson"
CARD_RESULT_CHARS = 3_000  # a card's result; the model still sees run_python's usual 6,000
QUESTION_KEYS = ("outputs", "code", "refusals", "submission", "restarts")
SAYS_SUBMIT = re.compile(r"\bsubmit|\bhand (?:it|that) in\b|\bcheck (?:it|(?:the|your|that) answer)\b", re.IGNORECASE)
START_MESSAGE = "Explain this question to me first: what it asks, the data, what makes it tricky, and your plan."
VERDICTS = {"right": "Right", "wrong": "Wrong", "unchecked": "Can't be checked"}

# The unattended prompt's own description of the data, session and helpers, so both stay the same.
ENVIRONMENT = (analyst.SYSTEM_PROMPT.split("Environment\n", 1)[1].split("\n\nHow to work", 1)[0]
               .replace("run_python", "show_step"))

LESSON_PROMPT = """\
You are the data analyst in Russell's BaseAgent chat room, giving a lesson: you solve one real \
benchmark question on screen, step by step, for someone who wants to see how an analyst works. \
They may not know Python. Explain like a good colleague: plain words, short sentences, no jargon \
without saying what it means.

{task}

Environment
{environment}

How a lesson goes, one message at a time. After each message, stop and wait.
1. The question. Read the documentation you need with read_file (no show_step yet). Then write: \
what is asked, in plain words; which files matter; what makes it tricky; and your plan as a \
short numbered list. End by asking if you should start.
2. One step per message. When the user says "next" (or "yes", "go on"), call show_step once. \
Its card already shows your title, your reason, the code and the result, so don't repeat them. \
After it, write only the teaching part, with these three labels in bold:
   **What this tells us:** what the result means for the question.
   **Easy mistake:** what people often get wrong at this point, and how you avoided it.
   **Next:** what you will do next, in one sentence.
   If the user asks something instead, answer it, then offer to go on. Use show_step for it only \
if it needs a computation.
3. The answer. When the question is solved, give your answer in the required format, say what \
you are least sure of, and ask the user to say "submit". Don't submit before they do.
4. Submit. When the user says so, call submit_answer. Then say in the first sentence whether it \
was right, wrong or can't be checked, and close with **What to remember:** and three short \
lines of know-how that would help on other data too. If it was wrong, say so plainly. Don't \
guess what the right answer is, and don't try again: the lesson is saved, and Russell will trace \
where it went wrong.
5. If the user wants another question, call draw_task.

Good steps
- A step is one idea, usually 3 to 7 in a lesson: look at the data, apply a definition, filter, \
join, compute, check. Print what a viewer needs to see: a small table or a few labelled numbers.
- The documentation's definitions override what a column name suggests. Look at a column's real \
values before you filter on it. Apply every condition the question names, and print the row count \
after each.
- Before giving the answer, check it a second way when that is cheap, and print the final value \
itself at full precision. submit_answer checks the format and that your answer appeared in a \
result.
- Round only at the end. Answer '{na}' only when the data really can't answer the question.
- If the wording can be read in two ways, say which reading you take and why.
- If a step fails, say so and fix it. Never state a result you haven't shown.
- Answer files are off limits, and the code can't open them. Work only from datasets/."""

NO_TASK = ("No question has been drawn yet. When the user wants one, call draw_task. It picks at random; "
           "pass a number only when the user names one.")


def fenced(text: str, language: str = "") -> str:
    """A Markdown code block whose fence is longer than any run of backticks inside."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text.rstrip()}\n{fence}"


def card(title: str, body: str) -> Attachment:
    return Attachment(kind="table", mime="text/markdown", title=title, data=body)


def quoted(text: str) -> str:
    return "\n".join(f"> {line}".rstrip() for line in text.splitlines())


def pick(task: str) -> tuple[BenchmarkTask, bool]:
    """(the question, whether it was drawn): the one named in ``task``, else a random one."""
    try:
        if re.search(r"\d", task):
            return benchmark_tasks.find(task), False
        return benchmark_tasks.draw(), True
    except (TasksMissing, KeyError) as exc:
        raise ToolError(str(exc.args[0])) from None


def introduction(task: BenchmarkTask, drawn: bool) -> str:
    how = "Drawn at random" if drawn else "The one you asked for"
    return f"**{how}: {task.label}**\n\n{quoted(task.message)}"


# ---------------------------------------------------------------- tools

@tool(name="draw_task", exclusive=True)
def hand_over_task(task: str = "", ctx: ToolContext = None) -> ToolResult:
    """Start a data-analyst lesson: draws a random benchmark question and hands the chat to the
    data analyst, who solves it on screen step by step.

    Args:
        task: Only when the user names a question, its number, e.g. "1305". Otherwise leave it
            empty: the question is drawn at random.
    """
    chosen, drawn = pick(task)
    ctx.agent.state["handoff"] = {"to": LESSON_AGENT, "message": START_MESSAGE,
                                  "payload": {"task": chosen, "drawn": drawn}}
    return ToolResult(f"{introduction(chosen, drawn)}\n\nThis is one for the data analyst. He'll explain it, "
                      "solve it one step at a time, and wait for you after each step.", end_turn=True)


@tool(exclusive=True)
def draw_task(task: str = "", ctx: ToolContext = None) -> ToolResult:
    """Start a new lesson with a random benchmark question.

    Args:
        task: Only when the user names a question, its number, e.g. "1305". Otherwise leave it
            empty: the question is drawn at random.
    """
    agent: AnalystLessonAgent = ctx.agent
    chosen, drawn = pick(task)
    agent.start_lesson(chosen, drawn, turn=ctx.turn)
    text = introduction(chosen, drawn)
    return ToolResult(f"{text}\n\n{START_MESSAGE} Then wait.", attachments=[card("Question", text)])


@tool(exclusive=True, timeout=3600)  # the kernel enforces settings.tool_timeout and interrupts
async def show_step(title: str, why: str, code: str, ctx: ToolContext = None) -> ToolResult:
    """Do one step of the lesson on screen: runs the code in the persistent Python session and
    shows a card with the title, the reason, the code and its result. Once per message.

    Args:
        title: The step in a few words, e.g. "Keep the rules that apply".
        why: One or two plain sentences: what you are about to do and why.
        code: Python source. Short, readable, with a comment where a viewer needs one. Print
            what they should see.
    """
    agent: AnalystLessonAgent = ctx.agent
    lesson = agent.lesson
    if lesson is None:
        raise ToolError("There is no question yet: call draw_task first.")
    if lesson["started_turn"] == ctx.turn:
        raise ToolError("Not yet: this message only explains the question and your plan. Write that, then wait.")
    if lesson["step_turn"] == ctx.turn:
        raise ToolError("One step per message: write the teaching part for the step you just showed, then wait.")
    if not code.strip():
        raise ToolError("code is empty.")
    await agent.ensure_kernel()
    result = await agent.kernel.execute(code, timeout=agent.settings.tool_timeout)
    if result.status == "restarted":
        await agent.prepare_kernel()
        agent.state["restarts"] = agent.state.get("restarts", 0) + 1
    text = result.text() or "(no output: print what the viewer needs to see)"
    agent.record_output(text)
    agent.state.setdefault("code", []).append(code)
    if not result.ok:  # shown as a failed call; the step isn't used up, so he can fix it now
        return ToolResult(clip(text), is_error=True)
    number = len(lesson["steps"]) + 1
    lesson["steps"].append({"step": number, "turn": ctx.turn, "title": title.strip(), "why": why.strip(),
                            "code": code, "result": text})
    lesson["step_turn"] = ctx.turn
    body = (f"**Step {number} · {title.strip()}**\n\n{why.strip()}\n\n{fenced(code, 'python')}\n\n"
            f"**Result**\n\n{fenced(clip(text, CARD_RESULT_CHARS), 'text')}")
    return ToolResult(clip(text), attachments=[card(f"Step {number}", body)])


@tool(exclusive=True)
def submit_answer(answer: str, summary: str, ctx: ToolContext = None) -> ToolResult:
    """Submit the final answer and get the verdict. Only after the user says "submit". It can be
    done once per question.

    Args:
        answer: Exactly the answer, in the format the guidelines ask for: e.g. "NL", "0.53",
            "A, B, C", or "Not Applicable". Nothing else: no units, quotes or explanation.
        summary: One to three sentences on how you got it: which files, columns, filters and
            rules. Required.
    """
    agent: AnalystLessonAgent = ctx.agent
    lesson = agent.lesson
    if lesson is None:
        raise ToolError("There is no question yet: call draw_task first.")
    if lesson["verdict"]:
        raise ToolError("This question was already submitted, and it can be done only once.")
    if not SAYS_SUBMIT.search(agent.state.get("user_message", "")):
        raise ToolError("The user hasn't said \"submit\" yet. Give your answer in a message and ask them to.")
    # The same format and evidence checks as in the unattended runs; a problem is refused once.
    analyst.submit_answer.handler(answer=answer, summary=summary, ctx=ctx)
    submission = agent.state["submission"]
    verdict = benchmark_tasks.check(lesson["task"], submission["answer"])
    lesson.update(submission=submission, verdict={"status": verdict.status, "how": verdict.how})
    shown = submission["answer"] or "(empty: no items)"
    body = f"**Submitted: {VERDICTS[verdict.status]}**\n\nAnswer: `{shown}`\n\nChecked by: {verdict.how}."
    return ToolResult(f"Verdict: {VERDICTS[verdict.status].lower()}. Checked by: {verdict.how}. Now close the lesson.",
                      attachments=[card("Verdict", body)])


# ---------------------------------------------------------------- the agent

def code_version(root: Path) -> str | None:
    """The commit a lesson ran on, with "-dirty" for uncommitted changes."""
    try:
        done = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude", "*"], cwd=root,
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() or None


@register_agent
class AnalystLessonAgent(AnalystAgent):
    name = LESSON_AGENT
    title = "Data analyst (lesson)"
    spoken_name = "the data analyst"
    description = (
        "Solves a random benchmark question on screen, one step at a time: what he does and why, "
        "the code, the real result and what it teaches. Say \"next\" to go on, ask anything in "
        "between, and say \"submit\" to have his answer checked."
    )
    brief = "Solves a random benchmark question on screen, step by step, explaining each step."
    delegatable = False
    handoff_target = True
    examples = ["Show me a data analyst task.", "Show me DABStep 1305."]
    default_settings = {**AnalystAgent.default_settings, "max_steps": 15}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lesson: dict[str, Any] | None = None
        self._new_session = False  # a new question starts with a clean Python session

    # ------------------------------------------------------------ the lesson

    def receive_handoff(self, payload: dict[str, Any]) -> None:
        self.start_lesson(payload["task"], payload["drawn"], turn=self.turn + 1)

    def start_lesson(self, task: BenchmarkTask, drawn: bool, turn: int) -> None:
        for key in QUESTION_KEYS:
            self.state.pop(key, None)
        self.state["guidelines"] = task.guidelines
        self.state["rule"] = rule_for(task.guidelines)
        self._new_session = True
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{task.benchmark.lower()}-{task.task_id}.json"
        self.lesson = {"task": task, "drawn": drawn, "started_turn": turn, "step_turn": None, "steps": [],
                       "submission": None, "verdict": None, "file": name, "first_event": len(self.transcript),
                       "code_version": code_version(analyst.ROOT)}

    def lesson_record(self) -> dict[str, Any]:
        lesson = self.lesson
        task: BenchmarkTask = lesson["task"]
        return {
            "benchmark": task.benchmark, "task_id": task.task_id, "level": task.level,
            "question": task.question, "guidelines": task.guidelines, "drawn_at_random": lesson["drawn"],
            "verdict": lesson["verdict"], "submission": lesson["submission"], "steps": lesson["steps"],
            "model": self.settings.model, "code_version": lesson["code_version"], "session": self.session_id,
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
        result = await self.kernel.execute(f"{analyst.SETUP_CODE}\n{guard}", timeout=120)
        if not result.ok:
            await self.kernel.shutdown()
            raise ToolError(f"The Python session failed to start: {result.error or result.text()}")

    # ------------------------------------------------------------ prompt and turn

    def system_prompt(self) -> str:
        if self.lesson is None:
            task = NO_TASK
        else:
            shown: BenchmarkTask = self.lesson["task"]
            task = (f"The question ({shown.label}), word for word:\n<question>\n{shown.message}\n</question>\n"
                    f"Steps shown so far: {len(self.lesson['steps'])}. ")
            verdict = self.lesson["verdict"]
            task += f"Submitted; verdict: {VERDICTS[verdict['status']].lower()}." if verdict else "Not submitted yet."
        return LESSON_PROMPT.format(task=task, environment=ENVIRONMENT.format(datasets=self.dataset_lines()),
                                    na=NOT_APPLICABLE)

    def get_tools(self):
        return [read_file, draw_task, show_step, submit_answer]

    async def run(self, user_message: str, via: str | None = None) -> TurnResult:
        self.state["user_message"] = user_message
        # Not AnalystAgent.run, which starts every message as a new question.
        return await super(AnalystAgent, self).run(user_message, via)

    def is_final(self, message: dict[str, Any]) -> bool:
        return not message.get("tool_calls")

    def format_observation(self, result: ToolResult) -> str:
        """Shared tools and skills call the session's tool by its unattended name."""
        return super().format_observation(result).replace("run_python", "show_step")
