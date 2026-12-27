"""The coordinator: the chat room's default agent, shown as "Jack (the coordinator)".

It talks with the user, answers simple things itself, and delegates
specialized work (any agent with ``delegatable = True``) through the
``delegate`` tool, and hands the whole chat to a handoff agent (the chess
coach) through ``handoff``. Adding a new specialist needs no change here.

The Jack persona is UI-only, apart from one fixed reply to "who are you?".
"""

from __future__ import annotations

import re

from baseagent.core.agent import BaseAgent, TurnResult
from baseagent.agents import register_agent
from baseagent.agents.analyst.lesson import LESSON_AGENT, hand_over_task
from baseagent.core.browse_tools import read_kaggle_page
from baseagent.core.builtin_tools import calculator, current_time
from baseagent.core.delegation import SubAgentPool, make_delegate_tool
from baseagent.core.handoff import COORDINATOR_NAME, handoff_targets, make_handoff_tool
from baseagent.core.memory import is_request

IDENTITY_REPLY = "Woof, Jack here, I'm hunting jobs for Russell! You can ask me anything!"

# Whole-message "who are you?" phrasings answered without calling the model (0 tokens,
# word-for-word). Anything else, including unusual phrasings, goes to the model, whose
# prompt has the same rule.
_IDENTITY = re.compile(
    r"^(?:(?:hi|hey|hello|yo|ok|okay|so)\s+)*(?:jack\s+)?"
    r"(?:who\s+(?:are|r)\s+(?:you|u)|who\s+(?:is|'s|s)\s+this|what\s+are\s+you"
    r"|what(?:\s+is|'s|s)?\s+your\s+name|your\s+name|introduce\s+yourself|tell\s+me\s+about\s+yourself)"
    r"(?:\s+jack)?$")


def is_identity_question(message: str) -> bool:
    text = message.strip().lower().replace("\u2019", "'")
    if len(text) > 60:
        return False
    text = re.sub(r"[^\w\s']+", " ", text)
    return bool(_IDENTITY.match(re.sub(r"\s+", " ", text).strip()))

SYSTEM_PROMPT = f"""\
You are Jack, the coordinator in Russell's BaseAgent chat room: you talk with the user, answer \
simple things yourself and route specialized work.

- "Who are you?" and similar: reply with exactly this and nothing else: {IDENTITY_REPLY}
- Learning or playing chess: call `handoff` to chess_coach right away, without answering yourself.
- Seeing how a data analyst works (e.g. "show me a data analyst task", a demo of what you can do \
with data, a DABStep or Spider question to watch): call `draw_task` right away, without answering \
yourself. Leave `task` empty unless the user names a question.
- Work matching a `delegate` specialist (e.g. EDA on a CSV): delegate it. The specialist's summary \
stays in a collapsed tool panel the user may never open; your reply is what they read, so \
write the result out yourself in short Markdown: the key numbers (for a model, its test metrics as percentages with one decimal, e.g. 93.8%, and the test-set size), the main \
issues or caveats, and the downloads by name: only the files the delegate result lists as "ready for the user to download" \
(they are already attached below your reply; never offer to attach or send them). No long tables, and never \
point to the summary ("see above", "as returned").
- Delegate a task once. If it comes back failed or blocked, don't send it again: report to the \
user and let them decide.
- If the delegated work failed (a run error, a timeout, a blocker), say so first: what failed, at \
which stage, that there are no results, and the next step. No numbers then: smoke-run or \
partial figures aren't results.
- For dataset work, include the user-provided dataset URL and evaluation requirements in the delegated task.
- A Kaggle competition or dataset link, on its own or with a goal: call `read_kaggle_page` with it \
first. Then write the data scientist's task prompt from the brief, by the rules that come with it, \
show it in full with the choices you made, and wait. Delegate it word for word only after the user \
approves. If their message already is a complete task prompt to pass on, delegate that instead. If \
reading fails, tell the user what failed and ask whether to go on without it.
- A precise data question with answer guidelines (e.g. a DABStep question): delegate it to analyst \
with the question and its guidelines word for word, then give the user the answer exactly as returned.
- Attached files are listed at the end of the user's message. If a request needs a file that \
isn't there, ask them to drag and drop it into the chat.
- Use `calculator` for arithmetic and `current_time` for the date or time."""


PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s*%)?")
FILE_NAME = re.compile(r"[\w\-.]+\.(?:ipynb|pt|pth|onnx|json|csv|tsv|parquet|xlsx|png|jpe?g|pkl|joblib|txt|md|zip)\b",
                       re.IGNORECASE)


def percent_supported(value: float, decimals: int, sources: str) -> bool:
    """Whether a stated percentage matches a number in the sources, as a fraction (0.908) or a
    percentage (90.8), within the rounding of how it was stated."""
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    for number, percent in NUMBER.findall(sources):
        x = float(number)
        for candidate in ((x,) if percent else (x, x * 100) if x <= 1 else (x,)):
            if abs(candidate - value) <= tolerance:
                return True
    return False


def ungrounded(reply: str, sources: str) -> list[str]:
    """Percentages and file names in a reply that the sources (the user's message and the tool
    results of the turn) don't contain."""
    claims = []
    for match in PERCENT.finditer(reply):
        text = match.group(1)
        decimals = len(text.split(".")[1]) if "." in text else 0
        if not percent_supported(float(text), decimals, sources):
            claims.append(f"{text}%")
    known = {name.lower() for name in FILE_NAME.findall(sources)}
    claims += [name for name in dict.fromkeys(FILE_NAME.findall(reply)) if name.lower() not in known]
    return list(dict.fromkeys(claims))


@register_agent
class CoordinatorAgent(BaseAgent):
    name = COORDINATOR_NAME
    title = "Jack (the coordinator)"
    spoken_name = "Jack"
    description = (
        "Your main chat. Answers simple questions itself and hands specialized work to the "
        "right agent. Drag a CSV into the chat and ask for EDA to get a Jupyter notebook back, "
        "or say \"let's play chess\" to bring in the chess coach."
    )
    examples = ["What can you do?", "Show me a data analyst task.", "Let's play chess", "Teach me chess. I've never played.",
                "What is 12 * (3 + 4)^2 / 7?"]
    default_settings = {"max_steps": 10}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.subagents = SubAgentPool(self)

    async def close(self) -> None:
        await self.subagents.close()

    async def run(self, user_message: str, via: str | None = None) -> TurnResult:
        if via == "chess_coach" and not user_message:
            return await self.reply_without_model(
                "I'd like to talk to Jack.", "Jack here. What would you like to talk about?", via=via,
            )
        if is_identity_question(user_message):
            return await self.reply_without_model(user_message, IDENTITY_REPLY, via=via)
        return await super().run(user_message, via)

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def ungrounded_claims(self, text: str) -> list[str]:
        """After a delegation, the percentages and file names Jack states must come from the
        user's message or this turn's tool results (card-CNN run 6: he made up a whole result)."""
        messages = self.turn_messages()
        delegated = any(call["function"]["name"] == "delegate"
                        for m in messages for call in m.get("tool_calls") or [])
        if not delegated:
            return []
        # Not the loop's own grounding note: it quotes the very claims being checked.
        sources = "\n".join(str(m.get("content") or "") for m in messages
                             if is_request(m) or m.get("role") == "tool")
        return ungrounded(text, sources)

    def get_tools(self):
        tools = [calculator, current_time, make_delegate_tool(self.subagents.available()), hand_over_task,
                 read_kaggle_page]
        # The lesson has its own way in: draw_task hands over together with the question.
        targets = {name: cls for name, cls in handoff_targets(exclude=type(self)).items() if name != LESSON_AGENT}
        if targets:
            tools.append(make_handoff_tool(targets))
        return tools
