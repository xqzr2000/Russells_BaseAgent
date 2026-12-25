"""BaseAgent: the shared ReAct loop every specialized agent inherits.

A subclass describes *what* the agent is; the base class owns *how* it runs.

Override these (all optional):

    name / title / description   class attributes shown in the UI
    examples                     starter prompts for an empty chat
    default_settings             model/step defaults for this agent
    skills_dir                   folder of SKILL.md skills for this agent
    optional_skills_dirs         more skills folders, skipped when missing
    delegatable                  True lets a coordinator hand it tasks
    listed                       False leaves it out of the chat room's agent list
    system_prompt()              standing instructions
    get_tools()                  the tools it may call
    async setup() / close()      async resources (a Python kernel, a DB...)
    is_final(message)            when a turn is finished
    format_observation(result)   how a tool result is shown to the model
    output_files()               files it produced for the user to download
    follow_up()                  the next message to itself, to go on without the user
    receive_handoff(payload)     what another agent passes along with the chat
    ui_state()                   live state the UI draws (e.g. a chess board)

Rule for subclasses: ``__init__`` only stores options. Anything that needs
I/O or depends on subclass state belongs in ``setup()``, which the loop awaits
once before the first turn.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, ClassVar, Literal

from pydantic import BaseModel

from baseagent.core import events as ev
from baseagent.core.events import Attachment
from baseagent.core.llm import LLMClient, ModelSettings
from baseagent.core.memory import NUDGE, Memory, is_request, rough_tokens, truncate
from baseagent.core.skills import SkillLibrary
from baseagent.core.tools import Tool, ToolContext, ToolError, ToolResult
from baseagent.core.workspace import Workspace

Emit = Callable[[BaseModel], Awaitable[None]]

NO_MODEL = "none"  # TurnStart.model for a reply_without_model turn

EMPTY_REPLY_NUDGE = (
    "Your last reply was empty: no text and no tool call. Continue: call the next tool, or write "
    "your answer."
)
CUT_OFF_NOTE = (" It was cut off by the output limit, likely while reasoning: keep the reasoning "
                "short and write the next tool call or the answer.")
GROUNDING_NOTE = (
    "Check your reply before sending it. It states {claims}, which doesn't appear in what the user "
    "or the tools said in this turn. Rewrite it using only what they returned; if a result is "
    "missing or a step failed, say so instead of filling it in."
)

NO_TOOL_CALL_NUDGE = (
    "Your last response neither called a tool nor finished the task. "
    "Continue by calling one of the available tools."
)


class AgentSettings(ModelSettings):
    """Everything the chat room's Settings panel can change."""

    max_steps: int = 20
    compact_threshold_tokens: int | None = None  # None = never compact
    compaction_keep_recent_steps: int = 2
    compaction_max_tokens: int = 4000  # includes reasoning tokens
    tool_timeout: float = 120.0
    notebook_runtime: Literal["local", "colab-t4"] = "local"


@dataclass
class FollowUp:
    """The next message an agent gives itself, after ``pause`` seconds."""

    message: str
    pause: float = 0.0


@dataclass
class TurnResult:
    final_text: str
    steps: int
    stop_reason: str
    usage: ev.Usage


async def _ignore(_: BaseModel) -> None:
    return None


class BaseAgent:
    name: ClassVar[str] = "base"
    title: ClassVar[str] = "Base agent"
    # How sentences refer to the agent ("Handing you back to Jack"); default "the <title>".
    spoken_name: ClassVar[str | None] = None
    description: ClassVar[str] = "A general assistant with no tools."
    # Short form for the coordinator's delegate/handoff lists (sent with every message);
    # defaults to ``description``.
    brief: ClassVar[str | None] = None
    default_settings: ClassVar[dict[str, Any]] = {}
    examples: ClassVar[list[str]] = []  # starter prompts shown in the chat room
    skills_dir: ClassVar[str | Path | None] = None
    # Skills folders that may be missing (e.g. a private submodule); skipped when absent.
    optional_skills_dirs: ClassVar[tuple[str | Path, ...]] = ()
    delegatable: ClassVar[bool] = False  # offered to the coordinator's `delegate` tool
    # Offered to the coordinator's `handoff` tool: the chat switches to this agent, which then
    # talks with the user directly (for interactive work such as chess lessons).
    handoff_target: ClassVar[bool] = False
    # False: no entry of its own in the chat room's agent list; only a handoff opens it.
    listed: ClassVar[bool] = True

    def __init__(
        self,
        llm: LLMClient,
        settings: AgentSettings | None = None,
        emit: Emit | None = None,
        log_dir: str | Path | None = None,
        session_id: str = "local",
        workspace: Workspace | None = None,
    ) -> None:
        # Store options only; see the module docstring.
        self.llm = llm
        self.settings = settings or self.make_settings()
        self.emit_callback: Emit = emit or _ignore
        self.log_dir = Path(log_dir) if log_dir else None
        self.session_id = session_id
        self.workspace = workspace  # this chat's file folder (uploads, outputs)

        self.memory = Memory()
        self.state: dict[str, Any] = {}  # free scratch space for tools/subclasses
        self.transcript: list[dict[str, Any]] = []  # every event, for reloads and logs
        self.compactions: list[dict[str, Any]] = []
        self._compaction_failed_turn: int | None = None
        self.turn = 0
        self.total_usage = ev.Usage()
        self._tools: dict[str, Tool] = {}
        self._skills = SkillLibrary()
        self._ready = False
        self._last_prompt_tokens: tuple[int, int] | None = None  # (actual, rough)
        # Set by the session when another agent handed the chat to this one; adds `handoff_back`.
        self.handoff_parent: tuple[str, str] | None = None  # (name, referred_as)
        self._end_turn: str | None = None
        self.auto_turn = False  # set by the session: this turn's message is the agent's own (follow_up)

    # ------------------------------------------------------------------ hooks

    @classmethod
    def referred_as(cls) -> str:
        """The agent's name inside a sentence: ``spoken_name`` or "the <title>"."""
        return cls.spoken_name or f"the {cls.title}"

    @classmethod
    def make_settings(cls, **overrides: Any) -> AgentSettings:
        return AgentSettings(**{**cls.default_settings, **overrides})

    def system_prompt(self) -> str:
        return (
            "You are a helpful, precise assistant. Use the available tools when they "
            "help you answer accurately, and answer directly when they don't. "
            "When you have the answer, reply to the user in plain text."
        )

    def get_tools(self) -> list[Tool]:
        return []

    async def setup(self) -> None:
        """Acquire async resources. Called once, before the first turn."""

    async def close(self) -> None:
        """Release resources acquired in ``setup``."""

    def ungrounded_claims(self, text: str) -> list[str]:
        """Statements in a final reply that this turn's input and tool results don't support.

        Empty by default; an agent that reports other agents' results (the coordinator) checks
        them, and the loop asks the model once to correct its reply.
        """
        return []

    def turn_messages(self) -> list[dict[str, Any]]:
        """This turn's messages so far, from the user's message on."""
        history, message = self.memory.history, getattr(self, "_turn_message", None)
        for index in range(len(history) - 1, -1, -1):  # by content: compaction moves positions
            if is_request(history[index]) and history[index].get("content") == message:
                return history[index:]
        return history

    def is_final(self, message: dict[str, Any]) -> bool:
        """A turn ends when the model replies without calling a tool."""
        return not message.get("tool_calls")

    def format_observation(self, result: ToolResult) -> str:
        text = f"Error: {result.content}" if result.is_error else result.content
        return truncate(text)

    def output_files(self) -> list[Attachment]:
        """Files this agent has produced for the user (shown as downloads after a delegation)."""
        return []

    def receive_handoff(self, payload: dict[str, Any]) -> None:
        """Take what the agent handing over the chat passes along besides the message (e.g. a
        lesson's question). Called before this agent answers, with ``turn`` already set."""

    def follow_up(self) -> FollowUp | None:
        """Asked after every turn: a message to go on with by itself, or None to wait for the user
        (the default). The session runs it as a turn of its own; Stop ends the chain."""
        return None

    def ui_state(self) -> dict[str, Any]:
        """Extra live state the chat room draws besides messages (e.g. ``{"board": ...}``).

        Included in the session detail so a reopened chat shows it again.
        """
        return {}

    # ------------------------------------------------------------- lifecycle

    async def ensure_ready(self) -> None:
        if self._ready:
            return
        await self.setup()
        self._skills = SkillLibrary.load(self.skills_dir, optional=self.optional_skills_dirs)
        tools = list(self.get_tools())
        if self._skills:
            tools.append(self._skills.as_tool())
            if self._skills.has_extra_files():
                tools.append(self._skills.file_tool())
        if self.handoff_parent:
            from baseagent.core.handoff import handoff_back

            tools.append(handoff_back)
        self._tools = {}
        for t in tools:
            if t.name in self._tools:
                raise ValueError(f"Duplicate tool name {t.name!r} in {type(self).__name__}")
            self._tools[t.name] = t
        self._ready = True

    @property
    def tools(self) -> dict[str, Tool]:
        return self._tools

    def full_system_prompt(self) -> str:
        prompt = self.system_prompt()
        if self._skills:
            prompt += "\n\n" + self._skills.catalog_prompt()
        if self.handoff_parent:
            parent = self.handoff_parent[1]
            prompt += (f"\n\n{parent[:1].upper()}{parent[1:]} handed this chat to you. If the user "
                       "wants something outside your speciality, call `handoff_back`.")
        return prompt

    def build_prompt(self) -> list[dict[str, Any]]:
        return self.memory.messages(self.full_system_prompt())

    async def emit(self, event: BaseModel) -> None:
        if getattr(event, "type", None) != "text_delta":
            self.transcript.append(ev.event_to_dict(event))
        await self.emit_callback(event)

    # ---------------------------------------------------------- the loop

    async def run(self, user_message: str, via: str | None = None) -> TurnResult:
        """Handle one user message: loop model → tools → model until final.

        ``via`` names the agent that handed this message over, if any.
        """

        await self.ensure_ready()
        self.turn += 1
        turn = self.turn
        self._end_turn = None
        await self.emit(ev.TurnStart(turn=turn, user_message=user_message,
                                     model=self.settings.model, agent=self.name, via=via,
                                     auto=self.auto_turn))
        self.memory.add({"role": "user", "content": user_message})
        self._turn_message = user_message  # this turn's messages start here (see turn_messages)
        empty_replies, reviewed = 0, False

        steps, usage, final_text, stop_reason = 0, ev.Usage(), "", "final"
        tool_schemas = [t.schema() for t in self._tools.values()] or None
        try:
            while True:
                if steps >= self.settings.max_steps:
                    stop_reason = "step_limit"
                    final_text = f"(Stopped after reaching the {self.settings.max_steps}-step limit.)"
                    break
                compactions_before = len(self.compactions)
                await self.maybe_compact(turn)
                for entry in self.compactions[compactions_before:]:  # summary calls cost tokens too
                    usage = usage + ev.Usage(**entry["usage"])
                steps += 1
                await self.emit(ev.StepStart(turn=turn, step=steps))

                async def on_text(delta: str, step: int = steps) -> None:
                    await self.emit(ev.TextDelta(turn=turn, step=step, delta=delta))

                messages = self.build_prompt()
                response = await self.llm.chat(messages, self.settings, tool_schemas, on_text)
                self._last_prompt_tokens = (response.usage.prompt_tokens, rough_tokens(messages))
                for warning in response.warnings:
                    await self.emit(ev.Warning(turn=turn, message=warning))
                usage = usage + response.usage
                await self.emit(ev.UsageEvent(turn=turn, step=steps, usage=response.usage))

                action = self._clean_action(response.message)
                self.memory.add(action)
                calls = action.get("tool_calls", [])
                await self.emit(ev.AssistantMessage(
                    turn=turn, step=steps, content=action["content"],
                    tool_calls=[ev.ToolCallInfo(id=c["id"], name=c["function"]["name"],
                                                arguments=c["function"]["arguments"]) for c in calls],
                ))

                if not calls and not action["content"].strip():
                    # Card-CNN run 6: an empty reply ended the specialist's turn as a success.
                    empty_replies += 1
                    cut_off = response.finish_reason == "length"
                    if empty_replies >= 2:
                        stop_reason = "error"
                        final_text = "(The model returned an empty reply twice" + (
                            f": it hit its output limit (max_output_tokens = "
                            f"{self.settings.max_output_tokens}) before writing anything" if cut_off else "") + ".)"
                        await self.emit(ev.Error(turn=turn, message=final_text))
                        break
                    self.nudge(EMPTY_REPLY_NUDGE + (CUT_OFF_NOTE if cut_off else ""))
                    continue
                if self.is_final(action):
                    claims = self.ungrounded_claims(action["content"])
                    if claims and not reviewed:
                        # Card-CNN run 6: Jack stated results no tool had returned.
                        reviewed = True
                        self.nudge(GROUNDING_NOTE.format(claims=", ".join(claims)))
                        continue
                    if claims:
                        await self.emit(ev.Warning(turn=turn, message="Not found in this turn's tool "
                                                   "results: " + ", ".join(claims)))
                    final_text = action["content"]
                    break
                if not calls:
                    self.nudge(NO_TOOL_CALL_NUDGE)
                    continue
                for observation in await self.execute_tool_calls(calls, turn, steps):
                    self.memory.add(observation)
                if self._end_turn is not None:  # e.g. a handoff: the next agent answers
                    final_text, self._end_turn = self._end_turn, None
                    self.memory.add({"role": "assistant", "content": final_text})
                    break
        except asyncio.CancelledError:
            self.memory.repair("The user stopped the turn before this call ran.")
            stop_reason, final_text = "cancelled", "(Stopped by the user.)"
            await self._finish(turn, final_text, steps, stop_reason, usage)
            raise
        except Exception as exc:  # noqa: BLE001 - report, keep the session usable
            self.memory.repair("The turn failed before this call ran.")
            stop_reason, final_text = "error", f"{type(exc).__name__}: {exc}"
            await self.emit(ev.Error(turn=turn, message=final_text))
        await self._finish(turn, final_text, steps, stop_reason, usage)
        return TurnResult(final_text, steps, stop_reason, usage)

    def nudge(self, text: str) -> None:
        """Add a user-role message written by the loop, not by the user (see ``memory.NUDGE``)."""
        self.memory.add({"role": "user", "content": text, NUDGE: True})

    async def reply_without_model(self, user_message: str, text: str, *, via: str | None = None) -> TurnResult:
        """A complete turn with a fixed reply and no model call (e.g. a canned answer).

        Emits the same events as a normal one-step turn and records both messages
        in memory, so the chat and later turns look exactly as if the model replied.
        """
        await self.ensure_ready()
        self.turn += 1
        turn = self.turn
        await self.emit(ev.TurnStart(turn=turn, user_message=user_message,
                                     model=NO_MODEL, agent=self.name, via=via))
        self.memory.add({"role": "user", "content": user_message})
        await self.emit(ev.StepStart(turn=turn, step=1))
        self.memory.add({"role": "assistant", "content": text})
        await self.emit(ev.AssistantMessage(turn=turn, step=1, content=text, tool_calls=[]))
        await self._finish(turn, text, 1, "final", ev.Usage())
        return TurnResult(text, 1, "final", ev.Usage())

    async def _finish(self, turn, final_text, steps, stop_reason, usage) -> None:
        self.total_usage = self.total_usage + usage
        await self.emit(ev.TurnEnd(turn=turn, final_text=final_text, steps=steps,
                                   stop_reason=stop_reason, usage=usage))
        self.save_log()

    @staticmethod
    def _clean_action(message: dict[str, Any]) -> dict[str, Any]:
        action: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        calls = [c for c in message.get("tool_calls") or [] if isinstance(c, dict)]
        for i, call in enumerate(calls):
            call.setdefault("type", "function")
            call["id"] = call.get("id") or f"call_{i}"
            call.setdefault("function", {}).setdefault("arguments", "")
        if calls:
            action["tool_calls"] = calls
        if message.get("response_items"):  # replayed on the next request (reasoning, phase)
            action["response_items"] = message["response_items"]
            action["response_model"] = message.get("response_model")
        return action

    # ---------------------------------------------------------- tools

    async def execute_tool_calls(
        self, calls: list[dict[str, Any]], turn: int, step: int
    ) -> list[dict[str, Any]]:
        """Run each call in order and return one linked ``tool`` message per call."""

        observations = []
        exclusive_used = False
        for call in calls:
            fn = call.get("function", {})
            name, arguments = fn.get("name", ""), fn.get("arguments", "")
            await self.emit(ev.ToolStart(turn=turn, step=step, call_id=call["id"],
                                         name=name, arguments=arguments))
            started = time.monotonic()
            tool = self._tools.get(name)
            if tool is not None and tool.exclusive:
                if exclusive_used:
                    result = ToolResult(
                        f"`{name}` was not run: only one `{name}`-type call runs per response "
                        "because it changes shared state. Check the latest result and call again.",
                        is_error=True, quiet=True)
                else:
                    exclusive_used = True
                    result = await self.run_tool(tool, arguments, call["id"], turn, step)
            elif tool is None:
                result = ToolResult(f"Unknown tool {name!r}. Available tools: "
                                    f"{', '.join(self._tools) or '(none)'}.", is_error=True)
            else:
                result = await self.run_tool(tool, arguments, call["id"], turn, step)
            content = self.format_observation(result)
            if result.end_turn and not result.is_error:
                self._end_turn = result.content
            await self.emit(ev.ToolEnd(
                turn=turn, step=step, call_id=call["id"], name=name, content=content,
                is_error=result.is_error, quiet=result.quiet, attachments=result.attachments,
                duration_ms=int((time.monotonic() - started) * 1000),
            ))
            observations.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        return observations

    async def run_tool(self, tool: Tool, arguments: str, call_id: str,
                       turn: int = 0, step: int = 0) -> ToolResult:
        try:
            parsed = tool.parse(arguments)
            timeout = tool.timeout or self.settings.tool_timeout
            ctx = ToolContext(self, call_id, turn, step)
            return await asyncio.wait_for(tool(parsed, ctx), timeout)
        except ToolError as exc:
            return ToolResult(str(exc), is_error=True, quiet=exc.quiet)
        except asyncio.TimeoutError:
            return ToolResult(f"`{tool.name}` timed out.", is_error=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken tool must not end the run
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)

    # ---------------------------------------------------------- compaction

    def estimate_prompt_tokens(self) -> int:
        rough = rough_tokens(self.build_prompt())
        if self._last_prompt_tokens and self._last_prompt_tokens[0]:
            actual, rough_then = self._last_prompt_tokens
            return actual + max(0, rough - rough_then)
        return rough

    async def maybe_compact(self, turn: int) -> bool:
        """Summarize old steps when the prompt passes the threshold. True if it compacted.

        A failed summary (an error, or an empty reply) changes nothing: the old messages stay,
        a warning is emitted, and compaction isn't tried again until the next turn.
        """
        threshold = self.settings.compact_threshold_tokens
        if not threshold or self._compaction_failed_turn == turn:
            return False
        if self.estimate_prompt_tokens() < threshold:
            return False
        split = self.memory.split_for_compaction(self.settings.compaction_keep_recent_steps)
        if split is None:
            return False
        old, kept = split
        before = rough_tokens(self.build_prompt())
        request = self.memory.compaction_request(old)
        # A summary needs little reasoning, and reasoning tokens count toward the limit.
        summary_settings = self.settings.model_copy(
            update={"max_output_tokens": self.settings.compaction_max_tokens,
                    "reasoning_effort": "low"})
        usage, summary, error = ev.Usage(), "", None
        try:
            response = await self.llm.chat(request, summary_settings)
            usage = response.usage
            summary = (response.message.get("content") or "").strip()
        except Exception as exc:  # noqa: BLE001 - a failed summary must not end the turn
            error = f"{type(exc).__name__}: {exc}"
        if not summary:
            # Review I, finding 2: an empty summary used to retire the old messages anyway.
            self._compaction_failed_turn = turn
            reason = error or "the summary came back empty"
            self.compactions.append({"turn": turn, "before": before, "after": before,
                                     "request": request, "summary": None, "error": reason,
                                     "usage": usage.model_dump()})
            await self.emit(ev.Warning(turn=turn, message="Context compaction failed (" + reason +
                                       "); kept the full history."))
            return False
        self.memory.apply_compaction(summary, kept)
        after = rough_tokens(self.build_prompt())
        self._last_prompt_tokens = None
        self.compactions.append({"turn": turn, "before": before, "after": after,
                                 "request": request, "summary": summary, "usage": usage.model_dump()})
        await self.emit(ev.Compaction(turn=turn, tokens_before=before, tokens_after=after,
                                      summary=summary, usage=usage))
        return True

    # ---------------------------------------------------------- logging

    def save_log(self) -> None:
        if not self.log_dir:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{self.session_id}.json"
        path.write_text(json.dumps({
            "session": self.session_id,
            "agent": self.name,
            "settings": self.settings.model_dump(),
            "working_memory": self.memory.working_memory,
            "history": self.memory.history,
            "compactions": self.compactions,
            "events": self.transcript,
            "usage": self.total_usage.model_dump(),
        }, indent=2, ensure_ascii=False, default=str))
