"""Typed events an agent emits while it works.

Everything outside the agent (the web UI, the trajectory log, tests) learns
what happened by listening to these. The agent never imports UI code; the
server turns each event into one Server-Sent Event, and the TypeScript UI
mirrors these models in ``web/src/types.ts``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class Attachment(BaseModel):
    """Rich output for the UI (not sent to the model): an image, table, or file.

    ``kind="file"`` with a ``url`` is a download (the data science agent's
    notebook); the chat room lists a turn's files under its answer.
    ``kind="card"`` holds JSON that the UI draws (a lesson's step, question or verdict).
    """

    kind: Literal["image", "table", "file", "text", "card"]
    mime: str = "text/plain"
    title: str | None = None
    data: str = ""  # base64 for images, text for tables/text
    url: str | None = None  # for files served by the server


class ToolCallInfo(BaseModel):
    id: str
    name: str
    arguments: str


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(**{k: getattr(self, k) + getattr(other, k) for k in Usage.model_fields})


class _Event(BaseModel):
    turn: int = 0


class TurnStart(_Event):
    type: Literal["turn_start"] = "turn_start"
    user_message: str
    model: str
    agent: str
    # Set when another agent handed this message over (e.g. "coordinator"); the UI then
    # shows "<agent> joined" instead of repeating the user's message.
    via: str | None = None
    # True for a message the agent gave itself (``BaseAgent.follow_up``): the user didn't write it.
    auto: bool = False


class StepStart(_Event):
    type: Literal["step_start"] = "step_start"
    step: int


class TextDelta(_Event):
    type: Literal["text_delta"] = "text_delta"
    step: int
    delta: str


class AssistantMessage(_Event):
    type: Literal["assistant_message"] = "assistant_message"
    step: int
    content: str
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)


class ToolStart(_Event):
    type: Literal["tool_start"] = "tool_start"
    step: int
    call_id: str
    name: str
    arguments: str


class ToolEnd(_Event):
    type: Literal["tool_end"] = "tool_end"
    step: int
    call_id: str
    name: str
    content: str  # exactly what the model will see
    is_error: bool = False
    quiet: bool = False  # a note between the harness and the model; the UI may leave it out
    duration_ms: int = 0
    attachments: list[Attachment] = Field(default_factory=list)


class ToolProgress(_Event):
    """A status line from a tool that is still running (e.g. a delegated agent's step)."""

    type: Literal["tool_progress"] = "tool_progress"
    step: int
    call_id: str
    message: str


class UsageEvent(_Event):
    type: Literal["usage"] = "usage"
    step: int
    usage: Usage


class Compaction(_Event):
    type: Literal["compaction"] = "compaction"
    tokens_before: int
    tokens_after: int
    summary: str
    usage: Usage = Usage()  # the summary call's own tokens (also counted in the turn's usage)


class Board(_Event):
    """The chess board changed (position, arrows, dots...). ``board`` is ``ChessSession.view()``."""

    type: Literal["board"] = "board"
    board: dict[str, Any]


class Handoff(_Event):
    """The chat switched agents: ``to_agent`` answers from now on. ``ui_state`` is its live
    state (e.g. its chess board), so the UI can show or hide panels at once."""

    type: Literal["handoff"] = "handoff"
    from_agent: str
    to_agent: str
    title: str
    ui_state: dict[str, Any] = Field(default_factory=dict)


class Warning(_Event):  # noqa: A001 - mirrors the event name used in the UI
    type: Literal["warning"] = "warning"
    message: str


class Error(_Event):
    type: Literal["error"] = "error"
    message: str


class TurnEnd(_Event):
    type: Literal["turn_end"] = "turn_end"
    final_text: str
    steps: int
    stop_reason: Literal["final", "step_limit", "cancelled", "error"]
    usage: Usage


AgentEvent = Annotated[
    TurnStart
    | StepStart
    | TextDelta
    | AssistantMessage
    | ToolStart
    | ToolProgress
    | ToolEnd
    | UsageEvent
    | Compaction
    | Board
    | Handoff
    | Warning
    | Error
    | TurnEnd,
    Field(discriminator="type"),
]


def event_to_dict(event: BaseModel) -> dict[str, Any]:
    return event.model_dump(mode="json")
