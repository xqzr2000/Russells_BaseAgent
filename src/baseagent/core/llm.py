"""Model clients: one interface, a real OpenAI (Responses API) implementation, and fakes.

The agent only depends on ``LLMClient``. That keeps the loop testable offline
(``ScriptedLLM``) and gives the UI a no-key demo model (``FakeLLM``).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

from pydantic import BaseModel

from baseagent.core.events import Usage

TextCallback = Callable[[str], Awaitable[None]]

FAKE_MODEL = "fake-echo"
GPT_6_LUNA = "gpt-6-luna"
GPT_62_SOL = "gpt-6.2-sol"
GPT_62_ASTRA = "gpt-6.2-astra"
GPT_62_MODELS = (GPT_62_SOL, GPT_62_ASTRA)
# The only real models BaseAgent uses (decided 2026-11-30). Offline, fake-echo stands in.
GPT6_MODELS = (GPT_6_LUNA, GPT_62_SOL, GPT_62_ASTRA)


def check_model(model: str) -> None:
    """Refuse any model other than the three GPT-6 models (or the offline fake)."""
    if model != FAKE_MODEL and model not in GPT6_MODELS:
        raise ValueError(f"`{model}` isn't available: BaseAgent uses only "
                         f"{', '.join(GPT6_MODELS)} (or `{FAKE_MODEL}` offline).")

# Parameters some models reject. When the API refuses one, the client drops it,
# remembers that for this model, and retries (with a warning in the chat).
DROPPABLE_PARAMS = ("temperature", "reasoning", "top_p", "include")


class ModelSettings(BaseModel):
    model: str = GPT_6_LUNA
    reasoning_effort: str | None = None  # None = the model's default; values depend on the model
    temperature: float | None = None
    # Reasoning tokens count toward this limit, so it is set well above a typical reply.
    max_output_tokens: int = 16_000


@dataclass
class LLMResponse:
    # {"role": "assistant", "content": str, "tool_calls"?: [...], "response_items"?: [...]}
    message: dict[str, Any]
    usage: Usage = field(default_factory=Usage)
    warnings: list[str] = field(default_factory=list)
    finish_reason: str | None = None  # "length" when the output limit cut the reply off


class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        settings: ModelSettings,
        tools: list[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
    ) -> LLMResponse: ...


def _usage_from(raw: Any) -> Usage:
    """Token usage from a Responses ``usage`` object (or a plain dict of one)."""
    if raw is None:
        return Usage()
    data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
    input_details = data.get("input_tokens_details") or {}
    output_details = data.get("output_tokens_details") or {}
    return Usage(
        prompt_tokens=data.get("input_tokens") or 0,
        completion_tokens=data.get("output_tokens") or 0,
        total_tokens=data.get("total_tokens") or 0,
        cached_tokens=input_details.get("cached_tokens") or 0,
        reasoning_tokens=output_details.get("reasoning_tokens") or 0,
    )


def reasoning_effort_for(model: str, effort: str | None) -> str | None:
    """The effort to send: values a GPT-6 model rejects become the nearest one it takes."""
    if model == GPT_6_LUNA and effort == "minimal":
        return "low"  # Luna takes none, low, medium, high, xhigh and max
    if model in GPT_62_MODELS and effort in ("none", "minimal"):
        return "low"  # GPT-6.2 Sol and Astra reject "none"
    return effort


# ---------------------------------------------------------------- translation
#
# The agent keeps its history in the chat format (``role``/``tool_calls``/``tool``
# messages), which memory, compaction, the fakes and the logs all understand. The
# client translates at the boundary. An assistant message from this client also
# carries ``response_items``: its output items, ready to send back as input, so
# reasoning carries over between the steps of a turn (``store`` is off, so the
# reasoning travels as ``encrypted_content``).


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # chat-style content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict)) or json.dumps(content)
    return json.dumps(content)


def to_responses_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Chat-format function schemas to Responses function tools (non-strict, as before)."""
    if not tools:
        return None
    converted = []
    for t in tools:
        fn = t.get("function") if t.get("type") == "function" else None
        if fn is None:
            converted.append(t)
            continue
        converted.append({
            "type": "function",
            "name": fn["name"],
            "description": fn.get("description") or "",
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            # Responses makes tools strict by default; our schemas have optional arguments.
            "strict": fn.get("strict", False),
        })
    return converted


def same_model(recorded: str | None, model: str) -> bool:
    """Whether reasoning written by ``recorded`` can be replayed to ``model``.

    The API answers with a dated snapshot ID (``gpt-6-luna-2026-10-01``) for an alias request
    (``gpt-6-luna``), so an exact match alone would strip the reasoning on every step.
    """
    if not recorded:
        return False
    return recorded == model or re.fullmatch(re.escape(model) + r"-\d{4}-\d{2}-\d{2}", recorded) is not None


def _replay_items(message: dict[str, Any], model: str) -> list[dict[str, Any]]:
    items = list(message["response_items"])
    if not same_model(message.get("response_model"), model):
        # Encrypted reasoning only makes sense to the model that wrote it.
        items = [i for i in items if i.get("type") != "reasoning"]
    if all(i.get("type") == "reasoning" for i in items):
        return []  # a reasoning item must be followed by the item it produced
    return items


def to_responses_input(messages: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """Chat-format history to Responses input items."""
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": m.get("tool_call_id", ""),
                          "output": _text(m.get("content"))})
        elif role == "assistant":
            if m.get("response_items"):
                items.extend(_replay_items(m, model))
                continue
            text = _text(m.get("content"))
            if text:
                items.append({"role": "assistant", "content": text})
            for call in m.get("tool_calls") or []:
                fn = call.get("function", {})
                items.append({"type": "function_call", "call_id": call.get("id", ""),
                              "name": fn.get("name", ""), "arguments": fn.get("arguments") or ""})
        else:  # system, developer, user
            items.append({"role": role or "user", "content": _text(m.get("content"))})
    return items


def from_response(response: Any) -> LLMResponse:
    """A Responses ``Response`` to the agent's chat-format assistant message."""
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    replay: list[dict[str, Any]] = []
    for item in response.output or []:
        kind = getattr(item, "type", None)
        if kind == "reasoning":
            data = item.model_dump(exclude_none=True)
            replay.append({k: data[k] for k in ("type", "id", "summary", "encrypted_content") if k in data})
        elif kind == "message":
            text = "".join(getattr(part, "text", None) or getattr(part, "refusal", None) or ""
                           for part in item.content or [])
            if text:
                texts.append(text)
            entry = {"role": "assistant", "content": text}
            if getattr(item, "phase", None):
                entry["phase"] = item.phase  # newer models want phase sent back
            replay.append(entry)
        elif kind == "function_call":
            calls.append({"id": item.call_id, "type": "function",
                          "function": {"name": item.name, "arguments": item.arguments or ""}})
            replay.append({"type": "function_call", "call_id": item.call_id,
                           "name": item.name, "arguments": item.arguments or ""})

    message: dict[str, Any] = {"role": "assistant", "content": "\n\n".join(texts)}
    if calls:
        message["tool_calls"] = calls
    if replay:
        message["response_items"] = replay
        message["response_model"] = response.model
    finish_reason = "tool_calls" if calls else "stop"
    if getattr(response, "status", None) == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        finish_reason = "length" if reason == "max_output_tokens" else (reason or "incomplete")
    return LLMResponse(message, _usage_from(response.usage), finish_reason=finish_reason)


class OpenAIClient:
    """The OpenAI Responses API, with streaming and stateless reasoning replay."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None,
            max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "3")),
        )
        self._unsupported: dict[str, set[str]] = {}

    def _params(self, messages, settings: ModelSettings, tools, stream: bool) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": settings.model,
            "input": to_responses_input(messages, settings.model),
            "max_output_tokens": settings.max_output_tokens,
            # Nothing is stored server-side; reasoning comes back encrypted for replay.
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        response_tools = to_responses_tools(tools)
        if response_tools:
            params["tools"] = response_tools
        effort = reasoning_effort_for(settings.model, settings.reasoning_effort)
        if effort:
            params["reasoning"] = {"effort": effort}
        if settings.temperature is not None and settings.model not in GPT_62_MODELS:
            params["temperature"] = settings.temperature
        if stream:
            params["stream"] = True
        for name in self._unsupported.get(settings.model, ()):
            params.pop(name, None)
        return params

    def _rejected_param(self, exc: Exception, params: dict[str, Any]) -> str | None:
        named = (getattr(exc, "param", None) or "").split(".")[0]  # e.g. "reasoning.effort"
        if named in DROPPABLE_PARAMS and named in params:
            return named
        text = str(exc)
        for name in DROPPABLE_PARAMS:
            if name == "include":  # too common a word to guess from the message
                continue
            if name in params and re.search(rf"\b{name}\b", text):
                return name
        return None

    async def chat(self, messages, settings, tools=None, on_text=None) -> LLMResponse:
        from openai import BadRequestError

        stream = on_text is not None
        warnings: list[str] = []
        for _ in range(len(DROPPABLE_PARAMS) + 1):
            params = self._params(messages, settings, tools, stream)
            try:
                if stream:
                    result = await self._stream(params, on_text)
                else:
                    result = from_response(await self._client.responses.create(**params))
                if "response_model" in result.message:
                    # Record the model we asked for: the reply names a dated snapshot.
                    result.message["response_model"] = settings.model
                result.warnings = warnings
                return result
            except BadRequestError as exc:
                rejected = self._rejected_param(exc, params)
                if rejected is None:
                    raise
                self._unsupported.setdefault(settings.model, set()).add(rejected)
                warnings.append(f"{settings.model} does not support `{rejected}`; sent without it.")
        raise RuntimeError("Model request failed after dropping unsupported parameters.")

    async def _stream(self, params, on_text: TextCallback) -> LLMResponse:
        final = None
        last_item: str | None = None
        stream = await self._client.responses.create(**params)
        async for event in stream:
            kind = getattr(event, "type", "")
            if kind == "response.output_text.delta":
                if last_item is not None and event.item_id != last_item:
                    await on_text("\n\n")  # a second message item, joined as in from_response
                last_item = event.item_id
                if event.delta:
                    await on_text(event.delta)
            elif kind in ("response.completed", "response.incomplete"):
                final = event.response
            elif kind == "response.failed":
                error = getattr(event.response, "error", None)
                raise RuntimeError(f"Model response failed: {getattr(error, 'message', None) or error}")
            elif kind == "error":
                raise RuntimeError(f"Model stream error: {event.message}")
        if final is None:
            raise RuntimeError("The model stream ended without a final response.")
        return from_response(final)


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class ScriptedLLM:
    """Replays a fixed list of assistant messages; records every request.

    For tests. A request with no ``tools`` (a compaction summary) consumes from
    ``summaries`` instead of the main script.
    """

    def __init__(self, script: list[dict[str, Any]], summaries: list[str] | None = None):
        self.script = list(script)
        self.summaries = list(summaries or [])
        self.requests: list[dict[str, Any]] = []

    async def chat(self, messages, settings, tools=None, on_text=None) -> LLMResponse:
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        if not tools and self.summaries:
            return LLMResponse({"role": "assistant", "content": self.summaries.pop(0)})
        if not self.script:
            raise RuntimeError("ScriptedLLM ran out of responses")
        message = dict(self.script.pop(0))
        finish_reason = message.pop("finish_reason", None)  # tests can script a cut-off reply
        message.setdefault("role", "assistant")
        message.setdefault("content", "")
        if on_text and message["content"]:
            await on_text(message["content"])
        return LLMResponse(message, Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                           finish_reason=finish_reason)


FAKE_EDA_CODE = """\
df = pd.read_csv({path!r})
print(f"Rows: {{len(df):,}}  Columns: {{df.shape[1]}}  Duplicate rows: {{df.duplicated().sum()}}")
pd.DataFrame({{"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()}})"""


class FakeLLM:
    """A tiny rule-based "model" so the chat room works without an API key.

    It calls ``calculator`` for arithmetic, ``current_time`` when asked the
    time, ``delegate`` / ``run_cell`` when a message names a data file (an
    offline walk-through of the EDA flow), and otherwise echoes. Good for
    checking the UI and the loop.
    """

    _ARITH = re.compile(r"[-+*/().\d\s^%]{3,}")
    _DATA_FILE = re.compile(r"[\w\-./]+\.(?:csv|tsv)\b", re.IGNORECASE)
    _CHESS = re.compile(r"\bchess\b|\bknight\b", re.IGNORECASE)

    async def chat(self, messages, settings, tools=None, on_text=None) -> LLMResponse:
        tool_names = {t["function"]["name"] for t in tools or []}
        last_user = next((i for i in range(len(messages) - 1, -1, -1)
                          if messages[i]["role"] == "user"), None)
        user_text = messages[last_user]["content"] if last_user is not None else ""
        if not isinstance(user_text, str):
            user_text = json.dumps(user_text)
        results = [m for m in messages[(last_user or 0) + 1:] if m["role"] == "tool"]

        data_file = self._DATA_FILE.search(user_text)
        if not tools:  # compaction request
            reply = "Summary: conversation so far handled by the fake model."
        elif "handoff" in tool_names and not results and self._CHESS.search(user_text):
            return self._call("handoff", {"agent": "chess_coach"})
        elif "set_position" in tool_names and (chess := self._chess(user_text, results)):
            if isinstance(chess, LLMResponse):
                return chess
            reply = chess
        elif results:
            result = results[-1]["content"]
            fence = "~~~~" if "```" in result else "```"  # results can hold fenced text
            reply = (f"The tool returned: **{result}**" if "\n" not in result
                     else f"The tool returned:\n\n{fence}\n{result}\n{fence}")
        elif "delegate" in tool_names and data_file:
            return self._call("delegate", {"agent": "data_science", "task": user_text})
        elif "run_cell" in tool_names and data_file:
            return self._call("run_cell", {"code": FAKE_EDA_CODE.format(path=data_file.group()),
                                           "note": "## Basic EDA (offline fake model)"})
        else:
            expression = self._ARITH.search(user_text)
            if "calculator" in tool_names and expression and re.search(r"\d", expression.group()):
                return self._call("calculator", {"expression": expression.group().strip()})
            if "current_time" in tool_names and "time" in user_text.lower():
                return self._call("current_time", {})
            reply = (
                f"(fake model) You said: “{user_text.strip()}”. Try asking me to compute "
                "`12*(3+4)` or what time it is, or pick a real model in Settings."
            )
        if on_text:
            for word in re.findall(r"\S+\s*", reply):
                await on_text(word)
                await asyncio.sleep(0.02)
        return LLMResponse({"role": "assistant", "content": reply}, Usage(total_tokens=0))

    @classmethod
    def _chess(cls, user_text: str, results: list[dict[str, Any]]) -> LLMResponse | str | None:
        """An offline walk-through of the chess coach's board tools."""
        text = user_text.lower()
        if results:
            last = results[-1]
            if last.get("tool_call_id", "").startswith("call_new_game"):
                return "(fake model) New game! You're White: drag a piece to make your first move."
            if last.get("tool_call_id", "").startswith("call_suggest_move"):
                return f"(fake model) Here's an idea, shown by the blue arrow. {last['content']}"
            return ("(fake model) This is a knight. The dots show every square it can jump to: "
                    "two squares one way, then one to the side. Try it: move the knight.")
        if re.match(r"i (moved|captured|castled)", text):
            return f"(fake model) {user_text.strip()} Pick a real model in Settings for real coaching."
        if "hint" in text:
            return cls._call("suggest_move", {})
        if "confused" in text:
            return ("(fake model) No problem! The offline model can only show two demos. Pick a "
                    "real model in Settings and the coach will explain the board step by step.")
        lesson = any(word in text for word in ("teach", "learn", "knight", "how"))
        if not lesson and ("play" in text or "game" in text):
            return cls._call("new_game", {})
        if lesson or "chess" in text:
            return cls._calls([
                ("set_position", {"fen": "8/8/8/3N4/8/8/8/8 w", "user_moves_next": True,
                                  "caption": "The knight moves in an L: two squares, then one to the side."}),
                ("show_piece_moves", {"square": "d5"}),
            ])
        return None

    @staticmethod
    def _calls(calls: list[tuple[str, dict[str, Any]]]) -> LLMResponse:
        return LLMResponse({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}
                           for name, args in calls],
        })

    @staticmethod
    def _call(name: str, args: dict[str, Any]) -> LLMResponse:
        return LLMResponse({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}],
        })


class RoutingLLM:
    """Sends the fake model id to ``FakeLLM`` and the GPT-6 models to OpenAI."""

    def __init__(self):
        self.fake = FakeLLM()
        self._real: OpenAIClient | None = None

    @property
    def real(self) -> OpenAIClient:
        if self._real is None:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Add it as a Codespaces secret (or in .env) "
                    f"to use this model. New chats default to `{FAKE_MODEL}` when the key is missing."
                )
            self._real = OpenAIClient()
        return self._real

    async def chat(self, messages, settings, tools=None, on_text=None) -> LLMResponse:
        check_model(settings.model)
        client = self.fake if settings.model == FAKE_MODEL else self.real
        return await client.chat(messages, settings, tools, on_text)

