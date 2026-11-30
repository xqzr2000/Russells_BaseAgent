"""Model clients: one interface, a real OpenAI implementation, and fakes.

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

# Parameters some models reject. When the API refuses one, the client drops it,
# remembers that for this model, and retries, so switching between e.g.
# gpt-4.1 (temperature, no reasoning_effort) and gpt-5 (the reverse) just works.
DROPPABLE_PARAMS = ("temperature", "reasoning_effort", "stream_options", "top_p")


class ModelSettings(BaseModel):
    model: str = GPT_6_LUNA
    reasoning_effort: str | None = None  # supported values depend on the model
    temperature: float | None = None
    max_output_tokens: int = 4096


@dataclass
class LLMResponse:
    message: dict[str, Any]  # {"role": "assistant", "content": str, "tool_calls"?: [...]}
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

    async def list_models(self) -> list[str]: ...


def _usage_from(raw: Any) -> Usage:
    if raw is None:
        return Usage()
    data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
    prompt_details = data.get("prompt_tokens_details") or {}
    completion_details = data.get("completion_tokens_details") or {}
    return Usage(
        prompt_tokens=data.get("prompt_tokens") or 0,
        completion_tokens=data.get("completion_tokens") or 0,
        total_tokens=data.get("total_tokens") or 0,
        cached_tokens=prompt_details.get("cached_tokens") or 0,
        reasoning_tokens=completion_details.get("reasoning_tokens") or 0,
    )


class OpenAIClient:
    """Chat Completions over any OpenAI-compatible endpoint, with streaming."""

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
            "messages": messages,
            "max_completion_tokens": settings.max_output_tokens,
        }
        if tools:
            params["tools"] = tools
        effort = settings.reasoning_effort
        is_gpt_62 = settings.model in (GPT_62_SOL, GPT_62_ASTRA)
        if settings.model == GPT_6_LUNA:
            # Luna can call functions in Chat Completions only at effort "none".
            effort = "none" if tools else ("low" if effort == "minimal" else effort)
        elif is_gpt_62 and effort in ("none", "minimal"):
            effort = "low"
        if effort:
            params["reasoning_effort"] = effort
        if settings.temperature is not None and not is_gpt_62:
            params["temperature"] = settings.temperature
        if stream:
            params["stream"] = True
            params["stream_options"] = {"include_usage": True}
        for name in self._unsupported.get(settings.model, ()):
            params.pop(name, None)
        return params

    def _rejected_param(self, exc: Exception, params: dict[str, Any]) -> str | None:
        named = getattr(exc, "param", None)
        if named in DROPPABLE_PARAMS and named in params:
            return named
        text = str(exc)
        for name in DROPPABLE_PARAMS:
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
                    return await self._stream(params, on_text, warnings)
                response = await self._client.chat.completions.create(**params)
                choice = response.choices[0]
                message = choice.message.model_dump(exclude_none=True)
                return LLMResponse(_clean(message), _usage_from(response.usage), warnings,
                                   getattr(choice, "finish_reason", None))
            except BadRequestError as exc:
                rejected = self._rejected_param(exc, params)
                if rejected is None:
                    raise
                self._unsupported.setdefault(settings.model, set()).add(rejected)
                warnings.append(f"{settings.model} does not support `{rejected}`; sent without it.")
        raise RuntimeError("Model request failed after dropping unsupported parameters.")

    async def _stream(self, params, on_text: TextCallback, warnings) -> LLMResponse:
        content: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage = Usage()
        finish_reason = None
        stream = await self._client.chat.completions.create(**params)
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = _usage_from(chunk.usage)
            for choice in chunk.choices or []:
                finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                if delta.content:
                    content.append(delta.content)
                    await on_text(delta.content)
                for tc in delta.tool_calls or []:
                    slot = calls.setdefault(
                        tc.index,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function is not None:
                        if tc.function.name:
                            slot["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            slot["function"]["arguments"] += tc.function.arguments
        message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return LLMResponse(message, usage, warnings, finish_reason)

    async def list_models(self) -> list[str]:
        ids = [model.id async for model in self._client.models.list()]
        return sorted(ids)


def _clean(message: dict[str, Any]) -> dict[str, Any]:
    cleaned = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        cleaned["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {
                "name": c["function"]["name"], "arguments": c["function"].get("arguments") or ""}}
            for c in message["tool_calls"]
        ]
    return cleaned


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

    async def list_models(self) -> list[str]:
        return [FAKE_MODEL]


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

    async def list_models(self) -> list[str]:
        return [FAKE_MODEL]


class RoutingLLM:
    """Sends the fake model id to ``FakeLLM`` and everything else to OpenAI."""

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
        client = self.fake if settings.model == FAKE_MODEL else self.real
        return await client.chat(messages, settings, tools, on_text)

    async def list_models(self) -> list[str]:
        return await self.real.list_models()
