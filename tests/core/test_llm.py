"""OpenAIClient on the Responses API, mocked: translation, streaming, reasoning replay, fallbacks."""

from __future__ import annotations

import httpx
import openai
import pytest
from openai.types.responses import Response

from baseagent.core.llm import (
    ModelSettings,
    OpenAIClient,
    from_response,
    to_responses_input,
    to_responses_tools,
)

TOOL = {"type": "function", "function": {
    "name": "calculator", "description": "Do math.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                   "required": ["expression"], "additionalProperties": False}}}


def response(output: list[dict], *, model: str = "gpt-6-luna", status: str = "completed",
             incomplete: str | None = None, usage: dict | None = None) -> Response:
    return Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 0, "model": model,
        "status": status, "output": output, "parallel_tool_calls": True, "tool_choice": "auto",
        "tools": [], "incomplete_details": {"reason": incomplete} if incomplete else None,
        "usage": usage or {"input_tokens": 50, "output_tokens": 9, "total_tokens": 59,
                           "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 0},
                           "output_tokens_details": {"reasoning_tokens": 4}},
    })


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC"}


def text_item(text: str, item_id: str = "msg_1", phase: str | None = None) -> dict:
    item = {"type": "message", "id": item_id, "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}
    if phase:
        item["phase"] = phase
    return item


def call_item(call_id: str, name: str, arguments: str) -> dict:
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name,
            "arguments": arguments, "status": "completed"}


class Event:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class FakeStream:
    def __init__(self, events):
        self.events = events

    def __aiter__(self):
        async def gen():
            for e in self.events:
                yield e
        return gen()


def bad_request(message: str, param: str | None) -> openai.BadRequestError:
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    body = {"error": {"message": message, "param": param}}
    return openai.BadRequestError(message, response=httpx.Response(400, request=request, json=body), body=body["error"])


# ------------------------------------------------------------------ translation


def test_tools_become_flat_non_strict_functions():
    [tool] = to_responses_tools([TOOL])
    assert tool == {"type": "function", "name": "calculator", "description": "Do math.",
                    "parameters": TOOL["function"]["parameters"], "strict": False}
    assert to_responses_tools(None) is None and to_responses_tools([]) is None


def test_chat_history_becomes_input_items():
    history = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [
            {"id": "call_a", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": "2"},
        {"role": "assistant", "content": ""},  # an empty reply sends nothing
    ]
    assert to_responses_input(history, "gpt-6-luna") == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "Checking."},
        {"type": "function_call", "call_id": "call_a", "name": "calculator", "arguments": '{"expression": "1+1"}'},
        {"type": "function_call_output", "call_id": "call_a", "output": "2"},
    ]


def test_reasoning_and_phase_round_trip_for_the_same_model_only():
    parsed = from_response(response([REASONING, text_item("Let me check.", phase="commentary"),
                                     call_item("call_a", "calculator", '{"expression": "1+1"}')]))
    message = parsed.message
    assert message["content"] == "Let me check."
    assert message["tool_calls"] == [{"id": "call_a", "type": "function", "function": {
        "name": "calculator", "arguments": '{"expression": "1+1"}'}}]
    assert parsed.finish_reason == "tool_calls" and message["response_model"] == "gpt-6-luna"

    history = [{"role": "user", "content": "1+1?"}, message,
               {"role": "tool", "tool_call_id": "call_a", "content": "2"}]
    same = to_responses_input(history, "gpt-6-luna")
    assert same[1:4] == [
        REASONING,
        {"role": "assistant", "content": "Let me check.", "phase": "commentary"},
        {"type": "function_call", "call_id": "call_a", "name": "calculator", "arguments": '{"expression": "1+1"}'},
    ]
    other = to_responses_input(history, "gpt-6.2-sol")
    assert all(item.get("type") != "reasoning" for item in other) and len(other) == 4


def test_a_lone_reasoning_item_is_not_replayed():
    message = from_response(response([REASONING], status="incomplete", incomplete="max_output_tokens"))
    assert message.finish_reason == "length" and message.message["content"] == ""
    assert to_responses_input([message.message], "gpt-6-luna") == []


def test_usage_comes_from_the_responses_shape():
    usage = from_response(response([text_item("hi")])).usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (50, 9, 59)
    assert usage.cached_tokens == 20 and usage.reasoning_tokens == 4


@pytest.mark.parametrize("model, effort, expected", [
    ("gpt-6-luna", None, None),
    ("gpt-6-luna", "none", "none"),
    ("gpt-6-luna", "high", "high"),  # with tools: Responses has no "none only" limit
    ("gpt-6-luna", "minimal", "low"),
    ("gpt-6.2-sol", "minimal", "low"),
    ("gpt-6.2-astra", "none", "low"),
    ("gpt-6.2-astra", "high", "high"),
])
def test_request_parameters(model, effort, expected):
    client = OpenAIClient(api_key="k")
    settings = ModelSettings(model=model, reasoning_effort=effort, temperature=0.7)
    params = client._params([{"role": "user", "content": "hi"}], settings, [TOOL], stream=False)

    assert params["model"] == model and params["input"] == [{"role": "user", "content": "hi"}]
    assert params.get("reasoning") == ({"effort": expected} if expected else None)
    assert params["store"] is False and params["include"] == ["reasoning.encrypted_content"]
    assert params["max_output_tokens"] == 16_000 and params["tools"][0]["name"] == "calculator"
    assert ("temperature" in params) is (not model.startswith("gpt-6.2-"))


# ------------------------------------------------------------------ calls


async def test_stream_forwards_text_and_parses_the_final_response(monkeypatch):
    client = OpenAIClient(api_key="k")
    final = response([REASONING, text_item("Let me ", "msg_1"), text_item("check.", "msg_2"),
                      call_item("call_a", "calculator", '{"expression": "1+1"}'),
                      call_item("call_b", "current_time", "{}")], model="gpt-6.2-sol")
    events = [
        Event(type="response.created"),
        Event(type="response.output_text.delta", item_id="msg_1", delta="Let me "),
        Event(type="response.output_text.delta", item_id="msg_2", delta="check."),
        Event(type="response.function_call_arguments.delta", item_id="fc_call_a", delta="{"),
        Event(type="response.completed", response=final),
    ]
    seen = {}

    async def create(**params):
        seen.update(params)
        return FakeStream(events)

    monkeypatch.setattr(client._client.responses, "create", create)
    deltas = []

    async def on_text(d):
        deltas.append(d)

    result = await client.chat([{"role": "user", "content": "hi"}],
                               ModelSettings(model="gpt-6.2-sol", reasoning_effort="low"),
                               tools=[TOOL], on_text=on_text)
    assert "".join(deltas) == result.message["content"] == "Let me \n\ncheck."
    assert [c["function"]["name"] for c in result.message["tool_calls"]] == ["calculator", "current_time"]
    assert result.usage.total_tokens == 59 and result.usage.reasoning_tokens == 4
    assert seen["reasoning"] == {"effort": "low"} and seen["stream"] is True
    assert "temperature" not in seen and "stream_options" not in seen


async def test_stream_failure_is_raised(monkeypatch):
    client = OpenAIClient(api_key="k")
    failed = Event(type="response.failed", response=Event(error=Event(message="overloaded")))

    async def create(**params):
        return FakeStream([failed])

    monkeypatch.setattr(client._client.responses, "create", create)

    async def on_text(_):
        pass

    with pytest.raises(RuntimeError, match="overloaded"):
        await client.chat([], ModelSettings(), on_text=on_text)


async def test_non_streaming_call(monkeypatch):
    client = OpenAIClient(api_key="k")

    async def create(**params):
        assert "stream" not in params
        return response([text_item("ok")])

    monkeypatch.setattr(client._client.responses, "create", create)
    result = await client.chat([{"role": "user", "content": "hi"}], ModelSettings())
    assert result.message["content"] == "ok" and result.finish_reason == "stop"


async def test_unsupported_params_are_dropped_and_remembered(monkeypatch):
    client = OpenAIClient(api_key="k")
    calls = []

    async def create(**params):
        calls.append(dict(params))
        if "temperature" in params:
            raise bad_request("Unsupported parameter: 'temperature' is not supported with this model.", "temperature")
        if "reasoning" in params:
            raise bad_request("Unsupported value: 'high' is not supported with this model.", "reasoning.effort")
        return FakeStream([Event(type="response.completed", response=response([text_item("ok")]))])

    monkeypatch.setattr(client._client.responses, "create", create)
    settings = ModelSettings(model="gpt-6-luna", temperature=0.2, reasoning_effort="high")

    async def on_text(_):
        pass

    result = await client.chat([], settings, on_text=on_text)
    assert result.message["content"] == "ok"
    assert len(result.warnings) == 2 and len(calls) == 3
    calls.clear()
    second = await client.chat([], settings, on_text=on_text)
    assert len(calls) == 1 and not second.warnings  # remembered for this model


async def test_other_bad_requests_are_raised(monkeypatch):
    client = OpenAIClient(api_key="k")

    async def create(**params):
        raise bad_request("The model `nope` does not exist", "model")

    monkeypatch.setattr(client._client.responses, "create", create)
    with pytest.raises(openai.BadRequestError):
        await client.chat([], ModelSettings(model="nope"))


async def test_routing_refuses_models_other_than_gpt6():
    from baseagent.core.llm import RoutingLLM

    with pytest.raises(ValueError, match="only gpt-6-luna"):
        await RoutingLLM().chat([], ModelSettings(model="gpt-5-mini"))
    result = await RoutingLLM().chat([{"role": "user", "content": "hi"}], ModelSettings(model="fake-echo"))
    assert "fake model" in result.message["content"]


async def test_a_dated_snapshot_reply_keeps_reasoning_for_the_next_step(monkeypatch):
    """Review 2026-12-14 §2.2: the API answers an alias request with a dated snapshot ID."""
    client = OpenAIClient(api_key="k")
    sent = []

    async def create(**params):
        sent.append(params["input"])
        return response([REASONING, call_item("call_a", "calculator", '{"expression": "1+1"}')],
                        model="gpt-6-luna-2026-10-01")

    monkeypatch.setattr(client._client.responses, "create", create)
    settings = ModelSettings(model="gpt-6-luna")
    first = await client.chat([{"role": "user", "content": "1+1?"}], settings)
    assert first.message["response_model"] == "gpt-6-luna"  # the model we asked for
    history = [{"role": "user", "content": "1+1?"}, first.message,
               {"role": "tool", "tool_call_id": "call_a", "content": "2"}]
    await client.chat(history, settings)
    assert REASONING in sent[1]


@pytest.mark.parametrize("recorded, model, expected", [
    ("gpt-6-luna", "gpt-6-luna", True),
    ("gpt-6-luna-2026-10-01", "gpt-6-luna", True),  # logs written before the fix
    ("gpt-6.2-sol", "gpt-6-luna", False),
    ("gpt-6.2-sol", "gpt-6.2", False),  # another model whose name extends the alias
    (None, "gpt-6-luna", False),
])
def test_same_model(recorded, model, expected):
    from baseagent.core.llm import same_model

    assert same_model(recorded, model) is expected
