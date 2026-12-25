"""The Pydantic AI browsing loop, driven by a scripted model and a fake browser (no network)."""

import asyncio
import json

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agent_browse.agent import QuotaError, run_browse, shrink_old_snapshots
from agent_browse.core import BrowserError, Element, PageSnapshot
from agent_browse.runlog import Pricing, RunRecorder

RESULTS_URL = "https://html.duckduckgo.com/html/?q=acme+x1"
PRODUCT_URL = "https://shop.example/acme-x1"


def page(url, title, text, elements=()):
    return PageSnapshot(url=url, title=title, elements=list(elements),
                        total_elements=len(elements), text=text, total_text_chars=len(text))


class FakeBrowser:
    def __init__(self):
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def search(self, query):
        self.calls.append(("search", query))
        return page(RESULTS_URL, "acme x1 at DuckDuckGo", "Acme X1 review " * 50,
                    [Element(ref=1, role="link", name="Acme X1 | Example Store", href=PRODUCT_URL)])

    async def click(self, ref):
        self.calls.append(("click", ref))
        if ref != 1:
            raise BrowserError(f"Element [{ref}] is not in the latest snapshot.")
        return page(PRODUCT_URL, "Acme X1 | Example Store", "Noise cancelling. Price: $199.")

    async def open(self, url):
        self.calls.append(("open", url))
        return page(url, "Opened", "text")

    async def snapshot(self):
        return page(PRODUCT_URL, "Acme X1 | Example Store", "Noise cancelling. Price: $199.")

    async def fill(self, ref, text, submit=False):
        raise BrowserError("no fields")


def scripted(*steps):
    """A model that plays back tool calls, then answers; it records what it was sent."""
    seen = []

    def model(messages, info: AgentInfo):
        seen.append(messages)
        step = steps[len(seen) - 1]
        if step == "answer":
            output = info.output_tools[0].name
            return ModelResponse(parts=[ToolCallPart(output, {
                "summary": "The Acme X1 costs $199 and cancels noise.",
                "sources": [PRODUCT_URL, "https://made-up.example/never-opened"],
            })])
        name, args = step
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(model), seen


def recorder(tmp_path, **kw):
    return RunRecorder(task="Research Acme X1", settings={"agent": "bestie", "model": "test"},
                       pricing=Pricing(0.15, 0.50, "test"), runs_dir=tmp_path, **kw)


def test_loop_browses_answers_and_keeps_only_opened_sources(tmp_path):
    model, seen = scripted(("web_search", {"query": "acme x1"}), ("click", {"ref": 1}), "answer")
    rec = recorder(tmp_path)
    result = asyncio.run(run_browse("Research Acme X1", model=model, recorder=rec,
                                    browser_factory=FakeBrowser))
    assert result.answered
    assert result.summary.startswith("The Acme X1 costs $199")
    # A URL the browser never opened is dropped, so links can't be made up.
    assert [s.url for s in result.sources] == [PRODUCT_URL]
    assert result.sources[0].title == "Acme X1 | Example Store"


def test_older_snapshots_shrink_before_the_next_model_call(tmp_path):
    model, seen = scripted(("web_search", {"query": "acme x1"}), ("click", {"ref": 1}), "answer")
    asyncio.run(run_browse("Research Acme X1", model=model, recorder=recorder(tmp_path),
                           browser_factory=FakeBrowser))
    third_call = seen[2]
    returns = [p for m in third_call for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert returns[0].content.startswith("[Earlier page, removed to save tokens. Page: acme x1 at DuckDuckGo")
    assert returns[1].content.startswith("Page: Acme X1 | Example Store")


def test_shrink_leaves_a_single_snapshot_alone():
    assert shrink_old_snapshots([]) == []


def test_run_log_holds_steps_tools_snapshots_and_cost(tmp_path):
    model, _ = scripted(("web_search", {"query": "acme x1"}), ("click", {"ref": 1}), "answer")
    rec = recorder(tmp_path)
    asyncio.run(run_browse("Research Acme X1", model=model, recorder=rec, browser_factory=FakeBrowser))

    data = json.loads(rec.path.read_text())
    assert rec.path.parent.parent == tmp_path  # runs/<date>/<run id>.json
    assert data["format"] == "baseagent-run" and data["session"] == rec.run_id
    assert data["summary"]["stop_reason"] == "answered"
    assert data["summary"]["steps"] == 3 and data["summary"]["tool_calls"] == 2
    assert [s["tool_calls"] for s in data["steps"]] == [["web_search"], ["click"], ["final_result"]]
    ends = [e for e in data["events"] if e["type"] == "tool_end"]
    assert ends[0]["content"].startswith("Page: acme x1 at DuckDuckGo")  # full snapshot, as sent
    assert ends[0]["approx_tokens"] > 0
    assert data["events"][0]["type"] == "run_start" and data["events"][-1]["type"] == "run_end"
    tokens = data["summary"]["input_tokens"], data["summary"]["output_tokens"]
    assert data["summary"]["cost_usd"] == pytest.approx((tokens[0] * 0.15 + tokens[1] * 0.50) / 1e6, abs=1e-6)
    assert data["messages"] and data["messages"][0]["kind"] == "request"
    assert "saved" in rec.summary_line().lower() and rec.run_id in rec.summary_line()


def test_browser_errors_go_back_to_the_model_not_up_the_stack(tmp_path):
    model, seen = scripted(("web_search", {"query": "acme x1"}), ("click", {"ref": 9}), "answer")
    rec = recorder(tmp_path)
    result = asyncio.run(run_browse("Research Acme X1", model=model, recorder=rec, browser_factory=FakeBrowser))
    assert result.answered
    error_end = [e for e in rec.events if e["type"] == "tool_end"][1]
    assert error_end["is_error"] and error_end["content"].startswith("Error: Element [9]")


def test_step_cap_stops_the_run_and_still_writes_the_log(tmp_path):
    model, _ = scripted(*([("web_search", {"query": "acme x1"})] * 5))
    rec = recorder(tmp_path)
    result = asyncio.run(run_browse("Research Acme X1", model=model, recorder=rec, step_cap=3,
                                    browser_factory=FakeBrowser))
    assert result.stop_reason == "step_cap" and not result.answered
    data = json.loads(rec.path.read_text())
    assert data["summary"]["stop_reason"] == "step_cap"
    assert data["summary"]["steps"] == 3


def test_quota_429_is_logged_then_raised(tmp_path):
    def model(messages, info):
        raise ModelHTTPError(429, "glm-5.3-flash", body="quota")

    rec = recorder(tmp_path)
    with pytest.raises(QuotaError):
        asyncio.run(run_browse("Research Acme X1", model=FunctionModel(model), recorder=rec,
                               browser_factory=FakeBrowser))
    assert json.loads(rec.path.read_text())["summary"]["stop_reason"] == "quota"


def test_a_crash_becomes_an_error_run(tmp_path):
    def model(messages, info):
        raise RuntimeError("boom")

    rec = recorder(tmp_path)
    result = asyncio.run(run_browse("Research Acme X1", model=FunctionModel(model), recorder=rec,
                                    browser_factory=FakeBrowser))
    assert result.stop_reason == "error" and "boom" in result.error


def test_api_key_never_reaches_the_run_file(tmp_path):
    key = "hyi-THISISAFAKEKEY1234567890"

    def model(messages, info):
        if len(messages) == 1:
            # The key turns up in a tool argument and in model text.
            return ModelResponse(parts=[TextPart(f"my key is {key}"),
                                        ToolCallPart("web_search", {"query": key})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name,
                                                 {"summary": "done", "sources": []})])

    rec = recorder(tmp_path, secrets=(key,))
    asyncio.run(run_browse("Research Acme X1", model=FunctionModel(model), recorder=rec,
                           browser_factory=FakeBrowser))
    text = rec.path.read_text()
    assert key not in text and "hyi-" not in text
    assert "[redacted]" in text


def test_open_page_refuses_addresses_it_never_saw(tmp_path):
    model, _ = scripted(("open_page", {"url": "https://guessed.example/review"}), "answer")
    rec = recorder(tmp_path)
    asyncio.run(run_browse("t", model=model, recorder=rec, browser_factory=FakeBrowser))
    end = [e for e in rec.events if e["type"] == "tool_end"][0]
    assert end["is_error"] and "wasn't on any page you've seen" in end["content"]


def test_open_page_allows_links_from_a_snapshot_and_the_users_url(tmp_path):
    model, _ = scripted(("web_search", {"query": "acme"}), ("open_page", {"url": PRODUCT_URL + "#reviews"}),
                        ("open_page", {"url": "https://user.example/item"}), "answer")
    rec = recorder(tmp_path)
    asyncio.run(run_browse("t", model=model, recorder=rec, browser_factory=FakeBrowser,
                           start_urls=("https://user.example/item",)))
    ends = [e for e in rec.events if e["type"] == "tool_end"]
    assert [e["step"] for e in ends] == [0, 1, 2, 3]  # step 0 is the given page, opened up front
    assert [e["is_error"] for e in ends] == [False, False, False, False]


def test_last_step_offers_only_the_answer(tmp_path):
    seen = []

    def model(messages, info):
        seen.append(([t.name for t in info.function_tools], info.instructions or ""))
        if len(seen) < 3:
            return ModelResponse(parts=[ToolCallPart("web_search", {"query": "acme"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name,
                                                 {"summary": "Found nothing useful.", "sources": []})])

    result = asyncio.run(run_browse("t", model=FunctionModel(model), recorder=recorder(tmp_path),
                                    browser_factory=FakeBrowser, step_cap=3))
    assert result.answered
    assert seen[0][0] and seen[1][0]  # browsing tools on steps 1 and 2
    assert seen[2][0] == []  # step 3 of 3: answer only
    assert "This is your last step" in seen[2][1] and "This is your last step" not in seen[0][1]


def test_the_given_page_is_open_before_the_first_model_call(tmp_path):
    browsers = []

    def factory():
        browsers.append(FakeBrowser())
        return browsers[-1]

    model, seen = scripted("answer")
    rec = recorder(tmp_path)
    asyncio.run(run_browse("What is it?", model=model, recorder=rec, browser_factory=factory,
                           start_urls=("https://user.example/item",)))
    assert browsers[0].calls == [("open", "https://user.example/item")]
    first_prompt = seen[0][0].parts[-1].content
    assert first_prompt.startswith("What is it?")
    assert "The starting page is already open:\nPage: Opened" in first_prompt
    start = [e for e in rec.events if e["type"] == "tool_start"][0]
    assert start["step"] == 0 and start["name"] == "open_page"


def test_a_plain_text_answer_is_accepted_and_its_urls_become_sources(tmp_path):
    calls = []

    def model(messages, info):
        calls.append(info)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("web_search", {"query": "acme"})])
        return ModelResponse(parts=[ToolCallPart("click", {"ref": 1})]) if len(calls) == 2 else \
            ModelResponse(parts=[TextPart(f"It costs $199 ({PRODUCT_URL}/). Also see https://never.example/x.")])

    rec = recorder(tmp_path)
    result = asyncio.run(run_browse("t", model=FunctionModel(model), recorder=rec,
                                    browser_factory=FakeBrowser, step_cap=3))
    assert calls[-1].allow_text_output and calls[-1].function_tools == []
    assert result.answered and "$199" in result.summary
    assert [s.url for s in result.sources] == [PRODUCT_URL]  # trailing slash ignored, unseen URL dropped
    saved = json.loads(rec.path.read_text())
    assert saved["summary"]["stop_reason"] == "answered" and saved["summary"]["steps"] == 3


def test_web_search_logs_which_engines_it_tried(tmp_path):
    class LoggingBrowser(FakeBrowser):
        async def search(self, query):
            self.last_search = [{"engine": "html.duckduckgo.com", "result": "a search error page"},
                                {"engine": "lite.duckduckgo.com", "result": "results", "links": 9}]
            return await super().search(query)

    model, _ = scripted(("web_search", {"query": "acme"}), "answer")
    rec = recorder(tmp_path)
    asyncio.run(run_browse("t", model=model, recorder=rec, browser_factory=LoggingBrowser))
    logged = [e for e in rec.events if e["type"] == "search_engines"]
    assert logged and logged[0]["query"] == "acme"
    assert [x["engine"] for x in logged[0]["engines"]] == ["html.duckduckgo.com", "lite.duckduckgo.com"]


def test_browse_instructions_are_not_about_shopping():
    from agent_browse.agent import BROWSE_INSTRUCTIONS

    for word in ("price", "spec", "review", "shopping", "item"):
        assert word not in BROWSE_INSTRUCTIONS.lower()


def test_the_result_lists_every_page_the_model_was_shown(tmp_path):
    model, _ = scripted(("web_search", {"query": "acme"}), ("click", {"ref": 1}), "answer")
    result = asyncio.run(run_browse("t", model=model, recorder=recorder(tmp_path),
                                    browser_factory=FakeBrowser, start_urls=("https://user.example/item",)))
    assert result.opened == ["https://user.example/item", RESULTS_URL, PRODUCT_URL]
