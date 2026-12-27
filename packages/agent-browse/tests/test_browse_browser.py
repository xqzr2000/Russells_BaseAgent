"""Browser tests on local HTML pages. They need Chromium from `playwright install chromium`.

Without it they are skipped, unless BROWSE_REQUIRE_BROWSER=1 (set in CI), so a
missing browser can't silently pass the suite there.
"""

import asyncio
import functools
import http.server
import os
import threading
from pathlib import Path
from urllib.parse import urlparse

import pytest

from agent_browse.core import Browser, BrowserError

FIXTURES = Path(__file__).parent / "fixtures"


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            p.chromium.launch().close()
        return True
    except Exception:
        return False


if not _chromium_available():
    if os.getenv("BROWSE_REQUIRE_BROWSER") == "1":
        raise RuntimeError("BROWSE_REQUIRE_BROWSER=1 but Chromium could not start.")
    pytest.skip("Chromium is not installed (run: python -m playwright install chromium)", allow_module_level=True)


@pytest.fixture(scope="module")
def site():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(FIXTURES))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _local_only(base):
    """Allow the fixture server, refuse everything else (like the real guard would)."""
    origin = urlparse(base).netloc

    def guard(url):
        if urlparse(url).netloc != origin:
            raise BrowserError(f"Blocked in tests: {url}")

    return guard


def run(coro):
    return asyncio.run(coro)


def test_open_lists_visible_elements_without_secrets(site):
    async def go():
        async with Browser(url_guard=_local_only(site)) as b:
            return await b.open(f"{site}/product.html")

    snap = run(go())
    text = snap.render()
    assert snap.title == "Acme Headphones X1 | Example Store"
    assert "Price: $199." in snap.text
    assert "Search the store" in text
    assert '"Read 120 reviews"' in text
    assert '"Email"' in text
    assert "(disabled)" in text
    assert "Password" not in text and "secret" not in text
    assert "Hidden link" not in text
    assert text.count('link "Home"') == 1  # the text link and the logo link repeat each other


def test_click_follows_a_link_and_renumbers(site):
    async def go():
        async with Browser(url_guard=_local_only(site)) as b:
            snap = await b.open(f"{site}/product.html")
            ref = next(e.ref for e in snap.elements if e.name == "Read 120 reviews")
            after = await b.click(ref)
            with pytest.raises(BrowserError, match="latest snapshot"):
                await b.click(ref + 50)
            return after

    after = run(go())
    assert after.title.startswith("Reviews")
    assert "quiet on flights" in after.text


def test_guard_blocks_links_and_typed_urls(site):
    async def go():
        async with Browser(url_guard=_local_only(site)) as b:
            snap = await b.open(f"{site}/product.html")
            ref = next(e.ref for e in snap.elements if e.name == "Internal link")
            with pytest.raises(BrowserError, match="Blocked"):
                await b.click(ref)
            with pytest.raises(BrowserError, match="Blocked"):
                await b.open("https://example.com/")

    run(go())


def test_default_guard_refuses_localhost(site):
    async def go():
        async with Browser() as b:
            with pytest.raises(BrowserError, match="not allowed"):
                await b.open(f"{site}/product.html")

    run(go())


def test_search_box_can_be_submitted_but_other_fields_cannot(site):
    async def go():
        async with Browser(url_guard=_local_only(site)) as b:
            snap = await b.open(f"{site}/product.html")
            search = next(e for e in snap.elements if e.is_search)
            email = next(e for e in snap.elements if e.name == "Email")
            with pytest.raises(BrowserError, match="Only search fields"):
                await b.fill(email.ref, "me@example.com", submit=True)
            return await b.fill(search.ref, "headphones", submit=True)

    after = run(go())
    assert after.title.startswith("Search")
    assert "You searched for headphones" in after.text


def test_search_uses_the_configured_search_url(site):
    async def go():
        async with Browser(url_guard=_local_only(site), search_url=f"{site}/search.html?q={{query}}") as b:
            return await b.search("noise   cancelling")

    snap = run(go())
    assert "You searched for noise cancelling" in snap.text
    assert result_links(snap) == 3


def result_links(snap):
    return sum(1 for e in snap.elements if e.href and ".example/" in e.href)


def test_search_raises_when_no_engine_has_results(site):
    from agent_browse.core import BrowserError

    async def go():
        async with Browser(url_guard=_local_only(site),
                           search_urls=(f"{site}/product.html?q={{query}}",)) as b:
            try:
                await b.search("acme")
            except BrowserError as exc:
                return str(exc), b.last_search
        return "", []

    message, tried = run(go())
    assert "No search engine returned results" in message
    assert tried[0]["result"] == "no results"


def test_loop_drives_the_real_browser(site, tmp_path):
    """The Pydantic AI loop on real Chromium, with a scripted model: given page, click, answer."""
    import json

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from agent_browse.agent import run_browse
    from agent_browse.runlog import RunRecorder

    def model(messages, info):
        calls = sum(1 for m in messages if getattr(m, "kind", "") == "response")
        if calls == 0:  # the given product page is already in the first prompt
            text = messages[0].parts[-1].content
            ref = next(line.split("]")[0].strip("[") for line in text.splitlines() if "Read 120 reviews" in line)
            return ModelResponse(parts=[ToolCallPart("click", {"ref": int(ref)})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "summary": "Reviewers find it quiet on flights.", "sources": [f"{site}/reviews.html"]})])

    rec = RunRecorder(task="Research Acme X1", runs_dir=tmp_path)
    result = run(run_browse("Research Acme X1", model=FunctionModel(model), recorder=rec,
                            browser_factory=lambda: Browser(url_guard=_local_only(site)),
                            start_urls=(f"{site}/product.html",)))
    assert result.answered, result.error
    assert [s.url for s in result.sources] == [f"{site}/reviews.html"]
    data = json.loads(rec.path.read_text())
    assert [e["name"] for e in data["events"] if e["type"] == "tool_start"] == ["open_page", "click"]


def test_open_waits_for_a_page_that_builds_itself(site):
    async def go():
        async with Browser(url_guard=_local_only(site)) as b:
            return await b.open(f"{site}/late.html")

    snap = run(go())
    assert "Evaluation: submissions are scored on accuracy." in snap.text
    assert any(e.name == "Data" for e in snap.elements)


def test_a_tab_click_returns_the_new_tab_not_the_old_one(site):
    async def go():
        async with Browser(url_guard=_local_only(site)) as b:
            first = await b.open(f"{site}/tabs.html")
            ref = next(e.ref for e in first.elements if e.name == "Data")
            return await b.click(ref)

    snap = run(go())
    assert snap.url.endswith("tabs.html?tab=data")
    assert "Data: 3 files, 93.08 kB in total." in snap.text
    assert "Overview: predict" not in snap.text
