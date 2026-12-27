"""Browser core: a small, token-aware Playwright wrapper for an agent loop.

The model never sees raw HTML. Each action returns a ``PageSnapshot``: the
page title and URL, a numbered list of the visible links, buttons and fields
(capped), and the page's main text (capped). The agent acts on an element by
its number (``ref``). Numbers are reassigned on every snapshot, so a ref from
an older snapshot is refused rather than clicking the wrong thing.

This module imports nothing from the rest of BaseAgent on purpose: it is
meant to move to BaseAgent's ``packages/`` as one folder.

Safety rules kept here, not in prompts:

* Every main-frame navigation (typed URL, clicked link, redirect) goes through
  ``url_guard``. The default refuses anything but public http(s) addresses.
* Password fields are never listed and never filled.
* ``fill(..., submit=True)`` only presses Enter in a search field. Other forms
  are not submitted: the agent browses public pages, signed out.
* Each ``Browser`` uses a fresh browser context with no saved cookies.
"""

from __future__ import annotations

import asyncio
import dataclasses
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus, urlparse

SEARCH_URL = "https://html.duckduckgo.com/html/?q={query}"
# Tried in order until one returns real results; search engines often block
# headless browsers on cloud machines, so one failing is normal.
SEARCH_URLS = (
    SEARCH_URL,
    "https://lite.duckduckgo.com/lite/?q={query}",
    "https://www.bing.com/search?q={query}",
)
DEFAULT_SETTLE_SECONDS = 8.0
SETTLE_POLL_SECONDS = 0.4
NETWORK_IDLE_SECONDS = 5.0
MIN_RESULT_LINKS = 3

# Signs that a page is a block, a bot check or a dead end, not content.
_BLOCK_MARKERS = (
    ("just a moment", "a Cloudflare bot check"),
    ("attention required", "a Cloudflare bot check"),
    ("verify you are human", "a bot check"),
    ("captcha", "a bot check"),
    ("access denied", "an access-denied page"),
    ("error getting results", "a search error page"),
    ("page not found", "a page-not-found error"),
    ("no articles found", "an empty page"),
    ("404", "a page-not-found error"),
    ("403", "an access-denied page"),
)
DEFAULT_MAX_ELEMENTS = 60
DEFAULT_MAX_TEXT_CHARS = 3_000
DEFAULT_TIMEOUT_MS = 15_000
MAX_NAME_CHARS = 80
REF_ATTR = "data-browse-ref"

UrlGuard = Callable[[str], None]


class BrowserError(RuntimeError):
    """A browsing problem the agent should see and can recover from."""


# --------------------------------------------------------------------- guard


def public_url_guard(url: str) -> None:
    """Raise ``BrowserError`` unless ``url`` is a public http(s) address."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise BrowserError(f"Only public http(s) URLs can be opened, not {url!r}.")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = socket.getaddrinfo(parsed.hostname, port)
    except (socket.gaierror, ValueError) as exc:
        raise BrowserError(f"Could not resolve host: {parsed.hostname}") from exc
    for entry in addresses:
        if not ipaddress.ip_address(entry[4][0]).is_global:
            raise BrowserError("Private, local, or reserved network addresses are not allowed.")


# ------------------------------------------------------------------ snapshot


@dataclass(frozen=True)
class Element:
    """One visible interactive element, as the model sees it."""

    ref: int
    role: str  # link, button, textbox, searchbox, checkbox, combobox, ...
    name: str
    href: str | None = None
    value: str | None = None
    is_search: bool = False
    disabled: bool = False

    def render(self) -> str:
        line = f"[{self.ref}] {self.role} {_quote(self.name)}"
        if self.value:
            line += f" = {_quote(self.value)}"
        if self.disabled:
            line += " (disabled)"
        if self.href:
            line += f" -> {self.href}"
        return line


@dataclass(frozen=True)
class PageSnapshot:
    url: str
    title: str
    elements: list[Element] = field(default_factory=list)
    total_elements: int = 0
    text: str = ""
    total_text_chars: int = 0
    status: int | None = None  # HTTP status of the last navigation, when known

    @property
    def is_blank(self) -> bool:
        """Nothing to read yet: no text and almost no elements (a page still building itself)."""
        return not self.text.strip() and self.total_elements <= 2

    @property
    def blocked_reason(self) -> str:
        """Why this page looks like a block or a dead end, or "" if it looks like content."""
        if self.status is not None and self.status >= 400:
            return f"HTTP {self.status}"
        head = f"{self.title} {self.text[:300]}".lower()
        for marker, reason in _BLOCK_MARKERS:
            if marker in head and (marker not in ("404", "403") or len(self.text) < 600):
                return reason
        return ""

    def render(self) -> str:
        """The exact text sent to the model."""
        lines = [f"Page: {self.title or '(no title)'}", f"URL: {self.url}"]
        if self.blocked_reason:
            lines.append(
                f"Note: this looks like {self.blocked_reason}, not the page's content. "
                "Don't retry it; pick another link or answer with what you have."
                if not self.blocked_reason.startswith("HTTP")
                else f"Note: the site answered {self.blocked_reason}. Don't retry it; "
                "pick another link or answer with what you have."
            )
        shown = len(self.elements)
        if self.total_elements > shown:
            lines.append(f"Elements (showing {shown} of {self.total_elements}):")
        else:
            lines.append(f"Elements ({shown}):")
        lines.extend(element.render() for element in self.elements)
        if not self.elements:
            lines.append("(none)")
        if self.total_text_chars > len(self.text):
            lines.append(f"Text (first {len(self.text)} of {self.total_text_chars} chars):")
        else:
            lines.append("Text:")
        lines.append(self.text or "(no visible text)")
        return "\n".join(lines)

    @property
    def approx_tokens(self) -> int:
        """Rough size of ``render()`` (4 characters per token) for run logs."""
        return max(1, len(self.render()) // 4)


def _quote(value: str) -> str:
    return '"' + value.replace('"', "'") + '"'


def clean_text(text: str, max_chars: int) -> tuple[str, int]:
    """Collapse whitespace and cut to ``max_chars``; return (text, full length)."""
    collapsed = " ".join(text.split())
    return collapsed[:max_chars], len(collapsed)


def build_snapshot(
    raw: dict[str, Any],
    *,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> PageSnapshot:
    """Turn the in-page scan (see ``_SCAN_JS``) into a capped ``PageSnapshot``.

    Pure Python, so the trimming rules are tested without a browser.
    """
    elements: list[Element] = []
    seen: set[tuple[str, str, str | None]] = set()
    raw_elements = raw.get("elements", [])
    for item in raw_elements:
        role = str(item.get("role") or "element")
        if role == "password":
            continue
        name = " ".join(str(item.get("name") or "").split())[:MAX_NAME_CHARS]
        href = item.get("href") or None
        if role == "link" and not name and not href:
            continue
        key = (role, name, href)
        if role == "link" and key in seen:
            continue  # the same link repeated (logo + title) costs tokens, adds nothing
        seen.add(key)
        if len(elements) < max_elements:
            elements.append(
                Element(
                    ref=int(item["ref"]),
                    role=role,
                    name=name or "(unnamed)",
                    href=href,
                    value=(" ".join(str(item["value"]).split())[:MAX_NAME_CHARS] or None)
                    if item.get("value")
                    else None,
                    is_search=bool(item.get("is_search")),
                    disabled=bool(item.get("disabled")),
                )
            )
    text, total_chars = clean_text(str(raw.get("text") or ""), max_text_chars)
    return PageSnapshot(
        url=str(raw.get("url") or ""),
        title=" ".join(str(raw.get("title") or "").split()),
        elements=elements,
        total_elements=len(seen),
        text=text,
        total_text_chars=total_chars,
    )


def has_results(snapshot: PageSnapshot) -> bool:
    """True if a search results page links out to at least a few other sites."""
    if snapshot.blocked_reason:
        return False
    own = urlparse(snapshot.url).netloc
    hosts = set()
    for element in snapshot.elements:
        if element.href:
            parsed = urlparse(element.href)
            # Result links are often redirects through the engine (/l/?uddg=, /ck/a?).
            if parsed.netloc and (parsed.netloc != own or "uddg=" in parsed.query or parsed.path.startswith("/ck/")):
                hosts.add(element.href)
    return len(hosts) >= MIN_RESULT_LINKS


# Runs in the page. Numbers every visible interactive element (clearing old
# numbers first) and returns what the model needs to pick one.
_SCAN_JS = """
(refAttr) => {
  document.querySelectorAll('[' + refAttr + ']').forEach(e => e.removeAttribute(refAttr));
  const selector = 'a[href], button, input, textarea, select, ' +
    '[role=button], [role=link], [role=searchbox], [role=textbox], [role=combobox], ' +
    '[role=checkbox], [role=tab], [role=menuitem]';
  const visible = (el) => {
    if (el.closest('[aria-hidden="true"]')) return false;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') return false;
    return el.getClientRects().length > 0;
  };
  const labelFor = (el) => {
    if (el.id) {
      const label = document.querySelector('label[for="' + CSS.escape(el.id) + '"]');
      if (label) return label.innerText;
    }
    const wrap = el.closest('label');
    return wrap ? wrap.innerText : '';
  };
  const nameOf = (el) => {
    const labelled = el.getAttribute('aria-labelledby');
    if (labelled) {
      const parts = labelled.split(/\\s+/).map(id => document.getElementById(id))
        .filter(Boolean).map(n => n.innerText);
      if (parts.length) return parts.join(' ');
    }
    const img = el.querySelector && el.querySelector('img[alt]');
    return el.getAttribute('aria-label') || el.innerText || labelFor(el) ||
      (img ? img.getAttribute('alt') : '') || el.getAttribute('placeholder') ||
      el.getAttribute('title') || el.getAttribute('name') ||
      ((el.type === 'submit' || el.type === 'button') ? el.value : '') || '';
  };
  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    const type = (el.getAttribute('type') || 'text').toLowerCase();
    if (type === 'password') return 'password';
    if (['submit', 'button', 'reset', 'image'].includes(type)) return 'button';
    if (type === 'checkbox' || type === 'radio') return type;
    if (type === 'search') return 'searchbox';
    if (type === 'hidden') return 'hidden';
    return 'textbox';
  };
  const isSearch = (el, role) => {
    if (role === 'searchbox') return true;
    if (role !== 'textbox') return false;
    if (el.closest('[role=search]')) return true;
    const hint = ((el.getAttribute('name') || '') + ' ' + (el.id || '') + ' ' +
      (el.getAttribute('placeholder') || '') + ' ' + (el.getAttribute('aria-label') || '')).toLowerCase();
    return /(^|\\W)(q|query|search)(\\W|$)/.test(hint) || hint.includes('search');
  };
  const out = [];
  let ref = 0;
  for (const el of document.querySelectorAll(selector)) {
    const role = roleOf(el);
    if (role === 'hidden' || !visible(el)) continue;
    ref += 1;
    el.setAttribute(refAttr, String(ref));
    const fieldLike = ['textbox', 'searchbox', 'combobox'].includes(role);
    out.push({
      ref,
      role,
      name: nameOf(el),
      href: role === 'link' && el.href ? el.href : null,
      value: fieldLike && role !== 'password' ? (el.value || '') : '',
      is_search: isSearch(el, role),
      disabled: !!el.disabled,
    });
  }
  const main = document.querySelector('main, [role=main], article') || document.body;
  return {
    url: location.href,
    title: document.title,
    elements: out,
    text: main ? main.innerText : '',
  };
}
"""


# ------------------------------------------------------------------- browser


class Browser:
    """One headless Chromium page for one agent run.

    Use it as an async context manager::

        async with Browser() as browser:
            snap = await browser.search("Sony WH-1000XM6")
            snap = await browser.click(3)
            print(snap.render())
    """

    def __init__(
        self,
        *,
        headless: bool = True,
        max_elements: int = DEFAULT_MAX_ELEMENTS,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        url_guard: UrlGuard = public_url_guard,
        search_url: str | None = None,
        search_urls: tuple[str, ...] = SEARCH_URLS,
        executable_path: str | None = None,
        settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    ) -> None:
        self.headless = headless
        # Pages that build themselves with JavaScript (Kaggle) are blank right after load:
        # wait up to this long for text to appear before handing the snapshot back.
        self.settle_seconds = settle_seconds
        self.max_elements = max_elements
        self.max_text_chars = max_text_chars
        self.timeout_ms = timeout_ms
        self.url_guard = url_guard
        # One search URL (tests, a fixed engine) or a list to try in order.
        self.search_urls = (search_url,) if search_url else tuple(search_urls)
        self.last_search: list[dict] = []  # which engines the last search tried, for the run log
        self.executable_path = executable_path
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._last: PageSnapshot | None = None
        self._blocked: str | None = None
        self._status: int | None = None
        # One page, one action at a time: a model that asks for two pages at once
        # would otherwise have the second navigation cancel the first.
        self._lock = asyncio.Lock()

    # -- lifecycle

    async def start(self) -> "Browser":
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless, executable_path=self.executable_path
        )
        self._context = await self._browser.new_context(accept_downloads=False)
        self._context.set_default_timeout(self.timeout_ms)
        await self._context.route("**/*", self._route)
        self._page = await self._context.new_page()
        return self

    async def close(self) -> None:
        for closer in (self._context, self._browser):
            if closer is not None:
                try:
                    await closer.close()
                except Exception:  # pragma: no cover - best effort on shutdown
                    pass
        if self._playwright is not None:
            await self._playwright.stop()
        self._playwright = self._browser = self._context = self._page = None

    async def __aenter__(self) -> "Browser":
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def _route(self, route: Any) -> None:
        request = route.request
        try:
            main_frame = request.is_navigation_request() and request.frame.parent_frame is None
        except Exception:  # a request with no frame (service worker): not a navigation
            main_frame = False
        if main_frame:
            try:
                self.url_guard(request.url)
            except BrowserError as exc:
                self._blocked = str(exc)
                await route.abort("blockedbyclient")
                return
        await route.continue_()

    @property
    def page(self) -> Any:
        if self._page is None:
            raise BrowserError("The browser is not started.")
        return self._page

    # -- actions the agent can take

    async def search(self, query: str) -> PageSnapshot:
        """Run a web search, trying each search engine until one returns results."""
        query = " ".join(query.split())
        if not query:
            raise BrowserError("The search query is empty.")
        async with self._lock:
            self.last_search = []
            for template in self.search_urls:
                url = template.format(query=quote_plus(query))
                engine = urlparse(url).netloc
                try:
                    snap = await self._open(url)
                except BrowserError as exc:
                    self.last_search.append({"engine": engine, "result": f"error: {exc}"[:200]})
                    continue
                if has_results(snap):
                    self.last_search.append({"engine": engine, "result": "results",
                                             "links": len(snap.elements)})
                    return snap
                self.last_search.append({"engine": engine,
                                         "result": snap.blocked_reason or "no results",
                                         "title": snap.title[:80]})
            tried = "; ".join(f"{t['engine']}: {t['result']}" for t in self.last_search)
            raise BrowserError(
                "No search engine returned results (" + tried + "). Searching doesn't work "
                "right now: use the page you were given or links you've seen, or answer."
            )

    async def open(self, url: str) -> PageSnapshot:
        """Open a public http(s) URL."""
        async with self._lock:
            return await self._open(url)

    async def _open(self, url: str) -> PageSnapshot:
        self.url_guard(url)

        async def go():
            response = await self.page.goto(url, wait_until="domcontentloaded")
            self._status = response.status if response is not None else None

        await self._navigate(go)
        return await self._settled_snapshot()

    async def snapshot(self) -> PageSnapshot:
        """Number the page's visible elements and return the trimmed view."""
        async with self._lock:
            return await self._snapshot()

    async def _snapshot(self) -> PageSnapshot:
        try:
            raw = await self.page.evaluate(_SCAN_JS, REF_ATTR)
        except Exception as exc:
            raise BrowserError(f"Could not read the page: {exc}") from exc
        self._last = dataclasses.replace(
            build_snapshot(raw, max_elements=self.max_elements, max_text_chars=self.max_text_chars),
            status=self._status,
        )
        return self._last

    async def _wait_network_idle(self, seconds: float) -> None:
        """Wait for the page's network to go quiet, but never longer than ``seconds``."""
        try:
            await self.page.wait_for_load_state("networkidle", timeout=int(seconds * 1000))
        except Exception:  # pages that never go quiet (analytics, sockets) just use the time
            pass

    async def _settled_snapshot(self, before: PageSnapshot | None = None) -> PageSnapshot:
        """Snapshot once the page has settled.

        Pages that build themselves with JavaScript (Kaggle) first show a cookie banner or
        nothing, and after a tab click the old tab's text can linger under the new URL. So:
        wait for the network to go quiet, then poll until two snapshots in a row match, the
        page isn't blank, and the text isn't the old page's text under a new URL. All of it
        within ``settle_seconds``.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settle_seconds
        await self._wait_network_idle(min(NETWORK_IDLE_SECONDS, self.settle_seconds))
        snap = await self._snapshot()
        while loop.time() < deadline:
            await asyncio.sleep(SETTLE_POLL_SECONDS)
            again = await self._snapshot()
            stale = (before is not None and again.url != before.url and again.text == before.text)
            if again.text == snap.text and again.total_elements == snap.total_elements \
                    and not again.is_blank and not stale:
                return again
            snap = again
        return snap

    async def click(self, ref: int) -> PageSnapshot:
        """Click an element by its number from the latest snapshot."""
        async with self._lock:
            element = self._element(ref)
            if element.disabled:
                raise BrowserError(f"Element [{ref}] is disabled.")
            if element.href and urlparse(element.href).scheme in {"http", "https"}:
                # Follow links in this page, never in a pop-up tab, and guard them first.
                return await self._open(element.href)
            locator = self.page.locator(f"[{REF_ATTR}='{ref}']")
            self._status = None
            before = self._last
            await self._navigate(lambda: locator.click())
            return await self._settled_snapshot(before)

    async def fill(self, ref: int, text: str, *, submit: bool = False) -> PageSnapshot:
        """Type into a field; ``submit`` presses Enter, for search fields only."""
        async with self._lock:
            return await self._fill(ref, text, submit=submit)

    async def _fill(self, ref: int, text: str, *, submit: bool) -> PageSnapshot:
        element = self._element(ref)
        if element.role not in {"textbox", "searchbox", "combobox"}:
            raise BrowserError(f"Element [{ref}] is a {element.role}, not a text field.")
        if submit and not element.is_search:
            raise BrowserError("Only search fields can be submitted; other forms stay unsent.")
        locator = self.page.locator(f"[{REF_ATTR}='{ref}']")
        try:
            await locator.fill(text)
        except Exception as exc:
            raise BrowserError(f"Could not type into [{ref}]: {exc}") from exc
        if submit:
            self._status = None
            await self._navigate(lambda: locator.press("Enter"))
            return await self._settled_snapshot()
        return await self._snapshot()

    # -- helpers

    def _element(self, ref: int) -> Element:
        if self._last is None:
            raise BrowserError("No page is open yet. Search or open a URL first.")
        for element in self._last.elements:
            if element.ref == ref:
                return element
        raise BrowserError(
            f"Element [{ref}] is not in the latest snapshot. Use a number from the newest page."
        )

    async def _navigate(self, action: Callable[[], Any]) -> None:
        self._blocked = None
        try:
            await action()
            await self.page.wait_for_load_state("domcontentloaded")
        except Exception as exc:
            if self._blocked:
                raise BrowserError(self._blocked) from exc
            raise BrowserError(f"The page did not load: {exc}") from exc
        if self._blocked:
            raise BrowserError(self._blocked)
