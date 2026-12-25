"""``read_competition``: Jack reads a Kaggle competition's public pages into a brief.

The browsing itself lives in ``packages/agent-browse`` (a Playwright browser and
a step-capped Pydantic AI loop on GPT-6). This tool is the thin BaseAgent layer:
it checks the link, shows the loop's steps as progress lines under the call,
returns the brief as Markdown, and keeps the brief's fields in the agent's state
so the next ``delegate`` can pass them on word for word.

Each run writes its own trajectory to ``runs/browse/<date>/`` (beside the chat
logs), which ``python -m agent_browse.traj`` reports on and
``python -m agent_browse.push_runs`` pushes for review.
"""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

from baseagent.core.tools import ToolContext, ToolError, ToolResult, tool

KAGGLE_HOSTS = {"kaggle.com", "www.kaggle.com"}
READ_TIMEOUT = 300  # seconds: a brief takes about a minute; the loop is capped at its step limit


def competition_url(url: str) -> str:
    """The link, if it is a public Kaggle competition page; otherwise a ToolError."""
    url = url.strip()
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.split("/") if p]
    if parsed.scheme != "https" or host not in KAGGLE_HOSTS or not parts or parts[0] not in {"competitions", "c"}:
        raise ToolError("read_competition takes a Kaggle competition link, e.g. "
                        "https://www.kaggle.com/competitions/titanic")
    if len(parts) < 2:
        raise ToolError("That's Kaggle's competition list; give one competition's link.")
    return url


@tool(timeout=READ_TIMEOUT)
async def read_competition(url: str, ctx: ToolContext) -> ToolResult:
    """Read a Kaggle competition's public pages (Overview, Data, Rules) in a browser and return
    a brief: what to predict, the metric, the data files, the submission format and key rules.
    Use it before delegating work on a Kaggle competition, and pass the brief on.

    Args:
        url: the competition link the user gave, e.g. https://www.kaggle.com/competitions/titanic
    """
    url = competition_url(url)
    try:
        from agent_browse.bench import step_cap_from_env
        from agent_browse.kaggle import read_competition as read
        from agent_browse.models import PRICE_SOURCE, BrowseModel, ModelError
    except ImportError as exc:  # pragma: no cover - the package is a workspace dependency
        raise ToolError(f"Browsing isn't installed ({exc}). Run `uv sync`.") from exc
    try:
        model = BrowseModel.from_env()
    except ModelError as exc:
        raise ToolError(str(exc)) from exc

    pending: list[asyncio.Task] = []

    def progress(text: str) -> None:  # the loop reports synchronously; the UI wants awaits
        pending.append(asyncio.ensure_future(ctx.progress(text)))

    try:
        result, recorder = await read(url, client=model, step_cap=step_cap_from_env(),
                                      price_source=PRICE_SOURCE, progress=progress)
    finally:
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    if not result.answered:
        raise ToolError(f"Reading {url} stopped ({result.stop_reason}): {result.error or 'no answer'}. "
                        f"The run log is {recorder.path}.")
    briefs = ctx.state.setdefault("kaggle_briefs", {})
    briefs[url] = result.data or {"summary": result.summary}
    lines = [result.summary, ""]
    if result.data is None:
        lines.append("(The browser answered in plain text, so these aren't the brief's fixed fields.)")
    if result.sources:
        lines.append("Pages read: " + ", ".join(s.url for s in result.sources))
    lines.append(f"Run log: {recorder.path} ({recorder.summary_line()})")
    return ToolResult(content="\n".join(lines).strip())
