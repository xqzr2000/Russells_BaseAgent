"""Agentic browsing for BaseAgent: a Playwright browser, a Pydantic AI loop, and run logs.

Moved from the Shopper (xqzr2000/Vibe_Coded_Shopper), where it was built and
benchmarked. ``core`` is plain Python on Playwright; ``agent`` is the
step-capped Pydantic AI loop; ``kaggle`` reads a competition or a
dataset page into a brief; ``bench`` grades the loop on fixed public pages.
"""

import os

# Pydantic AI prints a startup banner and checks for updates daily, both in the
# middle of a chat. The run logs cover what the banner offers. Set before
# Pydantic AI is imported or run; an explicit setting in the environment wins.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from agent_browse.core import (  # noqa: E402
    Browser,
    BrowserError,
    Element,
    PageSnapshot,
    public_url_guard,
)

__all__ = ["Browser", "BrowserError", "Element", "PageSnapshot", "public_url_guard"]
