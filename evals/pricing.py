"""Model prices for the batch runners' spend caps and cost columns (DABStep, Spider).

USD per 1M tokens: (input, cached input, output). Output includes reasoning tokens.
GPT-6 Luna: OpenAI's list price as reported Sep-Nov 2026 (developers.openai.com pricing page).
GPT-6.2 Sol: the same page's Standard tier, checked 2026-12-16.
Add a model here, with its prices, before running it.
"""

from __future__ import annotations

PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
}


def cost_of(usage: dict, model: str) -> float:
    """USD for one question's usage. ``prompt_tokens`` includes the cached ones."""
    price_in, price_cached, price_out = PRICES[model]
    cached = usage.get("cached_tokens", 0)
    fresh = max(0, usage.get("prompt_tokens", 0) - cached)
    return (fresh * price_in + cached * price_cached + usage.get("completion_tokens", 0) * price_out) / 1e6
