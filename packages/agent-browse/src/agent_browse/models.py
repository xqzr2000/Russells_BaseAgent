"""The model the browsing loop runs on: one of BaseAgent's GPT-6 models, through Pydantic AI.

BaseAgent uses only three GPT-6 models (its rule since 2026-11-30), so this
refuses any other name. It reads the same settings as the chat room:

- ``OPENAI_API_KEY`` (required) and ``OPENAI_BASE_URL`` (optional)
- ``BROWSE_MODEL``, else ``OPENAI_MODEL``, else ``gpt-6-luna``
- ``BROWSE_REASONING_EFFORT`` (optional, passed through as the Responses API's effort)

Prices come from BaseAgent's ``evals/pricing.py`` (copied here so the package
stands alone); a model without a price logs a cost of 0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

GPT6_MODELS = ("gpt-6-luna", "gpt-6.2-sol", "gpt-6.2-astra")
DEFAULT_MODEL = "gpt-6-luna"

# USD per 1M tokens (input, output), as in BaseAgent's evals/pricing.py.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.2-sol": (2.00, 10.00),
}
PRICE_SOURCE = "BaseAgent evals/pricing.py (OpenAI list prices)"


class ModelError(RuntimeError):
    """The model can't be set up: no key, or a model BaseAgent doesn't use."""


@dataclass(frozen=True)
class Provider:
    name: str = "openai"
    label: str = "OpenAI"
    quota_notice: str = "OpenAI refused the call (HTTP 429): the quota or rate limit is spent."


@dataclass
class BrowseModel:
    """What the bench, the Kaggle brief and Jack's tool need to start a browsing run."""

    model: str = DEFAULT_MODEL
    api_key: str = ""
    base_url: str | None = None
    reasoning_effort: str | None = None
    provider: Provider = Provider()

    def __post_init__(self) -> None:
        if self.model not in GPT6_MODELS:
            raise ModelError(f"`{self.model}` isn't available: browsing uses only "
                             f"{', '.join(GPT6_MODELS)}.")

    @classmethod
    def from_env(cls) -> "BrowseModel":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise ModelError("OPENAI_API_KEY is not set. Add it as a Codespaces secret or in .env.")
        model = os.getenv("BROWSE_MODEL") or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        return cls(model=model, api_key=key, base_url=os.getenv("OPENAI_BASE_URL") or None,
                   reasoning_effort=os.getenv("BROWSE_REASONING_EFFORT") or None)

    def pydantic_model(self) -> Any:
        from pydantic_ai.models.openai import OpenAIResponsesModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIResponsesModel(
            self.model, provider=OpenAIProvider(base_url=self.base_url, api_key=self.api_key))

    def pydantic_settings(self) -> dict[str, object] | None:
        if self.reasoning_effort:
            return {"openai_reasoning_effort": self.reasoning_effort}
        return None

    def prices(self) -> tuple[float, float]:
        return PRICES.get(self.model, (0.0, 0.0))
