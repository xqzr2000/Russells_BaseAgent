"""The browsing model: GPT-6 only, from the same settings as the chat room."""

import pytest

from agent_browse.models import DEFAULT_MODEL, BrowseModel, ModelError


def test_defaults_to_gpt6_luna_with_its_price(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("BROWSE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    model = BrowseModel.from_env()
    assert model.model == DEFAULT_MODEL == "gpt-6-luna"
    assert model.prices() == (0.10, 0.50)
    assert model.pydantic_settings() is None


def test_browse_model_wins_over_the_chat_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    monkeypatch.setenv("BROWSE_MODEL", "gpt-6.2-sol")
    monkeypatch.setenv("BROWSE_REASONING_EFFORT", "low")
    model = BrowseModel.from_env()
    assert model.model == "gpt-6.2-sol"
    assert model.pydantic_settings() == {"openai_reasoning_effort": "low"}
    assert model.pydantic_model().model_name == "gpt-6.2-sol"


def test_other_models_and_a_missing_key_are_refused(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelError, match="OPENAI_API_KEY"):
        BrowseModel.from_env()
    with pytest.raises(ModelError, match="isn't available"):
        BrowseModel(model="glm-5.3-flash", api_key="k")


def test_a_model_without_a_price_costs_nothing_rather_than_guessing():
    assert BrowseModel(model="gpt-6.2-astra", api_key="k").prices() == (0.0, 0.0)
