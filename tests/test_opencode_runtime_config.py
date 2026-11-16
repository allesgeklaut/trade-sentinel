"""Runtime configuration must be isolated and unpaid-by-default."""

import pytest

from runtime.launch import configuration


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for key in ("SENTINEL_MCP_ENABLE", "SENTINEL_RESEARCH_APPROVED",
                "SENTINEL_MCP_URL", "SENTINEL_MODEL_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SENTINEL_LLM_URL", "http://local-fixture:4000/v1")


def test_only_explicit_local_provider_and_no_default_research():
    config = configuration()
    assert set(config["providers"]) == {"sentinel-local"}
    assert set(config["providers"]["sentinel-local"]["models"]) == {"qwen3.8-27b"}
    assert "mcp" not in config
    assert config["compaction"]["auto"] is False
    assert config["agents"]["trade-chat"]["permissions"] == [
        {"action": "*", "resource": "*", "effect": "deny"}]


def test_connecting_search_requires_separate_approval(monkeypatch):
    monkeypatch.setenv("SENTINEL_MCP_ENABLE", "1")
    monkeypatch.setenv("SENTINEL_MCP_URL", "http://fixture/mcp")
    with pytest.raises(ValueError, match="explicit approval"):
        configuration()
    monkeypatch.setenv("SENTINEL_RESEARCH_APPROVED", "1")
    assert configuration()["mcp"]["servers"]["searxng"]["url"] == "http://fixture/mcp"


def test_expensive_model_not_available_by_accident(monkeypatch):
    monkeypatch.setenv("SENTINEL_MODEL_ID", "expensive-mistral-route")
    with pytest.raises(ValueError, match="approved local model"):
        configuration()
