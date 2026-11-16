"""Runtime configuration must be isolated and unpaid-by-default."""

import pytest

from runtime.launch import configuration


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for key in ("SENTINEL_MCP_ENABLE", "SENTINEL_RESEARCH_APPROVED",
                "SENTINEL_MCP_URL", "SENTINEL_MODEL_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SENTINEL_LLM_URL", "http://local-fixture:4000/v1")


def test_only_explicit_local_model_and_keyless_random_search():
    config = configuration()
    assert set(config["providers"]) == {"sentinel-local"}
    models = config["providers"]["sentinel-local"]["models"]
    assert set(models) == {"deepseek-v4.1-flash-mistral", "qwen3.8-27b",
                           "qwen3.8-27b-abliterated", "bolt"}
    assert config["model"] == "sentinel-local/deepseek-v4.1-flash-mistral"
    # Thinking effort is the variant; each route's real server vocabulary is
    # pinned (the Mistral route rejects "medium", llama-server takes xhigh).
    assert [v["id"] for v in models["deepseek-v4.1-flash-mistral"]["variants"]] == [
        "none", "low", "high", "xhigh", "max"]
    assert [v["id"] for v in models["qwen3.8-27b"]["variants"]] == [
        "low", "medium", "high", "xhigh"]
    assert [v["id"] for v in models["bolt"]["variants"]] == ["think", "none"]
    assert models["bolt"]["variants"][1]["body"] == {
        "chat_template_kwargs": {"enable_thinking": False}}
    assert models["bolt"]["variants"][0]["body"] == {
        "chat_template_kwargs": {"enable_thinking": True}}
    assert "mcp" not in config
    assert config["websearch"] == {"provider": "random"}
    assert {p["resource"] for p in config["policies"]
            if p["action"] == "websearch.use" and p["effect"] == "allow"} == {
                "exa", "tavily", "tinyfish"}
    assert config["compaction"]["auto"] is False
    # Both agents expose the same read-only web tools on every turn.
    for agent in ("trade-chat", "trade-research"):
        assert config["agents"][agent]["permissions"] == [
            {"action": "*", "resource": "*", "effect": "deny"},
            {"action": "websearch", "resource": "*", "effect": "allow"},
            {"action": "webfetch", "resource": "*", "effect": "allow"},
        ]


def test_custom_aliases_are_registered_but_paid_routes_stay_blocked(monkeypatch):
    monkeypatch.setenv("SENTINEL_MODEL_ID", "fixture-model")
    config = configuration()
    assert "fixture-model" in config["providers"]["sentinel-local"]["models"]
    # An approved alias is registered even when it is not the default.
    assert "bolt" in config["providers"]["sentinel-local"]["models"]
    monkeypatch.setenv("SENTINEL_MODEL_ID", "glm-5.3-flash-mistral")
    with pytest.raises(ValueError, match="approved local model"):
        configuration()


def test_old_mcp_environment_cannot_enable_mcp(monkeypatch):
    monkeypatch.setenv("SENTINEL_MCP_ENABLE", "1")
    monkeypatch.setenv("SENTINEL_MCP_URL", "http://fixture/mcp")
    monkeypatch.setenv("SENTINEL_RESEARCH_APPROVED", "1")
    assert "mcp" not in configuration()


def test_expensive_model_not_available_by_accident(monkeypatch):
    monkeypatch.setenv("SENTINEL_MODEL_ID", "expensive-mistral-route")
    with pytest.raises(ValueError, match="approved local model"):
        configuration()


def test_launcher_does_not_forward_search_keys_or_developer_home(monkeypatch, tmp_path):
    from runtime import launch

    monkeypatch.setenv("SENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("SENTINEL_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("OPENCODE_SERVER_PASSWORD", "fixture-password")
    for name in ("EXA_API_KEY", "TAVILY_API_KEY", "TINYFISH_API_KEY",
                 "FIRECRAWL_API_KEY", "PARALLEL_API_KEY"):
        monkeypatch.setenv(name, "must-not-forward")
    captured = {}
    monkeypatch.setattr(launch.os, "chdir", lambda path: None)
    monkeypatch.setattr(launch.os, "umask", lambda mask: None)
    monkeypatch.setattr(launch.os, "execve", lambda binary, args, env: captured.update(
        args=args, env=env))
    launch.main()
    assert all(not name.endswith("_API_KEY") or name == "SENTINEL_LLM_API_KEY"
               for name in captured["env"])
    assert captured["env"]["HOME"] == str(tmp_path / "state" / "home")
    assert captured["args"][-1] == "4097"
