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
    assert set(models) == {"deepseek-v4.1-flash", "qwen3.8-27b",
                           "qwen3.8-27b-abliterated", "qwen3.8-flash-next",
                           "qwen4-35b", "bolt"}
    assert config["model"] == "sentinel-local/deepseek-v4.1-flash"
    # Thinking effort is the variant; each route's real server vocabulary is
    # pinned (the OpenCode Go route vocabulary — probe-verified 2026-11-28;
    # llama-server takes xhigh).
    assert [v["id"] for v in models["deepseek-v4.1-flash"]["variants"]] == [
        "none", "low", "medium", "high", "xhigh", "max"]
    assert [v["id"] for v in models["qwen3.8-27b"]["variants"]] == [
        "low", "medium", "high", "xhigh"]
    assert [v["id"] for v in models["qwen3.8-flash-next"]["variants"]] == [
        "low", "medium", "high", "xhigh"]
    # The Strata qwen4 route has no #medium and #none turns reasoning off
    # (mirrors the authoritative top-level opencode.json).
    assert [v["id"] for v in models["qwen4-35b"]["variants"]] == [
        "none", "low", "high", "xhigh"]
    assert models["qwen4-35b"]["variants"][0]["settings"] == {
        "reasoningEffort": "off"}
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


def test_explicit_unapproved_alias_is_registered_alongside_the_approved_set(monkeypatch):
    # Spend control is the gateway key's server-side model restriction: an
    # explicit unapproved alias registers, it is not rejected here.
    monkeypatch.setenv("SENTINEL_MODEL_ID", "glm-5.3-flash")
    config = configuration()
    models = config["providers"]["sentinel-local"]["models"]
    assert set(models) == {"deepseek-v4.1-flash", "qwen3.8-27b",
                           "qwen3.8-27b-abliterated", "qwen3.8-flash-next",
                           "qwen4-35b", "bolt", "glm-5.3-flash"}
    assert config["model"] == "sentinel-local/glm-5.3-flash"


def test_old_mcp_environment_cannot_enable_mcp(monkeypatch):
    monkeypatch.setenv("SENTINEL_MCP_ENABLE", "1")
    monkeypatch.setenv("SENTINEL_MCP_URL", "http://fixture/mcp")
    monkeypatch.setenv("SENTINEL_RESEARCH_APPROVED", "1")
    assert "mcp" not in configuration()


def test_launcher_does_not_forward_search_keys_or_developer_home(monkeypatch, tmp_path):
    from runtime import launch

    monkeypatch.setenv("SENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("SENTINEL_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("OPENCODE_SERVER_PASSWORD", "fixture-password")
    # The production key path: the gateway key is read from a dedicated
    # file (a read-only mount), never a value in env files — and the file
    # wins over any ambient SENTINEL_LLM_API_KEY.
    key_file = tmp_path / "gateway-key"
    key_file.write_text("fixture-key-not-paid\n")
    monkeypatch.setenv("SENTINEL_LLM_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("SENTINEL_LLM_API_KEY", "env-loses-to-file")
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
    assert captured["env"]["SENTINEL_LLM_API_KEY"] == "fixture-key-not-paid"
    assert "SENTINEL_LLM_API_KEY_FILE" not in captured["env"]
    assert captured["env"]["HOME"] == str(tmp_path / "state" / "home")
    assert captured["args"][-1] == "4097"


def test_launcher_fails_closed_without_gateway_key(monkeypatch, tmp_path):
    from runtime import launch

    monkeypatch.setenv("SENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("SENTINEL_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("OPENCODE_SERVER_PASSWORD", "fixture-password")
    monkeypatch.delenv("SENTINEL_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SENTINEL_LLM_API_KEY_FILE", raising=False)
    with pytest.raises(ValueError, match="Gateway API key is required"):
        launch.main()
