"""Tests for the OpenCode-only LLM client (app.llm).

No network is used: the OpenCode adapter is replaced with fakes, and the
persisted-state file is redirected to a temp location.
"""

from __future__ import annotations

import json

import pytest

from app import llm


@pytest.fixture(autouse=True)
def llm_state_tmp(monkeypatch, tmp_path):
    """Point the state file at a temp path and clear any selection."""
    state_file = tmp_path / "llm_state.json"
    monkeypatch.setattr(llm, "_DEFAULT_STATE_FILE", state_file)
    return state_file


def _backends(*entries: dict) -> str:
    return json.dumps(list(entries))


def _opencode(name: str = "OpenCode", model: str = "sentinel-local/test#careful",
              **extra) -> dict:
    entry = {"name": name, "type": "opencode",
             "url": "http://trade-opencode:4096", "model": model}
    entry.update(extra)
    return entry


class TestConfiguredBackends:
    def test_opencode_entry_keys(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            _opencode(api_key="runtime-password",
                      api_key_file="/run/secrets/runtime-password",
                      reasoning_effort="High",
                      # removed entry fields are ignored, never surfaced
                      chat_template_kwargs={"enable_thinking": True},
                      allowed_models=["sentinel-local/test#careful"])))
        assert llm._configured_backends() == [{
            "name": "OpenCode", "type": "opencode",
            "url": "http://trade-opencode:4096",
            "model": "sentinel-local/test#careful",
            "api_key": "runtime-password",
            "api_key_file": "/run/secrets/runtime-password",
            "reasoning_effort": "high",
        }]

    def test_empty_config_has_no_backends(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", "")
        assert llm._configured_backends() == []

    def test_invalid_json_has_no_backends(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", "{not json")
        assert llm._configured_backends() == []

    def test_non_list_has_no_backends(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", '{"name": "x"}')
        assert llm._configured_backends() == []

    def test_non_opencode_entries_are_skipped(self, monkeypatch):
        """Only the dedicated OpenCode runtime is a backend: legacy openai/
        ollama entries (and an entry with no type at all) are skipped with a
        warning instead of crashing."""
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            {"name": "legacy-openai", "type": "openai",
             "url": "http://a:8080", "model": "m1"},
            {"name": "legacy-ollama", "type": "ollama",
             "url": "http://b:11434", "model": "m2"},
            {"name": "no-type", "url": "http://c:1", "model": "m3"},
            _opencode()))
        assert [b["name"] for b in llm._configured_backends()] == ["OpenCode"]

    def test_malformed_entries_never_crash(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", json.dumps([
            "not a dict", 42, None,
            {"name": "", "type": "opencode", "url": "http://a:1", "model": "m"},
            {"name": "no-url", "type": "opencode", "model": "m"},
            _opencode(),
        ]))
        assert [b["name"] for b in llm._configured_backends()] == ["OpenCode"]


class TestSelection:
    def test_first_backend_is_default(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            _opencode("a", "m1"), _opencode("b", "m2")))

        async def run():
            return await llm.current_backend()

        assert asyncio_run(run())["name"] == "a"

    def test_select_persists_and_switches(self, monkeypatch, llm_state_tmp):
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            _opencode("a", "m1"), _opencode("b", "m2")))

        async def run():
            selected = await llm.select_backend("b", "m2")
            assert selected["name"] == "b"
            cur = await llm.current_backend()
            assert cur["name"] == "b"
            state = json.loads(llm_state_tmp.read_text())
            assert state["selected"] == "b"
            assert state["models"]["b"] == "m2"
            # Fresh module reload (simulated by reading state anew) keeps it.
            return await llm.current_backend()

        assert asyncio_run(run())["name"] == "b"

    def test_model_override_applied(self, monkeypatch, llm_state_tmp):
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            _opencode("a", "m1")))

        async def run():
            await llm.select_backend("a", "other-model")
            cur = await llm.current_backend()
            return cur["model"]

        assert asyncio_run(run()) == "other-model"

    def test_empty_model_clears_the_override(self, monkeypatch, llm_state_tmp):
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            _opencode("a", "m1")))

        async def run():
            await llm.select_backend("a", "other-model")
            await llm.select_backend("a", "")
            return await llm.current_backend()

        assert asyncio_run(run())["model"] == "m1"
        assert "a" not in llm._load_state().get("models", {})

    def test_unknown_backend_raises(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", "[]")

        async def run():
            await llm.select_backend("nope")

        with pytest.raises(ValueError):
            asyncio_run(run())


class TestChat:
    def test_dispatches_to_the_opencode_adapter(self, monkeypatch):
        from app import opencode_backend

        seen: dict = {}

        async def fake_chat(backend, messages, **kwargs):
            seen["backend"] = backend
            seen["messages"] = messages
            seen["kwargs"] = kwargs
            return {"text": "hi there", "backend": backend["name"],
                    "model": backend["model"], "reasoning": "thinking",
                    "tool_calls": []}

        monkeypatch.setattr(opencode_backend, "chat", fake_chat)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(
            _opencode(model="sentinel-local/test#careful")))

        out = asyncio_run(llm.chat([{"role": "user", "content": "hi"}],
                                   temperature=0.0, timeout_s=12))

        assert out["text"] == "hi there"
        assert out["backend"] == "OpenCode"
        assert out["model"] == "sentinel-local/test#careful"
        assert out["reasoning"] == "thinking"
        assert seen["backend"]["type"] == "opencode"
        assert seen["messages"] == [{"role": "user", "content": "hi"}]
        assert seen["kwargs"] == {"temperature": 0.0, "timeout_s": 12}

    def test_empty_config_returns_message(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", "")

        async def run():
            return await llm.chat([{"role": "user", "content": "hi"}])

        out = asyncio_run(run())
        assert "No LLM backend" in out["text"]
        assert out["backend"] == ""

    def test_adapter_failure_propagates(self, monkeypatch):
        from app import opencode_backend

        async def broken(*args, **kwargs):
            raise RuntimeError("dedicated runtime unavailable")

        monkeypatch.setattr(opencode_backend, "chat", broken)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(_opencode()))

        async def run():
            return await llm.chat([{"role": "user", "content": "hi"}])

        with pytest.raises(RuntimeError, match="dedicated runtime unavailable"):
            asyncio_run(run())


class TestDiscovery:
    def test_backend_list_shape_and_opencode_dispatch(self, monkeypatch):
        from app import opencode_backend

        async def fake_fetch(backend):
            assert backend["type"] == "opencode"
            return ["sentinel-local/test#careful"]

        monkeypatch.setattr(opencode_backend, "fetch_models", fake_fetch)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(_opencode()))

        out = asyncio_run(llm.list_backends())
        assert out == [{
            "name": "OpenCode", "type": "opencode",
            "url": "http://trade-opencode:4096",
            "models": ["sentinel-local/test#careful"],
            "error": None,
        }]

    def test_discovery_failure_is_reported_per_backend(self, monkeypatch):
        from app import opencode_backend

        async def broken(backend):
            raise RuntimeError("runtime down")

        monkeypatch.setattr(opencode_backend, "fetch_models", broken)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(_opencode()))

        out = asyncio_run(llm.list_backends())
        assert out[0]["models"] == []
        assert out[0]["error"] == "RuntimeError: runtime down"


class TestBackendEntryRedaction:
    """The invalid-entry log must never carry an inline api_key — the app's
    own never-log-the-key invariant (a malformed entry is exactly the case
    where an operator pastes a config with the key inline)."""

    def test_invalid_entry_log_omits_the_key(self, monkeypatch, llm_state_tmp, caplog):
        import logging
        monkeypatch.setattr(llm.settings, "llm_backends", json.dumps([
            {"name": "bad", "type": "nope", "url": "http://a:1", "model": "m",
             "api_key": "sk-NEVER-LOG-THIS-xyz"},
        ]))
        with caplog.at_level(logging.WARNING):
            assert llm._configured_backends() == []
        assert "Skipping invalid LLM backend entry" in caplog.text
        assert "NEVER-LOG-THIS-xyz" not in caplog.text

    def test_legacy_entry_log_omits_the_key(self, monkeypatch, llm_state_tmp, caplog):
        """A legacy openai entry carrying the provider key is skipped — and
        the key still never reaches the logs."""
        import logging
        monkeypatch.setattr(llm.settings, "llm_backends", json.dumps([
            {"name": "legacy", "type": "openai", "url": "http://a:1",
             "model": "m", "api_key": "sk-NEVER-LOG-THIS-xyz"},
        ]))
        with caplog.at_level(logging.WARNING):
            assert llm._configured_backends() == []
        assert "Skipping invalid LLM backend entry" in caplog.text
        assert "NEVER-LOG-THIS-xyz" not in caplog.text


# ---------------------------------------------------------------------------
# chat_stream — the OpenCode event stream
# ---------------------------------------------------------------------------

class TestChatStream:
    def test_streams_opencode_events(self, monkeypatch):
        from app import opencode_backend

        async def fake_stream(backend, messages):
            assert backend["type"] == "opencode"
            assert messages == [{"role": "user", "content": "hi"}]
            yield {"type": "thinking"}
            yield {"type": "delta", "text": "Hello"}
            yield {"type": "delta", "text": " world"}
            yield {"type": "done", "text": "Hello world",
                   "backend": backend["name"], "model": backend["model"],
                   "reasoning": ""}

        monkeypatch.setattr(opencode_backend, "chat_stream", fake_stream)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(_opencode()))

        async def run():
            return [evt async for evt in llm.chat_stream(
                [{"role": "user", "content": "hi"}])]

        events = asyncio_run(run())
        assert [e["type"] for e in events] == ["thinking", "delta", "delta", "done"]
        assert events[-1]["text"] == "Hello world"
        assert events[-1]["backend"] == "OpenCode"

    def test_error_event_uses_the_ui_diagnostic_contract(self, monkeypatch):
        """The native adapter keeps partial content in ``text`` and the
        diagnostic in ``error``; the app contract maps them to
        ``partial_text`` + diagnostic ``text``."""
        from app import opencode_backend

        async def failed(*args, **kwargs):
            yield {"type": "delta", "text": "partial"}
            yield {"type": "error", "text": "partial", "error": "runtime interrupted"}

        monkeypatch.setattr(opencode_backend, "chat_stream", failed)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(_opencode()))

        async def run():
            return [evt async for evt in llm.chat_stream(
                [{"role": "user", "content": "go"}])]

        events = asyncio_run(run())
        assert events[-1]["type"] == "error"
        assert events[-1]["text"] == "runtime interrupted"
        assert events[-1]["partial_text"] == "partial"

    def test_error_event_without_diagnostic_falls_back(self, monkeypatch):
        from app import opencode_backend

        async def failed(*args, **kwargs):
            yield {"type": "error", "text": ""}

        monkeypatch.setattr(opencode_backend, "chat_stream", failed)
        monkeypatch.setattr(llm.settings, "llm_backends", _backends(_opencode()))

        async def run():
            return [evt async for evt in llm.chat_stream(
                [{"role": "user", "content": "go"}])]

        events = asyncio_run(run())
        assert events[-1]["text"] == "OpenCode unavailable"

    def test_no_backend_emits_error(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_backends", "")

        async def run():
            return [evt async for evt in llm.chat_stream(
                [{"role": "user", "content": "hi"}])]

        events = asyncio_run(run())
        assert len(events) == 1
        assert events[0]["type"] == "error"
        assert "No LLM backend" in events[0]["text"]


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)
