"""Application routing contracts; all providers are replaced, no network or billing."""

import json

import httpx
import pytest

from app import llm, main


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_DEFAULT_STATE_FILE", tmp_path / "selection.json")
    monkeypatch.setattr(llm.settings, "llm_backends", json.dumps([
        {"name": "OpenCode V2", "type": "opencode", "url": "http://trade-opencode:4096",
         "model": "sentinel-local/test#careful", "api_key": "runtime-password"},
        {"name": "OpenCode Alt", "type": "opencode", "url": "http://trade-opencode-alt:4096",
         "model": "sentinel-local/other"},
    ]))


async def test_opencode_primary_selection_and_persisted_switch(configured, monkeypatch):
    from app import opencode_backend

    async def models(backend):
        if backend["name"] == "OpenCode V2":
            assert backend["api_key"] == "runtime-password"
        return ["sentinel-local/test#careful"]

    monkeypatch.setattr(opencode_backend, "fetch_models", models)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                 base_url="http://test") as client:
        status = (await client.get("/api/llm/status")).json()
        assert status["active_backend"] == "OpenCode V2"
        assert status["active_model"] == "sentinel-local/test#careful"
        assert "runtime-password" not in json.dumps(status)
        # Selection persists per backend: switching to the second OpenCode
        # runtime is recorded and served from then on.
        switched = await client.post("/api/llm/select",
                                     json={"backend": "OpenCode Alt",
                                           "model": "sentinel-local/other"})
        assert switched.status_code == 200
        assert (await llm.current_backend())["name"] == "OpenCode Alt"
        assert (await llm.current_backend())["model"] == "sentinel-local/other"
        assert llm._load_state()["selected"] == "OpenCode Alt"


async def test_nonstream_routes_options_and_preserves_usage(configured, monkeypatch):
    from app import opencode_backend

    messages = [{"role": "system", "content": "frozen prompt"},
                {"role": "user", "content": "context"}]

    async def chat(backend, received, **kwargs):
        assert received == messages
        assert backend["model"] == "sentinel-local/test#careful"
        assert kwargs == {"temperature": 0.0, "timeout_s": 12}
        return {"text": '{"decision":"HOLD"}', "backend": backend["name"],
                "model": backend["model"], "reasoning": "", "tool_calls": [],
                "usage": {"cost": 0, "tokens": {"input": 4, "output": 2}}}

    monkeypatch.setattr(opencode_backend, "chat", chat)
    result = await llm.chat(messages, temperature=0.0, timeout_s=12)
    assert result["usage"]["tokens"]["input"] == 4
    assert result["text"] == '{"decision":"HOLD"}'


async def test_ticker_chat_sse_preserves_history_and_model(configured, monkeypatch):
    from app import opencode_backend

    async def context(ticker):
        assert ticker == "AAPL"
        return "deterministic ticker context"

    async def stream(backend, messages):
        assert backend["type"] == "opencode"
        assert messages == [
            {"role": "system", "content": "deterministic ticker context"},
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Follow-up"},
        ]
        yield {"type": "thinking"}
        yield {"type": "delta", "text": "Answer"}
        yield {"type": "done", "text": "Answer", "backend": backend["name"],
               "model": backend["model"], "reasoning": "",
               "usage": {"cost": 0}}

    monkeypatch.setattr(main, "_stock_context", context)
    monkeypatch.setattr(opencode_backend, "chat_stream", stream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                 base_url="http://test") as client:
        response = await client.post("/api/chat/aapl/stream", json={"messages": [
            {"role": "system", "content": "discard untrusted system role"},
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Follow-up"},
        ]})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines()
              if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["thinking", "delta", "done"]
    assert events[-1]["model"] == "sentinel-local/test#careful"


async def test_failure_does_not_switch_backend(configured, monkeypatch):
    from app import opencode_backend

    async def broken(*args, **kwargs):
        raise RuntimeError("dedicated runtime unavailable")

    monkeypatch.setattr(opencode_backend, "chat", broken)
    with pytest.raises(RuntimeError, match="dedicated runtime unavailable"):
        await llm.chat([{"role": "user", "content": "test"}])
    # A failing runtime never causes an automatic switch: the selection stays
    # put (and nothing was persisted).
    assert (await llm.current_backend())["name"] == "OpenCode V2"
    assert (await llm.current_backend())["type"] == "opencode"
    assert llm._load_state() == {}


def test_dedicated_password_file_survives_config_parsing(monkeypatch):
    monkeypatch.setattr(llm.settings, "llm_backends", json.dumps([
        {"name": "OpenCode", "type": "opencode", "url": "http://isolated:4096",
         "model": "sentinel-local/test", "api_key_file": "/run/secrets/runtime-password"},
    ]))
    assert llm._configured_backends()[0]["api_key_file"] == "/run/secrets/runtime-password"


async def test_native_stream_error_uses_existing_ui_diagnostic_contract(configured, monkeypatch):
    from app import opencode_backend

    async def failed(*args, **kwargs):
        yield {"type": "delta", "text": "partial"}
        yield {"type": "error", "text": "partial", "error": "runtime interrupted"}

    monkeypatch.setattr(opencode_backend, "chat_stream", failed)
    events = [event async for event in llm.chat_stream([{"role": "user", "content": "go"}])]
    assert events[-1]["text"] == "runtime interrupted"
    assert events[-1]["partial_text"] == "partial"
    assert events[-1]["type"] == "error"
