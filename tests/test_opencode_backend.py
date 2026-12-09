"""Tests for the dedicated OpenCode V2 adapter.

Every test uses httpx.MockTransport.  No live OpenCode, provider, or MCP call
is made.  The fake runtime below mirrors the official OpenAPI shapes from
/tmp/opencode/trade-sentinel-openapi.json.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest

from app import opencode_backend as ob

BASE_URL = "http://runtime.test"
API_KEY = "dedicated-runtime-password"
MODEL_REF = "sentinel-local/alpha#high"
MODEL = {"providerID": "sentinel-local", "id": "alpha", "variant": "high"}
MESSAGES = [
    {"role": "system", "content": "You are a disciplined trading assistant."},
    {"role": "user", "content": "hello"},
]


@pytest.fixture(autouse=True)
def generation_settings(monkeypatch):
    monkeypatch.setattr(ob.settings, "llm_reasoning_effort", "high")


def test_dedicated_password_file_and_no_provider_key_fallback(tmp_path, monkeypatch):
    password = tmp_path / "password"
    password.write_text("dedicated-secret\n")
    config = backend(api_key="", api_key_file=str(password))
    assert ob._normalize_backend(config)["api_key"] == "dedicated-secret"
    config["api_key"] = "explicit-secret"
    assert ob._normalize_backend(config)["api_key"] == "explicit-secret"
    config["api_key"] = ""
    password.write_text("")
    with pytest.raises(ob.OpenCodeConfigError, match="empty"):
        ob._normalize_backend(config)
    password.unlink()
    with pytest.raises(ob.OpenCodeConfigError, match="could not be read"):
        ob._normalize_backend(config)
    monkeypatch.setenv("LITELLM_API_KEY", "never-forward-this")
    with pytest.raises(ob.OpenCodeConfigError, match="no LiteLLM/env fallback"):
        ob._normalize_backend(backend(api_key=""))


@pytest.mark.parametrize("url", [
    "http://user:secret@runtime.test", "http://runtime.test?secret=x",
    "http://runtime.test#secret", "file:///tmp/runtime",
])
def test_invalid_runtime_urls_are_rejected(url):
    with pytest.raises(ob.OpenCodeConfigError):
        ob._normalize_backend(backend(url=url))


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def backend(**overrides: Any) -> dict[str, Any]:
    value = {
        "url": BASE_URL,
        "name": "sentinel-runtime",
        "model": MODEL_REF,
        "api_key": API_KEY,
    }
    value.update(overrides)
    return value


def _model_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": "alpha",
            "modelID": "alpha",
            "providerID": "sentinel-local",
            "name": "Alpha",
            "type": "chat",
            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
            "variants": [{"id": "high"}, {"id": "medium"}],
            "time": {"released": 1},
            "cost": [],
            "status": "active",
            "enabled": True,
            "limit": {"context": 1000, "output": 100},
        },
        {
            "id": "beta",
            "modelID": "beta",
            "providerID": "sentinel-local",
            "name": "Beta",
            "type": "chat",
            "capabilities": {"tools": False, "input": ["text"], "output": ["text"]},
            "variants": [],
            "time": {"released": 2},
            "cost": [],
            "status": "active",
            "enabled": True,
            "limit": {"context": 1000, "output": 100},
        },
        {
            "id": "gamma",
            "modelID": "gamma",
            "providerID": "sentinel-local",
            "name": "Gamma",
            "type": "chat",
            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
            # Deliberately scrambled: _model_refs must order them by effort.
            "variants": [
                {"id": "max"},
                {"id": "none"},
                {"id": "xhigh"},
                {"id": "low"},
                {"id": "medium"},
                {"id": "high"},
            ],
            "time": {"released": 3},
            "cost": [],
            "status": "active",
            "enabled": True,
            "limit": {"context": 1000, "output": 100},
        },
    ]


def _agents() -> list[dict[str, Any]]:
    return [
        {
            "id": ob.CHAT_AGENT,
            "name": "Trade Chat",
            "description": "trade-sentinel-runtime/1",
            "request": {},
            "mode": "primary",
            "hidden": False,
            "permissions": [],
        },
        {
            "id": ob.RESEARCH_AGENT,
            "name": "Trade Research",
            "description": "trade-sentinel-runtime/1",
            "request": {},
            "mode": "primary",
            "hidden": False,
            "permissions": [],
        },
    ]


def _assistant(
    message_id: str,
    content: list[dict[str, Any]],
    *,
    finish: str,
    cost: float,
    tokens: dict[str, Any],
    agent: str = ob.CHAT_AGENT,
) -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "assistant",
        "time": {"created": 2},
        "agent": agent,
        "model": dict(MODEL),
        "content": content,
        "finish": finish,
        "cost": cost,
        "tokens": tokens,
    }


def _messages_pages() -> list[list[dict[str, Any]]]:
    page_one = [
        {
            "id": "msg_prompt",
            "type": "user",
            "time": {"created": 1},
            "text": "hello",
        },
        _assistant(
            "msg_a1",
            [
                {
                    "type": "tool",
                    "id": "tool-final",
                    "name": "lookup",
                    "executed": True,
                    "state": {
                        "status": "completed",
                        "input": {"q": "x"},
                        "content": [{"type": "text", "text": "result"}],
                    },
                    "time": {"created": 3},
                }
            ],
            finish="tool-calls",
            cost=0.01,
            tokens={
                "input": 10,
                "output": 5,
                "reasoning": 0,
                "cache": {"read": 0, "write": 0},
            },
        ),
    ]
    page_two = [
        _assistant(
            "msg_a2",
            [
                {"type": "reasoning", "text": "think"},
                {"type": "text", "text": "FINAL"},
            ],
            finish="stop",
            cost=0.02,
            tokens={
                "input": 20,
                "output": 7,
                "reasoning": 2,
                "cache": {"read": 1, "write": 0},
            },
        ),
        {
            "id": "msg_idle",
            "type": "idle",
            "time": {"created": 5},
            "outcome": "succeeded",
        },
    ]
    return [page_one, page_two]


def _events() -> list[tuple[str, dict[str, Any]]]:
    step_model = dict(MODEL)
    return [
        ("server.connected", {}),
        (
            "session.text.delta",
            {
                "sessionID": "ses_other",
                "assistantMessageID": "msg_other",
                "ordinal": 0,
                "delta": "OTHER",
            },
        ),
        (
            "session.reasoning.delta",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "ordinal": 0,
                "delta": "live-think",
            },
        ),
        (
            "session.text.delta",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "ordinal": 0,
                "delta": "FIN",
            },
        ),
        (
            "session.tool.input.started",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "id": "tool-live",
                "name": "live_tool",
            },
        ),
        (
            "session.tool.called",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "id": "tool-live",
                "input": {"q": "live"},
                "executed": True,
            },
        ),
        (
            "session.tool.success",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "id": "tool-live",
                "content": [{"type": "text", "text": "live result"}],
                "executed": True,
            },
        ),
        (
            "session.step.started",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "agent": ob.CHAT_AGENT,
                "model": step_model,
                "started": 1,
            },
        ),
        (
            "session.step.ended",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "finish": "tool-calls",
                "cost": 0.01,
                "tokens": {
                    "input": 10,
                    "output": 5,
                    "reasoning": 0,
                    "cache": {"read": 0, "write": 0},
                },
            },
        ),
        (
            "session.step.started",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a2",
                "agent": ob.CHAT_AGENT,
                "model": step_model,
                "started": 2,
            },
        ),
        (
            "session.step.ended",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a2",
                "finish": "stop",
                "cost": 0.02,
                "tokens": {
                    "input": 20,
                    "output": 7,
                    "reasoning": 2,
                    "cache": {"read": 1, "write": 0},
                },
            },
        ),
        ("session.execution.succeeded", {"sessionID": "ses_test"}),
    ]


def _sse_bytes(
    events: list[tuple[str, dict[str, Any]]], *, double_encoded: bool = True
) -> bytes:
    chunks: list[str] = []
    for index, (event_type, data) in enumerate(events):
        payload = {
            "id": f"evt_{index}",
            "created": float(index + 1),
            "type": event_type,
            "data": data,
        }
        encoded = json.dumps(payload)
        if double_encoded:
            # V2EventEncoded: the SSE data is a JSON string containing the event.
            encoded = json.dumps(encoded)
        chunks.append(f"event: {event_type}\ndata: {encoded}\n\n")
    return "".join(chunks).encode()


def _slow_sse():
    async def stream():
        yield _sse_bytes([("server.connected", {})])
        await asyncio.sleep(2.0)
        yield _sse_bytes([("session.execution.succeeded", {"sessionID": "ses_test"})])

    return stream()


class FakeRuntime:
    """A strict MockTransport runtime with the official response shapes."""

    def __init__(
        self,
        *,
        agents: list[dict[str, Any]] | None = None,
        config: list[dict[str, Any]] | None = None,
        models: list[dict[str, Any]] | None = None,
        events: list[tuple[str, dict[str, Any]]] | None = None,
        messages_pages: list[list[dict[str, Any]]] | None = None,
        session_outcome: str = "succeeded",
        prompt_status: int = 200,
        cleanup_status: int = 200,
        echo_metadata: bool = True,
        sse_content: bytes | None = None,
        sse_factory: Any = None,
    ):
        self.agents = _agents() if agents is None else agents
        self.config = [] if config is None else config
        self.models = _model_catalog() if models is None else models
        self.events = _events() if events is None else events
        self.messages_pages = _messages_pages() if messages_pages is None else messages_pages
        self.session_outcome = session_outcome
        self.prompt_status = prompt_status
        self.cleanup_status = cleanup_status
        self.echo_metadata = echo_metadata
        self.sse_content = (
            _sse_bytes(self.events) if sse_content is None and sse_factory is None else sse_content
        )
        self.sse_factory = sse_factory
        self.session_id = "ses_test"
        self.prompt_message_id = "msg_prompt"
        self.requests: list[httpx.Request] = []
        self.session_bodies: list[dict[str, Any]] = []
        self.prompt_bodies: list[dict[str, Any]] = []
        self.permission_replies: list[httpx.Request] = []
        self.session_info: dict[str, Any] = {
            "id": self.session_id,
            "projectID": "prj_test",
            "agent": ob.CHAT_AGENT,
            "model": dict(MODEL),
            "cost": 0.03,
            "tokens": {
                "input": 30,
                "output": 12,
                "reasoning": 2,
                "cache": {"read": 1, "write": 0},
            },
            "time": {"created": 1, "updated": 2},
            "title": ob.SESSION_TITLE,
            "location": {"directory": ob.WORKSPACE_DIRECTORY},
            "outcome": self.session_outcome,
        }

    @staticmethod
    def _body(request: httpx.Request) -> dict[str, Any]:
        if not request.content:
            return {}
        try:
            value = json.loads(request.content)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _json(payload: Any, status: int = 200) -> httpx.Response:
        return httpx.Response(status, json=payload)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        method = request.method
        path = request.url.path

        if method == "GET" and path == "/api/info":
            return self._json(
                {
                    "version": "2.0.0",
                    "pid": 1,
                    "urls": [BASE_URL],
                    "paths": {"tmp": "/tmp"},
                }
            )
        if method == "GET" and path == "/api/agent":
            return self._json(
                {
                    "location": {"directory": ob.WORKSPACE_DIRECTORY},
                    "data": self.agents,
                }
            )
        if method == "GET" and path == "/api/config":
            return self._json(self.config)
        if method == "GET" and path == "/api/plugin":
            return self._json({"data": [{
                "id": "trade-sentinel-runtime", "source": {"type": "local"},
                "state": {"status": "active"},
            }]})
        if method == "GET" and path == "/api/model":
            return self._json(
                {
                    "location": {"directory": ob.WORKSPACE_DIRECTORY},
                    "data": self.models,
                }
            )
        if method == "POST" and path == "/api/session":
            body = self._body(request)
            self.session_bodies.append(body)
            if isinstance(body.get("agent"), str):
                self.session_info["agent"] = body["agent"]
            if isinstance(body.get("model"), dict):
                self.session_info["model"] = body["model"]
            self.session_info["outcome"] = self.session_outcome
            return self._json({"data": self.session_info})
        if method == "GET" and path == "/api/event":
            content = self.sse_factory() if self.sse_factory is not None else self.sse_content
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=content,
            )
        if method == "POST" and path == f"/api/session/{self.session_id}/prompt":
            body = self._body(request)
            self.prompt_bodies.append(body)
            if self.prompt_status != 200:
                return self._json({"error": "prompt failed"}, status=self.prompt_status)
            payload: dict[str, Any] = {"text": body.get("text", "")}
            if self.echo_metadata:
                payload["metadata"] = body.get("metadata")
            return self._json(
                {
                    "data": {
                        "id": self.prompt_message_id,
                        "sessionID": self.session_id,
                        "time": {"created": 1},
                        "type": "user",
                        "payload": payload,
                        "delivery": "steer",
                    }
                }
            )
        if method == "GET" and path == f"/api/session/{self.session_id}/message":
            cursor = request.url.params.get("cursor")
            index = 0 if cursor is None else int(cursor.split("-")[1])
            page = self.messages_pages[index]
            next_cursor = (
                f"cursor-{index + 1}" if index + 1 < len(self.messages_pages) else None
            )
            previous = None if index == 0 else f"cursor-{index - 1}"
            return self._json(
                {
                    "data": page,
                    "cursor": {"previous": previous, "next": next_cursor},
                }
            )
        if method == "GET" and path == f"/api/session/{self.session_id}":
            return self._json({"data": self.session_info})
        if method == "POST" and path == f"/api/session/{self.session_id}/interrupt":
            if self.cleanup_status != 200:
                return self._json({"error": "cleanup failed"}, status=self.cleanup_status)
            return self._json({"interrupted": True})
        if method == "DELETE" and path == f"/api/session/{self.session_id}":
            if self.cleanup_status not in (200, 204):
                return self._json({"error": "cleanup failed"}, status=self.cleanup_status)
            return httpx.Response(204)
        if (
            method == "POST"
            and path.startswith(f"/api/session/{self.session_id}/permission/")
            and path.endswith("/reply")
        ):
            self.permission_replies.append(request)
            return httpx.Response(204)
        return self._json({"error": f"unexpected {method} {path}"}, status=404)


def install(monkeypatch: pytest.MonkeyPatch, runtime: FakeRuntime) -> FakeRuntime:
    monkeypatch.setattr(
        ob, "_TRANSPORT_FACTORY", lambda: httpx.MockTransport(runtime.handle)
    )
    return runtime


def _pairs(runtime: FakeRuntime) -> list[tuple[str, str]]:
    return [(request.method, request.url.path) for request in runtime.requests]


def _assert_cleanup(runtime: FakeRuntime) -> None:
    pairs = _pairs(runtime)
    interrupt = ("POST", "/api/session/ses_test/interrupt")
    delete = ("DELETE", "/api/session/ses_test")
    assert interrupt in pairs
    assert delete in pairs
    assert pairs.index(interrupt) < pairs.index(delete)
    interrupt_request = next(
        request
        for request in runtime.requests
        if request.method == "POST" and request.url.path.endswith("/interrupt")
    )
    assert interrupt_request.url.params.get("resume") == "false"


# ---------------------------------------------------------------------------
# Discovery / auth / configuration
# ---------------------------------------------------------------------------


async def test_fetch_models_returns_full_provider_model_variant_refs(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime())

    models = await ob.fetch_models(backend())

    assert models == [
        "sentinel-local/alpha#medium",
        "sentinel-local/alpha#high",
        "sentinel-local/beta",
        "sentinel-local/gamma#none",
        "sentinel-local/gamma#low",
        "sentinel-local/gamma#medium",
        "sentinel-local/gamma#high",
        "sentinel-local/gamma#xhigh",
        "sentinel-local/gamma#max",
    ]
    assert [request.url.path for request in runtime.requests] == [
        "/api/info", "/api/agent", "/api/plugin", "/api/model"]
    assert all(path.startswith("/api/") for path in (r.url.path for r in runtime.requests))


async def test_basic_auth_uses_opencode_username_and_dedicated_password(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime())

    await ob.fetch_models(backend())

    authorization = runtime.requests[0].headers["authorization"]
    assert authorization.startswith("Basic ")
    assert not authorization.startswith("Bearer ")
    decoded = base64.b64decode(authorization.split(" ", 1)[1]).decode()
    assert decoded == f"opencode:{API_KEY}"


async def test_httpx_client_does_not_trust_environment():
    cfg = ob._normalize_backend(backend())
    client = ob._make_async_client(cfg, httpx.Timeout(1.0))
    try:
        assert client.trust_env is False
    finally:
        await client.aclose()


async def test_missing_api_key_never_falls_back_to_litellm(monkeypatch):
    monkeypatch.setenv("LITELLM_API_KEY", "litellm-key")
    monkeypatch.setenv("LITELLM_API_KEY_FILE", "/tmp/does-not-matter")
    runtime = install(monkeypatch, FakeRuntime())

    with pytest.raises(ob.OpenCodeConfigError, match="api_key"):
        await ob.fetch_models(backend(api_key=""))

    assert runtime.requests == []


async def test_default_developer_endpoint_is_rejected():
    with pytest.raises(ob.OpenCodeConfigError, match="developer"):
        await ob.fetch_models(backend(url="http://localhost:4096"))


async def test_model_requires_explicit_variant_when_variants_exist(monkeypatch):
    for model in ("sentinel-local/alpha", "sentinel-local/alpha#bogus"):
        runtime = install(monkeypatch, FakeRuntime())
        events = [event async for event in ob.chat_stream(backend(model=model), MESSAGES)]

        assert events[-1]["type"] == "error"
        assert "variant" in events[-1]["error"]
        assert not any(request.url.path == "/api/session" for request in runtime.requests)


async def test_chat_tools_are_explicitly_unsupported(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime())

    with pytest.raises(ob.OpenCodeUnsupportedError, match="run_research"):
        await ob.chat(backend(), MESSAGES, tools=[])
    with pytest.raises(ob.OpenCodeUnsupportedError, match="run_research"):
        await ob.chat(backend(), MESSAGES, tools=[{"type": "function"}])

    assert runtime.requests == []


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


async def test_chat_uses_final_transcript_and_cleans_up(monkeypatch):
    pages = _messages_pages()
    pages[0][1]["content"] = []
    pages[0][1]["finish"] = "stop"
    runtime = install(monkeypatch, FakeRuntime(messages_pages=pages))

    result = await ob.chat(backend(), MESSAGES, temperature=0.2)

    assert result["text"] == "FINAL"
    assert result["reasoning"] == "think"
    assert result["backend"] == "sentinel-runtime"
    assert result["model"] == MODEL_REF
    assert result["session_id"] == "ses_test"
    assert result["turns"] == 2
    assert result["tool_calls"] == []
    assert result["usage"] == {
        "input_tokens": 30.0,
        "output_tokens": 12.0,
        "reasoning_tokens": 2.0,
        "cache_read_tokens": 1.0,
        "cache_write_tokens": 0.0,
        "total_tokens": 45.0,
        "cost_usd": 0.03,
    }
    assert "error" not in result
    assert any(entry["type"] == "session.execution.succeeded" for entry in result["trace"])

    session_body = runtime.session_bodies[0]
    assert session_body == {
        "agent": ob.CHAT_AGENT,
        "location": {"directory": ob.WORKSPACE_DIRECTORY},
        "title": ob.SESSION_TITLE,
        "model": MODEL,
    }
    prompt_body = runtime.prompt_bodies[0]
    assert prompt_body["text"] == "hello"
    metadata = prompt_body["metadata"][ob.TRADE_SENTINEL_METADATA_KEY]
    assert metadata["messages"] == MESSAGES
    assert metadata["temperature"] == 0.2
    # The selected #high variant owns its reasoning options natively; no
    # explicit effort rides the wire (the plugin would override the variant).
    assert metadata["reasoning_effort"] is None

    pairs = _pairs(runtime)
    assert pairs.index(("GET", "/api/event")) < pairs.index(
        ("POST", "/api/session/ses_test/prompt")
    )
    message_requests = [
        request for request in runtime.requests if request.url.path.endswith("/message")
    ]
    assert len(message_requests) == 2
    assert message_requests[0].url.params.get("order") == "asc"
    assert message_requests[0].url.params.get("limit") == "100"
    assert message_requests[1].url.params.get("cursor") == "cursor-1"
    assert message_requests[1].url.params.get("limit") == "100"
    assert "order" not in message_requests[1].url.params
    _assert_cleanup(runtime)


async def test_chat_stream_delivers_only_reconciled_final_text(monkeypatch):
    """A tool step's commentary ("FIN") is never delivered; the durable final
    text arrives as the single delta, so app-side delta accumulation and
    done-based history see the same complete text."""
    pages = _messages_pages()
    pages[0][1]["content"] = []
    pages[0][1]["finish"] = "stop"
    install(monkeypatch, FakeRuntime(messages_pages=pages))

    events = [event async for event in ob.chat_stream(backend(), MESSAGES)]

    deltas = [event for event in events if event["type"] == "delta"]
    assert [event["text"] for event in deltas] == ["FINAL"]
    assert any(event["type"] == "thinking" for event in events)
    done = events[-1]
    assert done["type"] == "done" and done["text"] == "FINAL"
    assert done["tool_calls"] == []
    assert done["usage"]["total_tokens"] == 45.0


def test_reasoning_effort_variant_owns_effort():
    # A selected variant applies its reasoning options natively; no explicit
    # effort rides the wire (it would override the variant).
    ref = ob._parse_model_ref("sentinel-local/alpha#high")
    assert ob._reasoning_effort({"reasoning_effort": "low"}, ref) is None
    # Without a variant the backend field wins, then the env knob.
    plain = ob._parse_model_ref("sentinel-local/beta")
    assert ob._reasoning_effort({"reasoning_effort": "low"}, plain) == "low"
    assert ob._reasoning_effort({"reasoning_effort": None}, plain) == "high"


def _chat_tool_pages(tool: dict[str, Any]) -> list[list[dict[str, Any]]]:
    pages = _messages_pages()
    pages[0][1]["content"] = [tool]
    pages[0][1]["finish"] = "tool-calls"
    return pages


def _websearch_tool() -> dict[str, Any]:
    return {
        "type": "tool",
        "id": "tool-search",
        "name": "websearch",
        "executed": False,
        "state": {
            "status": "completed",
            "input": {"query": "fixture"},
            "content": [{"type": "text", "text": "result"}],
            "metadata": {"provider": "exa"},
        },
        "time": {"created": 3},
    }


async def test_chat_websearch_tool_is_audited_not_delivered(monkeypatch):
    install(monkeypatch, FakeRuntime(messages_pages=_chat_tool_pages(_websearch_tool())))

    result = await ob.chat(backend(), MESSAGES)

    # The reply is the reconciled final text only; the read-only tool call is
    # part of the native audit, never of the user-visible answer.
    assert result["text"] == "FINAL"
    assert [call["name"] for call in result["tool_calls"]] == ["websearch"]
    assert result["tool_calls"][0]["search_provider"] == "exa"
    assert result["turns"] == 2


async def test_chat_forbidden_tool_call_fails_closed(monkeypatch):
    tool = _websearch_tool()
    tool["name"] = "shell"
    runtime = install(monkeypatch, FakeRuntime(messages_pages=_chat_tool_pages(tool)))

    with pytest.raises(ob.OpenCodeBackendError, match="forbidden"):
        await ob.chat(backend(), MESSAGES)
    _assert_cleanup(runtime)


async def test_chat_unfinished_tool_call_fails_closed(monkeypatch):
    tool = _websearch_tool()
    tool["state"]["status"] = "running"
    runtime = install(monkeypatch, FakeRuntime(messages_pages=_chat_tool_pages(tool)))

    with pytest.raises(ob.OpenCodeBackendError, match="unfinished tool call"):
        await ob.chat(backend(), MESSAGES)
    _assert_cleanup(runtime)


def test_usage_total_includes_reasoning_and_cached_input():
    # Real LiteLLM/Qwen follow-up:112 prompt(74cached)+44completion(34reasoning).
    usage = ob._normalize_usage(
        {"input": 38, "output": 10, "reasoning": 34,
         "cache_read": 74, "cache_write": 0}, 0)
    assert usage["total_tokens"] == 156


def test_tool_provider_metadata_is_preserved():
    tool = ob._normalize_tool_call({
        "id": "search-1", "name": "websearch",
        "state": {"status": "completed", "input": {"query": "test"},
                  "content": [{"type": "text", "text": "result"}],
                  "metadata": {"provider": "exa"}},
    })
    assert tool["search_provider"] == "exa"


async def test_chat_stream_conflicting_durable_text_fails_closed(monkeypatch):
    """The FINAL step's streamed text disagreeing with the durable reply is a
    protocol failure: no done, an error terminal event, partial text kept."""
    pages = _messages_pages()
    pages[0][1]["content"] = []
    pages[0][1]["finish"] = "stop"
    events = _events()
    for event_type, data in events:
        # The final step (msg_a2) streams text the durable transcript contradicts.
        if event_type == "session.text.delta" and data.get("assistantMessageID") == "msg_a1":
            data["assistantMessageID"] = "msg_a2"
            data["delta"] = "contradictory"
    runtime = install(monkeypatch, FakeRuntime(messages_pages=pages, events=events))
    received = [event async for event in ob.chat_stream(backend(), MESSAGES)]
    assert received[-1]["type"] == "error"
    assert "disagrees with durable" in received[-1]["error"]
    assert not any(event["type"] == "done" for event in received)
    _assert_cleanup(runtime)


# ---------------------------------------------------------------------------
# Fail-closed stream paths
# ---------------------------------------------------------------------------


async def test_permission_request_fails_closed_and_preserves_partial(monkeypatch):
    events = [
        ("server.connected", {}),
        (
            "session.text.delta",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "ordinal": 0,
                "delta": "partial",
            },
        ),
        (
            "permission.asked",
            {
                "id": "per_1",
                "sessionID": "ses_test",
                "action": "shell",
                "resources": ["rm -rf /"],
            },
        ),
    ]
    runtime = install(monkeypatch, FakeRuntime(events=events))

    with pytest.raises(ob.OpenCodeBackendError, match="permission") as exc:
        await ob.chat(backend(), MESSAGES)

    assert exc.value.result is not None
    assert exc.value.result["type"] == "error"
    assert exc.value.result["text"] == "partial"
    assert runtime.permission_replies == []
    _assert_cleanup(runtime)


async def test_eof_before_terminal_event_is_error_not_done(monkeypatch):
    events = [
        ("server.connected", {}),
        (
            "session.text.delta",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "ordinal": 0,
                "delta": "partial",
            },
        ),
    ]
    runtime = install(monkeypatch, FakeRuntime(events=events))

    events_out = [event async for event in ob.chat_stream(backend(), MESSAGES)]

    # Chat text is buffered until reconciliation, so the interrupted delta
    # surfaces as a keepalive, never as delivered reply text.
    assert [event["type"] for event in events_out] == ["thinking", "error"]
    assert events_out[-1]["text"] == "partial"
    assert "SSE stream ended before a terminal" in events_out[-1]["error"]
    _assert_cleanup(runtime)


async def test_invalid_final_finish_fails_closed(monkeypatch):
    pages = _messages_pages()
    pages[-1][0]["finish"] = "length"
    runtime = install(monkeypatch, FakeRuntime(messages_pages=pages))

    with pytest.raises(ob.OpenCodeBackendError, match="finish") as exc:
        await ob.chat(backend(), MESSAGES)

    assert exc.value.result is not None
    assert exc.value.result["type"] == "error"
    _assert_cleanup(runtime)


async def test_invalid_step_finish_fails_closed(monkeypatch):
    events = _events()
    for index, (event_type, data) in enumerate(events):
        if event_type == "session.step.ended":
            events[index] = (event_type, {**data, "finish": "length"})
            break
    runtime = install(monkeypatch, FakeRuntime(events=events))

    with pytest.raises(ob.OpenCodeBackendError, match="finish"):
        await ob.chat(backend(), MESSAGES)

    _assert_cleanup(runtime)


async def test_idle_outcome_is_authoritative(monkeypatch):
    pages = _messages_pages()
    pages[-1][-1]["outcome"] = "failed"
    runtime = install(monkeypatch, FakeRuntime(messages_pages=pages))

    with pytest.raises(ob.OpenCodeBackendError, match="idle outcome"):
        await ob.chat(backend(), MESSAGES)

    _assert_cleanup(runtime)


async def test_session_outcome_is_authoritative(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime(session_outcome="failed"))

    with pytest.raises(ob.OpenCodeBackendError, match="session outcome"):
        await ob.chat(backend(), MESSAGES)

    _assert_cleanup(runtime)


async def test_prompt_failure_is_not_retried(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime(prompt_status=500))

    with pytest.raises(ob.OpenCodeBackendError, match="HTTP 500"):
        await ob.chat(backend(), MESSAGES)

    prompt_requests = [
        request for request in runtime.requests if request.url.path.endswith("/prompt")
    ]
    assert len(prompt_requests) == 1
    _assert_cleanup(runtime)


async def test_runtime_identity_marker_is_required_before_session(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime(agents=[], config=[]))

    events = [event async for event in ob.chat_stream(backend(), MESSAGES)]

    assert events[-1]["type"] == "error"
    assert "runtime identity" in events[-1]["error"]
    assert not any(request.url.path == "/api/session" for request in runtime.requests)


async def test_static_config_marker_cannot_bypass_missing_plugin(monkeypatch):
    config = [
        {
            "type": "document",
            "path": "/workspace/opencode.json",
            "info": {
                "agents": {
                    ob.CHAT_AGENT: {},
                    ob.RESEARCH_AGENT: {},
                }
            },
        }
    ]
    install(monkeypatch, FakeRuntime(agents=[], config=config))

    with pytest.raises(ob.OpenCodeBackendError, match="runtime identity"):
        await ob.chat(backend(), MESSAGES)


async def test_prompt_metadata_echo_is_required(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime(echo_metadata=False))

    events = [event async for event in ob.chat_stream(backend(), MESSAGES)]

    assert events[-1]["type"] == "error"
    assert "trade_sentinel" in events[-1]["error"]
    _assert_cleanup(runtime)


async def test_cleanup_failure_does_not_mask_turn_error(monkeypatch):
    events = [
        ("server.connected", {}),
        (
            "session.text.delta",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "ordinal": 0,
                "delta": "partial",
            },
        ),
    ]
    runtime = install(
        monkeypatch, FakeRuntime(events=events, cleanup_status=500)
    )

    events_out = [event async for event in ob.chat_stream(backend(), MESSAGES)]

    assert events_out[-1]["type"] == "error"
    assert "SSE stream ended before a terminal" in events_out[-1]["error"]
    _assert_cleanup(runtime)


async def test_cancellation_cleans_up_temporary_session(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime())

    stream = ob.chat_stream(backend(), MESSAGES)
    first = await anext(stream)
    assert first["type"] in ("thinking", "delta")
    await stream.aclose()

    _assert_cleanup(runtime)


# ---------------------------------------------------------------------------
# Research
# ---------------------------------------------------------------------------


async def test_run_research_returns_native_tool_audit_and_usage(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime())

    result = await ob.run_research(
        backend(), MESSAGES, temperature=0.1, hang_guard_turns=5
    )

    assert set(result) == {
        "text",
        "reasoning",
        "backend",
        "model",
        "trace",
        "turns",
        "tool_calls",
        "usage",
        "session_id",
    }
    assert result["text"] == "FINAL"
    assert result["turns"] == 2
    assert result["tool_calls"][0]["id"] == "tool-final"
    assert result["usage"]["cost_usd"] == 0.03
    assert result["session_id"] == "ses_test"
    assert runtime.session_bodies[0]["agent"] == ob.RESEARCH_AGENT
    # Variant #high owns the reasoning options; nothing rides the wire.
    assert runtime.prompt_bodies[0]["metadata"][ob.TRADE_SENTINEL_METADATA_KEY][
        "reasoning_effort"
    ] is None
    _assert_cleanup(runtime)


async def test_run_research_hang_guard_interrupts_and_returns_partial(monkeypatch):
    events = [
        ("server.connected", {}),
        (
            "session.step.started",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "agent": ob.RESEARCH_AGENT,
                "model": dict(MODEL),
                "started": 1,
            },
        ),
        (
            "session.text.delta",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a1",
                "ordinal": 0,
                "delta": "partial",
            },
        ),
        (
            "session.step.started",
            {
                "sessionID": "ses_test",
                "assistantMessageID": "msg_a2",
                "agent": ob.RESEARCH_AGENT,
                "model": dict(MODEL),
                "started": 2,
            },
        ),
    ]
    runtime = install(monkeypatch, FakeRuntime(events=events))

    result = await ob.run_research(
        backend(), MESSAGES, hang_guard_turns=1
    )

    assert "error" in result
    assert "hang guard" in result["error"]
    assert result["text"] == "partial"
    assert result["turns"] == 2
    _assert_cleanup(runtime)


async def test_run_research_requires_hang_guard(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime())

    result = await ob.run_research(backend(), MESSAGES)

    assert "error" in result
    assert "hang_guard_turns" in result["error"]
    assert runtime.requests == []


async def test_run_research_timeout_is_error_and_cleans_up(monkeypatch):
    runtime = install(monkeypatch, FakeRuntime(sse_factory=_slow_sse))

    result = await ob.run_research(
        backend(), MESSAGES, hang_guard_turns=5, timeout_s=0.2
    )

    assert "error" in result
    assert "timed out" in result["error"].lower() or "timeout" in result["error"].lower()
    assert result["session_id"] == "ses_test"
    _assert_cleanup(runtime)


# ---------------------------------------------------------------------------
# SSE parser unit tests
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks

    async def aiter_bytes(self):
        for chunk in self.chunks:
            yield chunk


async def test_sse_parser_handles_comments_crlf_and_multiline_data():
    chunks = [
        b": heartbeat\r\n\r\n"
        b"event: custom\r\n"
        b'data: {"type":"x",\r\n'
        b'data: "data":{"a":1}}\r\n\r\n'
    ]

    events = [event async for event in ob._iter_sse(FakeResponse(chunks))]

    assert events == [("custom", {"type": "x", "data": {"a": 1}})]


async def test_sse_parser_decodes_double_json_string():
    payload = {"type": "session.text.delta", "data": {"delta": "hi"}}
    raw = json.dumps(json.dumps(payload))
    chunks = [f"data: {raw}\n\n".encode()]

    events = [event async for event in ob._iter_sse(FakeResponse(chunks))]

    assert events == [(None, payload)]


async def test_sse_parser_rejects_non_object_event_data():
    with pytest.raises(ob.OpenCodeProtocolError, match="object"):
        ob._decode_sse_data('"[]"')


async def test_sse_parser_rejects_oversized_line():
    chunks = [b"data: " + b"x" * (ob.MAX_SSE_LINE_BYTES + 10)]

    with pytest.raises(ob.OpenCodeProtocolError, match="safety bound"):
        async for _event in ob._iter_sse(FakeResponse(chunks)):
            pass


async def test_sse_parser_rejects_incomplete_event_at_eof():
    chunks = [b'data: {"type":"x"}']  # no blank line

    with pytest.raises(ob.OpenCodeProtocolError, match="incomplete"):
        async for _event in ob._iter_sse(FakeResponse(chunks)):
            pass
