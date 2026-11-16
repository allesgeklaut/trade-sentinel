"""Offline tests for the OpenCode-native newsagent branch (app/newsagent.py).

The adapter (``app.opencode_backend.run_research``) is mocked: no live
provider, no MCP, no Exa/Mistral spend. The legacy loop's own tests stay in
``tests/test_newsagent.py``; this file pins the native branch's selection
rule, the unchanged verdict/fail-safe contract, the strict tool-trace audit,
and the additive ``usage`` / ``session_id`` audit fields.

The native branch is selected ONLY when ``mcp is None and transport is None``
AND the active backend's type is ``opencode`` — every injected/legacy path
must keep the existing loop byte-for-byte.
"""

from __future__ import annotations

import sys
import types

import pytest

from app import newsagent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HOLD = '{"decision": "HOLD", "citations": [], "rationale": "nothing material"}'
_EXIT = ('{"decision": "EXIT", "citations": [{"title": "ACME fraud probe", '
         '"source": "reuters", "date": "2026-10-31"}], '
         '"rationale": "fraud accusation"}')


def _ctx():
    return {"ticker": "ACME", "stated_thesis_condition": "ROE > 0",
            "months_held": 4.2}


def _tool_call(*, cid="call_1", status="completed", executed=True,
               name="websearch", error=None,
               output="search result text", **over):
    """The adapter's reconciled per-call shape (``_normalize_tool_call``)."""
    entry = {"id": cid, "name": name, "status": status,
             "input": {"query": "ACME news"}, "output": output,
             "error": error, "executed": executed}
    entry.update(over)
    return entry


def _legacy_trace(*, ok=True, kind="ok", name="searxng_web_search", **over):
    """The legacy loop's per-call trace shape (accepted for compatibility)."""
    entry = {"name": name, "arguments": {"query": "ACME news"}, "ok": ok,
             "kind": kind, "result_chars": 120,
             "result_head": "search result text"}
    entry.update(over)
    return entry


def _event(event_type="session.execution.succeeded", **data):
    """The adapter's event-trace shape (``_trace_entry``)."""
    return {"type": event_type, "created": 1, "data": data}


def _usage():
    return {"input_tokens": 10.0, "output_tokens": 5.0,
            "reasoning_tokens": 2.0, "cache_read_tokens": 0.0,
            "cache_write_tokens": 0.0, "total_tokens": 15.0,
            "cost_usd": 0.01}


def _envelope(**over):
    base = {
        "text": _HOLD,
        "reasoning": "",
        "backend": "oc",
        "model": "provider/model",
        "trace": [_event()],
        "turns": 1,
        "tool_calls": [],
        "usage": _usage(),
        "session_id": "ses_123",
    }
    base.update(over)
    return base


def _opencode_backend():
    return {"name": "oc", "type": "opencode", "url": "http://oc:4096",
            "model": "provider/model"}


def _active_backend(monkeypatch, backend):
    async def fake_current_backend():
        return backend

    monkeypatch.setattr(newsagent.llm_mod, "current_backend",
                        fake_current_backend)


def _native(monkeypatch, envelope=None, *, raises=None):
    """Mock the adapter call; return the captured calls."""
    calls = []

    async def fake_research(backend, messages):
        calls.append({"backend": backend, "messages": messages})
        if raises is not None:
            raise raises
        return envelope

    monkeypatch.setattr(newsagent, "_run_native_research", fake_research)
    return calls


class _FakeMcp:
    """The legacy loop's injected MCP surface."""

    def __init__(self):
        self.calls = []

    async def openai_tools(self):
        return [{"type": "function", "function": {
            "name": "searxng_web_search", "description": "web search",
            "parameters": {"type": "object",
                           "properties": {"query": {"type": "string"}},
                           "required": ["query"]}}}]

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return "search result text"

    async def close(self):
        pass


def _turn(text="", calls=None, backend="legacy", model="legacy-model"):
    return {"text": text, "tool_calls": calls or [], "backend": backend,
            "model": model, "reasoning": ""}


def _call(cid="call_1"):
    return {"id": cid, "name": "searxng_web_search",
            "arguments": {"query": "ACME news"},
            "arguments_raw": '{"query": "ACME news"}'}


def _transport(turns):
    seen = []
    it = iter(turns)

    async def _t(messages, tools):
        seen.append((list(messages), tools))
        return next(it)

    _t.seen = seen
    return _t


# ---------------------------------------------------------------------------
# The native verdict / audit contract
# ---------------------------------------------------------------------------

async def test_native_hold_records_adapter_audit(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    trace = [_event("session.tool.success", id="call_1", name="searxng_web_search",
                    executed=True, content=[{"type": "text", "text": "hit"}])]
    calls = _native(monkeypatch, _envelope(
        trace=trace, turns=2, tool_calls=[_tool_call()],
        usage={"input_tokens": 10.0, "output_tokens": 5.0,
               "reasoning_tokens": 2.0, "cache_read_tokens": 0.0,
               "cache_write_tokens": 0.0, "total_tokens": 15.0,
               "cost_usd": 0.01},
        session_id="ses_123"))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["fail_safe"] is False and rec["fail_reason"] is None
    assert rec["trace"] == trace
    assert rec["turns"] == 2 and rec["tool_calls"] == 1
    assert rec["backend"] == "oc" and rec["model"] == "provider/model"
    assert rec["usage"] == {"input_tokens": 10.0, "output_tokens": 5.0,
                            "reasoning_tokens": 2.0,
                            "cache_read_tokens": 0.0,
                            "cache_write_tokens": 0.0,
                            "total_tokens": 15.0, "cost_usd": 0.01}
    assert rec["session_id"] == "ses_123"
    assert rec["news_source"] == "opencode-keyless"
    assert rec["temperature"] == 0.6
    assert rec["prompt_version"] == "sellshadow/1-d"
    assert rec["schema"] == "newsagent-consult/1"
    assert rec["latency_ms"] >= 0
    assert len(calls) == 1 and calls[0]["backend"] == _opencode_backend()


async def test_native_exit_with_citation_parses(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(text=_EXIT,
                                   tool_calls=[_tool_call()], turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "EXIT" and rec["parsed"] is True
    assert rec["fail_safe"] is False
    assert rec["citations"][0]["title"] == "ACME fraud probe"


async def test_native_malformed_final_is_fail_safe_hold(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(text="I cannot answer that."))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is False
    assert rec["fail_safe"] is True and rec["fail_reason"]


async def test_native_adapter_raises_fail_safe_keeps_backend_identity(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, raises=RuntimeError("boom-123"))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["fail_safe"] is True
    assert rec["error_class"] == "RuntimeError"
    assert rec["error"] == "boom-123"
    assert rec["fail_reason"] == "RuntimeError: boom-123"
    # Backend identity is available even when the adapter fails.
    assert rec["backend"] == "oc" and rec["model"] == "provider/model"
    assert rec["usage"] is None and rec["session_id"] == ""


class _AdapterBoom(RuntimeError):
    """An adapter exception carrying its normalized partial error event."""

    def __init__(self):
        super().__init__("boom-partial")
        self.result = {
            "trace": [_event("session.tool.failed", id="call_1")],
            "turns": 3,
            "tool_calls": [_tool_call(status="error",
                                      error={"type": "mcp"})],
            "usage": {"input_tokens": 1.0},
            "session_id": "ses_partial",
            "backend": "oc-partial",
            "model": "provider/partial",
        }


async def test_native_adapter_exception_keeps_partial_audit(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, raises=_AdapterBoom())

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert rec["error_class"] == "_AdapterBoom"
    assert rec["error"] == "boom-partial"
    assert rec["trace"] == [_event("session.tool.failed", id="call_1")]
    assert rec["turns"] == 3 and rec["tool_calls"] == 1
    assert rec["usage"] == {"input_tokens": 1.0}
    assert rec["session_id"] == "ses_partial"
    assert rec["backend"] == "oc-partial"
    assert rec["model"] == "provider/partial"


async def test_native_adapter_error_field_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, error="OpenCodeStreamError: boom",
        trace=[_event("session.tool.failed", id="call_1")],
        turns=2, tool_calls=[_tool_call(status="streaming", executed=False)],
        usage={"input_tokens": 3.0}, session_id="ses_err",
        backend="oc-err", model="provider/err"))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["fail_safe"] is True
    assert rec["error_class"] == "AdapterError"
    assert rec["error"] == "OpenCodeStreamError: boom"
    # The error result still carries the partial durable audit.
    assert rec["trace"] == [_event("session.tool.failed", id="call_1")]
    assert rec["turns"] == 2 and rec["tool_calls"] == 1
    assert rec["usage"] == {"input_tokens": 3.0}
    assert rec["session_id"] == "ses_err"
    assert rec["backend"] == "oc-err" and rec["model"] == "provider/err"


async def test_native_all_tool_calls_failed_mcp_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD,
        tool_calls=[_tool_call(cid="call_1", status="error",
                               error={"type": "mcp"}),
                    _tool_call(cid="call_2", status="error",
                               error={"type": "mcp"})],
        turns=3))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["fail_safe"] is True
    assert "research tools unavailable" in rec["fail_reason"]


async def test_native_all_failed_args_keeps_the_model_verdict(monkeypatch):
    """The model's own unparsable arguments are loop semantics, not an
    outage — the same acceptance as the legacy loop."""
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD,
        tool_calls=[_tool_call(status="error", kind="args")],
        turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["fail_safe"] is False


async def test_native_legacy_shaped_trace_still_accepted(monkeypatch):
    """A bare call count plus the legacy per-call trace remains accepted."""
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, trace=[_legacy_trace()], turns=2, tool_calls=1))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["fail_safe"] is False
    assert rec["tool_calls"] == 1 and rec["trace"] == [_legacy_trace()]


async def test_native_partial_success_keeps_the_model_verdict(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD,
        tool_calls=[_tool_call(cid="call_1"),
                    _tool_call(cid="call_2", status="error",
                               error={"type": "mcp"})],
        turns=3))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["fail_safe"] is False


# ---------------------------------------------------------------------------
# The strict trace audit: unknown / incomplete / nonexecuted -> fail-safe
# ---------------------------------------------------------------------------

async def test_native_unknown_failure_kind_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD,
        tool_calls=[_tool_call(status="error", kind="timeout")],
        turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "unknown failure kind" in rec["fail_reason"]


async def test_native_locally_executed_mcp_completed_is_accepted(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, tool_calls=[_tool_call(executed=False)], turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is False


async def test_native_incomplete_trace_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, tool_calls=[_tool_call(status="running")], turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "incomplete" in rec["fail_reason"]


@pytest.mark.parametrize("enabled", [True, False])
async def test_native_enable_gate_does_not_require_or_obey_searxng(monkeypatch, enabled):
    _active_backend(monkeypatch, _opencode_backend())
    monkeypatch.setattr(newsagent.settings, "opencode_research_enabled", enabled)
    for url in ("", "http://legacy-search/mcp"):
        monkeypatch.setattr(newsagent.settings, "searxng_mcp_url", url)
        reason = await newsagent.research_disabled_reason()
        assert (reason is None) is enabled
        if not enabled:
            assert "OPENCODE_RESEARCH_ENABLED" in reason


async def test_native_flag_does_not_enable_legacy_research(monkeypatch):
    _active_backend(monkeypatch, {"type": "openai"})
    monkeypatch.setattr(newsagent.settings, "opencode_research_enabled", True)
    monkeypatch.setattr(newsagent.settings, "searxng_mcp_url", "")
    assert "SEARXNG_MCP_URL" in await newsagent.research_disabled_reason()


async def test_native_trace_not_a_list_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, trace={"bad": "shape"}, turns=1, tool_calls=0))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "not a list" in rec["fail_reason"]
    assert rec["trace"] == []          # the record keeps a list-shaped trace


async def test_native_tool_calls_not_a_list_or_count_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, trace=[], turns=1, tool_calls="1"))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "invalid tool_calls count" in rec["fail_reason"]


async def test_native_non_object_tool_call_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, tool_calls=["not-a-call"], turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "not an object" in rec["fail_reason"]


async def test_native_zero_turns_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, tool_calls=[_tool_call()], turns=0))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "no turns" in rec["fail_reason"]


async def test_native_invalid_turns_count_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, tool_calls=[_tool_call()], turns="2"))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "invalid turns count" in rec["fail_reason"]


async def test_native_hang_guard_exceeded_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(
        text=_HOLD, tool_calls=[_tool_call()],
        turns=newsagent.HANG_GUARD_TURNS + 1))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert "exceeded the hang guard" in rec["fail_reason"]


async def test_native_non_json_safe_usage_is_nulled(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(usage={"cost_usd": float("nan")}))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["usage"] is None


async def test_native_none_session_id_is_empty(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(session_id=None))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["session_id"] == ""


async def test_native_adapter_non_dict_is_fail_safe(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, ["not", "a", "dict"])

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True
    assert rec["error_class"] == "TypeError"
    assert rec["backend"] == "oc" and rec["model"] == "provider/model"


# ---------------------------------------------------------------------------
# Selection: native only for (mcp is None, transport is None, type=opencode)
# ---------------------------------------------------------------------------

async def test_native_does_not_require_searxng_mcp_url(monkeypatch):
    """Native keyless research has no MCP dependency; drivers have a separate flag."""
    _active_backend(monkeypatch, _opencode_backend())
    monkeypatch.setattr(newsagent.settings, "searxng_mcp_url", "")
    _native(monkeypatch, _envelope(tool_calls=[_tool_call()], turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["error_class"] is None
    assert rec["backend"] == "oc"


async def test_injected_mcp_and_transport_keep_the_legacy_loop(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    calls = _native(monkeypatch, _envelope())   # must NOT be used
    mcp = _FakeMcp()
    transport = _transport([_turn(calls=[_call()]), _turn(text=_HOLD)])

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01",
                                    mcp=mcp, transport=transport)

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["tool_calls"] == 1 and rec["turns"] == 2
    assert rec["backend"] == "legacy" and rec["model"] == "legacy-model"
    assert calls == []                          # native adapter never called
    assert mcp.calls == [("searxng_web_search", {"query": "ACME news"})]


async def test_mcp_injection_alone_keeps_the_legacy_loop(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    calls = _native(monkeypatch, _envelope())   # must NOT be used

    async def fake_default_transport(messages, tools):
        return _turn(text=_HOLD)

    monkeypatch.setattr(newsagent, "_default_transport", fake_default_transport)
    mcp = _FakeMcp()

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01",
                                    mcp=mcp)

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["backend"] == "legacy"
    assert calls == []


async def test_transport_only_keeps_the_legacy_config_gate(monkeypatch):
    """A transport-only injection is a legacy path: with no MCP URL it keeps
    the existing ConfigError fail-safe instead of entering the native branch."""
    _active_backend(monkeypatch, _opencode_backend())
    calls = _native(monkeypatch, _envelope())   # must NOT be used
    monkeypatch.setattr(newsagent.settings, "searxng_mcp_url", "")

    rec = await newsagent.run_agent(
        _ctx(), event_id="D:ACME:2026-11-01",
        transport=_transport([_turn(text=_HOLD)]))

    assert rec["fail_safe"] is True
    assert rec["error_class"] == "ConfigError"
    assert "searxng_mcp_url not configured" in rec["fail_reason"]
    assert calls == []


async def test_non_opencode_backend_keeps_the_legacy_loop(monkeypatch):
    _active_backend(monkeypatch, {"name": "legacy", "type": "ollama",
                                  "url": "http://test:11434", "model": "m1"})
    calls = _native(monkeypatch, _envelope())   # must NOT be used
    mcp = _FakeMcp()
    transport = _transport([_turn(text=_HOLD)])

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01",
                                    mcp=mcp, transport=transport)

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["backend"] == "legacy"
    assert calls == []


async def test_native_adapter_call_signature_and_frozen_prompt(monkeypatch):
    """The lazy adapter import receives the active backend, the frozen
    prompt messages, temperature=0.6 and the hang-guard ceiling."""
    _active_backend(monkeypatch, _opencode_backend())
    captured = {}

    async def run_research(backend, messages, *, temperature,
                           hang_guard_turns):
        captured["backend"] = backend
        captured["messages"] = messages
        captured["temperature"] = temperature
        captured["hang_guard_turns"] = hang_guard_turns
        return _envelope()

    mod = types.ModuleType("app.opencode_backend")
    mod.run_research = run_research
    monkeypatch.setitem(sys.modules, "app.opencode_backend", mod)
    import app
    monkeypatch.setattr(app, "opencode_backend", mod, raising=False)

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD"
    assert captured["backend"] == _opencode_backend()
    assert captured["temperature"] == 0.6
    assert captured["hang_guard_turns"] == 50
    msgs = captured["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "prompt-version: sellshadow/1-d" in msgs[1]["content"]
    assert "ACME" in msgs[1]["content"]


# ---------------------------------------------------------------------------
# Additive audit fields on the legacy paths + the ledger context
# ---------------------------------------------------------------------------

async def test_legacy_record_has_empty_usage_and_session_id(monkeypatch):
    mcp = _FakeMcp()
    transport = _transport([_turn(text=_HOLD)])

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01",
                                    mcp=mcp, transport=transport)

    assert rec["decision"] == "HOLD"
    assert rec["usage"] is None
    assert rec["session_id"] == ""


async def test_manual_consult_ledger_context_carries_usage_and_session(
        monkeypatch, tmp_path):
    async def fake_last_session():
        return "2026-11-01"

    async def fake_snapshot(as_of, limit=None):
        return ([{"ticker": "AAA"}], {"AAA": {"books": {}}})

    async def fake_run_agent(ctx, *, event_id, mcp=None, transport=None):
        return {
            "schema": "newsagent-consult/1", "event_id": event_id,
            "event_type": "D", "prompt_version": "sellshadow/1-d",
            "temperature": 0.6, "reasoning_effort": "",
            "decision": "HOLD", "rationale": "r", "citations": [],
            "parsed": True, "fail_safe": False, "fail_reason": None,
            "error": None, "error_class": None, "latency_ms": 1.0,
            "turns": 2, "tool_calls": 1, "trace": [_event()],
            "news_source": "searxng-mcp", "backend": "oc",
            "model": "provider/model",
            "usage": {"input_tokens": 10.0}, "session_id": "ses_123",
        }

    captured = {}

    async def fake_record(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(newsagent, "_last_session_date", fake_last_session)
    monkeypatch.setattr(newsagent, "_book_snapshot", fake_snapshot)
    monkeypatch.setattr(newsagent, "run_agent", fake_run_agent)
    monkeypatch.setattr(newsagent, "_record_ledger_row", fake_record)
    monkeypatch.setattr(newsagent.settings, "searxng_mcp_url", "http://fake")

    result = await newsagent.run_manual_consult(
        "AAA", as_of="2026-11-01", out_dir=str(tmp_path))

    assert result["ok"] is True
    assert captured["context"]["usage"] == {"input_tokens": 10.0}
    assert captured["context"]["session_id"] == "ses_123"
    assert captured["context"]["trace"] == [_event()]
