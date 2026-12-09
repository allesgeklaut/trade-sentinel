"""Offline tests for the OpenCode-only newsagent (app/newsagent.py).

The adapter (``app.opencode_backend.run_research``) is mocked: no live
provider, no external search service, no keyed-search or paid-route spend. This file
pins the native branch's backend selection, the frozen prompt + the
unchanged verdict/fail-safe parser, the strict tool-trace audit, and the
additive ``usage`` / ``session_id`` audit fields.

The native branch is selected ONLY when the active backend's type is
``opencode``; with no active OpenCode backend ``run_agent`` returns a
ConfigError fail-safe record.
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


# ---------------------------------------------------------------------------
# The native verdict / audit contract
# ---------------------------------------------------------------------------

async def test_native_hold_records_adapter_audit(monkeypatch):
    _active_backend(monkeypatch, _opencode_backend())
    trace = [_event("session.tool.success", id="call_1", name="websearch",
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
async def test_native_enable_gate_is_opencode_research_enabled(monkeypatch, enabled):
    _active_backend(monkeypatch, _opencode_backend())
    monkeypatch.setattr(newsagent.settings, "opencode_research_enabled", enabled)
    reason = await newsagent.research_disabled_reason()
    assert (reason is None) is enabled
    if not enabled:
        assert "OPENCODE_RESEARCH_ENABLED" in reason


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
# Selection: native only for an active opencode-type backend
# ---------------------------------------------------------------------------

async def test_native_run_needs_no_external_search_url(monkeypatch):
    """Native keyless research has no external search dependency; the
    drivers' enable flag is separate."""
    _active_backend(monkeypatch, _opencode_backend())
    _native(monkeypatch, _envelope(tool_calls=[_tool_call()], turns=2))

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["decision"] == "HOLD" and rec["parsed"] is True
    assert rec["error_class"] is None
    assert rec["backend"] == "oc"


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
# Additive audit fields + the ledger context
# ---------------------------------------------------------------------------

async def test_manual_consult_ledger_context_carries_usage_and_session(
        monkeypatch, tmp_path):
    async def fake_last_session():
        return "2026-11-01"

    async def fake_snapshot(as_of, limit=None):
        return ([{"ticker": "AAA"}], {"AAA": {"books": {}}})

    async def fake_run_agent(ctx, *, event_id):
        return {
            "schema": "newsagent-consult/1", "event_id": event_id,
            "event_type": "D", "prompt_version": "sellshadow/1-d",
            "temperature": 0.6, "reasoning_effort": "",
            "decision": "HOLD", "rationale": "r", "citations": [],
            "parsed": True, "fail_safe": False, "fail_reason": None,
            "error": None, "error_class": None, "latency_ms": 1.0,
            "turns": 2, "tool_calls": 1, "trace": [_event()],
            "news_source": "opencode-keyless", "backend": "oc",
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
    monkeypatch.setattr(newsagent.settings, "opencode_research_enabled", True)

    result = await newsagent.run_manual_consult(
        "AAA", as_of="2026-11-01", out_dir=str(tmp_path))

    assert result["ok"] is True
    assert captured["context"]["usage"] == {"input_tokens": 10.0}
    assert captured["context"]["session_id"] == "ses_123"
    assert captured["context"]["trace"] == [_event()]


# ---------------------------------------------------------------------------
# The frozen verdict parser (parse_verdict units, moved from
# tests/test_newsagent.py when the legacy loop was removed)
# ---------------------------------------------------------------------------

def test_parse_verdict_exit_requires_citations():
    out = newsagent.parse_verdict(_EXIT)
    assert out["decision"] == "EXIT" and out["parsed"] is True
    bad = newsagent.parse_verdict('{"decision": "EXIT", "citations": []}')
    assert bad["fail_safe"] is True and bad["decision"] == "HOLD"


def test_parse_verdict_hold_accepts_empty_citations():
    out = newsagent.parse_verdict(_HOLD)
    assert out["decision"] == "HOLD" and out["citations"] == []


def test_parse_verdict_lowercase_uppered():
    out = newsagent.parse_verdict('{"decision": "hold", "citations": []}')
    assert out["decision"] == "HOLD" and out["parsed"] is True


def test_parse_verdict_garbage_is_fail_safe():
    for text in ("", "no json", "{broken", '["not", "object"]',
                 '{"decision": "MAYBE"}'):
        out = newsagent.parse_verdict(text)
        assert out["fail_safe"] is True and out["decision"] == "HOLD"


def test_parse_verdict_non_list_citations_treated_as_empty():
    out = newsagent.parse_verdict(
        '{"decision": "EXIT", "citations": "oops", "rationale": "x"}')
    assert out["fail_safe"] is True  # EXIT without a real citations list


# ---------------------------------------------------------------------------
# Selection: no active OpenCode backend -> ConfigError fail-safe record
# ---------------------------------------------------------------------------

async def test_no_active_opencode_backend_is_config_fail_safe(monkeypatch):
    async def none_backend():
        return {"name": "other", "type": "other"}

    monkeypatch.setattr(newsagent.llm_mod, "current_backend", none_backend)
    calls = _native(monkeypatch, _envelope())   # must NOT be used

    rec = await newsagent.run_agent(_ctx(), event_id="D:ACME:2026-11-01")

    assert rec["fail_safe"] is True and rec["decision"] == "HOLD"
    assert rec["error_class"] == "ConfigError"
    assert "no active OpenCode backend" in rec["fail_reason"]
    assert rec["turns"] == 0 and rec["tool_calls"] == 0 and rec["trace"] == []
    assert rec["news_source"] == "opencode-keyless"
    assert calls == []                          # native adapter never called
