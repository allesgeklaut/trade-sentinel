"""Offline API tests for the type-D news-agent routes in app/main.py:
``POST /api/news/consult``, ``GET /api/news/decisions/{event_id}``, and the
background full scan ``POST /api/news/scan`` + ``GET /api/news/scan/status``.

Zero network: the OpenCode research adapter is mocked
(``newsagent._run_native_research``) and the active backend is pinned to an
opencode-type one; the DB is in-memory SQLite (the temp-DB pattern from
test_newsagent_nightly.py) — main.py and newsagent.py bind ``Session`` at
import time, so both are patched, plus ``app.db`` for selllayer's
append-only recorder.

Covered:
  (a) POST /api/news/consult happy path: 200, the full response shape, the
      4-part ``:m`` event_id, exactly one appended shadow ledger row (all
      fill columns NULL); ``as_of: null`` defaults to the last session;
  (b) knob-off -> the honest disabled response (200, ok:false, the exact
      reason, zero rows); unknown ticker -> 200 ok:false with the reason;
      malformed as_of / empty ticker -> 422;
  (c) a fail-safe agent record IS a valid 200 response — the route never
      500s on an agent failure;
  (d) GET /api/news/decisions/{event_id}: 200 with the context JSON parsed
      (position/citations/trace) plus decision/rationale/parsed/fail_safe/
      decided_at; an honest 404 for unknown ids AND for non-D event_ids
      (this is the news-agent view, not the A/B/C ledger).
  (e) the route-level in-flight lock: two CONCURRENT consults for one
      ticker — the first completes, the second gets 200 ok:false with the
      already-running reason and NO second ledger row; the lock releases
      after completion AND after an internal failure (run_manual_consult
      raising once still never 500s the route), so the next consult succeeds.
  (f) POST /api/news/scan starts the background full scan over the UNION of
      both paper books (fresh=True :m semantics): {ok, started, total} with
      total = the union size; GET /api/news/scan/status then shows running
      with progress and finally the completed results (one per name, the
      shared name ONCE); a second start while running is refused honestly;
      the scan refuses while a consult is in flight; the consult route
      refuses while a scan runs (mutual exclusion both ways); knob-off
      answers the same disabled reason and starts nothing; a fresh process
      reports running false / total 0; a per-name failure lands in errors[]
      and the route never 500s.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import StaticPool, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import main, newsagent
from app.config import settings
from app.db import (
    Base,
    Candle,
    DailyCorePosition,
    LlmSellDecision,
    MonthlyAccount,
    MonthlyPosition,
    SimAccount,
)

AS_OF = "2026-03-06"

_HOLD = '{"decision": "HOLD", "citations": [], "rationale": "nothing material"}'


def _opencode_backend_dict():
    return {"name": "oc", "type": "opencode", "url": "http://oc:4096",
            "model": "provider/model"}


def _tool_event(**over):
    entry = {"type": "session.tool.success", "created": 1,
             "data": {"id": "call_1", "name": "websearch", "executed": True}}
    entry.update(over)
    return entry


def _native_call(**over):
    entry = {"id": "call_1", "name": "websearch", "status": "completed",
             "input": {"query": "AAA news"}, "output": "search result text",
             "error": None, "executed": True}
    entry.update(over)
    return entry


def _envelope(text=_HOLD, **over):
    base = {
        "text": text,
        "reasoning": "",
        "backend": "oc",
        "model": "provider/model",
        "trace": [_tool_event()],
        "turns": 2,
        "tool_calls": [_native_call()],
        "usage": {"input_tokens": 10.0, "output_tokens": 5.0},
        "session_id": "ses_test",
    }
    base.update(over)
    return base


async def _research_ok(backend, messages):
    return _envelope()


def _blocking_research(release: asyncio.Event):
    """A mocked adapter whose FIRST call blocks until ``release`` is set —
    holds the background scan mid-run."""
    state = {"n": 0}

    async def fake(backend, messages):
        state["n"] += 1
        if state["n"] == 1:
            await release.wait()
        return _envelope()
    return fake


# ---------------------------------------------------------------------------
# Fixtures / helpers (the temp-DB pattern from test_newsagent_nightly.py)
# ---------------------------------------------------------------------------

@pytest.fixture
async def mem_db(monkeypatch):
    """In-memory SQLite for every module the routes touch. main.py and
    newsagent.py bind ``Session`` at import time, so patch both (app.db /
    selllayer resolve it at call time, which covers the recorder)."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    import app.db as db_mod
    monkeypatch.setattr(newsagent, "Session", session_factory)
    monkeypatch.setattr(db_mod, "Session", session_factory)
    monkeypatch.setattr(main, "Session", session_factory)

    async with session_factory() as s:
        s.add(SimAccount(id=1, cash=100_000.0))
        s.add(MonthlyAccount(id=1, cash=100_000.0))
        await s.commit()
    yield session_factory
    await engine.dispose()


@pytest.fixture
def armed(monkeypatch):
    """The D knob ON: OPENCODE_RESEARCH_ENABLED set plus an active
    opencode-type backend."""
    monkeypatch.setattr(settings, "opencode_research_enabled", True)

    async def fake_current_backend():
        return _opencode_backend_dict()

    monkeypatch.setattr(newsagent.llm_mod, "current_backend",
                        fake_current_backend)


@pytest.fixture
def fake_agent(monkeypatch):
    """The offline agent seam: the native research adapter mocked to a
    canned HOLD run, so every consult succeeds without a live provider."""
    monkeypatch.setattr(newsagent, "_run_native_research", _research_ok)


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://test") as c:
        yield c


async def _seed_book(mem_db, tickers=("AAA",)):
    """One monthly-book position per ticker + one stored candle session
    (AS_OF) so the as-of default and the close lookup resolve."""
    async with mem_db() as s:
        for t in tickers:
            s.add(MonthlyPosition(ticker=t, shares=100.0, avg_cost=100.0,
                                  opened_at=datetime(2026, 1, 5)))
            s.add(Candle(ticker=t, timestamp=datetime(2026, 3, 6), open=100.0,
                         high=101.0, low=99.0, close=100.5, volume=1e6))
        await s.commit()


@pytest.mark.parametrize("enabled", [True, False])
async def test_opencode_http_scan_and_manual_native_mode(
        client, mem_db, scan_env, monkeypatch, enabled):
    from tests.test_newsagent_opencode import _envelope, _opencode_backend

    await _seed_book(mem_db)
    monkeypatch.setattr(settings, "opencode_research_enabled", enabled)

    async def backend():
        return _opencode_backend()

    async def research(*args):
        return _envelope()

    monkeypatch.setattr(newsagent.llm_mod, "current_backend", backend)
    monkeypatch.setattr(newsagent, "_run_native_research", research)
    manual = (await client.post("/api/news/consult", json={"ticker": "AAA"})).json()
    scan = (await client.post("/api/news/scan")).json()
    if enabled:
        assert manual["ok"], manual
        assert scan["ok"] and scan["started"], scan
        finished = await _wait_scan(client)
        assert not finished["errors"], finished
        async with mem_db() as session:
            rows = (await session.scalars(select(LlmSellDecision))).all()
        assert len(rows) == 2
        assert all(json.loads(row.context)["news_source"] == "opencode-keyless" for row in rows)
    else:
        assert not manual["ok"] and "OPENCODE_RESEARCH_ENABLED" in manual["reason"]
        assert not scan["ok"] and "OPENCODE_RESEARCH_ENABLED" in scan["reason"]


async def _seed_books(mem_db, monthly=("AAA",), daily=("AAA", "BBB")):
    """The UNION seed (same as test_newsagent_nightly): monthly positions
    for ``monthly``, daily-core positions for ``daily`` + one candle each."""
    async with mem_db() as s:
        for t in monthly:
            s.add(MonthlyPosition(ticker=t, shares=100.0, avg_cost=100.0,
                                  opened_at=datetime(2026, 1, 5)))
        for t in daily:
            s.add(DailyCorePosition(ticker=t, shares=50.0, avg_cost=200.0,
                                    opened_at=datetime(2026, 2, 10)))
        for t in sorted(set(monthly) | set(daily)):
            s.add(Candle(ticker=t, timestamp=datetime(2026, 3, 6), open=100.0,
                         high=101.0, low=99.0, close=100.5, volume=1e6))
        await s.commit()


_SCAN_STATE_RESET = {
    "running": False, "started_at": None, "finished_at": None,
    "as_of": None, "total": 0, "done": 0, "current": None,
    "results": [], "errors": [],
}


@pytest.fixture
def scan_env(monkeypatch, tmp_path):
    """Hermetic scan-route environment: the news artifact dir goes to tmp,
    and the module-level scan state + in-flight set are reset before and
    after each test (a fresh process reports running false / total 0)."""
    monkeypatch.setattr(settings, "sim_news_out_dir", str(tmp_path / "news-out"))
    main._NEWS_CONSULT_IN_FLIGHT.clear()
    main._NEWS_SCAN_STATE.update(_SCAN_STATE_RESET)
    yield tmp_path
    task = main._NEWS_SCAN_TASK
    if task is not None and not task.done():
        task.cancel()
    main._NEWS_CONSULT_IN_FLIGHT.clear()
    main._NEWS_SCAN_STATE.update(_SCAN_STATE_RESET)


async def _wait_scan(client, timeout=30) -> dict:
    """Poll GET /api/news/scan/status until the background scan finishes."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = (await client.get("/api/news/scan/status")).json()
        if not st["running"]:
            return st
        await asyncio.sleep(0.05)
    raise AssertionError("the background scan did not finish in time")


async def _ledger_rows(mem_db) -> list:
    async with mem_db() as s:
        return (await s.scalars(
            select(LlmSellDecision).order_by(LlmSellDecision.id))).all()


# ---------------------------------------------------------------------------
# POST /api/news/consult
# ---------------------------------------------------------------------------

class TestNewsConsultRoute:
    async def test_happy_path(self, mem_db, armed, fake_agent, client):
        await _seed_book(mem_db)
        r = await client.post("/api/news/consult",
                              json={"ticker": "AAA", "as_of": AS_OF})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert {"ok", "decision", "rationale", "citations", "turns",
                "tool_calls", "latency_ms", "fail_safe", "fail_reason",
                "event_id", "model", "backend"} <= set(body)
        assert body["event_id"] == f"D:AAA:{AS_OF}:m"   # the 4-part :m marker
        assert body["decision"] == "HOLD" and body["fail_safe"] is False
        assert body["fail_reason"] is None
        assert body["tool_calls"] == 1 and body["turns"] == 2
        assert body["rationale"] == "nothing material"
        assert isinstance(body["citations"], list)
        assert body["model"] and body["backend"]
        # exactly ONE appended shadow ledger row, fills NULL
        rows = await _ledger_rows(mem_db)
        assert len(rows) == 1
        row = rows[0]
        assert row.event_id == f"D:AAA:{AS_OF}:m"
        assert row.event_type == "D" and row.engine == "monthly"
        assert row.ticker == "AAA" and row.session_date == AS_OF
        assert row.filled_at is None and row.shares is None
        assert row.price is None and row.cash_after is None

    async def test_as_of_null_defaults_to_last_session(self, mem_db, armed,
                                                       fake_agent, client):
        await _seed_book(mem_db)
        r = await client.post("/api/news/consult", json={"ticker": "AAA"})
        assert r.status_code == 200
        assert r.json()["ok"] is True
        assert r.json()["event_id"] == f"D:AAA:{AS_OF}:m"

    async def test_ticker_case_insensitive(self, mem_db, armed, fake_agent,
                                           client):
        await _seed_book(mem_db)
        r = await client.post("/api/news/consult",
                              json={"ticker": " aaa ", "as_of": AS_OF})
        assert r.status_code == 200 and r.json()["ok"] is True
        assert r.json()["event_id"] == f"D:AAA:{AS_OF}:m"

    async def test_knob_off_disabled_response(self, mem_db, monkeypatch,
                                               client):
        monkeypatch.setattr(settings, "opencode_research_enabled", False)
        await _seed_book(mem_db)
        r = await client.post("/api/news/consult",
                              json={"ticker": "AAA", "as_of": AS_OF})
        assert r.status_code == 200                     # honest, not an error
        assert r.json() == {
            "ok": False,
            "reason": "the D step is disabled — OPENCODE_RESEARCH_ENABLED is not set",
        }
        assert await _ledger_rows(mem_db) == []         # zero DB writes

    async def test_unknown_ticker(self, mem_db, armed, fake_agent, client):
        await _seed_book(mem_db)
        r = await client.post("/api/news/consult",
                              json={"ticker": "ZZZ", "as_of": AS_OF})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False
        assert "not held in either paper book" in body["reason"]
        assert "ZZZ" in body["reason"]
        assert await _ledger_rows(mem_db) == []

    async def test_fail_safe_record_is_a_valid_response(self, mem_db, armed,
                                                         monkeypatch, client):
        """The route NEVER 500s on an agent failure — a fail-safe record is
        a valid 200 response (and lands in the ledger as fail-safe)."""
        await _seed_book(mem_db)

        async def boom(backend, messages):
            raise RuntimeError("proxy down")

        monkeypatch.setattr(newsagent, "_run_native_research", boom)
        r = await client.post("/api/news/consult",
                              json={"ticker": "AAA", "as_of": AS_OF})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["fail_safe"] is True
        assert body["decision"] == "HOLD"
        assert body["fail_reason"] and "proxy down" in body["fail_reason"]
        assert body["event_id"] == f"D:AAA:{AS_OF}:m"
        rows = await _ledger_rows(mem_db)
        assert len(rows) == 1 and rows[0].fail_safe is True
        assert rows[0].event_id == f"D:AAA:{AS_OF}:m"

    async def test_bad_as_of_and_empty_ticker_are_422(self, mem_db, armed,
                                                      fake_agent, client):
        await _seed_book(mem_db)
        r = await client.post("/api/news/consult",
                              json={"ticker": "AAA", "as_of": "03/06/2026"})
        assert r.status_code == 422
        r = await client.post("/api/news/consult", json={"ticker": "   "})
        assert r.status_code == 422
        assert await _ledger_rows(mem_db) == []

    async def test_concurrent_consult_for_same_ticker_is_refused(
            self, mem_db, armed, fake_agent, monkeypatch, client):
        """Two CONCURRENT consults for one ticker: the first completes, the
        second is refused with the already-running reason and NO second
        ledger row (the route-level in-flight lock — the client-side
        disable-during-run alone cannot stop another tab or a re-click)."""
        await _seed_book(mem_db)
        real = newsagent.run_manual_consult
        started = asyncio.Event()
        release = asyncio.Event()
        calls = {"n": 0}

        async def slow(ticker, **kwargs):
            calls["n"] += 1
            started.set()
            await release.wait()          # hold the lock while request 2 lands
            return await real(ticker, **kwargs)

        monkeypatch.setattr(newsagent, "run_manual_consult", slow)
        first = asyncio.create_task(client.post(
            "/api/news/consult", json={"ticker": "AAA", "as_of": AS_OF}))
        await asyncio.wait_for(started.wait(), timeout=5)
        second = await client.post("/api/news/consult",
                                   json={"ticker": "AAA", "as_of": AS_OF})
        assert second.status_code == 200            # honest refusal, not an error
        body = second.json()
        assert body["ok"] is False
        assert "already running" in body["reason"] and "AAA" in body["reason"]
        release.set()
        r1 = await asyncio.wait_for(first, timeout=30)
        assert r1.status_code == 200 and r1.json()["ok"] is True
        assert calls["n"] == 1                      # only ONE real consult ran
        rows = await _ledger_rows(mem_db)
        assert len(rows) == 1                       # NO second ledger row
        assert rows[0].event_id == f"D:AAA:{AS_OF}:m"
        assert main._NEWS_CONSULT_IN_FLIGHT == set()

    async def test_lock_releases_after_completion(self, mem_db, armed,
                                                  fake_agent, client):
        """After a consult completes, the same ticker consults again fine
        (the lock is released in a finally, not held forever)."""
        await _seed_book(mem_db)
        for _ in range(2):
            r = await client.post("/api/news/consult",
                                  json={"ticker": "AAA", "as_of": AS_OF})
            assert r.status_code == 200 and r.json()["ok"] is True
        rows = await _ledger_rows(mem_db)
        assert len(rows) == 2
        assert main._NEWS_CONSULT_IN_FLIGHT == set()

    async def test_lock_releases_after_internal_failure(self, mem_db, armed,
                                                        fake_agent, monkeypatch,
                                                        client):
        """run_manual_consult raising once must NOT 500 the route (the
        never-500s contract holds) and must NOT wedge the lock: the next
        consult for the same ticker succeeds."""
        await _seed_book(mem_db)
        real = newsagent.run_manual_consult
        calls = {"n": 0}

        async def flaky(ticker, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return await real(ticker, **kwargs)

        monkeypatch.setattr(newsagent, "run_manual_consult", flaky)
        r1 = await client.post("/api/news/consult",
                               json={"ticker": "AAA", "as_of": AS_OF})
        assert r1.status_code == 200               # the route never 500s
        assert r1.json()["ok"] is False
        assert "boom" in r1.json()["reason"]
        assert await _ledger_rows(mem_db) == []
        assert main._NEWS_CONSULT_IN_FLIGHT == set()
        r2 = await client.post("/api/news/consult",
                               json={"ticker": "AAA", "as_of": AS_OF})
        assert r2.status_code == 200 and r2.json()["ok"] is True
        rows = await _ledger_rows(mem_db)
        assert len(rows) == 1
        assert main._NEWS_CONSULT_IN_FLIGHT == set()


# ---------------------------------------------------------------------------
# GET /api/news/decisions/{event_id}
# ---------------------------------------------------------------------------

class TestNewsDecisionRoute:
    async def _consult(self, client):
        r = await client.post("/api/news/consult",
                              json={"ticker": "AAA", "as_of": AS_OF})
        assert r.status_code == 200 and r.json()["ok"] is True
        return r.json()["event_id"]

    async def test_200_with_parsed_context(self, mem_db, armed, fake_agent,
                                           client):
        await _seed_book(mem_db)
        event_id = await self._consult(client)
        assert event_id == f"D:AAA:{AS_OF}:m"
        r = await client.get(f"/api/news/decisions/{event_id}")
        assert r.status_code == 200
        body = r.json()
        assert body["event_id"] == event_id
        assert body["event_type"] == "D" and body["engine"] == "monthly"
        assert body["ticker"] == "AAA" and body["session_date"] == AS_OF
        assert body["decision"] == "HOLD" and body["parsed"] is True
        assert body["fail_safe"] is False and body["fail_reason"] is None
        assert body["rationale"] == "nothing material"
        assert body["decided_at"]                  # ISO string
        ctx = body["context"]                      # parsed, not raw JSON
        assert isinstance(ctx, dict)
        assert ctx["position"]["ticker"] == "AAA"
        assert isinstance(ctx["citations"], list)
        assert len(ctx["trace"]) == 1
        assert ctx["news_source"] == "opencode-keyless"
        assert ctx["position"]["entry"]["price"] == 100.0

    async def test_honest_404_for_unknown_id(self, mem_db, client):
        r = await client.get("/api/news/decisions/D:NOPE:2026-03-06:m")
        assert r.status_code == 404
        assert "no type-D decision" in r.json()["detail"]

    async def test_refuses_non_d_event_ids(self, mem_db, armed, fake_agent,
                                           client):
        """Only event_type "D" rows answer — this is the news-agent view,
        not the A/B/C ledger."""
        await _seed_book(mem_db)
        async with mem_db() as s:
            s.add(LlmSellDecision(
                decided_at=datetime(2026, 3, 6, 23, 0, tzinfo=UTC),
                session_date=AS_OF, event_type="A", engine="sim",
                event_id="A:AAA:2026-03-06", ticker="AAA", decision="DEFER",
                rationale="x", prompt_version="sellshadow/1", parsed=True,
                fail_safe=False, fail_reason=None, context="{}",
                engine_branch="{}", backend="test", model="m1", latency_ms=1.0))
            await s.commit()
        r = await client.get("/api/news/decisions/A:AAA:2026-03-06")
        assert r.status_code == 404
        # an un-stored nightly 3-part D id is just an unknown id here
        r = await client.get(f"/api/news/decisions/D:AAA:{AS_OF}")
        assert r.status_code == 404

    async def test_stored_nightly_d_row_answers(self, mem_db, armed, client):
        """A stored NIGHTLY 3-part D row is also a type-D row and answers
        (the view serves the whole D track, nightly and manual)."""
        await _seed_book(mem_db)
        async with mem_db() as s:
            s.add(LlmSellDecision(
                decided_at=datetime(2026, 3, 6, 23, 1, tzinfo=UTC),
                session_date=AS_OF, event_type="D", engine="monthly",
                event_id=f"D:AAA:{AS_OF}", ticker="AAA", decision="HOLD",
                rationale="nightly row", prompt_version="sellshadow/1-d",
                parsed=True, fail_safe=False, fail_reason=None,
                context=json.dumps({"position": {"ticker": "AAA"},
                                    "citations": [], "trace": []}),
                engine_branch="{}", backend="test", model="m1",
                latency_ms=1.0))
            await s.commit()
        r = await client.get(f"/api/news/decisions/D:AAA:{AS_OF}")
        assert r.status_code == 200
        body = r.json()
        assert body["event_id"] == f"D:AAA:{AS_OF}"
        assert body["context"]["position"]["ticker"] == "AAA"
        assert body["rationale"] == "nightly row"


# ---------------------------------------------------------------------------
# (f) POST /api/news/scan + GET /api/news/scan/status — the background scan
# ---------------------------------------------------------------------------

class TestNewsScanRoute:
    async def test_start_then_status_completes_with_union_results(
            self, mem_db, armed, fake_agent, client, scan_env):
        await _seed_books(mem_db, monthly=("AAA",), daily=("AAA", "BBB"))
        r = await client.post("/api/news/scan")
        assert r.status_code == 200
        assert r.json() == {"ok": True, "started": True, "total": 2}
        st = await _wait_scan(client)
        assert st["running"] is False
        assert st["as_of"] == AS_OF
        assert st["total"] == 2 and st["done"] == 2 and st["current"] is None
        assert st["started_at"] and st["finished_at"]
        assert st["errors"] == []
        assert sorted(x["ticker"] for x in st["results"]) == ["AAA", "BBB"]
        assert all(x["decision"] == "HOLD" and x["fail_safe"] is False
                   for x in st["results"])
        # fresh=True manual semantics: 4-part :m ids, never deduped
        assert all(x["event_id"].endswith(f":{AS_OF}:m") for x in st["results"])
        # one ledger row per UNION name — the shared AAA consulted ONCE
        rows = await _ledger_rows(mem_db)
        assert sorted(row.ticker for row in rows) == ["AAA", "BBB"]
        aaa = [row for row in rows if row.ticker == "AAA"]
        assert len(aaa) == 1 and aaa[0].event_id == f"D:AAA:{AS_OF}:m"
        assert aaa[0].engine == "monthly" and aaa[0].event_type == "D"
        assert aaa[0].filled_at is None and aaa[0].shares is None
        assert aaa[0].price is None and aaa[0].cash_after is None

    async def test_status_running_with_progress_then_refuses_second_start(
            self, mem_db, armed, fake_agent, client, scan_env, monkeypatch):
        await _seed_books(mem_db, monthly=("AAA",), daily=("BBB",))
        release = asyncio.Event()
        monkeypatch.setattr(newsagent, "_run_native_research",
                            _blocking_research(release))
        r1 = await client.post("/api/news/scan")
        assert r1.status_code == 200
        assert r1.json() == {"ok": True, "started": True, "total": 2}
        # while the scan runs: the status shows it, a second start refuses
        st = (await client.get("/api/news/scan/status")).json()
        assert st["running"] is True and st["total"] == 2
        assert st["as_of"] == AS_OF and st["started_at"] and st["results"] == []
        r2 = await client.post("/api/news/scan")
        assert r2.status_code == 200                  # honest, not an error
        assert r2.json() == {"ok": False,
                             "reason": "a full scan is already running"}
        release.set()
        st = await _wait_scan(client)
        assert st["running"] is False and st["done"] == 2
        assert len(st["results"]) == 2 and st["errors"] == []

    async def test_scan_refuses_while_a_consult_is_in_flight(
            self, mem_db, armed, fake_agent, client, scan_env, monkeypatch):
        await _seed_books(mem_db, monthly=("AAA",), daily=("BBB",))
        real = newsagent.run_manual_consult
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow(ticker, **kwargs):
            started.set()
            await release.wait()          # hold the in-flight lock
            return await real(ticker, **kwargs)

        monkeypatch.setattr(newsagent, "run_manual_consult", slow)
        first = asyncio.create_task(client.post(
            "/api/news/consult", json={"ticker": "AAA", "as_of": AS_OF}))
        await asyncio.wait_for(started.wait(), timeout=5)
        r = await client.post("/api/news/scan")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False
        assert body["reason"] == "a consult is in flight — wait for it to finish"
        assert await _ledger_rows(mem_db) == []    # nothing was started
        release.set()
        r1 = await asyncio.wait_for(first, timeout=30)
        assert r1.status_code == 200 and r1.json()["ok"] is True
        # once the consult finished, the scan starts fine
        r2 = await client.post("/api/news/scan")
        assert r2.json() == {"ok": True, "started": True, "total": 2}
        st = await _wait_scan(client)
        assert st["running"] is False and len(st["results"]) == 2

    async def test_consult_refused_while_scan_runs(
            self, mem_db, armed, client, scan_env, monkeypatch):
        await _seed_books(mem_db, monthly=("AAA",), daily=("BBB",))
        release = asyncio.Event()
        monkeypatch.setattr(newsagent, "_run_native_research",
                            _blocking_research(release))
        r = await client.post("/api/news/scan")
        assert r.json()["started"] is True
        c = await client.post("/api/news/consult",
                              json={"ticker": "AAA", "as_of": AS_OF})
        assert c.status_code == 200                   # honest refusal, not 500
        body = c.json()
        assert body["ok"] is False
        assert "a full scan is running" in body["reason"]
        assert "scorecard" in body["reason"]
        assert await _ledger_rows(mem_db) == []       # no consult ran
        release.set()
        st = await _wait_scan(client)
        assert st["running"] is False and st["done"] == 2
        # mutual exclusion released: the consult works again after the scan
        monkeypatch.setattr(newsagent, "_run_native_research", _research_ok)
        c2 = await client.post("/api/news/consult",
                               json={"ticker": "AAA", "as_of": AS_OF})
        assert c2.status_code == 200 and c2.json()["ok"] is True
        assert c2.json()["event_id"] == f"D:AAA:{AS_OF}:m"

    async def test_knob_off_honest_refusal_starts_nothing(
            self, mem_db, monkeypatch, client, scan_env):
        monkeypatch.setattr(settings, "opencode_research_enabled", False)
        await _seed_books(mem_db)
        r = await client.post("/api/news/scan")
        assert r.status_code == 200
        assert r.json() == {
            "ok": False,
            "reason": "the D step is disabled — OPENCODE_RESEARCH_ENABLED is not set",
        }
        st = (await client.get("/api/news/scan/status")).json()
        assert st["running"] is False and st["total"] == 0
        assert st["results"] == [] and st["errors"] == []
        assert await _ledger_rows(mem_db) == []       # zero DB writes

    async def test_fresh_process_status_is_not_running_total_zero(
            self, mem_db, client, scan_env):
        st = (await client.get("/api/news/scan/status")).json()
        assert st["running"] is False and st["total"] == 0
        assert st["done"] == 0 and st["current"] is None
        assert st["results"] == [] and st["errors"] == []
        assert st["started_at"] is None and st["finished_at"] is None

    async def test_per_name_error_lands_in_errors_never_500s(
            self, mem_db, armed, fake_agent, client, scan_env, monkeypatch):
        await _seed_books(mem_db, monthly=("AAA",), daily=("BBB",))
        real_record = newsagent._record_ledger_row

        async def flaky(*, rec, **kwargs):
            if kwargs.get("ticker") == "BBB":
                raise RuntimeError("ledger write boom")
            return await real_record(rec=rec, **kwargs)

        monkeypatch.setattr(newsagent, "_record_ledger_row", flaky)
        r = await client.post("/api/news/scan")
        assert r.status_code == 200 and r.json()["started"] is True
        st = await _wait_scan(client)
        assert st["running"] is False
        assert len(st["results"]) == 1 and st["results"][0]["ticker"] == "AAA"
        assert len(st["errors"]) == 1
        assert st["errors"][0]["ticker"] == "BBB"
        assert "ledger write boom" in st["errors"][0]["error"]
        rows = await _ledger_rows(mem_db)
        assert len(rows) == 1 and rows[0].ticker == "AAA"
