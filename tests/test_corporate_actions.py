"""Split detection from restated history — no extra provider call.

A split never shows up as a jump in an ADJUSTED series: the provider rewrites
every earlier bar by the split factor, so the only evidence is the difference
between the stored bars and the ones just re-fetched. These tests pin that
contract:

* ``split_factor`` — uniform rewrite => the factor; a dividend step, a genuine
  move, too little overlap or a non-clean ratio => None;
* ``clean_factor`` — snaps 8.0036 to 8.0, accepts 3-for-2 and reverse splits,
  refuses anything below the 1.5x band;
* ``suspected_split`` — logs an absurd boundary bar, never rescales on it;
* ``_store_candles`` — detects before the upsert, rescales a provably pre-split
  paper position in the same transaction, is idempotent on a second pull, and
  leaves a post-split position (or a mixed basis) alone.

Every DB is in-memory SQLite built from the ORM metadata; ``/data`` is never
touched and no provider is called.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

import pytest
from sqlalchemy import StaticPool, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import corporate_actions, market, monthly
from app.db import Base, Candle, DailyCorePosition, MonthlyPosition, SimPosition

BASIS = market.ADJUSTMENT_SPLIT_DIVIDEND


def _series(days: int, close: float, *, start: datetime | None = None,
            spread: float = 0.0) -> list[dict]:
    """``days`` daily bars at ``close`` (optionally +spread per day)."""
    base = start or datetime(2025, 1, 6)
    return [
        {
            "timestamp": base + timedelta(days=i),
            "open": close + spread * i,
            "high": close + spread * i,
            "low": close + spread * i,
            "close": close + spread * i,
            "volume": 1000.0,
        }
        for i in range(days)
    ]


def _closes(bars: list[dict], factor: float) -> dict:
    return {b["timestamp"].date(): (b["close"] or 0) * factor for b in bars}


# ---------------------------------------------------------------------------
# Pure detection
# ---------------------------------------------------------------------------

class TestSplitFactor:
    def test_uniform_eight_for_one_is_detected(self):
        bars = _series(30, 100.0)
        assert corporate_actions.split_factor(_closes(bars, 1.0), _closes(bars, 0.125)) == 8.0

    def test_dividend_prefix_step_is_not_a_split(self):
        """A dividend re-adjusts a PREFIX (a step), never the whole overlap."""
        bars = _series(30, 100.0)
        old = _closes(bars, 1.0)
        new = {b["timestamp"].date(): old[b["timestamp"].date()] * (0.99 if i < 15 else 1.0)
               for i, b in enumerate(bars)}
        assert corporate_actions.split_factor(old, new) is None

    def test_a_crash_moves_no_stored_bar(self):
        bars = _series(30, 100.0)
        assert corporate_actions.split_factor(_closes(bars, 1.0), _closes(bars, 1.0)) is None

    def test_reverse_split_returns_the_fractional_factor(self):
        bars = _series(30, 10.0)
        assert corporate_actions.split_factor(_closes(bars, 1.0), _closes(bars, 2.0)) == 0.5

    def test_too_few_overlapping_bars_is_not_enough(self):
        bars = _series(corporate_actions.SPLIT_MIN_BARS - 1, 100.0)
        assert corporate_actions.split_factor(_closes(bars, 1.0), _closes(bars, 0.125)) is None

    def test_noise_inside_tolerance_still_snaps_to_the_clean_factor(self):
        bars = _series(30, 100.0)
        old = _closes(bars, 1.0)
        new = {t: v * 0.125 * (1.0 + 0.01 * (i % 3 - 1)) for i, (t, v) in enumerate(old.items())}
        assert corporate_actions.split_factor(old, new) == 8.0

    def test_noise_outside_tolerance_is_not_a_split(self):
        bars = _series(30, 100.0)
        old = _closes(bars, 1.0)
        new = {t: v * 0.125 * (1.0 + 0.08 * (i % 3 - 1)) for i, (t, v) in enumerate(old.items())}
        assert corporate_actions.split_factor(old, new) is None


class TestCleanFactor:
    @pytest.mark.parametrize("ratio,expected", [
        (8.0036, 8.0), (2.01, 2.0), (1.5, 1.5), (0.125, 0.125), (0.5, 0.5),
    ])
    def test_clean_ratios_snap(self, ratio, expected):
        assert corporate_actions.clean_factor(ratio) == pytest.approx(expected)

    @pytest.mark.parametrize("ratio", [1.0, 1.2, 1.45, 7.25, 0.3, 0.0, -8.0])
    def test_non_split_ratios_are_refused(self, ratio):
        assert corporate_actions.clean_factor(ratio) is None


class TestSuspectedSplit:
    def test_new_bar_at_one_eighth_is_a_suspicion(self):
        assert corporate_actions.suspected_split(79.30, 755.16) == pytest.approx(9.52, rel=0.01)

    def test_ordinary_move_is_not_a_suspicion(self):
        assert corporate_actions.suspected_split(101.0, 100.0) is None


# ---------------------------------------------------------------------------
# _store_candles integration
# ---------------------------------------------------------------------------

@pytest.fixture
async def split_db(monkeypatch):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(market, "Session", session_factory)
    monkeypatch.setattr(corporate_actions, "Session", session_factory)
    # monthly._open_usd_map opens its own session; it is the FX-aware basis the
    # model books fills at, so the FX tests must reach this same in-memory DB.
    monkeypatch.setattr(monthly, "Session", session_factory)
    market._fresh_at.clear()
    yield session_factory
    market._fresh_at.clear()
    await engine.dispose()


class TestStoreCandlesSplitHook:
    async def test_rescales_a_pre_split_position_and_keeps_cost_basis(self, split_db):
        old = _series(10, 1156.0, spread=1.0)
        await market._store_candles("SNDK", old, source=market.SOURCE_TWELVEDATA,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="SNDK", shares=0.2743, avg_cost=1158.5,
                                    opened_at=old[0]["timestamp"]))
            await s.commit()

        new = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await market._store_candles("SNDK", new, source=market.SOURCE_TWELVEDATA,
                                    adjustment_basis=BASIS)

        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(0.2743 * 8)
        assert pos.avg_cost == pytest.approx(1158.5 / 8)
        assert pos.shares * pos.avg_cost == pytest.approx(0.2743 * 1158.5)

    async def test_second_pull_of_the_same_basis_is_a_noop(self, split_db):
        old = _series(10, 100.0)
        await market._store_candles("X", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="X", shares=2.0, avg_cost=100.0,
                                    opened_at=old[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await market._store_candles("X", adjusted, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        await market._store_candles("X", adjusted, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(16.0)
        assert pos.avg_cost == pytest.approx(12.5)

    async def test_a_position_opened_after_the_split_is_left_alone(self, split_db):
        old = _series(10, 100.0)
        await market._store_candles("Y", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            # Basis is already post-split (12.5), so it must NOT be multiplied.
            s.add(DailyCorePosition(ticker="Y", shares=8.0, avg_cost=12.5,
                                    opened_at=old[-1]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await market._store_candles("Y", adjusted, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(8.0)
        assert pos.avg_cost == pytest.approx(12.5)

    async def test_a_mixed_basis_topup_is_left_alone(self, split_db):
        old = _series(10, 100.0)
        await market._store_candles("Z", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            # A blend of a pre-split buy and a pre-split top-up is still pre-split
            # in fact, but it no longer equals the open — refuse rather than guess.
            s.add(DailyCorePosition(ticker="Z", shares=2.0, avg_cost=95.0,
                                    opened_at=old[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await market._store_candles("Z", adjusted, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(2.0)
        assert pos.avg_cost == pytest.approx(95.0)

    async def test_all_three_paper_books_rescale(self, split_db):
        old = _series(10, 100.0)
        await market._store_candles("W", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            for model in (DailyCorePosition, MonthlyPosition, SimPosition):
                s.add(model(ticker="W", shares=1.0, avg_cost=100.0,
                            opened_at=old[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await market._store_candles("W", adjusted, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            for model in (DailyCorePosition, MonthlyPosition, SimPosition):
                row = await s.scalar(select(model))
                assert row.shares == pytest.approx(8.0), model.__tablename__
                assert row.avg_cost == pytest.approx(12.5), model.__tablename__

    async def test_absolute_stop_levels_scale_with_the_shares(self, split_db):
        """A forward split must not leave the sim's stop ABOVE the market."""
        old = _series(10, 100.0)
        await market._store_candles("V", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(SimPosition(ticker="V", shares=1.0, avg_cost=100.0,
                              opened_at=old[0]["timestamp"],
                              stop_price=90.0, stop_defer_level=95.0))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await market._store_candles("V", adjusted, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(SimPosition))
        assert pos.shares == pytest.approx(8.0)
        assert pos.stop_price == pytest.approx(90.0 / 8)
        assert pos.stop_defer_level == pytest.approx(95.0 / 8)

    async def test_concurrent_writes_for_one_ticker_rescale_once(self, split_db):
        """Two writers for the same ticker converge on ONE rescale, not a race.

        This is a behaviour test, not a proof of mutual exclusion: each writer
        derives the same absolute shares/avg_cost from the same pre-split basis,
        so the observable result is 8x either way. What it pins is that a
        concurrent same-ticker store neither corrupts the basis nor raises out
        of SQLite's write lock — the wiring test below covers the lock itself.
        """
        old = _series(10, 100.0)
        await market._store_candles("C", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="C", shares=1.0, avg_cost=100.0,
                                    opened_at=old[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        await asyncio.gather(
            market._store_candles("C", adjusted, source=market.SOURCE_YFINANCE,
                                  adjustment_basis=BASIS),
            market._store_candles("C", adjusted, source=market.SOURCE_YFINANCE,
                                  adjustment_basis=BASIS),
        )
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(8.0)
        assert pos.avg_cost == pytest.approx(12.5)

    async def test_store_takes_the_per_ticker_lock(self, split_db, monkeypatch):
        """The ingest path must go through ONE shared lock object per ticker."""
        seen: list[tuple[str, int]] = []
        real_lock = corporate_actions.lock

        def spy(ticker):
            lk = real_lock(ticker)
            seen.append((ticker, id(lk)))
            return lk

        monkeypatch.setattr(corporate_actions, "lock", spy)
        bars = _series(4, 100.0)
        for _ in range(2):
            await market._store_candles("K", bars, source=market.SOURCE_YFINANCE,
                                        adjustment_basis=BASIS)
        assert [t for t, _ in seen] == ["K", "K"]
        assert seen[0][1] == seen[1][1]  # same object — exclusion is structural

    async def test_a_failed_store_rolls_back_the_rescale(self, split_db, caplog):
        """The rescale and the bars share one transaction: no half-applied split."""
        old = _series(10, 100.0)
        await market._store_candles("R", old, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="R", shares=1.0, avg_cost=100.0,
                                    opened_at=old[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in old]
        # A NULL close violates Candle's NOT NULL, so the upsert fails AFTER the
        # position was rescaled in the same session. (The timestamp stays valid:
        # the detector reads it, and a bad timestamp would fail before the
        # rescale, which would not exercise the rollback.)
        poisoned = [*adjusted, {"timestamp": old[-1]["timestamp"] + timedelta(days=1),
                                "open": 1.0, "high": 1.0, "low": 1.0,
                                "close": None, "volume": 1.0}]
        with pytest.raises(IntegrityError), caplog.at_level(logging.WARNING):
            await market._store_candles("R", poisoned, source=market.SOURCE_YFINANCE,
                                        adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
            bars = (await s.scalars(
                select(Candle).where(Candle.ticker == "R"))).all()
        assert "split detected from a restated history" in caplog.text.lower()
        assert pos.shares == pytest.approx(1.0)      # rolled back with the bars
        assert pos.avg_cost == pytest.approx(100.0)
        assert len(bars) == 10
        assert bars[0].close == pytest.approx(100.0)

    async def test_a_nan_open_is_refused_not_trusted(self, split_db):
        """NaN comparisons are all False — the guard must not read that as a pass."""
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="N", shares=1.0, avg_cost=100.0,
                                    opened_at=datetime(2025, 1, 6)))
            await s.commit()
            changed = await corporate_actions._rescale(
                s, "N", 8.0, opens={datetime(2025, 1, 6).date(): float("nan")})
            await s.commit()
        assert changed == {}
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(1.0)
        assert pos.avg_cost == pytest.approx(100.0)


class TestNonUsdBasis:
    """A fill is booked in USD; the guard must verify in the same currency."""

    async def test_a_eur_listing_is_verified_in_usd(self, split_db):
        bars = _series(10, 200.0)                      # local-currency open
        await market._store_candles("SAP.DE", bars, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        await market._store_candles("EURUSD=X", _series(10, 1.08),
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            # The book fills at 200 EUR * 1.08 = 216 USD.
            s.add(MonthlyPosition(ticker="SAP.DE", shares=1.0, avg_cost=216.0,
                                  opened_at=bars[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in bars]
        await market._store_candles("SAP.DE", adjusted,
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(MonthlyPosition))
        assert pos.shares == pytest.approx(8.0)
        assert pos.avg_cost == pytest.approx(216.0 / 8)

    async def test_a_chf_listing_uses_the_div_mode(self, split_db):
        bars = _series(10, 200.0)
        await market._store_candles("NESN.SW", bars,
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        await market._store_candles("USDCHF=X", _series(10, 0.90),
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(MonthlyPosition(ticker="NESN.SW", shares=1.0,
                                  avg_cost=200.0 / 0.90,
                                  opened_at=bars[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in bars]
        await market._store_candles("NESN.SW", adjusted,
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(MonthlyPosition))
        assert pos.shares == pytest.approx(8.0)
        assert pos.avg_cost == pytest.approx((200.0 / 0.90) / 8)

    async def test_a_missing_fx_rate_fails_closed(self, split_db, caplog):
        bars = _series(10, 200.0)
        await market._store_candles("SAP.DE", bars, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(MonthlyPosition(ticker="SAP.DE", shares=1.0, avg_cost=216.0,
                                  opened_at=bars[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in bars]
        with caplog.at_level(logging.WARNING):
            await market._store_candles("SAP.DE", adjusted,
                                        source=market.SOURCE_YFINANCE,
                                        adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(MonthlyPosition))
        assert pos.shares == pytest.approx(1.0)     # detected, NOT applied
        assert pos.avg_cost == pytest.approx(216.0)
        assert "no usable fx rate" in caplog.text.lower()

    async def test_an_fx_gap_away_from_the_fill_day_does_not_block(self, split_db):
        """Only the position's own day needs a rate, not every bar in the pull.

        A 30-session overlap with a single FX print means day 29 is 29 days from
        that print — past the price-age limit. Converting the whole overlap
        would refuse the rescale over a day the position never used.
        """
        bars = _series(30, 200.0)
        await market._store_candles("SAP.DE", bars, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        await market._store_candles("EURUSD=X", _series(1, 1.08),
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(MonthlyPosition(ticker="SAP.DE", shares=1.0, avg_cost=216.0,
                                  opened_at=bars[0]["timestamp"]))
            await s.commit()
        adjusted = [{**b, "open": b["open"] / 8, "high": b["high"] / 8,
                     "low": b["low"] / 8, "close": b["close"] / 8} for b in bars]
        await market._store_candles("SAP.DE", adjusted,
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            pos = await s.scalar(select(MonthlyPosition))
        assert pos.shares == pytest.approx(8.0)
        assert pos.avg_cost == pytest.approx(216.0 / 8)


class TestAudit:
    async def test_stale_positions_finds_a_pre_split_row(self, split_db):
        bars = _series(5, 144.7475)
        await market._store_candles("SNDK", bars, source=market.SOURCE_TWELVEDATA,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="SNDK", shares=0.2743, avg_cost=1158.5,
                                    opened_at=bars[0]["timestamp"] + timedelta(hours=23, minutes=37)))
            await s.commit()
        found = await corporate_actions.stale_positions()
        assert [(r["ticker"], r["factor"]) for r in found] == [("SNDK", 8.0)]

    async def test_repair_applies_the_verified_factor(self, split_db):
        bars = _series(5, 144.7475)
        await market._store_candles("SNDK", bars, source=market.SOURCE_TWELVEDATA,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(DailyCorePosition(ticker="SNDK", shares=0.2743, avg_cost=1158.5,
                                    opened_at=bars[0]["timestamp"] + timedelta(hours=23, minutes=37)))
            await s.commit()
        await corporate_actions.repair("SNDK", 8.0)
        async with split_db() as s:
            pos = await s.scalar(select(DailyCorePosition))
        assert pos.shares == pytest.approx(0.2743 * 8)
        assert pos.avg_cost == pytest.approx(1158.5 / 8)

    async def test_stale_positions_and_repair_use_the_converted_basis(self, split_db):
        """The audit must print the basis it decided on, and repair must convert."""
        bars = _series(5, 144.7475)
        await market._store_candles("SAP.DE", bars, source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        await market._store_candles("EURUSD=X", _series(5, 1.08),
                                    source=market.SOURCE_YFINANCE,
                                    adjustment_basis=BASIS)
        async with split_db() as s:
            s.add(MonthlyPosition(ticker="SAP.DE", shares=0.2743,
                                  avg_cost=144.7475 * 1.08 * 8,
                                  opened_at=bars[0]["timestamp"]))
            await s.commit()
        found = await corporate_actions.stale_positions()
        assert [(r["ticker"], r["factor"]) for r in found] == [("SAP.DE", 8.0)]
        assert found[0]["basis"] == pytest.approx(144.7475 * 1.08)
        await corporate_actions.repair("SAP.DE", 8.0)
        async with split_db() as s:
            pos = await s.scalar(select(MonthlyPosition))
        assert pos.shares == pytest.approx(0.2743 * 8)
        assert pos.avg_cost == pytest.approx(144.7475 * 1.08)
