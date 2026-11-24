"""Split detection from bars we already fetch — no extra provider calls.

Every refresh re-pulls two years of **split/dividend-adjusted** history, so a
corporate action does not arrive as a market move: it arrives as the SAME bars
with NEW values. That restatement is the signal, and it is already in the
payload — this module reads it instead of discarding it.

Why the diff and not "the price fell 90%": an adjusted series is CONTINUOUS.
The vendor rewrites every earlier bar by the split factor, so no jump ever
appears in the stored series; only the comparison between the previous write and
the new one reveals the action. The discriminator is the shape of the rewrite:

  * SPLIT     — EVERY overlapping bar moves by the same factor k.
  * DIVIDEND  — a PREFIX moves (a step at the ex-date) by a small factor.
  * CRASH     — only the NEW bar moves; every stored bar is untouched.

A ratio cluster is called a split when at least ``SPLIT_MIN_BARS`` bars overlap,
the median ratio is matched (within ``SPLIT_TOLERANCE``) on at least
``SPLIT_CLUSTER_SHARE`` of them, and the implied share factor is at least
``SPLIT_MIN_FACTOR`` (or its reciprocal for a reverse split). The factor is then
snapped to a clean half-step (``SPLIT_CLEAN_STEP``): an 8-for-1 arrives as
8.0036 because dividend adjustments ride along, and 8.0036 must become 8.0.

The rescale is the Savings book's existing math (``savings.record_split``:
``shares *= ratio`` and ``avg_cost /= ratio`` leaves the cost basis exactly
unchanged — the operator's money did not change, only the number of pieces).
Savings owns its own append-only ledger event; the paper books have no ledger
for corporate actions, so this module only rescales the open position and logs.

KNOWN LIMIT (recorded, never guessed): a split the vendor has not yet restated
is invisible here. ``suspected_split`` only LOGS that boundary — a new bar that
lands at 1/k of the last stored close — and never rescales on the guess, because
one bar cannot tell a 2-for-1 split from a -50% crash.

SECOND LIMIT: a spin-off adjusts the parent's history like a split, so it lands
here too. Rescaling by the factor keeps the position's VALUE continuous (the
price fell by k, the share count rises by k) but does NOT model the spun-off
shares you also received — they are simply not in the book. The log line names
the factor, so the operator can add the spinco position by hand.

CURRENCY: the basis check runs in the units the position was BOOKED in. A fill
is the USD-converted open (``monthly._open_usd_map``), so a known non-USD
suffix is verified through that same conversion; without it the guard would
divide dollars by euros and refuse every such position — the phantom this
module exists to remove, wearing a currency. The guarantee is function identity:
the check calls the function the fill called, so it compares against whatever
was actually booked (it does not re-implement, or repair, that conversion). A
missing or stale FX print fails closed: detected, logged, not applied.

Motivating case: SNDK 8-for-1 effective 2026-11-20. The daily-core book had
bought the pre-split basis (0.2743 sh @ $1,158.50) and marked it against the
post-split $79.30 close, showing -93.15% where the truth was -45.24%.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import statistics
import sys
from datetime import date, datetime, time, timedelta

from sqlalchemy import select

from .instruments import suffix_fx
from .db import (Candle, DailyCorePosition, MonthlyPosition, Session,
                 SimPosition)

logger = logging.getLogger("trade_sentinel.corporate_actions")

# --- The detection contract ------------------------------------------------
# A forward split at or above this factor (2-for-1 and up), or a reverse split
# at or below its reciprocal, is a corporate action. Dividends re-adjust below
# this and — decisively — as a STEP, not a uniform rewrite.
SPLIT_MIN_FACTOR = 1.5
# A per-bar ratio must be this close to the cluster's median to count as one.
SPLIT_TOLERANCE = 0.03
# Fewer overlapping bars cannot be told apart from rounding noise.
SPLIT_MIN_BARS = 5
# Share of the overlap that must agree on the ratio (the rest are dividend
# adjustments stacking on top of the split, or provider rounding).
SPLIT_CLUSTER_SHARE = 0.8
# Clean ratios are half-steps: 2-for-1 => 2.0, 3-for-2 => 1.5, 8-for-1 => 8.0.
SPLIT_CLEAN_STEP = 0.5
# A brand-new bar this far from the last stored close is a *suspicion* only
# (3x in one session is never a real price move), never a rescale.
SUSPECT_NEW_BAR_FACTOR = 3.0

# The paper books share the position shape (ticker, shares, avg_cost, opened_at)
# but not a base class, so the rescale loops over the three models.
PAPER_POSITIONS = (DailyCorePosition, MonthlyPosition, SimPosition)

# Absolute price levels on a position (only the sim carries them). They are
# prices of the SAME shares, so a split rescales them with the shares — see
# ``_rescale``. Nullable everywhere: absent columns/None levels are skipped.
POSITION_LEVEL_FIELDS = ("stop_price", "stop_defer_level")

# One lock per ticker: detection reads the stored bars, then the rescale writes
# the position and the upsert rewrites the bars. Serialising that sequence keeps
# a second same-ticker writer from meeting SQLite's write lock mid-store, and
# keeps the bars and the position on ONE snapshot. It is not a multiplier guard:
# each writer derives the same absolute shares/avg_cost from the same pre-split
# basis, so a lost lock is an ordering hazard (SQLITE_BUSY, non-deterministic
# interleaving), not a 2x/8x corruption — the atomic session is what prevents a
# half-applied split.
_locks: dict[str, asyncio.Lock] = {}


def lock(ticker: str) -> asyncio.Lock:
    lock = _locks.get(ticker)
    if lock is None:
        lock = _locks[ticker] = asyncio.Lock()
    return lock


def clean_factor(ratio: float) -> float | None:
    """Snap ``ratio`` to a clean split factor, or None when it is not one.

    Returns the SHARE factor k (``shares *= k``, ``avg_cost /= k``): a forward
    split is >= 1, a reverse split <= 1. The value is snapped to the nearest
    ``SPLIT_CLEAN_STEP`` only when the snap stays within ``SPLIT_TOLERANCE`` —
    a factor that does not land on a clean step is not a split (that is what a
    genuine crash looks like).
    """
    if ratio is None or not (ratio > 0) or not (abs(ratio) < float("inf")):
        return None
    if ratio >= 1:
        snapped = round(ratio / SPLIT_CLEAN_STEP) * SPLIT_CLEAN_STEP
    else:
        inverse = 1.0 / ratio
        snapped = 1.0 / (round(inverse / SPLIT_CLEAN_STEP) * SPLIT_CLEAN_STEP)
    if snapped <= 0 or abs(snapped - ratio) > SPLIT_TOLERANCE * ratio:
        return None
    if snapped >= SPLIT_MIN_FACTOR or snapped <= 1.0 / SPLIT_MIN_FACTOR:
        return snapped
    return None


def split_factor(old_closes: dict[date, float],
                 new_closes: dict[date, float]) -> float | None:
    """Share factor implied by a restated history, or None.

    Both mappings are keyed by BAR DATE, not by datetime: ``db.DateTime``
    round-trips every candle timestamp as tz-aware UTC while provider bars are
    naive, so datetime identity never matches across the two sides. Daily bars
    are one per session, so the date is the natural key — and the only one that
    cannot silently compare a naive 00:00 to an aware 00:00 and find nothing.

    ``old_closes``/``new_closes`` are the stored and incoming closes keyed by
    bar date (only the overlap is read). A split rewrites the whole overlap by
    one constant; anything else is not a split here.
    """
    shared = [t for t in old_closes.keys() & new_closes.keys()
              if old_closes[t] and new_closes[t]
              and old_closes[t] > 0 and new_closes[t] > 0]
    if len(shared) < SPLIT_MIN_BARS:
        return None
    ratios = [new_closes[t] / old_closes[t] for t in shared]
    median = statistics.median(ratios)
    if not (median > 0):
        return None
    agreeing = sum(1 for r in ratios if abs(r - median) <= SPLIT_TOLERANCE * median)
    if agreeing / len(ratios) < SPLIT_CLUSTER_SHARE:
        return None
    return clean_factor(1.0 / median)


def suspected_split(new_close: float | None, last_close: float | None) -> float | None:
    """Implied factor for a NEW bar that lands absurdly far from the last close.

    LOGGING ONLY: a freshly listed bar at 1/k of the previous close is exactly
    what a lazily restated split looks like — and exactly what a crash looks
    like too. The caller warns; it never rescales on this signal.
    """
    if not new_close or not last_close or not (new_close > 0) or not (last_close > 0) \
            or not math.isfinite(new_close) or not math.isfinite(last_close):
        return None
    ratio = new_close / last_close
    if ratio <= 1.0 / SUSPECT_NEW_BAR_FACTOR:
        return 1.0 / ratio
    if ratio >= SUSPECT_NEW_BAR_FACTOR:
        return ratio
    return None


def _bar_date(ts: datetime) -> date:
    return ts.date()


async def _open_days(session, ticker: str) -> set[date]:
    """The bar days the open paper positions of ``ticker`` were opened on.

    The only days whose PRE-restatement open has to be converted to a booking
    currency: a position's basis is verified against its own ``opened_at`` day.
    """
    days: set[date] = set()
    for model in PAPER_POSITIONS:
        row = await session.scalar(select(model).where(model.ticker == ticker))
        if row is not None and row.opened_at is not None:
            days.add(_bar_date(row.opened_at))
    return days


async def _book_opens(ticker: str, raw_by_day: dict[date, float], *,
                      scale: float = 1.0) -> dict[date, float] | None:
    """``raw_by_day`` restated in the units the position's ``avg_cost`` is in.

    The paper books book a fill at ``monthly._open_usd_map``'s **USD-converted**
    open (local currency -> FX pair, fail-closed), while the stored candle open
    is native. For a USD-native listing the two are the same number, so the raw
    dict passes through untouched. For a known non-USD suffix they differ by the
    FX rate, and comparing ``avg_cost`` (dollars) with a native open (euros)
    would refuse EVERY such position — the same phantom this module removes,
    just wearing a currency.

    ``scale`` multiplies the converted open; a repair passes the split factor to
    turn the stored post-split bar back into the pre-split basis.

    Returns None when a known non-USD listing has no usable rate for a day (no
    print, or one older than the price-age limit): fail closed rather than
    verify across currencies. The caller leaves the position alone and warns.
    """
    if suffix_fx(ticker) is None:
        return {day: px * scale for day, px in raw_by_day.items()}
    # Local import, NOT module level: ``monthly`` imports ``screener`` eagerly and
    # ``screener`` imports ``market``, so a top-level import here would close the
    # cycle market -> corporate_actions -> monthly -> screener -> market.
    from . import monthly as monthly_mod
    converted: dict[date, float] = {}
    for day in raw_by_day:
        px = (await monthly_mod._open_usd_map(
            [ticker], datetime.combine(day, time.min))).get(ticker)
        if px is None or not (px > 0):
            logger.warning(
                "%s: split detected but no usable FX rate on %s to verify the "
                "position's basis — left unchanged, needs review", ticker, day)
            return None
        converted[day] = px * scale
    return converted


def _day_window(day: date) -> tuple[datetime, datetime]:
    """Naive ``[start, end)`` for one bar date.

    Candle rows are stored naive-UTC (the ``db.DateTime`` decorator re-attaches
    UTC on read only), and a fill's ``opened_at`` carries the run clock — 23:37
    in the SNDK case — so an exact-timestamp lookup would miss its own bar.
    """
    start = datetime.combine(day, time.min)
    return start, start + timedelta(days=1)


async def _rescale(session, ticker: str, factor: float, *,
                   opens: dict[date, float]) -> dict[str, dict[str, float]]:
    """Rescale open paper positions whose basis is provably the OLD one.

    A position is only touched when its ``avg_cost`` matches a bar OPEN on its
    ``opened_at`` day (fills are opens, session fill contract rule 2) before the
    factor is applied — i.e. the old basis is verified, not assumed. A position
    opened AFTER the split (already post-split) or one whose average cost mixes
    bases (a top-up) does not match and is left alone with a warning.

    ``opens`` are the PRE-restatement opens by bar date (the stored bars read
    before the upsert). Returns ``{table: {"shares": .., "avg_cost": ..}}``.

    Absolute levels (``POSITION_LEVEL_FIELDS``) are divided by the same factor:
    they are prices of the same shares, so leaving them untouched would put the
    sim's frozen stop above the post-split market.
    """
    changed: dict[str, dict[str, float]] = {}
    for model in PAPER_POSITIONS:
        row = await session.scalar(select(model).where(model.ticker == ticker))
        if row is None or row.opened_at is None:
            continue
        open_px = opens.get(_bar_date(row.opened_at))
        # ``not (x > 0)`` rather than ``x <= 0``: a NaN open satisfies neither
        # comparison, and a NaN would sail through the basis check below as a
        # vacuous pass (every NaN comparison is False) and rescale UNVERIFIED.
        if open_px is None or not (open_px > 0):
            logger.warning(
                "Split detected for %s (%sx) but the %s position opened %s has "
                "no stored bar for that day — left unchanged, needs review",
                ticker, factor, model.__tablename__, row.opened_at.date())
            continue
        if not (abs(row.avg_cost / open_px - 1.0) <= SPLIT_TOLERANCE):
            logger.warning(
                "Split detected for %s (%sx) but the %s position's avg_cost %.4f "
                "is not the %s open %.4f — mixed basis, left unchanged",
                ticker, factor, model.__tablename__, row.avg_cost,
                row.opened_at.date(), open_px)
            continue
        row.shares = row.shares * factor
        row.avg_cost = row.avg_cost / factor
        # Absolute price levels describe the SAME security and must scale with
        # it: a forward split would otherwise leave the sim's frozen stop (and
        # an active ATR defer level) ABOVE the market, and the next session's
        # stop rule fills at the open — a spurious stop-out caused by the split.
        for attr in POSITION_LEVEL_FIELDS:
            level = getattr(row, attr, None)
            if level:
                setattr(row, attr, level / factor)
        changed[model.__tablename__] = {"shares": row.shares, "avg_cost": row.avg_cost}
    return changed


async def detect_and_apply(session, ticker: str, bars: list[dict]) -> float | None:
    """Detect a restatement in ``bars`` and rescale the paper books if found.

    Called by ``market._store_candles`` INSIDE its transaction, before the
    upsert: the stored rows are the old basis, ``bars`` the incoming one, and a
    failure anywhere rolls back both the position and the bar write together.

    No extra provider call: the comparison is stored bars vs the payload that
    was already fetched.
    """
    stamps = [b["timestamp"] for b in bars]
    if not stamps:
        return None
    old_rows = (await session.scalars(
        select(Candle).where(Candle.ticker == ticker,
                             Candle.timestamp.in_(stamps)))).all()
    if not old_rows:
        return None  # first write for this ticker — nothing to compare
    old_closes = {_bar_date(r.timestamp): float(r.close) for r in old_rows if r.close}
    old_opens = {_bar_date(r.timestamp): float(r.open) for r in old_rows if r.open}
    new_closes = {_bar_date(b["timestamp"]): float(b["close"]) for b in bars
                  if b.get("close")}
    factor = split_factor(old_closes, new_closes)
    if factor is None:
        # A lazily restated split lands as one absurd new bar; warn (never act).
        newest = max(bars, key=lambda b: b["timestamp"])
        last = max(old_rows, key=lambda r: r.timestamp) if old_rows else None
        implied = suspected_split(newest.get("close"), last.close if last else None)
        if implied is not None:
            logger.warning(
                "%s: new bar %.4f vs last stored close %.4f (~%.2fx) with no "
                "history restatement — possible split or crash, check the feed",
                ticker, newest.get("close") or 0.0,
                last.close if last else 0.0, implied)
        return None
    # Only the days a position was actually opened on need a basis: converting
    # the WHOLE two-year overlap would open ~500 nested sessions inside the
    # per-ticker lock and let one stale FX print on an irrelevant day refuse a
    # rescale it never needed (the position day is at most three of them).
    needed = await _open_days(session, ticker)
    opens = await _book_opens(ticker, {d: old_opens[d] for d in needed
                                       if d in old_opens})
    if opens is None:
        return factor  # detected, not applied — _book_opens warned
    changed = await _rescale(session, ticker, factor, opens=opens)
    logger.warning(
        "%s: split detected from a restated history (factor %sx); rescaled %s",
        ticker, factor, changed or "no open position")
    return factor


# ---------------------------------------------------------------------------
# Audit / one-off repair (operator CLI)
# ---------------------------------------------------------------------------

async def stale_positions() -> list[dict]:
    """Open paper positions whose basis looks pre-split against today's bars.

    Arithmetic only — the invariant is ``avg_cost == open(opened_at)`` at fill
    time, so a ratio that snaps to a clean split factor means the position was
    never rescaled. Used to find (and justify repairing) a row that was missed
    before this detection existed; NOT wired into any cycle.
    """
    found: list[dict] = []
    async with Session() as s:
        for model in PAPER_POSITIONS:
            rows = (await s.scalars(select(model))).all()
            for p in rows:
                if p.opened_at is None:
                    continue
                start, end = _day_window(_bar_date(p.opened_at))
                bar = await s.scalar(
                    select(Candle).where(Candle.ticker == p.ticker,
                                         Candle.timestamp >= start,
                                         Candle.timestamp < end)
                    .order_by(Candle.timestamp).limit(1))
                if bar is None or not bar.open:
                    continue
                day = _bar_date(p.opened_at)
                basis = await _book_opens(p.ticker, {day: float(bar.open)})
                if basis is None:
                    continue
                factor = clean_factor(p.avg_cost / basis[day])
                if factor is None:
                    continue
                found.append({
                    "table": model.__tablename__, "ticker": p.ticker,
                    "shares": p.shares, "avg_cost": p.avg_cost,
                    "opened_at": p.opened_at, "bar_open": float(bar.open),
                    # The basis the factor was computed on — the booking currency
                    # (USD), not the native open. Printing the native open next to
                    # a converted avg_cost made the audit unreconcilable by hand.
                    "basis": basis[day],
                    "factor": factor,
                })
    return found


async def repair(ticker: str, factor: float, *, dry_run: bool = False) -> dict[str, dict[str, float]]:
    """Apply a KNOWN split factor to the paper books (one-off operator action).

    Only for a position whose stored bar already has the post-split basis
    (``avg_cost == factor * open(opened_at)``); the guard is the same invariant
    ``_rescale`` uses, so a wrong factor is refused instead of corrupting a book.

    Takes the per-ticker lock the ingest path takes, which is SAME-PROCESS only:
    this CLI usually runs as its own OS process, where an asyncio.Lock cannot
    reach the scheduler. Across processes the protection is SQLite's write lock
    plus the avg_cost basis guard (both actors compare it, so the loser
    refuses); the lock closes the in-process window and nothing more.
    """
    if clean_factor(factor) != factor:
        raise ValueError(f"{factor} is not a clean split factor")
    async with lock(ticker), Session() as s:
        raw_post: dict[date, float] = {}
        for model in PAPER_POSITIONS:
            row = await s.scalar(select(model).where(model.ticker == ticker))
            if row is None or row.opened_at is None:
                continue
            start, end = _day_window(_bar_date(row.opened_at))
            bar = await s.scalar(
                select(Candle).where(Candle.ticker == ticker,
                                     Candle.timestamp >= start,
                                     Candle.timestamp < end)
                .order_by(Candle.timestamp).limit(1))
            if bar is not None and bar.open:
                raw_post[_bar_date(row.opened_at)] = float(bar.open)
        # The stored bar is post-split; scale it back to the pre-split basis and
        # convert to the booking currency (USD) the same way the fill was booked.
        opens = await _book_opens(ticker, raw_post, scale=factor)
        if opens is None:
            return {}  # detected, not applied — _book_opens warned
        changed = await _rescale(s, ticker, factor, opens=opens)
        if dry_run:
            await s.rollback()
        else:
            await s.commit()
    logger.warning("%s: %s %sx -> %s", ticker,
                   "would rescale" if dry_run else "rescaled", factor, changed)
    return changed


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="list open positions whose basis looks pre-split")
    rep = sub.add_parser("repair", help="rescale one position by a known factor")
    rep.add_argument("--ticker", required=True)
    rep.add_argument("--factor", type=float, required=True)
    rep.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    async def run() -> int:
        from .db import init_db
        await init_db()
        if args.cmd == "check":
            rows = await stale_positions()
            for r in rows:
                print(f"{r['table']:22s} {r['ticker']:6s} shares={r['shares']:.4f} "
                      f"avg_cost={r['avg_cost']:.2f} basis={r['basis']:.2f} "
                      f"factor={r['factor']:g} opened={r['opened_at'].date()}")
            if not rows:
                print("no pre-split positions found")
            return 0
        changed = await repair(args.ticker, args.factor, dry_run=args.dry_run)
        print(changed or "nothing changed")
        return 0

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
