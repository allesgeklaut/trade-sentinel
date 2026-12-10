# OpenCode V2 follow-through plan (2026-12-10)

The OpenCode V2 runtime shipped on 2026-12-09: pinned image 2.4.2, dedicated
password file, gateway key mounted read-only from the secrets dir, compose
stanza active, every runbook check green (see [runtime setup](opencode-runtime.md)
and the [migration guide](opencode-v2-migration.md)). Agents A–D were then run
live: the manual type-D full scan consulted all 10 book names (10/10 HOLD,
zero fail-safes, zero errors, on `sentinel-local/qwen4-35b#high`), the C step
ran with zero candidates, the A overlay stayed armed with no sell proposals to
consult on, and the nightly D cadence (Mondays) skipped that Wednesday.
This plan is the follow-through: let the shipped system season under defined
checkpoints, close the known leftovers, and harvest the first real live
decision data. No new features are gated behind it — these are commitments
about what gets verified, and when.

## Current state (facts this plan builds on)

- One approved backend (`OpenCode V2`), six approved models, all
  dashboard-selectable; spend control is the gateway key's server-side model
  restriction. Runtime sessions are disposable; the app's ledger and JSONL
  writers stay authoritative.
- Live knobs: `OPENCODE_RESEARCH_ENABLED=true`,
  `SIM_NEWS_SCAN_WEEKDAY=0` (the nightly D scan runs on Mondays, inside the
  23:30 UTC trading-night tick), `SIM_NEWS_EXECUTE=1` (a D-EXIT verdict fills
  on the PAPER book at the first session strictly after its decision date and
  excludes the name from re-buys until the next completed month-end — see the
  2026-11-04 promotion entry in the
  [sell-news design doc](sell-news-agent-design-2026-11-01.md)).
- Event-id contract: nightly consults use the 3-part `D:{ticker}:{as_of}` and
  dedupe against the ≥6-month nightly sample; manual runs (API scan, CLI,
  single consults) use the 4-part `:m` form, never dedupe, and stay out of
  the nightly sample. The 2026-12-09 manual rows therefore cannot collide
  with — or suppress — the scheduled Monday scan.
- Baseline consult latency on `qwen4-35b#high`: 25–554 s across the 10
  manual consults. No budgets are imposed: the model owns its research depth
  by design.

## Checkpoints

### CP1 — First unattended weekly scan: Monday 2026-12-14, after the 23:30 UTC tick

The first scheduled scan since deployment runs without anyone watching it.
Verify: the scan fired (app logs), one consult per union name not already in
the nightly sample, rows land in `llm_sell_decisions` with 3-part event ids,
backend/model/latency recorded, zero errors, and the `:m` rows untouched. If
any verdict is not HOLD, verify the full D-EXECUTION path on the paper book
(exit fill at the next session, re-buy exclusion) — this would be the first
live D-EXIT.

### CP2 — First live A-overlay consult (event-driven)

The A overlay consults only when a daily sim cycle produces sell proposals;
none have occurred since deployment. At the first trigger, verify: the
consult runs inside the sim cycle, the parser contract holds with
`fail_safe=false`, the decision is recorded, and a non-HOLD verdict visibly
changes the day's sim trades.

### CP3 — First live C-step candidate (event-driven)

The C step has run only with zero candidates. At the first real candidate,
verify the type-C overlay contract on live data.

### CP4 — Two-week health review: ~2026-12-24

Consult latency distribution vs the 12-09 baseline (flag if p95 clearly
exceeds the 554 s high-water mark or fail-safe rate exceeds ~10%), container
health (no restarts/OOM), the runtime log secret-scan still clean, and
session-dir growth negligible.

### CP5 — First decision-quality review: ~2027-01-19, after 4–6 weekly scans

Analyze the accumulated `llm_sell_decisions` rows: verdict distribution,
HOLD rate, fail-safe rate, latency by model/variant. Write the first
LIVE-data section into [llm-strategy-experiments.md](llm-strategy-experiments.md)
alongside the replay-era findings, and state whether live behavior confirms
them. Flags raised here (a high fail-safe rate, degenerate all-HOLD verdicts,
latency drift) turn into investigation items — they do not stop the weekly
cadence.

### CP6 — Close the known leftovers

- Asset-digest enforcement test in `tests/test_static_cache.py`: the `?v=`
  cache tokens are currently self-managed, and the 2026-12-09 mobile-chat
  cache poisoning (commit 91142d6 shipped a `workspace.css` change without a
  token bump) is exactly the failure mode to pin.
- Owner-side: reload the phone once for the fresh `?v=20261209a` assets;
  glance at the GitHub Actions run for `main` at `0be6058`.

## Standing rules (unchanged by this plan)

- Keys live only in the secrets dir, mounted read-only; no key values or
  copies anywhere else. The dotenv guard contract (`extra=forbid` plus the
  declared deployment vars, pinned in `tests/test_settings_dotenv.py`) stays
  — never "fix" friction with `extra='ignore'`.
- The runtime stays pinned; any version bump revalidates the probe set first
  (the runtime's HTTP endpoints are experimental and version-sensitive).
- New models enter only through the gateway's server-side allowlist.
- No commits without the owner's order; review before commit; merges into
  `main` use `--no-ff`; pushes are owner-run.

## Explicit non-goals

- No paid-provider routes and no keyed search APIs — the runtime excludes
  search API keys by design; research rides the built-in keyless websearch.
- No Savings-book changes: type-D execution is paper-only and stays out of
  the real-money book regardless of any knob.
- No feature work is blocked by this plan; it only fixes what gets verified
  and when.
