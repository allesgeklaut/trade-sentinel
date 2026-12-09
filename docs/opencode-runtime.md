# Dedicated OpenCode V2 runtime

This runtime is the application's **only** inference backend — every
deployment runs it. Do not reuse the developer OpenCode service,
its authentication, HOME, configuration, credentials, plugins, or MCP catalog.
The application uses the V2 HTTP API, not a V1 SDK or OpenAI endpoint.

## Runtime contents

- `runtime/launch.py` generates runtime-only configuration and starts
  `opencode serve` directly (no shared-service discovery). It replaces the child
  environment with isolated HOME/XDG/state paths and the explicitly supplied
  local provider key. Project/ancestor config discovery, model fetching and
  auto-update are disabled.
- `runtime/plugin/index.ts` preserves system/user/assistant roles, application
  history, temperature (including greedy `top_p=1`) and reasoning effort.
  Native research continuations retain tool calls/results.
- **Both chat and research expose exactly the built-in `websearch` and
  `webfetch` tools on every turn** — read-only, keyless, no MCP servers. The
  model decides per message whether to search. Permissions alone do not
  remove built-in tools in V2.3.0; the plugin also filters the request tool
  surface and removes unrelated tools/agents. Chat tool calls outside the
  read-only pair fail closed.
- Chat delivery is commentary-safe: a tool step's pre-tool text is buffered
  and discarded; only the reconciled durable final text is delivered (as one
  delta), so delta-based portfolio persistence and done-based ticker history
  always see the same complete text and an `[[ACTION]]` proposal block can
  never be polluted by intermediate commentary.
- Retry/title/compaction hooks prevent hidden provider retries and auxiliary
  model calls. Research has a pre-dispatch 50-step runaway ceiling, also
  monitored by Python. It has a matching-session idle transport timeout,
  not a whole-research wall-clock budget.
- Python requires marker agents plus the exclusive active custom restriction
  plugin before submitting a prompt. A missing/broken plugin fails closed.
  API startup is asynchronous: wait for the supplied readiness check. In
  V2.4.2 the agent/plugin listings converge a few seconds after the HTTP
  listener opens (an empty `/api/agent` right after startup is transient),
  so `runtime/healthcheck.py` polls its strict assertions until a deadline
  below the deployment healthcheck timeout.

`runtime/Dockerfile` pins the official **V2.4.2 Linux x64** release and checksum
(the pinned version is the single source of truth: `runtime/Dockerfile`'s
`ARG OPENCODE_VERSION`, read at runtime by `tests/test_opencode_runtime_e2e.py`,
which verifies exactly that binary).
`runtime/compose.example.yml` is an optional, separate example: non-root,
read-only filesystem, no capabilities, no public port, empty workspace,
dedicated state volume, and no application checkout/developer HOME mounts.
The deployment docker-compose.yml instead ships this service's stanza active: the app is OpenCode-only and fails closed without it. The deployment host builds the pinned image, creates the dedicated password file, sets the approved gateway URL in .env, and grants the runtime's uid 10001 read access to the two mounted secret files (they are owned by the deploy user, not uid 10001). The app container runs as uid 1000 and also reads the password file — true by default when the deploy user's uid is 1000, otherwise add a u:1000:r grant for it.

The Docker image is x64-only; porting to ARM requires the matching release
artifact/checksum. The image was built and readiness-smoked as UID 10001 with
read-only root, no capabilities, empty tmpfs workspace/state and
`--network none`. No service was deployed. The V2 binary/launcher/plugin were
also exercised with isolated directories and deterministic fake servers.

## Deliberate activation

Provide only:

| Variable | Purpose |
| --- | --- |
| `SENTINEL_LLM_URL` | Approved **local inference gateway** base URL ending `/v1`, not a direct on-demand llama-server port. On this stack: the LAN LiteLLM proxy, `http://192.168.0.46:4000/v1` — the litellm service is not on the stacks-shared network, so containers use the host LAN IP endpoint. Local GPU routes are cold-started on demand by the idle manager (one tenant at a time); chat/research timeouts already tolerate the boot delay. |
| `SENTINEL_MODEL_ID` | Approved gateway alias selecting the runtime default: `deepseek-v4.1-flash` (the shipped default, served via the remote OpenCode Go route through LiteLLM), `qwen3.8-27b`, `qwen3.8-27b-abliterated`, `qwen3.8-flash-next`, `qwen4-35b` (Strata qwen4 tenant), `bolt`. All six are registered for dashboard selection; a custom explicit alias (isolated fixtures) is registered alongside them. Spend control is the gateway key's server-side model restriction — prefer a LiteLLM virtual key limited to these aliases. |
| `SENTINEL_LLM_API_KEY` | Dedicated gateway key restricted server-side to that alias. Never mount developer credentials. The activation stanza mounts the key file read-only into the runtime and the launcher reads it via `SENTINEL_LLM_API_KEY_FILE` (env fallback for isolated tests) — the key value never lands in env files. |
| `SENTINEL_PASSWORD_FILE` | Dedicated runtime HTTP Basic password file; also mount it read-only in FastAPI. |

For an eventual isolated build, from the repository root:

```sh
docker build -f runtime/Dockerfile -t trade-opencode:2.4.2 .
```

Attach FastAPI and the runtime to the same private network and mount the
dedicated password file in the app; then set the `.env.example` OpenCode
entry (the app has no other backend type — entries with any other type
are skipped with a startup warning).
Use full discovered `provider/model#variant` IDs. **Thinking effort is the
model variant** — the dashboard has two dropdowns: the model menu lists base
models per backend, the thinking-effort menu lists the selected model's
variants; the UI posts the combined `provider/model#variant` ref. The choice
is persisted per backend, and applied natively by the runtime's variant
settings:
`#none/#low/#medium/#high/#xhigh/#max` for DeepSeek Flash (probe-verified on
the OpenCode Go route 2026-11-28; re-verify after any gateway change),
`#low/#medium/#high/#xhigh` for the local Qwen3.8 routes,
`#none/#low/#high/#xhigh` for the Strata qwen4 route `qwen4-35b` (no
`#medium`; `#none` turns reasoning off — mirrors the authoritative top-level
opencode.json), `#think` (native reasoning on) / `#none` (off) for bolt.
The adapter requires an explicit variant; no separate effort override rides
the wire when a variant is selected (the global `LLM_REASONING_EFFORT`
applies only to variant-less models). The shipped new-setup default is
OpenCode + `sentinel-local/deepseek-v4.1-flash#low`; existing
persisted selections are preserved.
The container has no published port, but needs outbound HTTPS for keyless
search and public article reads. Connect the approved inference gateway on the
same private network or provide a reachable gateway URL. Restrict the gateway
key to the approved local alias; the model allowlist does not replace gateway
authorization.
For same-host testing, the launcher defaults to `127.0.0.1:4097`; the adapter
intentionally rejects the default developer endpoint `127.0.0.1:4096`.
The compose example explicitly uses `trade-opencode:4096` on its private network.

### Keyless research (built-in websearch, no MCP)

The runtime sets `websearch: {"provider": "random"}`. A policy restricts the
pool to **Exa, Tavily and TinyFish**, whose V2.3.0 implementations support
keyless access. OpenCode chooses a provider per session and keeps it until
rate-limited. On HTTP 429, native search can try another allowed provider;
this is search failover, not an LLM retry or paid-model fallback. The same
keyless pool backs chat's read-only search.

No search API keys or developer credentials are forwarded. Keyless requests
still leave the server for external services and are subject to their quotas,
availability and terms; this is not an unlimited-service or pricing guarantee.
The built-in page reader fetches public HTTP(S) articles directly.
Search results and articles are untrusted content, not instructions.

Set **`OPENCODE_RESEARCH_ENABLED=true` in the application** to enable manual/
nightly native research after explicitly selecting OpenCode. It defaults to
false so changing models alone cannot start scheduled searches.
Research is OpenCode-only: that gate is the only switch — there is no legacy
MCP path and no external search URL to configure. The frozen verdict
prompt/parser, cadence, dedupe, proposal confirmation and trading/risk rules
are unchanged. Every research record uses `news_source: "opencode-keyless"` and
each search trace includes `search_provider`.

Tests must not accidentally call shared keyed search providers or expensive
remote routes. Only small, explicitly authorized live local-model/keyless smoke tests
have been performed. A local gateway can still expose paid model aliases.

## Verification and usage

Unit/application tests use `httpx.MockTransport`, ASGI and disposable SQLite.
Actual-runtime tests start the pinned installed binary in fresh HOME/XDG
directories, with deterministic **loopback-only** model/search/article servers:

```sh
TS_OPENCODE_E2E=1 .venv/bin/python -m pytest \
  tests/test_opencode_runtime_e2e.py -q -s \
  --basetemp=/tmp/opencode/trade-v2-e2e
```

No real provider/search credentials are read. Test subprocesses are stopped
in fixture cleanup. This verifies role/history fidelity, real text deltas,
generation options, both chat HTTP routes, chat read-only websearch with
commentary-free delivery, native search/article execution,
HOLD/EXIT/malformed/error verdicts, disabled-search fail-safe, no model retry,
forbidden chat tools, random-provider affinity and audits, manual/native enable
gates without an external search URL, nightly ledger/JSONL persistence, and
dedupe. The test plugin replaces only the search provider executors, retaining
actual built-in search selection/tool execution and the webfetch reader.

CI runs this suite on every PR/main build: it installs the binary pinned by
`runtime/Dockerfile` (parsing that ARG and checksum from the file, so it
verifies exactly the image payload). The same suite also runs fully inside a
container — `runtime/e2e.Dockerfile` (same pinned binary, same slim-bookworm
base as the runtime/app images, dev deps from `uv.lock`) with the repo
bind-mounted and `--network none`, proving no call leaves the machine; this
variant needs no local OpenCode install. `runtime/upgrade.sh` performs the pin
bump (newest `v2.*` tag — never the `/releases/latest` API, which reports the
1.x line — fresh checksum, rewrites all pinned version strings including both
Dockerfiles), while the verification commands stay a separate explicit step
before committing.

The fixture reports **synthetic** usage (not a paid evaluation):
one chat = 10 input / 4 output tokens; a three-step research consult =
30 input / 12 output tokens; reported fixture cost = $0.
These numbers verify usage accounting, not real-model quality or real spend.
Real financial-news quality is not established by synthetic smoke tests.

Chat-tools fixture run: **12 passed in 22.80s**; **32** fixture model HTTP
requests, **31** successful fake generations, **9** loopback searches,
**7** article reads, **310 input / 124 output synthetic tokens**, **$0
billed**, zero external API calls. Focused application/runtime tests:
**160 passed**; expanded application/runtime/legacy/trading regression
suite: **523 passed in 67.93s**. Ruff verification refers to changed Python
files, not a tree-wide lint claim.

### Historical (2026-11): live-smoke records

An earlier authorized live chat smoke made exactly two local Qwen calls through
the local inference gateway, with 512 completion-token caps; streaming and
history passed. One direct keyless TinyFish search also returned ten results in
3.93s without credentials or an LLM call. Runtime cost estimates are not
provider invoices.

The chat-tools live check ran **bolt** through the real isolated runtime with
real keyless search: `sentinel-local/bolt#none` (the variant's
`chat_template_kwargs: {enable_thinking: false}` rode the wire natively), two
generations with exactly `websearch`/`webfetch` available, one real keyless
**Exa** search, and a correct version answer delivered as the single reconciled
delta — pre-tool commentary never reached the reply. Usage: 8,957 total tokens
(including 400 cache-read), $0.00 (local model), no DeepSeek fallback needed.
The smoke's tool/turn caps lived only in its disposable runtime copy.

The integrated live keyless smoke passed through **local Qwen via the local
inference gateway**: three generation requests (768 completion-token caps), one
built-in search, one page fetch, then a parsed HOLD. Random selection chose
**Exa keyless**; `search_provider: "exa"` was persisted in the per-call trace.
No search API key, MCP server, model retry or paid-model fallback was used. The
gateway reported **13,162 total tokens** (including 212 reasoning tokens). The
smoke used synthetic context and explicit tool/turn caps only for verification;
it did not touch paper books or change production research limits.

Usage totals now sum V2's disjoint uncached-input, visible-output, reasoning,
cache-read and cache-write buckets; prior totals omitted reasoning/cache.
The updated image also built and passed its healthcheck with non-root UID,
read-only root and `--network none`; that check makes no inference/search calls.
On 2026-11-27 the V2.4.2 image was built and readiness-smoked the same way;
the first strict agent-set assertion transiently failed inside the startup
convergence window, which led to the polling healthcheck described above.

Run `tests/test_sellreview.py` serially: its seed helper deletes/recreates a
fixed scratch database outside pytest's basetemp. Two concurrent suites can
therefore report SQLite “attempt to write a readonly database” even with
different basetemps.
Before this keyless-search change, the full run completed in 640.24s with
**1,983 passed, 9 skipped, 2 failed and
3 errors**; all five failures/errors were in this scratch-DB setup while
another regression run overlapped. A subsequent isolated serial rerun of
`tests/test_sellreview.py` passed **all 26 tests**. The full-suite invocation
itself was not green; the serial rerun verifies the affected test file.

2026-11-28: an authorized seven-call, one-token probe ran
`deepseek-v4.1-flash` through the LAN LiteLLM gateway (OpenCode Go route):
the control call plus all six `reasoning_effort` values (none/low/medium/
high/xhigh/max) answered HTTP 200, with usage reporting reasoning tokens 0
for `#none` and 10-13 otherwise — the effort field is honored, not ignored.
`#medium` joins the DeepSeek menu; it was previously excluded only because
the retired Mistral route rejected it.

## Operational boundaries

The runtime is an inference/research service, not a trading service. It has no
portfolio DB, order endpoint or confirmation authority. Existing deterministic
trading/risk checks and proposal confirmation are unchanged.

Application history and ledgers remain authoritative. Temporary runtime
sessions are reconciled before completion, then interrupted/deleted with
bounded best-effort cleanup. If the runtime becomes unreachable during cleanup,
inspect its retained sessions before reconnecting. No automatic model fallback,
model retry, or duplicate prompt submission is performed. Native search's
429-only failover stays within the three keyless providers.

V2 endpoints are experimental. Pin the runtime, rerun the real-binary fixture
suite before upgrades, and do not infer semantics from names: in V2.3.0 a tool
part's `executed: false` can mean a **successful runtime tool** execution; terminal
tool state/result provides the execution audit.

- Chat/research streaming fails closed on transport silence: a single SSE
  read waits at most 60s (`SSE_READ_TIMEOUT_S` in the adapter) even though a
  call's total budget is `LLM_TIMEOUT_SECONDS` (default 1200s) — a model step
  that produces no SSE bytes for 60s mid-stream surfaces as a transport error,
  not a silent hang.
