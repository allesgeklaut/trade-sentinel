# Dedicated OpenCode V2 runtime

This feature is **not deployed**. Do not reuse the developer OpenCode service,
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
- Chat has **zero tools**. Research exposes exactly
  `searxng_searxng_web_search` and `searxng_web_url_read`.
  Permissions alone do not remove built-in tools in V2.3.0; the plugin also
  filters the request tool surface and removes unrelated tools/agents.
- Retry/title/compaction hooks prevent hidden provider retries and auxiliary
  model calls. Research has a pre-dispatch 50-step runaway ceiling, also
  monitored by Python. It has a matching-session idle transport timeout,
  not a whole-research wall-clock budget.
- Python requires marker agents plus the exclusive active custom restriction
  plugin before submitting a prompt. A missing/broken plugin fails closed.
  API startup is asynchronous: wait for the supplied readiness check.

`runtime/Dockerfile` pins the official **V2.3.0 Linux x64** release and checksum.
`runtime/compose.example.yml` is an optional, separate example: non-root,
read-only filesystem, no capabilities, no public port, empty workspace,
dedicated state volume, and no application checkout/developer HOME mounts.
It is not included in the existing deployment compose file.

The Docker image is x64-only; porting to ARM requires the matching release
artifact/checksum. The image was built and readiness-smoked as UID 10001 with
read-only root, no capabilities, empty tmpfs workspace/state and
`--network none`. No service was deployed. The V2 binary/launcher/plugin were
also exercised with isolated directories and deterministic fake servers.

## Deliberate activation (not performed by this branch)

Provide only:

| Variable | Purpose |
| --- | --- |
| `SENTINEL_LLM_URL` | Approved **local LiteLLM proxy** base URL ending `/v1`, not a direct on-demand llama-server port. |
| `SENTINEL_MODEL_ID` | Approved proxy alias, default `qwen3.8-27b`; only this model is registered. |
| `SENTINEL_LLM_API_KEY` | Dedicated proxy key restricted server-side to that alias. Never mount developer credentials. |
| `SENTINEL_PASSWORD_FILE` | Dedicated runtime HTTP Basic password file; also mount it read-only in FastAPI. |

For an eventual isolated build, from the repository root:

```sh
docker build -f runtime/Dockerfile -t trade-opencode:2.3.0 .
```

Do not start/deploy it without authorization. An operator must attach FastAPI
and the runtime to the same private network and mount the dedicated password
file in the app. Then add the first `.env.example` OpenCode entry, retain the
old backend and explicitly select OpenCode in the dashboard.
Use full discovered `provider/model#variant` IDs. When a model exposes variants,
the adapter requires an explicit variant; the global `LLM_REASONING_EFFORT`
still overrides the generation setting and must be supported by that model.
The example network is internal (no general outbound access): the approved
proxy/MCP services must be reachable on that private network too. Restrict the
proxy key to the approved local alias; the runtime's model allowlist does not
replace the proxy's own authorization.

### Research remains disabled by default

There is **no default live MCP endpoint**. Without one, research records a
HOLD fail-safe before calling the provider. To connect a separately approved
endpoint, an operator must explicitly set all three runtime variables:

```text
SENTINEL_MCP_ENABLE=1
SENTINEL_RESEARCH_APPROVED=1
SENTINEL_MCP_URL=<approved endpoint>
```

The app's `SEARXNG_MCP_URL` remains the existing nightly/manual enable gate;
the native runtime uses its own endpoint configuration. Neither setting
authorizes any paid validation.

**Do not enable the shared live search endpoint during this migration.** Its
defaults include Exa. The user has not authorized Exa API calls or expensive
Mistral calls through OpenCode. No such calls are part of the tests.
Do not assume a local proxy makes every proxy alias unpaid.

## Verification and usage

Unit/application tests use `httpx.MockTransport`, ASGI and disposable SQLite.
Actual-runtime tests start the pinned installed binary in fresh HOME/XDG
directories, with deterministic **loopback-only** provider and MCP servers:

```sh
TS_OPENCODE_E2E=1 .venv/bin/python -m pytest \
  tests/test_opencode_runtime_e2e.py -q -s \
  --basetemp=/tmp/opencode/trade-v2-e2e
```

No real provider/search credentials are read. Test subprocesses are stopped
in fixture cleanup. This verifies role/history fidelity, real text deltas,
generation options, both chat HTTP routes, native search/article execution,
HOLD/EXIT/malformed/error verdicts, absent-MCP fail-safe, no provider retry,
forbidden chat tools, nightly ledger/JSONL persistence, and dedupe.

The fixture reports **synthetic** usage (not a paid evaluation):
one chat = 10 input / 4 output tokens; a three-step research consult =
30 input / 12 output tokens; reported fixture cost = $0.
These numbers verify usage accounting, not real-model quality or real spend.
Real-model/news quality and external MCP/provider compatibility remain untested.

Final isolated runtime run: **9 passed in 18.60s**; **23** fixture provider HTTP
requests, **22** successful fake generations, **10** fake MCP calls,
**220 input / 88 output synthetic tokens**, **$0 billed** and **zero external
API calls**. Targeted adapter/application/runtime configuration tests also pass.
Final targeted contract suite: **93 passed**. Expanded LLM/news/sell-layer/
proposal/ledger regression suite: **287 passed**. Ruff and `git diff --check`
pass.

Run `tests/test_sellreview.py` serially: its seed helper deletes/recreates a
fixed scratch database outside pytest's basetemp. Two concurrent suites can
therefore report SQLite “attempt to write a readonly database” even with
different basetemps.
The full run completed in 640.24s with **1,983 passed, 9 skipped, 2 failed and
3 errors**; all five failures/errors were in this scratch-DB setup while
another regression run overlapped. A subsequent isolated serial rerun of
`tests/test_sellreview.py` passed **all 26 tests**. The full-suite invocation
itself was not green; the serial rerun verifies the affected test file.

## Operational boundaries

The runtime is an inference/research service, not a trading service. It has no
portfolio DB, order endpoint or confirmation authority. Existing deterministic
trading/risk checks and proposal confirmation are unchanged.

Application history and ledgers remain authoritative. Temporary runtime
sessions are reconciled before completion, then interrupted/deleted with
bounded best-effort cleanup. If the runtime becomes unreachable during cleanup,
inspect its retained sessions before reconnecting. No automatic fallback,
retry, or duplicate prompt submission is performed.

V2 endpoints are experimental. Pin the runtime, rerun the real-binary fixture
suite before upgrades, and do not infer semantics from names: in V2.3.0 a tool
part's `executed: false` can mean a **successful local MCP** execution; terminal
tool state/result provides the execution audit.
