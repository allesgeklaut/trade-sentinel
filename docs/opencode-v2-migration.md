# OpenCode V2 backend migration

## Architecture and activation

Trade Sentinel remains a Python/FastAPI application. `app/llm.py` routes the
`opencode` backend to a small `httpx` adapter for the official V2 HTTP API.
The TypeScript `@opencode/client` uses the same contract; the embedded
`@opencode/sdk` would require an additional JavaScript host. The stateless
generation endpoint is unsuitable: it does not preserve native streaming,
history roles, research tools, or per-call generation controls.

See [restricted runtime setup](opencode-runtime.md). Do not point this adapter
at the developer service. Runtime configuration is separate from the application
checkout and from all developer HOME/XDG directories. Application history is
authoritative; each request uses a disposable runtime session. The dedicated
runtime plugin preserves role boundaries and generation settings.

Activation is explicit and **not a deployment performed by this change**:

1. Provision and verify the isolated runtime, with dedicated authentication.
2. New setups: `.env.example` now ships the OpenCode entry with
   `sentinel-local/deepseek-v4.1-flash-mistral#low` (thinking effort = the
   `#variant`, switchable in the dashboard). Existing deployments keep their
   persisted selection; any entry whose `type` is not `opencode` is skipped at
   startup with a warning, so there is no non-OpenCode backend to fall back to.
3. Select OpenCode in the dashboard or `POST /api/llm/select`. An existing
   persisted backend selection is deliberately respected.
4. Set `OPENCODE_RESEARCH_ENABLED=true` for native research (no external search
   URL). Verify both chat routes and one manual research consult before enabling
   scheduled usage. Use an isolated database, never the live paper books.

Failure handling: a transport failure never automatically switches models/
providers or retries a possibly billed request — there is no other backend kind
and no automatic fallback. No changes to trading/risk rules, proposal
confirmation, or fill authority are part of this migration.

## All LLM callers

| Caller | Migration behavior |
| --- | --- |
| Ticker `/api/chat/{ticker}/stream` | Existing filtered client history and deterministic context; native text deltas/thinking/done through `llm.chat_stream`. |
| Portfolio `/api/sim/chat` and `/stream` | Existing database history and proposal-only parsing remain in `sim.py`; confirmation and deterministic previews/execution unchanged. |
| Sell A/B/C (`selllayer.py`) | Existing `llm.chat`, frozen temperature and per-call timeout; parsers, fail-safe records, and ledger writer unchanged. |
| Background/manual news D (`newsagent.py`) | Native restricted OpenCode research loop; final output passes through the existing verdict parser and record builder. Tool trace/outage behavior remains app-owned. |
| Sell shadow CLI (`sellreview.py`) | Same non-streaming wire and generation settings; no separate backend or hidden fallback. |
| Replay/probe CLI (`optimize.py`) | Same `llm.chat` entry point; selecting OpenCode affects these callers too. These are not invoked as paid migration evaluations. |
| Backend/model labels and dashboard | `provider/model#variant` identifiers (the variant is the thinking effort); the persisted selection survives restarts. |

Direct search-engine context fetching in `news.py` and the legacy backend
research loops were removed on 2026-11-16; research is OpenCode-only. Native
`llm.chat(tools=...)` is rejected on OpenCode rather than silently discarding
tool schemas: news research uses its explicit session adapter. Existing
injected test transports remain supported.

## Safety and audit boundaries

- Chat exposes only the runtime's read-only `websearch`/`webfetch`. It can
  produce proposals, not execute trades.
- Research has only built-in `websearch`/`webfetch` with random keyless
  Exa/Tavily/TinyFish selection; no MCP is required.
- Chat exposes the same read-only pair on every turn; commentary before a
  tool call is never delivered and a non-read-only chat tool call fails
  closed. Proposal confirmation and deterministic risk checks are unchanged.
  No filesystem, shell, editing, subagents, developer MCP servers, or skills.
- Model/transport/permission/protocol errors fail closed. News failures become
  HOLD fail-safe consults through the existing parser/record contract.
- Native research metadata adds runtime session identity and usage alongside
  existing backend/model/trace/turns. Existing ledger and JSONL writers remain
  authoritative; runtime sessions are temporary.
- Live event streams have no replay. The adapter subscribes before submitting
  the prompt and reconciles persisted assistant messages before completion.
- There is no automatic paid-provider failover.

The user authorized small live local-Qwen and built-in keyless search checks,
not keyed Exa API evaluations or expensive Mistral calls. Automated tests use
loopback fixtures only. The runtime excludes search API keys. (Historical: the
legacy research path removed on 2026-11-16 could default to keyed Exa; native
research never uses it.)

## Official sources consulted

Consulted 2026-11-16; installed runtime reports V2.3.0. These endpoints are
experimental and should be revalidated when upgrading the pinned runtime.

- https://opencode.ai/docs/build/client — network client and live-only events
- https://opencode.ai/docs/build/sdk — embedded TypeScript host
- https://opencode.ai/docs/api and https://opencode.ai/docs/openapi.json —
  session, model, messages, event and permission contracts
- https://opencode.ai/docs/config — config discovery and precedence
- https://opencode.ai/docs/build/plugins/server — context and tool transforms
- https://opencode.ai/docs/cli — private server vs shared developer service
- https://opencode.ai/docs/websearch — random selection and 429 failover
- https://github.com/anomalyco/opencode/tree/v2.3.0/packages/core/src/plugin/websearch —
  pinned Exa/Tavily/TinyFish keyless implementations (documentation lists key
  variables, but only labels TinyFish's optional; the source confirms all three).
