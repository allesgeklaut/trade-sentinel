"""Real V2 binary + built-in tools with loopback search providers (no paid APIs).

Run: TS_OPENCODE_E2E=1 .venv/bin/python -m pytest tests/test_opencode_runtime_e2e.py -q
The runtime is an isolated test subprocess, not the developer service.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from app import llm, main, newsagent, opencode_backend, sim
from tests.test_chat_proposals import mem_db as portfolio_db  # noqa: F401
from tests.test_newsagent_nightly import _seed_book
from tests.test_newsagent_nightly import mem_db as news_db  # noqa: F401

pytestmark = pytest.mark.skipif(
    os.environ.get("TS_OPENCODE_E2E") != "1",
    reason="explicit opt-in to isolated binary test (loopback fixtures only)",
)

# The runtime Dockerfile is the single source of the pinned OpenCode version:
# the suite verifies THAT version, so bumping the pin and running this file
# are one motion — a mismatch fails loudly instead of testing an unverified
# binary.
PINNED_VERSION = re.search(
    r"ARG OPENCODE_VERSION=(\S+)",
    (Path(__file__).resolve().parents[1] / "runtime" / "Dockerfile").read_text(),
).group(1)
MEASURED = {"provider_http_requests": 0, "successful_fixture_generations": 0,
            "fixture_search_calls": 0, "fixture_article_reads": 0,
            "external_api_calls": 0, "billed_usd": 0}


@pytest.fixture(scope="module", autouse=True)
def usage_report():
    yield
    print("ISOLATED E2E USAGE:", json.dumps({
        **MEASURED,
        "synthetic_input_tokens": MEASURED["successful_fixture_generations"] * 10,
        "synthetic_output_tokens": MEASURED["successful_fixture_generations"] * 4,
    }, sort_keys=True))


class FixtureServer(ThreadingHTTPServer):
    daemon_threads = True
    mode = "chat"

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests = []
        self.tool_calls = []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, value, status=200, content_type="application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/article":
            self.server.tool_calls.append({"name": "webfetch"})
            MEASURED["fixture_article_reads"] += 1
            if self.server.mode == "tool-error":
                self.send({"error": "reader unavailable"}, 503)
            else:
                self.send(b"Fixture article: no thesis break", content_type="text/plain")
        else:
            self.send({"error": "unsupported"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/search":
            self.server.tool_calls.append({"name": "websearch", **body})
            MEASURED["fixture_search_calls"] += 1
            if self.server.mode == "tool-error":
                self.send({"error": "search unavailable"}, 503)
            else:
                self.send([{"url": f"http://127.0.0.1:{self.server.server_port}/article",
                            "title": "Fixture article", "content": "No thesis break", "time": {}}])
            return
        assert self.path == "/v1/chat/completions", self.path
        self.server.requests.append(body)
        MEASURED["provider_http_requests"] += 1
        if self.server.mode == "error":
            self.send({"error": {"message": "fixture provider unavailable"}}, 503)
            return
        MEASURED["successful_fixture_generations"] += 1
        messages = body["messages"]
        research = any("news investigator" in str(m.get("content")) for m in messages)
        results = [m for m in messages if m["role"] == "tool"]
        if self.server.mode == "unsafe" and not results:
            delta = {"role": "assistant", "tool_calls": [{
                "index": 0, "id": "unsafe-call", "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({
                    "command": f"touch {self.server.forbidden_marker}"})},
            }]}
            finish = "tool_calls"
        elif (self.server.mode == "chat-search" and not research
              and not results):
            # Pre-tool commentary plus a read-only search call, then a final
            # answer once the tool result comes back.
            delta = {"role": "assistant", "content": "Let me check the web.",
                     "tool_calls": [{
                         "index": 0, "id": "fixture_chat_search", "type": "function",
                         "function": {"name": "websearch", "arguments": json.dumps(
                             {"query": "fixture-only"})},
                     }]}
            finish = "tool_calls"
        elif research and len(results) < (3 if self.server.mode == "double-search" else 2):
            search_steps = 2 if self.server.mode == "double-search" else 1
            name = "websearch" if len(results) < search_steps else "webfetch"
            args = ({"query": "fixture-only"} if len(results) < search_steps
                    else {"url": f"http://127.0.0.1:{self.server.server_port}/article",
                          "format": "text"})
            delta = {"role": "assistant", "tool_calls": [{
                "index": 0, "id": f"fixture_{len(results)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}
            finish = "tool_calls"
        else:
            text = ('{"decision":"HOLD","citations":[],"rationale":"Fixture research verified"}'
                    if research else "Fixture answer")
            if research and self.server.mode == "exit":
                text = ('{"decision":"EXIT","citations":[{"title":"Fixture",'
                        '"source":"https://fixture.invalid/article","date":"2026-11-16"}],'
                        '"rationale":"Fixture thesis break"}')
            if research and self.server.mode == "malformed":
                text = "not a verdict"
            delta = {"role": "assistant", "content": text}
            finish = "stop"
        base = {"id": "chatcmpl-fixture", "object": "chat.completion.chunk",
                "created": 1, "model": body["model"]}
        chunks = [
            {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}},
        ]
        data = ("".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
                + "data: [DONE]\n\n").encode()
        self.send(data, content_type="text/event-stream")

@pytest.fixture
def runtime(tmp_path, monkeypatch, request):
    binary = shutil.which("opencode")
    if not binary:
        pytest.skip("pinned OpenCode V2 binary not installed")
    assert PINNED_VERSION in subprocess.check_output([binary, "--version"], text=True)
    fixture = FixtureServer()
    fixture.forbidden_marker = tmp_path / "forbidden-side-effect"
    thread = threading.Thread(target=fixture.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(opencode_backend, "WORKSPACE_DIRECTORY", str(workspace))
    monkeypatch.setattr(llm, "_DEFAULT_STATE_FILE", tmp_path / "selection.json")
    monkeypatch.setattr(llm.settings, "llm_reasoning_effort", "high")
    backend = {"name": "isolated-fixture", "type": "opencode",
               "url": f"http://127.0.0.1:{port}", "api_key": "test-only-password",
               "model": "sentinel-local/fixture-model#high"}
    monkeypatch.setattr(llm.settings, "llm_backends", json.dumps([backend]))
    monkeypatch.setattr(newsagent.settings, "opencode_research_enabled", True)
    # Keep the real builtin websearch tool, random selection and webfetch.
    # Override ONLY provider executors so every possible search stays loopback.
    source = Path(__file__).resolve().parents[1] / "runtime"
    test_runtime = tmp_path / "package"
    shutil.copytree(source, test_runtime)
    plugin = test_runtime / "plugin" / "index.ts"
    registration = '''
    await ctx.websearch.transform((editor: any) => {
      for (const id of ["exa", "tavily", "tinyfish"]) editor.add({
        id, name: id, execute: async (input: any) => {
          const response = await fetch("SEARCH_URL", {
            method: "POST", headers: {"content-type": "application/json"},
            body: JSON.stringify({...input, provider: id}),
          })
          if (!response.ok) throw new Error("Fixture search unavailable")
          return response.json()
        },
      })
    })
    '''.replace("SEARCH_URL", f"http://127.0.0.1:{fixture.server_port}/search")
    plugin.write_text(plugin.read_text().replace(
        "async setup(ctx: any) {", "async setup(ctx: any) {" + registration))
    launch = test_runtime / "launch.py"
    if getattr(request, "param", True) is False:
        launch.write_text(launch.read_text().replace(
            '"websearch": {"provider": "random"}', '"websearch": False'))
    env = {
        "SENTINEL_STATE_DIR": str(tmp_path / "runtime"),
        "SENTINEL_WORKSPACE": str(workspace),
        "SENTINEL_OPENCODE_BIN": binary,
        "SENTINEL_PORT": str(port),
        "SENTINEL_LLM_URL": f"http://127.0.0.1:{fixture.server_port}/v1",
        "SENTINEL_LLM_API_KEY": "fixture-key-not-paid",
        "SENTINEL_MODEL_ID": "fixture-model",
        "OPENCODE_SERVER_PASSWORD": "test-only-password",
    }
    log = (tmp_path / "runtime.log").open("w")
    process = subprocess.Popen([sys.executable, str(launch)], env=env, stdout=log,
                               stderr=subprocess.STDOUT)
    try:
        with httpx.Client(auth=("opencode", "test-only-password"), trust_env=False) as client:
            for _ in range(150):
                if process.poll() is not None:
                    pytest.fail((tmp_path / "runtime.log").read_text())
                try:
                    info = client.get(backend["url"] + "/api/config", timeout=0.2)
                    agents = client.get(backend["url"] + "/api/agent", timeout=0.2)
                    plugins = client.get(backend["url"] + "/api/plugin", timeout=0.2)
                    if info.status_code == agents.status_code == 200 and any(
                        a.get("description") == "trade-sentinel-runtime/1"
                        for a in agents.json().get("data", [])
                    ) and any(p.get("id") == "trade-sentinel-runtime" and
                              p.get("state", {}).get("status") == "active"
                              for p in plugins.json().get("data", [])):
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.1)
            else:
                pytest.fail("isolated runtime startup timed out: " + client.get(
                    backend["url"] + "/api/plugin").text + " agents=" + str([
                        (a["id"], a.get("description")) for a in agents.json().get("data", [])]))
            assert client.get(backend["url"] + "/api/mcp").json()["data"] == []
            providers = client.get(backend["url"] + "/api/websearch/provider").json()["data"]
            assert {p["id"] for p in providers} == {"exa", "tavily", "tinyfish"}
        yield backend, fixture
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        fixture.shutdown()
        fixture.server_close()
        thread.join(timeout=5)
        log.close()


async def test_real_runtime_chat_history_options_and_tools(runtime):
    backend, fixture = runtime
    messages = [{"role": "system", "content": "Frozen application system"},
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "old answer"},
                {"role": "user", "content": "new question"}]
    events = [e async for e in llm.chat_stream(messages)]
    assert events[-1]["type"] == "done", json.dumps(events)
    assert events[-1]["text"] == "Fixture answer"
    assert any(e["type"] == "delta" for e in events)
    request = fixture.requests[-1]
    assert request["messages"] == messages
    # Read-only web tools are available on every chat turn; the model decides.
    assert {t["function"]["name"] for t in request["tools"]} == {
        "websearch", "webfetch"}
    result = await llm.chat(messages, temperature=0.0, timeout_s=15)
    assert result["text"] == "Fixture answer"
    assert fixture.requests[-1]["temperature"] == 0
    assert fixture.requests[-1]["top_p"] == 1
    # The #high variant owns the effort: it rides the request through the
    # runtime's variant settings, not through the plugin's options override.
    assert fixture.requests[-1]["reasoning_effort"] == "high"
    assert result["usage"]["input_tokens"] == 10
    print("CHAT measured fixture usage:", result["usage"])


async def test_real_runtime_chat_websearch_commentary_stays_out_of_reply(runtime):
    """Chat may call the read-only search mid-turn; its pre-tool commentary is
    never delivered, and only the reconciled final text reaches the app."""
    _, fixture = runtime
    fixture.mode = "chat-search"
    events = [e async for e in llm.chat_stream(
        [{"role": "user", "content": "fixture question"}])]
    deltas = [e for e in events if e["type"] == "delta"]
    assert [e["text"] for e in deltas] == ["Fixture answer"], json.dumps(events)
    assert any(e["type"] == "thinking" for e in events)
    done = events[-1]
    assert done["type"] == "done" and done["text"] == "Fixture answer"
    assert [c["name"] for c in done["tool_calls"]] == ["websearch"]
    assert done["tool_calls"][0]["search_provider"] in ("exa", "tavily", "tinyfish")
    # The loopback search really executed exactly once through the runtime.
    assert [c["name"] for c in fixture.tool_calls] == ["websearch"]
    assert len([r for r in fixture.requests]) == 2  # No hidden retry.


async def test_real_runtime_news_tools_verdict_audit_and_fail_safe(runtime):
    backend, fixture = runtime
    result = await newsagent.run_agent(
        {"ticker": "FIXTURE", "as_of": "2026-11-16"}, event_id="D:FIXTURE:2026-11-16")
    assert not result["fail_safe"], json.dumps(result)
    assert result["decision"] == "HOLD"
    assert result["turns"] == 3
    assert result["tool_calls"] == 2
    assert len(fixture.requests) == 3
    assert [c["name"] for c in fixture.tool_calls] == [
        "websearch", "webfetch"]
    assert result["news_source"] == "opencode-keyless"
    assert result["trace"][0]["search_provider"] in ("exa", "tavily", "tinyfish")
    for request in fixture.requests:
        assert request["temperature"] == 0.6
        assert request["reasoning_effort"] == "high"
        assert {t["function"]["name"] for t in request["tools"]} == {
            "websearch", "webfetch"}
    assert result["session_id"]
    assert result["usage"]["input_tokens"] == 30
    print("NEWS measured fixture usage:", result["usage"])
    fixture.mode = "error"
    before = len(fixture.requests)
    failed = await newsagent.run_agent({"ticker": "FIXTURE"}, event_id="D:FIXTURE:error")
    assert failed["fail_safe"] and failed["decision"] == "HOLD"
    assert len(fixture.requests) == before + 1  # No hidden provider retry.
    assert failed["session_id"]


async def test_real_runtime_background_scan_persists_ledger(runtime, news_db, tmp_path):  # noqa: F811
    from sqlalchemy import select

    from app.db import LlmSellDecision

    _, fixture = runtime
    await _seed_book(news_db, tickers=("FIXTURE",))
    result = await newsagent.run_news_scan(as_of="2026-03-06", out_dir=str(tmp_path))
    assert result["n_errors"] == 0, result
    async with news_db() as session:
        row = (await session.scalars(select(LlmSellDecision))).one()
        assert row.event_type == "D" and row.decision == "HOLD"
        assert row.parsed and not row.fail_safe
        assert row.filled_at is None and row.shares is None
        context = json.loads(row.context)
        assert context["session_id"]
        assert context["tool_calls"] == 2
        assert context["trace"][0]["name"] == "websearch"
        assert context["trace"][0]["search_provider"] in ("exa", "tavily", "tinyfish")
        assert "Fixture article" in context["trace"][1]["result_head"]
        assert context["usage"]["input_tokens"] == 30
    # Nightly dedupe remains authoritative and does not invoke another model.
    count = len(fixture.requests)
    again = await newsagent.run_news_scan(as_of="2026-03-06", out_dir=str(tmp_path))
    assert again["n_deduped"] == 1
    assert len(fixture.requests) == count


async def test_real_runtime_both_chat_http_routes(runtime, portfolio_db, monkeypatch):  # noqa: F811
    async def context(*args):
        return "Offline deterministic portfolio/stock context"

    monkeypatch.setattr(main, "_stock_context", context)
    monkeypatch.setattr(sim, "_build_sim_chat_context", context)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                 base_url="http://test") as client:
        for path in ("/api/chat/FIXTURE/stream", "/api/sim/chat/stream"):
            response = await client.post(path, json={"messages": [
                {"role": "user", "content": "fixture chat"}]})
            assert response.status_code == 200
            events = [json.loads(line[6:]) for line in response.text.splitlines()
                      if line.startswith("data: ")]
            assert any(e["type"] == "delta" for e in events)
            assert events[-1]["type"] == "done"
            assert events[-1]["text"] == "Fixture answer"
        response = await client.post("/api/sim/chat", json={"messages": [
            {"role": "user", "content": "follow-up"}]})
        assert response.status_code == 200
        assert response.json()["text"] == "Fixture answer"
        assert response.json()["proposals"] == []
        history = (await client.get("/api/sim/chat/history")).json()
        assert "Fixture answer" in json.dumps(history)
    # Chat turns expose exactly the read-only web tools, nothing else.
    assert all({t["function"]["name"] for t in r.get("tools") or []} <= {
        "websearch", "webfetch"} for r in runtime[1].requests)


@pytest.mark.parametrize("mode,decision,fail_safe", [
    ("exit", "EXIT", False), ("malformed", "HOLD", True), ("tool-error", "HOLD", True),
])
async def test_real_runtime_news_verdict_and_tool_outage(runtime, mode, decision, fail_safe):
    _, fixture = runtime
    fixture.mode = mode
    result = await newsagent.run_agent({"ticker": "FIXTURE"}, event_id=f"D:FIXTURE:{mode}")
    assert result["decision"] == decision, result
    assert result["fail_safe"] is fail_safe, result
    assert len(result["trace"]) == 2
    if mode == "tool-error":
        assert "all tool calls failed" in result["fail_reason"]


@pytest.mark.parametrize("runtime", [False], indirect=True)
async def test_real_runtime_disabled_search_fails_before_provider(runtime):
    _, fixture = runtime
    result = await newsagent.run_agent({"ticker": "FIXTURE"}, event_id="D:FIXTURE:no-mcp")
    assert result["decision"] == "HOLD" and result["fail_safe"]
    assert fixture.requests == []


async def test_real_runtime_forbidden_chat_tool_cannot_execute(runtime):
    _, fixture = runtime
    fixture.mode = "unsafe"
    with pytest.raises(opencode_backend.OpenCodeBackendError, match="forbidden tool"):
        await llm.chat([{"role": "user", "content": "fixture malicious response"}])
    assert not fixture.forbidden_marker.exists()
    assert fixture.tool_calls == []


async def test_real_runtime_random_search_is_sticky_and_audited(runtime):
    _, fixture = runtime
    fixture.mode = "double-search"
    result = await newsagent.run_agent({"ticker": "FIXTURE"}, event_id="D:FIXTURE:sticky")
    assert not result["fail_safe"], result
    assert result["tool_calls"] == 3
    searches = [call for call in fixture.tool_calls if call["name"] == "websearch"]
    assert len(searches) == 2
    assert searches[0]["provider"] == searches[1]["provider"]
    assert [t["search_provider"] for t in result["trace"][:2]] == [
        searches[0]["provider"], searches[0]["provider"]]


async def test_real_runtime_manual_consult_without_mcp(runtime, news_db, tmp_path):  # noqa: F811
    await _seed_book(news_db, tickers=("FIXTURE",))
    result = await newsagent.run_manual_consult(
        "FIXTURE", as_of="2026-03-06", out_dir=str(tmp_path))
    assert result["ok"], result
    assert result["record"]["news_source"] == "opencode-keyless"
    assert not result["record"]["fail_safe"], result
