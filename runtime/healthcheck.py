"""Unpaid readiness check: load the location and verify the restriction plugin.

V2.4.2 opens its HTTP listener before agent/plugin registration has converged:
``/api/agent`` can transiently return an empty list shortly after startup. The
security contract is about the converged state, so this check polls until the
strict assertions below hold, then fails closed at its deadline.
"""

import base64
import json
import os
import time
import urllib.request
from pathlib import Path

password = Path(os.environ["SENTINEL_PASSWORD_FILE"]).read_text().strip()
headers = {"Authorization": "Basic " + base64.b64encode(
    ("opencode:" + password).encode()).decode()}
base = "http://127.0.0.1:" + os.environ.get("SENTINEL_PORT", "4097")
# Poll budget stays under the deployment healthcheck timeout (10s): one slow
# attempt already costs seconds, so retries only make sense while one fits.
deadline = time.monotonic() + 8.0
results: dict = {}
while True:
    try:
        results = {}
        for endpoint in ("config", "agent", "plugin", "mcp", "websearch/provider"):
            request = urllib.request.Request(base + "/api/" + endpoint, headers=headers)
            with urllib.request.urlopen(request, timeout=3) as response:
                results[endpoint] = json.load(response)
        agents = results["agent"]["data"]
        assert {a["id"] for a in agents} == {"trade-chat", "trade-research"}
        assert all(a.get("description") == "trade-sentinel-runtime/1" for a in agents)
        custom = [p for p in results["plugin"]["data"] if p["source"]["type"] != "builtin"]
        assert len(custom) == 1
        assert custom[0]["id"] == "trade-sentinel-runtime"
        assert custom[0]["state"]["status"] == "active"
        assert results["mcp"]["data"] == []
        assert {p["id"] for p in results["websearch/provider"]["data"]} == {
            "exa", "tavily", "tinyfish"}
        break
    except (AssertionError, OSError) as e:
        if time.monotonic() >= deadline:
            observed = sorted(a.get("id", "?") for a in results.get("agent", {}).get("data", []))
            raise SystemExit(
                f"runtime identity check failed: {e!r} agents_observed={observed}") from e
        time.sleep(0.5)
