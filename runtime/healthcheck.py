"""Unpaid readiness check: load the location and verify the restriction plugin."""

import base64
import json
import os
import urllib.request
from pathlib import Path

password = Path(os.environ["SENTINEL_PASSWORD_FILE"]).read_text().strip()
headers = {"Authorization": "Basic " + base64.b64encode(
    ("opencode:" + password).encode()).decode()}
base = "http://127.0.0.1:" + os.environ.get("SENTINEL_PORT", "4097")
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
