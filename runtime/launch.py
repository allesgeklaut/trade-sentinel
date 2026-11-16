"""Start an explicitly owned, isolated OpenCode server, never shared discovery.

No live MCP is enabled by default. Used by the optional container and offline
end-to-end tests; this script does not modify any global configuration.
"""

import json
import os
from pathlib import Path


def configuration():
    model = os.environ.get("SENTINEL_MODEL_ID", "qwen3.8-27b")
    if not model or any(x in model.lower() for x in ("mistral", "exa")):
        raise ValueError("Only the explicitly approved local model is permitted")
    provider_url = os.environ["SENTINEL_LLM_URL"]
    if not provider_url.startswith(("http://", "https://")):
        raise ValueError("SENTINEL_LLM_URL must be an explicit HTTP(S) local proxy URL")
    allowed = ["searxng_searxng_web_search", "searxng_web_url_read"]
    deny = {"action": "*", "resource": "*", "effect": "deny"}
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"sentinel-local/{model}",
        "default_agent": "trade-chat",
        "snapshots": False,
        "compaction": {"auto": False},
        "plugins": [str(Path(__file__).parent / "plugin")],
        "providers": {
            "sentinel-local": {
                "name": "Trade Sentinel approved local proxy",
                "env": ["SENTINEL_LLM_API_KEY"],
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": provider_url},
                "models": {model: {"name": model, "modelID": model}},
            },
        },
        "policies": [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "sentinel-local", "effect": "allow"},
        ],
        "agents": {
            "trade-chat": {
                "description": "trade-sentinel-runtime/1", "mode": "primary",
                "system": "", "permissions": [deny],
            },
            "trade-research": {
                "description": "trade-sentinel-runtime/1", "mode": "primary",
                "system": "", "permissions": [
                    deny, *({"action": tool, "resource": "*", "effect": "allow"}
                            for tool in allowed),
                ],
            },
        },
    }
    # The shared search service includes paid Exa engines. Connecting it is a
    # deliberate operator action, NEVER an installation or test default.
    if os.environ.get("SENTINEL_MCP_ENABLE") == "1":
        if os.environ.get("SENTINEL_RESEARCH_APPROVED") != "1":
            raise ValueError("Research endpoint requires explicit approval")
        config["mcp"] = {"servers": {"searxng": {
            "type": "remote", "url": os.environ["SENTINEL_MCP_URL"],
        }}}
    return config


def main():
    os.umask(0o077)
    state = Path(os.environ.get("SENTINEL_STATE_DIR", "/state")).resolve()
    workspace = Path(os.environ.get("SENTINEL_WORKSPACE", "/workspace")).resolve()
    binary = os.environ.get("SENTINEL_OPENCODE_BIN", "/usr/local/bin/opencode")
    password_file = os.environ.get("SENTINEL_PASSWORD_FILE")
    password = (Path(password_file).read_text().strip() if password_file
                else os.environ.get("OPENCODE_SERVER_PASSWORD", ""))
    if not password:
        raise ValueError("Dedicated runtime password is required")
    for folder in ("home", "config", "data", "cache", "state", "tmp"):
        (state / folder).mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    config_path = state / "config" / "opencode.json"
    config_path.write_text(json.dumps(configuration()))
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(state / "home"),
        "XDG_CONFIG_HOME": str(state / "config"),
        "XDG_DATA_HOME": str(state / "data"),
        "XDG_CACHE_HOME": str(state / "cache"),
        "XDG_STATE_HOME": str(state / "state"),
        "TMPDIR": str(state / "tmp"),
        "OPENCODE_CONFIG_DIR": str(state / "config"),
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_SERVER_PASSWORD": password,
        "SENTINEL_LLM_API_KEY": os.environ.get("SENTINEL_LLM_API_KEY", ""),
    }
    os.chdir(workspace)
    os.execve(binary, [binary, "serve",
                      "--hostname", os.environ.get("SENTINEL_HOST", "127.0.0.1"),
                      "--port", os.environ.get("SENTINEL_PORT", "4096")], env)


if __name__ == "__main__":
    main()
