"""Start an explicitly owned, isolated OpenCode server, never shared discovery.

Research uses built-in keyless websearch/webfetch, never developer MCP. Used
by the optional container and offline end-to-end tests; this script does not
modify any global configuration.
"""

import json
import os
from pathlib import Path


def configuration():
    model = os.environ.get("SENTINEL_MODEL_ID", "deepseek-v4.1-flash")
    if not model:
        raise ValueError("SENTINEL_MODEL_ID must not be empty")
    # The explicitly approved gateway aliases, served by the LAN LiteLLM
    # proxy: deepseek-v4.1-flash rides the remote OpenCode Go route, the
    # others are local GPU models. Spend control is the gateway key's
    # server-side model restriction; an explicit unapproved alias (isolated
    # fixtures / operator override) is registered alongside the approved set.
    approved = {"deepseek-v4.1-flash", "qwen3.8-27b",
                "qwen3.8-27b-abliterated", "qwen3.8-flash-next", "qwen4-35b",
                "bolt"}
    if model not in approved:
        # An explicit custom alias (isolated fixtures / operator override) is
        # registered alongside the approved set.
        approved.add(model)
    provider_url = os.environ["SENTINEL_LLM_URL"]
    if not provider_url.startswith(("http://", "https://")):
        raise ValueError("SENTINEL_LLM_URL must be an explicit HTTP(S) local proxy URL")
    allowed = ["websearch", "webfetch"]
    deny = {"action": "*", "resource": "*", "effect": "deny"}
    # Thinking effort is the model VARIANT (#id). Explicit variants pin each
    # route's real server vocabulary: the DeepSeek Flash OpenCode Go route takes
    # none | low | medium | high | xhigh | max (probe-verified 2026-11-28;
    # re-verify with a 1-token probe after any gateway change); the
    # llama-server Qwen3.8 routes take low | medium | high | xhigh; the Strata
    # qwen4 route deviates (no #medium, #none turns reasoning off). Bolt
    # disables thinking via its chat template instead.
    def _effort_variants(values):
        return [{"id": value, "settings": {"reasoningEffort": value}}
                for value in values]

    variant_map = {
        "deepseek-v4.1-flash": _effort_variants(
            ["none", "low", "medium", "high", "xhigh", "max"]),
        "qwen3.8-27b": _effort_variants(["low", "medium", "high", "xhigh"]),
        "qwen3.8-27b-abliterated": _effort_variants(
            ["low", "medium", "high", "xhigh"]),
        "qwen3.8-flash-next": _effort_variants(["low", "medium", "high", "xhigh"]),
        # Qwen4-35B-A3B on the Strata qwen4 tenant (gateway alias qwen4-35b):
        # no #medium on this route, and #none turns reasoning off. Mirrors
        # the authoritative top-level opencode.json variants; re-verify with
        # a 1-token probe after any gateway change like every other route.
        "qwen4-35b": [
            {"id": "none", "settings": {"reasoningEffort": "off"}},
            {"id": "low", "settings": {"reasoningEffort": "low"}},
            {"id": "high", "settings": {"reasoningEffort": "high"}},
            {"id": "xhigh", "settings": {"reasoningEffort": "xhigh"}},
        ],
        # A thinking model: explicit on/off variants — #think keeps its native
        # reasoning (the server default), #none disables it via the chat
        # template for fast tool-heavy chat turns.
        "bolt": [
            {"id": "think", "body": {
                "chat_template_kwargs": {"enable_thinking": True}}},
            {"id": "none", "body": {
                "chat_template_kwargs": {"enable_thinking": False}}},
        ],
    }
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"sentinel-local/{model}",
        "default_agent": "trade-chat",
        "snapshots": False,
        "compaction": {"auto": False},
        "websearch": {"provider": "random"},
        "plugins": [str(Path(__file__).parent / "plugin")],
        "providers": {
            "sentinel-local": {
                "name": "Trade Sentinel LiteLLM proxy",
                "env": ["SENTINEL_LLM_API_KEY"],
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": provider_url},
                "models": {
                    alias: {
                        "name": alias, "modelID": alias,
                        "capabilities": {"tools": True},
                        **({"variants": variant_map[alias]}
                           if alias in variant_map else {}),
                    } for alias in sorted(approved)
                },
            },
        },
        "policies": [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "sentinel-local", "effect": "allow"},
            {"action": "websearch.use", "resource": "*", "effect": "deny"},
            *({"action": "websearch.use", "resource": provider, "effect": "allow"}
              for provider in ("exa", "tavily", "tinyfish")),
        ],
        "agents": {
            "trade-chat": {
                "description": "trade-sentinel-runtime/1", "mode": "primary",
                "system": "", "permissions": [
                    deny, *({"action": tool, "resource": "*", "effect": "allow"}
                            for tool in allowed),
                ],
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
    # No search API keys or developer credentials are forwarded. The three
    # allowlisted built-in providers implement keyless access in V2.4.2.
    # Random selection is sticky per session, with native 429-only failover.
    return config


def main():
    os.umask(0o077)
    state = Path(os.environ.get("SENTINEL_STATE_DIR", "/state")).resolve()
    workspace = Path(os.environ.get("SENTINEL_WORKSPACE", "/workspace")).resolve()
    binary = os.environ.get("SENTINEL_OPENCODE_BIN", "/usr/local/bin/opencode")
    password_file = os.environ.get("SENTINEL_PASSWORD_FILE")
    if password_file and not Path(password_file).is_file():
        raise ValueError("Dedicated runtime password file is missing or not "
                         f"a regular file: {password_file}")
    password = (Path(password_file).read_text().strip() if password_file
                else os.environ.get("OPENCODE_SERVER_PASSWORD", ""))
    if not password:
        raise ValueError("Dedicated runtime password is required")
    # Gateway key: prefer the dedicated key file mounted read-only (no key
    # values in env files — mirrors the app's retired LITELLM_API_KEY_FILE
    # mechanism); the env var stays as the fallback for isolated tests.
    api_key_file = os.environ.get("SENTINEL_LLM_API_KEY_FILE", "").strip()
    if api_key_file and not Path(api_key_file).is_file():
        raise ValueError("Gateway key file is missing or not a regular "
                         f"file: {api_key_file}")
    api_key = (Path(api_key_file).read_text().strip() if api_key_file
               else os.environ.get("SENTINEL_LLM_API_KEY", ""))
    if not api_key:
        raise ValueError("Gateway API key is required: set "
                         "SENTINEL_LLM_API_KEY_FILE or SENTINEL_LLM_API_KEY")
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
        "SENTINEL_LLM_API_KEY": api_key,
    }
    os.chdir(workspace)
    os.execve(binary, [binary, "serve",
                      "--hostname", os.environ.get("SENTINEL_HOST", "127.0.0.1"),
                      "--port", os.environ.get("SENTINEL_PORT", "4097")], env)


if __name__ == "__main__":
    main()
