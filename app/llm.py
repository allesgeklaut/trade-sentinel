"""LLM client for Trade Sentinel — the OpenCode-only wire.

The app's ONE LLM transport is the dedicated, restricted OpenCode V2 runtime
(``app/opencode_backend.py``): a session/events API reached with the runtime's
own dedicated password, never a provider key.  Backends are configured through
the ``LLM_BACKENDS`` JSON env var, e.g.::

    LLM_BACKENDS=[
      {"name":"OpenCode","type":"opencode","url":"http://trade-opencode:4096",
       "model":"sentinel-local/deepseek-v4.1-flash-mistral#high",
       "api_key_file":"/run/secrets/runtime-password"}
    ]

Only ``type: "opencode"`` entries are accepted; any other entry (or a missing
type) is skipped with a redacted warning — there is no legacy HTTP backend
path.  A backend may declare ``reasoning_effort``, which the adapter applies
only when the selected model has NO ``#variant`` (the variant owns the effort
otherwise).  When ``LLM_BACKENDS`` is unset there are no backends: the
dashboard lists none and the chat endpoints answer "No LLM backend
configured".

The actively selected backend is persisted to a small JSON file so the choice
survives restarts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import settings

logger = logging.getLogger("trade_sentinel.llm")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULT_STATE_FILE = Path(settings.llm_state_file)


def _configured_backends() -> list[dict[str, Any]]:
    """Backends from LLM_BACKENDS; only OpenCode entries are supported."""
    raw = (settings.llm_backends or "").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("LLM_BACKENDS is not valid JSON: %s", e)
        return []
    if not isinstance(parsed, list):
        logger.error("LLM_BACKENDS must be a JSON list")
        return []
    out = []
    for b in parsed:
        if not isinstance(b, dict):
            continue
        name = str(b.get("name") or "").strip()
        btype = str(b.get("type") or "").strip().lower()
        url = str(b.get("url") or "").strip().rstrip("/")
        model = str(b.get("model") or "").strip()
        api_key = str(b.get("api_key") or "").strip()
        if btype != "opencode" or not url or not name:
            # Redacted on purpose: a malformed entry may carry an inline
            # api_key — the key must NEVER reach the logs (the app's own
            # invariant, pinned by test).
            logger.warning("Skipping invalid LLM backend entry: %r",
                           {k: v for k, v in b.items() if k != "api_key"})
            continue
        entry = {"name": name, "type": btype, "url": url, "model": model,
                 "api_key": api_key,
                 "api_key_file": str(b.get("api_key_file") or "").strip()}
        if isinstance(b.get("reasoning_effort"), str):
            entry["reasoning_effort"] = b["reasoning_effort"].strip().lower()
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Persistent selection
# ---------------------------------------------------------------------------

def _load_state() -> dict[str, Any]:
    try:
        return json.loads(_DEFAULT_STATE_FILE.read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.warning("Could not read LLM state file: %s", e)
        return {}


def _save_state(state: dict[str, Any]) -> None:
    try:
        _DEFAULT_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _DEFAULT_STATE_FILE.write_text(json.dumps(state, indent=2))
    except Exception as e:
        logger.warning("Could not write LLM state file %s: %s", _DEFAULT_STATE_FILE, e)


# ---------------------------------------------------------------------------
# Backend / model discovery
# ---------------------------------------------------------------------------

async def list_backends() -> list[dict[str, Any]]:
    """Discover every configured backend and the models it currently serves."""
    out: list[dict[str, Any]] = []
    for b in _configured_backends():
        models: list[str] = []
        error: str | None = None
        try:
            models = await _fetch_models(b)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            logger.warning("Model discovery failed for %s (%s): %s",
                           b["name"], b["url"], e)
        out.append({
            "name": b["name"],
            "type": b["type"],
            "url": b["url"],
            "models": models,
            "error": error,
        })
    return out


async def _fetch_models(b: dict[str, Any]) -> list[str]:
    from .opencode_backend import fetch_models
    return await fetch_models(b)


async def current_backend() -> dict[str, Any]:
    """The active backend (persisted selection, else the first configured)."""
    backends = _configured_backends()
    if not backends:
        return {}
    state = _load_state()
    selected = state.get("selected")
    for b in backends:
        if b["name"] == selected:
            override = state.get("models", {}).get(b["name"])
            if override:
                b = {**b, "model": override}
            return b
    return backends[0]


async def current_model_label() -> str:
    """Human label for the active model, e.g. ``OpenCode · sentinel-local/x``."""
    b = await current_backend()
    if not b:
        return "no LLM configured"
    return f"{b['name']} · {b['model']}"


async def select_backend(name: str, model: str | None = None) -> dict[str, Any]:
    """Switch the active backend by name and optionally the model within it.

    Persisted across restarts. ``model`` may be an empty string to clear a
    previous runtime override for that backend.
    """
    backends = _configured_backends()
    match = next((b for b in backends if b["name"] == name), None)
    if match is None:
        raise ValueError(f"unknown LLM backend: {name!r}")
    state = _load_state()
    state["selected"] = name
    if model is not None:
        state.setdefault("models", {})
        if model:
            state["models"][name] = model
        else:
            state["models"].pop(name, None)
    _save_state(state)
    return await current_backend()


# ---------------------------------------------------------------------------
# Chat API
# ---------------------------------------------------------------------------

async def chat(messages: list[dict[str, Any]], *,
               temperature: float | None = None,
               timeout_s: float | None = None) -> dict[str, Any]:
    """Send a chat request to the active OpenCode backend.

    ``messages`` is a list of ``{"role": ..., "content": ...}`` dicts (system
    messages included). ``temperature`` is forwarded only when set (None
    leaves the runtime's default) — the sell layer passes its frozen recorded
    temperature so the wire matches what every consult record declares.
    ``timeout_s`` overrides the per-call read bound (the runtime's default is
    ``LLM_TIMEOUT_SECONDS``). Returns ``{"text": ..., "backend": ...,
    "model": ..., "reasoning": ..., "tool_calls": [...]}`` — ``tool_calls``
    is the normalized list (``[]`` when the turn called no tools).
    """
    backend = await current_backend()
    if not backend:
        return {
            "text": "No LLM backend configured",
            "backend": "",
            "model": "",
            "reasoning": "",
            "tool_calls": [],
        }
    from .opencode_backend import chat as opencode_chat
    return await opencode_chat(
        backend, messages, temperature=temperature, timeout_s=timeout_s)


async def chat_stream(messages: list[dict[str, str]]):
    """Stream a chat request to the active OpenCode backend.

    Yields dicts:
      - {"type": "thinking"} while the runtime is reasoning without visible
        content yet (keeps the UI's typing indicator alive)
      - {"type": "delta", "text": "..."} for each content chunk
      - {"type": "done", "text": full, "reasoning": ..., "backend": ...,
         "model": ...} at the end
      - {"type": "error", "text": "<diagnostic>", "partial_text": "..."} if
        the runtime fails (the diagnostic rides in ``text`` — the app's UI
        contract — and any content streamed before the failure in
        ``partial_text``)
    """
    backend = await current_backend()
    if not backend:
        yield {"type": "error", "text": "No LLM backend configured"}
        return
    from .opencode_backend import chat_stream as opencode_stream
    async for event in opencode_stream(backend, messages):
        if event.get("type") == "error":
            # The application/UI error contract uses `text` for the
            # diagnostic; the native adapter keeps partial content there.
            event = {**event, "partial_text": event.get("text", ""),
                     "text": event.get("error") or event.get("text")
                     or "OpenCode unavailable"}
        yield event
