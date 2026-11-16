"""Multi-backend LLM client for Trade Sentinel.

Supports three wire protocols, all discovered and selectable at runtime:

- ``ollama`` — Ollama's native ``/api/chat`` (also used for model listing via
  ``/api/tags``).
- ``opencode`` — dedicated restricted OpenCode V2 session/events API.
- ``openai``  — OpenAI-compatible ``/v1/chat/completions`` (used by
  llama.cpp's ``llama-server``, vLLM, LiteLLM, OpenAI itself, ...).

Backends are configured through the ``LLM_BACKENDS`` JSON env var, e.g.::

    LLM_BACKENDS=[
      {"name":"local llama","type":"openai","url":"http://your-server-ip:4000","model":"qwen3.8-27b","api_key":"sk-..."},
      {"name":"ollama","type":"ollama","url":"http://host.docker.internal:11434","model":"deepseek-v4-flash:0731-cloud"}
    ]

A backend may declare ``chat_template_kwargs`` (a dict) for vLLM-native
chat-template overrides (e.g. ``{"enable_thinking": true}`` plus the
``LLM_REASONING_EFFORT`` thinking budget). The field is OPT-IN: strict
OpenAI-schema servers reject it (HTTP 422 ``extra_forbidden`` on
``body.chat_template_kwargs``, probe-verified 2026-10-31 through the LAN
LiteLLM proxy routing to Mistral), so it is only sent when the backend
declares it.

The actively selected backend is persisted to a small JSON file so the choice
survives restarts.  For backwards compatibility the legacy ``OLLAMA_URL`` /
``OLLAMA_MODEL`` settings are honoured when ``LLM_BACKENDS`` is not set.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

from .config import settings

logger = logging.getLogger("trade_sentinel.llm")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULT_STATE_FILE = Path(settings.llm_state_file)

# API key sources, in priority order: the backend's own ``api_key`` (set in
# LLM_BACKENDS), then a dedicated key file (LITELLM_API_KEY_FILE — single
# source of truth, e.g. /opt/secrets/litellm.key), then the legacy
# LITELLM_API_KEY env var.  Preferring the file means the key is not
# duplicated into per-service env files.
_LLM_API_KEY_FILE = os.environ.get("LITELLM_API_KEY_FILE", "")


def _api_key_from_file() -> str:
    """Read the bare API key from ``LITELLM_API_KEY_FILE`` (or ``""``)."""
    path = _LLM_API_KEY_FILE.strip()
    if not path:
        return ""
    try:
        return Path(path).read_text().strip()
    except OSError as e:
        logger.warning("Could not read LLM API key file %s: %s", path, e)
        return ""


def _auth_headers(backend: dict[str, Any]) -> dict[str, str]:
    """Authorization headers for an OpenAI-compatible backend.

    Uses the backend's own ``api_key`` if set, otherwise the key from
    ``LITELLM_API_KEY_FILE``, otherwise the legacy ``LITELLM_API_KEY`` env var.
    """
    key = (
        backend.get("api_key")
        or _api_key_from_file()
        or os.environ.get("LITELLM_API_KEY")
        or ""
    ).strip()
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}


def _configured_backends() -> list[dict[str, Any]]:
    """Backends from LLM_BACKENDS, or the legacy OLLAMA_* settings."""
    legacy = [
        {
            "name": "ollama",
            "type": "ollama",
            "url": settings.ollama_url,
            "model": settings.ollama_model,
        }
    ]
    raw = (settings.llm_backends or "").strip()
    if not raw:
        return [b for b in legacy if b["model"]]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("LLM_BACKENDS is not valid JSON: %s", e)
        return [b for b in legacy if b["model"]]
    if not isinstance(parsed, list):
        logger.error("LLM_BACKENDS must be a JSON list")
        return [b for b in legacy if b["model"]]
    out = []
    for b in parsed:
        if not isinstance(b, dict):
            continue
        name = str(b.get("name") or "").strip()
        btype = str(b.get("type") or "openai").strip().lower()
        url = str(b.get("url") or "").strip().rstrip("/")
        model = str(b.get("model") or "").strip()
        api_key = str(b.get("api_key") or "").strip()
        # vLLM-native chat-template overrides, OPT-IN per backend: strict
        # OpenAI-schema servers reject the field with HTTP 422
        # "extra_forbidden" (probe-verified 2026-10-31 through the LAN
        # LiteLLM proxy -> Mistral), so it is only sent when declared.
        ctk = b.get("chat_template_kwargs")
        chat_kwargs = dict(ctk) if isinstance(ctk, dict) else {}
        if btype not in ("ollama", "openai", "opencode") or not url or not name:
            # Redacted on purpose: a malformed entry may carry an inline
            # api_key — the key must NEVER reach the logs (the app's own
            # invariant, pinned by test).
            logger.warning("Skipping invalid LLM backend entry: %r",
                           {k: v for k, v in b.items() if k != "api_key"})
            continue
        entry = {"name": name, "type": btype, "url": url, "model": model,
                 "api_key": api_key, "chat_template_kwargs": chat_kwargs}
        if btype == "opencode":
            entry["api_key_file"] = str(b.get("api_key_file") or "").strip()
        if isinstance(b.get("reasoning_effort"), str):
            entry["reasoning_effort"] = b["reasoning_effort"].strip().lower()
        # Optional discovery allowlist: when set, only these model ids are
        # listed/selectable for this backend (keeps a proxy-facing rollback
        # from offering every alias the proxy serves, including paid ones).
        allowed = b.get("allowed_models")
        entry["allowed_models"] = (
            sorted({str(m).strip() for m in allowed if str(m).strip()})
            if isinstance(allowed, list) else [])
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
    if b["type"] == "opencode":
        from .opencode_backend import fetch_models
        return await fetch_models(b)
    timeout = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=5.0)
    headers = _auth_headers(b)
    async with httpx.AsyncClient(timeout=timeout) as client:
        if b["type"] == "ollama":
            resp = await client.get(b["url"] + "/api/tags")
            resp.raise_for_status()
            data = resp.json()
            names = [m.get("name", "") for m in data.get("models", [])]
        else:
            resp = await client.get(b["url"] + "/v1/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
            names = [m.get("id", "") for m in data.get("data", [])]
    if b.get("allowed_models"):
        names = [n for n in names if n in set(b["allowed_models"])]
    return [n for n in names if n]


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
    """Human label for the active model, e.g. ``llama-server · Qwen3.8-27B``."""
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
    if (model and match.get("allowed_models")
            and model not in match["allowed_models"]):
        raise ValueError(f"model {model!r} is not allowed for backend {name!r}")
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

# Requests carry no decoding options: the cloud model backend does not honor
# Ollama seed/temperature, so pinning would be ignored anyway and only adds
# false reproducibility expectations to backtests.

async def chat(messages: list[dict[str, Any]], *,
               temperature: float | None = None,
               timeout_s: float | None = None,
               tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Send a chat request to the active backend.

    ``messages`` is a list of ``{"role": ..., "content": ...}`` dicts (system
    messages included). ``temperature`` is sent ONLY when set (None leaves
    the server's default) — the sell layer passes its frozen recorded
    temperature so the wire matches what every consult record declares.
    ``timeout_s`` overrides the read bound per call. ``tools`` is the
    OpenAI function-calling surface (the type-D news agent's native
    tools; a core OpenAI field, sent only when set). Returns
    ``{"text": ..., "backend": ..., "model": ..., "reasoning": ...,
    "tool_calls": [...]}`` — ``tool_calls`` is the normalized list
    (``[]`` when the turn called no tools).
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
    if backend["type"] == "opencode":
        from .opencode_backend import chat as opencode_chat
        return await opencode_chat(
            backend, messages, temperature=temperature, timeout_s=timeout_s, tools=tools)
    text, reasoning, model, tool_calls = await _post_chat(
        backend, messages, temperature=temperature, timeout_s=timeout_s,
        tools=tools)
    return {
        "text": text,
        "backend": backend["name"],
        "model": model,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
    }


async def chat_stream(messages: list[dict[str, str]]):
    """Stream a chat request to the active backend.

    Yields dicts:
      - {"type": "delta", "text": "..."} for each content chunk
      - {"type": "done", "text": full, "reasoning": ..., "backend": ...,
         "model": ...} at the end
      - {"type": "error", "text": "..."} if the request fails before any text

    For OpenAI-compatible backends, parses the SSE stream and extracts
    ``choices[0].delta.content``. For Ollama, parses the NDJSON stream and
    extracts ``message.content``. ``reasoning_content`` / ``reasoning`` is
    collected but not streamed (kept out of the visible text).
    """
    backend = await current_backend()
    if not backend:
        yield {"type": "error", "text": "No LLM backend configured"}
        return
    if backend["type"] == "opencode":
        from .opencode_backend import chat_stream as opencode_stream
        async for event in opencode_stream(backend, messages):
            if event.get("type") == "error":
                # The application/UI error contract uses `text` for the
                # diagnostic; the native adapter keeps partial content there.
                event = {**event, "partial_text": event.get("text", ""),
                         "text": event.get("error") or event.get("text")
                         or "OpenCode unavailable"}
            yield event
        return
    timeout = httpx.Timeout(
        connect=10.0,
        read=settings.ollama_timeout_seconds,
        write=30.0,
        pool=10.0,
    )
    full_parts: list[str] = []
    reasoning_parts: list[str] = []
    model_id = ""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if backend["type"] == "ollama":
                req_body = {
                    "model": backend["model"],
                    "messages": messages,
                    "stream": True,
                }
                async with client.stream(
                    "POST", backend["url"] + "/api/chat", json=req_body,
                ) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        raise RuntimeError(
                            f"LLM {backend['name']} HTTP {resp.status_code}: "
                            f"{body.decode(errors='replace')[:200]}"
                        )
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        msg = chunk.get("message") or {}
                        delta = msg.get("content") or ""
                        r = msg.get("reasoning") or msg.get("reasoning_content") or ""
                        if delta:
                            full_parts.append(delta)
                            yield {"type": "delta", "text": delta}
                        elif r and not full_parts:
                            yield {"type": "thinking"}
                        if r:
                            reasoning_parts.append(r)
                        if chunk.get("model"):
                            model_id = chunk["model"]
                        if chunk.get("done"):
                            break
            else:
                payload: dict[str, Any] = {
                    "model": backend["model"] or "default",
                    "messages": messages,
                    "stream": True,
                }
                # Same opt-in contract as _post_chat (the non-streaming
                # path): the vLLM-native chat_template_kwargs ride ONLY on
                # a declared backend — strict OpenAI-schema servers reject
                # the field with 422 "extra_forbidden" (probe-verified
                # 2026-10-31 through the LAN LiteLLM proxy -> Mistral) —
                # and on the strict path the effort rides as the
                # OpenAI-style reasoning_effort (the operator's value,
                # case-normalized — never a curated list; the server
                # validates it). This is
                # the live chat UI's wire (the chat endpoint + the sim
                # chat), so the streaming variant must not regress it.
                chat_kwargs = dict(backend.get("chat_template_kwargs") or {})
                effort = str(backend.get("reasoning_effort", settings.llm_reasoning_effort) or "").strip().lower()
                if chat_kwargs:
                    if effort in ("low", "medium", "high", "xhigh"):
                        chat_kwargs["thinking_budget"] = {
                            "low": 512,
                            "medium": 2048,
                            "high": 8192,
                            "xhigh": 32768,
                        }[effort]
                    payload["chat_template_kwargs"] = chat_kwargs
                elif effort:
                    payload["reasoning_effort"] = effort
                async with client.stream(
                    "POST", backend["url"] + "/v1/chat/completions",
                    json=payload, headers=_auth_headers(backend),
                ) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        raise RuntimeError(
                            f"LLM {backend['name']} HTTP {resp.status_code}: "
                            f"{body.decode(errors='replace')[:200]}"
                        )
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            line = line[len("data: "):]
                        if line.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if chunk.get("model"):
                            model_id = chunk["model"]
                        choice = (chunk.get("choices") or [{}])[0]
                        if not isinstance(choice, dict):
                            continue
                        delta_obj = choice.get("delta") or {}
                        delta = delta_obj.get("content") or ""
                        r = delta_obj.get("reasoning_content") or delta_obj.get("reasoning") or ""
                        if delta:
                            full_parts.append(delta)
                            yield {"type": "delta", "text": delta}
                        elif r and not full_parts:
                            # The model is producing reasoning_content (thinking)
                            # but no visible content yet — emit a thinking event
                            # so the frontend can keep the typing indicator alive
                            # instead of looking frozen (Qwen3 does this for minutes).
                            yield {"type": "thinking"}
                        if r:
                            reasoning_parts.append(r)
        yield {
            "type": "done",
            "text": "".join(full_parts),
            "reasoning": "".join(reasoning_parts),
            "backend": backend["name"],
            "model": model_id or backend["model"],
        }
    except httpx.RequestError as e:
        yield {"type": "error", "text": f"Network error: {e}"}
    except Exception as e:
        # If we already streamed some text, surface the partial plus the error.
        # Otherwise emit an error message as the assistant reply.
        if full_parts:
            yield {
                "type": "done",
                "text": "".join(full_parts),
                "reasoning": "".join(reasoning_parts),
                "backend": backend["name"],
                "model": model_id or backend["model"],
                "error": str(e),
            }
        else:
            yield {"type": "error", "text": f"{type(e).__name__}: {e}"}


async def _post_chat(
    backend: dict[str, Any], messages: list[dict[str, Any]],
    *, temperature: float | None = None, timeout_s: float | None = None,
    tools: list[dict[str, Any]] | None = None
) -> tuple[str, str, str, list[dict[str, Any]]]:
    """Raw POST for one backend; returns (text, reasoning, model_id,
    tool_calls)."""
    if backend["type"] == "opencode":
        from .opencode_backend import chat as opencode_chat
        result = await opencode_chat(
            backend, messages, temperature=temperature, timeout_s=timeout_s, tools=tools)
        return (result["text"], result.get("reasoning", ""), result["model"],
                result.get("tool_calls", []))
    timeout = httpx.Timeout(
        connect=10.0,
        read=(timeout_s if timeout_s is not None
              else settings.ollama_timeout_seconds),
        write=30.0,
        pool=10.0,
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        if backend["type"] == "ollama":
            req_body: dict[str, Any] = {
                "model": backend["model"], "messages": messages, "stream": False,
            }
            if temperature is not None:
                req_body["options"] = {"temperature": temperature}
            resp = await client.post(backend["url"] + "/api/chat", json=req_body)
        else:
            payload: dict[str, Any] = {
                "model": backend["model"] or "default",
                "messages": messages,
                "stream": False,
            }
            if temperature is not None:
                payload["temperature"] = temperature
                if temperature == 0.0:
                    # Greedy sampling needs the full nucleus on strict servers:
                    # Mistral rejects a bare temperature 0 with HTTP 400 code
                    # 3054, "top_p must be 1 when using greedy sampling"
                    # (probe-verified live 2026-11-03 through the LAN proxy —
                    # every A/B/C sell consult fail-safed on it on 2026-11-02;
                    # temp 0.0 + top_p 1.0 answers 200). top_p 1.0 is the
                    # no-op nucleus everywhere (the OpenAI default), so the
                    # field rides ONLY with the greedy temperature — the
                    # frozen 0.0 regime (sellshadow's constants) is unchanged,
                    # now expressed in the form the server contract requires.
                    payload["top_p"] = 1.0
            if tools:
                # A core OpenAI field (unlike the opt-in chat_template_kwargs
                # above): sent only when the caller passes a tool surface.
                payload["tools"] = tools
            # The vLLM-native kwargs ride ONLY when the backend declared
            # them: strict OpenAI-schema servers (LiteLLM routing to
            # Mistral/OpenAI/...) reject the field with 422
            # "extra_forbidden" (probe-verified 2026-10-31), so the clean
            # body is the default. On the strict path the reasoning effort
            # travels as the OpenAI-style ``reasoning_effort`` (the
            # operator's value, case-normalized — never a curated list):
            # the supported vocabulary is SERVER-SPECIFIC — the LAN proxy's
            # Mistral route answers none/low/high/xhigh/max and rejects
            # "medium" (HTTP 400 "reasoning_effort 'medium' is not supported
            # for this model; supported values: ['none', 'low', 'high',
            # 'xhigh', 'max']"; low/high answer 200 with
            # ``reasoning_content`` + ``usage.reasoning_tokens``), while
            # OpenAI itself takes "medium" but not xhigh/max — so the app
            # does NOT curate the list; the operator sets a value their
            # server supports and the server validates it (all probe-
            # verified 2026-10-31).
            chat_kwargs = dict(backend.get("chat_template_kwargs") or {})
            effort = str(backend.get("reasoning_effort", settings.llm_reasoning_effort) or "").strip().lower()
            if chat_kwargs:
                if effort in ("low", "medium", "high", "xhigh"):
                    chat_kwargs["thinking_budget"] = {
                        "low": 512,
                        "medium": 2048,
                        "high": 8192,
                        "xhigh": 32768,
                    }[effort]
                payload["chat_template_kwargs"] = chat_kwargs
            elif effort:
                payload["reasoning_effort"] = effort
            resp = await client.post(
                backend["url"] + "/v1/chat/completions",
                json=payload, headers=_auth_headers(backend),
            )
        if getattr(resp, "status_code", 200) != 200:
            # The body rides along (same contract as the streaming path above):
            # a bare status code is undiagnosable — the 2026-10-30 type-A
            # fail-safes recorded only "HTTP 400" and the reason (the route's
            # rejection text, e.g. an unsupported-value listing) was lost with
            # it. Snippet-bounded; response bodies carry no credentials.
            msg = (f"LLM backend {backend['name']} returned HTTP "
                   f"{resp.status_code}")
            body = str(getattr(resp, "text", "") or "")[:200]
            if body:
                msg += f": {body}"
            raise RuntimeError(msg)
        data = resp.json()
    return _extract_content(data, backend)


def _parse_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Normalize OpenAI-style ``tool_calls`` (from chat completions) into the
    app's shape: ``[{"id", "name", "arguments" (a dict when the JSON string
    parses to one, else the raw string), "arguments_raw"}]``. Malformed
    entries are skipped — an empty list simply means "no tool calls this
    turn" (the caller decides what that means)."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for tc in raw:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        args_raw = fn.get("arguments")
        if not isinstance(args_raw, str):
            args_raw = json.dumps(args_raw) if args_raw is not None else "{}"
        try:
            args: Any = json.loads(args_raw)
        except (json.JSONDecodeError, ValueError):
            args = args_raw  # unparsable: kept raw — the caller surfaces it
        out.append({"id": str(tc.get("id") or ""),
                    "name": str(fn["name"]),
                    "arguments": args,
                    "arguments_raw": args_raw})
    return out


def _extract_content(data: Any,
                     backend: dict[str, Any]) -> tuple[str, str, str, list]:
    """Pull (text, reasoning, model, tool_calls) from either an
    OpenAI-compatible or an Ollama chat response shape, whichever is
    present. A tool-call turn with no text still returns its tool_calls
    (the agent loop's signal to continue)."""
    if isinstance(data, dict):
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") if isinstance(choice, dict) else None
        content = (msg or {}).get("content") or ""
        reasoning = (msg or {}).get("reasoning_content") or (msg or {}).get("reasoning") or ""
        model = data.get("model") or ""
        tool_calls = _parse_tool_calls((msg or {}).get("tool_calls"))
        if content or tool_calls:
            return content, reasoning, model, tool_calls
    msg = data.get("message") if isinstance(data, dict) else None
    content = (msg or {}).get("content") or (data.get("response") if isinstance(data, dict) else "") or ""
    reasoning = (msg or {}).get("reasoning") or ""
    return (content, reasoning, backend["model"],
            _parse_tool_calls((msg or {}).get("tool_calls")))
