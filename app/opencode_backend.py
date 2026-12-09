"""Dedicated OpenCode V2 HTTP adapter for Trade Sentinel.

This module talks ONLY to the dedicated OpenCode V2 runtime (``/api/*``).
It deliberately does not fall
back to the configured LLM backends, does not retry, and does not use the
default developer endpoint.

Wire contract (verified against /tmp/opencode/trade-sentinel-openapi.json):

* ``GET  /api/info``                      server identity / V2 surface
* ``GET  /api/agent``                     marker agents (trade-chat / trade-research)
* ``GET  /api/plugin``                    active restriction plugin
* ``GET  /api/model``                     provider/model/variant catalog
* ``POST /api/session``                   temporary session at /workspace
* ``GET  /api/event``                     SSE, subscribed BEFORE the prompt
* ``POST /api/session/{id}/prompt``       prompt + trade_sentinel metadata
* ``GET  /api/session/{id}/message``      cursor-paginated final transcript
* ``GET  /api/session/{id}``              final outcome
* ``POST /api/session/{id}/interrupt``    cleanup
* ``DELETE /api/session/{id}``            cleanup

Authentication is the V2 server's HTTP Basic scheme: username ``opencode``
and the backend's dedicated ``api_key`` as the password.  The key is never
read from LiteLLM settings or any process environment.  ``api_key_file`` is
an optional single-line file holding the same dedicated password; a missing
or empty file fails closed.  ``api_key`` wins when both are present.

``/api/info`` must report OpenCode V2 (major version 2). The runtime
identity is verified through the ``trade-chat`` / ``trade-research`` marker
agents and the exclusively active local restriction plugin.

``runtime/plugin/index.ts`` owns the matching hooks:

* ``prompt`` reads ``metadata.trade_sentinel`` (messages, temperature,
  reasoning_effort) and keeps it on the admitted user message.
* ``context`` preserves the caller's history and system messages for every
  model dispatch.

The adapter validates that the runtime accepted the metadata (the prompt
response echoes it).  A runtime that silently drops it fails closed instead of
producing a history-less answer.

Streaming discipline: the SSE subscription is opened first, ``server.connected``
is awaited, then the prompt is admitted.  Events are filtered by ``sessionID``.
EOF, reconnect, timeout, execution failure/interruption, permission requests,
retry scheduling, and invalid finish reasons are errors.  Any partial text is
returned as an ``error`` event, never as ``done``.  The final transcript is
always re-read through cursor pagination; live deltas are only a progress
signal, never the authoritative result.

Timeout semantics differ by surface on purpose:

* ``chat`` / ``chat_stream`` apply ``timeout_s`` (default global LLM timeout) as a total
  wall-clock bound for the whole call, matching an interactive request.
* ``run_research`` has **no whole-run wall-clock budget**.  ``timeout_s``
  (default 1200 s) is an idle watchdog: the deadline is refreshed only by an
  SSE event belonging to this session.  Heartbeats, ``server.connected``, and
  other sessions' events never refresh it.  Each HTTP request still has its
  own connect/read/write timeout, and ``hang_guard_turns`` remains the
  native-step runaway ceiling.  A long multi-step research run is therefore
  not cut off merely because it exceeds the idle window in total.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import settings

logger = logging.getLogger("trade_sentinel.opencode_backend")

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

OPENCODE_BASIC_USERNAME = "opencode"
WORKSPACE_DIRECTORY = settings.opencode_workspace_directory
SESSION_TITLE = "Trade Sentinel"
CHAT_AGENT = "trade-chat"
RESEARCH_AGENT = "trade-research"
TRADE_SENTINEL_METADATA_KEY = "trade_sentinel"

DEFAULT_TIMEOUT_S = 120.0
FETCH_MODELS_TIMEOUT_S = 30.0
CLEANUP_TIMEOUT_S = 5.0
AUDIT_TIMEOUT_S = 2.0
# Per-SSE-read idle bound; a streaming call's total budget is llm_timeout_seconds (default 1200 s).
SSE_READ_TIMEOUT_S = 60.0

MAX_SSE_LINE_BYTES = 1_000_000
MAX_SSE_EVENT_BYTES = 4_000_000
MAX_SSE_EVENTS = 100_000
MAX_MESSAGE_PAGES = 50
MAX_MESSAGE_COUNT = 5_000
MAX_TRACE_ENTRIES = 2_000
MAX_TRACE_TEXT = 2_000
MAX_ERROR_BODY = 500

# The default OpenCode developer server is never a valid dedicated runtime.
_DEFAULT_DEVELOPER_PORTS = {4096}
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}

# Only the events this adapter consumes.  ``server.connected`` is always sent
# by the server even when a type filter is supplied.
SUBSCRIBE_EVENT_TYPES = (
    "session.execution.started",
    "session.execution.succeeded",
    "session.execution.failed",
    "session.execution.interrupted",
    "session.step.started",
    "session.step.ended",
    "session.step.failed",
    "session.text.delta",
    "session.text.ended",
    "session.reasoning.delta",
    "session.reasoning.ended",
    "session.tool.input.started",
    "session.tool.input.ended",
    "session.tool.called",
    "session.tool.success",
    "session.tool.failed",
    "session.retry.scheduled",
    "session.compaction.failed",
    "session.usage.updated",
    "session.status",
    "session.idle",
    "permission.asked",
)

# Test seam: tests install an httpx.MockTransport factory here.  Production
# leaves it as None and httpx builds its normal transport with trust_env=False.
_TRANSPORT_FACTORY: Callable[[], httpx.AsyncBaseTransport] | None = None


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class OpenCodeBackendError(RuntimeError):
    """Base error.  ``result`` carries the normalized error event when one
    exists (partial text, usage, trace, ...)."""

    def __init__(self, message: str, *, result: dict[str, Any] | None = None):
        super().__init__(message)
        self.result = result


class OpenCodeConfigError(OpenCodeBackendError):
    """Invalid backend dict, model ref, message list, or timeout."""


class OpenCodeRuntimeError(OpenCodeBackendError):
    """The dedicated runtime identity or its model selection is wrong."""


class OpenCodeHTTPError(OpenCodeBackendError):
    """A non-success HTTP response from the runtime."""


class OpenCodeProtocolError(OpenCodeBackendError):
    """Malformed JSON, SSE, pagination, or session transcript."""


class OpenCodeStreamError(OpenCodeBackendError):
    """The stream failed closed (EOF, failure, interruption, permission, ...)."""


class OpenCodeTimeoutError(OpenCodeStreamError):
    """A public call exceeded its total timeout."""


class OpenCodeUnsupportedError(OpenCodeBackendError):
    """A caller used a surface this adapter intentionally does not support."""


class OpenCodeHangGuardError(OpenCodeStreamError):
    """The research native-step hang guard was exceeded."""


# ---------------------------------------------------------------------------
# Small data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelRef:
    """A full ``provider/model#variant`` selection."""

    provider: str
    model: str
    variant: str | None = None

    @property
    def ref(self) -> str:
        suffix = f"#{self.variant}" if self.variant else ""
        return f"{self.provider}/{self.model}{suffix}"

    def payload(self) -> dict[str, str]:
        """The exact ``Model.Ref`` body (id, providerID, optional variant)."""
        out = {"providerID": self.provider, "id": self.model}
        if self.variant is not None:
            out["variant"] = self.variant
        return out


# ---------------------------------------------------------------------------
# Configuration and auth
# ---------------------------------------------------------------------------


def _normalize_backend(backend: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the backend dict (url, name, model, api_key) and return a copy.

    No default URL, no default model, and no credential fallback is allowed.
    """
    if not isinstance(backend, Mapping):
        raise OpenCodeConfigError("backend must be a mapping with url/name/model/api_key")
    url = str(backend.get("url") or "").strip().rstrip("/")
    name = str(backend.get("name") or "").strip()
    model = str(backend.get("model") or "").strip()
    api_key = str(backend.get("api_key") or "").strip()
    api_key_file = str(backend.get("api_key_file") or "").strip()
    if not url:
        raise OpenCodeConfigError("backend.url is required (no default endpoint)")
    if not name:
        raise OpenCodeConfigError("backend.name is required")
    if not model:
        raise OpenCodeConfigError("backend.model is required (provider/model#variant)")
    if not api_key and api_key_file:
        try:
            api_key = Path(api_key_file).read_text().strip()
        except OSError as e:
            raise OpenCodeConfigError(
                f"backend.api_key_file could not be read: {e}"
            ) from e
        if not api_key:
            raise OpenCodeConfigError("backend.api_key_file is empty")
    if not api_key:
        raise OpenCodeConfigError(
            "backend.api_key or backend.api_key_file is required (dedicated "
            "OpenCode Basic password; no LiteLLM/env fallback)"
        )
    if "\r" in api_key or "\n" in api_key:
        raise OpenCodeConfigError("backend api_key must not contain CR/LF")

    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise OpenCodeConfigError(f"backend.url must be an http(s) URL, got {url!r}")
    if parsed.username or parsed.password:
        raise OpenCodeConfigError("backend.url must not embed credentials")
    if parsed.query or parsed.fragment:
        raise OpenCodeConfigError("backend.url must not contain a query or fragment")
    try:
        port = parsed.port
    except ValueError as e:
        raise OpenCodeConfigError(f"backend.url has an invalid port: {e}") from e
    host = parsed.hostname.lower()
    effective_port = port if port is not None else (443 if parsed.scheme == "https" else 80)
    if host in _LOOPBACK_HOSTS and effective_port in _DEFAULT_DEVELOPER_PORTS:
        raise OpenCodeConfigError(
            "the default OpenCode developer endpoint is not a dedicated runtime"
        )
    # Accept a base URL that already ends in /api without producing /api/api.
    if parsed.path.rstrip("/").endswith("/api"):
        url = url[: -len("/api")].rstrip("/")

    return {
        "url": url,
        "name": name,
        "model": model,
        "api_key": api_key,
        "reasoning_effort": backend.get("reasoning_effort"),
    }


def _base_headers() -> dict[str, str]:
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "trade-sentinel-opencode/1",
    }


def _make_async_client(backend: Mapping[str, Any], timeout: httpx.Timeout) -> httpx.AsyncClient:
    """Build an httpx client with Basic auth, no env trust, no redirects."""
    transport = _TRANSPORT_FACTORY() if _TRANSPORT_FACTORY is not None else None
    return httpx.AsyncClient(
        auth=httpx.BasicAuth(OPENCODE_BASIC_USERNAME, str(backend["api_key"])),
        headers=_base_headers(),
        timeout=timeout,
        transport=transport,
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
    )


def _httpx_timeout(
    total_s: float, *, streaming: bool, read_s: float | None = None
) -> httpx.Timeout:
    if read_s is None:
        read_s = SSE_READ_TIMEOUT_S if streaming else total_s
    read = max(0.001, min(read_s, total_s))
    return httpx.Timeout(
        connect=max(0.001, min(10.0, total_s)),
        read=read,
        write=max(0.001, min(30.0, total_s)),
        pool=max(0.001, min(10.0, total_s)),
    )


def _url(backend: Mapping[str, Any], path: str) -> str:
    if not path.startswith("/api/"):
        raise OpenCodeConfigError(f"native OpenCode traffic must use /api/*, got {path!r}")
    return str(backend["url"]).rstrip("/") + path


# ---------------------------------------------------------------------------
# Generic HTTP
# ---------------------------------------------------------------------------


async def _request_json(
    client: httpx.AsyncClient,
    backend: Mapping[str, Any],
    method: str,
    path: str,
    *,
    expected: tuple[int, ...] = (200,),
    **kwargs: Any,
) -> Any:
    response = await client.request(method, _url(backend, path), **kwargs)
    if response.status_code not in expected:
        body = response.text[:MAX_ERROR_BODY]
        raise OpenCodeHTTPError(
            f"{method} {path} returned HTTP {response.status_code}: {body}"
        )
    if response.status_code == 204:
        return None
    try:
        return response.json()
    except ValueError as e:
        raise OpenCodeProtocolError(f"{method} {path} returned non-JSON: {e}") from e


# ---------------------------------------------------------------------------
# Runtime / model validation
# ---------------------------------------------------------------------------


def _version_major(version: str) -> int | None:
    token = version.strip().lstrip("vV")
    head = token.split(".", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


async def _validate_server_info(
    client: httpx.AsyncClient, backend: Mapping[str, Any]
) -> dict[str, Any]:
    info = await _request_json(client, backend, "GET", "/api/info")
    if not isinstance(info, dict):
        raise OpenCodeProtocolError("/api/info did not return an object")
    version = info.get("version")
    if not isinstance(version, str) or not version.strip():
        raise OpenCodeRuntimeError("/api/info did not identify an OpenCode V2 server")
    major = _version_major(version)
    if major != 2:
        raise OpenCodeRuntimeError(
            f"/api/info reports version {version!r}; OpenCode V2 is required"
        )
    return info


async def _fetch_agents(
    client: httpx.AsyncClient, backend: Mapping[str, Any]
) -> list[dict[str, Any]]:
    payload = await _request_json(
        client,
        backend,
        "GET",
        "/api/agent",
        params={"location[directory]": WORKSPACE_DIRECTORY},
    )
    if not isinstance(payload, dict):
        raise OpenCodeProtocolError("/api/agent did not return an object")
    data = payload.get("data")
    if not isinstance(data, list):
        raise OpenCodeProtocolError("/api/agent is missing a data array")
    return [item for item in data if isinstance(item, dict)]


async def _validate_runtime_identity(
    client: httpx.AsyncClient, backend: Mapping[str, Any], required_agent: str
) -> None:
    """Require the marker agent AND exclusive active custom restriction plugin."""
    agents_error: OpenCodeBackendError | None = None
    agents: list[dict[str, Any]] = []
    try:
        agents = await _fetch_agents(client, backend)
    except OpenCodeBackendError as e:
        agents_error = e
    agent_ids = {str(a.get("id")) for a in agents if isinstance(a.get("id"), str)}
    if required_agent in agent_ids and any(
        a.get("id") == required_agent and a.get("description") == "trade-sentinel-runtime/1"
        for a in agents
    ):
        plugins = await _request_json(client, backend, "GET", "/api/plugin")
        entries = plugins.get("data", []) if isinstance(plugins, dict) else []
        custom = [p for p in entries if p.get("source", {}).get("type") != "builtin"]
        if (len(custom) == 1 and custom[0].get("id") == "trade-sentinel-runtime"
                and custom[0].get("state", {}).get("status") == "active"):
            return
        raise OpenCodeRuntimeError("dedicated runtime restriction plugin is not exclusively active")
    detail = f"agent {required_agent!r} missing the verified runtime plugin marker"
    if agents_error is not None:
        detail += f" (agent lookup: {agents_error})"
    raise OpenCodeRuntimeError(f"dedicated OpenCode runtime identity not found: {detail}")


async def _fetch_model_catalog(
    client: httpx.AsyncClient, backend: Mapping[str, Any]
) -> list[dict[str, Any]]:
    payload = await _request_json(
        client,
        backend,
        "GET",
        "/api/model",
        params={"location[directory]": WORKSPACE_DIRECTORY},
    )
    if not isinstance(payload, dict):
        raise OpenCodeProtocolError("/api/model did not return an object")
    data = payload.get("data")
    if not isinstance(data, list):
        raise OpenCodeProtocolError("/api/model is missing a data array")

    catalog: list[dict[str, Any]] = []
    for raw in data:
        if not isinstance(raw, dict):
            raise OpenCodeProtocolError("/api/model contains a non-object entry")
        provider = raw.get("providerID")
        model_id = raw.get("id")
        if not isinstance(provider, str) or not provider:
            raise OpenCodeProtocolError("/api/model entry is missing providerID")
        if not isinstance(model_id, str) or not model_id:
            raise OpenCodeProtocolError("/api/model entry is missing id")
        variants_raw = raw.get("variants", [])
        if not isinstance(variants_raw, list):
            raise OpenCodeProtocolError(f"/api/model entry {provider}/{model_id} has invalid variants")
        variants: list[str] = []
        for variant in variants_raw:
            if not isinstance(variant, dict) or not isinstance(variant.get("id"), str):
                raise OpenCodeProtocolError(
                    f"/api/model entry {provider}/{model_id} has an invalid variant"
                )
            if variant["id"]:
                variants.append(variant["id"])
        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise OpenCodeProtocolError(f"/api/model entry {provider}/{model_id} has invalid enabled")
        name = raw.get("name")
        catalog.append(
            {
                "providerID": provider,
                "id": model_id,
                "name": name if isinstance(name, str) else model_id,
                "enabled": enabled,
                "variants": variants,
            }
        )
    return catalog


# Thinking-effort order for variant refs; unranked/custom variant ids sort
# after every ranked one, alphabetically among themselves.
_EFFORT_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5, "think": 6}


def _model_refs(catalog: list[dict[str, Any]]) -> list[str]:
    """Full selectable refs.  Models with variants expose ONLY variant refs so
    no caller can silently take a default variant."""
    # Base refs stay alphabetical while each base's variants follow the effort
    # rank, so the dashboard's effort menu reads as a rising ramp; sorting the
    # full "provider/model#variant" strings alphabetically was the bug.
    grouped: dict[str, list[tuple[int, str]]] = {}
    bare: set[str] = set()
    for model in catalog:
        if not model["enabled"]:
            continue
        base = f"{model['providerID']}/{model['id']}"
        variants = model["variants"]
        if variants:
            grouped.setdefault(base, []).extend(
                (_EFFORT_RANK.get(variant, len(_EFFORT_RANK)), variant)
                for variant in variants
            )
        else:
            bare.add(base)
    refs: list[str] = []
    for base in sorted(set(grouped) | bare):
        if base in bare:
            refs.append(base)
        refs.extend(f"{base}#{variant}" for _, variant in sorted(grouped.get(base, [])))
    return list(dict.fromkeys(refs))


def _parse_model_ref(raw: str) -> ModelRef:
    text = str(raw or "").strip()
    if not text:
        raise OpenCodeConfigError("model ref is required (provider/model#variant)")
    if "/" not in text:
        raise OpenCodeConfigError(f"model ref {text!r} must be a provider/model#variant ref")
    provider, rest = text.split("/", 1)
    if not provider or not rest or "#" in provider:
        raise OpenCodeConfigError(f"model ref {text!r} must be a provider/model#variant ref")
    if "#" in rest:
        model, variant = rest.split("#", 1)
        if not model or not variant or "#" in variant:
            raise OpenCodeConfigError(f"model ref {text!r} has an invalid variant")
    else:
        model, variant = rest, None
    if any(ch.isspace() for ch in provider + model + (variant or "")):
        raise OpenCodeConfigError(f"model ref {text!r} must not contain whitespace")
    return ModelRef(provider=provider, model=model, variant=variant)


def _select_model(catalog: list[dict[str, Any]], ref: ModelRef) -> dict[str, Any]:
    match = next(
        (m for m in catalog if m["providerID"] == ref.provider and m["id"] == ref.model),
        None,
    )
    if match is None:
        available = ", ".join(_model_refs(catalog)[:20])
        raise OpenCodeConfigError(
            f"model {ref.ref!r} is not available on the dedicated runtime"
            + (f"; available: {available}" if available else "")
        )
    if not match["enabled"]:
        raise OpenCodeConfigError(f"model {ref.ref!r} is disabled on the dedicated runtime")
    if match["variants"]:
        if ref.variant is None:
            choices = ", ".join(f"{ref.provider}/{ref.model}#{v}" for v in match["variants"])
            raise OpenCodeConfigError(
                f"model {ref.provider}/{ref.model} requires an explicit variant; "
                f"choose one of: {choices}"
            )
        if ref.variant not in match["variants"]:
            choices = ", ".join(match["variants"])
            raise OpenCodeConfigError(
                f"model {ref.ref!r} has no variant {ref.variant!r}; available: {choices}"
            )
    elif ref.variant is not None:
        raise OpenCodeConfigError(
            f"model {ref.provider}/{ref.model} has no variants; remove #{ref.variant}"
        )
    return match


def _check_model_ref(model: Any, ref: ModelRef) -> None:
    if not isinstance(model, dict):
        raise OpenCodeProtocolError("runtime returned a non-object model ref")
    if model.get("providerID") != ref.provider or model.get("id") != ref.model:
        raise OpenCodeRuntimeError(
            f"runtime selected model {model!r}, expected {ref.ref!r}"
        )
    returned_variant = model.get("variant")
    if ref.variant is None:
        if returned_variant not in (None, ""):
            raise OpenCodeRuntimeError(
                f"runtime added variant {returned_variant!r} to {ref.ref!r}"
            )
    elif returned_variant != ref.variant:
        raise OpenCodeRuntimeError(
            f"runtime selected variant {returned_variant!r}, expected {ref.variant!r}"
        )


async def _validate_runtime(
    client: httpx.AsyncClient,
    backend: Mapping[str, Any],
    ref: ModelRef,
    required_agent: str,
) -> dict[str, Any]:
    await _validate_server_info(client, backend)
    await _validate_runtime_identity(client, backend, required_agent)
    catalog = await _fetch_model_catalog(client, backend)
    return _select_model(catalog, ref)


# ---------------------------------------------------------------------------
# Messages and prompt metadata
# ---------------------------------------------------------------------------


def _clone_json(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise OpenCodeConfigError(f"messages must be JSON-serializable: {e}") from e


def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise OpenCodeConfigError("messages must be a non-empty list")
    out: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise OpenCodeConfigError(f"messages[{index}] must be an object")
        cloned = _clone_json(message)
        if not isinstance(cloned, dict):
            raise OpenCodeConfigError(f"messages[{index}] must be an object")
        role = cloned.get("role")
        if not isinstance(role, str) or not role.strip():
            raise OpenCodeConfigError(f"messages[{index}].role must be a non-empty string")
        content = cloned.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise OpenCodeConfigError(
                f"messages[{index}].content must be a string, list, or null"
            )
        out.append(cloned)
    return out


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            text = _message_text(message)
            if text.strip():
                return text
    for message in reversed(messages):
        text = _message_text(message)
        if text.strip():
            return text
    raise OpenCodeConfigError("messages contain no prompt text")


def _reasoning_effort(backend: Mapping[str, Any], ref: ModelRef) -> str | None:
    # A selected variant owns its reasoning options: the runtime's variant
    # settings apply natively, so no explicit effort is sent on the wire.
    if ref.variant:
        return None
    value = backend.get("reasoning_effort")
    if value is None:
        value = settings.llm_reasoning_effort
    if value is None:
        return None
    if not isinstance(value, str):
        raise OpenCodeConfigError("reasoning_effort must be a string or null")
    value = value.strip()
    return value or None


def _validate_temperature(temperature: Any) -> float | None:
    if temperature is None:
        return None
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise OpenCodeConfigError("temperature must be a number or null")
    value = float(temperature)
    if not math.isfinite(value):
        raise OpenCodeConfigError("temperature must be finite")
    return value


def _resolve_timeout(timeout_s: Any, default: float) -> float:
    if timeout_s is None:
        return default
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise OpenCodeConfigError("timeout_s must be a positive number")
    value = float(timeout_s)
    if not math.isfinite(value) or value <= 0:
        raise OpenCodeConfigError("timeout_s must be a positive finite number")
    return value


def _validate_hang_guard(hang_guard_turns: Any) -> int:
    if isinstance(hang_guard_turns, bool) or not isinstance(hang_guard_turns, int):
        raise OpenCodeConfigError("hang_guard_turns must be a positive integer")
    if hang_guard_turns <= 0:
        raise OpenCodeConfigError("hang_guard_turns must be a positive integer")
    return hang_guard_turns


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


async def _create_session(
    client: httpx.AsyncClient,
    backend: Mapping[str, Any],
    ref: ModelRef,
    agent: str,
) -> tuple[str, dict[str, Any]]:
    body = {
        "agent": agent,
        "location": {"directory": WORKSPACE_DIRECTORY},
        "title": SESSION_TITLE,
        "model": ref.payload(),
    }
    payload = await _request_json(client, backend, "POST", "/api/session", json=body)
    if not isinstance(payload, dict):
        raise OpenCodeProtocolError("/api/session did not return an object")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise OpenCodeProtocolError("/api/session is missing data")
    session_id = data.get("id")
    if not isinstance(session_id, str) or not session_id.startswith("ses"):
        raise OpenCodeProtocolError("/api/session returned an invalid session id")
    return session_id, data


def _validate_created_session(data: Mapping[str, Any], ref: ModelRef, agent: str) -> None:
    location = data.get("location")
    if not isinstance(location, dict) or location.get("directory") != WORKSPACE_DIRECTORY:
        raise OpenCodeRuntimeError(
            f"runtime created the session at {location!r}, expected {WORKSPACE_DIRECTORY!r}"
        )
    returned_agent = data.get("agent")
    if returned_agent is not None and returned_agent != agent:
        raise OpenCodeRuntimeError(
            f"runtime selected agent {returned_agent!r}, expected {agent!r}"
        )
    returned_model = data.get("model")
    if returned_model is not None:
        _check_model_ref(returned_model, ref)


async def _prompt(
    client: httpx.AsyncClient,
    backend: Mapping[str, Any],
    session_id: str,
    prompt_text: str,
    messages: list[dict[str, Any]],
    temperature: float | None,
    reasoning_effort: str | None,
    hang_guard_turns: int | None = None,
) -> str:
    body = {
        "text": prompt_text,
        "metadata": {
            TRADE_SENTINEL_METADATA_KEY: {
                "messages": messages,
                "temperature": temperature,
                "reasoning_effort": reasoning_effort,
                "hang_guard_turns": hang_guard_turns,
            }
        },
    }
    payload = await _request_json(
        client,
        backend,
        "POST",
        f"/api/session/{session_id}/prompt",
        json=body,
    )
    if not isinstance(payload, dict):
        raise OpenCodeProtocolError("/api/session/{id}/prompt did not return an object")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise OpenCodeProtocolError("/api/session/{id}/prompt is missing data")
    if data.get("sessionID") != session_id:
        raise OpenCodeProtocolError("prompt admission returned a different sessionID")
    message_id = data.get("id")
    if not isinstance(message_id, str) or not message_id.startswith("msg_"):
        raise OpenCodeProtocolError("prompt admission returned an invalid message id")
    inbox_payload = data.get("payload")
    if not isinstance(inbox_payload, dict):
        raise OpenCodeProtocolError("prompt admission is missing payload")
    metadata = inbox_payload.get("metadata")
    if not isinstance(metadata, dict) or not isinstance(
        metadata.get(TRADE_SENTINEL_METADATA_KEY), dict
    ):
        raise OpenCodeRuntimeError(
            "runtime did not echo trade_sentinel admission metadata; "
            "the prompt/context plugin hook is not active"
        )
    return message_id


async def _fetch_session(
    client: httpx.AsyncClient,
    backend: Mapping[str, Any],
    session_id: str,
    ref: ModelRef,
    agent: str,
) -> dict[str, Any]:
    payload = await _request_json(
        client, backend, "GET", f"/api/session/{session_id}"
    )
    if not isinstance(payload, dict):
        raise OpenCodeProtocolError("/api/session/{id} did not return an object")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise OpenCodeProtocolError("/api/session/{id} is missing data")
    if data.get("id") != session_id:
        raise OpenCodeProtocolError("session lookup returned a different session id")
    outcome = data.get("outcome")
    if outcome is not None:
        if outcome == "succeeded":
            pass
        elif outcome in ("failed", "interrupted"):
            raise OpenCodeStreamError(f"session outcome is {outcome!r}")
        else:
            raise OpenCodeProtocolError(f"session returned an invalid outcome {outcome!r}")
    returned_agent = data.get("agent")
    if returned_agent is not None and returned_agent != agent:
        raise OpenCodeRuntimeError(
            f"session agent is {returned_agent!r}, expected {agent!r}"
        )
    returned_model = data.get("model")
    if returned_model is not None:
        _check_model_ref(returned_model, ref)
    location = data.get("location")
    if not isinstance(location, dict) or location.get("directory") != WORKSPACE_DIRECTORY:
        raise OpenCodeRuntimeError(
            f"session location is {location!r}, expected {WORKSPACE_DIRECTORY!r}"
        )
    return data


async def _list_messages(
    client: httpx.AsyncClient,
    backend: Mapping[str, Any],
    session_id: str,
) -> list[dict[str, Any]]:
    """Read the complete final transcript through cursor pagination."""
    params: dict[str, str] = {"order": "asc", "limit": "100"}
    seen_cursors: set[str] = set()
    messages: list[dict[str, Any]] = []
    for _page in range(MAX_MESSAGE_PAGES):
        payload = await _request_json(
            client,
            backend,
            "GET",
            f"/api/session/{session_id}/message",
            params=params,
        )
        if not isinstance(payload, dict):
            raise OpenCodeProtocolError("message page did not return an object")
        data = payload.get("data")
        cursor = payload.get("cursor")
        if not isinstance(data, list):
            raise OpenCodeProtocolError("message page is missing a data array")
        if not isinstance(cursor, dict):
            raise OpenCodeProtocolError("message page is missing a cursor object")
        for item in data:
            if not isinstance(item, dict):
                raise OpenCodeProtocolError("message page contains a non-object message")
            messages.append(item)
            if len(messages) > MAX_MESSAGE_COUNT:
                raise OpenCodeProtocolError("message transcript exceeded the safety bound")
        next_cursor = cursor.get("next")
        if next_cursor in (None, ""):
            return messages
        if not isinstance(next_cursor, str):
            raise OpenCodeProtocolError("message cursor.next is not a string")
        if next_cursor in seen_cursors:
            raise OpenCodeProtocolError("message pagination repeated a cursor")
        seen_cursors.add(next_cursor)
        # The OpenAPI contract says not to combine a cursor with order.
        params = {"cursor": next_cursor, "limit": "100"}
    raise OpenCodeProtocolError("message pagination exceeded the page bound")


# ---------------------------------------------------------------------------
# Final transcript reconciliation
# ---------------------------------------------------------------------------


def _empty_token_totals() -> dict[str, float]:
    return {
        "input": 0.0,
        "output": 0.0,
        "reasoning": 0.0,
        "cache_read": 0.0,
        "cache_write": 0.0,
    }


def _num(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    number = float(value)
    return number if math.isfinite(number) else 0.0


def _accumulate_token_info(target: dict[str, float], tokens: Any) -> None:
    if not isinstance(tokens, dict):
        return
    target["input"] += _num(tokens.get("input"))
    target["output"] += _num(tokens.get("output"))
    target["reasoning"] += _num(tokens.get("reasoning"))
    cache = tokens.get("cache")
    if isinstance(cache, dict):
        target["cache_read"] += _num(cache.get("read"))
        target["cache_write"] += _num(cache.get("write"))


def _token_totals_from_info(tokens: Any) -> dict[str, float]:
    totals = _empty_token_totals()
    _accumulate_token_info(totals, tokens)
    return totals


def _normalize_usage(totals: Mapping[str, Any], cost: Any) -> dict[str, float]:
    input_tokens = _num(totals.get("input"))
    output_tokens = _num(totals.get("output"))
    reasoning_tokens = _num(totals.get("reasoning"))
    cache_read_tokens = _num(totals.get("cache_read"))
    cache_write_tokens = _num(totals.get("cache_write"))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        # V2 splits cached input and reasoning output into separate buckets.
        "total_tokens": (input_tokens + output_tokens + reasoning_tokens
                         + cache_read_tokens + cache_write_tokens),
        "cost_usd": _num(cost),
    }


def _tool_content_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            parts.append(item["text"])
        elif item.get("type") == "file" and isinstance(item.get("uri"), str):
            parts.append(f"[file {item['uri']}]")
    return "\n\n".join(part for part in parts if part)


def _normalize_tool_call(part: Mapping[str, Any]) -> dict[str, Any]:
    tool_id = part.get("id")
    name = part.get("name")
    state = part.get("state")
    if not isinstance(tool_id, str) or not tool_id:
        raise OpenCodeProtocolError("assistant tool part is missing id")
    if not isinstance(name, str) or not name:
        raise OpenCodeProtocolError("assistant tool part is missing name")
    if not isinstance(state, dict):
        raise OpenCodeProtocolError("assistant tool part is missing state")
    status = state.get("status")
    if status not in ("streaming", "running", "completed", "error"):
        raise OpenCodeProtocolError(f"assistant tool part has invalid status {status!r}")
    result = {
        "id": tool_id,
        "name": name,
        "status": status,
        "input": state.get("input"),
        "output": _tool_content_text(state.get("content")),
        "error": state.get("error"),
        "executed": bool(part.get("executed", False)),
    }
    metadata = state.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("provider"), str):
        result["search_provider"] = metadata["provider"]
    return result


def _structured_error(error: Any) -> str:
    if isinstance(error, dict):
        parts: list[str] = []
        for key in ("type", "message"):
            value = error.get(key)
            if isinstance(value, str) and value:
                parts.append(value)
        status = error.get("status")
        if isinstance(status, int):
            parts.append(f"HTTP {status}")
        if parts:
            return ": ".join(parts)
        return json.dumps(error, ensure_ascii=False, default=str)[:MAX_TRACE_TEXT]
    if error is None:
        return "unknown error"
    return str(error)[:MAX_TRACE_TEXT]


def _reconcile_messages(
    messages: list[dict[str, Any]], prompt_message_id: str
) -> dict[str, Any]:
    """Use the persisted transcript as the authoritative turn result."""
    prompt_index = next(
        (
            index
            for index, message in enumerate(messages)
            if message.get("id") == prompt_message_id
        ),
        None,
    )
    if prompt_index is None:
        raise OpenCodeProtocolError(
            f"prompt message {prompt_message_id!r} is missing from the final transcript"
        )
    turn_messages = messages[prompt_index + 1 :]

    idle_messages = [m for m in turn_messages if m.get("type") == "idle"]
    if idle_messages:
        idle = idle_messages[-1]
        outcome = idle.get("outcome")
        if outcome != "succeeded":
            raise OpenCodeStreamError(f"session idle outcome is {outcome!r}")
        if idle.get("error"):
            raise OpenCodeStreamError(
                f"session idle reported an error: {_structured_error(idle.get('error'))}"
            )

    assistant_messages = [m for m in turn_messages if m.get("type") == "assistant"]
    if not assistant_messages:
        raise OpenCodeProtocolError("final transcript contains no assistant message")

    tool_calls: list[dict[str, Any]] = []
    usage_totals = _empty_token_totals()
    usage_cost = 0.0
    for message in assistant_messages:
        if message.get("retry"):
            raise OpenCodeStreamError("runtime retried a model request; retries are forbidden")
        if message.get("error"):
            raise OpenCodeStreamError(
                f"assistant message reported an error: {_structured_error(message.get('error'))}"
            )
        content = message.get("content")
        if not isinstance(content, list):
            raise OpenCodeProtocolError("assistant message is missing a content array")
        finish = message.get("finish")
        if finish is not None and finish not in ("stop", "tool-calls"):
            raise OpenCodeStreamError(f"assistant message has invalid finish {finish!r}")
        for part in content:
            if not isinstance(part, dict):
                raise OpenCodeProtocolError("assistant content contains a non-object part")
            if part.get("type") == "tool":
                tool_calls.append(_normalize_tool_call(part))
        _accumulate_token_info(usage_totals, message.get("tokens"))
        usage_cost += _num(message.get("cost"))

    final = assistant_messages[-1]
    final_finish = final.get("finish")
    if final_finish != "stop":
        raise OpenCodeStreamError(
            f"final assistant finish is {final_finish!r}, expected 'stop'"
        )
    final_content = final.get("content")
    if not isinstance(final_content, list):
        raise OpenCodeProtocolError("final assistant message is missing content")
    final_text_parts = [
        part["text"]
        for part in final_content
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    ]
    final_reasoning_parts = [
        part["text"]
        for part in final_content
        if isinstance(part, dict)
        and part.get("type") == "reasoning"
        and isinstance(part.get("text"), str)
    ]
    final_text = "\n".join(final_text_parts)
    if not final_text.strip():
        raise OpenCodeStreamError("final assistant message contains no text")
    return {
        "text": final_text,
        "reasoning": "\n".join(final_reasoning_parts),
        "tool_calls": tool_calls,
        "usage": _normalize_usage(usage_totals, usage_cost),
        "assistant_count": len(assistant_messages),
    }


def _durable_audit_from_messages(
    messages: list[dict[str, Any]], prompt_message_id: str
) -> dict[str, Any] | None:
    """Lenient audit of a failed turn's persisted transcript.

    Unlike :func:`_reconcile_messages`, this never rejects an incomplete or
    failed turn: it returns whatever tool calls, usage, turns, and text the
    runtime managed to persist.  Returns ``None`` when the prompt message is
    not in the transcript (the durable read is not usable).
    """
    prompt_index = next(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("id") == prompt_message_id
        ),
        None,
    )
    if prompt_index is None:
        return None
    tool_calls: list[dict[str, Any]] = []
    usage_totals = _empty_token_totals()
    usage_cost = 0.0
    assistant_count = 0
    text = ""
    reasoning = ""
    for message in messages[prompt_index + 1 :]:
        if not isinstance(message, dict) or message.get("type") != "assistant":
            continue
        assistant_count += 1
        content = message.get("content")
        if isinstance(content, list):
            message_text: list[str] = []
            message_reasoning: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "tool":
                    try:
                        tool_calls.append(_normalize_tool_call(part))
                    except OpenCodeBackendError:
                        # A malformed tool part must not hide the rest of the
                        # durable audit; the live trace still has the event.
                        continue
                elif part.get("type") == "text" and isinstance(part.get("text"), str):
                    message_text.append(part["text"])
                elif part.get("type") == "reasoning" and isinstance(
                    part.get("text"), str
                ):
                    message_reasoning.append(part["text"])
            if any(part.strip() for part in message_text):
                text = "\n".join(message_text)
            if any(part.strip() for part in message_reasoning):
                reasoning = "\n".join(message_reasoning)
        _accumulate_token_info(usage_totals, message.get("tokens"))
        usage_cost += _num(message.get("cost"))
    return {
        "text": text,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "usage": _normalize_usage(usage_totals, usage_cost),
        "turns": assistant_count,
    }


async def _best_effort_durable_audit(
    backend: Mapping[str, Any], session_id: str, prompt_message_id: str
) -> dict[str, Any] | None:
    """Read the failed turn's durable audit with a short, bounded timeout.

    The temporary session still exists when this runs (cleanup happens in the
    caller's ``finally``).  Every failure is swallowed: the caller falls back
    to the live SSE audit.
    """
    try:
        async with asyncio.timeout(AUDIT_TIMEOUT_S):
            async with _make_async_client(
                backend, _httpx_timeout(AUDIT_TIMEOUT_S, streaming=False)
            ) as client:
                messages = await _list_messages(client, backend, session_id)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # audit is best effort; never mask the turn error
        logger.debug(
            "OpenCode durable audit read failed for %s: %s", session_id, e
        )
        return None
    try:
        return _durable_audit_from_messages(messages, prompt_message_id)
    except Exception as e:  # pragma: no cover - defensive
        logger.debug(
            "OpenCode durable audit parse failed for %s: %s", session_id, e
        )
        return None


# ---------------------------------------------------------------------------
# SSE parsing
# ---------------------------------------------------------------------------


def _take_sse_line(buffer: bytearray, *, eof: bool) -> tuple[bytes, int]:
    """Pop one SSE line.  Returns (line, consumed); consumed=0 means wait."""
    if not buffer:
        return b"", 0
    newline = buffer.find(b"\n")
    carriage = buffer.find(b"\r")
    candidates = [index for index in (newline, carriage) if index >= 0]
    if not candidates:
        if eof:
            return bytes(buffer), len(buffer)
        return b"", 0
    index = min(candidates)
    if buffer[index : index + 1] == b"\r":
        if index + 1 >= len(buffer) and not eof:
            return b"", 0
        if index + 1 < len(buffer) and buffer[index + 1 : index + 2] == b"\n":
            return bytes(buffer[:index]), index + 2
        return bytes(buffer[:index]), index + 1
    return bytes(buffer[:index]), index + 1


def _decode_sse_data(raw: str) -> dict[str, Any]:
    """Decode one SSE data payload.

    V2EventEncoded is a JSON string containing the event JSON, so a first
    decode may yield a string; decode that again.  The final shape must be an
    object.
    """
    try:
        value: Any = json.loads(raw)
    except json.JSONDecodeError as e:
        raise OpenCodeProtocolError(f"SSE data is not JSON: {e}") from e
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as e:
            raise OpenCodeProtocolError(f"SSE data string is not event JSON: {e}") from e
    if not isinstance(value, dict):
        raise OpenCodeProtocolError("SSE event data must decode to an object")
    return value


async def _iter_sse(
    response: httpx.Response,
) -> AsyncIterator[tuple[str | None, dict[str, Any]]]:
    """Bounded SSE parser: line/event/event-count limits, CRLF/LF/CR, comments."""
    buffer = bytearray()
    data_lines: list[str] = []
    event_name: str | None = None
    event_size = 0
    event_count = 0

    def handle_line(line: bytes) -> tuple[str | None, dict[str, Any]] | None:
        nonlocal data_lines, event_name, event_size
        if len(line) > MAX_SSE_LINE_BYTES:
            raise OpenCodeProtocolError("SSE line exceeded the safety bound")
        if not line:
            if not data_lines:
                event_name = None
                return None
            raw = "\n".join(data_lines)
            name = event_name
            data_lines = []
            event_name = None
            event_size = 0
            if not raw:
                return None
            return name, _decode_sse_data(raw)
        if line.startswith(b":"):
            return None
        text = line.decode("utf-8", errors="replace")
        field, separator, value = text.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value or None
        elif field == "data":
            data_lines.append(value)
            event_size += len(value.encode("utf-8"))
            if event_size > MAX_SSE_EVENT_BYTES:
                raise OpenCodeProtocolError("SSE event exceeded the safety bound")
        # id/retry and unknown fields are intentionally ignored.
        return None

    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        buffer.extend(chunk)
        while True:
            line, consumed = _take_sse_line(buffer, eof=False)
            if consumed == 0:
                if len(buffer) > MAX_SSE_LINE_BYTES:
                    raise OpenCodeProtocolError("SSE line exceeded the safety bound")
                break
            del buffer[:consumed]
            event = handle_line(line)
            if event is not None:
                event_count += 1
                if event_count > MAX_SSE_EVENTS:
                    raise OpenCodeProtocolError("SSE event count exceeded the safety bound")
                yield event

    while buffer:
        line, consumed = _take_sse_line(buffer, eof=True)
        if consumed == 0:
            break
        del buffer[:consumed]
        event = handle_line(line)
        if event is not None:
            event_count += 1
            if event_count > MAX_SSE_EVENTS:
                raise OpenCodeProtocolError("SSE event count exceeded the safety bound")
            yield event
    if data_lines:
        raise OpenCodeProtocolError("SSE stream ended with an incomplete event")


def _event_type(event_name: str | None, payload: Mapping[str, Any]) -> str:
    event_type = payload.get("type")
    if isinstance(event_type, str) and event_type:
        return event_type
    if event_name:
        return event_name
    raise OpenCodeProtocolError("SSE event has no type")


def _event_data(payload: Mapping[str, Any]) -> dict[str, Any]:
    data = payload.get("data")
    if isinstance(data, dict):
        return data
    if isinstance(data, str):
        try:
            decoded = json.loads(data)
        except json.JSONDecodeError:
            return {}
        if isinstance(decoded, dict):
            return decoded
    return {}


def _event_session_id(payload: Mapping[str, Any]) -> str | None:
    session_id = _event_data(payload).get("sessionID")
    return session_id if isinstance(session_id, str) else None


async def _check_sse_response(response: httpx.Response) -> None:
    if response.status_code != 200:
        raw = await response.aread()
        body = raw.decode("utf-8", errors="replace")[:MAX_ERROR_BODY]
        raise OpenCodeHTTPError(f"GET /api/event returned HTTP {response.status_code}: {body}")
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" not in content_type:
        raise OpenCodeProtocolError(
            f"GET /api/event returned {content_type or 'no content-type'}, expected SSE"
        )


async def _wait_for_connected(
    events: AsyncIterator[tuple[str | None, dict[str, Any]]]
) -> None:
    async for event_name, payload in events:
        if _event_type(event_name, payload) == "server.connected":
            return
    raise OpenCodeStreamError("SSE stream ended before server.connected")


async def _iter_with_idle_deadline(
    events: AsyncIterator[tuple[str | None, dict[str, Any]]],
    session_id: str,
    idle_timeout_s: float,
) -> AsyncIterator[tuple[str | None, dict[str, Any]]]:
    """Fail when no event for THIS session arrives within the idle window.

    The deadline is refreshed only by an event whose ``data.sessionID``
    matches the temporary session.  Heartbeats (SSE comments), the initial
    ``server.connected``, and unrelated sessions' events never extend it, so
    a busy server cannot hide a stuck research session.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + idle_timeout_s
    iterator = events.__aiter__()
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise OpenCodeTimeoutError(
                "OpenCode research idle timeout: no matching session event "
                f"for {idle_timeout_s:.1f}s"
            )
        try:
            async with asyncio.timeout(remaining):
                item = await anext(iterator)
        except StopAsyncIteration:
            return
        except TimeoutError as e:
            raise OpenCodeTimeoutError(
                "OpenCode research idle timeout: no matching session event "
                f"for {idle_timeout_s:.1f}s"
            ) from e
        event_name, payload = item
        if _event_session_id(payload) == session_id:
            deadline = loop.time() + idle_timeout_s
        yield event_name, payload


# ---------------------------------------------------------------------------
# Trace / result shaping
# ---------------------------------------------------------------------------


def _bounded_trace_value(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= MAX_TRACE_TEXT else value[:MAX_TRACE_TEXT] + "…"
    if isinstance(value, (dict, list, tuple)):
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)[:MAX_TRACE_TEXT]
        if len(text) <= MAX_TRACE_TEXT:
            return value
        return text[:MAX_TRACE_TEXT] + "…"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:MAX_TRACE_TEXT]


_TRACE_DATA_KEYS = (
    "sessionID",
    "assistantMessageID",
    "ordinal",
    "delta",
    "text",
    "finish",
    "rawFinish",
    "cost",
    "tokens",
    "error",
    "reason",
    "id",
    "name",
    "input",
    "executed",
    "action",
    "resources",
    "status",
    "attempt",
    "at",
    "source",
)


def _trace_entry(event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    data = _event_data(payload)
    selected = {
        key: _bounded_trace_value(data[key]) for key in _TRACE_DATA_KEYS if key in data
    }
    created = payload.get("created")
    return {
        "type": event_type,
        "created": created if isinstance(created, (int, float)) else None,
        "data": selected,
    }


def _append_trace(trace: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    if len(trace) < MAX_TRACE_ENTRIES:
        trace.append(entry)
        return
    if trace and trace[-1].get("type") != "trace.truncated":
        trace[-1] = {"type": "trace.truncated", "created": None, "data": {"dropped": 1}}
    elif trace:
        trace[-1]["data"]["dropped"] = int(trace[-1]["data"].get("dropped", 0)) + 1


def _result_event(
    event_type: str,
    *,
    text: str,
    reasoning: str,
    backend_name: str,
    model: str,
    tool_calls: list[dict[str, Any]],
    usage: dict[str, float],
    session_id: str | None,
    trace: list[dict[str, Any]],
    turns: int,
    error: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "type": event_type,
        "text": text,
        "reasoning": reasoning,
        "backend": backend_name,
        "model": model,
        "tool_calls": tool_calls,
        "usage": usage,
        "session_id": session_id,
        "trace": list(trace),
        "turns": turns,
    }
    if error is not None:
        event["error"] = error
    return event


def _identity(
    backend: Any, cfg: Mapping[str, Any] | None, ref: ModelRef | None
) -> tuple[str, str]:
    if cfg is not None:
        return str(cfg["name"]), ref.ref if ref is not None else str(cfg["model"])
    if isinstance(backend, Mapping):
        return str(backend.get("name") or ""), str(backend.get("model") or "")
    return "", ""


def _live_tool_call(calls: dict[str, dict[str, Any]], tool_id: str) -> dict[str, Any]:
    return calls.setdefault(
        tool_id,
        {
            "id": tool_id,
            "name": "",
            "status": "running",
            "input": None,
            "output": "",
            "error": None,
            "executed": False,
        },
    )


def _live_usage(
    tokens: dict[str, float],
    cost: float,
    saw_step_usage: bool,
    last_session_usage: tuple[Any, Any] | None,
) -> dict[str, float]:
    if saw_step_usage:
        return _normalize_usage(tokens, cost)
    if last_session_usage is not None:
        session_tokens, session_cost = last_session_usage
        return _normalize_usage(_token_totals_from_info(session_tokens), session_cost)
    return _normalize_usage(_empty_token_totals(), 0.0)


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


async def _cleanup_session(backend: Mapping[str, Any], session_id: str) -> None:
    """Best-effort interrupt + delete.  Never raises into the caller."""
    try:
        async with asyncio.timeout(CLEANUP_TIMEOUT_S):
            async with _make_async_client(
                backend, _httpx_timeout(CLEANUP_TIMEOUT_S, streaming=False)
            ) as client:
                try:
                    response = await client.post(
                        _url(backend, f"/api/session/{session_id}/interrupt"),
                        params={"resume": "false"},
                    )
                    if response.status_code >= 400:
                        logger.debug(
                            "OpenCode interrupt for %s returned HTTP %s",
                            session_id,
                            response.status_code,
                        )
                except Exception as e:  # cleanup must not mask the turn error
                    logger.debug("OpenCode interrupt for %s failed: %s", session_id, e)
                try:
                    response = await client.delete(
                        _url(backend, f"/api/session/{session_id}")
                    )
                    if response.status_code >= 400:
                        logger.debug(
                            "OpenCode delete for %s returned HTTP %s",
                            session_id,
                            response.status_code,
                        )
                except Exception as e:  # cleanup must not mask the turn error
                    logger.debug("OpenCode delete for %s failed: %s", session_id, e)
    except Exception as e:  # cleanup must not mask the turn error
        logger.warning("OpenCode session cleanup failed for %s: %s", session_id, e)


async def _cleanup_guarded(backend: Mapping[str, Any], session_id: str) -> None:
    """Run cleanup in a shielded task so cancellation still cleans up."""
    task = asyncio.create_task(_cleanup_session(backend, session_id))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # The turn was cancelled; let cleanup finish, then propagate.
        with contextlib.suppress(BaseException):
            await task
        raise


async def _turn_error_event(
    *,
    backend: Mapping[str, Any],
    cfg: Mapping[str, Any] | None,
    ref: ModelRef | None,
    session_id: str | None,
    prompt_message_id: str | None,
    live_text: list[str],
    live_reasoning: list[str],
    live_tool_calls: Mapping[str, dict[str, Any]],
    live_tokens: Mapping[str, float],
    live_cost: float,
    saw_step_usage: bool,
    last_session_usage: tuple[Any, Any] | None,
    trace: list[dict[str, Any]],
    step_count: int,
    reconciled: Mapping[str, Any] | None,
    error: str,
    durable: bool,
) -> dict[str, Any]:
    """Build a fail-closed terminal event, preserving the best audit available.

    A reconciled transcript (if one was already read) is authoritative.
    Otherwise the live SSE audit is used, and for protocol/permission/provider
    failures a short durable transcript read replaces it when possible.  The
    event is always ``error``: a failed turn never becomes ``done``.
    """
    backend_name, model = _identity(backend, cfg, ref)
    if reconciled is not None:
        text = str(reconciled["text"])
        reasoning = str(reconciled["reasoning"])
        tool_calls = list(reconciled["tool_calls"])
        usage = dict(reconciled["usage"])
        turns = step_count or int(reconciled["assistant_count"])
    else:
        text = "".join(live_text)
        reasoning = "".join(live_reasoning)
        tool_calls = list(live_tool_calls.values())
        usage = _live_usage(
            live_tokens, live_cost, saw_step_usage, last_session_usage
        )
        turns = step_count
        if durable and cfg is not None and session_id and prompt_message_id:
            audit = await _best_effort_durable_audit(
                cfg, session_id, prompt_message_id
            )
            if audit is not None:
                if not text and audit["text"].strip():
                    text = audit["text"]
                if not reasoning and audit["reasoning"].strip():
                    reasoning = audit["reasoning"]
                tool_calls = audit["tool_calls"]
                usage = audit["usage"]
                turns = step_count or int(audit["turns"])
    return _result_event(
        "error",
        text=text,
        reasoning=reasoning,
        backend_name=backend_name,
        model=model,
        tool_calls=tool_calls,
        usage=usage,
        session_id=session_id,
        trace=trace,
        turns=turns,
        error=error,
    )


@contextlib.asynccontextmanager
async def _total_timeout(seconds: float | None) -> AsyncIterator[None]:
    """Apply a total wall-clock bound, or none for the research idle mode."""
    if seconds is None:
        yield
        return
    async with asyncio.timeout(seconds):
        yield


# ---------------------------------------------------------------------------
# Core turn
# ---------------------------------------------------------------------------


async def _run_turn(
    backend: Mapping[str, Any],
    messages: Any,
    *,
    agent: str,
    temperature: Any,
    timeout_s: Any,
    hang_guard_turns: int | None,
    idle_timeout: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    cfg: dict[str, Any] | None = None
    ref: ModelRef | None = None
    session_id: str | None = None
    prompt_message_id: str | None = None
    trace: list[dict[str, Any]] = []
    live_text: list[str] = []
    live_reasoning: list[str] = []
    live_tool_calls: dict[str, dict[str, Any]] = {}
    # Chat only: per-step text buffers keyed by assistantMessageID, plus the
    # text of the last step that finished with "stop". A step that ends in
    # tool calls is commentary and is never delivered; only the reconciled
    # final text is, so pre-tool commentary can never reach user history or
    # the proposal parser. live_text keeps everything for error diagnostics.
    chat_step_text: dict[str, list[str]] = {}
    chat_final_step_text = ""
    live_tokens = _empty_token_totals()
    live_cost = 0.0
    saw_step_usage = False
    last_session_usage: tuple[Any, Any] | None = None
    step_count = 0
    started = False
    terminal: str | None = None
    reconciled: dict[str, Any] | None = None
    terminal_event: dict[str, Any] | None = None
    total = DEFAULT_TIMEOUT_S

    try:
        cfg = _normalize_backend(backend)
        ref = _parse_model_ref(cfg["model"])
        effort = _reasoning_effort(cfg, ref)
        normalized_messages = _normalize_messages(messages)
        prompt_text = _prompt_text(normalized_messages)
        normalized_temperature = _validate_temperature(temperature)
        total = _resolve_timeout(timeout_s, settings.llm_timeout_seconds)
        guard = _validate_hang_guard(hang_guard_turns) if hang_guard_turns is not None else None

        async with _total_timeout(None if idle_timeout else total):
            async with _make_async_client(
                cfg, _httpx_timeout(total, streaming=False)
            ) as client:
                await _validate_runtime(client, cfg, ref, agent)
                session_id, created = await _create_session(client, cfg, ref, agent)
                _validate_created_session(created, ref, agent)

                async with client.stream(
                    "GET",
                    _url(cfg, "/api/event"),
                    params=[("types", event_type) for event_type in SUBSCRIBE_EVENT_TYPES],
                    headers={"Accept": "text/event-stream", "Cache-Control": "no-cache"},
                    timeout=_httpx_timeout(
                        total,
                        streaming=True,
                        read_s=total if idle_timeout else None,
                    ),
                ) as response:
                    await _check_sse_response(response)
                    events: AsyncIterator[tuple[str | None, dict[str, Any]]] = _iter_sse(
                        response
                    )
                    if idle_timeout:
                        events = _iter_with_idle_deadline(events, session_id, total)
                    await _wait_for_connected(events)
                    prompt_message_id = await _prompt(
                        client,
                        cfg,
                        session_id,
                        prompt_text,
                        normalized_messages,
                        normalized_temperature,
                        effort,
                        guard,
                    )

                    async for event_name, payload in events:
                        event_type = _event_type(event_name, payload)
                        if event_type == "server.connected":
                            raise OpenCodeStreamError("unexpected event-stream reconnection")
                        if _event_session_id(payload) != session_id:
                            continue
                        _append_trace(trace, _trace_entry(event_type, payload))
                        data = _event_data(payload)

                        if event_type == "session.execution.started":
                            started = True
                        elif event_type == "session.step.started":
                            started = True
                            step_count += 1
                            if guard is not None and step_count > guard:
                                raise OpenCodeHangGuardError(
                                    "research hang guard exceeded: "
                                    f"{step_count} native steps > {guard}"
                                )
                        elif event_type == "session.text.delta":
                            started = True
                            delta = data.get("delta")
                            if isinstance(delta, str) and delta:
                                live_text.append(delta)
                                if agent == CHAT_AGENT:
                                    # Buffered per step; delivered only after the
                                    # durable reconciliation proves it final. A
                                    # "thinking" keepalive still flows so the SSE
                                    # stream and the typing indicator stay alive.
                                    step_id = data.get("assistantMessageID")
                                    if isinstance(step_id, str):
                                        chat_step_text.setdefault(step_id, []).append(delta)
                                    yield {"type": "thinking"}
                                else:
                                    yield {"type": "delta", "text": delta}
                        elif event_type == "session.reasoning.delta":
                            started = True
                            delta = data.get("delta")
                            if isinstance(delta, str) and delta:
                                live_reasoning.append(delta)
                                yield {"type": "thinking"}
                        elif event_type == "session.text.ended":
                            started = True
                            text = data.get("text")
                            if isinstance(text, str) and text:
                                if agent == CHAT_AGENT:
                                    step_id = data.get("assistantMessageID")
                                    if (isinstance(step_id, str)
                                            and not chat_step_text.get(step_id)):
                                        chat_step_text[step_id] = [text]
                                        live_text.append(text)
                                elif not live_text:
                                    live_text.append(text)
                        elif event_type == "session.reasoning.ended":
                            started = True
                            text = data.get("text")
                            if isinstance(text, str) and text and not live_reasoning:
                                live_reasoning.append(text)
                        elif event_type == "session.tool.input.started":
                            started = True
                            tool_id = data.get("id")
                            if isinstance(tool_id, str):
                                tool = _live_tool_call(live_tool_calls, tool_id)
                                name = data.get("name")
                                if isinstance(name, str):
                                    tool["name"] = name
                                tool["status"] = "streaming"
                        elif event_type == "session.tool.input.ended":
                            started = True
                            tool_id = data.get("id")
                            text = data.get("text")
                            if isinstance(tool_id, str) and isinstance(text, str):
                                _live_tool_call(live_tool_calls, tool_id)["input"] = text
                        elif event_type == "session.tool.called":
                            started = True
                            tool_id = data.get("id")
                            if isinstance(tool_id, str):
                                tool = _live_tool_call(live_tool_calls, tool_id)
                                tool["input"] = data.get("input")
                                tool["executed"] = bool(data.get("executed"))
                                tool["status"] = "running"
                                if agent == CHAT_AGENT:
                                    yield {"type": "thinking"}
                        elif event_type == "session.tool.success":
                            started = True
                            tool_id = data.get("id")
                            if isinstance(tool_id, str):
                                tool = _live_tool_call(live_tool_calls, tool_id)
                                tool["output"] = _tool_content_text(data.get("content"))
                                tool["executed"] = bool(data.get("executed"))
                                tool["status"] = "completed"
                        elif event_type == "session.tool.failed":
                            started = True
                            tool_id = data.get("id")
                            if isinstance(tool_id, str):
                                tool = _live_tool_call(live_tool_calls, tool_id)
                                tool["error"] = data.get("error")
                                tool["output"] = _tool_content_text(data.get("content"))
                                tool["executed"] = bool(data.get("executed"))
                                tool["status"] = "error"
                        elif event_type == "session.step.ended":
                            started = True
                            finish = data.get("finish")
                            if finish not in ("stop", "tool-calls"):
                                raise OpenCodeStreamError(
                                    f"model step has invalid finish {finish!r}"
                                )
                            if agent == CHAT_AGENT:
                                step_id = data.get("assistantMessageID")
                                buffered = (chat_step_text.pop(step_id, [])
                                            if isinstance(step_id, str) else [])
                                if finish == "stop":
                                    # Remember the final step's streamed text;
                                    # the durable reconciliation verifies it.
                                    chat_final_step_text = "".join(buffered)
                                # A tool-call step's text is commentary: discarded.
                            _accumulate_token_info(live_tokens, data.get("tokens"))
                            live_cost += _num(data.get("cost"))
                            saw_step_usage = True
                        elif event_type == "session.step.failed":
                            raise OpenCodeStreamError(
                                "model step failed: "
                                f"{_structured_error(data.get('error'))}"
                            )
                        elif event_type == "session.execution.failed":
                            raise OpenCodeStreamError(
                                "execution failed: "
                                f"{_structured_error(data.get('error'))}"
                            )
                        elif event_type == "session.execution.interrupted":
                            raise OpenCodeStreamError(
                                f"execution interrupted: {data.get('reason')!r}"
                            )
                        elif event_type == "session.retry.scheduled":
                            raise OpenCodeStreamError(
                                "runtime scheduled an automatic retry: "
                                f"{_structured_error(data.get('error'))}"
                            )
                        elif event_type == "session.status":
                            status = data.get("status")
                            status_type = status.get("type") if isinstance(status, dict) else None
                            if status_type == "retry":
                                raise OpenCodeStreamError("runtime reported retry status")
                            if status_type == "idle" and started:
                                terminal = "idle"
                                break
                        elif event_type == "session.idle":
                            if started:
                                terminal = "idle"
                                break
                        elif event_type == "session.execution.succeeded":
                            terminal = "succeeded"
                            break
                        elif event_type == "permission.asked":
                            raise OpenCodeStreamError(
                                "permission requested: "
                                f"{data.get('action')!r} {data.get('resources')!r}"
                            )
                        elif event_type == "session.compaction.failed":
                            raise OpenCodeStreamError(
                                "compaction failed: "
                                f"{_structured_error(data.get('error'))}"
                            )
                        elif event_type == "session.usage.updated":
                            last_session_usage = (data.get("tokens"), data.get("cost"))

                    if terminal is None:
                        raise OpenCodeStreamError(
                            "SSE stream ended before a terminal execution event"
                        )

                await _fetch_session(client, cfg, session_id, ref, agent)
                final_messages = await _list_messages(client, cfg, session_id)
                reconciled = _reconcile_messages(final_messages, prompt_message_id)
                for message in final_messages:
                    if message.get("type") == "assistant":
                        _check_model_ref(message.get("model"), ref)
                if agent == CHAT_AGENT:
                    forbidden = [
                        call for call in reconciled["tool_calls"]
                        if call["name"] not in {"websearch", "webfetch"}
                    ]
                    unfinished = [
                        call for call in reconciled["tool_calls"]
                        if call["name"] in {"websearch", "webfetch"}
                        and call["status"] not in {"completed", "error"}
                    ]
                    if forbidden:
                        raise OpenCodeStreamError(
                            "chat attempted a forbidden tool call"
                        )
                    if unfinished:
                        raise OpenCodeStreamError(
                            "chat ended with an unfinished tool call"
                        )
                    # The durable final text is the single delivered delta, so
                    # delta-based portfolio persistence and done-based ticker
                    # history see exactly the same complete text. Intermediate
                    # commentary stays in the native audit, never user history.
                    complete = str(reconciled["text"])
                    if (chat_final_step_text
                            and not complete.startswith(chat_final_step_text)):
                        raise OpenCodeStreamError(
                            "streamed text disagrees with durable chat reply"
                        )
                    yield {"type": "delta", "text": complete}
                turns = step_count or int(reconciled["assistant_count"])
                terminal_event = _result_event(
                    "done",
                    text=str(reconciled["text"]),
                    reasoning=str(reconciled["reasoning"]),
                    backend_name=cfg["name"],
                    model=ref.ref,
                    tool_calls=reconciled["tool_calls"],
                    usage=reconciled["usage"],
                    session_id=session_id,
                    trace=trace,
                    turns=turns,
                )
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        terminal_event = await _turn_error_event(
            backend=backend,
            cfg=cfg,
            ref=ref,
            session_id=session_id,
            prompt_message_id=prompt_message_id,
            live_text=live_text,
            live_reasoning=live_reasoning,
            live_tool_calls=live_tool_calls,
            live_tokens=live_tokens,
            live_cost=live_cost,
            saw_step_usage=saw_step_usage,
            last_session_usage=last_session_usage,
            trace=trace,
            step_count=step_count,
            reconciled=reconciled,
            error=f"OpenCode turn timed out after {total:.1f}s",
            durable=False,
        )
    except httpx.TimeoutException as e:
        terminal_event = await _turn_error_event(
            backend=backend,
            cfg=cfg,
            ref=ref,
            session_id=session_id,
            prompt_message_id=prompt_message_id,
            live_text=live_text,
            live_reasoning=live_reasoning,
            live_tool_calls=live_tool_calls,
            live_tokens=live_tokens,
            live_cost=live_cost,
            saw_step_usage=saw_step_usage,
            last_session_usage=last_session_usage,
            trace=trace,
            step_count=step_count,
            reconciled=reconciled,
            error=f"OpenCode transport timeout: {type(e).__name__}: {e}",
            durable=False,
        )
    except httpx.RequestError as e:
        terminal_event = await _turn_error_event(
            backend=backend,
            cfg=cfg,
            ref=ref,
            session_id=session_id,
            prompt_message_id=prompt_message_id,
            live_text=live_text,
            live_reasoning=live_reasoning,
            live_tool_calls=live_tool_calls,
            live_tokens=live_tokens,
            live_cost=live_cost,
            saw_step_usage=saw_step_usage,
            last_session_usage=last_session_usage,
            trace=trace,
            step_count=step_count,
            reconciled=reconciled,
            error=f"OpenCode transport error: {type(e).__name__}: {e}",
            durable=True,
        )
    except OpenCodeBackendError as e:
        terminal_event = await _turn_error_event(
            backend=backend,
            cfg=cfg,
            ref=ref,
            session_id=session_id,
            prompt_message_id=prompt_message_id,
            live_text=live_text,
            live_reasoning=live_reasoning,
            live_tool_calls=live_tool_calls,
            live_tokens=live_tokens,
            live_cost=live_cost,
            saw_step_usage=saw_step_usage,
            last_session_usage=last_session_usage,
            trace=trace,
            step_count=step_count,
            reconciled=reconciled,
            error=str(e),
            durable=not isinstance(e, OpenCodeTimeoutError),
        )
    except Exception as e:  # pragma: no cover - defensive fail-closed path
        logger.exception("Unexpected OpenCode backend failure")
        terminal_event = await _turn_error_event(
            backend=backend,
            cfg=cfg,
            ref=ref,
            session_id=session_id,
            prompt_message_id=prompt_message_id,
            live_text=live_text,
            live_reasoning=live_reasoning,
            live_tool_calls=live_tool_calls,
            live_tokens=live_tokens,
            live_cost=live_cost,
            saw_step_usage=saw_step_usage,
            last_session_usage=last_session_usage,
            trace=trace,
            step_count=step_count,
            reconciled=reconciled,
            error=f"{type(e).__name__}: {e}",
            durable=True,
        )
    finally:
        if cfg is not None and session_id is not None:
            await _cleanup_guarded(cfg, session_id)

    if terminal_event is not None:
        yield terminal_event


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_models(backend: Mapping[str, Any]) -> list[str]:
    """List full ``provider/model#variant`` refs from the dedicated runtime.

    Models that declare variants expose only variant refs, so callers cannot
    silently select a default variant. This call validates the V2 server,
    marker agent and restriction plugin without creating a session.
    """
    cfg = _normalize_backend(backend)
    total = FETCH_MODELS_TIMEOUT_S
    try:
        async with asyncio.timeout(total):
            async with _make_async_client(
                cfg, _httpx_timeout(total, streaming=False)
            ) as client:
                await _validate_server_info(client, cfg)
                await _validate_runtime_identity(client, cfg, CHAT_AGENT)
                catalog = await _fetch_model_catalog(client, cfg)
    except TimeoutError as e:
        raise OpenCodeTimeoutError(
            f"OpenCode model discovery timed out after {total:.1f}s"
        ) from e
    except httpx.TimeoutException as e:
        raise OpenCodeTimeoutError(
            f"OpenCode model discovery transport timeout: {type(e).__name__}: {e}"
        ) from e
    return _model_refs(catalog)


async def chat_stream(
    backend: Mapping[str, Any],
    messages: Any,
    *,
    temperature: float | None = None,
    timeout_s: float | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream one normalized chat turn.

    ``timeout_s`` (default global LLM timeout) is a total wall-clock bound for the whole
    call, matching an interactive request.  Yields
    ``{"type": "delta", "text": ...}``,
    ``{"type": "thinking"}``, and exactly one terminal event:
    ``done`` with the reconciled result, or ``error`` with any partial text.
    A failure after deltas is never reported as ``done``.
    """
    async with contextlib.aclosing(
        _run_turn(
            backend,
            messages,
            agent=CHAT_AGENT,
            temperature=temperature,
            timeout_s=timeout_s,
            hang_guard_turns=50,
        )
    ) as events:
        async for event in events:
            yield event


async def chat(
    backend: Mapping[str, Any],
    messages: Any,
    *,
    temperature: float | None = None,
    timeout_s: float | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one non-streaming chat turn and return the reconciled result.

    Caller-supplied ``tools`` are unsupported; the restricted runtime owns the
    built-in read-only websearch/webfetch surface on every turn.
    """
    if tools is not None:
        raise OpenCodeUnsupportedError(
            "native tools are not supported by OpenCode chat; use run_research"
        )
    final: dict[str, Any] | None = None
    async with contextlib.aclosing(
        chat_stream(
            backend,
            messages,
            temperature=temperature,
            timeout_s=timeout_s,
        )
    ) as events:
        async for event in events:
            if event.get("type") == "error":
                raise OpenCodeBackendError(str(event.get("error")), result=event)
            if event.get("type") == "done":
                final = event
    if final is None:
        raise OpenCodeProtocolError("OpenCode chat stream ended without done/error")
    return {key: value for key, value in final.items() if key != "type"}


async def run_research(
    backend: Mapping[str, Any],
    messages: Any,
    temperature: float | None = None,
    hang_guard_turns: int | None = None,
    *,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run a full native OpenCode research session with websearch/webfetch.

    The ``trade-research`` agent owns the native tool loop.  ``hang_guard_turns``
    is a required positive native-step bound; exceeding it interrupts the
    session and returns an error result.

    There is deliberately **no whole-run wall-clock budget** (the news design
    forbids one).  ``timeout_s`` is the idle watchdog window (default 1200 s):
    it is refreshed only by an SSE event belonging to this session, so a long
    multi-step run is not cut off while it keeps making progress.  Heartbeats
    and other sessions' events never refresh it.  Each HTTP request keeps its
    own connect/read/write timeout.

    The return shape is::

        {text, reasoning, backend, model, trace, turns, tool_calls, usage,
         session_id, error?}

    ``tool_calls`` is the reconciled list of
    ``{id, name, status, input, output, error, executed}`` entries (the
    ``newsagent`` trace audit consumes it directly).  On a protocol,
    permission, or provider failure after native steps, the adapter makes a
    short best-effort durable transcript read so ``session_id``, ``usage``,
    ``trace``, ``turns``, and ``tool_calls`` survive in the error result; if
    that read is unavailable it returns the live SSE audit.  Cancellation is
    propagated after cleanup.
    """
    final: dict[str, Any] | None = None
    try:
        guard = _validate_hang_guard(hang_guard_turns)
        effective_timeout = (
            timeout_s if timeout_s is not None else settings.llm_timeout_seconds
        )
        async with contextlib.aclosing(
            _run_turn(
                backend,
                messages,
                agent=RESEARCH_AGENT,
                temperature=temperature,
                timeout_s=effective_timeout,
                hang_guard_turns=guard,
                idle_timeout=True,
            )
        ) as events:
            async for event in events:
                if event.get("type") in ("done", "error"):
                    final = event
    except asyncio.CancelledError:
        raise
    except Exception as e:
        backend_name, model = _identity(backend, None, None)
        final = _result_event(
            "error",
            text="",
            reasoning="",
            backend_name=backend_name,
            model=model,
            tool_calls=[],
            usage=_normalize_usage(_empty_token_totals(), 0.0),
            session_id=None,
            trace=[],
            turns=0,
            error=f"{type(e).__name__}: {e}",
        )
    if final is None:
        backend_name, model = _identity(backend, None, None)
        final = _result_event(
            "error",
            text="",
            reasoning="",
            backend_name=backend_name,
            model=model,
            tool_calls=[],
            usage=_normalize_usage(_empty_token_totals(), 0.0),
            session_id=None,
            trace=[],
            turns=0,
            error="OpenCode research stream ended without a terminal event",
        )
    result = {key: value for key, value in final.items() if key != "type"}
    # Keep the existing per-call news audit shape, including result size/head.
    # Native event envelopes alone omit tool result text.
    result["trace"] = []
    for call in result["tool_calls"]:
        ok = call.get("status") == "completed"
        output = str(call.get("output") or "")
        if not ok and not output:
            output = _structured_error(call.get("error"))
        error = call.get("error") or {}
        message = error.get("message", "") if isinstance(error, dict) else str(error)
        kind = "ok" if ok else ("args" if message.startswith("Invalid tool input:") else "tool")
        name = call.get("name", "")
        result["trace"].append({
            "name": name, "arguments": call.get("input"), "ok": ok, "kind": kind,
            "result_chars": len(output), "result_head": output[:200],
            "status": call.get("status"), "provider_executed": call.get("executed"),
            **({"search_provider": call["search_provider"]} if "search_provider" in call else {}),
        })
    return result


__all__ = [
    "CHAT_AGENT",
    "DEFAULT_TIMEOUT_S",
    "OPENCODE_BASIC_USERNAME",
    "OpenCodeBackendError",
    "OpenCodeConfigError",
    "OpenCodeHangGuardError",
    "OpenCodeHTTPError",
    "OpenCodeProtocolError",
    "OpenCodeRuntimeError",
    "OpenCodeStreamError",
    "OpenCodeTimeoutError",
    "OpenCodeUnsupportedError",
    "RESEARCH_AGENT",
    "SESSION_TITLE",
    "TRADE_SENTINEL_METADATA_KEY",
    "WORKSPACE_DIRECTORY",
    "chat",
    "chat_stream",
    "fetch_models",
    "run_research",
]
