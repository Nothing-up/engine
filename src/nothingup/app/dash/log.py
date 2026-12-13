"""Foundational structured logging for `thorp dash` and the Azure Container App (`nothingup.org`).

Zero paid services and zero external dependencies: every log record goes to `stdout` as one line, captured natively
by Azure Container Apps (`az containerapp logs show -n thorp-dash -g <rg> --follow`) with no Log Analytics workspace.

- **Format (`NOTHINGUP_LOG_FORMAT`):** `json` (NDJSON, default in `NOTHINGUP_MODE=internet`) or `text` (default locally).
  JSON keeps multi-line Python tracebacks inside one log line so container log streaming never splits them, and makes
  filtering with `jq` trivial.
- **Level (`NOTHINGUP_LOG_LEVEL`):** `DEBUG`, `INFO` (default), `WARNING`, `ERROR`, or `CRITICAL`. Changeable in Azure
  Container Apps without rebuilding the image.
- **Slow threshold (`NOTHINGUP_SLOW_MS`):** requests at or above this wall time (default `2000` ms) are logged at `WARNING`
  with `slow: true` so endpoints approaching Netlify's proxy timeout stand out.
- **Correlation (`REQUEST_ID`):** a `ContextVar` carrying each request's `X-Request-Id` into async handlers, threadpool
  workers, cache refreshes and Postgres retries, so every line from one request shares its `rid`.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode

from nothingup.app import mode

REQUEST_ID: ContextVar[str] = ContextVar("thorp_rid", default="")

_VALID_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_NOISY_LOGGERS = (
    "asyncio",
    "httpcore",
    "httpx",
    "multipart",
    "python_multipart",
    "sqlalchemy.engine",
    "urllib3",
)
_SENSITIVE_QUERY_KEYS = frozenset({
    "access_token",
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "code",
    "cookie",
    "credential",
    "key",
    "passwd",
    "password",
    "pwd",
    "refresh_token",
    "secret",
    "session",
    "sig",
    "signature",
    "token",
})
_STANDARD_RECORD_KEYS = frozenset(logging.makeLogRecord({}).__dict__.keys()) | {
    "asctime",
    "message",
    "taskName",
}

_CONFIGURED = False


def current_request_id() -> str:
    return REQUEST_ID.get()


def bind_request_id(rid: str) -> Token[str]:
    return REQUEST_ID.set(rid)


def reset_request_id(token: Token[str]) -> None:
    REQUEST_ID.reset(token)


def log_level() -> str:
    raw = (os.environ.get("NOTHINGUP_LOG_LEVEL") or "INFO").strip().upper()
    return raw if raw in _VALID_LEVELS else "INFO"


def log_format() -> str:
    raw = (os.environ.get("NOTHINGUP_LOG_FORMAT") or "").strip().lower()
    if raw in ("json", "text"):
        return raw
    return "json" if mode.is_internet() else "text"


def slow_request_ms() -> float:
    raw = (os.environ.get("NOTHINGUP_SLOW_MS") or "").strip()
    if not raw:
        return 2000.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 2000.0


def container_meta() -> dict[str, str]:
    """Azure Container Apps metadata env vars when running in Azure; empty locally."""
    out: dict[str, str] = {}
    for env_key, field in (
        ("CONTAINER_APP_NAME", "app"),
        ("CONTAINER_APP_REVISION", "revision"),
        ("CONTAINER_APP_REPLICA_NAME", "replica"),
    ):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            out[field] = val
    return out


def rss_mb() -> float | None:
    """Current resident set size in MiB (accurate `/proc/self/status` on Linux, `ru_maxrss` fallback elsewhere)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 1)
    except OSError:
        pass
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports kilobytes.
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        return round(usage / divisor, 1)
    except Exception:  # noqa: BLE001
        return None


def redact_query(raw_query: bytes | str, *, max_len: int = 512) -> str:
    """Return a query string with sensitive parameter values replaced by `REDACTED`."""
    if isinstance(raw_query, bytes):
        text = raw_query.decode("latin-1", errors="replace")
    else:
        text = raw_query
    if not text:
        return ""
    pairs: list[tuple[str, str]] = []
    for k, v in parse_qsl(text, keep_blank_values=True):
        kl = k.lower()
        if kl in _SENSITIVE_QUERY_KEYS or any(s in kl for s in ("token", "secret", "password", "passwd", "api_key")):
            pairs.append((k, "REDACTED"))
        else:
            pairs.append((k, v))
    out = urlencode(pairs, doseq=True)
    return out if len(out) <= max_len else out[:max_len] + "..."


def client_ip(scope: dict[str, Any]) -> str:
    """Best-effort client address behind Netlify / Cloudflare / Azure Container Apps ingress."""
    headers: dict[bytes, bytes] = {}
    for k, v in scope.get("headers") or ():
        kl = k.lower()
        if kl not in headers:
            headers[kl] = v
    for hdr in (b"cf-connecting-ip", b"x-nf-client-connection-ip", b"x-forwarded-for"):
        raw = headers.get(hdr)
        if raw:
            first = raw.decode("latin-1", errors="replace").split(",", 1)[0].strip()
            if first:
                return first
    client = scope.get("client")
    if isinstance(client, (list, tuple)) and client:
        return str(client[0])
    return ""


def _utc_iso(created: float) -> str:
    return datetime.fromtimestamp(created, UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int((created % 1) * 1000):03d}Z"


def _extras(record: logging.LogRecord) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in record.__dict__.items():
        if k in _STANDARD_RECORD_KEYS or k.startswith("_") or v is None:
            continue
        out[k] = v
    return out


class JsonFormatter(logging.Formatter):
    """Single-line NDJSON formatter safe for Azure Container Apps stdout streaming."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": _utc_iso(record.created),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = getattr(record, "rid", None) or REQUEST_ID.get()
        if rid:
            payload["rid"] = rid
        for k, v in _extras(record).items():
            if k not in payload:
                payload[k] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        elif record.exc_text:
            payload["exc"] = record.exc_text
        return json.dumps(payload, separators=(",", ":"), default=str)


class TextFormatter(logging.Formatter):
    """Compact human-readable formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        ts = _utc_iso(record.created)
        rid = getattr(record, "rid", None) or REQUEST_ID.get()
        rid_part = f" [{rid}]" if rid else ""
        extras = _extras(record)
        extras.pop("rid", None)
        kv = " ".join(f"{k}={v}" for k, v in extras.items())
        line = f"{ts} {record.levelname:<7} {record.name}{rid_part} {record.getMessage()}"
        if kv:
            line = f"{line} {kv}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        elif record.exc_text:
            line = f"{line}\n{record.exc_text}"
        return line


def configure(*, force: bool = False, stream: Any = None) -> dict[str, str]:
    """Configure root + uvicorn logging once per process without clobbering pytest's `caplog` handler."""
    global _CONFIGURED
    level_name = log_level()
    fmt_name = log_format()
    if _CONFIGURED and not force:
        return {"level": level_name, "format": fmt_name}

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_thorp_log_handler", False):
            root.removeHandler(existing)

    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setFormatter(JsonFormatter() if fmt_name == "json" else TextFormatter())
    handler._thorp_log_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(getattr(logging, level_name, logging.INFO))

    # Route uvicorn server/error logs through our structured handler and silence uvicorn's duplicate access logger
    # (our ASGI `_RequestLog` middleware emits one structured `http.request` record with `rid`, latency and bytes).
    uv_err = logging.getLogger("uvicorn.error")
    uv_err.handlers.clear()
    uv_err.propagate = True

    uv_root = logging.getLogger("uvicorn")
    uv_root.handlers.clear()
    uv_root.propagate = True

    uv_access = logging.getLogger("uvicorn.access")
    uv_access.handlers.clear()
    uv_access.propagate = False

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _CONFIGURED = True
    return {"level": level_name, "format": fmt_name}
