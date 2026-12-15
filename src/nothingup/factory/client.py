"""Typed Factory API client shared by the TUI, CLI, and integration tests.

Works in two identical modes:
  - **In-process** (`base_url=None`): invokes the FastAPI ASGI app directly with zero network socket.
  - **Remote HTTP** (`base_url="http://127.0.0.1:8787"` or `"https://api.nothingup.org"`): calls over HTTP.
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from typing import Any

import httpx

from nothingup.factory.server import create_app


class FactoryApiError(RuntimeError):
    """Raised when the Factory API returns a non-2xx HTTP status."""

    def __init__(self, status_code: int, message: str, payload: Any = None) -> None:
        super().__init__(f"Factory API {status_code}: {message}")
        self.status_code = status_code
        self.payload = payload


def _call_asgi(
    app: Any,
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Invoke a FastAPI ASGI application synchronously in-process without needing `httpx`."""
    query = urllib.parse.urlencode(params or {}, doseq=True).encode("utf-8")
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    raw_headers: list[tuple[bytes, bytes]] = [(b"host", b"local.nothingup")]
    if payload is not None:
        raw_headers.append((b"content-type", b"application/json"))
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query,
        "headers": raw_headers,
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 8787),
    }

    sent = False
    status_code = 500
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    async def run() -> None:
        await app(scope, receive, send)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(run())
    else:
        # If invoked from inside a running event loop (e.g. Textual worker thread/loop),
        # run the ASGI coroutine in an isolated loop on a worker thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, run()).result()

    raw = b"".join(chunks).decode("utf-8", errors="replace")
    parsed = json.loads(raw) if raw.strip() else {}
    return status_code, parsed


class FactoryClient:
    """Client for the unified `/api/factory/*` contract."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        local_mode: bool = True,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.token = token
        self.timeout = timeout
        self._headers: dict[str, str] = {}
        if token:
            self._headers["X-NothingUp-Token"] = token
        self._session: httpx.Client | None = None
        self._app: Any = None
        if self.base_url:
            self._session = httpx.Client(headers=self._headers, follow_redirects=True)
        else:
            self._app = create_app(local_mode=local_mode, api_token=token or "")

    def close(self) -> None:
        if self._session is not None:
            self._session.close()

    def __enter__(self) -> FactoryClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        headers = {**self._headers, **(extra_headers or {})}
        if self._session is not None and self.base_url is not None:
            res = self._session.request(
                method,
                f"{self.base_url}{path}",
                params=params,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            data = res.json() if res.text.strip() else {}
            status = res.status_code
        else:
            status, data = _call_asgi(
                self._app, method, path, params=params, payload=payload, headers=headers
            )
        if status >= 400:
            msg = data.get("error") or data.get("detail") or f"HTTP {status}"
            raise FactoryApiError(status, str(msg), payload=data)
        return data

    def get(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", path, params=params)

    def post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("POST", path, payload=payload or {})

    # --- High-level Factory contract methods ---

    def health(self) -> dict[str, Any]:
        return self.get("/api/health")

    def capabilities(self) -> dict[str, Any]:
        return self.get("/api/factory/capabilities")

    def hardware(self) -> dict[str, Any]:
        return self.get("/api/factory/hardware")

    def templates(self) -> dict[str, Any]:
        return self.get("/api/factory/templates")

    def ship_classes(self) -> dict[str, Any]:
        return self.get("/api/factory/ship-classes")

    def modes(self) -> dict[str, Any]:
        return self.get("/api/factory/modes")

    def schema(self) -> dict[str, Any]:
        return self.get("/api/factory/schema")

    def inspect_spec(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/factory/inspect", {"spec": spec})

    def compose_spec(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/factory/compose", payload)

    def register_spec(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/factory/register", {"spec": spec})

    def run_smoke(self, steps: int = 20) -> dict[str, Any]:
        return self.post("/api/factory/smoke", {"steps": steps})

    def plan_experiment(
        self,
        *,
        axis: str = "hull",
        ship: str = "edith-70m",
        tokens: str = "2B",
        cap_usd: float = 5.0,
        seed: int = 42,
        save: bool = False,
    ) -> dict[str, Any]:
        return self.post(
            "/api/factory/experiment/plan",
            {"axis": axis, "ship": ship, "tokens": tokens, "cap_usd": cap_usd, "seed": seed, "save": save},
        )

    def preflight_hf(self, repo_id: str) -> dict[str, Any]:
        return self.get("/api/factory/hf/preflight", params={"repo": repo_id})

    def local_hf_finetune(
        self,
        *,
        repo_id: str,
        license_tag: str,
        posture: str = "commercial",
        method: str = "lora",
        corpus_text: str = "Sample local fine-tune document.",
        modalities: list[str] | None = None,
        train_scope: str | None = None,
        multimodal_samples: list[dict[str, Any]] | None = None,
        backend: str | None = None,
        execute: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "repo_id": repo_id,
            "license_tag": license_tag,
            "posture": posture,
            "method": method,
            "corpus_text": corpus_text,
            "execute": execute,
        }
        if modalities:
            payload["modalities"] = modalities
        if train_scope:
            payload["train_scope"] = train_scope
        if multimodal_samples:
            payload["multimodal_samples"] = multimodal_samples
        if backend:
            payload["backend"] = backend
        return self.post("/api/factory/local/hf-finetune", payload)

    def list_runs(self) -> list[dict[str, Any]]:
        data = self.get("/api/factory/local/runs")
        return list(data.get("runs") or [])

    def list_pipelines(self) -> list[dict[str, Any]]:
        data = self.get("/api/factory/local/pipelines")
        return list(data.get("pipelines") or [])

    def save_pipeline_yaml(self, yaml_text: str) -> dict[str, Any]:
        return self.post("/api/factory/local/pipelines", {"yaml": yaml_text})

    def openshell_policy(self, *, model: str = "edith-70m", posture: str = "airgapped") -> dict[str, Any]:
        return self.post("/api/factory/openshell-policy", {"model": model, "posture": posture})
