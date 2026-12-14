"""Tests for httpx-based corpus HTTP helpers and zero-requests regression guard."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path

import httpx

from nothingup.corpus.sources import base


class _FakeResponse:
    def __init__(self, status_code: int = 200, chunks: list[bytes] | None = None, payload: dict | None = None):
        self.status_code = status_code
        self._chunks = chunks or [b"hello ", b"world"]
        self._payload = payload or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=httpx.Request("GET", "https://example.test"), response=httpx.Response(self.status_code))

    def iter_bytes(self, _chunk_size: int = 1024):
        yield from self._chunks

    def json(self):
        return self._payload


def test_http_get_retries_5xx_and_transport_error(monkeypatch):
    calls: list[dict] = []

    def fake_get(url, **kwargs):
        calls.append({"url": url, **kwargs})
        if len(calls) == 1:
            raise httpx.ConnectError("transient")
        if len(calls) == 2:
            return _FakeResponse(status_code=503)
        return _FakeResponse(status_code=200, payload={"ok": True})

    monkeypatch.setattr(httpx, "get", fake_get)
    base._last.clear()
    res = base.http_get("https://example.test/book", interval=0.0, retries=4)
    assert res.status_code == 200
    assert len(calls) == 3
    assert calls[0]["follow_redirects"] is True
    assert "User-Agent" in calls[0]["headers"]


def test_http_stream_to_file_writes_atomically(monkeypatch, tmp_path: Path):
    @contextmanager
    def fake_stream(method, url, **kwargs):
        assert method == "GET"
        assert kwargs["follow_redirects"] is True
        yield _FakeResponse(200, chunks=[b"abc", b"123"])

    monkeypatch.setattr(httpx, "stream", fake_stream)
    dest = tmp_path / "sub" / "archive.zip"
    out = base.http_stream_to_file("https://example.test/archive.zip", dest)
    assert out == dest
    assert dest.read_bytes() == b"abc123"
    assert not (dest.with_suffix(dest.suffix + ".part")).exists()


def test_http_corpus_source_fetch_json(monkeypatch):
    class _DemoSource(base.HttpCorpusSource):
        user_agent = "NothingUpTest/1.0"
        request_interval_s = 0.0

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(200, payload={"items": [1, 2]}))
    src = _DemoSource()
    assert src.fetch_json("https://example.test/api") == {"items": [1, 2]}


def test_no_requests_imports_in_first_party_src():
    root = Path(__file__).resolve().parents[1] / "src" / "nothingup"
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(("eval/bfcl_v4_env/", "eval/ifbench_eval/")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "requests" or alias.name.startswith("requests."):
                        offenders.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "requests" or node.module.startswith("requests.")
            ):
                offenders.append(f"{rel}:{node.lineno}")
    assert offenders == [], f"Found forbidden `requests` imports: {offenders}"
