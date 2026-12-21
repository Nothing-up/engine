"""Canonical hashing, JSONL manifest writing, prompt deduplication, and token estimation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def sha256_file(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def est_tok(s: str) -> int:
    """Fast heuristic token count estimate matching charter pack builders."""
    txt = (s or "").strip()
    return 0 if not txt else max(len(txt.split()), int(math.ceil(len(txt) / 3.6)))


def dedup_prompts(rows: Iterable[dict[str, Any]], *, key: str = "prompt") -> list[dict[str, Any]]:
    """Return rows preserving order with duplicate stripped `key` values removed."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        pk = str(r.get(key) or "").strip()
        if pk in seen:
            continue
        seen.add(pk)
        out.append(r)
    return out


def write_jsonl_manifest(
    path: Path | str,
    rows: Iterable[dict[str, Any]],
    *,
    manifest_path: Path | str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write rows as UTF-8 JSONL and optionally emit a companion SHA-256 manifest JSON."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    meta: dict[str, Any] = {
        "path": str(out_p),
        "rows": count,
        "bytes": out_p.stat().st_size,
        "sha256": sha256_file(out_p),
    }
    if extra_meta:
        meta.update(extra_meta)
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
