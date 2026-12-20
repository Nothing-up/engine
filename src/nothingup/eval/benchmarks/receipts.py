"""Signed per-item evaluation receipts and exact paired McNemar checkpoint diffing."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class EvalReceipt:
    """Canonical integrity-checked receipt storing aggregate metrics and per-item outcomes."""

    benchmark_key: str
    checkpoint_id: str
    checkpoint_sha256: str
    use_ema: bool
    git_sha: str
    evaluator_version: str | int
    dataset_sha256: str
    value: float
    se: float
    n: int
    of: int | None
    pilot: bool
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    items: list[dict[str, Any]] = field(default_factory=list)
    limit: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    receipt_sha256: str = ""


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_receipt_sha256(receipt: EvalReceipt) -> str:
    """Compute canonical SHA-256 digest over all receipt fields except `receipt_sha256`."""
    payload = asdict(receipt)
    payload.pop("receipt_sha256", None)
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def write_receipt(path: Path, receipt: EvalReceipt) -> str:
    """Sign and atomically write `receipt` to `path` as canonical JSON. Returns `receipt_sha256`."""
    digest = compute_receipt_sha256(receipt)
    receipt.receipt_sha256 = digest
    payload = asdict(receipt)
    data = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    try:
        part.write_text(data, encoding="utf-8")
        os.replace(part, dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    return digest


def read_receipt(path: Path, *, verify: bool = True) -> EvalReceipt:
    """Read an `EvalReceipt` from disk, optionally verifying its `receipt_sha256` digest."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid receipt format in {path}: expected JSON object")
    receipt = EvalReceipt(
        benchmark_key=str(raw["benchmark_key"]),
        checkpoint_id=str(raw["checkpoint_id"]),
        checkpoint_sha256=str(raw["checkpoint_sha256"]),
        use_ema=bool(raw["use_ema"]),
        git_sha=str(raw["git_sha"]),
        evaluator_version=raw["evaluator_version"],
        dataset_sha256=str(raw["dataset_sha256"]),
        value=float(raw["value"]),
        se=float(raw["se"]),
        n=int(raw["n"]),
        of=(int(raw["of"]) if raw.get("of") is not None else None),
        pilot=bool(raw["pilot"]),
        created_at=str(raw.get("created_at", "")),
        items=list(raw.get("items") or []),
        limit=(int(raw["limit"]) if raw.get("limit") is not None else None),
        metadata=dict(raw.get("metadata") or {}),
        receipt_sha256=str(raw.get("receipt_sha256") or ""),
    )
    if verify:
        expected = compute_receipt_sha256(receipt)
        if not receipt.receipt_sha256 or receipt.receipt_sha256 != expected:
            raise ValueError(
                f"Receipt integrity check failed for {path}: "
                f"expected {expected}, got {receipt.receipt_sha256!r}"
            )
    return receipt


def exact_mcnemar_pvalue(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant counts `(a_only, b_only)`.

    Uses pure-Python `math.comb` (zero extra dependencies) with a log-space fallback only
    if `a_only + b_only > 1000` to avoid float overflow.
    """
    n_disc = int(a_only) + int(b_only)
    if n_disc <= 0:
        return 1.0
    m = min(int(a_only), int(b_only))
    if n_disc <= 1000:
        denom = 1 << n_disc
        tail = sum(math.comb(n_disc, i) for i in range(m + 1)) / denom
    else:
        log2 = math.log(2.0)
        log_k_fact = math.lgamma(n_disc + 1)
        tail = sum(
            math.exp(log_k_fact - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) - n_disc * log2)
            for i in range(m + 1)
        )
    return min(1.0, 2.0 * tail)


def compare_receipts(
    receipt_a: EvalReceipt,
    receipt_b: EvalReceipt,
    *,
    max_ids: int = 50,
) -> dict[str, Any]:
    """Compare two receipts item-by-item using exact paired McNemar's test.

    `a_only` counts regressions (passed in A, failed in B).
    `b_only` counts improvements (failed in A, passed in B).
    """
    items_a = {str(it["id"]): bool(it["ok"]) for it in receipt_a.items if "id" in it and "ok" in it}
    items_b = {str(it["id"]): bool(it["ok"]) for it in receipt_b.items if "id" in it and "ok" in it}
    shared_ids = sorted(set(items_a) & set(items_b))

    both_pass = both_fail = a_only = b_only = 0
    regressed_ids: list[str] = []
    improved_ids: list[str] = []
    for item_id in shared_ids:
        ok_a = items_a[item_id]
        ok_b = items_b[item_id]
        if ok_a and ok_b:
            both_pass += 1
        elif not ok_a and not ok_b:
            both_fail += 1
        elif ok_a and not ok_b:
            a_only += 1
            if len(regressed_ids) < max_ids:
                regressed_ids.append(item_id)
        else:
            b_only += 1
            if len(improved_ids) < max_ids:
                improved_ids.append(item_id)

    n_paired = len(shared_ids)
    if n_paired > 0:
        acc_a = (both_pass + a_only) / n_paired
        acc_b = (both_pass + b_only) / n_paired
        delta = acc_b - acc_a
    else:
        acc_a = receipt_a.value
        acc_b = receipt_b.value
        delta = acc_b - acc_a

    return {
        "benchmark_key": receipt_a.benchmark_key,
        "checkpoint_a": receipt_a.checkpoint_id,
        "checkpoint_b": receipt_b.checkpoint_id,
        "n_paired": n_paired,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "delta": delta,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_pvalue": exact_mcnemar_pvalue(a_only, b_only),
        "regressed_ids": regressed_ids,
        "improved_ids": improved_ids,
    }
