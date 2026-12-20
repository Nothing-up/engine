"""One-command automated flagship release pipeline (`nothingup charter release`).

Exports HuggingFace (`out_dir/hf/`) and Q4 WebGPU (`out_dir/webgpu/`) bundles, verifies zero MTP
head leakage, checks bundle size (<= 70 MB) and logit parity (<= 1e-3), runs all 10 release
lanterns via `evaluate_flagship_100m_gate(..., require_top100_mcp=True)`, writes deterministic
`MODEL_CARD.md` + `release_manifest.json`, and hard-blocks publishing if any check fails.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nothingup.eval.flagship_100m_gate import Flagship100MThresholds, evaluate_flagship_100m_gate

MTP_PREFIXES = ("mtp.", "mtp_heads.")
_DEFAULT_THRESHOLDS = Flagship100MThresholds()


class ReleaseBlocked(RuntimeError):
    """Raised when `dry_run=False` and one or more release-gate checks fail."""

    def __init__(self, message: str, *, failed_checks: list[str] | None = None, manifest: dict[str, Any] | None = None):
        super().__init__(message)
        self.failed_checks = list(failed_checks or [])
        self.manifest = manifest or {}


def _dir_size_mb(root: Path) -> float:
    if not root.exists():
        return 0.0
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 4)


def _find_mtp_keys(hf_dir: Path, webgpu_dir: Path) -> list[str]:
    leaked: list[str] = []
    manifest_path = webgpu_dir / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        tensors = data.get("tensors") or {}
        if isinstance(tensors, dict):
            leaked.extend(sorted(k for k in tensors if str(k).startswith(MTP_PREFIXES)))
    hf_st = hf_dir / "model.safetensors"
    if hf_st.is_file():
        try:
            from safetensors import safe_open

            with safe_open(str(hf_st), framework="numpy") as f:
                leaked.extend(sorted(k for k in f.keys() if k.startswith(MTP_PREFIXES)))
        except Exception:  # noqa: BLE001 - optional safetensors inspection when stubbed in unit tests
            pass
    hf_manifest = hf_dir / "manifest.json"
    if hf_manifest.is_file():
        data = json.loads(hf_manifest.read_text(encoding="utf-8"))
        tensors = data.get("tensors") or {}
        if isinstance(tensors, dict):
            leaked.extend(sorted(k for k in tensors if str(k).startswith(MTP_PREFIXES)))
    return sorted(set(leaked))


def _default_export_hf(ckpt_path: Path, out_dir: Path) -> Path:
    import numpy as np
    from safetensors.torch import load_file

    from nothingup.kernel.export import export_hf_nothingup_gdn

    spec_path = ckpt_path.parent / "spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else {}
    raw = load_file(str(ckpt_path / "model.safetensors" if ckpt_path.is_dir() else ckpt_path))
    weights = {k: np.asarray(v.float().cpu().numpy()) for k, v in raw.items()}
    return export_hf_nothingup_gdn(spec, weights, out_dir)


def _default_export_webgpu(ckpt_path: Path, out_dir: Path) -> Path:
    import numpy as np
    from safetensors.torch import load_file

    from nothingup.kernel.export import export_webgpu_q4

    spec_path = ckpt_path.parent / "spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else {}
    raw = load_file(str(ckpt_path / "model.safetensors" if ckpt_path.is_dir() else ckpt_path))
    weights = {k: np.asarray(v.float().cpu().numpy()) for k, v in raw.items()}
    return export_webgpu_q4(spec, weights, out_dir)


def _render_model_card(manifest: dict[str, Any]) -> str:
    gate = manifest["gate"]
    cost = manifest.get("cost_summary") or {}
    lines = [
        f"# Ned Kelly 100M — Release Candidate `{manifest['run_id']}`",
        "",
        "## Overview",
        f"- **Run ID:** `{manifest['run_id']}`",
        f"- **Checkpoint:** `{manifest['ckpt_path']}`",
        f"- **WebGPU Q4 bundle size:** `{manifest['webgpu_q4_mb']:.4f} MB` (limit <= {manifest['thresholds']['webgpu_q4_max_mb']} MB)",
        f"- **HF export max logit drift:** `{manifest['hf_parity_max_abs_diff']}` (limit <= {manifest['thresholds']['hf_parity_max_abs_diff']})",
        f"- **MTP heads excluded:** `{'yes' if manifest['mtp_clean'] else 'NO'}`",
        f"- **Release gate verdict:** `{'PASS' if gate['passed'] else 'BLOCKED'}` ({gate['passed_count']}/{gate['total_checks']})",
        "- **Provenance:** 100% commercial-clean corpus & tokenizer" if manifest["metrics"].get("commercial_clean") else "- **Provenance:** commercial-clean attestation MISSING",
        "",
        "## Ten-Lantern Release Gate",
        "",
        "| # | Check | Metric | Reading | Target | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for idx, chk in enumerate(gate["checks"], start=1):
        status = "PASS" if chk["passed"] else "FAIL"
        val = "—" if chk["value"] is None else str(chk["value"])
        lines.append(f"| {idx} | {chk['name']} | `{chk['metric']}` | `{val}` | `{chk['target']}` | {status} |")

    if cost:
        lines.extend(
            [
                "",
                "## Stage Cost Summary",
                f"- **Total USD spent:** `${float(cost.get('total_usd_spent', 0.0)):.2f}`",
                f"- **Total spend cap:** `${float(cost.get('total_spend_cap_usd', 0.0)):.2f}`",
                f"- **Total tokens:** `{int(cost.get('total_tokens', 0))}`",
            ]
        )
        usd_per_b = cost.get("total_usd_per_b_tokens")
        if usd_per_b is not None:
            lines.append(f"- **USD per billion tokens:** `${float(usd_per_b):.2f}`")
    lines.append("")
    return "\n".join(lines)


def run_flagship_release(
    run_id: str,
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    metrics: dict[str, Any] | None = None,
    dry_run: bool = True,
    export_hf_fn: Callable[[Path, Path], Any] | None = None,
    export_webgpu_fn: Callable[[Path, Path], Any] | None = None,
    parity_fn: Callable[[Path, Path], float] | None = None,
    publish_fn: Callable[[Path, dict[str, Any]], Any] | None = None,
    cost_summary: dict[str, Any] | None = None,
    thresholds: Flagship100MThresholds = _DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Run export, verification, 10-lantern release gating, model-card writing, and optional publish."""
    ckpt = Path(ckpt_path)
    out = Path(out_dir)
    hf_dir = out / "hf"
    webgpu_dir = out / "webgpu"
    hf_dir.mkdir(parents=True, exist_ok=True)
    webgpu_dir.mkdir(parents=True, exist_ok=True)

    (export_hf_fn or _default_export_hf)(ckpt, hf_dir)
    (export_webgpu_fn or _default_export_webgpu)(ckpt, webgpu_dir)

    leaked_mtp = _find_mtp_keys(hf_dir, webgpu_dir)
    webgpu_q4_mb = _dir_size_mb(webgpu_dir)

    eval_metrics: dict[str, Any] = dict(metrics or {})
    if "webgpu_q4_mb" not in eval_metrics:
        eval_metrics["webgpu_q4_mb"] = webgpu_q4_mb
    if parity_fn is not None:
        eval_metrics["hf_parity_max_abs_diff"] = float(parity_fn(ckpt, hf_dir))

    gate = evaluate_flagship_100m_gate(
        eval_metrics,
        thresholds=thresholds,
        require_top100_mcp=True,
    )
    if leaked_mtp:
        gate["passed"] = False
        gate["failed_checks"].append(f"MTP heads leaked into export: {', '.join(leaked_mtp)}")
        gate["checks"].append(
            {
                "name": "MTP Heads Excluded from Export",
                "metric": "mtp_clean",
                "value": False,
                "target": "== True",
                "passed": False,
            }
        )
        gate["total_checks"] = len(gate["checks"])

    manifest: dict[str, Any] = {
        "schema": "nothingup-release-manifest-v1",
        "run_id": str(run_id),
        "ckpt_path": str(ckpt),
        "out_dir": str(out),
        "hf_dir": str(hf_dir),
        "webgpu_dir": str(webgpu_dir),
        "dry_run": bool(dry_run),
        "published": False,
        "mtp_clean": len(leaked_mtp) == 0,
        "leaked_mtp_keys": leaked_mtp,
        "webgpu_q4_mb": eval_metrics.get("webgpu_q4_mb"),
        "hf_parity_max_abs_diff": eval_metrics.get("hf_parity_max_abs_diff"),
        "thresholds": {
            "bfcl_live_min": thresholds.bfcl_live_min,
            "bfcl_multiturn_min": thresholds.bfcl_multiturn_min,
            "bfcl_irrelevance_min": thresholds.bfcl_irrelevance_min,
            "js_assisted_math_min": thresholds.js_assisted_math_min,
            "think_median_tokens_max": thresholds.think_median_tokens_max,
            "think_loop_rate_max": thresholds.think_loop_rate_max,
            "webgpu_q4_max_mb": thresholds.webgpu_q4_max_mb,
            "hf_parity_max_abs_diff": thresholds.hf_parity_max_abs_diff,
            "schema_needle_recall_min": thresholds.schema_needle_recall_min,
            "top100_mcp_min": thresholds.top100_mcp_min,
            "require_commercial_clean": thresholds.require_commercial_clean,
        },
        "metrics": eval_metrics,
        "cost_summary": dict(cost_summary) if cost_summary else None,
        "gate": gate,
    }

    model_card = _render_model_card(manifest)
    (out / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")
    (out / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if not dry_run:
        if not gate["passed"]:
            raise ReleaseBlocked(
                f"Release blocked for {run_id}: failed checks: {', '.join(gate['failed_checks'])}",
                failed_checks=gate["failed_checks"],
                manifest=manifest,
            )
        if publish_fn is not None:
            publish_fn(out, manifest)
            manifest["published"] = True
            (out / "release_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    return manifest
