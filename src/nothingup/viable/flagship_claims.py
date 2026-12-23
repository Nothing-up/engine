"""Technical claims on the flagship's page, sourced from a launch row and its live receipt (18 December 2026).

Each claim has a key the page's text carries (`data-claim="optimizer" data-value="adamw+muon"`). The value
comes from the launch row; the state says how far the run has borne it out:

- `planned`: nothing has run from this row.
- `running`: something has, and no receipt field has confirmed this claim (some have none).
- `verified`: the receipt the trainer wrote says the same.
- `disagrees`: the receipt says otherwise. The site build fails on it.

Only claims that hold for every stage of the design are listed, so one row can speak for the page.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from nothingup.viable import charter_stages as CS
from nothingup.viable import store

log = logging.getLogger(__name__)


def _text(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _part(spec: dict, block: str) -> dict:
    return spec.get(block) or {}


# key, label, the charter's value, where it is in the charter, the receipt's value, where it is in the receipt
CLAIMS = (
    ("optimizer", "Optimiser",
     lambda s: _part(s, "optim").get("name"), "charter.optim.name",
     lambda r: "adamw+muon" if r["optimizers"]["muon_tensors"] else "adamw", "receipt.optimizers.muon_tensors"),
    ("precision", "Training precision",
     lambda s: _part(s, "optim").get("precision") or "bf16", "charter.optim.precision",
     lambda r: "bf16" if "bfloat16" in r["parameter_dtypes"] else "fp32", "receipt.parameter_dtypes"),
    ("fp8", "FP8",
     lambda s: bool(_part(s, "optim").get("fp8")), "charter.optim.fp8",
     lambda r: bool(r["fp8"]["enabled"]), "receipt.fp8.enabled"),
    ("z_loss", "z-loss",
     lambda s: float(_part(s, "optim").get("z_loss") or 0.0), "charter.optim.z_loss",
     lambda r: float(r["z_loss"]), "receipt.z_loss"),
    ("layers", "Layers",
     lambda s: _part(s, "model").get("layers"), "charter.model.layers",
     lambda r: len(r["layers"]), "receipt.layers"),
    ("attention_gate", "Attention gate",
     lambda s: _part(s, "model").get("attn_gate"), "charter.model.attn_gate",
     lambda r: r["switches"]["attn_gate"], "receipt.switches.attn_gate"),
    ("qk_norm", "QK-norm",
     lambda s: bool(_part(s, "model").get("qk_norm")), "charter.model.qk_norm",
     lambda r: bool(r["switches"]["qk_norm"]), "receipt.switches.qk_norm"),
    ("value_residual", "Value residual",
     lambda s: bool(_part(s, "model").get("value_residual")), "charter.model.value_residual",
     lambda r: bool(r["switches"]["value_residual"]), "receipt.switches.value_residual"),
    ("checkpoint_minutes", "Minutes between checkpoints",
     lambda s: _part(s, "checkpoint").get("every_minutes"), "charter.checkpoint.every_minutes",
     None, None),
)  # fmt: skip


def claims_of(spec: dict, receipt: dict | None) -> list[dict]:
    """The claims one spec makes, each with the state this receipt (or none) gives it."""
    out = []
    for key, label, charter_value, source, receipt_value, receipt_source in CLAIMS:
        claim = {"key": key, "label": label, "value": _text(charter_value(spec)), "source": source}
        if receipt is None or receipt_value is None:
            claim["state"] = "planned" if receipt is None else "running"
        else:
            try:
                built = _text(receipt_value(receipt))
            except (KeyError, TypeError):  # an older or partial receipt confirms nothing
                claim["state"] = "running"
            else:
                claim["state"] = "verified" if built == claim["value"] else "disagrees"
                claim["receipt_source"] = receipt_source
        out.append(claim)
    return out


def _receipt(run_id: str) -> dict | None:
    row = store.one(
        "select text from fleet.run_artifacts where run_id=:r and kind='receipt' order by step desc, id desc limit 1",
        r=run_id,
    )
    return json.loads(row["text"]) if row and row.get("text") else None


def claims_for_launch(launch_id: str) -> dict:
    """The page's manifest for one launch row, read from Postgres."""
    row = CS.launch_row(launch_id)
    if row is None:
        raise KeyError(f"no launch row {launch_id}")
    run = store.one("select run_id from fleet.runs where launch_id=:l", l=launch_id)
    claims = claims_of(row["spec"], _receipt(run["run_id"]) if run else None)
    if run:  # training with no receipt yet (or a kind of stage that writes none) is running, not planned
        for claim in claims:
            claim["state"] = "running" if claim["state"] == "planned" else claim["state"]
    states = {c["state"] for c in claims}
    overall = next((s for s in ("disagrees", "planned", "verified") if s in states), "running")
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "launch_id": launch_id,
        "charter": f"{row['charter_key']} v{row['charter_version']} stage {row['stage']}",
        "state": overall,
        "claims": claims,
    }


def _safe_stage_summary(charter_key: str, version: int) -> list[dict]:
    try:
        rows = store.rows(
            "select * from fleet.charter_stage_summary where charter = :c and version = :v order by ordinal",
            c=charter_key,
            v=int(version),
        )
        return [dict(r) for r in rows]
    except Exception:  # noqa: BLE001 - optional summary view in older/mock stores
        try:
            rows = store.rows(
                "select ordinal, name, gpu, cards, max_usd_per_hr, spend_cap_usd "
                "from fleet.charter_stages where charter = :c and version = :v order by ordinal",
                c=charter_key,
                v=int(version),
            )
            return [dict(r) for r in rows]
        except Exception:  # noqa: BLE001
            return []


def _safe_latest_scores(run_id: str | None) -> dict[str, float | str | None]:
    if not run_id:
        return {}
    try:
        rows = store.rows(
            "select distinct on (s.benchmark_key, s.metric) s.benchmark_key, s.metric, s.value "
            "from fleet.scores s "
            "join fleet.model_variants mv on mv.variant_key = s.variant_key "
            "where mv.run_id = :r "
            "order by s.benchmark_key, s.metric, s.step desc nulls last, s.id desc",
            r=run_id,
        )
        out: dict[str, float | str | None] = {}
        for r in rows:
            metric = str(r.get("metric") or "").strip()
            if not metric:
                continue
            val = r["value"]
            bkey = str(r.get("benchmark_key") or "").strip()
            if bkey:
                out[f"{bkey}/{metric}"] = val
                norm_bk = bkey.replace("-", "_")
                if norm_bk != bkey:
                    out[f"{norm_bk}/{metric}"] = val
            out[metric] = val
        return out
    except Exception as exc:  # noqa: BLE001 - optional fleet.scores table in older/mock stores
        log.warning("failed to read latest scores for run %s: %r", run_id, exc)
        return {}


def _safe_cost_summary(charter_key: str, version: int) -> dict | None:
    try:
        return dict(CS.stage_cost_summary(charter_key, int(version)))
    except Exception:  # noqa: BLE001 - optional in older/mock stores
        return None


def _lantern_readings(scores: dict[str, float | str | None]) -> list[dict]:
    """The 10 release-gate checks (9 original + 10th: Top-100 Real MCP) with targets and live readings."""
    from nothingup.eval.flagship_100m_gate import Flagship100MThresholds

    t = Flagship100MThresholds()
    specs = (
        ("bfcl_live", "BFCL v4 Live", ">=", t.bfcl_live_min, ("bfcl_live", "bfcl-v4/bfcl_live", "bfcl_v4/live_simple", "bfcl-v4/live_simple")),
        ("bfcl_multiturn", "BFCL v4 Multi-Turn", ">=", t.bfcl_multiturn_min, ("bfcl_multiturn", "bfcl-v4/bfcl_multiturn", "bfcl_v4/multi_turn", "bfcl-v4/multi_turn")),
        ("bfcl_irrelevance", "BFCL v4 Irrelevance", ">=", t.bfcl_irrelevance_min, ("bfcl_irrelevance", "bfcl-v4/bfcl_irrelevance", "bfcl_v4/irrelevance", "bfcl-v4/irrelevance")),
        ("js_assisted_math", "JS/Math Tool Accuracy", ">=", t.js_assisted_math_min, ("js_assisted_math", "js-assisted-math/js_assisted_math", "js-assisted-math/accuracy")),
        ("think_median_tokens", "Median <think> Tokens", "<=", t.think_median_tokens_max, ("think_median_tokens", "think-budget/think_median_tokens", "think-budget/median_tokens")),
        ("think_loop_rate", "Reasoning Loop Rate", "<=", t.think_loop_rate_max, ("think_loop_rate", "think-budget/think_loop_rate", "think-budget/loop_rate")),
        ("webgpu_q4_mb", "WebGPU Q4 Size (MB)", "<=", t.webgpu_q4_max_mb, ("webgpu_q4_mb", "webgpu-q4/webgpu_q4_mb", "webgpu-q4/size_mb")),
        ("hf_parity_max_abs_diff", "HF Export Logit Drift", "<=", t.hf_parity_max_abs_diff, ("hf_parity_max_abs_diff", "hf-parity/hf_parity_max_abs_diff", "hf-parity/max_abs_diff")),
        ("schema_needle_recall", "20-Tool Schema Needle", ">=", t.schema_needle_recall_min, ("schema_needle_recall", "mcp-schema-needle/schema_needle_recall", "mcp-schema-needle/recall", "mcp_needle/recall")),
        ("top100_mcp", "Top-100 Real MCP", ">=", t.top100_mcp_min, ("top100_mcp", "top100-mcp/top100_mcp", "top100-mcp/pass_rate", "top100_mcp/pass_rate")),
    )
    lanterns: list[dict] = []
    for key, label, op, target, aliases in specs:
        val = None
        for alias in aliases:
            if alias in scores and scores[alias] is not None:
                val = scores[alias]
                break
        passed: bool | None = None
        if isinstance(val, (int, float)):
            passed = (float(val) >= target) if op == ">=" else (float(val) <= target)
        lanterns.append(
            {
                "key": key,
                "label": label,
                "op": op,
                "target": target,
                "value": val,
                "passed": passed,
            }
        )
    return lanterns


def claims_for_current_charter(size: str = "100m") -> dict:
    """Unified live claims + stage summary + latest scores payload for the current charter version."""
    from nothingup.viable import charter_store as S

    charter_key = S.key_of(size)
    version = S.current_version(size)
    if version is None:
        version = S.latest_version(size)
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    if version is None:
        return {
            "generated_at": generated_at,
            "charter": charter_key,
            "version": None,
            "launch_id": None,
            "stage": None,
            "state": "planned",
            "claims": [],
            "stages": [],
            "scores": {},
            "cost_summary": None,
            "lanterns": _lantern_readings({}),
        }

    latest_run = store.one(
        "select run_id, launch_id, charter_stage, charter_version, status from fleet.runs "
        "where charter_key = :c and charter_version = :v "
        "order by started desc nulls last, run_id desc limit 1",
        c=charter_key,
        v=int(version),
    )
    inherited_from_version: int | None = None
    if latest_run is None:
        # When a new charter version (e.g. v10) rolls forward while upstream pretraining/mid-train
        # stages ran under an earlier version (v6/v9), resolve the most recent verified run on this
        # charter so live claims and receipts stay grounded instead of reverting to `planned`.
        latest_run = store.one(
            "select run_id, launch_id, charter_stage, charter_version, status from fleet.runs "
            "where charter_key = :c and charter_version is not null and charter_version <= :v "
            "and launch_id is not null "
            "order by charter_version desc, started desc nulls last, run_id desc limit 1",
            c=charter_key,
            v=int(version),
        )
        if latest_run and latest_run.get("charter_version") is not None:
            inherited_from_version = int(latest_run["charter_version"])
    launch_id = latest_run.get("launch_id") if latest_run else None
    run_id = latest_run.get("run_id") if latest_run else None
    stage_num = latest_run.get("charter_stage") if latest_run else None
    receipt = _receipt(run_id) if run_id else None

    spec = None
    if launch_id:
        lrow = CS.launch_row(str(launch_id))
        if lrow:
            spec = lrow.get("spec")
            stage_num = stage_num if stage_num is not None else lrow.get("stage")
    if spec is None:
        stages = CS.stages(size, int(version))
        if stages:
            spec = stages[0]
            stage_num = stage_num if stage_num is not None else stages[0].get("ordinal")

    claims = claims_of(spec, receipt) if isinstance(spec, dict) else []
    if run_id:
        for claim in claims:
            if claim["state"] == "planned":
                claim["state"] = "running"
    states = {c["state"] for c in claims}
    overall = next((s for s in ("disagrees", "running", "verified", "planned") if s in states), "planned")

    stage_summary = _safe_stage_summary(charter_key, int(version))
    scores = _safe_latest_scores(run_id)
    cost_summary = _safe_cost_summary(charter_key, int(version))
    lanterns = _lantern_readings(scores)
    return {
        "generated_at": generated_at,
        "charter": f"{charter_key} v{version}" + (f" stage {stage_num}" if stage_num is not None else ""),
        "version": int(version),
        "inherited_from_version": inherited_from_version,
        "launch_id": launch_id,
        "stage": int(stage_num) if stage_num is not None else None,
        "state": overall,
        "claims": claims,
        "stages": stage_summary,
        "scores": scores,
        "cost_summary": cost_summary,
        "lanterns": lanterns,
    }


def export_claims(launch_id: str, path: str | Path) -> dict:
    manifest = claims_for_launch(launch_id)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
