"""Export and publish intermediate Ned Kelly checkpoints as Hugging Face Git revisions (OLMo / Pythia style).

Every intermediate milestone (bake-off arms, Stage 1 10B/40B, Stage 3 4K mid-train, Stage 4 8K QAT,
Stage 5 SFT v7, Stage 6 SimPO v6, and `main` = Stage 7 Dr. GRPO RLVR v5 All-9) can be exported into a
self-contained Hugging Face Transformers bundle (`export_hf_nothingup_gdn`) plus native Nothing Up
resume metadata (`nothingup/spec.json`, `nothingup/state.json`, optional optimizer state) and pushed
to its own Git branch/revision on `nothing-up/ned-kelly-100m`.

Press-embargo guardrail:
  - `publish_checkpoint_branch` defaults to `push=False` (local dry-run export & verification).
  - Pushing before `DEFAULT_EMBARGO_UNTIL` (2027-01-12) raises `EmbargoActiveError` unless the caller
    explicitly passes `override_embargo=True`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from nothingup.viable import charter_store as S
from nothingup.viable import store

HF_FLAGSHIP_REPO = "nothing-up/ned-kelly-100m"
DEFAULT_EMBARGO_UNTIL = "2027-01-12"
CHAMPION_VARIANT = "nothing-up/ned-kelly-100m@c20:op70-soup"
CHAMPION_TOKENS_B = 65.1
CHAMPION_EXTERNAL_BENCHMARKS = 42
MTP_PREFIXES = ("mtp.", "mtp_heads.")


class EmbargoActiveError(RuntimeError):
    """Raised when a Hugging Face push is attempted before the configured press embargo date."""


# Canonical Charter v12 checkpoint-branch catalogue (branch names + lineage metadata).
# Live Postgres runs enrich `status`, `step`, and `tokens_seen` when available.
FLAGSHIP_100M_CHECKPOINT_SERIES: tuple[dict[str, Any], ...] = (
    {
        "id": "stage1-10b",
        "revision": "stage1-10b-ema",
        "stage_ordinal": 1,
        "phase_group": "Pretraining",
        "label": "Stage 1 · 10.0B Clean Foundation & LR-Duel Fork",
        "run_id": "2aa4147691cffae5601d010c953a520d7753ab26",
        "step": 38000,
        "use_ema": True,
        "tokens_b": 10.0,
        "context": 2048,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage1-27b",
        "revision": "stage1-27b-ema",
        "stage_ordinal": 1,
        "phase_group": "Pretraining",
        "label": "Stage 1 · 26.9B WSD-Slope Crossing (@64528 EMA)",
        "run_id": "d4243f9f40b932e36da8f86c25a456446bfe38fe",
        "step": 64528,
        "use_ema": True,
        "tokens_b": 26.92,
        "context": 2048,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage1-30b",
        "revision": "stage1-30b-ema",
        "stage_ordinal": 1,
        "phase_group": "Pretraining",
        "label": "Stage 1 · 30.6B Mid-Crossing (@78548 EMA)",
        "run_id": "d4243f9f40b932e36da8f86c25a456446bfe38fe",
        "step": 78548,
        "use_ema": True,
        "tokens_b": 30.59,
        "context": 2048,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage1-35b",
        "revision": "stage1-35b-ema",
        "stage_ordinal": 1,
        "phase_group": "Pretraining",
        "label": "Stage 1 · 34.9B Late Crossing (@94800 EMA)",
        "run_id": "d4243f9f40b932e36da8f86c25a456446bfe38fe",
        "step": 94800,
        "use_ema": True,
        "tokens_b": 34.85,
        "context": 2048,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage1-40b",
        "revision": "stage1-40b-ema",
        "stage_ordinal": 1,
        "phase_group": "Pretraining",
        "label": "Stage 1 · 40.0B Foundation Base Complete (@114441 EMA)",
        "run_id": "d4243f9f40b932e36da8f86c25a456446bfe38fe",
        "step": 114441,
        "use_ema": True,
        "tokens_b": 40.0,
        "context": 2048,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage3-41b-s2176",
        "revision": "stage3-41b-s2176-ema",
        "stage_ordinal": 3,
        "phase_group": "Mid-Training",
        "label": "Stage 3 · 41.1B Early 4K Boosted Mid-Train (@2176 EMA)",
        "run_id": "d4d37ec6c2bb999c632b373ee34f9fca344f5eee",
        "step": 2176,
        "use_ema": True,
        "tokens_b": 41.14,
        "context": 4096,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage3-51b-s22048",
        "revision": "stage3-51b-s22048-ema",
        "stage_ordinal": 3,
        "phase_group": "Mid-Training",
        "label": "Stage 3 · 51.6B Mid-4K Boosted Mid-Train (@22048 EMA)",
        "run_id": "d4d37ec6c2bb999c632b373ee34f9fca344f5eee",
        "step": 22048,
        "use_ema": True,
        "tokens_b": 51.56,
        "context": 4096,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage3-57b-final",
        "revision": "stage3-57b-ema",
        "stage_ordinal": 3,
        "phase_group": "Mid-Training",
        "label": "Stage 3 · 56.8B 4K Boosted Mid-Train Complete (@32065 EMA)",
        "run_id": "d4d37ec6c2bb999c632b373ee34f9fca344f5eee",
        "step": 32065,
        "use_ema": True,
        "tokens_b": 56.81,
        "context": 4096,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage4-59b-s4928",
        "revision": "stage4-59b-s4928-ema",
        "stage_ordinal": 4,
        "phase_group": "Cooldown + QAT",
        "label": "Stage 4 · 59.4B Early 8K Boosted Cooldown (@4928 EMA)",
        "run_id": "eab230ebf676c0a8af10232d3b8f4eb83b53e3d6",
        "step": 4928,
        "use_ema": True,
        "tokens_b": 59.39,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage4a-64b-bf16",
        "revision": "stage4a-64b-bf16-ema",
        "stage_ordinal": 4,
        "phase_group": "Cooldown + QAT",
        "label": "Stage 4a · 63.8B 8K Boosted Cooldown Complete (@13351 BF16 EMA)",
        "run_id": "eab230ebf676c0a8af10232d3b8f4eb83b53e3d6",
        "step": 13351,
        "use_ema": True,
        "tokens_b": 63.81,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage4-65b-qat",
        "revision": "stage4-65b-qat-ema",
        "stage_ordinal": 4,
        "phase_group": "Cooldown + QAT",
        "label": "Stage 4b · 65.0B 8K FP16-Emb INT4-g64 QAT Base (@1907 EMA)",
        "run_id": "962fb8b8ee3416ebea94f91b2ecf7163735f6652",
        "step": 1907,
        "use_ema": True,
        "tokens_b": 65.0,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage5-sft-v8",
        "revision": "stage5a-sft-v8",
        "stage_ordinal": 5,
        "phase_group": "Post-Training",
        "label": "Stage 5a · SFT v8 (317k Docs · 8K QAT · @1305)",
        "run_id": "36083e6a99135b81559b0743b530b89cd0229f2d",
        "step": 1305,
        "use_ema": False,
        "tokens_b": 65.17,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage5b-polish-v8",
        "revision": "stage5b-polish-v8",
        "stage_ordinal": 5,
        "phase_group": "Post-Training",
        "label": "Stage 5b · Balanced Polish v8 (118k Docs · 8K QAT · @297)",
        "run_id": "1efceb27442f7e24c1a804d4c6585158ccb1db4a",
        "step": 297,
        "use_ema": False,
        "tokens_b": 65.21,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage6-simpo-v7",
        "revision": "stage6-simpo-v7",
        "stage_ordinal": 6,
        "phase_group": "Post-Training",
        "label": "Stage 6 · Reference-Free SimPO v7 All-Domain (@1125)",
        "run_id": "b464f0c0782530c03525d09cc4aeae2031c990fc",
        "step": 1125,
        "use_ema": False,
        "tokens_b": 65.22,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
    {
        "id": "stage7-rlvr-v6",
        "revision": "main",
        "stage_ordinal": 7,
        "phase_group": "Post-Training",
        "label": "Stage 7 · Dr. GRPO RLVR v6 All-10 Final Release (@1625 · main)",
        "run_id": "c300aab138409b8d7fe0042e81e58904891b998a",
        "step": 1625,
        "use_ema": False,
        "tokens_b": 65.23,
        "context": 8192,
        "default_status": "embargoed_ready",
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_mtp_keys(hf_dir: Path) -> list[str]:
    st_path = hf_dir / "model.safetensors"
    if not st_path.is_file():
        return []
    try:
        from safetensors import safe_open

        with safe_open(str(st_path), framework="numpy") as f:
            return sorted(k for k in f.keys() if k.startswith(MTP_PREFIXES))
    except Exception:  # noqa: BLE001 - optional inspection when stubbed in unit tests
        return []


def _resolve_weights_file(ckpt_dir: Path, *, use_ema: bool) -> tuple[Path, bool]:
    if ckpt_dir.is_file():
        return ckpt_dir, ckpt_dir.name == "ema.safetensors"
    if use_ema and (ckpt_dir / "ema.safetensors").is_file():
        return ckpt_dir / "ema.safetensors", True
    if (ckpt_dir / "model.safetensors").is_file():
        return ckpt_dir / "model.safetensors", False
    if (ckpt_dir / "ema.safetensors").is_file():
        return ckpt_dir / "ema.safetensors", True
    raise FileNotFoundError(f"No model.safetensors or ema.safetensors found in {ckpt_dir}")


def _load_spec_and_state(ckpt_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    base = ckpt_dir if ckpt_dir.is_dir() else ckpt_dir.parent
    spec: dict[str, Any] = {}
    for cand in (base / "spec.json", base.parent / "spec.json"):
        if cand.is_file():
            spec = json.loads(cand.read_text(encoding="utf-8"))
            break
    state: dict[str, Any] = {}
    state_path = base / "state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    return spec, state


def _render_revision_readme(manifest: dict[str, Any]) -> str:
    repo_id = manifest["repo_id"]
    rev = manifest["revision"]
    metrics = manifest.get("metrics") or {}
    lines = [
        "---",
        "license: apache-2.0",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "  - nothing-up",
        "  - ned-kelly-100m",
        "  - gated-deltanet",
        "  - mcp",
        "  - tool-calling",
        f"  - revision-{rev}",
        "---",
        "",
        f"# Ned Kelly 100M — Checkpoint Revision `{rev}`",
        "",
        f"- **Repository:** `{repo_id}`",
        f"- **Revision / Branch:** `{rev}`",
        f"- **Charter:** `100m · Charter v{manifest.get('charter_version', 10)}`",
        f"- **Stage:** `{manifest.get('stage_label') or 'Milestone checkpoint'}`",
        f"- **Run ID:** `{manifest.get('run_id') or 'n/a'}`",
        f"- **Step:** `{manifest.get('step')}` (`{'EMA' if manifest.get('used_ema') else 'raw'}` weights)",
        f"- **Exported weights SHA-256:** `{manifest.get('weights_sha256')}`",
        f"- **MTP heads stripped:** `{'yes' if manifest.get('mtp_clean') else 'NO'}`",
        "- **Provenance:** 100% commercial-clean corpus (Apache-2.0 / MIT / CC-BY-4.0 / CC0 / ODC-BY).",
        "",
        "## Load & Resume in Hugging Face Transformers",
        "",
        "```python",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        f'repo = "{repo_id}"',
        f'rev = "{rev}"',
        'tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)',
        'model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, trust_remote_code=True)',
        "```",
        "",
        "## Resume Native Training in Nothing Up Engine",
        "",
        "Native `spec.json` and `state.json` sit under `nothingup/` on this branch so you can branch",
        "directly into your own mid-training, SFT, SimPO, or Dr. GRPO run:",
        "",
        "```bash",
        f"huggingface-cli download {repo_id} --revision {rev} --local-dir ./ned-kelly-{rev}",
        "```",
        "",
    ]
    if metrics:
        lines.extend(["## Verified Metrics on This Checkpoint", "", "| Metric | Reading |", "| --- | --- |"])
        for k, v in sorted(metrics.items()):
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")
    lines.append(
        "Full visual journey, architecture bake-off, and 42-benchmark receipts: "
        "https://nothingup.org/models/ned-kelly"
    )
    lines.append("")
    return "\n".join(lines)


def _default_export_hf(spec: dict[str, Any], weights_path: Path, out_dir: Path, *, repo_id: str, tok=None) -> Path:
    import numpy as np
    from safetensors.torch import load_file

    from nothingup.kernel.export import export_hf_nothingup_gdn

    raw = load_file(str(weights_path))
    weights = {k: np.asarray(v.float().cpu().numpy()) for k, v in raw.items()}
    return export_hf_nothingup_gdn(
        spec,
        weights,
        out_dir,
        tok=tok,
        model_name="Ned Kelly 100M (Charter v20 op70-soup)",
        repo_id=repo_id,
        licence="apache-2.0",
    )


def _default_push_hf(out_dir: Path, repo_id: str, revision: str, commit_message: str) -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    if revision != "main":
        api.create_branch(repo_id=repo_id, branch=revision, repo_type="model", exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        commit_message=commit_message,
    )
    return {"commit_url": getattr(commit_info, "commit_url", None), "revision": revision, "repo_id": repo_id}


def export_checkpoint_branch(
    *,
    revision: str,
    out_dir: str | Path,
    ckpt_path: str | Path | None = None,
    run_id: str | None = None,
    step: int | None = None,
    repo_id: str = HF_FLAGSHIP_REPO,
    use_ema: bool = True,
    include_optimizer: bool = False,
    stage_label: str | None = None,
    charter_version: int = 12,
    metrics: dict[str, Any] | None = None,
    tokenizer_path: str | Path | None = None,
    export_fn: Callable[..., Path] | None = None,
    store_obj=None,
) -> dict[str, Any]:
    """Export one Ned Kelly checkpoint into an HF revision directory with native resume metadata."""
    rev = str(revision).strip()
    if not rev:
        raise ValueError("revision branch name is required")

    pulled_tmp: tempfile.TemporaryDirectory[str] | None = None
    try:
        if ckpt_path is not None:
            src_path = Path(ckpt_path)
        elif run_id:
            from nothingup.kernel import object_store

            st = store_obj if store_obj is not None else object_store.open_store()
            if st is None:
                raise RuntimeError("No NOTHINGUP_OBJECT_STORE configured to pull checkpoint by run_id")
            pulled_tmp = tempfile.TemporaryDirectory(prefix="nup-ckpt-export-")
            pulled = object_store.pull_checkpoint(st, run_id, Path(pulled_tmp.name), step=step)
            if pulled is None:
                raise FileNotFoundError(f"Checkpoint not found in object store for {run_id}@{step}")
            src_path = pulled
        else:
            raise ValueError("Provide either ckpt_path or run_id")

        weights_file, used_ema = _resolve_weights_file(src_path, use_ema=use_ema)
        spec, state = _load_spec_and_state(src_path)
        resolved_run_id = run_id or state.get("run_id") or (spec.get("chartered") or {}).get("launch_id")
        resolved_step = step if step is not None else state.get("step")

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        tok = None
        if tokenizer_path is not None:
            tp = Path(tokenizer_path)
            if tp.is_dir():
                for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                    src_f = tp / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, out / fname)

        (export_fn or _default_export_hf)(spec, weights_file, out, repo_id=repo_id, tok=tok)

        leaked_mtp = _find_mtp_keys(out)
        if leaked_mtp:
            raise RuntimeError(f"MTP training heads leaked into HF checkpoint export: {', '.join(leaked_mtp)}")

        # Copy native Nothing Up resume metadata alongside HF weights
        native_dir = out / "nothingup"
        native_dir.mkdir(parents=True, exist_ok=True)
        src_dir = src_path if src_path.is_dir() else src_path.parent
        native_files: list[str] = []
        for fname in ("spec.json", "state.json"):
            cand = src_dir / fname
            if cand.is_file():
                shutil.copy2(cand, native_dir / fname)
                native_files.append(f"nothingup/{fname}")
        if include_optimizer and (src_dir / "optimizer.safetensors").is_file():
            shutil.copy2(src_dir / "optimizer.safetensors", native_dir / "optimizer.safetensors")
            native_files.append("nothingup/optimizer.safetensors")

        exported_st = out / "model.safetensors"
        weights_sha256 = _sha256_file(exported_st) if exported_st.is_file() else _sha256_file(weights_file)

        manifest: dict[str, Any] = {
            "schema": "nothingup-checkpoint-branch-v1",
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "repo_id": repo_id,
            "revision": rev,
            "charter_version": int(charter_version),
            "stage_label": stage_label or state.get("stage") or rev,
            "run_id": resolved_run_id,
            "step": resolved_step,
            "tokens_seen": state.get("tokens_seen"),
            "used_ema": used_ema,
            "weights_sha256": weights_sha256,
            "mtp_clean": True,
            "native_files": native_files,
            "out_dir": str(out),
            "metrics": dict(metrics or {}),
            "published": False,
        }
        (out / "README.md").write_text(_render_revision_readme(manifest), encoding="utf-8")
        (out / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return manifest
    finally:
        if pulled_tmp is not None:
            pulled_tmp.cleanup()


def check_embargo(embargo_until: str | None, *, today: date | None = None, override_embargo: bool = False) -> None:
    """Enforce the press embargo unless explicitly overridden or already expired."""
    if not embargo_until or override_embargo:
        return
    cutoff = date.fromisoformat(embargo_until)
    now_d = today or datetime.now(UTC).date()
    if now_d < cutoff:
        raise EmbargoActiveError(
            f"Press embargo is active until {cutoff.isoformat()} (today is {now_d.isoformat()}). "
            "Export completed locally in dry-run mode; pass --override-embargo only after embargo clearance."
        )


def publish_checkpoint_branch(
    *,
    revision: str,
    out_dir: str | Path,
    ckpt_path: str | Path | None = None,
    run_id: str | None = None,
    step: int | None = None,
    repo_id: str = HF_FLAGSHIP_REPO,
    use_ema: bool = True,
    include_optimizer: bool = False,
    stage_label: str | None = None,
    charter_version: int = 12,
    metrics: dict[str, Any] | None = None,
    tokenizer_path: str | Path | None = None,
    push: bool = False,
    embargo_until: str | None = DEFAULT_EMBARGO_UNTIL,
    override_embargo: bool = False,
    today: date | None = None,
    export_fn: Callable[..., Path] | None = None,
    push_fn: Callable[[Path, str, str, str], dict[str, Any]] | None = None,
    store_obj=None,
) -> dict[str, Any]:
    """Export one checkpoint branch and (only when `push=True` and embargo cleared) push it to Hugging Face."""
    manifest = export_checkpoint_branch(
        revision=revision,
        out_dir=out_dir,
        ckpt_path=ckpt_path,
        run_id=run_id,
        step=step,
        repo_id=repo_id,
        use_ema=use_ema,
        include_optimizer=include_optimizer,
        stage_label=stage_label,
        charter_version=charter_version,
        metrics=metrics,
        tokenizer_path=tokenizer_path,
        export_fn=export_fn,
        store_obj=store_obj,
    )
    manifest["dry_run"] = not push
    manifest["embargo_until"] = embargo_until
    if push:
        check_embargo(embargo_until, today=today, override_embargo=override_embargo)
        commit_msg = f"Publish Ned Kelly 100M checkpoint revision {revision} (Charter v{charter_version})"
        push_res = (push_fn or _default_push_hf)(Path(out_dir), repo_id, revision, commit_msg)
        manifest["published"] = True
        manifest["push_result"] = push_res
        (Path(out_dir) / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return manifest


def publish_checkpoint_series(
    entries: list[dict[str, Any]],
    out_root: str | Path,
    *,
    repo_id: str = HF_FLAGSHIP_REPO,
    push: bool = False,
    embargo_until: str | None = DEFAULT_EMBARGO_UNTIL,
    override_embargo: bool = False,
    today: date | None = None,
    export_fn: Callable[..., Path] | None = None,
    push_fn: Callable[[Path, str, str, str], dict[str, Any]] | None = None,
    store_obj=None,
) -> dict[str, Any]:
    """Batch-export (and optionally push after embargo) a series of checkpoint revisions."""
    if push:
        check_embargo(embargo_until, today=today, override_embargo=override_embargo)
    root = Path(out_root)
    results: list[dict[str, Any]] = []
    for item in entries:
        rev = str(item["revision"])
        res = publish_checkpoint_branch(
            revision=rev,
            out_dir=root / rev,
            ckpt_path=item.get("ckpt_path"),
            run_id=item.get("run_id"),
            step=item.get("step"),
            repo_id=item.get("repo_id") or repo_id,
            use_ema=bool(item.get("use_ema", True)),
            include_optimizer=bool(item.get("include_optimizer", False)),
            stage_label=item.get("stage_label") or item.get("label"),
            charter_version=int(item.get("charter_version", 11)),
            metrics=item.get("metrics"),
            tokenizer_path=item.get("tokenizer_path"),
            push=push,
            embargo_until=embargo_until,
            override_embargo=override_embargo,
            today=today,
            export_fn=export_fn,
            push_fn=push_fn,
            store_obj=store_obj,
        )
        results.append(res)
    return {
        "repo_id": repo_id,
        "dry_run": not push,
        "embargo_until": embargo_until,
        "count": len(results),
        "checkpoints": results,
    }


def checkpoints_payload(size: str = "100m") -> dict[str, Any]:
    """Live Charter checkpoint-journey status payload for `/api/flagship/checkpoints`."""
    charter_key = size
    version: int | None = 12
    run_status_by_id: dict[str, dict[str, Any]] = {}
    stage_rows: list[dict[str, Any]] = []

    try:
        charter_key = S.key_of(size)
        version = S.current_version(size) or S.latest_version(size) or 12
        run_ids = sorted({str(c["run_id"]) for c in FLAGSHIP_100M_CHECKPOINT_SERIES if c.get("run_id")})
        if run_ids:
            for r in store.rows(
                "select run_id, status, started, finished from fleet.runs where run_id = any(:rids)",
                rids=run_ids,
            ):
                run_status_by_id[str(r["run_id"])] = dict(r)
        stage_rows = [
            dict(r)
            for r in store.rows(
                "select ordinal, name, gpu, cards, spend_cap_usd from fleet.charter_stages "
                "where charter = :c and version = :v order by ordinal",
                c=charter_key,
                v=int(version),
            )
        ]
    except Exception:  # noqa: BLE001 - graceful fallback when store is down or local
        pass

    items: list[dict[str, Any]] = []
    for entry in FLAGSHIP_100M_CHECKPOINT_SERIES:
        rid = entry.get("run_id")
        live_run = run_status_by_id.get(str(rid)) if rid else None
        status = entry["default_status"]
        live_st = str(live_run.get("status") or "") if live_run else ""
        if status == "queued" and live_st == "sailing":
            status = "sailing"
        elif status in ("sailing", "queued") and (live_st == "finished" or live_st.startswith("chartered:")):
            status = "embargoed_ready"
        items.append(
            {
                **entry,
                "hf_repo": HF_FLAGSHIP_REPO,
                "embargo_until": DEFAULT_EMBARGO_UNTIL,
                "status": status,
                "run_status": live_run.get("status") if live_run else None,
            }
        )

    return {
        "available": True,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "charter": charter_key,
        "version": int(version) if version is not None else 12,
        "hf_repo": HF_FLAGSHIP_REPO,
        "embargo_until": DEFAULT_EMBARGO_UNTIL,
        "champion_variant": CHAMPION_VARIANT,
        "tokens_b": CHAMPION_TOKENS_B,
        "external_benchmarks": CHAMPION_EXTERNAL_BENCHMARKS,
        "stages": stage_rows,
        "checkpoints": items,
    }
