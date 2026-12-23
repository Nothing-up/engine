"""Tests for intermediate Hugging Face checkpoint-branch export, embargo guard, and /api/flagship/checkpoints."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from nothingup.viable import checkpoint_publish as CP


def _fake_export(spec: dict, weights_path: Path, out_dir: Path, *, repo_id: str, tok=None) -> Path:
    del spec, repo_id, tok
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"model_type": "nothingup_gdn"}) + "\n", encoding="utf-8")
    (out_dir / "model.safetensors").write_bytes(weights_path.read_bytes())
    return out_dir


def _make_ckpt(tmp_path: Path, *, with_ema: bool = True, with_opt: bool = False) -> Path:
    ckpt = tmp_path / "step-22048"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"raw-weights-bytes")
    if with_ema:
        (ckpt / "ema.safetensors").write_bytes(b"ema-weights-bytes")
    if with_opt:
        (ckpt / "optimizer.safetensors").write_bytes(b"opt-state-bytes")
    (ckpt / "spec.json").write_text(json.dumps({"model": {"layers": 25}, "chartered": {"launch_id": "d4d37ec6"}}), encoding="utf-8")
    (ckpt / "state.json").write_text(json.dumps({"run_id": "d4d37ec6", "step": 22048, "tokens_seen": 11559501824}), encoding="utf-8")
    return ckpt


def test_export_checkpoint_branch_dry_run_selects_ema_and_writes_card(tmp_path: Path):
    ckpt = _make_ckpt(tmp_path, with_ema=True, with_opt=True)
    out = tmp_path / "out" / "stage3-51b-s22048-ema"

    res = CP.publish_checkpoint_branch(
        revision="stage3-51b-s22048-ema",
        out_dir=out,
        ckpt_path=ckpt,
        stage_label="Stage 3 · 4K Boosted Mid-Train (51.6B)",
        metrics={"when2call": 0.63, "bfcl": 0.375},
        include_optimizer=True,
        push=False,
        export_fn=_fake_export,
    )

    assert res["dry_run"] is True
    assert res["published"] is False
    assert res["used_ema"] is True
    assert res["step"] == 22048
    assert res["run_id"] == "d4d37ec6"
    assert res["repo_id"] == CP.HF_FLAGSHIP_REPO
    assert "nothingup/spec.json" in res["native_files"]
    assert "nothingup/state.json" in res["native_files"]
    assert "nothingup/optimizer.safetensors" in res["native_files"]
    assert (out / "model.safetensors").read_bytes() == b"ema-weights-bytes"
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert 'rev = "stage3-51b-s22048-ema"' in readme
    assert "Charter v12" in readme
    assert "`when2call` | `0.63`" in readme


def test_publish_checkpoint_branch_blocks_push_during_press_embargo(tmp_path: Path):
    ckpt = _make_ckpt(tmp_path)
    out = tmp_path / "out" / "stage1-40b-ema"
    pushed: list[tuple[str, str]] = []

    with pytest.raises(CP.EmbargoActiveError, match="2027-01-06"):
        CP.publish_checkpoint_branch(
            revision="stage1-40b-ema",
            out_dir=out,
            ckpt_path=ckpt,
            push=True,
            embargo_until="2027-01-06",
            today=date(2026, 12, 22),
            export_fn=_fake_export,
            push_fn=lambda d, r, rev, msg: pushed.append((r, rev)) or {"ok": True},
        )

    assert pushed == []
    # Local export still succeeded cleanly before push guard
    assert (out / "checkpoint_manifest.json").is_file()


def test_publish_checkpoint_branch_allows_push_after_embargo_or_override(tmp_path: Path):
    ckpt = _make_ckpt(tmp_path)
    out = tmp_path / "out" / "stage1-40b-ema"
    pushed: list[tuple[str, str]] = []

    res = CP.publish_checkpoint_branch(
        revision="stage1-40b-ema",
        out_dir=out,
        ckpt_path=ckpt,
        push=True,
        embargo_until="2027-01-06",
        today=date(2027, 1, 6),
        export_fn=_fake_export,
        push_fn=lambda d, r, rev, msg: pushed.append((r, rev)) or {"commit_url": "https://huggingface.co/ok"},
    )

    assert res["published"] is True
    assert res["dry_run"] is False
    assert pushed == [(CP.HF_FLAGSHIP_REPO, "stage1-40b-ema")]


def test_publish_checkpoint_series_batch_dry_run(tmp_path: Path):
    ckpt = _make_ckpt(tmp_path)
    entries = [
        {"revision": "stage1-40b-ema", "ckpt_path": str(ckpt), "stage_label": "Stage 1 40B"},
        {"revision": "stage3-51b-s22048-ema", "ckpt_path": str(ckpt), "stage_label": "Stage 3 51.6B"},
    ]
    res = CP.publish_checkpoint_series(entries, tmp_path / "series", push=False, export_fn=_fake_export)
    assert res["count"] == 2
    assert res["dry_run"] is True
    assert (tmp_path / "series" / "stage1-40b-ema" / "README.md").is_file()
    assert (tmp_path / "series" / "stage3-51b-s22048-ema" / "README.md").is_file()


def test_checkpoints_payload_lists_charter_v12_series():
    payload = CP.checkpoints_payload("100m")
    assert payload["available"] is True
    assert payload["hf_repo"] == CP.HF_FLAGSHIP_REPO
    assert payload["embargo_until"] == CP.DEFAULT_EMBARGO_UNTIL
    revs = [c["revision"] for c in payload["checkpoints"]]
    assert "stage1-10b-ema" in revs
    assert "stage1-27b-ema" in revs
    assert "stage1-35b-ema" in revs
    assert "stage1-40b-ema" in revs
    assert "stage3-51b-s22048-ema" in revs
    assert "stage4a-64b-bf16-ema" in revs
    assert "stage4-65b-qat-ema" in revs
    assert "stage5a-sft-v8" in revs
    assert "stage5b-polish-v8" in revs
    assert "stage6-simpo-v7" in revs
    assert "main" in revs
    assert len(payload["checkpoints"]) == 15
    assert all(c["status"] == "embargoed_ready" for c in payload["checkpoints"])
    assert "bakeoff-arm1-2b" not in revs
    assert "stage1-unmasked-28b-ema" not in revs
