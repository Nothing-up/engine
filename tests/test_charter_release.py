"""Tests for `charter_release.run_flagship_release` and the 10-lantern hard release gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nothingup.cli import build_parser
from nothingup.viable.charter_release import ReleaseBlocked, run_flagship_release


def _passing_metrics() -> dict[str, object]:
    return {
        "bfcl_live": 0.78,
        "bfcl_multiturn": 0.62,
        "bfcl_irrelevance": 0.85,
        "js_assisted_math": 0.82,
        "think_median_tokens": 64.0,
        "think_loop_rate": 0.01,
        "schema_needle_recall": 0.94,
        "top100_mcp": 0.81,
        "hf_parity_max_abs_diff": 2e-4,
        "commercial_clean": True,
    }


def _stub_exporters(with_mtp_leak: bool = False):
    def export_hf(_ckpt: Path, out: Path) -> Path:
        (out / "config.json").write_text("{}", encoding="utf-8")
        if with_mtp_leak:
            (out / "manifest.json").write_text(json.dumps({"tensors": {"mtp_heads.0.weight": {}}}), encoding="utf-8")
        return out

    def export_webgpu(_ckpt: Path, out: Path) -> Path:
        tensors = {"tok.weight": {"dtype": "q4_0"}}
        if with_mtp_leak:
            tensors["mtp.head.weight"] = {"dtype": "q4_0"}
        (out / "manifest.json").write_text(json.dumps({"tensors": tensors}), encoding="utf-8")
        (out / "weights.bin").write_bytes(b"\x00" * 1024)
        return out

    return export_hf, export_webgpu


def test_release_passes_all_10_lanterns_and_publishes(tmp_path: Path):
    exp_hf, exp_gpu = _stub_exporters(with_mtp_leak=False)
    published: list[tuple[Path, dict]] = []
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    out = tmp_path / "release"

    manifest = run_flagship_release(
        "ned-kelly-rc1",
        ckpt,
        out,
        metrics=_passing_metrics(),
        dry_run=False,
        export_hf_fn=exp_hf,
        export_webgpu_fn=exp_gpu,
        parity_fn=lambda _c, _h: 1.5e-4,
        publish_fn=lambda d, m: published.append((d, m)),
        cost_summary={"total_usd_spent": 42.5, "total_spend_cap_usd": 80.0, "total_tokens": 65_000_000_000, "total_usd_per_b_tokens": 0.65},
    )
    assert manifest["gate"]["passed"] is True
    assert manifest["gate"]["total_checks"] == 11  # 10 numeric/eval lanterns + commercial_clean
    assert manifest["mtp_clean"] is True
    assert manifest["published"] is True
    assert len(published) == 1
    assert (out / "MODEL_CARD.md").is_file()
    assert (out / "release_manifest.json").is_file()
    card = (out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Top-100 Real MCP Eval" in card
    assert "$42.50" in card
    assert "100% commercial-clean" in card


def test_release_blocks_when_top100_mcp_fails_or_missing(tmp_path: Path):
    exp_hf, exp_gpu = _stub_exporters(with_mtp_leak=False)
    published = False
    metrics = _passing_metrics()
    metrics.pop("top100_mcp")

    def _pub(_d: Path, _m: dict) -> None:
        nonlocal published
        published = True

    with pytest.raises(ReleaseBlocked) as exc:
        run_flagship_release(
            "ned-kelly-bad",
            tmp_path,
            tmp_path / "out",
            metrics=metrics,
            dry_run=False,
            export_hf_fn=exp_hf,
            export_webgpu_fn=exp_gpu,
            publish_fn=_pub,
        )
    assert "Top-100 Real MCP Eval" in exc.value.failed_checks
    assert published is False


def test_release_blocks_on_mtp_leak_and_dry_run_does_not_raise(tmp_path: Path):
    exp_hf, exp_gpu = _stub_exporters(with_mtp_leak=True)
    res = run_flagship_release(
        "ned-kelly-mtp",
        tmp_path,
        tmp_path / "dry",
        metrics=_passing_metrics(),
        dry_run=True,
        export_hf_fn=exp_hf,
        export_webgpu_fn=exp_gpu,
    )
    assert res["mtp_clean"] is False
    assert res["gate"]["passed"] is False
    assert any("MTP" in msg for msg in res["gate"]["failed_checks"])

    with pytest.raises(ReleaseBlocked):
        run_flagship_release(
            "ned-kelly-mtp",
            tmp_path,
            tmp_path / "pub",
            metrics=_passing_metrics(),
            dry_run=False,
            export_hf_fn=exp_hf,
            export_webgpu_fn=exp_gpu,
        )


def test_cli_parses_charter_release_subcommand():
    parser = build_parser()
    args = parser.parse_args(["charter", "release", "run-123", "--ckpt", "/tmp/c", "--out", "/tmp/o", "--publish"])
    assert args.charter_cmd == "release"
    assert args.run_id == "run-123"
    assert args.ckpt == "/tmp/c"
    assert args.out == "/tmp/o"
    assert args.publish is True
