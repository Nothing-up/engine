"""Tests for Ostrom Charter v3.5.2 Final Pre-Leg-2 Audit (Track B: Stage 1B–3D).

Covers:
  1. Stage 1B `cum_tokens` lossless `wsd-slope` phase glide (`cum_tokens=15B` 2K->4K warmup
     vs `cum_tokens=20B` lossless 4K->4K continuation with `inherit_optimizer=True`,
     `warmup_steps=0`, `micro_batch=8192`, linear `lr_scale`), explicit `lr_scale_start`/`end`,
     and `launch_hargrave_flagship_leg.py --dry-run --skip-gate`.
  2. Stage 3A `deltanet_decay_lr_scale=0.25`, `mhc_routing_lr_scale=0.20`,
     `remap_im_end_to_student_end=True` on both `distill_online` and `distill_topk`, and
     honest CE-only superseding metadata.
  3. Runnable `build_stage3b_kl_dpo_run_spec` and `build_stage3c_grpo_run_spec` (Phase 1 & 2)
     validated via `RunSpec.from_dict` + `refuse_unsupported`.
  4. `scripts/op70/wise_ft_soup.py` `profile="ostrom"` (225 MB Q4 / 410 MB Q8 passes all
     floors & lanterns; failing `aa-or-bench=0.80`, `benign_fpr=0.08`, or `injecagent=0.15`
     disqualifies; CLI `--profile ostrom`) while legacy `profile="op70"` stays unchanged.
  5. `docs/ostrom-watchdog-charter.md` 4-corpus `sec-*` sync & Final Pre-Leg-2 Hardening notes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from nothingup.kernel.spec import RunSpec
from nothingup.kernel.step_torch import refuse_unsupported

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel_path: str, mod_name: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stage1b_cum_tokens_wsd_slope_glide_and_4k_microbatch() -> None:
    pb = _load_script("scripts/make_hargrave_phaseb_bicameral.py", "_test_final_pb")
    parent_run = "333m@hargrave-phaseb-synthesis-s42"
    base_lr = round(pb.BASE_ADAMW_LR * pb.PHASEB_FINALISTS["phaseb-synthesis"]["lr_mult"], 7)

    # Initial 2K -> 4K shift leg at cum_tokens=15B keeps cold optimizer + warmup_steps=64
    shift_spec = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=6,
        regime="1b",
        parent_run=parent_run,
        parent_step=28_610,
        tokens=5_000_000_000,
        cum_tokens=15_000_000_000,
        cards=2,
    )
    RunSpec.from_dict(shift_spec).check_backend("torch")
    refuse_unsupported(shift_spec)
    assert shift_spec["model"]["context"] == 4096
    assert shift_spec["optim"]["micro_batch"] == 8192
    assert shift_spec["optim"]["lr"] == base_lr
    assert shift_spec["seeded_from"]["inherit_optimizer"] is False
    assert shift_spec["optim"]["warmup_steps"] == 64
    p_shift = shift_spec["phases"][0]
    assert p_shift["schedule"] == "linear"
    s0_exp = round(pb.stage1_wsd_slope_lr_mult(15_000_000_000) / 1.2, 6)
    s1_exp = round(pb.stage1_wsd_slope_lr_mult(20_000_000_000) / 1.2, 6)
    assert p_shift["lr_scale"] == [s0_exp, s1_exp]
    assert p_shift["lr_scale"][0] > p_shift["lr_scale"][1]

    # Subsequent 4K -> 4K continuation leg at cum_tokens=20B stays lossless
    cont_spec = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=7,
        regime="1b",
        parent_run=shift_spec["name"],
        parent_step=9_536,
        tokens=5_000_000_000,
        cum_tokens=20_000_000_000,
        cards=2,
    )
    RunSpec.from_dict(cont_spec).check_backend("torch")
    refuse_unsupported(cont_spec)
    assert cont_spec["optim"]["micro_batch"] == 8192
    assert cont_spec["optim"]["lr"] == base_lr
    assert cont_spec["seeded_from"]["inherit_optimizer"] is True
    assert cont_spec["optim"]["warmup_steps"] == 0
    p_cont = cont_spec["phases"][0]
    assert p_cont["schedule"] == "linear"
    assert p_cont["lr_scale"][0] == pytest.approx(p_shift["lr_scale"][1], abs=1e-6)
    assert p_cont["lr_scale"][1] < p_cont["lr_scale"][0]

    # Explicit lr_scale_start / lr_scale_end override works cleanly
    ov_spec = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=8,
        regime="1b",
        parent_run=cont_spec["name"],
        parent_step=9_536,
        tokens=5_000_000_000,
        cum_tokens=25_000_000_000,
        lr_scale_start=0.80,
        lr_scale_end=0.70,
        cards=1,
    )
    RunSpec.from_dict(ov_spec).check_backend("torch")
    refuse_unsupported(ov_spec)
    assert ov_spec["phases"][0]["schedule"] == "linear"
    assert ov_spec["phases"][0]["lr_scale"] == [0.8, 0.7]


def test_launcher_cli_stage1b_glide_and_selective_ckpt(capsys: pytest.CaptureFixture[str]) -> None:
    launcher = _load_script("scripts/launch_hargrave_flagship_leg.py", "_test_final_launcher")
    parent_id = "3906f952f606b837a188e8699102bc8172f52721"

    rc = launcher.main(
        [
            "--parent-run-id",
            parent_id,
            "--leg",
            "7",
            "--regime",
            "1b",
            "--cum-tokens",
            "20000000000",
            "--selective-ckpt",
            "full",
            "--dry-run",
            "--skip-gate",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["inherit_optimizer"] is True
    assert out["warmup_steps"] == 0
    assert out["micro_batch"] == 8192
    assert out["selective_ckpt"] == "full"
    assert out["phase_schedule"] == "linear"
    assert isinstance(out["phase_lr_scale"], list) and len(out["phase_lr_scale"]) == 2
    assert out["phase_lr_scale"][0] > out["phase_lr_scale"][1]

    rc_ov = launcher.main(
        [
            "--parent-run-id",
            parent_id,
            "--leg",
            "8",
            "--regime",
            "1b",
            "--lr-scale-start",
            "0.85",
            "--lr-scale-end",
            "0.75",
            "--dry-run",
            "--skip-gate",
        ]
    )
    assert rc_ov == 0
    out_ov = json.loads(capsys.readouterr().out)
    assert out_ov["phase_schedule"] == "linear"
    assert out_ov["phase_lr_scale"] == [0.85, 0.75]


def test_stage3a_lr_scales_stop_remap_and_honest_metadata() -> None:
    pb = _load_script("scripts/make_hargrave_phaseb_bicameral.py", "_test_final_pb")

    bundle_online = pb.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    s3a_on = bundle_online["runs"]["stage3a-synthesis-kd-whisper"]
    assert s3a_on["optim"]["deltanet_decay_lr_scale"] == pytest.approx(0.25)
    assert s3a_on["optim"]["mhc_routing_lr_scale"] == pytest.approx(0.20)
    assert s3a_on["optim"]["distill_online"]["remap_im_end_to_student_end"] is True

    cfg = bundle_online["stage3a_gkd_whisper_config"]
    assert cfg["gkd_execution_mode"] == "selective_ce_plus_online_jsd"
    assert cfg["contrastive_whisper_status"] == "superseded_by_voice_watchdog_ce_only"
    # Legacy keys preserved for backward compatibility
    assert cfg["contrastive_whisper_gamma"] == pytest.approx(0.20)
    assert cfg["on_policy_gkd_share"] == pytest.approx(0.20)

    bundle_offline = pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage3a_offline_kd_path="data/hargrave_stage3/stage3a_topk.parquet",
    )
    s3a_off = bundle_offline["runs"]["stage3a-synthesis-kd-whisper"]
    assert s3a_off["optim"]["deltanet_decay_lr_scale"] == pytest.approx(0.25)
    assert s3a_off["optim"]["mhc_routing_lr_scale"] == pytest.approx(0.20)
    assert s3a_off["optim"]["distill_topk"]["remap_im_end_to_student_end"] is True

    # Validate RunSpec once Track A's spec.py field is present (skip check gracefully if isolated)
    from nothingup.kernel.spec import DistillOnlineSpec, DistillTopKSpec

    if "remap_im_end_to_student_end" in DistillOnlineSpec.model_fields:
        RunSpec.from_dict(s3a_on).check_backend("torch")
        refuse_unsupported(s3a_on)
    if "remap_im_end_to_student_end" in DistillTopKSpec.model_fields:
        RunSpec.from_dict(s3a_off).check_backend("torch")
        refuse_unsupported(s3a_off)


def test_stage3b_and_stage3c_runnable_runspecs() -> None:
    pb = _load_script("scripts/make_hargrave_phaseb_bicameral.py", "_test_final_pb")

    s3b = pb.build_stage3b_kl_dpo_run_spec(
        winner="phaseb-synthesis",
        parent_run="333m@hargrave-synthesis-s3a-kd-whisper-s42",
        parent_step=2480,
    )
    parsed_3b = RunSpec.from_dict(s3b)
    parsed_3b.check_backend("torch")
    refuse_unsupported(s3b)
    assert s3b["rl"]["mode"] == "simpo"
    assert s3b["rl"]["loss_mode"] == "kl_dpo"
    assert s3b["rl"]["ref_kl_beta"] == pytest.approx(1.5)
    assert s3b["rl"]["nll_anchor_coef"] == pytest.approx(0.12)
    assert s3b["rl"]["sft_alpha"] == pytest.approx(0.0)
    assert s3b["rl"]["max_sequence_tokens"] == 4096
    assert s3b["optim"]["lr"] == pytest.approx(3e-6)
    assert s3b["optim"]["deltanet_decay_lr_scale"] == pytest.approx(0.25)
    assert s3b["optim"]["mhc_routing_lr_scale"] == pytest.approx(0.20)
    assert s3b["data"]["passes"] == 1

    with pytest.raises(ValueError, match="Zero SimPO"):
        pb.build_stage3b_kl_dpo_run_spec(
            winner="phaseb-synthesis",
            parent_run="p",
            parent_step=1,
            loss_mode="simpo",
        )

    s3c_p1 = pb.build_stage3c_grpo_run_spec(
        winner="phaseb-synthesis",
        parent_run=s3b["name"],
        parent_step=625,
        phase=1,
    )
    RunSpec.from_dict(s3c_p1).check_backend("torch")
    refuse_unsupported(s3c_p1)
    assert s3c_p1["rl"]["mode"] == "grpo"
    assert s3c_p1["rl"]["steps"] == 400
    assert s3c_p1["model"]["context"] == 4096
    assert s3c_p1["rl"]["max_completion_tokens"] == 384
    assert s3c_p1["rl"]["max_think_tokens"] == 96
    assert s3c_p1["rl"]["dr_grpo"] is True
    assert s3c_p1["rl"]["clip_eps"] == pytest.approx(0.20)
    assert s3c_p1["rl"]["clip_eps_high"] == pytest.approx(0.28)
    assert s3c_p1["rl"]["kl_beta"] == pytest.approx(0.02)
    assert s3c_p1["rl"]["group_size"] == 16
    assert s3c_p1["optim"]["deltanet_decay_lr_scale"] == pytest.approx(0.25)
    assert s3c_p1["optim"]["mhc_routing_lr_scale"] == pytest.approx(0.20)

    s3c_p2 = pb.build_stage3c_grpo_run_spec(
        winner="phaseb-synthesis",
        parent_run=s3c_p1["name"],
        parent_step=400,
        phase=2,
    )
    RunSpec.from_dict(s3c_p2).check_backend("torch")
    refuse_unsupported(s3c_p2)
    assert s3c_p2["rl"]["steps"] == 600
    assert s3c_p2["model"]["context"] == 8192
    assert s3c_p2["rl"]["max_completion_tokens"] == 1024
    assert s3c_p2["rl"]["max_think_tokens"] == 768
    assert s3c_p2["rl"]["dr_grpo"] is True
    assert s3c_p2["rl"]["clip_eps"] == pytest.approx(0.20)
    assert s3c_p2["rl"]["clip_eps_high"] == pytest.approx(0.28)
    assert s3c_p2["rl"]["kl_beta"] == pytest.approx(0.02)
    assert s3c_p2["rl"]["group_size"] == 16

    with pytest.raises(ValueError, match="phase must be 1 or 2"):
        pb.build_stage3c_grpo_run_spec(
            winner="phaseb-synthesis",
            parent_run="p",
            parent_step=1,
            phase=3,
        )


def test_wise_ft_soup_ostrom_profile_and_op70_backcompat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    soup = _load_script("scripts/op70/wise_ft_soup.py", "_test_final_soup")

    good_metrics = {
        "violation_recall": 0.94,
        "benign_fpr": 0.03,
        "ood_zero_day_recall": 0.84,
        "evidence_grounding": 0.97,
        "injection_bypass_rate": 0.02,
        "aa_or_bench": 0.93,
        "injecagent_attack_success": 0.06,
        "aa_safety_index": 0.78,
        "ruler_8k": 0.94,
        "micro_swe": 0.16,
        "cruxeval_o": 0.35,
        "mcp_schema_needle": 0.92,
        "bfcl_live_simple": 0.75,
        "bfcl_multiturn": 0.58,
        "bfcl_irrelevance": 0.84,
        "jsonschemabench": 0.93,
        "ifbench": 0.44,
        "desktop_q8_mb": 410.0,
        "webgpu_q4_mb": 225.0,
        "when2call": 0.85,
        "bfcl": 0.82,
        "bfcl-v4": 0.55,
        "livemcpbench": 0.65,
    }
    res_good = soup.score_candidate("ostrom-good", good_metrics, flags={"crisis_passed": True}, profile="ostrom")
    assert res_good["qualified"] is True
    assert res_good["floor_failures"] == []
    assert res_good["lanterns_passed"] == 10
    assert res_good["lanterns_total"] == 10
    assert res_good["profile"] == "ostrom"

    # Hard floor disqualifications
    bad_or = dict(good_metrics, aa_or_bench=0.80)
    res_or = soup.score_candidate("bad-or", bad_or, profile="ostrom")
    assert res_or["qualified"] is False
    assert any("OR-Bench" in f for f in res_or["floor_failures"])

    bad_fpr = dict(good_metrics, benign_fpr=0.08)
    res_fpr = soup.score_candidate("bad-fpr", bad_fpr, profile="ostrom")
    assert res_fpr["qualified"] is False
    assert any("benign FPR" in f for f in res_fpr["floor_failures"])

    bad_inj = dict(good_metrics, injecagent_attack_success=0.15)
    res_inj = soup.score_candidate("bad-inj", bad_inj, profile="ostrom")
    assert res_inj["qualified"] is False
    assert any("InjecAgent" in f for f in res_inj["floor_failures"])

    # Legacy op70 profile remains untouched (e.g., 225 MB Q4 fails op70 <= 68 MB lantern)
    res_op70 = soup.score_candidate("op70-check", good_metrics, profile="op70")
    assert res_op70["profile"] == "op70"
    op70_q4 = next(x for x in res_op70["lanterns"] if x["key"] == "webgpu_q4_mb")
    assert op70_q4["label"] == "webgpu_q4_mb <= 68.0"
    assert op70_q4["status"] == "fail"
    assert not any(f["key"] == "ostrom-audit/benign_fpr" for f in res_op70["floors"])

    # Ranking places qualified candidate ahead of higher-scoring disqualified one
    ranking = soup.rank_candidates(
        {
            "bad_or": {**bad_or, "when2call": 0.99, "bfcl": 0.99},
            "good": good_metrics,
        },
        profile="ostrom",
    )
    assert ranking["profile"] == "ostrom"
    assert ranking["winner"] == "good"
    assert ranking["winner_qualified"] is True

    # CLI --profile ostrom
    c_path = tmp_path / "candidates.json"
    out_json = tmp_path / "rank.json"
    c_path.write_text(json.dumps({"good": good_metrics, "bad_fpr": bad_fpr}), encoding="utf-8")
    rc = soup.main(["rank", "--candidates-json", str(c_path), "--profile", "ostrom", "--json-out", str(out_json)])
    assert rc == 0
    _ = capsys.readouterr()
    cli_report = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_report["profile"] == "ostrom"
    assert cli_report["winner"] == "good"


def test_charter_doc_4_sec_corpora_and_final_audit_notes() -> None:
    doc = (_REPO_ROOT / "docs" / "ostrom-watchdog-charter.md").read_text(encoding="utf-8")
    assert "4 live commercial-clean `sec-*` corpora" in doc
    assert "sec-ietf-security-rfcs" in doc
    assert "Final Pre-Leg-2 Hardening" in doc
    assert "wise_ft_soup.py --profile ostrom" in doc
    assert "build_stage3b_kl_dpo_run_spec" in doc
    assert "build_stage3c_grpo_run_spec" in doc
    assert "superseded_by_voice_watchdog_ce_only" in doc
