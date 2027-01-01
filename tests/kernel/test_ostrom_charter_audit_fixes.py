"""Unit tests for Project Ostrom Charter Audit Fixes (WS-A through WS-F).

Pure-Python tests run everywhere (including torch-less Linux CI). Torch-dependent tests
call `pytest.importorskip("torch")` inside each test function so they skip cleanly without torch.
"""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nothingup.kernel import execution, pass_trial
from nothingup.kernel.spec import RunSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_audit_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# WS-A: Lossless Modular-Leg Optimizer Inheritance + Warmup Guard
# ---------------------------------------------------------------------------


def test_ws_a_continue_leg_optimizer_inheritance_and_warmup_guard() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    # Seamless 1A Leg 1 (default lr_mult, ctx=2048): inherit_optimizer=True, warmup_steps=0
    leg1 = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=1,
        regime="1a",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
        tokens=2_500_000_000,
    )
    RunSpec.from_dict(leg1).check_backend("torch")
    assert leg1["seeded_from"]["inherit_optimizer"] is True
    assert leg1["optim"]["warmup_steps"] == 0

    # Stage 1B shift -> cold optimizer + mandatory warmup_steps=64
    leg_1b = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=5,
        regime="1b",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
    )
    RunSpec.from_dict(leg_1b).check_backend("torch")
    assert leg_1b["seeded_from"]["inherit_optimizer"] is False
    assert leg_1b["optim"]["warmup_steps"] == 64

    # Explicit lr_mult override -> cold optimizer + mandatory warmup_steps=64
    leg_lr = pb.build_continue_leg_spec(
        finalist="phaseb-logos",
        leg=2,
        regime="1a",
        parent_run="333m@hargrave-phaseb-logos-s42",
        parent_step=4864,
        lr_mult=1.2,
    )
    RunSpec.from_dict(leg_lr).check_backend("torch")
    assert leg_lr["seeded_from"]["inherit_optimizer"] is False
    assert leg_lr["optim"]["warmup_steps"] == 64

    # Explicit inherit_optimizer=False override on seamless 1A -> warmup_steps=64
    leg_cold = pb.build_continue_leg_spec(
        finalist="phaseb-logos",
        leg=1,
        regime="1a",
        parent_run="333m@hargrave-phaseb-logos-s42",
        parent_step=4864,
        inherit_optimizer=False,
    )
    assert leg_cold["seeded_from"]["inherit_optimizer"] is False
    assert leg_cold["optim"]["warmup_steps"] == 64


def test_ws_a_load_seed_optimizer_exact_moments_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel import seed_parent, step_torch
    from nothingup.kernel import train_common as T

    # Build a tiny 2-layer CPU model with AdamW + Muon
    torch.manual_seed(7)
    master = {
        "tok.weight": torch.randn(16, 8, dtype=torch.float32),
        "layers.0.attn.qkv.weight": torch.randn(8, 8, dtype=torch.float32),
        "layers.1.mlp.down.weight": torch.randn(8, 8, dtype=torch.float32),
    }
    grads = {k: torch.randn_like(v) * 0.1 for k, v in master.items()}
    opt_src = step_torch.AdamW(1e-3, (0.9, 0.95), 0.1, fused=False, backend="eager")
    muon_src = step_torch.Muon(2e-3, momentum=0.95, weight_decay=0.05)
    muon_keys = {"layers.0.attn.qkv.weight", "layers.1.mlp.down.weight"}

    # Step twice to populate non-zero AdamW m/v and Muon v moments
    for _ in range(2):
        adam_g = {k: g for k, g in grads.items() if k not in muon_keys}
        muon_g = {k: g for k, g in grads.items() if k in muon_keys}
        opt_src.apply(adam_g, {k: v for k, v in master.items() if k not in muon_keys})
        muon_src.apply(muon_g, {k: v for k, v in master.items() if k in muon_keys})

    assert opt_src.step == 2 and muon_src.step == 2
    assert any(float(t.abs().sum()) > 0 for t in opt_src.m.values())
    assert any(float(t.abs().sum()) > 0 for t in opt_src.v.values())
    assert any(float(t.abs().sum()) > 0 for t in muon_src.v.values())

    # Save optimizer.safetensors into a fake checkpoint dir
    ck_root = tmp_path / "ckpt_root"
    ck_dir = ck_root / "step-4864"
    ck_dir.mkdir(parents=True)
    flat = {**opt_src.state_flat(), **muon_src.state_flat()}
    step_torch.save_flat(ck_dir / "optimizer.safetensors", flat)

    monkeypatch.setattr(seed_parent, "seed_rows", lambda *_a, **_kw: {"run_id": "src-run-123"})
    monkeypatch.setattr(T, "checkpoint_root", lambda _rid: ck_root)

    logs: list[str] = []
    opt_dst = step_torch.AdamW(1e-3, (0.9, 0.95), 0.1, fused=False, backend="eager")
    muon_dst = step_torch.Muon(2e-3, momentum=0.95, weight_decay=0.05)
    ok = step_torch.load_seed_optimizer(
        {"run": "src-run-123", "step": 4864, "inherit_optimizer": True},
        opt_dst,
        muon_dst,
        torch.device("cpu"),
        logs.append,
        use_zero1=False,
        master=master,
    )
    assert ok is True
    assert opt_dst.step == opt_src.step
    assert muon_dst.step == muon_src.step
    for k, t in opt_src.m.items():
        torch.testing.assert_close(opt_dst.m[k], t, atol=0.0, rtol=0.0)
    for k, t in opt_src.v.items():
        torch.testing.assert_close(opt_dst.v[k], t, atol=0.0, rtol=0.0)
    for k, t in muon_src.v.items():
        torch.testing.assert_close(muon_dst.v[k], t, atol=0.0, rtol=0.0)
    assert any("inherited AdamW+Muon optimizer state from step-4864" in m for m in logs)

    # Fallback: ZeRO-1 skips cleanly
    opt_z = step_torch.AdamW(1e-3, (0.9, 0.95), 0.1, fused=False, backend="eager")
    assert (
        step_torch.load_seed_optimizer(
            {"run": "src-run-123", "step": 4864, "inherit_optimizer": True},
            opt_z,
            None,
            torch.device("cpu"),
            logs.append,
            use_zero1=True,
        )
        is False
    )

    # Fallback: shape mismatch warns and returns False without corrupting optimizer
    bad_master = {**master, "tok.weight": torch.randn(32, 8)}
    opt_bad = step_torch.AdamW(1e-3, (0.9, 0.95), 0.1, fused=False, backend="eager")
    assert (
        step_torch.load_seed_optimizer(
            {"run": "src-run-123", "step": 4864, "inherit_optimizer": True},
            opt_bad,
            muon_dst,
            torch.device("cpu"),
            logs.append,
            master=bad_master,
        )
        is False
    )
    assert opt_bad.step == 0


# ---------------------------------------------------------------------------
# WS-B: Online Co-Located HF Teacher KD
# ---------------------------------------------------------------------------


def test_ws_b_flagship_stage2_uses_distill_online_spec() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    bundle = pb.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    s2 = bundle["runs"]["stage2-synthesis-8k-kd"]
    parsed = RunSpec.from_dict(s2)
    parsed.check_backend("torch")
    assert "distill_online" in s2["optim"]
    assert "distill_topk" not in s2["optim"]
    do = s2["optim"]["distill_online"]
    assert do["teacher_model"] == "allenai/Olmo-3-1025-7B"
    assert do["k"] == 64
    assert do["alpha"] == 0.65
    assert do["alpha_end"] == 0.0
    assert do["anneal_end_frac"] == 0.75
    assert do["temperature"] == 1.5
    assert do["kl_mode"] == "jsd"
    assert do["confidence_gate"] == "teacher_beats_student"
    assert do["teacher_vocab"] == 100278
    assert do["dtype"] == "bf16"

    # Optional offline override still works cleanly
    bundle_off = pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage2_offline_kd_path="az://thorp-shards/topk/custom-k32",
    )
    s2_off = bundle_off["runs"]["stage2-synthesis-8k-kd"]
    RunSpec.from_dict(s2_off).check_backend("torch")
    assert "distill_topk" in s2_off["optim"]
    assert "distill_online" not in s2_off["optim"]


def test_ws_b_online_hf_teacher_and_chunked_loss() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel import distill

    class _MockHFTeacher(torch.nn.Module):
        def __init__(self, vocab: int, width: int) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, width)
            self.head = torch.nn.Linear(width, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    torch.manual_seed(0)
    V, C, B, T, K = 64, 16, 4, 8, 8
    mock = _MockHFTeacher(V, C)
    teacher = distill.OnlineHFTeacher(mock, device=torch.device("cpu"), k=K, dtype="fp32", chunk_tokens=16)
    x = torch.randint(0, V, (B, T), dtype=torch.long)
    y = torch.randint(0, V, (B, T), dtype=torch.long)

    ids_tk, lp_tk = teacher.topk_for_batch(x)
    assert ids_tk.shape == (B, T, K)
    assert lp_tk.shape == (B, T, K)
    assert ids_tk.dtype == torch.int32
    assert lp_tk.dtype == torch.float16
    assert torch.all(lp_tk <= 1e-3)
    assert torch.all(torch.isfinite(lp_tk))

    # Chunked output matches unchunked exactly
    teacher_full = distill.OnlineHFTeacher(mock, device=torch.device("cpu"), k=K, dtype="fp32", chunk_tokens=None)
    ids_full, lp_full = teacher_full.topk_for_batch(x)
    assert torch.equal(ids_tk, ids_full)
    torch.testing.assert_close(lp_tk, lp_full, atol=0.0, rtol=0.0)

    # Integrates directly with chunked_topk_kl_ce_loss with finite non-negative loss & grads
    h = torch.randn(B, T, C, requires_grad=True)
    w = torch.randn(V, C, requires_grad=True)
    loss, ce_m, kl_m = distill.chunked_topk_kl_ce_loss(
        h, w, y, ids_tk, lp_tk, alpha=0.5, temperature=1.0, kl_mode="jsd", jsd_beta=0.5, z_loss=1e-4, chunk=8
    )
    assert torch.isfinite(loss) and float(loss.detach().item()) >= 0.0
    assert torch.isfinite(ce_m) and float(ce_m.item()) >= 0.0
    assert torch.isfinite(kl_m) and float(kl_m.item()) >= 0.0
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    teacher.close()
    assert teacher.model is None


# ---------------------------------------------------------------------------
# WS-C: Proportional-Remaining Packer + OCR Filter + BFD + Stage 1B Rebalance
# ---------------------------------------------------------------------------


def test_ws_c_proportional_remaining_packer_no_tail_collapse_and_no_dropped_docs() -> None:
    lp = _load_script("pack_hargrave_library_dolma2")

    # Stage 1B CommonsenseQA guard & Ostrom Watchdog Charter synced across packer and review gate
    assert lp.REGIME_MIXES["1b"]["web_english"] == 0.12
    assert lp.REGIME_MIXES["1b"]["math_reasoning"] == 0.18
    assert lp.REGIME_MIXES["1b"]["code_engineering"] == 0.20
    assert abs(sum(lp.REGIME_MIXES["1b"].values()) - 1.0) < 1e-9
    rg = _load_script("run_hargrave_review_gate")
    assert rg.DEFAULT_1B_MIX["web_english"] == 0.12
    assert rg.DEFAULT_1B_MIX["math_reasoning"] == 0.18
    assert rg.DEFAULT_1B_MIX["code_engineering"] == 0.20

    # _SourceReader buffers mid-batch docs without dropping any
    def _gen():
        yield ["d0", "d1", "d2"]
        yield ["d3"]

    sr = lp._SourceReader(_gen(), ocr_filter=False)
    got = [sr.next_doc() for _ in range(5)]
    assert got == ["d0", "d1", "d2", "d3", None]

    # 1 giant 50% source + 20 tiny 2.5% sources packed across 4 shards
    total_tokens = 4_000_000
    shard_tokens = 1_000_000
    source_targets: dict[str, int] = {"giant": total_tokens // 2}
    for i in range(20):
        source_targets[f"tiny_{i:02d}"] = total_tokens // 40

    def _doc_gen(sid: str):
        # Yield batches of 500-token pseudo-docs
        while True:
            yield [f"{sid} " * 20 for _ in range(32)]

    readers = {sid: lp._SourceReader(_doc_gen(sid), ocr_filter=False) for sid in source_targets}
    emitted: list[dict] = []

    def _on_shard(arr: np.ndarray, *, unique_sources: int, top_source_share: float) -> dict:
        rec = {"tokens": int(arr.size), "unique_sources": unique_sources, "top_source_share": top_source_share}
        emitted.append(rec)
        return rec

    # Each doc encodes to 1023 tokens (+1 EOS = 1024 tokens)
    collected, metas, ocr_rej = lp.pack_from_readers(
        readers=readers,
        source_targets=source_targets,
        encode_fn=lambda _t: [42] * 1023,
        total_tokens=total_tokens,
        shard_tokens=shard_tokens,
        rng=random.Random(123),
        on_shard=_on_shard,
        context_target=2048,
        eos_id=lp.DOLMA2_EOS_ID_EXPECTED,
        bfd_pack=False,
    )
    assert ocr_rej == 0
    assert len(metas) == 4
    for i, m in enumerate(metas):
        assert m["unique_sources"] == 21, f"shard {i} missing sources: {m}"
        assert abs(m["top_source_share"] - 0.50) <= 0.08, f"shard {i} skewed: {m}"
    assert sum(collected.values()) >= total_tokens - 1024


def test_ws_c_ocr_filter_and_bfd_pack() -> None:
    lp = _load_script("pack_hargrave_library_dolma2")

    clean_prose = (
        "It is a melancholy object to those who walk through this great town, "
        "or travel in the country, when they see the streets, the roads, and cabin-doors "
        "crowded with beggars of the female sex, followed by three, four, or six children."
    )
    assert lp._is_clean_historical_text(clean_prose) is True

    # Too short
    assert lp._is_clean_historical_text("Too short prose.") is False
    # Replacement char spam
    assert lp._is_clean_historical_text(clean_prose + "\ufffd" * 5) is False
    # Broken single-char OCR spacing
    broken = "t h e f a l s e p r o s e " * 15
    assert lp._is_clean_historical_text(broken) is False
    # Non-ASCII glyph noise
    noisy = ("§¶†‡¤¥£¢©®™•÷×±" * 10) + " end"
    assert lp._is_clean_historical_text(noisy) is False

    # BFD packing preserves < context docs with EOS separators
    docs = [
        "alpha " * 30,  # 20 tokens
        "beta " * 30,   # 35 tokens
        "gamma " * 30,  # 40 tokens
    ]
    lens = iter([20, 35, 40])
    readers = {"s": lp._SourceReader(iter([docs]), ocr_filter=False)}
    packed_arrays: list[np.ndarray] = []

    def _on_shard(arr: np.ndarray, *, unique_sources: int, top_source_share: float) -> dict:
        packed_arrays.append(arr)
        return {"tokens": int(arr.size), "unique_sources": unique_sources, "top_source_share": top_source_share}

    lp.pack_from_readers(
        readers=readers,
        source_targets={"s": 200},
        encode_fn=lambda _t: [7] * next(lens),
        total_tokens=200,
        shard_tokens=10_000,
        rng=random.Random(0),
        on_shard=_on_shard,
        context_target=64,
        eos_id=lp.DOLMA2_EOS_ID_EXPECTED,
        bfd_pack=True,
    )
    assert len(packed_arrays) == 1
    arr = packed_arrays[0]
    # All 3 spans (21, 36, 41) fit in 2 bins of width (context + 1) = 65 -> 130 tokens (1-to-1 MegashardStream alignment)
    assert arr.size == 130
    assert int(np.sum(arr == lp.DOLMA2_EOS_ID_EXPECTED)) >= 3


# ---------------------------------------------------------------------------
# WS-D: Kernel Throughput (ffn_only + Triton Save Ops) & Checkpoint/EMA Squeeze
# ---------------------------------------------------------------------------


def test_ws_d_pass_trial_borderline_rescue_and_continue_leg_squeeze() -> None:
    # Explicit spec_tokens=16384 eager-OOMing with choice=8192 is rescued on >=32 GB card
    results = [
        {"tokens": 8192, "ms": 100.0, "peak_gb": 22.0},
        {"tokens": 16384, "ms": None, "peak_gb": None, "why": "out of memory"},
    ]
    assert pass_trial.borderline_candidate(results, 8192, 32.0, spec_tokens=None) is None
    assert pass_trial.borderline_candidate(results, 8192, 32.0, spec_tokens=16384) == 16384
    # Capped at 2 * choice
    results_huge = [
        {"tokens": 8192, "ms": 100.0, "peak_gb": 22.0},
        {"tokens": 32768, "ms": None, "peak_gb": None, "why": "out of memory"},
    ]
    assert pass_trial.borderline_candidate(results_huge, 8192, 32.0, spec_tokens=32768) is None

    # Execution profile accepts ffn_only
    prof = execution.resolve_execution_profile({"execution": {"selective_ckpt": "ffn_only"}})
    assert prof.selective_ckpt == "ffn_only"

    # Continue-leg squeezes EMA & ckpt frequency; mHC legs retain cheap_ops + grad_overlap=off + ema_device=cpu,
    # non-mHC legs use ffn_only; Phase B legacy unchanged.
    pb = _load_script("make_hargrave_phaseb_bicameral")
    leg1 = pb.build_continue_leg_spec(
        finalist="phaseb-synthesis",
        leg=1,
        regime="1a",
        parent_run="333m@hargrave-phaseb-synthesis-s42",
        parent_step=4864,
    )
    assert "ema" not in leg1["optim"]
    assert leg1["checkpoint"]["every_minutes"] == 45
    assert leg1["execution"]["selective_ckpt"] == "cheap_ops"
    assert leg1["execution"]["grad_overlap"] == "off"
    assert leg1["execution"]["ema_device"] == "cpu"
    assert leg1["optim"]["micro_batch"] == 16384

    leg_poiesis = pb.build_continue_leg_spec(
        finalist="phaseb-poiesis",
        leg=1,
        regime="1a",
        parent_run="333m@hargrave-phaseb-poiesis-s42",
        parent_step=4864,
    )
    assert leg_poiesis["execution"]["selective_ckpt"] == "ffn_only"
    assert leg_poiesis["execution"]["grad_overlap"] == "off"
    assert leg_poiesis["execution"]["ema_device"] == "cpu"
    assert leg_poiesis["optim"]["micro_batch"] == 16384

    pb_specs = pb.build_phaseb_specs()
    assert "ema" in pb_specs["phaseb-synthesis"]["optim"]
    assert pb_specs["phaseb-synthesis"]["checkpoint"]["every_minutes"] == 15
    assert pb_specs["phaseb-synthesis"]["execution"]["selective_ckpt"] == "cheap_ops"


def test_ws_d_selective_policy_and_ffn_only_grad_parity() -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import CheckpointPolicy

    from nothingup.kernel.models import gpt_torch_ext, registry

    # Triton forward custom ops MUST_SAVE; backward ops and aten.silu PREFER_RECOMPUTE
    assert gpt_torch_ext._selective_ckpt_policy(None, "nothingup.sinkhorn_knopp_triton_fwd_state.default") == CheckpointPolicy.MUST_SAVE
    assert gpt_torch_ext._selective_ckpt_policy(None, "nothingup::causal_conv1d_triton") == CheckpointPolicy.MUST_SAVE
    assert gpt_torch_ext._selective_ckpt_policy(None, "nothingup.sinkhorn_knopp_triton_bwd_o1.default") == CheckpointPolicy.PREFER_RECOMPUTE
    assert gpt_torch_ext._selective_ckpt_policy(None, torch.ops.aten.silu.default) == CheckpointPolicy.PREFER_RECOMPUTE

    # 8-layer Synthesis (mHC + Block AttnRes) gradient parity: ffn_only vs off
    pb = _load_script("make_hargrave_phaseb_bicameral")
    sp = pb.build_phaseb_specs()["phaseb-synthesis"]
    m_cfg = dict(sp["model"])
    m_cfg["layers"] = 8
    m_cfg["width"] = 64
    m_cfg["heads"] = 4
    m_cfg["kv_heads"] = 2
    m_cfg["head_dim"] = 16
    m_cfg["context"] = 32
    m_cfg["attn_res"] = {"block": 4}
    s_layout = []
    for idx in range(8):
        ce = dict(m_cfg["layout"][idx])
        ce["head_dim"] = 16
        if "deltanet" in ce:
            ce["deltanet"] = {**ce["deltanet"], "heads": 4, "head_dim": 16}
        s_layout.append(ce)
    m_cfg["layout"] = s_layout

    torch.manual_seed(11)
    mod_off = registry.build(
        "gpt", "333m", 128, 32, "nope", backend="torch", kv_heads=2, layers=8, width=64, heads=4, **registry.hull_switches(m_cfg)
    )
    mod_ffn = registry.build(
        "gpt", "333m", 128, 32, "nope", backend="torch", kv_heads=2, layers=8, width=64, heads=4, **registry.hull_switches(m_cfg)
    )
    mod_ffn.load_state_dict(mod_off.state_dict())
    mod_off.train()
    mod_ffn.train()
    mod_off.grad_checkpoint = False
    mod_off.grad_checkpoint_mode = "off"
    mod_ffn.grad_checkpoint = False
    mod_ffn.grad_checkpoint_mode = "ffn_only"

    x = torch.randint(0, 128, (2, 12), dtype=torch.long)
    y = torch.randint(0, 128, (2, 12), dtype=torch.long)

    # Count mhc_res_step and layer-0 FFN forward calls to prove FFN recomputes while mixer/mHC runs ONCE
    mhc_calls = 0
    ffn_calls = 0
    orig_mhc = mod_ffn.layers[0].mhc_res_step

    def _wrapped_mhc(*a, **kw):
        nonlocal mhc_calls
        mhc_calls += 1
        return orig_mhc(*a, **kw)

    mod_ffn.layers[0].mhc_res_step = _wrapped_mhc  # type: ignore[method-assign]
    hook = mod_ffn.layers[0].mlp.register_forward_hook(lambda *_a: None)
    orig_ffn_fwd = mod_ffn.layers[0].mlp.forward

    def _wrapped_ffn(*a, **kw):
        nonlocal ffn_calls
        ffn_calls += 1
        return orig_ffn_fwd(*a, **kw)

    mod_ffn.layers[0].mlp.forward = _wrapped_ffn  # type: ignore[method-assign]

    lg_off = mod_off(x)
    loss_off = torch.nn.functional.cross_entropy(lg_off.reshape(-1, 128), y.reshape(-1))
    loss_off.backward()

    lg_ffn = mod_ffn(x)
    loss_ffn = torch.nn.functional.cross_entropy(lg_ffn.reshape(-1, 128), y.reshape(-1))
    loss_ffn.backward()
    hook.remove()

    assert mhc_calls == 1, f"expected mhc_res_step called once, got {mhc_calls}"
    assert ffn_calls == 2, f"expected FFN recomputed (2 forward calls), got {ffn_calls}"
    torch.testing.assert_close(lg_ffn, lg_off, atol=1e-4, rtol=1e-3)
    compared = 0
    for (n1, p1), (n2, p2) in zip(mod_off.named_parameters(), mod_ffn.named_parameters(), strict=True):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), f"grad presence mismatch on {n1}"
        if p1.grad is not None and p2.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-3, msg=f"grad mismatch on {n1}")
            compared += 1
    assert compared > 50


# ---------------------------------------------------------------------------
# WS-E: Review Gate Upgrade (domain val_bpb + Markdown formatting)
# ---------------------------------------------------------------------------


def test_ws_e_review_gate_domain_val_bpb_and_markdown(tmp_path: Path) -> None:
    rg = _load_script("run_hargrave_review_gate")

    # Pure-Python markdown formatting with domain val_bpb table
    cur = {
        "blimp": 0.78,
        "mmlu": 0.41,
        "val_bpb_web": 1.1234,
        "val_bpb_code": 0.8765,
    }
    rep = rg.evaluate_5q_gate(cur, regime="1a", tokens_b=7.55, leg_tokens_b=2.5, next_leg=2)
    md = rg.format_gate_markdown(rep)
    assert "Domain Held-Out `val_bpb`" in md
    assert "| **code** | `0.8765` |" in md
    assert "| **web** | `1.1234` |" in md

    # Torch test: compute_domain_val_bpb on 5-domain JSONL
    pytest.importorskip("torch")
    from nothingup.kernel.models import registry

    mdl = registry.build("gpt", "400k", 64, 32, "nope", backend="torch", layers=2, width=32, heads=2, head_dim=16)

    class _ByteTok:
        def encode(self, text: str) -> list[int]:
            return [b % 64 for b in text.encode("utf-8")]

    jsonl = tmp_path / "domains.jsonl"
    domains = ["web", "knowledge", "math", "code", "prose"]
    jsonl.write_text(
        "\n".join(json.dumps({"domain": d, "text": f"sample {d} domain text 1234567890"}) for d in domains) + "\n",
        encoding="utf-8",
    )
    res = rg.compute_domain_val_bpb(mdl, _ByteTok(), jsonl, max_len=32, chunk_tokens=8)
    assert set(res.keys()) == {f"val_bpb_{d}" for d in domains}
    for k, v in res.items():
        assert isinstance(v, float) and np.isfinite(v) and v > 0.0, (k, v)


# ---------------------------------------------------------------------------
# WS-F: Protect mHC Routing Geometry in Post-Training (KL-DPO & Dr. GRPO)
# ---------------------------------------------------------------------------


def test_ws_f_mhc_routing_lr_scale_in_specs_and_post_train_optimizer() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")
    bundle = pb.build_flagship_cooldown_specs(winner="phaseb-synthesis")
    assert bundle["kl_dpo_config"]["mhc_routing_lr_scale"] == 0.20
    assert bundle["grpo_config"]["mhc_routing_lr_scale"] == 0.20

    torch = pytest.importorskip("torch")
    from nothingup.kernel import grpo_loss, simpo_torch
    from nothingup.kernel.models import registry

    # Build a small mHC + KDA model with both .A_log/.dt_bias and .mhc1./.mhc2. params
    sp = pb.build_phaseb_specs()["phaseb-synthesis"]
    m_cfg = dict(sp["model"])
    m_cfg["layers"] = 4
    m_cfg["width"] = 64
    m_cfg["heads"] = 4
    m_cfg["kv_heads"] = 2
    m_cfg["head_dim"] = 16
    m_cfg["context"] = 32
    m_cfg["attn_res"] = {"block": 2}
    s_layout = []
    for idx in range(4):
        ce = dict(m_cfg["layout"][idx])
        ce["head_dim"] = 16
        if "deltanet" in ce:
            ce["deltanet"] = {**ce["deltanet"], "heads": 4, "head_dim": 16}
        s_layout.append(ce)
    m_cfg["layout"] = s_layout
    mod = registry.build(
        "gpt", "333m", 128, 32, "nope", backend="torch", kv_heads=2, layers=4, width=64, heads=4, **registry.hull_switches(m_cfg)
    )

    opt = grpo_loss.PostTrainOptimizer(
        mod,
        lr=1e-4,
        deltanet_decay_lr_scale=0.25,
        mhc_routing_lr_scale=0.20,
    )
    assert len(opt.param_groups) == 3
    by_name = {g["name"]: g for g in opt.param_groups}
    assert set(by_name.keys()) == {"base", "deltanet_decay", "mhc_routing"}
    assert by_name["base"]["lr"] == pytest.approx(1e-4)
    assert by_name["deltanet_decay"]["lr"] == pytest.approx(2.5e-5)
    assert by_name["mhc_routing"]["lr"] == pytest.approx(2.0e-5)

    # Disjoint and covers 100% of trainable params
    seen_ids: list[int] = []
    for g in opt.param_groups:
        seen_ids.extend(id(p) for p in g["params"])
    assert len(seen_ids) == len(set(seen_ids)) == len(opt.master_params)

    # Clean forward/backward/step with zero NaNs
    x = torch.randint(0, 128, (2, 8), dtype=torch.long)
    loss = mod(x).float().pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.clip_grad_norm_(1.0)
    opt.step()
    for n, p in mod.named_parameters():
        assert torch.isfinite(p).all(), f"non-finite param after step: {n}"

    # SimPOConfig + receipt carry mhc_routing_lr_scale
    scfg = simpo_torch.SimPOConfig(mhc_routing_lr_scale=0.20)
    rec = simpo_torch.build_simpo_receipt(mod, scfg, step=5, phase="test")
    assert rec["mhc_routing_lr_scale"] == 0.20


def test_ostrom_canonical_and_hargrave_legacy_aliases() -> None:
    """Both canonical 'ostrom' and legacy alias 'hargrave' validate across spec, registry, megashards & export."""
    from nothingup.kernel import export, megashards, subliminal
    from nothingup.kernel.models import registry
    from nothingup.kernel.spec import CharteredRef

    for slug in ("ostrom", "hargrave", "ned-kelly", "fred-emery"):
        ref = CharteredRef(size="333m", version=1, arm="arm0", seed=42, model=slug)
        assert ref.model == slug

    assert registry.PRESETS["ostrom-333m"] == registry.PRESETS["hargrave-333m"]
    assert registry.PRESETS["ostrom-400m"] == registry.PRESETS["hargrave-400m"]
    assert megashards.recommended_shard_tokens("ostrom-400m") == megashards.DEFAULT_SHARD_TOKENS_LARGE
    assert megashards.recommended_shard_tokens("hargrave-400m") == megashards.DEFAULT_SHARD_TOKENS_LARGE

    assert export.is_hargrave_option_a_spec is export.is_ostrom_option_a_spec
    assert export.export_webgpu_hargrave_q4 is export.export_webgpu_ostrom_q4
    assert export.DEFAULT_HARGRAVE_F16_PATTERNS == export.DEFAULT_OSTROM_F16_PATTERNS
    assert export.HARGRAVE_F32_DYNAMICS_SUFFIXES == export.OSTROM_F32_DYNAMICS_SUFFIXES

    assert subliminal.HARGRAVE_PERSONAS is subliminal.OSTROM_PERSONAS
    assert subliminal.OSTROM_PERSONAS["base"]["label"] == "Ostrom-Base"
    assert subliminal.OSTROM_PERSONAS["skeptic"]["label"] == "Ostrom-Sceptic"
    assert subliminal.OSTROM_PERSONAS["explorer"]["label"] == "Ostrom-Explorer"
    assert subliminal.OSTROM_PERSONAS["steward"]["label"] == "Ostrom-Steward"


def test_charter_v353_wave2_security_corpora_wired_and_optional() -> None:
    """Charter v3.5.3: 6 Wave-2 sec-* corpora wired into PILLAR_SOURCES, commercial-clean, and optional-if-present."""
    lp = _load_script("pack_hargrave_library_dolma2")

    wave2_code = (
        "sec-powershell-sysmon-ccby",
        "sec-linux-os-audit-docs",
        "sec-bash-lolbins-mit",
    )
    wave2_knowledge = (
        "sec-network-packets-zeek-bsd",
        "sec-supply-chain-osv-ccby",
        "sec-cisa-kev-advisories-pd",
    )
    wave2_all = (*wave2_code, *wave2_knowledge)

    for sid in wave2_code:
        assert sid in lp.PILLAR_SOURCES["code_engineering"]
        assert lp.PILLAR_SOURCES["code_engineering"][sid] == 0.0
    for sid in wave2_knowledge:
        assert sid in lp.PILLAR_SOURCES["knowledge_science"]
        assert lp.PILLAR_SOURCES["knowledge_science"][sid] == 0.0

    for pname, smap in lp.PILLAR_SOURCES.items():
        assert sum(smap.values()) == pytest.approx(1.0, abs=1e-4), pname

    all_pillar = {sid for smap in lp.PILLAR_SOURCES.values() for sid in smap}
    for sid in wave2_all:
        assert sid in lp.OPTIONAL_SECURITY_SOURCES
        assert sid in lp.VERIFIED_SOURCE_LICENCES
        ok, why = lp.validate_source_commercial(sid, lp.VERIFIED_SOURCE_LICENCES[sid])
        assert ok is True, (sid, why)

    total = 2_500_000_000
    for regime in ("1a", "1b", "2"):
        plan_present = lp.compute_source_token_plan(regime, total, available_sources=all_pillar)
        assert plan_present["licence_gate_ok"] is True
        assert sum(s["target_tokens"] for s in plan_present["sources"]) == total
        by_present = {s["source"]: s["target_tokens"] for s in plan_present["sources"]}
        for sid in wave2_all:
            assert by_present.get(sid, 0) > 0, (regime, sid)

        plan_absent = lp.compute_source_token_plan(regime, total, available_sources=all_pillar - set(wave2_all))
        assert plan_absent["licence_gate_ok"] is True
        assert sum(s["target_tokens"] for s in plan_absent["sources"]) == total
        by_absent = {s["source"] for s in plan_absent["sources"]}
        for sid in wave2_all:
            assert sid not in by_absent, (regime, sid)

    doc = (_REPO_ROOT / "docs" / "ostrom-watchdog-charter.md").read_text(encoding="utf-8")
    assert "v3.5.3" in doc
    assert "15B_1a_to_1b" in doc
    assert "stage1b_to_stage2" in doc
    assert "budgeted ceiling" in doc
    for sid in wave2_all:
        assert sid in doc

