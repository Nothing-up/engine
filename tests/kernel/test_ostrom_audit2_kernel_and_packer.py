"""Unit tests for Ostrom Audit #2 Track 1 fixes (#1A, #1B, #2, #3B, #4)."""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nothingup.kernel import megashards, step_torch, train_torch
from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch_ext import GPTExt
from nothingup.kernel.voyage_state import VoyageContext, VoyageResources, VoyageSpec

ENGINE_ROOT = Path(__file__).resolve().parents[2]


def _load_script(stem: str):
    p = ENGINE_ROOT / "scripts" / f"{stem}.py"
    name = f"_test_audit2_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    sp = importlib.util.spec_from_file_location(name, p)
    assert sp is not None and sp.loader is not None
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


def test_bfd_pack_bin_width_aligns_with_megashard_stream(tmp_path: Path) -> None:
    lp = _load_script("pack_hargrave_library_dolma2")
    eos_id = 99
    context_target = 16
    expected_width = context_target + 1

    # Three short docs with distinct marker tokens (10..15, 20..24, 30..33)
    docs = ["a" * 6, "b" * 5, "c" * 4, "d" * 10, "e" * 8]
    doc_map = {d: [10 * (i + 1) + j for j in range(len(d))] for i, d in enumerate(docs)}
    reader = lp._SourceReader(iter([docs]), ocr_filter=False)

    shards_arrs: list[np.ndarray] = []

    def _on_shard(arr: np.ndarray, *, unique_sources: int, top_source_share: float) -> dict:
        shards_arrs.append(arr)
        return {"name": f"shard-{len(shards_arrs) - 1:05d}.bin", "tokens": int(arr.size)}

    collected, metas, _ = lp.pack_from_readers(
        readers={"s0": reader},
        source_targets={"s0": 1000},
        encode_fn=lambda txt: doc_map[txt],
        encode_batch_fn=None,
        total_tokens=1000,
        shard_tokens=100_000,
        rng=random.Random(0),
        on_shard=_on_shard,
        context_target=context_target,
        eos_id=eos_id,
        bfd_pack=True,
    )
    assert collected["s0"] > 0
    assert len(metas) == 1
    packed = shards_arrs[0]
    assert packed.size > 0
    assert packed.size % expected_width == 0

    # Verify every row of width = context + 1 corresponds to a complete BFD bin (no straddled docs):
    bins = packed.reshape(-1, expected_width)
    for row in bins:
        # Either the row ends with EOS pad or is a completely filled bin ending at an EOS/chunk boundary.
        # Specifically, any trailing pad run must only consist of eos_id and never spill into row+1.
        non_eos = np.nonzero(row != eos_id)[0]
        assert non_eos.size > 0
        assert int(row[non_eos[0]]) % 10 == 0  # Every bin starts cleanly at token offset 0 of a doc!

    # Write shard + manifest and read via MegashardStream(context=context_target)
    (tmp_path / "shard-00000.bin").write_bytes(packed.astype(np.uint32).tobytes())
    manifest = {
        "version": 1,
        "dtype": "uint32",
        "vocab_size": 128,
        "eos_id": eos_id,
        "total_tokens": int(packed.size),
        "bfd_pack": True,
        "bfd_bin_width": expected_width,
        "shards": [{"name": "shard-00000.bin", "tokens": int(packed.size), "bytes": int(packed.size * 4)}],
        "books": [],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    stream = megashards.MegashardStream(
        tmp_path,
        seed=0,
        batch_tokens=context_target,
        context=context_target,
    )
    assert stream.width == expected_width
    row_toks = np.asarray(stream.batch(0).tokens, dtype=np.uint32).reshape(-1)
    assert row_toks.size == expected_width
    assert any(np.array_equal(row_toks, b.astype(np.uint32)) for b in bins)


@pytest.mark.parametrize(
    ("regime", "expected_bin_width"),
    [("1a", 2049), ("1b", 4097), ("2", 8193)],
)
def test_packer_cli_dry_run_reports_bfd_bin_width(regime: str, expected_bin_width: int) -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(ENGINE_ROOT / "scripts" / "pack_hargrave_library_dolma2.py"),
            "--leg",
            "1",
            "--regime",
            regime,
            "--tokens",
            "100000000",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(res.stdout)
    assert payload["bfd_pack"] is True
    assert payload["bfd_bin_width"] == expected_bin_width

    res_off = subprocess.run(
        [
            sys.executable,
            str(ENGINE_ROOT / "scripts" / "pack_hargrave_library_dolma2.py"),
            "--leg",
            "1",
            "--regime",
            regime,
            "--tokens",
            "100000000",
            "--no-bfd-pack",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload_off = json.loads(res_off.stdout)
    assert payload_off["bfd_pack"] is False
    assert payload_off["bfd_bin_width"] is None


def test_mask_consecutive_eos_targets_and_unpack_batch() -> None:
    eos = 99
    # Row 0: [1, 2, eos, 3, eos, eos, eos]  -> x=[1,2,eos,3,eos,eos], y=[2,eos,3,eos,eos,eos]
    # Real end-of-doc targets at positions 1 (2->eos) and 3 (3->eos) stay supervised!
    # Consecutive pad-EOS at positions 4 (eos->eos) and 5 (eos->eos) become -100!
    tokens = torch.tensor(
        [
            [1, 2, eos, 3, eos, eos, eos],
            [eos, eos, 4, 5, eos, 6, eos],
        ],
        dtype=torch.long,
    )
    x, y = tokens[:, :-1], tokens[:, 1:]
    masked = train_torch.mask_consecutive_eos_targets(x, y, eos)
    assert masked.tolist() == [
        [2, eos, 3, eos, -100, -100],
        [-100, 4, 5, eos, 6, eos],
    ]
    # eos_id=None is a no-op; eos_id=0 works properly
    assert torch.equal(train_torch.mask_consecutive_eos_targets(x, y, None), y)
    z_tok = torch.tensor([[0, 0, 5, 0, 0]], dtype=torch.long)
    assert train_torch.mask_consecutive_eos_targets(z_tok[:, :-1], z_tok[:, 1:], 0).tolist() == [
        [-100, 5, 0, -100]
    ]

    # unpack_batch: normal path (no bg_loss_mask_fn)
    sp = VoyageSpec(
        run_id="r0",
        spec={},
        total_steps=1,
        start_step=0,
        tokeniser_id="t",
        doc_eos_id=eos,
        bg_doc_eos=None,
    )
    res = VoyageResources(
        raw_model=None,
        master={},
        params={},
        opt=None,
        dev=torch.device("cpu"),
        dist_ctx=None,
        bg_loss_mask_fn=None,
    )
    vctx = VoyageContext(spec=sp, resources=res)
    ub = train_torch.unpack_batch(vctx, (object(), tokens))
    assert ub.y.tolist() == masked.tolist()
    assert ub.valid_count is None  # no unnecessary .item() sync on normal single-GPU path

    # unpack_batch: bg_loss_mask_fn path recomputes valid_count after masking eos->eos
    y_pre = y.clone()
    y_pre[0, 0] = -100  # pre-masked prompt token
    res_bg = VoyageResources(
        raw_model=None,
        master={},
        params={},
        opt=None,
        dev=torch.device("cpu"),
        dist_ctx=None,
        bg_loss_mask_fn=lambda a, b: None,
    )
    vctx_bg = VoyageContext(spec=sp, resources=res_bg)
    ub_bg = train_torch.unpack_batch(vctx_bg, (object(), x.clone(), y_pre, 11.0))
    assert ub_bg.y[0, 0].item() == -100
    assert ub_bg.y[0, 1].item() == eos
    assert ub_bg.y[0, 3].item() == eos
    assert ub_bg.y[0, 4].item() == -100
    assert ub_bg.y[0, 5].item() == -100
    assert ub_bg.y[1, 0].item() == -100
    assert ub_bg.valid_count == float((ub_bg.y != -100).sum().item()) == 8.0

    # unpack_batch: distributed non-pre-sharded path recomputes valid_count with doc_eos_id
    class _FakeDist:
        is_distributed = True

        @staticmethod
        def shard_batch(xb, yb, ctx):
            return xb[:1], yb[:1]

    res_dist = VoyageResources(
        raw_model=None,
        master={},
        params={},
        opt=None,
        dev=torch.device("cpu"),
        dist_ctx=SimpleNamespace(is_distributed=True),
        bg_loss_mask_fn=None,
        distributed_mod=_FakeDist,
    )
    vctx_dist = VoyageContext(spec=sp, resources=res_dist)
    ub_dist = train_torch.unpack_batch(vctx_dist, (object(), tokens))
    assert ub_dist.y.tolist() == [masked[0].tolist()]
    assert ub_dist.valid_count == 4.0


def test_train_torch_passes_student_tokenizer_to_online_teacher() -> None:
    src = (ENGINE_ROOT / "src" / "nothingup" / "kernel" / "train_torch.py").read_text(encoding="utf-8")
    assert "student_tokenizer=tok" in src
    assert "distill.OnlineHFTeacher" in src


def test_adamw_weight_decay_on_real_ostrom_synthesis_and_parity() -> None:
    bicam = _load_script("make_hargrave_phaseb_bicameral")
    cfg_dict = copy.deepcopy(bicam.build_option_a_model_cfg("phaseb-synthesis"))
    ext = components.ext_switches(
        {
            **cfg_dict,
            "width": 64,
            "heads": 4,
            "kv_heads": 2,
            "head_dim": 16,
            "mtp": 1,
        }
    )
    cfg = SimpleNamespace(
        vocab=128,
        context=32,
        layers=cfg_dict["layers"],
        width=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        norm=cfg_dict.get("norm", "rmsnorm"),
        positions=cfg_dict.get("positions", "nope"),
        feed_forward=cfg_dict.get("feed_forward", "swiglu"),
        qk_norm=cfg_dict.get("qk_norm", True),
        value_residual=cfg_dict.get("value_residual", False),
        loop=1,
        ext=components.encode(ext),
    )
    model = GPTExt(cfg)
    default_wd = 0.10

    should_decay = {
        "tok.weight",
        "a_proj.weight",
        "b_proj.weight",
        "w_proj.weight",
        "proj.weight",
        "conv_w",
        "gate.weight",
        "up.weight",
        "down.weight",
        "qkv.weight",
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "z_proj.weight",
        "out_proj.weight",
        "gate_proj.weight",
        "forget_proj.weight",
    }
    saw_b_res = False
    saw_mtp_proj = False
    saw_conv_w = False
    for name, p in model.named_parameters():
        wd_with_ndim = step_torch.adamw_weight_decay(name, default_wd, ndim=p.ndim)
        wd_no_ndim = step_torch.adamw_weight_decay(name, default_wd)
        if name.endswith(".b_res"):
            saw_b_res = True
            assert p.ndim == 2 and tuple(p.shape) == (4, 4)
            assert wd_with_ndim == 0.0
            assert wd_no_ndim == 0.0
            continue
        if name.startswith("mtp_heads.") and name.endswith(".proj.weight"):
            saw_mtp_proj = True
            assert wd_with_ndim == default_wd
            assert wd_no_ndim == default_wd
            continue
        if name.endswith(".conv_w"):
            saw_conv_w = True
            assert p.ndim == 3
            assert wd_with_ndim == default_wd
            assert wd_no_ndim == default_wd
            continue
        if p.ndim < 2:
            assert wd_with_ndim == 0.0, f"expected 0.0 WD on 0D/1D param {name} (ndim={p.ndim})"
            assert wd_no_ndim == 0.0, f"expected 0.0 WD by name on {name}"
        else:
            leaf = ".".join(name.split(".")[-2:]) if "." in name else name
            assert leaf in should_decay or name.endswith(".proj.weight"), f"unexpected 2D param {name}"
            assert wd_with_ndim == default_wd, f"expected {default_wd} WD on {name}"
            assert wd_no_ndim == default_wd, f"expected {default_wd} WD by name on {name}"

    assert saw_b_res and saw_mtp_proj and saw_conv_w
    # Also verify FoX forget_proj weight vs bias explicitly
    assert step_torch.adamw_weight_decay("layers.3.attn.forget_proj.weight", default_wd, ndim=2) == default_wd
    assert step_torch.adamw_weight_decay("layers.3.attn.forget_proj.bias", default_wd, ndim=1) == 0.0
    assert step_torch.adamw_weight_decay("forget_proj.bias", default_wd) == 0.0

    # Eager vs _apply_fused vs fused(foreach) numerical parity + zero decay on non-decay keys + lossless state_flat
    torch.manual_seed(7)
    base_params = {
        "tok.weight": torch.randn(16, 8, dtype=torch.float32),
        "layers.0.mhc1.b_res": torch.randn(4, 4, dtype=torch.float32),
        "layers.0.delta.A_log": torch.randn(8, dtype=torch.float32),
        "layers.3.attn.forget_proj.bias": torch.full((4,), 8.68, dtype=torch.float32),
        "layers.0.ln1.weight": torch.ones(8, dtype=torch.float32),
    }
    grads_zero = {k: torch.zeros_like(v) for k, v in base_params.items()}
    grads_rand = {k: torch.randn_like(v) for k, v in base_params.items()}

    m_eager = {k: v.clone() for k, v in base_params.items()}
    m_foreach = {k: v.clone() for k, v in base_params.items()}
    m_fused = {k: v.clone() for k, v in base_params.items()}
    opt_eager = step_torch.AdamW(1e-2, (0.9, 0.95), default_wd, fused=False)
    opt_foreach = step_torch.AdamW(1e-2, (0.9, 0.95), default_wd, fused=False)
    opt_fused = step_torch.AdamW(1e-2, (0.9, 0.95), default_wd, fused=True, backend="auto")

    # Step 1: zero grads -> only tok.weight decays!
    opt_eager.apply(grads_zero, m_eager)
    keys = list(m_foreach)
    for k in keys:
        opt_foreach.m[k] = torch.zeros_like(m_foreach[k])
        opt_foreach.v[k] = torch.zeros_like(m_foreach[k])
    opt_foreach.step += 1
    opt_foreach._apply_fused(keys, grads_zero, m_foreach)
    opt_fused.apply(grads_zero, m_fused)

    for k in base_params:
        if k == "tok.weight":
            assert torch.allclose(m_eager[k], base_params[k] * (1.0 - 1e-2 * default_wd), atol=1e-7)
        else:
            assert torch.equal(m_eager[k], base_params[k]), f"{k} decayed on zero grad!"
        assert torch.allclose(m_eager[k], m_foreach[k], atol=1e-7, rtol=1e-7)
        assert torch.allclose(m_eager[k], m_fused[k], atol=1e-7, rtol=1e-7)

    # Steps 2-3: random grads -> full numerical & state_flat parity
    for _ in range(2):
        opt_eager.apply(grads_rand, m_eager)
        opt_foreach.step += 1
        opt_foreach._apply_fused(keys, grads_rand, m_foreach)
        opt_fused.apply(grads_rand, m_fused)

    for k in base_params:
        assert torch.allclose(m_eager[k], m_foreach[k], atol=1e-6, rtol=1e-6)
        assert torch.allclose(m_eager[k], m_fused[k], atol=1e-6, rtol=1e-6)

    sf_e = opt_eager.state_flat()
    sf_f = opt_foreach.state_flat()
    assert set(sf_e) == set(sf_f)
    for k in sf_e:
        assert sf_e[k].shape == sf_f[k].shape
        assert sf_e[k].dtype == sf_f[k].dtype


def test_review_gate_auto_val_domain_and_mtp_loss_cli(tmp_path: Path) -> None:
    rg = _load_script("run_hargrave_review_gate")
    assert rg.DEFAULT_VAL_DOMAIN_JSONL == ENGINE_ROOT / "data" / "eval" / "hargrave-val-domain-v1.jsonl"
    assert rg.DEFAULT_VAL_DOMAIN_JSONL.is_file()

    # Auto-discover default when present and no override
    assert rg.resolve_val_domain_jsonl(None) == rg.DEFAULT_VAL_DOMAIN_JSONL
    # Opt-out
    assert rg.resolve_val_domain_jsonl(None, no_val_domain=True) is None
    # Explicit path wins
    custom = tmp_path / "custom.jsonl"
    assert rg.resolve_val_domain_jsonl(custom) == custom
    # Missing default returns None
    assert rg.resolve_val_domain_jsonl(None, default_path=tmp_path / "missing.jsonl") is None

    # CLI --mtp-loss feeds into evaluate_5q_gate (both advisory and metrics_flat.json)
    cur_p = tmp_path / "cur.json"
    out_d = tmp_path / "out"
    cur_p.write_text(json.dumps({"blimp": 0.78}), encoding="utf-8")
    res = subprocess.run(
        [
            sys.executable,
            str(ENGINE_ROOT / "scripts" / "run_hargrave_review_gate.py"),
            "--from-receipts",
            str(cur_p),
            "--regime",
            "1a",
            "--tokens-b",
            "8.0",
            "--leg-tokens-b",
            "2.5",
            "--next-leg",
            "3",
            "--mtp-loss",
            "1.875",
            "--no-val-domain",
            "--out-dir",
            str(out_d),
            "--json-only",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rep = json.loads(res.stdout)
    assert rep["mtp_sunset_advisory"] is not None
    assert "1.8750" in rep["mtp_sunset_advisory"]
    saved_flat = json.loads((out_d / "metrics_flat.json").read_text(encoding="utf-8"))
    assert saved_flat["mtp_loss"] == pytest.approx(1.875)
