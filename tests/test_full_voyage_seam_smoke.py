"""Fast (<30s on CPU) end-to-end 7-stage Ned Kelly hybrid seam smoke test.

Exercises every handoff seam across the flagship voyage without network, Postgres, or Metal:
1. Stage 1 pretraining (2-layer hybrid GDN + NoPE GQA, doc_mask=True, mtp=1) + EMA + AsyncCheckpointWriter + receipt.json
2. Stage 3 continuation from ema.safetensors (use_ema=True) + mid-run QAT switch (embeddings=True)
3. Stage 5 SFT with assistant-only loss mask + QAT embeddings active
4. Stage 6 SimPO with receipt.json + timed checkpoint + resume
5. Stage 7 Dr. GRPO RLVR with PerItemToolExecutor (tool_mocks + strict tool_schemas) + receipt.json + facade spy check
6. Export via export_webgpu_q4 (mtp_heads.* stripped, manifest + binary valid, dequant parity check)
7. Release gate (evaluate_flagship_100m_gate with require_top100_mcp=True + evaluate_stage_gate)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from safetensors.numpy import load_file, save_file  # noqa: E402

from nothingup.eval.flagship_100m_gate import evaluate_flagship_100m_gate  # noqa: E402
from nothingup.kernel import (  # noqa: E402
    export,
    grpo_torch,
    quant_train,
    receipt,
    rl_runner,
    simpo_torch,
    step_torch,
)
from nothingup.kernel.async_ckpt import AsyncCheckpointWriter  # noqa: E402
from nothingup.viable.s2_coordination.stage_gate import evaluate_stage_gate  # noqa: E402


class _TinyTok:
    id = "smoke-tok"
    eos_id = 0
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return [1 + (ord(c) % 250) for c in text][:64]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + (int(i) % 26)) for i in ids)


def _hybrid_spec() -> dict:
    return {
        "seed": 42,
        "model": {
            "family": "gpt",
            "preset": "100m",
            "layers": 2,
            "width": 64,
            "heads": 4,
            "kv_heads": 2,
            "head_dim": 16,
            "ffn_ratio": 2.0,
            "context": 64,
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
            "mtp": 1,
            "layout": [
                {"mixer": "deltanet", "deltanet": {"allow_neg_eigval": True, "heads": 4, "head_dim": 16}},
                {"mixer": "attention"},
            ],
        },
        "optim": {
            "name": "adamw",
            "lr": 1e-3,
            "betas": [0.9, 0.95],
            "weight_decay": 0.01,
            "precision": "fp32",
            "warmup_steps": 1,
            "batch_tokens": 128,
            "ema": {"decay": 0.9, "start_frac": 0.0, "every_steps": 1},
        },
        "eval": {"every_steps": 10, "evaluators": []},
        "checkpoint": {"every_steps": 10},
    }


def _dequant_q4_0(entry: dict, buf: bytes) -> np.ndarray:
    shape = tuple(entry["shape"])
    gs = int(entry["group_size"])
    packed = np.frombuffer(buf, dtype="<u4", count=entry["bytes"] // 4, offset=entry["offset"])
    scales = np.frombuffer(buf, dtype="<f4", count=entry["scales_bytes"] // 4, offset=entry["scales_offset"])
    # Each uint32 packs 8 unsigned 4-bit nibbles offset by +8 (range -8..+7).
    n_groups = scales.size
    words_per_group = gs // 8
    pw = packed.reshape(n_groups, words_per_group)
    nibbles = np.stack([(pw >> (4 * i)) & 0xF for i in range(8)], axis=-1).reshape(n_groups, gs)
    vals = (nibbles.astype(np.float32) - 8.0) * scales[:, None]
    return vals.reshape(shape)


def test_full_voyage_7_stage_seam_smoke_cpu(tmp_path: Path, monkeypatch):
    t0 = time.monotonic()
    torch.manual_seed(42)
    dev = torch.device("cpu")
    spec = _hybrid_spec()
    tok = _TinyTok()

    # ---------------------------------------------------------------- 1. Stage 1: pretrain + EMA + AsyncCheckpointWriter + receipt.json
    model_s1 = step_torch.build_model(spec, tok.vocab_size, dev)
    opt_s1 = torch.optim.AdamW(model_s1.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    x = torch.randint(1, 250, (2, 16), device=dev)
    y = torch.randint(1, 250, (2, 16), device=dev)
    logits = model_s1(x)
    loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), y.reshape(-1))
    loss.backward()
    opt_s1.step()

    ema_weights = {k: v.detach().clone() * 0.95 for k, v in model_s1.state_dict().items()}
    s1_dir = tmp_path / "stage1" / "step-1"

    def _save_s1(snap):
        s1_dir.mkdir(parents=True, exist_ok=True)
        save_file({k: v.float().numpy() for k, v in snap["model"].items()}, str(s1_dir / "model.safetensors"))
        save_file({k: v.float().numpy() for k, v in snap["ema"].items()}, str(s1_dir / "ema.safetensors"))
        (s1_dir / "state.json").write_text(json.dumps({"step": 1, "tokeniser_id": tok.id}), encoding="utf-8")
        return s1_dir

    with AsyncCheckpointWriter() as writer:
        writer.submit(_save_s1, {"model": model_s1.state_dict(), "ema": ema_weights})
    assert (s1_dir / "ema.safetensors").exists()
    assert (s1_dir / "model.safetensors").exists()

    s1_rec = receipt.build_receipt(
        spec,
        model=model_s1,
        master=None,
        opt=opt_s1,
        muon=None,
        muon_keys=set(),
        stream=None,
        lr_fn=lambda _s: 1e-3,
        total_steps=2,
        start_step=0,
    )
    (s1_dir / "receipt.json").write_text(json.dumps(s1_rec, indent=2), encoding="utf-8")
    assert s1_rec["seed"] == 42

    # ---------------------------------------------------------------- 2. Stage 3: seeded_from.use_ema=True + QAT (embeddings=True)
    spec_s3 = {**spec, "seeded_from": {"run": "stage1", "step": 1, "use_ema": True}}
    model_s3 = step_torch.build_model(spec_s3, tok.vocab_size, dev)
    ema_loaded = {k: torch.from_numpy(v.astype(np.float32)).to(dev) for k, v in load_file(str(s1_dir / "ema.safetensors")).items()}
    step_torch.set_weights(model_s3, ema_loaded)
    # Confirm EMA weights (not raw model weights) were loaded.
    first_key = next(k for k in ema_weights if k in model_s3.state_dict())
    assert torch.allclose(model_s3.state_dict()[first_key], ema_weights[first_key], atol=1e-5)

    quant_train.enable_qat(model_s3, bits=4, group_size=32, embeddings=True)
    q_state = quant_train.qat_state(model_s3)
    assert q_state["enabled"] is True
    assert q_state["embeddings"] is True
    assert q_state["embeddings_rounded"] is True
    assert q_state["missing"] == []

    # ---------------------------------------------------------------- 3. Stage 5: SFT with assistant-only loss mask + QAT active
    opt_s5 = torch.optim.AdamW(model_s3.parameters(), lr=5e-4)
    opt_s5.zero_grad()
    sft_x = torch.randint(1, 250, (2, 16), device=dev)
    sft_y = sft_x.clone()
    sft_y[:, :8] = -100  # mask out prompt tokens, train assistant span only
    sft_logits = model_s3(sft_x)
    sft_loss = F.cross_entropy(sft_logits.reshape(-1, tok.vocab_size), sft_y.reshape(-1), ignore_index=-100)
    assert torch.isfinite(sft_loss)
    sft_loss.backward()
    opt_s5.step()

    # ---------------------------------------------------------------- 4. Stage 6: SimPO + receipt.json + timed ckpt + resume
    simpo_dir = tmp_path / "stage6_simpo"
    simpo_cfg = simpo_torch.SimPOConfig(batch_size=1, epochs=1, max_length=32, lr=1e-4)
    simpo_pairs = [
        {"prompt": "find file", "chosen": "ok done", "rejected": "bad nope"},
        {"prompt": "read log", "chosen": "log read", "rejected": "wrong reply"},
    ]
    now = [0.0]

    def _clock() -> float:
        now[0] += 65.0
        return now[0]

    simpo_tr = simpo_torch.SimPOTrainer(model_s3, tok, simpo_cfg, context=64)
    h1 = simpo_tr.train(simpo_pairs, ckpt_dir=simpo_dir, every_minutes=1.0, spec=spec_s3, stop_after=1, clock=_clock)
    assert len(h1) == 1
    assert (simpo_dir / "step-1" / "model.safetensors").exists()
    h2 = simpo_tr.train(simpo_pairs, ckpt_dir=simpo_dir, resume=True, spec=spec_s3)
    assert len(h2) == 1 and int(h2[0]["step"]) == 2
    simpo_rec = json.loads((simpo_dir / "receipt.json").read_text(encoding="utf-8"))
    assert simpo_rec["mode"] == "simpo"
    assert simpo_rec["qat"]["embeddings_rounded"] is True

    # ---------------------------------------------------------------- 5. Stage 7: Dr. GRPO RLVR + PerItemToolExecutor + receipt.json + facade spy
    item = {
        "task": "multi_turn_tools",
        "tool_schemas": {
            "lookup": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            }
        },
        "tool_mocks": {"lookup": [{"status": "ok", "value": 42}]},
    }
    exec_tool = grpo_torch.PerItemToolExecutor([item])
    bad_resp = exec_tool.execute_for_prompt(0, {"name": "lookup", "arguments": {"id": "not-int", "extra": 1}})
    assert "error" in bad_resp
    good_resp = exec_tool.execute_for_prompt(0, {"name": "lookup", "arguments": {"id": 7}})
    assert good_resp == {"status": "ok", "value": 42}

    seen_diffs: list[float] = []
    real_loss = grpo_torch.dr_grpo_loss

    def _spy(new, old, ref, mask, adv, cfg, **kw):
        seen_diffs.append(float(((new.detach() - old) * mask).abs().max()))
        return real_loss(new, old, ref, mask, adv, cfg, **kw)

    monkeypatch.setattr(grpo_torch, "dr_grpo_loss", _spy)
    gcfg = grpo_torch.GRPOConfig(group_size=2, max_new=4, ppo_epochs=2, kl_beta=0.0, temperature=1.0, filter_zero_var=False)
    gopt = grpo_torch.PostTrainOptimizer(model_s3, lr=1e-2)
    r_vals = iter([1.0, 0.0])
    grpo_torch.grpo_step_torch(model_s3, None, gopt, [[1, 2, 3]], lambda *_a: next(r_vals), gcfg, context=64, pad_id=0)
    assert seen_diffs[0] == 0.0 and seen_diffs[1] > 0.0

    rl_dir = tmp_path / "stage7_rlvr"
    spec_s7 = {**spec_s3, "rl": {"mode": "grpo", "steps": 1, "ppo_epochs": 2, "dr_grpo": True, "max_turns": 2}}
    rl_runner.emit_rl_receipt_file(rl_dir, spec=spec_s7, model=model_s3, step=1, phase="final")
    rl_rec = json.loads((rl_dir / "receipt.json").read_text(encoding="utf-8"))
    assert rl_rec["mode"] == "grpo"
    assert rl_rec["qat"]["active"] is True
    assert rl_rec["qat"]["embeddings_rounded"] is True

    # ---------------------------------------------------------------- 6. Export: export_webgpu_q4 strips mtp_heads.* & parity
    export_weights = {k: v.detach().float().cpu().numpy() for k, v in model_s3.state_dict().items()}
    export_weights["mtp_heads.0.weight"] = np.zeros((16, 16), dtype=np.float32)
    bundle_dir = tmp_path / "webgpu_q4"
    export.export_webgpu_q4(spec, export_weights, bundle_dir, group_size=32)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    blob = (bundle_dir / "weights.bin").read_bytes()
    assert manifest["format"] == "nothingup-gdn-q4-v1"
    assert not any(k.startswith(("mtp.", "mtp_heads.")) for k in manifest["tensors"])
    q4_key = next(k for k, v in manifest["tensors"].items() if v["dtype"] == "q4_0")
    reconstructed = _dequant_q4_0(manifest["tensors"][q4_key], blob)
    orig = export_weights[q4_key]
    assert reconstructed.shape == orig.shape
    max_err = float(np.max(np.abs(reconstructed - orig)))
    scale_floor = float(np.max(np.abs(orig))) * 0.25 + 1e-4
    assert max_err < scale_floor

    # ---------------------------------------------------------------- 7. Release Gate
    rel_scores = {
        "bfcl_live": 0.75,
        "bfcl_multiturn": 0.60,
        "bfcl_irrelevance": 0.85,
        "js_assisted_math": 0.82,
        "think_median_tokens": 45,
        "think_loop_rate": 0.01,
        "webgpu_q4_mb": len(blob) / (1024 * 1024),
        "hf_parity_max_abs_diff": 1e-4,
        "schema_needle_recall": 0.95,
        "top100_mcp": 0.88,
        "commercial_clean": True,
    }
    rel_gate = evaluate_flagship_100m_gate(rel_scores, require_top100_mcp=True)
    assert rel_gate["passed"] is True
    stg_gate = evaluate_stage_gate(7, rel_scores, auto_advance=True)
    assert stg_gate["passed"] is True and stg_gate["action"] == "release"

    elapsed = time.monotonic() - t0
    assert elapsed < 30.0, f"full voyage seam smoke test took {elapsed:.2f}s (must be < 30s)"
