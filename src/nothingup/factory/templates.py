"""Built-in Factory shipbuilder templates and spec-directory helper."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from nothingup.kernel import curriculum, paths
from nothingup.viable import spec_store, store


def registered_specs_dir() -> Path:
    override = os.environ.get("NOTHINGUP_FACTORY_SPECS_DIR")
    if override:
        return Path(override)
    return paths.data_dir() / "factory_specs"


def chartered_100m_spec() -> dict[str, Any] | None:
    """Return the exact chartered Ned Kelly 100M commercial-clean spec if present on disk or in DB."""
    p = paths.resolve("specs/voyages/100m@c6.json")
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                return doc
        except (OSError, ValueError):
            pass
    try:
        doc = spec_store.get_spec("100m@c6")
        if isinstance(doc, dict):
            return doc
    except (store.StoreDown, OSError, RuntimeError):
        pass
    return None


def factory_templates() -> list[dict[str, Any]]:
    chartered_100m = chartered_100m_spec()
    templates: list[dict[str, Any]] = [
        {
            "id": "100m-ned-kelly-gdn-nope",
            "title": "Ned Kelly 100M (4:1 GDN+NoPE 25L×512w + Unified 32k + Commercial)",
            "size": "100m",
            "locked": False,
            "gate": "Flagship",
            "spec": {
                "name": "100m@ned-kelly-4to1-gdn-nope",
                "seed": 42,
                "gpu": "RTX 5090",
                "cards": 2,
                "data": {
                    "licence": "commercial",
                    "recipe": "english",
                    "passes": 1,
                    "clean": "unwrap-v2",
                    "refuse": [
                        "lists/hole-cards.csv",
                        "lists/hole-cards-v2.csv",
                        "lists/hole-cards-unseen.csv",
                        "lists/hole-cards-au.csv",
                    ],
                },
                "tokeniser": {
                    "kind": "byte-bpe",
                    "id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                    "vocab": 32768,
                    "byte_fallback": True,
                    "train_on": "lists/unified-32k-tokeniser-v1.csv",
                },
                "model": {
                    "family": "gpt",
                    "preset": "100m",
                    "backend": "torch",
                    "layers": 25,
                    "width": 512,
                    "heads": 4,
                    "kv_heads": 2,
                    "head_dim": 128,
                    "ffn_ratio": 2.75,
                    "context": 2048,
                    "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                    "attn_gate": "softplus",
                    "value_residual": True,
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "nope",
                    "qk_norm": True,
                    "doc_mask": True,
                    "mtp": 1,
                },
                "optim": {
                    "name": "adamw+muon",
                    "lr": 2e-3,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.1,
                    "grad_clip": 1.0,
                    "precision": "bf16",
                    "batch_tokens": 131072,
                    "micro_batch": 32768,
                    "warmup_steps": 2000,
                    "schedule": "wsd-slope",
                    "z_loss": 1e-4,
                    "mtp_weight": 0.3,
                    "ema": {"decay": 0.9999, "start_frac": 0.90, "every_steps": 1},
                    "muon": {
                        "lr": 0.02,
                        "momentum": 0.95,
                        "rms_match": True,
                        "decoupled_wd": True,
                        "weight_decay": 0.02,
                    },
                },
                "execution": {
                    "kernels": "auto",
                    "dist_strategy": "auto",
                    "grad_comm_dtype": "bf16",
                    "sync_every": 16,
                    "ema_device": "auto",
                    "defer_generative_evals": True,
                    "tensor_core_align": 64,
                },
                "phases": curriculum.olmicro_three_stage_preset(use_drope=True),
            },
        },
        {
            "id": "100m-ned-kelly-rlvr",
            "title": "Ned Kelly 100M · 600-Step Rocket RLVR Sprint",
            "size": "100m",
            "locked": False,
            "gate": "RLVR",
            "spec": {
                "name": "100m@ned-kelly-rocket-rlvr",
                "seed": 42,
                "data": {"recipe": "english", "passes": 1},
                "tokeniser": {"vocab": 32768},
                "model": {
                    "family": "gpt",
                    "preset": "100m",
                    "layers": 25,
                    "width": 512,
                    "heads": 4,
                    "kv_heads": 2,
                    "head_dim": 128,
                    "ffn_ratio": 2.75,
                    "context": 4096,
                    "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                    "mtp": 1,
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "nope",
                    "qk_norm": True,
                    "doc_mask": True,
                },
                "optim": {
                    "lr": 1e-5,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.01,
                    "grad_clip": 1.0,
                    "batch_tokens": 16384,
                },
                "execution": {
                    "kernels": "auto",
                    "dist_strategy": "auto",
                    "grad_comm_dtype": "bf16",
                    "sync_every": 16,
                    "ema_device": "auto",
                    "defer_generative_evals": True,
                },
                "rl": {
                    "mode": "rft_then_grpo",
                    "steps": 600,
                    "group_size": 16,
                    "max_turns": 3,
                    "clip_eps": 0.2,
                    "clip_eps_high": 0.28,
                    "kl_beta": 0.01,
                    "dr_grpo": True,
                    "staleness_max": 4,
                    "sync_weights_every": 2,
                    "filter_zero_var": True,
                    "tis_cap": 4.0,
                    "verifiers": [
                        "v8_sandbox",
                        "ontology_v2",
                        "json_schema_ast",
                        "when2call_restraint",
                        "au_ratings",
                    ],
                },
            },
        },
        {
            # Fred Emery is the 500m since 10 December (decision 605); the shape is the 500m screen's arm 1 until it picks
            "id": "500m-fred-emery-locked",
            "title": "Fred Emery (500M) — Locked Behind Ned Kelly 100M Flagship Gate",
            "size": "500m",
            "locked": True,
            "gate": "Locked until Ned Kelly (100M) clears release gate",
            "spec": {
                "name": "500m@c1-fred-emery",
                "seed": 42,
                "gpu": "RTX 5090",
                "cards": 4,
                "data": {"recipe": "english", "passes": 1},
                "tokeniser": {"vocab": 32768},
                "model": {
                    "family": "gpt",
                    "preset": "500m",
                    "layers": 20,
                    "width": 1280,
                    "heads": 10,
                    "kv_heads": 2,
                    "head_dim": 128,
                    "ffn_ratio": 3.0,
                    "context": 4096,
                    "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "nope",
                    "qk_norm": True,
                    "doc_mask": True,
                    "mtp": 1,
                },
                "optim": {
                    "lr": 6e-4,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.1,
                    "grad_clip": 1.0,
                    "batch_tokens": 262144,
                    "micro_batch": 32768,
                    "schedule": "wsd-slope",
                },
                "execution": {
                    "kernels": "auto",
                    "dist_strategy": "auto",
                    "grad_comm_dtype": "bf16",
                    "sync_every": 16,
                    "ema_device": "cpu",
                    "defer_generative_evals": True,
                    "tensor_core_align": 128,
                },
            },
        },
    ]
    if chartered_100m is not None:
        templates.insert(
            0,
            {
                "id": "100m-c6-ned-kelly",
                "title": "Ned Kelly 100M · 100m@c6 (Chartered Commercial · Unified 32k · 100B)",
                "size": "100m",
                "locked": False,
                "gate": "Chartered Flagship",
                "spec": chartered_100m,
            },
        )
    return templates
