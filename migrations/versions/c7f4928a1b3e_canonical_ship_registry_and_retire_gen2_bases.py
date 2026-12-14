"""Establish canonical `fleet.ship_classes` & `fleet.ship_bases` spine with `licence_track`, link `runs` & `model_variants`, and retire Gen-2 `bases` tables.

Revision ID: c7f4928a1b3e
Revises: j1e2f3a4b5c6
Create Date: 2026-12-07 09:20:00.000000

1. Preserves per-size version high-water marks (`fleet.charters.version_floor`) before retiring Gen-2 tables
   (`fleet.base_corpora`, `fleet.base_options`, `fleet.base_values`, `fleet.bases`, `fleet.families`,
   `metasystem.s3_base_policies`, `metasystem.s5_base_approvals`) and `fleet.ships.base_key`.
2. Upgrades `fleet.ship_classes` (`model_key` 1:1 FK -> `fleet.models`) and `fleet.ship_bases`
   (`licence_track` in `('research','commercial')`, `status` in `('draft','active','control','retired')`,
   partial unique index `WHERE status = 'active'`, `tokeniser_id` FK -> `library.tokenisers`,
   `run_spec_id` FK -> `fleet.run_specs`, `run_id` FK -> `fleet.runs`, dropping redundant `charter` jsonb).
3. Seeds all 4 Nothing Up ship classes (`ned-kelly-400k`, `ned-kelly-7m`, `edith-cowan`, `fred-emery`) and
   their 8 canonical bases, removing polluted template-scraped rows (`70m-c29-a1-rocket-rlvr`, etc.).
4. Adds `ship_base_id` and `licence_track` onto `fleet.runs` and `fleet.model_variants` (enforcing cross-class
   consistency and the `min(base, run)` licence lattice via trigger) and exposes them in `fleet.leaderboard`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

revision: str = "c7f4928a1b3e"
down_revision: str | Sequence[str] | None = "j1e2f3a4b5c6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FITOUT_WAS = (
    "Every voyage names the base version it was rendered from — its `chartered` block, a size and a "
    "version in fleet.bases — or, for a legacy spec written before the lifecycle, the fitout it is a variation "
    "of, and that fitout exists. From 18 November a voyage is a base version or an arm of one: the fitout "
    "is a legacy label, not a requirement."
)
FITOUT_NOW = (
    "Every voyage names the ship base or charter version it was rendered from — its `chartered` block or "
    "`fleet.ship_bases` entry — or, for a legacy spec written before the charters, the fitout it is a variation "
    "of, and that fitout exists. The fitout is a legacy label, not a requirement."
)

OFFICIAL_TOKENISERS: tuple[dict[str, Any], ...] = (
    {
        "id": "276c192f6fe73b4465d13175e60a6956f8767d2a",
        "name": "Ned Kelly Ogden 2k SPM-BPE",
        "preset_key": "spm-bpe-2k",
        "kind": "spm-bpe",
        "vocab_size": 2048,
        "clean": "raw",
        "byte_fallback": True,
        "split_digits": True,
        "commercial_clean": True,
        "official": True,
        "storage_uri": "tokenisers/276c192f6fe73b4465d13175e60a6956f8767d2a",
        "why": "Official 2,048-piece SentencePiece BPE for Ned Kelly 400k Ogden hulls",
    },
    {
        "id": "bc5c5da51c101c01e540b47fb8d539ac465deb1d",
        "name": "Ned Kelly 7M Aussie 8k SPM-BPE",
        "preset_key": "spm-bpe-8k",
        "kind": "spm-bpe",
        "vocab_size": 8192,
        "clean": "marks-v1",
        "byte_fallback": True,
        "split_digits": True,
        "commercial_clean": False,
        "official": True,
        "storage_uri": "tokenisers/bc5c5da51c101c01e540b47fb8d539ac465deb1d",
        "why": "Official 8,192-piece SentencePiece BPE for Ned Kelly 7M flagship (marks-v1, control & AU rating marks)",
    },
    {
        "id": "db9a6d2a98224071d28050d77512c4e15b529114",
        "name": "Edith Cowan 16k SPM-BPE (Base A)",
        "preset_key": "spm-bpe-16k",
        "kind": "spm-bpe",
        "vocab_size": 16384,
        "clean": "unwrap-v2",
        "byte_fallback": True,
        "split_digits": True,
        "commercial_clean": False,
        "official": True,
        "storage_uri": "tokenisers/db9a6d2a98224071d28050d77512c4e15b529114",
        "why": "Official 16,384-piece SentencePiece BPE for Edith Cowan 70M Base A (unwrap-v2, 19 control & rating tokens)",
    },
    {
        "id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
        "name": "Unified 32k Regex Byte-BPE v1",
        "preset_key": "byte-bpe-32k",
        "kind": "byte-bpe",
        "vocab_size": 32768,
        "clean": "unwrap-v2",
        "byte_fallback": True,
        "split_digits": True,
        "commercial_clean": True,
        "official": True,
        "storage_uri": "tokenisers/6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
        "why": "Unified 32,768 Qwen-style Regex Byte-BPE across AU English, STEM, Code/JSON, and Robotics/Ag/Mining/Health verticals",
    },
)

SHIP_MODELS: tuple[dict[str, Any], ...] = (
    {"model_key": "nothing-up/ned-kelly-400k", "kind": "ship", "name": "Ned Kelly 400k", "org": "Nothing Up", "params_m": 0.36},
    {"model_key": "nothing-up/ned-kelly-7m", "kind": "ship", "name": "Ned Kelly 7M", "org": "Nothing Up", "params_m": 7.0},
    {"model_key": "nothing-up/edith-cowan", "kind": "ship", "name": "Edith Cowan", "org": "Nothing Up", "params_m": 70.0},
    {"model_key": "nothing-up/fred-emery", "kind": "ship", "name": "Fred Emery", "org": "Nothing Up", "params_m": 300.0},
)

_CONTROL_19 = [
    "<bos>", "<eos>", "<question>", "<answer>", "<end>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "<rate>", "<G>", "<PG>", "<M>", "<MA15+>", "<R18+>", "<X18+>", "<RC>",
]
_CONTROL_11 = _CONTROL_19[:11]
_REFUSE = [
    "lists/hole-cards.csv",
    "lists/hole-cards-v2.csv",
    "lists/hole-cards-unseen.csv",
    "lists/hole-cards-au.csv",
]

# Fallback `fleet.run_specs` entries seeded ONLY when absent (`ON CONFLICT DO NOTHING` + unique name guard)
# so fresh test databases and missing historical specs resolve `ship_bases.run_spec_id` cleanly.
SEED_RUN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "run_id": "96bc1503a53620fc88f33e69e9eaf9ee5dfbe45e",
        "name": "300k@c4-mix-parallel-swiglu",
        "size": "300k",
        "charter_version": 4,
        "arm": "mix-parallel-swiglu",
        "seed": 1,
        "spec": {
            "name": "300k@c4-mix-parallel-swiglu",
            "seed": 1,
            "data": {"recipe": "english", "passes": 1, "clean": "unwrap-v2", "refuse": _REFUSE},
            "tokeniser": {"kind": "spm-bpe", "id": "276c192f6fe73b4465d13175e60a6956f8767d2a", "vocab": 2048, "byte_fallback": True},
            "model": {"family": "gpt", "preset": "300k", "layers": 6, "width": 48, "heads": 2, "context": 1024, "mixer": "parallel", "feed_forward": "swiglu", "norm": "rmsnorm", "positions": "rope", "qk_norm": True},
            "optim": {"lr": 0.003, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 16384, "schedule": "wsd"},
        },
    },
    {
        "run_id": "3049569bf03906cea55ae756a902556806479de0",
        "name": "300k@c19-ned-kelly-five",
        "size": "300k",
        "charter_version": 19,
        "arm": "ned-kelly-five",
        "seed": 1,
        "spec": {
            "name": "300k@c19-ned-kelly-five",
            "seed": 1,
            "data": {"recipe": "english", "passes": 1, "clean": "marks-v1", "refuse": _REFUSE},
            "tokeniser": {"kind": "spm-bpe", "id": "276c192f6fe73b4465d13175e60a6956f8767d2a", "vocab": 2048, "byte_fallback": True, "symbols": _CONTROL_11},
            "model": {"family": "gpt", "preset": "300k", "layers": 6, "width": 48, "heads": 2, "context": 1024, "mixer": "parallel", "feed_forward": "swiglu", "norm": "rmsnorm", "positions": "rope", "qk_norm": True},
            "optim": {"lr": 0.003, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 16384, "schedule": "wsd"},
        },
    },
    {
        "run_id": "13423d2b03299913a51b0faf11d30a0528087d19",
        "name": "300k@flagship-c22",
        "size": "300k",
        "charter_version": 22,
        "arm": "base",
        "seed": 1,
        "spec": {
            "name": "300k@flagship-c22",
            "seed": 1,
            "data": {"recipe": "english", "passes": 1, "clean": "marks-v1", "refuse": _REFUSE},
            "tokeniser": {"kind": "spm-bpe", "id": "276c192f6fe73b4465d13175e60a6956f8767d2a", "vocab": 2048, "byte_fallback": True, "symbols": _CONTROL_11},
            "model": {"family": "gpt", "preset": "300k", "layers": 3, "width": 64, "heads": 4, "head_dim": 16, "context": 1024, "mixer": "parallel", "feed_forward": "swiglu", "norm": "rmsnorm", "positions": "rope", "qk_norm": True},
            "optim": {"lr": 0.003, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 32768, "schedule": "wsd"},
        },
    },
    {
        "run_id": "bcf3634dac9c078352cd6676e239fc2776b4e4e2",
        "name": "7m@c7",
        "size": "9m",
        "charter_version": 7,
        "arm": "base",
        "seed": 1,
        "spec": {
            "name": "7m@c7",
            "seed": 1,
            "data": {"recipe": "english", "passes": 1, "clean": "marks-v1", "refuse": _REFUSE},
            "tokeniser": {"kind": "spm-bpe", "id": "bc5c5da51c101c01e540b47fb8d539ac465deb1d", "vocab": 8192, "byte_fallback": True, "symbols": _CONTROL_19},
            "model": {"family": "gpt", "preset": "9m", "layers": 8, "width": 192, "heads": 4, "head_dim": 48, "context": 4096, "mixer": "parallel", "feed_forward": "swiglu", "norm": "rmsnorm", "positions": "rope", "qk_norm": True},
            "optim": {"lr": 0.002, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 32768, "schedule": "wsd"},
        },
    },
    {
        "run_id": "e894590780b90642006987bf7ab9a556e6c0338b",
        "name": "7m@c9",
        "size": "9m",
        "charter_version": 9,
        "arm": "base",
        "seed": 1,
        "spec": {
            "name": "7m@c9",
            "seed": 1,
            "data": {"recipe": "english", "passes": 1, "clean": "marks-v1", "refuse": _REFUSE},
            "tokeniser": {"kind": "spm-bpe", "id": "bc5c5da51c101c01e540b47fb8d539ac465deb1d", "vocab": 8192, "byte_fallback": True, "symbols": _CONTROL_19},
            "model": {"family": "gpt", "preset": "9m", "layers": 8, "width": 192, "heads": 4, "head_dim": 48, "context": 4096, "mixer": "parallel", "feed_forward": "swiglu", "norm": "rmsnorm", "positions": "rope", "qk_norm": True},
            "optim": {"lr": 0.002, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "batch_tokens": 32768, "schedule": "wsd"},
        },
    },
    {
        "run_id": "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04",
        "name": "70m@c29",
        "size": "50m",
        "charter_version": 29,
        "arm": "base",
        "seed": 1,
        "spec": {
            "name": "70m@c29",
            "seed": 1,
            "gpu": "RTX 5090",
            "cards": 2,
            "data": {"recipe": "english", "passes": 1, "clean": "unwrap-v2", "refuse": _REFUSE},
            "tokeniser": {"kind": "spm-bpe", "id": "db9a6d2a98224071d28050d77512c4e15b529114", "vocab": 16384, "byte_fallback": True, "symbols": _CONTROL_19},
            "model": {
                "family": "gpt", "preset": "50m", "backend": "torch", "layers": 12, "width": 640,
                "heads": 8, "kv_heads": 4, "context": 4096, "mixer": "attention", "attn_gate": "softplus",
                "value_residual": True, "feed_forward": "swiglu", "ffn_ratio": 2.7, "norm": "rmsnorm",
                "positions": "rope", "qk_norm": True, "doc_mask": True, "mtp": 2,
            },
            "optim": {"lr": 0.001, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0, "precision": "bf16", "batch_tokens": 65536, "schedule": "wsd-slope"},
        },
    },
    {
        "run_id": "7a7906b189faa9c253910d33fb219eddcd363f78",
        "name": "70m@c30",
        "size": "50m",
        "charter_version": 30,
        "arm": "base",
        "seed": 1,
        "spec": {
            "name": "70m@c30",
            "seed": 1,
            "gpu": "RTX 5090",
            "cards": 2,
            "data": {"licence": "commercial", "recipe": "english", "passes": 1, "clean": "unwrap-v2", "refuse": _REFUSE},
            "tokeniser": {
                "kind": "byte-bpe",
                "id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                "vocab": 32768,
                "byte_fallback": True,
                "split_digits": True,
                "train_on": "lists/unified-32k-tokeniser-v1.csv",
                "symbols": _CONTROL_19,
            },
            "model": {
                "family": "gpt", "preset": "50m", "backend": "torch", "layers": 10, "width": 576,
                "heads": 8, "kv_heads": 2, "head_dim": 128, "context": 2048,
                "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                "mixer": "attention", "attn_gate": "softplus", "value_residual": True,
                "feed_forward": "swiglu", "ffn_ratio": 3.3333, "norm": "rmsnorm",
                "qk_norm": True, "positions": "nope", "doc_mask": True, "mtp": 1,
            },
            "optim": {
                "name": "adamw+muon", "lr": 0.0006, "betas": [0.9, 0.95], "weight_decay": 0.1,
                "grad_clip": 1.0, "precision": "bf16", "batch_tokens": 65536, "micro_batch": 32768,
                "warmup_steps": 2000, "schedule": "wsd-slope", "z_loss": 0.0001, "mtp_weight": 0.3,
                "ema": {"decay": 0.9999, "start_frac": 0.90, "every_steps": 1},
                "muon": {"lr": 0.002, "momentum": 0.95, "rms_match": True, "decoupled_wd": True, "weight_decay": 0.05},
            },
            "execution": {
                "kernels": "auto", "dist_strategy": "auto", "grad_comm_dtype": "bf16",
                "sync_every": 16, "ema_device": "auto", "defer_generative_evals": True, "tensor_core_align": 64,
            },
        },
    },
    {
        "run_id": "0dd7c1d99259333f0d294d2af68ca53b0a9f2634",
        "name": "300m@c1-fred-emery",
        "size": "300m",
        "charter_version": 1,
        "arm": "base",
        "seed": 42,
        "spec": {
            "name": "300m@c1-fred-emery",
            "seed": 42,
            "gpu": "RTX 5090",
            "cards": 4,
            "data": {"licence": "commercial", "recipe": "english", "passes": 1, "clean": "unwrap-v2", "refuse": _REFUSE},
            "tokeniser": {
                "kind": "byte-bpe",
                "id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                "vocab": 32768,
                "byte_fallback": True,
                "split_digits": True,
                "train_on": "lists/unified-32k-tokeniser-v1.csv",
            },
            "model": {
                "family": "gpt", "preset": "300m", "backend": "torch", "layers": 20, "width": 1024,
                "heads": 8, "kv_heads": 2, "head_dim": 128, "ffn_ratio": 3.5, "context": 4096,
                "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                "feed_forward": "swiglu", "norm": "rmsnorm", "positions": "nope",
                "qk_norm": True, "doc_mask": True, "mtp": 1,
            },
            "optim": {
                "lr": 0.0006, "betas": [0.9, 0.95], "weight_decay": 0.1, "grad_clip": 1.0,
                "batch_tokens": 262144, "micro_batch": 32768, "schedule": "wsd-slope",
            },
            "execution": {
                "kernels": "auto", "dist_strategy": "auto", "grad_comm_dtype": "bf16",
                "sync_every": 16, "ema_device": "cpu", "defer_generative_evals": True, "tensor_core_align": 128,
            },
        },
    },
)

SHIP_CLASSES_SEED: tuple[dict[str, Any], ...] = (
    {
        "id": "ned-kelly-400k",
        "model_key": "nothing-up/ned-kelly-400k",
        "title": "Ned Kelly 400k",
        "size": "400k",
        "slug": "ned-kelly-400k",
        "defaults": {
            "size": "400k",
            "bench": False,
            "locked": False,
            "shape": {
                "shipSlug": "ned-kelly-400k",
                "shipSize": "300k",
                "stageCtx": [1024, 1024, 1024],
                "evalEvery": {"pretrain": 640, "decay-soup": 320, "rocket-rlvr": 50},
                "evalPreset": {"pretrain": 3, "decay-soup": 3, "rocket-rlvr": 3},
                "gpu": "RTX 5090",
                "cards": {"pretrain": 1, "decay-soup": 1, "rocket-rlvr": 1},
                "lr": {"pretrain": 0.003, "decay-soup": 0.0005, "rocket-rlvr": 0.00001},
                "batchTokens": {"pretrain": 32768, "decay-soup": 16384, "rocket-rlvr": 4096},
                "microBatchExtras": False,
                "execution": {"distStrategy": "ddp", "emaDevice": "gpu", "deferGenerativeEvals": False, "align": 16},
                "rl": {"steps": 100, "groupSize": 8},
            },
        },
        "basis": {
            "aim": "Smallest browser & Mechanistic Interpretability towing-tank hull (362k parameters)",
            "charter": "300k",
        },
        "visibility": "public",
    },
    {
        "id": "ned-kelly-7m",
        "model_key": "nothing-up/ned-kelly-7m",
        "title": "Ned Kelly 7M",
        "size": "7m",
        "slug": "ned-kelly-7m",
        "defaults": {
            "size": "7m",
            "bench": False,
            "locked": False,
            "shape": {
                "shipSlug": "ned-kelly",
                "shipSize": "7m",
                "stageCtx": [1024, 2048, 4096],
                "evalEvery": {"pretrain": 500, "decay-soup": 500, "rocket-rlvr": 50},
                "evalPreset": {"pretrain": 3, "decay-soup": 3, "rocket-rlvr": 3},
                "gpu": "RTX 5090",
                "cards": {"pretrain": 1, "decay-soup": 1, "rocket-rlvr": 1},
                "lr": {"pretrain": 0.002, "decay-soup": 0.0003, "rocket-rlvr": 0.00001},
                "batchTokens": {"pretrain": 16384, "decay-soup": 16384, "rocket-rlvr": 4096},
                "microBatchExtras": False,
                "execution": {"distStrategy": "ddp", "emaDevice": "gpu", "deferGenerativeEvals": False, "align": 16},
                "rl": {"steps": 200, "groupSize": 8},
            },
        },
        "basis": {
            "aim": "Smallest model that reliably calls tools and verifies Australian ratings locally on Apple Silicon",
            "charter": "9m",
        },
        "visibility": "public",
    },
    {
        "id": "edith-cowan",
        "model_key": "nothing-up/edith-cowan",
        "title": "Edith Cowan",
        "size": "70m",
        "slug": "edith-cowan",
        "defaults": {
            "size": "70m",
            "bench": True,
            "locked": False,
            "shape": {
                "shipSlug": "edith-cowan",
                "shipSize": "70m",
                "stageCtx": [2048, 4096, 8192],
                "evalEvery": {"pretrain": 5000, "decay-soup": 1000, "rocket-rlvr": 100},
                "evalPreset": {"pretrain": 1, "decay-soup": 1, "rocket-rlvr": 2},
                "gpu": "RTX 5090",
                "cards": {"pretrain": 2, "decay-soup": 2, "rocket-rlvr": 1},
                "lr": {"pretrain": 0.0006, "decay-soup": 0.0003, "rocket-rlvr": 0.00001},
                "batchTokens": {"pretrain": 65536, "decay-soup": 65536, "rocket-rlvr": 16384},
                "microBatchExtras": True,
                "execution": {"distStrategy": "auto", "emaDevice": "auto", "deferGenerativeEvals": True, "align": 64},
                "rl": {"steps": 600, "groupSize": 16},
                "tokeniserTrainOn": "lists/50m-tokeniser-v1.csv",
            },
        },
        "basis": {
            "aim": "Edge 70M flagship across Research (Base A) and Commercial (Base B) tracks",
            "charter": "50m",
        },
        "visibility": "public",
    },
    {
        "id": "fred-emery",
        "model_key": "nothing-up/fred-emery",
        "title": "Fred Emery",
        "size": "300m",
        "slug": "fred-emery",
        "defaults": {
            "size": "300m",
            "bench": True,
            "locked": True,
            "shape": {
                "shipSlug": "fred-emery",
                "shipSize": "300m",
                "stageCtx": [4096, 8192, 16384],
                "evalEvery": {"pretrain": 10000, "decay-soup": 2000, "rocket-rlvr": 100},
                "evalPreset": {"pretrain": 1, "decay-soup": 1, "rocket-rlvr": 2},
                "gpu": "RTX 5090",
                "cards": {"pretrain": 4, "decay-soup": 2, "rocket-rlvr": 1},
                "lr": {"pretrain": 0.0006, "decay-soup": 0.0003, "rocket-rlvr": 0.00001},
                "batchTokens": {"pretrain": 262144, "decay-soup": 131072, "rocket-rlvr": 16384},
                "microBatchExtras": True,
                "execution": {"distStrategy": "auto", "emaDevice": "auto", "deferGenerativeEvals": True, "align": 128},
                "rl": {"steps": 600, "groupSize": 16},
            },
        },
        "basis": {
            "aim": "Mobile 300M 4:1 Gated DeltaNet + NoPE flagship",
            "gate": "Locked until Edith Cowan (70M) Gate A & Gate B clear",
        },
        "visibility": "public",
    },
)

SHIP_BASES_SEED: tuple[dict[str, Any], ...] = (
    {
        "id": "ned-kelly-400k-c4",
        "class_id": "ned-kelly-400k",
        "code": "c4",
        "label": "Ned Kelly 400k · c4 (6L×48 Parallel Mamba-2+Attn)",
        "licence_track": "research",
        "status": "retired",
        "tokeniser_id": "276c192f6fe73b4465d13175e60a6956f8767d2a",
        "run_spec_id": "96bc1503a53620fc88f33e69e9eaf9ee5dfbe45e",
        "want_run_id": "96bc1503a53620fc88f33e69e9eaf9ee5dfbe45e",
        "supersedes": None,
        "variant": {"mixer": "parallel+rope", "pattern": None, "positions": "rope"},
        "model": SEED_RUN_SPECS[0]["spec"]["model"],
        "checkpoint": {"run_id": "96bc1503a53620fc88f33e69e9eaf9ee5dfbe45e"},
        "measured": {"params_m": 0.36, "tokens_seen": 74_317_824},
    },
    {
        "id": "ned-kelly-400k-c19",
        "class_id": "ned-kelly-400k",
        "code": "c19",
        "label": "Ned Kelly 400k · c19 (5-Tool Browser Hull)",
        "licence_track": "research",
        "status": "retired",
        "tokeniser_id": "276c192f6fe73b4465d13175e60a6956f8767d2a",
        "run_spec_id": "3049569bf03906cea55ae756a902556806479de0",
        "want_run_id": "3049569bf03906cea55ae756a902556806479de0",
        "supersedes": "ned-kelly-400k-c4",
        "variant": {"mixer": "parallel+rope", "pattern": None, "positions": "rope"},
        "model": SEED_RUN_SPECS[1]["spec"]["model"],
        "checkpoint": {"run_id": "3049569bf03906cea55ae756a902556806479de0"},
        "measured": {"params_m": 0.36, "tokens_seen": 7_372_800},
    },
    {
        "id": "ned-kelly-400k-c22",
        "class_id": "ned-kelly-400k",
        "code": "c22",
        "label": "Ned Kelly 400k · Flagship c22 (3L×64 Wide Parallel)",
        "licence_track": "research",
        "status": "active",
        "tokeniser_id": "276c192f6fe73b4465d13175e60a6956f8767d2a",
        "run_spec_id": "13423d2b03299913a51b0faf11d30a0528087d19",
        "want_run_id": "13423d2b03299913a51b0faf11d30a0528087d19",
        "supersedes": "ned-kelly-400k-c19",
        "variant": {"mixer": "parallel+rope", "pattern": None, "positions": "rope"},
        "model": SEED_RUN_SPECS[2]["spec"]["model"],
        "checkpoint": {"run_id": "13423d2b03299913a51b0faf11d30a0528087d19"},
        "measured": {"params_m": 0.36, "tokens_seen": 1_444_020_224},
    },
    {
        "id": "ned-kelly-7m-c7",
        "class_id": "ned-kelly-7m",
        "code": "c7",
        "label": "Ned Kelly 7M · c7 (8L×192 World-Record Line)",
        "licence_track": "research",
        "status": "retired",
        "tokeniser_id": "bc5c5da51c101c01e540b47fb8d539ac465deb1d",
        "run_spec_id": "bcf3634dac9c078352cd6676e239fc2776b4e4e2",
        "want_run_id": "bcf3634dac9c078352cd6676e239fc2776b4e4e2",
        "supersedes": None,
        "variant": {"mixer": "parallel+rope", "pattern": None, "positions": "rope"},
        "model": SEED_RUN_SPECS[3]["spec"]["model"],
        "checkpoint": {"run_id": "bcf3634dac9c078352cd6676e239fc2776b4e4e2"},
        "measured": {"params_m": 6.97, "tokens_seen": 7_030_833_152},
    },
    {
        "id": "ned-kelly-7m-base-a",
        "class_id": "ned-kelly-7m",
        "code": "Base A",
        "label": "Ned Kelly 7M · Base A (7m@c9 Research Flagship)",
        "licence_track": "research",
        "status": "active",
        "tokeniser_id": "bc5c5da51c101c01e540b47fb8d539ac465deb1d",
        "run_spec_id": "e894590780b90642006987bf7ab9a556e6c0338b",
        "want_run_id": "e894590780b90642006987bf7ab9a556e6c0338b",
        "supersedes": "ned-kelly-7m-c7",
        "variant": {"mixer": "parallel+rope", "pattern": None, "positions": "rope"},
        "model": SEED_RUN_SPECS[4]["spec"]["model"],
        "checkpoint": {"run_id": "e894590780b90642006987bf7ab9a556e6c0338b"},
        "measured": {"params_m": 7.1, "tokens_seen": 7_126_646_784},
    },
    {
        "id": "edith-cowan-base-a",
        "class_id": "edith-cowan",
        "code": "Base A",
        "label": "Edith Cowan 70M · Base A (70m@c29 Research Track)",
        "licence_track": "research",
        "status": "active",
        "tokeniser_id": "db9a6d2a98224071d28050d77512c4e15b529114",
        "run_spec_id": "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04",
        "want_run_id": "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04",
        "supersedes": None,
        "variant": {"mixer": "attn+rope", "pattern": None, "positions": "rope", "slot": "base-a"},
        "model": SEED_RUN_SPECS[5]["spec"]["model"],
        "checkpoint": {"run_id": "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04"},
        "measured": {"params_m": 70.0, "tokens_seen": 67_694_690_304},
    },
    {
        "id": "edith-cowan-base-b",
        "class_id": "edith-cowan",
        "code": "Base B",
        "label": "Edith Cowan 70M · Base B (70m@c30 Commercial 4:1 GDN+NoPE)",
        "licence_track": "commercial",
        "status": "draft",
        "tokeniser_id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
        "run_spec_id": "7a7906b189faa9c253910d33fb219eddcd363f78",
        "want_run_id": None,
        "supersedes": None,
        "variant": {
            "mixer": "gdn+attn+nope",
            "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
            "positions": "nope",
            "slot": "base-b",
        },
        "model": SEED_RUN_SPECS[6]["spec"]["model"],
        "checkpoint": {},
        "measured": {"params_m": 70.0, "fp8_coverage": 0.999},
    },
    {
        "id": "fred-emery-base-b",
        "class_id": "fred-emery",
        "code": "Base B",
        "label": "Fred Emery 300M · Base B (Commercial 4:1 GDN+NoPE)",
        "licence_track": "commercial",
        "status": "draft",
        "tokeniser_id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
        "run_spec_id": "0dd7c1d99259333f0d294d2af68ca53b0a9f2634",
        "want_run_id": None,
        "supersedes": None,
        "variant": {
            "mixer": "gdn+attn+nope",
            "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
            "positions": "nope",
            "slot": "base-b",
        },
        "model": SEED_RUN_SPECS[7]["spec"]["model"],
        "checkpoint": {},
        "measured": {"params_m": 300.0},
    },
)

# Canonical promoted ship runs -> (ship_base_id, licence_track)
RUN_BASE_BINDINGS: dict[str, tuple[str, str]] = {
    "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04": ("edith-cowan-base-a", "research"),
    "4f5ecf3105d992e9bc59f2c6af42cf563304ccbb": ("edith-cowan-base-a", "research"),
    "26518fec3919186031cb77ad2e81cae9ea37dca4": ("edith-cowan-base-a", "research"),
    "a3d1efbe96f23169462bbc689614e9e64e2df8b8": ("edith-cowan-base-a", "research"),
    "70c582599a0b4817bf85bc09e2a41c244006c4ea": ("edith-cowan-base-a", "research"),
    "bcf3634dac9c078352cd6676e239fc2776b4e4e2": ("ned-kelly-7m-c7", "research"),
    "d1bf001d320ce2359c837e4aad6b3669a9ef4e6e": ("ned-kelly-7m-c7", "research"),
    "7e1d708513717083ad922e080d1c18730a339ba8": ("ned-kelly-7m-c7", "research"),
    "e894590780b90642006987bf7ab9a556e6c0338b": ("ned-kelly-7m-base-a", "research"),
    "9e580d4f50f4b4b8d2f92e057a729bd0a2388e0a": ("ned-kelly-7m-base-a", "research"),
    "c4c6b17eb4506943815e58c0251e17b76a908756": ("ned-kelly-7m-base-a", "research"),
    "96bc1503a53620fc88f33e69e9eaf9ee5dfbe45e": ("ned-kelly-400k-c4", "research"),
    "693dae0d5520052abdd47f4d34242f978904cd2a": ("ned-kelly-400k-c4", "research"),
    "3049569bf03906cea55ae756a902556806479de0": ("ned-kelly-400k-c19", "research"),
    "13423d2b03299913a51b0faf11d30a0528087d19": ("ned-kelly-400k-c22", "research"),
    "ba15c0e5c4d2f6150dab53c9079aba80cf6efffc": ("ned-kelly-400k-c22", "research"),
}


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = '180s'"))

    # ---- 1. Preserve Gen-2 version high-water marks on `fleet.charters` before dropping `fleet.bases` ----
    conn.execute(text("ALTER TABLE fleet.charters ADD COLUMN IF NOT EXISTS version_floor integer NOT NULL DEFAULT 0"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF to_regclass('fleet.bases') IS NOT NULL THEN
                    UPDATE fleet.charters ch
                    SET version_floor = GREATEST(
                        ch.version_floor,
                        COALESCE((SELECT max(b.version) FROM fleet.bases b WHERE b.size = ch.size), 0)
                    );
                END IF;
            END $$;
            """
        )
    )

    # ---- 2. Retire all 7 Gen-2 tables + `fleet.ships.base_key` ----
    conn.execute(text("DROP TABLE IF EXISTS metasystem.s5_base_approvals CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS metasystem.s3_base_policies CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS fleet.base_corpora CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS fleet.base_options CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS fleet.base_values CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS fleet.bases CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS fleet.families CASCADE"))
    conn.execute(text("DROP INDEX IF EXISTS fleet.ix_s1_ships_base_key"))
    conn.execute(text("ALTER TABLE fleet.ships DROP COLUMN IF EXISTS base_key"))

    # ---- 3. Reconcile `metasystem.s5_policies` (`fitout` statement & `tokeniser` value) & `charter_variants` ----
    conn.execute(
        text("UPDATE metasystem.s5_policies SET statement = :now WHERE key = 'fitout' AND statement = :was"),
        {"was": FITOUT_WAS, "now": FITOUT_NOW},
    )
    conn.execute(
        text("UPDATE metasystem.s5_policies SET value = cast(:val as jsonb) WHERE key = 'tokeniser'"),
        {
            "val": json.dumps(
                {
                    "small": "276c192f6fe73b4465d13175e60a6956f8767d2a",
                    "9m": "bc5c5da51c101c01e540b47fb8d539ac465deb1d",
                    "50m": "db9a6d2a98224071d28050d77512c4e15b529114",
                    "big": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                }
            )
        },
    )
    conn.execute(text("ALTER TABLE fleet.charter_variants DROP CONSTRAINT IF EXISTS charter_variants_model_check"))
    conn.execute(
        text(
            "ALTER TABLE fleet.charter_variants ADD CONSTRAINT charter_variants_model_check "
            "CHECK (model IS NULL OR model IN ('ned-kelly', 'ned-kelly-400k', 'ned-kelly-7m', 'edith-cowan', 'fred-emery'))"
        )
    )

    # ---- 4. Ensure parent rows exist in `library.tokenisers`, `fleet.models`, and `fleet.run_specs` ----
    for tok in OFFICIAL_TOKENISERS:
        conn.execute(
            text(
                """
                INSERT INTO library.tokenisers (
                    id, name, preset_key, kind, vocab_size, clean, byte_fallback, split_digits,
                    commercial_clean, official, storage_uri, why
                ) VALUES (
                    :id, :name, :preset_key, :kind, :vocab_size, :clean, :byte_fallback, :split_digits,
                    :commercial_clean, :official, :storage_uri, :why
                )
                ON CONFLICT (id) DO NOTHING
                """
            ),
            tok,
        )

    for mdl in SHIP_MODELS:
        conn.execute(
            text(
                """
                INSERT INTO fleet.models (model_key, kind, name, org, params_m)
                VALUES (:model_key, :kind, :name, :org, :params_m)
                ON CONFLICT (model_key) DO NOTHING
                """
            ),
            mdl,
        )

    for rs in SEED_RUN_SPECS:
        conn.execute(
            text(
                """
                INSERT INTO fleet.run_specs (
                    run_id, name, schema_version, size, charter_version, arm, seed, spec, canonical_sha1, created_by
                )
                SELECT :run_id, :name, 1, :size, :charter_version, :arm, :seed, cast(:spec as jsonb), :run_id, 'migration:g8b9c0d1e2f3'
                WHERE NOT EXISTS (
                    SELECT 1 FROM fleet.run_specs WHERE run_id = :run_id OR name = :name
                )
                """
            ),
            {
                "run_id": rs["run_id"],
                "name": rs["name"],
                "size": rs["size"],
                "charter_version": rs["charter_version"],
                "arm": rs["arm"],
                "seed": rs["seed"],
                "spec": json.dumps(rs["spec"], sort_keys=True),
            },
        )

    # ---- 5. Upgrade `fleet.ship_classes` & `fleet.ship_bases` and seed all 4 classes + 8 bases ----
    conn.execute(text("DELETE FROM fleet.ship_bases"))
    conn.execute(text("DELETE FROM fleet.ship_classes"))

    conn.execute(text("ALTER TABLE fleet.ship_classes ADD COLUMN IF NOT EXISTS model_key text"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_classes_model_key_key' AND conrelid = 'fleet.ship_classes'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_classes ADD CONSTRAINT ship_classes_model_key_key UNIQUE (model_key);
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_classes_model_key_fkey' AND conrelid = 'fleet.ship_classes'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_classes
                      ADD CONSTRAINT ship_classes_model_key_fkey
                      FOREIGN KEY (model_key) REFERENCES fleet.models(model_key) ON DELETE SET NULL;
                END IF;
            END $$;
            """
        )
    )

    conn.execute(text("ALTER TABLE fleet.ship_bases DROP COLUMN IF EXISTS charter"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_bases_status_check"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_base_status"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ALTER COLUMN status SET DEFAULT 'draft'"))
    conn.execute(
        text(
            "ALTER TABLE fleet.ship_bases ADD CONSTRAINT ship_base_status "
            "CHECK (status IN ('draft', 'active', 'control', 'retired'))"
        )
    )

    conn.execute(text("ALTER TABLE fleet.ship_bases ADD COLUMN IF NOT EXISTS licence_track text"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ADD COLUMN IF NOT EXISTS tokeniser_id text"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ADD COLUMN IF NOT EXISTS run_spec_id text"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ADD COLUMN IF NOT EXISTS run_id text"))

    conn.execute(text("ALTER TABLE fleet.ship_bases ALTER COLUMN licence_track SET NOT NULL"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ALTER COLUMN tokeniser_id SET NOT NULL"))

    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_base_licence_track' AND conrelid = 'fleet.ship_bases'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_bases
                      ADD CONSTRAINT ship_base_licence_track CHECK (licence_track IN ('research', 'commercial'));
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_base_provenance' AND conrelid = 'fleet.ship_bases'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_bases
                      ADD CONSTRAINT ship_base_provenance CHECK (run_spec_id IS NOT NULL OR run_id IS NOT NULL);
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_bases_tokeniser_id_fkey' AND conrelid = 'fleet.ship_bases'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_bases
                      ADD CONSTRAINT ship_bases_tokeniser_id_fkey
                      FOREIGN KEY (tokeniser_id) REFERENCES library.tokenisers(id) ON DELETE RESTRICT;
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_bases_run_spec_id_fkey' AND conrelid = 'fleet.ship_bases'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_bases
                      ADD CONSTRAINT ship_bases_run_spec_id_fkey
                      FOREIGN KEY (run_spec_id) REFERENCES fleet.run_specs(run_id) ON DELETE SET NULL;
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'ship_bases_run_id_fkey' AND conrelid = 'fleet.ship_bases'::regclass
                ) THEN
                    ALTER TABLE fleet.ship_bases
                      ADD CONSTRAINT ship_bases_run_id_fkey
                      FOREIGN KEY (run_id) REFERENCES fleet.runs(run_id) ON DELETE SET NULL;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS ship_bases_active_track_uidx "
            "ON fleet.ship_bases (class_id, licence_track) WHERE status = 'active'"
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS ship_bases_run_id_idx ON fleet.ship_bases (run_id)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ship_bases_tokeniser_idx ON fleet.ship_bases (tokeniser_id)"))

    for sc in SHIP_CLASSES_SEED:
        conn.execute(
            text(
                """
                INSERT INTO fleet.ship_classes (id, model_key, title, size, slug, defaults, basis, visibility)
                VALUES (:id, :model_key, :title, :size, :slug, cast(:defaults as jsonb), cast(:basis as jsonb), :visibility)
                """
            ),
            {
                "id": sc["id"],
                "model_key": sc["model_key"],
                "title": sc["title"],
                "size": sc["size"],
                "slug": sc["slug"],
                "defaults": json.dumps(sc["defaults"], sort_keys=True),
                "basis": json.dumps(sc["basis"], sort_keys=True),
                "visibility": sc["visibility"],
            },
        )

    for sb in SHIP_BASES_SEED:
        conn.execute(
            text(
                """
                INSERT INTO fleet.ship_bases (
                    id, class_id, code, label, licence_track, status,
                    tokeniser_id, run_spec_id, run_id, supersedes,
                    variant, model, checkpoint, measured
                ) VALUES (
                    :id, :class_id, :code, :label, :licence_track, :status,
                    :tokeniser_id,
                    (SELECT rs.run_id FROM fleet.run_specs rs WHERE rs.run_id = :run_spec_id),
                    (SELECT r.run_id FROM fleet.runs r WHERE r.run_id = :want_run_id),
                    :supersedes,
                    cast(:variant as jsonb), cast(:model as jsonb),
                    cast(:checkpoint as jsonb), cast(:measured as jsonb)
                )
                """
            ),
            {
                "id": sb["id"],
                "class_id": sb["class_id"],
                "code": sb["code"],
                "label": sb["label"],
                "licence_track": sb["licence_track"],
                "status": sb["status"],
                "tokeniser_id": sb["tokeniser_id"],
                "run_spec_id": sb["run_spec_id"],
                "want_run_id": sb["want_run_id"],
                "supersedes": sb["supersedes"],
                "variant": json.dumps(sb["variant"], sort_keys=True),
                "model": json.dumps(sb["model"], sort_keys=True),
                "checkpoint": json.dumps(sb["checkpoint"], sort_keys=True),
                "measured": json.dumps(sb["measured"], sort_keys=True),
            },
        )

    # ---- 6. Add `ship_base_id` & `licence_track` to `fleet.runs` and `fleet.model_variants` ----
    conn.execute(text("ALTER TABLE fleet.runs ADD COLUMN IF NOT EXISTS ship_base_id text"))
    conn.execute(text("ALTER TABLE fleet.runs ADD COLUMN IF NOT EXISTS licence_track text"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'runs_ship_base_id_fkey' AND conrelid = 'fleet.runs'::regclass
                ) THEN
                    ALTER TABLE fleet.runs
                      ADD CONSTRAINT runs_ship_base_id_fkey
                      FOREIGN KEY (ship_base_id) REFERENCES fleet.ship_bases(id) ON DELETE SET NULL;
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'runs_licence_track_check' AND conrelid = 'fleet.runs'::regclass
                ) THEN
                    ALTER TABLE fleet.runs
                      ADD CONSTRAINT runs_licence_track_check
                      CHECK (licence_track IS NULL OR licence_track IN ('research', 'commercial'));
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS runs_ship_base_idx ON fleet.runs (ship_base_id)"))

    for rid, (sbid, ltrack) in RUN_BASE_BINDINGS.items():
        conn.execute(
            text("UPDATE fleet.runs SET ship_base_id = :sbid, licence_track = :lt WHERE run_id = :rid"),
            {"rid": rid, "sbid": sbid, "lt": ltrack},
        )
    # Also bind chartered sibling runs on 70m@c29 / 70m@c30 / 7m@c9 / 7m@c7 / 300k@c22
    conn.execute(
        text(
            """
            UPDATE fleet.runs
            SET ship_base_id = CASE
                    WHEN spec_chartered_size = '50m' AND spec_chartered_version = '30' THEN 'edith-cowan-base-b'
                    WHEN spec_chartered_size = '50m' AND spec_chartered_version = '29' THEN 'edith-cowan-base-a'
                    WHEN spec_chartered_size = '9m'  AND spec_chartered_version = '9'  THEN 'ned-kelly-7m-base-a'
                    WHEN spec_chartered_size = '9m'  AND spec_chartered_version = '7'  THEN 'ned-kelly-7m-c7'
                    WHEN spec_chartered_size = '300k' AND spec_chartered_version = '22' THEN 'ned-kelly-400k-c22'
                    ELSE ship_base_id
                END,
                licence_track = COALESCE(
                    licence_track,
                    CASE
                        WHEN spec_chartered_size = '50m' AND spec_chartered_version = '30' THEN 'commercial'
                        WHEN spec_chartered_size IN ('50m', '9m', '300k') THEN 'research'
                        ELSE NULL
                    END
                )
            WHERE ship_base_id IS NULL AND spec_chartered_size IS NOT NULL
            """
        )
    )

    conn.execute(text("ALTER TABLE fleet.model_variants ADD COLUMN IF NOT EXISTS ship_base_id text"))
    conn.execute(text("ALTER TABLE fleet.model_variants ADD COLUMN IF NOT EXISTS licence_track text"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'model_variants_ship_base_id_fkey' AND conrelid = 'fleet.model_variants'::regclass
                ) THEN
                    ALTER TABLE fleet.model_variants
                      ADD CONSTRAINT model_variants_ship_base_id_fkey
                      FOREIGN KEY (ship_base_id) REFERENCES fleet.ship_bases(id) ON DELETE SET NULL;
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'model_variants_licence_track_check' AND conrelid = 'fleet.model_variants'::regclass
                ) THEN
                    ALTER TABLE fleet.model_variants
                      ADD CONSTRAINT model_variants_licence_track_check
                      CHECK (licence_track IS NULL OR licence_track IN ('research', 'commercial'));
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS model_variants_ship_base_idx ON fleet.model_variants (ship_base_id)"))

    conn.execute(
        text(
            """
            CREATE OR REPLACE FUNCTION fleet.model_variants_check_ship_base() RETURNS trigger
            LANGUAGE plpgsql AS $$
            DECLARE
                v_kind text;
                v_base_model_key text;
                v_base_track text;
            BEGIN
                SELECT kind INTO v_kind FROM fleet.models WHERE model_key = NEW.model_key;
                IF v_kind = 'outside' AND NEW.ship_base_id IS NOT NULL THEN
                    RAISE EXCEPTION 'outside model variant % cannot reference fleet.ship_bases (%)', NEW.variant_key, NEW.ship_base_id;
                END IF;
                IF NEW.ship_base_id IS NOT NULL THEN
                    SELECT sc.model_key, sb.licence_track
                      INTO v_base_model_key, v_base_track
                      FROM fleet.ship_bases sb
                      JOIN fleet.ship_classes sc ON sc.id = sb.class_id
                     WHERE sb.id = NEW.ship_base_id;
                    IF v_base_model_key IS DISTINCT FROM NEW.model_key THEN
                        RAISE EXCEPTION 'model_variant % (model_key=%) cannot bind to ship_base % (model_key=%)',
                            NEW.variant_key, NEW.model_key, NEW.ship_base_id, v_base_model_key;
                    END IF;
                    IF NEW.licence_track = 'commercial' AND v_base_track <> 'commercial' THEN
                        RAISE EXCEPTION 'commercial model_variant % cannot branch from non-commercial ship_base % (track=%)',
                            NEW.variant_key, NEW.ship_base_id, v_base_track;
                    END IF;
                    IF NEW.licence_track IS NULL THEN
                        NEW.licence_track := v_base_track;
                    END IF;
                END IF;
                RETURN NEW;
            END $$;
            """
        )
    )
    conn.execute(text("DROP TRIGGER IF EXISTS model_variants_check_ship_base ON fleet.model_variants"))
    conn.execute(
        text(
            """
            CREATE TRIGGER model_variants_check_ship_base
                BEFORE INSERT OR UPDATE ON fleet.model_variants
                FOR EACH ROW EXECUTE FUNCTION fleet.model_variants_check_ship_base()
            """
        )
    )

    # Backfill `ship_base_id` and `licence_track` across all `kind = 'ship'` rows in `fleet.model_variants`
    conn.execute(
        text(
            """
            UPDATE fleet.model_variants mv
            SET ship_base_id = sb.id,
                licence_track = COALESCE(mv.licence_track, sb.licence_track)
            FROM fleet.ship_classes sc
            JOIN fleet.ship_bases sb ON sb.class_id = sc.id
            WHERE sc.model_key = mv.model_key
              AND sb.code = mv.base
            """
        )
    )

    # ---- 7. Refresh `fleet.leaderboard` view with `ship_base_id` & `licence_track` ----
    conn.execute(text("DROP VIEW IF EXISTS fleet.leaderboard"))
    conn.execute(
        text(
            """
            CREATE VIEW fleet.leaderboard AS
            WITH latest_primary AS (
                SELECT DISTINCT ON (s.benchmark_key, s.variant_key)
                    s.benchmark_key,
                    s.model_key,
                    s.variant_key,
                    s.step,
                    s.metric,
                    s.value,
                    s.se,
                    s.n,
                    s.benchmark_version,
                    s.clean,
                    s.source,
                    s.read_at
                FROM fleet.scores s
                JOIN fleet.benchmarks b
                  ON b.key = s.benchmark_key
                 AND b.primary_metric = s.metric
                ORDER BY s.benchmark_key, s.variant_key, s.step DESC, s.read_at DESC
            )
            SELECT
                b.key AS benchmark_key,
                b.name AS benchmark_name,
                b.publisher,
                b.category,
                b.primary_metric,
                b.better,
                RANK() OVER (
                    PARTITION BY b.key
                    ORDER BY CASE WHEN b.better = 'lower' THEN lp.value ELSE -lp.value END ASC
                ) AS rank,
                m.model_key,
                v.variant_key,
                m.kind,
                m.name AS model_name,
                m.org,
                COALESCE(v.params_m, m.params_m) AS params_m,
                v.base,
                v.tuning,
                v.run_id,
                v.hf_repo,
                CASE WHEN lp.step < 0 THEN NULL ELSE lp.step END AS step,
                lp.value,
                lp.se,
                lp.n,
                lp.clean,
                lp.read_at,
                v.ship_base_id,
                v.licence_track
            FROM latest_primary lp
            JOIN fleet.benchmarks b ON b.key = lp.benchmark_key
            JOIN fleet.model_variants v ON v.variant_key = lp.variant_key
            JOIN fleet.models m ON m.model_key = v.model_key
            """
        )
    )


def downgrade() -> None:
    conn = op.get_bind()

    conn.execute(text("DROP VIEW IF EXISTS fleet.leaderboard"))
    conn.execute(
        text(
            """
            CREATE VIEW fleet.leaderboard AS
            WITH latest_primary AS (
                SELECT DISTINCT ON (s.benchmark_key, s.variant_key)
                    s.benchmark_key, s.model_key, s.variant_key, s.step, s.metric,
                    s.value, s.se, s.n, s.benchmark_version, s.clean, s.source, s.read_at
                FROM fleet.scores s
                JOIN fleet.benchmarks b ON b.key = s.benchmark_key AND b.primary_metric = s.metric
                ORDER BY s.benchmark_key, s.variant_key, s.step DESC, s.read_at DESC
            )
            SELECT
                b.key AS benchmark_key, b.name AS benchmark_name, b.publisher, b.category,
                b.primary_metric, b.better,
                RANK() OVER (
                    PARTITION BY b.key
                    ORDER BY CASE WHEN b.better = 'lower' THEN lp.value ELSE -lp.value END ASC
                ) AS rank,
                m.model_key, v.variant_key, m.kind, m.name AS model_name, m.org,
                COALESCE(v.params_m, m.params_m) AS params_m,
                v.base, v.tuning, v.run_id, v.hf_repo,
                CASE WHEN lp.step < 0 THEN NULL ELSE lp.step END AS step,
                lp.value, lp.se, lp.n, lp.clean, lp.read_at
            FROM latest_primary lp
            JOIN fleet.benchmarks b ON b.key = lp.benchmark_key
            JOIN fleet.model_variants v ON v.variant_key = lp.variant_key
            JOIN fleet.models m ON m.model_key = v.model_key
            """
        )
    )

    conn.execute(text("DROP TRIGGER IF EXISTS model_variants_check_ship_base ON fleet.model_variants"))
    conn.execute(text("DROP FUNCTION IF EXISTS fleet.model_variants_check_ship_base()"))
    conn.execute(text("DROP INDEX IF EXISTS fleet.model_variants_ship_base_idx"))
    conn.execute(text("ALTER TABLE fleet.model_variants DROP CONSTRAINT IF EXISTS model_variants_licence_track_check"))
    conn.execute(text("ALTER TABLE fleet.model_variants DROP CONSTRAINT IF EXISTS model_variants_ship_base_id_fkey"))
    conn.execute(text("ALTER TABLE fleet.model_variants DROP COLUMN IF EXISTS licence_track"))
    conn.execute(text("ALTER TABLE fleet.model_variants DROP COLUMN IF EXISTS ship_base_id"))

    conn.execute(text("DROP INDEX IF EXISTS fleet.runs_ship_base_idx"))
    conn.execute(text("ALTER TABLE fleet.runs DROP CONSTRAINT IF EXISTS runs_licence_track_check"))
    conn.execute(text("ALTER TABLE fleet.runs DROP CONSTRAINT IF EXISTS runs_ship_base_id_fkey"))
    conn.execute(text("ALTER TABLE fleet.runs DROP COLUMN IF EXISTS licence_track"))
    conn.execute(text("ALTER TABLE fleet.runs DROP COLUMN IF EXISTS ship_base_id"))

    conn.execute(text("DELETE FROM fleet.ship_bases"))
    conn.execute(text("DELETE FROM fleet.ship_classes"))
    conn.execute(text("DROP INDEX IF EXISTS fleet.ship_bases_active_track_uidx"))
    conn.execute(text("DROP INDEX IF EXISTS fleet.ship_bases_run_id_idx"))
    conn.execute(text("DROP INDEX IF EXISTS fleet.ship_bases_tokeniser_idx"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_base_licence_track"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_base_provenance"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_bases_tokeniser_id_fkey"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_bases_run_spec_id_fkey"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_bases_run_id_fkey"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP CONSTRAINT IF EXISTS ship_base_status"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ALTER COLUMN status SET DEFAULT 'recommended'"))
    conn.execute(
        text("ALTER TABLE fleet.ship_bases ADD CONSTRAINT ship_base_status CHECK (status IN ('control', 'recommended', 'retired'))")
    )
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP COLUMN IF EXISTS run_id"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP COLUMN IF EXISTS run_spec_id"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP COLUMN IF EXISTS tokeniser_id"))
    conn.execute(text("ALTER TABLE fleet.ship_bases DROP COLUMN IF EXISTS licence_track"))
    conn.execute(text("ALTER TABLE fleet.ship_bases ADD COLUMN IF NOT EXISTS charter jsonb NOT NULL DEFAULT '{}'::jsonb"))

    conn.execute(text("ALTER TABLE fleet.ship_classes DROP CONSTRAINT IF EXISTS ship_classes_model_key_fkey"))
    conn.execute(text("ALTER TABLE fleet.ship_classes DROP CONSTRAINT IF EXISTS ship_classes_model_key_key"))
    conn.execute(text("ALTER TABLE fleet.ship_classes DROP COLUMN IF EXISTS model_key"))

    conn.execute(text("ALTER TABLE fleet.ships ADD COLUMN IF NOT EXISTS base_key text"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_s1_ships_base_key ON fleet.ships (base_key)"))

    op.create_table(
        "families",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("about", sa.Text(), nullable=False, server_default=""),
        sa.Column("aim", sa.Text(), nullable=False, server_default=""),
        sa.Column("goals", sa.Text(), nullable=False, server_default="[]"),
        schema="fleet",
    )
    op.create_table(
        "bases",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("family", sa.Text(), nullable=False),
        sa.Column("size", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("corpus", sa.Text(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False, server_default="charter"),
        sa.Column("parent_key", sa.Text(), nullable=True),
        sa.Column("hull", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("tokeniser_id", sa.Text(), nullable=True),
        sa.Column("corpus_version", sa.Text(), nullable=False, server_default=""),
        sa.Column("superseded_by", sa.Text(), nullable=True),
        sa.Column("why", sa.Text(), nullable=False, server_default=""),
        sa.Column("aim", sa.Text(), nullable=False, server_default=""),
        sa.Column("bar", sa.Text(), nullable=False, server_default=""),
        sa.Column("metric", sa.Text(), nullable=False, server_default=""),
        sa.Column("better", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False, server_default="current"),
        schema="fleet",
    )
    op.create_table(
        "base_values",
        sa.Column("base_key", sa.Text(), primary_key=True),
        sa.Column("param", sa.Text(), primary_key=True),
        sa.Column("value", postgresql.JSONB(), nullable=True),
        sa.Column("state", sa.Text(), nullable=False, server_default="default"),
        sa.Column("evidence_arm", sa.Text(), nullable=True),
        sa.Column("evidence_runs", postgresql.ARRAY(sa.Text()), nullable=False, server_default="{}"),
        sa.Column("signed_by", sa.Text(), nullable=True),
        sa.Column("signed_words", sa.Text(), nullable=True),
        sa.Column("signed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        schema="fleet",
    )
    op.create_table(
        "base_options",
        sa.Column("base_key", sa.Text(), primary_key=True),
        sa.Column("option", sa.Text(), primary_key=True),
        sa.Column("value", postgresql.JSONB(), nullable=True),
        sa.Column("state", sa.Text(), nullable=False, server_default="open"),
        sa.Column("policy", sa.Text(), nullable=True),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        sa.CheckConstraint("state IN ('open', 'locked')", name="base_options_state_check"),
        schema="fleet",
    )
    op.create_table(
        "base_corpora",
        sa.Column("base_key", sa.Text(), primary_key=True),
        sa.Column("stage", sa.Text(), primary_key=True),
        sa.Column("corpus", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        schema="fleet",
    )
    op.create_table(
        "s3_base_policies",
        sa.Column("base_key", sa.Text(), primary_key=True),
        sa.Column("policy", sa.Text(), primary_key=True),
        sa.Column("decision", sa.Text(), nullable=True),
        sa.Column("statement_sha", sa.Text(), nullable=False),
        sa.Column("enforced", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("pinned_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="metasystem",
    )
    op.create_table(
        "s5_base_approvals",
        sa.Column("base_key", sa.Text(), primary_key=True),
        sa.Column("approved_by", sa.Text(), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("words", sa.Text(), nullable=False),
        schema="metasystem",
    )

    conn.execute(
        text("UPDATE metasystem.s5_policies SET statement = :was WHERE key = 'fitout' AND statement = :now"),
        {"was": FITOUT_WAS, "now": FITOUT_NOW},
    )
    conn.execute(text("ALTER TABLE fleet.charter_variants DROP CONSTRAINT IF EXISTS charter_variants_model_check"))
    conn.execute(
        text(
            "ALTER TABLE fleet.charter_variants ADD CONSTRAINT charter_variants_model_check "
            "CHECK (model IS NULL OR model IN ('ned-kelly', 'edith-cowan', 'fred-emery'))"
        )
    )
    conn.execute(text("ALTER TABLE fleet.charters DROP COLUMN IF EXISTS version_floor"))
