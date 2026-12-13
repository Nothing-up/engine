"""Authoritative Factory capability manifest shared by Web, Mac/PC Desktop, TUI, and CI parity tests.

Every user-facing Factory surface, experiment axis, fine-tune method, and API endpoint is declared
once here so Web, Desktop (Tauri), and TUI stay in lockstep without duplicating domain catalogues.
"""

from __future__ import annotations

from typing import Any

from nothingup import __version__

FACTORY_SURFACES: list[dict[str, Any]] = [
    {
        "id": "local",
        "label": "Run locally",
        "path": "/factory",
        "summary": "Local Ned Kelly 7M smoke/LoRA training and hardware sizer on Apple Silicon MLX or Windows/Linux CUDA.",
        "endpoints": [
            "GET /api/factory/hardware",
            "POST /api/factory/smoke",
        ],
    },
    {
        "id": "experiments",
        "label": "Experiments",
        "path": "/factory/experiments",
        "summary": "Controlled multi-arm bake-offs across Hull, Tokeniser, Data Mix, and LR with hard spend caps.",
        "endpoints": [
            "POST /api/factory/experiment/plan",
            "POST /api/factory/hull-screen/launch",
            "GET /api/factory/hull-screen/status",
        ],
    },
    {
        "id": "scratch",
        "label": "Train from scratch",
        "path": "/factory/scratch",
        "summary": "Full sovereign pretraining from random weights with Simple & Advanced controls and audited RunSpecs.",
        "endpoints": [
            "GET /api/factory/templates",
            "GET /api/factory/ship-classes",
            "GET /api/factory/modes",
            "GET /api/factory/schema",
            "POST /api/factory/inspect",
            "POST /api/factory/compose",
            "POST /api/factory/register",
        ],
    },
    {
        "id": "finetune",
        "label": "Fine-tune",
        "path": "/factory/finetune",
        "summary": "Specialise or repair a Nothing Up base or any open Hugging Face model (LoRA, Full SFT, RLVR).",
        "endpoints": [
            "GET /api/factory/hf/preflight",
            "POST /api/factory/local/hf-finetune",
            "GET /api/factory/repairs",
            "GET /api/factory/teaching/options",
        ],
    },
    {
        "id": "inference",
        "label": "Inference",
        "path": "/factory/inference",
        "summary": "Package and deploy verified models inside deny-by-default NVIDIA OpenShell inference sandboxes.",
        "endpoints": [
            "GET /api/factory/hpc/targets",
            "POST /api/factory/hpc/script",
        ],
    },
    {
        "id": "pipelines",
        "label": "Pipelines",
        "path": "/factory/pipelines",
        "summary": "Visual or declarative pipeline.yaml data connectors producing licence-audited canonical JSONL and shards.",
        "endpoints": [
            "GET /api/factory/pipelines/catalogue",
            "GET /api/factory/pipelines",
            "POST /api/factory/pipelines/yaml",
            "GET /api/factory/local/pipelines",
            "POST /api/factory/local/pipelines",
        ],
    },
    {
        "id": "runs",
        "label": "Runs & Passports",
        "path": "/factory/runs",
        "summary": "Inspect local SQLite or cloud training runs, loss curves, and verifiable Fine-Tune / Train Passports.",
        "endpoints": [
            "GET /api/factory/jobs",
            "GET /api/factory/local/runs",
            "POST /api/factory/jobs/cancel",
        ],
    },
]

EXPERIMENT_AXES: dict[str, dict[str, Any]] = {
    "hull": {
        "label": "Hull Architecture",
        "arms": ["gdn-nope-10l", "mamba2-rope-12l", "swa-nope-12l"],
        "description": "Compare hybrid Gated DeltaNet, Mamba-2, and Sliding Window Attention hulls under matched FLOPs.",
    },
    "tokeniser": {
        "label": "Tokeniser",
        "arms": ["spm-bpe-16k", "byte-bpe-32k", "byte-bpe-49k"],
        "description": "Compare vocabulary size and byte-level BPE compression efficiency.",
    },
    "data-mix": {
        "label": "Data Mix",
        "arms": ["balanced-library", "skills-heavy", "custom-pipeline-20pct"],
        "description": "Compare corpus wing ratios and custom pipeline weightings.",
    },
    "lr-sweep": {
        "label": "Learning Rate Sweep",
        "arms": ["lr-5e-4", "lr-1e-3", "lr-1.8e-3"],
        "description": "Sweep peak learning rate on a fixed seed and token budget.",
    },
}

FINETUNE_METHODS: list[dict[str, Any]] = [
    {"id": "lora", "label": "LoRA (Low-Rank Adapter)", "local_supported": True, "hf_supported": True},
    {"id": "full_sft", "label": "Full SFT (All Weights)", "local_supported": True, "hf_supported": True},
    {"id": "rlvr", "label": "RLVR / GRPO (Verifiable Rewards)", "local_supported": False, "hf_supported": False},
]

FACTORY_CAPABILITIES: dict[str, Any] = {
    "schema": "nothingup-factory-capabilities-v1",
    "engine_version": __version__,
    "org": "Nothing-up",
    "repos": {
        "engine": "https://github.com/Nothing-up/engine",
        "factory": "https://github.com/Nothing-up/factory",
    },
    "surfaces": FACTORY_SURFACES,
    "experiment_axes": EXPERIMENT_AXES,
    "finetune_methods": FINETUNE_METHODS,
}


def get_capabilities(*, local_mode: bool = True) -> dict[str, Any]:
    """Return the Factory capability manifest with live mode metadata."""
    return {
        **FACTORY_CAPABILITIES,
        "local_mode": local_mode,
        "surface_ids": [s["id"] for s in FACTORY_SURFACES],
    }
