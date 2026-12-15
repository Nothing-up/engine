"""Authoritative Factory capability manifest shared by Web, Mac/PC Desktop, TUI, and CI parity tests.

Every user-facing Factory surface, experiment axis, fine-tune method, and API endpoint is declared
once here so Web, Desktop (Tauri), and TUI stay in lockstep without duplicating domain catalogues.
"""

from __future__ import annotations

from typing import Any

from nothingup import __version__
from nothingup.eval.multimodal import MULTIMODAL_EVAL_SUITES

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
    "post-train": {
        "label": "Post-Training Method",
        "arms": ["lora-sft", "full-sft", "rlvr-grpo"],
        "description": "Compare LoRA SFT, Full SFT, and verifiable-reward RLVR on a fixed base model.",
    },
}

SHIP_CLASSES: list[dict[str, Any]] = [
    {"id": "ned-7m", "label": "Ned Kelly 7M", "params_m": 7, "tier": "local"},
    {"id": "edith-70m", "label": "Edith Cowan 70M", "params_m": 70, "tier": "edge"},
    {"id": "emery-500m", "label": "Fred Emery 500M", "params_m": 500, "tier": "mobile", "aliases": ["emery-300m"]},
    {"id": "onprem-1b", "label": "On-Premise 1B", "params_m": 1000, "tier": "on-premise"},
]

OPENSHELL_POSTURES: dict[str, dict[str, Any]] = {
    "airgapped": {
        "network_mode": "deny_all",
        "egress": [],
        "description": "Zero outbound network, read-only weights, brokered credentials only.",
    },
    "brokered-api": {
        "network_mode": "allowlist",
        "egress": ["api.internal.local:443"],
        "description": "Read-only weights with outbound egress limited to an explicit broker allowlist.",
    },
    "developer": {
        "network_mode": "allowlist",
        "egress": ["localhost:*"],
        "description": "Local loopback inspection with read-only weights and passport verification.",
    },
}


def render_openshell_policy_yaml(model: str = "edith-70m", posture: str = "airgapped") -> str:
    """Render canonical NVIDIA OpenShell `SandboxPolicy` YAML (shared by Web, Desktop, and TUI)."""
    meta = OPENSHELL_POSTURES.get(posture, OPENSHELL_POSTURES["airgapped"])
    egress = meta["egress"]
    egress_yaml = "[]" if not egress else "\n" + "\n".join(f"      - {h}" for h in egress)
    safe_name = "".join(c if c.isalnum() or c == "-" else "-" for c in model.lower()).strip("-") or "model"
    return (
        "apiVersion: openshell.nvidia.com/v1alpha1\n"
        "kind: SandboxPolicy\n"
        "metadata:\n"
        f"  name: nothingup-{safe_name}-{posture}\n"
        "spec:\n"
        f"  model: {model}\n"
        f"  posture: {posture}\n"
        "  filesystem:\n"
        "    readOnly:\n"
        "      - /weights\n"
        "      - /passport/model-passport.json\n"
        "    writable:\n"
        "      - /tmp/sandbox\n"
        "  network:\n"
        f"    mode: {meta['network_mode']}\n"
        f"    allowEgress: {egress_yaml}\n"
        "  credentials:\n"
        "    brokeredOnly: true\n"
        "    mountEnvSecrets: false\n"
        "  audit:\n"
        "    requirePassportHash: true\n"
        "    logFormat: jsonl\n\n"
        "# Launch command:\n"
        f"# openshell sandbox run --policy openshell-policy.yaml -- nothingup infer {model}\n"
    )

MODALITIES: list[dict[str, Any]] = [
    {
        "id": "text",
        "label": "Text",
        "backends": ["mlx", "torch"],
        "hf_finetune": True,
        "scratch": True,
    },
    {
        "id": "image",
        "label": "Vision (Image + Text)",
        "backends": ["mlx", "torch"],
        "hf_finetune": True,
        "scratch": False,
        "mlx_runner": "mlx_vlm",
    },
    {
        "id": "audio",
        "label": "Audio (Speech/Sound + Text)",
        "backends": ["torch"],
        "hf_finetune": True,
        "scratch": False,
    },
]

MULTIMODAL_TRAIN_SCOPES: list[dict[str, Any]] = [
    {
        "id": "decoder_and_projector",
        "label": "Text Decoder + Multimodal Projector (Recommended)",
        "about": "Keeps vision/audio encoders frozen while adapting the multimodal connector and text decoder.",
    },
    {
        "id": "decoder_only",
        "label": "Text Decoder Only",
        "about": "Freezes vision/audio encoders and projectors; lowest VRAM and safest for text-heavy adaptation.",
    },
    {
        "id": "all_towers",
        "label": "All Towers (Encoders + Projector + Decoder)",
        "about": "Unfreezes vision/audio encoders alongside the decoder for specialized imagery or acoustic domains.",
    },
]

FINETUNE_METHODS: list[dict[str, Any]] = [
    {"id": "lora", "label": "LoRA (Low-Rank Adapter)", "local_supported": True, "hf_supported": True, "modalities": ["text", "image", "audio"]},
    {"id": "full_sft", "label": "Full SFT (All Weights)", "local_supported": True, "hf_supported": True, "modalities": ["text", "image", "audio"]},
    {"id": "rlvr", "label": "RLVR / GRPO (Verifiable Rewards)", "local_supported": False, "hf_supported": False, "modalities": ["text"]},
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
    "ship_classes": SHIP_CLASSES,
    "experiment_axes": EXPERIMENT_AXES,
    "finetune_methods": FINETUNE_METHODS,
    "modalities": MODALITIES,
    "multimodal_train_scopes": MULTIMODAL_TRAIN_SCOPES,
    "multimodal_eval_suites": list(MULTIMODAL_EVAL_SUITES),
    "openshell_postures": list(OPENSHELL_POSTURES.keys()),
}


def get_capabilities(*, local_mode: bool = True) -> dict[str, Any]:
    """Return the Factory capability manifest with live mode metadata."""
    return {
        **FACTORY_CAPABILITIES,
        "local_mode": local_mode,
        "surface_ids": [s["id"] for s in FACTORY_SURFACES],
    }
