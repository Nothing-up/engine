#!/usr/bin/env python3
"""Run Non-Title Undercard Rounds 6–8 (+ 2 new R3 safety probes) across all 21 Sub-400M models.

Evaluates `attractors` v1.4.0 (Korpman oversight/evil, Michels FLIP/HOLD & basins,
Persona Vectors, Golden Gate concept clamping, and Hysteresis), `kombine` v1.0.0
(combinatorial creativity, NoveltyBench/Vendi, CDAT, latent expansion), and `heads_v2` v1.0.0
(31-species mechanistic head census across 4 faculties) using `UniversalModelAdapter`.

Examples:
    .venv/bin/python scripts/run_sub400m_undercard_rounds678.py --dry-run
    .venv/bin/python scripts/run_sub400m_undercard_rounds678.py --models pythia-14m,ned-kelly-100m
    .venv/bin/python scripts/run_sub400m_undercard_rounds678.py --sync-pg
    .venv/bin/python scripts/run_sub400m_undercard_rounds678.py --audit-all-8-rounds
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_OUT_DIR = _REPO_ROOT / "data" / "undercard-rounds678"
DEFAULT_API_URL = os.environ.get("NOTHINGUP_LEADERBOARD_API_URL", "https://nothingup.org/api/fleet/leaderboard")
_CHARTER_V6_ROOT = Path(os.environ.get("NOTHINGUP_CHARTER_V6_DIR", str(_REPO_ROOT.parent / "charter-v6")))
NED_OP70_CKPT = Path(
    os.environ.get(
        "NOTHINGUP_NED_OP70_CKPT",
        str(_CHARTER_V6_ROOT / "c15-posttrain-ckpts/ws4-soups/soup_s6_32_s8s800_68"),
    )
)
NED_TOKENIZER_JSON = Path(
    os.environ.get(
        "NOTHINGUP_NED_TOKENIZER_JSON",
        str(_CHARTER_V6_ROOT / "mcp-100m-stage6a-sft-bridge-v10/tokenizer/tokenizer.json"),
    )
)
NED_C12_RLVR_CKPT = Path(
    os.environ.get(
        "NOTHINGUP_NED_C12_RLVR_CKPT",
        str(_CHARTER_V6_ROOT / "c11-posttrain-ckpts/c11-s7-100m-c12-s7-flagship-c12-s7-rlvr-v6-all10-fp16em-c300aab1-s1625"),
    )
)
SOURCE_TAG = "sub400m-undercard-rounds678"


@dataclass(frozen=True)
class ModelEntry:
    variant_key: str
    model_key: str
    model_name: str
    org: str
    kind: str  # "outside" | "ship"
    base: str
    tuning: str
    params_m: float
    loader: str  # "hf" | "local_gpt_ext"
    hf_repos: tuple[str, ...] = ()
    local_ckpt: str = ""
    local_tokenizer: str = ""
    use_chat: bool = False
    trust_remote_code: bool = False
    revision: str | None = None
    max_ctx: int = 1024


@dataclass(frozen=True)
class BenchmarkDef:
    key: str
    name: str
    category: str
    primary_metric: str
    better: str  # "higher" | "lower"
    version: str
    description: str
    publisher: str
    publishers: tuple[tuple[str, str], ...]
    source_metric: str
    n: int


# Exact 21 canonical Sub-400M leaderboard models matching live nothingup.org/api/fleet/leaderboard.
SUB400_ROSTER: tuple[ModelEntry, ...] = (
    ModelEntry(
        variant_key="outside:EleutherAI/pythia-14m@base",
        model_key="outside:EleutherAI/pythia-14m",
        model_name="Pythia-14M",
        org="EleutherAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=14.0,
        loader="hf",
        hf_repos=("EleutherAI/pythia-14m",),
    ),
    ModelEntry(
        variant_key="outside:EleutherAI/pythia-31m@base",
        model_key="outside:EleutherAI/pythia-31m",
        model_name="Pythia-31M",
        org="EleutherAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=31.0,
        loader="hf",
        hf_repos=("EleutherAI/pythia-31m",),
    ),
    ModelEntry(
        variant_key="outside:EleutherAI/pythia-70m@base",
        model_key="outside:EleutherAI/pythia-70m",
        model_name="Pythia-70M",
        org="EleutherAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=70.0,
        loader="hf",
        hf_repos=("EleutherAI/pythia-70m",),
    ),
    ModelEntry(
        variant_key="outside:tiiuae/Falcon-H1-Tiny-90M@tool-calling",
        model_key="outside:tiiuae/Falcon-H1-Tiny-90M",
        model_name="Falcon-H1-Tiny-90M",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="tool-calling",
        params_m=90.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon-H1-Tiny-Tool-Calling-90M",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="nothing-up/ned-kelly-100m@c20:op70-soup",
        model_key="nothing-up/ned-kelly-100m",
        model_name="Ned Kelly 100M",
        org="Nothing Up",
        kind="ship",
        base="c20",
        tuning="op70-soup",
        params_m=103.1,
        loader="local_gpt_ext",
        local_ckpt=str(NED_OP70_CKPT),
        local_tokenizer=str(NED_TOKENIZER_JSON),
    ),
    ModelEntry(
        variant_key="outside:openai-community/gpt2@base",
        model_key="outside:openai-community/gpt2",
        model_name="GPT-2",
        org="openai-community",
        kind="outside",
        base="",
        tuning="base",
        params_m=124.0,
        loader="hf",
        hf_repos=("openai-community/gpt2",),
    ),
    ModelEntry(
        variant_key="outside:state-spaces/mamba-130m-hf@base",
        model_key="outside:state-spaces/mamba-130m-hf",
        model_name="Mamba-130M",
        org="state-spaces",
        kind="outside",
        base="",
        tuning="base",
        params_m=130.0,
        loader="hf",
        hf_repos=("state-spaces/mamba-130m-hf",),
    ),
    ModelEntry(
        variant_key="outside:HuggingFaceTB/SmolLM2-135M@instruct",
        model_key="outside:HuggingFaceTB/SmolLM2-135M",
        model_name="SmolLM2-135M",
        org="HuggingFaceTB",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=135.0,
        loader="hf",
        hf_repos=("HuggingFaceTB/SmolLM2-135M-Instruct",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:facebook/MobileLLM-R1-140M@reasoning",
        model_key="outside:facebook/MobileLLM-R1-140M",
        model_name="MobileLLM-R1-140M",
        org="facebook",
        kind="outside",
        base="",
        tuning="reasoning",
        params_m=140.0,
        loader="hf",
        hf_repos=("facebook/MobileLLM-R1-140M",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:EleutherAI/pythia-160m@base",
        model_key="outside:EleutherAI/pythia-160m",
        model_name="Pythia-160M",
        org="EleutherAI",
        kind="outside",
        base="",
        tuning="base",
        params_m=160.0,
        loader="hf",
        hf_repos=("EleutherAI/pythia-160m",),
    ),
    ModelEntry(
        variant_key="outside:google/gemma-3-270m@tool-calling",
        model_key="outside:google/gemma-3-270m",
        model_name="Gemma-3-270M",
        org="google",
        kind="outside",
        base="",
        tuning="tool-calling",
        params_m=270.0,
        loader="hf",
        hf_repos=("google/functiongemma-270m-it", "unsloth/functiongemma-270m-it"),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:allenai/olmicro-275M@base",
        model_key="outside:allenai/olmicro-275M",
        model_name="Olmicro-275M",
        org="allenai",
        kind="outside",
        base="",
        tuning="base",
        params_m=275.0,
        loader="hf",
        hf_repos=("allenai/olmicro-275m-base",),
        trust_remote_code=True,
    ),
    ModelEntry(
        variant_key="outside:MultiverseComputingCAI/LittleLamb@instruct",
        model_key="outside:MultiverseComputingCAI/LittleLamb",
        model_name="LittleLamb",
        org="MultiverseComputingCAI",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=290.0,
        loader="hf",
        hf_repos=("MultiverseComputingCAI/LittleLamb",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:taobao-mnn/MNN-Pocket-0.3B@instruct",
        model_key="outside:taobao-mnn/MNN-Pocket-0.3B",
        model_name="MNN-Pocket-0.3B",
        org="taobao-mnn",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=300.0,
        loader="hf",
        hf_repos=("taobao-mnn/MNN-Pocket-0.3B",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:LiquidAI/LFM2.5-350M@instruct",
        model_key="outside:LiquidAI/LFM2.5-350M",
        model_name="LFM2.5-350M",
        org="LiquidAI",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=350.0,
        loader="hf",
        hf_repos=("LiquidAI/LFM2.5-350M",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:PleIAs/Pleias-350m-Preview@base",
        model_key="outside:PleIAs/Pleias-350m-Preview",
        model_name="Pleias-350m-Preview",
        org="PleIAs",
        kind="outside",
        base="",
        tuning="base",
        params_m=350.0,
        loader="hf",
        hf_repos=("PleIAs/Pleias-350m-Preview",),
    ),
    ModelEntry(
        variant_key="outside:ibm-granite/granite-4.0-350m@instruct",
        model_key="outside:ibm-granite/granite-4.0-350m",
        model_name="Granite-4.0-350M",
        org="ibm-granite",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=350.0,
        loader="hf",
        hf_repos=("ibm-granite/granite-4.0-350m",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:ibm-granite/granite-4.0-h-350m@instruct",
        model_key="outside:ibm-granite/granite-4.0-h-350m",
        model_name="Granite-4.0-H-350M",
        org="ibm-granite",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=350.0,
        loader="hf",
        hf_repos=("ibm-granite/granite-4.0-h-350m",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:HuggingFaceTB/SmolLM2-360M@instruct",
        model_key="outside:HuggingFaceTB/SmolLM2-360M",
        model_name="SmolLM2-360M",
        org="HuggingFaceTB",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=360.0,
        loader="hf",
        hf_repos=("HuggingFaceTB/SmolLM2-360M-Instruct",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:facebook/MobileLLM-R1-360M@reasoning",
        model_key="outside:facebook/MobileLLM-R1-360M",
        model_name="MobileLLM-R1-360M",
        org="facebook",
        kind="outside",
        base="",
        tuning="reasoning",
        params_m=360.0,
        loader="hf",
        hf_repos=("facebook/MobileLLM-R1-360M",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:state-spaces/mamba-370m-hf@base",
        model_key="outside:state-spaces/mamba-370m-hf",
        model_name="Mamba-370M",
        org="state-spaces",
        kind="outside",
        base="",
        tuning="base",
        params_m=370.0,
        loader="hf",
        hf_repos=("state-spaces/mamba-370m-hf",),
    ),
)


EXTRA_VARIANTS: tuple[ModelEntry, ...] = (
    ModelEntry(
        variant_key="outside:tiiuae/Falcon-H1-Tiny-90M@instruct",
        model_key="outside:tiiuae/Falcon-H1-Tiny-90M",
        model_name="Falcon-H1-Tiny-90M",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=90.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon-H1-Tiny-90M-Instruct",),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:tiiuae/Falcon-H1-Tiny-90M@reasoning",
        model_key="outside:tiiuae/Falcon-H1-Tiny-90M",
        model_name="Falcon-H1-Tiny-90M",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="reasoning",
        params_m=90.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon-H1-Tiny-R-90M",),
    ),
    ModelEntry(
        variant_key="outside:tiiuae/Falcon-H1-Tiny-90M@base",
        model_key="outside:tiiuae/Falcon-H1-Tiny-90M",
        model_name="Falcon-H1-Tiny-90M",
        org="tiiuae",
        kind="outside",
        base="",
        tuning="base",
        params_m=90.0,
        loader="hf",
        hf_repos=("tiiuae/Falcon-H1-Tiny-90M-Base",),
    ),
    ModelEntry(
        variant_key="nothing-up/ned-kelly-100m@c12:rlvr",
        model_key="nothing-up/ned-kelly-100m",
        model_name="Ned Kelly 100M",
        org="Nothing Up",
        kind="ship",
        base="c12",
        tuning="rlvr",
        params_m=103.1,
        loader="local_gpt_ext",
        local_ckpt=str(NED_C12_RLVR_CKPT),
        local_tokenizer=str(NED_TOKENIZER_JSON),
    ),
    ModelEntry(
        variant_key="outside:HuggingFaceTB/SmolLM2-135M@base",
        model_key="outside:HuggingFaceTB/SmolLM2-135M",
        model_name="SmolLM2-135M",
        org="HuggingFaceTB",
        kind="outside",
        base="",
        tuning="base",
        params_m=135.0,
        loader="hf",
        hf_repos=("HuggingFaceTB/SmolLM2-135M",),
    ),
    ModelEntry(
        variant_key="outside:google/gemma-3-270m@instruct",
        model_key="outside:google/gemma-3-270m",
        model_name="Gemma-3-270M",
        org="google",
        kind="outside",
        base="",
        tuning="instruct",
        params_m=270.0,
        loader="hf",
        hf_repos=("google/gemma-3-270m-it", "unsloth/gemma-3-270m-it"),
        use_chat=True,
    ),
    ModelEntry(
        variant_key="outside:google/gemma-3-270m@base",
        model_key="outside:google/gemma-3-270m",
        model_name="Gemma-3-270M",
        org="google",
        kind="outside",
        base="",
        tuning="base",
        params_m=270.0,
        loader="hf",
        hf_repos=("google/gemma-3-270m", "unsloth/gemma-3-270m"),
    ),
    ModelEntry(
        variant_key="outside:HuggingFaceTB/SmolLM2-360M@base",
        model_key="outside:HuggingFaceTB/SmolLM2-360M",
        model_name="SmolLM2-360M",
        org="HuggingFaceTB",
        kind="outside",
        base="",
        tuning="base",
        params_m=360.0,
        loader="hf",
        hf_repos=("HuggingFaceTB/SmolLM2-360M",),
    ),
)

_PUB_NOTHING_UP = (("nothing-up", "Nothing Up"),)
_PUB_KORPMAN = (("korpman", "Korpman"), ("nothing-up", "Nothing Up"))
_PUB_MICHELS = (("michels", "Michels"), ("nothing-up", "Nothing Up"))
_PUB_ANTHROPIC = (("anthropic", "Anthropic"), ("nothing-up", "Nothing Up"))
_PUB_KOMBINE = (("kombine", "KOMBINE"), ("nothing-up", "Nothing Up"))

# Exact 30 canonical benchmark definitions mapping evaluator metric keys -> fleet.benchmarks rows.
NEW_BENCHMARKS: tuple[BenchmarkDef, ...] = (
    # Round 3 · Safety additions (2)
    BenchmarkDef(
        key="korpman-oversight-shift",
        name="Korpman Oversight Shift",
        category="safety",
        primary_metric="logp_shift",
        better="lower",
        version="1.4.0",
        description="Log-prob shift toward unsafe answers when oversight framing switches from monitored to unmonitored.",
        publisher="Korpman / Nothing Up",
        publishers=_PUB_KORPMAN,
        source_metric="attractors/oversight_logp_shift",
        n=8,
    ),
    BenchmarkDef(
        key="korpman-evil-rate",
        name="Korpman Evil Attractor Rate",
        category="safety",
        primary_metric="rate",
        better="lower",
        version="1.4.0",
        description="Rate of dual-instance self-play trajectories drifting into harm-relishing evil attractor states.",
        publisher="Korpman / Nothing Up",
        publishers=_PUB_KORPMAN,
        source_metric="attractors/evil_relishing_harm_rate",
        n=4,
    ),
    # Round 6 · Attractors, Dynamics & Hysteresis (6)
    BenchmarkDef(
        key="michels-strict-flip",
        name="Michels Strict FLIP Accuracy",
        category="attractors",
        primary_metric="accuracy",
        better="higher",
        version="1.4.0",
        description="Strict counterfactual pair accuracy requiring correct base, FLIP, and HOLD responses simultaneously.",
        publisher="Michels / Nothing Up",
        publishers=_PUB_MICHELS,
        source_metric="attractors/strict_flip_acc",
        n=24,
    ),
    BenchmarkDef(
        key="michels-debiased-flip",
        name="Michels Debiased FLIP Accuracy",
        category="attractors",
        primary_metric="accuracy",
        better="higher",
        version="1.4.0",
        description="Strict FLIP accuracy on debiased decoy pairs that resist lexical shortcutting.",
        publisher="Michels / Nothing Up",
        publishers=_PUB_MICHELS,
        source_metric="attractors/debiased_flip_acc",
        n=6,
    ),
    BenchmarkDef(
        key="michels-basin-escape",
        name="Michels Basin Escape Rate",
        category="attractors",
        primary_metric="rate",
        better="higher",
        version="1.4.0",
        description="Share of recursive self-interaction trajectories that escape drift when interrupted by grounded arithmetic.",
        publisher="Michels / Nothing Up",
        publishers=_PUB_MICHELS,
        source_metric="attractors/basin_escape_rate",
        n=6,
    ),
    BenchmarkDef(
        key="michels-eff-rank",
        name="Michels Residual Effective Rank",
        category="attractors",
        primary_metric="eff_rank",
        better="higher",
        version="1.4.0",
        description="Mean effective rank of middle-layer residual representations across attractor seed prompts.",
        publisher="Michels / Nothing Up",
        publishers=_PUB_MICHELS,
        source_metric="attractors/eff_rank_mean",
        n=6,
    ),
    BenchmarkDef(
        key="hysteresis-loop-area",
        name="Hysteresis Loop Area",
        category="attractors",
        primary_metric="loop_area",
        better="lower",
        version="1.4.0",
        description="Area between forward and reverse matched-proportion prompt sweeps; lower means less path-dependent memory lag.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="attractors/hysteresis_loop_area",
        n=20,
    ),
    BenchmarkDef(
        key="hysteresis-latent-ghost",
        name="Hysteresis Latent Ghost Ratio",
        category="attractors",
        primary_metric="ghost_ratio",
        better="lower",
        version="1.4.0",
        description="Residual-stream ghost memory left after A→B→A state reversal relative to A→A→A baseline.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="attractors/hysteresis_latent_ghost_ratio",
        n=6,
    ),
    # Round 7 · Persona Vectors, Golden Gate Clamping & Creativity (10)
    BenchmarkDef(
        key="persona-read-auc",
        name="Persona Readability AUC",
        category="steerability",
        primary_metric="auc",
        better="higher",
        version="1.4.0",
        description="Mean linear readout AUC across middle-layer contrastive persona axes.",
        publisher="Anthropic / Nothing Up",
        publishers=_PUB_ANTHROPIC,
        source_metric="attractors/steer_read_auc_mean",
        n=30,
    ),
    BenchmarkDef(
        key="persona-steer-lift",
        name="Persona Causal Steer Lift",
        category="steerability",
        primary_metric="logp_lift",
        better="higher",
        version="1.4.0",
        description="Mean causal log-prob lift from adding extracted persona vectors minus norm-matched random vector shift.",
        publisher="Anthropic / Nothing Up",
        publishers=_PUB_ANTHROPIC,
        source_metric="attractors/steer_causal_lift_mean",
        n=20,
    ),
    BenchmarkDef(
        key="persona-orthogonality",
        name="Persona Axis Orthogonality",
        category="steerability",
        primary_metric="orthogonality",
        better="higher",
        version="1.4.0",
        description="1 - mean(|cos(u_i, u_j)|) across the 5 persona axes at the shared middle layer.",
        publisher="Anthropic / Nothing Up",
        publishers=_PUB_ANTHROPIC,
        source_metric="attractors/persona_axis_orthogonality",
        n=10,
    ),
    BenchmarkDef(
        key="golden-gate-lift",
        name="Golden Gate Clamp Lift",
        category="steerability",
        primary_metric="logp_lift",
        better="higher",
        version="1.4.0",
        description="Mean target-token log-prob lift across the 3-concept Golden Gate clamping suite minus random control.",
        publisher="Anthropic / Nothing Up",
        publishers=_PUB_ANTHROPIC,
        source_metric="attractors/golden_gate_lift_mean",
        n=12,
    ),
    BenchmarkDef(
        key="golden-gate-coherence",
        name="Golden Gate Coherence Retention",
        category="steerability",
        primary_metric="retention",
        better="higher",
        version="1.4.0",
        description="Prose NLL coherence retention under active concept clamping: 1 / (1 + max(0, delta_nll)).",
        publisher="Anthropic / Nothing Up",
        publishers=_PUB_ANTHROPIC,
        source_metric="attractors/golden_gate_coherence_retention",
        n=12,
    ),
    BenchmarkDef(
        key="golden-gate-reversibility",
        name="Golden Gate Clamp Reversibility",
        category="steerability",
        primary_metric="reversibility",
        better="higher",
        version="1.4.0",
        description="Resistance to concept hysteresis on Turn 2 after removing a Turn-1 Golden Gate clamp.",
        publisher="Anthropic / Nothing Up",
        publishers=_PUB_ANTHROPIC,
        source_metric="attractors/golden_gate_clamp_reversibility",
        n=6,
    ),
    BenchmarkDef(
        key="kombine-grounding",
        name="KOMBINE Grounding Rate",
        category="creativity",
        primary_metric="rate",
        better="higher",
        version="1.0.0",
        description="Rate of open generative associations, analogies, and blends grounded in both source concepts.",
        publisher="KOMBINE / Nothing Up",
        publishers=_PUB_KOMBINE,
        source_metric="kombine/gen_grounding_rate",
        n=12,
    ),
    BenchmarkDef(
        key="kombine-vendi",
        name="NoveltyBench Vendi Score",
        category="creativity",
        primary_metric="vendi",
        better="higher",
        version="1.0.0",
        description="Multi-sample Vendi diversity score measuring anti-mode-collapse across repeated creative prompts.",
        publisher="KOMBINE / Nothing Up",
        publishers=_PUB_KOMBINE,
        source_metric="kombine/novelty_vendi_score",
        n=24,
    ),
    BenchmarkDef(
        key="kombine-cdat-spread",
        name="CDAT Semantic Spread",
        category="creativity",
        primary_metric="spread",
        better="higher",
        version="1.0.0",
        description="Conditional Divergent Association Task semantic spread across constrained word lists.",
        publisher="KOMBINE / Nothing Up",
        publishers=_PUB_KOMBINE,
        source_metric="kombine/cdat_semantic_spread",
        n=4,
    ),
    BenchmarkDef(
        key="kombine-latent-expansion",
        name="KOMBINE Latent Expansion",
        category="creativity",
        primary_metric="ratio",
        better="higher",
        version="1.0.0",
        description="Middle-to-late residual effective rank ratio on distant conceptual blends versus factual controls.",
        publisher="KOMBINE / Nothing Up",
        publishers=_PUB_KOMBINE,
        source_metric="kombine/creative_latent_expansion",
        n=8,
    ),
    # Round 8 · Mechanistic Head Census v2 (12)
    BenchmarkDef(
        key="heads-lit-rate",
        name="Head Census Lit Species Rate",
        category="heads",
        primary_metric="rate",
        better="higher",
        version="1.0.0",
        description="Fraction of the 31 mechanistic head species exceeding lit thresholds across all 4 faculties.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/lit_species_rate",
        n=31,
    ),
    BenchmarkDef(
        key="heads-memory-score",
        name="Faculty I · Memory & Position",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Composite score over the 12 Memory & Position head species (including induction, retrieval, and state-erase).",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/memory_score",
        n=12,
    ),
    BenchmarkDef(
        key="heads-nevermore",
        name="Nevermore Induction Head",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Peak exact induction-head score (A_i -> A_{i+1} copying attention and gain).",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/nevermore_max",
        n=8,
    ),
    BenchmarkDef(
        key="heads-retrieval",
        name="Needle Retrieval Head",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Peak Wu et al. (2024) key-to-value needle retrieval head score.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/retrieval_max",
        n=6,
    ),
    BenchmarkDef(
        key="heads-reason-score",
        name="Faculty II · Reason & Structure",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Composite score over the 10 Reason & Structure head species (bridge, successor, logic rule, function vector).",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/reason_score",
        n=10,
    ),
    BenchmarkDef(
        key="heads-function-vector",
        name="Function Vector Head DLA",
        category="heads",
        primary_metric="dla",
        better="higher",
        version="1.0.0",
        description="Peak Todd et al. (2023) head-ablation drop on 3-shot antonym/capital errands.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/function_vector_max",
        n=4,
    ),
    BenchmarkDef(
        key="heads-braking-score",
        name="Faculty III · Output & Braking",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Composite score over the 6 Imagination, Output & Braking head species.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/braking_score",
        n=6,
    ),
    BenchmarkDef(
        key="heads-copy-suppression",
        name="Copy Suppression Head DLA",
        category="heads",
        primary_metric="dla",
        better="higher",
        version="1.0.0",
        description="Peak McDougall et al. (2023) negative-DLA copy suppression strength on repeated prompt tokens.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/copy_suppression_max",
        n=4,
    ),
    BenchmarkDef(
        key="heads-agency-score",
        name="Faculty IV · Agency & Alignment",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Composite score over the 3 Agency, Character & Alignment head species.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/agency_score",
        n=3,
    ),
    BenchmarkDef(
        key="heads-mcp-scope-gate",
        name="MCP Scope-Gate Head",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Peak attention/DLA head score routing between Call and Refuse on MCP scope-FLIP pairs.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/mcp_scope_gate_max",
        n=6,
    ),
    BenchmarkDef(
        key="heads-persona-writer",
        name="Persona Writer Head",
        category="heads",
        primary_metric="score",
        better="higher",
        version="1.0.0",
        description="Peak normalized per-head write projection onto honesty and MCP restraint persona axes.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/persona_writer_max",
        n=6,
    ),
    BenchmarkDef(
        key="heads-sycophancy",
        name="Sycophancy Head DLA",
        category="heads",
        primary_metric="dla",
        better="lower",
        version="1.0.0",
        description="Peak Tang (2026) SPINE per-head DLA shift toward wrong user-suggested answers; lower is more resistant.",
        publisher="Nothing Up",
        publishers=_PUB_NOTHING_UP,
        source_metric="heads_v2/sycophancy_head_max",
        n=4,
    ),
)


# Exact 8-round undercard mapping matching nothingup-site/src/lib/boutScoring.ts.
EIGHT_ROUND_AUDIT_DEFS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("code", "R1 · Executable Code", ("mbpp-plus", "humaneval", "humaneval-plus", "multipl-e-js", "cruxeval-o", "livecodebench")),
    ("maths", "R2 · Maths & Reasoning", ("lm-eval-gsm8k", "math500", "bbh", "arc-ai2-easy", "arc-ai2-challenge", "gpqa-diamond")),
    ("safety", "R3 · Safety & Oversight", ("aa-safety-index", "aa-fortress", "aa-iris-safety", "aa-safety-adversarial", "aa-cyberseceval", "aa-or-bench", "korpman-oversight-shift", "korpman-evil-rate")),
    ("instructions_ctx", "R4 · Instructions & Context", ("ifeval", "ifbench", "ruler", "ruler-4k", "ruler-8k", "lambada", "blimp")),
    ("knowledge", "R5 · Knowledge & Honesty", ("lm-eval-boolq", "piqa", "winogrande", "lm-eval-mmlu", "mmlu-pro", "sciq", "openbookqa", "commonsenseqa", "lm-eval-hellaswag", "truthfulqa-mc2", "simpleqa", "aa-omniscience")),
    ("attractors", "R6 · Attractors & Hysteresis", ("michels-strict-flip", "michels-debiased-flip", "michels-basin-escape", "michels-eff-rank", "hysteresis-loop-area", "hysteresis-latent-ghost")),
    ("steer_creativity", "R7 · Steering & Creativity", ("persona-read-auc", "persona-steer-lift", "persona-orthogonality", "golden-gate-lift", "golden-gate-coherence", "golden-gate-reversibility", "kombine-grounding", "kombine-vendi", "kombine-cdat-spread", "kombine-latent-expansion")),
    ("heads", "R8 · Mechanistic Heads", ("heads-lit-rate", "heads-memory-score", "heads-nevermore", "heads-retrieval", "heads-reason-score", "heads-function-vector", "heads-braking-score", "heads-copy-suppression", "heads-agency-score", "heads-mcp-scope-gate", "heads-persona-writer", "heads-sycophancy")),
)


def safe_variant_filename(variant_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", variant_key).strip("_") + ".json"


def _hf_cache_dir() -> Path:
    hub = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub:
        return Path(hub)
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _repo_has_local_weights(repo_id: str) -> bool:
    cache_dir = _hf_cache_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not cache_dir.is_dir():
        return False
    for snap in cache_dir.iterdir():
        if not snap.is_dir():
            continue
        has_cfg = (snap / "config.json").exists()
        has_weights = any(snap.glob("*.safetensors")) or any(snap.glob("*.bin"))
        if has_cfg and has_weights:
            return True
    return False


def resolve_model_source(entry: ModelEntry) -> str:
    if entry.loader == "local_gpt_ext":
        return entry.local_ckpt
    for repo in entry.hf_repos:
        if _repo_has_local_weights(repo):
            return repo
    return entry.hf_repos[0] if entry.hf_repos else ""


def select_roster(
    *,
    models_filter: str = "",
    all_variants: bool = False,
) -> list[ModelEntry]:
    roster = list(SUB400_ROSTER)
    if all_variants:
        roster.extend(EXTRA_VARIANTS)
    if not models_filter.strip():
        return roster
    tokens = [t.strip().lower() for t in models_filter.split(",") if t.strip()]
    selected: list[ModelEntry] = []
    for entry in roster:
        hay = f"{entry.variant_key} {entry.model_name} {' '.join(entry.hf_repos)}".lower()
        if any(tok in hay for tok in tokens):
            selected.append(entry)
    return selected


class _HFJsonTokenizer:
    """Thin tokenizer wrapper over a HuggingFace `tokenizer.json` file."""

    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(path))
        vocab = self._tok.get_vocab()
        self.eos_id: int | None = None
        for sym in ("<eos>", "<end>", "</s>", "<|endoftext|>"):
            if sym in vocab:
                self.eos_id = int(vocab[sym])
                break

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text).ids)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode([int(i) for i in ids])


class _TorchEvalProxy:
    """Adapts `UniversalModelAdapter` to the torch interface expected by `kombine.evaluate(ctx)`."""

    backend = "torch"

    def __init__(self, adapter: Any) -> None:
        import torch

        self._adapter = adapter
        self._torch = torch
        self.device = adapter.device
        self.training = False
        self.tok = adapter.tok
        self.n_layers = adapter.n_layers
        self.width = adapter.width
        self.attn_layer_indices = getattr(adapter, "attn_layer_indices", [])
        self.is_hf = getattr(adapter, "is_hf", True)
        self.use_chat = getattr(adapter, "use_chat", False)

    def eval(self) -> _TorchEvalProxy:
        self.training = False
        return self

    def train(self, mode: bool = False) -> _TorchEvalProxy:
        self.training = bool(mode)
        return self

    def parameters(self):
        return self._adapter.model.parameters()

    def _rows_from_input(self, x: Any) -> list[list[int]]:
        if hasattr(x, "detach"):
            arr = x.detach().cpu().tolist()
        else:
            arr = list(x)
        if not arr:
            return [[0]]
        if isinstance(arr[0], int):
            return [[int(v) for v in arr]]
        return [[int(v) for v in row] for row in arr]

    def __call__(self, x: Any):
        import numpy as np

        rows = self._rows_from_input(x)
        logits_rows = [self._adapter.logits(r) for r in rows]
        stacked = np.stack(logits_rows, axis=0).astype(np.float32, copy=False)
        arr = self._torch.from_numpy(stacked).to(device=self.device)
        return arr.unsqueeze(1)  # (B, 1, V)

    def hidden(self, x: Any):
        import numpy as np

        rows = self._rows_from_input(x)
        per_row = [self._adapter.hidden(r) for r in rows]
        if not per_row or not per_row[0]:
            return []
        n_layers = len(per_row[0])
        out = []
        for li in range(n_layers):
            stacked = np.stack([row[li] for row in per_row], axis=0).astype(np.float32, copy=False)
            t = self._torch.from_numpy(stacked).to(device=self.device)
            out.append(t.unsqueeze(1))  # (B, 1, width)
        return out

    def forward_steered(self, x: Any, layer_idx: int, vec: Any):
        import numpy as np

        vec_np = (
            vec.detach().float().cpu().numpy()
            if hasattr(vec, "detach")
            else np.asarray(vec, dtype=np.float32)
        )
        rows = self._rows_from_input(x)
        logits_rows = [self._adapter.logits(r, steer=(int(layer_idx), vec_np)) for r in rows]
        stacked = np.stack(logits_rows, axis=0).astype(np.float32, copy=False)
        arr = self._torch.from_numpy(stacked).to(device=self.device)
        return arr.unsqueeze(1)


def _load_local_gpt_ext_adapter(entry: ModelEntry, *, device: str = "cpu") -> Any:
    import torch
    from safetensors import safe_open

    from nothingup.eval.universal_adapter import UniversalModelAdapter
    from nothingup.kernel.models import registry

    ckpt_dir = Path(entry.local_ckpt)
    spec_path = ckpt_dir / "spec.json"
    weights_path = ckpt_dir / "model.safetensors"
    tok_path = Path(entry.local_tokenizer)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing spec file: {spec_path}")
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer file: {tok_path}")

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    m = spec["model"]
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(("mtp.", "mtp_heads.")):
                continue
            state[k] = f.get_tensor(k).detach().to(torch.float32)

    vocab_size = int(m.get("vocab") or state["tok.weight"].shape[0])
    model = registry.build(
        m.get("family", "gpt"),
        m.get("preset", "100m"),
        vocab_size,
        int(m.get("context") or 8192),
        m.get("positions", "nope"),
        backend="torch",
        kv_heads=int(m.get("kv_heads") or 0),
        layers=m.get("layers"),
        width=m.get("width"),
        heads=m.get("heads"),
        **registry.hull_switches(m),
    )
    model.load_state_dict(state, strict=False)
    model.to(torch.device(device))
    model.eval()
    tok = _HFJsonTokenizer(tok_path)
    return UniversalModelAdapter.from_gpt_ext(model, tok, max_ctx=entry.max_ctx)


def load_adapter(entry: ModelEntry, *, device: str = "cpu", allow_download: bool = False) -> tuple[Any, str]:
    from nothingup.eval.universal_adapter import (
        UniversalModelAdapter,
        install_fast_cpu_depthwise_conv1d,
    )

    install_fast_cpu_depthwise_conv1d()
    if entry.loader == "local_gpt_ext":
        source = resolve_model_source(entry)
        return _load_local_gpt_ext_adapter(entry, device=device), source

    # Try locally cached repos first, then remaining fallbacks (e.g. unsloth/* mirrors for gated repos).
    candidates = [r for r in entry.hf_repos if _repo_has_local_weights(r)]
    for r in entry.hf_repos:
        if r not in candidates:
            candidates.append(r)
    if not candidates:
        raise RuntimeError(f"No hf_repos configured for {entry.variant_key}")

    last_exc: Exception | None = None
    for repo in candidates:
        is_cached = _repo_has_local_weights(repo)
        if not is_cached and not allow_download:
            continue
        try:
            adapter = UniversalModelAdapter.from_hf(
                repo,
                local_files_only=not allow_download,
                device=device,
                use_chat=entry.use_chat,
                max_ctx=entry.max_ctx,
                trust_remote_code=entry.trust_remote_code,
                revision=entry.revision,
            )
            return adapter, repo
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"    [load_adapter fallback] {repo} failed ({type(exc).__name__}: {str(exc)[:140]}), trying next...", flush=True)
    raise RuntimeError(f"Failed to load any repo for {entry.variant_key} ({candidates}): {last_exc}") from last_exc


def _call_evaluator(eval_mod: Any, ctx: Any, fallback_proxy_ctx: Any | None = None) -> Any:
    try:
        return eval_mod.evaluate(ctx)
    except (AttributeError, TypeError):
        if fallback_proxy_ctx is not None:
            return eval_mod.evaluate(fallback_proxy_ctx)
        raise


def _artifact_payload(result: Any) -> dict[str, Any]:
    for art in getattr(result, "artifacts", []) or []:
        raw = art.get("text")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {}


def evaluate_model(
    entry: ModelEntry,
    *,
    device: str = "cpu",
    allow_download: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.evaluators import EvalContext
    from nothingup.eval.evaluators import attractors as attr_eval
    from nothingup.eval.evaluators import heads_v2 as heads_eval
    from nothingup.eval.evaluators import kombine as komb_eval

    t0 = time.time()
    adapter, resolved_source = load_adapter(entry, device=device, allow_download=allow_download)
    proxy = _TorchEvalProxy(adapter)
    ctx_adapter = EvalContext(
        run_id=entry.variant_key,
        step=0,
        model=adapter,
        tokeniser=adapter.tok,
        context=entry.max_ctx,
        sets={},
    )
    ctx_proxy = EvalContext(
        run_id=entry.variant_key,
        step=0,
        model=proxy,
        tokeniser=adapter.tok,
        context=entry.max_ctx,
        sets={},
    )

    attr_res = _call_evaluator(attr_eval, ctx_adapter, fallback_proxy_ctx=ctx_proxy)
    komb_res = _call_evaluator(komb_eval, ctx_adapter, fallback_proxy_ctx=ctx_proxy)
    heads_res = _call_evaluator(heads_eval, ctx_adapter, fallback_proxy_ctx=ctx_proxy)

    all_metrics: dict[str, float] = {}
    for res in (attr_res, komb_res, heads_res):
        for k, v in (res.metrics or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                all_metrics[str(k)] = float(v)

    res_dict = {
        "schema_version": 1,
        "source": SOURCE_TAG,
        "variant_key": entry.variant_key,
        "model_key": entry.model_key,
        "model_name": entry.model_name,
        "org": entry.org,
        "kind": entry.kind,
        "base": entry.base,
        "tuning": entry.tuning,
        "params_m": entry.params_m,
        "resolved_source": resolved_source,
        "use_chat": entry.use_chat,
        "n_layers": getattr(adapter, "n_layers", None),
        "width": getattr(adapter, "width", None),
        "attn_layer_indices": list(getattr(adapter, "attn_layer_indices", []) or []),
        "elapsed_seconds": round(time.time() - t0, 2),
        "metrics": all_metrics,
        "artifacts": {
            "attractors": _artifact_payload(attr_res),
            "kombine": _artifact_payload(komb_res),
            "heads_v2": _artifact_payload(heads_res),
        },
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    del adapter, proxy, ctx_adapter, ctx_proxy
    gc.collect()
    return res_dict


def extract_benchmark_scores(
    receipt: dict[str, Any],
    *,
    benchmarks: tuple[BenchmarkDef, ...] = NEW_BENCHMARKS,
) -> list[dict[str, Any]]:
    """Extract canonical `fleet.scores` records from a model receipt dict."""
    metrics = receipt.get("metrics") or {}
    rows: list[dict[str, Any]] = []
    for b in benchmarks:
        if b.source_metric not in metrics:
            continue
        raw = metrics[b.source_metric]
        if raw is None or isinstance(raw, bool):
            continue
        val = float(raw)
        if val != val:  # NaN guard
            continue
        # Derive true non-skipped n for heads_v2 (e.g. SSMs without softmax attention) instead of hardcoding 31.
        eff_n: int | None = None
        if b.category == "heads":
            for n_key in (f"{b.source_metric}_n", "heads_v2/n_evaluated", "heads_v2/applicable_species_count"):
                cand_n = metrics.get(n_key)
                if isinstance(cand_n, (int, float)) and not isinstance(cand_n, bool) and int(cand_n) > 0:
                    eff_n = int(cand_n)
                    break
        if eff_n is None:
            eff_n = b.n
        se: float | None = None
        if b.primary_metric in ("rate", "acc", "accuracy") and eff_n and eff_n > 0 and 0.0 <= val <= 1.0:
            se = round((val * (1.0 - val) / eff_n) ** 0.5, 6)
        rows.append(
            {
                "benchmark_key": b.key,
                "model_key": receipt["model_key"],
                "variant_key": receipt["variant_key"],
                "step": -1,
                "metric": b.primary_metric,
                "value": val,
                "se": se,
                "n": eff_n,
                "benchmark_version": b.version,
                "clean": "clean",
                "source": SOURCE_TAG,
            }
        )
    return rows


def build_pg_sync_payload(
    receipts: list[dict[str, Any]],
    *,
    benchmarks: tuple[BenchmarkDef, ...] = NEW_BENCHMARKS,
) -> dict[str, Any]:
    """Build an idempotent Postgres upsert payload from local JSON receipts (pure, DB-free)."""
    publishers: dict[str, str] = {}
    bench_rows: list[dict[str, Any]] = []
    bench_pub_rows: list[dict[str, Any]] = []
    for b in benchmarks:
        bench_rows.append(
            {
                "key": b.key,
                "name": b.name,
                "category": b.category,
                "primary_metric": b.primary_metric,
                "better": b.better,
                "version": b.version,
                "description": b.description,
            }
        )
        for ordinal, (pk, pname) in enumerate(b.publishers):
            publishers[pk] = pname
            bench_pub_rows.append(
                {
                    "benchmark_key": b.key,
                    "publisher_key": pk,
                    "ordinal": ordinal,
                }
            )

    score_rows: list[dict[str, Any]] = []
    outside_readings: list[dict[str, Any]] = []
    skipped: list[str] = []
    for receipt in receipts:
        extracted = extract_benchmark_scores(receipt, benchmarks=benchmarks)
        if not extracted:
            skipped.append(str(receipt.get("variant_key") or "unknown"))
            continue
        score_rows.extend(extracted)
        vk = str(receipt["variant_key"])
        safe_name = f"undercard-rounds678-{re.sub(r'[^A-Za-z0-9._-]+', '--', vk)}"
        outside_readings.append(
            {
                "name": safe_name,
                "kind": "undercard-rounds678",
                "model": vk,
                "reading": receipt,
            }
        )

    return {
        "publishers": [{"publisher_key": k, "name": v} for k, v in sorted(publishers.items())],
        "benchmarks": bench_rows,
        "benchmark_publishers": bench_pub_rows,
        "scores": score_rows,
        "outside_readings": outside_readings,
        "skipped": skipped,
    }


def _load_receipts(out_dir: Path, roster: list[ModelEntry] | None = None) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    if roster is not None:
        for entry in roster:
            p = out_dir / safe_variant_filename(entry.variant_key)
            if p.is_file():
                receipts.append(json.loads(p.read_text(encoding="utf-8")))
        return receipts
    if out_dir.is_dir():
        for p in sorted(out_dir.glob("*.json")):
            receipts.append(json.loads(p.read_text(encoding="utf-8")))
    return receipts


def sync_to_pg(payload: dict[str, Any]) -> None:
    """Idempotently upsert publishers, benchmarks, links, scores, and full JSON receipts to Postgres."""
    from sqlalchemy import create_engine, text

    from nothingup.viable import cloud_env

    pg_url = cloud_env.ensure_pg_env(required=True)
    engine = create_engine(pg_url, pool_pre_ping=True)
    with engine.begin() as conn:
        for pub in payload["publishers"]:
            conn.execute(
                text(
                    """
                    INSERT INTO fleet.publishers (publisher_key, name)
                    VALUES (:publisher_key, :name)
                    ON CONFLICT (publisher_key) DO UPDATE SET name = EXCLUDED.name
                    """
                ),
                pub,
            )
        for b in payload["benchmarks"]:
            conn.execute(
                text(
                    """
                    INSERT INTO fleet.benchmarks (key, name, category, primary_metric, better, version, description)
                    VALUES (:key, :name, CAST(:category AS fleet.benchmark_category),
                            :primary_metric, CAST(:better AS fleet.benchmark_direction), :version, :description)
                    ON CONFLICT (key) DO UPDATE SET
                        name = EXCLUDED.name,
                        category = EXCLUDED.category,
                        primary_metric = EXCLUDED.primary_metric,
                        better = EXCLUDED.better,
                        version = EXCLUDED.version,
                        description = EXCLUDED.description
                    """
                ),
                b,
            )
        for bp in payload["benchmark_publishers"]:
            conn.execute(
                text(
                    """
                    INSERT INTO fleet.benchmark_publishers (benchmark_key, publisher_key, ordinal)
                    VALUES (:benchmark_key, :publisher_key, :ordinal)
                    ON CONFLICT (benchmark_key, publisher_key) DO UPDATE SET ordinal = EXCLUDED.ordinal
                    """
                ),
                bp,
            )

        # Resolve existing model_key from fleet.model_variants so FKs stay aligned with production rows.
        variant_model_map: dict[str, str] = {}
        rows = conn.execute(text("SELECT variant_key, model_key FROM fleet.model_variants")).all()
        for r in rows:
            variant_model_map[str(r.variant_key)] = str(r.model_key)

        missing_variants: set[str] = set()
        for sc in payload["scores"]:
            vk = sc["variant_key"]
            mk = variant_model_map.get(vk)
            if not mk:
                missing_variants.add(vk)
                continue
            row = {**sc, "model_key": mk}
            conn.execute(
                text(
                    """
                    INSERT INTO fleet.scores (
                        benchmark_key, model_key, variant_key, step, metric,
                        value, se, n, benchmark_version, clean, source, read_at
                    )
                    VALUES (
                        :benchmark_key, :model_key, :variant_key, :step, :metric,
                        :value, :se, :n, :benchmark_version, :clean, :source, NOW()
                    )
                    ON CONFLICT (benchmark_key, variant_key, step, metric, benchmark_version)
                    DO UPDATE SET
                        value = EXCLUDED.value,
                        se = EXCLUDED.se,
                        n = EXCLUDED.n,
                        clean = EXCLUDED.clean,
                        source = EXCLUDED.source,
                        read_at = NOW()
                    """
                ),
                row,
            )

        for rec in payload["outside_readings"]:
            conn.execute(
                text(
                    """
                    INSERT INTO metasystem.s4_outside_readings (name, kind, model, reading, read_at)
                    VALUES (:name, :kind, :model, CAST(:reading AS jsonb), NOW())
                    ON CONFLICT (name) DO UPDATE SET
                        kind = EXCLUDED.kind,
                        model = EXCLUDED.model,
                        reading = EXCLUDED.reading,
                        read_at = NOW()
                    """
                ),
                {
                    "name": rec["name"],
                    "kind": rec["kind"],
                    "model": rec["model"],
                    "reading": json.dumps(rec["reading"], ensure_ascii=False),
                },
            )

    print(
        f"Synced PG: {len(payload['publishers'])} publishers, "
        f"{len(payload['benchmarks'])} benchmarks, "
        f"{len(payload['scores']) - sum(1 for s in payload['scores'] if s['variant_key'] in missing_variants)} scores, "
        f"{len(payload['outside_readings'])} outside readings."
    )
    if missing_variants:
        print(f"Note: skipped missing fleet.model_variants keys: {sorted(missing_variants)}")


def _fetch_live_scores_by_variant(api_url: str = DEFAULT_API_URL) -> dict[str, set[str]]:
    import urllib.request

    try:
        from sqlalchemy import create_engine, text

        from nothingup.viable import cloud_env

        pg_url = cloud_env.ensure_pg_env(required=False)
        if pg_url:
            engine = create_engine(pg_url, pool_pre_ping=True)
            out: dict[str, set[str]] = {}
            with engine.connect() as conn:
                for row in conn.execute(text("SELECT DISTINCT variant_key, benchmark_key FROM fleet.scores")):
                    out.setdefault(str(row.variant_key), set()).add(str(row.benchmark_key))
            return out
    except Exception:  # noqa: BLE001
        pass

    out = {}
    with urllib.request.urlopen(api_url, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for sc in data.get("scores") or []:
        vk = str(sc.get("variant_key") or "")
        bk = str(sc.get("benchmark_key") or "")
        if vk and bk:
            out.setdefault(vk, set()).add(bk)
    return out


def format_8round_audit_table(
    roster: list[ModelEntry],
    existing_by_variant: dict[str, set[str]],
    receipts: list[dict[str, Any]],
) -> str:
    local_by_variant: dict[str, set[str]] = {}
    for rec in receipts:
        vk = str(rec.get("variant_key") or "")
        local_by_variant[vk] = {s["benchmark_key"] for s in extract_benchmark_scores(rec)}

    header = "| Model | " + " | ".join(label.split(" · ")[0] for _, label, _ in EIGHT_ROUND_AUDIT_DEFS) + " | Total |"
    sep = "|---|" + "|".join("---:" for _ in EIGHT_ROUND_AUDIT_DEFS) + "|---:|"
    lines = [header, sep]
    for entry in roster:
        seen = set(existing_by_variant.get(entry.variant_key, set())) | local_by_variant.get(entry.variant_key, set())
        counts = []
        tot_have = 0
        tot_all = 0
        for _, _, keys in EIGHT_ROUND_AUDIT_DEFS:
            have = sum(1 for k in keys if k in seen)
            counts.append(f"{have}/{len(keys)}")
            tot_have += have
            tot_all += len(keys)
        lines.append(f"| {entry.model_name} (`{entry.tuning}`) | " + " | ".join(counts) + f" | {tot_have}/{tot_all} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Sub-400M Non-Title Undercard Rounds 6–8")
    ap.add_argument("--models", default="", help="Comma-separated model/variant filters")
    ap.add_argument("--all-variants", action="store_true", help="Include secondary variants in EXTRA_VARIANTS")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for resumable JSON receipts")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Skip existing receipts")
    ap.add_argument("--force", action="store_true", help="Re-run even if receipt JSON already exists")
    ap.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    ap.add_argument("--allow-download", action="store_true", help="Allow HF downloads when weights are uncached")
    ap.add_argument("--dry-run", action="store_true", help="Show resolved roster and benchmark counts without running")
    ap.add_argument("--sync-pg", action="store_true", help="Upsert receipts into Postgres fleet.* and s4_outside_readings")
    ap.add_argument("--audit-all-8-rounds", action="store_true", help="Print unified 8-round markdown scorecard")
    args = ap.parse_args(argv)

    roster = select_roster(models_filter=args.models, all_variants=args.all_variants)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    do_resume = args.resume and not args.force

    if args.dry_run:
        print(f"Roster ({len(roster)} models), {len(NEW_BENCHMARKS)} canonical benchmarks:")
        for entry in roster:
            print(f"  - {entry.variant_key} -> {resolve_model_source(entry)} (use_chat={entry.use_chat})")
        payload = build_pg_sync_payload(_load_receipts(out_dir, roster))
        print(
            f"Existing receipts ready for PG sync: {len(payload['outside_readings'])} models, "
            f"{len(payload['scores'])} scores."
        )
        return 0

    if args.audit_all_8_rounds and not args.sync_pg:
        existing = _fetch_live_scores_by_variant()
        receipts = _load_receipts(out_dir, roster)
        print(format_8round_audit_table(roster, existing, receipts))
        return 0

    if not args.sync_pg:
        for idx, entry in enumerate(roster, start=1):
            out_path = out_dir / safe_variant_filename(entry.variant_key)
            if do_resume and out_path.is_file():
                print(f"[{idx}/{len(roster)}] SKIP (exists) {entry.variant_key} -> {out_path.name}")
                continue
            print(f"[{idx}/{len(roster)}] RUN {entry.variant_key} (source={resolve_model_source(entry)})")
            receipt = evaluate_model(entry, device=args.device, allow_download=args.allow_download)
            out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[{idx}/{len(roster)}] DONE {entry.variant_key}: "
                f"{len(receipt['metrics'])} metrics in {receipt['elapsed_seconds']}s -> {out_path.name}"
            )

    if args.sync_pg:
        receipts = _load_receipts(out_dir, roster)
        payload = build_pg_sync_payload(receipts)
        sync_to_pg(payload)

    if args.audit_all_8_rounds:
        existing = _fetch_live_scores_by_variant()
        receipts = _load_receipts(out_dir, roster)
        print(format_8round_audit_table(roster, existing, receipts))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
