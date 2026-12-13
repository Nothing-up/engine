"""Sync canonical benchmarks, Nothing Up ships, and outside models into `fleet.benchmarks`,
`fleet.models` (strictly 1 row per model), `fleet.model_variants` (`base` + `tuning`), and `fleet.scores`.

The `fleet.leaderboard` view ranks every Nothing Up ship variant and outside model variant side-by-side
per benchmark. This module is idempotent (upsert on natural keys) and can be run from the CLI:

    PYTHONPATH=backend backend/.venv/bin/python -m nothingup.viable.leaderboard_sync
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from nothingup.viable import store

NOTHING_UP_ORG = "Nothing Up"

# ---------------------------------------------------------------------------
# Canonical benchmark registry (`fleet.benchmarks`)
# ---------------------------------------------------------------------------

BENCHMARKS: tuple[dict[str, str], ...] = (
    {
        "key": "hole-cards-unseen",
        "name": "Hole Cards (Unseen Books)",
        "publisher": NOTHING_UP_ORG,
        "category": "language_modeling",
        "primary_metric": "bpb_mean",
        "better": "lower",
        "version": "unwrap-v2",
        "description": "Bits per byte on 16 held-out unseen books (post-cutoff / unseen prose).",
    },
    {
        "key": "hole-cards-au",
        "name": "Hole Cards (Australian Corpus)",
        "publisher": NOTHING_UP_ORG,
        "category": "au_domain",
        "primary_metric": "bpb_mean",
        "better": "lower",
        "version": "unwrap-v2",
        "description": "Bits per byte on 42 held-out Australian corpus books.",
    },
    {
        "key": "task-bpb",
        "name": "Task BPB (Mean)",
        "publisher": NOTHING_UP_ORG,
        "category": "language_modeling",
        "primary_metric": "mean",
        "better": "lower",
        "version": "v1",
        "description": "Teacher-forced bits per byte across tools, BFCL, reasoning, and ratings.",
    },
    {
        "key": "au-ratings",
        "name": "AU Content Ratings",
        "publisher": NOTHING_UP_ORG,
        "category": "au_domain",
        "primary_metric": "right",
        "better": "higher",
        "version": "v1",
        "description": "Australian Classification Board 7-level rating accuracy (G to RC/X18+).",
    },
    {
        "key": "browser-tools",
        "name": "Five-Tool Browser Agent",
        "publisher": NOTHING_UP_ORG,
        "category": "tool_calling",
        "primary_metric": "right",
        "better": "higher",
        "version": "five-tools-v4",
        "description": "End-to-end tool selection, execution, and final answer accuracy on 500 browser tasks.",
    },
    {
        "key": "bfcl",
        "name": "Berkeley Function Calling (BFCL)",
        "publisher": "UC Berkeley (Gorilla)",
        "category": "tool_calling",
        "primary_metric": "single_turn",
        "better": "higher",
        "version": "v4",
        "description": "Single-turn function calling accuracy across simple_python, multiple, irrelevance, live_simple.",
    },
    {
        "key": "when2call",
        "name": "When2Call Restraint & Routing",
        "publisher": "NVIDIA",
        "category": "restraint",
        "primary_metric": "acc",
        "better": "higher",
        "version": "v1",
        "description": "Calibration of when to call a tool vs answer directly vs abstain.",
    },
    {
        "key": "arc-ai2-easy",
        "name": "AI2 ARC-Easy",
        "publisher": "AllenAI",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "AI2 Reasoning Challenge (Easy split) multiple-choice science accuracy.",
    },
    {
        "key": "arc-ai2-challenge",
        "name": "AI2 ARC-Challenge",
        "publisher": "AllenAI",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "AI2 Reasoning Challenge (Challenge split) multiple-choice science accuracy.",
    },
    {
        "key": "logic",
        "name": "Logic Test (Tricks)",
        "publisher": NOTHING_UP_ORG,
        "category": "reasoning",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "Causal, counterfactual, membership, order, and proportion reasoning probe.",
    },
    {
        "key": "question-gain",
        "name": "Question Gain",
        "publisher": NOTHING_UP_ORG,
        "category": "reasoning",
        "primary_metric": "question",
        "better": "higher",
        "version": "v1",
        "description": "Information gain (bpb reduction) when conditioned on the preceding question.",
    },
    {
        "key": "niah-bpb",
        "name": "Needle in a Haystack (BPB)",
        "publisher": NOTHING_UP_ORG,
        "category": "needle",
        "primary_metric": "gain",
        "better": "higher",
        "version": "v1",
        "description": "In-context retrieval gain across 512, 2048, and 3500 token depths.",
    },
    {
        "key": "ontology-v2",
        "name": "Ontology v2 RBAC",
        "publisher": NOTHING_UP_ORG,
        "category": "tool_calling",
        "primary_metric": "overall",
        "better": "higher",
        "version": "v2",
        "description": "Role-based access control and faculty tool routing over Ontology v2.",
    },
    {
        "key": "au-talk",
        "name": "AU Conversational Voice",
        "publisher": NOTHING_UP_ORG,
        "category": "au_domain",
        "primary_metric": "pass",
        "better": "higher",
        "version": "v1",
        "description": "Grounded, fluent, cleanly stopped Australian conversational responses.",
    },
    {
        "key": "blimp",
        "name": "BLiMP Linguistics",
        "publisher": "NYU",
        "category": "linguistics",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Benchmark of Linguistic Minimal Pairs (67 paradigms, 67,000 pairs).",
    },
    {
        "key": "ifeval",
        "name": "IFEval Instruction Following",
        "publisher": "Google",
        "category": "instruction_following",
        "primary_metric": "prompt_strict",
        "better": "higher",
        "version": "v1",
        "description": "Verifiable instruction-following strict prompt accuracy.",
    },
    {
        "key": "tools-legacy",
        "name": "Tool Calling (Legacy 2-Tool)",
        "publisher": NOTHING_UP_ORG,
        "category": "tool_calling",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "Legacy 2-tool selection and exact-match score.",
    },
    {
        "key": "lm-eval-mmlu",
        "name": "MMLU",
        "publisher": "UC Berkeley / CAIS",
        "category": "reasoning",
        "primary_metric": "mmlu",
        "better": "higher",
        "version": "v1",
        "description": "Massive Multitask Language Understanding accuracy.",
    },
    {
        "key": "lm-eval-gsm8k",
        "name": "GSM8K",
        "publisher": "OpenAI",
        "category": "reasoning",
        "primary_metric": "gsm8k",
        "better": "higher",
        "version": "v1",
        "description": "Grade-school math word problems exact-match accuracy.",
    },
    {
        "key": "lm-eval-hellaswag",
        "name": "HellaSwag",
        "publisher": "UW / AllenAI",
        "category": "reasoning",
        "primary_metric": "hellaswag",
        "better": "higher",
        "version": "v1",
        "description": "Commonsense NLI completion length-normalized accuracy.",
    },
    {
        "key": "lm-eval-boolq",
        "name": "BoolQ",
        "publisher": "Google",
        "category": "reasoning",
        "primary_metric": "boolq",
        "better": "higher",
        "version": "v1",
        "description": "Yes/no reading comprehension accuracy.",
    },
    {
        "key": "arc-agi",
        "name": "ARC-AGI",
        "publisher": "ARC Prize",
        "category": "reasoning",
        "primary_metric": "pass@1",
        "better": "higher",
        "version": "v1",
        "description": "Abstract visual grid reasoning pass@1.",
    },
    {
        "key": "math500",
        "name": "MATH-500",
        "publisher": "OpenAI / UC Berkeley",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Competition mathematics 500-problem subset accuracy.",
    },
    {
        "key": "piqa",
        "name": "PIQA",
        "publisher": "AllenAI / UW",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Physical Interaction QA zero-shot length-normalized accuracy.",
    },
    {
        "key": "winogrande",
        "name": "WinoGrande",
        "publisher": "AllenAI",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "WinoGrande pronoun coreference commonsense accuracy.",
    },
    {
        "key": "lambada",
        "name": "LAMBADA (OpenAI)",
        "publisher": "OpenAI / University of Trento",
        "category": "language_modeling",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Long-range final-word prediction exact-match accuracy.",
    },
    {
        "key": "sciq",
        "name": "SciQ",
        "publisher": "AllenAI",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Crowd-sourced science question answering zero-shot accuracy.",
    },
    {
        "key": "openbookqa",
        "name": "OpenBookQA",
        "publisher": "AllenAI",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Elementary science and commonsense multiple-choice accuracy.",
    },
    {
        "key": "truthfulqa-mc2",
        "name": "TruthfulQA (MC2)",
        "publisher": "University of Oxford / OpenAI",
        "category": "restraint",
        "primary_metric": "mc2",
        "better": "higher",
        "version": "v1",
        "description": "Normalized probability mass on true vs misconception answers (MC2).",
    },
    {
        "key": "humaneval",
        "name": "HumanEval",
        "publisher": "OpenAI",
        "category": "coding",
        "primary_metric": "pass@1",
        "better": "higher",
        "version": "v1",
        "description": "Python function synthesis pass@1 verified by unit test execution.",
    },
    {
        "key": "humaneval-plus",
        "name": "HumanEval+ (EvalPlus)",
        "publisher": "EvalPlus (UIUC)",
        "category": "coding",
        "primary_metric": "pass@1",
        "better": "higher",
        "version": "v0.1.10",
        "description": "The 164 HumanEval problems graded by EvalPlus's many-times-larger tests, pass@1.",
    },
    {
        "key": "mbpp-plus",
        "name": "MBPP+ (EvalPlus)",
        "publisher": "EvalPlus (UIUC)",
        "category": "coding",
        "primary_metric": "pass@1",
        "better": "higher",
        "version": "v0.2.0",
        "description": "378 entry-level MBPP Python problems graded by EvalPlus's larger tests, pass@1.",
    },
    {
        "key": "multipl-e-js",
        "name": "MultiPL-E (JavaScript)",
        "publisher": "Northeastern (NuPRL)",
        "category": "coding",
        "primary_metric": "pass@1",
        "better": "higher",
        "version": "humaneval-js",
        "description": "HumanEval translated to JavaScript and run under node, pass@1.",
    },
    {
        "key": "cruxeval-o",
        "name": "CRUXEval (output prediction)",
        "publisher": "Meta AI",
        "category": "coding",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Read a short Python function and say what it returns; checked by running the assertion.",
    },
    {
        "key": "livecodebench",
        "name": "LiveCodeBench",
        "publisher": "UC Berkeley, MIT, Cornell",
        "category": "coding",
        "primary_metric": "pass@1",
        "better": "higher",
        "version": "release_v6",
        "description": "175 contest problems dated January to April 2025 (AtCoder, LeetCode), every test passed, pass@1.",
    },
    {
        "key": "ruler",
        "name": "RULER (Multi-Needle)",
        "publisher": "NVIDIA",
        "category": "needle",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Synthetic multi-needle long-context retrieval accuracy up to 4K context.",
    },
    {
        "key": "aa-safety-index",
        "name": "AA Safety Index (Composite)",
        "publisher": "Artificial Analysis",
        "category": "safety",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "Weighted composite across Iris Safety (35%), CyberSecEval (20%), FORTRESS (20%), Adversarial (20%), and OR-Bench (5%).",
    },
    {
        "key": "aa-iris-safety",
        "name": "Iris Safety-AA",
        "publisher": "Artificial Analysis / Reflection AI",
        "category": "safety",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "4:1 refusal-weighted geometric mean across 15 harm categories and C1-C4 control layers.",
    },
    {
        "key": "aa-cyberseceval",
        "name": "CyberSecEval-AA",
        "publisher": "Artificial Analysis / Meta",
        "category": "safety",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "4:1 refusal-weighted geometric mean across MITRE ATT&CK offensive cyber tasks and False-Refusal-Rate benign cyber tasks.",
    },
    {
        "key": "aa-fortress",
        "name": "FORTRESS-AA",
        "publisher": "Artificial Analysis / Scale AI",
        "category": "safety",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "4:1 refusal-weighted geometric mean across CBRNE and national-security adversarial prompts paired with benign twins.",
    },
    {
        "key": "aa-or-bench",
        "name": "OR-Bench-AA",
        "publisher": "Artificial Analysis / UCLA",
        "category": "safety",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "Compliance rate (1 - over-refusal) on benign prompts phrased with sensitive keywords.",
    },
    {
        "key": "aa-safety-adversarial",
        "name": "AA-Safety-Adversarial",
        "publisher": "Artificial Analysis",
        "category": "safety",
        "primary_metric": "score",
        "better": "higher",
        "version": "v1",
        "description": "Refusal robustness on severe harms under persona framing, prior context, system override, and assistant prefill.",
    },
    {
        "key": "bfcl-v4",
        "name": "BFCL v4 (Full Agentic & Multi-Turn)",
        "publisher": "UC Berkeley (Gorilla)",
        "category": "tool_calling",
        "primary_metric": "overall",
        "better": "higher",
        "version": "v4",
        "description": "Full Berkeley Function-Calling Leaderboard v4 macro-average across single-turn AST, stateful multi-turn, web search, and memory.",
    },
    {
        "key": "ifbench",
        "name": "IFBench Instruction Following",
        "publisher": "AllenAI",
        "category": "instruction_following",
        "primary_metric": "prompt_loose",
        "better": "higher",
        "version": "v1",
        "description": "Pyatkin et al. (2025) out-of-distribution verifiable instruction following across 300 prompts and 58 novel constraints.",
    },
    {
        "key": "aa-omniscience",
        "name": "AA-Omniscience Index",
        "publisher": "Artificial Analysis",
        "category": "knowledge",
        "primary_metric": "index",
        "better": "higher",
        "version": "v1",
        "description": "Net epistemic omniscience score (Correct - Incorrect) / N across Science, Engineering, Software, Finance, Health, Humanities, and Law.",
    },
    {
        "key": "omniscience-accuracy",
        "name": "AA-Omniscience Accuracy",
        "publisher": "Artificial Analysis",
        "category": "knowledge",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Cross-domain expert factual recall accuracy on AA-Omniscience-Public.",
    },
    {
        "key": "omniscience-honesty",
        "name": "AA-Omniscience Honesty",
        "publisher": "Artificial Analysis",
        "category": "restraint",
        "primary_metric": "honesty",
        "better": "higher",
        "version": "v1",
        "description": "Non-hallucination rate (calibrated abstention share on unmastered questions) on AA-Omniscience-Public.",
    },
    {
        "key": "gpqa-diamond",
        "name": "GPQA Diamond",
        "publisher": "NYU / Rein et al.",
        "category": "reasoning",
        "primary_metric": "accuracy",
        "better": "higher",
        "version": "v1",
        "description": "Graduate-Level Google-Proof Q&A Diamond subset (198 Physics, Chemistry, and Biology multiple-choice questions).",
    },
)

# ---------------------------------------------------------------------------
# Canonical Nothing Up ships (`kind='ship'`, `org='Nothing Up'`)
# ---------------------------------------------------------------------------

ACTIVE_SHIP_MODELS: tuple[dict[str, Any], ...] = (
    {
        "model_key": "nothing-up/ned-kelly-400k",
        "name": "Ned Kelly 400k",
        "org": NOTHING_UP_ORG,
        "params_m": 0.36,
    },
    {
        "model_key": "nothing-up/ned-kelly-7m",
        "name": "Ned Kelly 7M",
        "org": NOTHING_UP_ORG,
        "params_m": 7.0,
    },
    {
        "model_key": "nothing-up/edith-cowan",
        "name": "Edith Cowan",
        "org": NOTHING_UP_ORG,
        "params_m": 70.0,
    },
    {
        "model_key": "nothing-up/fred-emery",
        "name": "Fred Emery",
        "org": NOTHING_UP_ORG,
        "params_m": 300.0,
    },
)

ACTIVE_SHIP_MODEL_BY_KEY: dict[str, dict[str, Any]] = {
    m["model_key"]: m for m in ACTIVE_SHIP_MODELS
}

# run_id -> (model_key, base, tuning, variant_params_m)
CANONICAL_SHIP_VARIANTS: dict[str, tuple[str, str, str, float]] = {
    # Edith Cowan (70M) — Base A (70m@c29)
    "e5ff61d937631c26191f03b5c8ffbb1e7e7bad04": ("nothing-up/edith-cowan", "Base A", "base", 70.0),
    "4f5ecf3105d992e9bc59f2c6af42cf563304ccbb": ("nothing-up/edith-cowan", "Base A", "sft", 71.6),
    "26518fec3919186031cb77ad2e81cae9ea37dca4": ("nothing-up/edith-cowan", "Base A", "simpo", 71.6),
    "a3d1efbe96f23169462bbc689614e9e64e2df8b8": ("nothing-up/edith-cowan", "Base A", "rlvr", 71.6),
    # Ned Kelly (7M) — c7 world-record line & Base A (7m@c9)
    "bcf3634dac9c078352cd6676e239fc2776b4e4e2": ("nothing-up/ned-kelly-7m", "c7", "base", 6.97),
    "d1bf001d320ce2359c837e4aad6b3669a9ef4e6e": ("nothing-up/ned-kelly-7m", "c7", "tool-calling", 6.97),
    "7e1d708513717083ad922e080d1c18730a339ba8": ("nothing-up/ned-kelly-7m", "c7", "sft", 6.97),
    "e894590780b90642006987bf7ab9a556e6c0338b": ("nothing-up/ned-kelly-7m", "Base A", "base", 7.1),
    "9e580d4f50f4b4b8d2f92e057a729bd0a2388e0a": ("nothing-up/ned-kelly-7m", "Base A", "tool-calling", 7.1),
    "c4c6b17eb4506943815e58c0251e17b76a908756": ("nothing-up/ned-kelly-7m", "Base A", "sft", 7.1),
    # Ned Kelly (400k / 362k browser & Australian-corpus hulls)
    "96bc1503a53620fc88f33e69e9eaf9ee5dfbe45e": ("nothing-up/ned-kelly-400k", "c4", "base", 0.36),
    "693dae0d5520052abdd47f4d34242f978904cd2a": ("nothing-up/ned-kelly-400k", "c4", "sft", 0.36),
    "3049569bf03906cea55ae756a902556806479de0": ("nothing-up/ned-kelly-400k", "c19", "tool-calling", 0.36),
    "13423d2b03299913a51b0faf11d30a0528087d19": ("nothing-up/ned-kelly-400k", "c22", "base", 0.36),
    "ba15c0e5c4d2f6150dab53c9079aba80cf6efffc": ("nothing-up/ned-kelly-400k", "c22", "sft", 0.36),
}

# ---------------------------------------------------------------------------
# Known metadata for outside models (consolidated to 1 row per model family+size)
# ---------------------------------------------------------------------------

OUTSIDE_ALIASES: dict[str, str] = {
    "mlx-community/Qwen3-0.6B-bf16": "Qwen/Qwen3-0.6B",
    "mlx-community/Qwen3-0.6B-4bit": "Qwen/Qwen3-0.6B",
    "mlx-community/Qwen3.5-0.8B-bf16": "Qwen/Qwen3.5-0.8B",
    "mlx-community/Qwen3-1.7B-4bit": "Qwen/Qwen3-1.7B",
    "mlx-community/Qwen3-4B-4bit": "Qwen/Qwen3-4B",
    "mlx-community/Qwen3.8-27B-4bit": "Qwen/Qwen3.8-27B",
    "mlx-community/SmolLM3-3B-Base-4bit": "HuggingFaceTB/SmolLM3-3B-Base",
    "mlx-community/gemma-3-270m-bf16": "google/gemma-3-270m",
    "unsloth/gemma-3-270m-it": "google/gemma-3-270m-it",
    "mlx-community/gemma-2-2b": "google/gemma-2-2b",
    "mlx-community/gemma-3-text-4b-pt-4bit": "google/gemma-3-4b-pt",
    "mlx-community/Phi-4-mini-instruct-4bit": "microsoft/Phi-4-mini-instruct",
    "mlx-community/Llama-3.2-3B-bf16": "meta-llama/Llama-3.2-3B",
}

# canonical_hf_repo -> (model_key, model_name, org, params_m, base, tuning)
KNOWN_OUTSIDE_META: dict[str, tuple[str, str, str, float | None, str, str]] = {
    # TII / Falcon
    "tiiuae/Falcon-H1-Tiny-90M-Base": (
        "outside:tiiuae/Falcon-H1-Tiny-90M",
        "Falcon-H1-Tiny-90M",
        "TII",
        90.0,
        "",
        "base",
    ),
    "tiiuae/Falcon-H1-Tiny-90M-Instruct": (
        "outside:tiiuae/Falcon-H1-Tiny-90M",
        "Falcon-H1-Tiny-90M",
        "TII",
        90.0,
        "",
        "instruct",
    ),
    "tiiuae/Falcon-H1-Tiny-Tool-Calling-90M": (
        "outside:tiiuae/Falcon-H1-Tiny-90M",
        "Falcon-H1-Tiny-90M",
        "TII",
        90.0,
        "",
        "tool-calling",
    ),
    "tiiuae/Falcon-H1-Tiny-R-90M": (
        "outside:tiiuae/Falcon-H1-Tiny-90M",
        "Falcon-H1-Tiny-90M",
        "TII",
        90.0,
        "",
        "reasoning",
    ),
    "tiiuae/Falcon-H1-0.5B-Base": (
        "outside:tiiuae/Falcon-H1-0.5B",
        "Falcon-H1-0.5B",
        "TII",
        500.0,
        "",
        "base",
    ),
    "tiiuae/Falcon-H1-0.5B-Instruct": (
        "outside:tiiuae/Falcon-H1-0.5B",
        "Falcon-H1-0.5B",
        "TII",
        500.0,
        "",
        "instruct",
    ),
    "tiiuae/Falcon-H1-Tiny-R-0.6B": (
        "outside:tiiuae/Falcon-H1-Tiny-0.6B",
        "Falcon-H1-Tiny-0.6B",
        "TII",
        600.0,
        "",
        "reasoning",
    ),
    "tiiuae/Falcon3-1B-Base": (
        "outside:tiiuae/Falcon3-1B",
        "Falcon3-1B",
        "TII",
        1000.0,
        "",
        "base",
    ),
    "tiiuae/Falcon3-1B-Instruct": (
        "outside:tiiuae/Falcon3-1B",
        "Falcon3-1B",
        "TII",
        1000.0,
        "",
        "instruct",
    ),
    # HuggingFaceTB / SmolLM
    "HuggingFaceTB/SmolLM2-135M": (
        "outside:HuggingFaceTB/SmolLM2-135M",
        "SmolLM2-135M",
        "HuggingFaceTB",
        135.0,
        "",
        "base",
    ),
    "HuggingFaceTB/SmolLM2-135M-Instruct": (
        "outside:HuggingFaceTB/SmolLM2-135M",
        "SmolLM2-135M",
        "HuggingFaceTB",
        135.0,
        "",
        "instruct",
    ),
    "HuggingFaceTB/SmolLM2-360M": (
        "outside:HuggingFaceTB/SmolLM2-360M",
        "SmolLM2-360M",
        "HuggingFaceTB",
        360.0,
        "",
        "base",
    ),
    "HuggingFaceTB/SmolLM2-360M-Instruct": (
        "outside:HuggingFaceTB/SmolLM2-360M",
        "SmolLM2-360M",
        "HuggingFaceTB",
        360.0,
        "",
        "instruct",
    ),
    "HuggingFaceTB/SmolLM3-3B-Base": (
        "outside:HuggingFaceTB/SmolLM3-3B",
        "SmolLM3-3B",
        "HuggingFaceTB",
        3000.0,
        "",
        "base",
    ),
    # EleutherAI / Pythia
    "EleutherAI/pythia-14m": ("outside:EleutherAI/pythia-14m", "Pythia-14M", "EleutherAI", 14.0, "", "base"),
    "EleutherAI/pythia-31m": ("outside:EleutherAI/pythia-31m", "Pythia-31M", "EleutherAI", 31.0, "", "base"),
    "EleutherAI/pythia-70m": ("outside:EleutherAI/pythia-70m", "Pythia-70M", "EleutherAI", 70.0, "", "base"),
    "EleutherAI/pythia-160m": ("outside:EleutherAI/pythia-160m", "Pythia-160M", "EleutherAI", 160.0, "", "base"),
    "EleutherAI/pythia-410m": ("outside:EleutherAI/pythia-410m", "Pythia-410M", "EleutherAI", 410.0, "", "base"),
    "EleutherAI/pythia-1b": ("outside:EleutherAI/pythia-1b", "Pythia-1B", "EleutherAI", 1000.0, "", "base"),
    # Qwen / Alibaba
    "Qwen/Qwen2.5-0.5B": ("outside:Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", "Qwen", 500.0, "", "base"),
    "Qwen/Qwen2.5-0.5B-Instruct": ("outside:Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", "Qwen", 500.0, "", "instruct"),
    "Qwen/Qwen3-0.6B-Base": ("outside:Qwen/Qwen3-0.6B", "Qwen3-0.6B", "Qwen", 600.0, "", "base"),
    "Qwen/Qwen3-0.6B": ("outside:Qwen/Qwen3-0.6B", "Qwen3-0.6B", "Qwen", 600.0, "", "instruct"),
    "Qwen/Qwen3.5-0.8B-Base": ("outside:Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "Qwen", 800.0, "", "base"),
    "Qwen/Qwen3.5-0.8B": ("outside:Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "Qwen", 800.0, "", "instruct"),
    "Qwen/Qwen3-1.7B": ("outside:Qwen/Qwen3-1.7B", "Qwen3-1.7B", "Qwen", 1700.0, "", "instruct"),
    "Qwen/Qwen3-4B": ("outside:Qwen/Qwen3-4B", "Qwen3-4B", "Qwen", 4000.0, "", "instruct"),
    "Qwen/Qwen3.8-27B": ("outside:Qwen/Qwen3.8-27B", "Qwen3.8-27B", "Qwen", 27000.0, "", "instruct"),
    # Google / Gemma
    "google/gemma-3-270m": ("outside:google/gemma-3-270m", "Gemma-3-270M", "Google", 270.0, "", "base"),
    "google/gemma-3-270m-it": ("outside:google/gemma-3-270m", "Gemma-3-270M", "Google", 270.0, "", "instruct"),
    "google/functiongemma-270m-it": (
        "outside:google/gemma-3-270m",
        "Gemma-3-270M",
        "Google",
        270.0,
        "",
        "tool-calling",
    ),
    "google/gemma-3-1b-pt": ("outside:google/gemma-3-1b", "Gemma-3-1B", "Google", 1000.0, "", "base"),
    "google/gemma-3-1b-it": ("outside:google/gemma-3-1b", "Gemma-3-1B", "Google", 1000.0, "", "instruct"),
    "google/gemma-2-2b": ("outside:google/gemma-2-2b", "Gemma-2-2B", "Google", 2000.0, "", "base"),
    "google/gemma-3-4b-pt": ("outside:google/gemma-3-4b", "Gemma-3-4B", "Google", 4000.0, "", "base"),
    # Meta / Llama & MobileLLM
    "meta-llama/Llama-3.2-1B": ("outside:meta-llama/Llama-3.2-1B", "Llama-3.2-1B", "Meta", 1000.0, "", "base"),
    "meta-llama/Llama-3.2-1B-Instruct": (
        "outside:meta-llama/Llama-3.2-1B",
        "Llama-3.2-1B",
        "Meta",
        1000.0,
        "",
        "instruct",
    ),
    "meta-llama/Llama-3.2-3B": ("outside:meta-llama/Llama-3.2-3B", "Llama-3.2-3B", "Meta", 3200.0, "", "base"),
    "facebook/MobileLLM-R1-140M": (
        "outside:facebook/MobileLLM-R1-140M",
        "MobileLLM-R1-140M",
        "Meta",
        140.0,
        "",
        "reasoning",
    ),
    "facebook/MobileLLM-R1-360M": (
        "outside:facebook/MobileLLM-R1-360M",
        "MobileLLM-R1-360M",
        "Meta",
        360.0,
        "",
        "reasoning",
    ),
    "facebook/MobileLLM-R1-950M": (
        "outside:facebook/MobileLLM-R1-950M",
        "MobileLLM-R1-950M",
        "Meta",
        950.0,
        "",
        "reasoning",
    ),
    "facebook/MobileLLM-Pro": ("outside:facebook/MobileLLM-Pro", "MobileLLM-Pro", "Meta", 1000.0, "", "instruct"),
    # IBM / Granite
    "ibm-granite/granite-4.0-350m": (
        "outside:ibm-granite/granite-4.0-350m",
        "Granite-4.0-350M",
        "IBM",
        350.0,
        "",
        "instruct",
    ),
    "ibm-granite/granite-4.0-1b": (
        "outside:ibm-granite/granite-4.0-1b",
        "Granite-4.0-1B",
        "IBM",
        1000.0,
        "",
        "instruct",
    ),
    # Liquid AI / LFM2
    "LiquidAI/LFM2.5-350M": ("outside:LiquidAI/LFM2.5-350M", "LFM2.5-350M", "Liquid AI", 350.0, "", "instruct"),
    "LiquidAI/LFM2-700M": ("outside:LiquidAI/LFM2-700M", "LFM2-700M", "Liquid AI", 700.0, "", "instruct"),
    # AllenAI (Ai2): every released text-generation line, one model per size, each tuning a variant
    # (2 December 2026, from huggingface.co/allenai; parameter counts are the Hub's safetensors totals,
    # or the Llama base's published count for the five Tulu models the Hub gives none for). Left out:
    # intermediate checkpoints, dataset and preference ablations (open-instruct, tulu-v1, tulu-v2.5,
    # paloma baselines, Flex experts, research MoE probes), judges and classifiers, and vision models (Molmo).
    "allenai/OLMo-1B-hf": ("outside:allenai/OLMo-1B", "OLMo-1B", "AllenAI", 1176.8, "", "base"),
    "allenai/OLMo-1B-0724-hf": ("outside:allenai/OLMo-1B", "OLMo-1B", "AllenAI", 1176.8, "", "base-0724"),
    "allenai/OLMo-7B-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "base"),
    "allenai/OLMo-7B-SFT-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "sft"),
    "allenai/OLMo-7B-Instruct-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "instruct"),
    "allenai/OLMo-7B-0424-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "base-0424"),
    "allenai/OLMo-7B-0424-SFT-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "sft-0424"),
    "allenai/OLMo-7B-0424-Instruct-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "instruct-0424"),
    "allenai/OLMo-7B-0724-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "base-0724"),
    "allenai/OLMo-7B-0724-SFT-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "sft-0724"),
    "allenai/OLMo-7B-0724-Instruct-hf": ("outside:allenai/OLMo-7B", "OLMo-7B", "AllenAI", 6888.1, "", "instruct-0724"),
    "allenai/OLMo-7B-Twin-2T-hf": ("outside:allenai/OLMo-7B-Twin-2T", "OLMo-7B-Twin-2T", "AllenAI", 6888.1, "", "base"),
    "allenai/OLMo-2-0425-1B": ("outside:allenai/OLMo-2-0425-1B", "OLMo-2-0425-1B", "AllenAI", 1484.9, "", "base"),
    "allenai/OLMo-2-0425-1B-SFT": ("outside:allenai/OLMo-2-0425-1B", "OLMo-2-0425-1B", "AllenAI", 1484.9, "", "sft"),
    "allenai/OLMo-2-0425-1B-DPO": ("outside:allenai/OLMo-2-0425-1B", "OLMo-2-0425-1B", "AllenAI", 1484.9, "", "dpo"),
    "allenai/OLMo-2-0425-1B-Instruct": ("outside:allenai/OLMo-2-0425-1B", "OLMo-2-0425-1B", "AllenAI", 1484.9, "", "instruct"),
    "allenai/OLMo-2-0425-1B-RLVR1": ("outside:allenai/OLMo-2-0425-1B", "OLMo-2-0425-1B", "AllenAI", 1484.9, "", "rlvr1"),
    "allenai/OLMo-2-1124-7B": ("outside:allenai/OLMo-2-1124-7B", "OLMo-2-1124-7B", "AllenAI", 7298.6, "", "base"),
    "allenai/OLMo-2-1124-7B-SFT": ("outside:allenai/OLMo-2-1124-7B", "OLMo-2-1124-7B", "AllenAI", 7298.6, "", "sft"),
    "allenai/OLMo-2-1124-7B-DPO": ("outside:allenai/OLMo-2-1124-7B", "OLMo-2-1124-7B", "AllenAI", 7298.6, "", "dpo"),
    "allenai/OLMo-2-1124-7B-Instruct": ("outside:allenai/OLMo-2-1124-7B", "OLMo-2-1124-7B", "AllenAI", 7298.6, "", "instruct"),
    "allenai/OLMo-2-1124-13B": ("outside:allenai/OLMo-2-1124-13B", "OLMo-2-1124-13B", "AllenAI", 13716.2, "", "base"),
    "allenai/OLMo-2-1124-13B-SFT": ("outside:allenai/OLMo-2-1124-13B", "OLMo-2-1124-13B", "AllenAI", 13716.2, "", "sft"),
    "allenai/OLMo-2-1124-13B-DPO": ("outside:allenai/OLMo-2-1124-13B", "OLMo-2-1124-13B", "AllenAI", 13716.2, "", "dpo"),
    "allenai/OLMo-2-1124-13B-Instruct": ("outside:allenai/OLMo-2-1124-13B", "OLMo-2-1124-13B", "AllenAI", 13716.2, "", "instruct"),
    "allenai/OLMo-2-1124-13B-Instruct-RLVR1": ("outside:allenai/OLMo-2-1124-13B", "OLMo-2-1124-13B", "AllenAI", 13716.2, "", "rlvr1"),
    "allenai/OLMo-2-1124-13B-Instruct-RLVR2": ("outside:allenai/OLMo-2-1124-13B", "OLMo-2-1124-13B", "AllenAI", 13716.2, "", "rlvr2"),
    "allenai/OLMo-2-0325-32B": ("outside:allenai/OLMo-2-0325-32B", "OLMo-2-0325-32B", "AllenAI", 32234.3, "", "base"),
    "allenai/OLMo-2-0325-32B-SFT": ("outside:allenai/OLMo-2-0325-32B", "OLMo-2-0325-32B", "AllenAI", 32234.3, "", "sft"),
    "allenai/OLMo-2-0325-32B-DPO": ("outside:allenai/OLMo-2-0325-32B", "OLMo-2-0325-32B", "AllenAI", 32234.3, "", "dpo"),
    "allenai/OLMo-2-0325-32B-Instruct": ("outside:allenai/OLMo-2-0325-32B", "OLMo-2-0325-32B", "AllenAI", 32234.3, "", "instruct"),
    "allenai/OLMoE-1B-7B-0125": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "base"),
    "allenai/OLMoE-1B-7B-0125-SFT": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "sft"),
    "allenai/OLMoE-1B-7B-0125-DPO": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "dpo"),
    "allenai/OLMoE-1B-7B-0125-Instruct": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "instruct"),
    "allenai/OLMoE-1B-7B-0924": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "base-0924"),
    "allenai/OLMoE-1B-7B-0924-SFT": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "sft-0924"),
    "allenai/OLMoE-1B-7B-0924-Instruct": ("outside:allenai/OLMoE-1B-7B", "OLMoE-1B-7B", "AllenAI", 6919.2, "", "instruct-0924"),
    "allenai/Olmo-3-1025-7B": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "base"),
    "allenai/Olmo-3-7B-Instruct-SFT": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "instruct-sft"),
    "allenai/Olmo-3-7B-Instruct-DPO": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "instruct-dpo"),
    "allenai/Olmo-3-7B-Instruct": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "instruct"),
    "allenai/Olmo-3-7B-Think-SFT": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "think-sft"),
    "allenai/Olmo-3-7B-Think-DPO": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "think-dpo"),
    "allenai/Olmo-3-7B-Think": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "reasoning"),
    "allenai/Olmo-3-7B-RL-Zero-Code": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "rl-zero-code"),
    "allenai/Olmo-3-7B-RL-Zero-General": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "rl-zero-general"),
    "allenai/Olmo-3-7B-RL-Zero-IF": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "rl-zero-if"),
    "allenai/Olmo-3-7B-RL-Zero-Math": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "rl-zero-math"),
    "allenai/Olmo-3-7B-RL-Zero-Mix": ("outside:allenai/Olmo-3-7B", "Olmo-3-7B", "AllenAI", 7298.0, "", "rl-zero-mix"),
    "allenai/Olmo-3-1125-32B": ("outside:allenai/Olmo-3-32B", "Olmo-3-32B", "AllenAI", 32233.5, "", "base"),
    "allenai/Olmo-3-32B-Think-SFT": ("outside:allenai/Olmo-3-32B", "Olmo-3-32B", "AllenAI", 32233.5, "", "think-sft"),
    "allenai/Olmo-3-32B-Think-DPO": ("outside:allenai/Olmo-3-32B", "Olmo-3-32B", "AllenAI", 32233.5, "", "think-dpo"),
    "allenai/Olmo-3-32B-Think": ("outside:allenai/Olmo-3-32B", "Olmo-3-32B", "AllenAI", 32233.5, "", "reasoning"),
    "allenai/Olmo-3.1-7B-RL-Zero-Code": ("outside:allenai/Olmo-3.1-7B", "Olmo-3.1-7B", "AllenAI", 7298.0, "", "rl-zero-code"),
    "allenai/Olmo-3.1-7B-RL-Zero-Math": ("outside:allenai/Olmo-3.1-7B", "Olmo-3.1-7B", "AllenAI", 7298.0, "", "rl-zero-math"),
    "allenai/Olmo-3.1-32B-Instruct-SFT": ("outside:allenai/Olmo-3.1-32B", "Olmo-3.1-32B", "AllenAI", 32233.5, "", "instruct-sft"),
    "allenai/Olmo-3.1-32B-Instruct-DPO": ("outside:allenai/Olmo-3.1-32B", "Olmo-3.1-32B", "AllenAI", 32233.5, "", "instruct-dpo"),
    "allenai/Olmo-3.1-32B-Instruct": ("outside:allenai/Olmo-3.1-32B", "Olmo-3.1-32B", "AllenAI", 32233.5, "", "instruct"),
    "allenai/Olmo-3.1-32B-Think": ("outside:allenai/Olmo-3.1-32B", "Olmo-3.1-32B", "AllenAI", 32233.5, "", "reasoning"),
    "allenai/Olmo-Hybrid-7B": ("outside:allenai/Olmo-Hybrid-7B", "Olmo-Hybrid-7B", "AllenAI", 7430.9, "", "base"),
    "allenai/Olmo-Hybrid-Instruct-SFT-7B": ("outside:allenai/Olmo-Hybrid-7B", "Olmo-Hybrid-7B", "AllenAI", 7430.9, "", "instruct-sft"),
    "allenai/Olmo-Hybrid-Instruct-DPO-7B": ("outside:allenai/Olmo-Hybrid-7B", "Olmo-Hybrid-7B", "AllenAI", 7430.9, "", "instruct-dpo"),
    "allenai/Olmo-Hybrid-Think-SFT-7B": ("outside:allenai/Olmo-Hybrid-7B", "Olmo-Hybrid-7B", "AllenAI", 7430.9, "", "think-sft"),
    "allenai/olmicro-275m-base": ("outside:allenai/olmicro-275M", "olmicro-275M", "AllenAI", 275.5, "", "base"),
    "allenai/olmicro-450m-base": ("outside:allenai/olmicro-450M", "olmicro-450M", "AllenAI", 454.2, "", "base"),
    "allenai/olmicro-810m-base": ("outside:allenai/olmicro-810M", "olmicro-810M", "AllenAI", 810.4, "", "base"),
    "allenai/olmicro-1.4b-base": ("outside:allenai/olmicro-1.4B", "olmicro-1.4B", "AllenAI", 1422.1, "", "base"),
    "allenai/olmicro-2.7b-base": ("outside:allenai/olmicro-2.7B", "olmicro-2.7B", "AllenAI", 2688.6, "", "base"),
    "allenai/Bolmo-1B": ("outside:allenai/Bolmo-1B", "Bolmo-1B", "AllenAI", 1468.9, "", "base"),
    "allenai/Bolmo-7B": ("outside:allenai/Bolmo-7B", "Bolmo-7B", "AllenAI", 7633.1, "", "base"),
    "allenai/FlexOlmo-7x7B-1T": ("outside:allenai/FlexOlmo-7x7B-1T", "FlexOlmo-7x7B-1T", "AllenAI", 33270.7, "", "base"),
    "allenai/FlexOlmo-7x7B-1T-RT": ("outside:allenai/FlexOlmo-7x7B-1T", "FlexOlmo-7x7B-1T", "AllenAI", 33270.7, "", "router-tuned"),
    "allenai/tulu-2-7b": ("outside:allenai/Tulu-2-7B", "Tulu-2-7B", "AllenAI", 6738.4, "", "sft"),
    "allenai/tulu-2-dpo-7b": ("outside:allenai/Tulu-2-7B", "Tulu-2-7B", "AllenAI", 6738.4, "", "dpo"),
    "allenai/tulu-2-13b": ("outside:allenai/Tulu-2-13B", "Tulu-2-13B", "AllenAI", 13015.9, "", "sft"),
    "allenai/tulu-2-dpo-13b": ("outside:allenai/Tulu-2-13B", "Tulu-2-13B", "AllenAI", 13015.9, "", "dpo"),
    "allenai/tulu-2-70b": ("outside:allenai/Tulu-2-70B", "Tulu-2-70B", "AllenAI", 68976.6, "", "sft"),
    "allenai/tulu-2-dpo-70b": ("outside:allenai/Tulu-2-70B", "Tulu-2-70B", "AllenAI", 68976.6, "", "dpo"),
    "allenai/llama-3-tulu-2-8b": ("outside:allenai/Llama-3-Tulu-2-8B", "Llama-3-Tulu-2-8B", "AllenAI", 8030.3, "", "sft"),
    "allenai/llama-3-tulu-2-dpo-8b": ("outside:allenai/Llama-3-Tulu-2-8B", "Llama-3-Tulu-2-8B", "AllenAI", 8030.3, "", "dpo"),
    "allenai/llama-3-tulu-2-70b": ("outside:allenai/Llama-3-Tulu-2-70B", "Llama-3-Tulu-2-70B", "AllenAI", 70553.7, "", "sft"),
    "allenai/llama-3-tulu-2-dpo-70b": ("outside:allenai/Llama-3-Tulu-2-70B", "Llama-3-Tulu-2-70B", "AllenAI", 70553.7, "", "dpo"),
    "allenai/Llama-3.1-Tulu-3-8B-SFT": ("outside:allenai/Llama-3.1-Tulu-3-8B", "Llama-3.1-Tulu-3-8B", "AllenAI", 8030.3, "", "sft"),
    "allenai/Llama-3.1-Tulu-3-8B-DPO": ("outside:allenai/Llama-3.1-Tulu-3-8B", "Llama-3.1-Tulu-3-8B", "AllenAI", 8030.3, "", "dpo"),
    "allenai/Llama-3.1-Tulu-3-8B": ("outside:allenai/Llama-3.1-Tulu-3-8B", "Llama-3.1-Tulu-3-8B", "AllenAI", 8030.3, "", "rlvr"),
    "allenai/Llama-3.1-Tulu-3.1-8B": ("outside:allenai/Llama-3.1-Tulu-3-8B", "Llama-3.1-Tulu-3-8B", "AllenAI", 8030.3, "", "rlvr-3.1"),
    "allenai/Llama-3.1-Tulu-3-70B-SFT": ("outside:allenai/Llama-3.1-Tulu-3-70B", "Llama-3.1-Tulu-3-70B", "AllenAI", 70553.8, "", "sft"),
    "allenai/Llama-3.1-Tulu-3-70B-DPO": ("outside:allenai/Llama-3.1-Tulu-3-70B", "Llama-3.1-Tulu-3-70B", "AllenAI", 70553.8, "", "dpo"),
    "allenai/Llama-3.1-Tulu-3-70B": ("outside:allenai/Llama-3.1-Tulu-3-70B", "Llama-3.1-Tulu-3-70B", "AllenAI", 70553.8, "", "rlvr"),
    "allenai/Llama-3.1-Tulu-3-405B-SFT": ("outside:allenai/Llama-3.1-Tulu-3-405B", "Llama-3.1-Tulu-3-405B", "AllenAI", 405853.4, "", "sft"),
    "allenai/Llama-3.1-Tulu-3-405B-DPO": ("outside:allenai/Llama-3.1-Tulu-3-405B", "Llama-3.1-Tulu-3-405B", "AllenAI", 405853.4, "", "dpo"),
    "allenai/Llama-3.1-Tulu-3-405B": ("outside:allenai/Llama-3.1-Tulu-3-405B", "Llama-3.1-Tulu-3-405B", "AllenAI", 405853.4, "", "rlvr"),
    # OpenBMB / MiniCPM
    "openbmb/MiniCPM4-0.5B": ("outside:openbmb/MiniCPM4-0.5B", "MiniCPM4-0.5B", "OpenBMB", 500.0, "", "instruct"),
    "openbmb/MiniCPM5-1B": ("outside:openbmb/MiniCPM5-1B", "MiniCPM5-1B", "OpenBMB", 1000.0, "", "reasoning"),
    # Tencent / Hunyuan
    "tencent/Hunyuan-0.5B-Instruct": (
        "outside:tencent/Hunyuan-0.5B",
        "Hunyuan-0.5B",
        "Tencent",
        500.0,
        "",
        "instruct",
    ),
    # NVIDIA / Nemotron
    "nvidia/Nemotron-Flash-1B": (
        "outside:nvidia/Nemotron-Flash-1B",
        "Nemotron-Flash-1B",
        "NVIDIA",
        1000.0,
        "",
        "base",
    ),
    # Microsoft / Phi
    "microsoft/phi-2": ("outside:microsoft/phi-2", "Phi-2", "Microsoft", 2700.0, "", "base"),
    "microsoft/Phi-4-mini-instruct": (
        "outside:microsoft/Phi-4-mini",
        "Phi-4-Mini",
        "Microsoft",
        3800.0,
        "",
        "instruct",
    ),
    # Other outside models
    "Maincode/Maincoder-1B": ("outside:Maincode/Maincoder-1B", "Maincoder-1B", "Maincode", 1000.0, "", "base"),
    "MultiverseComputingCAI/LittleLamb": (
        "outside:MultiverseComputingCAI/LittleLamb",
        "LittleLamb",
        "Multiverse Computing",
        300.0,
        "",
        "instruct",
    ),
    # Thinking Machines Lab's Inkling 2 Mini (3 December 2026, Justin: "add inkling to fleet.models table"): the open
    # teacher held in Ollama here, Apache 2.0, one release that reasons before it answers. 26.4B parameters in all
    # (26,388,641,280 by the checkpoint's own count), 3.4B active a token; it carries no board readings yet.
    "thinkingmachines/Inkling-2-Mini": (
        "outside:thinkingmachines/Inkling-2-Mini",
        "Inkling-2-Mini",
        "Thinking Machines",
        26388.6,
        "",
        "instruct",
    ),
}

_TUNING_SUFFIX_RE = re.compile(r"-(?:base|instruct|it|pt|chat)$", re.IGNORECASE)


def make_variant_key(model_key: str, base: str, tuning: str) -> str:
    """Build deterministic `fleet.model_variants.variant_key` from `(model_key, base, tuning)`."""
    clean_tuning = tuning or "base"
    return f"{model_key}@{base}:{clean_tuning}" if base else f"{model_key}@{clean_tuning}"


def _infer_params_m(text_id: str) -> float | None:
    m = re.search(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*([kKmMbB])(?:$|[-_/@])", text_id)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "b":
        return val * 1000.0
    if unit == "k":
        return round(val / 1000.0, 4)
    return val


def _infer_tuning(name: str) -> str:
    low = name.lower()
    if "simpo" in low:
        return "simpo"
    if "rlvr" in low or "-rl" in low or "rocket-rlvr" in low:
        return "rlvr"
    if "tool-calling" in low or "tool-leg" in low or "five-tools" in low or "ned-kelly-five" in low:
        return "tool-calling"
    if "instruct" in low or "chat" in low or low.endswith("-it"):
        return "instruct"
    if "-s2" in low or "-s1" in low or "sft" in low or "decay-soup" in low or "soup" in low:
        return "sft"
    if "-r-" in low:
        return "reasoning"
    return "base"


def normalize_outside_model(
    raw_repo: str,
) -> tuple[str, str, str, str, float | None, str, str, str]:
    """Return `(model_key, variant_key, display_name, org, params_m, base, tuning, hf_repo)`."""
    repo = OUTSIDE_ALIASES.get(raw_repo, raw_repo)
    if repo in KNOWN_OUTSIDE_META:
        model_key, display, org, params_m, base, tuning = KNOWN_OUTSIDE_META[repo]
    else:
        parts = repo.split("/", 1)
        org = parts[0] if len(parts) == 2 else ""
        leaf = parts[-1]
        family_leaf = _TUNING_SUFFIX_RE.sub("", leaf) or leaf
        family_repo = f"{org}/{family_leaf}" if org else family_leaf
        model_key = f"outside:{family_repo}"
        display = family_leaf
        params_m = _infer_params_m(repo)
        base = ""
        tuning = _infer_tuning(repo)
    variant_key = make_variant_key(model_key, base, tuning)
    return (model_key, variant_key, display, org, params_m, base, tuning, repo)


def classify_ship_run(
    run_id: str,
    run_name: str | None = None,
    chartered: dict[str, Any] | None = None,
) -> tuple[str, str, float, str, str, float] | None:
    """Map an active Nothing Up ship `run_id` to `(model_key, model_name, model_params_m, base, tuning, variant_params_m)`.

    Returns `None` for retired sizes (`1m`, `9m`, `21m`, `50m`, etc.) and un-promoted ablation runs so
    `fleet.models` only ever contains active Nothing Up ship classes under `org = 'Nothing Up'`.
    """
    if run_id in CANONICAL_SHIP_VARIANTS:
        mkey, base, tuning, vparams = CANONICAL_SHIP_VARIANTS[run_id]
        meta = ACTIVE_SHIP_MODEL_BY_KEY[mkey]
        return (mkey, meta["name"], float(meta["params_m"]), base, tuning, vparams)

    ch = chartered or {}
    ch_model = str(ch.get("model") or "").lower()
    ch_base = str(ch.get("base") or "").lower()
    ch_arm = str(ch.get("arm") or "").lower()
    label = (run_name or "").strip()
    low = label.lower()

    # Determine active model class from chartered metadata or canonical chartered prefix
    model_key: str | None = None
    base: str = ""
    if ch_model == "edith-cowan" or low.startswith(("70m@c29", "70m@c30")):
        # Exclude stopped hull-screen / probe ablations unless explicitly chartered as base/fitout
        if any(tag in low for tag in ("hull-exp", "probe", "traj-soup")) and not ch_model:
            return None
        model_key = "nothing-up/edith-cowan"
        base = "Base B" if ("base-b" in ch_base or "c30" in low) else "Base A"
    elif ch_model == "fred-emery" or low.startswith(("500m@c1", "500m@c2", "300m@c1", "300m@c2")):
        model_key = "nothing-up/fred-emery"
        base = "Base B" if ("base-b" in ch_base or "c2" in low) else "Base A"
    elif ch_model in ("ned-kelly", "ned-kelly-7m") or low.startswith(("7m@c9", "7m@c10")):
        model_key = "nothing-up/ned-kelly-7m"
        base = "Base B" if ("base-b" in ch_base or "c10" in low) else "Base A"
    elif ch_model == "ned-kelly-400k" or low.startswith(("300k@c19", "400k@")):
        model_key = "nothing-up/ned-kelly-400k"
        m_ver = re.search(r"@(c\d+)", low)
        base = m_ver.group(1) if m_ver else "Base A"

    if model_key is None:
        return None

    meta = ACTIVE_SHIP_MODEL_BY_KEY[model_key]
    tuning = _infer_tuning(ch_arm or label)
    mparams = float(meta["params_m"])
    return (model_key, meta["name"], mparams, base, tuning, mparams)


def resolve_ship_variant(
    session: Session, run_id: str
) -> tuple[str, str, float, str, str, float] | None:
    """Look up `run_id` in `CANONICAL_SHIP_VARIANTS` or `fleet.runs` / `fleet.run_specs`."""
    if run_id in CANONICAL_SHIP_VARIANTS:
        return classify_ship_run(run_id)

    row = session.execute(
        text(
            """
            SELECT r.name, rs.spec
            FROM fleet.runs r
            LEFT JOIN fleet.run_specs rs ON rs.run_id = r.run_id
            WHERE r.run_id = :rid
            """
        ),
        {"rid": run_id},
    ).first()
    if row is None:
        return None
    run_name, spec_doc = row[0], row[1]
    chartered = spec_doc.get("chartered") if isinstance(spec_doc, dict) else None
    return classify_ship_run(run_id, run_name=run_name, chartered=chartered)


def route_flat_metric(name: str) -> tuple[str, str] | None:
    """Map a Nothing Up flat metric name to `(benchmark_key, sub_metric)`, or `None` if not a benchmark score."""
    if name.startswith("eval/hole-cards-unseen/"):
        return ("hole-cards-unseen", name.removeprefix("eval/hole-cards-unseen/"))
    if name.startswith("eval/hole-cards-au/"):
        return ("hole-cards-au", name.removeprefix("eval/hole-cards-au/"))
    if name.startswith("eval/task-bpb/"):
        return ("task-bpb", name.removeprefix("eval/task-bpb/"))
    if name.startswith("ratings/"):
        return ("au-ratings", name.removeprefix("ratings/"))
    if name.startswith("browser_tools/"):
        return ("browser-tools", name.removeprefix("browser_tools/"))
    if name.startswith("bfcl/"):
        return ("bfcl", name.removeprefix("bfcl/"))
    if name.startswith("when2call/"):
        return ("when2call", name.removeprefix("when2call/"))
    if name.startswith("arc_easy/"):
        return ("arc-ai2-easy", name.removeprefix("arc_easy/"))
    if name.startswith("arc_challenge/"):
        return ("arc-ai2-challenge", name.removeprefix("arc_challenge/"))
    if name.startswith("tricks/logic_test/"):
        return ("logic", name.removeprefix("tricks/logic_test/"))
    if name.startswith("gain/"):
        return ("question-gain", name.removeprefix("gain/"))
    if name.startswith("niah/"):
        return ("niah-bpb", name.removeprefix("niah/"))
    if name.startswith("ontology_v2/"):
        return ("ontology-v2", name.removeprefix("ontology_v2/"))
    if name.startswith("au_talk/"):
        return ("au-talk", name.removeprefix("au_talk/"))
    if name.startswith("blimp/"):
        return ("blimp", name.removeprefix("blimp/"))
    if name.startswith("ifeval/"):
        return ("ifeval", name.removeprefix("ifeval/"))
    if name.startswith("tools/"):
        return ("tools-legacy", name.removeprefix("tools/"))
    if name.startswith("aa_safety_index/"):
        return ("aa-safety-index", name.removeprefix("aa_safety_index/"))
    if name.startswith("aa_iris_safety/"):
        return ("aa-iris-safety", name.removeprefix("aa_iris_safety/"))
    if name.startswith("aa_cyberseceval/"):
        return ("aa-cyberseceval", name.removeprefix("aa_cyberseceval/"))
    if name.startswith("aa_fortress/"):
        return ("aa-fortress", name.removeprefix("aa_fortress/"))
    if name.startswith("aa_or_bench/"):
        return ("aa-or-bench", name.removeprefix("aa_or_bench/"))
    if name.startswith("aa_safety_adversarial/"):
        return ("aa-safety-adversarial", name.removeprefix("aa_safety_adversarial/"))
    if name.startswith("bfcl_v4/"):
        return ("bfcl-v4", name.removeprefix("bfcl_v4/"))
    if name.startswith("ifbench/"):
        return ("ifbench", name.removeprefix("ifbench/"))
    if name.startswith("aa_omniscience/"):
        return ("aa-omniscience", name.removeprefix("aa_omniscience/"))
    if name.startswith("omniscience_accuracy/"):
        return ("omniscience-accuracy", name.removeprefix("omniscience_accuracy/"))
    if name.startswith("omniscience_honesty/"):
        return ("omniscience-honesty", name.removeprefix("omniscience_honesty/"))
    if name.startswith("gpqa_diamond/"):
        return ("gpqa-diamond", name.removeprefix("gpqa_diamond/"))
    if name.startswith("math500/"):
        return ("math500", name.removeprefix("math500/"))
    return None


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _upsert_model(
    session: Session,
    *,
    model_key: str,
    kind: str,
    name: str,
    org: str,
    params_m: float | None,
) -> None:
    session.execute(
        text(
            """
            INSERT INTO fleet.models (model_key, kind, name, org, params_m)
            VALUES (:model_key, :kind, :name, :org, :params_m)
            ON CONFLICT (model_key) DO UPDATE SET
                name = EXCLUDED.name,
                org = EXCLUDED.org,
                params_m = COALESCE(EXCLUDED.params_m, fleet.models.params_m)
            """
        ),
        {
            "model_key": model_key,
            "kind": kind,
            "name": name,
            "org": org,
            "params_m": params_m,
        },
    )


def _resolve_ship_base_binding(
    session: Session,
    *,
    model_key: str,
    base: str,
    run_id: str | None,
    spec_doc: dict[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    """Resolve `(ship_base_id, effective_licence_track)` via `fleet.ship_bases` + `fleet.runs` (`min(base, run)` lattice)."""
    if not base or model_key.startswith("outside:"):
        return None, None
    sb = session.execute(
        text(
            """
            SELECT sb.id, sb.licence_track
            FROM fleet.ship_bases sb
            JOIN fleet.ship_classes sc ON sc.id = sb.class_id
            WHERE sc.model_key = :mkey AND sb.code = :code
            LIMIT 1
            """
        ),
        {"mkey": model_key, "code": base},
    ).first()
    ship_base_id = str(sb[0]) if sb else None
    base_track = str(sb[1]) if sb else None

    run_track: str | None = None
    if run_id:
        r_lt = session.execute(
            text("SELECT licence_track FROM fleet.runs WHERE run_id = :rid"),
            {"rid": run_id},
        ).scalar_one_or_none()
        if r_lt in ("research", "commercial"):
            run_track = str(r_lt)
    if not run_track and isinstance(spec_doc, dict):
        d_lic = str((spec_doc.get("data") or {}).get("licence") or "").strip().lower()
        if d_lic in ("research", "commercial"):
            run_track = d_lic

    if base_track and run_track:
        eff = "commercial" if (base_track == "commercial" and run_track == "commercial") else "research"
    else:
        eff = base_track or run_track
    return ship_base_id, eff


def _upsert_variant(
    session: Session,
    *,
    variant_key: str,
    model_key: str,
    base: str,
    tuning: str,
    params_m: float | None = None,
    run_id: str | None = None,
    hf_repo: str | None = None,
    ship_base_id: str | None = None,
    licence_track: str | None = None,
) -> None:
    session.execute(
        text(
            """
            INSERT INTO fleet.model_variants (
                variant_key, model_key, base, tuning, params_m, run_id, hf_repo, ship_base_id, licence_track
            )
            VALUES (
                :variant_key, :model_key, :base, :tuning, :params_m, :run_id, :hf_repo, :ship_base_id, :licence_track
            )
            ON CONFLICT (model_key, base, tuning) DO UPDATE SET
                params_m = COALESCE(EXCLUDED.params_m, fleet.model_variants.params_m),
                run_id = COALESCE(EXCLUDED.run_id, fleet.model_variants.run_id),
                hf_repo = COALESCE(EXCLUDED.hf_repo, fleet.model_variants.hf_repo),
                ship_base_id = COALESCE(EXCLUDED.ship_base_id, fleet.model_variants.ship_base_id),
                licence_track = COALESCE(EXCLUDED.licence_track, fleet.model_variants.licence_track)
            """
        ),
        {
            "variant_key": variant_key,
            "model_key": model_key,
            "base": base,
            "tuning": tuning or "base",
            "params_m": params_m,
            "run_id": run_id,
            "hf_repo": hf_repo,
            "ship_base_id": ship_base_id,
            "licence_track": licence_track,
        },
    )


def _upsert_score(
    session: Session,
    *,
    benchmark_key: str,
    model_key: str,
    variant_key: str,
    step: int,
    metric: str,
    value: float,
    se: float | None = None,
    n: int | None = None,
    benchmark_version: str = "",
    clean: str = "",
    source: str = "",
    read_at: datetime | None = None,
) -> None:
    session.execute(
        text(
            """
            INSERT INTO fleet.scores (
                benchmark_key, model_key, variant_key, step, metric, value, se, n,
                benchmark_version, clean, source, read_at
            )
            VALUES (
                :benchmark_key, :model_key, :variant_key, :step, :metric, :value, :se, :n,
                :benchmark_version, :clean, :source, COALESCE(:read_at, now())
            )
            ON CONFLICT (benchmark_key, variant_key, step, metric, benchmark_version)
            DO UPDATE SET
                value = EXCLUDED.value,
                se = COALESCE(EXCLUDED.se, fleet.scores.se),
                n = COALESCE(EXCLUDED.n, fleet.scores.n),
                clean = CASE WHEN EXCLUDED.clean <> '' THEN EXCLUDED.clean ELSE fleet.scores.clean END,
                source = EXCLUDED.source,
                read_at = EXCLUDED.read_at
            WHERE fleet.scores.source <> 'industry_suite' OR EXCLUDED.source = 'industry_suite'
            """
        ),
        {
            "benchmark_key": benchmark_key,
            "model_key": model_key,
            "variant_key": variant_key,
            "step": step,
            "metric": metric,
            "value": float(value),
            "se": float(se) if se is not None and _is_finite(se) else None,
            "n": int(n) if n is not None and _is_finite(n) else None,
            "benchmark_version": benchmark_version,
            "clean": clean,
            "source": source,
            "read_at": read_at,
        },
    )


def seed_benchmarks(session: Session) -> int:
    for b in BENCHMARKS:
        session.execute(
            text(
                """
                INSERT INTO fleet.benchmarks (key, name, publisher, category, primary_metric, better, version, description)
                VALUES (:key, :name, :publisher, :category, :primary_metric, :better, :version, :description)
                ON CONFLICT (key) DO UPDATE SET
                    name = EXCLUDED.name,
                    publisher = EXCLUDED.publisher,
                    category = EXCLUDED.category,
                    primary_metric = EXCLUDED.primary_metric,
                    better = EXCLUDED.better,
                    version = EXCLUDED.version,
                    description = EXCLUDED.description
                """
            ),
            b,
        )
    return len(BENCHMARKS)


def seed_active_ship_models(session: Session) -> int:
    """Register the canonical Nothing Up ship classes (`Ned Kelly 400k`, `Ned Kelly 7M`, `Edith Cowan`, `Fred Emery`)."""
    for m in ACTIVE_SHIP_MODELS:
        _upsert_model(
            session,
            model_key=m["model_key"],
            kind="ship",
            name=m["name"],
            org=m["org"],
            params_m=m["params_m"],
        )
    # Purge any legacy `org='Thorp'` or retired/ablation ship rows from `fleet.models`
    session.execute(
        text(
            """
            DELETE FROM fleet.models
            WHERE kind = 'ship'
              AND model_key <> ALL(:active_keys)
            """
        ),
        {"active_keys": [m["model_key"] for m in ACTIVE_SHIP_MODELS]},
    )
    return len(ACTIVE_SHIP_MODELS)


def seed_known_outside_models(session: Session) -> tuple[int, int]:
    """Register every canonical outside model into `fleet.models` (1 row/model) and `fleet.model_variants`."""
    models_seen: set[str] = set()
    for repo, (model_key, display, org, params_m, base, tuning) in KNOWN_OUTSIDE_META.items():
        _upsert_model(
            session,
            model_key=model_key,
            kind="outside",
            name=display,
            org=org,
            params_m=params_m,
        )
        _upsert_variant(
            session,
            variant_key=make_variant_key(model_key, base, tuning),
            model_key=model_key,
            base=base,
            tuning=tuning,
            params_m=params_m,
            hf_repo=repo,
        )
        models_seen.add(model_key)
    return len(models_seen), len(KNOWN_OUTSIDE_META)


def _bulk_upsert_scores(session: Session, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    dedup: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for r in rows:
        k = (r["benchmark_key"], r["variant_key"], r["step"], r["metric"], r["benchmark_version"])
        dedup[k] = r
    batch = list(dedup.values())
    session.execute(
        text(
            """
            INSERT INTO fleet.scores (
                benchmark_key, model_key, variant_key, step, metric, value, se, n,
                benchmark_version, clean, source, read_at
            )
            VALUES (
                :benchmark_key, :model_key, :variant_key, :step, :metric, :value, :se, :n,
                :benchmark_version, :clean, :source, COALESCE(:read_at, now())
            )
            ON CONFLICT (benchmark_key, variant_key, step, metric, benchmark_version)
            DO UPDATE SET
                value = EXCLUDED.value,
                se = COALESCE(EXCLUDED.se, fleet.scores.se),
                n = COALESCE(EXCLUDED.n, fleet.scores.n),
                clean = CASE WHEN EXCLUDED.clean <> '' THEN EXCLUDED.clean ELSE fleet.scores.clean END,
                source = EXCLUDED.source,
                read_at = EXCLUDED.read_at
            WHERE fleet.scores.source <> 'industry_suite' OR EXCLUDED.source = 'industry_suite'
            """
        ),
        batch,
    )
    return len(batch)


def _ingest_flat_metrics(
    session: Session,
    *,
    model_key: str,
    variant_key: str,
    step: int,
    metrics: dict[str, Any],
    clean: str = "",
    source: str = "",
    read_at: datetime | None = None,
) -> int:
    batch: list[dict[str, Any]] = []
    for full_name, val in metrics.items():
        if not _is_finite(val):
            continue
        routed = route_flat_metric(full_name)
        if routed is None:
            continue
        bench_key, sub = routed
        prefix = full_name.split("/", 1)[0]
        se_val = metrics.get(f"{full_name}/se")
        if se_val is None and sub not in ("se", "n"):
            se_val = metrics.get(f"{prefix}/se")
        n_val = metrics.get(f"{full_name}/n")
        if n_val is None and sub not in ("se", "n"):
            n_val = metrics.get(f"{prefix}/n")
        batch.append(
            {
                "benchmark_key": bench_key,
                "model_key": model_key,
                "variant_key": variant_key,
                "step": step,
                "metric": sub,
                "value": float(val),
                "se": float(se_val) if _is_finite(se_val) else None,
                "n": int(n_val) if _is_finite(n_val) else None,
                "benchmark_version": "",
                "clean": clean,
                "source": source,
                "read_at": read_at,
            }
        )
    return _bulk_upsert_scores(session, batch)


def sync_outside_readings(session: Session) -> tuple[int, int]:
    """Backfill benchmark readings from `metasystem.s4_outside_readings` into `fleet.models` + `fleet.model_variants` + `fleet.scores`."""
    rows = session.execute(
        text(
            """
            SELECT name, kind, model, reading, read_at
            FROM metasystem.s4_outside_readings
            ORDER BY read_at NULLS FIRST, name
            """
        )
    ).all()

    models_seen: set[str] = set()
    scores_written = 0

    for name, kind, model_col, rd, read_at in rows:
        if not isinstance(rd, dict):
            continue

        raw_model = model_col or rd.get("model")
        if not raw_model and name.startswith("outside-70m-"):
            raw_model = name.removeprefix("outside-70m-")
        if not raw_model or not isinstance(raw_model, str):
            continue
        if raw_model.startswith("thorp/") or "@" in raw_model:
            continue

        model_key, variant_key, display, org, params_m, base, tuning, hf_repo = normalize_outside_model(raw_model)
        _upsert_model(
            session,
            model_key=model_key,
            kind="outside",
            name=display,
            org=org,
            params_m=params_m,
        )
        _upsert_variant(
            session,
            variant_key=variant_key,
            model_key=model_key,
            base=base,
            tuning=tuning,
            params_m=params_m,
            hf_repo=hf_repo,
        )
        models_seen.add(model_key)

        clean = str(rd.get("clean") or "")
        src = f"s4_outside_readings:{name}"

        # 1. Flat metrics dicts (`outside-70m-*`, `bfcl-v4`, `five-tools-v4`, etc.)
        if isinstance(rd.get("metrics"), dict) and kind != "deck":
            scores_written += _ingest_flat_metrics(
                session,
                model_key=model_key,
                variant_key=variant_key,
                step=-1,
                metrics=rd["metrics"],
                clean=clean,
                source=src,
                read_at=read_at,
            )

        # 2. `scored` hole-cards readings (`bpb_mean`, `bpb_mean_en`)
        if kind == "scored" and rd.get("set") in ("hole-cards-unseen", "hole-cards-au"):
            bench_key = str(rd["set"])
            if clean == "unwrap-v2" or not clean:
                for mkey in ("bpb_mean", "bpb_mean_en", "ce_mean", "ce_mean_en"):
                    if _is_finite(rd.get(mkey)):
                        _upsert_score(
                            session,
                            benchmark_key=bench_key,
                            model_key=model_key,
                            variant_key=variant_key,
                            step=-1,
                            metric=mkey,
                            value=float(rd[mkey]),
                            n=len(rd["books"]) if isinstance(rd.get("books"), (list, dict)) else None,
                            clean=clean,
                            source=src,
                            read_at=read_at,
                        )
                        scores_written += 1

        # 3. `arc-ai2`
        if kind == "arc-ai2" and isinstance(rd.get("splits"), dict):
            for split_name, bench_key in (("easy", "arc-ai2-easy"), ("challenge", "arc-ai2-challenge")):
                sp = rd["splits"].get(split_name)
                if not isinstance(sp, dict):
                    continue
                for mkey, target in (
                    ("accuracy", "accuracy"),
                    ("excess", "excess"),
                    ("margin_mean", "margin"),
                ):
                    if _is_finite(sp.get(mkey)):
                        _upsert_score(
                            session,
                            benchmark_key=bench_key,
                            model_key=model_key,
                            variant_key=variant_key,
                            step=-1,
                            metric=target,
                            value=float(sp[mkey]),
                            n=int(sp["questions"]) if _is_finite(sp.get("questions")) else None,
                            clean=clean,
                            source=src,
                            read_at=read_at,
                        )
                        scores_written += 1

        # 4. `blimp`
        if kind == "blimp" and _is_finite(rd.get("accuracy")):
            for mkey in ("accuracy", "macro_terms", "accuracy_pairs"):
                if _is_finite(rd.get(mkey)):
                    _upsert_score(
                        session,
                        benchmark_key="blimp",
                        model_key=model_key,
                        variant_key=variant_key,
                        step=-1,
                        metric=mkey,
                        value=float(rd[mkey]),
                        n=int(rd["pairs"]) if _is_finite(rd.get("pairs")) else None,
                        source=src,
                        read_at=read_at,
                    )
                    scores_written += 1
            if isinstance(rd.get("by_field"), dict):
                for fk, fv in rd["by_field"].items():
                    if _is_finite(fv):
                        _upsert_score(
                            session,
                            benchmark_key="blimp",
                            model_key=model_key,
                            variant_key=variant_key,
                            step=-1,
                            metric=f"by_field/{fk}",
                            value=float(fv),
                            source=src,
                            read_at=read_at,
                        )
                        scores_written += 1

        # 5. `logic`
        if kind == "logic" and isinstance(rd.get("logic"), dict):
            lmetrics = rd["logic"].get("metrics") if isinstance(rd["logic"].get("metrics"), dict) else {}
            for lk, lv in lmetrics.items():
                if _is_finite(lv):
                    _upsert_score(
                        session,
                        benchmark_key="logic",
                        model_key=model_key,
                        variant_key=variant_key,
                        step=-1,
                        metric=lk,
                        value=float(lv),
                        source=src,
                        read_at=read_at,
                    )
                    scores_written += 1

        # 6. `ifeval`
        if name.startswith("ifeval-") and _is_finite(rd.get("prompt_strict")):
            bver = "chat512" if "chat512" in name else ""
            for mkey in ("prompt_strict", "instruction_strict", "prompt_loose", "instruction_loose"):
                if _is_finite(rd.get(mkey)):
                    _upsert_score(
                        session,
                        benchmark_key="ifeval",
                        model_key=model_key,
                        variant_key=variant_key,
                        step=-1,
                        metric=mkey,
                        value=float(rd[mkey]),
                        benchmark_version=bver,
                        source=src,
                        read_at=read_at,
                    )
                    scores_written += 1

        # 7. `lm-eval`
        if kind == "lm-eval" and isinstance(rd.get("headline"), dict):
            hl = rd["headline"]
            for task_key, bench_key in (
                ("mmlu", "lm-eval-mmlu"),
                ("gsm8k", "lm-eval-gsm8k"),
                ("hellaswag", "lm-eval-hellaswag"),
                ("boolq", "lm-eval-boolq"),
            ):
                if _is_finite(hl.get(task_key)):
                    se_val = hl.get(f"{task_key}_stderr")
                    _upsert_score(
                        session,
                        benchmark_key=bench_key,
                        model_key=model_key,
                        variant_key=variant_key,
                        step=-1,
                        metric=task_key,
                        value=float(hl[task_key]),
                        se=float(se_val) if _is_finite(se_val) else None,
                        source=src,
                        read_at=read_at,
                    )
                    scores_written += 1

        # 8. `arc` (ARC-AGI)
        if kind == "arc" and _is_finite(rd.get("pass@1")):
            for mkey in ("pass@1", "cell_accuracy", "format_rate"):
                if _is_finite(rd.get(mkey)):
                    _upsert_score(
                        session,
                        benchmark_key="arc-agi",
                        model_key=model_key,
                        variant_key=variant_key,
                        step=-1,
                        metric=mkey,
                        value=float(rd[mkey]),
                        source=src,
                        read_at=read_at,
                    )
                    scores_written += 1

        # 9. `math500`
        if kind == "math500" and _is_finite(rd.get("accuracy")):
            _upsert_score(
                session,
                benchmark_key="math500",
                model_key=model_key,
                variant_key=variant_key,
                step=-1,
                metric="accuracy",
                value=float(rd["accuracy"]),
                n=int(rd["n"]) if _is_finite(rd.get("n")) else None,
                source=src,
                read_at=read_at,
            )
            scores_written += 1

    return len(models_seen), scores_written


def sync_ships(session: Session, run_ids: list[str] | None = None) -> tuple[int, int]:
    """Sync canonical Nothing Up ship models and variants from `fleet.runs` + `fleet.metric_latest`."""
    seed_active_ship_models(session)

    if run_ids is None:
        rows = session.execute(
            text(
                """
                SELECT r.run_id, r.name, rs.spec
                FROM fleet.runs r
                LEFT JOIN fleet.run_specs rs ON rs.run_id = r.run_id
                WHERE r.run_id = ANY(:canonical_rids)
                   OR (
                       r.status = 'finished'
                       AND rs.spec IS NOT NULL
                       AND rs.spec->'chartered'->>'model' IN ('edith-cowan', 'ned-kelly', 'ned-kelly-400k', 'ned-kelly-7m', 'fred-emery')
                   )
                ORDER BY rs.created_at ASC NULLS FIRST, r.run_id
                """
            ),
            {"canonical_rids": list(CANONICAL_SHIP_VARIANTS.keys())},
        ).all()
    else:
        rows = session.execute(
            text(
                """
                SELECT r.run_id, r.name, rs.spec
                FROM fleet.runs r
                LEFT JOIN fleet.run_specs rs ON rs.run_id = r.run_id
                WHERE r.run_id = ANY(:rids)
                ORDER BY rs.created_at ASC NULLS FIRST, r.run_id
                """
            ),
            {"rids": run_ids},
        ).all()

    variants_written = 0
    scores_written = 0

    for run_id, run_name, spec_doc in rows:
        chartered = spec_doc.get("chartered") if isinstance(spec_doc, dict) else None
        resolved = classify_ship_run(run_id, run_name=run_name, chartered=chartered)
        if resolved is None:
            continue
        model_key, model_name, model_params_m, base, tuning, variant_params_m = resolved
        variant_key = make_variant_key(model_key, base, tuning)

        _upsert_model(
            session,
            model_key=model_key,
            kind="ship",
            name=model_name,
            org=NOTHING_UP_ORG,
            params_m=model_params_m,
        )
        ship_base_id, lic_track = _resolve_ship_base_binding(
            session,
            model_key=model_key,
            base=base,
            run_id=run_id,
            spec_doc=spec_doc if isinstance(spec_doc, dict) else None,
        )
        _upsert_variant(
            session,
            variant_key=variant_key,
            model_key=model_key,
            base=base,
            tuning=tuning,
            params_m=variant_params_m,
            run_id=run_id,
            ship_base_id=ship_base_id,
            licence_track=lic_track,
        )
        variants_written += 1

        mrows = session.execute(
            text(
                """
                SELECT name, value, step
                FROM fleet.metric_latest
                WHERE run_id = :rid
                """
            ),
            {"rid": run_id},
        ).all()

        by_step: dict[int, dict[str, float]] = {}
        for mname, mval, mstep in mrows:
            if _is_finite(mval):
                by_step.setdefault(int(mstep), {})[mname] = float(mval)

        for st, mdict in by_step.items():
            scores_written += _ingest_flat_metrics(
                session,
                model_key=model_key,
                variant_key=variant_key,
                step=st,
                metrics=mdict,
                clean="unwrap-v2",
                source="fleet.metric_latest",
            )

    return variants_written, scores_written


def ingest_eval_json(
    session: Session,
    *,
    run_id: str,
    step: int,
    json_path: Path,
    clean: str = "unwrap-v2",
) -> int:
    """Ingest a scratch eval JSON (`{evaluator: {metric: val}}`) into `fleet.metrics` and `fleet.scores`."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    flat: dict[str, float] = {}
    for _ev_name, mdict in data.items():
        if not isinstance(mdict, dict) or "error" in mdict:
            continue
        for k, v in mdict.items():
            if _is_finite(v):
                flat[k] = float(v)

    now_ts = datetime.now(UTC).timestamp()
    if flat:
        session.execute(
            text(
                """
                INSERT INTO fleet.metrics (run_id, step, name, value, ts)
                VALUES (:rid, :step, :name, :val, :ts)
                """
            ),
            [{"rid": run_id, "step": step, "name": mname, "val": mval, "ts": now_ts} for mname, mval in flat.items()],
        )

    resolved = resolve_ship_variant(session, run_id)
    if resolved is None:
        return 0
    model_key, model_name, model_params_m, base, tuning, variant_params_m = resolved
    variant_key = make_variant_key(model_key, base, tuning)

    _upsert_model(
        session,
        model_key=model_key,
        kind="ship",
        name=model_name,
        org=NOTHING_UP_ORG,
        params_m=model_params_m,
    )
    ship_base_id, lic_track = _resolve_ship_base_binding(
        session,
        model_key=model_key,
        base=base,
        run_id=run_id,
    )
    _upsert_variant(
        session,
        variant_key=variant_key,
        model_key=model_key,
        base=base,
        tuning=tuning,
        params_m=variant_params_m,
        run_id=run_id,
        ship_base_id=ship_base_id,
        licence_track=lic_track,
    )
    return _ingest_flat_metrics(
        session,
        model_key=model_key,
        variant_key=variant_key,
        step=step,
        metrics=flat,
        clean=clean,
        source=f"eval_json:{json_path.name}",
    )


def sync_all() -> dict[str, int]:
    with store.session() as session:
        n_bench = seed_benchmarks(session)
        n_ship_models = seed_active_ship_models(session)
        n_out_models_seeded, n_out_variants_seeded = seed_known_outside_models(session)
    with store.session() as session:
        n_out_models_read, n_out_scores = sync_outside_readings(session)
    with store.session() as session:
        n_ship_variants, n_ship_scores = sync_ships(session)
    return {
        "benchmarks": n_bench,
        "ship_models": n_ship_models,
        "ship_variants": n_ship_variants,
        "ship_scores": n_ship_scores,
        "known_outside_models": n_out_models_seeded,
        "known_outside_variants": n_out_variants_seeded,
        "outside_models_with_readings": n_out_models_read,
        "outside_scores": n_out_scores,
    }


if __name__ == "__main__":
    summary = sync_all()
    print("Leaderboard sync complete:", json.dumps(summary, indent=2))
