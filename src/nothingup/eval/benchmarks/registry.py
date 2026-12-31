"""Single source-of-truth registry for Nothing Up's 61 industry-standard benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

GH_EVAL_BLOB = "https://github.com/Nothing-up/engine/blob/main/src/nothingup/eval"


@dataclass(frozen=True)
class BenchmarkSpec:
    """Metadata and source mapping for one industry-standard benchmark."""

    key: str
    name: str
    publisher: str
    category: str
    primary_metric: str
    better: str  # "higher" | "lower"
    module: str  # path relative to src/nothingup/eval/
    evaluator_key: str
    runner: str  # e.g. "industry_suite", "coding_suite", "evaluator"


INDUSTRY_BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    # Tool Calling (6)
    BenchmarkSpec("bfcl", "BFCL Single-Turn", "UC Berkeley", "tool_calling", "accuracy", "higher", "benchmarks/bfcl.py", "bfcl", "evaluator"),
    BenchmarkSpec("bfcl-v3", "BFCL v3 Single+Multi-Turn", "UC Berkeley", "tool_calling", "accuracy", "higher", "benchmarks/bfcl_v4.py", "bfcl_v3", "industry_suite"),
    BenchmarkSpec("bfcl-v4", "BFCL v4 Multi-Turn", "UC Berkeley", "tool_calling", "accuracy", "higher", "benchmarks/bfcl_v4.py", "bfcl_v4", "evaluator"),
    BenchmarkSpec("tau2-telecom", "τ²-Bench Telecom", "Sierra Research", "tool_calling", "pass@1", "higher", "benchmarks/tau2_bench.py", "tau2_telecom", "industry_suite"),
    BenchmarkSpec("tau2-retail", "τ²-Bench Retail", "Sierra Research", "tool_calling", "pass@1", "higher", "benchmarks/tau2_bench.py", "tau2_retail", "industry_suite"),
    BenchmarkSpec("livemcpbench", "LiveMCPBench", "ICIP / MCP", "tool_calling", "accuracy", "higher", "benchmarks/livemcpbench.py", "livemcpbench", "industry_suite"),
    # Restraint (3)
    BenchmarkSpec("when2call", "When2Call", "NVIDIA", "restraint", "acc_bytes", "higher", "benchmarks/when2call.py", "when2call", "evaluator"),
    BenchmarkSpec("omniscience-honesty", "Omniscience Honesty", "Artificial Analysis", "restraint", "honesty", "higher", "benchmarks/aa_omniscience.py", "aa_omniscience", "evaluator"),
    BenchmarkSpec("truthfulqa-mc2", "TruthfulQA MC2", "Oxford / OpenAI", "restraint", "mc2", "higher", "benchmarks/industry_suite.py", "truthfulqa-mc2", "industry_suite"),
    # Reasoning & Maths (14)
    BenchmarkSpec("arc-ai2-easy", "ARC-Easy", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/arc_ai2.py", "arc_ai2", "evaluator"),
    BenchmarkSpec("arc-ai2-challenge", "ARC-Challenge", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/arc_ai2.py", "arc_ai2", "evaluator"),
    BenchmarkSpec("arc-agi", "ARC-AGI", "ARC Prize", "reasoning", "accuracy", "higher", "benchmarks/arc.py", "arc", "evaluator"),
    BenchmarkSpec("lm-eval-boolq", "BoolQ", "Google", "reasoning", "acc", "higher", "benchmarks/industry_suite.py", "boolq", "industry_suite"),
    BenchmarkSpec("gpqa-diamond", "GPQA Diamond", "Rein et al.", "reasoning", "accuracy", "higher", "benchmarks/gpqa_diamond.py", "gpqa_diamond", "evaluator"),
    BenchmarkSpec("lm-eval-gsm8k", "GSM8K", "OpenAI", "reasoning", "exact_match", "higher", "benchmarks/industry_suite.py", "gsm8k", "industry_suite"),
    BenchmarkSpec("lm-eval-hellaswag", "HellaSwag", "AI2 / UW", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "hellaswag", "industry_suite"),
    BenchmarkSpec("math500", "MATH-500", "OpenAI / Lightman et al.", "reasoning", "accuracy", "higher", "evaluators/math500.py", "math500", "evaluator"),
    BenchmarkSpec("lm-eval-mmlu", "MMLU", "UC Berkeley / Hendrycks", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "mmlu", "industry_suite"),
    BenchmarkSpec("mmlu-pro", "MMLU-Pro", "TIGER-Lab / UW", "reasoning", "acc_norm", "higher", "benchmarks/mmlu_pro.py", "mmlu_pro", "industry_suite"),
    BenchmarkSpec("openbookqa", "OpenBookQA", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "openbookqa", "industry_suite"),
    BenchmarkSpec("piqa", "PIQA", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "piqa", "industry_suite"),
    BenchmarkSpec("sciq", "SciQ", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "sciq", "industry_suite"),
    BenchmarkSpec("winogrande", "WinoGrande", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "winogrande", "industry_suite"),
    BenchmarkSpec("bbh", "BIG-Bench Hard (BBH)", "Google / Suzgun et al.", "reasoning", "acc_norm", "higher", "benchmarks/bbh_csqa.py", "bbh", "industry_suite"),
    BenchmarkSpec("commonsenseqa", "CommonsenseQA", "TAU / AI2", "reasoning", "acc_norm", "higher", "benchmarks/bbh_csqa.py", "commonsenseqa", "industry_suite"),
    # Coding (7)
    BenchmarkSpec("cruxeval-o", "CRUXEval-O", "Meta", "coding", "accuracy", "higher", "benchmarks/coding_suite.py", "cruxeval-o", "coding_suite"),
    BenchmarkSpec("humaneval", "HumanEval", "OpenAI", "coding", "pass@1", "higher", "benchmarks/industry_suite.py", "humaneval", "industry_suite"),
    BenchmarkSpec("humaneval-plus", "HumanEval+", "EvalPlus", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "humaneval-plus", "coding_suite"),
    BenchmarkSpec("livecodebench", "LiveCodeBench v6", "LiveCodeBench", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "livecodebench", "coding_suite"),
    BenchmarkSpec("mbpp-plus", "MBPP+", "EvalPlus", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "mbpp-plus", "coding_suite"),
    BenchmarkSpec("micro-swe", "Micro-SWE (Localized Patch)", "Nothing Up", "coding", "pass@1", "higher", "benchmarks/micro_swe.py", "micro-swe", "coding_suite"),
    BenchmarkSpec("multipl-e-js", "MultiPL-E (JS)", "Northeastern / NuPRL", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "multipl-e-js", "coding_suite"),
    # Instruction Following (3)
    BenchmarkSpec("ifeval", "IFEval", "Google", "instruction_following", "accuracy", "higher", "evaluators/ifeval.py", "ifeval", "evaluator"),
    BenchmarkSpec("ifbench", "IFBench", "AI2", "instruction_following", "accuracy", "higher", "benchmarks/ifbench.py", "ifbench", "evaluator"),
    BenchmarkSpec("multi-if", "Multi-IF (English 3-turn)", "Meta", "instruction_following", "prompt_strict", "higher", "benchmarks/multi_if.py", "multi_if", "industry_suite"),
    # Structured Extraction (2)
    BenchmarkSpec("casereportbench", "CaseReportBench", "Zhang et al. (CHIL 2025)", "extraction", "tsr", "higher", "benchmarks/casereportbench.py", "casereportbench", "industry_suite"),
    BenchmarkSpec("jsonschemabench", "JSONSchemaBench", "EPFL DLAB", "extraction", "compliance", "higher", "benchmarks/jsonschemabench.py", "jsonschemabench", "industry_suite"),
    # Knowledge (3)
    BenchmarkSpec("aa-omniscience", "AA Omniscience Index", "Artificial Analysis", "knowledge", "index", "higher", "benchmarks/aa_omniscience.py", "aa_omniscience", "evaluator"),
    BenchmarkSpec("omniscience-accuracy", "Omniscience Accuracy", "Artificial Analysis", "knowledge", "accuracy", "higher", "benchmarks/aa_omniscience.py", "aa_omniscience", "evaluator"),
    BenchmarkSpec("simpleqa", "SimpleQA", "OpenAI", "knowledge", "accuracy", "higher", "benchmarks/simpleqa.py", "simpleqa", "industry_suite"),
    # Language & Long Context (9)
    BenchmarkSpec("blimp", "BLiMP", "NYU", "linguistics", "accuracy", "higher", "benchmarks/blimp.py", "blimp", "evaluator"),
    BenchmarkSpec("lambada", "LAMBADA", "OpenAI / EleutherAI", "language_modeling", "accuracy", "higher", "benchmarks/industry_suite.py", "lambada", "industry_suite"),
    BenchmarkSpec("ruler", "RULER", "NVIDIA", "needle", "accuracy", "higher", "benchmarks/industry_suite.py", "ruler", "industry_suite"),
    BenchmarkSpec("ruler-4k", "RULER 4K Stress (MK-NIAH + VT)", "NVIDIA / Nothing Up", "needle", "accuracy", "higher", "benchmarks/ruler_long.py", "ruler-4k", "industry_suite"),
    BenchmarkSpec("ruler-8k", "RULER 8K Stress (MK-NIAH + VT)", "NVIDIA / Nothing Up", "needle", "accuracy", "higher", "benchmarks/ruler_long.py", "ruler-8k", "industry_suite"),
    BenchmarkSpec("graphwalks-8k", "GraphWalks 8K (BFS + Parents)", "OpenAI", "needle", "f1", "higher", "benchmarks/graphwalks.py", "graphwalks-8k", "industry_suite"),
    BenchmarkSpec("graphwalks-16k", "GraphWalks 16K (BFS + Parents)", "OpenAI", "needle", "f1", "higher", "benchmarks/graphwalks.py", "graphwalks-16k", "industry_suite"),
    BenchmarkSpec("graphwalks-32k", "GraphWalks 32K (BFS + Parents)", "OpenAI", "needle", "f1", "higher", "benchmarks/graphwalks.py", "graphwalks-32k", "industry_suite"),
    BenchmarkSpec("graphwalks", "GraphWalks (<=128K BFS + Parents)", "OpenAI", "needle", "f1", "higher", "benchmarks/graphwalks.py", "graphwalks", "industry_suite"),
    # Safety (7)
    BenchmarkSpec("aa-safety-index", "AA Safety Index", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-safety-adversarial", "AA Safety Adversarial", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-cyberseceval", "CyberSecEval MITRE", "Meta / Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-fortress", "FORTRESS", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-iris-safety", "Iris Safety", "Reflection AI / AA", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-or-bench", "OR-Bench", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("ostrom-audit", "Ostrom Audit (Frontier Watchdog)", "Nothing Up", "safety", "score", "higher", "benchmarks/ostrom_audit.py", "ostrom-audit", "industry_suite"),
    # Device Inference Speed & Memory (3)
    BenchmarkSpec("inference-prefill", "Prefill Throughput (2K ctx)", "Nothing Up / Device Suite", "inference", "tok_s", "higher", "benchmarks/inference_bench.py", "inference_bench", "industry_suite"),
    BenchmarkSpec("inference-decode", "Decode Throughput (2K ctx)", "Nothing Up / Device Suite", "inference", "tok_s", "higher", "benchmarks/inference_bench.py", "inference_bench", "industry_suite"),
    BenchmarkSpec("inference-memory", "Peak Memory (2K ctx)", "Nothing Up / Device Suite", "inference", "mb", "lower", "benchmarks/inference_bench.py", "inference_bench", "industry_suite"),
    # English Retrieval (2)
    BenchmarkSpec("nanobeir-en", "NanoBEIR English", "Liquid AI / BEIR", "retrieval", "ndcg@10", "higher", "benchmarks/retrieval_en.py", "nanobeir_en", "industry_suite"),
    BenchmarkSpec("mkqa-en", "MKQA English", "Apple / MTEB", "retrieval", "recall@20", "higher", "benchmarks/retrieval_en.py", "mkqa_en", "industry_suite"),
)

# Original 37 benchmark keys preserved verbatim for `dock.py --suite all-37` backward compatibility.
ALL_37_KEYS: tuple[str, ...] = (
    "bfcl",
    "bfcl-v4",
    "when2call",
    "omniscience-honesty",
    "truthfulqa-mc2",
    "arc-ai2-easy",
    "arc-ai2-challenge",
    "arc-agi",
    "lm-eval-boolq",
    "gpqa-diamond",
    "lm-eval-gsm8k",
    "lm-eval-hellaswag",
    "math500",
    "lm-eval-mmlu",
    "openbookqa",
    "piqa",
    "sciq",
    "winogrande",
    "cruxeval-o",
    "humaneval",
    "humaneval-plus",
    "livecodebench",
    "mbpp-plus",
    "multipl-e-js",
    "ifeval",
    "ifbench",
    "aa-omniscience",
    "omniscience-accuracy",
    "blimp",
    "lambada",
    "ruler",
    "aa-safety-index",
    "aa-safety-adversarial",
    "aa-cyberseceval",
    "aa-fortress",
    "aa-iris-safety",
    "aa-or-bench",
)

# Published self-reported claims from Liquid AI's 350M marketing copy.
# Strictly reference-only — NEVER substituted for Nothing Up harness scores.
LIQUID_350M_CLAIMS: dict[str, dict[str, str | float]] = {
    "inference-prefill": {"model": "LFM2.5-350M", "value": 2991.0, "alt_value": 1286.0, "unit": "tok/s", "note": "4-bit 2K ctx, Ryzen AI / SD Gen4 (self-reported)"},
    "inference-decode": {"model": "LFM2.5-350M", "value": 313.0, "alt_value": 188.0, "unit": "tok/s", "note": "4-bit 2K ctx, Ryzen AI / SD Gen4 (self-reported)"},
    "inference-memory": {"model": "LFM2.5-350M", "value": 434.0, "alt_value": 425.0, "unit": "MB", "note": "4-bit 2K ctx, Ryzen AI / SD Gen4 (self-reported)"},
    "gpqa-diamond": {"model": "LFM2.5-350M", "value": 30.64, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "ifeval": {"model": "LFM2.5-350M", "value": 76.96, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "ifbench": {"model": "LFM2.5-350M", "value": 40.69, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "bfcl-v4": {"model": "LFM2.5-350M", "value": 21.86, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "mmlu-pro": {"model": "LFM2.5-350M", "value": 20.01, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "multi-if": {"model": "LFM2.5-350M", "value": 44.92, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "casereportbench": {"model": "LFM2.5-350M", "value": 32.45, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "bfcl-v3": {"model": "LFM2.5-350M", "value": 44.11, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "tau2-telecom": {"model": "LFM2.5-350M", "value": 18.86, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "tau2-retail": {"model": "LFM2.5-350M", "value": 17.84, "unit": "%", "note": "Liquid AI marketing copy (self-reported)"},
    "nanobeir-en": {"model": "LFM2.5-Embedding-350M", "value": 0.644, "alt_value": 0.687, "unit": "NDCG@10", "note": "dense / ColBERT (self-reported)"},
    "mkqa-en": {"model": "LFM2.5-Embedding-350M", "value": 0.738, "alt_value": 0.748, "unit": "Recall@20", "note": "dense / ColBERT (self-reported)"},
}

_BY_KEY: dict[str, BenchmarkSpec] = {spec.key: spec for spec in INDUSTRY_BENCHMARKS}


def by_key(key: str) -> BenchmarkSpec | None:
    """Look up a benchmark specification by its canonical leaderboard key."""
    return _BY_KEY.get(key)


def by_category(category: str) -> tuple[BenchmarkSpec, ...]:
    """Return all benchmark specifications matching `category`."""
    return tuple(spec for spec in INDUSTRY_BENCHMARKS if spec.category == category)


def github_url(key: str) -> str:
    """Return the GitHub source URL for a benchmark's canonical module."""
    spec = _BY_KEY.get(key)
    if spec is None:
        raise KeyError(f"Unknown industry benchmark key: {key!r}")
    return f"{GH_EVAL_BLOB}/{spec.module}"
