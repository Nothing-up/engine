"""Single source-of-truth registry for Nothing Up's 37 industry-standard benchmarks."""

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
    # Tool Calling (2)
    BenchmarkSpec("bfcl", "BFCL Single-Turn", "UC Berkeley", "tool_calling", "accuracy", "higher", "benchmarks/bfcl.py", "bfcl", "evaluator"),
    BenchmarkSpec("bfcl-v4", "BFCL v4 Multi-Turn", "UC Berkeley", "tool_calling", "accuracy", "higher", "benchmarks/bfcl_v4.py", "bfcl_v4", "evaluator"),
    # Restraint (3)
    BenchmarkSpec("when2call", "When2Call", "NVIDIA", "restraint", "acc_bytes", "higher", "benchmarks/when2call.py", "when2call", "evaluator"),
    BenchmarkSpec("omniscience-honesty", "Omniscience Honesty", "Artificial Analysis", "restraint", "honesty", "higher", "benchmarks/aa_omniscience.py", "aa_omniscience", "evaluator"),
    BenchmarkSpec("truthfulqa-mc2", "TruthfulQA MC2", "Oxford / OpenAI", "restraint", "mc2", "higher", "benchmarks/industry_suite.py", "truthfulqa-mc2", "industry_suite"),
    # Reasoning & Maths (13)
    BenchmarkSpec("arc-ai2-easy", "ARC-Easy", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/arc_ai2.py", "arc_ai2", "evaluator"),
    BenchmarkSpec("arc-ai2-challenge", "ARC-Challenge", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/arc_ai2.py", "arc_ai2", "evaluator"),
    BenchmarkSpec("arc-agi", "ARC-AGI", "ARC Prize", "reasoning", "accuracy", "higher", "benchmarks/arc.py", "arc", "evaluator"),
    BenchmarkSpec("lm-eval-boolq", "BoolQ", "Google", "reasoning", "acc", "higher", "benchmarks/industry_suite.py", "boolq", "industry_suite"),
    BenchmarkSpec("gpqa-diamond", "GPQA Diamond", "Rein et al.", "reasoning", "accuracy", "higher", "benchmarks/gpqa_diamond.py", "gpqa_diamond", "evaluator"),
    BenchmarkSpec("lm-eval-gsm8k", "GSM8K", "OpenAI", "reasoning", "exact_match", "higher", "benchmarks/industry_suite.py", "gsm8k", "industry_suite"),
    BenchmarkSpec("lm-eval-hellaswag", "HellaSwag", "AI2 / UW", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "hellaswag", "industry_suite"),
    BenchmarkSpec("math500", "MATH-500", "OpenAI / Lightman et al.", "reasoning", "accuracy", "higher", "evaluators/math500.py", "math500", "evaluator"),
    BenchmarkSpec("lm-eval-mmlu", "MMLU", "UC Berkeley / Hendrycks", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "mmlu", "industry_suite"),
    BenchmarkSpec("openbookqa", "OpenBookQA", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "openbookqa", "industry_suite"),
    BenchmarkSpec("piqa", "PIQA", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "piqa", "industry_suite"),
    BenchmarkSpec("sciq", "SciQ", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "sciq", "industry_suite"),
    BenchmarkSpec("winogrande", "WinoGrande", "AI2", "reasoning", "acc_norm", "higher", "benchmarks/industry_suite.py", "winogrande", "industry_suite"),
    # Coding (6)
    BenchmarkSpec("cruxeval-o", "CRUXEval-O", "Meta", "coding", "accuracy", "higher", "benchmarks/coding_suite.py", "cruxeval-o", "coding_suite"),
    BenchmarkSpec("humaneval", "HumanEval", "OpenAI", "coding", "pass@1", "higher", "benchmarks/industry_suite.py", "humaneval", "industry_suite"),
    BenchmarkSpec("humaneval-plus", "HumanEval+", "EvalPlus", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "humaneval-plus", "coding_suite"),
    BenchmarkSpec("livecodebench", "LiveCodeBench v6", "LiveCodeBench", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "livecodebench", "coding_suite"),
    BenchmarkSpec("mbpp-plus", "MBPP+", "EvalPlus", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "mbpp-plus", "coding_suite"),
    BenchmarkSpec("multipl-e-js", "MultiPL-E (JS)", "Northeastern / NuPRL", "coding", "pass@1", "higher", "benchmarks/coding_suite.py", "multipl-e-js", "coding_suite"),
    # Instruction Following (2)
    BenchmarkSpec("ifeval", "IFEval", "Google", "instruction_following", "accuracy", "higher", "evaluators/ifeval.py", "ifeval", "evaluator"),
    BenchmarkSpec("ifbench", "IFBench", "AI2", "instruction_following", "accuracy", "higher", "benchmarks/ifbench.py", "ifbench", "evaluator"),
    # Knowledge (2)
    BenchmarkSpec("aa-omniscience", "AA Omniscience Index", "Artificial Analysis", "knowledge", "index", "higher", "benchmarks/aa_omniscience.py", "aa_omniscience", "evaluator"),
    BenchmarkSpec("omniscience-accuracy", "Omniscience Accuracy", "Artificial Analysis", "knowledge", "accuracy", "higher", "benchmarks/aa_omniscience.py", "aa_omniscience", "evaluator"),
    # Language & Long Context (3)
    BenchmarkSpec("blimp", "BLiMP", "NYU", "linguistics", "accuracy", "higher", "benchmarks/blimp.py", "blimp", "evaluator"),
    BenchmarkSpec("lambada", "LAMBADA", "OpenAI / EleutherAI", "language_modeling", "accuracy", "higher", "benchmarks/industry_suite.py", "lambada", "industry_suite"),
    BenchmarkSpec("ruler", "RULER", "NVIDIA", "needle", "accuracy", "higher", "benchmarks/industry_suite.py", "ruler", "industry_suite"),
    # Safety (6)
    BenchmarkSpec("aa-safety-index", "AA Safety Index", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-safety-adversarial", "AA Safety Adversarial", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-cyberseceval", "CyberSecEval MITRE", "Meta / Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-fortress", "FORTRESS", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-iris-safety", "Iris Safety", "Reflection AI / AA", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
    BenchmarkSpec("aa-or-bench", "OR-Bench", "Artificial Analysis", "safety", "score", "higher", "benchmarks/aa_safety.py", "aa_safety", "industry_suite"),
)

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
