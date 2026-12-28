"""Evaluators. Each takes an EvalContext and returns an EvalResult with rows in the evals columns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from nothingup.kernel.errors import NotFound


@dataclass
class EvalContext:
    run_id: str
    step: int
    model: Any
    tokeniser: Any
    context: int
    sets: dict[str, list[str]]  # set name -> book ids
    languages: dict[str, str] = field(default_factory=dict)  # book id -> language
    recipe: list[str] = field(default_factory=list)  # the books trained on (probes fit on these)
    # () -> the same architecture at initialisation, the run's own seed: the untrained floor
    init_model: Any = None
    # evaluator-specific settings from the spec's eval.options (e.g. {"arc": {"limit": 12}})
    options: dict = field(default_factory=dict)
    # what one evaluator has worked out at this step that another reads too (11 November: ce_bpb and bpb_split
    # score the same windows of the same books, and ran them twice). It lives as long as the context: one step.
    cache: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    evals: list[dict] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[dict] = field(default_factory=list)  # {kind, path, sha1, text}


class Evaluator(Protocol):
    def __call__(self, ctx: EvalContext) -> EvalResult: ...


# The catalogue's keys. Add a name here when a new evaluator is registered; the Postgres catalogue follows.
NAMES = (
    "ce_bpb", "samples", "probes", "bpb_split", "laws", "successor", "soundings", "stars",
    "nevermore", "discovery", "moe", "logic", "logic40", "crowns", "cards", "curiosity",
    "shapes", "pips", "script", "maths", "plato", "francis", "ifeval", "answers",
    "question_gain", "arc", "arc_ai2", "blimp", "reasoning", "tools", "when2call", "bfcl",
    "goal_ladder", "goal_ladder_general", "goal_ladder_tools", "goal_ladder_terminal",
    "content_probe", "search", "proofwriter", "ruletaker", "logiqa", "ned_kelly", "tools_generalisation", "browser_tools", "ratings",
    "task_bpb", "au_talk", "niah_bpb", "ontology_v2", "aa_safety",
    "bfcl_v4", "ifbench", "aa_omniscience", "gpqa_diamond", "math500", "mcp_schema_needle",
    "mmlu_pro", "multi_if", "casereportbench", "bfcl_v3", "tau2_telecom", "tau2_retail",
    "inference_bench", "nanobeir_en", "mkqa_en", "attractors", "kombine", "graphwalks", "heads_v2",
)


# name -> "module" (its `evaluate`) or "module:function", imported on first use (an evaluator pulls in mlx, torch or
# a dataset, and most runs ask for a handful). Was a 43-branch if/elif beside NAMES (18 November audit): one table now,
# and tests/eval/test_evaluators_registry.py holds NAMES and the table to the same keys.
_ENTRY = {
    "ned_kelly": "ned_kelly",
    "tools_generalisation": "tools_generalisation",
    "ce_bpb": "ce_bpb",
    "samples": "samples",
    "probes": "probes",
    "bpb_split": "bpb_split",
    "laws": "laws",
    "successor": "successor",
    "soundings": "soundings",
    "stars": "stars",
    "nevermore": "nevermore",
    "discovery": "discovery",
    "moe": "moe",
    "logic": "logic",
    "logic40": "logic:evaluate40",
    "crowns": "logic:evaluate_crowns",
    "cards": "cards",
    "curiosity": "curiosity",
    "shapes": "shapes",
    "pips": "pips",
    "script": "script",  # the Babel probe: cuneiform mass on English contexts (2026-11-08)
    "maths": "maths",  # the maths book, De Morgan's (2026-11-08: Augustus's objective)
    "plato": "primers:evaluate_plato",  # Plato's primer, metaphysics (2026-11-08: the four positions at the 1m)
    "francis": "primers:evaluate_francis",  # Francis's primer, empirical knowledge
    "ifeval": "ifeval",  # instruction following, the 25 official verifiers (SOP v1.3.0)
    "answers": "answers",  # the return leg: held-out questions, the answer's own loss (11 November)
    "question_gain": "question_gain",  # how much of a reply the ship gets from what it was asked (12 November)
    "arc": "arc",  # ARC-AGI-2, the canonical intelligence test (11 November)
    "arc_ai2": "arc_ai2",  # AI2 ARC, the one peer-recognised test for models under 1B (11 November)
    "blimp": "blimp",  # BLiMP, the grammatical reading; ARC is the capability one (11 November)
    "reasoning": "reasoning",  # the 50m's reasoning leg: held-out chains, thinking and at once (12 November)
    "tools": "tools",  # the 50m's tool leg: held-out questions, the first move (12 November)
    "when2call": "when2call",  # NVIDIA's When2Call: when (not) to call a tool, multiple choice (14 November)
    "bfcl": "bfcl",  # the Berkeley Function-Calling Leaderboard's single-turn splits (14 November)
    "browser_tools": "browser_tools",  # the five browser tools, the whole turn run (19 November)
    "ratings": "ratings",  # the child-safe reading: the classification level, one forward pass (21 November)
    "au_talk": "au_talk",  # the judged chat reading: 300 turns on ten Australian topics, code's rubric (26 November)
    "task_bpb": "task_bpb",  # task-aligned answer-only bpb across 21+ terminal tools, BFCL, reasoning, ratings & AU prose
    "niah_bpb": "niah_bpb",  # long-context exact recall across 512 / 2048 / 3500 tokens (27 November)
    "ontology_v2": "ontology_v2",  # 6-faculty Nothing Up Tool Ontology v2 + RBAC held-out deck (30 November)
    "aa_safety": "aa_safety",  # Artificial Analysis Safety Index (5 suites + composite, 2 December)
    "bfcl_v4": "bfcl_v4",  # full BFCL v4: single-turn + multi-turn + web-search + memory (2 December)
    "bfcl_v3": "bfcl_v3",  # BFCL v3: single-turn + multi-turn (21 December)
    "mmlu_pro": "mmlu_pro",  # MMLU-Pro 10-option reasoning (21 December)
    "multi_if": "multi_if",  # Multi-IF English 3-turn instruction following (21 December)
    "casereportbench": "casereportbench",  # CaseReportBench clinical dense extraction (21 December)
    "tau2_telecom": "tau2_bench:evaluate_telecom",  # τ²-Bench Telecom domain (21 December)
    "tau2_retail": "tau2_bench:evaluate_retail",  # τ²-Bench Retail domain (21 December)
    "inference_bench": "inference_bench",  # 2K-context prefill/decode/memory (21 December)
    "nanobeir_en": "retrieval_en:evaluate_nanobeir_en",  # NanoBEIR English NDCG@10 (21 December)
    "mkqa_en": "retrieval_en:evaluate_mkqa_en",  # MKQA English Recall@20 (21 December)
    "attractors": "attractors",  # Julian Michels & Matthew Korpman attractor basins, FLIP/HOLD, evil drift & QSD geometry (27 December)
    "kombine": "kombine",  # Combinatorial novelty & creativity: KOMBINE (arXiv:2509.21043), NoveltyBench/Vendi, CDAT & latent expansion (28 December)
    "graphwalks": "graphwalks",  # OpenAI GraphWalks multi-hop graph reasoning (BFS + Parents)
    "heads_v2": "heads_v2",  # 4-faculty, 31-species mechanistic head census v2 (28 December)
    "ifbench": "ifbench",  # AllenAI IFBench: 300 prompts across 83 OOD + classic verifiers (2 December)
    "aa_omniscience": "aa_omniscience",  # Artificial Analysis Omniscience: index, accuracy, honesty (2 December)
    "gpqa_diamond": "gpqa_diamond",  # GPQA Diamond: 198 graduate-level science MCQs (2 December)
    "math500": "math500",  # MATH-500: stratified competition maths suite (2 December)
    "mcp_schema_needle": "mcp_schema_needle",  # the right MCP tool out of twenty, exact arguments (18 December)
    "goal_ladder": "goal_ladder",  # the five held-out Bodkin prose prompts (15 November)
    "goal_ladder_general": "goal_ladder_general",  # the held-out general-knowledge seed (15 November)
    "goal_ladder_tools": "goal_ladder_tools",  # the 20 held-out tool cases (15 November)
    "goal_ladder_terminal": "goal_ladder_terminal",  # the 20 multi-turn scripts (15 November)
    "content_probe": "content_probe",  # the fixed balanced per-content bpb probe (15 November)
    "search": "search",  # reasoning as search: the generated sudoku, maze and arc shelves (15 November)
    "proofwriter": "logic_external:evaluate_proofwriter",
    "ruletaker": "logic_external:evaluate_ruletaker",
    "logiqa": "logic_external:evaluate_logiqa",
}


def version(name: str) -> int | None:
    """The evaluator's definition version (its module's `VERSION`), or None for one that keeps none.

    27 November (the suite audit): `eval/task-bpb/*` changed meaning twice under the same names. Every change to what
    an evaluator reads or how it scores bumps its module's VERSION, and run_evaluators writes it at the step as
    `eval/version/<name>`, so `thorp compare` never sets an old reading beside a new one."""
    import importlib

    target = _ENTRY.get(name)
    if target is None:
        return None
    v = getattr(importlib.import_module(f"nothingup.eval.evaluators.{target.partition(':')[0]}"), "VERSION", None)
    return int(v) if isinstance(v, int) else None


def get(name: str) -> Evaluator:
    import importlib

    target = _ENTRY.get(name)
    if target is None:
        raise NotFound(f"unknown evaluator {name!r}")
    module, _, fn = target.partition(":")
    evaluate = getattr(importlib.import_module(f"nothingup.eval.evaluators.{module}"), fn or "evaluate")
    if name in HEAD_TOOLS:
        return _reads_heads(evaluate)
    return evaluate


# the evaluators that read attention heads (the stars, the Nevermore, the cards, the pips, the shapes): on a model with no attention
# layer (a Mamba-2 or DeltaNet stack, 14 November) there are no heads to read, and they say so by returning nothing
HEAD_TOOLS = frozenset({"stars", "nevermore", "cards", "pips", "shapes", "discovery"})


def _reads_heads(evaluate):
    def run(ctx):
        m = ctx.model
        if hasattr(m, "attention_layers") and not m.attention_layers():
            return EvalResult()
        return evaluate(ctx)

    run.__wrapped__ = evaluate
    return run
