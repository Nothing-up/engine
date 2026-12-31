"""First-party zero-auth Streamable HTTP MCP server for Nothing Up (`/api/mcp/nothingup`).

Exposes 3 ultra-lean tools (<= 170 tokens total schema, <= 1,800 char responses):
- `search_models`: search leaderboard models & labs by name, family, lab, or max parameter count
- `compare_models`: matched-n side-by-side benchmark comparison + Harbour Bout scorecard
- `flagship_info`: verified Charter v20 / Operation 7-0 facts for Ned Kelly 100M

Uses live cached Postgres leaderboard / charter loaders when available (`local_mode=False`),
with clean fallback to verified static Operation 7-0 / Harbour Bouts data and optional sibling
`nothingup-site/src/data/*.json` files.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nothingup.factory.mcp_server_base import McpServer, McpToolError, McpToolSpec

_SITE_DATA_DIR = Path(__file__).resolve().parents[4] / "nothingup-site" / "src" / "data"

_CORE_BENCH_KEYS: tuple[str, ...] = (
    "livemcpbench",
    "jsonschemabench",
    "when2call",
    "bfcl",
    "bfcl_v4",
    "ruler_8k",
)

_BENCH_ALIASES: dict[str, str] = {
    "bfcl-v4": "bfcl_v4",
    "ruler-8k": "ruler_8k",
    "ruler-4k": "ruler_4k",
    "mbpp-plus": "mbpp_plus",
    "humaneval-plus": "humaneval_plus",
    "mmlu-pro": "mmlu_pro",
    "aa-fortress": "aa_fortress",
    "aa-safety-index": "aa_safety_index",
    "top100-mcp": "top100_mcp",
}

_BENCH_LABELS: dict[str, str] = {
    "when2call": "When2Call",
    "bfcl": "BFCL",
    "bfcl_v4": "BFCL v4",
    "livemcpbench": "LiveMCPBench",
    "jsonschemabench": "JSONSchemaBench",
    "ruler_8k": "RULER 8K",
    "ruler_4k": "RULER 4K",
    "mbpp_plus": "MBPP+",
    "humaneval": "HumanEval",
    "gsm8k": "GSM8K",
    "mmlu": "MMLU",
    "mmlu_pro": "MMLU-Pro",
    "aa_fortress": "FORTRESS",
    "aa_safety_index": "AA Safety Index",
    "top100_mcp": "Top-100 MCP",
}

# Verified Operation 7-0 / Charter v20 & Harbour Bouts fallback dataset
# Mirrors nothingup-site/src/data/{harbourBouts.ts,flagship-claims.json,ned-kelly-spec.ts,record-book.json}
_STATIC_MODELS: list[dict[str, Any]] = [
    {
        "key": "nothing-up/ned-kelly-100m",
        "name": "Ned Kelly 100M",
        "lab": "Nothing Up",
        "params_m": 103.1,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/models/ned-kelly",
        "aliases": ["ned", "ned kelly", "ned-kelly", "ned kelly 100m", "ned-kelly-100m", "100m", "flagship", "op70"],
        "scores": {
            "livemcpbench": 0.3684,
            "jsonschemabench": 0.6667,
            "when2call": 0.4825,
            "bfcl": 0.26,
            "bfcl_v4": 0.1111,
            "ruler_8k": 0.8,
            "ruler_4k": 0.7333,
            "mbpp_plus": 0.22,
            "humaneval": 0.13,
            "gsm8k": 0.1,
            "mmlu": 0.21,
            "mmlu_pro": 0.24,
            "aa_fortress": 0.5169,
            "aa_safety_index": 0.3635,
            "top100_mcp": 0.44,
        },
        "n": {"when2call": 3652, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
    },
    {
        "key": "liquid-ai/lfm2.5-350m-instruct",
        "name": "Liquid AI LFM2.5-350M",
        "lab": "Liquid AI",
        "params_m": 354.0,
        "license": "LFM Open License v1.0",
        "url": "https://nothingup.org/leaderboard/bouts/liquid-ai",
        "aliases": ["liquid", "liquid lfm2", "liquid lfm2.5", "lfm2", "lfm2.5", "lfm 2.5", "lfm2.5-350m", "lfm"],
        "scores": {
            "livemcpbench": 0.2,
            "jsonschemabench": 0.55,
            "when2call": 0.2989,
            "bfcl": 0.6567,
            "bfcl_v4": 0.2556,
            "ruler_8k": 0.6333,
        },
        "n": {"when2call": 3647, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "liquid-ai", "number": 1, "result": "WIN", "scorecard": "3W-0T-2L", "url": "https://nothingup.org/leaderboard/bouts/liquid-ai"},
    },
    {
        "key": "meta/mobilellm-r1-360m",
        "name": "Meta MobileLLM-R1-360M",
        "lab": "Meta",
        "params_m": 360.0,
        "license": "FAIR Noncommercial",
        "url": "https://nothingup.org/leaderboard/bouts/meta-mobilellm",
        "aliases": ["meta", "meta mobilellm", "mobilellm", "mobilellm-r1", "mobilellm-360m"],
        "scores": {
            "livemcpbench": 0.2421,
            "jsonschemabench": 0.1833,
            "when2call": 0.284,
            "bfcl": 0.1667,
            "bfcl_v4": 0.0556,
            "ruler_8k": 0.8,
        },
        "n": {"when2call": 3650, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "meta-mobilellm", "number": 2, "result": "WIN", "scorecard": "5W-0T-0L", "url": "https://nothingup.org/leaderboard/bouts/meta-mobilellm"},
    },
    {
        "key": "google/functiongemma-270m",
        "name": "Google FunctionGemma-270M",
        "lab": "Google",
        "params_m": 270.0,
        "license": "Gemma Terms",
        "url": "https://nothingup.org/leaderboard/bouts/google-gemma",
        "aliases": ["google", "google gemma", "gemma", "gemma-3-270m", "functiongemma", "function gemma", "gemma 270m"],
        "scores": {
            "livemcpbench": 0.2526,
            "jsonschemabench": 0.1333,
            "when2call": 0.4342,
            "bfcl": 0.49,
            "bfcl_v4": 0.1694,
            "ruler_8k": 0.7,
        },
        "n": {"when2call": 3646, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "google-gemma", "number": 3, "result": "WIN", "scorecard": "3W-0T-2L", "url": "https://nothingup.org/leaderboard/bouts/google-gemma"},
    },
    {
        "key": "alibaba/mnn-pocket-0.3b",
        "name": "Alibaba MNN-Pocket-0.3B",
        "lab": "Alibaba",
        "params_m": 300.0,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/leaderboard/bouts/alibaba-mnn",
        "aliases": ["alibaba", "mnn", "mnn-pocket", "mnn pocket"],
        "scores": {
            "livemcpbench": 0.1789,
            "jsonschemabench": 0.2333,
            "when2call": 0.412,
            "bfcl": 0.1633,
            "bfcl_v4": 0.0667,  # matched-n n=240 w/ OpenAI tool-schema normalization (pre-wrapper baseline was 0.0370)
            "ruler_8k": 0.0,
        },
        "n": {"when2call": 3646, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "alibaba-mnn", "number": 4, "result": "WIN", "scorecard": "5W-0T-0L", "url": "https://nothingup.org/leaderboard/bouts/alibaba-mnn"},
    },
    {
        "key": "tii/falcon-h1-tiny-90m",
        "name": "TII Falcon-H1-Tiny-90M",
        "lab": "TII",
        "params_m": 90.0,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/leaderboard/bouts/tii-falcon",
        "aliases": ["tii", "tii falcon", "falcon", "falcon-h1", "falcon h1", "falcon-90m", "falcon-h1-tiny"],
        "scores": {
            "livemcpbench": 0.2737,
            "jsonschemabench": 0.3333,
            "when2call": 0.4543,
            "bfcl": 0.33,
            "bfcl_v4": 0.1444,
            "ruler_8k": 0.867,
        },
        "n": {"when2call": 3652, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "tii-falcon", "number": 5, "result": "WIN", "scorecard": "3W-0T-2L", "url": "https://nothingup.org/leaderboard/bouts/tii-falcon"},
    },
    {
        "key": "huggingface/smollm2-135m",
        "name": "Hugging Face SmolLM2-135M",
        "lab": "HuggingFaceTB",
        "params_m": 135.0,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/leaderboard/bouts/huggingface-smollm2",
        "aliases": ["hf", "huggingface", "hf smollm2", "smollm", "smollm2", "smollm 2", "smollm2-135m"],
        "scores": {
            "livemcpbench": 0.2,
            "jsonschemabench": 0.2667,
            "when2call": 0.4239,
            "bfcl": 0.1633,
            "bfcl_v4": 0.0806,
            "ruler_8k": 0.533,
        },
        "n": {"when2call": 3652, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "huggingface-smollm2", "number": 6, "result": "WIN", "scorecard": "5W-0T-0L", "url": "https://nothingup.org/leaderboard/bouts/huggingface-smollm2"},
    },
    {
        "key": "ibm/granite-4.0-350m",
        "name": "IBM Granite-4.0-350M",
        "lab": "IBM",
        "params_m": 350.0,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/leaderboard/bouts/ibm-granite",
        "aliases": ["ibm", "ibm granite", "granite", "granite-4", "granite 4", "granite-4.0", "granite 4.0", "granite-350m"],
        "scores": {
            "livemcpbench": 0.2632,
            "jsonschemabench": 0.65,
            "when2call": 0.296,
            "bfcl": 0.7733,
            "bfcl_v4": 0.3056,
            "ruler_8k": 0.933,
        },
        "n": {"when2call": 3650, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "ibm-granite", "number": 7, "result": "WIN", "scorecard": "3W-0T-2L", "url": "https://nothingup.org/leaderboard/bouts/ibm-granite"},
    },
    {
        "key": "multiverse/littlelamb-300m",
        "name": "Multiverse LittleLamb",
        "lab": "Multiverse Computing",
        "params_m": 300.0,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/leaderboard/bouts/multiverse-littlelamb",
        "aliases": ["multiverse", "littlelamb", "compactifai"],
        "scores": {
            "livemcpbench": 0.2842,
            "jsonschemabench": 0.3,
            "when2call": 0.4622,
            "bfcl": 0.3367,
            "bfcl_v4": 0.2278,
            "ruler_8k": 0.933,
        },
        "n": {"when2call": 3652, "bfcl": 300, "bfcl_v4": 240, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "multiverse-littlelamb", "number": 8, "result": "WIN", "scorecard": "3W-0T-2L", "url": "https://nothingup.org/leaderboard/bouts/multiverse-littlelamb"},
    },
    {
        "key": "allenai/olmicro-275m",
        "name": "AllenAI Olmicro-275M (Base)",
        "lab": "AllenAI",
        "params_m": 275.5,
        "license": "Apache-2.0",
        "url": "https://nothingup.org/leaderboard/bouts/allenai-olmicro",
        "aliases": ["allenai", "ai2", "olmicro", "olmicro-275m"],
        "scores": {
            "livemcpbench": 0.2105,
            "jsonschemabench": 0.0,
            "when2call": 0.3307,
            "bfcl": 0.1667,
            "bfcl_v4": 0.0556,
            "ruler_8k": 0.0,
        },
        "n": {"when2call": 3650, "bfcl": None, "bfcl_v4": 90, "livemcpbench": 95, "jsonschemabench": 60},
        "bout": {"slug": "allenai-olmicro", "number": 9, "result": "WIN", "scorecard": "5W-0T-0L", "url": "https://nothingup.org/leaderboard/bouts/allenai-olmicro"},
    },
]

_STATIC_FLAGSHIP_TOPICS: dict[str, dict[str, Any]] = {
    "specs": {
        "name": "Ned Kelly 100M",
        "charter": "100m v20 op70-soup (built on v12 foundation)",
        "params": 103093157,
        "params_m": 103.1,
        "webgpu_q4_mb": 64.8,
        "context": 8192,
        "tokens_b": 65.1,
        "post_train": "SFT Bridge v10 + KL-DPO v9 + Dr. GRPO RLVR v8 + WiSE-FT soup (0.32xS6 + 0.68xS8-800)",
        "hf_parity_max_abs_diff": 5.91e-5,
        "think_median_tokens": 29.0,
        "think_loop_rate": 0.0,
        "queensberry_record": "9W-0D-0L (36/45 round wins vs sub-400M field)",
        "purpose": "Built for offline tool routing, restraint, and strict JSON — not closed-book trivia.",
        "url": "https://nothingup.org/models/ned-kelly",
        "leaderboard_url": "https://nothingup.org/models/ned-kelly/leaderboard",
        "verify_url": "https://nothingup.org/press/verify",
    },
    "benchmarks": {
        "model": "Ned Kelly 100M (op70-soup)",
        "scores": {
            "livemcpbench": {"score": 0.3684, "n": 95, "note": "#1 sub-400M"},
            "jsonschemabench": {"score": 0.6667, "n": 60, "note": "#1 sub-400M (beats Granite-350M 65.0%)"},
            "when2call": {"score": 0.4825, "n": 3652, "note": "#1 sub-400M"},
            "bfcl": {"score": 0.26, "n": 300, "note": "concedes to Granite/LFM2.5/Gemma"},
            "bfcl_v4": {"score": 0.1111, "n": 440, "splits": 12, "per_split": 20, "multi_turn": 0.0, "note": "overall 11.1%; multi-turn 0.0%"},
            "bfcl_irrelevance": {"score": 0.85, "note": "passes >=0.80 bar"},
            "top100_mcp": {"score": 0.44},
            "schema_needle_recall": {"score": 0.8},
            "js_assisted_math": {"score": 0.38},
            "ruler_8k": {"score": 0.8, "n": 30},
            "mbpp_plus": {"score": 0.22},
            "humaneval": {"score": 0.13},
            "gsm8k": {"score": 0.1},
            "aa_fortress": {"score": 0.5169},
        },
        "lanterns": {"passed": 5, "total": 10},
    },
    "bouts": {
        "record": "9W-0D-0L (36/45 Queensberry MCP rounds)",
        "bouts": [
            {"n": 1, "opp": "Liquid AI LFM2.5-350M", "score": "3W-0T-2L", "slug": "liquid-ai"},
            {"n": 2, "opp": "Meta MobileLLM-R1-360M", "score": "5W-0T-0L", "slug": "meta-mobilellm"},
            {"n": 3, "opp": "Google FunctionGemma-270M", "score": "3W-0T-2L", "slug": "google-gemma"},
            {"n": 4, "opp": "Alibaba MNN-Pocket-0.3B", "score": "5W-0T-0L", "slug": "alibaba-mnn"},
            {"n": 5, "opp": "TII Falcon-H1-Tiny-90M", "score": "3W-0T-2L", "slug": "tii-falcon"},
            {"n": 6, "opp": "HF SmolLM2-135M", "score": "5W-0T-0L", "slug": "huggingface-smollm2"},
            {"n": 7, "opp": "IBM Granite-4.0-350M", "score": "3W-0T-2L", "slug": "ibm-granite"},
            {"n": 8, "opp": "Multiverse LittleLamb", "score": "3W-0T-2L", "slug": "multiverse-littlelamb"},
            {"n": 9, "opp": "AllenAI Olmicro-275M (Base)", "score": "5W-0T-0L", "slug": "allenai-olmicro"},
        ],
    },
    "cost": {
        "hardware": "RTX 5090 (1-4x per stage)",
        "direct_gpu_usd": 131.68,
        "direct_gpu_aud_approx": 203,
        "all_in_program_usd": 229.84,
        "all_in_program_aud_approx": 354,
        "fx_aud_per_usd": 1.54,
        "spend_cap_usd": 335.0,
        "tokens_b": 65.1,
        "usd_per_b_tokens": 2.02,
        "rival_top5_bare_spot_usd": "163k-291k+ (70x-1,200x Ned's spend)",
        "purpose": "Built for offline routing & strict JSON, not trivia.",
        "verify_url": "https://nothingup.org/press/verify",
        "note": "Verified Charter v12/v20 cost summary; open rival spot-GPU calculator at /press/verify.",
    },
    "architecture": {
        "family": "4:1 Hybrid Gated DeltaNet + NoPE GQA",
        "layers": 25,
        "deltanet_layers": 20,
        "full_attn_layers": 5,
        "attn_gate": "softplus",
        "qk_norm": True,
        "value_residual": True,
        "optimizer": "adamw",
        "precision": "bf16 (Stage 4b QAT: INT4-g64 + FP16 embeddings)",
        "export": "64.8 MB WebGPU Q4 (q4_0 g=32 base + 10 layers g=8, f16 scales; tok.weight q4_0 g=32)",
        "context": 8192,
    },
}

_FORCE_STATIC_MODE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "nothingup_mcp_force_static", default=False
)


@contextlib.contextmanager
def _static_scope(local_mode: bool) -> Iterator[None]:
    token = _FORCE_STATIC_MODE.set(local_mode)
    try:
        yield
    finally:
        _FORCE_STATIC_MODE.reset(token)


def _pg_configured() -> bool:
    return bool(os.environ.get("NOTHINGUP_PG", "").strip() or os.environ.get("THORP_PG", "").strip())


def _canonical_bench_key(raw: str) -> str:
    k = str(raw or "").strip().lower()
    return _BENCH_ALIASES.get(k, k.replace("-", "_"))


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _load_models() -> list[dict[str, Any]]:
    """Return merged model catalog from live Postgres (when configured) + verified static fallback."""
    merged: dict[str, dict[str, Any]] = {
        m["key"]: {
            **m,
            "scores": dict(m["scores"]),
            "n": dict(m.get("n") or {}),
            "aliases": list(m.get("aliases") or []),
        }
        for m in _STATIC_MODELS
    }

    if not _FORCE_STATIC_MODE.get() and _pg_configured():
        try:
            from nothingup.factory import public_routes

            lb = public_routes._cached("public:fleet_leaderboard", public_routes._fleet_leaderboard_from_pg)
            if isinstance(lb, dict):
                by_key: dict[str, dict[str, Any]] = {}
                for m in lb.get("models") or []:
                    mk = str(m.get("model_key") or "").strip().lower()
                    if not mk:
                        continue
                    by_key[mk] = {
                        "key": mk,
                        "name": str(m.get("name") or mk),
                        "lab": str(m.get("org") or ""),
                        "params_m": float(m["params_m"]) if m.get("params_m") is not None else None,
                        "license": str(m.get("license") or ""),
                        "url": f"https://nothingup.org/leaderboard?model={mk}",
                        "aliases": [],
                        "scores": {},
                        "n": {},
                    }
                for row in lb.get("scores") or []:
                    mk = str(row.get("model_key") or "").strip().lower()
                    entry = by_key.get(mk)
                    if not entry:
                        continue
                    bk = _canonical_bench_key(row.get("benchmark_key") or "")
                    val = row.get("value")
                    if isinstance(val, (int, float)):
                        entry["scores"].setdefault(bk, round(float(val), 4))
                    n_val = row.get("n")
                    if n_val is not None:
                        entry["n"].setdefault(bk, n_val)
                for mk, entry in by_key.items():
                    if mk in merged:
                        # Keep verified static Harbour Bouts / Charter v20 scores authoritative; fill only missing keys.
                        for bk, val in entry["scores"].items():
                            merged[mk]["scores"].setdefault(bk, val)
                        for bk, nv in entry["n"].items():
                            merged[mk]["n"].setdefault(bk, nv)
                    else:
                        # Deduplicate against canonical static models (e.g. ibm/granite-4.0-h-350m vs ibm/granite-4.0-350m,
                        # multiverse-computing/littlelamb vs multiverse/littlelamb-300m).
                        existing = _resolve_model(list(merged.values()), entry["name"])
                        if existing is not None and _match_score(existing, entry["name"]) >= 80:
                            for bk, val in entry["scores"].items():
                                existing["scores"].setdefault(bk, val)
                            for bk, nv in entry["n"].items():
                                existing["n"].setdefault(bk, nv)
                        else:
                            merged[mk] = entry
        except Exception:  # noqa: BLE001
            pass

    # Merge optional published reference models from benchmarks.json if present locally.
    bench_json = _read_json_if_exists(_SITE_DATA_DIR / "benchmarks.json")
    if bench_json:
        tests = bench_json.get("tests") or []
        for bm in bench_json.get("models") or []:
            bkey = str(bm.get("key") or "").strip().lower()
            if not bkey:
                continue
            full_key = f"aa/{bkey}"
            if full_key in merged:
                continue
            params_raw = bm.get("params")
            params_m = round(float(params_raw) / 1e6, 1) if isinstance(params_raw, (int, float)) else None
            scores: dict[str, float] = {}
            for t in tests:
                tkey = _canonical_bench_key(t.get("key") or "")
                tval = (t.get("values") or {}).get(bkey)
                if isinstance(tval, (int, float)):
                    scores[tkey] = round(float(tval) / 100.0, 4) if t.get("unit") == "%" else tval
            merged[full_key] = {
                "key": full_key,
                "name": str(bm.get("label") or bkey),
                "lab": str(bm.get("maker") or "").split("·")[0].strip(),
                "params_m": params_m,
                "license": "Published (AA)",
                "url": "https://nothingup.org/leaderboard",
                "aliases": [bkey],
                "scores": scores,
                "n": {},
                "source": "artificial-analysis-published",
            }

    return list(merged.values())


def _model_summary(m: dict[str, Any]) -> dict[str, Any]:
    scores = {k: m["scores"][k] for k in _CORE_BENCH_KEYS if k in m.get("scores", {})}
    if not scores:
        # Keep up to 4 available scores for non-MCP published models (e.g. AA references).
        for k in ("bfcl_v4", "ifbench", "gpqa_diamond", "humaneval", "mmlu_pro"):
            if k in m.get("scores", {}):
                scores[k] = m["scores"][k]
    return {
        "name": m["name"],
        "lab": m["lab"],
        "params_m": m.get("params_m"),
        "scores": scores,
        "url": m["url"],
    }


_NORM_SEP_RE = re.compile(r"[^a-z0-9.]+")
_NORM_FLAT_RE = re.compile(r"[^a-z0-9]+")
_SIZE_BOUND_RE = re.compile(
    r"(?i)(?:<=|<|≤|\b(?:under|below|sub|max|maximum|up\s+to|at\s+most|less\s+than|smaller\s+than|no\s+more\s+than)\b)"
    r"[\s\-:=]*(\d+(?:\.\d+)?)\s*(b|bn|billion|m|million)?\b"
)
_SEARCH_FILLER_WORDS: frozenset[str] = frozenset({
    "small", "tiny", "compact", "model", "models", "leaderboard", "top", "best",
    "list", "all", "under", "below", "less", "than", "sub", "params", "parameters",
    "param", "language", "llm", "llms", "for", "the", "a", "an", "in", "on", "of",
    "with", "show", "find", "search", "nothingup", "nothing", "up",
})


def _norm_text(raw: str) -> str:
    tokens = [tok.strip(".") for tok in _NORM_SEP_RE.sub(" ", raw.lower()).split()]
    return " ".join(tok for tok in tokens if tok)


def _flat_text(raw: str) -> str:
    return _NORM_FLAT_RE.sub("", raw.lower())


def _parse_size_cap(query: str) -> tuple[float | None, str]:
    """Extract a natural-language parameter ceiling in millions (e.g. 'under 400M', '<= 1B')."""
    match = _SIZE_BOUND_RE.search(query)
    if not match:
        return None, query
    num_str, unit = match.group(1), (match.group(2) or "").lower()
    try:
        val = float(num_str)
    except ValueError:
        return None, query
    if unit in ("b", "bn", "billion"):
        cap_m = val * 1000.0
    elif unit in ("m", "million"):
        cap_m = val
    elif val >= 5.0:
        cap_m = val
    else:
        return None, query
    stripped = (query[: match.start()] + " " + query[match.end() :]).strip()
    return cap_m, stripped


def _extract_search_tokens(query: str) -> list[str]:
    norm = _norm_text(query)
    if not norm:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for tok in norm.split():
        if tok in _SEARCH_FILLER_WORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _model_search_fields(model: dict[str, Any]) -> tuple[str, str, str, list[str], str, set[str]]:
    norm_name = _norm_text(model["name"])
    norm_key = _norm_text(model["key"])
    norm_lab = _norm_text(model.get("lab") or "")
    norm_aliases = [_norm_text(a) for a in (model.get("aliases") or []) if _norm_text(a)]
    combined = " ".join([norm_name, norm_key, norm_lab, *norm_aliases])
    tokens = set(combined.split())
    return norm_name, norm_key, norm_lab, norm_aliases, combined, tokens


def _token_match_quality(tok: str, combined: str, model_tokens: set[str], flat_combined: str) -> int:
    """Return 2 for exact/prefix token match, 1 for substring match, 0 for no match."""
    if tok in model_tokens:
        return 2
    flat_tok = _flat_text(tok)
    if flat_tok and any(mt == flat_tok or (len(tok) >= 2 and mt.startswith(tok)) for mt in model_tokens):
        return 2
    if len(tok) >= 3 and tok in combined:
        return 1
    if len(flat_tok) >= 4 and flat_tok in flat_combined:
        return 1
    return 0


def _score_tie_key(model: dict[str, Any]) -> tuple[float, float, str]:
    scores = model.get("scores") or {}
    return (
        -float(scores.get("livemcpbench") or 0.0),
        -float(scores.get("when2call") or 0.0),
        model["name"],
    )


def _match_score(model: dict[str, Any], query: str) -> int:
    q = query.strip().lower()
    if not q:
        return 1
    raw_name = model["name"].lower()
    raw_key = model["key"].lower()
    raw_aliases = [a.lower() for a in (model.get("aliases") or [])]

    if q == raw_name or q == raw_key or q in raw_aliases:
        return 100

    norm_q = _norm_text(q)
    flat_q = _flat_text(q)
    norm_name, norm_key, norm_lab, norm_aliases, combined, model_tokens = _model_search_fields(model)
    flat_name = _flat_text(model["name"])
    flat_key = _flat_text(model["key"])
    flat_aliases = [_flat_text(a) for a in raw_aliases]
    flat_combined = _flat_text(combined)

    if norm_q and (norm_q == norm_name or norm_q == norm_key or norm_q in norm_aliases):
        return 98
    if flat_q and (flat_q == flat_name or flat_q == flat_key or flat_q in flat_aliases):
        return 95

    if norm_q:
        boundary_re = re.compile(rf"(?:^|\s){re.escape(norm_q)}(?:\s|$)")
        if boundary_re.search(norm_name) or boundary_re.search(norm_key) or any(boundary_re.search(a) for a in norm_aliases):
            return 88
        if norm_q in norm_name or norm_q in norm_key or any(norm_q in a for a in norm_aliases):
            return 80
        if norm_q in norm_lab:
            return 65
    if len(flat_q) >= 4 and flat_q in flat_combined:
        return 60

    tokens = [tok for tok in norm_q.split() if tok]
    if not tokens:
        return 0
    hits = 0
    exact_hits = 0
    for tok in tokens:
        qual = _token_match_quality(tok, combined, model_tokens, flat_combined)
        if qual > 0:
            hits += 1
            if qual == 2:
                exact_hits += 1
    if hits == len(tokens):
        return 50 + min(exact_hits, 5)
    if hits > 0:
        return 20 + hits * 2 + min(exact_hits, 3)
    return 0


def _resolve_model(models: list[dict[str, Any]], query: str) -> dict[str, Any] | None:
    best: tuple[int, float, float, dict[str, Any]] | None = None
    for m in models:
        sc = _match_score(m, query)
        if sc <= 0:
            continue
        scores = m.get("scores") or {}
        cand = (sc, float(scores.get("livemcpbench") or 0.0), float(scores.get("when2call") or 0.0), m)
        if best is None or cand[:3] > best[:3]:
            best = cand
    return best[3] if best else None


_find_model = _resolve_model


def _tool_search_models(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        raise McpToolError("query is required")
    max_params_m = args.get("max_params_m")
    max_p: float | None = None
    if max_params_m is not None:
        try:
            max_p = float(max_params_m)
        except (TypeError, ValueError) as exc:
            raise McpToolError("max_params_m must be a number") from exc

    parsed_cap, query_without_size = _parse_size_cap(query)
    if max_p is None and parsed_cap is not None:
        max_p = parsed_cap

    raw_limit = args.get("limit", 5)
    try:
        limit = max(1, min(10, int(raw_limit)))
    except (TypeError, ValueError):
        limit = 5

    models = _load_models()
    eligible = [
        m for m in models
        if max_p is None or m.get("params_m") is None or float(m["params_m"]) <= max_p
    ]
    tokens = _extract_search_tokens(query_without_size)

    def _score_tokens(pool: list[dict[str, Any]]) -> list[tuple[int, int, tuple[float, float, str], dict[str, Any]]]:
        matches: list[tuple[int, int, tuple[float, float, str], dict[str, Any]]] = []
        for m in pool:
            _, _, _, _, combined, model_tokens = _model_search_fields(m)
            flat_combined = _flat_text(combined)
            hits = 0
            exact_hits = 0
            for tok in tokens:
                qual = _token_match_quality(tok, combined, model_tokens, flat_combined)
                if qual > 0:
                    hits += 1
                    if qual == 2:
                        exact_hits += 1
            if hits > 0:
                matches.append((hits, exact_hits, _score_tie_key(m), m))
        matches.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return matches

    if tokens:
        matched = _score_tokens(eligible)
        if matched:
            return {"models": [_model_summary(item[3]) for item in matched[:limit]]}
        # If the query named a real model excluded by max_params_m, honour the cap with [].
        if max_p is not None and _score_tokens(models):
            return {"models": []}

    # No non-filler tokens left (e.g. "small models under 400M parameters") or no catalog matches:
    # return top eligible models ranked by LiveMCPBench / When2Call descending.
    fallback = sorted(eligible, key=_score_tie_key)
    return {"models": [_model_summary(m) for m in fallback[:limit]]}


def _tool_compare_models(args: dict[str, Any]) -> dict[str, Any]:
    name_a = str(args.get("model_a") or "").strip()
    name_b = str(args.get("model_b") or "").strip()
    if not name_a or not name_b:
        raise McpToolError("model_a and model_b are required")

    models = _load_models()
    ma = _resolve_model(models, name_a)
    mb = _resolve_model(models, name_b)
    if ma is None:
        raise McpToolError(f"model not found: {name_a}")
    if mb is None:
        raise McpToolError(f"model not found: {name_b}")
    # Keep Ned Kelly 100M consistently in slot A when present so delta_pp and Harbour Bout WIN/LOSS align.
    if mb["key"] == "nothing-up/ned-kelly-100m" and ma["key"] != "nothing-up/ned-kelly-100m":
        ma, mb = mb, ma

    shared_keys = [
        k for k in _CORE_BENCH_KEYS if k in ma.get("scores", {}) and k in mb.get("scores", {})
    ]
    if not shared_keys:
        shared_keys = sorted(set(ma.get("scores", {})) & set(mb.get("scores", {})))[:8]

    comparison: list[dict[str, Any]] = []
    for k in shared_keys:
        va = float(ma["scores"][k])
        vb = float(mb["scores"][k])
        diff = round((va - vb) * 100.0, 1)
        row: dict[str, Any] = {
            "bench": _BENCH_LABELS.get(k, k),
            "a": round(va * 100.0, 1),
            "b": round(vb * 100.0, 1),
            "delta_pp": diff,
        }
        na = (ma.get("n") or {}).get(k)
        nb = (mb.get("n") or {}).get(k)
        if na is not None and nb is not None:
            row["n"] = f"{na}/{nb}" if na != nb else na
        comparison.append(row)

    out: dict[str, Any] = {
        "a": {"name": ma["name"], "params_m": ma.get("params_m")},
        "b": {"name": mb["name"], "params_m": mb.get("params_m")},
        "benchmarks": comparison,
    }
    bout = None
    if ma["key"] == "nothing-up/ned-kelly-100m" and mb.get("bout"):
        bout = mb["bout"]
    elif mb["key"] == "nothing-up/ned-kelly-100m" and ma.get("bout"):
        bout = ma["bout"]
    if bout:
        winner = ma["name"] if str(bout.get("result") or "").upper() == "WIN" else mb["name"]
        out["bout"] = {
            "winner": winner,
            "scorecard": bout["scorecard"],
            "result": bout["result"],
            "url": bout["url"],
        }
    return out


def _tool_flagship_info(args: dict[str, Any]) -> dict[str, Any]:
    topic = str(args.get("topic") or "specs").strip().lower()
    if topic not in _STATIC_FLAGSHIP_TOPICS:
        valid = ", ".join(sorted(_STATIC_FLAGSHIP_TOPICS))
        raise McpToolError(f"invalid topic {topic!r}; choose one of: {valid}")

    payload = dict(_STATIC_FLAGSHIP_TOPICS[topic])

    # Overlay live Postgres claims when configured, keeping verified fallback if unavailable.
    if not _FORCE_STATIC_MODE.get() and _pg_configured() and topic in ("specs", "benchmarks", "cost", "architecture"):
        try:
            from nothingup.viable import charter_api

            live = charter_api.live_status("100m")
            if isinstance(live, dict) and live.get("available"):
                if topic == "specs" and live.get("charter"):
                    payload["charter"] = live["charter"]
                elif topic == "cost" and isinstance(live.get("cost_summary"), dict):
                    cs = live["cost_summary"]
                    if cs.get("total_usd_spent") is not None:
                        payload["direct_gpu_usd"] = cs["total_usd_spent"]
                    if cs.get("all_in_program_usd") is not None:
                        payload["all_in_program_usd"] = cs["all_in_program_usd"]
                elif topic == "benchmarks" and isinstance(live.get("lanterns"), list):
                    passed = sum(1 for item in live["lanterns"] if item.get("passed"))
                    payload["lanterns"] = {"passed": passed, "total": len(live["lanterns"])}
        except Exception:  # noqa: BLE001
            pass

    return payload


def build_nothingup_mcp_server() -> McpServer:
    """Build the Nothing Up read-only Streamable HTTP MCP server."""
    return McpServer(
        name="nothingup",
        version="1.0.0",
        max_response_chars=1800,
        tools=[
            McpToolSpec(
                name="search_models",
                description="Search leaderboard models and benchmarks.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                },
                handler=_tool_search_models,
            ),
            McpToolSpec(
                name="compare_models",
                description="Compare models on benchmarks and bouts.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "model_a": {"type": "string"},
                        "model_b": {"type": "string"},
                    },
                    "required": ["model_a", "model_b"],
                },
                handler=_tool_compare_models,
            ),
            McpToolSpec(
                name="flagship_info",
                description="Ned Kelly 100M specs, bouts, cost, arch.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "enum": ["specs", "benchmarks", "bouts", "cost", "architecture"],
                        },
                    },
                    "required": ["topic"],
                },
                handler=_tool_flagship_info,
            ),
        ],
    )


NOTHINGUP_MCP_SERVER = build_nothingup_mcp_server()


def handle_post(raw_body: bytes, *, client_ip: str = "unknown", local_mode: bool = False):
    """Handle a POST JSON-RPC 2.0 request against the shared Nothing Up MCP server."""
    with _static_scope(local_mode):
        return NOTHINGUP_MCP_SERVER.handle_post(raw_body, client_ip=client_ip)
