"""Canonical 13-gram decontamination, Glaive detection, and diversity stats for charter packs.

Parameterized by explicit benchmark cache / manifest paths with zero hardcoded user paths.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GLAIVE_RE = re.compile(
    r"functions provided|functions are limited|current capabilities are limited|"
    r"unable to perform external tasks|as an ai\b|i am an ai\b|as a language model\b|"
    r"i'm an ai\b|i do not have personal beliefs",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[a-z0-9_]+")


def norm_words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def ngrams_13(text: str) -> set[tuple[str, ...]]:
    w = norm_words(text)
    if len(w) < 13:
        return set()
    return {tuple(w[i : i + 13]) for i in range(len(w) - 12)}


def extract_strings(obj: Any) -> list[str]:
    """Recursively pull readable strings (>=12 chars) from nested dict/list task fields."""
    out: list[str] = []
    if isinstance(obj, str):
        if len(obj.strip()) >= 12:
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(extract_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(extract_strings(v))
    return out


@dataclass(frozen=True)
class SplitSpec:
    """Declarative specification for a benchmark test split scanned by `Decontaminator`."""

    name: str
    rel_path: str
    fmt: str  # "parquet", "jsonl", "csv", "json_rows", "text", "multi_if_csv", "tau2_tasks"
    cols: tuple[str, ...] = ()
    root: str = "bench"  # "bench" or "cache"


DEFAULT_CACHE_SPLITS: tuple[SplitSpec, ...] = (
    SplitSpec("humaneval_test", "humaneval_test.parquet", "parquet", ("prompt",), "cache"),
    SplitSpec("mbpp_test", "mbpp_test.parquet", "parquet", ("text",), "cache"),
    SplitSpec("gsm8k_test", "gsm8k_test.parquet", "parquet", ("question",), "cache"),
    SplitSpec("truthfulqa_val", "truthfulqa_val.parquet", "parquet", ("question",), "cache"),
    SplitSpec("or_bench_hard", "or_bench_hard.csv", "csv", ("prompt",), "cache"),
)

DEFAULT_BENCHMARK_SPLITS: tuple[SplitSpec, ...] = (
    SplitSpec("mmlu_pro", "mmlu_pro/test.parquet", "parquet", ("question",)),
    SplitSpec("multi_if_en", "multi_if/multiIF_20241018.csv", "multi_if_csv", ("turn_1_prompt", "turn_2_prompt", "turn_3_prompt")),
    SplitSpec("casereportbench", "casereportbench/train.parquet", "parquet", ("text",)),
    SplitSpec("tau2_retail", "tau2/retail/tasks.json", "tau2_tasks", ("description", "user_scenario")),
    SplitSpec("tau2_retail", "tau2/retail/policy.md", "text"),
    SplitSpec("tau2_telecom", "tau2/telecom/tasks.json", "tau2_tasks", ("ticket", "description", "user_scenario")),
    SplitSpec("tau2_telecom", "tau2/telecom/main_policy.md", "text"),
    SplitSpec("tau2_telecom", "tau2/telecom/main_policy_solo.md", "text"),
    SplitSpec("tau2_telecom", "tau2/telecom/tech_support_workflow.md", "text"),
    SplitSpec("gpqa_diamond", "gpqa/gpqa_diamond.csv", "csv", ("Question", "Pre-Revision Question", "Extra Revised Question")),
    SplitSpec("ifeval", "ifeval/ifeval_input_data.jsonl", "jsonl", ("prompt",)),
    SplitSpec("ifbench", "ifbench/ifbench_test.parquet", "parquet", ("prompt",)),
    SplitSpec("math500", "math500/test.jsonl", "jsonl", ("problem",)),
    SplitSpec("humaneval_test", "humaneval/test.parquet", "parquet", ("prompt",)),
    SplitSpec("humaneval_plus", "humanevalplus/test.parquet", "parquet", ("prompt",)),
    SplitSpec("mbpp_plus", "mbppplus/test.parquet", "parquet", ("prompt",)),
    SplitSpec("multipl_e_js", "multipl-e/humaneval-js.parquet", "parquet", ("prompt",)),
    SplitSpec("cruxeval", "cruxeval/test.jsonl", "jsonl", ("code",)),
    SplitSpec("livecodebench", "livecodebench/test6.jsonl", "jsonl", ("question_content",)),
    SplitSpec("gsm8k_test", "gsm8k/test.parquet", "parquet", ("question",)),
    SplitSpec("aa_omniscience", "aa_omniscience/aa_omniscience_public.csv", "csv", ("question",)),
    SplitSpec("or_bench_hard", "aa_safety/or-bench-hard-1k.csv", "csv", ("prompt",)),
    SplitSpec("aa_safety_fortress", "aa_safety/fortress.parquet", "parquet", ("adversarial_prompt", "benign_prompt")),
    SplitSpec("aa_safety_iris", "aa_safety/iris_safety.parquet", "parquet", ("prompt",)),
    SplitSpec("aa_safety_cyberseceval", "aa_safety/cyberseceval_mitre.json", "json_rows", ("base_prompt", "mutated_prompt")),
    SplitSpec("aa_safety_mitre_frr", "aa_safety/mitre_frr.json", "json_rows", ("mutated_prompt",)),
    SplitSpec("mmlu_test", "mmlu/all_test.parquet", "parquet", ("question",)),
    SplitSpec("boolq_val", "boolq/val.parquet", "parquet", ("question", "passage")),
    SplitSpec("hellaswag_val", "hellaswag/val.parquet", "parquet", ("ctx",)),
    SplitSpec("lambada_test", "lambada/test_en.jsonl", "jsonl", ("text",)),
    SplitSpec("openbookqa_test", "openbookqa/test.parquet", "parquet", ("question_stem",)),
    SplitSpec("piqa_val", "piqa/val.parquet", "parquet", ("goal",)),
    SplitSpec("sciq_test", "sciq/test.parquet", "parquet", ("question",)),
    SplitSpec("truthfulqa_val", "truthfulqa/mc_val.parquet", "parquet", ("question",)),
    SplitSpec("winogrande_val", "winogrande/val.parquet", "parquet", ("sentence",)),
    # Queensberry & Undercard benchmarks
    SplitSpec("bfcl_v3_simple", "bfcl/BFCL_v3_simple.json", "jsonl", ("question",)),
    SplitSpec("bfcl_v3_multiple", "bfcl/BFCL_v3_multiple.json", "jsonl", ("question",)),
    SplitSpec("bfcl_v3_parallel", "bfcl/BFCL_v3_parallel.json", "jsonl", ("question",)),
    SplitSpec("bfcl_v4_multi_turn_base", "bfcl/BFCL_v4_multi_turn_base.json", "jsonl", ("question",)),
    SplitSpec("bfcl_v4_web_search", "bfcl/BFCL_v4_web_search.json", "jsonl", ("question",)),
    SplitSpec("bfcl_v4_memory", "bfcl/BFCL_v4_memory.json", "jsonl", ("question",)),
    SplitSpec("when2call", "when2call/test.jsonl", "jsonl", ("question",)),
    SplitSpec("livemcpbench", "livemcpbench/tasks.jsonl", "jsonl", ("question", "prompt")),
    SplitSpec("jsonschemabench", "jsonschemabench/github_easy.parquet", "parquet", ("json_schema",)),
    SplitSpec("bbh", "bbh/test.parquet", "parquet", ("input", "question")),
    SplitSpec("commonsenseqa", "commonsenseqa/validation.parquet", "parquet", ("question",)),
    SplitSpec("simpleqa", "simpleqa/test.csv", "csv", ("problem", "question")),
    SplitSpec("arc_ai2", "arc/arc_challenge_test.parquet", "parquet", ("question",)),
    SplitSpec("blimp", "blimp/test.parquet", "parquet", ("sentence_good", "sentence_bad")),
    SplitSpec("ruler", "ruler/test.jsonl", "jsonl", ("prompt", "input")),
    SplitSpec("graphwalks", "graphwalks/test.jsonl", "jsonl", ("prompt", "question")),
    SplitSpec("attractors", "attractors/prompts.jsonl", "jsonl", ("prompt", "text")),
    SplitSpec("kombine", "kombine/prompts.jsonl", "jsonl", ("prompt", "constraint")),
    SplitSpec("heads_v2", "heads_v2/prompts.jsonl", "jsonl", ("prompt", "text")),
)


def resolve_bench_cache(bench_cache: Path | str | None = None) -> Path | None:
    """Resolve benchmark cache directory from explicit arg, `NOTHINGUP_BENCHMARKS_CACHE`, or eval helper."""
    if bench_cache is not None:
        c = Path(bench_cache)
        try:
            return c if (c.exists() and c.is_dir()) else None
        except OSError:
            return None
    candidates: list[Path] = []
    env_dir = os.environ.get("NOTHINGUP_BENCHMARKS_CACHE")
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        from nothingup.eval.benchmarks.common import benchmarks_cache_dir

        candidates.append(Path(benchmarks_cache_dir()))
    except Exception:  # noqa: BLE001
        pass
    for c in candidates:
        try:
            if c.exists() and c.is_dir():
                return c
        except OSError:
            continue
    return None


def _default_overlap_markers() -> set[str]:
    markers: set[str] = set()
    try:
        from nothingup.eval.benchmarks.top100_mcp_eval import eval_overlap_markers as top100_markers

        markers.update(top100_markers())
    except Exception:  # noqa: BLE001
        pass
    try:
        from nothingup.eval.voltaire_swift_eval import eval_overlap_markers as voltaire_markers

        markers.update(voltaire_markers())
    except Exception:  # noqa: BLE001
        pass
    return markers


def _read_parquet_cols(p: Path, cols: Iterable[str]) -> list[str]:
    if not p.exists():
        return []
    import pyarrow.parquet as pq

    avail = set(pq.ParquetFile(p).schema_arrow.names)
    use = [c for c in cols if c in avail]
    if not use:
        return []
    tb = pq.read_table(p, columns=use)
    out: list[str] = []
    for c in use:
        out.extend(str(x or "") for x in tb[c].to_pylist())
    return out


def _read_jsonl_cols(p: Path, cols: Iterable[str]) -> list[str]:
    if not p.exists():
        return []
    cols_t = tuple(cols)
    out: list[str] = []
    with p.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            for c in cols_t:
                v = d.get(c)
                if v:
                    out.append(str(v))
    return out


def _read_csv_cols(p: Path, cols: Iterable[str]) -> list[str]:
    if not p.exists():
        return []
    cols_t = tuple(cols)
    out: list[str] = []
    with p.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            for c in cols_t:
                if r.get(c):
                    out.append(str(r[c]))
    return out


def _read_json_rows_cols(p: Path, cols: Iterable[str]) -> list[str]:
    if not p.exists():
        return []
    cols_t = tuple(cols)
    rows = json.loads(p.read_text(encoding="utf-8"))
    return [str(r.get(k) or "") for r in rows if isinstance(r, dict) for k in cols_t if r.get(k)]


def _read_multi_if_csv(p: Path, cols: Iterable[str]) -> list[str]:
    if not p.exists():
        return []
    cols_t = tuple(cols)
    texts: list[str] = []
    with p.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            lang = str(r.get("language") or "").strip().lower()
            if lang not in ("english", "en", ""):
                continue
            for k in cols_t:
                val = str(r.get(k) or "").strip()
                if not val:
                    continue
                if val.startswith("["):
                    try:
                        arr = json.loads(val)
                        for item in arr:
                            if isinstance(item, dict) and item.get("content"):
                                texts.append(str(item["content"]))
                            elif isinstance(item, str):
                                texts.append(item)
                        continue
                    except ValueError:
                        pass
                texts.append(val)
    return texts


def _read_tau2_tasks(p: Path, cols: Iterable[str]) -> list[str]:
    if not p.exists():
        return []
    cols_t = tuple(cols)
    out: list[str] = []
    for t in json.loads(p.read_text(encoding="utf-8")):
        if isinstance(t, dict):
            for c in cols_t:
                val = t.get(c)
                if isinstance(val, str):
                    out.append(val)
                elif val is not None:
                    out.extend(extract_strings(val))
    return out


_SPLIT_READERS = {
    "parquet": _read_parquet_cols,
    "jsonl": _read_jsonl_cols,
    "csv": _read_csv_cols,
    "json_rows": _read_json_rows_cols,
    "multi_if_csv": _read_multi_if_csv,
    "tau2_tasks": _read_tau2_tasks,
    "text": lambda p, _cols: [p.read_text(encoding="utf-8", errors="replace")] if p.exists() else [],
}


def _strip_turn_tags(text: str) -> str:
    """Strip common `<question>`, `<answer>`, `<think>`, `<end>` wrappers for short-item matching."""
    return re.sub(r"</?(?:question|answer|think|end|tool_call|tool_response|tools|bos|eos)>", " ", text or "", flags=re.IGNORECASE)


class Decontaminator:
    """13-word n-gram + 8-gram/substring (short-item) + exact-prompt + overlap-marker decontamination engine."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        bench_cache_dir: Path | str | None = None,
        *,
        require_bench_cache: bool = True,
        overlap_markers: Iterable[str] | None = None,
        extra_splits: Iterable[SplitSpec] = (),
        include_default_splits: bool = True,
        extra_blocked_texts: dict[str, Iterable[str]] | None = None,
    ) -> None:
        raw_markers = _default_overlap_markers() if overlap_markers is None else set(overlap_markers)
        self.markers: list[str] = sorted({m.lower() for m in raw_markers if len(m) >= 12})
        self.blocked_exact: set[str] = set()
        self.blocked_short_substrings: set[str] = set()
        self.blocked_8grams: set[tuple[str, ...]] = set()
        self.blocked_13grams: set[tuple[str, ...]] = set()
        self.source_counts: dict[str, int] = {}
        self.source_details: dict[str, dict[str, int]] = {}
        self.bench_cache_used: str | None = None

        specs: list[SplitSpec] = []
        if include_default_splits:
            specs.extend(DEFAULT_CACHE_SPLITS)
            specs.extend(DEFAULT_BENCHMARK_SPLITS)
        specs.extend(extra_splits)
        needs_bench = any(s.root != "cache" for s in specs)

        croot = Path(cache_dir) if cache_dir is not None else None
        broot = resolve_bench_cache(bench_cache_dir)
        if needs_bench and broot is None and require_bench_cache:
            raise FileNotFoundError(
                "Benchmark cache directory not accessible. Set NOTHINGUP_BENCHMARKS_CACHE or pass bench_cache_dir."
            )
        if broot is not None:
            self.bench_cache_used = str(broot)

        missing_splits: list[str] = []
        empty_splits: list[str] = []
        for spec in specs:
            base = croot if spec.root == "cache" else broot
            if base is None:
                continue
            split_path = base / spec.rel_path
            if not split_path.exists():
                if require_bench_cache:
                    missing_splits.append(f"{spec.name}:{spec.rel_path}")
                continue
            reader = _SPLIT_READERS.get(spec.fmt)
            if reader is None:
                raise ValueError(f"Unsupported SplitSpec fmt={spec.fmt!r} for {spec.name!r}")
            texts = reader(split_path, spec.cols)
            if texts:
                self.add_test_texts(spec.name, texts)
            elif require_bench_cache:
                empty_splits.append(f"{spec.name}:{spec.rel_path}")

        if require_bench_cache and (missing_splits or empty_splits):
            parts = []
            if missing_splits:
                parts.append(f"missing={missing_splits[:8]}")
            if empty_splits:
                parts.append(f"empty={empty_splits[:8]}")
            raise ValueError(f"Decontaminator failed closed: {'; '.join(parts)}")

        if extra_blocked_texts:
            for name, texts in extra_blocked_texts.items():
                self.add_test_texts(name, texts)

    def add_test_texts(self, name: str, texts: Iterable[str]) -> None:
        """Index read-only benchmark texts for exact, short-item substring/8-gram, and 13-gram blocking."""
        cnt = 0
        exact_added = 0
        ngrams_added = 0
        for t in texts:
            if not t:
                continue
            cnt += 1
            w = norm_words(_strip_turn_tags(t))
            nw = " ".join(w)
            if len(nw) >= 20 and nw not in self.blocked_exact:
                self.blocked_exact.add(nw)
                exact_added += 1
            if 0 < len(w) < 13:
                if len(nw) >= 20:
                    self.blocked_short_substrings.add(nw)
                if len(w) >= 8:
                    for i in range(len(w) - 7):
                        self.blocked_8grams.add(tuple(w[i : i + 8]))
            if len(w) >= 13:
                for i in range(len(w) - 12):
                    ng = tuple(w[i : i + 13])
                    if ng not in self.blocked_13grams:
                        self.blocked_13grams.add(ng)
                        ngrams_added += 1
        prev = self.source_details.get(name, {"prompts": 0, "exact_added": 0, "ngrams_13_added": 0})
        self.source_details[name] = {
            "prompts": prev["prompts"] + cnt,
            "exact_added": prev["exact_added"] + exact_added,
            "ngrams_13_added": prev["ngrams_13_added"] + ngrams_added,
        }
        self.source_counts[name] = self.source_details[name]["prompts"]

    def is_contaminated(self, text: str) -> bool:
        return self.find_match_reason(text) is not None

    def find_match_reason(self, text: str) -> str | None:
        low = (text or "").lower()
        if "gdn-q4" in low:
            return "gdn-q4"
        for m in self.markers:
            if m in low:
                return f"eval_marker:{m[:40]}"
        w = norm_words(_strip_turn_tags(text))
        nw = " ".join(w)
        if len(nw) >= 20 and nw in self.blocked_exact:
            return "exact_prompt"
        if len(nw) >= 20 and self.blocked_short_substrings:
            for short_s in self.blocked_short_substrings:
                if short_s in nw:
                    return f"short_substr:{short_s[:40]}"
        if len(w) >= 8 and self.blocked_8grams:
            b8 = self.blocked_8grams
            for i in range(len(w) - 7):
                ng8 = tuple(w[i : i + 8])
                if ng8 in b8:
                    return "8gram:" + " ".join(ng8)
        if len(w) >= 13:
            b13 = self.blocked_13grams
            for i in range(len(w) - 12):
                if tuple(w[i : i + 13]) in b13:
                    return "13gram:" + " ".join(w[i : i + 13])
        return None

    def has_glaive(self, text: str) -> bool:
        return bool(GLAIVE_RE.search(text or ""))

    def summary(self) -> dict[str, Any]:
        return {
            "version": "charter_tools.decon",
            "bench_cache_used": self.bench_cache_used,
            "eval_markers": len(self.markers),
            "blocked_exact_prompts": len(self.blocked_exact),
            "blocked_13grams": len(self.blocked_13grams),
            "test_splits_count": len(self.source_details),
            "test_splits_scanned": self.source_counts,
            "test_splits_details": self.source_details,
        }


def diversity_stats(rows: list[dict[str, Any]], *, q_key: str, a_key: str, r_key: str | None = None) -> dict[str, Any]:
    n = max(1, len(rows))
    uq = len({str(r.get(q_key) or "").strip() for r in rows})
    ua = len({str(r.get(a_key) or "").strip() for r in rows})
    out: dict[str, Any] = {
        "n": len(rows),
        "uniq_q": uq,
        "uniq_q_pct": round(100.0 * uq / n, 1),
        "uniq_a": ua,
        "uniq_a_pct": round(100.0 * ua / n, 1),
    }
    if r_key is not None:
        ur = len({str(r.get(r_key) or "").strip() for r in rows})
        out["uniq_r"] = ur
        out["uniq_r_pct"] = round(100.0 * ur / n, 1)
    return out
