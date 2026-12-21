"""CaseReportBench (`cxyzhang/caseReportBench_ClinicalDenseExtraction_Benchmark`, Zhang et al., CHIL 2025):
138 expert-annotated clinical case reports evaluated on structured organ-system dense extraction.

Featured in Liquid AI's LFM2.5-350M marketing table (published claim: 32.45) as their headline
data-extraction / structured-output benchmark.

Computes the official CaseReportBench Token Set Ratio (`tsr`, in [0, 1]) in pure Python
(matching `fuzzywuzzy`/`rapidfuzz` `token_set_ratio` with zero extra dependencies), alongside
token-level F1 and exact-match diagnostics.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
TOTAL_COUNT = 138
DEFAULT_MAX_NEW = 512

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")


def cache_path() -> Path:
    override = os.environ.get("NOTHINGUP_CASEREPORTBENCH_PARQUET")
    if override:
        return Path(override)
    return common.fetch_hf_file(
        "cxyzhang/caseReportBench_ClinicalDenseExtraction_Benchmark",
        "data/train-00000-of-00001.parquet",
        "casereportbench/train.parquet",
    )


def _normalise_text(text: str) -> str:
    low = (text or "").lower().strip()
    cleaned = _NON_ALNUM_RE.sub(" ", low)
    return _SPACE_RE.sub(" ", cleaned).strip()


def _flatten_label_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        s = val.strip()
        if s.lower() in {"none", "n/a", "na", "null", "not mentioned", "not reported", "-"}:
            return ""
        return s
    if isinstance(val, (list, tuple)):
        parts = [_flatten_label_value(x) for x in val]
        return "; ".join(p for p in parts if p)
    if isinstance(val, dict):
        parts = [f"{k}: {_flatten_label_value(v)}" for k, v in val.items() if _flatten_label_value(v)]
        return "; ".join(parts)
    return str(val).strip()


def _parse_labels_dict(raw: Any) -> dict[str, str]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"findings": _flatten_label_value(raw)}
    if not isinstance(raw, dict):
        return {}
    return {str(k).strip(): _flatten_label_value(v) for k, v in raw.items() if str(k).strip()}


def _parse_text_field(raw: Any) -> str:
    if isinstance(raw, dict):
        return "\n".join(f"{k}: {v}" for k, v in raw.items() if str(v).strip()).strip()
    s = str(raw or "").strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, dict):
                if "Case Report" in obj and len(obj) == 1:
                    return str(obj["Case Report"]).strip()
                return "\n".join(f"{k}: {v}" for k, v in obj.items() if str(v).strip()).strip()
        except (ValueError, SyntaxError):
            pass
    return s


def _parse_list_or_str(raw: Any) -> str:
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple)):
                    return _flatten_label_value(parsed)
            except (ValueError, SyntaxError):
                pass
    return _flatten_label_value(raw)


_NON_LABEL_COLS = frozenset({"pmcid", "id", "text", "case_report", "extracted_labels", "labels", "diagnosis", "source"})


def load_cases(limit: int | None = None, *, seed: int = 42, path: Path | None = None) -> list[dict[str, Any]]:
    rows = common.read_parquet(path if path is not None else cache_path())
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        text = _parse_text_field(r.get("text") or r.get("case_report"))
        raw_labels = r.get("extracted_labels") or r.get("labels")
        if raw_labels is not None:
            labels = _parse_labels_dict(raw_labels)
        else:
            labels = {
                str(k).strip(): _parse_list_or_str(v)
                for k, v in r.items()
                if str(k).strip() not in _NON_LABEL_COLS
            }
        if not text or not labels:
            continue
        cid = str(r.get("pmcid") if r.get("pmcid") is not None else (r.get("id") if r.get("id") is not None else f"crb_{idx:03d}")).strip()
        diag = _parse_list_or_str(r.get("Confirmed_Diagnosis(IEM)") or r.get("diagnosis") or "")
        items.append(
            {
                "id": cid,
                "text": text,
                "labels": labels,
                "categories": list(labels.keys()),
                "diagnosis": diag,
                "source": str(r.get("source") or "PMC").strip(),
            }
        )
    return common.sample_rows(items, limit, seed=seed)


def _seq_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def token_set_ratio(pred: str, gold: str) -> float:
    """Fuzzy token-set similarity in [0.0, 1.0] matching `fuzzywuzzy.fuzz.token_set_ratio / 100`."""
    p_norm = _normalise_text(pred)
    g_norm = _normalise_text(gold)
    if not p_norm and not g_norm:
        return 1.0
    if not p_norm or not g_norm:
        return 0.0

    t1 = set(p_norm.split())
    t2 = set(g_norm.split())
    inter = sorted(t1 & t2)
    diff1 = sorted(t1 - t2)
    diff2 = sorted(t2 - t1)

    s_inter = " ".join(inter)
    s_comb1 = " ".join(inter + diff1).strip()
    s_comb2 = " ".join(inter + diff2).strip()
    return max(
        _seq_ratio(s_inter, s_comb1),
        _seq_ratio(s_inter, s_comb2),
        _seq_ratio(s_comb1, s_comb2),
    )


def token_f1(pred: str, gold: str) -> float:
    p_toks = _normalise_text(pred).split()
    g_toks = _normalise_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_set = set(p_toks)
    g_set = set(g_toks)
    overlap = len(p_set & g_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_set)
    rec = overlap / len(g_set)
    return 2.0 * prec * rec / (prec + rec)


def build_extraction_prompt(case: dict[str, Any], *, max_report_chars: int = 8000) -> str:
    """Build Unified Global Prompting (UGP) clinical dense-extraction prompt."""
    cats = list(case["categories"])
    report = case["text"][:max_report_chars].strip()
    schema_hint = json.dumps({c: "" for c in cats}, ensure_ascii=False)
    return (
        "Extract clinical findings from the following case report into a single valid JSON object "
        f"with these exact organ-system keys: {', '.join(cats)}.\n"
        "For each key, copy the relevant clinical findings concisely from the report, or use an empty string \"\" "
        "if the report does not mention findings for that category.\n"
        f"Return JSON only matching: {schema_hint}\n\n"
        f"Case Report:\n{report}\n\nJSON:"
    )


def parse_extracted_json(response: str, categories: list[str]) -> dict[str, str]:
    """Parse structured category extractions from a model reply (JSON, fenced JSON, or key: value lines)."""
    raw = adapters.strip_ship_thought(response or "") if ("</think>" in (response or "") or "<answer>" in (response or "")) else (response or "")
    raw = raw.strip()
    cat_lookup = {c.lower(): c for c in categories}

    # 1. Markdown fenced JSON
    m_fence = re.search(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidates = [m_fence.group(1).strip()] if m_fence else []
    candidates.append(raw)

    # 2. Embedded JSON object via raw_decode
    dec = json.JSONDecoder()
    for text in candidates:
        pos = 0
        while pos < len(text):
            brace = text.find("{", pos)
            if brace < 0:
                break
            try:
                obj, _end = dec.raw_decode(text, brace)
                if isinstance(obj, dict):
                    mapped: dict[str, str] = {}
                    for k, v in obj.items():
                        canon = cat_lookup.get(str(k).strip().lower())
                        if canon is not None:
                            mapped[canon] = _flatten_label_value(v)
                    if mapped:
                        return {c: mapped.get(c, "") for c in categories}
            except json.JSONDecodeError:
                pass
            pos = brace + 1

    # 3. Fallback: line-oriented "Category: value" extraction
    parsed: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k_raw, v_raw = line.split(":", 1)
        k_clean = k_raw.strip(" -*•\"'").lower()
        canon = cat_lookup.get(k_clean)
        if canon is not None:
            parsed[canon] = _flatten_label_value(v_raw.strip(" \"',"))
    return {c: parsed.get(c, "") for c in categories}


def score_case(case: dict[str, Any], response: str) -> dict[str, Any]:
    """Score one CaseReportBench prediction across all non-empty gold categories (plus empty-field specificity)."""
    cats = list(case["categories"])
    gold = case["labels"]
    pred = parse_extracted_json(response, cats)

    tsr_vals: list[float] = []
    f1_vals: list[float] = []
    em_vals: list[float] = []
    by_cat: dict[str, float] = {}

    for cat in cats:
        g_val = gold.get(cat, "")
        p_val = pred.get(cat, "")
        # Score active categories with non-empty gold labels, and penalize hallucination on empty categories
        if not g_val and not p_val:
            continue
        t_score = token_set_ratio(p_val, g_val)
        f_score = token_f1(p_val, g_val)
        e_score = 1.0 if _normalise_text(p_val) == _normalise_text(g_val) else 0.0
        tsr_vals.append(t_score)
        f1_vals.append(f_score)
        em_vals.append(e_score)
        by_cat[cat] = t_score

    case_tsr = sum(tsr_vals) / len(tsr_vals) if tsr_vals else 0.0
    case_f1 = sum(f1_vals) / len(f1_vals) if f1_vals else 0.0
    case_em = sum(em_vals) / len(em_vals) if em_vals else 0.0
    return {
        "id": case["id"],
        "tsr": case_tsr,
        "f1": case_f1,
        "em": case_em,
        "n_categories": len(tsr_vals),
        "by_category": by_cat,
    }


def score_responses(cases: list[dict[str, Any]], responses: list[str], *, return_items: bool = False) -> dict[str, Any]:
    scored_rows = [score_case(c, r) for c, r in zip(cases, responses, strict=True)]
    n = len(scored_rows)
    mean_tsr = sum(r["tsr"] for r in scored_rows) / n if n else 0.0
    mean_f1 = sum(r["f1"] for r in scored_rows) / n if n else 0.0
    mean_em = sum(r["em"] for r in scored_rows) / n if n else 0.0
    if n > 1:
        var = sum((r["tsr"] - mean_tsr) ** 2 for r in scored_rows) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0

    cat_acc: dict[str, list[float]] = {}
    for r in scored_rows:
        for cat, sc in r["by_category"].items():
            cat_acc.setdefault(cat, []).append(sc)

    metrics = {
        "casereportbench/tsr": round(mean_tsr, 6),
        "casereportbench/f1": round(mean_f1, 6),
        "casereportbench/em": round(mean_em, 6),
        "casereportbench/n": float(n),
        "casereportbench/of": float(TOTAL_COUNT),
        "casereportbench/se": round(se, 6),
    }
    out: dict[str, Any] = {
        "value": mean_tsr,
        "n": n,
        "of": TOTAL_COUNT,
        "se": se,
        "f1": mean_f1,
        "em": mean_em,
        "by_category": {k: round(sum(v) / len(v), 6) for k, v in sorted(cat_acc.items()) if v},
        "metrics": metrics,
    }
    if return_items:
        out["items"] = [
            {"id": r["id"], "ok": r["tsr"] >= 0.5, "tsr": round(r["tsr"], 4), "f1": round(r["f1"], 4)}
            for r in scored_rows
        ]
    return out


def eval_casereportbench(
    adapter: adapters.ModelAdapter,
    cases: list[dict[str, Any]] | None = None,
    *,
    limit: int | None = None,
    max_new: int = DEFAULT_MAX_NEW,
    return_items: bool = False,
) -> dict[str, Any]:
    rows = cases if cases is not None else load_cases(limit=limit)
    prompts = [build_extraction_prompt(c) for c in rows]
    responses = adapters.batch_generate_chat(adapter, prompts, max_new)
    return score_responses(rows, responses, return_items=return_items)
