"""Deterministic multimodal evaluation harnesses (Vision OCR/DocVQA/ChartQA & Audio ASR WER).

Pure-Python, zero-external-dependency scorers designed for reproducible Fine-Tune & Train Passports:
  - `vision_ocr_anls`: Document/gauge OCR scored by ANLS (0.5 threshold) + Character Error Rate (CER).
  - `vision_doc_qa`: Document VQA scored by normalized exact match + ANLS.
  - `vision_chart_qa`: Chart & instrument reading scored by relaxed numeric match (5% tolerance) + exact match.
  - `audio_asr_wer`: Speech transcription scored by Word Error Rate (WER) + Character Error Rate (CER).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MULTIMODAL_EVAL_SUITES: tuple[dict[str, Any], ...] = (
    {
        "id": "vision_ocr_anls",
        "label": "Vision OCR (ANLS / CER)",
        "modality": "image",
        "primary_metric": "anls",
        "higher_is_better": True,
        "about": "Average Normalized Levenshtein Similarity (0.5 cutoff) and Character Error Rate for text in images.",
    },
    {
        "id": "vision_doc_qa",
        "label": "Document VQA (ANLS / Exact)",
        "modality": "image",
        "primary_metric": "anls",
        "higher_is_better": True,
        "about": "Multi-reference document question answering with normalized exact match and ANLS.",
    },
    {
        "id": "vision_chart_qa",
        "label": "Chart & Gauge Reading (Relaxed 5%)",
        "modality": "image",
        "primary_metric": "relaxed_accuracy",
        "higher_is_better": True,
        "about": "Standard ChartQA 5% relative numeric tolerance plus normalized string fallback.",
    },
    {
        "id": "audio_asr_wer",
        "label": "Audio Transcription (WER)",
        "modality": "audio",
        "primary_metric": "wer",
        "higher_is_better": False,
        "about": "Normalized Word Error Rate (lower is better) and Character Error Rate on audio transcripts.",
    },
)

SUITE_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in MULTIMODAL_EVAL_SUITES}

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s.%+-]", re.UNICODE)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")


def _normalise_text(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", str(text or "").strip().lower())
    return _WS_RE.sub(" ", cleaned).strip()


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _extract_number(text: str) -> tuple[float, bool] | None:
    """Parse a leading/single numeric value (and whether it carried a trailing `%`)."""
    raw = str(text or "").strip().replace(",", "")
    m = _NUM_RE.search(raw)
    if not m:
        return None
    tok = m.group(0)
    is_pct = tok.endswith("%")
    try:
        return float(tok.rstrip("%")), is_pct
    except ValueError:
        return None


def score_ocr_exact_and_cer(reference: str, hypothesis: str, *, anls_threshold: float = 0.5) -> dict[str, float]:
    """Score OCR prediction against reference: exact match, CER (lower is better), and ANLS (higher is better)."""
    ref = _normalise_text(reference)
    hyp = _normalise_text(hypothesis)
    if not ref and not hyp:
        return {"exact": 1.0, "cer": 0.0, "anls": 1.0}
    dist = _levenshtein(ref, hyp)
    cer = dist / max(1, len(ref))
    nls = 1.0 - (dist / max(1, len(ref), len(hyp)))
    anls = nls if nls >= anls_threshold else 0.0
    return {
        "exact": 1.0 if ref == hyp else 0.0,
        "cer": round(cer, 4),
        "anls": round(anls, 4),
    }


def score_vqa_relaxed(
    references: str | list[str],
    hypothesis: str,
    *,
    rel_tol: float = 0.05,
    anls_threshold: float = 0.5,
) -> dict[str, float]:
    """Score VQA/ChartQA prediction against one or more valid references with 5% relaxed numeric matching."""
    refs = [references] if isinstance(references, str) else [str(r) for r in references if str(r).strip()]
    if not refs:
        refs = [""]

    best_exact = 0.0
    best_anls = 0.0
    best_relaxed = 0.0
    hyp_num = _extract_number(hypothesis)

    for ref in refs:
        ocr = score_ocr_exact_and_cer(ref, hypothesis, anls_threshold=anls_threshold)
        best_exact = max(best_exact, ocr["exact"])
        best_anls = max(best_anls, ocr["anls"])
        if ocr["exact"] == 1.0:
            best_relaxed = 1.0
            continue
        ref_num = _extract_number(ref)
        if ref_num is not None and hyp_num is not None:
            r_val, r_pct = ref_num
            h_val, h_pct = hyp_num
            # Allow matching e.g. 0.42 vs 42% only when units match or direct tolerance holds
            if r_pct == h_pct:
                denom = abs(r_val)
                if denom == 0.0:
                    if abs(h_val) <= 1e-6:
                        best_relaxed = 1.0
                elif abs(h_val - r_val) / denom <= rel_tol:
                    best_relaxed = 1.0

    return {
        "exact": round(best_exact, 4),
        "anls": round(best_anls, 4),
        "relaxed_accuracy": round(best_relaxed, 4),
    }


def score_asr_wer(reference: str, hypothesis: str) -> dict[str, float]:
    """Score speech/audio transcription with normalized Word Error Rate (WER) and CER."""
    ref_norm = _normalise_text(reference)
    hyp_norm = _normalise_text(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    if not ref_words and not hyp_words:
        return {"wer": 0.0, "cer": 0.0, "word_accuracy": 1.0}
    w_dist = _levenshtein(ref_words, hyp_words)
    c_dist = _levenshtein(ref_norm, hyp_norm)
    wer = w_dist / max(1, len(ref_words))
    cer = c_dist / max(1, len(ref_norm))
    return {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "word_accuracy": round(max(0.0, 1.0 - wer), 4),
    }


def evaluate_multimodal_predictions(
    suite_id: str,
    items: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, Any]:
    """Score a multimodal evaluation run deterministically and return a Passport-ready summary dict.

    Each element of `items` carries `id` (optional), `reference` (str) or `references` (list[str]), and optional
    `media_ref` / `sha256`. `predictions` aligns 1:1 with `items`.
    """
    suite = SUITE_BY_ID.get(suite_id)
    if suite is None:
        raise ValueError(f"Unknown multimodal eval suite `{suite_id}`; choose from {', '.join(SUITE_BY_ID)}.")
    if len(items) != len(predictions):
        raise ValueError(f"Item count ({len(items)}) does not match prediction count ({len(predictions)}).")
    if not items:
        raise ValueError("Evaluation requires at least one item.")

    per_item: list[dict[str, Any]] = []
    metric_totals: dict[str, float] = {}

    for idx, (item, pred) in enumerate(zip(items, predictions, strict=True)):
        refs = item.get("references") if item.get("references") is not None else item.get("reference", "")
        if suite_id == "vision_ocr_anls":
            ref_str = refs[0] if isinstance(refs, list) and refs else str(refs or "")
            scores = score_ocr_exact_and_cer(ref_str, pred)
        elif suite_id in ("vision_doc_qa", "vision_chart_qa"):
            scores = score_vqa_relaxed(refs, pred)
        elif suite_id == "audio_asr_wer":
            ref_str = refs[0] if isinstance(refs, list) and refs else str(refs or "")
            scores = score_asr_wer(ref_str, pred)
        else:  # pragma: no cover
            raise ValueError(f"Unhandled suite: {suite_id}")

        for k, v in scores.items():
            metric_totals[k] = metric_totals.get(k, 0.0) + float(v)
        per_item.append(
            {
                "id": str(item.get("id") or f"item-{idx + 1:04d}"),
                "media_ref": item.get("media_ref"),
                "scores": scores,
            }
        )

    n = len(items)
    metrics = {k: round(v / n, 4) for k, v in sorted(metric_totals.items())}
    primary_key = str(suite["primary_metric"])
    digest_payload = json.dumps(
        {"suite": suite_id, "count": n, "metrics": metrics, "per_item": per_item},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return {
        "schema": "nothingup-multimodal-eval-v1",
        "suite": suite_id,
        "label": suite["label"],
        "modality": suite["modality"],
        "count": n,
        "primary_metric": primary_key,
        "primary_score": metrics[primary_key],
        "higher_is_better": bool(suite["higher_is_better"]),
        "metrics": metrics,
        "eval_sha256": hashlib.sha256(digest_payload).hexdigest(),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "items": per_item,
    }


def compare_multimodal_evals(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute a Passport delta comparing baseline (`before`) vs fine-tuned (`after`) multimodal eval runs."""
    if before.get("suite") != after.get("suite"):
        raise ValueError(f"Cannot compare different eval suites: {before.get('suite')!r} vs {after.get('suite')!r}")
    b_score = float(before["primary_score"])
    a_score = float(after["primary_score"])
    higher = bool(after.get("higher_is_better", True))
    raw_delta = round(a_score - b_score, 4)
    improved = (raw_delta > 0) if higher else (raw_delta < 0)
    return {
        "suite": after["suite"],
        "modality": after["modality"],
        "primary_metric": after["primary_metric"],
        "before": b_score,
        "after": a_score,
        "delta": raw_delta,
        "improved": improved,
        "before_sha256": before.get("eval_sha256"),
        "after_sha256": after.get("eval_sha256"),
    }


def load_multimodal_eval_items(dataset_jsonl: Path) -> list[dict[str, Any]]:
    """Load multimodal evaluation items from a `.jsonl` benchmark file."""
    if not dataset_jsonl.is_file():
        raise FileNotFoundError(f"Multimodal eval dataset not found: {dataset_jsonl}")
    items: list[dict[str, Any]] = []
    for idx, line in enumerate(dataset_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            continue
        row.setdefault("id", f"item-{idx:04d}")
        items.append(row)
    if not items:
        raise ValueError(f"Multimodal eval dataset `{dataset_jsonl}` contains zero items.")
    return items


def attach_eval_to_passport(
    passport_path: Path,
    eval_report: dict[str, Any],
    *,
    slot: str = "after",
) -> dict[str, Any]:
    """Attach a multimodal eval report to `passport.json` and auto-compute `delta` when both before/after exist."""
    if slot not in ("before", "after"):
        raise ValueError("slot must be 'before' or 'after'")
    passport: dict[str, Any] = {}
    if passport_path.is_file():
        passport = json.loads(passport_path.read_text(encoding="utf-8"))
    evals = dict(passport.get("multimodal_evals") or {})
    suite_id = str(eval_report["suite"])
    entry = dict(evals.get(suite_id) or {})
    entry[slot] = {k: v for k, v in eval_report.items() if k != "items"}
    if "before" in entry and "after" in entry:
        entry["delta"] = compare_multimodal_evals(entry["before"], entry["after"])
    evals[suite_id] = entry
    passport["multimodal_evals"] = evals
    passport_path.parent.mkdir(parents=True, exist_ok=True)
    passport_path.write_text(json.dumps(passport, indent=2) + "\n", encoding="utf-8")
    return passport


def run_hf_multimodal_eval(
    model_source: str,
    suite_id: str,
    dataset_jsonl: Path,
    *,
    adapter_dir: Path | None = None,
    max_new_tokens: int = 64,
    device: str | None = None,
    trust_remote_code: bool = False,
    passport_path: Path | None = None,
    slot: str = "after",
    predictor_fn: Callable[[dict[str, Any], Path], str] | None = None,
) -> dict[str, Any]:
    """Run multimodal generation over `dataset_jsonl`, score deterministically, and optionally update `passport.json`."""
    items = load_multimodal_eval_items(dataset_jsonl)
    data_dir = dataset_jsonl.parent

    if predictor_fn is not None:
        predictions = [str(predictor_fn(item, data_dir)) for item in items]
    else:
        import torch
        import transformers

        from nothingup.kernel.finetune_hf import _resolve_media_path, load_text_decoder_model

        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        load_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        proc_src = str(adapter_dir) if (adapter_dir and (adapter_dir / "preprocessor_config.json").is_file()) else model_source
        processor = transformers.AutoProcessor.from_pretrained(proc_src, trust_remote_code=trust_remote_code)
        model, _ = load_text_decoder_model(model_source, dtype=load_dtype, trust_remote_code=trust_remote_code)
        if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
            import peft

            model = peft.PeftModel.from_pretrained(model, str(adapter_dir))
        model.to(dev)
        model.eval()

        predictions = []
        with torch.no_grad():
            for item in items:
                prompt_text = str(item.get("prompt") or "Answer concisely.")
                msgs = item.get("messages")
                images: list[Any] = []
                audios: list[Any] = []
                if isinstance(msgs, list) and msgs:
                    norm_msgs: list[dict[str, Any]] = []
                    for msg in msgs:
                        if str(msg.get("role") or "").lower() == "assistant":
                            continue
                        content = msg.get("content")
                        parts: list[dict[str, Any]] = []
                        if isinstance(content, list):
                            for part in content:
                                ptype = str(part.get("type") or "text").lower()
                                if ptype == "text":
                                    parts.append({"type": "text", "text": str(part.get("text") or "")})
                                elif ptype == "image" and part.get("media_ref"):
                                    from PIL import Image

                                    images.append(Image.open(_resolve_media_path(data_dir, str(part["media_ref"]))).convert("RGB"))
                                    parts.append({"type": "image"})
                                elif ptype == "audio" and part.get("media_ref"):
                                    import soundfile as sf

                                    wav, _ = sf.read(str(_resolve_media_path(data_dir, str(part["media_ref"]))), dtype="float32")
                                    audios.append(wav.mean(axis=-1) if getattr(wav, "ndim", 1) > 1 else wav)
                                    parts.append({"type": "audio"})
                        else:
                            parts.append({"type": "text", "text": str(content or "")})
                        norm_msgs.append({"role": str(msg.get("role") or "user"), "content": parts})
                    rendered = processor.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
                else:
                    parts = []
                    if item.get("media_ref"):
                        mref = str(item["media_ref"])
                        if SUITE_BY_ID[suite_id]["modality"] == "audio":
                            import soundfile as sf

                            wav, _ = sf.read(str(_resolve_media_path(data_dir, mref)), dtype="float32")
                            audios.append(wav.mean(axis=-1) if getattr(wav, "ndim", 1) > 1 else wav)
                            parts.append({"type": "audio"})
                        else:
                            from PIL import Image

                            images.append(Image.open(_resolve_media_path(data_dir, mref)).convert("RGB"))
                            parts.append({"type": "image"})
                    parts.append({"type": "text", "text": prompt_text})
                    rendered = processor.apply_chat_template(
                        [{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True
                    )

                proc_kw: dict[str, Any] = {"text": [str(rendered)], "return_tensors": "pt"}
                if images:
                    proc_kw["images"] = images
                if audios:
                    proc_kw["audio"] = audios
                inputs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in dict(processor(**proc_kw)).items()}
                prompt_len = int(inputs["input_ids"].shape[1])
                gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                tok = getattr(processor, "tokenizer", processor)
                decoded = tok.decode(gen[0][prompt_len:], skip_special_tokens=True).strip()
                predictions.append(decoded)

    report = evaluate_multimodal_predictions(suite_id, items, predictions)
    if passport_path is not None:
        attach_eval_to_passport(passport_path, report, slot=slot)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nothingup.eval.multimodal",
        description="Run deterministic multimodal evaluation (Vision OCR/DocVQA/ChartQA or Audio ASR WER) and update a Passport.",
    )
    parser.add_argument("--model", required=True, help="Base Hugging Face repo ID or local checkpoint directory.")
    parser.add_argument("--suite", required=True, choices=sorted(SUITE_BY_ID), help="Multimodal evaluation suite ID.")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to evaluation benchmark .jsonl file.")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory.")
    parser.add_argument("--passport", type=Path, default=None, help="Optional passport.json to update.")
    parser.add_argument("--slot", choices=("before", "after"), default="after", help="Passport eval slot.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    report = run_hf_multimodal_eval(
        args.model,
        args.suite,
        args.dataset,
        adapter_dir=args.adapter,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        passport_path=args.passport,
        slot=args.slot,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
