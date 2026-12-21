"""Multi-IF (`facebook/Multi-IF`, He et al., 2024): 3-turn instruction-following benchmark
built on IFEval verifiers, filtered to English conversations by default.

Featured in Liquid AI's LFM2.5-350M marketing table (published claim: 44.92).

Each conversation runs 3 sequential turns where earlier user prompts and the model's own
previous responses stay in the conversation history. Every turn's constraints are checked
with the official `nothingup.eval.ifeval_eval` verifiers under both strict and loose rules.
Headline metric: `prompt_strict` (average turn-level strict prompt accuracy across all 3 turns).
"""

from __future__ import annotations

import ast
import csv
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
DEFAULT_LANGUAGES: tuple[str, ...] = ("english",)
DEFAULT_MAX_NEW = 512

ChatTurnFn = Callable[[list[dict[str, str]]], str]


def cache_path() -> Path:
    override = os.environ.get("NOTHINGUP_MULTI_IF_CSV")
    if override:
        return Path(override)
    return common.fetch_hf_file(
        "facebook/Multi-IF",
        "multiIF_20241018.csv",
        "multi_if/multiIF_20241018.csv",
    )


def _parse_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s:
        return default
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return raw


def _extract_prompt_text(raw: Any) -> str:
    parsed = _parse_field(raw, "")
    if isinstance(parsed, dict):
        return str(parsed.get("content") or "").strip()
    if isinstance(parsed, list) and parsed:
        first = parsed[0]
        if isinstance(first, dict):
            return str(first.get("content") or "").strip()
        return str(first).strip()
    return str(parsed or "").strip()


def _normalise_instruction_id(iid: str) -> str:
    s = str(iid).strip()
    # Multi-IF sometimes prefixes language codes such as "en:punctuation:no_comma"
    parts = s.split(":")
    if len(parts) == 3 and len(parts[0]) <= 7:
        return f"{parts[1]}:{parts[2]}"
    return s


def load_conversations(
    limit: int | None = None,
    *,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    seed: int = 42,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load English (or requested language) 3-turn conversations from `facebook/Multi-IF`."""
    want_langs = {lang.strip().lower() for lang in languages}
    csv_path = path if path is not None else cache_path()

    items: list[dict[str, Any]] = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            lang = str(row.get("language") or "english").strip().lower()
            if want_langs and lang not in want_langs and not (lang == "en" and "english" in want_langs):
                continue

            turns_data: list[dict[str, Any]] = []
            for t in (1, 2, 3):
                prompt_text = _extract_prompt_text(row.get(f"turn_{t}_prompt"))
                raw_ids = _parse_field(row.get(f"turn_{t}_instruction_id_list"), [])
                raw_kw = _parse_field(row.get(f"turn_{t}_kwargs"), [])
                if not isinstance(raw_ids, list):
                    raw_ids = []
                if not isinstance(raw_kw, list):
                    raw_kw = [{} for _ in raw_ids]
                if not prompt_text:
                    continue
                turns_data.append(
                    {
                        "turn": t,
                        "prompt": prompt_text,
                        "instruction_id_list": [_normalise_instruction_id(i) for i in raw_ids],
                        "kwargs": [kw if isinstance(kw, dict) else {} for kw in raw_kw],
                    }
                )
            if not turns_data:
                continue
            key = str(row.get("key") or f"multi_if_{idx:04d}").strip()
            items.append({"key": key, "language": lang, "turns": turns_data})

    items.sort(key=lambda r: (int(r["key"]) if r["key"].isdigit() else 0, r["key"]))
    return common.sample_rows(items, limit, seed=seed)


def _seed_langdetect() -> None:
    try:
        from langdetect import DetectorFactory

        DetectorFactory.seed = 0
    except ImportError:
        pass


def _loose_variants(response: str) -> list[str]:
    lines = response.split("\n")
    no_first = "\n".join(lines[1:]).strip()
    no_last = "\n".join(lines[:-1]).strip()
    no_both = "\n".join(lines[1:-1]).strip()
    no_star = response.replace("*", "")
    return [
        response,
        no_star,
        no_first,
        no_last,
        no_both,
        no_first.replace("*", ""),
        no_last.replace("*", ""),
        no_both.replace("*", ""),
    ]


def check_turn(turn: dict[str, Any], response: str) -> dict[str, Any]:
    """Check one turn's instruction constraints under strict and loose IFEval rules."""
    from nothingup.eval.ifeval_eval import instructions_registry as reg

    _seed_langdetect()
    resp = adapters.strip_ship_thought(response or "") if ("</think>" in (response or "") or "<answer>" in (response or "")) else (response or "")
    variants = _loose_variants(resp) if resp.strip() else []

    strict_list: list[bool] = []
    loose_list: list[bool] = []
    checks: list[dict[str, Any]] = []
    instr_ids = turn.get("instruction_id_list") or []
    kwargs_list = turn.get("kwargs") or [{} for _ in instr_ids]

    for iid, raw_kw in zip(instr_ids, kwargs_list, strict=True):
        cls = reg.INSTRUCTION_DICT.get(iid)
        if cls is None:
            strict_list.append(False)
            loose_list.append(False)
            checks.append({"instruction": iid, "strict": False, "loose": False, "error": f"UnknownVerifier: {iid}"})
            continue
        inst = cls(iid)
        clean_kw = {k: v for k, v in (raw_kw or {}).items() if v is not None}
        try:
            inst.build_description(**clean_kw)
            ok_strict = bool(resp.strip() and inst.check_following(resp))
            ok_loose = ok_strict or any(bool(v.strip() and inst.check_following(v)) for v in variants[1:])
        except Exception as exc:  # noqa: BLE001
            ok_strict = False
            ok_loose = False
            checks.append({"instruction": iid, "strict": False, "loose": False, "error": f"{type(exc).__name__}: {exc}"})
            strict_list.append(False)
            loose_list.append(False)
            continue
        strict_list.append(ok_strict)
        loose_list.append(ok_loose)
        checks.append({"instruction": iid, "strict": ok_strict, "loose": ok_loose})

    return {
        "turn": int(turn.get("turn", 1)),
        "prompt_strict": all(strict_list) if strict_list else True,
        "prompt_loose": all(loose_list) if loose_list else True,
        "strict_list": strict_list,
        "loose_list": loose_list,
        "checks": checks,
    }


def _render_conversation_prompt(messages: list[dict[str, str]], *, uses_marks: bool) -> str:
    if uses_marks:
        from nothingup.corpus import turns as turn_fmt

        parts: list[str] = []
        for idx, m in enumerate(messages):
            role, content = m["role"], m["content"].strip()
            if role == "user":
                if idx == len(messages) - 1:
                    parts.append(turn_fmt.prompt("marks", content, "unwrap-v2"))
                else:
                    parts.append(f"<question>{content}<answer>")
            elif role == "assistant":
                parts.append(f"{content}<end>")
        return "".join(parts)

    lines: list[str] = []
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role}: {m['content'].strip()}")
    lines.append("Assistant:")
    return "\n\n".join(lines)


def make_adapter_chat_fn(adapter: adapters.ModelAdapter, max_new: int = DEFAULT_MAX_NEW) -> ChatTurnFn:
    """Build a multi-turn chat callback on top of any `ModelAdapter`."""

    def _chat(messages: list[dict[str, str]]) -> str:
        if len(messages) == 1 and (adapter.generate_chat is not None or adapter.generate_chat_batch is not None):
            return adapters.batch_generate_chat(adapter, [messages[0]["content"]], max_new, batch_size=1)[0]
        if not adapter.uses_marks:
            rendered = adapters.format_chat_messages(
                getattr(adapter, "raw_tokeniser", None),
                messages,
                add_generation_prompt=True,
            )
            if rendered is not None:
                return adapter.generate(rendered, max_new).strip()
        prompt = _render_conversation_prompt(messages, uses_marks=adapter.uses_marks)
        gen = adapter.generate(prompt, max_new)
        if adapter.uses_marks:
            return adapters.strip_ship_thought(gen)
        for stop in ("\nUser:", "\n\nUser:", "<end>"):
            if stop in gen:
                gen = gen.split(stop, 1)[0]
        return gen.strip()

    return _chat


def eval_multi_if(
    chat_fn: ChatTurnFn,
    conversations: list[dict[str, Any]],
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    """Run all 3 turns of each Multi-IF conversation and aggregate strict/loose turn accuracies."""
    turn_strict_ok = 0
    turn_loose_ok = 0
    turn_total = 0
    instr_strict_ok = 0
    instr_loose_ok = 0
    instr_total = 0
    all_turns_ok = 0
    per_turn_hits: dict[int, list[int]] = {1: [], 2: [], 3: []}
    item_rows: list[dict[str, Any]] = []

    for conv in conversations:
        history: list[dict[str, str]] = []
        conv_pass_all = True
        conv_turn_results: list[dict[str, Any]] = []
        for turn in conv["turns"]:
            history.append({"role": "user", "content": turn["prompt"]})
            reply = chat_fn(list(history))
            history.append({"role": "assistant", "content": reply})

            res = check_turn(turn, reply)
            t_num = int(turn.get("turn", len(conv_turn_results) + 1))
            ps = bool(res["prompt_strict"])
            pl = bool(res["prompt_loose"])
            turn_strict_ok += int(ps)
            turn_loose_ok += int(pl)
            turn_total += 1
            instr_strict_ok += sum(res["strict_list"])
            instr_loose_ok += sum(res["loose_list"])
            instr_total += len(res["strict_list"])
            per_turn_hits.setdefault(t_num, []).append(int(ps))
            if not ps:
                conv_pass_all = False
            conv_turn_results.append(res)

        all_turns_ok += int(conv_pass_all)
        if return_items:
            item_rows.append(
                {
                    "id": str(conv["key"]),
                    "ok": conv_pass_all,
                    "turns_passed": sum(int(r["prompt_strict"]) for r in conv_turn_results),
                    "turns_total": len(conv_turn_results),
                }
            )

    p_strict = turn_strict_ok / turn_total if turn_total else 0.0
    p_loose = turn_loose_ok / turn_total if turn_total else 0.0
    i_strict = instr_strict_ok / instr_total if instr_total else 0.0
    i_loose = instr_loose_ok / instr_total if instr_total else 0.0
    all_3 = all_turns_ok / len(conversations) if conversations else 0.0

    metrics: dict[str, float] = {
        "multi_if/prompt_strict": round(p_strict, 6),
        "multi_if/prompt_loose": round(p_loose, 6),
        "multi_if/instruction_strict": round(i_strict, 6),
        "multi_if/instruction_loose": round(i_loose, 6),
        "multi_if/all_turns_strict": round(all_3, 6),
        "multi_if/n": float(turn_total),
        "multi_if/conversations": float(len(conversations)),
        "multi_if/se": round(common.proportion_se(p_strict, turn_total), 6),
    }
    for t_num, hits in sorted(per_turn_hits.items()):
        if hits:
            metrics[f"multi_if/turn_{t_num}_strict"] = round(sum(hits) / len(hits), 6)

    out: dict[str, Any] = {
        "value": p_strict,
        "n": turn_total,
        "se": common.proportion_se(p_strict, turn_total),
        "conversations": len(conversations),
        "metrics": metrics,
    }
    if return_items:
        out["items"] = item_rows
    return out


def run_multi_if(
    adapter: adapters.ModelAdapter,
    limit: int | None = None,
    *,
    max_new: int = DEFAULT_MAX_NEW,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    return_items: bool = False,
) -> dict[str, Any]:
    conversations = load_conversations(limit=limit, languages=languages)
    chat_fn = make_adapter_chat_fn(adapter, max_new=max_new)
    return eval_multi_if(chat_fn, conversations, return_items=return_items)
