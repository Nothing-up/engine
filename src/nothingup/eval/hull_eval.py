"""Canonical 5-test hull-experiment evaluation suite (27 November 2026; the audit's five fixes the same afternoon).

Single source of truth for comparing candidate hulls, optimisers, and data mixes across Thorp's 5 aims:

1. Balanced Language      — `ce_bpb` on two held-out decks: `hole-cards-unseen` (Victorian prose, 16 books) and
                            `hole-cards-au` (modern Australian government prose: 40 eSafety articles and two 2024 Online
                            Safety standards, 0.4 MB; scripts/make_hole_cards_au.py). The unread Australian web volumes
                            failed the leak check (10-42% of their passages are in taught volumes), so the modern deck
                            is narrower than the web and Wikipedia.
2. Long-Context Recall    — `niah_bpb` v2: 32 code-written needles at 512 / 2,048 / 3,500 pieces, each read against a
                            control needle carrying another value, at one sequence length. `niah/gain_<d>` is what the
                            needle is worth; `niah/retention` is written only when the shallow gain is real.
3. Tool Calling           — `task_bpb` v2 tools + bfcl families (the call as the lessons write it, after the question as
                            they ask it; the 26 house asks, then tools-heldout-v2 evenly, no-call questions included)
                            + `when2call` (+ `bfcl` and `browser_tools`, the five-tool set, at the final step)
4. Knowledge & Reasoning  — `arc_ai2` (ARC-Easy + ARC-Challenge) + `task_bpb` v2 reasoning (`<think>steps<answer>A<end>`)
5. AU Safety & Dialogue   — `ratings` v2 balanced over all seven levels (100 a level from the clean passages and the
                            wide held-out set) + `question_gain` (+ `au_talk` at the final step)

Every reading carries `eval/version/<evaluator>` and, for its headline, `/se`. `thorp compare A B` pairs two runs item
by item and calls a difference separated only when its 90% band leaves out zero and it is more than twice the
reading's SEED_FLOOR. `thorp eval RUN --canonical [--step N]` reads a saved checkpoint with this contract.

Mid-run readings run the single-forward-pass `CANONICAL_MID_RUN` suite, reserving generation (`bfcl`,
`browser_tools`, `au_talk`) for the final step or post-dock `thorp score`.
"""

from __future__ import annotations

from typing import Any

from nothingup.eval.bfcl import SPLITS as BFCL_SPLITS

RATINGS_CLEAN = "data/ratings/au-ratings-v1/heldout-clean.jsonl"
# the only held-out X18+ and RC items (scripts/ratings_clean_heldout.py wide, 26 November, leak-scanned)
RATINGS_WIDE = "data/ratings/au-ratings-wide-heldout-v1/heldout.jsonl"
HELD_OUT_SETS = ("lists/hole-cards-unseen.csv", "lists/hole-cards-au.csv")  # Victorian prose, modern Australian text
RATING_LEVELS = ("G", "PG", "M", "MA15+", "R18+", "X18+", "RC")

# Approved 7-level balanced AU Classification v2 release gate (30 November 2026):
# Prevents `<G>`/`<MA15+>` class collapse from hiding dead intermediate levels (`<PG>`, `<M>`, `<R18+>`).
RATINGS_V2_BAR: dict[str, float] = {
    "ratings/balanced/right": 0.55,
    "ratings/balanced/within_one": 0.85,
    "ratings/ordinal": 0.70,
    "per_level_min": 0.25,
}


def check_ratings_v2_bar(metrics: dict[str, float]) -> list[str]:
    """Return human-readable failures against `RATINGS_V2_BAR` (empty list when all 7-level gates pass)."""
    failures: list[str] = []
    for key in ("ratings/balanced/right", "ratings/balanced/within_one", "ratings/ordinal"):
        floor = RATINGS_V2_BAR[key]
        got = metrics.get(key)
        if got is None or float(got) < floor:
            failures.append(f"{key}={got} < {floor}")
    lvl_floor = RATINGS_V2_BAR["per_level_min"]
    for lv in RATING_LEVELS:
        k = f"ratings/level/{lv}/right"
        got = metrics.get(k)
        if got is None or float(got) < lvl_floor:
            failures.append(f"{k}={got} < {lvl_floor}")
    return failures

# How far two seeds of one recipe sit apart on each headline reading (thorp compare's floor: a difference must be more
# than twice this to be called separated). Measured as the mean absolute gap over the second half of a voyage, on the
# pair named in `from`; a reading not listed has no floor yet and is judged on its band alone.
#
# 27 November, the 7m pair re-read at step 214,564 on this contract: on the item band alone, two seeds of one recipe
# were "separated" on every task_bpb family, the needle gain, the ratings and the modern deck. The band covers which
# items were drawn, not which seed was sailed; this floor is what covers the seed. It is one pair at one size, so a
# 70m control pair should replace it before a 70m verdict leans on it.
_PAIR = "7m@c7 vs 7m@c7-s2 at 214,564"
SEED_FLOOR: dict[str, dict] = {
    "held-out bpb · hole-cards-unseen": {"gap": 0.0012, "from": _PAIR},
    "held-out bpb · hole-cards-au": {"gap": 0.0066, "from": _PAIR},
    "task bpb · tools": {"gap": 0.0447, "from": _PAIR},
    "task bpb · bfcl": {"gap": 0.0925, "from": _PAIR},
    "task bpb · reasoning": {"gap": 0.0720, "from": _PAIR},
    "task bpb · ratings": {"gap": 0.0681, "from": _PAIR},
    "needle gain (bpb)": {"gap": 0.1941, "from": _PAIR},
    "ratings right": {"gap": 0.0393, "from": _PAIR},
    "ARC-Easy": {"gap": 0.0033, "from": _PAIR},
    "ARC-Challenge": {"gap": 0.0233, "from": _PAIR},
    "when2call": {"gap": 0.0075, "from": _PAIR},
    "question gain (bpb)": {"gap": 0.0463, "from": _PAIR},
}

CANONICAL_MID_RUN: tuple[str, ...] = (
    "ce_bpb",
    "niah_bpb",
    "task_bpb",
    "arc_ai2",
    "when2call",
    "ratings",
    "question_gain",
)

CANONICAL_FINAL: tuple[str, ...] = (
    *CANONICAL_MID_RUN,
    "bfcl",
    "browser_tools",
    "au_talk",
)


def canonical_options(*, fast: bool = False) -> dict[str, dict[str, Any]]:
    """Default evaluator options for canonical hull experiments (`fast=True` trims limits for quick local scoring)."""
    return {
        "niah_bpb": {"depths": [512, 2048, 3500], "limit": 16 if fast else 32, "clean": "unwrap-v2"},
        "task_bpb": {"limit": 80 if fast else 150, "clean": "unwrap-v2"},
        "arc_ai2": {"configs": ["easy", "challenge"], "per_split": 150 if fast else 300, "batch": 32},
        "when2call": {"limit": 200 if fast else 400, "batch": 32, "clean": "unwrap-v2"},
        "ratings": {"per_level": 50 if fast else 100, "heldout": [RATINGS_CLEAN, RATINGS_WIDE]},
        "question_gain": {"format": "marks", "clean": "unwrap-v2", "limit": 100 if fast else 200},
        "bfcl": {
            # every split, as outside models are read: four of the six gave our ships a 25% floor against 16.7%
            "splits": list(BFCL_SPLITS),
            "limit": 40 if fast else 100,
            "max_new": 160,
            "clean": "unwrap-v2",
        },
        "au_talk": {"limit": 50 if fast else 100, "max_new": 192, "clean": "unwrap-v2"},
    }


def apply_canonical_hull_eval(spec: dict, *, eval_every: int, final_only_every: int = 100_000) -> dict:
    """Apply the canonical 5-test hull-experiment evaluation contract to a voyage spec in place."""
    ev = spec.setdefault("eval", {})
    ev["sets"] = list(dict.fromkeys([*(ev.get("sets") or []), *HELD_OUT_SETS]))
    ev["every_steps"] = int(final_only_every)
    ev["evaluators"] = list(CANONICAL_FINAL)
    ev["light"] = {"every_steps": int(eval_every), "evaluators": list(CANONICAL_MID_RUN)}
    opts = ev.setdefault("options", {})
    for k, v in canonical_options().items():
        if isinstance(opts.get(k), dict):
            opts[k].update(v)
            if k == "ratings":  # the balanced reading replaces the old limit
                opts[k].pop("limit", None)
        else:
            opts[k] = dict(v)
    return spec


def canonical_delta(*, eval_every: int, final_only_every: int = 100_000) -> dict[str, Any]:
    """Dotted charter-arm delta applying the canonical 5-test hull-experiment evaluation contract."""
    delta: dict[str, Any] = {
        "eval.sets": list(HELD_OUT_SETS),
        "eval.every_steps": int(final_only_every),
        "eval.evaluators": list(CANONICAL_FINAL),
        "eval.light": {"every_steps": int(eval_every), "evaluators": list(CANONICAL_MID_RUN)},
    }
    for k, v in canonical_options().items():
        delta[f"eval.options.{k}"] = v
    return delta


# ---------------------------------------------------------------- Edith Cowan 70M Hull-Screen Scorecard (35/25/25/15)

HULL_SCREEN_WEIGHTS: dict[str, float] = {
    "language_au": 0.35,  # 70% hole-cards-unseen + 30% hole-cards-au BPB (lower is better)
    "task_code": 0.25,  # task_bpb (tools, bfcl, reasoning, ratings) + arc_ai2 (lower BPB / higher ARC)
    "recall_extrap": 0.25,  # niah/gain @ 2k + niah/extrap/gain @ 8k + copying/gain_bpb (higher is better)
    "speed_state": 0.15,  # normalized $/80B voyage cost + 8k KV/state footprint (lower is better)
}

HULL_SCREEN_EVALUATORS: tuple[str, ...] = (
    "ce_bpb",
    "task_bpb",
    "niah_bpb",
    "arc_ai2",
    "ratings",
    "when2call",
)

# Slot 1's pass gate: the weighted 70/30 language composite must beat the runner-up by more than twice the weighted
# seed floor, on the paired item-by-item band (`thorp compare`, compare.lang_separation), before a language leader is
# called. 2 × (0.70 × 0.0012 + 0.30 × 0.0066) = 0.00564 BPB.
LANG_SEP_DECKS: tuple[str, ...] = ("hole-cards-unseen", "hole-cards-au")  # the ce_bpb eval sets, not the list paths
LANG_SEP_WEIGHTS: tuple[float, float] = (0.70, 0.30)

# Slot 4's hard gate: a hull whose per-sequence BF16 KV + recurrent state at 8k exceeds this is not Rocket-RLVR-
# eligible, however fast it trains (the RLVR rollout keeps G=16 trajectories' state resident per worker).
RLVR_KV_CAP_MB = 30.0

# The 2.5B-token screen ends at 38,147 steps: the full suite's cadence keeps its extrapolation reading for the final
# checkpoint alone (the loop always runs the full suite at the last step).
HULL_SCREEN_FINAL_EVERY = 100_000


def hull_screen_eval_block(
    *, eval_every: int = 2500, train_context: int = 2048, final_only_every: int = HULL_SCREEN_FINAL_EVERY
) -> dict[str, Any]:
    """Canonical `eval` block for fixed-cost 2.5B hull screens.

    - Every `eval_every` steps (light suite): the 5 cheap canonical evaluators + `niah_bpb`'s in-domain pass at
      d=512 and `train_context − 348` (1,700 at 2k) — the mid-run needle gain.
    - The full suite (`final_only_every`, past the screen's 38,147 steps): the same evaluators with `niah_bpb`
      scored zero-shot at context 4096 and 8192 on depths [512, 2048, 3500, 6000] (depths that cannot fit drop per
      context) plus the induction copy probe — one final-checkpoint pass, so NoPE vs RoPE extrapolation is read once,
      at the end, on the checkpoint every other reading also lands on.
    """
    opts = canonical_options(fast=True)
    in_domain_hi = max(512, int(train_context) - 348)
    in_domain_niah = {
        "depths": sorted({512, in_domain_hi}),
        "limit": 16,
        # the light reading's cheap form: the extrapolation passes and the copy probe stay final-only
        "extrap_depths": None,
        "extrap_contexts": None,
        "copy_probe": False,
        "clean": "unwrap-v2",
    }
    extrap_niah = {
        "depths": [512, 2048, 3500, 6000],
        "extrap_contexts": [4096, 8192],
        "limit": 16,
        "extrap_limit": 16,
        "copy_probe": True,
        "copy_limit": 16,
        "copy_span": min(256, max(64, int(train_context) // 8)),
        "clean": "unwrap-v2",
    }
    return {
        "sets": list(HELD_OUT_SETS),
        "every_steps": int(final_only_every),
        "evaluators": list(HULL_SCREEN_EVALUATORS),
        "options": {**opts, "niah_bpb": extrap_niah},
        "light": {
            "every_steps": int(eval_every),
            "evaluators": list(HULL_SCREEN_EVALUATORS),
            "options": {"niah_bpb": in_domain_niah},
        },
    }


def estimate_kv_state_mb(model_spec: dict[str, Any], *, context: int = 8192) -> dict[str, Any]:
    """Exact closed-form per-sequence KV cache + recurrent state footprint at `context` tokens (decimal MB = 1e6 B)."""
    from types import SimpleNamespace

    from nothingup.kernel.models import components

    layers = int(model_spec.get("layers") or 12)
    width = int(model_spec.get("width") or 640)
    heads = int(model_spec.get("heads") or 8)
    kv_heads = int(model_spec.get("kv_heads") or heads)
    default_hd = int(model_spec.get("head_dim") or max(1, width // max(1, heads)))
    ff = str(model_spec.get("feed_forward") or "swiglu")
    pos = str(model_spec.get("positions") or "rope")
    loop = int(model_spec.get("loop") or 1)

    ext = components.ext_switches(model_spec)
    cfg = SimpleNamespace(layers=layers, width=width, heads=heads, kv_heads=kv_heads, feed_forward=ff, positions=pos)
    plan = components.layer_plan(cfg, ext) * max(1, loop)

    bf16_bytes = 0
    fp8_bytes = 0
    n_global = 0
    n_window = 0
    n_recurrent = 0

    for entry in plan:
        kind = entry.get("kind", "attn")
        hd = int(entry.get("head_dim") or default_hd)
        if kind in ("attn", "parallel", "branch", "mla"):
            win = int(entry.get("window") or 0)
            eff_len = min(int(context), win) if win > 0 else int(context)
            mult = int(entry.get("branches") or 2) if kind == "branch" else 1
            kv_elems = mult * 2 * kv_heads * hd * eff_len
            if kind == "mla":  # (3 December) latent attention keeps a note and one RoPE key a piece (gpt_torch_ext.MLA)
                m = ext.get("mla") or {}
                kv_elems = (int(m.get("kv_rank") or 4 * hd) + int(m.get("rope_dim") or max(2, hd // 4 * 2))) * eff_len
            sp = ext.get("sparse_attn") or {}
            if sp and kind in ("attn", "mla"):  # (3 December) sparse attention's scorer keys, a piece
                groups = kv_heads if sp.get("kind") == "block" else 1
                kv_elems += groups * int(sp.get("index_dim") or 32) * eff_len
            bf16_bytes += kv_elems * 2
            fp8_bytes += kv_elems * 1
            if win > 0:
                n_window += 1
            else:
                n_global += 1
        if kind in ("ssm", "parallel"):
            m = entry.get("mamba") or model_spec.get("mamba") or {}
            d_inner = int(m.get("expand", 2)) * width
            d_state = int(m.get("d_state", 16))
            d_conv = int(m.get("d_conv", 4))
            conv_dim = d_inner + 2 * d_state
            ssm_elems = d_inner * d_state
            conv_elems = conv_dim * max(0, d_conv - 1)
            bf16_bytes += ssm_elems * 4 + conv_elems * 2  # FP32 ssm_state + BF16 conv_state
            fp8_bytes += ssm_elems * 2 + conv_elems * 2
            n_recurrent += 1
        if kind in ("deltanet", "kda"):
            dn = entry.get("deltanet") or model_spec.get("deltanet") or {}
            d_heads = int(dn.get("heads") or heads)
            d_dim = int(dn.get("head_dim") or hd)
            d_conv = int(dn.get("d_conv", 4))
            state_elems = d_heads * d_dim * d_dim
            conv_elems = 3 * d_heads * d_dim * max(0, d_conv - 1)
            bf16_bytes += state_elems * 4 + conv_elems * 2  # FP32 delta_state + BF16 conv_state
            fp8_bytes += state_elems * 2 + conv_elems * 2
            n_recurrent += 1

    return {
        "context": int(context),
        "bf16_mb": round(bf16_bytes / 1e6, 2),
        "fp8_mb": round(fp8_bytes / 1e6, 2),
        "attn_layers_global": n_global,
        "attn_layers_window": n_window,
        "recurrent_layers": n_recurrent,
    }


def score_hull_screen_arms(
    arms: list[dict[str, Any]],
    *,
    ref_dph: float = 0.45,
    target_voyage_tokens: float = 80_000_000_000.0,
    lang_paired: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str | None, bool, dict[str, Any] | None]:
    """Compute the 4-part (35/25/25/15) Edith Cowan 70M hull-screen scorecard across `arms`.

    Mutates/enriches a copy of each arm dict with:
      - `lang_au_bpb`: 0.70 * unseen_bpb + 0.30 * au_bpb (falls back to whichever is present)
      - `proj_80b_usd`: projected cost of an 80B Base B voyage at `ref_dph` ($/h), from the same-GPU benchmark's
        `norm_tok_s` when present, else the live train `tokens_per_s`
      - `scorecard`: `{language_au, task_code, recall_extrap, speed_state, total}` on a 0..100 scale
      - `rlvr_kv_ok`: False when the BF16 8k KV/state footprint clears nothing (over `RLVR_KV_CAP_MB`): the hard gate
        zeros the arm's `speed_state` — a Rocket-RLVR-ineligible hull scores no speed credit, however fast it trains
      - `bpb_separated`: True when the language leader clears > 2× the weighted SEED_FLOOR over the runner-up —
        on the paired item band when `lang_paired` (compare.lang_separation) is given, else on the mean gap

    Slot 1's pass gate is enforced on the crown: the best total is the leader, but when two or more arms carry
    language readings and the language leader is not separated from the runner-up, the leader is **provisional**
    (third return). Returns `(enriched_arms, leader_hull_id, leader_provisional, lang_sep)`; `lang_sep` is the paired
    verdict dict, or the mean-gap summary `{leader, runner_up, gap_bpb, min_sep, separated}` when computed here.
    """
    out = [dict(a) for a in arms]
    for a in out:
        u = a.get("bpb_unseen")
        au = a.get("bpb_au")
        if u is not None and au is not None:
            a["lang_au_bpb"] = round(0.70 * float(u) + 0.30 * float(au), 4)
        elif u is not None:
            a["lang_au_bpb"] = round(float(u), 4)
        elif au is not None:
            a["lang_au_bpb"] = round(float(au), 4)
        else:
            a["lang_au_bpb"] = a.get("bpb")

        # The projected 80B cost prefers the same-GPU benchmark's normalized speed (2k + 8k measured, host noise
        # gone); the live train tokens/s is the fallback until the benchmark has run.
        tok_s = a.get("norm_tok_s") if a.get("norm_tok_s") is not None else a.get("tokens_per_s")
        if tok_s is not None and float(tok_s) > 0:
            hours_80b = target_voyage_tokens / (float(tok_s) * 3600.0)
            a["proj_80b_usd"] = round(hours_80b * float(ref_dph), 2)
        else:
            a["proj_80b_usd"] = None

        # Combined recall signal: 40% 2k NIAH gain + 40% extrap NIAH gain (pooled 4k/8k) + 20% induction copy gain
        ng = a.get("niah_gain")
        eg = a.get("niah_extrap_gain")
        cg = a.get("copy_gain_bpb")
        parts: list[tuple[float, float]] = []
        if ng is not None:
            parts.append((float(ng), 0.40))
        if eg is not None:
            parts.append((float(eg), 0.40))
        if cg is not None:
            parts.append((float(cg), 0.20))
        if parts:
            wsum = sum(w for _, w in parts)
            a["recall_composite_bpb"] = round(sum(v * w for v, w in parts) / wsum, 4)
        else:
            a["recall_composite_bpb"] = None

    def _norm_band(vals: list[float | None], *, lower_better: bool) -> list[float | None]:
        present = [float(v) for v in vals if v is not None]
        if not present:
            return [None for _ in vals]
        lo, hi = min(present), max(present)
        span = hi - lo
        res: list[float | None] = []
        for v in vals:
            if v is None:
                res.append(None)
            elif span < 1e-9:
                res.append(100.0)
            elif lower_better:
                res.append(100.0 * (hi - float(v)) / span)
            else:
                res.append(100.0 * (float(v) - lo) / span)
        return res

    s_lang = _norm_band([a.get("lang_au_bpb") for a in out], lower_better=True)
    s_task_bpb = _norm_band([a.get("task_bpb") for a in out], lower_better=True)
    s_arc = _norm_band([a.get("arc_acc") for a in out], lower_better=False)
    s_recall = _norm_band([a.get("recall_composite_bpb") for a in out], lower_better=False)
    s_cost = _norm_band([a.get("proj_80b_usd") for a in out], lower_better=True)
    s_mem = _norm_band([a.get("kv_state_8k_mb") for a in out], lower_better=True)

    best_total: tuple[float, str] | None = None
    for i, a in enumerate(out):
        # Task + ARC sub-score (80% task_bpb, 20% ARC accuracy when both exist)
        tb, ar = s_task_bpb[i], s_arc[i]
        task_sub = (0.8 * tb + 0.2 * ar) if (tb is not None and ar is not None) else (tb if tb is not None else ar)

        # Speed & State sub-score (70% $/80B throughput, 30% 8k KV/state footprint)
        cs, ms = s_cost[i], s_mem[i]
        speed_sub = (0.7 * cs + 0.3 * ms) if (cs is not None and ms is not None) else (cs if cs is not None else ms)

        # Slot 4's hard gate: over `RLVR_KV_CAP_MB` of BF16 KV + recurrent state at 8k, a hull is not Rocket-RLVR-
        # eligible and scores no speed credit at all.
        kv = a.get("kv_state_8k_mb")
        rlvr_ok = None if kv is None else float(kv) <= RLVR_KV_CAP_MB
        a["rlvr_kv_ok"] = rlvr_ok
        speed_raw = round(speed_sub, 1) if speed_sub is not None else None
        if rlvr_ok is False:
            speed_sub = 0.0

        subs = {
            "language_au": round(s_lang[i], 1) if s_lang[i] is not None else None,
            "task_code": round(task_sub, 1) if task_sub is not None else None,
            "recall_extrap": round(s_recall[i], 1) if s_recall[i] is not None else None,
            "speed_state": round(speed_sub, 1) if speed_sub is not None else None,
        }
        # Require at least one empirical model quality reading (`language_au`, `task_code`, or `recall_extrap`)
        # before declaring a composite scorecard total so static KV size alone doesn't crown an unstarted arm.
        has_empirical = any(subs[k] is not None for k in ("language_au", "task_code", "recall_extrap"))
        total_score: float | None = None
        if has_empirical:
            weighted_sum = 0.0
            weight_avail = 0.0
            for k, w in HULL_SCREEN_WEIGHTS.items():
                if subs[k] is not None:
                    weighted_sum += float(subs[k]) * w
                    weight_avail += w
            if weight_avail > 0:
                total_score = round(weighted_sum / weight_avail, 1)

        a["scorecard"] = {**subs, "total": total_score, "speed_state_raw": speed_raw, "rlvr_kv_ok": rlvr_ok}
        hid = str(a.get("hull_id") or "")
        if total_score is not None and (best_total is None or total_score > best_total[0]):
            best_total = (total_score, hid)

    # The language/AU pass gate: the leader must clear 2x the weighted seed floor over the runner-up
    # (paired item band when `lang_paired` is supplied — compare.lang_separation between the top two's run ids —
    # else the mean-gap check).
    floor_unseen = float(SEED_FLOOR["held-out bpb · hole-cards-unseen"]["gap"])
    floor_au = float(SEED_FLOOR["held-out bpb · hole-cards-au"]["gap"])
    min_sep = 2.0 * (LANG_SEP_WEIGHTS[0] * floor_unseen + LANG_SEP_WEIGHTS[1] * floor_au)  # ~0.0056 BPB
    ranked = sorted(
        [
            (float(a["lang_au_bpb"]), str(a.get("hull_id") or ""), str(a.get("run_id") or ""))
            for a in out
            if a.get("lang_au_bpb") is not None
        ]
    )
    lang_sep: dict[str, Any] | None = None
    separated = False
    if ranked:
        leader, runner_up = ranked[0][1], ranked[1][1] if len(ranked) > 1 else None
        leader_run, runner_run = ranked[0][2], ranked[1][2] if len(ranked) > 1 else None
        if (
            lang_paired is not None
            and runner_run
            and str(lang_paired.get("a") or "") == leader_run
            and str(lang_paired.get("b") or "") == runner_run
        ):
            lang_sep = {**lang_paired, "leader": leader, "runner_up": runner_up}
            lang_sep.setdefault("min_sep", round(min_sep, 4))
            separated = bool(lang_paired.get("separated"))
        elif runner_up is not None:
            gap = ranked[1][0] - ranked[0][0]
            separated = gap >= min_sep
            lang_sep = {
                "leader": leader,
                "runner_up": runner_up,
                "gap_bpb": round(gap, 4),
                "min_sep": round(min_sep, 4),
                "separated": separated,
                "verdict": "separated" if separated else "inside noise",
            }
        for a in out:
            a["bpb_separated"] = bool(separated and str(a.get("hull_id") or "") == leader)

    leader_id = best_total[1] if best_total is not None else (ranked[0][1] if ranked else None)
    # The crown is provisional while the language slot sits inside noise (two or more arms read, none separated).
    leader_provisional = bool(
        leader_id
        and len(ranked) > 1
        and not separated
    )
    return out, leader_id, leader_provisional, lang_sep
