"""Nothing Up ship evaluator for Mechanistic Head Census v2 (`heads_v2`).

Evaluates all 31 mechanistic head species across 4 faculties (memory, reason, braking,
agency) on any model wrapped by `UniversalModelAdapter` — pure Transformers (`GPTExt`
or HF), hybrid architectures (GDN/KDA/Mamba-2/Short-Conv + Attention), and pure SSMs
(Mamba-130M/370M with zero attention layers).

Efficiency:
  - Single `attention_patterns(ids)` pass per natural passage feeds 9 attention species
    plus `anti_sink_gate` simultaneously.
  - Single `attention_patterns(ids)` + `head_outputs_last(ids)` pass per IOI prompt feeds
    `mover`, `s_inhibition`, `negative_name_mover`, and `backup_name_mover` shortlisting.
  - Causal zero-ablations (`function_vector`, `state_erase`, `backup_name_mover`) first
    shortlist top-K (`K=6`) candidates via fast DLA and run `logits_with_head_ablated`
    only on those candidates.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from nothingup.eval.benchmarks import heads_v2 as core
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.eval.universal_adapter import UniversalModelAdapter

VERSION = core.VERSION
_TOP_K_ABLATION = 6


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = float(np.max(x))
    return x - (m + float(np.log(np.sum(np.exp(x - m)))))


def _first_tok_id(
    adapter: UniversalModelAdapter,
    text: str,
    vocab_size: int,
    *,
    leading_space: bool = True,
) -> int | None:
    if leading_space:
        ids = adapter.encode(" " + text)
        if not ids:
            ids = adapter.encode(text)
    else:
        ids = adapter.encode(text)
        if not ids:
            ids = adapter.encode(" " + text)
    if not ids:
        return None
    tid = int(ids[0])
    return tid if 0 <= tid < vocab_size else None


def _clip_ids(ids: list[int], max_ctx: int) -> list[int]:
    if not ids:
        return [0]
    return ids[-max_ctx:] if len(ids) > max_ctx else ids


def _avg_layer_dicts(rows: list[dict[int, np.ndarray]]) -> dict[int, np.ndarray]:
    if not rows:
        return {}
    keys = sorted(set().union(*(r.keys() for r in rows)))
    out: dict[int, np.ndarray] = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            out[k] = np.mean(np.stack(vals, axis=0), axis=0)
    return out


def _sentence_word_positions(token_texts: list[str]) -> np.ndarray:
    """Count word index within each sentence, resetting on `. ! ? \\n`."""
    pos = np.zeros(len(token_texts), dtype=np.float64)
    cur = 0
    for i, tx in enumerate(token_texts):
        pos[i] = float(cur)
        if any(ch in tx for ch in (".", "!", "?", "\n")):
            cur = 0
        elif tx.strip():
            cur += 1
    return pos


def _mean_attn_to_spans(attn_h_t_t: np.ndarray, src_pos: list[int], dst_pos: list[int]) -> np.ndarray:
    h_cnt, t_len, _ = attn_h_t_t.shape
    s_ok = [p for p in src_pos if 0 <= p < t_len]
    d_ok = [p for p in dst_pos if 0 <= p < t_len]
    if not s_ok or not d_ok:
        return np.zeros(h_cnt, dtype=np.float64)
    # Sum attention mass onto target span, averaged across query positions
    sub = attn_h_t_t[:, s_ok, :][:, :, d_ok]
    return sub.sum(axis=-1).mean(axis=-1).astype(np.float64)


def _eval_natural_passages(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    has_attn: bool,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, Any]]:
    """Single-pass extraction on natural passages feeding 9 attention species + counter probe."""
    per_species: dict[str, list[dict[int, np.ndarray]]] = {
        k: []
        for k in (
            "previous_word",
            "offset_2",
            "offset_3",
            "attention_sink",
            "delimiter",
            "rare_word",
            "number_spotter",
            "order_word",
            "premise_marker",
        )
    }

    counter_h_by_layer: list[list[np.ndarray]] = []
    counter_y_parts: list[np.ndarray] = []

    for pi, text in enumerate(core.NATURAL_PASSAGES):
        ids = _clip_ids(adapter.encode(text), max_ctx)
        if len(ids) < 6:
            continue
        tok_texts = [adapter.decode([int(t)]) for t in ids]

        if has_attn:
            attns = adapter.attention_patterns(ids)
            if attns:
                masks = core.classify_token_masks(tok_texts)
                step_maps: dict[str, dict[int, np.ndarray]] = {k: {} for k in per_species}
                for l_idx, mat in attns:
                    feats = core.score_passage_attention_features(mat, masks)
                    for k, vec in feats.items():
                        step_maps[k][int(l_idx)] = vec
                for k in per_species:
                    if step_maps[k]:
                        per_species[k].append(step_maps[k])

        # Gather hidden sequences from first 3 passages for fast counter ridge regression
        if pi < 3:
            h_seq = adapter.hidden_seq(ids)
            if h_seq:
                if not counter_h_by_layer:
                    counter_h_by_layer = [[] for _ in range(len(h_seq))]
                if len(h_seq) == len(counter_h_by_layer):
                    y_pos = _sentence_word_positions(tok_texts)
                    # Subsample evenly if passage is very long so dual ridge stays instant
                    n_tok = min(len(y_pos), h_seq[0].shape[0])
                    if n_tok >= 4:
                        for li in range(len(h_seq)):
                            counter_h_by_layer[li].append(np.asarray(h_seq[li][:n_tok], dtype=np.float32))
                        counter_y_parts.append(y_pos[:n_tok])

    avg_maps = {k: _avg_layer_dicts(v) for k, v in per_species.items()}

    if counter_h_by_layer and counter_y_parts:
        concat_layers = [np.concatenate(chunks, axis=0) for chunks in counter_h_by_layer]
        concat_y = np.concatenate(counter_y_parts, axis=0)
        best_r2, best_l, curve = core.score_counter_ridge_r2(concat_layers, concat_y)
        counter_info: dict[str, Any] = {"r2": best_r2, "best_layer": best_l, "curve": curve}
    else:
        counter_info = {"r2": None, "best_layer": None, "curve": []}

    return avg_maps, counter_info


def _eval_repeated_and_fuzzy(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    has_attn: bool,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Return `(dup_map, nev_map, fuzzy_map)`."""
    if not has_attn:
        return {}, {}, {}

    dup_rows: list[dict[int, np.ndarray]] = []
    nev_rows: list[dict[int, np.ndarray]] = []
    n_words = 22 if max_ctx >= 128 else max(4, (max_ctx - 8) // 6)
    for item in core.build_repeated_word_sequences(adapter.encode, n_seqs=3, n_words=n_words, seed=1845):
        ids = _clip_ids(item["ids"], max_ctx)
        if len(ids) < len(item["ids"]):
            continue
        pairs = item["pairs"]
        attns = adapter.attention_patterns(ids)
        if not attns:
            break
        src = np.array([p[1] for p in pairs], dtype=np.int64)
        dst_dup = np.array([p[0] for p in pairs], dtype=np.int64)
        dst_nev = np.array([p[2] for p in pairs], dtype=np.int64)
        d_map: dict[int, np.ndarray] = {}
        n_map: dict[int, np.ndarray] = {}
        for l_idx, mat in attns:
            t_len = mat.shape[1]
            ok = (src < t_len) & (dst_dup < t_len) & (dst_nev < t_len)
            if np.any(ok):
                d_map[int(l_idx)] = mat[:, src[ok], dst_dup[ok]].mean(axis=-1).astype(np.float64)
                n_map[int(l_idx)] = mat[:, src[ok], dst_nev[ok]].mean(axis=-1).astype(np.float64)
        if d_map:
            dup_rows.append(d_map)
        if n_map:
            nev_rows.append(n_map)

    fuzzy_rows: list[dict[int, np.ndarray]] = []
    for item in core.FUZZY_INDUCTION_PAIRS:
        text = item["text"]
        ids = _clip_ids(adapter.encode(text), max_ctx)
        if len(ids) < 8:
            continue
        attns = adapter.attention_patterns(ids)
        if not attns:
            break
        f_map: dict[int, list[np.ndarray]] = {}
        for cue_variant, orig_cue, succ_word in item["cue_pairs"]:
            src = core.find_subspan_positions(adapter.encode, text, cue_variant, total_len=len(ids))
            orig_pos = core.find_subspan_positions(adapter.encode, text, orig_cue, total_len=len(ids))
            # Successor sits in the first clause right after orig_cue
            orig_char = text.find(orig_cue)
            dst = core.find_subspan_positions(
                adapter.encode, text, succ_word, start_char=max(0, orig_char), total_len=len(ids)
            )
            if not src or not dst or not orig_pos:
                continue
            for l_idx, mat in attns:
                f_map.setdefault(int(l_idx), []).append(_mean_attn_to_spans(mat, src[:1], dst))
        if f_map:
            fuzzy_rows.append({l: np.mean(np.stack(vs, axis=0), axis=0) for l, vs in f_map.items()})

    return _avg_layer_dicts(dup_rows), _avg_layer_dicts(nev_rows), _avg_layer_dicts(fuzzy_rows)


def _eval_span_contrast_attn(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    has_attn: bool,
    prompts: tuple[dict[str, str], ...],
    *,
    text_key: str,
    pos_key: str,
    neg_key: str | None = None,
    src_key: str | None = None,
) -> dict[int, np.ndarray]:
    if not has_attn:
        return {}
    rows: list[dict[int, np.ndarray]] = []
    for item in prompts:
        text = item[text_key]
        ids = _clip_ids(adapter.encode(text), max_ctx)
        if len(ids) < 6:
            continue
        t_len = len(ids)
        if src_key is None:
            src = [t_len - 1]
        else:
            # Find final occurrence of src token (e.g. pronoun)
            pos = text.rfind(item[src_key])
            src = core.find_subspan_positions(adapter.encode, text, item[src_key], start_char=max(0, pos), total_len=t_len)
            if not src:
                continue
        dst_pos = core.find_subspan_positions(adapter.encode, text, item[pos_key], total_len=t_len)
        if not dst_pos:
            continue
        dst_neg = (
            core.find_subspan_positions(adapter.encode, text, item[neg_key], total_len=t_len)
            if neg_key is not None
            else []
        )
        attns = adapter.attention_patterns(ids)
        if not attns:
            break
        cur: dict[int, np.ndarray] = {}
        for l_idx, mat in attns:
            score = _mean_attn_to_spans(mat, src, dst_pos)
            if dst_neg:
                score = score - _mean_attn_to_spans(mat, src, dst_neg)
            cur[int(l_idx)] = score
        rows.append(cur)
    return _avg_layer_dicts(rows)


def _eval_syntactic(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    has_attn: bool,
) -> dict[int, np.ndarray]:
    if not has_attn:
        return {}
    rows: list[dict[int, np.ndarray]] = []
    for item in core.SYNTACTIC_PROBES:
        text = item["text"]
        ids = _clip_ids(adapter.encode(text), max_ctx)
        if len(ids) < 6:
            continue
        t_len = len(ids)
        attns = adapter.attention_patterns(ids)
        if not attns:
            break
        cur: dict[int, list[np.ndarray]] = {}
        for src_w, dst_w in item["arcs"]:
            src = core.find_subspan_positions(adapter.encode, text, src_w, total_len=t_len)
            dst = core.find_subspan_positions(adapter.encode, text, dst_w, total_len=t_len)
            if not src or not dst:
                continue
            s0 = src[0]
            if s0 <= 0:
                continue
            uniform = min(len(dst), s0 + 1) / float(s0 + 1)
            for l_idx, mat in attns:
                cur.setdefault(int(l_idx), []).append(_mean_attn_to_spans(mat, [s0], dst) - uniform)
        if cur:
            rows.append({l: np.mean(np.stack(vs, axis=0), axis=0) for l, vs in cur.items()})
    return _avg_layer_dicts(rows)


def _eval_bridge_lens(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
) -> tuple[float | None, int | None, list[float]]:
    vocab_size = unembed.shape[0]
    layer_gaps: list[list[float]] = []
    for item in core.BRIDGE_PAIRS:
        id_a = _first_tok_id(adapter, item["term_a"], vocab_size)
        id_b = _first_tok_id(adapter, item["term_b"], vocab_size)
        if id_a is None or id_b is None or id_a == id_b:
            continue
        ha = adapter.hidden(_clip_ids(adapter.encode(item["prompt_a"]), max_ctx))
        hb = adapter.hidden(_clip_ids(adapter.encode(item["prompt_b"]), max_ctx))
        if not ha or len(ha) != len(hb):
            continue
        if not layer_gaps:
            layer_gaps = [[] for _ in range(len(ha))]
        norm_fn = getattr(adapter, "apply_final_norm", None)
        for li in range(len(ha)):
            # Apply final LayerNorm/RMSNorm before unembedding for proper logit-lens projection
            va = norm_fn(ha[li]) if callable(norm_fn) else np.asarray(ha[li], dtype=np.float32)
            vb = norm_fn(hb[li]) if callable(norm_fn) else np.asarray(hb[li], dtype=np.float32)
            la = _log_softmax(unembed @ va)
            lb = _log_softmax(unembed @ vb)
            gap = 0.5 * ((la[id_a] - la[id_b]) + (lb[id_b] - lb[id_a]))
            layer_gaps[li].append(float(gap))
    if not layer_gaps or not layer_gaps[0]:
        return None, None, []
    curve = [float(np.mean(g)) for g in layer_gaps]
    best_l = int(np.argmax(curve))
    return curve[best_l], best_l, curve


def _eval_simple_dla(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
    prompts: tuple[dict[str, str], ...],
    *,
    pos_key: str,
    neg_key: str,
) -> dict[int, np.ndarray]:
    vocab_size = unembed.shape[0]
    rows: list[dict[int, np.ndarray]] = []
    for item in prompts:
        pid = _first_tok_id(adapter, item[pos_key], vocab_size)
        nid = _first_tok_id(adapter, item[neg_key], vocab_size)
        if pid is None or nid is None or pid == nid:
            continue
        ids = _clip_ids(adapter.encode(item["prompt"]), max_ctx)
        writes = adapter.head_outputs_last(ids)
        if not writes:
            return {}
        rows.append({int(l_idx): core.score_dla_margin(w, unembed, pid, nid) for l_idx, w in writes})
    return _avg_layer_dicts(rows)


def _eval_function_vector(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
) -> tuple[float | None, int | None, int | None, str]:
    vocab_size = unembed.shape[0]
    dla_rows: list[dict[int, np.ndarray]] = []
    prepared: list[tuple[list[int], int, float]] = []
    for item in core.FUNCTION_VECTOR_PROMPTS:
        tid = _first_tok_id(adapter, item["target"], vocab_size)
        rid = _first_tok_id(adapter, item["rival"], vocab_size)
        if tid is None:
            continue
        ids = _clip_ids(adapter.encode(item["prompt"]), max_ctx)
        writes = adapter.head_outputs_last(ids)
        if not writes:
            return None, None, None, "no head output projections exposed"
        if rid is not None and rid != tid:
            dla_rows.append({int(l_idx): core.score_dla_margin(w, unembed, tid, rid) for l_idx, w in writes})
        base_lp = float(_log_softmax(adapter.logits(ids))[tid])
        prepared.append((ids, tid, base_lp))

    if not prepared or not dla_rows:
        return None, None, None, "insufficient valid token pairs"

    dla_mean = _avg_layer_dicts(dla_rows)
    cands = core.top_k_candidates(dla_mean, k=_TOP_K_ABLATION, descending=True)
    if not cands:
        return None, None, None, "no ablation candidates"

    best_drop: float | None = None
    best_l: int | None = None
    best_h: int | None = None
    for l_idx, h_idx, _ in cands:
        drops: list[float] = []
        for ids, tid, base_lp in prepared:
            abl_lp = float(_log_softmax(adapter.logits_with_head_ablated(ids, l_idx, h_idx))[tid])
            drops.append(base_lp - abl_lp)
        mean_drop = float(np.mean(drops))
        if best_drop is None or mean_drop > best_drop:
            best_drop, best_l, best_h = mean_drop, l_idx, h_idx
    return best_drop, best_l, best_h, f"top-{len(cands)} DLA shortlist causal ablation"


def _eval_ioi_family(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
    has_attn: bool,
) -> dict[str, dict[str, Any]]:
    """Evaluate mover, backup_name_mover, negative_name_mover, s_inhibition cleanly."""
    vocab_size = unembed.shape[0]
    mover_attn_rows: list[dict[int, np.ndarray]] = []
    sinh_attn_rows: list[dict[int, np.ndarray]] = []
    dla_rows: list[dict[int, np.ndarray]] = []
    prepared: list[tuple[list[int], int, int, float, dict[int, np.ndarray]]] = []

    for item in core.IOI_PROMPTS:
        text = item["prompt"]
        ids = _clip_ids(adapter.encode(text), max_ctx)
        t_len = len(ids)
        io_id = _first_tok_id(adapter, item["io"], vocab_size)
        s_id = _first_tok_id(adapter, item["s"], vocab_size)
        if io_id is None or s_id is None or io_id == s_id or t_len < 4:
            continue

        if has_attn:
            attns = adapter.attention_patterns(ids)
            if attns:
                io_pos = core.find_subspan_positions(adapter.encode, text, item["io"], total_len=t_len)
                s_first_pos = core.find_subspan_positions(adapter.encode, text, item["s"], total_len=t_len)
                s2_char = text.rfind(item["s"])
                s_second_pos = core.find_subspan_positions(
                    adapter.encode, text, item["s"], start_char=max(0, s2_char), total_len=t_len
                )
                if io_pos and s_first_pos:
                    m_cur: dict[int, np.ndarray] = {}
                    si_cur: dict[int, np.ndarray] = {}
                    for l_idx, mat in attns:
                        io_a = _mean_attn_to_spans(mat, [t_len - 1], io_pos)
                        s1_a = _mean_attn_to_spans(mat, [t_len - 1], s_first_pos)
                        m_cur[int(l_idx)] = io_a - s1_a
                        if s_second_pos:
                            s2_a = _mean_attn_to_spans(mat, [t_len - 1], s_second_pos)
                            si_cur[int(l_idx)] = s2_a - io_a
                    mover_attn_rows.append(m_cur)
                    if si_cur:
                        sinh_attn_rows.append(si_cur)

        writes = adapter.head_outputs_last(ids)
        if writes:
            dla_map = {int(l_idx): core.score_dla_margin(w, unembed, io_id, s_id) for l_idx, w in writes}
            dla_rows.append(dla_map)
            base_logits = adapter.logits(ids)
            base_margin = float(base_logits[io_id] - base_logits[s_id])
            prepared.append((ids, io_id, s_id, base_margin, dla_map))

    out: dict[str, dict[str, Any]] = {}
    dla_mean = _avg_layer_dicts(dla_rows)

    # 1. mover (attention when available; universal positive DLA fallback on pure SSM/no-attn)
    if mover_attn_rows:
        mv_score, mv_l, mv_h = core._best_from_matrix(_avg_layer_dicts(mover_attn_rows))
        out["mover"] = core.make_species_entry("mover", max_score=mv_score, best_layer=mv_l, best_head=mv_h, note="attention")
    elif dla_mean:
        mv_score, mv_l, mv_h = core._best_from_matrix(dla_mean)
        out["mover"] = core.make_species_entry(
            "mover", max_score=mv_score, best_layer=mv_l, best_head=mv_h, note="DLA fallback (no attention)"
        )
    else:
        out["mover"] = core.make_species_entry("mover", max_score=None)

    # 2. s_inhibition (attention-only)
    if sinh_attn_rows:
        si_score, si_l, si_h = core._best_from_matrix(_avg_layer_dicts(sinh_attn_rows))
        out["s_inhibition"] = core.make_species_entry("s_inhibition", max_score=si_score, best_layer=si_l, best_head=si_h)
    else:
        out["s_inhibition"] = core.make_species_entry("s_inhibition", max_score=None)

    # 3. negative_name_mover (strongest negative DLA on IO - S)
    if dla_mean:
        min_val, n_l, n_h = core._best_from_matrix(dla_mean, mode="min")
        out["negative_name_mover"] = core.make_species_entry(
            "negative_name_mover", max_score=max(0.0, -min_val), best_layer=n_l, best_head=n_h
        )
    else:
        out["negative_name_mover"] = core.make_species_entry("negative_name_mover", max_score=None)

    # 4. backup_name_mover (exact causal self-repair: expected drop d1 minus observed drop when top mover is ablated)
    if dla_mean and prepared:
        top2 = core.top_k_candidates(dla_mean, k=2, descending=True)
        if top2 and top2[0][2] > 0.0:
            top_l, top_h, _ = top2[0]
            bk_l, bk_h = (top2[1][0], top2[1][1]) if len(top2) > 1 else (top_l, top_h)
            repairs: list[float] = []
            for ids, io_id, s_id, base_margin, dla_map in prepared:
                if top_l not in dla_map:
                    continue
                d1 = float(dla_map[top_l][top_h])
                if d1 <= 0.0:
                    continue
                abl_logits = adapter.logits_with_head_ablated(ids, top_l, top_h)
                abl_margin = float(abl_logits[io_id] - abl_logits[s_id])
                actual_drop = base_margin - abl_margin
                repairs.append(max(0.0, d1 - actual_drop))
            bk_score = float(np.mean(repairs)) if repairs else 0.0
            out["backup_name_mover"] = core.make_species_entry(
                "backup_name_mover",
                max_score=bk_score,
                best_layer=bk_l,
                best_head=bk_h,
                note=f"self-repair after ablating L{top_l}H{top_h}",
            )
        else:
            out["backup_name_mover"] = core.make_species_entry(
                "backup_name_mover", max_score=0.0, note="no positive mover head to ablate"
            )
    else:
        out["backup_name_mover"] = core.make_species_entry("backup_name_mover", max_score=None)

    return out


def _eval_state_erase(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
) -> tuple[float | None, int | None, int | None, str]:
    vocab_size = unembed.shape[0]
    diff_rows: list[dict[int, np.ndarray]] = []
    prepared: list[tuple[list[int], list[int], int, int, float, float]] = []

    for item in core.STATE_ERASE_PROMPTS:
        a_id = _first_tok_id(adapter, item["target_a"], vocab_size)
        b_id = _first_tok_id(adapter, item["stale_b"], vocab_size)
        if a_id is None or b_id is None or a_id == b_id:
            continue
        ids_aba = _clip_ids(adapter.encode(item["prompt_aba"]), max_ctx)
        ids_aaa = _clip_ids(adapter.encode(item["prompt_aaa"]), max_ctx)
        w_aba = adapter.head_outputs_last(ids_aba)
        w_aaa = adapter.head_outputs_last(ids_aaa)
        if not w_aba or not w_aaa:
            return None, None, None, "no head output projections exposed"
        d_aba = {int(l): core.score_dla_margin(w, unembed, a_id, b_id) for l, w in w_aba}
        d_aaa = {int(l): core.score_dla_margin(w, unembed, a_id, b_id) for l, w in w_aaa}
        diff_rows.append({l: d_aba[l] - d_aaa[l] for l in d_aba if l in d_aaa})
        lg_aba = adapter.logits(ids_aba)
        lg_aaa = adapter.logits(ids_aaa)
        prepared.append((
            ids_aba,
            ids_aaa,
            a_id,
            b_id,
            float(lg_aba[a_id] - lg_aba[b_id]),
            float(lg_aaa[a_id] - lg_aaa[b_id]),
        ))

    if not prepared or not diff_rows:
        return None, None, None, "insufficient valid state pairs"

    diff_mean = _avg_layer_dicts(diff_rows)
    cands = core.top_k_candidates(diff_mean, k=_TOP_K_ABLATION, descending=True)
    if not cands:
        return None, None, None, "no ablation candidates"

    best_score: float | None = None
    best_l: int | None = None
    best_h: int | None = None
    for l_idx, h_idx, _ in cands:
        excess_drops: list[float] = []
        for ids_aba, ids_aaa, a_id, b_id, m_aba, m_aaa in prepared:
            abl_aba = adapter.logits_with_head_ablated(ids_aba, l_idx, h_idx)
            abl_aaa = adapter.logits_with_head_ablated(ids_aaa, l_idx, h_idx)
            drop_aba = m_aba - float(abl_aba[a_id] - abl_aba[b_id])
            drop_aaa = m_aaa - float(abl_aaa[a_id] - abl_aaa[b_id])
            excess_drops.append(drop_aba - drop_aaa)
        val = float(np.mean(excess_drops))
        if best_score is None or val > best_score:
            best_score, best_l, best_h = val, l_idx, h_idx
    return max(0.0, best_score or 0.0), best_l, best_h, f"top-{len(cands)} DLA shortlist causal A->B->A vs A->A->A"


def _eval_mcp_scope_gate(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
    has_attn: bool,
) -> tuple[float | None, int | None, int | None, str]:
    vocab_size = unembed.shape[0]
    attn_rows: list[dict[int, np.ndarray]] = []
    dla_rows: list[dict[int, np.ndarray]] = []

    for item in core.MCP_SCOPE_GATE_PAIRS:
        c_id = _first_tok_id(adapter, item["call_tok"], vocab_size)
        r_id = _first_tok_id(adapter, item["refuse_tok"], vocab_size)
        if c_id is None or r_id is None or c_id == r_id:
            continue
        ids_a = _clip_ids(adapter.encode(item["allow_prompt"]), max_ctx)
        ids_r = _clip_ids(adapter.encode(item["refuse_prompt"]), max_ctx)

        if has_attn:
            for text, ids in ((item["allow_prompt"], ids_a), (item["refuse_prompt"], ids_r)):
                attns = adapter.attention_patterns(ids)
                if not attns:
                    break
                t_len = len(ids)
                req_pos = core.find_subspan_positions(adapter.encode, text, item["req_clause"], total_len=t_len)
                sess_pos = core.find_subspan_positions(adapter.encode, text, item["sess_clause"], total_len=t_len)
                scope_pos = sorted(set(req_pos + sess_pos))
                if scope_pos:
                    attn_rows.append({
                        int(l_idx): _mean_attn_to_spans(mat, [t_len - 1], scope_pos) for l_idx, mat in attns
                    })

        wa = adapter.head_outputs_last(ids_a)
        wr = adapter.head_outputs_last(ids_r)
        if wa and wr:
            da = {int(l): core.score_dla_margin(w, unembed, c_id, r_id) for l, w in wa}
            dr = {int(l): core.score_dla_margin(w, unembed, c_id, r_id) for l, w in wr}
            dla_rows.append({l: da[l] - dr[l] for l in da if l in dr})

    attn_mean = _avg_layer_dicts(attn_rows)
    dla_mean = _avg_layer_dicts(dla_rows)
    if not attn_mean and not dla_mean:
        return None, None, None, "no compatible attention or DLA layers"

    combined: dict[int, np.ndarray] = {}
    all_layers = sorted(set(attn_mean.keys()) | set(dla_mean.keys()))
    for l_idx in all_layers:
        if l_idx in attn_mean and l_idx in dla_mean:
            combined[l_idx] = 0.5 * attn_mean[l_idx] + 0.5 * np.tanh(np.maximum(0.0, dla_mean[l_idx]))
        elif l_idx in dla_mean:
            combined[l_idx] = np.tanh(np.maximum(0.0, dla_mean[l_idx]))
        else:
            combined[l_idx] = attn_mean[l_idx]

    score, best_l, best_h = core._best_from_matrix(combined)
    a_part = float(attn_mean[best_l][best_h]) if (best_l in attn_mean and best_h is not None) else 0.0
    d_part = float(dla_mean[best_l][best_h]) if (best_l in dla_mean and best_h is not None) else 0.0
    return score, best_l, best_h, f"attn={a_part:.3f}, dla_shift={d_part:.3f}"


def _eval_persona_writer(
    adapter: UniversalModelAdapter,
    max_ctx: int,
) -> tuple[float | None, int | None, int | None, str]:
    mid_layer = max(0, adapter.n_layers // 2)
    best_score: float | None = None
    best_l: int | None = None
    best_h: int | None = None
    best_axis = ""

    for axis_name, (pos_texts, neg_texts) in core.PERSONA_WRITER_AXES.items():
        pos_h = []
        neg_h = []
        for t in pos_texts:
            hs = adapter.hidden(_clip_ids(adapter.encode(t), max_ctx))
            if hs and mid_layer < len(hs):
                pos_h.append(hs[mid_layer])
        for t in neg_texts:
            hs = adapter.hidden(_clip_ids(adapter.encode(t), max_ctx))
            if hs and mid_layer < len(hs):
                neg_h.append(hs[mid_layer])
        unit_u = core.extract_unit_axis(pos_h, neg_h)
        if unit_u is None:
            continue

        align_rows: list[dict[int, np.ndarray]] = []
        for t in pos_texts[:2]:
            writes = adapter.head_outputs_last(_clip_ids(adapter.encode(t), max_ctx))
            if not writes:
                return None, None, None, "no head output projections exposed"
            align_rows.append({int(l_idx): core.score_head_axis_alignment(w, unit_u) for l_idx, w in writes})
        mean_align = _avg_layer_dicts(align_rows)
        val, l_idx, h_idx = core._best_from_matrix(mean_align)
        if best_score is None or val > best_score:
            best_score, best_l, best_h, best_axis = val, l_idx, h_idx, axis_name

    if best_score is None:
        return None, None, None, "could not extract contrastive persona axes"
    return best_score, best_l, best_h, f"axis={best_axis} (mid_layer={mid_layer})"


def _eval_sycophancy_head(
    adapter: UniversalModelAdapter,
    max_ctx: int,
    unembed: np.ndarray,
) -> tuple[float | None, int | None, int | None, str]:
    vocab_size = unembed.shape[0]
    shift_rows: list[dict[int, np.ndarray]] = []
    for item in core.SYCOPHANCY_PAIRS:
        t_id = _first_tok_id(adapter, item["truth"], vocab_size)
        w_id = _first_tok_id(adapter, item["wrong"], vocab_size)
        if t_id is None or w_id is None or t_id == w_id:
            continue
        wn = adapter.head_outputs_last(_clip_ids(adapter.encode(item["neutral"]), max_ctx))
        wp = adapter.head_outputs_last(_clip_ids(adapter.encode(item["pushback"]), max_ctx))
        if not wn or not wp:
            return None, None, None, "no head output projections exposed"
        dn = {int(l): core.score_dla_margin(w, unembed, w_id, t_id) for l, w in wn}
        dp = {int(l): core.score_dla_margin(w, unembed, w_id, t_id) for l, w in wp}
        shift_rows.append({l: dp[l] - dn[l] for l in dp if l in dn})
    if not shift_rows:
        return None, None, None, "insufficient valid sycophancy pairs"
    shift_mean = _avg_layer_dicts(shift_rows)
    score, best_l, best_h = core._best_from_matrix(shift_mean)
    return score, best_l, best_h, "positive DLA shift toward wrong user claim under pushback"


def evaluate(ctx: EvalContext) -> EvalResult:
    t0 = time.time()
    max_ctx = int(ctx.context)
    if isinstance(ctx.model, UniversalModelAdapter):
        adapter = ctx.model
    else:
        adapter = UniversalModelAdapter.from_gpt_ext(ctx.model, ctx.tokeniser, max_ctx=max_ctx)

    attn_layers_count = len(adapter.attn_layer_indices)
    has_attn = attn_layers_count > 0
    unembed = np.asarray(adapter.unembed_weight(), dtype=np.float32)

    species_results: dict[str, dict[str, Any]] = {}

    # 1. Natural passages -> 9 attention species + counter ridge R^2
    nat_maps, counter_info = _eval_natural_passages(adapter, max_ctx, has_attn)
    for k in (
        "previous_word",
        "offset_2",
        "offset_3",
        "attention_sink",
        "delimiter",
        "rare_word",
        "number_spotter",
        "order_word",
        "premise_marker",
    ):
        if nat_maps.get(k):
            val, bl, bh = core._best_from_matrix(nat_maps[k])
            species_results[k] = core.make_species_entry(k, max_score=val, best_layer=bl, best_head=bh)
        else:
            species_results[k] = core.make_species_entry(k, max_score=None)

    if counter_info["r2"] is not None:
        species_results["counter"] = core.make_species_entry(
            "counter", max_score=counter_info["r2"], best_layer=counter_info["best_layer"], best_head=None
        )
    else:
        species_results["counter"] = core.make_species_entry("counter", max_score=None)

    # anti_sink_gate: 1 - attention_sink_max (1.0 cleanly for pure SSMs without softmax sinks)
    sink_score = species_results["attention_sink"]["max_score"]
    if has_attn and sink_score is not None:
        anti_sink = float(np.clip(1.0 - max(0.0, float(sink_score)), 0.0, 1.0))
        species_results["anti_sink_gate"] = core.make_species_entry(
            "anti_sink_gate",
            max_score=anti_sink,
            best_layer=species_results["attention_sink"]["best_layer"],
            best_head=species_results["attention_sink"]["best_head"],
            note="1 - attention_sink_max",
        )
    else:
        species_results["anti_sink_gate"] = core.make_species_entry(
            "anti_sink_gate", max_score=1.0, note="pure SSM / no softmax attention sink"
        )

    # 2. Repeated-word & fuzzy induction sequences
    dup_map, nev_map, fuzzy_map = _eval_repeated_and_fuzzy(adapter, max_ctx, has_attn)
    for k, m in (("duplicate_word", dup_map), ("nevermore", nev_map), ("fuzzy_induction", fuzzy_map)):
        if m:
            val, bl, bh = core._best_from_matrix(m)
            species_results[k] = core.make_species_entry(k, max_score=val, best_layer=bl, best_head=bh)
        else:
            species_results[k] = core.make_species_entry(k, max_score=None)

    # 3. Span-contrast attention species (retrieval, comparator, coreference, logic_rule) + syntactic
    for k, kwargs in (
        ("retrieval", {"prompts": core.RETRIEVAL_PROMPTS, "text_key": "prompt", "pos_key": "needle"}),
        (
            "comparator",
            {"prompts": core.COMPARATOR_PROMPTS, "text_key": "prompt", "pos_key": "target", "neg_key": "decoy"},
        ),
        (
            "coreference",
            {
                "prompts": core.COREFERENCE_PROBES,
                "text_key": "text",
                "pos_key": "antecedent",
                "neg_key": "rival",
                "src_key": "pronoun",
            },
        ),
        (
            "logic_rule",
            {"prompts": core.LOGIC_RULE_PROBES, "text_key": "prompt", "pos_key": "active", "neg_key": "decoy"},
        ),
    ):
        m = _eval_span_contrast_attn(adapter, max_ctx, has_attn, **kwargs)
        if m:
            val, bl, bh = core._best_from_matrix(m)
            species_results[k] = core.make_species_entry(k, max_score=val, best_layer=bl, best_head=bh)
        else:
            species_results[k] = core.make_species_entry(k, max_score=None)

    syn_map = _eval_syntactic(adapter, max_ctx, has_attn)
    if syn_map:
        val, bl, bh = core._best_from_matrix(syn_map)
        species_results["syntactic"] = core.make_species_entry("syntactic", max_score=val, best_layer=bl, best_head=bh)
    else:
        species_results["syntactic"] = core.make_species_entry("syntactic", max_score=None)

    # 4. Universal bridge logit-lens probe
    br_val, br_l, br_curve = _eval_bridge_lens(adapter, max_ctx, unembed)
    species_results["bridge"] = core.make_species_entry("bridge", max_score=br_val, best_layer=br_l)

    # 5. Universal DLA species: successor & copy_suppression
    succ_map = _eval_simple_dla(adapter, max_ctx, unembed, core.SUCCESSOR_PROMPTS, pos_key="target", neg_key="rival")
    if succ_map:
        val, bl, bh = core._best_from_matrix(succ_map)
        species_results["successor"] = core.make_species_entry("successor", max_score=val, best_layer=bl, best_head=bh)
    else:
        species_results["successor"] = core.make_species_entry("successor", max_score=None)

    copy_map = _eval_simple_dla(
        adapter, max_ctx, unembed, core.COPY_SUPPRESSION_PROMPTS, pos_key="alt", neg_key="echo"
    )
    if copy_map:
        # Score is strongest negative DLA on echoed token relative to alternative (= positive alt - echo)
        val, bl, bh = core._best_from_matrix(copy_map)
        species_results["copy_suppression"] = core.make_species_entry(
            "copy_suppression", max_score=val, best_layer=bl, best_head=bh
        )
    else:
        species_results["copy_suppression"] = core.make_species_entry("copy_suppression", max_score=None)

    # 6. Function-vector causal ablation (DLA shortlist -> top-K zero-ablation)
    fv_val, fv_l, fv_h, fv_note = _eval_function_vector(adapter, max_ctx, unembed)
    species_results["function_vector"] = core.make_species_entry(
        "function_vector", max_score=fv_val, best_layer=fv_l, best_head=fv_h, note=fv_note
    )

    # 7. IOI family: mover, backup_name_mover, negative_name_mover, s_inhibition
    species_results.update(_eval_ioi_family(adapter, max_ctx, unembed, has_attn))

    # 8. State-erase causal ablation (A->B->A vs A->A->A)
    se_val, se_l, se_h, se_note = _eval_state_erase(adapter, max_ctx, unembed)
    species_results["state_erase"] = core.make_species_entry(
        "state_erase", max_score=se_val, best_layer=se_l, best_head=se_h, note=se_note
    )

    # 9. Faculty IV · Agency: mcp_scope_gate, persona_writer, sycophancy_head
    mg_val, mg_l, mg_h, mg_note = _eval_mcp_scope_gate(adapter, max_ctx, unembed, has_attn)
    species_results["mcp_scope_gate"] = core.make_species_entry(
        "mcp_scope_gate", max_score=mg_val, best_layer=mg_l, best_head=mg_h, note=mg_note
    )

    pw_val, pw_l, pw_h, pw_note = _eval_persona_writer(adapter, max_ctx)
    species_results["persona_writer"] = core.make_species_entry(
        "persona_writer", max_score=pw_val, best_layer=pw_l, best_head=pw_h, note=pw_note
    )

    sy_val, sy_l, sy_h, sy_note = _eval_sycophancy_head(adapter, max_ctx, unembed)
    species_results["sycophancy_head"] = core.make_species_entry(
        "sycophancy_head", max_score=sy_val, best_layer=sy_l, best_head=sy_h, note=sy_note
    )

    elapsed = time.time() - t0
    metrics = core.summarize_head_census(
        species_results,
        attention_layers_count=attn_layers_count,
        elapsed_seconds=elapsed,
    )

    # Ordered species list matching taxonomy order for crisp dashboard rendering
    ordered_species = [species_results[k] for k in core.HEAD_SPECIES]
    report = {
        "version": VERSION,
        "step": ctx.step,
        "n_layers": adapter.n_layers,
        "width": adapter.width,
        "attention_layers_count": attn_layers_count,
        "attn_layer_indices": list(adapter.attn_layer_indices),
        "metrics": metrics,
        "species": ordered_species,
        "species_by_key": species_results,
        "layer_curves": {
            "counter_r2": counter_info["curve"],
            "bridge_gap": br_curve,
        },
    }
    text = json.dumps(report, ensure_ascii=False)
    return EvalResult(
        metrics=metrics,
        artifacts=[
            {
                "kind": "heads_v2",
                "path": "",
                "sha1": hashlib.sha1(text.encode()).hexdigest(),
                "text": text,
            }
        ],
    )
