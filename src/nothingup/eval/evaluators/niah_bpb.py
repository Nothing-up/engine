"""Long-context exact recall with a control (version 4, 1 December 2026).

Does the ship use a fact it read `d` pieces back? A needle (a code, a sum, a date, a JSON field, a tool's reply) is
planted in neutral Australian civic prose, the ship is asked for it `d` pieces later in its taught turn
(`<question>Q<answer>`), and the answer's bits per byte are read. The same sequence is read again with the needle
swapped for one of the same kind carrying another value: the **control**. What the needle is worth is the control's
bits less the needle's. Without the control, a ship that recalls nothing and a ship that recalls everything both
read a decay ratio near 1.0 (version 1's fault).

- Needles are written by code from a seeded generator (`needles`), so no value can be guessed from the lessons: 32 at
  a mid-run reading by default, more with `limit`.
- Every sequence at a reading has the same length; only the needle's distance from the question changes (the lead
  before the needle takes up the slack), so depth is not confounded with length, and the reading runs in batches.

Metrics:
- `niah/gain_<d>`, `/se`: control bpb less needle bpb on the answer, at distance d (0 = no use of the needle)
- `niah/recall_<d>`: the share of needles whose every answer piece was the ship's top choice
- `niah/bpb_<d>`: the needle reading's own bpb
- `niah/gain`, `niah/recall`: over all depths
- `niah/retention`: gain at the deepest distance over gain at the shallowest, written only when the shallow gain is
  more than three standard errors above zero (a ship that recalls nothing has no retention to report)
- `niah/n`: needles read at each depth

Zero-shot length extrapolation (RoPE/NoPE hulls only — a learned position table cannot sail past its training
length): `extrap_depths` with one `extrap_context` (v3) or a list of contexts in `extrap_contexts` (v4), each scored
at its own sequence length, depths that cannot fit dropped per context:
- `niah/extrap/gain[_d]`, `/se`, `recall`, `bpb`: pooled over every extrapolation pass (and per depth, single context)
- `niah/extrap/<context>/gain[_d]`, `/recall`, `/bpb`, `/n`, `/length`: one pass, named by its sequence length (v4)
- `niah/zero_shot_extrap`: the pooled gain, for the scorecard's backward-compatible reader

The artifact `niah_items` holds a row a (needle, depth), which `thorp compare` pairs between runs.
"""

from __future__ import annotations

import json
import math
import random

import numpy as np

from nothingup.corpus import cleaning, turns
from nothingup.eval import eval_stats
from nothingup.eval.evaluators import EvalContext, EvalResult
from nothingup.kernel.models import ops

VERSION = 4  # 1 December: extrapolation at a list of contexts (extrap_contexts), each pass named by its length

DEFAULT_DEPTHS = (512, 2048, 3500)
DEFAULT_LIMIT = 32
SEED = 1127
HEADROOM = 192  # pieces kept for the needle, the question and the answer beyond the deepest distance
BATCH = 8

_HAYSTACK_PARAGRAPHS = (
    "Across the southern coastline, coastal weather stations log barometric pressure, sea-surface temperature, "
    "and swell period every three hours so harbour pilots can judge channel depth before low tide. "
    "Automated buoys anchored off Bass Strait transmit wind gusts and salinity figures back to Melbourne.",
    "In regional rail corridors, maintenance crews inspect ballast grading, sleeper fasteners, and level-crossing "
    "signalling before summer heatwaves begin. Track curvature and thermal rail expansion are recorded in seasonal "
    "engineering ledgers maintained by state transport authorities.",
    "Municipal water boards balance catchment inflows, evaporation losses, and agricultural irrigation allocations "
    "across the Murray-Darling basin. Weir operators adjust sluice gates gradually to protect riverbanks from "
    "sudden drawdown while maintaining town supply reserves.",
    "Botanical surveys in temperate eucalyptus forests track understorey recovery after cool-season prescribed "
    "burns. Ecologists count hollow-bearing trees, log canopy cover percentages, and map fungal diversity along "
    "permanent hundred-metre transects.",
    "Port logistics teams coordinate container crane shifts, tugboat berthing windows, and quarantine inspections "
    "for incoming bulk carriers. Manifests are audited against customs schedules well before the vessel enters "
    "the pilotage boundary.",
    "Regional libraries digitise nineteenth-century shipping gazettes, agricultural almanacs, and municipal rate "
    "books into searchable archives. Archivists verify page legibility, record provenance notes, and assign "
    "persistent catalogue identifiers to every folio.",
)

PLACES = ("Port Fairy", "Fremantle", "Broome", "Hobart Pier", "Bruny Ridge", "Warragamba", "Kalgoorlie", "Mildura",
          "Coffs Harbour", "Burnie", "Geraldton", "Mackay", "Bundaberg", "Albany", "Whyalla", "Tamworth", "Dubbo",
          "Katherine", "Esperance", "Port Hedland", "Gladstone", "Wagga Wagga", "Ballarat", "Launceston")  # fmt: skip
THINGS = ("bridge timber replacement", "turbine overhaul", "jetty resurfacing", "levee inspection",
          "signal box upgrade", "reservoir survey", "seawall repair", "depot rewiring")  # fmt: skip
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")  # fmt: skip
TOOLS = ("browser.lookup", "internet.search", "memory.read", "system.coordination.read")
KINDS = ("code", "number", "date", "json", "tool")


def _value(kind: str, r: random.Random) -> str:
    L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    if kind == "code":
        return f"{''.join(r.choice(L) for _ in range(4))}-{r.randint(1000, 9999)}"
    if kind == "number":
        return f"${r.randint(1_000_000, 9_999_999):,}"
    if kind == "date":
        return f"{r.randint(10, 28)} {r.choice(MONTHS)} {r.randint(2027, 2039)}"
    if kind == "json":
        return f"berth-{r.choice(L)}{r.choice(L)}-{r.randint(10, 99)}"
    return f"doc-{r.randint(1000, 9999)}"


def _text(kind: str, place: str, thing: str, tool: str, value: str) -> tuple[str, str, str]:
    """(the needle as planted, the question that asks for it, the natural answer stem before `value`)."""
    if kind == "code":
        return (f"Archive entry: the emergency radio beacon code for {place} Station is {value}.",
                f"What is the emergency radio beacon code for {place} Station?",
                f"The emergency radio beacon code for {place} Station is ")
    if kind == "number":
        return (f"Budget ledger: the {thing} allocation for {place} is {value}.",
                f"What is the {thing} allocation for {place}?",
                f"The {thing} allocation for {place} is ")
    if kind == "date":
        return (f"Committee minute: the {thing} at {place} is scheduled for {value}.",
                f"When is the {thing} at {place} scheduled?",
                f"The {thing} at {place} is scheduled for ")
    if kind == "json":
        return (f'Tool output: {{"station": "{place}", "berth": "{value}", "pilot_on_call": true}}.',
                f"According to the tool output, which berth is assigned at {place}?",
                f"The berth assigned at {place} is ")
    return (f'Tool response: {{"tool": "{tool}", "query": "{place} {thing}", "id": "{value}"}}.',
            f"What id did {tool} return for the {place} {thing} query?",
            f"The id returned by {tool} for the {place} {thing} query is ")


def needles(n: int, seed: int = SEED) -> list[dict]:
    """`n` needles, the kinds in turn, each with a control of the same kind carrying another value."""
    out = []
    for i in range(n):
        r = random.Random(seed * 1_000_003 + i)
        kind = KINDS[i % len(KINDS)]
        place, thing, tool = r.choice(PLACES), r.choice(THINGS), r.choice(TOOLS)
        value = _value(kind, r)
        other = _value(kind, r)
        while other == value:
            other = _value(kind, r)
        needle, question, answer_prefix = _text(kind, place, thing, tool, value)
        control, _, _ = _text(kind, place, thing, tool, other)
        out.append({"key": f"{kind}-{i + 1}", "kind": kind, "needle": needle, "control": control,
                    "question": question, "answer_prefix": answer_prefix, "answer": value})  # fmt: skip
    return out


def _haystack(tok, n_tokens: int, offset: int) -> list[int]:
    out: list[int] = []
    idx = offset
    while len(out) < n_tokens:
        out.extend(tok.encode(_HAYSTACK_PARAGRAPHS[idx % len(_HAYSTACK_PARAGRAPHS)] + "\n\n"))
        idx += 1
    return out[:n_tokens]


def _split_turn_ids(tok, prompt_and_stem: str, answer: str) -> tuple[list[int], list[int]]:
    """Encode `prompt_and_stem + answer` as one string so SentencePiece BPE never inserts a double leading space,
    slicing cleanly at the piece boundary where `answer` begins."""
    stem_trimmed = prompt_and_stem.rstrip(" ")
    prefix_ids = tok.encode(stem_trimmed)
    full_ids = tok.encode(prompt_and_stem + answer)
    if len(full_ids) > len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
        return prefix_ids, full_ids[len(prefix_ids) :]
    # Byte-level / mock tokenisers where trailing space is its own piece before `answer`
    ask_ids = tok.encode(prompt_and_stem)
    ans_ids = tok.encode(answer)
    return ask_ids, ans_ids


def sequence(tok, item: dict, planted: str, depth: int, total: int, clean: str, i: int) -> tuple[list[int], int] | None:
    """[eos] + lead + planted + `depth` pieces of haystack + the taught question/stem + the answer, `total` pieces long.
    Returns (pieces, where the answer starts), or None when it cannot fit."""
    needle_ids = tok.encode(planted + "\n\n")
    stem = str(item.get("answer_prefix") or "")
    prompt_and_stem = "\n" + turns.prompt("marks", item["question"], clean) + stem
    ask_ids, ans_ids = _split_turn_ids(tok, prompt_and_stem, item["answer"])
    lead_n = total - 1 - len(needle_ids) - depth - len(ask_ids) - len(ans_ids)
    if lead_n < 0 or not ans_ids:
        return None
    ids = [tok.eos_id, *_haystack(tok, lead_n, i), *needle_ids, *_haystack(tok, depth, i + 3), *ask_ids]
    return ids + ans_ids, len(ids)


def _supports_length_extrap(model) -> bool:
    """True when `model` has no fixed learned position table (`rope` or `nope`), allowing eval > train context."""
    if model is None:
        return False
    if getattr(model, "pos", None) is not None:
        return False
    return bool(getattr(model, "rotary", True))


def _extrap_passes(opts: dict, headroom: int) -> list[tuple[int, list[int]]]:
    """The zero-shot extrapolation passes as (context, depths) pairs, in context order.

    v4: `extrap_contexts` (a list) scores the same `extrap_depths` at every named length, dropping the depths that
    cannot fit (`depth + headroom <= context`). v3's single `extrap_context` keeps working, and a `depths` list is
    still the one `thorp eval --canonical` writes."""
    want = sorted({int(d) for d in (opts.get("extrap_depths") or []) if int(d) > 0})
    if not want:
        return []
    raw = opts.get("extrap_contexts")
    if isinstance(raw, (list, tuple)) and raw:
        out = []
        for c in raw:
            c = int(c)
            ds = [d for d in want if c - headroom >= d > 0]
            if ds:
                out.append((c, ds))
        return out
    c = int(opts.get("extrap_context") or 0)
    ds = [d for d in want if c - headroom >= d > 0]
    return [(c, ds)] if (c > 0 and ds) else []


def _score_depths(
    model,
    tok,
    items: list[dict],
    want_depths: list[int],
    max_ctx: int,
    headroom: int,
    clean: str,
) -> tuple[int, list[int], list[dict], dict[int, dict[str, list[float]]], int]:
    total = min(max_ctx, max(want_depths) + headroom)
    depths = sorted({min(d, total - headroom) for d in want_depths if total - headroom > 0})
    jobs = []
    for d in depths:
        for i, it in enumerate(items):
            pair = [sequence(tok, it, it[k], d, total, clean, i) for k in ("needle", "control")]
            if all(pair):
                jobs.append((d, it, pair))
    flat = [p for _, _, pair in jobs for p in pair]
    eff_batch = max(1, BATCH // max(1, total // 2048))
    reads: list[tuple[float, bool]] = []
    for s in range(0, len(flat), eff_batch):
        chunk = flat[s : s + eff_batch]
        arr = np.asarray([ids for ids, _ in chunk], dtype=np.int32)
        ce, top = ops.token_ce_top(model, arr[:, :-1], arr[:, 1:])
        for row, (_ids, at) in enumerate(chunk):
            a = ce[row, at - 1 :]
            reads.append((float(np.asarray(a, dtype=np.float64).sum()) / math.log(2),
                          bool((np.asarray(top[row, at - 1 :]) > 0.5).all())))  # fmt: skip

    rows, by_depth = [], {d: {"gain": [], "bpb": [], "recall": []} for d in depths}
    for j, (d, it, _pair) in enumerate(jobs):
        (nb, recalled), (cb, _) = reads[2 * j], reads[2 * j + 1]
        nbytes = len(it["answer"].encode("utf-8"))
        g = (cb - nb) / nbytes
        by_depth[d]["gain"].append(g)
        by_depth[d]["bpb"].append(nb / nbytes)
        by_depth[d]["recall"].append(float(recalled))
        rows.append({"key": f"{it['key']}@{d}", "depth": d, "kind": it["kind"], "needle_bits": round(nb, 4),
                     "control_bits": round(cb, 4), "bytes": nbytes, "gain": round(g, 4), "recall": recalled})  # fmt: skip
    return total, depths, rows, by_depth, len(jobs)


def _eval_copy_probe(model, tok, items: list[dict], context: int, limit: int = 16, span_tokens: int = 256) -> dict[str, float]:
    """Self-contained induction & structured key-value copy probe (`[eos] + span + span`).

    Measures bits/byte saved on the second copy of a mixed structured/civic span (`copying/gain_bpb`)
    and exact argmax token accuracy across the repeated span (`copying/exact`) with zero shard I/O.
    """
    span_len = min(int(span_tokens), max(16, (int(context) - 2) // 2))
    seqs: list[list[int]] = []
    span_bytes: list[int] = []
    for i, it in enumerate(items[: max(1, int(limit))]):
        text_block = (
            f"{it['needle']} {it['question']} {it.get('answer_prefix', '')}{it['answer']}. "
            f"{_HAYSTACK_PARAGRAPHS[i % len(_HAYSTACK_PARAGRAPHS)]} "
            f"{_HAYSTACK_PARAGRAPHS[(i + 2) % len(_HAYSTACK_PARAGRAPHS)]}"
        )
        ids = tok.encode(text_block)
        while len(ids) < span_len:
            ids.extend(tok.encode(" " + _HAYSTACK_PARAGRAPHS[(i + len(ids)) % len(_HAYSTACK_PARAGRAPHS)]))
        sp = ids[:span_len]
        decoded_bytes = max(1, len(tok.decode(sp).encode("utf-8")) if hasattr(tok, "decode") else span_len * 4)
        seqs.append([tok.eos_id, *sp, *sp])
        span_bytes.append(decoded_bytes)
    if not seqs:
        return {}

    arr = np.asarray(seqs, dtype=np.int32)
    first_bits: list[float] = []
    second_bits: list[float] = []
    second_exact: list[float] = []
    for s in range(0, len(arr), BATCH):
        chunk = arr[s : s + BATCH]
        ce, top = ops.token_ce_top(model, chunk[:, :-1], chunk[:, 1:])
        # Targets 0..span_len-1 predict the first copy; targets span_len..2*span_len-1 predict the exact repeat
        c1 = np.asarray(ce[:, :span_len], dtype=np.float64) / math.log(2)
        c2 = np.asarray(ce[:, span_len : 2 * span_len], dtype=np.float64) / math.log(2)
        t2 = np.asarray(top[:, span_len : 2 * span_len], dtype=np.float64)
        for r in range(len(chunk)):
            nb = span_bytes[s + r]
            first_bits.append(float(c1[r].sum()) / nb)
            second_bits.append(float(c2[r].sum()) / nb)
            second_exact.append(float(t2[r].mean()))
    gains = [b1 - b2 for b1, b2 in zip(first_bits, second_bits, strict=True)]
    gain_mean, gain_se = eval_stats.mean_se(gains)
    return {
        "copying/gain_bpb": gain_mean,
        "copying/gain_bpb/se": gain_se,
        "copying/exact": float(np.mean(second_exact)),
    }


def evaluate(ctx: EvalContext) -> EvalResult:
    opts = ((ctx.options or {}).get("niah_bpb") or {}) if isinstance(ctx.options, dict) else {}
    clean = str(opts.get("clean") or cleaning.CURRENT)
    items = needles(int(opts.get("limit") or DEFAULT_LIMIT), int(opts.get("seed") or SEED))
    want = sorted({int(d) for d in (opts.get("depths") or DEFAULT_DEPTHS) if int(d) > 0})
    tok = ctx.tokeniser
    max_overhead = max(
        (
            1
            + len(tok.encode(it["needle"] + "\n\n"))
            + len(tok.encode("\n" + turns.prompt("marks", it["question"], clean) + str(it.get("answer_prefix") or "") + it["answer"]))
            for it in items
        ),
        default=HEADROOM,
    ) + 16
    headroom = max(HEADROOM, max_overhead)
    can_extrap = _supports_length_extrap(ctx.model)
    base_ctx = int(opts["eval_context"]) if (opts.get("eval_context") and can_extrap) else ctx.context
    total, depths, rows, by_depth, n_jobs = _score_depths(ctx.model, tok, items, want, base_ctx, headroom, clean)
    if not rows:
        return EvalResult()

    m: dict[str, float] = {"niah/n": float(n_jobs / max(1, len(depths))), "niah/length": float(total)}
    for d in depths:
        v = by_depth[d]
        if not v["gain"]:
            continue
        g, se = eval_stats.mean_se(v["gain"])
        m[f"niah/gain_{d}"], m[f"niah/gain_{d}/se"] = g, se
        m[f"niah/recall_{d}"] = float(np.mean(v["recall"]))
        m[f"niah/bpb_{d}"] = float(np.mean(v["bpb"]))
    all_gain = [x for d in depths for x in by_depth[d]["gain"]]
    m["niah/gain"], m["niah/gain/se"] = eval_stats.mean_se(all_gain)
    m["niah/recall"] = float(np.mean([x for d in depths for x in by_depth[d]["recall"]]))
    lo, hi = depths[0], depths[-1]
    if lo != hi and f"niah/gain_{lo}" in m and f"niah/gain_{hi}" in m:
        g0, s0 = m[f"niah/gain_{lo}"], m[f"niah/gain_{lo}/se"]
        if g0 > 0 and g0 > 3 * s0:
            m["niah/retention"] = m[f"niah/gain_{hi}"] / g0

    # Zero-shot length extrapolation passes (e.g., a 2k-trained hull read at 4k and 8k on depths [512, 2048, 3500, 6000]):
    # each pass scored at its own sequence length, depths that cannot fit dropped per context, one metric set per pass.
    extrap_rows: list[dict] = []
    if can_extrap:
        extrap_lim = int(opts.get("extrap_limit") or min(len(items), 16))
        pool_gain: list[float] = []
        pool_recall: list[float] = []
        passes = _extrap_passes(opts, headroom)
        for ex_ctx, ex_want in passes:
            ex_total, ex_depths, ex_rows, ex_by_depth, ex_jobs = _score_depths(
                ctx.model, tok, items[: max(1, extrap_lim)], ex_want, ex_ctx, headroom, clean
            )
            if not ex_rows:
                continue
            k = str(ex_ctx)
            m[f"niah/extrap/{k}/n"] = float(ex_jobs / max(1, len(ex_depths)))
            m[f"niah/extrap/{k}/length"] = float(ex_total)
            gains_k: list[float] = []
            recalls_k: list[float] = []
            for d in ex_depths:
                ev = ex_by_depth[d]
                if not ev["gain"]:
                    continue
                eg, ese = eval_stats.mean_se(ev["gain"])
                m[f"niah/extrap/{k}/gain_{d}"], m[f"niah/extrap/{k}/gain_{d}/se"] = eg, ese
                m[f"niah/extrap/{k}/recall_{d}"] = float(np.mean(ev["recall"]))
                m[f"niah/extrap/{k}/bpb_{d}"] = float(np.mean(ev["bpb"]))
                gains_k.extend(ev["gain"])
                recalls_k.extend(ev["recall"])
            m[f"niah/extrap/{k}/gain"], m[f"niah/extrap/{k}/gain/se"] = eval_stats.mean_se(gains_k)
            m[f"niah/extrap/{k}/recall"] = float(np.mean(recalls_k))
            pool_gain.extend(gains_k)
            pool_recall.extend(recalls_k)
            # v3's single-context names (per depth, no context) stay for the one-pass form
            if len(passes) == 1:
                for d in ex_depths:
                    if f"niah/extrap/{k}/gain_{d}" in m:
                        m[f"niah/extrap/gain_{d}"] = m[f"niah/extrap/{k}/gain_{d}"]
                        m[f"niah/extrap/gain_{d}/se"] = m[f"niah/extrap/{k}/gain_{d}/se"]
                        m[f"niah/extrap/recall_{d}"] = m[f"niah/extrap/{k}/recall_{d}"]
                        m[f"niah/extrap/bpb_{d}"] = m[f"niah/extrap/{k}/bpb_{d}"]
            for r in ex_rows:
                extrap_rows.append({**r, "context": ex_ctx})
        if pool_gain:
            m["niah/extrap/gain"], m["niah/extrap/gain/se"] = eval_stats.mean_se(pool_gain)
            m["niah/extrap/recall"] = float(np.mean(pool_recall))
            m["niah/extrap/n"] = float(max((m.get(f"niah/extrap/{c}/n", 0.0) for c, _ in passes), default=0.0))
            m["niah/extrap/length"] = float(max(c for c, _ in passes))
            m["niah/zero_shot_extrap"] = m["niah/extrap/gain"]

    if opts.get("copy_probe"):
        m.update(
            _eval_copy_probe(
                ctx.model,
                tok,
                items,
                ctx.context,
                limit=int(opts.get("copy_limit") or min(len(items), 16)),
                span_tokens=int(opts.get("copy_span") or 256),
            )
        )

    payload: dict = {"step": ctx.step, "depths": depths, "length": total, "rows": rows}
    if extrap_rows:
        payload["extrap_rows"] = extrap_rows
    text = json.dumps(payload, ensure_ascii=False)
    return EvalResult(metrics=m, artifacts=[{"kind": "niah_items", "path": "", "sha1": "", "text": text}])
