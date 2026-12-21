"""RULER 4K & 8K Long-Context Stress Suite (`ruler-4k`, `ruler-8k`).

NVIDIA RULER-style deterministic long-context retrieval combining:
  - Multi-Key Needle-in-a-Haystack (MK-NIAH): 4 distinct key/code pairs buried across
    varied maritime/technical distractor paragraphs at ~3,400 tokens (4K) or ~7,000 tokens (8K),
    asking for one target key without giving away its position.
  - Variable Tracking (VT): 3-hop variable assignment chain (`X1 = <code>; X2 = X1; X3 = X2`)
    separated by long distractor blocks, testing state retention across context boundaries.

Designed specifically so 2K-trained bases fail or degrade at 4K/8K while 4K mid-training
(Stage 3) and 8K cooldown (Stage 4) show measurable long-context jumps.
"""

from __future__ import annotations

import random
from typing import Any

from nothingup.eval.benchmarks import adapters, common

VERSION = 1
DEFAULT_LIMIT = 48

_DISTRACTOR_PARAGRAPHS: tuple[str, ...] = (
    (
        "The coastal wind shifted across the harbour at dawn while the crew checked the barometer "
        "and recorded the tide tables in the ship's logbook before clearing the outer beacon. "
    ),
    (
        "During the winter survey, engineers inspected the masonry piers, calibrated the brass "
        "theodolites, and logged thermal drift across every steel girder along the breakwater. "
    ),
    (
        "Archivists catalogued the nineteenth-century ledger volumes by port of origin, noting "
        "cargo manifests, tonnage certificates, and meteorological observations in dry ink. "
    ),
    (
        "Across the northern ridge, field botanists pressed eucalyptus specimens between linen "
        "sheets and mapped soil alkalinity gradients along the sandstone escarpment. "
    ),
    (
        "In the observatory dome, technicians aligned the meridian transit circle, verified the "
        "pendulum chronometer against telegraph pulses, and tabulated stellar declinations. "
    ),
    (
        "Harbour pilots reviewed dredged channel soundings after the spring equinox, marking "
        "shifted sandbars and updating buoy bearings on the linen hydrographic charts. "
    ),
)

_KEYS: tuple[str, ...] = (
    "amber",
    "cobalt",
    "quartz",
    "harbour",
    "compass",
    "lantern",
    "meridian",
    "pelican",
    "basalt",
    "saffron",
    "verdigris",
    "albatross",
)

_VAR_SETS: tuple[tuple[str, str, str], ...] = (
    ("ALPHA", "BETA", "GAMMA"),
    ("DELTA", "EPSILON", "ZETA"),
    ("KAPPA", "LAMBDA", "SIGMA"),
    ("OMEGA", "THETA", "PSI"),
)


def load_ruler_stress(
    target_ctx: int,
    limit: int | None = None,
    *,
    seed: int = 1042,
) -> list[dict[str, Any]]:
    """Generate deterministic MK-NIAH + Variable-Tracking items targeting `target_ctx` (4096 or 8192)."""
    rng = random.Random(seed + target_ctx)
    n_total = limit if (limit is not None and limit > 0) else DEFAULT_LIMIT
    # Approximate ~1.35 tokens per word; aim ~82% of target_ctx so prompt + answer fits cleanly
    # within `target_ctx` tokens while overflowing smaller context windows (e.g. 2048 for 4K, 4096 for 8K).
    target_words = int((target_ctx * 0.80) / 1.35)
    words_per_para = 25
    n_paras = max(24, target_words // words_per_para)

    items: list[dict[str, Any]] = []
    for i in range(n_total):
        chunks = [rng.choice(_DISTRACTOR_PARAGRAPHS) for _ in range(n_paras)]
        if i % 3 == 2:
            # Variable tracking (3-hop chain distributed across early, mid, and late context)
            v1, v2, v3 = _VAR_SETS[i % len(_VAR_SETS)]
            code = f"{rng.randint(10000, 99999)}"
            distractor_var = "NOISE_VAL"
            distractor_code = f"{rng.randint(10000, 99999)}"
            pos1 = rng.randint(2, max(3, n_paras // 5))
            pos2 = rng.randint(max(pos1 + 2, n_paras // 3), max(pos1 + 3, (2 * n_paras) // 3))
            pos3 = rng.randint(max(pos2 + 2, (3 * n_paras) // 4), n_paras - 2)
            chunks.insert(pos1, f"ASSIGNMENT: {v1} = {code}. ({distractor_var} = {distractor_code}.) ")
            chunks.insert(pos2, f"ASSIGNMENT: {v2} = {v1}. ")
            chunks.insert(pos3, f"ASSIGNMENT: {v3} = {v2}. ")
            prompt = (
                "".join(chunks)
                + f"\nQuestion: Following the assignments above, what numeric value does {v3} hold?\n"
                + f"Answer: {v3} holds the value "
            )
            items.append({"id": f"ruler-{target_ctx}-vt-{i}", "subtask": "vt", "prompt": prompt, "gold": code})
        else:
            # Multi-Key NIAH: 4 distinct key-value needles spread across full haystack depth
            picked_keys = rng.sample(_KEYS, 4)
            picked_vals = [f"{rng.randint(10000, 99999)}" for _ in range(4)]
            positions = sorted(rng.sample(range(2, n_paras - 2), 4))
            for offset, (pos, k, v) in enumerate(zip(positions, picked_keys, picked_vals, strict=True)):
                chunks.insert(pos + offset, f"LOG RECORD: The verification code for {k} is {v}. ")
            # Bias queries toward early/middle needles so truncated 2K windows miss them
            q_idx = i % 3  # 0 (earliest), 1 (early-mid), 2 (late-mid)
            ask_k, ask_v = picked_keys[q_idx], picked_vals[q_idx]
            prompt = (
                "".join(chunks)
                + f"\nQuestion: What is the verification code for {ask_k}?\n"
                + f"Answer: The verification code for {ask_k} is "
            )
            items.append({"id": f"ruler-{target_ctx}-mkniah-{i}", "subtask": "mk_niah", "prompt": prompt, "gold": ask_v})
    return items


def eval_ruler_stress(
    adapter: adapters.ModelAdapter,
    target_ctx: int,
    limit: int | None = None,
    *,
    return_items: bool = False,
) -> dict[str, Any]:
    """Run RULER 4K or 8K stress benchmark on `adapter`."""
    items = load_ruler_stress(target_ctx, limit=limit)
    prompts = [it["prompt"] for it in items]
    gens = adapters.batch_generate(adapter, prompts, 16, batch_size=4)
    ok = 0
    item_rows: list[dict[str, Any]] = []
    for idx, (it, gen) in enumerate(zip(items, gens, strict=True)):
        passed = it["gold"] in gen
        if passed:
            ok += 1
        if return_items:
            item_rows.append(
                {
                    "id": str(it.get("id", idx)),
                    "subtask": it["subtask"],
                    "ok": passed,
                    "pred": gen[:120],
                    "gold": it["gold"],
                }
            )
    res: dict[str, Any] = common.proportion_score(ok, len(items))
    if return_items:
        res["items"] = item_rows
    return res
