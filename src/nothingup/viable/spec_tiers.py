"""Which spec fields each Factory mode may set (2 December).

Mode is not a UI preference. If Beginner is enforced only by the page hiding inputs, a crafted request walks around
it — and the whole point of Beginner is that a student cannot put the queue at risk with a field they do not
understand. So the authority is the schema: every field carries `x-tier`, and this module derives the policy from
`RunSpec.model_json_schema()`. The page and the validator therefore read one source and cannot drift.

Three surfaces, one spec:

- **beginner** — the Bench: what she starts from, what she reads, what she is called.
- **intermediate** — choosing among vetted options: seed, cards, gpu, eval, post, rl, phases, fitout.
- **advanced** — the yard: the hull, the tokeniser, the optimiser, and everything else.
"""

from __future__ import annotations

from typing import Any

from nothingup.kernel import spec as spec_mod

RANK: dict[str, int] = {"beginner": 0, "intermediate": 1, "advanced": 2}

# What a mode may not leave unset: the Bench cannot sail without a name and a diet.
REQUIRED: dict[str, tuple[str, ...]] = {
    "beginner": ("name", "data"),
    "intermediate": ("name", "data", "model"),
    "advanced": ("name", "data", "model"),
}


def _schema() -> dict[str, Any]:
    return spec_mod.RunSpec.model_json_schema()


def _tiers() -> dict[str, str]:
    props = _schema().get("properties") or {}
    return {k: str(v.get("x-tier") or spec_mod.TIER_ADVANCED) for k, v in props.items()}


def _resolve(node: dict[str, Any], schema: dict[str, Any], depth: int = 0) -> dict[str, Any]:
    """Follow `$ref` and `anyOf`/`allOf` to the object a field's schema names, as far as one level of shape."""
    if depth > 6 or not isinstance(node, dict):
        return {}
    if "$ref" in node:
        name = str(node["$ref"]).split("/")[-1]
        return _resolve((schema.get("$defs") or {}).get(name) or {}, schema, depth + 1)
    for key in ("allOf", "anyOf", "oneOf"):
        if key in node and isinstance(node[key], list):
            for branch in node[key]:
                found = _resolve(branch, schema, depth + 1)
                if found.get("properties"):
                    return found
    return node


def nested_tiers(field: str) -> dict[str, str]:
    """The tiers of a nested block's own fields, e.g. `data.shares` (beginner) against `data.clean` (advanced).

    A tier on the block alone is too coarse to be safe: `data` is a Beginner block because the Bench sets the diet,
    but the diet is one key of it, and the rest of the block is the operator's.
    """
    schema = _schema()
    node = _resolve((schema.get("properties") or {}).get(field) or {}, schema)
    props = node.get("properties") or {}
    return {k: str(v.get("x-tier") or spec_mod.TIER_ADVANCED) for k, v in props.items()}


def field_tiers() -> dict[str, str]:
    """Every spec field and the lowest mode that may set it."""
    return _tiers()


def normalise(mode: str | None) -> str:
    key = str(mode or "").strip().lower()
    if key in RANK:
        return key
    if not key:
        return spec_mod.TIER_ADVANCED
    raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(spec_mod.TIERS)}")


def allowed(mode: str) -> list[str]:
    """The fields this mode may set, alphabetical."""
    rank = RANK[normalise(mode)]
    return sorted(k for k, tier in _tiers().items() if RANK.get(tier, 2) <= rank)


def locked(mode: str) -> list[str]:
    """The fields this mode may not set."""
    rank = RANK[normalise(mode)]
    return sorted(k for k, tier in _tiers().items() if RANK.get(tier, 2) > rank)


def policy() -> dict[str, Any]:
    """All three modes at once: the page needs the ladder, not one rung."""
    out: dict[str, Any] = {}
    for mode in spec_mod.TIERS:
        out[mode] = {
            "allowed": allowed(mode),
            "locked": locked(mode),
            "required": list(REQUIRED.get(mode, ())),
        }
    return out


def violations(spec_payload: dict[str, Any], mode: str) -> list[str]:
    """Every field set outside the mode, as a sentence a student can act on.

    Only the fields the payload actually sets are judged: an unset advanced field is not a violation, it is just
    unset, and the base's defaults fill it.
    """
    key = normalise(mode)
    rank = RANK[key]
    tiers = _tiers()
    out: list[str] = []
    for field, value in (spec_payload or {}).items():
        if value is None:
            continue
        if field not in tiers:
            continue  # unknown keys are the schema's business; from_dict will name them
        tier = tiers[field]
        if RANK.get(tier, 2) > rank:
            out.append(_say(field, tier, key))
            continue  # a block the mode may not touch is not also judged key by key
        if isinstance(value, dict):
            for sub, sub_value in value.items():
                if sub_value is None:
                    continue
                sub_tier = nested_tiers(field).get(sub)
                if sub_tier and RANK.get(sub_tier, 2) > rank:
                    out.append(_say(f"{field}.{sub}", sub_tier, key))
    return out


def _say(path: str, tier: str, mode: str) -> str:
    higher = [m for m in spec_mod.TIERS if RANK[m] >= RANK.get(tier, 2)]
    article = "an" if tier[0] in "aeiou" else "a"
    return f"'{path}' is {article} {tier} field; you are in {mode} (it belongs to {' or '.join(higher)})"
