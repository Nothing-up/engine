"""Compose a runnable spec from a student's few choices (2 December).

A Beginner must not have to send a model block. If they did, either the page would be a lie (it would be sending the
hull behind their back) or the tier gate would refuse the very field the base supplies. So the composition is the
server's job: the base contributes the hull, the optimiser, the tokeniser and the phases; the student contributes a
name, a diet, a tool set and — when it is a fine-tune — a repair target.

The output is an ordinary `RunSpec` dict, so everything downstream (`inspect`, `put_spec`, the queue, the passport)
sees the same object it always saw. Beginner is a way of *writing* a spec, never a second kind of spec.
"""

from __future__ import annotations

import copy
from typing import Any

from nothingup.viable import repair_targets, ship_registry

# The five wings, and the keys a Beginner may move.
WING_KEYS: tuple[str, ...] = ("english", "knowledge", "skills", "conversation", "character")

# The five browser tools a ship may be given (its own set, not the console's).
TOOL_KEYS: tuple[str, ...] = ("news", "js", "lookup", "current_time", "read_page")

# What a Beginner may decide, in the order the Bench asks for it: deployment class (`model_class`), licence
# (`commercial` vs `research`), focus verticals (`verticals` + `other_vertical`), diet (`shares`), starting point
# (`base_id` / `from_scratch`), name, tools and repair.
VERTICAL_KEYS: tuple[str, ...] = ("robotics", "agriculture", "mining", "health", "other")

CHOICES: tuple[str, ...] = (
    "model_class",
    "target_params",
    "target_tokens",
    "token_regime",
    "purposes",
    "domain_tags",
    "tool_calling",
    "reasoning",
    "control_token_standard",
    "library_plan",
    "licence",
    "verticals",
    "other_vertical",
    "user_packs",
    "compute_tier",
    "base_id",
    "class_id",
    "from_scratch",
    "name",
    "shares",
    "tools",
    "repair",
    "residency",
)
# What an Intermediate founder adds on top (3 December / 6 December): lessons written by an open teacher, and
# vetted tokeniser selection with live compression/parameter/throughput deltas.
INTERMEDIATE_CHOICES: tuple[str, ...] = ("teach", "tokeniser", "provider")

MODEL_CLASS_TO_SHIP_CLASS: dict[str, str] = {
    "edge": "edith-cowan",
    "robotics": "edith-cowan",  # legacy URL/API alias
    "mobile": "fred-emery",
    "on-premise": "on-premise-1b",
    "cloud": "cloud-3b",
}

SHIP_CLASS_TO_MODEL_CLASS: dict[str, str] = {
    "edith-cowan": "edge",
    "fred-emery": "mobile",
    "on-premise-1b": "on-premise",
    "cloud-3b": "cloud",
}

# Total token budgets for the Edith Base B 3-stage progressive context curriculum (`2k -> 4k -> 8k`) when `from_scratch=True`.
_SCRATCH_TOKEN_BUDGETS: dict[str, tuple[int, int, int]] = {
    "edith-cowan": (64_000_000_000, 72_000_000_000, 80_000_000_000),
    "fred-emery": (400_000_000_000, 450_000_000_000, 500_000_000_000),  # the 500m at 1,000 tokens a weight (decisions 562, 605)
    "on-premise-1b": (800_000_000_000, 900_000_000_000, 1_000_000_000_000),
    "cloud-3b": (2_400_000_000_000, 2_700_000_000_000, 3_000_000_000_000),
}

# Starter hulls for the >=1B deployment classes where Nothing Up has not yet released a base checkpoint.
# Every dimension (width, head_dim=128, kv_heads * head_dim, width * ffn_ratio) is a strict multiple of 128.
_STARTER_CLASSES: dict[str, ship_registry.ShipClass] = {
    "on-premise-1b": ship_registry.ShipClass(
        id="on-premise-1b",
        title="On-premise 1B Starter",
        size="1b",
        slug="on-premise-1b",
        defaults={"size": "1b", "locked": True, "bench": True},
        basis={"gate": "Starter blueprint — GPU lane unlocks after Fred Emery (500M)"},
        visibility="public",
        bases=(
            ship_registry.ShipBase(
                id="1b-gdn-nope-starter",
                class_id="on-premise-1b",
                code="1b@starter",
                label="On-premise 1B · 4:1 GDN + NoPE (24L × 1792w)",
                licence_track="commercial",
                status="draft",
                tokeniser_id="6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                variant={"mixer": "gdn+attn+nope", "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)", "positions": "nope"},
                model={
                    "family": "gpt",
                    "preset": "1b",
                    "layers": 24,
                    "width": 1792,
                    "heads": 14,
                    "kv_heads": 2,
                    "head_dim": 128,
                    "ffn_ratio": 3.0,
                    "context": 4096,
                    "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "nope",
                    "qk_norm": True,
                    "doc_mask": True,
                },
                checkpoint={},
                measured={},
                spec={
                    "name": "1b@starter",
                    "seed": 42,
                    "gpu": "H100 SXM",
                    "cards": 4,
                    "data": {
                        "recipe": "english",
                        "passes": 1,
                        "refuse": [
                            "lists/hole-cards.csv",
                            "lists/hole-cards-v2.csv",
                            "lists/hole-cards-unseen.csv",
                            "lists/hole-cards-au.csv",
                        ],
                    },
                    "tokeniser": {"vocab": 49152},
                    "model": {
                        "family": "gpt",
                        "preset": "1b",
                        "layers": 24,
                        "width": 1792,
                        "heads": 14,
                        "kv_heads": 2,
                        "head_dim": 128,
                        "ffn_ratio": 3.0,
                        "context": 4096,
                        "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                        "feed_forward": "swiglu",
                        "norm": "rmsnorm",
                        "positions": "nope",
                        "qk_norm": True,
                        "doc_mask": True,
                    },
                    "optim": {
                        "lr": 4e-4,
                        "betas": [0.9, 0.95],
                        "weight_decay": 0.1,
                        "grad_clip": 1.0,
                        "batch_tokens": 262144,
                        "schedule": "wsd-slope",
                    },
                    "execution": {
                        "kernels": "auto",
                        "dist_strategy": "auto",
                        "grad_comm_dtype": "bf16",
                        "sync_every": 16,
                        "ema_device": "cpu",
                        "defer_generative_evals": True,
                        "tensor_core_align": 128,
                    },
                },
            ),
        ),
    ),
    "cloud-3b": ship_registry.ShipClass(
        id="cloud-3b",
        title="Cloud >1B Starter (3B)",
        size="3b",
        slug="cloud-3b",
        defaults={"size": "3b", "locked": True, "bench": True},
        basis={"gate": "Starter blueprint — GPU lane unlocks after On-premise (1B)"},
        visibility="public",
        bases=(
            ship_registry.ShipBase(
                id="3b-gdn-nope-starter",
                class_id="cloud-3b",
                code="3b@starter",
                label="Cloud 3B · 4:1 GDN + NoPE (30L × 2560w)",
                licence_track="commercial",
                status="draft",
                tokeniser_id="6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                variant={"mixer": "gdn+attn+nope", "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)", "positions": "nope"},
                model={
                    "family": "gpt",
                    "preset": "3b",
                    "layers": 30,
                    "width": 2560,
                    "heads": 20,
                    "kv_heads": 4,
                    "head_dim": 128,
                    "ffn_ratio": 3.0,
                    "context": 8192,
                    "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "nope",
                    "qk_norm": True,
                    "doc_mask": True,
                },
                checkpoint={},
                measured={},
                spec={
                    "name": "3b@starter",
                    "seed": 42,
                    "gpu": "H100 SXM",
                    "cards": 8,
                    "data": {
                        "recipe": "english",
                        "passes": 1,
                        "refuse": [
                            "lists/hole-cards.csv",
                            "lists/hole-cards-v2.csv",
                            "lists/hole-cards-unseen.csv",
                            "lists/hole-cards-au.csv",
                        ],
                    },
                    "tokeniser": {"vocab": 65536},
                    "model": {
                        "family": "gpt",
                        "preset": "3b",
                        "layers": 30,
                        "width": 2560,
                        "heads": 20,
                        "kv_heads": 4,
                        "head_dim": 128,
                        "ffn_ratio": 3.0,
                        "context": 8192,
                        "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                        "feed_forward": "swiglu",
                        "norm": "rmsnorm",
                        "positions": "nope",
                        "qk_norm": True,
                        "doc_mask": True,
                    },
                    "optim": {
                        "lr": 3e-4,
                        "betas": [0.9, 0.95],
                        "weight_decay": 0.1,
                        "grad_clip": 1.0,
                        "batch_tokens": 524288,
                        "schedule": "wsd-slope",
                    },
                    "execution": {
                        "kernels": "auto",
                        "dist_strategy": "auto",
                        "grad_comm_dtype": "bf16",
                        "sync_every": 16,
                        "ema_device": "cpu",
                        "defer_generative_evals": True,
                        "tensor_core_align": 128,
                    },
                },
            ),
        ),
    ),
}


class ComposeError(ValueError):
    """A choice that cannot be composed, named so the page can point at the field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def _shares(raw: Any) -> dict[str, float]:
    """Five wing weights, normalised to 1. Missing wings are 0; a non-positive total is refused."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ComposeError("shares", "shares must be an object of wing → weight")
    unknown = [k for k in raw if k not in WING_KEYS]
    if unknown:
        raise ComposeError("shares", f"unknown wing(s) {', '.join(unknown)}; choose from {', '.join(WING_KEYS)}")
    weights = {}
    for key in WING_KEYS:
        try:
            value = float(raw.get(key) or 0.0)
        except (TypeError, ValueError) as exc:
            raise ComposeError("shares", f"{key} is not a number") from exc
        if value < 0:
            raise ComposeError("shares", f"{key} cannot be negative")
        weights[key] = value
    total = sum(weights.values())
    if total <= 0:
        raise ComposeError("shares", "give at least one wing a share")
    return {k: round(v / total, 6) for k, v in weights.items() if v > 0}


def _tools(raw: Any) -> list[str]:
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ComposeError("tools", "tools must be a list of tool names")
    unknown = [t for t in raw if t not in TOOL_KEYS]
    if unknown:
        raise ComposeError("tools", f"unknown tool(s) {', '.join(map(str, unknown))}; choose from {', '.join(TOOL_KEYS)}")
    return [t for t in TOOL_KEYS if t in set(raw)]


def _licence(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    val = str(raw).strip().lower()
    if val not in ("commercial", "research"):
        raise ComposeError("licence", f"unknown licence {raw!r}; choose 'commercial' or 'research'")
    return val


def _verticals(raw: Any) -> list[str]:
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ComposeError("verticals", "verticals must be a list of vertical keys")
    cleaned = [str(v).strip().lower() for v in raw if str(v).strip()]
    unknown = [v for v in cleaned if v not in VERTICAL_KEYS]
    if unknown:
        raise ComposeError(
            "verticals",
            f"unknown vertical(s) {', '.join(unknown)}; choose from {', '.join(VERTICAL_KEYS)}",
        )
    return [v for v in VERTICAL_KEYS if v in set(cleaned)]


def _other_vertical(raw: Any) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip()
    if len(val) > 120:
        raise ComposeError("other_vertical", "keep the custom vertical note under 120 characters")
    return val or None


def _compute_tier(raw: Any) -> str | None:
    if raw is None or raw == "":
        return None
    val = str(raw).strip().lower()
    if val not in ("economy", "balanced", "fast"):
        raise ComposeError("compute_tier", f"unknown compute_tier {raw!r}; choose 'economy', 'balanced', or 'fast'")
    return val


def _user_packs(raw: Any) -> list[str]:
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ComposeError("user_packs", "user_packs must be a list of pipeline pack IDs")
    out: list[str] = []
    seen: set[str] = set()
    for x in raw:
        pid = str(x or "").strip()
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def _auto_shares(verticals: list[str]) -> dict[str, float]:
    """Automatic optimal wing mix when Beginner Bench omits manual wing sliders."""
    has_domain = any(v in ("robotics", "agriculture", "mining", "health") for v in verticals)
    if has_domain:
        return {"english": 0.28, "knowledge": 0.44, "skills": 0.22, "conversation": 0.04, "character": 0.02}
    return {"english": 0.34, "knowledge": 0.38, "skills": 0.21, "conversation": 0.05, "character": 0.02}


def _stage_shifted_mix(base_shares: dict[str, float], delta_skills: float) -> dict[str, float] | None:
    """Shift wing weights across Stage 1 (2k) -> Stage 2 (4k) -> Stage 3 (8k) like Edith Base B (`70m@c30`)."""
    if not base_shares:
        return None
    if len(base_shares) <= 1:
        return dict(base_shares)
    out = dict(base_shares)
    if "english" in out and ("skills" in out or "knowledge" in out) and out["english"] > delta_skills + 0.05:
        out["english"] -= delta_skills
        if "skills" in out:
            out["skills"] += delta_skills * 0.75
            if "conversation" in out:
                out["conversation"] += delta_skills * 0.25
            else:
                out["skills"] += delta_skills * 0.25
        elif "knowledge" in out:
            out["knowledge"] += delta_skills
    tot = sum(out.values()) or 1.0
    return {k: round(v / tot, 6) for k, v in out.items() if v > 0}


def _scratch_three_stage_phases(
    class_slug: str,
    model_block: dict[str, Any],
    shares: dict[str, float],
    *,
    total_tokens_override: int | None = None,
) -> list[dict[str, Any]]:
    """Build Edith Base B's 3-stage progressive context curriculum (`2048 -> 4096 -> 8192`) for from-scratch runs."""
    if total_tokens_override and total_tokens_override > 0:
        t3 = int(total_tokens_override)
        t1 = int(round(t3 * 0.80))
        t2 = int(round(t3 * 0.90))
    else:
        t1, t2, t3 = _SCRATCH_TOKEN_BUDGETS.get(class_slug, (64_000_000_000, 72_000_000_000, 80_000_000_000))
    pos = str(model_block.get("positions") or "nope")
    has_mtp = bool(model_block.get("mtp"))
    m1 = _stage_shifted_mix(shares, 0.0)
    m2 = _stage_shifted_mix(shares, 0.03)
    m3 = _stage_shifted_mix(shares, 0.05)

    p1: dict[str, Any] = {
        "name": "stage1_foundation",
        "until_tokens": t1,
        "save_checkpoint": True,
        "context": 2048,
        "positions": pos,
        "schedule": "wsd-slope",
        "lr_scale": [1.0, 0.85],
        "max_span_tokens": 2048,
        "atomic_pack": True,
    }
    p2: dict[str, Any] = {
        "name": "stage2_mid_context",
        "until_tokens": t2,
        "save_checkpoint": True,
        "context": 4096,
        "positions": pos,
        "schedule": "linear",
        "lr_scale": [0.85, 0.45],
        "fp8": False,
        "min_span_tokens": 2048,
        "short_replay_frac": 0.30,
        "atomic_pack": True,
    }
    p3: dict[str, Any] = {
        "name": "stage3_long_anneal",
        "until_tokens": t3,
        "save_checkpoint": True,
        "context": 8192,
        "positions": pos,
        "schedule": "linear",
        "lr_scale": [0.45, 0.10],
        "fp8": False,
        "min_span_tokens": 4096,
        "short_replay_frac": 0.30,
    }
    if has_mtp:
        p1["mtp_weight"] = 0.30
        p2["mtp_weight"] = 0.15
        p3["mtp_weight"] = 0.05
    if m1:
        p1["mix_weights"] = m1
    if m2:
        p2["mix_weights"] = m2
    if m3:
        p3["mix_weights"] = m3
    return [p1, p2, p3]


def _resolve_class_id(choices: dict[str, Any]) -> str | None:
    explicit = str(choices.get("class_id") or "").strip()
    if explicit:
        return explicit
    mc = str(choices.get("model_class") or "").strip().lower()
    if not mc:
        return None
    if mc not in MODEL_CLASS_TO_SHIP_CLASS:
        raise ComposeError(
            "model_class",
            f"unknown model_class {mc!r}; choose from {', '.join(MODEL_CLASS_TO_SHIP_CLASS)}",
        )
    return MODEL_CLASS_TO_SHIP_CLASS[mc]


def _lookup_class(class_id: str) -> ship_registry.ShipClass | None:
    if class_id in _STARTER_CLASSES:
        return _STARTER_CLASSES[class_id]
    return ship_registry.class_by_id(class_id) or ship_registry.class_by_slug(class_id)


def base_for(
    base_id: str | None = None,
    class_id: str | None = None,
    *,
    licence: str | None = None,
) -> tuple[ship_registry.ShipClass, ship_registry.ShipBase]:
    """The class and base a composer starts from: named, or the class's recommended base for `licence`."""
    if base_id:
        for starter in _STARTER_CLASSES.values():
            sb = starter.base(base_id)
            if sb is not None:
                return starter, sb
        found = ship_registry.base_by_id(base_id)
        if found is None and class_id:
            cls_try = _lookup_class(class_id)
            found = cls_try.base(base_id) if cls_try is not None else None
        if found is None:
            raise ComposeError("base_id", f"unknown base {base_id!r}")
        cls = ship_registry.class_by_id(found.class_id)
        if cls is None:
            raise ComposeError("base_id", f"base {base_id!r} has no class")
        if class_id:
            want_cls = _lookup_class(class_id)
            if want_cls is not None and want_cls.id != cls.id:
                raise ComposeError(
                    "base_id",
                    f"base {found.id!r} does not belong to {want_cls.title}; choose from "
                    + ", ".join(b.id for b in want_cls.bases),
                )
        if licence == "commercial" and found.licence_track != "commercial":
            raise ComposeError(
                "licence",
                f"{found.label} is on the {found.licence_track} licence track and cannot be fine-tuned under a commercial licence; "
                f"choose a commercial base or build from scratch",
            )
        return cls, found
    if class_id:
        cls = _lookup_class(class_id)
        if cls is None:
            raise ComposeError("base_id", f"unknown class {class_id!r}")
        base = cls.recommended(licence_track=licence)
        if base is None:
            if licence == "commercial":
                raise ComposeError(
                    "licence",
                    f"{cls.title} has no commercial base available; choose Research licence or build from scratch",
                )
            raise ComposeError("base_id", f"class {class_id!r} has no bases")
        return cls, base
    raise ComposeError("base_id", "choose a class or a base to start from")


def _parse_target_params(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    from nothingup.viable import scratch_planner

    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError) as exc:
        raise ComposeError("target_params", "target_params must be a parameter count (e.g. 500000000)") from exc
    if val < scratch_planner.MIN_TARGET_PARAMS or val > scratch_planner.MAX_TARGET_PARAMS:
        raise ComposeError(
            "target_params",
            f"target_params must be between {scratch_planner.MIN_TARGET_PARAMS:,} (100M) and "
            f"{scratch_planner.MAX_TARGET_PARAMS:,} (7B)",
        )
    return val


def _parse_str_list(raw: Any, field: str) -> list[str]:
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ComposeError(field, f"{field} must be a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for x in raw:
        s = str(x or "").strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _compose_continuous_scratch(
    choices: dict[str, Any],
    target_params: int,
    *,
    owner: str | None = None,
) -> dict[str, Any]:
    from nothingup.viable import bench_quotes, scratch_planner

    licence = _licence(choices.get("licence")) or "commercial"
    name = str(choices.get("name") or "").strip()
    if not name:
        raise ComposeError("name", "she needs a name")
    if len(name) > 80:
        raise ComposeError("name", "keep the name under 80 characters")

    hull = scratch_planner.synthesize_hull(target_params)
    regime = str(choices.get("token_regime") or "competitive").strip().lower()
    budgets = scratch_planner.competitive_token_budgets(hull["actual_params"])
    raw_toks = choices.get("target_tokens")
    if raw_toks is not None and raw_toks != "":
        try:
            target_tokens = int(round(float(raw_toks)))
        except (TypeError, ValueError) as exc:
            raise ComposeError("target_tokens", "target_tokens must be a positive integer") from exc
        if target_tokens < 100_000_000:
            raise ComposeError("target_tokens", "target_tokens must be at least 100,000,000")
    else:
        target_tokens = int((budgets.get(regime) or budgets["competitive"])["tokens"])

    purposes = _parse_str_list(choices.get("purposes"), "purposes") or ["general-assistant"]
    domain_tags = _parse_str_list(choices.get("domain_tags"), "domain_tags")
    tool_calling = True if choices.get("tool_calling") is None else bool(choices.get("tool_calling"))
    reasoning = True if choices.get("reasoning") is None else bool(choices.get("reasoning"))
    ctrl_std = str(choices.get("control_token_standard") or "nothingup-qwen3").strip().lower()
    if ctrl_std not in scratch_planner.CONTROL_TOKEN_STANDARDS:
        raise ComposeError(
            "control_token_standard",
            f"unknown control_token_standard {ctrl_std!r}; choose from {', '.join(scratch_planner.CONTROL_TOKEN_STANDARDS)}",
        )
    raw_plan = choices.get("library_plan") if isinstance(choices.get("library_plan"), dict) else None
    shares = _shares(choices.get("shares")) or (
        _shares(raw_plan.get("shares")) if raw_plan and isinstance(raw_plan.get("shares"), dict) else {}
    )
    if not shares:
        shares = scratch_planner.compute_target_wing_shares(
            purposes, domain_tags, tool_calling=tool_calling, reasoning=reasoning
        )

    raw_upacks = _user_packs(choices.get("user_packs"))
    validated_upacks: list[dict[str, Any]] = []
    if raw_upacks:
        from nothingup.viable import content_pipelines

        try:
            validated_upacks = content_pipelines.validate_user_packs_for_spec(
                raw_upacks,
                caller_username=owner,
                licence=licence,
            )
        except content_pipelines.PipelineError as exc:
            raise ComposeError("user_packs", str(exc)) from exc

    comp_tier = _compute_tier(choices.get("compute_tier")) or "balanced"
    quotes = scratch_planner.estimate_continuous_quotes(
        params=hull["actual_params"],
        target_tokens=target_tokens,
        selected_tier=comp_tier,
    )
    sel_q = quotes["selected_quote"]
    tok_preset = str(hull["tokeniser_preset"])
    if choices.get("tokeniser"):
        try:
            tok_preset = bench_quotes.normalise_tokeniser_preset(
                choices.get("tokeniser"),
                "on-premise-1b",
                default_preset=tok_preset,
            )
        except ValueError as exc:
            raise ComposeError("tokeniser", str(exc)) from exc

    data_block: dict[str, Any] = {
        "recipe": "english",
        "passes": 1,
        "refuse": [
            "lists/hole-cards.csv",
            "lists/hole-cards-v2.csv",
            "lists/hole-cards-unseen.csv",
            "lists/hole-cards-au.csv",
        ],
        "shares": shares,
        "licence": licence,
        "target_tokens": target_tokens,
        "purposes": purposes,
        "tool_calling": tool_calling,
        "reasoning": reasoning,
    }
    if domain_tags:
        data_block["domain_tags"] = domain_tags
    if raw_plan:
        data_block["library_plan"] = raw_plan
    if validated_upacks:
        data_block["user_packs"] = [p["pipeline_id"] for p in validated_upacks]

    tok_spec = bench_quotes.tokeniser_spec_for_preset(tok_preset)
    tok_spec["symbols"] = scratch_planner.control_tokens_for(
        ctrl_std,
        tool_calling=tool_calling,
        reasoning=reasoning,
    )

    spec: dict[str, Any] = {
        "name": name,
        "seed": 42,
        "fitout": "pretrain",
        "scratch": True,
        "ship": f"{hull['model']['preset']}/scratch",
        "gpu": sel_q["gpu"],
        "cards": sel_q["cards"],
        "data": data_block,
        "tokeniser": tok_spec,
        "model": copy.deepcopy(hull["model"]),
        "optim": copy.deepcopy(hull["optim"]),
        "phases": _scratch_three_stage_phases(
            "custom",
            dict(hull["model"]),
            shares,
            total_tokens_override=target_tokens,
        ),
        "execution": {
            "kernels": "auto",
            "dist_strategy": "auto",
            "grad_comm_dtype": "bf16",
            "sync_every": 16,
            "ema_device": "cpu",
            "defer_generative_evals": True,
            "tensor_core_align": 128,
        },
    }
    tools = _tools(choices.get("tools"))
    if tools:
        spec["tools"] = {"set": tools}
    raw_residency = choices.get("residency")
    if raw_residency is not None and str(raw_residency).strip() != "":
        res_val = str(raw_residency).strip().lower()
        if res_val not in ("any", "au-only"):
            raise ComposeError("residency", f"unknown residency {raw_residency!r}; choose 'any' or 'au-only'")
        spec["residency"] = res_val
    return spec


def _describe_continuous_scratch(
    choices: dict[str, Any],
    target_params: int,
    *,
    owner: str | None = None,
) -> dict[str, Any]:
    from nothingup.viable import scratch_planner

    licence = _licence(choices.get("licence")) or "commercial"
    hull = scratch_planner.synthesize_hull(target_params)
    regime = str(choices.get("token_regime") or "competitive").strip().lower()
    budgets = scratch_planner.competitive_token_budgets(hull["actual_params"])
    raw_toks = choices.get("target_tokens")
    target_tokens = (
        int(round(float(raw_toks)))
        if raw_toks not in (None, "")
        else int((budgets.get(regime) or budgets["competitive"])["tokens"])
    )
    comp_tier = _compute_tier(choices.get("compute_tier")) or "balanced"
    quotes = scratch_planner.estimate_continuous_quotes(
        params=hull["actual_params"],
        target_tokens=target_tokens,
        selected_tier=comp_tier,
    )
    t1 = int(round(target_tokens * 0.80))
    t2 = int(round(target_tokens * 0.90))
    curriculum_desc = [
        {"stage": 1, "name": "stage1_foundation", "context": 2048, "tokens": t1, "share_pct": 80},
        {"stage": 2, "name": "stage2_mid_context", "context": 4096, "tokens": t2 - t1, "share_pct": 10},
        {"stage": 3, "name": "stage3_long_anneal", "context": 8192, "tokens": target_tokens - t2, "share_pct": 10},
    ]
    return {
        "model_class": hull["class_label"].lower(),
        "class": {
            "id": f"custom-{hull['model']['preset']}",
            "title": f"{hull['class_label']} ({hull['model']['preset'].upper()})",
            "slug": f"custom-{hull['model']['preset']}",
            "size": hull["model"]["preset"],
            "model_key": hull["model"]["preset"],
        },
        "base": {
            "id": "scratch",
            "label": "From scratch",
            "status": "scratch",
            "licence_track": licence,
            "variant": {},
            "shape_label": f"4:1 GDN + NoPE ({hull['model']['layers']}L × {hull['model']['width']}w)",
        },
        "from_scratch": True,
        "hull": hull,
        "purposes": _parse_str_list(choices.get("purposes"), "purposes"),
        "domain_tags": _parse_str_list(choices.get("domain_tags"), "domain_tags"),
        "target_tokens": target_tokens,
        "token_regime": regime,
        "compute_tier": comp_tier,
        "tokeniser": hull["tokeniser_preset"],
        "quotes": quotes,
        "curriculum": curriculum_desc,
        "licence": {
            "intent": licence,
            "licence_track": licence,
            "effective": "commercial_permissive" if licence == "commercial" else "cc-by-nc-4.0",
            "requires_approval": False,
            "note": (
                "Random weights trained only on commercial-permissive Library bookcases — no CC BY-NC terms inherited."
                if licence == "commercial"
                else "Open for non-commercial research and educational use with attribution (CC BY-NC 4.0)."
            ),
        },
        "sailable": True,
        "sailable_reason": None,
        "chooses": list(CHOICES),
    }


def compose(choices: dict[str, Any], *, owner: str | None = None) -> dict[str, Any]:
    """The full spec for a student's choices. Raises `ComposeError` naming the field that failed.

    `from_scratch: true` starts her at random weights instead of from a released base: the class still supplies the
    hull, the tokeniser and the optimiser (a Beginner does not choose a shape), but nothing is inherited from a
    checkpoint, so the passport must say `scratch` and not name a base it did not use.
    """
    target_params = _parse_target_params(choices.get("target_params"))
    if target_params is not None:
        return _compose_continuous_scratch(choices, target_params, owner=owner)
    licence = _licence(choices.get("licence"))
    resolved_cid = _resolve_class_id(choices)
    scratch = bool(choices.get("from_scratch"))
    if scratch:
        cls = _lookup_class(resolved_cid or "") if resolved_cid else None
        if cls is None:
            raise ComposeError("class_id", f"unknown class {str(resolved_cid or '')!r}")
        wanted = str(choices.get("base_id") or "").strip()
        if wanted:
            base = cls.base(wanted)
            if base is None:
                raise ComposeError(
                    "base_id",
                    f"base {wanted!r} does not belong to {cls.title}; choose from "
                    + ", ".join(b.id for b in cls.bases),
                )
        else:
            base = cls.recommended(licence_track=licence) or cls.recommended()
        if base is None:
            raise ComposeError("class_id", f"class {cls.id!r} has no bases to take a hull from")
    else:
        if resolved_cid in _STARTER_CLASSES:
            cls = _STARTER_CLASSES[resolved_cid]
            raise ComposeError(
                "from_scratch",
                f"Nothing Up has no released base checkpoint for {cls.title} yet; choose 'From scratch' to configure and inspect this class",
            )
        cls, base = base_for(
            str(choices.get("base_id") or "") or None,
            resolved_cid,
            licence=licence,
        )
    template = base.template_spec()
    if not isinstance(template, dict) or not template:
        raise ComposeError(
            "base_id",
            f"base {base.id!r} carries no spec to compose from; check fleet.ship_bases.run_spec_id",
        )

    name = str(choices.get("name") or "").strip()
    if not name:
        raise ComposeError("name", "she needs a name")
    if len(name) > 80:
        raise ComposeError("name", "keep the name under 80 characters")

    spec: dict[str, Any] = copy.deepcopy(template)
    # Strip base-level charter / run-identity fields so student specs hash to their own content-addressed run_id
    for base_only_key in ("chartered", "goal", "question", "sop"):
        spec.pop(base_only_key, None)
    spec["name"] = name
    # Ensure the chosen base's own frozen model block is authoritative
    if base.model:
        spec["model"] = copy.deepcopy(base.model)
    spec["ship"] = f"{cls.slug}/{'scratch' if scratch else base.id}"
    if scratch:
        spec.pop("seeded_from", None)
        spec["fitout"] = "pretrain"
        spec["scratch"] = True

    shares = _shares(choices.get("shares"))
    verticals = _verticals(choices.get("verticals"))
    other_vert = _other_vertical(choices.get("other_vertical")) if "other" in verticals else None
    raw_upacks = _user_packs(choices.get("user_packs"))
    validated_upacks: list[dict[str, Any]] = []
    if raw_upacks:
        from nothingup.viable import content_pipelines

        try:
            validated_upacks = content_pipelines.validate_user_packs_for_spec(
                raw_upacks,
                caller_username=owner,
                licence=licence,
            )
        except content_pipelines.PipelineError as exc:
            raise ComposeError("user_packs", str(exc)) from exc
    comp_tier = _compute_tier(choices.get("compute_tier"))

    # When Beginner Bench omits manual wing sliders (`shares`), fill optimal diet automatically when licence/verticals/user_packs set.
    if not shares and (licence or verticals or validated_upacks):
        shares = _auto_shares(verticals or (["health"] if validated_upacks else []))

    if shares or licence or verticals or validated_upacks:
        data = dict(spec.get("data") or {})
        # Replace any raw pretrain stage CSVs inherited from the base's RunSpec with clean shares-based selection
        for raw_stage_key in ("stages", "mix", "opt_in"):
            data.pop(raw_stage_key, None)
        data.setdefault("recipe", "english")
        data.setdefault("passes", 1)
        if shares:
            data["shares"] = shares
        if licence:
            data["licence"] = licence
        if verticals:
            data["verticals"] = verticals
        if other_vert:
            data["other_vertical"] = other_vert
        if validated_upacks:
            data["user_packs"] = [p["pipeline_id"] for p in validated_upacks]
        spec["data"] = data

    if comp_tier:
        from nothingup.viable import bench_quotes

        gpu_name, card_count = bench_quotes.tier_hardware(cls.slug, scratch=scratch, compute_tier=comp_tier)
        spec["gpu"] = gpu_name
        spec["cards"] = card_count

    from nothingup.viable import bench_quotes

    base_tok_preset = (
        base.tokeniser_preset
        if (not scratch and base.tokeniser_preset in bench_quotes.TOKENISER_PRESETS)
        else bench_quotes.default_tokeniser_id_for_class(cls.slug)
    )
    raw_tok = choices.get("tokeniser")
    if scratch and (raw_tok is None or raw_tok == ""):
        # From-scratch Beginner/Intermediate runs start on the class's default tokeniser unless overridden
        spec["tokeniser"] = bench_quotes.tokeniser_spec_for_preset(
            base_tok_preset,
            dict(spec.get("tokeniser") or {}),
        )
    elif raw_tok is not None and raw_tok != "":
        try:
            tok_preset = bench_quotes.normalise_tokeniser_preset(
                raw_tok,
                cls.slug,
                default_preset=base_tok_preset,
            )
        except ValueError as exc:
            raise ComposeError("tokeniser", str(exc)) from exc
        if tok_preset != base_tok_preset:
            if not scratch:
                def_label = bench_quotes.TOKENISER_PRESETS[base_tok_preset]["short_label"]
                sel_label = bench_quotes.TOKENISER_PRESETS[tok_preset]["label"]
                raise ComposeError(
                    "tokeniser",
                    f"fine-tuning {base.label} must keep its trained tokeniser ({def_label}); "
                    f"choose 'Create completely from scratch' to build with {sel_label}",
                )
            spec["tokeniser"] = bench_quotes.tokeniser_spec_for_preset(
                tok_preset,
                dict(spec.get("tokeniser") or {}),
            )

    if scratch:
        spec["phases"] = _scratch_three_stage_phases(cls.slug, dict(spec.get("model") or {}), shares)

    tools = _tools(choices.get("tools"))
    if tools:
        spec["tools"] = {"set": tools}
    elif "tools" in spec:
        spec.pop("tools")

    repair = repair_targets.normalise(choices.get("repair") if isinstance(choices.get("repair"), dict) else None)
    if repair is not None:
        problems = repair_targets.violations(repair)
        if problems:
            raise ComposeError("repair", "; ".join(problems))
        spec["repair"] = repair
    elif "repair" in spec:
        spec.pop("repair")

    teach = choices.get("teach")
    if isinstance(teach, dict) and teach:
        wire_teach(spec, teach)

    raw_residency = choices.get("residency")
    if raw_residency is not None and str(raw_residency).strip() != "":
        res_val = str(raw_residency).strip().lower()
        if res_val not in ("any", "au-only"):
            raise ComposeError("residency", f"unknown residency {raw_residency!r}; choose 'any' or 'au-only'")
        spec["residency"] = res_val

    raw_provider = choices.get("provider")
    if raw_provider is not None and str(raw_provider).strip() != "":
        prov_val = str(raw_provider).strip().lower()
        if prov_val not in ("auto", "vast", "au-dc", "azure-au", "nci-gadi", "pawsey-setonix"):
            raise ComposeError(
                "provider",
                f"unknown provider {raw_provider!r}; choose 'auto', 'vast', 'au-dc', 'azure-au', 'nci-gadi' or 'pawsey-setonix'",
            )
        if spec.get("residency") == "au-only" and prov_val == "vast":
            raise ComposeError("provider", "residency 'au-only' cannot run on provider 'vast'")
        spec["provider"] = prov_val

    return spec


def wire_teach(spec: dict[str, Any], teach: dict[str, Any]) -> dict[str, Any]:
    """Put a `teach` block on a composed spec (3 December, the Factory teaching plan).

    On a voyage with an RL leg (a `rocket-rlvr` fit-out, or a base whose charter carries an `rl` block) the teach
    block's code checks join the RL block's verifiers, so the checks that kept a lesson also reward her for it; the
    base's own verifiers are kept. (The runner scores each prompt by its own
    task, grpo_torch.composite_reward; `rl.verifiers` records which checks the voyage leans on.) The held-out scan is
    a gate, not a reward, so it is not carried over.
    """
    from pydantic import ValidationError

    from nothingup.kernel import spec as spec_mod
    from nothingup.viable import teaching

    try:
        t = spec_mod.TeachSpec.model_validate(teach)
    except ValidationError as e:
        raise ComposeError("teach", spec_mod.format_validation_error(e)) from None
    spec["teach"] = t.model_dump(mode="json", exclude_none=True)
    fitout = spec.get("fitout")
    key = fitout.get("key") if isinstance(fitout, dict) else fitout
    # A base's charter may carry its RL block without a fit-out label (Edith's Gate A1 does), so an `rl` block is
    # enough. The base's own verifiers stay: the teach checks are added after them, never put in their place.
    if key == "rocket-rlvr" or isinstance(spec.get("rl"), dict):
        rl = dict(spec.get("rl") or {})
        had = [str(v) for v in (rl.get("verifiers") or [])]
        rl["verifiers"] = had + [v for v in teaching.sieve_for(t) if v != "heldout_leak" and v not in had]
        rl.setdefault("prompt_source", "teach")
        spec["rl"] = rl
    return spec


def sailable_status(cls: ship_registry.ShipClass, *, scratch: bool) -> tuple[bool, str | None]:
    """Whether a composed spec in `cls` can currently be queued to sail on GPU lanes."""
    if cls.id in _STARTER_CLASSES:
        return (
            False,
            f"{cls.title} ({cls.size.upper()}) can be configured and inspected now; GPU training lanes above 70M unlock once Edith Cowan (70M) clears Gate B.",
        )
    if bool((cls.defaults or {}).get("locked")):
        return (
            False,
            f"{cls.title} ({cls.size.upper()}) is inspectable now, with GPU hiring gated until Edith Cowan (70M) clears Gate B.",
        )
    return (True, None)


def describe(choices: dict[str, Any], *, owner: str | None = None) -> dict[str, Any]:
    """What the choice means, before it is run: the class, the base (or scratch), licence and sailability."""
    target_params = _parse_target_params(choices.get("target_params"))
    if target_params is not None:
        return _describe_continuous_scratch(choices, target_params, owner=owner)
    scratch = bool(choices.get("from_scratch"))
    licence = _licence(choices.get("licence"))
    resolved_cid = _resolve_class_id(choices)
    if scratch:
        cls = _lookup_class(resolved_cid or "") if resolved_cid else None
        if cls is None:
            raise ComposeError("base_id", f"unknown class {str(resolved_cid or '')!r}")
        wanted = str(choices.get("base_id") or "").strip()
        base = (cls.base(wanted) if wanted else None) or cls.recommended(licence_track=licence) or cls.recommended()
        if base is None:
            raise ComposeError("base_id", f"class {cls.id!r} has no bases")
    else:
        cls, base = base_for(
            str(choices.get("base_id") or "") or None,
            resolved_cid,
            licence=licence,
        )
    raw_mc = str(choices.get("model_class") or "").strip().lower()
    if raw_mc == "robotics":
        raw_mc = "edge"
    model_class = raw_mc or SHIP_CLASS_TO_MODEL_CLASS.get(cls.slug)
    verticals = _verticals(choices.get("verticals"))
    other_vert = _other_vertical(choices.get("other_vertical")) if "other" in verticals else None
    raw_upacks = _user_packs(choices.get("user_packs"))
    upack_details: list[dict[str, Any]] = []
    if raw_upacks:
        from nothingup.viable import content_pipelines

        try:
            upack_details = [
                {
                    "pipeline_id": p["pipeline_id"],
                    "name": p["name"],
                    "region": p["region"],
                    "vertical": p["vertical"],
                    "licence_id": p["effective_licence"],
                    "tokens": (p.get("stats") or {}).get("primary_tokens", 0),
                }
                for p in content_pipelines.validate_user_packs_for_spec(
                    raw_upacks,
                    caller_username=owner,
                    licence=licence,
                )
            ]
        except content_pipelines.PipelineError as exc:
            raise ComposeError("user_packs", str(exc)) from exc
    comp_tier = _compute_tier(choices.get("compute_tier")) or "balanced"
    can_sail, sail_note = sailable_status(cls, scratch=scratch)

    from nothingup.viable import bench_quotes

    base_tok_preset = (
        base.tokeniser_preset
        if (not scratch and base.tokeniser_preset in bench_quotes.TOKENISER_PRESETS)
        else bench_quotes.default_tokeniser_id_for_class(cls.slug)
    )
    try:
        tok_preset = bench_quotes.normalise_tokeniser_preset(
            choices.get("tokeniser"),
            cls.slug,
            default_preset=base_tok_preset,
        )
    except ValueError as exc:
        raise ComposeError("tokeniser", str(exc)) from exc

    quotes_payload = bench_quotes.build_quotes(
        class_slug=cls.slug,
        scratch=scratch,
        verticals=verticals,
        other_vertical=other_vert,
        selected_tier=comp_tier,
        base_id=None if scratch else base.id,
        tokeniser_preset=tok_preset,
        owner=owner,
    )
    tok_stats = bench_quotes.build_tokeniser_stats(
        class_slug=cls.slug,
        verticals=verticals,
        preset_id=tok_preset,
        selected_tier=comp_tier,
        scratch=scratch,
        base_id=None if scratch else base.id,
        default_preset=base_tok_preset,
    )
    eff_track = ship_registry.combine_licence_tracks(None if scratch else base.licence_track, licence)
    if licence == "commercial":
        if scratch or base.licence_track == "commercial":
            lic_desc = {
                "intent": "commercial",
                "licence_track": eff_track,
                "effective": "commercial_permissive",
                "requires_approval": False,
                "note": (
                    "Random weights trained only on commercial-permissive Library shelves — no CC BY-NC terms inherited."
                    if scratch
                    else f"Fine-tuning commercial-track {base.label} on commercial-permissive shelves — zero CC BY-NC contamination."
                ),
            }
        else:
            lic_desc = {
                "intent": "commercial",
                "licence_track": eff_track,
                "effective": "cc-by-nc-4.0-approval-required",
                "requires_approval": True,
                "note": (
                    "Fine-tuning a research-track base checkpoint inherits its CC BY-NC 4.0 licence: "
                    "commercial release requires prior written approval from Nothing Up (/licensing)."
                ),
            }
    elif licence == "research":
        lic_desc = {
            "intent": "research",
            "licence_track": eff_track,
            "effective": "cc-by-nc-4.0",
            "requires_approval": False,
            "note": "Open for non-commercial research and educational use with attribution (CC BY-NC 4.0).",
        }
    else:
        lic_desc = None

    t1, t2, t3 = _SCRATCH_TOKEN_BUDGETS.get(cls.slug, (64_000_000_000, 72_000_000_000, 80_000_000_000))
    curriculum_desc = (
        [
            {"stage": 1, "name": "stage1_foundation", "context": 2048, "tokens": t1, "share_pct": 80},
            {"stage": 2, "name": "stage2_mid_context", "context": 4096, "tokens": t2 - t1, "share_pct": 10},
            {"stage": 3, "name": "stage3_long_anneal", "context": 8192, "tokens": t3 - t2, "share_pct": 10},
        ]
        if scratch
        else None
    )

    return {
        "model_class": model_class,
        "class": {"id": cls.id, "title": cls.title, "slug": cls.slug, "size": cls.size, "model_key": cls.model_key},
        "base": (
            {"id": "scratch", "label": "From scratch", "status": "scratch", "licence_track": eff_track, "variant": {}, "shape_label": base.label}
            if scratch
            else {
                "id": base.id,
                "label": base.label,
                "status": base.status,
                "licence_track": base.licence_track,
                "tokeniser_id": base.tokeniser_id,
                "tokeniser_preset": base.tokeniser_preset,
                "variant": base.variant,
            }
        ),
        "from_scratch": scratch,
        "verticals": verticals,
        "user_packs": [u["pipeline_id"] for u in upack_details],
        "user_pack_details": upack_details,
        "compute_tier": comp_tier,
        "tokeniser": tok_preset,
        "tokeniser_stats": tok_stats,
        "quotes": quotes_payload,
        "curriculum": curriculum_desc,
        "licence": lic_desc,
        "sailable": can_sail,
        "sailable_reason": sail_note,
        "chooses": list(CHOICES),
    }
