"""Live Factory Shipbuilder API (`/api/factory/templates`, `/api/factory/inspect`, `/api/factory/register`)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nothingup.app.dash.routes._router import build_router, caller
from nothingup.eval import heldout_leak
from nothingup.kernel import curriculum, execution, paths
from nothingup.kernel import spec as spec_mod
from nothingup.viable import spec_store, spec_tiers, store


def _registered_specs_dir() -> Path:
    override = os.environ.get("NOTHINGUP_FACTORY_SPECS_DIR")
    if override:
        return Path(override)
    return paths.data_dir() / "factory_specs"


def _chartered_70m_c30_spec() -> dict[str, Any] | None:
    """Return the exact chartered Edith Cowan Base B (`70m@c30`) commercial-clean spec if present on disk or in DB."""
    p = paths.resolve("specs/voyages/70m@c30.json")
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                return doc
        except (OSError, ValueError):
            pass
    try:
        doc = spec_store.get_spec("70m@c30")
        if isinstance(doc, dict):
            return doc
    except Exception:  # noqa: BLE001
        pass
    return None


def _templates() -> list[dict[str, Any]]:
    chartered_c30 = _chartered_70m_c30_spec()
    templates: list[dict[str, Any]] = [
        {
            "id": "70m-c29-baseline",
            "title": "Edith Cowan 70m@c29 (Baseline Control)",
            "size": "70m",
            "locked": False,
            "gate": "Control",
            "spec": {
                "name": "70m@c29-control",
                "seed": 42,
                "data": {"recipe": "english", "passes": 1},
                "tokeniser": {"vocab": 16384},
                "model": {
                    "family": "gpt",
                    "preset": "50m",
                    "layers": 8,
                    "width": 640,
                    "heads": 8,
                    "kv_heads": 4,
                    "context": 4096,
                    "mixer": "parallel",
                    "mamba": {"d_state": 64},
                    "mtp": 2,
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "rope",
                    "qk_norm": True,
                    "doc_mask": True,
                },
                "optim": {
                    "lr": 1e-3,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.1,
                    "grad_clip": 1.0,
                    "batch_tokens": 65536,
                    "schedule": "wsd-slope",
                },
            },
        },
        {
            "id": "70m-edith-a1-rlvr",
            "title": "Gate A1: Edith 70m@c29 600-Step Rocket RLVR Sprint",
            "size": "70m",
            "locked": False,
            "gate": "Gate A",
            "spec": {
                "name": "70m@c29-a1-rocket-rlvr",
                "seed": 42,
                "data": {"recipe": "english", "passes": 1},
                "tokeniser": {"vocab": 16384},
                "model": {
                    "family": "gpt",
                    "preset": "50m",
                    "layers": 8,
                    "width": 640,
                    "heads": 8,
                    "kv_heads": 4,
                    "context": 4096,
                    "mixer": "parallel",
                    "mamba": {"d_state": 64},
                    "mtp": 2,
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "rope",
                    "qk_norm": True,
                    "doc_mask": True,
                },
                "optim": {
                    "lr": 1e-5,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.01,
                    "grad_clip": 1.0,
                    "batch_tokens": 16384,
                },
                "execution": {
                    "kernels": "auto",
                    "dist_strategy": "auto",
                    "grad_comm_dtype": "bf16",
                    "sync_every": 16,
                    "ema_device": "auto",
                    "defer_generative_evals": True,
                },
                "rl": {
                    "mode": "rft_then_grpo",
                    "steps": 600,
                    "group_size": 16,
                    "max_turns": 3,
                    "clip_eps": 0.2,
                    "clip_eps_high": 0.28,
                    "kl_beta": 0.01,
                    "dr_grpo": True,
                    "staleness_max": 4,
                    "sync_weights_every": 2,
                    "filter_zero_var": True,
                    "tis_cap": 4.0,
                    "verifiers": ["v8_sandbox", "ontology_v2", "json_schema_ast", "when2call_restraint", "au_ratings"],
                },
            },
        },
        {
            "id": "70m-olmicro-4to1-gdn-nope",
            "title": "Gate B: Edith Cowan Base B (4:1 GDN+NoPE hd=128 + Unified 32k + Commercial)",
            "size": "70m",
            "locked": False,
            "gate": "Gate B",
            "spec": {
                "name": "70m@c30-olmicro-4to1-gdn-nope",
                "seed": 42,
                "gpu": "RTX 5090",
                "cards": 2,
                "data": {
                    "licence": "commercial",
                    "recipe": "english",
                    "passes": 1,
                    "clean": "unwrap-v2",
                    "refuse": [
                        "lists/hole-cards.csv",
                        "lists/hole-cards-v2.csv",
                        "lists/hole-cards-unseen.csv",
                        "lists/hole-cards-au.csv",
                    ],
                },
                "tokeniser": {
                    "kind": "byte-bpe",
                    "id": "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
                    "vocab": 32768,
                    "byte_fallback": True,
                    "train_on": "lists/unified-32k-tokeniser-v1.csv",
                },
                "model": {
                    "family": "gpt",
                    "preset": "70m",
                    "backend": "torch",
                    "layers": 10,
                    "width": 576,
                    "heads": 8,
                    "kv_heads": 2,
                    "head_dim": 128,
                    "ffn_ratio": 3.3333,
                    "context": 2048,
                    "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
                    "attn_gate": "softplus",
                    "value_residual": True,
                    "feed_forward": "swiglu",
                    "norm": "rmsnorm",
                    "positions": "nope",
                    "qk_norm": True,
                    "doc_mask": True,
                    "mtp": 1,
                },
                "optim": {
                    "name": "adamw+muon",
                    "lr": 6e-4,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.1,
                    "grad_clip": 1.0,
                    "precision": "bf16",
                    "batch_tokens": 65536,
                    "micro_batch": 32768,
                    "warmup_steps": 2000,
                    "schedule": "wsd-slope",
                    "z_loss": 1e-4,
                    "mtp_weight": 0.3,
                    "ema": {"decay": 0.9999, "start_frac": 0.90, "every_steps": 1},
                    "muon": {
                        "lr": 0.002,
                        "momentum": 0.95,
                        "rms_match": True,
                        "decoupled_wd": True,
                        "weight_decay": 0.05,
                    },
                    "decision_loss": {
                        "weight": 0.05,
                        "slots": [
                            {
                                "trigger_token": "<rate>",
                                "classes": ["<G>", "<PG>", "<M>", "<MA15+>", "<R18+>", "<X18+>", "<RC>"],
                                "ordered": True,
                                "emd_weight": 0.25,
                                "label_smoothing": 0.02,
                            }
                        ],
                    },
                },
                "execution": {
                    "kernels": "auto",
                    "dist_strategy": "auto",
                    "grad_comm_dtype": "bf16",
                    "sync_every": 16,
                    "ema_device": "auto",
                    "defer_generative_evals": True,
                    "tensor_core_align": 64,
                },
                "phases": curriculum.olmicro_three_stage_preset(use_drope=True),
            },
        },
        {
            # Fred Emery is the 500m since 10 December (decision 605); the shape is the 500m screen's arm 1 until it picks
            "id": "500m-fred-emery-locked",
            "title": "Fred Emery (500M) — Locked Behind Edith 70M Gates",
            "size": "500m",
            "locked": True,
            "gate": "Locked until Edith Cowan (70M) Gate A & Gate B clear",
            "spec": {
                "name": "500m@c1-fred-emery",
                "seed": 42,
                "gpu": "RTX 5090",
                "cards": 4,
                "data": {"recipe": "english", "passes": 1},
                "tokeniser": {"vocab": 32768},
                "model": {
                    "family": "gpt",
                    "preset": "500m",
                    "layers": 20,
                    "width": 1280,
                    "heads": 10,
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
                    "mtp": 1,
                },
                "optim": {
                    "lr": 6e-4,
                    "betas": [0.9, 0.95],
                    "weight_decay": 0.1,
                    "grad_clip": 1.0,
                    "batch_tokens": 262144,
                    "micro_batch": 32768,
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
        },
    ]
    if chartered_c30 is not None:
        templates.insert(
            0,
            {
                "id": "70m-c30-edith-base-b",
                "title": "Edith Cowan Base B · 70m@c30 (Chartered Commercial · Unified 32k · 48B)",
                "size": "70m",
                "locked": False,
                "gate": "Chartered Base B",
                "spec": chartered_c30,
            },
        )
    return templates


def api_factory_templates() -> dict[str, Any]:
    return {"templates": _templates()}


def api_factory_ship_classes() -> dict[str, Any]:
    """The ship classes and their bases, as rows (2 December).

    The page reads this instead of a TypeScript literal, so a fourth class is an insert rather than a release. The
    payload is small (three classes), so there is no per-id read: one call fills the builder's whole picker.
    """
    from nothingup.viable import ship_registry

    try:
        classes = ship_registry.classes()
    except store.StoreDown as exc:
        return {"classes": [], "available": False, "reason": f"registry store is down: {exc}"}
    return {"classes": [c.as_dict() for c in classes], "available": True}


def api_factory_ship_class_detail(class_id: str) -> dict[str, Any]:
    """One class with its bases. Unused by the Bench (it reads the whole ladder at once) but the route the registry
    page will want; kept small so it is cheap to serve."""
    from nothingup.viable import ship_registry

    cls = ship_registry.class_by_id(class_id)
    if cls is None:
        return {"error": f"unknown class {class_id!r}"}
    return {"class": cls.as_dict()}


_QUOTA_TTL = 30.0
_QUOTA_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _cached_training_quota(username: str, *, fresh: bool = False) -> dict[str, Any]:
    now = time.monotonic()
    if not fresh:
        hit = _QUOTA_CACHE.get(username)
        if hit is not None and (now - hit[0]) < _QUOTA_TTL:
            return dict(hit[1])
    from nothingup.app.dash import cost

    q = cost.training_quota_payload(username)
    _QUOTA_CACHE[username] = (now, q)
    return dict(q)


def _invalidate_quota(username: str | None = None) -> None:
    if username:
        _QUOTA_CACHE.pop(username, None)
    else:
        _QUOTA_CACHE.clear()


def post_factory_compose(body: dict[str, Any]) -> dict[str, Any]:
    """Compose a runnable spec from a student's choices, and inspect it (2 December).

    This is the Bench's whole server: the base supplies the hull, optimiser and tokeniser, the student supplies a
    name, a diet, tools and (for a fine-tune) a repair target, and what comes back is an ordinary `RunSpec` — so
    `inspect`, `register`, the queue and the passport need no second code path.
    """
    from nothingup.viable import spec_compose

    who = caller()
    choices = body.get("spec") if isinstance(body.get("spec"), dict) else body
    allowed = set(spec_compose.CHOICES) | {"class_id"}
    if spec_tiers.normalise(body.get("mode")) != "beginner":
        allowed |= set(spec_compose.INTERMEDIATE_CHOICES)
    choices = {k: v for k, v in choices.items() if k in allowed}
    try:
        spec = spec_compose.compose(choices, owner=who)
    except spec_compose.ComposeError as exc:
        return {"valid": False, "errors": [str(exc)], "field": exc.field}
    except store.StoreDown as exc:
        return {"valid": False, "errors": [f"registry store is down: {exc}"]}

    # A diet the Library cannot satisfy under the chosen licence is refused here, where the builder is looking.
    data_block = spec.get("data") or {}
    shares = data_block.get("shares")
    if shares:
        from nothingup.corpus import library_eligibility

        try:
            bad = library_eligibility.missing_wings(
                {str(k): float(v or 0.0) for k, v in dict(shares).items()},
                licence=data_block.get("licence"),
            )
        except (TypeError, ValueError):
            bad = []
        if bad:
            return {
                "valid": False,
                "errors": [f"the Library has no eligible content under that licence for {', '.join(bad)}"],
                "field": "shares",
                "spec": spec,
            }

    # The composed spec carries the base's hull, so its tiers are judged as the yard's; the teach block is judged in
    # the founder's own mode (an Intermediate teacher must sit in the band).
    inspection = post_factory_inspect({"spec": spec, "mode": "advanced", "teach_mode": spec_tiers.normalise(body.get("mode"))})
    desc = spec_compose.describe(choices, owner=who)

    req_usd = float(((desc.get("quotes") or {}).get("selected_quote") or {}).get("total_usd") or 0.0)
    credits_info: dict[str, Any] = {
        "logged_in": bool(who),
        "required_usd": round(req_usd, 2),
        "buy_credits_url": "/settings/billing",
    }
    if who:
        try:
            q_payload = _cached_training_quota(who)
            rem_usd = float(q_payload.get("remaining_usd") or 0.0)
            quota_usd = float(q_payload.get("quota_usd") or 0.0)
            sufficient = (quota_usd <= 0.0) or (rem_usd >= req_usd)
            credits_info.update(
                {
                    "username": who,
                    "role_label": q_payload.get("role_label") or "Account",
                    "quota_usd": round(quota_usd, 2),
                    "spent_usd": round(float(q_payload.get("spent_usd") or 0.0), 2),
                    "remaining_usd": round(rem_usd, 2),
                    "sufficient": sufficient,
                    "shortfall_usd": round(max(0.0, req_usd - rem_usd), 2) if not sufficient else 0.0,
                }
            )
        except Exception:  # noqa: BLE001
            credits_info.update({"username": who, "sufficient": True, "shortfall_usd": 0.0})

    return {
        "valid": bool(inspection.get("valid")),
        "errors": inspection.get("errors") or [],
        "spec": spec,
        "inspection": inspection,
        "describe": desc,
        "credits": credits_info,
        "sailable": desc.get("sailable", True),
        "sailable_reason": desc.get("sailable_reason"),
    }


def api_factory_jobs() -> dict[str, Any]:
    """The caller's own jobs on the queue, with the queue's size (2 December).

    Authorisation is the account, not the payload: a line belongs to the username the cookie proved, and another
    student's job is not returned at all — not filtered in the page, absent from the answer.
    """
    from nothingup.viable import jobs

    who = caller()
    if not who:
        return {"jobs": [], "error": "log in first", "login": True}
    try:
        rows, queue = jobs.mine(who)
    except store.StoreDown as exc:
        return {"jobs": [], "queue": {}, "error": f"queue store is down: {exc}"}
    return {"jobs": rows, "queue": queue, "username": who}


def post_factory_jobs_cancel(body: dict[str, Any]) -> dict[str, Any]:
    """Cancel one of the caller's jobs. Another caller's job answers exactly as a missing one does."""
    from nothingup.viable import jobs

    who = caller()
    if not who:
        return {"cancelled": False, "error": "log in first", "login": True}
    job_id = str(body.get("job_id") or "").strip()
    if not job_id:
        return {"cancelled": False, "error": "job_id is required"}
    try:
        return jobs.cancel(job_id, who)
    except store.StoreDown as exc:
        return {"cancelled": False, "error": f"queue store is down: {exc}"}


def api_factory_repairs() -> dict[str, Any]:
    """The repair targets a fine-tune can be aimed at (2 December): the student's question, not the pipeline's stage."""
    from nothingup.viable import repair_targets

    return {"targets": repair_targets.catalogue(), "methods": list(repair_targets.METHODS)}


def api_factory_library_eligibility(q: dict[str, Any] | None = None) -> dict[str, Any]:
    """Which Library wings, collections and vertical packs are eligible for `(model_class, licence, verticals)`."""
    from nothingup.corpus import library_eligibility

    q = q or {}
    try:
        return library_eligibility.evaluate(
            model_class=q.get("model_class") or None,
            licence=q.get("licence") or None,
            verticals=q.get("verticals") or None,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"could not read the Library document: {exc}"}


def api_factory_modes() -> dict[str, Any]:
    """The three surfaces, and which spec fields each may set (2 December). Public: it is the page's own contract."""
    from nothingup.viable import spec_tiers as tiers

    return {"modes": tiers.policy()}


def post_factory_inspect(body: dict[str, Any]) -> dict[str, Any]:
    """Sub-30ms `meta`-device preflight inspection: schema, param parity, FP8 coverage, alignment, leak gate.

    Carries a `mode` (beginner | intermediate | advanced, default advanced) and refuses any field that mode may not
    set, before the model is built: the page hides those inputs, but a hidden input is not a gate.
    """
    t0 = time.perf_counter()
    spec_in = body.get("spec")
    raw: dict[str, Any] = spec_in if isinstance(spec_in, dict) else body
    errors: list[str] = []

    try:
        violations = spec_tiers.violations(raw, str(body.get("mode") or "advanced"))
    except ValueError as exc:
        return {"valid": False, "errors": [str(exc)], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}
    if violations:
        return {
            "valid": False,
            "errors": violations,
            "mode": str(body.get("mode") or "advanced"),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    try:
        rs = spec_mod.RunSpec.from_dict(raw)
    except ValidationError as err:
        return {
            "valid": False,
            "errors": [spec_mod.format_validation_error(err)],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    spec_dict = rs.to_raw_dict()
    vocab = int((spec_dict.get("tokeniser") or {}).get("vocab") or 16384)
    params_info: dict[str, Any] = {}
    exec_info: dict[str, Any] = {}
    rl_memory: dict[str, Any] | None = None
    try:
        import torch

        from nothingup.kernel import pocket_rl, quant_train, train_torch

        m = dict(spec_dict.get("model") or {})
        m.setdefault("family", "gpt")
        m.setdefault("preset", "7m")
        m.setdefault("context", 2048)
        probe_spec = {**spec_dict, "seed": int(spec_dict.get("seed") or 42), "model": m}
        with torch.device("meta"):
            model = train_torch.build_model(probe_spec, vocab, torch.device("meta"))
            counts = model.parameter_counts()
            n_fp8, n_lin, share = quant_train.fp8_coverage(model)
            prof = execution.resolve_execution_profile(
                probe_spec,
                world_size=int(spec_dict.get("cards") or 1),
                total_params=int(counts.get("total") or 0),
            )
            unaligned = execution.check_tensor_core_alignment(model, prof.tensor_core_align)
            if spec_dict.get("rl") is not None:
                p_cfg = pocket_rl.resolve_pocket_rl_config(
                    probe_spec,
                    total_params=int(counts.get("total") or 0),
                )
                mem = pocket_rl.estimate_rl_memory_bytes(model, p_cfg)
                rl_memory = {
                    **mem,
                    "persistent_gb": round(mem["persistent_bytes"] / (1024**3), 2),
                    "dense_thorp_gb": round(mem["dense_thorp_bytes"] / (1024**3), 2),
                    "external_standard_gb": round(mem["external_standard_bytes"] / (1024**3), 2),
                }
        params_info = {
            "total": int(counts.get("total") or 0),
            "non_embed": int(counts.get("non_embedding") or counts.get("total") or 0),
            "fp8_eligible": n_fp8,
            "fp8_total_linears": n_lin,
            "fp8_coverage": round(float(share), 4),
            "unaligned_linears": unaligned,
        }
        exec_info = prof.to_machine_artifact()
        if unaligned:
            errors.append(f"tensor_core_align violation: {len(unaligned)} unaligned linear(s)")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"meta-device build failed: {exc}")

    from nothingup.viable import repair_targets

    for message in repair_targets.violations(spec_dict.get("repair")):
        errors.append(f"repair: {message}")

    teach_info = _inspect_teach(spec_dict, params_info, str(body.get("teach_mode") or body.get("mode") or "advanced"))
    errors.extend(f"teach: {m}" for m in teach_info.pop("errors", []))

    refuse_msg, warn_msg = heldout_leak.refusal(spec_dict)
    if refuse_msg:
        errors.append(f"leak gate refused: {refuse_msg}")

    phases_summary: list[dict[str, Any]] = []
    warnings: list[str] = []

    # A repair the pipeline cannot yet perform is said out loud rather than recorded and forgotten. The target is
    # valid and the spec is honest about *intending* a fine-tune; what is missing is the data recipe that would
    # carry it out, and a run whose report claims a delta nobody measured would be the worse failure.
    repair = repair_targets.normalise(spec_dict.get("repair"))
    if repair and not repair.get("invalid"):
        warnings.append(
            f"repair target '{repair.get('target')}' is recorded but not yet wired: no data recipe is selected from "
            "it, so this run trains as its fit-out says and no before/after delta is reported"
        )
    if (spec_dict.get("data") or {}).get("licence") == "commercial" and not spec_dict.get("scratch"):
        warnings.append(
            "commercial fine-tune of a Nothing Up base: released Nothing Up bases carry CC BY-NC 4.0, so commercial "
            "release requires prior written approval (/licensing), or train from scratch on commercial-permissive shelves"
        )
    if spec_dict.get("phases"):
        bt = int((spec_dict.get("optim") or {}).get("batch_tokens") or 65536)
        max_tok = max((int((p or {}).get("until_tokens") or 0) for p in spec_dict["phases"] if isinstance(p, dict)), default=0)
        est_steps = max(1000, int(round(max_tok / max(1, bt)))) if max_tok > 0 else 1000
        ctrl = curriculum.CurriculumController.from_spec(spec_dict, total_steps=est_steps)
        phases_summary = [
            {
                "name": p.name,
                "start_step": p.start_step,
                "end_step": p.end_step,
                "context": p.context,
                "positions": p.positions,
                "schedule": p.schedule,
                "min_span_tokens": p.min_span_tokens,
                "max_span_tokens": p.max_span_tokens,
                "short_replay_frac": p.short_replay_frac,
                "atomic_pack": p.atomic_pack,
            }
            for p in ctrl.phases
        ]
        # Non-blocking context-stage supply check against the Library document
        try:
            from nothingup.corpus import context_spans as cs
            from nothingup.corpus import library_doc

            preset = str((spec_dict.get("model") or {}).get("preset") or "70m").lower()
            lib_size = "70m" if preset in ("50m", "70m") else ("7m" if preset in ("7m", "9m") else preset)
            view = library_doc.view()
            reading = (view.get("reading") or {}).get(lib_size)
            if reading and reading.get("tokens_read"):
                voyage_tokens = int(reading["tokens_read"])
                for p in ctrl.phases:
                    if not p.mix_weights:
                        continue
                    frac = (p.end_step - p.start_step) / max(1, ctrl.total_steps)
                    stage_budget = voyage_tokens * frac
                    w_sum = sum(max(0.0, float(v)) for v in p.mix_weights.values()) or 1.0
                    for wkey, wval in p.mix_weights.items():
                        bw = (reading.get("by_wing") or {}).get(wkey)
                        rollup = (bw or {}).get("by_context")
                        if not rollup:
                            continue
                        want = stage_budget * (max(0.0, float(wval)) / w_sum)
                        eligible_u = 0
                        for pack in ("chunkable", "atomic"):
                            sub = rollup.get(pack) or {}
                            keep = cs.eligible_bin_keys(
                                p.context, mode="eligible", packing=pack, stage3_min_tokens=p.min_span_tokens
                            )
                            eligible_u += sum(int((sub.get(bk) or {}).get("tokens") or 0) for bk in keep)
                        if eligible_u > 0 and want > eligible_u * 4:
                            short = int((want - eligible_u * 4) / 4)
                            warnings.append(
                                f"phase {p.name} ({p.context} ctx): wing {wkey!r} needs ~{short:,} more unique "
                                f"eligible tokens to stay within the 4x pass cap"
                            )
        except Exception:  # noqa: BLE001
            pass

    if rl_memory is not None and rl_memory.get("optim_mode") == "pocket":
        raw_lr = (spec_dict.get("optim") or {}).get("lr")
        if raw_lr is not None and float(raw_lr) >= 1e-5:
            warnings.append(
                f"PocketRL ActGRA scales projected updates by sqrt(k/r): optim.lr={float(raw_lr):.2e} is high "
                "(arXiv:2611.37942 Table 6 recommends 1e-6 to 4e-6)"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "run_id": rs.run_id,
        "params": params_info,
        "execution_profile": exec_info,
        **({"rl_memory": rl_memory} if rl_memory is not None else {}),
        "leak_status": {"refusal": refuse_msg, "warning": warn_msg},
        "phases": phases_summary,
        **({"teach": teach_info} if teach_info else {}),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _inspect_teach(spec_dict: dict[str, Any], params_info: dict[str, Any], mode: str) -> dict[str, Any]:
    """A spec's teach block against the catalogue, the band and the licence of every shelf she reads (3 December).

    The student's size is the built model's parameter count, or her preset's when the build failed. A store that is
    down cannot clear a teach block, so it refuses rather than waves it through.
    """
    teach = spec_dict.get("teach")
    if not teach:
        return {}
    from nothingup.viable import teaching, teaching_jobs

    total = int(params_info.get("total") or 0)
    try:
        size_m = total / 1e6 if total else teaching.params_m_of(str((spec_dict.get("model") or {}).get("preset") or ""))
    except ValueError:
        return {"errors": ["the student's size cannot be read (no built model and no preset such as 70m)"]}
    try:
        parts = teaching_jobs.spec_ingredients(spec_dict)
        models = teaching.catalogue()
        errs = teaching.check(teach, student_params_m=size_m, mode=mode, models=models, ingredients=parts)
    except store.StoreDown as exc:
        return {"errors": [f"the teaching catalogue cannot be read ({exc}), so the teach block is not cleared"]}
    cat = teaching.by_id(models)
    for role, mid in (("teacher", teach.get("teacher")), ("grader", teach.get("model_grader"))):
        if mid in cat:
            parts.append(teaching.model_ingredient(role, cat[mid]))
    band = teaching.band_for(size_m)
    return {
        "errors": errs,
        "student_params_m": round(size_m, 3),
        "band": band.as_dict(),
        "sieve": teaching.sieve_for(teach),
        "effective_licence": teaching.effective_licence(parts) if not errs else None,
        "ingredients": [i.as_dict() for i in parts],
    }


# The roles that may put a voyage in the queue (2 December). A learner may inspect and build a spec, but the queue
# is a shared, metered resource; a founder is the student role, and earns registration by having an account.
_REGISTER_ROLES: frozenset[str] = frozenset({"founder", "operator", "auditor", "sovereign"})


def _register_profile() -> dict[str, Any]:
    """The caller's account, read from the login cookie and never from the payload.

    Until 2 December this handler read `body["role"]`, which the caller controls: any logged-in account could post
    `{"role": "sovereign"}` and be treated as one. The perimeter (`auth.needs_login`) proves *a* cookie; the role
    must be the one that cookie's account actually holds.
    """
    from nothingup.app.dash import auth

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    prof = auth.user_profile(who)
    role = str(prof.get("role") or "learner").strip().lower()
    return {"ok": True, "username": who, "role": role, "profile": prof}


def post_factory_register(body: dict[str, Any]) -> dict[str, Any]:
    """Register a voyage, authorised by the caller's account role and monthly training credit."""
    claim = _register_profile()
    if not claim.get("ok"):
        return {"registered": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])

    # A payload role is a client bug at best and a forgery at worst. Refuse it loudly rather than ignore it.
    if "role" in body and str(body.get("role") or "").strip().lower() != role:
        return {
            "registered": False,
            "error": f"the role comes from your login ({who} is {role}); a request may not choose its own",
        }
    if role not in _REGISTER_ROLES:
        return {
            "registered": False,
            "error": f"permission denied: the {role} role cannot register voyages; ask for a founder account",
        }

    # An exhausted month queues nothing. The true charge lands where the GPUs are hired (dash/cost.py), so this is a
    # gate on the door, not the meter.
    quota: dict[str, Any] | None = None
    try:
        from nothingup.app.dash import cost

        quota = cost.training_quota_payload(who)
        if float(quota.get("quota_usd") or 0.0) > 0.0 and float(quota.get("remaining_usd") or 0.0) <= 0.0:
            return {
                "registered": False,
                "error": (
                    f"monthly training credit used up: ${float(quota.get('spent_usd') or 0.0):.2f} of "
                    f"${float(quota.get('quota_usd') or 0.0):.2f} spent"
                ),
                "quota": quota,
                "buy_credits_url": "/settings/billing",
            }
    except store.StoreDown:
        quota = None  # a store that cannot be read cannot be charged; registration is not where that is decided

    # A Beginner sails a few choices, not a spec. Compose here so the Bench and the yard reach the same register.
    if not isinstance(body.get("spec"), dict) and (body.get("base_id") or body.get("class_id") or body.get("model_class")):
        from nothingup.viable import spec_compose

        allowed = set(spec_compose.CHOICES) | {"class_id"}
        if spec_tiers.normalise(body.get("mode")) != "beginner":
            allowed |= set(spec_compose.INTERMEDIATE_CHOICES)
        filtered = {k: v for k, v in body.items() if k in allowed}
        try:
            composed = spec_compose.compose(filtered, owner=who)
            desc = spec_compose.describe(filtered, owner=who)
        except spec_compose.ComposeError as exc:
            return {"registered": False, "error": str(exc), "field": exc.field}
        req_usd = float(((desc.get("quotes") or {}).get("selected_quote") or {}).get("total_usd") or 0.0)
        if quota is not None and float(quota.get("quota_usd") or 0.0) > 0.0 and float(quota.get("remaining_usd") or 0.0) < req_usd:
            rem = float(quota.get("remaining_usd") or 0.0)
            short = round(req_usd - rem, 2)
            return {
                "registered": False,
                "error": (
                    f"insufficient training credits for this quote (${req_usd:.2f} needed, ${rem:.2f} available — "
                    f"top up ${short:.2f}+ at /settings/billing or pick the Economy tier)"
                ),
                "shortfall_usd": short,
                "buy_credits_url": "/settings/billing",
                "quota": quota,
            }
        if bool(body.get("sail")) and not desc.get("sailable", True):
            return {
                "registered": False,
                "error": str(desc.get("sailable_reason") or "that class's GPU lane is not unlocked yet"),
                "field": "model_class",
            }
        # The choices were filtered by the caller's mode above; what the base supplies (hull, optimiser, its rl block)
        # is the yard's, so the composed spec is judged as compose judges it, the teach block in the caller's mode.
        body = {**body, "spec": composed, "mode": "advanced", "teach_mode": spec_tiers.normalise(body.get("mode"))}

    inspection = post_factory_inspect(body)
    if not inspection.get("valid"):
        return {"registered": False, "error": "; ".join(inspection.get("errors") or ["invalid spec"]), "inspection": inspection}

    spec_in = body.get("spec")
    raw: dict[str, Any] = spec_in if isinstance(spec_in, dict) else body
    rs = spec_mod.RunSpec.from_dict(raw)
    spec_dict = rs.to_raw_dict()
    rid = str(inspection["run_id"])
    raw_name = str(spec_dict.get("name") or f"factory-{rid[:12]}").strip()
    spec_dict["name"] = raw_name
    safe_stem = re.sub(r"[^A-Za-z0-9_.@-]+", "-", raw_name).strip("-") or f"factory-{rid[:12]}"

    out_dir = _registered_specs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / f"{safe_stem}.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")

    persisted_db = False
    tagged_documents = 0
    try:
        spec_store.put_spec(spec_dict, created_by=who)
        persisted_db = True
        try:
            from nothingup.viable import ledger_store, run_documents

            with store.session() as s:
                ledger_store.put_run(
                    s,
                    {
                        "run_id": rid,
                        "name": raw_name,
                        "ship": spec_dict.get("ship"),
                        "spec_json": json.dumps(spec_dict, sort_keys=True),
                        "status": "registered",
                    },
                )
                tagged_documents = run_documents.tag_run(s, rid, spec_dict)
        except Exception:  # noqa: BLE001 - mocked spec_store or offline DB keeps registration non-blocking
            tagged_documents = 0
    except spec_store.ImmutableSpecError as exc:
        return {"registered": False, "error": str(exc), "inspection": inspection}
    except store.StoreDown:
        persisted_db = False

    job: dict[str, Any] | None = None
    if bool(body.get("sail")):
        from nothingup.viable import compute_providers, jobs

        chosen_provider = compute_providers.voyage_provider_name(
            spec_dict.get("residency"),
            spec_dict.get("provider"),
        )
        if chosen_provider in ("nci-gadi", "pawsey-setonix"):
            from nothingup.viable.s1_operations import hpc

            job = {
                "mode": "hpc_bundle",
                "provider": chosen_provider,
                **hpc.render_job_pack(spec_dict, target=chosen_provider),
            }
        else:
            use_gpu_lane = (
                chosen_provider == "au-dc"
                or bool(spec_dict.get("gpu"))
                or (spec_dict.get("model") or {}).get("backend") == "torch"
            )
            if chosen_provider == "au-dc":
                lane = "au-dc"
                text_line = f"au-dc: {raw_name}" if not raw_name.startswith("au-dc:") else raw_name
            elif use_gpu_lane:
                lane = "vast"
                text_line = f"vast: {raw_name}" if not raw_name.startswith("vast:") else raw_name
            else:
                lane = "mac"
                text_line = raw_name
            try:
                if lane == "au-dc":
                    from nothingup.viable.s1_operations import au_dc

                    au_dc.ensure_lane_def()
                job = jobs.enqueue(
                    owner=who,
                    text_line=text_line,
                    lane=lane,
                    spec_id=rid if persisted_db else None,
                    payload=raw_name,
                    visibility=str(body.get("visibility") or "private"),
                )
            except store.StoreDown as exc:
                job = {"error": f"registered but not queued (store down): {exc}"}

    _invalidate_quota(who)
    return {
        "registered": True,
        "run_id": rid,
        "name": raw_name,
        "path": str(spec_path),
        "persisted_db": persisted_db,
        "tagged_documents": tagged_documents,
        "role": role,
        "username": who,
        "job": job,
        "inspection": inspection,
    }


# ---------------------------------------------------------------- 3-Arm Fixed-Cost Hull Screen (Vast.ai)

_HULL_SCREEN_ARMS: tuple[dict[str, Any], ...] = (
    {
        "hull_id": "gdn-nope-10l",
        "arm_key": "hull-exp-1",
        "label": "Hull Experiment 1 · 4:1 GDN + NoPE · 10L",
        "params_label": "69.5M",
        "est_hours": 2.1,
        "quote_usd": 1.40,
        "gpu": "RTX 5090",
        "model": {
            "family": "gpt",
            "preset": "70m",
            "layers": 10,
            "width": 512,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 4.75,
            "context": 2048,
            "pattern": "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)",
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
        },
    },
    {
        "hull_id": "mamba2-rope-12l",
        "arm_key": "hull-exp-2",
        "label": "Hull Experiment 2 · 3:1 Mamba-2 + RoPE · 12L",
        "params_label": "70.1M",
        "est_hours": 2.3,
        "quote_usd": 1.50,
        "gpu": "RTX 5090",
        "model": {
            "family": "gpt",
            "preset": "70m",
            "layers": 12,
            "width": 640,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 2.6,
            "context": 2048,
            "pattern": "3x(mamba2) + 1x(attn:rope)",
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "rope",
            "qk_norm": True,
            "doc_mask": True,
        },
    },
    {
        "hull_id": "swa-nope-12l",
        "arm_key": "hull-exp-3",
        "label": "Hull Experiment 3 · 3:1 SWA-512 + NoPE · 12L",
        "params_label": "70.2M",
        "est_hours": 1.9,
        "quote_usd": 1.30,
        "gpu": "RTX 5090",
        "model": {
            "family": "gpt",
            "preset": "70m",
            "layers": 12,
            "width": 640,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 128,
            "ffn_ratio": 2.7,
            "context": 2048,
            "pattern": "3x(attn:window=512,rope) + 1x(attn:nope)",
            "feed_forward": "swiglu",
            "norm": "rmsnorm",
            "positions": "nope",
            "qk_norm": True,
            "doc_mask": True,
        },
    },
)

_SCREEN_TARGET_TOKENS = 2_500_000_000
_SCREEN_TARGET_STEPS = 38_147  # 2.5B / 65,536 batch_tokens


def _hull_screens_dir() -> Path:
    return _registered_specs_dir() / "hull_screens"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _tail_log_line(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    try:
        data = log_path.read_bytes()
        chunk = data[-4096:].decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        return lines[-1][:220] if lines else ""
    except OSError:
        return ""


def _cargo_of(rid: str) -> dict:
    """The voyage's pushed cargo from its local manifest: chunk/file counts and the total bytes."""
    try:
        m = json.loads((paths.data_dir() / "charter" / "bucket" / f"{rid}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    chunks = m.get("chunks") or []
    return {
        "chunks": len(chunks),
        "files": int(m.get("files") or 0),
        "bytes_gb": round(sum(int(c.get("bytes") or 0) for c in chunks) / 1e9, 2),
        "chunks_index": [
            {"key": str(c.get("key") or "").rsplit("/", 1)[-1], "mb": round(int(c.get("bytes") or 0) / 1e6),
             "files": [str(f).rsplit("/", 1)[-1] for f, _ in (c.get("files") or [])][:3]}
            for c in chunks
        ],
    }


def _metrics_table() -> str:
    """`fleet.metrics` on the Postgres ledger, `metrics` on the SQLite one."""
    from nothingup.viable import ledger_read as _lr

    return "fleet.metrics" if _lr.ledger_pg() else "metrics"


def _pull_of(cargo: dict, text: str, since: float | None = None) -> dict:
    """The box's pull progress from its chunk lines: `bucket: chunk i/n (MB, MB/s)` -> percent, chunk index,
    the chunk's first shard names, the transfer speed; the completion line when the whole cargo is in."""
    out: dict[str, Any] = {}
    # the log is appended across attempts: only this sail's lines count (a recalled attempt's finished pull must
    # not read as the new box's)
    if since is not None:
        now_ts = time.time()
        kept: list[str] = []
        for ln in text.splitlines():
            m = re.match(r"\[(\d{2}):(\d{2}):(\d{2})\]", ln)
            if m:
                t = datetime.now().replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3)),
                                           microsecond=0)
                ts = t.timestamp()
                if ts > now_ts + 5:
                    ts -= 86400
                if ts < since - 120:
                    continue
            kept.append(ln)
        text = "\n".join(kept)
    chunks = cargo.get("chunks_index") or []
    matches = re.findall(r"bucket: chunk (\d+)/(\d+) \(([\d.]+) MB, ([\d.]+) MB/s\)", text or "")
    if matches:
        i, n, mb, mbs = matches[-1]
        out.update({"pct": round(100.0 * int(i) / max(1, int(n)), 1), "chunk": int(i), "chunks": int(n),
                    "chunk_mb": float(mb), "mbps": float(mbs)})
        k = int(i) - 1
        if 0 <= k < len(chunks):
            out["shards"] = chunks[k].get("files") or []
    done = re.search(r"bucket: ([\d,]+) files ready, ([\d.]+) GB pulled in (\d+)s", text or "")
    if done:
        out.update({"pct": 100.0, "done": True, "files": int(done.group(1).replace(",", "")),
                    "gb": float(done.group(2)), "seconds": int(done.group(3))})
    return out


_FITOUT_CACHE: dict[str, tuple[float, dict]] = {}


def _fitout_history(size: str) -> dict:
    """The last hours' box fit-out ("environment synced (Ns)") across this size's past runs: average and count."""
    import time as _time

    now = _time.time()
    hit = _FITOUT_CACHE.get(size)
    if hit and now - hit[0] < 120:
        return hit[1]
    vals: list[int] = []
    runs = paths.data_dir() / "runs"
    try:
        for p in runs.glob("*.out"):
            if size not in p.name:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")[-40_000:]
            except OSError:
                continue
            vals += [int(m) for m in re.findall(r"environment synced \((\d+)s", text) if 5 <= int(m) <= 3600]
    except OSError:
        pass
    out = {"avg_s": round(sum(vals) / len(vals), 1) if vals else None, "n": len(vals)}
    _FITOUT_CACHE[size] = (now, out)
    return out


def _arm_search(log_path: Path, gpu: str, cards: int, terms: dict, rid: str = "", *, sail_started_ts: float | None = None, hire_started: float | None = None) -> dict:
    """What the sail is searching for and what the market has shown (the card's 'searching for a box' panel).

    `terms` are the charter terms in force: the GPU's price ceiling, the host floors and the disk. The offers and
    the excluded boxes are read from the sail's own log (the offer lines carry each offer's price; the
    'not hiring' line names the boxes the 168-hour failure blacklist leaves out)."""
    text = ""
    try:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:]
    except OSError:
        text = ""
    offer_dphs = [float(x) for x in re.findall(r"offer \d+ at \$([0-9.]+)/h", text)]
    measured = re.findall(r"\(measured ([\d,]+) tokens/s\)", text)
    excluded = 0
    m = re.findall(r"not hiring ([^:]+):", text)
    if m:
        excluded = len([x for x in m[-1].split(",") if x.strip()])
    gpus = (terms or {}).get("gpus") or {}
    ceiling = round(float(gpus[gpu]) * max(1, int(cards)), 2) if gpu in gpus else None
    # The pull's own progress: the box's chunk lines carry "bucket: chunk i/n"; tqdm-style lines carry a percentage.
    # Without either, the last megabytes line is shown as the label so the bar can run indeterminate rather than lie.
    pull_pct = None
    pull_label = ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-400:]
    for ln in reversed(lines):
        low_ln = ln.lower()
        m = re.search(r"bucket: chunk (\d+)/(\d+)", ln)
        if m and int(m.group(2)):
            pull_pct = min(100.0, 100.0 * int(m.group(1)) / int(m.group(2)))
            pull_label = ln[-200:]
            break
        if not any(k in low_ln for k in ("tar:", "pull", "fetch", "download", "upload", "env:", "sync", "xet", "shard")):
            continue
        m = re.search(r"(\d{1,3})%", ln)
        if m:
            pull_pct = min(100.0, float(m.group(1)))
            pull_label = ln[-200:]
            break
    if pull_pct is None:
        for ln in reversed(lines):
            if re.search(r"[\d,]+ MB (taken in|pulled|fetched|downloaded|sent)", ln):
                pull_label = ln[-200:]
                break
    since = float(sail_started_ts) if sail_started_ts else None
    cargo = _cargo_of(rid) if rid else {}
    pull = _pull_of(cargo, text, since)
    # Each launch stage's start, from the log's own clock: preparing (the sail's start) -> the offer wait (its
    # first market line) -> library fitout (the hire) -> HF content (the first shard-pull line) -> training (at sea).
    now_ts = time.time()

    def _stamp(pat: str) -> float | None:
        hits = re.findall(r"\[(\d{2}):(\d{2}):(\d{2})\][^\n]*?(?:" + pat + r")", text)
        for h, mi, se in reversed(hits):
            t = datetime.now().replace(hour=int(h), minute=int(mi), second=int(se), microsecond=0)
            ts = t.timestamp()
            if ts > now_ts + 5:  # a line from before midnight
                ts -= 86400
            # the log is appended across attempts: only this sail's lines count
            if since is not None and ts < since - 120:
                continue
            return ts
        return None

    stages: dict[str, dict] = {}
    if sail_started_ts:
        stages["preparing"] = {"start": float(sail_started_ts)}
    if (q := _stamp(r"not hiring|offer \d+ at \$")):
        stages["quoting"] = {"start": q}
    if hire_started:
        stages["library_fitout"] = {"start": float(hire_started)}
    if (pl := _stamp(r"shards: pulling")):
        stages["hf_content"] = {"start": pl}
    if (ts := _stamp(r"is at sea on instance")):
        stages["training"] = {"start": ts}
    order = ["preparing", "quoting", "library_fitout", "hf_content", "training"]
    for i, k in enumerate(order):
        if k not in stages:
            continue
        nxt = next((stages[n]["start"] for n in order[i + 1:] if n in stages), None)
        end = min(now_ts, nxt) if nxt else now_ts
        stages[k]["elapsed_s"] = round(max(0.0, end - stages[k]["start"]), 1)
    if not pull and pull_label:
        pull = {"label": pull_label}
    synced = re.findall(r"environment synced \((\d+)s", text)
    return {
        "gpu": gpu,
        "cards": max(1, int(cards)),
        "ceiling_dph": ceiling,
        "verified": bool((terms or {}).get("verified", False)),
        "min_reliability": (terms or {}).get("min_reliability"),
        "min_inet_down_mbps": (terms or {}).get("min_inet_down_mbps"),
        "min_inet_up_mbps": (terms or {}).get("min_inet_up_mbps"),
        "min_cuda": (terms or {}).get("min_cuda"),
        "disk_gb": (terms or {}).get("disk_gb"),
        "offers": len(offer_dphs),
        "offer_dph_min": min(offer_dphs) if offer_dphs else None,
        "offer_dph_max": max(offer_dphs) if offer_dphs else None,
        "excluded": excluded,
        "offer_tok_s": float(measured[-1].replace(",", "")) if measured else None,
        "synced_s": int(synced[-1]) if synced else None,
        "cargo": {k: cargo.get(k) for k in ("chunks", "files", "bytes_gb")} if cargo else {},
        "pull": pull,
        "stages": stages,
    }


def _infer_phase_from_log(last_line: str, alive: bool) -> str:
    low = last_line.lower()
    if any(k in low for k in ("error", "traceback", "refused", "failed", "nokey", "vasterror")):
        return "failed" if not alive else "retrying"
    if "bringing home" in low or "released" in low or "home" in low:
        return "bringing_home" if alive else "completed"
    if "step " in low or "at sea" in low or "sailing" in low or "bpb" in low:
        return "sailing"
    if "board" in low or "ssh" in low or "rsync" in low or "shards" in low:
        return "boarding"
    if "hir" in low or "provision" in low or "instance" in low:
        return "provisioning"
    if "quot" in low or "offer" in low:
        return "quoting"
    if alive:
        return "preparing"
    return "stopped"


# The launch's stages, in order, before the scorecard takes over (1 December, Justin: a run that has just launched
# shows the fit-out it is in — the library fit-out, then the HF content pull — and flips to the scorecard when
# training starts). Markers are the sail's own log lines: the box-fit lines carry the box's environment, the pull
# lines carry the shard bucket.
_FITOUT_STEPS = ("preparing", "quoting", "library_fitout", "hf_content", "training")
_STAGE_LABELS = {
    "queued": "Queued on S2 Vast lane",
    "preparing": "Preparing the voyage",
    "quoting": "Waiting for a Vast offer",
    "library_fitout": "Library fitout",
    "hf_content": "HF content upload",
    "training": "Training",
    "final_evals": "Final evals",
    "completed": "Completed",
    "failed": "Failed",
    "stopped": "Stopped",
}
_HF_MARKERS = ("shard_bucket pull", "shards: pulling", "pulling shards", "pulling the shards", "pulled ", "unpack", "pull cargo")
_LIB_MARKERS = ("syncing the box", "rsync", "card check", "ssh", "fit out", "fitout", "boarding", "hired", "uv sync", "board")
_PREP_MARKERS = ("preparing: stage", "admission:", "tokeniser:", "sharding", "corpus:", "control tokens", "cleaning:")


def _fitout_stage(
    phase: str, step: int, tokens_seen: int, last_line: str, *, hired: bool = False, started_ago_s: float | None = None
) -> tuple[str, str]:
    """`(stage, detail)` for the pre-training cards: waiting for an offer, library fitout, HF content upload, training.

    The stage comes from what the sail has actually said (`last_line`) and whether a box is hired (an offer taken);
    elapsed time is only a tiebreaker while the per-arm log is still buffering. The detail is the line that decided it.
    """
    low = (last_line or "").lower()
    if step > 0 or tokens_seen > 0:
        if "eval" in low and any(k in low for k in ("final", "scorecard", "extrap", "copy probe")):
            return "final_evals", last_line
        return "training", last_line
    if phase in ("completed",):
        return "completed", last_line
    if phase == "failed":
        return "failed", last_line
    if phase == "queued":
        return "queued", last_line
    if phase == "stopped":
        return "stopped", last_line
    for key in _HF_MARKERS:
        if key in low:
            return "hf_content", last_line
    for key in _LIB_MARKERS:
        if key in low:
            return "library_fitout", last_line
    for key in _PREP_MARKERS:
        if key in low:
            return "preparing", last_line
    if not hired:
        # the sail is alive but has taken no offer yet: it is in Vast's offer loop, not fitting a box out
        if not (last_line or "").strip():
            return "preparing", "preparing the voyage (tokeniser & shards)…"
        if "not hiring" in low or "offer" in low or "quot" in low:
            return "quoting", "seeking a box (boxes that failed before training are excluded)"
        return "quoting", last_line
    # a box is hired but the log is still buffering: time is the tiebreaker
    if started_ago_s is not None and started_ago_s >= 12 * 60:
        return "hf_content", last_line
    return "library_fitout", last_line


def _build_screen_arm_spec(screen_id: str, arm: dict[str, Any]) -> dict[str, Any]:
    """Render the arm from Postgres `70m@c29` (`hull-exp-1/2/3`, with offline fallback) + upgraded 4-part screen evals."""
    from nothingup.corpus import cleaning, marks
    from nothingup.eval import hull_eval
    from nothingup.viable import charter_render, charter_store

    arm_key = str(arm.get("arm_key") or f"screen-{arm['hull_id']}")
    m_cfg = dict(arm["model"])
    train_ctx = int(m_cfg.get("context") or 2048)

    spec: dict[str, Any] | None = None
    try:
        version = charter_store.current_version("70m") or 29
        spec = charter_render.render("70m", version, arm_key, seed=1)
    except Exception:  # noqa: BLE001 - ephemeral test DB or offline mode without seeded `hull-exp-*`
        spec = None

    if spec is None:
        spec = {
            "name": f"70m@c29-{arm_key}-{screen_id[-6:]}",
            "ship": "Edith Cowan (70M)",
            "experiment": f"Edith Cowan 70M 3-arm fixed-cost hull screen ({screen_id})",
            "chartered": {
                "size": "70m",
                "version": 29,
                "arm": arm_key,
                "seed": 1,
                "model": "edith-cowan",
                "base": "base-b",
                "kind": "hull_experiment",
                "note": f"Edith Cowan (70M) 3-arm fixed-cost hull screen ({screen_id})",
            },
            "seed": 1,
            "data": {
                "passes": 1,
                "mix": "rows",
                "clean": cleaning.CURRENT,
                "turns": "marks",
                "refuse": [
                    "lists/hole-cards.csv",
                    "lists/hole-cards-v2.csv",
                    *hull_eval.HELD_OUT_SETS,
                ],
                "stages": [
                    {"name": "english_probe", "passes": 3, "recipe": "lists/50m-probe-v1.csv"},
                    {"name": "knowledge_edu", "passes": 2, "recipe": "lists/library-v1/70m/open-education-web.csv"},
                    {"name": "skills_code", "passes": 2, "recipe": "lists/50m-stack-edu-v1.csv"},
                    {"name": "skills_tools", "passes": 2, "recipe": "lists/fc-xlam-v1.csv"},
                    {"name": "skills_reasoning", "passes": 2, "recipe": "lists/50m-reasoning-pack3-au-v1.csv"},
                    {"name": "conversation_chat", "passes": 1, "recipe": "lists/70m-chat-open-au-v1.csv"},
                    {"name": "character_safety", "passes": 2, "recipe": "lists/70m-safety-open-au-v1.csv"},
                    {"name": "character_ratings", "passes": 4, "recipe": "lists/50m-ratings-ncd-v1.csv"},
                ],
            },
            "tokeniser": {
                "kind": "spm-bpe",
                "vocab": 16384,
                "byte_fallback": True,
                "symbols": list(marks.CONTROL_TOKENS),
            },
            "model": m_cfg,
            "optim": {
                "lr": 1e-3,
                "betas": [0.9, 0.95],
                "weight_decay": 0.1,
                "grad_clip": 1.0,
                "batch_tokens": 65536,
                "schedule": "wsd-slope",
            },
            "phases": [
                {
                    "name": "pretrain",
                    "until_tokens": _SCREEN_TARGET_TOKENS,
                    "save_checkpoint": True,
                    "context": train_ctx,
                    "schedule": "wsd-slope",
                    "lr_scale": [1.0, 0.85],
                    "fp8": "auto",
                    "max_span_tokens": train_ctx,
                    "atomic_pack": True,
                    "mix_weights": {
                        "english": 0.50,
                        "knowledge": 0.25,
                        "skills": 0.20,
                        "conversation": 0.03,
                        "character": 0.02,
                    },
                }
            ],
            "checkpoint": {"every_steps": 5000, "keep_last": 2},
        }

    # Ensure both held-out decks (`hole-cards-unseen` + `hole-cards-au`) are refused in training and scored,
    # alongside `task_bpb`, `arc_ai2`, and 2k->8k extrapolated `niah_bpb` + induction `copy_probe`.
    d_block = spec.setdefault("data", {})
    d_block["refuse"] = list(
        dict.fromkeys([*(d_block.get("refuse") or []), "lists/hole-cards.csv", "lists/hole-cards-v2.csv", *hull_eval.HELD_OUT_SETS])
    )
    eff_ctx = int((spec.get("model") or {}).get("context") or train_ctx)
    spec["eval"] = hull_eval.hull_screen_eval_block(eval_every=2500, train_context=eff_ctx)
    spec.setdefault("execution", {
        "kernels": "auto",
        "dist_strategy": "auto",
        "grad_comm_dtype": "bf16",
        "sync_every": 16,
        "ema_device": "auto",
        "defer_generative_evals": True,
        "tensor_core_align": 64,
    })
    # The 2.5B-token screen cap (1 December): a Postgres-rendered arm carries the base's optim but not its
    # full shelf reads, and no voyage-length field; the phase stops training at 2.5B tokens / 38,147 steps,
    # exactly the fixed-cost quote, however the data diet resolves. The offline fallback already carries it.
    if not spec.get("phases"):
        spec["phases"] = [
            {
                "name": "pretrain",
                "until_tokens": _SCREEN_TARGET_TOKENS,
                "save_checkpoint": True,
                "context": eff_ctx,
                "schedule": "wsd-slope",
                "lr_scale": [1.0, 0.85],
                "fp8": "auto",
                "max_span_tokens": eff_ctx,
                "atomic_pack": True,
                "mix_weights": {
                    "english": 0.50,
                    "knowledge": 0.25,
                    "skills": 0.20,
                    "conversation": 0.03,
                    "character": 0.02,
                },
            }
        ]
    # Non-hashed hardware hints (ExecutionProfile auto-negotiates kernels, ZeRO-1, BF16 comms & CPU EMA at runtime)
    spec["gpu"] = str(arm.get("gpu") or "RTX 5090")
    spec["cards"] = 1
    return spec


def _thorp_cli_cmd(spec_path: Path) -> list[str]:
    cli_bin = Path(sys.executable).parent / "thorp"
    if cli_bin.exists():
        return [str(cli_bin), "charter", "sail", str(spec_path)]
    return [
        sys.executable,
        "-c",
        "import sys; from nothingup.app.cli import main; sys.argv = sys.argv[1:]; main()",
        "thorp",
        "charter",
        "sail",
        str(spec_path),
    ]


def post_factory_hull_screen_launch(body: dict[str, Any]) -> dict[str, Any]:
    """Confirm the $4.20 quote and schedule all 3 Edith 70M screen arms on the S2 Vast lane."""
    if not body.get("confirmed"):
        return {"launched": False, "error": "Explicit quote confirmation is required before hiring Vast GPUs."}

    from nothingup.viable import providers
    from nothingup.viable.s2_coordination import queue_store

    if not providers.vast_key():
        return {
            "launched": False,
            "error": "No Vast.ai API key configured. Add your Vast key under Settings / Queue before launching.",
        }

    # Prevent accidental double-launch if a screen is currently active/queued unless `force: true`
    existing = api_factory_hull_screen_status()
    if existing.get("has_screen") and existing.get("active_machines", 0) > 0 and not body.get("force"):
        return {
            "launched": False,
            "error": f"Screen {existing['screen_id']} already has {existing['active_machines']} active/queued Vast arm(s).",
            "status": existing,
        }

    quote_usd = float(body.get("quote_usd") or 4.20)
    hard_cap_usd = float(body.get("hard_cap_usd") or 5.00)
    ship = str(body.get("ship") or "edith-70m")
    screen_id = f"screen-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"

    # Specs live under ships/specs/hull-screens/<screen_id>/ so the S2 coordinator resolves `vast: hull-screens/...`
    specs_dir = paths.ships_dir() / "specs" / "hull-screens" / screen_id
    specs_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = _hull_screens_dir() / screen_id
    meta_dir.mkdir(parents=True, exist_ok=True)

    by_words = f"justin: confirmed ${quote_usd:.2f} 3-arm Edith 70M hull screen ({screen_id}) in Factory"
    arms_meta: list[dict[str, Any]] = []
    # Queue in reverse order with top=True so Arm 1 (GDN+NoPE) sits at the very top of S2's Vast lane
    prepared: list[tuple[dict[str, Any], dict[str, Any], str, Path, str]] = []
    for arm in _HULL_SCREEN_ARMS:
        hull_id = str(arm["hull_id"])
        spec_dict = _build_screen_arm_spec(screen_id, arm)
        rs = spec_mod.RunSpec.from_dict(spec_dict)
        rid = rs.run_id
        spec_path = specs_dir / f"{hull_id}.yaml"
        spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
        qline = f"vast: hull-screens/{screen_id}/{hull_id}"
        prepared.append((arm, spec_dict, rid, spec_path, qline))

    from nothingup.eval import hull_eval

    for _arm, _spec_dict, _rid, _spec_path, qline in reversed(prepared):
        queue_store.add(qline, top=True, ship="70m", by=by_words, charter=False)

    for arm, spec_dict, rid, spec_path, qline in prepared:
        hull_id = str(arm["hull_id"])
        kv_8k = hull_eval.estimate_kv_state_mb(spec_dict.get("model") or arm["model"], context=8192)
        arms_meta.append(
            {
                "hull_id": hull_id,
                "label": arm["label"],
                "params_label": arm["params_label"],
                "est_hours": arm["est_hours"],
                "quote_usd": arm["quote_usd"],
                "gpu": arm["gpu"],
                "run_id": rid,
                "spec_name": spec_dict["name"],
                "spec_path": str(spec_path),
                "queue_line": qline,
                "log_path": str(paths.data_dir() / "runs" / "hull-screens" / screen_id / f"{hull_id}.out"),
                "target_tokens": _SCREEN_TARGET_TOKENS,
                "target_steps": _SCREEN_TARGET_STEPS,
                "kv_state_8k_mb": kv_8k["bf16_mb"],
                "kv_state_8k_fp8_mb": kv_8k["fp8_mb"],
            }
        )

    manifest = {
        "screen_id": screen_id,
        "ship": ship,
        "launched_at": datetime.now(UTC).isoformat(),
        "launched_ts": time.time(),
        "quote_usd": quote_usd,
        "hard_cap_usd": hard_cap_usd,
        "arms": arms_meta,
    }
    (meta_dir / "screen.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (_hull_screens_dir() / "latest.json").write_text(json.dumps({"screen_id": screen_id}, indent=2), encoding="utf-8")

    return {
        "launched": True,
        "screen_id": screen_id,
        "status": api_factory_hull_screen_status(screen_id),
    }


def api_factory_hull_screen_status(screen_id: str = "") -> dict[str, Any]:
    """Live status of the 3-Arm Fixed-Cost Hull Screen across Vast.ai instances, charter logs, and the ledger."""
    from nothingup.eval import hull_eval

    root = _hull_screens_dir()
    sid = str(screen_id or "").strip()
    if not sid:
        latest_path = root / "latest.json"
        if not latest_path.exists():
            return {"has_screen": False, "arms": []}
        try:
            sid = str(json.loads(latest_path.read_text(encoding="utf-8")).get("screen_id") or "")
        except (OSError, ValueError):
            return {"has_screen": False, "arms": []}
    manifest_path = root / sid / "screen.json"
    if not sid or not manifest_path.exists():
        return {"has_screen": False, "arms": []}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"has_screen": False, "arms": []}

    # The terms in force (the search's ceiling and host floors) and the Vast lane's state (paused or open), so the
    # cards can show what a searching arm is looking for and what, if anything, is holding the lane.
    terms: dict[str, Any] = {}
    try:
        from nothingup.viable.s5_policy import charter as s5_charter

        terms = s5_charter.terms()
    except Exception:  # noqa: BLE001 - a store blink leaves the search panel to the spec's own gpu line
        terms = {}
    lane_open, lane_note = True, ""
    try:
        from nothingup.viable import store as _store

        row = _store.one("select enabled, note from metasystem.s2_lane_defs where lane = 'vast'")
        if row is not None:
            lane_open = bool(row.get("enabled"))
            lane_note = str(row.get("note") or "")
    except Exception:  # noqa: BLE001
        lane_open, lane_note = True, ""

    # 1. Read S3 spend log (Vast hires & releases)
    hires_by_run: dict[str, dict[str, Any]] = {}
    try:
        from nothingup.viable.s3_control import charter as s3_charter

        now_ts = time.time()
        for ev in s3_charter.log():
            rid = str(ev.get("run_id") or "")
            if not rid:
                continue
            cur = hires_by_run.setdefault(rid, {})
            kind = str(ev.get("event") or "")
            if kind == "hired":
                cur["hires"] = int(cur.get("hires") or 0) + 1
                cur["instance_id"] = ev.get("instance")
                cur["gpu"] = ev.get("gpu") or cur.get("gpu")
                cur["dph"] = float(ev.get("dph") or 0.0)
                cur["started"] = float(ev.get("started") or 0.0)
                cur["hired_at"] = str(ev.get("at") or "")  # the box this attempt is on holds the latest hire
                cur["released"] = False
            elif kind == "at sea":
                cur["at_sea"] = True
            elif kind == "released":
                cur["released"] = True
                cur["last_release"] = {"status": str(ev.get("status") or ""), "cost": ev.get("cost"),
                                       "ended": ev.get("ended"), "instance": cur.get("instance_id")}
                cur["ended"] = float(ev.get("ended") or now_ts)
                cur["cost"] = float(ev.get("cost") or 0.0)
                cur["release_status"] = str(ev.get("status") or "")
        for cur in hires_by_run.values():
            if not cur.get("released") and cur.get("started") and cur.get("dph"):
                cur["cost"] = round(max(0.0, (now_ts - float(cur["started"])) / 3600.0) * float(cur["dph"]), 4)
    except Exception:  # noqa: BLE001
        pass

    # 1b. Read S2 queue & at-sea rows so queued / S2-launched arms show live coordinator status
    pending_set: set[str] = set()
    at_sea_by_line: dict[str, dict[str, Any]] = {}
    try:
        from nothingup.viable.s2_coordination import queue_store

        pending_set = set(queue_store.pending_texts())
        for sea in queue_store.at_sea():
            ln = str(sea.get("line") or sea.get("text") or "").strip()  # at_sea rows carry the line as `text`
            if ln:
                at_sea_by_line[ln] = sea
    except Exception:  # noqa: BLE001
        pass

    # 2. Enrich each arm with S2 queue + Vast hire + ledger metrics + log tail
    from nothingup.viable import ledger_read

    def _metric(run: str, name: str, which: str = "last"):
        if ledger_read.ledger_pg():
            from nothingup.viable import ledger_store

            return ledger_store.metric_at(run, name, which)
        order = "desc" if which == "last" else "asc"
        rows = ledger_read.rows(
            f"select step, value from metrics where run_id=? and name=? order by step {order}, rowid {order} limit 1",
            [run, name],
        )
        return rows[0]["value"] if rows else None

    arm_defaults = {a["hull_id"]: a for a in _HULL_SCREEN_ARMS}
    arms_out: list[dict[str, Any]] = []
    total_spent = 0.0
    active_machines = 0

    def _bench_readings() -> dict[str, dict[str, Any]]:
        """The same-GPU benchmark's per-arm numbers (hull_screen_bench.py writes bench.json beside the manifest)."""
        p = _hull_screens_dir() / str(screen_id) / "bench.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return {str(k): dict(v) for k, v in (data.get("arms") or {}).items() if isinstance(v, dict)}
        except (OSError, TypeError, ValueError):
            return {}

    bench_by_hull = _bench_readings()

    def _fresh_first(run_id: str, since: float | None, *names: str) -> float | None:
        """The latest reading of `names` from this hire's rows only (a restart must not show the last attempt's)."""
        for nm in names:
            try:
                rs = store.rows(
                    f"select value from {_metrics_table()} where run_id=:r and name=:n and ts>=:t order by step desc limit 1",
                    r=run_id,
                    n=nm,
                    t=float(since or 0.0),
                )
                if rs:
                    return float(rs[0]["value"])
            except Exception:  # noqa: BLE001
                return None
        return None

    def _first_metric(run_id: str, *names: str) -> float | None:
        for nm in names:
            v = _metric(run_id, nm)
            if v is not None:
                return float(v)
        return None

    for arm in manifest.get("arms") or []:
        hull_id = str(arm.get("hull_id") or "")
        rid = str(arm.get("run_id") or "")
        qline = str(arm.get("queue_line") or "").strip()
        sea_row = at_sea_by_line.get(qline)
        in_queue = bool(qline and qline in pending_set)
        pid = int((sea_row.get("pid") if sea_row else None) or arm.get("pid") or 0)
        alive = _pid_alive(pid)
        log_path = Path(
            str(arm.get("log_path") or (paths.data_dir() / "runs" / "hull-screens" / str(screen_id) / f"{hull_id}.out"))
        )
        last_line = _tail_log_line(log_path) if log_path else ""
        raw_line = last_line  # the sail's own last line, before the synthetic "Launched by S2" fallback
        hire = hires_by_run.get(rid) or {}
        # the current attempt's start: the latest hire event's clock (a sail may re-hire after a lost box), else
        # the at-sea row's, else the hire's own start
        since = None
        try:
            if hire.get("hired_at"):
                since = float(datetime.fromisoformat(str(hire["hired_at"])).timestamp())
        except (TypeError, ValueError):
            since = None
        if since is None:
            try:
                if sea_row and sea_row.get("started"):
                    since = float(datetime.fromisoformat(str(sea_row["started"])).timestamp())
            except (TypeError, ValueError):
                since = None
        if since is None:
            since = float(hire.get("started") or 0.0) or None
        bench = bench_by_hull.get(hull_id) or {}

        kv_bf16 = arm.get("kv_state_8k_mb")
        kv_fp8 = arm.get("kv_state_8k_fp8_mb")
        if kv_bf16 is None and hull_id in arm_defaults:
            kv_calc = hull_eval.estimate_kv_state_mb(arm_defaults[hull_id]["model"], context=8192)
            kv_bf16 = kv_calc["bf16_mb"]
            kv_fp8 = kv_calc["fp8_mb"]

        step = 0
        box_step = 0
        tokens_seen = 0
        ledger_status = ""
        bpb_unseen: float | None = None
        bpb_au: float | None = None
        task_bpb: float | None = None
        arc_acc: float | None = None
        niah_gain: float | None = None
        niah_extrap_gain: float | None = None
        niah_extrap_4k: float | None = None
        niah_extrap_8k: float | None = None
        copy_gain_bpb: float | None = None
        copy_exact: float | None = None
        tok_s: float | None = None
        mfu: float | None = None
        try:
            # the step comes from the ledger's metric rows (the box's 20-minute sync brings them home); the run
            # row adds the status and, when it has them, the token totals
            # only this attempt's rows count: a restarted run's ledger still holds the previous attempt's rows
            # (its old maximum read as 100% progress, 1 December)
            if since:
                _got = store.one(
                    f"select max(step) as s from {_metrics_table()} where run_id = :r and ts >= :t", r=rid, t=since
                )
                step = int((_got or {}).get("s") or 0)
            else:
                step = int(ledger_read.last_step_many([rid]).get(rid) or 0)
            batch = 65536
            try:
                sp = json.loads(Path(str(arm.get("spec_path"))).read_text(encoding="utf-8"))
                batch = int(((sp.get("optim") or {}).get("batch_tokens")) or 65536)
            except (OSError, ValueError):
                pass
            # the box's own log is the current attempt's: a restarted run's home ledger can still hold the
            # previous attempt's rows (its sync gives them fresh timestamps), so a ledger step far beyond the
            # box's is the old attempt's, not progress (1 December)
            try:
                _box_log = paths.data_dir() / "runs" / f"{rid}.box.log"
                _txt = _box_log.read_text(encoding="utf-8", errors="replace")[-20000:] if _box_log.exists() else ""
                _ms = re.findall(r"step (\d+)/", _txt) or re.findall(r"eval @ (\d+)", _txt)
                if _ms:
                    # the box's log is this attempt's: it is the authority on the step, the ledger may lag a sync
                    # behind or still hold an earlier attempt's rows (1 December)
                    step = int(_ms[-1])
                    box_step = step
            except OSError:
                pass
            tokens_seen = step * batch
            for _r in ledger_read.runs_rows():
                if str(_r.get("run_id")) == rid:
                    ledger_status = str(_r.get("status") or "")
                    try:
                        tokens_seen = int(_r.get("tokens_seen") or tokens_seen)
                    except (TypeError, ValueError):
                        pass
                    break
                bpb_unseen = _fresh_first(rid, since, "eval/hole-cards-unseen/bpb_mean", "hole-cards-unseen/bpb_mean", "ce_bpb/bpb_mean", "eval/bpb")
                bpb_au = _fresh_first(rid, since, "eval/hole-cards-au/bpb_mean", "hole-cards-au/bpb_mean")
                task_bpb = _fresh_first(rid, since, "eval/task-bpb/mean", "task_bpb/mean")
                arc_easy = _fresh_first(rid, since, "arc_easy/accuracy")
                arc_chal = _fresh_first(rid, since, "arc_challenge/accuracy")
                if arc_easy is not None and arc_chal is not None:
                    arc_acc = round(0.5 * (arc_easy + arc_chal), 4)
                else:
                    arc_acc = arc_easy if arc_easy is not None else arc_chal
                niah_gain = _fresh_first(rid, since, "niah/gain")
                niah_extrap_gain = _fresh_first(rid, since, "niah/extrap/gain", "niah/zero_shot_extrap")
                niah_extrap_4k = _fresh_first(rid, since, "niah/extrap/4096/gain")
                niah_extrap_8k = _fresh_first(rid, since, "niah/extrap/8192/gain")
                copy_gain_bpb = _fresh_first(rid, since, "copying/gain_bpb", "curiosity/r3_copy_gain")
                copy_exact = _fresh_first(rid, since, "copying/exact")
                tok_s = _first_metric(rid, "tokens_per_s", "train/tokens_per_s")
                mfu = _first_metric(rid, "train/mfu", "mfu")
        except Exception:  # noqa: BLE001
            pass

        bpb = (
            round(0.70 * bpb_unseen + 0.30 * bpb_au, 4)
            if (bpb_unseen is not None and bpb_au is not None)
            else (round(bpb_unseen, 4) if bpb_unseen is not None else (round(bpb_au, 4) if bpb_au is not None else None))
        )

        spent = round(float(hire.get("cost") or 0.0), 2)
        total_spent += spent

        if ledger_status in ("done", "completed", "finished") or hire.get("release_status") == "home":
            phase = "completed"
        elif hire.get("instance_id") and not hire.get("released"):
            phase = "sailing" if (step > 0 or hire.get("at_sea")) else "provisioning"
            if not last_line:
                last_line = f"Vast #{hire['instance_id']} ({hire.get('gpu') or arm.get('gpu')}) {phase}…"
        elif sea_row is not None:
            phase = "provisioning"
            if not last_line:
                last_line = f"Launched by S2 coordinator on Vast lane (PID {pid or '…'})"
        elif in_queue:
            phase = "queued"
            if not last_line:
                last_line = f"Queued on S2 Vast lane ({qline})"
        else:
            phase = _infer_phase_from_log(last_line, alive)

        started_ts = float(hire.get("started") or (sea_row or {}).get("started_ts") or 0.0)
        started_ago_s = (time.time() - started_ts) if started_ts else None
        hired = bool(hire.get("instance_id")) and not bool(hire.get("released"))
        stage, stage_detail = _fitout_stage(
            phase, step, tokens_seen, raw_line, hired=hired, started_ago_s=started_ago_s
        )
        if box_step > 0 and stage not in ("completed", "failed", "stopped") and not arm.get("status") == "dropped":
            # the box is writing steps: whatever the sail's last line looks like, this is training
            stage = "training"

        is_active = in_queue or (sea_row is not None) or alive or (bool(hire.get("instance_id")) and not bool(hire.get("released")))
        if is_active and phase not in ("completed", "failed"):
            active_machines += 1

        target_tokens = int(arm.get("target_tokens") or _SCREEN_TARGET_TOKENS)
        progress_pct = min(100.0, round((tokens_seen / target_tokens) * 100.0, 1)) if target_tokens > 0 else 0.0

        gpu_name = str(hire.get("gpu") or arm.get("gpu") or "RTX 5090")
        sail_start_ts = float((sea_row or {}).get("started_ts") or 0.0) or None
        hire_start_ts = float(hire.get("started") or 0.0) or None
        search = _arm_search(
            log_path, gpu_name, int(arm.get("cards") or 1), terms, rid,
            sail_started_ts=sail_start_ts, hire_started=hire_start_ts,
        )
        # The arm's failure, surfaced on its card: the box's last FAILED line (its exact exception), the sail's
        # release record (status, instance, cost) and the attempt count, so a restart says why it restarted.
        err: dict[str, Any] = {}
        last = hire.get("last_release") or {}
        if last.get("status") and str(last["status"]).lower() not in ("home", "released", "recalled (sigterm)", ""):
            err.update({"status": str(last["status"]), "instance": last.get("instance"),
                        "cost": round(float(last.get("cost") or 0.0), 2), "at": last.get("ended")})
        try:
            box_text = (paths.data_dir() / "runs" / f"{rid}.box.log").read_text(encoding="utf-8", errors="replace")[-40_000:]
        except OSError:
            box_text = ""
        fails = re.findall(r"FAILED: (.+)", box_text)
        if fails:
            err["reason"] = fails[-1].strip()[:400]
        exit_m = re.findall(r"failed \(exit (\d+)\); instance (\d+) released; \$([0-9.]+) for ([0-9.]+) h", raw_line or "") \
            or re.findall(r"failed \(exit (\d+)\); instance (\d+) released; \$([0-9.]+) for ([0-9.]+) h", box_text)
        if exit_m:
            err.setdefault("status", f"failed (exit {exit_m[-1][0]})")
            err.setdefault("instance", int(exit_m[-1][1]))
            err.setdefault("cost", round(float(exit_m[-1][2]), 2))
        if err and hire.get("hires"):
            err["attempt"] = int(hire.get("hires") or 0)
            err["retrying"] = not bool(hire.get("released"))
        size_key = str(arm.get("spec_name") or "").split("@")[0] or "70m"
        hist = _fitout_history(size_key)
        fitout = {
            "elapsed_s": started_ago_s,
            "synced_s": search.get("synced_s"),
            "avg_s": hist.get("avg_s"),
            "n": hist.get("n"),
        }
        eta_minutes = None
        finish_at = None
        projected_cost = None
        rate = float(tok_s) if tok_s else search.get("offer_tok_s")
        if target_tokens and rate:
            eta_s = max(0.0, (int(target_tokens) - int(tokens_seen)) / float(rate))
            eta_minutes = round(eta_s / 60.0, 1)
            finish_at = (datetime.now(UTC) + timedelta(seconds=eta_s)).isoformat()
            if hire.get("dph"):
                projected_cost = round(float(spent) + eta_s / 3600.0 * float(hire["dph"]), 2)

        arms_out.append(
            {
                "hull_id": hull_id,
                "label": arm.get("label"),
                "dropped": arm.get("status") == "dropped",
                "note": arm.get("note"),
                "dropped_readings": arm.get("dropped_readings"),
                "params_label": arm.get("params_label"),
                "est_hours": arm.get("est_hours"),
                "quote_usd": arm.get("quote_usd"),
                "run_id": rid,
                "pid": pid,
                "alive": alive,
                "phase": phase,
                "stage": stage,
                "stage_label": _STAGE_LABELS.get(stage, stage),
                "stage_detail": stage_detail,
                "stage_index": _FITOUT_STEPS.index(stage) if stage in _FITOUT_STEPS else -1,
                "stage_total": len(_FITOUT_STEPS),
                "instance_id": hire.get("instance_id"),
                "gpu": hire.get("gpu") or arm.get("gpu") or "RTX 5090",
                "dph": hire.get("dph"),
                "spent_usd": spent,
                "search": search,
                "cargo": search.get("cargo") or {},
                "pull": search.get("pull") or {},
                "fitout": fitout,
                "stages": search.get("stages") or {},
                "error": err or None,
                "eta_minutes": eta_minutes,
                "finish_at": finish_at,
                "projected_cost_usd": projected_cost,
                "lane_open": lane_open,
                "step": step,
                "tokens_seen": tokens_seen,
                "target_tokens": target_tokens,
                "progress_pct": progress_pct,
                "bpb": bpb,
                "bpb_unseen": round(bpb_unseen, 4) if bpb_unseen is not None else None,
                "bpb_au": round(bpb_au, 4) if bpb_au is not None else None,
                "task_bpb": round(task_bpb, 4) if task_bpb is not None else None,
                "arc_acc": round(arc_acc, 4) if arc_acc is not None else None,
                "niah_gain": round(niah_gain, 4) if niah_gain is not None else None,
                "niah_extrap_gain": round(niah_extrap_gain, 4) if niah_extrap_gain is not None else None,
                "niah_extrap_4k_gain": round(niah_extrap_4k, 4) if niah_extrap_4k is not None else None,
                "niah_extrap_8k_gain": round(niah_extrap_8k, 4) if niah_extrap_8k is not None else None,
                "copy_gain_bpb": round(copy_gain_bpb, 4) if copy_gain_bpb is not None else None,
                "copy_exact": round(copy_exact, 4) if copy_exact is not None else None,
                "kv_state_8k_mb": kv_bf16,
                "kv_state_8k_fp8_mb": kv_fp8,
                "tokens_per_s": round(float(tok_s), 0) if tok_s is not None else None,
                "bench_tok_s_2k": bench.get("tok_s_2k"),
                "bench_tok_s_8k": bench.get("tok_s_8k"),
                "bench_decode_tok_s": bench.get("decode_tok_s_g16_8k"),
                "bench_steps": bench.get("steps"),
                "bench_gpu": bench.get("gpu"),
                "norm_tok_s": bench.get("norm_tok_s"),
                "mfu": round(float(mfu) * 100.0, 1) if mfu is not None and mfu <= 1.5 else (round(float(mfu), 1) if mfu is not None else None),
                "last_line": last_line,
            }
        )

    # Slot 1's pass gate: pair the two best language arms item by item (compare.lang_separation — the weighted 70/30
    # composite with a joint 90% bootstrap band) so the crown demands > 2x the weighted seed floor.
    from nothingup.eval import compare as _compare

    def _screen_source() -> _compare.Source:
        if ledger_read.ledger_pg():
            return _compare.StoreSource()

        class SqliteSource:
            def eval_rows(self, run_id, step, prefix):
                if step is None:
                    # named params (2 December): SQLite takes them too, and the AST guard in test_scaling_architecture
                    # refuses a '?' in any rows() call not gated on ledger_pg() in its own function
                    r = ledger_read.rows('select max(step) as s from evals where run_id=:rid and "set"=:set',
                                         {"rid": run_id, "set": prefix})
                    step = r[0]["s"] if r and r[0]["s"] is not None else None
                    if step is None:
                        return None, []
                rows = ledger_read.rows(
                    'select run_id, step, "set", book_id, ce_nats, bpb, tokens, bytes from evals '
                    'where run_id=:rid and step=:step and "set"=:set order by rowid',
                    {"rid": run_id, "step": step, "set": prefix},
                )
                got = {str(r["book_id"]): r for r in rows if r.get("book_id")}
                return step, list(got.values())

            def artifact(self, run_id, kind, step):
                return None, None

            def metric(self, run_id, name, step):
                if step is None:
                    return None
                r = ledger_read.rows(
                    "select value from metrics where run_id=:rid and name=:name and step=:step order by rowid desc limit 1",
                    {"rid": run_id, "name": name, "step": step},
                )
                return r[0]["value"] if r else None

        return SqliteSource()

    lang_paired: dict[str, Any] | None = None
    ranked_lang = sorted(
        (a for a in arms_out if a.get("bpb") is not None and a.get("run_id")),
        key=lambda a: float(a["bpb"]),
    )
    if len(ranked_lang) >= 2:
        try:
            src = _screen_source()
            lang_paired = _compare.lang_separation(src, str(ranked_lang[0]["run_id"]), str(ranked_lang[1]["run_id"]))
        except Exception:  # noqa: BLE001 - a store blink leaves the gate to the mean-gap fallback
            lang_paired = None

    # a withdrawn hull is shown but never crowned: it is scored out of the race and merged back unscored
    live_arms = [a for a in arms_out if not a.get("dropped")]
    withdrawn_arms = [a for a in arms_out if a.get("dropped")]
    scored_arms, leader_id, leader_provisional, lang_sep = hull_eval.score_hull_screen_arms(
        live_arms, lang_paired=lang_paired
    )
    scored_arms = scored_arms + withdrawn_arms

    return {
        "has_screen": True,
        "screen_id": manifest.get("screen_id"),
        "ship": manifest.get("ship") or "edith-70m",
        "launched_at": manifest.get("launched_at"),
        "quote_usd": float(manifest.get("quote_usd") or 4.20),
        "hard_cap_usd": float(manifest.get("hard_cap_usd") or 5.00),
        "total_spent_usd": round(total_spent, 2),
        "active_machines": active_machines,
        "lane": {"open": lane_open, "note": lane_note},
        "leader_hull_id": leader_id,
        "leader_provisional": leader_provisional,
        "lang_sep": lang_sep,
        "arms": scored_arms,
    }


# ---------------------------------------------------------------- teaching (3 December 2026, the Factory teaching plan)
#
# The options are public (a founder sees the band, the teachers, the licences and the prices before logging in); seeds,
# previews, launches and the job list are the caller's own. Nothing here hires a box: a job is queued, and the
# coordinator's `teaching_jobs.dispatch` sails it within the charter's terms.


def _teaching_student(src: dict[str, Any]) -> dict[str, Any]:
    """The student a teaching request is for: her size from `class_id` (or `size`), her base's diet as licence
    ingredients, and her spec's held-out questions. A spec in the request adds its own shelves and tests."""
    from nothingup.viable import ship_registry, teaching, teaching_jobs

    class_id = str(src.get("class_id") or "").strip() or None
    base_id = str(src.get("base_id") or "").strip() or None
    size = str(src.get("size") or "").strip()
    base_spec: dict[str, Any] = {}
    if class_id:
        cls = next((c for c in ship_registry.classes() if c.id == class_id), None)
        if cls is None:
            raise LookupError(f"no ship class {class_id!r}")
        size = size or cls.size
        if base_id:
            b = cls.base(base_id)
            if b is None:
                raise LookupError(f"no base {base_id!r} in {cls.title}")
            base_spec = dict(b.charter.get("spec") or {})
    if not size:
        raise ValueError("name the student: class_id (or size, such as 70m)")
    own = src.get("spec") if isinstance(src.get("spec"), dict) else {}
    ingredients = teaching_jobs.spec_ingredients(base_spec) if base_spec else []
    if own:
        seen = {i.name for i in ingredients}
        ingredients += [i for i in teaching_jobs.spec_ingredients(own) if i.name not in seen]
    return {
        "class_id": class_id,
        "base_id": base_id,
        "size": size,
        "params_m": teaching.params_m_of(size),
        "ingredients": ingredients,
        "heldout_spec": own or base_spec,
    }


def api_factory_teaching_options(q: dict[str, Any]) -> dict[str, Any]:
    """The band, the teachers in it with their graders and quotes, the licence postures the base allows, the code
    checks and the providers. Public: no account is needed to see what teaching would cost."""
    from nothingup.viable import teaching_jobs

    q = q or {}
    try:
        st = _teaching_student(q)
        out = teaching_jobs.options(
            student_params_m=st["params_m"], recipe=q.get("recipe") or None,
            licence_posture=q.get("licence_posture") or None, residency=str(q.get("residency") or "any"),
            base_ingredients=st["ingredients"],
        )  # fmt: skip
    except (LookupError, ValueError) as exc:
        return {"error": str(exc)}
    except store.StoreDown as exc:
        return {"error": f"the store is down: {exc}"}
    return {**out, "class_id": st["class_id"], "base_id": st["base_id"],
            "ingredients": [i.as_dict() for i in st["ingredients"]],
            "library_lists": teaching_jobs.seed_lists(st["size"])}  # fmt: skip


def post_factory_teaching_seeds(body: dict[str, Any]) -> dict[str, Any]:
    """Upload a seed pack (text, markdown, jsonl, csv or an OpenAPI document) as the caller's own."""
    from nothingup.viable import teaching_jobs

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    try:
        p = teaching_jobs.add_pack(who, name=str(body.get("name") or ""), rights=str(body.get("rights") or ""),
                                   content=str(body.get("content") or ""), fmt=str(body.get("format") or "text"))  # fmt: skip
    except (ValueError, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}
    except store.StoreDown as exc:
        return {"ok": False, "error": f"the store is down: {exc}"}
    return {"ok": True, "pack": p}


def _teaching_launch(body: dict[str, Any], mode: str) -> dict[str, Any]:
    from nothingup.viable import teaching_cargo, teaching_jobs

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    teach = body.get("teach")
    if not isinstance(teach, dict):
        return {"ok": False, "error": "teach is required (the spec's teach block)"}
    try:
        tier = spec_tiers.normalise(body.get("mode"))
        st = _teaching_student(body)
        default_cap = teaching_jobs.PREVIEW_MAX_COST if mode == "preview" else 0
        job = teaching_jobs.create(
            who, teach=teach, student_params_m=st["params_m"], mode=mode, tier=tier,
            max_cost_usd=float(body.get("max_cost_usd") or default_cap),
            student_class_id=st["class_id"], student_base_id=st["base_id"], base_ingredients=st["ingredients"],
            heldout_asks=teaching_jobs.heldout_asks(st["heldout_spec"]),
        )  # fmt: skip
    except teaching_cargo.Refused as exc:
        return {"ok": False, "errors": exc.reasons, "error": str(exc)}
    except ValidationError as exc:
        return {"ok": False, "error": spec_mod.format_validation_error(exc)}
    except (LookupError, ValueError) as exc:  # NotFound is a LookupError
        return {"ok": False, "error": str(exc)}
    except store.StoreDown as exc:
        return {"ok": False, "error": f"the store is down: {exc}"}
    return {"ok": True, "job": job, "note": "queued: the coordinator dispatches it within the charter's terms"}


def post_factory_teaching_preview(body: dict[str, Any]) -> dict[str, Any]:
    """Queue a 20-row preview of the teacher's and grader's work, capped at $0.50."""
    return _teaching_launch(body, "preview")


def post_factory_teaching_launch(body: dict[str, Any]) -> dict[str, Any]:
    """Queue the full teaching job, up to the caller's `max_cost_usd`."""
    return _teaching_launch(body, "full")


def api_factory_teaching_jobs() -> dict[str, Any]:
    """The caller's own teaching jobs and seed packs; another account's are absent, not hidden."""
    from nothingup.viable import teaching_jobs

    who = caller()
    if not who:
        return {"jobs": [], "packs": [], "error": "log in first", "login": True}
    try:
        return {"jobs": teaching_jobs.mine(who), "packs": teaching_jobs.packs(who), "username": who}
    except store.StoreDown as exc:
        return {"jobs": [], "packs": [], "error": f"the store is down: {exc}"}


_VERTICAL_FALLBACK_SEEDS: dict[str, list[dict[str, str]]] = {
    "robotics": [
        {
            "title": "ROS 2 rclcpp & QoS lifecycle node configuration",
            "text": (
                "In ROS 2 Humble and Jazzy, sensor drivers that publish high-rate IMU or LiDAR frames over DDS should "
                "use SensorDataQoS (BEST_EFFORT reliability, VOLATILE durability, small keep-last depth) so a slow "
                "subscriber never stalls real-time control loops, while action and service endpoints keep RELIABLE QoS."
            ),
        },
        {
            "title": "PX4 Autopilot uORB EKF2 & MAVLink offboard safety",
            "text": (
                "PX4 offboard control requires a continuous stream of TrajectorySetpoint and OffboardControlMode uORB "
                "messages above 2 Hz before switching vehicle_status nav_state to NAVIGATION_STATE_OFFBOARD; if the "
                "companion computer link drops below the failsafe timeout, PX4 transitions to Hold or Return mode."
            ),
        },
        {
            "title": "Zephyr RTOS devicetree & deterministic thread priorities",
            "text": (
                "Zephyr RTOS cooperative threads hold negative priority values and are never preempted until they yield "
                "or pend on a kernel object, making them well suited for atomic SPI/CAN peripheral transfers on MCU boards."
            ),
        },
    ],
    "agriculture": [
        {
            "title": "USDA NRCS soil moisture & evapotranspiration scheduling",
            "text": (
                "Crop evapotranspiration ETc equals reference evapotranspiration ETo multiplied by the growth-stage crop "
                "coefficient Kc; irrigation should refill root-zone depletion before readily available water (RAW) is exhausted."
            ),
        },
        {
            "title": "Agronomy integrated pest management & label withholding periods",
            "text": (
                "Before recommending any agricultural chemical application, verify host crop registration, target pest "
                "threshold, buffer zones, and statutory pre-harvest withholding intervals (WHP) and grazing restrictions."
            ),
        },
    ],
    "mining": [
        {
            "title": "Comminution Bond work index & grinding circuit specific energy",
            "text": (
                "Bond's third theory relates comminution specific energy W (kWh/t) to the 80% passing product size P80 "
                "and feed size F80 via W = 10 * Wi * (1/sqrt(P80) - 1/sqrt(F80)), guiding SAG and ball mill sizing."
            ),
        },
        {
            "title": "Underground mine ventilation & gas threshold safety",
            "text": (
                "Auxiliary mine ventilation airways must maintain minimum face velocity to dilute diesel particulate "
                "matter, methane, carbon monoxide, and blasting fumes below statutory time-weighted exposure limits."
            ),
        },
    ],
    "health": [
        {
            "title": "HL7 FHIR R4 MedicationRequest & clinical abstention boundaries",
            "text": (
                "An HL7 FHIR R4 MedicationRequest resource links subject, medicationCodeableConcept (RxNorm/SNOMED), "
                "dosageInstruction, and authoredOn; when patient renal function or contraindication data are missing, "
                "a clinical assistant must abstain from dosing guesses and request the missing laboratory values."
            ),
        },
        {
            "title": "openFDA structured product labeling boxed warning verification",
            "text": (
                "Structured Product Labeling (SPL) sections distinguish boxed_warning, contraindications, warnings_and_cautions, "
                "and drug_interactions; never extrapolate off-label pediatric dosing when the monograph marks safety unestablished."
            ),
        },
    ],
}


def _harvest_vertical_seed_jsonl(vertical: str, custom_label: str | None = None, max_rows: int = 800) -> str:
    """Cut clean seed JSONL rows from local vertical corpus files on disk (with verified fallback seeds)."""
    from nothingup.viable import teaching_jobs

    rows: list[dict[str, Any]] = []
    v_dir = paths.data_dir() / "sources" / "verticals" / vertical
    if v_dir.exists():
        exts = {".md", ".rst", ".txt", ".xml"}
        try:
            files = sorted(
                (p for p in v_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts and p.stat().st_size > 200),
                key=lambda p: p.name,
            )[:160]
        except OSError:
            files = []
        for fp in files:
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")[:40_000]
            except OSError:
                continue
            if fp.suffix.lower() == ".xml":
                raw = re.sub(r"<[^>]+>", " ", raw)
            for chunk in teaching_jobs.passages(raw, size=1200)[:12]:
                if len(chunk) >= 120:
                    rows.append({"title": f"{vertical}:{fp.stem[:60]}", "text": chunk})
                    if len(rows) >= max_rows:
                        break
            if len(rows) >= max_rows:
                break

    if not rows:
        base_seeds = _VERTICAL_FALLBACK_SEEDS.get(vertical) or [
            {
                "title": f"{custom_label or vertical} domain operations & calibrated abstention",
                "text": (
                    f"Domain-specific technical reference and procedural reasoning for {custom_label or vertical}: "
                    "ground every answer in verifiable specifications, state units explicitly, and abstain cleanly "
                    "whenever safety-critical parameters or measurements are absent from the prompt."
                ),
            }
        ]
        rows.extend(base_seeds)

    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:max_rows])


def post_factory_teaching_vertical(body: dict[str, Any]) -> dict[str, Any]:
    """Check the caller's training credits and queue a vertical Teaching Leg job (`Inkling 2 Mini` + `Olmo 3.1 32B`)."""
    from sqlalchemy import text

    from nothingup.viable import bench_quotes, spec_compose, teaching_cargo, teaching_jobs

    claim = _register_profile()
    if not claim.get("ok"):
        return {"ok": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])
    if role not in _REGISTER_ROLES:
        return {
            "ok": False,
            "error": f"permission denied: the {role} role cannot launch GPU teaching jobs; ask for a founder account",
        }

    v_key = str(body.get("vertical") or "").strip().lower()
    if v_key not in ("robotics", "agriculture", "mining", "health", "other"):
        return {"ok": False, "error": f"unknown vertical {v_key!r}; choose robotics, agriculture, mining, health, or other"}
    other_note = str(body.get("other_vertical") or "").strip() if v_key == "other" else ""
    if v_key == "other" and not other_note:
        return {"ok": False, "error": "General Core lessons are already in the Library for free — enter a custom domain name to train a bespoke teaching leg."}

    mc_raw = str(body.get("model_class") or "edge").strip().lower()
    class_slug = spec_compose.MODEL_CLASS_TO_SHIP_CLASS.get(mc_raw, "edith-cowan")
    lic_raw = str(body.get("licence") or "commercial").strip().lower()
    posture = "commercial_attributed" if lic_raw == "commercial" else "non_commercial"

    # Re-check live cache & active queue first
    bench_quotes.invalidate_cache(who)
    t_leg = bench_quotes.quote_teaching_leg(class_slug, [v_key], other_note or None, owner=who)
    item = (t_leg.get("items") or [{}])[0]
    if item.get("cached"):
        return {"ok": True, "already_cached": True, "vertical": v_key, "teaching_leg": t_leg}
    if item.get("queued"):
        return {
            "ok": True,
            "already_queued": True,
            "vertical": v_key,
            "job_id": item.get("job_id"),
            "teaching_leg": t_leg,
        }

    tok_target, _, quote_usd = bench_quotes.teach_target_for_class(class_slug)

    # Check live training credits (`$413.05` available on Justin's Founder account!)
    try:
        q_payload = _cached_training_quota(who, fresh=True)
    except store.StoreDown as exc:
        return {"ok": False, "error": f"credit store unavailable: {exc}"}

    rem_usd = float(q_payload.get("remaining_usd") or 0.0)
    quota_usd = float(q_payload.get("quota_usd") or 0.0)
    if quota_usd > 0.0 and rem_usd < quote_usd:
        short = round(quote_usd - rem_usd, 2)
        return {
            "ok": False,
            "error": (
                f"insufficient training credits for the {item.get('label', v_key)} teaching leg "
                f"(${quote_usd:.2f} needed, ${rem_usd:.2f} available — top up ${short:.2f}+ at /settings/billing)"
            ),
            "shortfall_usd": short,
            "buy_credits_url": "/settings/billing",
            "credits": {
                "logged_in": True,
                "username": who,
                "role_label": q_payload.get("role_label") or "Account",
                "quota_usd": round(quota_usd, 2),
                "spent_usd": round(float(q_payload.get("spent_usd") or 0.0), 2),
                "remaining_usd": round(rem_usd, 2),
                "required_usd": quote_usd,
                "sufficient": False,
                "shortfall_usd": short,
                "buy_credits_url": "/settings/billing",
            },
        }

    student_size_map = {"edith-cowan": "70m", "fred-emery": "500m", "on-premise-1b": "1b", "cloud-3b": "3b"}
    size_str = student_size_map.get(class_slug, "70m")
    try:
        st = _teaching_student({"class_id": class_slug if class_slug in ("edith-cowan", "fred-emery") else None, "size": size_str})
        seed_jsonl = _harvest_vertical_seed_jsonl(v_key, other_note or None)
        pack_label = f"vert-{v_key}" if v_key != "other" else f"vert-other-{re.sub(r'[^a-z0-9]+', '-', other_note.lower()).strip('-')[:24]}"
        pack = teaching_jobs.add_pack(
            who,
            name=pack_label,
            rights="apache-2.0",
            content=seed_jsonl,
            fmt="jsonl",
        )
        teach_block: dict[str, Any] = {
            "recipe": "domain_qa_abstain",
            "licence_posture": posture,
            "seed_refs": [pack["ref"]],
            "teacher": "inkling-2-mini",
            "model_grader": "olmo-3.1-32b-instruct",
            "target_tokens": tok_target,
            "residency": "any",
        }
        job = teaching_jobs.create(
            who,
            teach=teach_block,
            student_params_m=st["params_m"],
            mode="full",
            tier="intermediate",
            max_cost_usd=max(quote_usd, 1.0),
            student_class_id=st["class_id"],
            student_base_id=st["base_id"],
            base_ingredients=[],
            heldout_asks=teaching_jobs.heldout_asks(st["heldout_spec"]),
        )
        # Tag the vertical key onto `fleet.teaching_jobs.spec` so Bench quote checks recognise it immediately
        with store.session() as s:
            s.execute(
                text(
                    "UPDATE fleet.teaching_jobs "
                    "SET spec = COALESCE(spec, '{}'::jsonb) || jsonb_build_object('vertical', cast(:v as text), 'other_vertical', cast(:ov as text)) "
                    "WHERE job_id = :j AND owner_username = :o"
                ),
                {"v": v_key, "ov": other_note or None, "j": job["job_id"], "o": who},
            )
        job = teaching_jobs.get(who, job["job_id"])
    except teaching_cargo.Refused as exc:
        return {"ok": False, "errors": exc.reasons, "error": str(exc)}
    except (LookupError, ValueError, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}
    except store.StoreDown as exc:
        return {"ok": False, "error": f"the store is down: {exc}"}

    bench_quotes.invalidate_cache(who)
    _invalidate_quota(who)
    return {
        "ok": True,
        "vertical": v_key,
        "label": item.get("label") or v_key.capitalize(),
        "quote_usd": quote_usd,
        "job": job,
        "credits": {
            "logged_in": True,
            "username": who,
            "role_label": q_payload.get("role_label") or "Account",
            "quota_usd": round(quota_usd, 2),
            "spent_usd": round(float(q_payload.get("spent_usd") or 0.0), 2),
            "remaining_usd": round(rem_usd, 2),
            "required_usd": quote_usd,
            "sufficient": True,
            "shortfall_usd": 0.0,
            "buy_credits_url": "/settings/billing",
        },
    }


def post_factory_teaching_jobs_cancel(body: dict[str, Any]) -> dict[str, Any]:
    """Cancel one of the caller's queued teaching jobs. Another account's answers as a missing one."""
    from nothingup.viable import bench_quotes, teaching_jobs

    who = caller()
    if not who:
        return {"cancelled": False, "error": "log in first", "login": True}
    job_id = str(body.get("job_id") or "").strip()
    if not job_id:
        return {"cancelled": False, "error": "job_id is required"}
    try:
        res = teaching_jobs.cancel(who, job_id)
        bench_quotes.invalidate_cache(who)
        _invalidate_quota(who)
        return res
    except teaching_jobs.NotFound as exc:
        return {"cancelled": False, "error": str(exc)}
    except store.StoreDown as exc:
        return {"cancelled": False, "error": f"the store is down: {exc}"}


# ---------------------------------------------------------------- User Content & HF Shard Pipelines


def api_factory_pipelines_catalogue() -> dict[str, Any]:
    """Public catalogue of regional starter templates, connector schemas, licences, and shared community packs."""
    from nothingup.viable import content_pipelines

    cat = content_pipelines.catalogue()
    listed = content_pipelines.list_pipelines(None)
    return {**cat, "shared_packs": listed["shared"]}


def api_factory_pipelines() -> dict[str, Any]:
    """Logged-in user's own pipelines + community-shared HF shard packs."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        listed = content_pipelines.list_pipelines(None)
        return {"mine": [], "shared": listed["shared"], "login": True}
    listed = content_pipelines.list_pipelines(who)
    return {**listed, "username": who, "login": False}


def post_factory_pipelines_save(body: dict[str, Any]) -> dict[str, Any]:
    """Create or update a user-owned content pipeline."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    try:
        pipeline = content_pipelines.save_pipeline(who, body or {})
        return {"ok": True, "pipeline": pipeline}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def post_factory_pipelines_upload(body: dict[str, Any]) -> dict[str, Any]:
    """Attach an uploaded document (.txt/.md/.jsonl/.csv/.json/OpenAPI) to a user-owned pipeline."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    pid = str((body or {}).get("pipeline_id") or "").strip()
    filename = str((body or {}).get("filename") or "upload.txt").strip()
    content = str((body or {}).get("content") or "")
    rights = str((body or {}).get("rights") or "own").strip()
    try:
        pipeline = content_pipelines.add_upload_to_pipeline(
            who,
            pipeline_id=pid,
            filename=filename,
            content=content,
            rights=rights,
        )
        return {"ok": True, "pipeline": pipeline}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def post_factory_pipelines_run(body: dict[str, Any]) -> dict[str, Any]:
    """Run a user-owned pipeline (`fetch -> scrub -> tokenise -> push to HF shard bucket`)."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    pid = str((body or {}).get("pipeline_id") or "").strip()
    hf_token = str((body or {}).get("hf_token") or "").strip() or None
    sync_mode = bool((body or {}).get("sync"))
    try:
        if sync_mode:
            pipeline = content_pipelines.run_pipeline(who, pid, hf_token=hf_token)
        else:
            pipeline = content_pipelines.start_pipeline_background(who, pid, hf_token=hf_token)
        return {"ok": True, "pipeline": pipeline}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def post_factory_pipelines_delete(body: dict[str, Any]) -> dict[str, Any]:
    """Delete a user-owned pipeline."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    pid = str((body or {}).get("pipeline_id") or "").strip()
    try:
        res = content_pipelines.delete_pipeline(who, pid)
        return {"ok": True, **res}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def api_factory_hf_preflight(query: dict[str, Any]) -> dict[str, Any]:
    """Public Hugging Face Hub preflight: gated check, architecture compatibility, quotes, and commercialisation posture."""
    from nothingup.viable import hf_preflight

    repo_id = str((query or {}).get("repo") or (query or {}).get("repo_id") or "").strip()
    if not repo_id:
        return {"ok": True, "presets": hf_preflight.CURATED_HF_PRESETS}
    return hf_preflight.preflight_hf_repo(repo_id)


def post_factory_hf_request_support(body: dict[str, Any]) -> dict[str, Any]:
    """Record a support request for an unsupported Hugging Face model architecture."""
    from nothingup.viable import hf_preflight

    return hf_preflight.record_hf_support_request(caller(), body or {})


def post_factory_pipelines_yaml(body: dict[str, Any]) -> dict[str, Any]:
    """Validate/lint a declarative `pipeline.yaml` (or serialize a pipeline record to YAML)."""
    from nothingup.viable import pipeline_yaml

    action = str((body or {}).get("action") or "parse").strip().lower()
    if action == "export":
        rec = (body or {}).get("pipeline")
        if not isinstance(rec, dict):
            return {"ok": False, "error": "Provide a `pipeline` object to export."}
        return {"ok": True, "yaml": pipeline_yaml.pipeline_to_yaml(rec)}
    text = str((body or {}).get("yaml") or "")
    try:
        parsed = pipeline_yaml.parse_pipeline_yaml(text)
        return {"ok": True, "pipeline": parsed, "yaml": pipeline_yaml.pipeline_to_yaml(parsed)}
    except pipeline_yaml.PipelineYamlError as exc:
        return {"ok": False, "error": str(exc), "field": exc.field}


def api_factory_hpc_targets() -> dict[str, Any]:
    """Public metadata for NCI Gadi (PBS Pro) & Pawsey Setonix (Slurm / AMD MI250X ROCm) HPC queues & SU rates."""
    from nothingup.viable.s1_operations import hpc

    return {"ok": True, "targets": hpc.list_targets()}


def post_factory_hpc_script(body: dict[str, Any]) -> dict[str, Any]:
    """Generate a tailored PBS Pro (`voyage.pbs` for NCI Gadi) or Slurm (`voyage.slurm` for Pawsey Setonix) batch pack."""
    from nothingup.viable.s1_operations import hpc

    payload = body or {}
    target = str(payload.get("target") or "gadi")
    raw_spec = payload.get("spec")
    if isinstance(raw_spec, dict) and raw_spec:
        spec_doc = raw_spec
    else:
        spec_doc = hpc.starter_spec_for_class(
            str(payload.get("model_class") or "70m"),
            name=str(payload.get("name") or "") or None,
            target=target,
        )
    raw_devs = payload.get("devices")
    devs = int(raw_devs) if raw_devs not in (None, "") else None
    raw_hours = payload.get("walltime_hours")
    hours = float(raw_hours) if raw_hours not in (None, "") else 4.0
    pack = hpc.render_job_pack(
        spec_doc,
        target=target,
        project=str(payload.get("project") or ""),
        queue=str(payload.get("queue") or ""),
        devices=devs,
        walltime_hours=hours,
        sif_path=str(payload.get("sif_path") or ""),
    )
    return {"ok": True, **pack}


def table(_server) -> dict:
    return {
        "/api/factory/templates": lambda _q: api_factory_templates(),
        "/api/factory/ship-classes": lambda _q: api_factory_ship_classes(),
        "/api/factory/modes": lambda _q: api_factory_modes(),
        "/api/factory/repairs": lambda _q: api_factory_repairs(),
        "/api/factory/library-eligibility": api_factory_library_eligibility,
        "/api/factory/jobs": lambda _q: api_factory_jobs(),
        "/api/factory/hull-screen/status": lambda q: api_factory_hull_screen_status(str((q or {}).get("screen_id") or "")),
        "/api/factory/teaching/options": api_factory_teaching_options,
        "/api/factory/teaching/jobs": lambda _q: api_factory_teaching_jobs(),
        "/api/factory/pipelines/catalogue": lambda _q: api_factory_pipelines_catalogue(),
        "/api/factory/pipelines": lambda _q: api_factory_pipelines(),
        "/api/factory/hf/preflight": api_factory_hf_preflight,
        "/api/factory/hpc/targets": lambda _q: api_factory_hpc_targets(),
    }


router = build_router(
    "factory",
    get_routes={
        "/api/factory/templates": lambda _q: api_factory_templates(),
        "/api/factory/ship-classes": lambda _q: api_factory_ship_classes(),
        "/api/factory/modes": lambda _q: api_factory_modes(),
        "/api/factory/repairs": lambda _q: api_factory_repairs(),
        "/api/factory/library-eligibility": api_factory_library_eligibility,
        "/api/factory/jobs": lambda _q: api_factory_jobs(),
        "/api/factory/hull-screen/status": lambda q: api_factory_hull_screen_status(str((q or {}).get("screen_id") or "")),
        "/api/factory/teaching/options": api_factory_teaching_options,
        "/api/factory/teaching/jobs": lambda _q: api_factory_teaching_jobs(),
        "/api/factory/pipelines/catalogue": lambda _q: api_factory_pipelines_catalogue(),
        "/api/factory/pipelines": lambda _q: api_factory_pipelines(),
        "/api/factory/hf/preflight": api_factory_hf_preflight,
        "/api/factory/hpc/targets": lambda _q: api_factory_hpc_targets(),
    },
    post_routes={
        "/api/factory/inspect": post_factory_inspect,
        "/api/factory/register": post_factory_register,
        "/api/factory/compose": post_factory_compose,
        "/api/factory/jobs/cancel": post_factory_jobs_cancel,
        "/api/factory/hull-screen/launch": post_factory_hull_screen_launch,
        "/api/factory/teaching/seeds": post_factory_teaching_seeds,
        "/api/factory/teaching/preview": post_factory_teaching_preview,
        "/api/factory/teaching/launch": post_factory_teaching_launch,
        "/api/factory/teaching/vertical": post_factory_teaching_vertical,
        "/api/factory/teaching/jobs/cancel": post_factory_teaching_jobs_cancel,
        "/api/factory/pipelines/save": post_factory_pipelines_save,
        "/api/factory/pipelines/upload": post_factory_pipelines_upload,
        "/api/factory/pipelines/run": post_factory_pipelines_run,
        "/api/factory/pipelines/delete": post_factory_pipelines_delete,
        "/api/factory/pipelines/yaml": post_factory_pipelines_yaml,
        "/api/factory/hf/request-support": post_factory_hf_request_support,
        "/api/factory/hpc/script": post_factory_hpc_script,
    },
)
