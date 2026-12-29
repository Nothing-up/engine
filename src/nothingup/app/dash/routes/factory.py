"""Live Factory Shipbuilder API (`/api/factory/templates`, `/api/factory/inspect`, `/api/factory/register`)."""

from __future__ import annotations

import importlib.util
import json
import re
import time
from typing import Any

import yaml
from pydantic import ValidationError

from nothingup.app.dash.routes._router import (
    _CALLER,
    _RUNTIME,
    _json,
    build_router,
    caller,
    operation_id,
)
from nothingup.eval import heldout_leak
from nothingup.factory.hull_screen_service import api_factory_hull_screen_status
from nothingup.factory.hull_screen_service import (
    post_factory_hull_screen_launch as _service_hull_screen_launch,
)
from nothingup.factory.templates import factory_templates as _templates
from nothingup.factory.templates import registered_specs_dir as _registered_specs_dir
from nothingup.kernel import curriculum, execution
from nothingup.kernel import spec as spec_mod
from nothingup.viable import spec_store, spec_tiers, store


class _MetaBuildSkipped(Exception):
    """PyTorch is not installed (the API image), so the meta-device build in spec validation is skipped."""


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
    """The caller's own jobs on the queue, with queue size, S2 coordinator heartbeat, and active/recent voyages.

    Authorisation is the account, not the payload: a line belongs to the username the cookie proved, and another
    student's job is not returned at all — not filtered in the page, absent from the answer.
    """
    from nothingup.app.dash import auth
    from nothingup.viable import jobs

    who = caller()
    if not who:
        return {"jobs": [], "error": "log in first", "login": True}
    prof = auth.user_profile(who)
    is_op = auth.is_operator_role(str(prof.get("role") or ""))
    try:
        rows, queue = jobs.mine(who)
        coord = jobs.coordinator_status()
        at_sea, recent = jobs.active_and_recent(include_all=is_op, recent_limit=10)
    except store.StoreDown as exc:
        return {"jobs": [], "queue": {}, "error": f"queue store is down: {exc}"}
    return {
        "jobs": rows,
        "at_sea": at_sea,
        "recent": recent,
        "queue": queue,
        "coordinator": coord,
        "username": who,
        "is_operator": is_op,
    }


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


def post_factory_jobs_retry(body: dict[str, Any]) -> dict[str, Any]:
    """Operator-gated: re-enqueue a failed `run_id` / `spec_id` / queue line cleanly onto its lane."""
    from nothingup.app.dash import auth
    from nothingup.viable import jobs

    claim = _register_profile()
    if not claim.get("ok"):
        return {"retried": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])
    if not auth.is_operator_role(role):
        return {
            "retried": False,
            "error": f"permission denied: the {role} role cannot retry jobs (operator/sovereign required)",
        }
    run_id = str(body.get("run_id") or "").strip() or None
    spec_id = str(body.get("spec_id") or "").strip() or None
    text_line = str(body.get("text") or "").strip() or None
    lane = str(body.get("lane") or "").strip() or None
    if not (run_id or spec_id or text_line):
        return {"retried": False, "error": "run_id, spec_id, or text is required"}
    try:
        return jobs.retry_failed(owner=who, run_id=run_id, spec_id=spec_id, text_line=text_line, lane=lane)
    except LookupError as exc:
        return {"retried": False, "error": str(exc)}
    except store.StoreDown as exc:
        return {"retried": False, "error": f"queue store is down: {exc}"}


def post_factory_lane_open(lane: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Operator-gated: re-open a paused S2 lane and reset its breaker failure counters."""
    from nothingup.app.dash import auth
    from nothingup.viable.s2_coordination import lanes

    claim = _register_profile()
    if not claim.get("ok"):
        return {"opened": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])
    if not auth.is_operator_role(role):
        return {
            "opened": False,
            "error": f"permission denied: the {role} role cannot re-open lanes (operator/sovereign required)",
        }
    clean_lane = str(lane or "").strip()
    if not clean_lane or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", clean_lane):
        return {"opened": False, "error": f"invalid lane name {lane!r}"}
    why = str((body or {}).get("why") or "re-opened via Factory UI").strip()
    by = f"operator:{who}: re-opened lane {clean_lane} ({why})"
    try:
        ok = lanes.set_lane(clean_lane, True, why=why, by=by)
        if not ok:
            return {"opened": False, "lane": clean_lane, "error": f"unknown lane {clean_lane!r}"}
        lanes._save_breaker_state(
            clean_lane,
            {"box_failures": 0, "slow_failures": 0, "mac_failures": 0, "paused_reason": None},
        )
        return {"opened": True, "lane": clean_lane, "by": who, "why": why}
    except store.StoreDown as exc:
        return {"opened": False, "lane": clean_lane, "error": f"queue store is down: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"opened": False, "lane": clean_lane, "error": str(exc)}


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
    # The API image installs no PyTorch (Dockerfile: .[store,cloud]), so there the meta-device build cannot run. It is
    # a check, not a gate: the box builds the real model at launch. Say it was skipped instead of refusing every spec
    # (23 December: every compose from /factory/scratch came back invalid in production for this reason alone).
    meta_skipped = importlib.util.find_spec("torch") is None
    try:
        if meta_skipped:
            raise _MetaBuildSkipped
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
    except _MetaBuildSkipped:
        pass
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
    warnings: list[str] = (
        ["parameter count and tensor-core alignment not checked here: this server has no PyTorch"] if meta_skipped else []
    )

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


def _estimate_raw_spec_cost_usd(spec_dict: dict[str, Any]) -> float:
    """Conservative server-side USD cost estimate for a raw RunSpec when no composer quote exists."""
    from nothingup.viable import spec_compose

    # Attempt composer quote if class/preset maps cleanly
    try:
        model = spec_dict.get("model") or {}
        tokens = int((spec_dict.get("data") or {}).get("tokens") or 0)
        if tokens <= 0:
            phases = spec_dict.get("phases") or []
            tokens = max((int((p or {}).get("until_tokens") or 0) for p in phases if isinstance(p, dict)), default=0)
        if tokens <= 0:
            bt = int((spec_dict.get("optim") or {}).get("batch_tokens") or 65536)
            steps = int((spec_dict.get("optim") or {}).get("steps") or 1000)
            tokens = bt * steps
        preset = str(model.get("preset") or "70m").lower()
        size_m = 70.0
        m = re.match(r"^(\d+(?:\.\d+)?)\s*([mb])$", preset)
        if m:
            size_m = float(m.group(1)) * (1000.0 if m.group(2) == "b" else 1.0)
        cards = max(1, int(spec_dict.get("cards") or 1))
        # Rough upper bound: 6 * N * T FLOPs at 60 TFLOP/s/card, $0.50/GPU-hr
        gpu_hours = (6.0 * (size_m * 1e6) * max(1, tokens)) / (60e12 * 3600.0)
        est = max(0.05, gpu_hours * 0.50) * max(1, cards if gpu_hours < 0.01 else 1)
        _ = spec_compose
        return round(est, 2)
    except Exception:  # noqa: BLE001
        return 1.0


def post_factory_register(body: dict[str, Any]) -> dict[str, Any]:
    """Register a voyage, authorised by the caller's account role and monthly training credit."""
    from nothingup.app.dash import auth
    from nothingup.viable import jobs

    claim = _register_profile()
    if not claim.get("ok"):
        return {"registered": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])
    is_op = auth.is_operator_role(role)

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

    # An exhausted month queues nothing. Fail CLOSED on StoreDown so a DB outage never bypasses spend limits.
    quota: dict[str, Any] | None = None
    try:
        from nothingup.app.dash import cost

        quota = cost.training_quota_payload(who)
        if not is_op and float(quota.get("quota_usd") or 0.0) > 0.0 and float(quota.get("remaining_usd") or 0.0) <= 0.0:
            return {
                "registered": False,
                "error": (
                    f"monthly training credit used up: ${float(quota.get('spent_usd') or 0.0):.2f} of "
                    f"${float(quota.get('quota_usd') or 0.0):.2f} spent"
                ),
                "quota": quota,
                "buy_credits_url": "/settings/billing",
            }
    except store.StoreDown as exc:
        return {
            "registered": False,
            "error": f"quota store unavailable (failing closed): {exc}",
        }

    composer_req_usd: float | None = None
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
        composer_req_usd = float(((desc.get("quotes") or {}).get("selected_quote") or {}).get("total_usd") or 0.0)
        if (
            not is_op
            and quota is not None
            and float(quota.get("quota_usd") or 0.0) > 0.0
            and float(quota.get("remaining_usd") or 0.0) < composer_req_usd
        ):
            rem = float(quota.get("remaining_usd") or 0.0)
            short = round(composer_req_usd - rem, 2)
            return {
                "registered": False,
                "error": (
                    f"insufficient training credits for this quote (${composer_req_usd:.2f} needed, ${rem:.2f} available — "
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
    try:
        raw_name = jobs.validate_run_name(raw_name)
    except ValueError as exc:
        return {"registered": False, "error": str(exc), "field": "name"}
    spec_dict["name"] = raw_name
    safe_stem = re.sub(r"[^A-Za-z0-9_.@-]+", "-", raw_name).strip("-") or f"factory-{rid[:12]}"

    # Enforce cost estimate against quota for raw specs too, serialized under per-user advisory lock.
    req_usd = composer_req_usd if composer_req_usd is not None else _estimate_raw_spec_cost_usd(spec_dict)
    if bool(body.get("sail")) or (composer_req_usd is None and not is_op):
        try:
            from sqlalchemy import text as _sql_text

            from nothingup.app.dash import cost

            with store.session() as qsess:
                qsess.execute(
                    _sql_text("select pg_advisory_xact_lock(hashtext('quota:' || :u))"),
                    {"u": who},
                )
                fresh_quota = cost.training_quota_payload(who)
                q_usd = float(fresh_quota.get("quota_usd") or 0.0)
                rem_usd = float(fresh_quota.get("remaining_usd") or 0.0)
                if not is_op and q_usd > 0.0 and rem_usd < req_usd:
                    short = round(req_usd - rem_usd, 2)
                    return {
                        "registered": False,
                        "error": (
                            f"insufficient training credits for estimated cost "
                            f"(${req_usd:.2f} needed, ${rem_usd:.2f} available)"
                        ),
                        "shortfall_usd": short,
                        "buy_credits_url": "/settings/billing",
                        "quota": fresh_quota,
                    }
        except store.StoreDown as exc:
            return {
                "registered": False,
                "error": f"quota store unavailable (failing closed): {exc}",
            }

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
        from nothingup.viable import compute_providers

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
                text_line = f"au-dc: {raw_name}"
            elif use_gpu_lane:
                lane = "vast"
                text_line = f"vast: {raw_name}"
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
            except ValueError as exc:
                return {"registered": False, "error": str(exc), "field": "name"}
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


def post_factory_hull_screen_launch(body: dict[str, Any]) -> dict[str, Any]:
    """Operator-gated Cloud GPU hull-screen launcher (blocks unauthenticated and non-operator callers)."""
    from nothingup.app.dash import auth

    claim = _register_profile()
    if not claim.get("ok"):
        return {"launched": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])
    if not auth.is_operator_role(role):
        return {
            "launched": False,
            "error": (
                f"permission denied: the {role} role cannot launch Vast.ai hull screens "
                f"(operator or sovereign role required; signed in as {who})"
            ),
        }
    return _service_hull_screen_launch({**(body if isinstance(body, dict) else {}), "_caller": who})



from nothingup.app.dash.routes.factory_pipelines import (  # noqa: E402, F401
    api_factory_hf_preflight,
    api_factory_hpc_targets,
    api_factory_pipelines,
    api_factory_pipelines_catalogue,
    post_factory_hf_request_support,
    post_factory_hpc_script,
    post_factory_pipelines_delete,
    post_factory_pipelines_run,
    post_factory_pipelines_save,
    post_factory_pipelines_upload,
    post_factory_pipelines_yaml,
)
from nothingup.app.dash.routes.factory_teaching import (  # noqa: E402, F401
    _harvest_vertical_seed_jsonl,
    _teaching_launch,
    _teaching_student,
    api_factory_teaching_jobs,
    api_factory_teaching_options,
    post_factory_teaching_jobs_cancel,
    post_factory_teaching_launch,
    post_factory_teaching_preview,
    post_factory_teaching_seeds,
    post_factory_teaching_vertical,
)


def _hull_screen_status_for_caller(q: dict[str, Any] | None) -> dict[str, Any]:
    from nothingup.app.dash import auth

    who = caller()
    is_op = bool(who and auth.is_operator(who))
    if not is_op and not who:
        return {"has_screen": False, "arms": [], "error": "log in first", "login": True}
    return api_factory_hull_screen_status(
        str((q or {}).get("screen_id") or ""),
        caller=who,
        is_operator=is_op,
    )


def table(_server) -> dict:
    return {
        "/api/factory/templates": lambda _q: api_factory_templates(),
        "/api/factory/ship-classes": lambda _q: api_factory_ship_classes(),
        "/api/factory/modes": lambda _q: api_factory_modes(),
        "/api/factory/repairs": lambda _q: api_factory_repairs(),
        "/api/factory/library-eligibility": api_factory_library_eligibility,
        "/api/factory/jobs": lambda _q: api_factory_jobs(),
        "/api/factory/hull-screen/status": _hull_screen_status_for_caller,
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
        "/api/factory/hull-screen/status": _hull_screen_status_for_caller,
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
        "/api/factory/jobs/retry": post_factory_jobs_retry,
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


from fastapi import Request as _FastAPIRequest  # noqa: E402


@router.post(
    "/api/factory/lanes/{lane}/open",
    name="/api/factory/lanes/{lane}/open",
    operation_id=operation_id("post", "/api/factory/lanes/{lane}/open"),
)
async def _route_post_factory_lane_open(lane: str, request: _FastAPIRequest):
    raw = await _RUNTIME["read_body"](request, _RUNTIME["body_limit"])
    try:
        body = json.loads(raw or b"{}")
    except ValueError as e:
        return _json(400, {"error": str(e)})
    token = _CALLER.set(_RUNTIME["caller_fn"](request))
    try:
        return await _RUNTIME["answered"](
            lambda: post_factory_lane_open(lane, body if isinstance(body, dict) else {}),
            post=True,
            rid=request.state.rid,
        )
    finally:
        _CALLER.reset(token)
