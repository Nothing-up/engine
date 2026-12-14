"""Live Factory Shipbuilder API (`/api/factory/templates`, `/api/factory/inspect`, `/api/factory/register`)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import yaml
from pydantic import ValidationError

from nothingup.app.dash.routes._router import build_router, caller
from nothingup.eval import heldout_leak
from nothingup.factory.hull_screen_service import (
    api_factory_hull_screen_status,
    post_factory_hull_screen_launch,
)
from nothingup.factory.templates import factory_templates as _templates
from nothingup.factory.templates import registered_specs_dir as _registered_specs_dir
from nothingup.kernel import curriculum, execution, paths
from nothingup.kernel import spec as spec_mod
from nothingup.viable import spec_store, spec_tiers, store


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
