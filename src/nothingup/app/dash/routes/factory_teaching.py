"""Factory teaching route handlers (`/api/factory/teaching/*`), extracted from `dash.routes.factory`."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from nothingup.app.dash.routes._router import caller
from nothingup.kernel import paths
from nothingup.kernel import spec as spec_mod
from nothingup.viable import spec_tiers, store


def _invalidate_quota(who: str) -> None:
    from nothingup.app.dash.routes.factory import _invalidate_quota as _inv

    _inv(who)


def _cached_training_quota(who: str) -> dict[str, Any]:
    from nothingup.app.dash.routes.factory import _cached_training_quota as _q

    return _q(who)


def _register_profile() -> dict[str, Any]:
    from nothingup.app.dash.routes.factory import _register_profile as _rp

    return _rp()


_REGISTER_ROLES: frozenset[str] = frozenset({"founder", "operator", "auditor", "sovereign"})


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


_TEACHING_MAX_COST_CEILING_USD = 250.0


def _teaching_launch(body: dict[str, Any], mode: str) -> dict[str, Any]:
    from nothingup.app.dash import auth
    from nothingup.viable import teaching_cargo, teaching_jobs

    claim = _register_profile()
    if not claim.get("ok"):
        return {"ok": False, "error": claim["error"], **({"login": True} if claim.get("login") else {})}
    who, role = str(claim["username"]), str(claim["role"])
    if not auth.is_operator_role(role) and role not in _REGISTER_ROLES:
        return {
            "ok": False,
            "error": f"permission denied: the {role} role cannot launch teaching jobs",
        }
    teach = body.get("teach")
    if not isinstance(teach, dict):
        return {"ok": False, "error": "teach is required (the spec's teach block)"}
    try:
        from nothingup.app.dash import cost

        tier = spec_tiers.normalise(body.get("mode"))
        st = _teaching_student(body)
        default_cap = teaching_jobs.PREVIEW_MAX_COST if mode == "preview" else 0.0
        requested_cap = float(body.get("max_cost_usd") if body.get("max_cost_usd") is not None else default_cap)
        if requested_cap < 0:
            return {"ok": False, "error": "max_cost_usd must be non-negative"}
        ceiling = (
            float(teaching_jobs.PREVIEW_MAX_COST)
            if mode == "preview"
            else _TEACHING_MAX_COST_CEILING_USD
        )
        if not auth.is_operator_role(role) and requested_cap <= 0:
            return {"ok": False, "error": "max_cost_usd must be positive and within your monthly credit"}
        if requested_cap > ceiling:
            return {
                "ok": False,
                "error": f"max_cost_usd (${requested_cap:.2f}) exceeds server ceiling (${ceiling:.2f})",
            }
        # Fail closed when Postgres cannot verify monthly quota.
        quota = cost.training_quota_payload(who)
        quota_usd = float(quota.get("quota_usd") or 0.0)
        rem_usd = float(quota.get("remaining_usd") or 0.0)
        if not auth.is_operator_role(role):
            if quota_usd <= 0.0 or rem_usd <= 0.0:
                return {
                    "ok": False,
                    "error": "insufficient monthly training credit for teaching jobs",
                    "quota": quota,
                    "buy_credits_url": "/settings/billing",
                }
            if requested_cap > rem_usd:
                return {
                    "ok": False,
                    "error": (
                        f"insufficient training credits: max_cost_usd (${requested_cap:.2f}) "
                        f"exceeds remaining balance (${rem_usd:.2f})"
                    ),
                    "quota": quota,
                    "buy_credits_url": "/settings/billing",
                }
        job = teaching_jobs.create(
            who, teach=teach, student_params_m=st["params_m"], mode=mode, tier=tier,
            max_cost_usd=requested_cap,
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
        return {"ok": False, "error": f"the store is down (quota check failed closed): {exc}"}
    _invalidate_quota(who)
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
    class_slug = spec_compose.MODEL_CLASS_TO_SHIP_CLASS.get(mc_raw, "ned-kelly-100m")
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

    student_size_map = {"ned-kelly-100m": "100m", "fred-emery": "500m", "on-premise-1b": "1b", "cloud-3b": "3b"}
    size_str = student_size_map.get(class_slug, "100m")
    try:
        st = _teaching_student({"class_id": class_slug if class_slug in ("ned-kelly-100m", "fred-emery") else None, "size": size_str})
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


