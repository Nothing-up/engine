"""Taught text in the Factory: which open model may teach a student, which may grade it, and what licence the lessons
carry (3 December 2026, the Factory teaching plan, Slices 1 and 2).

A founder in Intermediate or Advanced asks for lessons written for her ship: a teacher writes them from the founder's
seeds, code checks what code can (`grpo_torch`'s verifiers, `heldout_leak`'s eight-word runs), and a grader from
another lab scores the rest. This module holds the four rules that decide whether such a request may sail; the writing
itself is the worker's (`thorp/app/restraint_box.py` is the first, hand-built run of it).

    the catalogue   fleet.teaching_models: every teacher and grader, one row each
    the band        a teacher roughly 15-50x the student's size; past the stretch ceiling only the yard may go
    the grader      never the teacher's own family (a model prefers its own writing)
    the licence     the lessons carry the strictest licence among the base, the shelves, the teacher and the grader;
                    if that is stricter than the founder declared, the spec is refused and the culprit named

And one rule of the house's above all of them: a model whose licence makes a model trained on its outputs carry its
name ("Built with ...", a name that begins "Llama") is never hired, whatever the founder declares. Justin, 3 December:
"I dont' want to have to call my models qwen or llama as an example".

The quote is two passes on one box (the teacher, then the grader on the freed cards), so the box is sized to the
larger of the two, not their sum. A model whose throughput has not been measured gives no quote, and says so.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from nothingup.corpus import licences as _licences

POSTURES: tuple[str, ...] = ("commercial_clean", "commercial_attributed", "non_commercial")
RANK: dict[str, int] = {p: i for i, p in enumerate(POSTURES)}
PLAIN: dict[str, str] = {
    "commercial_clean": "Unrestricted commercial: public domain, CC0, MIT, Apache 2.0, our own text",
    "commercial_attributed": "Commercial with credit: CC BY, CC BY-SA, ODC-By and licences that ask for a notice",
    "non_commercial": "Non-commercial research only: CC BY-NC and its kin",
}

# Canonical licence keys from `nothingup.corpus.licences` (`library.licences`) and the posture each puts on what is trained
# from it. A key not here (`unprovenanced` or unrecognised) is refused rather than guessed.
RIGHTS_POSTURE: dict[str, str] = _licences.rights_posture_map()

RECIPES: tuple[str, ...] = (
    "domain_qa_abstain", "tool_calling", "classification_triage", "concise_reasoning", "code_synthesis",
)

# The code checks each recipe runs before any model grades (CPU, no hire). `heldout_leak` always: a lesson that
# repeats a test's question is a leak whatever it teaches.
DEFAULT_SIEVE: dict[str, tuple[str, ...]] = {
    "tool_calling": ("json_schema_ast", "epistemic_restraint", "heldout_leak"),
    "code_synthesis": ("python_exec", "heldout_leak"),
    "domain_qa_abstain": ("epistemic_restraint", "heldout_leak"),
    "classification_triage": ("if_constraints", "heldout_leak"),
    "concise_reasoning": ("if_constraints", "epistemic_restraint", "heldout_leak"),
}

# Intermediate picks one of these; the yard may ask any count.
TOKEN_STEPS: tuple[int, ...] = (5_000_000, 20_000_000, 50_000_000, 100_000_000, 250_000_000)

EXPECTED_YIELD = 0.70  # share of written tokens that pass the sieve and the grader, until a job measures its own
SETUP_HOURS = 0.5  # two model loads and the sharding, on one box
MIN_GRADER_SCORE = 0.80


@dataclass(frozen=True, slots=True)
class Band:
    """The teachers fit for a student of up to `max_student_m` million parameters, in billions."""

    max_student_m: float
    ideal_lo_b: float
    ideal_hi_b: float
    stretch_b: float
    completion_cap: int

    def fit(self, band_b: float) -> str:
        if self.ideal_lo_b <= band_b <= self.ideal_hi_b:
            return "ideal"
        if self.ideal_hi_b < band_b <= self.stretch_b:
            return "stretch"
        return "out"

    def as_dict(self) -> dict[str, Any]:
        return {
            "ideal_lo_b": self.ideal_lo_b,
            "ideal_hi_b": self.ideal_hi_b,
            "stretch_b": self.stretch_b,
            "completion_cap": self.completion_cap,
        }


# Ned Kelly (7m), Edith Cowan (70m), Fred Emery (500m), the 1B class. A small student cannot hold a large teacher's
# long answers, so the cap on a lesson's length rises with her.
BANDS: tuple[Band, ...] = (
    Band(20, 0.3, 7, 14, 128),
    Band(150, 7, 32, 35, 256),
    Band(600, 14, 49, 80, 512),
    Band(math.inf, 27, 80, 120, 1024),
)


def band_for(student_params_m: float) -> Band:
    for b in BANDS:
        if student_params_m <= b.max_student_m:
            return b
    return BANDS[-1]


def params_m_of(size: str | float | int) -> float:
    """'70m' -> 70.0, '1b' -> 1000.0, '400k' -> 0.4; a number is taken as millions."""
    if isinstance(size, (int, float)):
        return float(size)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmb])\s*", str(size).lower())
    if not m:
        raise ValueError(f"cannot read a size from {size!r}; write it as 70m, 1b or 400k")
    return float(m.group(1)) * {"k": 0.001, "m": 1.0, "b": 1000.0}[m.group(2)]


@dataclass(frozen=True, slots=True)
class TeachingModel:
    """One row of fleet.teaching_models."""

    id: str
    title: str
    family: str
    hf_repo: str
    roles: tuple[str, ...]
    total_params_b: float
    active_params_b: float
    effective_band_b: float
    min_vram_gb: int
    licence_spdx: str
    licence_posture: str
    naming_clause: str | None = None
    hf_revision: str | None = None
    tokeniser_id: str | None = None
    tok_per_sec: float | None = None
    tok_per_sec_gpu: str | None = None
    recipe_scores: dict[str, float] = field(default_factory=dict)
    notes: str = ""
    active: bool = True

    @classmethod
    def from_row(cls, r: dict[str, Any]) -> TeachingModel:
        def num(v: Any) -> float | None:
            return None if v is None else float(v)

        return cls(
            id=str(r["id"]),
            title=str(r["title"]),
            family=str(r["family"]),
            hf_repo=str(r["hf_repo"]),
            roles=tuple(r.get("roles") or ()),
            total_params_b=float(r["total_params_b"]),
            active_params_b=float(r["active_params_b"]),
            effective_band_b=float(r["effective_band_b"]),
            min_vram_gb=int(r["min_vram_gb"]),
            licence_spdx=str(r["licence_spdx"]),
            licence_posture=str(r["licence_posture"]),
            naming_clause=r.get("naming_clause") or None,
            hf_revision=r.get("hf_revision") or None,
            tokeniser_id=r.get("tokeniser_id") or None,
            tok_per_sec=num(r.get("tok_per_sec")),
            tok_per_sec_gpu=r.get("tok_per_sec_gpu") or None,
            recipe_scores={k: float(v) for k, v in dict(r.get("recipe_scores") or {}).items()},
            notes=str(r.get("notes") or ""),
            active=bool(r.get("active", True)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "family": self.family,
            "hf_repo": self.hf_repo,
            "hf_revision": self.hf_revision,
            "roles": list(self.roles),
            "total_params_b": self.total_params_b,
            "active_params_b": self.active_params_b,
            "effective_band_b": self.effective_band_b,
            "tokeniser_id": self.tokeniser_id,
            "min_vram_gb": self.min_vram_gb,
            "tok_per_sec": self.tok_per_sec,
            "tok_per_sec_gpu": self.tok_per_sec_gpu,
            "licence_spdx": self.licence_spdx,
            "licence_posture": self.licence_posture,
            "naming_clause": self.naming_clause,
            "recipe_scores": dict(self.recipe_scores),
            "notes": self.notes,
            "active": self.active,
        }


_CACHE_TTL = 60.0
_CACHE: dict[str, Any] = {"at": 0.0, "models": None}


def catalogue(*, fresh: bool = False) -> list[TeachingModel]:
    """Every row of fleet.teaching_models, cached for a minute. Raises `store.StoreDown` when the store cannot be read."""
    now = time.monotonic()
    if not fresh and _CACHE["models"] is not None and now - _CACHE["at"] < _CACHE_TTL:
        return list(_CACHE["models"])
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        rows = [dict(r) for r in s.execute(text("select * from fleet.teaching_models order by id")).mappings().all()]
    models = [TeachingModel.from_row(r) for r in rows]
    _CACHE.update(at=now, models=models)
    return list(models)


def by_id(models: list[TeachingModel]) -> dict[str, TeachingModel]:
    return {m.id: m for m in models}


# ---------------------------------------------------------------- the house's rule, the band, the grader


def naming_refusal(m: TeachingModel) -> str | None:
    """The one refusal no posture lifts: a licence that would make a ship carry another lab's name."""
    if m.naming_clause:
        return (
            f"{m.title}'s licence ({m.licence_spdx}) makes a model trained on its outputs {m.naming_clause}; "
            "the house does not name its ships after another lab's"
        )
    return None


def band_teachers(
    student_params_m: float,
    models: list[TeachingModel],
    recipe: str | None = None,
    *,
    include_stretch: bool = False,
    usd_per_hour: float | None = None,
) -> list[dict[str, Any]]:
    """The hireable teachers for this student, best first.

    Ideal-band teachers come before stretch ones. Inside a fit, a teacher with a measured recipe score and throughput
    ranks by score / sqrt(dollars per million accepted tokens); one not yet measured follows, by name, and its row says
    what is missing. Teachers past the stretch ceiling never appear: the yard names one by id to override the band.
    """
    band = band_for(student_params_m)
    out: list[dict[str, Any]] = []
    for m in models:
        if not m.active or "teacher" not in m.roles or naming_refusal(m):
            continue
        fit = band.fit(m.effective_band_b)
        if fit == "out" or (fit == "stretch" and not include_stretch):
            continue
        usd = usd_per_million_accepted(m, usd_per_hour) if usd_per_hour else None
        score = m.recipe_scores.get(recipe) if recipe else None
        rank = score / math.sqrt(usd) if (score is not None and usd) else None
        missing = [w for w, v in (("recipe score", score), ("throughput", m.tok_per_sec)) if v is None]
        out.append({
            "model": m.as_dict(),
            "fit": fit,
            "rank_score": rank,
            "usd_per_1m_accepted": usd,
            "unmeasured": missing,
        })
    out.sort(key=lambda r: (r["fit"] != "ideal", r["rank_score"] is None, -(r["rank_score"] or 0.0), r["model"]["id"]))
    return out


def graders_for(teacher: TeachingModel, models: list[TeachingModel]) -> list[TeachingModel]:
    """The graders a teacher's lessons may go to: active, a grader by role, no naming clause, another family."""
    return [
        m for m in models
        if m.active and "grader" in m.roles and not naming_refusal(m) and m.family != teacher.family
    ]


# ---------------------------------------------------------------- the licence


@dataclass(frozen=True, slots=True)
class Ingredient:
    """One thing the lessons are made from: the base, a shelf, the teacher, the grader."""

    kind: str  # base | shelf | teacher | grader | seed
    name: str
    posture: str | None  # None: no licence recorded
    rights: str | None = None  # its Library rights key (library_books.RIGHTS), when it has one

    @classmethod
    def of_rights(cls, kind: str, name: str, rights: str | None) -> Ingredient:
        return cls(kind, name, posture_of_rights(rights), rights)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "posture": self.posture, "rights": self.rights}


def posture_of_rights(key: str | None) -> str | None:
    """A Library rights key's posture; None when the key is unknown or absent."""
    return RIGHTS_POSTURE.get(key or "")


def effective_licence(ingredients: list[Ingredient]) -> str | None:
    """The strictest posture among the ingredients; None when any one has no licence recorded."""
    if any(i.posture is None for i in ingredients):
        return None
    if not ingredients:
        return POSTURES[0]
    return max((i.posture for i in ingredients), key=lambda p: RANK[p])  # type: ignore[arg-type, return-value]


def model_ingredient(kind: str, m: TeachingModel) -> Ingredient:
    """A teacher or grader as an ingredient, its SPDX licence read as a Library rights key where the Library has one
    (Apache-2.0 -> apache-2.0, CC-BY-NC-4.0 -> cc-by-nc)."""
    spdx = m.licence_spdx.lower()
    key = spdx if spdx in RIGHTS_POSTURE else re.sub(r"-\d+(?:\.\d+)*$", "", spdx)
    return Ingredient(kind, m.title, m.licence_posture, key if key in RIGHTS_POSTURE else None)


def rights_of_lessons(ingredients: list[Ingredient]) -> str:
    """The Library rights key taught books are filed under: our own when every ingredient is unrestricted, else the
    rights key of the strictest ingredient (so a share-alike or non-commercial term travels with the lessons), and
    `unprovenanced` when that ingredient names no key."""
    posture = effective_licence(ingredients)
    if posture is None:
        return "unprovenanced"
    if posture == POSTURES[0]:
        return "own"
    strictest = [i for i in ingredients if i.posture == posture]
    keyed = [i.rights for i in strictest if i.rights]
    return keyed[0] if keyed else "unprovenanced"


def licence_refusals(declared: str, ingredients: list[Ingredient]) -> list[str]:
    """Every ingredient stricter than the founder declared, or with no licence at all, as a sentence naming it."""
    if declared not in RANK:
        return [f"unknown licence posture {declared!r}; choose from {', '.join(POSTURES)}"]
    out: list[str] = []
    for i in ingredients:
        if i.posture is None:
            out.append(f"the {i.kind} {i.name!r} has no licence recorded; it cannot go into lessons sold on any terms")
        elif i.posture not in RANK:
            out.append(f"the {i.kind} {i.name!r} has an unknown licence posture {i.posture!r}")
        elif RANK[i.posture] > RANK[declared]:
            out.append(
                f"the {i.kind} {i.name!r} is {i.posture.replace('_', ' ')}, stricter than the "
                f"{declared.replace('_', ' ')} you declared"
            )
    return out


# ---------------------------------------------------------------- the quote


def cards_for(models: list[TeachingModel], vram_per_card_gb: int) -> int:
    """Cards on one box for two passes in turn: the larger model's need, not the sum."""
    need = max((m.min_vram_gb for m in models), default=0)
    return max(1, math.ceil(need / vram_per_card_gb))


def usd_per_million_accepted(m: TeachingModel, usd_per_hour: float, yield_: float = EXPECTED_YIELD) -> float | None:
    if not m.tok_per_sec:
        return None
    written_per_hour = m.tok_per_sec * 3600.0
    return usd_per_hour / (written_per_hour * yield_ / 1e6)


def quote_job(
    teacher: TeachingModel,
    grader: TeachingModel | None,
    target_tokens: int,
    *,
    usd_per_card_hour: float,
    vram_per_card_gb: int,
    yield_: float = EXPECTED_YIELD,
    sieve_pass: float = 0.85,
    setup_hours: float = SETUP_HOURS,
) -> dict[str, Any]:
    """Hours and dollars for a job, or `usd: None` with the reason when a model's throughput is unmeasured.

    hours = written / teacher tok/s + sieved / grader tok/s + setup, where written = target / yield and sieved is the
    share the code checks keep. `sieve_pass` is the code checks' share of `yield_`, so the grader reads fewer tokens
    than the teacher wrote.
    """
    models = [teacher] + ([grader] if grader else [])
    cards = cards_for(models, vram_per_card_gb)
    written = target_tokens / yield_
    sieved = written * sieve_pass
    unmeasured = [m.title for m in models if not m.tok_per_sec]
    out: dict[str, Any] = {
        "cards": cards,
        "vram_per_card_gb": vram_per_card_gb,
        "written_tokens": round(written),
        "graded_tokens": round(sieved) if grader else 0,
        "accepted_tokens": target_tokens,
        "hours": None,
        "usd": None,
        "why_blank": None,
    }
    if unmeasured:
        out["why_blank"] = f"throughput not measured for {', '.join(unmeasured)}"
        return out
    hours = written / float(teacher.tok_per_sec) / 3600.0  # type: ignore[arg-type]
    if grader:
        hours += sieved / float(grader.tok_per_sec) / 3600.0  # type: ignore[arg-type]
    hours += setup_hours
    out["hours"] = round(hours, 3)
    out["usd"] = round(hours * cards * usd_per_card_hour, 2)
    return out


# ---------------------------------------------------------------- the whole check


def check(
    teach: Any,
    *,
    student_params_m: float,
    mode: str,
    models: list[TeachingModel],
    ingredients: list[Ingredient] | None = None,
) -> list[str]:
    """Every reason this `teach` block may not sail, as sentences; empty when it may.

    `teach` is a `spec.TeachSpec` (or its dict). `ingredients` are the base and shelves the caller resolved; the
    teacher and grader are added here from the catalogue.
    """
    from nothingup.kernel import spec as spec_mod

    t = teach if isinstance(teach, spec_mod.TeachSpec) else spec_mod.TeachSpec.model_validate(teach)
    mode = (mode or "advanced").strip().lower()
    cat = by_id(models)
    errors: list[str] = []

    teacher = cat.get(t.teacher)
    if teacher is None:
        errors.append(f"no teacher {t.teacher!r} in the catalogue")
    else:
        if not teacher.active:
            errors.append(f"{teacher.title} is not hired at present")
        if "teacher" not in teacher.roles:
            errors.append(f"{teacher.title} is not a teacher")
        if (why := naming_refusal(teacher)) is not None:
            errors.append(why)
        band = band_for(student_params_m)
        fit = band.fit(teacher.effective_band_b)
        if fit != "ideal":
            span = f"{band.ideal_lo_b:g}B-{band.ideal_hi_b:g}B"
            say = (
                f"{teacher.title} ({teacher.effective_band_b:g}B) is outside the {span} band for a "
                f"{student_params_m:g}M student"
            )
            if mode != "advanced":
                errors.append(say)
            elif not t.allow_out_of_band:
                errors.append(say + "; set allow_out_of_band to override")

    grader = None
    if t.model_grader is not None:
        grader = cat.get(t.model_grader)
        if grader is None:
            errors.append(f"no grader {t.model_grader!r} in the catalogue")
        else:
            if not grader.active:
                errors.append(f"{grader.title} is not hired at present")
            if "grader" not in grader.roles:
                errors.append(f"{grader.title} is not a grader")
            if (why := naming_refusal(grader)) is not None:
                errors.append(why)
            if teacher is not None and grader.family == teacher.family:
                errors.append(
                    f"{grader.title} and {teacher.title} are both {teacher.family}; a grader must come from another lab"
                )

    if t.logit_bridge_teacher is not None:
        bridge = cat.get(t.logit_bridge_teacher)
        if bridge is None:
            errors.append(f"no logit bridge {t.logit_bridge_teacher!r} in the catalogue")
        elif "logit_bridge" not in bridge.roles or not bridge.tokeniser_id:
            errors.append(f"{bridge.title} shares no tokeniser with the house, so it cannot pass its logits")

    if mode == "intermediate" and t.target_tokens not in TOKEN_STEPS:
        steps = ", ".join(f"{s // 1_000_000}M" for s in TOKEN_STEPS)
        errors.append(f"target_tokens {t.target_tokens:,} is not one of the vetted steps ({steps})")

    parts = list(ingredients or [])
    if teacher is not None:
        parts.append(model_ingredient("teacher", teacher))
    if grader is not None:
        parts.append(model_ingredient("grader", grader))
    errors.extend(licence_refusals(t.licence_posture, parts))
    return errors


def sieve_for(teach: Any) -> list[str]:
    """The code checks a teach block runs: its own list, or its recipe's defaults."""
    graders = teach.get("deterministic_graders") if isinstance(teach, dict) else teach.deterministic_graders
    recipe = teach.get("recipe") if isinstance(teach, dict) else teach.recipe
    return list(graders) if graders else list(DEFAULT_SIEVE.get(recipe, ("heldout_leak",)))
