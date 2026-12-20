"""Ship classes and their bases, read from `fleet.models` / `fleet.ship_bases` (classes folded into models).

Nothing Up's canonical fleet spine:
  - `fleet.models` rows of kind 'ship': `ned-kelly-100m`, `ned-kelly-7m`, `ned-kelly-400k`, `fred-emery`.
  - `fleet.ship_bases`: frozen pretrained bases per `(class_id, licence_track)` (`'research'` vs `'commercial'`),
    carrying validated FKs to `library.tokenisers`, `fleet.run_specs`, and `fleet.runs`.
"""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import text

from nothingup.viable import store

_CACHE_TTL = 60.0
_CACHE: dict[str, Any] = {"at": 0.0, "classes": None}

_SLUG_RE = re.compile(r"[^a-z0-9-]+")

SHAPES_PATH = Path(__file__).with_name("ship_shapes.json")

LICENCE_TRACKS: tuple[str, ...] = ("research", "commercial")
BASE_STATUSES: tuple[str, ...] = ("draft", "active", "control", "retired")

# Map official `library.tokenisers.id` -> Bench `preset_key`
TOKENISER_ID_TO_PRESET: dict[str, str] = {
    "276c192f6fe73b4465d13175e60a6956f8767d2a": "spm-bpe-2k",
    "bc5c5da51c101c01e540b47fb8d539ac465deb1d": "spm-bpe-8k",
    "db9a6d2a98224071d28050d77512c4e15b529114": "spm-bpe-16k",
    "6f872e7d723cfafef392de49e0d53a0bbfb35ba2": "byte-bpe-32k",
}

LEGACY_CLASS_ALIASES: dict[str, str] = {
    "ned-kelly": "ned-kelly-7m",
    "ned-7m": "ned-kelly-7m",
    "ned-400k": "ned-kelly-400k",
    "ned-100m": "ned-kelly-100m",
    "100m": "ned-kelly-100m",
    "emery-300m": "fred-emery",  # retired 10 December (decision 605): old links still resolve
    "emery-500m": "fred-emery",
}


def combine_licence_tracks(parent_track: str | None, child_track: str | None) -> str:
    """Monotonic licence lattice (`research < commercial`): commercial requires every ancestor and input to be commercial."""
    p = (parent_track or "commercial").strip().lower()
    c = (child_track or p).strip().lower()
    if p == "commercial" and c == "commercial":
        return "commercial"
    return "research"


def shapes() -> dict[str, Any]:
    """Every class's shape, keyed by class id. Empty when the export has not been run."""
    try:
        raw = json.loads(SHAPES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if "ned-kelly" in raw and "ned-kelly-7m" not in raw:
        raw["ned-kelly-7m"] = raw["ned-kelly"]
    return raw


@dataclass(frozen=True, slots=True)
class ShipBase:
    """One frozen starting point of a ship class."""

    id: str
    class_id: str
    code: str
    label: str
    licence_track: str
    status: str
    tokeniser_id: str
    run_spec_id: str | None = None
    run_id: str | None = None
    supersedes: str | None = None
    variant: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    checkpoint: dict[str, Any] = field(default_factory=dict)
    measured: dict[str, Any] = field(default_factory=dict)
    spec: dict[str, Any] | None = None

    @property
    def tokeniser_preset(self) -> str | None:
        if self.tokeniser_id in TOKENISER_ID_TO_PRESET:
            return TOKENISER_ID_TO_PRESET[self.tokeniser_id]
        tok = (self.spec or {}).get("tokeniser") or {}
        kind = str(tok.get("kind") or "spm-bpe")
        vocab = int(tok.get("vocab") or 0)
        if vocab in (4096, 8192, 16384, 32768, 49152, 65536):
            return f"{kind}-{vocab // 1024}k"
        if vocab == 2048:
            return f"{kind}-2k"
        return None

    def template_spec(self) -> dict[str, Any] | None:
        if isinstance(self.spec, dict) and self.spec:
            return copy.deepcopy(self.spec)
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "class_id": self.class_id,
            "code": self.code,
            "label": self.label,
            "licence_track": self.licence_track,
            "status": self.status,
            "tokeniser_id": self.tokeniser_id,
            "tokeniser_preset": self.tokeniser_preset,
            "run_spec_id": self.run_spec_id,
            "run_id": self.run_id,
            "supersedes": self.supersedes,
            "variant": self.variant,
            "model": self.model,
            "checkpoint": self.checkpoint,
            "measured": self.measured,
        }


@dataclass(frozen=True, slots=True)
class ShipClass:
    """A family of Nothing Up ships, with its bases and the defaults a builder inherits."""

    id: str
    title: str
    size: str
    slug: str
    defaults: dict[str, Any]
    basis: dict[str, Any]
    visibility: str
    bases: tuple[ShipBase, ...]
    model_key: str | None = None

    def base(self, base_id: str) -> ShipBase | None:
        found = next((b for b in self.bases if b.id == base_id), None)
        if found is not None:
            return found
        # Support slot lookup ('base-a', 'base-b') or code lookup ('Base A', 'Base B', 'c22')
        low = base_id.strip().lower()
        return next(
            (
                b
                for b in self.bases
                if b.code.lower() == low or str((b.variant or {}).get("slot") or "").lower() == low
            ),
            None,
        )

    def recommended(self, *, licence_track: str | None = None) -> ShipBase | None:
        """Select the best base for `licence_track` (respecting the `research <= commercial` lattice)."""
        if not self.bases:
            return None
        non_retired = [b for b in self.bases if b.status != "retired"] or list(self.bases)
        if licence_track == "commercial":
            comm = [b for b in non_retired if b.licence_track == "commercial"]
            for st in ("active", "control", "draft"):
                hit = next((b for b in comm if b.status == st), None)
                if hit is not None:
                    return hit
            return None
        if licence_track == "research":
            res = [b for b in non_retired if b.licence_track == "research"]
            for st in ("active", "control", "draft"):
                hit = next((b for b in res if b.status == st), None)
                if hit is not None:
                    return hit
            # A commercial base may also be fine-tuned into a research variant
            for st in ("active", "control", "draft"):
                hit = next((b for b in non_retired if b.status == st), None)
                if hit is not None:
                    return hit
            return non_retired[0]
        # Unspecified track: prefer active commercial, then active research, then control, then draft
        for track in ("commercial", "research"):
            hit = next((b for b in non_retired if b.status == "active" and b.licence_track == track), None)
            if hit is not None:
                return hit
        for st in ("control", "draft"):
            hit = next((b for b in non_retired if b.status == st), None)
            if hit is not None:
                return hit
        return non_retired[0]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model_key": self.model_key,
            "title": self.title,
            "size": self.size,
            "slug": self.slug,
            "defaults": self.defaults,
            "basis": self.basis,
            "visibility": self.visibility,
            "bases": [b.as_dict() for b in self.bases],
        }


def _fetch() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with store.session() as s:
        classes = [
            dict(r)
            for r in s.execute(
                text(
                    "select class_id as id, model_key, name as title, size, class_id as slug, "
                    "defaults, basis, visibility "
                    "from fleet.models where kind = 'ship' and class_id is not null "
                    "order by created_at, class_id"
                )
            )
            .mappings()
            .all()
        ]
        bases = [
            dict(r)
            for r in s.execute(
                text(
                    "select sb.id, sb.class_id, sb.code, sb.label, sb.licence_track, sb.status, "
                    "sb.tokeniser_id, sb.run_spec_id, sb.run_id, sb.supersedes, "
                    "sb.variant, sb.model, sb.checkpoint, sb.measured, sb.created_at, "
                    "rs.spec as run_spec "
                    "from fleet.ship_bases sb "
                    "left join fleet.run_specs rs on rs.run_id = sb.run_spec_id "
                    "order by sb.created_at, sb.id"
                )
            )
            .mappings()
            .all()
        ]
    return {c["id"]: c for c in classes}, bases


def _build() -> list[ShipClass]:
    by_class, rows = _fetch()
    grouped: dict[str, list[ShipBase]] = {cid: [] for cid in by_class}
    for r in rows:
        if r["class_id"] not in grouped:
            continue
        raw_spec = r.get("run_spec")
        spec_dict = dict(raw_spec) if isinstance(raw_spec, dict) else None
        grouped[r["class_id"]].append(
            ShipBase(
                id=str(r["id"]),
                class_id=str(r["class_id"]),
                code=str(r["code"]),
                label=str(r["label"]),
                licence_track=str(r["licence_track"]),
                status=str(r["status"]),
                tokeniser_id=str(r["tokeniser_id"]),
                run_spec_id=str(r["run_spec_id"]) if r.get("run_spec_id") else None,
                run_id=str(r["run_id"]) if r.get("run_id") else None,
                supersedes=str(r["supersedes"]) if r.get("supersedes") else None,
                variant=dict(r["variant"] or {}),
                model=dict(r["model"] or {}),
                checkpoint=dict(r["checkpoint"] or {}),
                measured=dict(r["measured"] or {}),
                spec=spec_dict,
            )
        )
    out: list[ShipClass] = []
    for cid, c in by_class.items():
        out.append(
            ShipClass(
                id=str(c["id"]),
                model_key=str(c["model_key"]) if c.get("model_key") else None,
                title=str(c["title"]),
                size=str(c["size"]),
                slug=str(c["slug"]),
                defaults=dict(c["defaults"] or {}),
                basis=dict(c["basis"] or {}),
                visibility=str(c["visibility"]),
                bases=tuple(grouped.get(cid) or ()),
            )
        )
    return out


def classes(*, fresh: bool = False) -> list[ShipClass]:
    """Every class with its bases, cached for a minute. Raises `store.StoreDown` when the store cannot be read."""
    now = time.time()
    if not fresh and _CACHE["classes"] is not None and now - float(_CACHE["at"]) < _CACHE_TTL:
        return list(_CACHE["classes"])
    built = _build()
    _CACHE["classes"] = built
    _CACHE["at"] = now
    return list(built)


def class_by_slug(slug: str) -> ShipClass | None:
    target = LEGACY_CLASS_ALIASES.get(slug, slug)
    return next((c for c in classes() if c.slug == target), None)


def class_by_id(class_id: str) -> ShipClass | None:
    target = LEGACY_CLASS_ALIASES.get(class_id, class_id)
    return next((c for c in classes() if c.id == target), None)


def base_by_id(base_id: str) -> ShipBase | None:
    for c in classes():
        found = next((b for b in c.bases if b.id == base_id), None)
        if found is not None:
            return found
    return None


def invalidate() -> None:
    """Forget the cache: a write happened, or a test wants a fresh read."""
    _CACHE["classes"] = None
    _CACHE["at"] = 0.0
