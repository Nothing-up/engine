"""Nothing Up's fleet: stars, ships, voyages and loops, defined once (2026-11-07, Justin).

The words the experiments are run in, as types, so the harness, the queue, the steering sessions
and the dashboard all read one definition instead of spec comments, scripts and prose.

- A **Star** is a mechanism a model can grow inside itself (a waypoint on the star map): a
  previous-word head, a duplicate-word head, a Nevermore. It has a test that scores it, a threshold
  at which it counts as lit, the stars it rests on, and a plain-English write-up.
- A **Ship** is a line of enquiry. In the Star Fleet each ship searches for one star; the First
  Fleet (the ships named before 7 November) is archived: its runs stay in the ledger, labelled.
- A **Voyage** is a campaign several ships take part in to find something (Justin, 07:00; it was
  called a loop): a goal, the outcomes it is judged on, the levers it may turn and their limits, a
  stop rule, the ships it sails with, and the scripts that run, fit and steer it. Each of its runs
  belongs to one of its ships.

This module is pure Python (no MLX), so anything can import it.
"""

from __future__ import annotations

from dataclasses import dataclass

from nothingup.viable.fleet_catalog import (  # noqa: F401
    CHAINS,
    FITOUTS,
    METHODS,
    NURSERY,
    PARAGRAPH,
    PROXY,
    RUNGS,
    SIEVES,
    SOUNDINGS,
    STARS,
    TRICKS,
    Chain,
    Fitout,
    FitoutStage,
    Fleet,
    Method,
    Rung,
    Sieve,
    Sounding,
    Stage,
    Star,
    Trick,
    _preset,
    chains,
    grading,
    performed,
    stages_of,
)
from nothingup.viable.fleet_expeditions import (  # noqa: F401
    EXPEDITIONS,
    TERMS,
    VOYAGES,
    Expedition,
    Lever,
    Outcome,
    StopRule,
    Voyage,
)

# ------------------------------------------------------------------------- classes and fitouts



# what a ship is fitted out with: the spec less its size (the class), its luck (the seed), its
# instruments (eval, checkpoint) and its labels (name, ship, experiment, question). Two specs with
# the same fitout and class are the same ship; their runs are its sailings.
FITOUT_DATA = ("recipe", "passes", "order", "first", "first_repeats", "stages")
FITOUT_TOKENISER = ("kind", "vocab", "byte_fallback", "train_on")


def _list_identity(path: str | None) -> str | None:
    """A list's content hash, so a shelf is known by its books, not only its file name."""
    if not path:
        return path
    import hashlib

    from nothingup.kernel import paths

    p = paths.resolve(path)
    return f"{path}#{hashlib.sha1(p.read_bytes()).hexdigest()[:10]}" if p.exists() else path


def named_fitout(key: str | None) -> str | None:
    """A fitout's name, hand-curated (FITOUTS) or made in the UI (data/fitouts/<key>.json); None if no
    such fitout exists."""
    if not key:
        return None
    if key in FITOUTS:
        return FITOUTS[key].name
    from nothingup.viable import fitouts

    saved = fitouts.load(key)
    return (saved or {}).get("name") if saved else None


def assign_fitout(spec: dict) -> dict:
    """The named fitout a voyage is a variation of (S5 policy 'fitout', Justin 2026-11-07 18:10: "no run
    occurs without a named fitout"), as {"key", "variation"}. A spec that names one keeps it; a voyage
    compiled from a fitout (its experiment reads "Fitout <key>: ...") is that fitout, its census variation
    from the name's "~<variation>"; every other voyage is a variation of one of the two four-cards fitouts
    (Justin: "align them with the 2 fitouts we currently have and just variations of those 2"): the
    keel's (keel-cards-cause) for the 300k, the pilot's (pilot-cards-cause) for the 1m and up, the
    variation its own name less the seed. The generators write it into each spec; the gate only reads it."""
    import re

    have = spec.get("fitout")
    if isinstance(have, dict) and have.get("key"):
        return {"key": have["key"], "variation": have.get("variation")}
    name = spec.get("name") or ""
    m = re.match(r"Fitout ([\w.-]+):", spec.get("experiment") or "")
    if m:
        var = re.search(r"~(.+?)-(?:pre|post\d+)-s\d+$", name)
        return {"key": m.group(1), "variation": var.group(1) if var else None}
    preset = ((spec.get("model") or {}).get("preset") or "").split("-")[0]
    key = "keel-cards-cause" if preset == FITOUTS["keel-cards-cause"].preset else "pilot-cards-cause"
    return {"key": key, "variation": re.sub(r"-(?:s|seed)\d+$", "", name) or None}


def with_fitout(spec: dict) -> dict:
    """The spec with its named fitout written in (assign_fitout), for the spec generators."""
    return {**spec, "fitout": assign_fitout(spec)}


def fitout_of(spec: dict) -> dict:
    d, t, m = spec.get("data", {}), spec.get("tokeniser", {}), spec.get("model", {})
    out = {
        "data": {k: d[k] for k in FITOUT_DATA if k in d},
        "tokeniser": {k: t[k] for k in FITOUT_TOKENISER if k in t},
        "context": m.get("context"),
        "optim": dict(spec.get("optim", {})),
        "seeded_from": spec.get("seeded_from"),
    }
    # fields added after ships were registered count only when set, so an older ship's key never
    # moves (07:20 to 08:15 on 7 November an always-present "transplant": null moved every key)
    if spec.get("transplant"):
        out["transplant"] = spec["transplant"]
    if spec.get("model", {}).get("positions", "learned") != "learned":  # rotary positions, round 2
        out["positions"] = spec["model"]["positions"]
    for k in ("recipe", "first"):
        if k in out["data"]:
            out["data"][k] = _list_identity(out["data"][k])
    if "stages" in out["data"]:  # each stage's shelf is known by its books too
        out["data"]["stages"] = [
            {**st, "recipe": _list_identity(st.get("recipe"))} for st in out["data"]["stages"]
        ]
    if out["tokeniser"].get("train_on") not in (None, "recipe"):
        out["tokeniser"]["train_on"] = _list_identity(out["tokeniser"]["train_on"])
    return out


def fitout_id(spec: dict) -> str:
    import hashlib
    import json

    return hashlib.sha1(json.dumps(fitout_of(spec), sort_keys=True).encode()).hexdigest()[:12]


def ship_key(spec: dict) -> str:
    return f"{spec.get('model', {}).get('preset')}:{fitout_id(spec)}"


def describe(spec: dict) -> str:
    """The fitout in a line, the ship's subtitle: 1m · stars-fiction · 4,096 · x2 · lr 2e-3."""
    d, t, o = spec.get("data", {}), spec.get("tokeniser", {}), spec.get("optim", {})
    shelf = str(d.get("recipe", "")).split("/")[-1].removesuffix(".csv")
    bits = [
        str(spec.get("model", {}).get("preset")),
        shelf,
        f"{t.get('vocab', 0):,}",
        f"x{d.get('passes')}",
        f"lr {o.get('lr'):g}",
    ]
    if d.get("first"):
        bits.append(
            f"first {str(d['first']).split('/')[-1].removesuffix('.csv')} x{d.get('first_repeats', 1)}"
        )
    cw = o.get("copy_weight") or {}
    if cw.get("alpha"):
        bits.append(f"copy-weighted x{cw['alpha']} ({cw.get('kind', 'induction')})")
    tp = spec.get("transplant")
    if tp:
        bits.append(f"{tp.get('star', 'previous_word')} heads from {tp['from_run']}")
    sf = spec.get("seeded_from")
    if sf:
        sf = sf if isinstance(sf, dict) else {"run": sf}
        scale = f" x{sf['lr_scale']}" if sf.get("mode") == "slow" else ""
        bits.append(f"seeded from {sf['run']} ({sf.get('mode', 'free')}{scale})")
    return " · ".join(bits)


# ---------------------------------------------------------------------------------------- ships


@dataclass(frozen=True)
class Ship:
    """A ship: a size fitted out one way (its training content and method, the fitout). Its runs are its
    voyages, one per seed. Named once, when first registered, and never renamed. Registered in Postgres
    (`fleet.ships`, thorp/ship_store.py)."""

    key: str  # "<preset>:<fitout id>"
    name: str
    preset: str  # its exact shape: a size, or a variant of one (300k-h4)
    size: str  # the size it belongs to (300k)
    subtitle: str  # the fitout in a line
    archived: bool = False  # the First Fleet: ships fitted out before 7 November 06:40
    status: str = "in service"  # or "retired": pruned from the lists, kept in the store (ship_store.retire)
    retired_note: str | None = None
    seeded_from: dict | str | None = None  # the run whose trained mind it starts from (Great Expectations)
    expedition: str | None = None  # the expedition that commissioned it, if any


def _ship(rec) -> Ship:
    return Ship(
        key=rec.key,
        name=rec.name,
        preset=rec.preset,
        size=rec.size,
        subtitle=rec.subtitle,
        archived=rec.archived,
        status=rec.status,
        retired_note=rec.retired_note,
        seeded_from=rec.seeded_from,
        expedition=rec.expedition,
    )


_REGISTER: tuple[float, dict[str, Ship]] | None = None


def register(fresh: bool = False) -> dict[str, Ship]:
    """Every ship registered so far, by key (Postgres, `fleet.ships`; kept half a minute, as the dashboard
    asks for a run's ship once per run)."""
    import time

    global _REGISTER
    if fresh or _REGISTER is None or time.time() - _REGISTER[0] > 30:
        from nothingup.viable import ship_store

        _REGISTER = (time.time(), {r.key: _ship(r) for r in ship_store.ships()})
    return _REGISTER[1]


def clean_name(label: str | None) -> str:
    """A run's ship label less its seed marks: 'Argo II' and 'Smaller Pieces, Rolled Again' are their
    first sailing's ship."""
    import re

    n = (label or "").strip()
    n = re.sub(r"\s*\((seed \d+)\)$", "", n)
    n = re.sub(r",\s*(Rolled Again|Third Roll)$", "", n)
    n = re.sub(r"\s+II$", "", n)
    return n


def ship_for(
    spec: dict,
    label: str | None = None,
    archived: bool = False,
    expedition: str | None = None,
    save: bool = True,
) -> Ship:
    """The ship a spec belongs to: its registered ship, or a new one named after `label` (else the
    spec's own ship label) and registered, unless save is False."""
    from nothingup.viable import ship_store

    key = ship_key(spec)
    reg = register()
    if key in reg:
        return reg[key]
    if save:
        reg = register(fresh=True)
        if key in reg:
            return reg[key]
    name = clean_name(label or spec.get("ship") or spec.get("name"))
    taken = {s.name for s in reg.values()}
    base, i = name, 2
    while name in taken:  # a different fitout under the same label gets a numbered name
        name, i = f"{base} ({i})", i + 1
    preset = str(spec.get("model", {}).get("preset"))
    ship = Ship(
        key=key,
        name=name,
        preset=preset,
        size=ship_store.size_of(preset),
        subtitle=describe(spec),
        archived=archived,
        seeded_from=spec.get("seeded_from"),
        expedition=expedition,
    )
    if save:
        rec = ship_store.add_ship(
        {**ship.__dict__, "fitout_id": fitout_id(spec) if spec.get("fitout") else None}
    )
        ship = _ship(rec)
        register(fresh=True)
    return ship


# ships fitted out before the star map (7 November, 06:40 AEST) are the archived First Fleet;
# the ledger records start times in UTC
ARCHIVE_BEFORE = "2026-11-06T20:40"


def expedition_of_label(name: str | None, label: str | None) -> str | None:
    """The expedition a voyage (a run) belongs to, from its name and ship label: the fallback since 11 November, for
    a spec with no `expedition:` (expedition_of_spec) and a run with no fleet.run_expedition row (expedition_of_run),
    and what the backfill of that table read."""
    if (label or "").startswith("First Light"):
        return "first_light"
    if (label or "").startswith("Fitout: Trigram engine"):
        return "induction"
    if (label or "").startswith("Logic tutor"):
        return "logic_tutor"
    if (label or "").startswith("Arc de Triomphe"):
        return "arc_de_triomphe"
    if (label or "").startswith("SOP v"):
        # the standard launches (9 November): short-name ships, "SOP v0.0.5 at 21m (24 layers)". v0.0.6
        # (and the IFEval standard) are the instruction expedition; the rest are the ladder on Ogden.
        lab = label or ""
        if "IFEval" in lab or "v0.0.6" in lab:
            return "kipling"
        return "ogden"
    if (label or "").startswith("Fitout: Ogden") and "The Smallest Bridge" in (label or ""):
        return "smallest_bridge"
    if (label or "").startswith("Fitout: Ogden"):
        return "ogden"
    if (label or "").startswith(
        ("Cards:", "Fitout: Nothing Up", "Fitout: Thorp")
    ):  # the census runs as the fitout's variations
        return "card_census"
    if (label or "").startswith("Two facts"):
        return "two_facts"
    if (label or "").startswith("Best keel"):
        return "best_keel"
    if (label or "").startswith(("Keel", "Seedling")):
        return "seedling"
    if (label or "").startswith("Apprentice II"):
        return "apprentice_2"
    if (label or "").startswith("Apprentice"):
        return "apprentice"
    if (name or "").startswith("loop-"):
        return "book_value"
    return None


def expedition_of_spec(spec: dict) -> str | None:
    """The expedition a spec sails for: its own top-level `expedition:` (11 November, the audit's item 11: a voyage
    names its expedition outright, a label as `ship` is, so no run id moves), else the label chain above."""
    e = (spec or {}).get("expedition")
    if isinstance(e, str) and e.strip():
        return e.strip()
    return expedition_of_label((spec or {}).get("name"), (spec or {}).get("ship"))


def unknown_expedition(spec: dict) -> str | None:
    """Why a spec's `expedition:` is refused (None when it names none, or one that exists): it must be a key of
    EXPEDITIONS or a row of fleet.expeditions."""
    e = (spec or {}).get("expedition")
    if e is None:
        return None
    if not isinstance(e, str) or not e.strip():
        return f"expedition: {e!r} is not an expedition key"
    if e.strip() in EXPEDITIONS:
        return None
    try:
        from sqlalchemy import text

        from nothingup.viable import store

        with store.session() as s:
            if s.execute(text("select 1 from fleet.expeditions where key = :k"), {"k": e.strip()}).first():
                return None
    except Exception:  # noqa: BLE001  (no store: the code's list is the authority)
        pass
    return f"names expedition {e.strip()!r}, which does not exist (have: {', '.join(sorted(EXPEDITIONS))})"


_RUN_EXPEDITIONS: dict = {"at": float("-inf"), "map": {}}
RUN_EXPEDITIONS_TTL_S = 30.0


def recorded_expeditions(fresh: bool = False) -> dict[str, str]:
    """{run_id: expedition} from fleet.run_expedition (thorp/run_state.py), read at most every 30 s; empty when the
    store cannot be asked (a box, a test with no store), so every reader falls back to the label chain."""
    import time

    if fresh or time.monotonic() - _RUN_EXPEDITIONS["at"] > RUN_EXPEDITIONS_TTL_S:
        m: dict[str, str] = {}
        try:
            from sqlalchemy import text

            from nothingup.viable import store

            with store.session() as s:
                m = dict(s.execute(text("select run_id, expedition from fleet.run_expedition")).fetchall())
        except Exception:  # noqa: BLE001
            m = {}
        _RUN_EXPEDITIONS.update(at=time.monotonic(), map=m)
    return _RUN_EXPEDITIONS["map"]


def expedition_of_run(row: dict) -> str | None:
    """The expedition a ledger run belongs to: its row in fleet.run_expedition (written by the trainer from the spec's
    `expedition:` or the label, backfilled for older runs), else the label chain on its name and ship label."""
    rid = (row or {}).get("run_id")
    if rid:
        e = recorded_expeditions().get(rid)
        if e:
            return e
    return expedition_of_label((row or {}).get("name"), (row or {}).get("ship"))


def ship_of_run(row: dict, save: bool = True) -> Ship:
    """The ship a ledger run belongs to (registering it, and the run as one of its voyages, if save)."""
    import json

    spec = json.loads(row["spec_json"])
    ship = ship_for(
        spec,
        label=row.get("ship") or spec.get("ship"),
        archived=(row.get("started") or "") < ARCHIVE_BEFORE,
        expedition=expedition_of_run(row),
        save=save,
    )
    if save and row.get("run_id"):
        from nothingup.viable import ship_store

        ship_store.add_voyage(row["run_id"], ship.key, row.get("name") or "", spec.get("seed"), row.get("started"))
    return ship



# --------------------------------------------------------------------- legacy labels (until 07:20)




@dataclass(frozen=True)
class LegacyShip:
    """A run label's era, kept so older readers keep working; ships are now `Ship` (above)."""

    name: str
    fleet: Fleet
    question: str
    star: str | None = None  # the star a Star Fleet ship searches for


FIRST_FLEET = (
    "Dinghy",
    "Dinghy II",
    "Argo",
    "Argo II",
    "Endeavour",
    "Four Hundred Books, Second Opinion",
    "Hispaniola",
    "Only Things That Happened",
    "Smaller Pieces",
    "Half The Pieces",
    "Short Memory",
    "Little Argo",
    "Little Argo II",
    "Little Endeavour",
    "Little Hispaniola",
    "Little Mayflower",
)

SHIPS: dict[str, LegacyShip] = {
    **{
        n: LegacyShip(
            n,
            "First Fleet",
            "Archived 7 November: the spelling, shelf and calibration runs before the star map.",
        )
        for n in FIRST_FLEET
    },
}  # stars are destinations, never ships (Justin, 07:20)


def fleet_of(ship: str | None) -> Fleet | None:
    """The fleet a ledger ship label belongs to: loop runs ('Loop 12') belong to their loop's ship."""
    if not ship:
        return None
    if ship in SHIPS:
        return SHIPS[ship].fleet
    if ship.startswith("First Light"):
        return EXPEDITIONS["first_light"].fleet
    if ship.startswith("Fitout: Trigram engine"):
        return EXPEDITIONS["induction"].fleet
    if ship.startswith("Cards:"):
        return EXPEDITIONS["card_census"].fleet
    if ship.startswith("Logic tutor"):
        return EXPEDITIONS["logic_tutor"].fleet
    if ship.startswith("Two facts"):
        return EXPEDITIONS["two_facts"].fleet
    if ship.startswith("Best keel"):
        return EXPEDITIONS["best_keel"].fleet
    if ship.startswith(("Keel", "Seedling")):
        return EXPEDITIONS["seedling"].fleet
    if ship.startswith("Apprentice"):  # both apprentice voyages are Star Fleet
        return EXPEDITIONS["apprentice"].fleet
    if ship.startswith("Loop "):
        return EXPEDITIONS["book_value"].fleet
    return None


voyage_of_label = expedition_of_label
