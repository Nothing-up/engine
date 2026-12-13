r"""Nothing Up as the Liberty Machine: a viable system (2026-11-07, Justin: "how do those types of rules get governed? We need to
implement Beer's Viable System Model, making sure this codebase for running Nothing Up has the S1 to S5 units encoded into its
way of operating").

Stafford Beer's Viable System Model, mapped onto Nothing Up, each system with its members in the codebase:

- **S1, operations**: the expeditions (fleet.EXPEDITIONS) and the voyages (runs) they sail; each is an operation with its own
  goal, levers and stop rule. And acquisition, the books the voyages read: a viable system of its own, one
  level down (Beer's recursion), with its own S1 to S5 (thorp/acquisition.py: intakes, the intake lock, the
  intake gate and its audit, the sources, the rules).
- **S2, coordination**: what keeps the operations from colliding: one GPU and one standing queue
  (scripts/queue.sh), run ids, log folders, seeding order, the ledger; and the two Claude sessions (this one
  and the dashboard's) that share the files. `lint_queue()` finds collisions before they cost a run.
- **S3, control**: the gate every run passes (`gate(spec)`, called from train.prepare and the fitout
  builder): the enforced policies applied to the spec; and the bargain, a written opt-in (`data.opt_in`)
  that a policy admits. Every decision the gate makes is kept (`gate_log()`, metasystem.s3_gate_decisions in Postgres).
  **S3\*, audit**: `audit()`, over the queue and the ledger, sporadic and independent of the gate
  (the night watches and steering tasks call it too).
- **S4, intelligence**: the outside world and the future: the competitors and the reference ladder
  (fleet.COMPETITORS, metasystem.s4_outside_readings), the leaderboard and Smoking Qwen's forecast, the research the tests
  rest on.
- **S5, policy**: Nothing Up's identity: the POLICIES below, each adopted by Justin on a date, enforced or
  advisory; metasystem.s5_decisions is S5's record (the decision book). A policy changes only by a new entry there and here.

    uv run python -m thorp.liberty_machine audit     # S3*: the whole system's state, S1 to S5
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import os
import re
import time
from typing import TYPE_CHECKING

from nothingup.kernel.errors import NotFound

if TYPE_CHECKING:  # the `_when` annotation; the function's own imports are local
    from datetime import datetime
from collections.abc import Callable
from dataclasses import dataclass, field

from nothingup.kernel import paths


@dataclass(frozen=True)
class System:
    key: str
    name: str
    purpose: str
    members: tuple[str, ...]


SYSTEMS: dict[str, System] = {
    s.key: s
    for s in (
        System(
            "S1",
            "Operations",
            "the expeditions and the voyages they sail; and acquisition, the books they read (a viable system of its own)",
            (
                "thorp/fleet.py EXPEDITIONS",
                "specs/",
                "data/runs/",
                "thorp/train.py",
                "thorp/train_torch.py",
                "thorp/acquisition.py",
                "thorp/gather.py",
                "thorp/viable/s1_operations/charter.py",
                "thorp/viable/s1_operations/vast.py",
            ),
        ),
        System(
            "S2",
            "Coordination",
            "keep the operations from colliding: one GPU, one queue, shared files",
            (
                "scripts/queue.sh",
                "metasystem.s2_queue_lines",
                "thorp/ledger.py",
                "data/ships.json",
                "thorp/liberty_machine.py lint_queue",
                "thorp/viable/s2_coordination/charter.py",
                "thorp/viable/s2_coordination/lanes.py",
                "thorp/viable/s2_coordination/schedule.py",
            ),
        ),
        System(
            "S3",
            "Control",
            "the gate every run passes, the opt-in bargain, and the audit (S3*)",
            (
                "thorp/liberty_machine.py gate, audit",
                "thorp/stores.py",
                "tests/",
                "thorp/viable/s3_control/charter.py",
                "thorp/viable/s3_control/purser.py",
                "thorp/viable/s3_control/cycle.py",
                "metasystem.s3_cycles",
                "thorp/viable/s3star_audit/charter.py",
                "thorp/viable/s3star_audit/cycle.py",
            ),
        ),
        System(
            "S4",
            "Intelligence",
            "the outside world and the future: competitors, forecasts, research",
            (
                "thorp/fleet.py COMPETITORS, REFERENCE_LADDER",
                "thorp/sources/catalog.py",
                "thorp/sources/bulk.py",
                "metasystem.s4_outside_readings",
                "thorp/leaderboard.py",
                "thorp/smoking_qwen.py",
                "thorp/knockout.py",
                "thorp/viable/s4_intelligence/market.py",
                "thorp/viable/s4_intelligence/hires.py",
                "thorp/viable/s4_intelligence/judge.py",
                "thorp/viable/s4_intelligence/record_book.py",
                # 17 November: the outward instruments — who carries the field, what we publish, and the pack a
                # journalist is sent. The press desk and the claim base are S4's own kind of reading: the world
                # outside, measured and answered.
                "thorp/media.py (the press desk)",
                "thorp/press.py (the pack)",
                "thorp/canary.py (the claim base)",
                "metasystem.s4_media_outlets, metasystem.s4_media_contacts",
                "metasystem.s4_judgments",
                # 17 November: the Reach's game data -- the forums the factions sit in, the trade within them,
                # the country facets and notes, the registry and leanings, the Hub's categories, the model
                # catalogue, the continents, the overlays, the houses' money and the page documents. Read by
                # thorp/game_store.py and served at /api/groupings and the rest; the pages no longer read JSON.
                "thorp/game_store.py (the Reach's game data)",
                "metasystem.s4_groupings, metasystem.s4_forum_trade, metasystem.s4_country_ai, metasystem.s4_country_ai_subs, metasystem.s4_country_notes",
                "metasystem.s4_faction_registry, metasystem.s4_faction_leanings, metasystem.s4_hub_categories, metasystem.s4_faction_market",
                "metasystem.s4_model_market, metasystem.s4_model_facets, metasystem.s4_continents, metasystem.s4_overlays, metasystem.s4_documents",
            ),
        ),
        System(
            "S5",
            "Policy",
            "Nothing Up's identity: the rules, adopted by Justin, recorded in the decision book",
            ("thorp/liberty_machine.py POLICIES", "metasystem.s5_policies and metasystem.s5_policy_categories", "metasystem.s5_policy_switches",
             "metasystem.s5_proposals", "metasystem.s5_decisions", "thorp/decisions.py", "thorp/viable/s5_policy/charter.py", "metasystem.s5_judges"),
        ),
    )
}


@dataclass(frozen=True)
class Policy:
    key: str
    statement: str
    adopted: str  # when and by whom ("2026-11-07 15:55, Justin")
    enforced: bool  # True: the gate refuses a run that breaks it; False: the audit reports it
    check: Callable[[dict], list[str]] = field(compare=False, hash=False)  # spec -> violations
    opt_in: bool = False  # whether data.opt_in (a reason, in words) admits a run that breaks it
    category: str = ""  # the group it is read under (metasystem.s5_policy_categories; 15 November)
    where: str = "gate"  # where it is enforced: gate (a spec is refused), queue, site, or none yet (metasystem.s5_policies.where_at)


# The five categories a policy is read under (15 November, Justin: "can you suggest me 5 categories for policies that we
# can implement against the postgres for all policies"). Each answers one question a voyage has to answer, and every
# policy has exactly one:
#
#   text    what may it read?             clean, period, general, stores, ogden, decks
#   ship    what is it built as?          standard, sop, fitout, chartered, charter_required, gqa
#   voyage  how may it set out?           expedition, prechecks, queue
#   spend   what may it cost, and where?  charter
#   record  what must be written, and in what language?  postgres, language
#
# The rows live in metasystem.s5_policy_categories and metasystem.s5_policies (migration a8b1c4d7e0f3); the tuple below is what the code
# falls back to when the store has not been migrated, exactly as the policies' statements do.
CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("text", "Text", "what a ship may read: the books, the cleaning, the period, the stores and the held-out decks"),
    ("ship", "Ship", "what a ship is built as: its SOP, its fitout, its charter version, the shape of its attention"),
    ("voyage", "Voyage", "how a voyage may set out: its expedition, its prechecks, and who may put it on the queue"),
    ("spend", "Spend", "what a voyage may cost, and where it may run: the charter's terms for a hired GPU"),
    ("record", "Record", "what the machine must write down, and in what language it speaks: Postgres and the site's language"),
)
CATEGORY_NAMES: dict[str, str] = {key: name for key, name, _ in CATEGORIES}


def _reads(spec: dict) -> list[str]:
    from nothingup.viable import stores

    return stores.reads(spec)


_HELD_DECKS: dict[tuple[int, ...], dict[str, str]] = {}
_TITLES: dict[tuple[str, int], set[str]] = {}


def _titles(lp: str) -> set[str]:
    """The lower-cased titles a list names, cached on the file's mtime: the deck check only needs the
    titles, and the store lists are large."""
    import csv

    p = paths.resolve(lp)
    if not p.exists():
        return set()
    key = (str(p), p.stat().st_mtime_ns)
    hit = _TITLES.get(key)
    if hit is not None:
        return hit
    with p.open() as f:
        out = {r["title"].strip().lower() for r in csv.DictReader(f) if r.get("title")}
    _TITLES[key] = out
    return out


def _held_decks() -> dict[str, str]:
    """Every title a held-out deck holds, with the deck it is from, cached on the decks' mtimes: the
    audit re-read the same three files once a queued spec (10 November: 1.3 s of /api/governance)."""
    import csv

    decks = ("lists/hole-cards.csv", "lists/hole-cards-v2.csv", "lists/hole-cards-unseen.csv", "lists/hole-cards-au.csv")
    ps = [paths.resolve(d) for d in decks]
    key = tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in ps)
    hit = _HELD_DECKS.get(key)
    if hit is not None:
        return hit
    held: dict[str, str] = {}
    for deck, p in zip(decks, ps, strict=True):
        if p.exists():
            with p.open() as f:
                held |= {r["title"].strip().lower(): deck for r in csv.DictReader(f)}
    _HELD_DECKS[key] = held
    return held


def _decks_refused(spec: dict) -> list[str]:
    """No book of a held-out deck (the hole cards, the Forgotten Tomes) is in a list the run reads,
    unless the run refuses that deck (train.prepare then drops it); also refuses any run with a
    recorded held-out ask leak (`heldout_leak.refusal`)."""
    refused = set(spec.get("data", {}).get("refuse") or [])
    held = {k: v for k, v in _held_decks().items() if v not in refused}
    bad = []
    for lp in _reads(spec):
        for k in sorted(_titles(lp) & held.keys()):
            bad.append(f"{lp} has {k!r} from {held[k]}")
    try:
        from nothingup.eval import heldout_leak

        leak_refusal, _ = heldout_leak.refusal(spec)
        if leak_refusal:
            bad.append(leak_refusal)
    except Exception:  # noqa: BLE001
        pass
    return bad[:10]


@functools.cache
def _deaths() -> dict[str, int]:
    """Each Gutenberg book's latest author death year, from the catalogue."""
    import csv
    import re

    cat = paths.data_dir() / "catalogue" / "pg_catalog.csv"
    out: dict[str, int] = {}
    if cat.exists():
        with cat.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ys = [int(y) for y in re.findall(r"\d{4}-(\d{4})", r["Authors"])]
                if ys:
                    out[f"pg{r['Text#']}"] = max(ys)
    return out


GENERAL_SHELF = "general-"  # a modern general shelf is retrieval first; training it needs Justin's explicit opt-in


def _general_shelf(spec: dict) -> list[str]:
    """A modern general shelf is not the period corpus. A spec that reads one must carry Justin's explicit
    "modern general shelf" opt-in; otherwise it is refused. The retrieval shelf itself is not a training recipe."""
    from pathlib import Path

    reads = [str(x) for x in _reads(spec)]
    uses = [x for x in reads if Path(x).name.startswith(GENERAL_SHELF)]
    if not uses:
        return []
    opt = str((spec.get("data") or {}).get("opt_in") or "")
    if "modern general shelf" in opt.lower():
        return []
    return [f"reads the modern general shelf {uses[0]} without Justin's 'modern general shelf' opt-in; "
            "the period rule is unchanged for every other shelf"]


def check_commercial_licence_track(
    spec: dict,
    list_bids: list[tuple[str, list[str]]] | None = None,
) -> list[str]:
    """Enforce the monotonic `min(base, run)` licence lattice for `data.licence='commercial'` runs.

    Checks:
      1. `ship` (`<class>/<base_id>` where `base_id != 'scratch'`) or `chartered` (`50m@c29` / `base-a`):
         parent `fleet.ship_bases.licence_track` must equal `'commercial'`.
      2. Transitive `seeded_from` (`seeded_from.run`): walk up to 8 hops in `fleet.runs`, refusing if any
         ancestor run or its `ship_base_id` is on the `'research'` licence track.
      3. `tokeniser.id`: if present in `library.tokenisers`, require `commercial_clean = true`.
      4. `teach` (`teacher` / `grader` / `models`): if present in `fleet.teaching_models`, require
         `licence_posture != 'non_commercial'` and `naming_clause IS NULL`.
      5. `data.document_ids` and resolved `list_bids`: require zero `is_held_out = true` and
         `commercial_allowed = true` in `library.documents` JOIN `library.licences`.
    """
    lic = str((spec.get("data") or {}).get("licence") or "").strip().lower()
    if lic not in ("commercial", "commercial_clean"):
        return []

    problems: list[str] = []

    # Charter-level static check (works even if store is unreachable)
    ch = spec.get("chartered")
    if isinstance(ch, dict):
        ch_size = str(ch.get("size") or "").strip().lower()
        ch_ver = ch.get("version")
        ch_base = str(ch.get("base") or "").strip().lower()
        if (ch_size == "50m" and ch_ver == 29) or ch_base == "base-a":
            problems.append(
                "charter 50m@c29 (Base A) is on the 'research' licence track and cannot sail under data.licence='commercial'"
            )

    try:
        from sqlalchemy import text

        from nothingup.viable import store

        if store.papers():
            return problems
        with store.session() as s:
            # 1. Ship base check
            ship_val = spec.get("ship")
            if isinstance(ship_val, str) and "/" in ship_val:
                _, base_id = ship_val.split("/", 1)
                base_id = base_id.strip()
                if base_id and base_id != "scratch":
                    b_track = s.scalar(
                        text("select licence_track from fleet.ship_bases where id = :bid"),
                        {"bid": base_id},
                    )
                    if b_track is not None and str(b_track) != "commercial":
                        problems.append(
                            f"ship base {base_id!r} is on the {str(b_track)!r} licence track and cannot sail under data.licence='commercial'"
                        )

            # 2. Transitive `seeded_from` check (up to 8 hops)
            raw_seed = spec.get("seeded_from")
            cur_ref = (
                str(raw_seed.get("run") or "").strip()
                if isinstance(raw_seed, dict)
                else (str(raw_seed).strip() if isinstance(raw_seed, str) else "")
            )
            visited: set[str] = set()
            for _ in range(8):
                if not cur_ref or cur_ref in visited:
                    break
                visited.add(cur_ref)
                anc = s.execute(
                    text(
                        """
                        select r.run_id,
                               r.name,
                               r.licence_track as run_track,
                               sb.id as base_id,
                               sb.licence_track as base_track,
                               case
                                 when r.spec_json is not null and r.spec_json <> ''
                                 then (r.spec_json::jsonb -> 'seeded_from')
                                 else null
                               end as next_seed
                          from fleet.runs r
                          left join fleet.ship_bases sb on sb.id = r.ship_base_id
                         where r.run_id = :ref or r.name = :ref
                         limit 1
                        """
                    ),
                    {"ref": cur_ref},
                ).mappings().first()
                if anc is None:
                    break
                label = str(anc["name"] or anc["run_id"])
                if anc["run_track"] == "research" or anc["base_track"] == "research":
                    problems.append(
                        f"seeded_from ancestor {label!r} is on the 'research' licence track; commercial licence inheritance is monotonic"
                    )
                    break
                nxt = anc["next_seed"]
                if isinstance(nxt, dict):
                    cur_ref = str(nxt.get("run") or "").strip()
                elif isinstance(nxt, str):
                    cur_ref = nxt.strip()
                else:
                    break

            # 3. Tokeniser check
            tok_id = str((spec.get("tokeniser") or {}).get("id") or "").strip()
            if tok_id:
                tok_clean = s.scalar(
                    text("select commercial_clean from library.tokenisers where id = :tid"),
                    {"tid": tok_id},
                )
                if tok_clean is not None and not bool(tok_clean):
                    problems.append(
                        f"tokeniser {tok_id[:12]} has commercial_clean=false in library.tokenisers"
                    )

            # 4. Teaching models check
            teach = spec.get("teach")
            if isinstance(teach, dict):
                t_ids: list[str] = []
                for field_name in ("teacher", "grader"):
                    v = teach.get(field_name)
                    if isinstance(v, str) and v.strip():
                        t_ids.append(v.strip())
                    elif isinstance(v, dict) and str(v.get("model") or "").strip():
                        t_ids.append(str(v["model"]).strip())
                for m_item in teach.get("models") or []:
                    if isinstance(m_item, str) and m_item.strip():
                        t_ids.append(m_item.strip())
                    elif isinstance(m_item, dict) and str(m_item.get("id") or m_item.get("model") or "").strip():
                        t_ids.append(str(m_item.get("id") or m_item.get("model")).strip())
                if t_ids:
                    t_rows = s.execute(
                        text(
                            "select id, licence_posture, naming_clause from fleet.teaching_models where id = any(:ids)"
                        ),
                        {"ids": sorted(set(t_ids))},
                    ).mappings().all()
                    for tr in t_rows:
                        if tr["licence_posture"] == "non_commercial" or tr["naming_clause"] is not None:
                            problems.append(
                                f"teaching model {tr['id']!r} is not commercially cleared "
                                f"(licence_posture={tr['licence_posture']!r}, naming_clause={tr['naming_clause']!r})"
                            )

            # 5. Explicit `data.document_ids` and resolved `list_bids` check
            doc_ids: set[str] = {
                str(d).strip()
                for d in ((spec.get("data") or {}).get("document_ids") or [])
                if str(d).strip()
            }
            for _, bids in list_bids or []:
                for bid in bids:
                    if bid:
                        doc_ids.add(str(bid))
            if doc_ids:
                bad_docs = s.execute(
                    text(
                        """
                        select d.id, d.is_held_out, d.licence_id, coalesce(l.commercial_allowed, false) as commercial_allowed
                          from library.documents d
                          left join library.licences l on l.id = d.licence_id
                         where d.id = any(:ids)
                           and (d.is_held_out = true or coalesce(l.commercial_allowed, false) = false)
                         order by d.id
                         limit 10
                        """
                    ),
                    {"ids": sorted(doc_ids)},
                ).mappings().all()
                for bd in bad_docs:
                    if bd["is_held_out"]:
                        problems.append(
                            f"document {bd['id']!r} is held out (is_held_out=true) in library.documents"
                        )
                    else:
                        problems.append(
                            f"document {bd['id']!r} carries non-commercial licence {bd['licence_id']!r} under data.licence={lic!r}"
                        )
    except Exception:  # noqa: BLE001
        pass
    return problems


def _period_only(spec: dict) -> list[str]:
    """Every book a run reads is period public domain: in the manifest, English, and (for Gutenberg books)
    every author in the catalogue dead by 1955; when `data.licence='commercial'`, enforces the commercial
    licence lattice across bases, checkpoints, tokenisers, teachers and documents."""
    import csv
    from pathlib import Path

    from nothingup.corpus import manifest

    deaths = _deaths()
    list_bids: list[tuple[str, list[str]]] = []
    all_bids: list[str] = []
    for lp in _reads(spec):
        if Path(lp).name.startswith(GENERAL_SHELF):
            continue  # the modern shelf is judged by policy `general`; the period rule does not apply to it
        p = paths.resolve(lp)
        if not p.exists():  # a missing list fails in train.prepare itself
            continue
        bids: list[str] = []
        with p.open() as f:
            for row in csv.DictReader(f):
                t = row.get("text") or ""
                bid = (
                    t[6:]
                    if t.startswith("local:")
                    else ("pg" + t.split(":", 1)[1] if t.startswith("gutenberg:") else None)
                )
                if bid is not None:
                    bids.append(bid)
                    all_bids.append(bid)
        list_bids.append((str(lp), bids))
    known = manifest.get_many(all_bids)
    bad = []
    for lp, bids in list_bids:
        for bid in bids:
            b = known.get(bid)
            if b is not None and (b.language or "en") != "en":
                bad.append(f"{lp}: {bid} is not English")
            if bid in deaths and deaths[bid] > 1955:
                bad.append(f"{lp}: {bid} has an author who died in {deaths[bid]}")
    bad.extend(check_commercial_licence_track(spec, list_bids))
    return bad[:10]


def _stores(spec: dict) -> list[str]:
    """Retired (1 December, Justin): `data.opt_in` and the legacy `lists/stores/prose.csv` / `trigram.csv`
    gate are superseded by the five canonical Library Wings (`ships/library/library-v1.json`)."""
    return []


def _postgres_only(spec: dict) -> list[str]:
    """S5 'postgres' governs the code, not a voyage's spec: nothing in a spec can break it, so this passes. It is judged where the
    code is written (review, and the audits that name a table Python was acting as: `thorp goals check`, the 11 November
    queue audit), and the debt it names is the inventory in the decision book, not a per-voyage refusal."""
    return []


def _sop_names_a_standard(spec: dict) -> list[str]:
    """S5 'sop', retired (14 November; Justin: "reitre the SOP"; ships/plans/charter-as-base.md 3.9): the charters replace the standard. A spec
    that names an SOP version and is not already in the ledger or the queue is new work, and is refused with "render it from a charter"; a
    spec already queued, at sea or home keeps passing, so no run id moves. A spec rendered from a charter is judged by policy `chartered`.
    The register itself is deleted (17 November), so a version cannot be checked against its content any more: a legacy spec is carried
    as it was. The policy's enforcement is S5's switch as it always was (`thorp s5 switch sop on --words ...`): until it is on, the
    finding is an advisory the audit reports."""
    if spec.get("chartered"):
        return []
    version = spec.get("sop")
    if not version or _known_to_the_ledger_or_queue(spec):
        return []
    return [f"names SOP v{version}, which is retired: a new spec is rendered from a charter (thorp charter render <size> --arm <arm> --write); "
            "only a spec already in the ledger or the queue is carried as it was"]


def _known_to_the_ledger_or_queue(spec: dict) -> bool:
    """Whether this spec's voyage is already in the ledger (by its run id or its name) or the queue sails it (by its spec's name). A store
    that cannot be read counts as known: the retirement never stops a voyage it cannot see."""
    try:
        import copy

        from sqlalchemy import text

        from nothingup.kernel import train_mlx as train
        from nothingup.viable import ladder, store

        sailed = copy.deepcopy(spec)
        ladder.ensure(sailed)
        rid, name = train.run_id(sailed), str(spec.get("name") or "")
        with store.session() as s:
            if s.execute(text("select 1 from fleet.runs where run_id = :r or (name = :n and :n <> '') limit 1"), {"r": rid, "n": name}).first():
                return True
            for (payload,) in s.execute(text("select payload from metasystem.s2_queue_lines where kind = 'spec'")):
                stem = str(payload).split("/")[-1].removesuffix(".json").removesuffix(".yaml")
                if name and stem == name:
                    return True
        return False
    except Exception:  # noqa: BLE001
        return True


def _chartered_to_its_version(spec: dict) -> list[str]:
    """Policy `chartered`: a spec rendered from a charter (it carries `chartered`) is that charter version's: every value equals the version's
    or is in the arm's delta, and a rigged arm's spec says RIGGED. A spec that was not rendered from a charter is not judged here."""
    ch = spec.get("chartered")
    if not ch:
        return []
    from nothingup.viable import charter_policy

    out = list(charter_policy.check_chartered(spec))
    try:
        from nothingup.viable import charter_store

        row = charter_store.arm_on(ch.get("size"), ch.get("arm"), int(ch.get("version")))
        if row and row.get("rigged") and "RIGGED" not in str(spec.get("ship") or ""):
            out.append("a rigged arm's spec must carry the RIGGED label (its ship line says so)")
    except Exception:  # noqa: BLE001  the render check above already named an unreadable charter
        pass
    return out


def _gqa(spec: dict) -> list[str]:
    """Policy `gqa`: the grouped-query constraint is the size's: K/V groups must divide the query heads, and at two
    query heads the only distinct settings are MHA and MQA. The 300k tried MQA and it cost the mover and the bridge."""
    from nothingup.viable import charter_policy

    return charter_policy.check_gqa(spec)


def _charter_required(spec: dict) -> list[str]:
    """Policy `charter_required`: a new voyage is rendered from a charter. The queue lines that predate the rule are
    named once in charter_policy.LEGACY_UNCHARTERED and are let through until they are re-rendered or retired."""
    from nothingup.viable import charter_policy

    return charter_policy.check_required(spec)


def _pre_registered(spec: dict) -> list[str]:
    """An operation's voyages belong to an expedition written up in the decision book before they sail: the one the
    spec names outright (`expedition:`, which must exist: fleet.EXPEDITIONS or fleet.expeditions), else its label's."""
    from nothingup.viable import fleet

    why = fleet.unknown_expedition(spec)
    if why:
        return [why]
    v = fleet.expedition_of_spec(spec)
    if v is None:
        return ["belongs to no expedition"]
    return []


def _cleaned(spec: dict) -> list[str]:
    """A new voyage reads text cleaned by the current version (thorp/cleaning.py CURRENT), its held-out
    decks cleaned the same way (they share its tokeniser, so this holds by construction)."""
    from nothingup.corpus import cleaning

    try:
        v = cleaning.version_of(spec)
    except ValueError as e:
        return [str(e)]
    if v not in cleaning.CURRENT_FOR_VOYAGES:  # unwrap-v2, or marks-v1 (unwrap-v2 with the marks): 21 November
        return [f"reads {v} text, not {' or '.join(cleaning.CURRENT_FOR_VOYAGES)} (data.clean)"]
    return []


def _needs_a_standard(spec: dict) -> list[str]:
    """Every voyage names the ship's size: the size is the model preset, which the trainer cannot sail without. The
    SOP register this policy once read is deleted (17 November): the charters name everything else, and a legacy
    spec that still names an SOP version is judged by policy `sop`."""
    if not (spec.get("model") or {}).get("preset"):
        return ["names no model preset: a voyage must name the ship's size"]
    return []


def _at(spec: dict, path: str):
    """A spec's leaf by dotted path (`data.passes`, `optim.lr`); None where the path is not there."""
    cur = spec
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


QUANTISABLE_FROM = 250_000_000  # parameters: the policy binds from the 250m rung up (20 November)


def size_params(size: str | None) -> int | None:
    """A size name's parameter count, by its name: `300k` 300,000, `9m` 9,000,000, `1b` 1,000,000,000."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmb])\s*", str(size or "").lower())
    if not m:
        return None
    return int(float(m.group(1)) * {"k": 10**3, "m": 10**6, "b": 10**9}[m.group(2)])


def _quantisable(spec: dict) -> list[str]:
    """Policy `quantisable`: from the 250m rung up, every hull's width is a multiple of 32, so the model can be squeezed.

    MLX quantises a Linear by a group of 32, 64 or 128 along its last dimension. A width that divides by none of
    them cannot be quantised at all — and on 18 November the fleet discovered that four of its seven presets
    (48, 80, 120, 304) were unsqueezable by accident. From 18 to 20 November the rule bound every size; on
    20 November (Justin: "i don't think the 300k needs to be quantised. Only wehn we get to bigger models do we need
    to care about that") it binds from 250m up: below that a model is at most ~0.25 GB in fp16, its decode in the
    browser is held by the per-step dispatch and not the weights, and the smallest models lose the most to 4-bit,
    so squeezing buys nothing. A spec whose size cannot be read is held to the rule.
    """
    model = spec.get("model") or {}
    n = size_params(model.get("preset"))
    if n is not None and n < QUANTISABLE_FROM:
        return []
    width = model.get("width")
    if width and int(width) % 32:
        return [f"width {width} is not a multiple of 32: MLX quantises by a group of 32, 64 or 128, and this hull "
                f"divides by none, so it can never be squeezed (policy `quantisable` binds from 250m up)"]
    return []


def _passes(spec: dict) -> list[str]:
    """Policy `passes` (26 November): each stage's list names a purpose, read no more than its purpose's cap
    (thorp/purposes.py; the register is the policy's value)."""
    from nothingup.viable import purposes

    return purposes.check(spec)


def _tool_marks(spec: dict) -> list[str]:
    """Policy `tool_marks` (control tokens): every ship's tokeniser declares the canonical control tokens
    as single pieces — the 11 core framing/tool/reasoning tokens, plus the 8 `<rate>` / AU classification
    control tokens (`<rate>`, `<G>..<RC>`) whenever a voyage uses `<rate>` decision loss or charter v30+."""
    from nothingup.corpus import marks

    tk = spec.get("tokeniser")
    if not isinstance(tk, dict):
        return []  # a spec with no tokeniser block reads its family's by policy `tokeniser`
    try:
        from nothingup.viable import store

        row = store.one("select value from metasystem.s5_policies where key = 'tokeniser'") or {}
        official = set((row.get("value") or {}).values())
    except Exception:  # noqa: BLE001  no store: the symbols decide
        official = set()
    if tk.get("id") and tk["id"] in official:
        return []
    declared = set(tk.get("symbols") or [])
    optim = spec.get("optim") or {}
    chartered = spec.get("chartered") or {}
    ver = chartered.get("version") if isinstance(chartered, dict) else None
    needs_rating_tokens = bool(optim.get("decision_loss")) or (isinstance(ver, int) and ver >= 30)
    required = marks.CONTROL_TOKENS if needs_rating_tokens else marks.MARKS
    missing = [m for m in required if m not in declared]
    if missing:
        return [
            f"the tokeniser does not declare control tokens {', '.join(missing)}: "
            f"every ship must declare its canonical control tokens as single pieces"
        ]
    return []


def _locked_options(spec: dict) -> list[str]:
    """Policy `options`: an option locked on a base is fixed for every voyage, and a spec that differs is refused.

    Justin: "the options … should be variable by arm until we can lock it down and when we do lock it down, then
    it's a policy decision." The locked map is this policy's value (`{path: value}`); a spec whose leaf disagrees
    with a locked entry is the arm that did not read the decision.
    """
    from nothingup.viable import store

    try:
        from sqlalchemy import text

        with store.session() as s:
            locked = s.execute(text("select value from metasystem.s5_policies where key = 'options'")).scalar_one_or_none()
    except Exception:  # noqa: BLE001 - no store (a box under papers) enforces what its papers carry
        return []
    locked = (locked or {}).get("locked") or {}
    problems = []
    for path, want in locked.items():
        got = _at(spec, path)
        if got is not None and got != want:
            problems.append(f"locks {path} = {want!r}; this spec says {got!r} (policy `options`)")
    return problems


def _no_check(spec: dict) -> list[str]:
    """A policy that states a rule and carries its value, without failing a spec yet (18 November).

    `corpus` and `tokeniser` are policy *decisions* before they are gate checks: the corpus a goal reads and the
    official tokeniser a size class reads are now values on the policy (`metasystem.s5_policies.value`) and pinned per
    ship base (`fleet.ship_bases.tokeniser_id`). Making them refuse a non-conforming spec is a later turn, once every
    legacy spec is migrated — enforcing them today would refuse every spec rendered before the decision.
    """
    return []


def _named_fitout(spec: dict) -> list[str]:
    """Every voyage names the fitout it is a variation of (`fitout: {key, variation}` in its spec), and that fitout
    exists (fleet.FITOUTS or data/fitouts/). Named in the spec, never inferred at the gate.

    The fitout is a legacy label: the SOP register that once stood in for it is deleted (17 November), and a new
    voyage is rendered from a charter or `fleet.ship_bases` entry, which this check lets pass."""
    from nothingup.viable import fleet

    if spec.get("chartered"):
        return []
    ship_val = spec.get("ship")
    if isinstance(ship_val, str) and "/" in ship_val:
        return []
    f = spec.get("fitout")
    key = f.get("key") if isinstance(f, dict) else None
    if not key:
        return ["names no fitout (fitout: {key, variation}); a new voyage is rendered from a charter"]
    if fleet.named_fitout(key) is None:
        return [f"names the fitout {key!r}, which does not exist"]
    return []


OGDEN = "ogden"  # the Ogden fitout and its versions (ogden, ogden-v0-1, ...): thorp/ogden.py, fleet EXPEDITIONS["ogden"]


def _ogden_only(spec: dict) -> list[str]:
    """Only Ogden reads sail (Justin, 2026-11-07 19:30): a voyage's fitout is Ogden or a version of it. The SOP
    register that once named the content is deleted (17 November); a chartered spec is judged by the charter."""
    if spec.get("chartered"):
        return []
    f = spec.get("fitout")
    key = (f.get("key") if isinstance(f, dict) else None) or ""
    if key == OGDEN or key.startswith(OGDEN + "-"):
        return []
    return [
        f"sails on the fitout {key!r}" if key else "names no fitout",
        "only the Ogden fitout sails",
    ]


def _prechecked(spec: dict) -> list[str]:
    """A voyage sails only when its fitout's prechecks pass (Justin, 2026-11-07 19:45: "a fitout can have precheck
    items ... and then let's set sail"): the fitout is ready in the Postgres fitout store (thorp/viable/), and
    the voyage reads the cleaning its fitout was checked on. When the store cannot be reached, it refuses:
    an unchecked fitout does not sail."""
    from nothingup.corpus import cleaning

    if spec.get("chartered"):
        return []
    f = spec.get("fitout")
    key = f.get("key") if isinstance(f, dict) else None
    if not key:
        return ["names no fitout to check"]
    try:
        from nothingup.viable.s3_control import fitout_store

        r = fitout_store.readiness(key)
        rows = fitout_store.fitouts()
    except Exception as e:  # noqa: BLE001
        return [
            f"the fitout store cannot be read ({e.__class__.__name__}): its prechecks are unknown"
        ]
    if not r:
        return [
            f"the fitout {key!r} has no prechecks (python -m nothingup.viable.s1_operations.prechecks {key})"
        ]
    if not r.get("ready"):
        return [
            f"the fitout {key!r} is not ready: {r.get('outstanding')} of {r.get('required')} prechecks outstanding"
        ]
    checked = next((x["clean"] for x in rows if x["key"] == key), None)
    if checked and checked != cleaning.version_of(spec):
        return [f"reads {cleaning.version_of(spec)} text, but its fitout was checked on {checked}"]
    return []


def _chartered(spec: dict) -> list[str]:
    """A voyage asking for a hired GPU keeps the charter's terms (thorp/viable/s5_policy/charter.py)."""
    from nothingup.viable.s5_policy import charter

    return charter.check(spec)


def _hf_cargo(spec: dict) -> list[str]:
    """Policy `hf_cargo` (1 December; Azure from 9 December): every Vast voyage pulls its training shards from the
    cloud shard store, the Hugging Face bucket or the house's Azure container, never over the home uplink. Applies
    only to Vast/charter voyages (`spec.get('charter')` present); cloud-megashard-only voyages already send zero
    shard bytes from home."""
    ch = spec.get("charter")
    if not ch:
        return []
    from nothingup.kernel import train_mlx as train
    from nothingup.viable.s1_operations import cargo, shard_bucket

    if cargo.uses_cloud_megashards_only(spec):
        return []
    uri = shard_bucket.store_uri()
    if not uri or not uri.startswith(("hf://", "az://", "file://")):
        return [
            "no cloud shard store configured (write hf://buckets/<namespace>/<bucket> or az://<container> "
            "to data/shard-store)"
        ]
    rid = ch.get("run_id") or train.run_id(spec)
    if not shard_bucket.used_for(rid):
        name = spec.get("name") or "SPEC"
        return [
            f"voyage {rid[:12]} has not been pushed to the shard store "
            f"({shard_bucket.push_uri(spec)}): run `thorp cargo push {name}` first "
            f"(local home-uplink shard upload is forbidden)"
        ]
    v_uri = shard_bucket.voyage_uri(rid)
    if v_uri.startswith("hf://") and not shard_bucket.box_token(v_uri):
        return [
            "no read-only box token for the Hugging Face shard bucket (data/secrets/hf-box-token or NOTHINGUP_BOX_HF_TOKEN)"
        ]
    if v_uri.startswith("az://") and not shard_bucket.box_token(v_uri):
        return [
            "no read-only box key for the Azure shard container "
            "(data/secrets/azure-box-sas-url or NOTHINGUP_BOX_AZURE_SAS_URL)"
        ]
    lic = str((spec.get("data") or {}).get("licence") or "").strip().lower()
    if lic in ("commercial", "commercial_clean"):
        allowed = {"commercial-clean"} if lic == "commercial_clean" else {"commercial-clean", "commercial-attributed"}
        mf = shard_bucket.local_manifest(rid) or {}
        bad_lg = sorted(
            {
                str(c.get("licence_group"))
                for c in (mf.get("chunks") or [])
                if c.get("licence_group") and str(c.get("licence_group")) not in allowed
            }
        )
        if bad_lg:
            return [
                f"voyage {rid[:12]} declares data.licence={lic!r} but its bucket manifest contains {bad_lg} chunk(s)"
            ]
    return []


def _passport_emitted(run_id: str) -> list[str]:
    """Policy `passport` (18 November): every voyage that ends emits one. Unlike the gate's checks this one is asked
    at the *end*, with a run id, by `passport.end_of_voyage` -- a spec cannot be asked whether its voyage has one."""
    from nothingup.viable import passport

    ok, why = passport.emitted(run_id)
    return [] if ok else [why]


def _no_spec_check(spec: dict) -> list[str]:
    """A policy over who edits the queue, not over a voyage's spec: the gate finds nothing to refuse in a spec
    (queue_store.authorise enforces it)."""
    return []



class _Policies(dict):
    """The policies, with the store's rows laid over the code's (15 November: the categories and every policy are in
    metasystem.s5_policies and metasystem.s5_policy_categories, so the Liberty Machine's page, the gate and the CLI read one record).

    The code stays the shape: the check functions are Python (`CHECKS`, by key) and the statements here are the
    fallback when the store has not been migrated or cannot be read. A row the code does not check is ignored: a
    policy with no check is not a spec rule. The read is lazy, so importing this module never needs Postgres; a test
    that puts a row in the store calls `POLICIES.reload()`."""

    def __init__(self, code: dict[str, Policy]):
        super().__init__(code)
        self._code = dict(code)
        self._pinned: set[str] = set()  # a key set in code after it was built (a test's override) is never overwritten
        self._loaded = False

    def __setitem__(self, key, value) -> None:  # noqa: ANN001
        self._pinned.add(key)
        dict.__setitem__(self, key, value)

    def code(self) -> dict[str, Policy]:
        """The code's own definitions, before any store row or override: what the migration seeded."""
        return dict(self._code)

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from sqlalchemy import select

            from nothingup.viable import store
            from nothingup.viable.records import PolicyRow

            with store.session() as s:
                rows = list(s.scalars(select(PolicyRow)))
        except Exception:  # noqa: BLE001  no store, or not migrated yet: the code's own rows stand
            return
        for row in rows:
            if row.key in self._pinned:
                continue
            cur = dict.get(self, row.key)
            if cur is None:
                continue
            dict.__setitem__(
                self,
                row.key,
                dataclasses.replace(
                    cur,
                    statement=row.statement or cur.statement,
                    adopted=row.adopted or cur.adopted,
                    enforced=bool(row.enforced),
                    opt_in=bool(row.opt_in),
                    category=row.category or cur.category,
                    where=getattr(row, "where_at", None) or cur.where,
                ),
            )

    def reload(self) -> None:
        """Forget the store's rows and read them again (a test, or a save made by another process)."""
        dict.clear(self)
        dict.update(self, self._code)
        self._pinned.clear()
        self._loaded = False

    def __getitem__(self, key):  # noqa: ANN001
        self._load()
        return dict.__getitem__(self, key)

    def get(self, key, default=None):  # noqa: ANN001
        self._load()
        return dict.get(self, key, default)

    def items(self):
        self._load()
        return dict.items(self)

    def values(self):
        self._load()
        return dict.values(self)

    def keys(self):
        self._load()
        return dict.keys(self)

    def __iter__(self):
        self._load()
        return dict.__iter__(self)

    def __len__(self):
        self._load()
        return dict.__len__(self)

    def __contains__(self, key):
        self._load()
        return dict.__contains__(self, key)


POLICIES: dict[str, Policy] = _Policies({
    p.key: p
    for p in (
        Policy(
            "standard",
            "Every voyage names the ship's size: the size is the shape, the charter is everything else. The SOP "
            "register this policy once read is deleted (17 November); a legacy spec that still names a version is "
            "judged by policy `sop`, and a new voyage is rendered from a charter (policy `charter_required`).",
            '2026-11-17, Justin: "all sop tables should be deprecated and deleted"',
            True,
            _needs_a_standard,
            category="ship",
        ),
        Policy(
            "decks",
            "Every run refuses the held-out decks (the hole cards and the Forgotten Tomes), so no "
            "score is on a book it read.",
            "2026-11-06, Justin",
            True,
            _decks_refused,
            category="text",
        ),
        Policy(
            "period",
            "Nothing Up trains only on text it may: English; every Gutenberg author dead by 1955 (the legal rule); modern text only on its source's own licence (Hansard and the statute book, admitted on their licence, not their year) or as written by code. A claim that a ship is Australian (the Aussiest aussie record, a passport's Aussie stamp) holds only when every human-written word it read is Australian-written; code-written traces and openly released shelves (smol-smoltalk, the maths shelves, a teacher model's kept solutions) are opted in by name in data.opt_in, and the passport says so.",
            '2026-11-07 14:35, Justin; rewritten 2026-11-21, Justin: "anything written by code, or released in the public domains like smol-smoltalk are fine. Same thing for the maths shelves. We can explicitly opt in for those", then "All six"',
            True,
            _period_only,
            category="text",
        ),
        Policy(
            "general",
            "A modern general shelf is allowed for a general-knowledge charter only with Justin's explicit "
            "'modern general shelf' opt-in. The shelf is retrieval first; current news is linked and quoted "
            "briefly, not copied into training.",
            "2026-11-15, Justin",
            True,
            _general_shelf,
            category="text",
        ),
        Policy(
            "stores",
            "Retired (1 December): legacy prose/trigram stores opt-in replaced by the five canonical Library Wings.",
            "2026-11-07 15:55, Justin; retired 2026-12-01, Justin",
            False,
            _stores,
            opt_in=False,
            category="text",
        ),
        Policy(
            "expedition",
            "Every voyage belongs to an expedition, written up (goal, levers, rule) in the decision book (metasystem.s5_decisions) "
            "before it sails.",
            "2026-11-07, Justin",
            False,
            _pre_registered,
            category="voyage",
        ),
        Policy(
            "clean",
            "Nothing Up reads text cleaned by a named current version: unwrap-v2 (Gutenberg's hard wraps joined back into paragraphs, verse kept line for line) for plain prose, or marks-v1 (unwrap-v2 with the control marks written in: every document <bos> ... <eos>, a catechism's turns marked), which every Ned Kelly ship reads. It is scored on held-out books cleaned the same way; a voyage on other text opts out in words.",
            '2026-11-07 18:45, Justin; marks-v1 made current beside unwrap-v2 , Justin: "All six" (the six stale policies, rewritten)',
            True,
            _cleaned,
            opt_in=True,
            category="text",
        ),
        Policy(
            "corpus",
            "A voyage reads a corpus grouping, not a list: EN-AUS-TOOL, EN-AUS-CHAT, EN-AUS-REASON or "
            "EN-AUS-GENERAL — language, nation and makeup — resolved through the library. The grouping a goal "
            "reads is this policy's value.",
            "2026-11-18, Justin",
            False,
            _no_check,
            category="text",
        ),
        Policy(
            "tokeniser",
            'Every size reads its family\'s official tokeniser: the 400k on the small family\'s 2,048-piece plan; the 7m on its own 8,192-piece plan, trained on the Aussie mix (21 November, Justin: "yeah let\'s lock 8k tokensier and 4k context to the 7m"); the 50m on the 16,384-piece plan the 21m was given (the 21m folded into the 50m, 21 November: at 384 wide the big plan\'s embedding would be nearly half the ship); and the 0.5B and up on the big family\'s 32,768-piece plan. All carry the eleven marks and the marks cleaning; the 7m\'s and the 50m\'s also carry the child-safe control tokens. This is a policy decision, not a base\'s choice.',
            "2026-11-18, Justin",
            False,
            _no_check,
            category="text",
        ),
        Policy(
            "quantisable",
            "From 250M parameters up (the 0.5B and every larger ship) a hull's width is a multiple of 32, so the model can be quantised: MLX quantises a Linear by a group of 32, 64 or 128 along its last dimension, and a width that divides by none of them cannot be squeezed at all. Below that (the 400k, the 7m and the 50m) a model is at most ~0.25 GB in fp16, its browser decode is held by the per-step dispatch rather than the weights, and small models lose the most to 4-bit, so the width is free. Enforced at the gate and in the base factory.",
            '2026-11-18, Justin: "so all 300k ned kelly models must be quantisable"; relaxed 2026-11-20 ("relax the policy", at 250m); the sizes renamed 2026-11-21, Justin: "All six" (the six stale policies, rewritten)',
            True,
            _quantisable,
            category="ship",
        ),
        Policy(
            "options",
            "The training options that are locked: an option is variable by arm until it is locked, and once "
            "locked it is this policy's value (`{path: value}`) and a spec that disagrees is refused.",
            "2026-11-18, Justin",
            True,
            _locked_options,
            category="ship",
        ),
        Policy(
            "fitout",
            "Every voyage names the ship base or charter version it was rendered from — its `chartered` block or "
            "`fleet.ship_bases` entry — or, for a legacy spec written before the charters, the fitout it is a variation "
            "of, and that fitout exists. The fitout is a legacy label, not a requirement.",
            "2026-11-07 18:10, Justin",
            False,
            _named_fitout,
            category="ship",
        ),
        Policy(
            "sop",
            "A voyage is built to the SOP version it names: the same content, tokeniser and size parameters, and "
            "the standard's cards in the standard's order. The SOP is retired (14 November): the charters replaced "
            "it, and its register is deleted (17 November). A new spec that names a version is refused with 'render "
            "it from a charter'; a spec already in the ledger or the queue is carried as it was. A declared "
            "departure is recorded, not refused.",
            '2026-11-17, Justin: "all sop tables should be deprecated and deleted"',
            False,
            _sop_names_a_standard,
            category="ship",
        ),
        Policy(
            "chartered",
            "A voyage rendered from a size's charter (its spec carries `chartered`) is that charter version's: every value equals the version's or "
            "is in the arm's delta, and a rigged arm is labelled RIGGED. The charters replaced the SOP (14 November, \"reitre the SOP\").",
            "2026-11-14, Justin",
            True,
            _chartered_to_its_version,
            category="ship",
        ),
        Policy(
            "ogden",
            'Legacy, superseded by `charter_required` (18 November): a spec written before the charters sails only as a version of the Ogden fitout. A chartered voyage is judged by its charter, not by this rule.',
            '2026-11-07 19:30, Justin; marked legacy , Justin: "All six" (the six stale policies, rewritten)',
            False,
            _ogden_only,
            category="text",
        ),
        Policy(
            "charter_required",
            "A new voyage is rendered from a base version: a spec with no `chartered` block (the base version it was "
            "rendered from) is refused. The queue lines that predate this rule are named in thorp/charter_policy.py "
            "LEGACY_UNCHARTERED until they are re-rendered.",
            "2026-11-15, Justin",
            True,
            _charter_required,
            category="ship",
        ),
        Policy(
            "gqa",
            "Grouped-query attention is constrained by the size: the K/V groups must divide the query heads. The 400k, the 7m and the 50m each have four query heads (MHA, a GQA group of two, or MQA); the 300k's MQA trial cost the mover and the bridge, so every size keeps MHA, one K/V a head, until a trial says otherwise.",
            '2026-11-15, Justin; the reasoning brought up to four heads , Justin: "All six" (the six stale policies, rewritten)',
            True,
            _gqa,
            category="ship",
        ),
        Policy(
            "charter",
            "A voyage sails on a hired GPU only within the charter's terms: a class the terms hire at or under its "
            "ceiling an hour, a datacenter-verified and reliable host, the quote within what is left of the week's "
            "budget (one voyage has no ceiling of its own from 20 November), the account's credit covering it, and no "
            "more ships out than the terms allow (thorp/viable/s5_policy/charter.py; S5 sets the numbers in "
            "metasystem.s5_charter_terms, `thorp s5 term`).",
            "2026-11-08, Justin (Vast.ai chosen; the terms adopted as proposed); 2026-11-20, Justin: \"i don't care "
            "about per voyage limits we should only weekly limits for now\"",
            True,
            _chartered,
            category="spend",
        ),
        Policy(
            "hf_cargo",
            "Every Vast voyage pulls its training shards from the cloud shard store, the Hugging Face shard bucket "
            "(`hf://buckets/...`) or the house's Azure container (`az://thorp-shards`), pushed with `thorp cargo push "
            "<spec>`, never over the home uplink. Cloud-megashard-only voyages already send zero shard bytes from home.",
            '2026-12-01, Justin: "we should have a rule that we only use HF and never local"; 2026-12-09, Justin: '
            '"It\'s not like we\'re not going to use azure" (Azure allowed beside HF)',
            True,
            _hf_cargo,
            category="voyage",
        ),
        Policy(
            "postgres",
            "Everything a database does happens in Postgres, and Python is a client. Atomicity, consistency, isolation and "
            "durability: every write is a transaction the database commits or refuses. The relations between records are "
            "foreign keys, not ids that code keeps in step; the rules on a record are constraints and checks; uniqueness, "
            "order, joins and aggregates are the database's (a view, not code that stitches rows together); counters and "
            "queues are rows. Every schema change is an Alembic migration, never DDL at run time. No JSON file, SQLite file, "
            "in-memory table or cache stands in for a table, and a new kind of record starts as a migration, before any "
            "code reads it.",
            "2026-11-13, Justin",
            False,
            _postgres_only,
            category="record",
            where="none",
        ),
        Policy(
            "passport",
            "Every voyage that ends emits a passport: the corpus version and its digest, the weights' hash, the "
            "persona vector and its verdict, and the reading, written to fleet.passports and to data/passports/. A "
            "voyage that ends without one is not finished, and the record book will not hold it.",
            '2026-11-18, Justin: "we should have a passport in the postgres data model and then in the liberty machine '
            'policy i make the decision that all voyages have to emit a passport at the end"',
            True,
            _passport_emitted,
            category="voyage",
            where="finish",
        ),
        Policy(
            "prechecks",
            "A voyage sails only when its fitout's prechecks pass: each item measured and recorded in the "
            "fitout store (Postgres), every required one passing, the voyage reading the cleaning its fitout "
            "was checked on.",
            "2026-11-07 19:45, Justin",
            False,
            _prechecked,
            category="voyage",
        ),
        Policy(
            "queue",
            "Only the coordinator (S2) edits the queue, or an explicit instruction from Justin, kept in his words: "
            "no other system, script or session adds, moves, drops or reorders a line on its own. One that wants a "
            "line queued files an S5 proposal for him (`thorp proposals add`). Enforced where the queue is written "
            "(s2_coordination/queue_store.authorise), and every edit is logged with who asked (data/runs/"
            "queue-edits.jsonl).",
            '2026-11-13, Justin: "only the coordinator or an explicit instruction from me can edit the queue"',
            True,
            _no_spec_check,
            category="voyage",
            where="queue",
        ),
        Policy(
            "language",
            "The site speaks the language Justin chose in the chat terminal's settings (public.site_language), or "
            "the one a visitor picks in their own browser, and the Liberty Machine reads that choice on every page. "
            "The site's own text is translated ahead of time and shipped a file a language (frontend "
            "public/i18n/<code>.json, made from the build by scripts/i18n-extract.ts); the 14 languages picked for "
            "the site's readers are offered (public.languages), each with its file. What a file does not hold (text "
            "drawn after the page loads, new text since the last run) stays in English unless the reader asks PLaMo "
            "3 Translate 0.8B, run in their browser, to translate it. The Book stays in English. A translation is a "
            "view of the English, never written back, and never a training text: English is the source and the "
            "record, and DECISIONS.md, the policies and the ledger stay English. The site's own name is localised: "
            "each language's signed name for Nothing Up is its record (public.languages.site_name). The other names "
            "(Thorp, Demiton, the Orbitals) are left as they are.",
            '2026-12-10, Justin: "Yes, build it"',
            False,
            _no_spec_check,
            category="record",
            where="site",
        ),
        Policy(
            "dash_api",
            "The dashboard's JSON API runs on FastAPI under uvicorn; the OpenAPI schema FastAPI emits is the one "
            "contract between the backend and the frontend, and the frontend's API types are generated from it, "
            "never hand-written. The hand-rolled stdlib server (http.server) is retired. An MCP server for the "
            "chat terminal mounts into the same ASGI process when it lands.",
            '2026-11-17, Justin: "lets adopt fastapi: standardisation and type safety between backend and frontend, '
            "a server that takes the January press-release spike, and MCP for the chat terminal\"",
            False,
            _no_spec_check,
            category="record",
            where="site",
        ),
        Policy(
            "tool_marks",
            "Every model in the Ned Kelly range calls tools in one format, Qwen 3's: tools declared in "
            "<tools></tools>, each call one {\"name\", \"arguments\"} object inside <tool_call></tool_call>, "
            "results in <tool_response></tool_response>, reasoning in <think></think>; the marks single tokens "
            "in every tokeniser, the same marks in every lesson, the same parse in every evaluator.",
            '2026-11-18, Justin: "lets adopt qwen 3\'s please"; enforced 19 November, Justin: "So every ship size '
            'gets the reasoning control tokens"',
            False,
            _tool_marks,
            category="text",
            where="gate",
        ),
        Policy(
            "tokens",
            'Tokens per parameter is a decided budget, not an accident of the corpus, counted on total parameters (embeddings in) and reported by every voyage. The bands: the 400k 1,000 to 10,000 (cheap either way); the 7m about 1,000 (the 2k flagship sailed at 1,000, the Aussie 7m about 900); the 70m (key 50m) about 1,000, as the 7m (26 November, Justin: "nah i want 1000 at 70m", then "Yes, draw it": the Australian web and law read four times; it was 200 to 500, bounded by its data); the 0.5B 20 to 100, set by the data and the budget. How many times a shelf is read is policy `passes` (26 November: four at most, the Australian authors included).',
            '2026-11-19, Justin: "let\'s lock in 10k, 20k will drown us" (the trial); the bands , Justin: "All six" (the six stale policies, rewritten)',
            False,
            _no_spec_check,
            category="ship",
            where="gate",
        ),
        Policy(
            "passes",
            "Every shelf a voyage reads names its wing, what it is read for (English, Knowledge, Skills, Conversation, "
            "Character; mixed; the five since 28 November, each with rooms), and no shelf is read more than four times "
            "unless that shelf (a collection, never a whole wing) is named above 4x, with its own ceiling and the words "
            "behind it: only Identity, in Character's Who she is (her name and maker, said word for word, up to 16). "
            "Evil is read for safety, a room of Character. A list with no wing is held to 4x. The passport shows each stage's wing and each wing's share. "
            "A voyage that has already sailed keeps the passes it sailed with.",
            '2026-11-26, Justin: "we shouldn\'t go above 4x unless it\'s an explicit above 4x category. Optimising for '
            'english is clearly only ever 4x", then "Yes, build it", and "evil goes to safety"',
            True,
            _passes,
            category="text",
            where="gate",
        ),
    )
})


class GateRefused(ValueError):
    pass


def policy_categories() -> list[dict]:
    """The five categories, from metasystem.s5_policy_categories (15 November), or the code's own when the store is not
    migrated. Each: key, name, about, and how many policies it holds."""
    from sqlalchemy import select

    rows: list[dict] = []
    try:
        from nothingup.viable import store
        from nothingup.viable.records import PolicyCategory

        with store.session() as s:
            rows = [{"key": r.key, "name": r.name, "about": r.about or ""} for r in s.scalars(select(PolicyCategory).order_by(PolicyCategory.ordinal))]
    except Exception:  # noqa: BLE001  no store, or not migrated yet
        rows = []
    if not rows:
        rows = [{"key": key, "name": name, "about": about} for key, name, about in CATEGORIES]
    counts: dict[str, int] = {}
    for p in POLICIES.values():
        counts[p.category] = counts.get(p.category, 0) + 1
    return [{**r, "policies": counts.get(r["key"], 0)} for r in rows]


_SWITCH_CACHE: tuple[float, dict] | None = None


def _switch_ttl() -> float:
    """How long a process may reuse S5's switches. 5 s keeps a page's many `enforced()` calls to one read of
    the two-row table (24 November audit, item 5: 540k sequential scans of metasystem.s5_policy_switches) while a switch
    changed by another process takes effect within a moment. NOTHINGUP_SWITCH_CACHE_SECONDS=0 disables the cache."""
    try:
        return max(float(os.environ.get("NOTHINGUP_SWITCH_CACHE_SECONDS", "5")), 0.0)
    except ValueError:
        return 5.0


def invalidate_switch_cache() -> None:
    """Drop this process's copy of S5's switches (set_switch does it; tests do it after truncating the table)."""
    global _SWITCH_CACHE
    _SWITCH_CACHE = None


def _enforcement() -> dict:
    """S5's switches ({key: true|false}, metasystem.s5_policy_switches), over each policy's default. A hired box reads them
    from its papers (thorp/store.py). Cached for a few seconds in-process; set_switch invalidates it."""
    from nothingup.viable import store

    if store.papers():
        return dict(store.read_papers().get("switches") or {})
    global _SWITCH_CACHE
    now = time.monotonic()
    ttl = _switch_ttl()
    if _SWITCH_CACHE is not None and ttl > 0 and now - _SWITCH_CACHE[0] < ttl:
        return dict(_SWITCH_CACHE[1])
    from sqlalchemy import select

    from nothingup.viable.records import PolicySwitch

    with store.session() as s:
        out = {r.policy: r.enforced for r in s.scalars(select(PolicySwitch))}
    _SWITCH_CACHE = (now, out)
    return dict(out)


def set_switch(key: str, enforced_: bool, words: str) -> None:
    """S5 switches a policy on or off, in Justin's words (metasystem.s5_policy_switches)."""
    from nothingup.viable import store
    from nothingup.viable.records import PolicySwitch

    if key not in POLICIES and key != "intake":
        raise NotFound(f"no policy {key!r}; the policies: {sorted(POLICIES)}")
    with store.session() as s:
        s.merge(PolicySwitch(policy=key, enforced=enforced_, words=words))
    invalidate_switch_cache()


def enforced(key: str) -> bool:
    return bool(_enforcement().get(key, POLICIES[key].enforced))


def except_policy(
    policy: str,
    *,
    reason: str,
    adopted: str,
    runs: tuple[str, ...] = (),
    patterns: tuple[str, ...] = (),
    extra: dict | None = None,
    expires_at: str | None = None,
) -> int:
    """S5 writes an exception: the runs a policy does not govern, by name or by glob, and why (metasystem.s5_policy_exceptions;
    was the exceptions in policies.json). The reason and the adoption are kept, so a reader can see whose word let
    the run through; an expiry, when given (an ISO timestamp), stops governing afterwards. Returns how many runs and
    patterns the exception now covers."""
    from nothingup.viable import store
    from nothingup.viable.records import PolicyException, PolicyExceptionMatch

    if policy not in POLICIES and policy != "intake":
        raise NotFound(f"no policy {policy!r}; the policies: {sorted(POLICIES)}")
    want = [("run", x) for x in runs] + [("pattern", x) for x in patterns]
    with store.session() as s:
        r = s.get(PolicyException, policy)
        if r is None:
            r = PolicyException(policy=policy)
            s.add(r)
        r.reason, r.adopted, r.extra = reason, adopted, extra or {}
        r.expires_at = _when(expires_at)
        r.matches = [
            PolicyExceptionMatch(kind=k, value=v, ordinal=i)
            for i, (k, v) in enumerate(dict.fromkeys(want))
        ]
    return len(want)


def _when(value) -> datetime | None:
    """A moment from a string (ISO) or a datetime, or None: an exception's expiry, read by both the gate and the page."""
    from datetime import UTC, datetime

    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    try:
        got = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return got if got.tzinfo else got.replace(tzinfo=UTC)


def _expired(expires_at) -> bool:
    from datetime import UTC, datetime

    at = _when(expires_at)
    return bool(at and at < datetime.now(UTC))


def retire_exception(policy: str) -> bool:
    """Take an exception out of force: the policy governs every run again. Returns whether there was one."""
    from nothingup.viable import store
    from nothingup.viable.records import PolicyException

    with store.session() as s:
        r = s.get(PolicyException, policy)
        if r is None:
            return False
        s.delete(r)
        return True


def _exceptions() -> dict:
    """S5's written exceptions ({key: {"reason", "adopted", "runs": [names], "patterns": [globs]}}, from
    metasystem.s5_policy_exceptions and its matches): the runs a policy does not govern, by name, with the reason. A hired box
    reads them from its papers."""
    from nothingup.viable import store

    if store.papers():
        return dict(store.read_papers().get("exceptions") or {})
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from nothingup.viable.records import PolicyException

    with store.session() as s:
        out = {}
        for e in s.scalars(select(PolicyException).options(selectinload(PolicyException.matches))):
            d = {"reason": e.reason, "adopted": e.adopted, "runs": [m.value for m in e.matches if m.kind == "run"],
                 "expires_at": e.expires_at.isoformat() if getattr(e, "expires_at", None) else None,
                 **(e.extra or {})}  # fmt: skip
            if pats := [m.value for m in e.matches if m.kind == "pattern"]:
                d["patterns"] = pats
            out[e.policy] = d
        return out


def excepted(key: str, spec: dict) -> str:
    import fnmatch

    e = _exceptions().get(key) or {}
    if _expired(e.get("expires_at")):
        return ""
    n = spec.get("name") or ""
    hit = n in set(e.get("runs") or []) or any(
        fnmatch.fnmatch(n, p) for p in e.get("patterns") or []
    )
    return e.get("reason", "") if hit else ""


def gate(spec: dict, known_run: bool = False, *, where: str = "voyage") -> list[str]:
    """S3: every enforced policy applied to a new run; refuse on a violation (unless the policy admits a
    written opt-in and the spec has one). Returns the advisory findings, for the log. Every decision is
    kept in the gate's log (`gate_log()`), with where it was asked (a voyage sailing, the fitout builder)."""
    if known_run:
        return []
    notes, decisions = [], []
    opt_in = (spec.get("data", {}).get("opt_in") or "").strip()
    for key, pol in POLICIES.items():
        if pol.where != "gate":
            continue  # enforced at the queue's edge, on the site, or not yet (metasystem.s5_policies.where_at)
        found = pol.check(spec)
        if not found:
            continue
        if why := excepted(key, spec):
            notes.append(f"policy '{key}' does not govern this run: {why}")
            decisions.append({"policy": key, "how": "excepted", "why": why})
            continue
        if enforced(key) and not (pol.opt_in and opt_in):
            decisions.append({"policy": key, "how": "refused", "why": "; ".join(found)})
            _record_gate(spec, where, "refused", decisions)
            raise GateRefused(f"S3 gate, policy '{key}' ({pol.statement}): {'; '.join(found)}")
        bargain = pol.opt_in and bool(opt_in)
        notes.append(
            f"policy '{key}'" + (f" opted out: {opt_in}" if bargain else f": {'; '.join(found)}")
        )
        decisions.append(
            {
                "policy": key,
                "how": "bargain" if bargain else "advisory",
                "why": opt_in if bargain else "; ".join(found),
            }
        )
    _record_gate(spec, where, "passed", decisions)
    return notes


def gate_refusals(spec: dict, *, lane: str | None = None) -> list[str]:
    """S3's verdict on a spec, without recording it and without raising (gate's twin, read-only). For a question
    asked away from the helm — S4's backlog audit — which must not write gate-log rows for voyages that never
    sail. Returns the refusals `gate` would raise on; an advisory is not one (a policy that is switched off, or
    admits a written opt-in, does not stop a voyage)."""
    refusals = []
    opt_in = (spec.get("data", {}).get("opt_in") or "").strip()
    for key, pol in POLICIES.items():
        if pol.where != "gate":
            continue
        target = (
            {**spec, "charter": {**(spec.get("charter") or {}), "lane": "vast"}}
            if key == "hf_cargo" and lane == "vast"
            else spec
        )
        try:
            found = pol.check(target)
        except Exception as e:  # noqa: BLE001 — a check that cannot be read refuses, never passes
            refusals.append(f"policy '{key}' could not be read: {e}")
            continue
        if not found or excepted(key, spec):
            continue
        if enforced(key) and not (pol.opt_in and opt_in):
            refusals.append(f"policy '{key}' refused: {'; '.join(found)}")
    return refusals


def gate_one(key: str, spec: dict, *, where: str) -> list[str]:
    """S3 asks one policy of a spec, as `gate` asks them all (a charter's quote is checked by 'charter' alone, so a
    voyage resumed on a hired GPU is not re-judged by policies adopted after it first sailed). Refuses when the
    policy is enforced and broken; the decision is kept in the gate's log."""
    pol = POLICIES[key]
    if pol.where != "gate":
        raise NotFound(f"policy {key!r} is enforced at the {pol.where}, not at the gate")
    found = pol.check(spec)
    if not found:
        _record_gate(spec, where, "passed", [{"policy": key, "how": "kept"}])
        return []
    if why := excepted(key, spec):
        _record_gate(spec, where, "passed", [{"policy": key, "how": "excepted", "why": why}])
        return [f"policy '{key}' does not govern this run: {why}"]
    if enforced(key):
        _record_gate(
            spec, where, "refused", [{"policy": key, "how": "refused", "why": "; ".join(found)}]
        )
        raise GateRefused(f"S3 gate, policy '{key}' ({pol.statement}): {'; '.join(found)}")
    _record_gate(
        spec, where, "passed", [{"policy": key, "how": "advisory", "why": "; ".join(found)}]
    )
    return [f"policy '{key}': {'; '.join(found)}"]


GATE_TIME = (
    "%Y-%m-%dT%H:%M:%S"  # the gate's clock, this Mac's local time, as the log has always been read
)


def _record_gate(spec: dict, where: str, verdict: str, decisions: list[dict]) -> None:
    """S3's record: one row per decision of the gate (metasystem.s3_gate_decisions, each policy's part beside it). A decision
    that cannot be recorded is not made: if the store is down this raises, and the voyage does not sail. On a hired
    box the line goes beside its papers, brought home when it docks."""
    from nothingup.viable import store

    line = {
        "at": time.strftime(GATE_TIME),
        "name": spec.get("name"),
        "ship": spec.get("ship"),
        "where": where,
        "verdict": verdict,
        "decisions": decisions,
    }
    if store.papers():
        with store.papers_log().open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return
    insert_gate_decision(line)


def _gate_at(at: str):
    from datetime import datetime

    d = datetime.fromisoformat(at)
    return d if d.tzinfo else d.astimezone()  # a naive time is this Mac's local time


def insert_gate_decision(line: dict, *, source: str = "here", once: bool = False) -> int:
    """One gate decision (the log's line shape) into the store; with `once`, skipped if already there. Returns
    the number written (0 or 1)."""
    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision, GatePolicyDecision

    at = _gate_at(line["at"])
    with store.session() as s:
        if once and s.scalar(
            select(GateDecision.id).where(
                GateDecision.at == at,
                GateDecision.name.is_not_distinct_from(line.get("name")),
                GateDecision.place == line.get("where", "voyage"),
                GateDecision.verdict == line["verdict"],
            )
        ):
            return 0
        d = GateDecision(at=at, name=line.get("name"), ship=line.get("ship"), place=line.get("where", "voyage"),
                         verdict=line["verdict"], source=source)  # fmt: skip
        d.policies = [
            GatePolicyDecision(
                ordinal=i, policy=x.get("policy", ""), how=x.get("how", ""), why=x.get("why")
            )
            for i, x in enumerate(line.get("decisions") or [])
        ]
        s.add(d)
    return 1


def gate_log(limit: int = 60) -> list[dict]:
    """The gate's latest decisions, newest first, in the log's line shape."""
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision

    with store.session() as s:
        rows = s.scalars(
            select(GateDecision).options(selectinload(GateDecision.policies))
            .order_by(GateDecision.at.desc(), GateDecision.id.desc()).limit(limit)
        ).all()  # fmt: skip
        return [
            {
                "at": r.at.astimezone().strftime(GATE_TIME),
                "name": r.name,
                "ship": r.ship,
                "where": r.place,
                "verdict": r.verdict,
                "decisions": [
                    {
                        "policy": p.policy,
                        "how": p.how,
                        **({"why": p.why} if p.why is not None else {}),
                    }
                    for p in r.policies
                ],
            }
            for r in rows
        ]


# S2's helm: one GPU, so one voyage at sea at a time (Justin, 16:35: "surely only one can be running at
# a time ... this should be coordinated by S2"). Every voyage (train.run) and every GPU-heavy job takes the
# helm; a second waits in port until the first comes home. Expeditions can be under way together (their
# voyages queued); only one voyage is at sea.


def helm_slots() -> int:
    """How many seats the helm has (9 November, Justin: "run the first 3 concurrently"). One unless the
    lane sets NOTHINGUP_HELM_SLOTS; every seat is its own lock, its own record, its own metasystem.s2_helm row."""
    try:
        return max(1, int(os.environ.get("NOTHINGUP_HELM_SLOTS", "1")))
    except ValueError:
        return 1


def _helm_paths(slot: int = 0):
    d = paths.data_dir()
    if slot:
        return d / f"helm-{slot}.lock", d / f"helm-{slot}.json"
    return (
        d / "helm.lock",
        d / "helm.json",
    )  # helm.json only on a hired box (its papers); at home, metasystem.s2_helm


def _helm_write(rec: dict | None, pid: int, who, slot: int = 0) -> None:
    """Who holds the helm, recorded (metasystem.s2_helm at home; beside the lock on a box); `rec` None releases our record."""
    from nothingup.viable import store

    if store.papers():
        if rec is not None:
            who.write_text(json.dumps(rec))
        else:
            with contextlib.suppress(Exception):
                if json.loads(who.read_text()).get("pid") == pid:
                    who.unlink()
        return
    from datetime import datetime

    from sqlalchemy import delete

    from nothingup.viable.records import Helm

    key = "mac" if slot == 0 else f"mac:{slot}"
    with store.session() as s:
        if rec is None:
            s.execute(delete(Helm).where(Helm.helm == key, Helm.pid == pid))
        else:
            s.merge(Helm(helm=key, name=rec["name"], kind=rec["kind"], pid=rec["pid"],
                         since=datetime.strptime(rec["since"], GATE_TIME).astimezone()))  # fmt: skip


def _helm_read(who, slot: int = 0) -> dict | None:
    from nothingup.viable import store

    if store.papers():
        return json.loads(who.read_text())
    from nothingup.viable.records import Helm

    with store.session() as s:
        r = s.get(Helm, "mac" if slot == 0 else f"mac:{slot}")
        return (
            {
                "name": r.name,
                "kind": r.kind,
                "pid": r.pid,
                "since": r.since.astimezone().strftime(GATE_TIME),
            }
            if r
            else None
        )


@contextlib.contextmanager
def at_sea(name: str, kind: str = "voyage", log=print):
    """Take the helm for `name` (blocking until it is free), hold it while the body runs."""
    import fcntl

    slot = int(os.environ.get("NOTHINGUP_HELM_SLOT", "0") or 0)
    lock, who = _helm_paths(slot)
    lock.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock, "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = helm() or {}
            log(
                f"S2: in port, waiting for the helm ({holder.get('name')} is at sea since {holder.get('since')})"
            )
            fcntl.flock(f, fcntl.LOCK_EX)
        _helm_write(
            {"name": name, "kind": kind, "pid": os.getpid(), "since": time.strftime(GATE_TIME)},
            os.getpid(),
            who,
            slot,
        )
        yield
    finally:
        try:
            _helm_write(None, os.getpid(), who, slot)
        finally:
            f.close()  # releases the lock, even if the record could not be cleared


def helms(seats: int | None = None) -> list[dict]:
    """Every seat at sea now, in slot order. `seats` overrides the environment: the dashboard reads the
    lane's count from Postgres, which the coordinator wrote (9 November)."""
    import fcntl

    out = []
    for slot in range(seats or helm_slots()):
        lock, who = _helm_paths(slot)
        if not lock.exists():
            continue
        with open(lock, "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                from nothingup.viable import store

                try:
                    rec = _helm_read(who, slot)
                except store.StoreDown:
                    raise
                except Exception:  # noqa: BLE001  (a box's helm.json half-written)
                    rec = None
                rec = {**(rec or {"name": "(unknown)", "kind": "?", "since": None}), "slot": slot}
                # a seat whose process is gone is stale: a killed run leaves its lock behind, and the
                # dashboard was listing dead voyages as at sea (9 November)
                pid = rec.get("pid")
                alive = False
                if pid:
                    try:
                        os.kill(int(pid), 0)
                        alive = True
                    except Exception:  # noqa: BLE001
                        alive = False
                if alive or not pid:
                    out.append(rec)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)
    return out


def helm() -> dict | None:
    """Who is at sea now: the first seat holding the helm, or None when every seat is free."""
    seats = helms()
    return seats[0] if seats else None


def _compute_expedition_states() -> dict[str, str]:
    """The six-state value from the helm and the queue (not the declared status): 'at sea' (its voyage
    holds the helm: at most one), 'under way' (voyages queued), and otherwise its declared state:
    'home' (done), 'in port' (planned), 'paused', or 'awaiting orders' (declared running with nothing at
    sea and nothing queued: stalled, or finished and not yet closed). The coordinator writes this into
    fleet.expedition_status; the pages read that column."""

    from nothingup.viable import fleet

    h = helm()
    sea = None
    if h and h.get("kind") == "voyage":
        sea = fleet.expedition_of_label(h["name"], _label_of(h["name"]))
    elif h is None:  # a voyage launched before the helm existed
        from nothingup.viable.ledger import reader

        for r in reader().query("select run_id, name, ship from runs where status='running'"):
            if _sailing_without_helm(r["name"]):
                sea = fleet.expedition_of_run(r)
    from nothingup.viable.s2_coordination import queue_read
    from nothingup.viable.s2_coordination import specs as spec_io

    under = set()
    for ln in queue_read.pending():  # the store's queue (11 November), not the specs/queue.txt export
        _lane, body, _fill = spec_io.strip_queue_prefixes(ln)
        if body.startswith("cmd:"):
            # an investigation queued beside the voyages names its expedition outright (thorp/viable/investigate.py)
            from nothingup.viable import investigate

            inv = investigate.of_line(body)
            if inv:
                under.add(inv["expedition"])
            continue
        if body and not body.startswith(("#", "wait:", "hold:")):
            spec = spec_io.load_spec(body)
            if spec:
                under.add(fleet.expedition_of_spec(spec))
    out = {}
    for k, e in fleet.EXPEDITIONS.items():
        out[k] = (
            "at sea"
            if k == sea
            else "under way"
            if k in under
            else {"done": "home", "planned": "in port", "paused": "paused"}.get(
                e.status, "awaiting orders"
            )
        )
    return out


def refresh_expedition_states() -> dict[str, str]:
    """Compute the states and write them to fleet.expedition_status: the coordinator's one write."""
    from nothingup.viable import expedition_goals, expedition_status

    states = _compute_expedition_states()
    expedition_status.write(states)
    # the goals are rows too (11 November): the words come from fleet.py on every refresh, the
    # verdicts in the store are kept
    with contextlib.suppress(Exception):  # a fresh store before the migration still shows states
        expedition_goals.sync()
    return states


def expedition_states() -> dict[str, str]:
    """The stored column, one row per expedition; a fresh or partial table is filled once."""
    from nothingup.viable import expedition_status, fleet

    stored = expedition_status.read()
    if set(stored) != set(fleet.EXPEDITIONS):
        return refresh_expedition_states()
    return stored


def _sailing_without_helm(name: str) -> bool:
    """A voyage launched before the helm existed (16:35) is at sea without holding it: its process is
    alive. Not lost, and S2 lets it come home."""
    import subprocess

    out = subprocess.run(["pgrep", "-f", f"thorp run .*{name}"], capture_output=True, text=True)
    if out.stdout.strip():
        return True
    with contextlib.suppress(
        Exception
    ):  # at sea on a hired GPU (the charter): it never takes this Mac's helm
        from nothingup.viable.s3_control import charter as s3

        return any(h.get("name") == name for h in s3.out_now())
    return False


def _label_of(name: str) -> str | None:
    from nothingup.viable.ledger import reader

    r = reader().query("select ship from runs where name=:name order by started desc limit 1", {"name": name})
    return r[0]["ship"] if r else None


def _clean_of(name: str, queued: dict) -> str | None:
    """The cleaning version a voyage read (or will read): from the queue, else the ledger's spec."""
    from nothingup.corpus import cleaning
    from nothingup.viable.ledger import reader

    if name in queued:
        return cleaning.version_of(queued[name])
    r = reader().query(
        "select spec_json from runs where name=:name order by started desc limit 1", {"name": name}
    )
    if not r:
        return None
    return cleaning.version_of(json.loads(r[0]["spec_json"] or "{}"))


def clean_audit(per_library: int = 6) -> dict:
    """S3*: does the current cleaning still do its job on the canonical libraries? For a few books of
    each store, the line breaks before and after (words per break, the share inside a paragraph), and
    whether cleaning is deterministic. Independent of the gate: it reads the books, not the specs."""
    from nothingup.corpus import cleaning
    from nothingup.corpus.sources import load_text
    from nothingup.corpus.sources.gutenberg import resolve_list

    out = {"version": cleaning.CURRENT, "libraries": {}}
    for lib in ("lists/stores/prose.csv", "lists/stores/trigram.csv"):
        ids = [f"pg{r.chosen}" for r in resolve_list(lib) if r.chosen][:per_library]
        raw_w = raw_b = cl_b = raw_in = cl_in = 0
        stable = True
        for b in ids:
            try:
                r = load_text(b)
            except Exception:  # noqa: BLE001  (a missing text is the sources' finding, not this one)
                continue
            c = cleaning.clean(r, cleaning.CURRENT)
            stable &= cleaning.clean(r, cleaning.CURRENT) == c
            a, k = cleaning.breaks(r), cleaning.breaks(c)
            raw_w += a["words"]
            raw_b += a["breaks"]
            cl_b += k["breaks"]
            raw_in += a["breaks"] * a["inside_share"]
            cl_in += k["breaks"] * k["inside_share"]
        out["libraries"][lib] = {
            "books": len(ids),
            "words_per_break": [round(raw_w / max(1, raw_b), 1), round(raw_w / max(1, cl_b), 1)],
            "inside_paragraph_share": [
                round(raw_in / max(1, raw_b), 3),
                round(cl_in / max(1, cl_b), 3),
            ],
            "deterministic": stable,
        }
    return out


def _policy_counts(days: int = 7) -> dict[str, dict[str, int]]:
    """What the gate decided per policy in the last `days`: how it refused, what it let through on a bargain or an
    exception. One query, read by the S3 band and the S5 table."""
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision, GatePolicyDecision

    since = datetime.now(UTC) - timedelta(days=max(1, min(int(days), 90)))
    out: dict[str, dict[str, int]] = {}
    with store.session() as s:
        rows = s.execute(
            select(GatePolicyDecision.policy, GatePolicyDecision.how)
            .join(GateDecision, GateDecision.id == GatePolicyDecision.decision_id)
            .where(GateDecision.at >= since)
        ).all()
    for policy, how in rows:
        d = out.setdefault(policy, {})
        d[how] = d.get(how, 0) + 1
    return out


def lint_queue() -> list[str]:
    """S2: what would collide or fail in the standing queue before it costs a run."""
    import copy

    from nothingup.kernel import train_mlx as train
    from nothingup.viable import ladder

    # the store's queue and its history (11 November), not the specs/queue.txt export or queue-done.txt
    from nothingup.viable.s2_coordination import lanes as lane_mod
    from nothingup.viable.s2_coordination import queue_read
    from nothingup.viable.s2_coordination import specs as spec_io

    lines = [ln.strip() for ln in queue_read.pending() if ln.strip()]
    from nothingup.viable.ledger import reader

    found, seen, order = [], {}, {}
    specs_by_name = {}
    sailing = {
        r["name"]
        for r in reader().query("select name from runs where status in ('running','finished')")
    }
    # queue-done.txt's shape, `<started> <line> <status>`, so the seed check below reads it as before
    done = "\n".join(f"{h['started']} {h['text']} {h['status']}" for h in queue_read.history())
    known_lanes = lane_mod.lane_names()
    for i, raw in enumerate(lines):
        _lane, ln, _fill = spec_io.strip_queue_prefixes(raw, known_lanes)
        if ln.startswith(("cmd:", "wait:", "hold:")):  # a hold names a decision, not a spec
            continue
        p = spec_io.resolve_spec(ln)
        spec = spec_io.load_spec_path(p) if p is not None else spec_io.load_spec(ln)
        if spec is None:
            found.append(f"{ln}: no spec file" if p is None else f"{ln}: spec file is unreadable")
            continue
        folder = paths.data_dir() / "runs" / os.path.dirname(ln)
        if not folder.exists():
            found.append(f"{ln}: its log folder {folder} does not exist")
        specs_by_name[spec.get("name")] = spec
        for why in _named_fitout(
            spec
        ):  # S5 'fitout': the gate would refuse it when it reached the helm
            found.append(f"{ln}: {why}; the S3 gate will refuse it")
        try:
            sailed = copy.deepcopy(spec)
            ladder.ensure(sailed)
            rid = train.run_id(sailed)
        except Exception:  # noqa: BLE001
            rid = train.run_id(spec)
        if rid in seen:
            found.append(f"{ln}: the same run as {seen[rid]} (one run id)")
        seen[rid] = ln
        order[spec.get("name")] = i
        src = (spec.get("seeded_from") or {}).get("run")
        # S5 'clean': a model carries its tokeniser. A leg that cleans its text another way than its seed was a
        # finding here until 11 November, and only a finding: nothing stopped it, and the return leg would have
        # trained a second tokeniser with four ids changed hands. Now train.prepare gives such a leg its seed's
        # pieces under its own cleaning (tokeniser.graft) and seeded_master refuses a table that differs, so a
        # different cleaning is no longer a hazard to report.
        if src and src in order:
            continue
        if (
            src
            and f"/{src} 0" not in done
            and not any(src == n for n in order)
            and src not in sailing
        ):
            found.append(f"{ln}: seeded from {src}, which is neither finished nor queued before it")
    h = helm()
    for r in reader().query("select name, started from runs where status='running'"):
        if (not h or h.get("name") != r["name"]) and not _sailing_without_helm(r["name"]):
            found.append(
                f"{r['name']}: the ledger has it at sea since {r['started']}, but it does not hold the helm (lost at sea?)"
            )
    return found


# ---------------------------------------------------------------- S2's own page (15 November)


def _line_label(text: str) -> str:
    """A queue line as a reader names it ("command thorp score 300k@c3", "S4 intelligence audit", the fitout's
    name): console_tools already names lines that way, and S2's page reads the same names the chat does."""
    with contextlib.suppress(Exception):
        from nothingup.viable import app_hooks

        fn = app_hooks.get("queue_line")
        if fn is not None:
            return fn(text)
    return text.strip()


def _queued_line(text: str):
    """One queue line as the coordinator reads it, or as near as a reader can: a line whose spec will not parse is
    still a line of the queue, and naming it is the point."""
    from nothingup.viable.s2_coordination import lanes

    try:
        return lanes.parse(text)
    except Exception:  # noqa: BLE001  a broken spec is a finding, not a reason to hide the line
        lane, body = lanes.split_lane(text)
        return lanes.Line(text=text.strip(), lane=lane, kind="spec", payload=body)


def s2_report() -> dict:
    """S2's own page (15 November, Justin: "fully understand S2 from the UI"): the coordinator and its lock, the
    helm's seats, each lane with what it has out and why its next line is not sailing, and the queue read in the
    order S2 reads it. Every fact is the store's or the lock's; nothing here decides anything.

    Fast on purpose. The gate's log, the cleaning audit and acquisition are other systems' pages: /api/governance
    built all five systems for every tab and took fourteen seconds, so S2's page sat on "reading the audit…" and
    taught nothing."""
    from nothingup.viable.s2_coordination import lanes, queue_store

    queued = queue_store.lines()
    parsed = [(r, _queued_line(r["text"])) for r in queued]
    lines = [ln for _, ln in parsed]
    at_sea = queue_store.at_sea()
    sea_lines = [_queued_line(r["text"]) for r in at_sea]
    key = lanes.has_key()
    out = lanes.state()
    lane_rows, free = [], {}
    for lane, d in lanes.lane_defs().items():
        seats = lanes.slots_of(lane)
        rows = [r for r in at_sea if r.get("lane") == lane]
        mine = [(i, r, ln) for i, (r, ln) in enumerate(parsed) if ln.lane == lane]
        nxt, why = lanes.next_for(lane, lines, sea_lines, key)
        free[lane] = max(0, seats - len(rows))
        if nxt is not None and not free[lane]:
            # next_for reads the line, not the lane's capacity: the next line is known, its seat is not free
            why = f"every seat is out: {len(rows)} of {seats} on the {lane} lane"
        sample = []
        for i, _r, ln in mine:
            sample.append(
                {
                    "text": ln.text,
                    "kind": ln.kind,
                    "name": ln.name,
                    "why": lanes.blocked(ln, lines[:i], sea_lines),
                }
            )
            if len(sample) >= 8:
                break
        lane_rows.append(
            {
                "lane": lane,
                "kind": d.kind,
                "enabled": d.enabled,
                "seats": seats,
                "note": d.note,
                "resource": d.resource_id,
                "out": out.get(lane),
                "at_sea": [
                    {
                        "text": r["text"],
                        "label": _line_label(r["text"]),
                        "seat": r.get("seat"),
                        "name": r.get("name"),
                        "run_id": r.get("run_id"),
                        "started": r.get("started"),
                        "pid": r.get("pid"),
                    }
                    for r in rows
                ],
                "queued": len(mine),
                "next": ({"text": nxt.text, "label": _line_label(nxt.text), "name": nxt.name, "kind": nxt.kind} if nxt else None),
                "why": why,
                "sample": sample,
            }
        )
    kinds: dict[str, int] = {}
    for ln in lines:
        kinds[ln.kind] = kinds.get(ln.kind, 0) + 1
    order = []
    for i, ln in enumerate(lines[:12]):
        why = lanes.blocked(ln, lines[:i], sea_lines)
        if not why and not free.get(ln.lane, 1):
            why = f"no free seat on {ln.lane} ({sum(1 for r in at_sea if r.get('lane') == ln.lane)} of {lanes.slots_of(ln.lane)} out)"
        order.append(
            {
                "position": i + 1,
                "text": ln.text,
                "label": _line_label(ln.text),
                "kind": ln.kind,
                "lane": ln.lane,
                "name": ln.name,
                "why": why,
            }
        )
    try:
        edits = queue_store.edits(200)
    except Exception:  # noqa: BLE001  no log yet: the page says so rather than failing
        edits = []
    pol = POLICIES["queue"]
    return {
        "at": time.strftime(GATE_TIME),
        "coordinator": lanes.coordinator(),
        "helm": {"total": max(1, lanes.helm_slots_total()), "out": helms(seats=lanes.helm_slots_total())},
        "lanes": lane_rows,
        "at_sea": [
            {k: r.get(k) for k in ("text", "lane", "seat", "name", "run_id", "started", "pid", "goal_id")}
            for r in at_sea
        ],
        "queue": {
            "lines": len(lines),
            "kinds": kinds,
            "waiting": sum(1 for i, ln in enumerate(lines) if lanes.blocked(ln, lines[:i], sea_lines)),
            "free": free,
            "order": order,
        },
        "lints": lint_queue(),
        "edits": edits,
        "policy": {
            "statement": pol.statement,
            "adopted": pol.adopted,
            "enforced": enforced("queue"),
            "where": pol.where,
        },
        "system": dataclasses.asdict(SYSTEMS["S2"]),
    }


# ---------------------------------------------------------------- what the S5 page reads (15 November, the S5 audit)


def budget() -> dict:
    """This week's spend against the charter's ceiling: what the page says first when the wall is reached.

    The week starts on Monday (UTC), as thorp/viable/s3_control/charter.week_start does; the spend is that module's
    week_spent (Vast's bill where it can be read, else the log). A failed read is said, never guessed at."""
    from datetime import timedelta

    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s5_policy import charter as s5c

    t = s5c.terms()
    ceiling = float(t.get("weekly_budget") or 0)
    try:
        spent = float(s3.week_spent())
        why = None
    except Exception as e:  # noqa: BLE001  no bill and no log: the page says so rather than showing a false zero
        spent, why = 0.0, f"the spend could not be read: {e.__class__.__name__}"
    start = s3.week_start()
    resets = start + timedelta(days=7)
    return {
        "spent": round(spent, 2),
        "ceiling": ceiling,
        "voyage_ceiling": float(t["voyage_budget"]) if t.get("voyage_budget") else None,  # None: the week only
        "remaining": round(max(0.0, ceiling - spent), 2),
        "over": bool(ceiling and spent > ceiling),
        "week_start": start.isoformat(),
        "resets": resets.isoformat(),
        "why": why,
    }


def exceptions_register(queued_names: list[str] | tuple[str, ...] = ()) -> list[dict]:
    """Every exception in force, with whether it still governs anything: one whose matches include no queued run is
    stale (the runs it was written for are home), and one whose expiry has passed governs nothing at all."""
    import fnmatch

    names = set(queued_names)
    out = []
    for key, e in _exceptions().items():
        runs = list(e.get("runs") or [])
        pats = list(e.get("patterns") or [])
        live = [n for n in names if n in set(runs) or any(fnmatch.fnmatch(n, p) for p in pats)]
        out.append(
            {
                "policy": key,
                "reason": e.get("reason") or "",
                "adopted": e.get("adopted") or "",
                "runs": len(runs),
                "patterns": pats,
                "expires_at": e.get("expires_at"),
                "expired": _expired(e.get("expires_at")),
                "queued_matches": sorted(live),
                "stale": not live,
            }
        )
    return sorted(out, key=lambda x: (not x["expired"], not x["stale"], x["policy"]))


def refusals(days: int = 7, limit: int = 12) -> dict:
    """The gate's refusals, grouped by policy and reason: the worklist rather than the wall.

    Each group: the policy, the reason as the gate said it, how many voyages it refused, the first few names and the
    last time; and the command that clears it where one is known (a charter refusal is the week's ceiling; a chartered
    refusal is an arm rendered from another version)."""
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    from nothingup.viable import store
    from nothingup.viable.records import GateDecision, GatePolicyDecision

    since = datetime.now(UTC) - timedelta(days=max(1, min(int(days), 90)))
    groups: dict[tuple[str, str], dict] = {}
    with store.session() as s:
        rows = s.execute(
            select(GateDecision.name, GateDecision.at, GatePolicyDecision.policy, GatePolicyDecision.why)
            .join(GatePolicyDecision, GatePolicyDecision.decision_id == GateDecision.id)
            .where(GatePolicyDecision.how == "refused", GateDecision.at >= since)
            .order_by(GateDecision.at.desc())
        ).all()
    for name, at, policy, why in rows:
        key = (policy, _refusal_key(why))
        g = groups.setdefault(key, {"policy": policy, "why": _refusal_key(why), "why_raw": why or "", "count": 0, "names": [], "last_at": None})
        g["count"] += 1
        if len(g["names"]) < 6 and name not in g["names"]:
            g["names"].append(name)
        g["last_at"] = g["last_at"] or at.isoformat()
    out = sorted(groups.values(), key=lambda g: -g["count"])[: max(1, min(int(limit), 40))]
    for g in out:
        g["command"] = _refusal_command(g)
    return {"days": days, "total": sum(g["count"] for g in groups.values()), "groups": out}


def _refusal_key(why: str | None) -> str:
    """A refusal's reason with the numbers taken out, so the same wall read at two quotes is one group."""
    import re

    v = re.sub(r"\$?\d+(?:\.\d+)?", "N", why or "")
    return re.sub(r"\s+", " ", v).strip()[:140]


def _refusal_command(g: dict) -> str:
    """The one line that clears a refusal group, where the reason names what to do; empty when it does not."""
    why = g.get("why_raw") or g.get("why") or ""
    if g.get("policy") == "charter" and "week's budget" in why:
        return 'thorp charter term weekly_budget <new ceiling> --words "Justin, <date>: …"'
    if g.get("policy") in ("chartered", "charter_required"):
        import re

        m = re.search(r"the ([0-9a-z]+) charter's version (\d+), arm ([A-Za-z0-9_.-]+)", why)
        if m:
            return f"thorp charter render {m.group(1)} --version {m.group(2)} --arm {m.group(3)} --write"
    return ""


def audit() -> dict:
    """S3*: the whole system's state, S1 to S5, independent of the gate."""

    try:  # the decisions behind each policy (18 November); no store, no links, the audit still reads
        from nothingup.viable import decisions as _decisions

        _backing_decisions = _decisions.links_by_policy()
    except Exception:  # noqa: BLE001
        _backing_decisions = {}

    from nothingup.viable import fleet
    from nothingup.viable.ledger import reader

    rec = reader()
    from nothingup.viable.s2_coordination import lanes as lane_mod
    from nothingup.viable.s2_coordination import queue_read
    from nothingup.viable.s2_coordination import specs as spec_io

    known_lanes = lane_mod.lane_names()
    queued_pairs = []
    for raw in queue_read.pending():  # the store's queue (11 November), not the specs/queue.txt export
        _lane, body, _fill = spec_io.strip_queue_prefixes(raw, known_lanes)
        if body and not body.startswith(("cmd:", "wait:", "hold:")):
            queued_pairs.append((raw.strip(), body))
    queued = [raw for raw, _ in queued_pairs]
    violations: dict[str, list[str]] = {}
    excused: dict[str, list[str]] = {}
    bargains: dict[str, list[dict]] = {}  # the voyages that opted out of a policy in words, and why
    counts = _policy_counts()  # the gate's own record: refusals, bargains and exceptions per policy, 7 days
    for ln, body in queued_pairs:
        spec = spec_io.load_spec(body)
        if not spec:
            continue
        opt_in = (spec.get("data", {}).get("opt_in") or "").strip()
        for key, pol in POLICIES.items():
            if (
                key == "period"
            ):  # the slow check runs on the gate, per run, not over the whole queue
                continue
            v = pol.check(spec)
            if v and excepted(key, spec):
                excused.setdefault(key, []).append(ln)
            elif v and pol.opt_in and opt_in:
                bargains.setdefault(key, []).append({"voyage": ln, "why": opt_in})
            elif v:
                violations.setdefault(key, []).append(ln)
    failed = rec.query("select count(*) n from runs where status not in ('finished','running')")[0][
        "n"
    ]
    log = gate_log(400)
    try:  # who edited the queue lately (S5 'queue', 13 November: only the coordinator or Justin's words)
        from nothingup.viable.s2_coordination import queue_store

        queue_edits = queue_store.edits(200)
    except Exception:  # noqa: BLE001
        queue_edits = []
    try:  # acquisition, the books the voyages read: a viable system one level down (thorp/acquisition.py)
        from nothingup.corpus import acquisition

        acq = acquisition.summary()
    except Exception as e:  # noqa: BLE001
        acq = {"error": str(e)}
    return {
        "S1": {"expeditions": expedition_states(), "queued": len(queued), "acquisition": acq},
        "S2": {"helm": helm(), "queue_lints": lint_queue(), "queue_edits": queue_edits[:40]},
        "S3": {
            "policies": {
                k: {
                    "enforced": enforced(k),
                    "where": POLICIES[k].where,
                    "gate_refusals": counts.get(k, {}).get("refused", 0),
                    "gate_bargains": counts.get(k, {}).get("bargain", 0),
                    "gate_excepted": counts.get(k, {}).get("excepted", 0),
                    "opt_in": POLICIES[k].opt_in,
                    "queued_runs_breaking_it": len(violations.get(k, [])),
                    "queued_runs_excepted": len(excused.get(k, [])),
                    "queued_runs_bargained": len(bargains.get(k, [])),
                    "exception": (_exceptions().get(k) or {}).get("reason", ""),
                    "refused_lately": sum(1 for e in queue_edits if not e.get("allowed")) if k == "queue" else sum(
                        1
                        for g in log
                        for d in g.get("decisions", [])
                        if d.get("policy") == k and d.get("how") == "refused"
                    ),
                }
                for k in POLICIES
            },
            "runs_not_finished": failed,
            "gate_log": log[:60],
            "bargains": {k: v[:40] for k, v in bargains.items()},
            "exceptions": {
                k: {
                    "reason": e.get("reason", ""),
                    "adopted": e.get("adopted", ""),
                    "runs": len(e.get("runs") or []),
                    "patterns": e.get("patterns") or [],
                }
                for k, e in _exceptions().items()
                if isinstance(e, dict)
            },
        },
        "S3*": {"cleaning": clean_audit()},
        "S4": {
            "competitors": list(fleet.COMPETITORS),
            "reference_ladder": list(fleet.REFERENCE_LADDER),
        },
        "S5": {
            k: {
                "statement": p.statement,
                "adopted": p.adopted,
                "enforced": enforced(k),
                "opt_in": p.opt_in,
                "category": p.category,
                "where": p.where,
                # the decisions behind the statement (18 November): the book is metasystem.s5_decisions, one row a
                # decision, and a decision may name the policy it backs
                "decisions": _backing_decisions.get(k, []),
            }
            for k, p in POLICIES.items()
        },
        "policy_categories": policy_categories(),
        "budget": budget(),
        "exceptions_register": exceptions_register(queued),
        "refusals": refusals(),
        "breaking": {k: v[:20] for k, v in violations.items()},
        "language": site_language(),
    }


def site_language() -> dict:
    """The language the site speaks (S5, policy 'language'): the choice, who made it, and what translates what the
    shipped files do not hold (PLaMo, in the visitor's browser, when the reader asks)."""
    try:
        from nothingup.viable import app_hooks

        fn = app_hooks.get("translate_status")
        return fn() if fn is not None else {}
    except Exception as e:  # noqa: BLE001  the store may be down: the audit says so, it does not fail
        return {"error": str(e)}


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["audit"]:
        a = audit()
        print(
            "S1 operations:",
            sum(1 for s in a["S1"]["expeditions"].values() if s == "under way"),
            "expeditions under way,",
            sum(1 for s in a["S1"]["expeditions"].values() if s == "at sea"),
            "at sea,",
            a["S1"]["queued"],
            "runs queued",
        )
        print(
            "S2 coordination: at the helm:",
            (a["S2"]["helm"] or {}).get("name", "nobody"),
            "|",
            len(a["S2"]["queue_lints"]),
            "lints",
        )
        for x in a["S2"]["queue_lints"][:10]:
            print("   ", x)
        print("S3 control:")
        for k, v in a["S3"]["policies"].items():
            print(
                f"    {k:8} {'ENFORCED' if v['enforced'] else 'advisory'}  queued runs breaking it: {v['queued_runs_breaking_it']}, excepted: {v['queued_runs_excepted']}"
            )
        print(
            "S4 intelligence:",
            len(a["S4"]["competitors"]),
            "competitors,",
            len(a["S4"]["reference_ladder"]),
            "reference models",
        )
        print("S5 policy:", ", ".join(f"{k} ({v['adopted']})" for k, v in a["S5"].items()))
