"""Pure S5 policy definitions and spec-checking predicates.

Extracted from `nothingup.viable.liberty_machine` (which re-exports every symbol here).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from nothingup.kernel import paths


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

