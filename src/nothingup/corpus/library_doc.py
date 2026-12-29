"""The Library document (ships/library/library-v1.json): wings, collections, editions and each ship size's selection.

Its shape is thorp/schemas/library-1.schema.json. The house validator (thorp/run_schema.py) knows a subset of JSON
Schema and ignores the rest, so this module inlines the schema's `$ref`s before holding a document to it, then
checks what the subset cannot say: the cap (no selection past 4 passes unless its collection is named above 4x, and
then not past its ceiling), the size and origin names, that every list exists and sits in one collection only, and
that each list's wing is the wing policy `passes` files it under (thorp/purposes.py).
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

from nothingup.kernel import paths, run_schema
from nothingup.kernel import protocols as _protocols

purposes = _protocols.hook_proxy("purposes_mod")

SCHEMA = Path(__file__).resolve().parents[1] / "kernel/schemas/library-1.schema.json"
# A checkout with a ships/ folder keeps the document at ships/library/. The engine image has no ships/ folder (and
# must not get one: paths.ships_dir() would then stop using the user data dir), so the package carries its own copy
# beside this module (23 December: every /api/factory/compose and /api/factory/library-eligibility call failed in
# production reading the ships/ path). That packaged copy is the source: the site's src/data/library/library-v1.json is
# copied from it by `pnpm sync:library`, and the site's `pnpm check` fails when the two differ.
_REPO_DOC = paths.ROOT / "ships/library/library-v1.json"
_PACKAGED_DOC = Path(__file__).with_name("library-v1.json")
CURRENT = _REPO_DOC if _REPO_DOC.is_file() else _PACKAGED_DOC

# What the Conversation wing's talk is about (the Chat wing's categories, its rooms since 28 November) (28 November, Justin: "we should define what conversations people have
# with this model and they should be separated into 5 major categories of conversations", then "wire up the categories
# so that future sessions when fetching data for chat aligns with them"). The wing was filed only by where its text
# came from; this is its subject. Every chat collection names at least one (`problems` refuses one that does not), so
# before gathering or writing chat text, pick the category it is for: one of the five. `general` is the floor, the
# everyday talk shelved before the five were named; it is not an aim and no new text is gathered for it.
# Self-sufficiency covers Australia and South Africa both (Justin: "5 needs to include not just australia but south
# africa too").
CHAT_CATEGORIES: dict[str, dict] = {
    "working-together": {
        "name": "Working together",
        "about": "Working with a person to achieve the goals of Nothing Up."},
    "learning": {
        "name": "Learning about Nothing Up and language models",
        "about": "Learning about Nothing Up, the discipline of language models and this branch of IT, and how to "
                 "use them safely."},
    "now-and-history": {
        "name": "The present against history",
        "about": "The world's current state compared with history: lessons drawn from history and analogies for "
                 "current affairs, today's news beside the histories and philosophy."},
    "governing": {
        "name": "Modes of governing",
        "about": "The ways people are governed and the trade-offs of each."},
    "self-sufficiency": {
        "name": "Self-sufficiency",
        "about": "A community meeting its own needs for food, water, waste and energy, in Australia and in South "
                 "Africa."},
    "general": {
        "name": "General talk",
        "about": "Everyday talk on any other subject, shelved before the five were named: the floor under them, "
                 "not an aim.",
        "target": False},
}


@cache
def schema() -> dict:
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


def _inline(node: Any, defs: dict) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            target = defs[node["$ref"].rsplit("/", 1)[-1]]
            return _inline({**copy.deepcopy(target), **{k: v for k, v in node.items() if k != "$ref"}}, defs)
        return {k: _inline(v, defs) for k, v in node.items() if k != "$defs"}
    if isinstance(node, list):
        return [_inline(v, defs) for v in node]
    return node


def problems(doc: dict, reg: dict | None = None, lists_exist: bool = True) -> list[str]:
    """Everything wrong with a Library document; [] when it holds."""
    sch = schema()
    defs = sch["$defs"]
    try:
        run_schema.validate_with(doc, _inline(sch, defs), "library")
    except Exception as e:  # noqa: BLE001 - the validator names the first field that breaks the shape
        return [str(e)]
    out = []
    if doc.get("schema") != 1:
        out.append(f"schema is {doc.get('schema')!r}, not 1")
    sizes, origins, langs = set(defs["size"]["enum"]), set(defs["origin"]["enum"]), set(defs["language"]["enum"])
    out += [f"sizes: {k!r} is not a ship size" for k in doc["sizes"] if k not in sizes]
    out += [f"origins: {k!r} is not a land of origin" for k in doc["origins"] if k not in origins]
    out += [f"languages: {k!r} is not a language" for k in doc["languages"] if k not in langs]
    reg = reg or purposes.register()
    seen_wing, seen_col, where = set(), set(), {}
    for w in doc["wings"]:
        if w["key"] in seen_wing:
            out.append(f"wing {w['key']} is named twice")
        seen_wing.add(w["key"])
        cats = w.get("categories")
        if w["key"] == "chat" and cats != CHAT_CATEGORIES:
            out.append("chat: its categories are not thorp/library_doc.CHAT_CATEGORIES")
        # the five wings' rooms (28 November, decision 577): every collection names one of its wing's rooms, and the
        # Conversation wing's rooms are its six kinds of talk
        rooms = [r["key"] for r in w.get("rooms") or []]
        aimed = [k for k, c in CHAT_CATEGORIES.items() if c.get("target", True)]
        if w["key"] == "conversation" and rooms != aimed:
            out.append("conversation: its rooms are not the five kinds of talk in thorp/library_doc.CHAT_CATEGORIES")
        for c in w["collections"]:
            at = f"{w['key']}/{c['key']}"
            # a collection not yet sorted into a room sits on the wing's holding shelf (`unsorted`, decision 580)
            if rooms and c.get("room") not in rooms and c.get("room") != "unsorted":
                out.append(f"{at}: names no room of its wing ({c.get('room')!r}; its rooms are {rooms})")
            if cats and not c.get("categories"):
                out.append(f"{at}: names no category; its wing's are {sorted(cats)}")
            out += [f"{at}: {k!r} is not a category of its wing" for k in c.get("categories") or [] if k not in (cats or {})]
            if c["key"] in seen_col:
                out.append(f"collection {c['key']} is named twice")
            seen_col.add(c["key"])
            above = c.get("above_4x")
            cap = int(above["max_passes"]) if above else int(w["cap"])
            for e in c["editions"]:
                for size, sel in e["selections"].items():
                    if size not in sizes:
                        out.append(f"{at} edition {e['edition']}: {size!r} is not a ship size")
                    if float(sel["passes"]) > cap:
                        out.append(f"{at} edition {e['edition']}, {size}: read {sel['passes']:g}x, over its cap of {cap}x")
                    for lst in sel["lists"]:
                        if lists_exist and not paths.sized_list(paths.ROOT / "ships" / lst).exists():
                            out.append(f"{at}: {lst} is not in ships/")
                        if where.setdefault(lst, at) != at:
                            out.append(f"{lst} is in two collections: {where[lst]} and {at}")
                        filed = ((reg or {}).get("lists") or {}).get(lst)  # the register's word, where it has one
                        if filed is not None and filed != w["key"]:
                            out.append(f"{at}: policy `passes` files {lst} under {filed!r}, not {w['key']!r}")
                        if (above and float(sel["passes"]) > 4  # a size reading it at 4x or less needs no leave
                                and int((reg.get("above_4x") or {}).get(lst, {}).get("max_passes") or 4) != cap):
                            out.append(f"{at}: named above 4x here, but policy `passes` does not let {lst} past 4x")
    for size, t in (doc.get("targets") or {}).items():
        if size not in sizes:
            out.append(f"targets: {size!r} is not a ship size")
        if set(t["shares"]) != seen_wing:
            out.append(f"targets, {size}: its shares name {sorted(t['shares'])}, the wings are {sorted(seen_wing)}")
        if abs(sum(t["shares"].values()) - 1) > 0.001:
            out.append(f"targets, {size}: its shares sum to {sum(t['shares'].values()):.3f}, not 1")
    return out


def list_wings(path: Path | str | None = None) -> dict[str, str]:
    """Every list the Library document names, with the wing its collection is in (cached on the file's mtime)."""
    p = Path(path or CURRENT)
    return dict(_list_wings(str(p), p.stat().st_mtime))


@cache
def _list_wings(path: str, _mtime: float) -> tuple[tuple[str, str], ...]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple((lst, w["key"]) for w in doc["wings"] for c in w["collections"] for e in c["editions"]
                 for sel in e["selections"].values() for lst in sel["lists"])


def load(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or CURRENT).read_text(encoding="utf-8"))


def _add_ctx_bins(
    acc: dict[str, dict[str, int]],
    by_ctx: dict[str, dict[str, int]],
    passes: float,
    has_charter: bool,
) -> None:
    from nothingup.corpus import context_spans as cs

    for k in cs.BIN_KEYS:
        cell = by_ctx.get(k)
        if not cell:
            continue
        dst = acc.setdefault(k, {"spans": 0, "tokens": 0, "read": 0})
        toks = int(cell.get("tokens") or 0)
        read_val = int(cell["charter_read"]) if (has_charter and "charter_read" in cell) else int(round(toks * passes))
        dst["spans"] += int(cell.get("spans") or 0)
        dst["tokens"] += toks
        dst["read"] += read_val


def _newer_drafts(sizes: dict) -> None:
    """Mark on each size's charter the versions written after it and not yet made current (9 December: the 70m's page
    named c29 while Base B's drafts c30-c32 were drawn), so the page can say the figures are the current charter's and
    name what is waiting. Read from the charter store; where it cannot be read, nothing is marked."""
    try:
        from nothingup.viable import charter_store
    except Exception:  # noqa: BLE001 - no store in this process
        return
    for size, row in sizes.items():
        ch = row.get("charter") or {}
        if not ch.get("version"):
            continue
        try:
            later = [v for v in charter_store.versions(size) if int(v["version"]) > int(ch["version"])]
        except Exception:  # noqa: BLE001 - the store unreachable: leave the size as the document has it
            continue
        ch["newer"] = [{"version": int(v["version"]), "name": f"{size}@c{int(v['version'])}", "status": v.get("status") or "",
                        "note": str(v.get("note") or "")[:160]} for v in later]


def view(doc: dict | None = None) -> dict:
    """The document as the Library page draws it: each wing's collections with a row a ship size, and the totals a
    size reads by wing (tokens x passes, or, where the size names its latest charter, what that charter reads of each
    selection: `charter_read`), for /library/wings. Where a size has a target, each wing also carries its
    aim, the reading it is `over` it, and the new text it is `owed`: the unique tokens still to be written or shelved
    for the wing to reach its share at its cap, all measured on the voyage at which every wing meets its aim with the
    largest wing as it is (`voyage_at_aim`)."""
    from nothingup.corpus import context_spans as cs

    doc = doc or load()
    order = list(doc["sizes"])
    totals: dict[str, dict[str, int]] = {s: {} for s in order}
    rooms_read: dict[str, dict[str, dict[str, int]]] = {s: {} for s in order}  # size -> wing -> room -> read
    unique: dict[str, dict[str, int]] = {s: {} for s in order}
    # size -> wing -> packing ("atomic" | "chunkable" | "all") -> bin -> {spans, tokens, read}
    wing_ctx: dict[str, dict[str, dict[str, dict[str, dict[str, int]]]]] = {s: {} for s in order}
    # size -> wing -> room -> packing -> bin -> {spans, tokens, read}
    room_ctx: dict[str, dict[str, dict[str, dict[str, dict[str, dict[str, int]]]]]] = {s: {} for s in order}
    wings = []
    for w in doc["wings"]:
        cols = []
        for c in w["collections"]:
            latest = c["editions"][-1]
            packing = c.get("packing") or cs.packing_of(c["key"], w["key"])
            room_key = c.get("room") or ""
            by_size = {}
            for s in order:
                sel = latest["selections"].get(s)
                by_size[s] = sel
                if sel and ("charter_read" in sel or sel.get("tokens") is not None):  # its wing's rooms (decision 577)
                    got = int(sel["charter_read"]) if "charter_read" in sel else int(sel["tokens"] * float(sel["passes"]))
                    by = rooms_read[s].setdefault(w["key"], {})
                    by[room_key] = by.get(room_key, 0) + got
                if sel and "charter_read" in sel:  # what the size's latest charter reads of it (thorp/library_refresh)
                    totals[s][w["key"]] = totals[s].get(w["key"], 0) + int(sel["charter_read"])
                    unique[s][w["key"]] = unique[s].get(w["key"], 0) + int(sel.get("charter_tokens") or 0)
                elif sel and sel.get("tokens") is not None:
                    totals[s][w["key"]] = totals[s].get(w["key"], 0) + int(sel["tokens"] * float(sel["passes"]))
                    unique[s][w["key"]] = unique[s].get(w["key"], 0) + int(sel["tokens"])
                if sel and sel.get("by_context"):
                    has_ch = "charter_read" in sel
                    passes = float(sel.get("passes") or 1)
                    w_bucket = wing_ctx[s].setdefault(w["key"], {"all": {}, "atomic": {}, "chunkable": {}})
                    _add_ctx_bins(w_bucket["all"], sel["by_context"], passes, has_ch)
                    _add_ctx_bins(w_bucket[packing], sel["by_context"], passes, has_ch)
                    r_bucket = room_ctx[s].setdefault(w["key"], {}).setdefault(
                        room_key, {"all": {}, "atomic": {}, "chunkable": {}}
                    )
                    _add_ctx_bins(r_bucket["all"], sel["by_context"], passes, has_ch)
                    _add_ctx_bins(r_bucket[packing], sel["by_context"], passes, has_ch)
            cols.append({**{k: v for k, v in c.items() if k != "editions"}, "packing": packing,
                         "edition": latest["edition"], "editions": len(c["editions"]), "made": latest["made"],
                         "by_size": by_size})
        wings.append({**{k: v for k, v in w.items() if k != "collections"}, "collections": cols})
    reading = {
        s: {
            "tokens_read": sum(t.values()),
            "by_wing": {
                k: {
                    "tokens_read": v,
                    "share": round(v / sum(t.values()), 4) if sum(t.values()) else None,
                    **({"by_context": wing_ctx[s][k]} if k in wing_ctx[s] else {}),
                }
                for k, v in t.items()
            },
            "rooms": rooms_read[s],
            **({"rooms_by_context": room_ctx[s]} if room_ctx[s] else {}),
        }
        for s, t in totals.items()
    }
    caps = {w["key"]: int(w["cap"]) for w in doc["wings"]}
    for s, t in (doc.get("targets") or {}).items():
        r = reading.get(s)
        if not r or not r["tokens_read"]:
            continue
        r["target_said"] = t["said"]
        # The aims are measured on one voyage, not today's: the one that keeps the wing with the largest share as it is
        # and brings every other wing to its share (26 November: on today's voyage "6.18B over" undersold the cut,
        # since taking English out shortens the voyage too). Against it a wing is `over` by reading, or `owed` new
        # text, read at its cap. The anchor also carries `cut_alone`: what it must lose if no other wing grows.
        anchor = max(t["shares"], key=lambda k: t["shares"][k])
        total = r["tokens_read"]
        held = r["by_wing"].get(anchor, {}).get("tokens_read", 0)
        voyage = held / t["shares"][anchor] if held else total
        if t.get("english_fills"):  # the size keeps its band and English takes what the short wings leave
            voyage = total
        r.update(anchor=anchor, voyage_at_aim=int(voyage))
        for k, share in t["shares"].items():
            row = r["by_wing"].setdefault(k, {"tokens_read": 0, "share": 0.0})
            aim = share * voyage
            row.update(tokens=unique[s].get(k, 0), target=share, aim_read=int(aim),
                       over=max(0, int(row["tokens_read"] - aim)),
                       owed=max(0, int(aim / (t.get("passes") or caps[k]) - unique[s].get(k, 0))))  # fmt: skip
            if k == anchor and share < 1:
                rest = total - row["tokens_read"]
                row["cut_alone"] = max(0, int(row["tokens_read"] - share / (1 - share) * rest))
    _sourced(wings)
    _newer_drafts(doc["sizes"])
    return {"schema": doc["schema"], "as_of": doc["as_of"], "said": doc["said"], "sizes": doc["sizes"],
            "origins": doc["origins"], "languages": doc["languages"], "wings": wings, "reading": reading,
            "targets": {k: {"shares": t["shares"]} for k, t in (doc.get("targets") or {}).items()},
            "proposals": proposals()}


PROPOSALS = paths.ROOT / "ships/library/proposals"


def proposals() -> dict[str, dict]:
    """A size's proposed corpus, for review before anything is drawn (28 November, Justin: "give me the proposed
    300m's library corpus so I can start reviewing"; backend/scripts/make_300m_proposal.py): ships/library/proposals,
    one file a size, newest version last."""
    out: dict[str, dict] = {}
    for f in sorted(PROPOSALS.glob("*-v*.json")) if PROPOSALS.exists() else []:
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        out[p.get("size") or f.stem.split("-v")[0]] = p
    return out


def _catalogue() -> dict[str, dict]:
    """The source catalogue's rows by key (thorp/library_sources.py): name, publisher, licence, address."""
    try:
        from nothingup.corpus import library_sources

        return {r["key"]: r for r in library_sources.rows()}
    except Exception:  # noqa: BLE001 - a page without the catalogue still says the source's key
        return {}


# register sources the catalogue does not name on their own (26 November): the catalogue row they belong to, or what
# to call them. A gap in thorp/library_sources.py, filled here only for the page.
SOURCE_ALIASES: dict[str, tuple[str | None, str | None, str | None]] = {
    "hansard-speech": ("hansard", "Hansard: the speeches", None),
    "hansard-qwn": ("hansard", "Hansard: Questions Without Notice", None),
    "ice-aus": (None, "ICE-Australia (the International Corpus of English)", "International Corpus of English"),
}


def _source_rows(shares: dict[str, float], cat: dict[str, dict]) -> list[dict]:
    rows = []
    for key, share in sorted(shares.items(), key=lambda kv: -kv[1]):
        alias, name, publisher = SOURCE_ALIASES.get(key, (None, None, None))
        c = {**(cat.get(alias) or {}), **({"name": name} if name else {}), **({"publisher": publisher} if publisher else {})}
        c = c if (alias or name) else (cat.get(key) or {})
        # the catalogue row with its own page at /library/sources/<page> (27 November): the source's, else its alias's
        page = key if key in cat else alias if alias in cat else None
        rows.append({"key": key, "share": share, "name": c.get("name") or key, "publisher": c.get("publisher"),
                     "licence": c.get("licence"), "url": c.get("url"), "holds": c.get("holds"), "page": page})  # fmt: skip
    return rows


def _sourced(wings: list[dict]) -> None:
    """Where each collection's and each wing's text comes from (26 November, Justin: "each wing, collection needs to
    have where the content was sourced from"): a collection's `sources` named from the catalogue, and a wing's by
    adding its collections' characters."""
    cat = _catalogue()
    for w in wings:
        by: dict[str, float] = {}
        total = 0
        for c in w["collections"]:
            c["source_rows"] = _source_rows(c.get("sources") or {}, cat)
            # the wing's figure counts what a ship reads: a collection no size draws from (a vertical pack shelved 11
            # December with its whole sources' characters) names its own sources but adds nothing here
            n = int(c.get("chars") or 0) if any(c.get("by_size", {}).values()) else 0
            total += n
            for k, v in (c.get("sources") or {}).items() if n else ():
                by[k] = by.get(k, 0.0) + v * n
        w["source_rows"] = _source_rows({k: round(v / total, 4) for k, v in by.items()} if total else {}, cat)
