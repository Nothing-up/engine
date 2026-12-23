"""The Library read by wing, room and bookcase, for the pages that browse it (12 December 2026).

Justin's journey: see all the wings, open one for its rooms, open a room for its sources and its books with filters
(licence, year published, land, who wrote it), open a book in the reader. This module answers those three steps from
`library.wings / rooms / bookcases / document_bookcases` (migration l9u4s5o6t7m8, nothingup.corpus.library_tree); it says
nothing about what any ship reads.

    tree()                      the wings, their rooms and what each holds
    room(wing, room)            one room: its bookcases, its sources, and the filters' counts
    books(wing, room=..., ...)  a page of a room's (or a wing's, or a bookcase's) books, with the filters applied
    search(q, limit, offset)    the books in every wing whose title or author holds the words, each book once

The filters, and the data behind each:

    licence   library.licences.posture of the document's licence: free (public domain, CC0, MIT: no strings), credit
              (commercial with credit or share-alike), noncommercial, unrecorded. The same four the Sources page uses.
    by        who wrote it, by the source's origin: people (a published source; the catalogue warns a published set may
              hold model text it does not mark), model (distilled or taught: the teacher is named where it is known),
              ours (our code and lessons).
    land      the land the document was written in: `australia` where the register says so (documents.nation is AU), else
              `unrecorded`. Only that much is recorded per document today; the counts say so.
    year      published_year, recorded for most of the library (source record, harvest path or dated title; backfilled
              18 December 2026); a year filter keeps the dated books, and the answer carries how many are dated.
"""

from __future__ import annotations

import json
import re

from sqlalchemy import text

from nothingup.kernel.errors import NotFound

LIMIT_MAX = 200
SORTS = {
    "title": "v.title",
    "author": "v.author",
    "published": "v.published_year",
    "source": "v.source",
    "size": "v.chars",
}
# library.licences.posture -> the filter's value and what a reader sees
LICENCE_GROUPS: dict[str, tuple[str, str]] = {
    "free": ("commercial_clean", "Free for any use"),
    "credit": ("commercial_attributed", "Commercial, with credit"),
    "noncommercial": ("non_commercial", "Non-commercial only"),
    "unrecorded": ("unprovenanced", "Licence not recorded"),
}
POSTURE_TO_GROUP = {posture: key for key, (posture, _) in LICENCE_GROUPS.items()}
BY_LABELS = {
    "people": "Written by people",
    "model": "Written by another model",
    "ours": "Written by our code",
}
# The land a text was written in, the register's own words (ships/library/library-v1.json `origins`). It is recorded for a
# source as a whole (SOURCE_LAND), and for a document where the register says AU (documents.nation). A source whose books
# come from many lands reads "mixed" until its books are split by author.
LAND_LABELS = {
    "australia": "Australia",
    "ireland": "Ireland",
    "britain-ireland": "Britain and Ireland",
    "north-america": "United States and Canada",
    "commonwealth-other": "Elsewhere in the Commonwealth",
    "elsewhere": "Somewhere else (the classical world and others)",
    "mixed": "More than one land",
    "unrecorded": "Land not recorded",
}
SOURCE_LAND: dict[str, str] = {
    **{
        k: "australia"
        for k in (
            "australian-web-5b",
            "australian-web-1b",
            "hansard",
            "hansard-speech",
            "hansard-qwn",
            "nt-hansard",
            "legislation",
            "legislation-text",
            "ice-aus",
            "pm-transcripts",
            "pc-hearings",
            "rc-hearings",
            "robodebt-hearings",
            "open-australian-legal",
            "royal-commissions",
            "au-ratings",
            "ratings-ncd",
            "esafety",
            "childsafety",
            "land-daff",
            "land-qld",
            "land-ga",
            "vert-mining-ga-au",
            "kno-acara",
            "gov-au-pc-reports",
            # Character wing expansion (Australian)
            "char-au-inquiries",
            "char-who-she-is-synth",
            "char-traits-dialogues",
            "char-ratings-synth",
            "char-authors-explained",
            "char-moral-reasoning",
        )
    },  # fmt: skip
    **{
        k: "ireland"
        for k in (
            "irish-hplt-ga",
            "irish-fineweb2-ga",
            "irish-wikipedia-ga",
            "irish-oireachtas-ga",
            "irish-statute-book",
            "irish-opus-parallel-ga-en",
            "irish-pd-literature",
            "irish-sft-bilingual-v1",
        )
    },  # fmt: skip
    **{
        k: "britain-ireland"
        for k in (
            "common-pile-uk-hansard",
            "oireachtas",
            "uk-committee-evidence",
            "scottish-parliament",
            "ni-assembly",
            "blbooks",
            "common-pile-pdr",
            "char-uk-inquiries",
            "uk-hansard-lords-russell",
        )
    },  # fmt: skip
    **{
        k: "commonwealth-other"
        for k in (
            "gov-nz-legislation",
            # South African Truth and Reconciliation Commission
            "char-za-trc-report",
            "char-za-trc-hearings",
            "char-za-trc-decisions",
        )
    },  # fmt: skip
    **{
        k: "north-america"
        for k in (
            "govinfo-chrg",
            "scotus-arguments",
            "fomc",
            "nasa-oral-history",
            "us-pd-news",
            "americanstories",
            "common-pile-loc",
            "vert-ag-usda-handbooks",
            "vert-mining-usgs",
            "vert-mining-usbm-niosh",
            "vert-health-openfda",
            "vert-health-medlineplus",
            "kno-openstax",
            "kno-openstax-nc",
            "common-pile-uspto",
            "common-pile-caselaw",
            "common-pile-usgpo",
            "common-pile-regulations",
            "sci-nasa-ntrs",
            "sci-nist-pubs",
            "kno-mit-ocw",
            "char-us-tribunals-oversight",
        )
    },  # fmt: skip
    **{k: "elsewhere" for k in ("perseus-greek", "perseus-latin", "cdli", "etcsl", "incunabula")},
    **{
        k: "mixed"
        for k in (
            "gutenberg",
            "gutenberg-australia",
            "common-pile-pre-1929",
            "archive",
            "faded-page",
            "common-corpus-english",
            "museum",
            # Intellectual forums, open peer review & technical mailing lists
            "for-se-maths-logic",
            "for-se-sciences",
            "for-se-humanities-gov",
            "for-open-peer-review",
            "for-biostars",
            "for-discourse-rust",
            "for-discourse-python",
            "for-discourse-ethresearch",
            "for-ml-ietf",
            "for-ml-w3c",
            "for-ml-python",
            "for-ml-lkml",
            # Commercial Model Context Protocol (MCP) corpus
            "tool-mcp-spec",
            "tool-mcp-docs",
            "tool-mcp-extensions",
            "tool-mcp-sdks",
            "for-mcp-discussions",
            # Character wing expansion (international / mixed)
            "char-intl-human-rights",
            "char-oa-ethics-philosophy",
            "char-open-philosophy-books",
            "char-wikisource-character",
            "char-se-character-forums",
            "char-safety-wildjailbreak",
            "char-safety-aegis",
            "char-safety-pku-nc",
            "oa-bertrand-russell",
            # Common Pile v0.1 high-value expansion & open knowledge expansion
            "common-pile-arxiv",
            "common-pile-pubmed",
            "common-pile-pes2o",
            "common-pile-bhl",
            "common-pile-peps",
            "common-pile-news",
            "common-pile-wikimedia-extra",
            "tool-rust-rfcs",
            "maths-isabelle-afp",
            "maths-oeis",
            "kno-wiktionary",
            # arXiv open physics & astronomy (international authors)
            "physics-arxiv-cc-by",
            "physics-arxiv-cc-by-sa",
            "physics-arxiv-cc0",
        )
    },  # fmt: skip
}
LANGUAGE_LABELS = {
    "en": "English", "grc": "Ancient Greek", "la": "Latin", "sux": "Sumerian", "de": "German", "it": "Italian",
    "el": "Greek", "he": "Hebrew", "pt": "Portuguese", "zh": "Chinese", "fr": "French", "es": "Spanish",
    "xh": "isiXhosa", "ga": "Irish",
}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------- helpers


def _origins(s) -> dict[str, tuple[str, str | None]]:
    """source id -> (people | model | ours, the teacher model where one is named). The catalogue's provenance notes
    (library_sources.CATALOG_PROVENANCE) are the better witness; the register's origin_kind is the fall-back."""
    from nothingup.corpus import library_sources

    out: dict[str, tuple[str, str | None]] = {}
    for sid, kind, teacher in s.execute(
        text("select id, origin_kind, teacher_model_id from library.sources")
    ):
        note = library_sources.CATALOG_PROVENANCE.get(
            sid
        ) or library_sources.CATALOG_PROVENANCE.get(re.sub(r"-c\d+$", "", sid))
        if note:
            kind, teacher = note.get("origin_kind", kind), note.get("teacher_model_id", teacher)
        out[sid] = (
            {
                "distillation": "model",
                "teaching": "model",
                "internal": "ours",
                "derived": "ours",
            }.get(kind or "", "people"),
            teacher,
        )
    return out


def _tree_rows(s) -> tuple[list[dict], list[dict], list[dict]]:
    wings = [
        dict(r)
        for r in s.execute(
            text("select key, name, about, ordinal from library.wings order by ordinal")
        ).mappings()
    ]
    rooms = [
        dict(r)
        for r in s.execute(
            text(
                "select key, wing_key, name, about, ordinal from library.rooms order by wing_key, ordinal"
            )
        ).mappings()
    ]
    cases = [
        dict(r)
        for r in s.execute(
            text(
                "select key, room_key, name, about, ordinal from library.bookcases order by room_key, ordinal"
            )
        ).mappings()
    ]
    return wings, rooms, cases


def _csv(v) -> list[str]:
    return [x.strip() for x in str(v or "").split(",") if x.strip()]


def _filters(q: dict) -> dict:
    """The filters of a request, checked: licence and by and land are lists of the values above; years are ints."""
    out: dict = {
        "licence": _csv(q.get("licence")),
        "by": _csv(q.get("by")),
        "land": _csv(q.get("land")),
        "language": _csv(q.get("language")),
        "source": _csv(q.get("source")),
        "q": (q.get("q") or "").strip(),
    }
    for k, allowed in (("licence", LICENCE_GROUPS), ("by", BY_LABELS), ("land", LAND_LABELS)):
        bad = [v for v in out[k] if v not in allowed]
        if bad:
            raise ValueError(f"{k}: {', '.join(bad)} is not one of {', '.join(allowed)}")
    bad = [v for v in out["language"] if not re.fullmatch(r"[a-z]{2,3}", v)]
    if bad:
        raise ValueError(f"language: {', '.join(bad)} is not a language code")
    for k in ("year_min", "year_max"):
        v = q.get(k)
        out[k] = int(v) if v not in (None, "") else None
    return out


# the part of a book's query that is the same for the page and its counts
_FROM = (
    "from library.documents d join library.licences l on l.id = d.licence_id "
    "left join library.document_metadata m on m.document_id = d.id "
    "where d.id in (select x.document_id from library.document_bookcases x where x.bookcase_key = any(:keys))"
)


def _land(source: str, nation: str | None) -> str:
    """A document's land: Australia where the register says so of the document, else its source's land."""
    if (nation or "").lower() in ("au", "australia"):
        return "australia"
    return SOURCE_LAND.get(source, "unrecorded")


def _scope(
    s, wing: str, room: str | None, bookcase: str | None
) -> tuple[dict, dict | None, dict | None, str, dict]:
    """The wing, room and bookcase asked for (rows), and the condition on library.bookcase_books that puts a row in
    scope: a bookcase's rows, a room's first row of each document, or a wing's. A name not in the tree is NotFound."""
    wings, rooms, cases = _tree_rows(s)
    w = next((x for x in wings if x["key"] == wing), None)
    if w is None:
        raise NotFound(f"no wing {wing!r}; the wings are {', '.join(x['key'] for x in wings)}")
    r = c = None
    if room:
        r = next((x for x in rooms if x["key"] == f"{wing}/{room}"), None)
        if r is None:
            have = ", ".join(x["key"].split("/")[1] for x in rooms if x["wing_key"] == wing)
            raise NotFound(f"no room {room!r} in {wing}; its rooms are {have}")
    if bookcase:
        if not r:
            raise ValueError("a bookcase is asked for with its room")
        c = next((x for x in cases if x["key"] == f"{wing}/{room}/{bookcase}"), None)
        if c is None:
            raise NotFound(f"no bookcase {bookcase!r} in {wing}/{room}")
    if c:
        return w, r, c, "v.bookcase_key = :scope", {"scope": c["key"]}
    if r:
        return w, r, c, "v.room_key = :scope and v.first_in_room", {"scope": r["key"]}
    return w, r, c, "v.wing_key = :scope and v.first_in_wing", {"scope": w["key"]}


def _where(f: dict) -> tuple[str, dict]:
    """The filters that act in SQL: the search words and the years. (Licence, who wrote it and land are the counted
    dimensions, applied to the counts and then to the page.)"""
    sql, p = "", {}
    if f["q"]:
        sql += " and (v.title ilike :like or v.author ilike :like)"
        p["like"] = "%" + f["q"].replace("%", r"\%").replace("_", r"\_") + "%"
    if f["year_min"] is not None:
        sql += " and v.published_year >= :ymin"
        p["ymin"] = f["year_min"]
    if f["year_max"] is not None:
        sql += " and v.published_year <= :ymax"
        p["ymax"] = f["year_max"]
    return sql, p


def _grouped(s, scope: str, sp: dict, f: dict, origins: dict) -> list[dict]:
    """The scope's documents counted by source, licence group and land, after the search words and years: a few hundred
    rows, from which every facet and the total are made."""
    where, params = _where(f)
    rows = (
        s.execute(
            text(
                "select v.source, v.posture, v.language, (lower(v.nation) in ('au', 'australia')) as au, count(*) n, "
                "coalesce(sum(v.chars), 0) chars, count(v.published_year) dated, count(*) filter (where v.is_volume) volumes "
                f"from library.bookcase_books v where {scope}{where} group by 1, 2, 3, 4"
            ),
            {**sp, **params},
        )
        .mappings()
        .all()
    )
    return [
        {
            "source": r["source"],
            "licence": POSTURE_TO_GROUP.get(r["posture"], "unrecorded"),
            "land": "australia" if r["au"] else SOURCE_LAND.get(r["source"], "unrecorded"),
            "language": r["language"] or "",
            "by": origins.get(r["source"], ("people", None))[0],
            "documents": r["n"],
            "chars": int(r["chars"]),
            "dated": r["dated"],
            "volumes": r["volumes"],
        }
        for r in rows
    ]


def _language_labels(grouped: list[dict], f: dict) -> dict[str, str]:
    """The languages the scope holds, the most books first (plus any the request already chose)."""
    held: dict[str, int] = {}
    for g in grouped:
        held[g["language"]] = held.get(g["language"], 0) + g["documents"]
    for v in f["language"]:
        held.setdefault(v, 0)
    return {
        k: LANGUAGE_LABELS.get(k, k.upper() or "Not recorded")
        for k, _ in sorted(held.items(), key=lambda x: -x[1])
    }


def _facets(grouped: list[dict], f: dict, source_labels: dict[str, str] | None = None) -> dict:
    """Each facet's counts, ignoring its own filter (so choosing "free" still shows what "credit" would add) but
    honouring the others."""

    def keep(g: dict, skip: str) -> bool:
        return all(
            not f[k] or g[k] in f[k] for k in ("licence", "by", "land", "language", "source") if k != skip
        )

    def count(dim: str, labels: dict) -> list[dict]:
        tally: dict[str, list[int]] = {}
        for g in grouped:
            if keep(g, dim):
                t = tally.setdefault(g[dim], [0, 0])
                t[0] += g["documents"]
                t[1] += g["chars"]
        return [
            {
                "value": k,
                "label": v if isinstance(v, str) else v[1],
                "documents": tally.get(k, [0, 0])[0],
                "chars": tally.get(k, [0, 0])[1],
                "on": k in f[dim],
            }
            for k, v in labels.items()
        ]

    chosen = [g for g in grouped if keep(g, "")]
    # only the sources this scope (or the request) knows about: the library holds hundreds, and a room's sidebar is
    # not the place to list every source in it. Names come from library.sources; a key with no row stays its key.
    source_keys = {g["source"] for g in grouped} | set(f["source"])
    labels = {k: (source_labels or {}).get(k, k) for k in source_keys}
    return {
        "licence": count("licence", LICENCE_GROUPS),
        "by": count("by", BY_LABELS),
        "land": count("land", LAND_LABELS),
        "language": count("language", _language_labels(grouped, f)),
        "source": count("source", labels),
        "year": {
            "dated": sum(g["dated"] for g in chosen),
            "documents": sum(g["documents"] for g in chosen),
            "min": f["year_min"],
            "max": f["year_max"],
            "note": "the year a book was published is recorded for only some books; a year filter keeps those",
        },
        "documents": sum(g["documents"] for g in chosen),
        "chars": sum(g["chars"] for g in chosen),
        "volumes": sum(g["volumes"] for g in chosen),
    }


# ------------------------------------------------------------------------------------------------------------ the tree


def _unsorted_from_totals(
    s,
    doc_by_source: dict[str, tuple[int, int]],
    placed_by_source: dict[str, tuple[int, int]],
) -> list[dict]:
    """Every source that still has documents not placed in any bookcase, computed from per-source totals minus
    primary-placed totals (avoids an 890k-row anti-join on cold starts)."""
    from nothingup.corpus import library_tree

    unplaced = [
        (src, tot_n - placed_by_source.get(src, (0, 0))[0], tot_c - placed_by_source.get(src, (0, 0))[1])
        for src, (tot_n, tot_c) in doc_by_source.items()
        if tot_n > placed_by_source.get(src, (0, 0))[0]
    ]
    if not unplaced:
        return []
    names = {
        r["id"]: r["name"]
        for r in s.execute(
            text("select id, name from library.sources where id = any(:keys)"),
            {"keys": [u[0] for u in unplaced]},
        ).mappings()
    }
    unplaced.sort(key=lambda x: (-x[2], -x[1], x[0]))
    return [
        {
            "key": src,
            "name": names.get(src) or src,
            "reason": library_tree.AWAITING.get(src, "waiting for a room rule or classifier pass"),
            "documents": n,
            "chars": int(c),
        }
        for src, n, c in unplaced
    ]


def tree() -> dict:
    """Every wing with its rooms and what each holds: documents, characters, and the licence mix. A document in two
    bookcases of one room is counted once there; one in two rooms is counted in each."""
    from nothingup.viable import store

    def _blank() -> dict[str, int]:
        return {
            "n": 0,
            "chars": 0,
            **{g: 0 for g in LICENCE_GROUPS},
            **{f"chars_{g}": 0 for g in LICENCE_GROUPS},
        }

    def _add(bucket: dict[str, int], n: int, chars: int, group: str) -> None:
        bucket["n"] += n
        bucket["chars"] += chars
        bucket[group] += n
        bucket[f"chars_{group}"] += chars

    def _licence_metrics(h: dict[str, int] | None) -> dict[str, object]:
        lic_docs = {g: (h[g] if h else 0) for g in LICENCE_GROUPS}
        lic_chars = {g: int(h[f"chars_{g}"]) if h else 0 for g in LICENCE_GROUPS}
        total_c = int(h["chars"]) if h else 0
        comm_c = lic_chars["free"] + lic_chars["credit"]
        res_c = comm_c + lic_chars["noncommercial"]
        return {
            "licence": lic_docs,
            "licence_chars": lic_chars,
            "commercial_chars": comm_c,
            "research_chars": res_c,
            "tokens": total_c // 4,
            "commercial_tokens": comm_c // 4,
            "research_tokens": res_c // 4,
        }

    with store.session() as s:
        wings, rooms, cases = _tree_rows(s)
        # Single scan of library.bookcase_books computes wing, room, bookcase, and primary-placed counts together.
        agg_rows = s.execute(
            text(
                "select v.wing_key, v.room_key, v.bookcase_key, v.posture, "
                "v.first_in_wing, v.first_in_room, v.is_primary, v.source, "
                "count(*) as n, coalesce(sum(v.chars), 0) as chars "
                "from library.bookcase_books v "
                "group by 1, 2, 3, 4, 5, 6, 7, 8"
            )
        ).mappings().all()
        doc_rows = s.execute(
            text(
                "select source, count(*) as n, coalesce(sum(chars), 0) as chars "
                "from library.documents "
                "where coalesce(set, '') <> 'repacked-legacy' "
                "and title not like '%olmocr_science_pdfs-adult_content%' "
                "group by 1"
            )
        ).mappings().all()

        by_wing: dict[str, dict[str, int]] = {}
        by_room: dict[str, dict[str, int]] = {}
        by_case: dict[str, dict[str, int]] = {}
        placed_by_source: dict[str, list[int]] = {}
        placed = 0
        for r in agg_rows:
            n = int(r["n"])
            chars = int(r["chars"])
            g = POSTURE_TO_GROUP.get(r["posture"], "unrecorded")
            _add(by_case.setdefault(r["bookcase_key"], _blank()), n, chars, g)
            if r["first_in_room"]:
                _add(by_room.setdefault(r["room_key"], _blank()), n, chars, g)
            if r["first_in_wing"]:
                _add(by_wing.setdefault(r["wing_key"], _blank()), n, chars, g)
            if r["is_primary"]:
                placed += n
                ps = placed_by_source.setdefault(r["source"], [0, 0])
                ps[0] += n
                ps[1] += chars

        doc_by_source = {r["source"]: (int(r["n"]), int(r["chars"])) for r in doc_rows}
        total = sum(v[0] for v in doc_by_source.values())
        unsorted_sources = _unsorted_from_totals(
            s,
            doc_by_source,
            {k: (v[0], v[1]) for k, v in placed_by_source.items()},
        )
    out = []
    for w in wings:
        rs = []
        for r in (x for x in rooms if x["wing_key"] == w["key"]):
            h = by_room.get(r["key"])
            rs.append(
                {
                    "key": r["key"].split("/", 1)[1],
                    "name": r["name"],
                    "about": r["about"],
                    "documents": h["n"] if h else 0,
                    "chars": int(h["chars"]) if h else 0,
                    **_licence_metrics(h),
                    "bookcases": [
                        {
                            "key": c["key"].split("/", 2)[2],
                            "name": c["name"],
                            "documents": by_case[c["key"]]["n"] if c["key"] in by_case else 0,
                            "chars": int(by_case[c["key"]]["chars"]) if c["key"] in by_case else 0,
                            **_licence_metrics(by_case.get(c["key"])),
                        }
                        for c in cases
                        if c["room_key"] == r["key"]
                    ],
                }
            )
        h = by_wing.get(w["key"])
        out.append(
            {
                "key": w["key"],
                "name": w["name"],
                "about": w["about"],
                "rooms": rs,
                "documents": h["n"] if h else 0,
                "chars": int(h["chars"]) if h else 0,
                **_licence_metrics(h),
            }
        )
    return {
        "wings": out,
        "library": {
            "documents": total,
            "placed_documents": placed,
            "awaiting_documents": total - placed,
        },
        "licence_labels": {k: v[1] for k, v in LICENCE_GROUPS.items()},
        "unsorted": unsorted_sources,
    }


# ------------------------------------------------------------------------------------------------------------ a room


def room(wing: str, room_key: str, q: dict | None = None) -> dict:
    """One room: its bookcases, the sources its books come from, and the filters' counts. `q` carries the filters of
    the request (the counts then show what each choice would leave)."""
    from nothingup.viable import store

    f = _filters(q or {})
    with store.session() as s:
        w, r, _, scope, sp = _scope(s, wing, room_key, None)
        _, _, cases = _tree_rows(s)
        origins = _origins(s)
        grouped = _grouped(s, scope, sp, f, origins)
        sources = (
            s.execute(
                text(
                    "select v.source, src.name, src.publisher, count(*) n, coalesce(sum(v.chars), 0) chars "
                    "from library.bookcase_books v join library.sources src on src.id = v.source "
                    f"where {scope} group by 1, 2, 3 order by 5 desc limit 60"
                ),
                sp,
            )
            .mappings()
            .all()
        )
        per_case = {
            x["bookcase_key"]: x
            for x in s.execute(
                text(
                    "select v.bookcase_key, count(*) n, coalesce(sum(v.chars), 0) chars "
                    "from library.bookcase_books v where v.room_key = :room group by 1"
                ),
                {"room": r["key"]},
            ).mappings()
        }
    return {
        "wing": {"key": w["key"], "name": w["name"], "about": w["about"]},
        "room": {"key": room_key, "name": r["name"], "about": r["about"]},
        "bookcases": [
            {
                "key": c["key"].split("/", 2)[2],
                "name": c["name"],
                "documents": per_case[c["key"]]["n"] if c["key"] in per_case else 0,
                "chars": int(per_case[c["key"]]["chars"]) if c["key"] in per_case else 0,
                # the general shelf is not one of a room's shelves: it is the room's whole stock (the source-level
                # home every book from a book source lands on), and the room's shelves are drawn from it (12 December)
                "staging": c["key"].endswith("/general-shelf"),
            }
            for c in cases
            if c["room_key"] == r["key"]
        ],
        "sources": [
            {
                "key": x["source"],
                "name": x["name"] or x["source"],
                "publisher": x["publisher"],
                "documents": x["n"],
                "chars": int(x["chars"]),
                "by": origins.get(x["source"], ("people", None))[0],
            }
            for x in sources
        ],
        "facets": _facets(grouped, f, {x["source"]: x["name"] or x["source"] for x in sources}),
    }


# ---------------------------------------------------------------------------------------------------------- the books


def books(
    wing: str, room_key: str | None = None, bookcase: str | None = None, q: dict | None = None
) -> dict:
    """A page of the books in a wing, a room or a bookcase, with the request's filters applied. `q` carries: licence,
    by, land (comma-separated values), year_min, year_max, q (words in the title or author), sort (title, author,
    published, source, size), order (asc, desc), offset and limit (at most 200). A book's `read` and `kindle` say whether
    the reader may open it and whether a Kindle copy may be given, as the register's licence says."""
    from nothingup.viable import store

    q = q or {}
    f = _filters(q)
    sort = (q.get("sort") or "title").strip() or "title"
    if sort not in SORTS:
        raise ValueError(f"sort: {sort} is not one of {', '.join(SORTS)}")
    order = "desc" if (q.get("order") or "").lower() == "desc" else "asc"
    offset = max(0, int(q.get("offset") or 0))
    limit = min(LIMIT_MAX, max(1, int(q.get("limit") or 50)))
    with store.session() as s:
        _, r, _, scope, sp = _scope(s, wing, room_key, bookcase)
        origins = _origins(s)
        grouped = _grouped(s, scope, sp, f, origins)
        source_labels = {
            r["id"]: r["name"] or r["id"]
            for r in s.execute(text("select id, name from library.sources")).mappings()
        }
        facets = _facets(grouped, f, source_labels)
        where, params = _where(f)
        if f["licence"]:
            where += " and v.posture = any(:postures)"
            params["postures"] = [LICENCE_GROUPS[v][0] for v in f["licence"]]
        if f["land"]:
            where += (
                " and (case when lower(v.nation) in ('au', 'australia') then 'australia' "
                "else coalesce(cast(:landmap as jsonb) ->> v.source, 'unrecorded') end) = any(:lands)"
            )
            params["lands"] = f["land"]
            params["landmap"] = json.dumps(SOURCE_LAND)
        if f["language"]:
            where += " and v.language = any(:languages)"
            params["languages"] = f["language"]
        if f["by"]:
            where += " and v.source = any(:by_sources)"
            params["by_sources"] = [sid for sid, (k, _) in origins.items() if k in f["by"]]
        if f["source"]:
            where += " and v.source = any(:sources)"
            params["sources"] = f["source"]
        # a book's bookcases within the scope's room (or wing): where else it sits in what is being looked at
        within = "y.room_key = v.room_key" if r else "y.wing_key = v.wing_key"
        rows = (
            s.execute(
                text(
                    "select v.id, v.title, v.author, v.source, v.chars, v.posture, v.reader_label, v.readable_on_site read, "
                    "v.kindle_redistributable kindle, v.published_year, v.nation, v.language, v.is_volume, src.name source_name, "
                    "(select array_agg(y.bookcase_key order by y.is_primary desc, y.bookcase_key) "
                    f" from library.bookcase_books y where y.id = v.id and {within}) bookcases "
                    "from library.bookcase_books v join library.sources src on src.id = v.source "
                    f"where {scope}{where} order by {SORTS[sort]} {order} nulls last, v.id limit :limit offset :offset"
                ),
                {**sp, "limit": limit, "offset": offset, **params},
            )
            .mappings()
            .all()
        )
    return {
        "total": facets["documents"],
        "offset": offset,
        "limit": limit,
        "sort": sort,
        "order": order,
        "books": [
            {
                "id": r2["id"],
                "title": r2["title"],
                "author": r2["author"] or "",
                "source": r2["source"],
                "source_name": r2["source_name"] or r2["source"],
                "chars": r2["chars"],
                "year": r2["published_year"],
                "licence": r2["reader_label"],
                "licence_group": POSTURE_TO_GROUP.get(r2["posture"], "unrecorded"),
                "by": origins.get(r2["source"], ("people", None))[0],
                "teacher": origins.get(r2["source"], ("people", None))[1],
                "land": _land(r2["source"], r2["nation"]),
                "language": r2["language"] or "",
                "language_label": LANGUAGE_LABELS.get(
                    r2["language"] or "", (r2["language"] or "").upper()
                ),
                "read": bool(r2["read"]),
                "kindle": bool(r2["kindle"]),
                "volume": bool(r2["is_volume"]),
                "bookcases": [k.split("/", 2)[2] for k in (r2["bookcases"] or [])],
            }
            for r2 in rows
        ],
        "facets": facets,
    }


# ------------------------------------------------------------------------------------------- search, across every wing

SEARCH_LIMIT_MAX = 100
SEARCH_CAP = 1000  # the matches read and ranked for one search; past this the reader is better served by another word
SEARCH_TITLE_CAP = 200  # of which, the titles that begin with the search, read first so that a common word finds them
SEARCH_CHARS_MAX = 200
SEARCH_WORDS_MAX = 8
SEARCH_TIMEOUT_MS = 5000

# What a search reads: the expressions of the indexes bookcase_books_search and bookcase_books_title (migration
# i9e0f1a2b3c4). Postgres uses an index only while the two are the same. The space in front lets "% word" find a word at
# the start of a title too.
SEARCH_TEXT = "' ' || coalesce(v.title, '') || ' ' || coalesce(v.author, '')"
SEARCH_TITLE = "lower(left(v.title, 100)) collate \"C\""


class SearchTimeout(RuntimeError):
    """A search was stopped at SEARCH_TIMEOUT_MS, so that one search cannot hold the store."""


def _like(s: str) -> str:
    """`s` with LIKE's own signs made ordinary."""
    return s.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def _search_patterns(q: str) -> list[str]:
    """One LIKE pattern a word. A word is found anywhere in the text, except that one with no run of three letters or
    digits (which gives the trigram index nothing to look up) is found where a word begins."""
    out = []
    for word in dict.fromkeys(q.lower().split()):
        runs = re.findall(r"[^\W_]+", word)
        if runs:
            whole = max(map(len, runs)) >= 3
            out.append(f"%{_like(word)}%" if whole else f"% {_like(word)}%")
    return out


def search(q: str, limit: int = 50, offset: int = 0) -> dict:
    """The books in every wing whose title or author holds each word of `q`, a book once, at its primary room.

    A title that is the search comes first, then titles that begin with it, then the rest by title. At most SEARCH_CAP
    matches are read: `total` is exact below that, and `total_capped` says when there are more than it counts. There are
    no filter counts here; they need every match read, which is what makes a wing's search in `books()` slow."""
    from sqlalchemy.exc import OperationalError

    from nothingup.viable import store

    phrase = " ".join((q or "").split())
    if len(phrase) > SEARCH_CHARS_MAX:
        raise ValueError(f"q: at most {SEARCH_CHARS_MAX} characters")
    patterns = _search_patterns(phrase)
    if not patterns:
        raise ValueError("q: give at least one letter or number to search for")
    if len(patterns) > SEARCH_WORDS_MAX:
        raise ValueError(f"q: at most {SEARCH_WORDS_MAX} different words")
    limit = min(SEARCH_LIMIT_MAX, max(1, int(limit)))
    offset = max(0, int(offset))

    # in this order a title that is the whole search is the first to begin with it, so the cap never leaves it out
    begins = (
        f"select v.id from library.bookcase_books v where v.is_primary and {SEARCH_TITLE} like :begins "
        f"order by {SEARCH_TITLE} limit :title_cap"
    )
    columns = "v.id, v.title, v.author, v.source, v.posture, v.reader_label, v.readable_on_site, v.wing_key, v.room_key"
    match = " and ".join(f"({SEARCH_TEXT}) ilike :w{i}" for i in range(len(patterns)))
    params = {f"w{i}": p for i, p in enumerate(patterns)}
    sql = (
        f"with begins as materialized (select {columns} from library.bookcase_books v "
        " where v.is_primary and v.id = any(:ids)), "
        f"holds as materialized (select {columns} from library.bookcase_books v "
        f" where v.is_primary and {match} limit :cap + 1), "
        "found as materialized (select * from begins union select * from holds), "
        "page as (select f.*, case when lower(f.title) = lower(:phrase) then 0 when f.title ilike :title then 1 else 2 end rank "
        " from found f order by rank, f.title nulls last, f.id limit :limit offset :offset) "
        "select c.total, c.held, p.*, src.name source_name, w.name wing_name, r.name room_name "
        "from (select (select count(*) from found) total, (select count(*) from holds) held) c "
        "left join page p on true "
        "left join library.sources src on src.id = p.source "
        "left join library.wings w on w.key = p.wing_key "
        "left join library.rooms r on r.key = p.room_key "
        "order by p.rank, p.title nulls last, p.id"
    )
    with store.session() as s:
        for setting in (
            f"statement_timeout = {SEARCH_TIMEOUT_MS}",
            "enable_seqscan = off",
            "max_parallel_workers_per_gather = 0",
            "plan_cache_mode = force_custom_plan",
            "jit = off",
        ):
            s.execute(text(f"set local {setting}"))
        try:
            ids = list(
                s.execute(
                    text(begins),
                    {"begins": f"{_like(phrase[:100].lower())}%", "title_cap": SEARCH_TITLE_CAP},
                ).scalars()
            )
            # From here the plan is held to the trigram index, read in the table's own order. Left to itself Postgres may
            # walk the whole table for a word it takes to be common, and an order that changed between two pages would
            # repeat or lose a book.
            s.execute(text("set local enable_indexscan = off"))
            rows = (
                s.execute(
                    text(sql),
                    {
                        **params,
                        "ids": ids,
                        "title": f"{_like(phrase)}%",
                        "phrase": phrase,
                        "cap": SEARCH_CAP,
                        "limit": limit,
                        "offset": offset,
                    },
                )
                .mappings()
                .all()
            )
        except OperationalError as exc:
            if getattr(exc.orig, "sqlstate", None) == "57014":  # query_canceled: the timeout above
                raise SearchTimeout("the search took too long; try a longer or rarer word") from exc
            raise
    return {
        "q": phrase,
        "total": rows[0]["total"],
        "total_capped": rows[0]["held"] > SEARCH_CAP,
        "offset": offset,
        "limit": limit,
        "books": [
            {
                "id": b["id"],
                "title": b["title"] or "",
                "author": b["author"] or "",
                "source": b["source"],
                "source_name": b["source_name"] or b["source"],
                "licence": b["reader_label"],
                "licence_group": POSTURE_TO_GROUP.get(b["posture"], "unrecorded"),
                "read": bool(b["readable_on_site"]),
                "wing": {"key": b["wing_key"], "name": b["wing_name"]},
                "room": {"key": b["room_key"].split("/", 1)[1], "name": b["room_name"]},
            }
            for b in rows
            if b["id"] is not None
        ],
    }
