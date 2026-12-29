"""Library content eligibility by model deployment class, Postgres licence group, and vertical focus packs.

Evaluates what content from the Library (`library.documents` + `library.licences` + `library.licence_groups`,
paired with `ships/library/library-v1.json` and the vertical packs in `nothingup.corpus.sources.verticals`) a build
may draw on once the builder chooses:
  1. Deployment class (`edge` 70M, `mobile` 500M, `on-premise` 1B, `cloud` >1B)
  2. Licence group (`commercial` vs `research`)
  3. Industry vertical focus (`robotics`, `agriculture`, `mining`, `health`, `other`)
"""

from __future__ import annotations

import time
from typing import Any

from nothingup.corpus import corpus_digest, library_doc
from nothingup.corpus import licences as lic_mod
from nothingup.corpus.sources import verticals as vert_mod
from nothingup.kernel import protocols as _protocols

_DB_COUNTS_TTL = 60.0
_DB_COUNTS_CACHE: dict[str, tuple[float, tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], int, int, bool]]] = {}


def invalidate_cache() -> None:
    """Clear in-memory Postgres document/licence caches after new shelves are gathered."""
    _DB_COUNTS_CACHE.clear()
    lic_mod.invalidate_group_cache()

MODEL_CLASSES: dict[str, dict[str, Any]] = {
    "edge": {
        "id": "edge",
        "label": "Edge",
        "target_size": "100m",
        "size_badge": "100M",
        "range": "≤ 120M",
        "library_size": "100m",
        "ship_class_id": "ned-kelly-100m",
        "about": "Embedded boards, drones, edge controllers and local appliances running in tight memory and power envelopes.",
    },
    "mobile": {
        "id": "mobile",
        "label": "Mobile Device",
        "target_size": "500m",
        "size_badge": "500M",
        "range": "80M – 500M",  # widened 10 December (decision 606)
        # Fred Emery is the 500m since 10 December (decision 605) and reads the Library's `0.5B` aims
        "library_size": "0.5B",
        "ship_class_id": "fred-emery",
        "about": "Phones, tablets and laptops running privately on-device with no network dependency.",
    },
    "on-premise": {
        "id": "on-premise",
        "label": "On-premise",
        "target_size": "1b",
        "size_badge": "1B",
        "range": "500M – 1.2B",
        "library_size": "0.5B",
        "ship_class_id": "on-premise-1b",
        "about": "A workstation or private office server kept wholly inside your own walls.",
    },
    "cloud": {
        "id": "cloud",
        "label": "Cloud",
        "target_size": "3b",
        "size_badge": "> 1B",
        "range": "> 1.2B",
        "library_size": "0.5B",
        "ship_class_id": "cloud-3b",
        "about": "Dedicated cloud GPUs above a billion parameters for deeper multi-step reasoning and tool chains.",
    },
}

VERTICALS: dict[str, dict[str, Any]] = {
    "robotics": {
        "id": "robotics",
        "label": "Robotics",
        "badge": "ROS 2 · PX4 · MAVLink · RTOS",
        "about": "ROS 2 docs & interfaces, PX4 Autopilot, MAVLink schemas, ArduPilot Wiki, Gazebo/MuJoCo, Zephyr RTOS & cs.RO papers.",
    },
    "agriculture": {
        "id": "agriculture",
        "label": "Agriculture",
        "badge": "USDA · ABARES · FAO · Agronomy",
        "about": "USDA/NRCS soil & irrigation manuals, ABARES, Business Qld, FAO, APVMA PubCRIS & open-access agronomy/livestock papers.",
    },
    "mining": {
        "id": "mining",
        "label": "Mining",
        "badge": "USGS · USBM · Geoscience AU · OMF",
        "about": "USGS ore deposit models, USBM metallurgy/comminution/flotation/ventilation, Geoscience Australia & OpenMiningFormat.",
    },
    "health": {
        "id": "health",
        "label": "Health",
        "badge": "openFDA · MedlinePlus · FHIR · PMC",
        "about": "openFDA drug labels, NLM MedlinePlus, HL7 FHIR R4 schemas, Medical Sciences SE & PMC clinical medicine (zero ND).",
    },
    "other": {
        "id": "other",
        "label": "Other",
        "badge": "General Core",
        "about": "General-purpose English, plain STEM knowledge, Stack-Edu systems code (Python/JS/C/C++/Rust/SQL) & inline tool calling.",
    },
}

LICENCE_MODES: dict[str, dict[str, Any]] = {
    "commercial": {
        "id": "commercial",
        "label": "Commercial",
        "badge": "Commercial-permissive",
        "summary": "Products, customer-facing apps and commercial deployments.",
        "detail": (
            "Includes every commercial-permissive licence in library.licences (Public Domain, CC0, MIT, Apache-2.0, "
            "BSD, PSF, CC BY, CC BY-SA, ODC-By and W3C). Holds back Non-Commercial shelves such as Parliament "
            "Hansard and Nothing Up's CC BY-NC 4.0 synthetic corpora."
        ),
        "allowed_postures": ("commercial_clean", "commercial_attributed"),
        "base_policy": {
            "can_finetune_nothing_up_base": True,
            "requires_approval": False,
            "licence": "Apache-2.0",
            "note": (
                "Commercially cleared Nothing Up flagship models (including Ned Kelly 100M) are released under "
                "Apache-2.0 with zero ShareAlike or NC duties. Non-commercial Library shelves remain under "
                "CC BY-NC 4.0 and are excluded from commercial-clean builds."
            ),
        },
    },
    "commercial_clean": {
        "id": "commercial_clean",
        "label": "Commercial Clean",
        "badge": "Apache-2.0 / PD / CC0 (no ShareAlike)",
        "summary": "Strict commercial-clean subset excluding ShareAlike, attribution-only copyleft, and NC shelves.",
        "detail": (
            "Includes only commercial_clean licences in library.licences (Public Domain, CC0, MIT, Apache-2.0, "
            "BSD, PSF and first-party text). Excludes ShareAlike licences (CC BY-SA, CDLA-Sharing-1.0) and all "
            "Non-Commercial or unprovenanced corpora."
        ),
        "allowed_postures": ("commercial_clean",),
        "base_policy": {
            "can_finetune_nothing_up_base": True,
            "requires_approval": False,
            "licence": "Apache-2.0",
            "note": (
                "Commercially cleared Nothing Up flagship models (including Ned Kelly 100M) are released under "
                "Apache-2.0. Non-commercial Library shelves are governed separately under CC BY-NC 4.0."
            ),
        },
    },
    "research": {
        "id": "research",
        "label": "Research",
        "badge": "CC BY-NC 4.0 · Non-commercial",
        "summary": "Academic study, open benchmarks, classroom learning and non-commercial exploration.",
        "detail": (
            "Unlocks all provenanced licences in library.licences — every commercial-permissive licence plus "
            "CC BY-NC research corpora, Commonwealth Hansard, ICE-Australia and Nothing Up's synthetic lessons."
        ),
        "allowed_postures": ("commercial_clean", "commercial_attributed", "non_commercial"),
        "base_policy": {
            "can_finetune_nothing_up_base": True,
            "requires_approval": False,
            "licence": "CC BY-NC 4.0",
            "note": (
                "Non-commercial Library shelves and research-only checkpoints are open for non-commercial "
                "research or educational use with attribution under CC BY-NC 4.0; commercially cleared flagship "
                "models (including Ned Kelly 100M) are released under Apache-2.0."
            ),
        },
    },
}

_POSTURE_RANK: dict[str, int] = {
    "commercial_clean": 0,
    "commercial_attributed": 1,
    "non_commercial": 2,
    "unprovenanced": 3,
}


def source_licence(source_key: str) -> tuple[str, str, str]:
    """Return `(licence_id, posture, short_label)` for a Library source key from `nothingup.corpus.licences`."""
    raw_rights = corpus_digest.RIGHTS_BY_SOURCE.get(source_key) or ""
    lid = lic_mod.normalise_licence_id(raw_rights, source_key)
    lic = lic_mod.LICENCES_BY_ID.get(lid) or lic_mod.LICENCES_BY_ID["unprovenanced"]
    return (lic.id, lic.posture, lic.short_label)


def normalise_model_class(raw: str | None) -> str:
    key = str(raw or "edge").strip().lower()
    aliases = {
        "robotics": "edge",
        "100m": "edge",
        "xsmall": "edge",
        "ned-kelly-100m": "edge",
        "ned-100m": "edge",
        "300m": "mobile",
        "mobile-device": "mobile",
        "fred-emery": "mobile",
        "emery-300m": "mobile",
        "emery-500m": "mobile",
        "500m": "mobile",
        "1b": "on-premise",
        "small": "on-premise",
        "on_premise": "on-premise",
        "onpremise": "on-premise",
        "on-premise-1b": "on-premise",
        "3b": "cloud",
        "medium": "cloud",
        "large": "cloud",
        "cloud-3b": "cloud",
        ">1b": "cloud",
    }
    resolved = aliases.get(key, key)
    if resolved not in MODEL_CLASSES:
        raise ValueError(f"unknown model_class {raw!r}; choose from {', '.join(MODEL_CLASSES)}")
    return resolved


def normalise_licence(raw: str | None) -> str:
    key = str(raw or "research").strip().lower()
    aliases = {
        "commercial-clean": "commercial_clean",
        "commercial_attributed": "commercial",
        "non_commercial": "research",
        "non-commercial": "research",
        "nc": "research",
    }
    resolved = aliases.get(key, key)
    if resolved not in LICENCE_MODES:
        raise ValueError(f"unknown licence {raw!r}; choose from {', '.join(LICENCE_MODES)}")
    return resolved


def normalise_verticals(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if not raw:
        return []
    items = [x.strip().lower() for x in raw.split(",")] if isinstance(raw, str) else [str(x).strip().lower() for x in raw]
    cleaned = [x for x in items if x]
    unknown = [x for x in cleaned if x not in VERTICALS]
    if unknown:
        raise ValueError(f"unknown vertical(s) {', '.join(unknown)}; choose from {', '.join(VERTICALS)}")
    return [v for v in VERTICALS if v in set(cleaned)]


def _collection_tokens(col: dict[str, Any], lib_size: str) -> int:
    by_size = col.get("by_size") or {}
    for candidate in (lib_size, "70m", "0.5B", "7m", "400k"):
        sel = by_size.get(candidate)
        if isinstance(sel, dict) and sel.get("tokens"):
            return int(sel["tokens"])
    chars = int(col.get("chars") or 0)
    return chars // 4 if chars > 0 else 0


def _db_source_and_wing_counts(group_id: str) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], int, int, bool]:
    """Query live `library.documents` counts by wing and by source from Postgres (60s TTL cache)."""
    now = time.monotonic()
    hit = _DB_COUNTS_CACHE.get(group_id)
    if hit is not None and (now - hit[0]) < _DB_COUNTS_TTL:
        return hit[1]
    try:
        from sqlalchemy import text

        store = _protocols.get_hook("store_mod")()
        with store.session() as s:
            rows = (
                s.execute(
                    text(
                        """
                        SELECT COALESCE(d.wing, 'unassigned') AS wing,
                               COALESCE(d.source, '') AS source,
                               COUNT(*) AS total_docs,
                               COUNT(*) FILTER (WHERE gm.licence_id IS NOT NULL) AS eligible_docs,
                               COALESCE(SUM(d.chars), 0) AS total_chars,
                               COALESCE(SUM(d.chars) FILTER (WHERE gm.licence_id IS NOT NULL), 0) AS eligible_chars
                        FROM library.documents d
                        LEFT JOIN library.licence_group_members gm
                          ON gm.licence_id = d.licence_id AND gm.group_id = :gid
                        WHERE NOT d.is_held_out
                        GROUP BY 1, 2
                        """
                    ),
                    {"gid": group_id},
                )
                .mappings()
                .all()
            )
            by_wing: dict[str, dict[str, int]] = {}
            by_source: dict[str, dict[str, int]] = {}
            tot_docs = 0
            elig_docs = 0
            for r in rows:
                td = int(r["total_docs"] or 0)
                ed = int(r["eligible_docs"] or 0)
                tc = int(r["total_chars"] or 0)
                ec = int(r["eligible_chars"] or 0)
                tot_docs += td
                elig_docs += ed
                w = str(r["wing"])
                w_acc = by_wing.setdefault(w, {"total_documents": 0, "eligible_documents": 0, "total_chars": 0, "eligible_chars": 0})
                w_acc["total_documents"] += td
                w_acc["eligible_documents"] += ed
                w_acc["total_chars"] += tc
                w_acc["eligible_chars"] += ec
                src = str(r["source"])
                if src:
                    s_acc = by_source.setdefault(src, {"total_documents": 0, "eligible_documents": 0, "total_chars": 0, "eligible_chars": 0})
                    s_acc["total_documents"] += td
                    s_acc["eligible_documents"] += ed
                    s_acc["total_chars"] += tc
                    s_acc["eligible_chars"] += ec
            res = (by_wing, by_source, tot_docs, elig_docs, True)
            _DB_COUNTS_CACHE[group_id] = (now, res)
            return res
    except Exception:  # noqa: BLE001
        return {}, {}, 0, 0, False


def missing_wings(shares: dict[str, float], licence: str | None = None) -> list[str]:
    """Return any requested wing with weight > 0 that has zero eligible content under `licence`."""
    lic_key = normalise_licence(licence)
    allowed_ids = set(lic_mod.GROUP_MEMBERS_SEED.get(lic_key, ()))
    doc = library_doc.view()
    static_mixable: set[str] = set()
    for w in doc.get("wings") or []:
        w_key = str(w["key"])
        for col in w.get("collections") or []:
            src_map = col.get("sources") or {}
            chars = int(col.get("chars") or 0)
            if (chars > 0 or src_map) and src_map and any(source_licence(str(sk))[0] in allowed_ids for sk in src_map):
                static_mixable.add(w_key)
                break
    needed = [w for w, v in shares.items() if float(v or 0.0) > 0 and w not in static_mixable]
    if not needed:
        return []
    res = evaluate(model_class="edge", licence=lic_key)
    mixable = {w["key"] for w in res["wings"] if w["mixable"]}
    return [w for w in needed if w not in mixable]


def _evaluate_vertical_packs(allowed_ids: set[str], by_source_db: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    from nothingup.corpus.sources import catalog

    cat_by_key = {str(s["key"]): s for s in catalog.SOURCES}
    packs: list[dict[str, Any]] = []
    for v_key, v_info in VERTICALS.items():
        if v_key == "other":
            src_keys: tuple[str, ...] = (
                "kno-stackexchange-tech",
                "stack-edu-python",
                "stack-edu-javascript",
                "stack-edu-c",
                "stack-edu-cpp",
                "stack-edu-rust",
                "stack-edu-shell",
                "stack-edu-sql",
            )
        else:
            src_keys = vert_mod.VERTICAL_SOURCES.get(v_key, ())

        eligible_shelves: list[dict[str, Any]] = []
        excluded_shelves: list[dict[str, Any]] = []
        elig_docs = 0
        elig_tokens = 0
        for skey in src_keys:
            lid, posture, lic_label = source_licence(skey)
            c_entry = cat_by_key.get(skey) or vert_mod.SOURCES.get(skey) or {}
            sname = str(c_entry.get("name") or skey)
            wing = lic_mod.wing_for_source(skey) or "knowledge"
            db_stats = by_source_db.get(skey) or {"total_documents": 0, "eligible_documents": 0, "total_chars": 0, "eligible_chars": 0}
            s_tokens = int(db_stats["eligible_chars"] or db_stats["total_chars"] or 0) // 4
            row = {
                "key": skey,
                "name": sname,
                "wing": wing,
                "licence_id": lid,
                "licence": lic_label,
                "posture": posture,
                "documents": int(db_stats["total_documents"]),
                "tokens": s_tokens,
            }
            if lid in allowed_ids:
                eligible_shelves.append(row)
                elig_docs += int(db_stats["eligible_documents"])
                elig_tokens += s_tokens
            else:
                excluded_shelves.append({**row, "reason": f"{sname} ({lic_label})"})

        packs.append(
            {
                **v_info,
                "eligible_count": len(eligible_shelves),
                "excluded_count": len(excluded_shelves),
                "eligible_documents": elig_docs,
                "eligible_tokens": elig_tokens,
                "eligible_shelves": eligible_shelves,
                "excluded_shelves": excluded_shelves,
            }
        )
    return packs


def evaluate(
    *,
    model_class: str | None = None,
    licence: str | None = None,
    verticals: str | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate Library wings, collections, vertical packs, documents, and Postgres licence group nuances."""
    cls_key = normalise_model_class(model_class)
    lic_key = normalise_licence(licence)
    sel_verticals = normalise_verticals(verticals)
    cls_info = MODEL_CLASSES[cls_key]
    lic_mode = LICENCE_MODES[lic_key]
    lib_size = str(cls_info["library_size"])

    group_row, member_licences, pg_licences = lic_mod.group_licences_from_db_or_seed(lic_key)
    allowed_ids = {str(m["id"]) for m in member_licences}

    _, research_members, _ = lic_mod.group_licences_from_db_or_seed("research")
    excluded_licences = [m for m in research_members if str(m["id"]) not in allowed_ids]

    by_wing_db, by_source_db, total_db_docs, eligible_db_docs, pg_docs = _db_source_and_wing_counts(lic_key)
    vertical_packs = _evaluate_vertical_packs(allowed_ids, by_source_db)
    pack_by_id = {p["id"]: p for p in vertical_packs}

    doc = library_doc.view()
    target_shares = ((doc.get("targets") or {}).get(lib_size) or (doc.get("targets") or {}).get("70m") or {}).get(
        "shares"
    ) or {}

    wings_out: list[dict[str, Any]] = []
    total_cols = 0
    eligible_cols_count = 0
    excluded_cols_count = 0
    total_chars_all = 0
    eligible_chars_all = 0
    total_tokens_all = 0
    eligible_tokens_all = 0

    for w in doc.get("wings") or []:
        w_key = str(w["key"])
        eligible_cols: list[dict[str, Any]] = []
        excluded_cols: list[dict[str, Any]] = []
        w_total_chars = 0
        w_elig_chars = 0
        w_total_tokens = 0
        w_elig_tokens = 0
        seen_col_keys: set[str] = set()

        for col in w.get("collections") or []:
            chars = int(col.get("chars") or 0)
            src_map = col.get("sources") or {}
            if chars == 0 and not src_map:
                continue
            total_cols += 1
            tokens = _collection_tokens(col, lib_size)
            w_total_chars += chars
            w_total_tokens += tokens

            src_rows = {str(r["key"]): r for r in (col.get("source_rows") or [])}
            src_details: list[dict[str, str]] = []
            allowed_details: list[dict[str, str]] = []
            blocked_details: list[dict[str, str]] = []
            blocking: list[str] = []
            strictest = "commercial_clean"
            strictest_allowed = "commercial_clean"
            allowed_weight = 0.0
            total_weight = 0.0

            for skey, raw_weight in src_map.items():
                weight = float(raw_weight or 0.0)
                total_weight += max(weight, 0.0)
                lid, posture, lic_label = source_licence(str(skey))
                if _POSTURE_RANK[posture] > _POSTURE_RANK[strictest]:
                    strictest = posture
                sname = str((src_rows.get(str(skey)) or {}).get("name") or skey)
                detail = {
                    "key": str(skey),
                    "name": sname,
                    "licence_id": lid,
                    "posture": posture,
                    "licence": lic_label,
                }
                src_details.append(detail)
                if lid not in allowed_ids:
                    blocking.append(f"{sname} ({lic_label})")
                    blocked_details.append(detail)
                else:
                    allowed_details.append(detail)
                    allowed_weight += max(weight, 0.0)
                    if _POSTURE_RANK[posture] > _POSTURE_RANK[strictest_allowed]:
                        strictest_allowed = posture

            licences_seen = list(dict.fromkeys(d["licence"] for d in src_details))
            licence_ids_seen = list(dict.fromkeys(d["licence_id"] for d in src_details))
            ckey = str(col["key"])
            seen_col_keys.add(ckey)
            entry_base = {
                "key": ckey,
                "name": str(col["name"]),
                "room": col.get("room"),
                "chars": chars,
                "tokens": tokens,
                "posture": strictest,
                "licences": licences_seen,
                "licence_ids": licence_ids_seen,
                "sources": src_details,
            }
            if not blocking and src_details:
                eligible_cols.append(entry_base)
                eligible_cols_count += 1
                w_elig_chars += chars
                w_elig_tokens += tokens
            elif allowed_details and blocked_details and total_weight > 0.0 and allowed_weight > 0.0:
                # Partial commercial/research split: keep strictly the licence-eligible share (e.g., 97.1% of `evil`)
                # while walling out the non-commercial subset (`hansard-speech`) cleanly.
                allowed_frac = min(1.0, max(0.0, allowed_weight / total_weight))
                elig_c = int(round(chars * allowed_frac))
                elig_t = int(round(tokens * allowed_frac))
                blocked_c = max(0, chars - elig_c)
                blocked_t = max(0, tokens - elig_t)
                eligible_cols.append(
                    {
                        **entry_base,
                        "chars": elig_c,
                        "tokens": elig_t,
                        "posture": strictest_allowed,
                        "licences": list(dict.fromkeys(d["licence"] for d in allowed_details)),
                        "licence_ids": list(dict.fromkeys(d["licence_id"] for d in allowed_details)),
                        "sources": allowed_details,
                        "partial_slice": True,
                        "eligible_share": round(allowed_frac, 4),
                        "excluded_sources": blocking,
                    }
                )
                eligible_cols_count += 1
                w_elig_chars += elig_c
                w_elig_tokens += elig_t
                excluded_cols.append(
                    {
                        **entry_base,
                        "key": f"{ckey}-excluded-nc",
                        "name": f"{col['name']} (excluded non-commercial subset)",
                        "chars": blocked_c,
                        "tokens": blocked_t,
                        "licences": list(dict.fromkeys(d["licence"] for d in blocked_details)),
                        "licence_ids": list(dict.fromkeys(d["licence_id"] for d in blocked_details)),
                        "sources": blocked_details,
                        "partial_slice": True,
                        "reason": "; ".join(blocking),
                    }
                )
                excluded_cols_count += 1
            else:
                reason = "; ".join(blocking) if blocking else "No provenanced sources recorded"
                excluded_cols.append({**entry_base, "reason": reason})
                excluded_cols_count += 1

        # Surface selected vertical pack shelves directly inside their target wing (`knowledge` / `skills`)
        for v_id in sel_verticals:
            pack = pack_by_id.get(v_id)
            if not pack:
                continue
            for shelf in pack["eligible_shelves"]:
                if shelf["wing"] != w_key or shelf["key"] in seen_col_keys:
                    continue
                seen_col_keys.add(shelf["key"])
                total_cols += 1
                eligible_cols_count += 1
                stok = int(shelf["tokens"])
                w_total_tokens += stok
                w_elig_tokens += stok
                w_total_chars += stok * 4
                w_elig_chars += stok * 4
                eligible_cols.append(
                    {
                        "key": shelf["key"],
                        "name": f"[{pack['label']}] {shelf['name']}",
                        "room": v_id,
                        "chars": stok * 4,
                        "tokens": stok,
                        "posture": shelf["posture"],
                        "licences": [shelf["licence"]],
                        "licence_ids": [shelf["licence_id"]],
                        "sources": [shelf],
                    }
                )
            for shelf in pack["excluded_shelves"]:
                if shelf["wing"] != w_key or shelf["key"] in seen_col_keys:
                    continue
                seen_col_keys.add(shelf["key"])
                total_cols += 1
                excluded_cols_count += 1
                excluded_cols.append(
                    {
                        "key": shelf["key"],
                        "name": f"[{pack['label']}] {shelf['name']}",
                        "room": v_id,
                        "chars": 0,
                        "tokens": 0,
                        "posture": shelf["posture"],
                        "licences": [shelf["licence"]],
                        "licence_ids": [shelf["licence_id"]],
                        "sources": [shelf],
                        "reason": shelf["reason"],
                    }
                )

        total_chars_all += w_total_chars
        eligible_chars_all += w_elig_chars
        total_tokens_all += w_total_tokens
        eligible_tokens_all += w_elig_tokens

        wing_db = by_wing_db.get(w_key) or {
            "total_documents": 0,
            "eligible_documents": 0,
            "total_chars": 0,
            "eligible_chars": 0,
        }
        wings_out.append(
            {
                "key": w_key,
                "name": str(w["name"]),
                "aim": str(w.get("aim") or ""),
                "mixable": bool(w_elig_tokens > 0 or wing_db["eligible_documents"] > 0),
                "recommended_share": round(float(target_shares.get(w_key) or 0.0), 4),
                "total_collections": len(eligible_cols) + len(excluded_cols),
                "eligible_count": len(eligible_cols),
                "excluded_count": len(excluded_cols),
                "eligible_documents": wing_db["eligible_documents"],
                "total_documents": wing_db["total_documents"],
                "eligible_chars": w_elig_chars,
                "total_chars": w_total_chars,
                "eligible_tokens": w_elig_tokens,
                "total_tokens": w_total_tokens,
                "eligible_pct": round(100.0 * w_elig_tokens / w_total_tokens, 1) if w_total_tokens > 0 else 0.0,
                "eligible_collections": eligible_cols,
                "excluded_collections": excluded_cols,
            }
        )

    licences_list = []
    for m_key, m_info in LICENCE_MODES.items():
        m_ids = lic_mod.GROUP_MEMBERS_SEED.get(m_key, ())
        licences_list.append({**m_info, "member_count": len(m_ids)})

    return {
        "model_class": cls_info,
        "licence": {
            **lic_mode,
            "group": group_row,
            "member_count": len(member_licences),
            "member_licences": member_licences,
            "excluded_licences": excluded_licences,
            "from_postgres": pg_licences,
        },
        "classes": list(MODEL_CLASSES.values()),
        "licences": licences_list,
        "verticals": list(VERTICALS.values()),
        "selected_verticals": sel_verticals,
        "vertical_packs": vertical_packs,
        "db_summary": {
            "from_postgres": pg_docs,
            "total_documents": total_db_docs,
            "eligible_documents": eligible_db_docs,
            "excluded_documents": max(0, total_db_docs - eligible_db_docs),
        },
        "summary": {
            "total_collections": total_cols,
            "eligible_collections": eligible_cols_count,
            "excluded_collections": excluded_cols_count,
            "eligible_documents": eligible_db_docs,
            "total_documents": total_db_docs,
            "eligible_chars": eligible_chars_all,
            "total_chars": total_chars_all,
            "eligible_tokens": eligible_tokens_all,
            "total_tokens": total_tokens_all,
            "eligible_pct": round(100.0 * eligible_tokens_all / total_tokens_all, 1) if total_tokens_all > 0 else 0.0,
        },
        "wings": wings_out,
    }
