"""Run-level document tagging (`fleet.run_documents` -> `library.documents` -> `library.licences`).

Replaces CSV `lists` (`ships/lists/*.csv`) as the canonical binding between a training run and the Library
documents it reads. Every registered or executed run tags its exact `document_id` line items in
`fleet.run_documents` with `(phase, stage_name, wing, weight, passes)`, resolved in priority order from:
  1. Explicit `data.document_ids` on the `RunSpec`,
  2. Wing diet `data.shares` + `data.licence` (`commercial` vs `research`), selecting eligible non-held-out
     documents from `library.documents` via `library.licence_group_members`, or
  3. Legacy `data.stages` / `data.recipe` via `library.list_rows` so historical specs populate `fleet.run_documents`
     automatically too.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text


def _csv_doc_ids(list_path: str) -> list[str]:
    """Resolve document IDs from an on-disk `ships/lists/...csv` file (no network fetches)."""
    from pathlib import Path

    from nothingup.corpus.sources import base as src_base
    from nothingup.corpus.sources import bulk as src_bulk
    from nothingup.corpus.sources import gutenberg as src_gutenberg
    from nothingup.kernel import paths

    candidates = [Path(list_path)]
    try:
        candidates.append(paths.resolve(list_path))
    except Exception:  # noqa: BLE001
        pass
    try:
        candidates.append(paths.ships_dir() / list_path)
    except Exception:  # noqa: BLE001
        pass
    csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        return []
    try:
        rows = src_gutenberg.read_list(str(csv_path))
    except Exception:  # noqa: BLE001
        return []
    sources = src_base._sources()
    bulk_sources = src_bulk.bulk_sources()
    ids: list[str] = []
    seen: set[str] = set()
    for r in rows:
        ref = (r.text or "").strip()
        if not ref:
            continue
        did = ""
        if ":" in ref:
            key, ident = ref.split(":", 1)
            if key == "local":
                did = ident
            elif key in sources:
                did = f"{sources[key].prefix}{ident}"
            elif (bsrc := bulk_sources.get(key)) is not None:
                did = f"{bsrc.prefix}{ident}"
        if not did and ref.isdigit():
            did = f"pg-{ref}"
        if did and did not in seen:
            seen.add(did)
            ids.append(did)
    return ids


def select_documents_for_spec(s, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve `[(document_id, phase, stage_name, wing, weight, passes)]` dicts for `spec` inside session `s`."""
    data = spec.get("data") or {}
    phase = "posttraining" if spec.get("seeded_from") else "pretraining"
    base_passes = float(data.get("passes") or 1.0)
    out: dict[tuple[str, str, str], dict[str, Any]] = {}

    # 1. Explicit document_ids on DataSpec
    doc_ids = data.get("document_ids")
    if isinstance(doc_ids, list) and doc_ids:
        clean_ids = [str(x).strip() for x in doc_ids if str(x).strip()]
        if clean_ids:
            lic_group = str(data.get("licence") or "").strip().lower()
            if lic_group in ("commercial", "commercial_clean"):
                rows = (
                    s.execute(
                        text(
                            """
                            SELECT d.id, d.wing
                            FROM library.documents d
                            JOIN library.licence_group_members gm
                              ON gm.licence_id = d.licence_id AND gm.group_id = :grp
                            WHERE d.id = ANY(:ids) AND NOT d.is_held_out
                            """
                        ),
                        {"ids": clean_ids, "grp": lic_group},
                    )
                    .mappings()
                    .all()
                )
            else:
                rows = (
                    s.execute(
                        text("SELECT id, wing FROM library.documents WHERE id = ANY(:ids) AND NOT is_held_out"),
                        {"ids": clean_ids},
                    )
                    .mappings()
                    .all()
                )
            for r in rows:
                did = str(r["id"])
                out[(phase, "documents", did)] = {
                    "phase": phase,
                    "stage_name": "documents",
                    "document_id": did,
                    "wing": r["wing"],
                    "weight": 1.0,
                    "passes": base_passes,
                }
            if out:
                return list(out.values())

    # 2. Beginner / Intermediate wing diet (`data.shares` + `data.licence` group + optional `data.verticals`)
    shares = data.get("shares")
    if isinstance(shares, dict) and shares:
        lic_group = str(data.get("licence") or "research").strip().lower()
        if lic_group not in ("commercial", "commercial_clean", "research"):
            lic_group = "research"
        raw_verts = data.get("verticals") or []
        sel_verts = [str(v).strip().lower() for v in raw_verts if str(v).strip().lower() in ("robotics", "agriculture", "mining", "health")]
        allowed_vert_cols = [f"vertical-{v}" for v in sel_verts]
        raw_user_packs = data.get("user_packs") or []
        allowed_user_cols = [f"user-pack:{str(p).strip()}" for p in raw_user_packs if str(p).strip()]
        positive_wings = {str(w): float(v) for w, v in shares.items() if float(v or 0.0) > 0}
        if positive_wings:
            rows = (
                s.execute(
                    text(
                        """
                        SELECT d.id, d.wing, COALESCE(d.collection, '') AS collection
                        FROM library.documents d
                        JOIN library.licence_group_members gm
                          ON gm.licence_id = d.licence_id AND gm.group_id = :grp
                        WHERE d.wing = ANY(:wings)
                          AND NOT d.is_held_out
                          AND (
                                d.collection IS NULL
                                OR (d.collection NOT LIKE 'vertical-%' AND d.collection NOT LIKE 'user-pack:%')
                                OR d.collection = ANY(:vert_cols)
                                OR d.collection = ANY(:user_cols)
                              )
                        ORDER BY d.id
                        """
                    ),
                    {
                        "grp": lic_group,
                        "wings": list(positive_wings),
                        "vert_cols": allowed_vert_cols,
                        "user_cols": allowed_user_cols,
                    },
                )
                .mappings()
                .all()
            )
            for r in rows:
                did = str(r["id"])
                wing = str(r["wing"] or "")
                col = str(r["collection"] or "")
                weight = float(positive_wings.get(wing, 1.0))
                stage_label = (
                    f"pack:{col}"
                    if (col.startswith("vertical-") or col.startswith("user-pack:"))
                    else f"wing:{wing}"
                )
                out[(phase, stage_label, did)] = {
                    "phase": phase,
                    "stage_name": stage_label,
                    "document_id": did,
                    "wing": wing or None,
                    "weight": weight,
                    "passes": base_passes,
                }
            if out:
                return list(out.values())

    # 3. Legacy stage / recipe list_rows fallback
    stages_in = data.get("stages")
    stage_pairs: list[tuple[str, str, float]] = []
    if isinstance(stages_in, list) and stages_in:
        for i, st in enumerate(stages_in, 1):
            if isinstance(st, dict) and st.get("recipe"):
                stage_pairs.append(
                    (
                        str(st.get("name") or st.get("recipe") or f"stage-{i}"),
                        str(st["recipe"]),
                        float(st.get("passes") or base_passes),
                    )
                )
    elif data.get("recipe"):
        stage_pairs.append(("recipe", str(data["recipe"]), base_passes))

    for st_name, list_path, st_passes in stage_pairs:
        rows = (
            s.execute(
                text(
                    """
                    SELECT DISTINCT d.id, d.wing
                    FROM library.list_rows lr
                    JOIN library.documents d ON d.id = lr.book
                    WHERE lr.list = :lp AND lr.book IS NOT NULL
                    """
                ),
                {"lp": list_path},
            )
            .mappings()
            .all()
        )
        if not rows:
            csv_ids = _csv_doc_ids(list_path)
            if csv_ids:
                rows = (
                    s.execute(
                        text("SELECT id, wing FROM library.documents WHERE id = ANY(:ids) AND NOT is_held_out"),
                        {"ids": csv_ids},
                    )
                    .mappings()
                    .all()
                )
        for r in rows:
            did = str(r["id"])
            out[(phase, st_name, did)] = {
                "phase": phase,
                "stage_name": st_name,
                "document_id": did,
                "wing": r["wing"],
                "weight": 1.0,
                "passes": max(1.0, st_passes),
            }

    return list(out.values())


def tag_run(s, run_id: str, spec: dict[str, Any]) -> int:
    """Tag all resolved documents for `(run_id, spec)` into `fleet.run_documents`. Returns count of tagged rows."""
    if not run_id or not isinstance(spec, dict):
        return 0
    selected = select_documents_for_spec(s, spec)
    if not selected:
        return 0
    rows = [{"run_id": run_id, **item} for item in selected]
    for i in range(0, len(rows), 2000):
        chunk = rows[i : i + 2000]
        s.execute(
            text(
                """
                INSERT INTO fleet.run_documents (run_id, phase, stage_name, document_id, wing, weight, passes)
                VALUES (:run_id, :phase, :stage_name, :document_id, :wing, :weight, :passes)
                ON CONFLICT (run_id, phase, stage_name, document_id) DO UPDATE SET
                    wing = COALESCE(EXCLUDED.wing, fleet.run_documents.wing),
                    weight = EXCLUDED.weight,
                    passes = EXCLUDED.passes
                """
            ),
            chunk,
        )
    return len(rows)


def documents_for_run(run_id: str) -> list[dict[str, Any]]:
    """Return all tagged `library.documents` rows (with joined `library.licences` fields) for `run_id`."""
    from nothingup.viable import store

    with store.session() as s:
        rows = (
            s.execute(
                text(
                    """
                    SELECT rd.phase, rd.stage_name, rd.wing AS run_wing, rd.weight, rd.passes,
                           d.id, d.source, d.title, d.author, d.language, d.nation, d.rights,
                           d.chars, d.bytes, d.filetype, d.licence_id, d.wing, d.collection,
                           l.spdx, l.short_label AS licence_label, l.posture,
                           l.commercial_allowed, l.requires_attribution, l.share_alike, l.no_derivatives
                    FROM fleet.run_documents rd
                    JOIN library.documents d ON d.id = rd.document_id
                    JOIN library.licences l ON l.id = d.licence_id
                    WHERE rd.run_id = :rid
                    ORDER BY rd.phase, rd.stage_name, d.id
                    """
                ),
                {"rid": run_id},
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


def licence_summary_for_run(run_id: str) -> dict[str, Any]:
    """Summarise every licence present among the documents tagged on `run_id`."""
    docs = documents_for_run(run_id)
    by_lic: dict[str, dict[str, Any]] = {}
    for d in docs:
        lid = str(d["licence_id"])
        entry = by_lic.setdefault(
            lid,
            {
                "licence_id": lid,
                "label": d["licence_label"],
                "spdx": d["spdx"],
                "posture": d["posture"],
                "commercial_allowed": bool(d["commercial_allowed"]),
                "documents": 0,
                "chars": 0,
            },
        )
        entry["documents"] += 1
        entry["chars"] += int(d.get("chars") or 0)
    commercial_ok = bool(docs) and all(bool(d["commercial_allowed"]) for d in docs)
    return {
        "run_id": run_id,
        "total_documents": len(docs),
        "commercial_eligible": commercial_ok,
        "licences": list(by_lic.values()),
    }
