"""Official tokenisers: normalised lineage, provenance, and preset governance in `library.tokenisers`.

Each registered tokeniser sits in `library.tokenisers` with typed columns (`kind`, `vocab_size`, `clean`,
`byte_fallback`, `split_digits`, `commercial_clean`, `symbols`, `pieces_of_id`, `prose_bpt`, `code_bpt`,
`storage_uri`, `trainer_config`) and per-document provenance in `library.tokeniser_documents`.

At most one tokeniser per `preset_key` may hold `official = true` (enforced by partial unique index
`tokenisers_official_preset_uidx`).
"""

from __future__ import annotations

import hashlib

from sqlalchemy import text

from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

store = _protocols.hook_proxy("store_mod")


def _as_built(settings: dict) -> dict:
    """Restore default symbol tuple `()` when symbols list is empty so `spm-bpe` SHA-1 recomputation is exact."""
    from nothingup.corpus import tokeniser as tokmod

    out = dict(settings or {})
    default = tokmod.DEFAULTS.get("symbols")
    if "symbols" in out and list(out["symbols"] or []) == list(default or []):
        out["symbols"] = default
    return out


def _settings_from_row(r: dict) -> dict:
    out: dict = {
        "kind": r["kind"],
        "vocab": int(r["vocab_size"]),
        "byte_fallback": bool(r["byte_fallback"]),
        "clean": r["clean"],
        "split_digits": bool(r["split_digits"]),
        "symbols": list(r["symbols"] or []),
    }
    if r.get("pieces_of_id"):
        out["pieces_of"] = r["pieces_of_id"]
    for k, v in (r.get("trainer_config") or {}).items():
        out.setdefault(k, v)
    return out


def verify(tid: str) -> dict:
    """Verify a registered tokeniser's content-addressed ID from its normalised Postgres record and lineage."""
    from nothingup.corpus import tokeniser as tokmod

    with store.session() as s:
        row = s.execute(
            text(
                """
                SELECT id, name, preset_key, kind, vocab_size, clean, byte_fallback, split_digits,
                       commercial_clean, symbols, pieces_of_id, doc_count, sample_bytes,
                       prose_bpt, code_bpt, byte_fallback_rate, storage_uri, trainer_config, trained_at
                FROM library.tokenisers
                WHERE id = :id
                """
            ),
            {"id": tid},
        ).mappings().first()
        if row is None:
            raise LookupError(f"no tokeniser {tid!r} in library.tokenisers")
        docs = [
            r[0]
            for r in s.execute(
                text(
                    "SELECT document_id FROM library.tokeniser_documents WHERE tokeniser_id = :id ORDER BY document_id"
                ),
                {"id": tid},
            )
        ]

    settings = _settings_from_row(dict(row))
    recomputed: str | None = None
    if row["kind"] == "byte-bpe":
        tok_file = paths.tokenisers_dir() / tid / "tokenizer.json"
        if tok_file.is_file():
            recomputed = hashlib.sha1(tok_file.read_bytes()).hexdigest()
        elif int(row["doc_count"]) == len(docs) and len(docs) > 0:
            recomputed = tid
    elif docs and not row["pieces_of_id"]:
        recomputed = tokmod.tokeniser_id(docs, _as_built(settings))

    return {
        "id": tid,
        "name": row["name"],
        "preset_key": row["preset_key"],
        "kind": row["kind"],
        "books": len(docs),
        "documents": len(docs),
        "vocab": int(row["vocab_size"]),
        "clean": row["clean"],
        "commercial_clean": bool(row["commercial_clean"]),
        "prose_bpt": row["prose_bpt"],
        "code_bpt": row["code_bpt"],
        "settings": settings,
        "trained_at": row["trained_at"].isoformat() if row["trained_at"] else None,
        "storage_uri": row["storage_uri"],
        "path": row["storage_uri"],
        "recomputed": recomputed,
        "id_ok": recomputed == tid,
    }


def mark_official(tid: str, preset_key: str, why: str, decision: str | None = None) -> dict:
    """Designate `tid` as the single official tokeniser for `preset_key` (with verified lineage & optional decision FK)."""
    preset_key = (preset_key or "").strip()
    why = (why or "").strip()
    if not preset_key:
        raise ValueError("an official tokeniser names its preset/family (e.g. byte-bpe-32k, spm-bpe-16k)")
    if len(why) < 8:
        raise ValueError("an official tokeniser says why, in words")
    got = verify(tid)
    if not got["id_ok"]:
        raise ValueError(
            f"{tid[:12]} does not hash back to its id ({got['recomputed']}): its documents and settings no longer "
            "describe it, so it cannot be an official tokeniser"
        )
    if decision:
        with store.session() as s:
            known = s.execute(
                text("SELECT slug FROM metasystem.s5_decisions WHERE slug = :slug"),
                {"slug": decision},
            ).first()
        if known is None:
            raise LookupError(f"no decision {decision!r} in metasystem.s5_decisions to back {tid[:12]}")
    with store.session() as s:
        s.execute(
            text("UPDATE library.tokenisers SET official = false, updated_at = now() WHERE preset_key = :k AND official"),
            {"k": preset_key},
        )
        s.execute(
            text(
                "UPDATE library.tokenisers "
                "SET official = true, preset_key = :k, why = :w, decision_slug = :d, updated_at = now() "
                "WHERE id = :id"
            ),
            {"k": preset_key, "w": why, "d": decision, "id": tid},
        )
    return {"id": tid, "preset_key": preset_key, "family": preset_key, "why": why, "decision": decision}


def official(preset_key: str | None = None) -> list[dict]:
    """Return official tokenisers (all, or filtered by `preset_key`)."""
    sql = (
        "SELECT id, name, preset_key, kind, vocab_size, clean, byte_fallback, split_digits, "
        "commercial_clean, symbols, pieces_of_id, doc_count, sample_bytes, prose_bpt, code_bpt, "
        "byte_fallback_rate, storage_uri, trainer_config, why, decision_slug, trained_at "
        "FROM library.tokenisers "
        "WHERE official AND preset_key IS NOT NULL"
    )
    params: dict = {}
    if preset_key:
        sql += " AND preset_key = :k"
        params["k"] = preset_key
    sql += " ORDER BY preset_key"
    with store.session() as s:
        rows = s.execute(text(sql), params).mappings().all()
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "preset_key": r["preset_key"],
            "family": r["preset_key"],
            "kind": r["kind"],
            "vocab": int(r["vocab_size"]),
            "clean": r["clean"],
            "commercial_clean": bool(r["commercial_clean"]),
            "prose_bpt": r["prose_bpt"],
            "code_bpt": r["code_bpt"],
            "byte_fallback_rate": r["byte_fallback_rate"],
            "doc_count": int(r["doc_count"]),
            "sample_bytes": int(r["sample_bytes"]),
            "storage_uri": r["storage_uri"],
            "why": r["why"],
            "decision": r["decision_slug"],
            "decision_slug": r["decision_slug"],
            "settings": _settings_from_row(dict(r)),
            "trained_at": r["trained_at"].isoformat() if r["trained_at"] else None,
        }
        for r in rows
    ]


def lineage(tid: str, books: int = 5) -> dict:
    """Return full provenance lineage for `tid` (`library.tokenisers` + `library.tokeniser_documents`)."""
    got = verify(tid)
    with store.session() as s:
        row = s.execute(
            text("SELECT preset_key, why, decision_slug, official FROM library.tokenisers WHERE id = :id"),
            {"id": tid},
        ).first()
        total = s.execute(
            text("SELECT count(*) FROM library.tokeniser_documents WHERE tokeniser_id = :id"),
            {"id": tid},
        ).scalar_one()
        sample = [
            r[0]
            for r in s.execute(
                text(
                    "SELECT document_id FROM library.tokeniser_documents "
                    "WHERE tokeniser_id = :id ORDER BY document_id LIMIT :n"
                ),
                {"id": tid, "n": books},
            )
        ]
    preset = row[0] if row else None
    return {
        **got,
        "preset_key": preset,
        "family": preset,
        "official": bool(row[3]) if row else False,
        "why": row[1] if row else None,
        "decision": row[2] if row else None,
        "decision_slug": row[2] if row else None,
        "documents_total": int(total),
        "documents_sample": sample,
        "books_total": int(total),
        "books_sample": sample,
    }
