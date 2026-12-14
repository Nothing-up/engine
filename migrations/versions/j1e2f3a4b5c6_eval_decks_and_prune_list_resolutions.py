"""Add library.eval_decks + eval_deck_documents with is_held_out trigger, and prune dead list_resolutions.

Revision ID: j1e2f3a4b5c6
Revises: i0d1e2f3a4b5
Create Date: 2026-12-07 09:15:00.000000

1. Creates `library.eval_decks` and `library.eval_deck_documents` so each held-out / hole-card
   evaluation deck is first-class in Postgres and can vary across model runs.
2. Adds partial index `documents_held_out_idx` and trigger `trg_eval_deck_documents_sync_held_out`
   so `library.documents.is_held_out` stays automatically in sync whenever deck membership changes
   (fixing the drift where `is_held_out` was `false` on all 658k documents).
3. Seeds all 10 document-backed held-out decks from `library.list_resolutions`, `ships/lists/*.csv`
   (`local:<id>`), and `library.documents WHERE "set" = 'hole-card'`.
4. Prunes ~934k dead `chosen IS NULL` rows (99.1% of `library.list_resolutions`, ~151 MB) and any
   orphaned `library.lists` rows while preserving resolved list entries and `library.list_rows`.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from alembic import op
from sqlalchemy import text

revision: str = "j1e2f3a4b5c6"
down_revision: str | Sequence[str] | None = "i0d1e2f3a4b5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LISTS_DIR = _REPO_ROOT / "ships" / "lists"

# Decks whose document IDs are resolved via `library.list_resolutions` (`chosen IS NOT NULL`).
_RESOLUTION_DECKS: tuple[dict[str, str | None], ...] = (
    {
        "id": "hole-cards",
        "name": "Hole cards (classic)",
        "description": "Original Gutenberg/classic held-out hole-card books.",
        "status": "active",
        "language": "mul",
        "wing": None,
        "legacy_list_path": "lists/hole-cards.csv",
    },
    {
        "id": "hole-cards-unseen",
        "name": "Hole cards (unseen)",
        "description": "Unseen held-out hole-card books for out-of-distribution evaluation.",
        "status": "active",
        "language": "mul",
        "wing": None,
        "legacy_list_path": "lists/hole-cards-unseen.csv",
    },
    {
        "id": "hole-cards-v2",
        "name": "Hole cards v2",
        "description": "Expanded second-generation held-out hole-card deck.",
        "status": "active",
        "language": "mul",
        "wing": None,
        "legacy_list_path": "lists/hole-cards-v2.csv",
    },
    {
        "id": "held-greek",
        "name": "Held-out Ancient Greek",
        "description": "Held-out classical Greek texts for language-wing evaluation.",
        "status": "active",
        "language": "grc",
        "wing": None,
        "legacy_list_path": "lists/held-greek.csv",
    },
    {
        "id": "held-islamic",
        "name": "Held-out Classical Arabic / Islamic",
        "description": "Held-out classical Arabic and Islamic texts for language-wing evaluation.",
        "status": "active",
        "language": "ar",
        "wing": None,
        "legacy_list_path": "lists/held-islamic.csv",
    },
    {
        "id": "held-renaissance",
        "name": "Held-out Renaissance",
        "description": "Held-out Renaissance texts for historical-wing evaluation.",
        "status": "active",
        "language": "mul",
        "wing": None,
        "legacy_list_path": "lists/held-renaissance.csv",
    },
)

# Decks whose document IDs are stored directly as `local:<document_id>` in `ships/lists/*.csv`.
_CSV_DECKS: tuple[dict[str, str | None], ...] = (
    {
        "id": "hole-cards-au",
        "name": "Hole cards (Australian)",
        "description": "Held-out Australian legislation and eSafety documents.",
        "status": "active",
        "language": "en-AU",
        "wing": "australian",
        "legacy_list_path": "lists/hole-cards-au.csv",
        "csv_name": "hole-cards-au.csv",
    },
    {
        "id": "50m-five-holes-au-v1",
        "name": "50M Five-Tools Holes (Australian)",
        "description": "Held-out Australian English five-tools reasoning traces for 50M runs.",
        "status": "active",
        "language": "en-AU",
        "wing": "australian",
        "legacy_list_path": "lists/50m-five-holes-au-v1.csv",
        "csv_name": "50m-five-holes-au-v1.csv",
    },
    {
        "id": "maths-classics-held-v1",
        "name": "Maths Classics Held-Out v1",
        "description": "Held-out classical mathematics monographs and textbooks.",
        "status": "active",
        "language": "en",
        "wing": None,
        "legacy_list_path": "lists/maths-classics-held-v1.csv",
        "csv_name": "maths-classics-held-v1.csv",
    },
    {
        "id": "ned-kelly-tools-heldout-v1",
        "name": "Ned Kelly Tools Held-Out v1",
        "description": "Held-out Ned Kelly tool-use lesson documents.",
        "status": "active",
        "language": "en-AU",
        "wing": "australian",
        "legacy_list_path": "lists/ned-kelly-tools-heldout-v1.csv",
        "csv_name": "ned-kelly-tools-heldout-v1.csv",
    },
)


def _read_local_ids_from_csv(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        return []
    ids: list[str] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw = (row.get("text") or "").strip()
            if not raw.startswith("local:"):
                continue
            doc_id = raw.removeprefix("local:").strip()
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                ids.append(doc_id)
    return ids


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = 0"))

    # 1. Create library.eval_decks and library.eval_deck_documents
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS library.eval_decks (
                id               text PRIMARY KEY,
                name             text NOT NULL,
                description      text NOT NULL DEFAULT '',
                status           text NOT NULL DEFAULT 'active'
                                 CHECK (status IN ('active', 'retired')),
                language         text NOT NULL DEFAULT '',
                wing             text,
                legacy_list_path text,
                created_at       timestamptz NOT NULL DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS eval_decks_status_idx ON library.eval_decks (status);

            CREATE TABLE IF NOT EXISTS library.eval_deck_documents (
                deck_id     text NOT NULL REFERENCES library.eval_decks(id) ON DELETE CASCADE,
                document_id text NOT NULL REFERENCES library.documents(id) ON DELETE RESTRICT,
                ordinal     integer NOT NULL DEFAULT 0,
                PRIMARY KEY (deck_id, document_id)
            );
            CREATE INDEX IF NOT EXISTS eval_deck_documents_doc_idx
                ON library.eval_deck_documents (document_id);

            CREATE INDEX IF NOT EXISTS documents_held_out_idx
                ON library.documents (id) WHERE is_held_out;
            """
        )
    )

    # 2. Trigger keeping library.documents.is_held_out synced with library.eval_deck_documents
    conn.execute(
        text(
            """
            CREATE OR REPLACE FUNCTION library.sync_document_is_held_out()
            RETURNS trigger
            LANGUAGE plpgsql
            AS $$
            BEGIN
                IF TG_OP = 'INSERT' THEN
                    UPDATE library.documents
                    SET is_held_out = true
                    WHERE id = NEW.document_id AND NOT is_held_out;
                    RETURN NEW;
                ELSIF TG_OP = 'DELETE' THEN
                    UPDATE library.documents
                    SET is_held_out = EXISTS (
                        SELECT 1 FROM library.eval_deck_documents
                        WHERE document_id = OLD.document_id
                    )
                    WHERE id = OLD.document_id;
                    RETURN OLD;
                ELSIF TG_OP = 'UPDATE' THEN
                    IF NEW.document_id IS DISTINCT FROM OLD.document_id THEN
                        UPDATE library.documents
                        SET is_held_out = EXISTS (
                            SELECT 1 FROM library.eval_deck_documents
                            WHERE document_id = OLD.document_id
                        )
                        WHERE id = OLD.document_id;
                        UPDATE library.documents
                        SET is_held_out = true
                        WHERE id = NEW.document_id AND NOT is_held_out;
                    END IF;
                    RETURN NEW;
                END IF;
                RETURN NULL;
            END;
            $$;

            DROP TRIGGER IF EXISTS trg_eval_deck_documents_sync_held_out
                ON library.eval_deck_documents;
            CREATE TRIGGER trg_eval_deck_documents_sync_held_out
                AFTER INSERT OR UPDATE OR DELETE ON library.eval_deck_documents
                FOR EACH ROW EXECUTE FUNCTION library.sync_document_is_held_out();
            """
        )
    )

    # 3. Seed decks backed by library.list_resolutions
    insert_deck_sql = text(
        """
        INSERT INTO library.eval_decks (id, name, description, status, language, wing, legacy_list_path)
        VALUES (:id, :name, :description, :status, :language, :wing, :legacy_list_path)
        ON CONFLICT (id) DO UPDATE SET
            name = EXCLUDED.name,
            description = EXCLUDED.description,
            status = EXCLUDED.status,
            language = EXCLUDED.language,
            wing = EXCLUDED.wing,
            legacy_list_path = EXCLUDED.legacy_list_path
        """
    )
    for deck in _RESOLUTION_DECKS:
        conn.execute(insert_deck_sql, deck)
        conn.execute(
            text(
                """
                INSERT INTO library.eval_deck_documents (deck_id, document_id, ordinal)
                SELECT :deck_id,
                       sub.chosen,
                       ROW_NUMBER() OVER (ORDER BY sub.min_id)
                FROM (
                    SELECT lr.chosen, MIN(lr.id) AS min_id
                    FROM library.list_resolutions lr
                    JOIN library.documents d ON d.id = lr.chosen
                    WHERE lr.list = :list_path AND lr.chosen IS NOT NULL
                    GROUP BY lr.chosen
                ) sub
                ON CONFLICT (deck_id, document_id) DO NOTHING
                """
            ),
            {"deck_id": deck["id"], "list_path": deck["legacy_list_path"]},
        )

    # 4. Seed decks backed directly by `local:<id>` rows in ships/lists/*.csv
    for deck in _CSV_DECKS:
        deck_params = {k: v for k, v in deck.items() if k != "csv_name"}
        conn.execute(insert_deck_sql, deck_params)
        doc_ids = _read_local_ids_from_csv(_LISTS_DIR / str(deck["csv_name"]))
        if not doc_ids:
            continue
        # Filter to documents that actually exist in library.documents (FK safety in test & prod DBs)
        conn.execute(
            text(
                """
                INSERT INTO library.eval_deck_documents (deck_id, document_id, ordinal)
                SELECT :deck_id, u.doc_id, u.ord::integer
                FROM unnest(CAST(:doc_ids AS text[])) WITH ORDINALITY AS u(doc_id, ord)
                JOIN library.documents d ON d.id = u.doc_id
                ON CONFLICT (deck_id, document_id) DO UPDATE SET ordinal = EXCLUDED.ordinal
                """
            ),
            {"deck_id": deck["id"], "doc_ids": doc_ids},
        )

    # 5. Ensure every legacy `set = 'hole-card'` document is linked to at least one eval deck
    conn.execute(
        text(
            """
            WITH max_ord AS (
                SELECT COALESCE(MAX(ordinal), 0) AS n
                FROM library.eval_deck_documents
                WHERE deck_id = 'hole-cards'
            ),
            unlinked AS (
                SELECT d.id,
                       ROW_NUMBER() OVER (ORDER BY d.id) AS rn
                FROM library.documents d
                WHERE d."set" = 'hole-card'
                  AND NOT EXISTS (
                      SELECT 1 FROM library.eval_deck_documents ed
                      WHERE ed.document_id = d.id
                  )
            )
            INSERT INTO library.eval_deck_documents (deck_id, document_id, ordinal)
            SELECT 'hole-cards', u.id, (SELECT n FROM max_ord) + u.rn
            FROM unlinked u
            ON CONFLICT (deck_id, document_id) DO NOTHING
            """
        )
    )

    # 6. Full sync pass so library.documents.is_held_out matches eval_deck_documents
    conn.execute(
        text(
            """
            UPDATE library.documents d
            SET is_held_out = EXISTS (
                SELECT 1 FROM library.eval_deck_documents ed
                WHERE ed.document_id = d.id
            )
            WHERE d.is_held_out IS DISTINCT FROM EXISTS (
                SELECT 1 FROM library.eval_deck_documents ed
                WHERE ed.document_id = d.id
            )
            """
        )
    )

    # 7. Prune ~934k dead unresolved rows (chosen IS NULL) from library.list_resolutions
    conn.execute(text("DELETE FROM library.list_resolutions WHERE chosen IS NULL"))
    conn.execute(
        text(
            """
            DELETE FROM library.lists l
            WHERE NOT EXISTS (
                SELECT 1 FROM library.list_resolutions r WHERE r.list = l.path
            )
            """
        )
    )

    conn.execute(text("ANALYZE library.eval_decks"))
    conn.execute(text("ANALYZE library.eval_deck_documents"))
    conn.execute(text("ANALYZE library.documents"))
    conn.execute(text("ANALYZE library.list_resolutions"))


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = 0"))
    conn.execute(
        text(
            """
            DROP TRIGGER IF EXISTS trg_eval_deck_documents_sync_held_out
                ON library.eval_deck_documents;
            DROP FUNCTION IF EXISTS library.sync_document_is_held_out();
            DROP INDEX IF EXISTS library.documents_held_out_idx;
            DROP TABLE IF EXISTS library.eval_deck_documents;
            DROP TABLE IF EXISTS library.eval_decks;
            """
        )
    )
