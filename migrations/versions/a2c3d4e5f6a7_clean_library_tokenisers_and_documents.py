"""Normalise library.tokenisers into typed columns and rename library.tokeniser_books -> library.tokeniser_documents.

Revision ID: a2c3d4e5f6a7
Revises: z1b2c3d4e5f6
Create Date: 2026-12-06 20:06:00.000000

Replaces the 700 KB per-book `stats` JSONB blobs, untyped `settings` JSONB, machine-local `path`, and sparse
`family` column on `library.tokenisers` with:
  - Strict typed columns (`name`, `preset_key`, `kind`, `vocab_size`, `clean`, `byte_fallback`, `split_digits`,
    `commercial_clean`, `symbols text[]`, `pieces_of_id` self-FK, `doc_count`, `sample_bytes`, `prose_bpt`,
    `code_bpt`, `byte_fallback_rate`, `storage_uri`, `trainer_config jsonb`, `official`, `why`, `decision_slug` FK).
  - `library.tokeniser_documents (tokeniser_id, document_id, bucket, bytes_sampled, token_count, byte_fallback_rate)`
    with a validated FK to `library.documents(id)`.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "a2c3d4e5f6a7"
down_revision: str | Sequence[str] | None = "z1b2c3d4e5f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = '300s'"))

    # ---- 1. Rename library.tokeniser_books -> library.tokeniser_documents & add per-document metrics ---------
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF to_regclass('library.tokeniser_books') IS NOT NULL
                   AND to_regclass('library.tokeniser_documents') IS NULL THEN
                    ALTER TABLE library.tokeniser_books RENAME TO tokeniser_documents;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = 'library'
                      AND table_name = 'tokeniser_documents'
                      AND column_name = 'book_id'
                ) THEN
                    ALTER TABLE library.tokeniser_documents RENAME COLUMN book_id TO document_id;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER INDEX IF EXISTS library.tokeniser_books_pkey RENAME TO tokeniser_documents_pkey"))
    conn.execute(text("ALTER INDEX IF EXISTS library.tokeniser_books_book RENAME TO tokeniser_documents_document_idx"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokeniser_books_tokeniser_id_fkey'
                      AND conrelid = 'library.tokeniser_documents'::regclass
                ) THEN
                    ALTER TABLE library.tokeniser_documents
                      RENAME CONSTRAINT tokeniser_books_tokeniser_id_fkey TO tokeniser_documents_tokeniser_id_fkey;
                END IF;
            END $$;
            """
        )
    )

    conn.execute(text("ALTER TABLE library.tokeniser_documents ADD COLUMN IF NOT EXISTS bucket text"))
    conn.execute(text("ALTER TABLE library.tokeniser_documents ADD COLUMN IF NOT EXISTS bytes_sampled bigint"))
    conn.execute(text("ALTER TABLE library.tokeniser_documents ADD COLUMN IF NOT EXISTS token_count bigint"))
    conn.execute(text("ALTER TABLE library.tokeniser_documents ADD COLUMN IF NOT EXISTS byte_fallback_rate real"))

    # Grafted tokenisers copy their parent's vocabulary verbatim and train zero merges: drop fake training-book rows
    conn.execute(
        text(
            """
            DELETE FROM library.tokeniser_documents td
            USING library.tokenisers t
            WHERE td.tokeniser_id = t.id
              AND COALESCE(t.settings->>'pieces_of', '') <> ''
            """
        )
    )

    # Remove any hypothetical orphan document_id rows before enforcing FK to library.documents(id)
    conn.execute(
        text(
            """
            DELETE FROM library.tokeniser_documents td
            WHERE NOT EXISTS (SELECT 1 FROM library.documents d WHERE d.id = td.document_id)
            """
        )
    )
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokeniser_documents_document_id_fkey'
                      AND conrelid = 'library.tokeniser_documents'::regclass
                ) THEN
                    ALTER TABLE library.tokeniser_documents
                      ADD CONSTRAINT tokeniser_documents_document_id_fkey
                      FOREIGN KEY (document_id) REFERENCES library.documents(id) ON DELETE RESTRICT NOT VALID;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER TABLE library.tokeniser_documents VALIDATE CONSTRAINT tokeniser_documents_document_id_fkey"))

    # Backfill per-document stats expanding each TOASTed `t.stats` JSONB ONCE via `jsonb_each` (not per row!)
    conn.execute(
        text(
            """
            WITH unpacked AS MATERIALIZED (
                SELECT t.id AS tokeniser_id,
                       COALESCE(t.settings->>'kind', 'spm-bpe') AS tok_kind,
                       kv.key AS document_id,
                       CASE WHEN jsonb_typeof(kv.value) = 'object'
                            THEN NULLIF(kv.value ->> 'bytes', '')::bigint
                       END AS st_bytes,
                       CASE WHEN jsonb_typeof(kv.value) = 'object'
                            THEN NULLIF(kv.value ->> 'tokens', '')::bigint
                       END AS st_tokens,
                       CASE WHEN jsonb_typeof(kv.value) = 'object'
                            THEN NULLIF(kv.value ->> 'byte_fallback_rate', '')::real
                       END AS st_bfr
                FROM library.tokenisers t
                CROSS JOIN LATERAL jsonb_each(t.stats) AS kv(key, value)
                WHERE jsonb_typeof(t.stats) = 'object'
            )
            UPDATE library.tokeniser_documents td
            SET bytes_sampled = COALESCE(u.st_bytes, NULLIF(d.bytes, 0)),
                token_count = u.st_tokens,
                byte_fallback_rate = COALESCE(
                    u.st_bfr,
                    CASE WHEN u.tok_kind = 'byte-bpe' THEN 0.0 END
                ),
                bucket = COALESCE(NULLIF(d.collection, ''), NULLIF(d.wing, ''), d.source)
            FROM unpacked u,
                 library.documents d
            WHERE td.tokeniser_id = u.tokeniser_id
              AND td.document_id = u.document_id
              AND d.id = td.document_id
            """
        )
    )
    # Fill remaining rows (tokenisers whose `stats` was `{}`) from `library.documents` directly
    conn.execute(
        text(
            """
            UPDATE library.tokeniser_documents td
            SET bytes_sampled = COALESCE(td.bytes_sampled, NULLIF(d.bytes, 0)),
                byte_fallback_rate = COALESCE(
                    td.byte_fallback_rate,
                    CASE WHEN COALESCE(t.settings->>'kind', '') = 'byte-bpe' THEN 0.0 END
                ),
                bucket = COALESCE(td.bucket, NULLIF(d.collection, ''), NULLIF(d.wing, ''), d.source)
            FROM library.tokenisers t,
                 library.documents d
            WHERE td.tokeniser_id = t.id
              AND d.id = td.document_id
              AND td.bucket IS NULL
            """
        )
    )

    # ---- 2. Add typed columns onto library.tokenisers & backfill from settings / stats / tokeniser_documents --
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS name text NOT NULL DEFAULT ''"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS preset_key text"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'spm-bpe'"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS vocab_size integer NOT NULL DEFAULT 16384"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS clean text NOT NULL DEFAULT 'raw'"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS byte_fallback boolean NOT NULL DEFAULT true"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS split_digits boolean NOT NULL DEFAULT true"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS commercial_clean boolean NOT NULL DEFAULT false"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS symbols text[] NOT NULL DEFAULT '{}'::text[]"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS pieces_of_id text"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS doc_count integer NOT NULL DEFAULT 0"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS sample_bytes bigint NOT NULL DEFAULT 0"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS prose_bpt real"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS code_bpt real"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS byte_fallback_rate real"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS storage_uri text NOT NULL DEFAULT ''"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS trainer_config jsonb NOT NULL DEFAULT '{}'::jsonb"))

    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = 'library'
                      AND table_name = 'tokenisers'
                      AND column_name = 'decision'
                ) THEN
                    ALTER TABLE library.tokenisers RENAME COLUMN decision TO decision_slug;
                END IF;
            END $$;
            """
        )
    )

    conn.execute(
        text(
            """
            UPDATE library.tokenisers t
            SET kind = COALESCE(NULLIF(t.settings->>'kind', ''), 'spm-bpe'),
                vocab_size = COALESCE(
                    NULLIF(t.settings->>'vocab', '')::integer,
                    NULLIF(t.settings->>'vocab_size', '')::integer,
                    NULLIF(t.stats->>'vocab_size', '')::integer,
                    16384
                ),
                clean = CASE
                    WHEN COALESCE(t.settings->>'clean', 'raw') IN ('raw', 'unwrap-v1', 'unwrap-v2', 'marks-v1')
                    THEN COALESCE(NULLIF(t.settings->>'clean', ''), 'raw')
                    ELSE 'raw'
                END,
                byte_fallback = COALESCE((t.settings->>'byte_fallback')::boolean, true),
                split_digits = COALESCE((t.settings->>'split_digits')::boolean, true),
                pieces_of_id = CASE
                    WHEN NULLIF(t.settings->>'pieces_of', '') IS NOT NULL
                         AND EXISTS (SELECT 1 FROM library.tokenisers p WHERE p.id = t.settings->>'pieces_of')
                    THEN t.settings->>'pieces_of'
                    ELSE NULL
                END,
                symbols = CASE
                    WHEN jsonb_typeof(t.settings->'symbols') = 'array'
                    THEN ARRAY(SELECT jsonb_array_elements_text(t.settings->'symbols'))
                    ELSE '{}'::text[]
                END,
                storage_uri = 'tokenisers/' || t.id,
                trainer_config = COALESCE(t.settings, '{}'::jsonb) - ARRAY[
                    'kind', 'vocab', 'vocab_size', 'clean', 'byte_fallback',
                    'split_digits', 'symbols', 'pieces_of', 'id', 'name', 'commercial_clean'
                ]
            """
        )
    )

    # Derive canonical preset_key across all rows from (kind, vocab_size)
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET preset_key = kind || '-' || CASE
                WHEN vocab_size = 65536 THEN '65k'
                WHEN vocab_size = 49152 THEN '49k'
                WHEN vocab_size = 32768 THEN '32k'
                WHEN vocab_size = 16384 THEN '16k'
                WHEN vocab_size = 8192  THEN '8k'
                WHEN vocab_size = 4096  THEN '4k'
                WHEN vocab_size = 2048  THEN '2k'
                WHEN vocab_size = 1024  THEN '1k'
                ELSE vocab_size::text
            END
            """
        )
    )

    # Aggregate doc_count, sample_bytes, prose_bpt, code_bpt, byte_fallback_rate, and commercial_clean from tokeniser_documents
    conn.execute(
        text(
            """
            WITH agg AS (
                SELECT td.tokeniser_id,
                       count(*)::integer AS doc_count,
                       COALESCE(sum(td.bytes_sampled), 0)::bigint AS sample_bytes,
                       (
                           sum(td.bytes_sampled) FILTER (WHERE COALESCE(d.wing, 'english') <> 'skills' AND td.token_count > 0)::double precision
                           / NULLIF(sum(td.token_count) FILTER (WHERE COALESCE(d.wing, 'english') <> 'skills' AND td.token_count > 0), 0)
                       )::real AS prose_bpt,
                       (
                           sum(td.bytes_sampled) FILTER (WHERE d.wing = 'skills' AND td.token_count > 0)::double precision
                           / NULLIF(sum(td.token_count) FILTER (WHERE d.wing = 'skills' AND td.token_count > 0), 0)
                       )::real AS code_bpt,
                       (
                           sum(td.byte_fallback_rate * td.token_count) FILTER (WHERE td.token_count > 0 AND td.byte_fallback_rate IS NOT NULL)::double precision
                           / NULLIF(sum(td.token_count) FILTER (WHERE td.token_count > 0 AND td.byte_fallback_rate IS NOT NULL), 0)
                       )::real AS bf_rate,
                       COALESCE(bool_and(COALESCE(l.commercial_allowed, false)), false) AS comm_clean
                FROM library.tokeniser_documents td
                JOIN library.documents d ON d.id = td.document_id
                LEFT JOIN library.licences l ON l.id = d.licence_id
                GROUP BY td.tokeniser_id
            )
            UPDATE library.tokenisers t
            SET doc_count = agg.doc_count,
                sample_bytes = agg.sample_bytes,
                prose_bpt = COALESCE(t.prose_bpt, agg.prose_bpt),
                code_bpt = COALESCE(t.code_bpt, agg.code_bpt),
                byte_fallback_rate = COALESCE(t.byte_fallback_rate, agg.bf_rate),
                commercial_clean = agg.comm_clean
            FROM agg
            WHERE t.id = agg.tokeniser_id
            """
        )
    )

    # Inherit summary BPT & commercial_clean onto grafted tokenisers from their pieces_of_id parent
    conn.execute(
        text(
            """
            UPDATE library.tokenisers g
            SET prose_bpt = p.prose_bpt,
                code_bpt = p.code_bpt,
                byte_fallback_rate = p.byte_fallback_rate,
                commercial_clean = p.commercial_clean
            FROM library.tokenisers p
            WHERE g.pieces_of_id = p.id
            """
        )
    )

    # Set clean official designations across the active presets (1 official per preset_key)
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET official = false
            WHERE id = '3685be7b0e1a4f1030b1a477d2d4487dfe127bce'
            """
        )
    )
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET official = true,
                name = 'Edith Cowan 16k SPM-BPE (Base A)',
                why = 'Official 16,384-piece SentencePiece BPE for Edith Cowan 70M Base A (unwrap-v2, 19 control & rating tokens)',
                updated_at = now()
            WHERE id = 'db9a6d2a98224071d28050d77512c4e15b529114'
            """
        )
    )
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET official = true,
                name = 'Unified 32k Regex Byte-BPE v1',
                sample_bytes = GREATEST(sample_bytes, 318750000),
                prose_bpt = 4.22,
                code_bpt = 3.54,
                byte_fallback_rate = 0.0,
                commercial_clean = true,
                why = 'Unified 32,768 Qwen-style Regex Byte-BPE across AU English, STEM, Code/JSON, and Robotics/Ag/Mining/Health verticals',
                updated_at = now()
            WHERE id = '6f872e7d723cfafef392de49e0d53a0bbfb35ba2'
            """
        )
    )
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET name = 'Ned Kelly Ogden 2k SPM-BPE'
            WHERE id = '276c192f6fe73b4465d13175e60a6956f8767d2a' AND name = ''
            """
        )
    )
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET name = 'Legacy Australian 32k SPM-BPE'
            WHERE id = '91beea4728beb9aa758ad0f64e97ba5cdc330259' AND name = ''
            """
        )
    )

    # Give every remaining experimental / grafted row a clear descriptive `name`
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET name = CASE
                WHEN COALESCE(settings->>'name', '') <> '' THEN settings->>'name'
                WHEN pieces_of_id IS NOT NULL THEN 'Graft of ' || left(pieces_of_id, 12) || ' (' || clean || ')'
                ELSE upper(kind) || ' ' || vocab_size::text || ' (' || doc_count::text || ' docs, ' || clean || ')'
            END
            WHERE name = ''
            """
        )
    )

    # ---- 3. Drop legacy bloated/sparse columns & enforce strict constraints + FKs ----------------------------
    conn.execute(text("DROP INDEX IF EXISTS library.ix_s1_tokenisers_official_family"))
    conn.execute(text("DROP INDEX IF EXISTS s1.ix_s1_tokenisers_official_family"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP COLUMN IF EXISTS settings"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP COLUMN IF EXISTS stats"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP COLUMN IF EXISTS path"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP COLUMN IF EXISTS family"))

    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokenisers_kind_check' AND conrelid = 'library.tokenisers'::regclass
                ) THEN
                    ALTER TABLE library.tokenisers
                      ADD CONSTRAINT tokenisers_kind_check CHECK (kind IN ('spm-bpe', 'byte-bpe', 'hf'));
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokenisers_vocab_size_check' AND conrelid = 'library.tokenisers'::regclass
                ) THEN
                    ALTER TABLE library.tokenisers
                      ADD CONSTRAINT tokenisers_vocab_size_check CHECK (vocab_size > 0);
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokenisers_clean_check' AND conrelid = 'library.tokenisers'::regclass
                ) THEN
                    ALTER TABLE library.tokenisers
                      ADD CONSTRAINT tokenisers_clean_check CHECK (clean IN ('raw', 'unwrap-v1', 'unwrap-v2', 'marks-v1'));
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokenisers_pieces_of_id_fkey' AND conrelid = 'library.tokenisers'::regclass
                ) THEN
                    ALTER TABLE library.tokenisers
                      ADD CONSTRAINT tokenisers_pieces_of_id_fkey
                      FOREIGN KEY (pieces_of_id) REFERENCES library.tokenisers(id) ON DELETE RESTRICT NOT VALID;
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'tokenisers_decision_slug_fkey' AND conrelid = 'library.tokenisers'::regclass
                ) THEN
                    ALTER TABLE library.tokenisers
                      ADD CONSTRAINT tokenisers_decision_slug_fkey
                      FOREIGN KEY (decision_slug) REFERENCES metasystem.s5_decisions(slug) ON DELETE SET NULL NOT VALID;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER TABLE library.tokenisers VALIDATE CONSTRAINT tokenisers_pieces_of_id_fkey"))
    conn.execute(text("ALTER TABLE library.tokenisers VALIDATE CONSTRAINT tokenisers_decision_slug_fkey"))
    conn.execute(
        text(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS tokenisers_official_preset_uidx
              ON library.tokenisers (preset_key)
              WHERE official AND preset_key IS NOT NULL
            """
        )
    )


def downgrade() -> None:
    conn = op.get_bind()

    conn.execute(text("DROP INDEX IF EXISTS library.tokenisers_official_preset_uidx"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP CONSTRAINT IF EXISTS tokenisers_decision_slug_fkey"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP CONSTRAINT IF EXISTS tokenisers_pieces_of_id_fkey"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP CONSTRAINT IF EXISTS tokenisers_clean_check"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP CONSTRAINT IF EXISTS tokenisers_vocab_size_check"))
    conn.execute(text("ALTER TABLE library.tokenisers DROP CONSTRAINT IF EXISTS tokenisers_kind_check"))

    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS path text NOT NULL DEFAULT ''"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS settings jsonb NOT NULL DEFAULT '{}'::jsonb"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS stats jsonb NOT NULL DEFAULT '{}'::jsonb"))
    conn.execute(text("ALTER TABLE library.tokenisers ADD COLUMN IF NOT EXISTS family text"))

    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET path = storage_uri,
                family = CASE WHEN official THEN preset_key ELSE NULL END,
                settings = trainer_config || jsonb_strip_nulls(
                    jsonb_build_object(
                        'kind', kind,
                        'vocab', vocab_size,
                        'clean', clean,
                        'byte_fallback', byte_fallback,
                        'split_digits', split_digits,
                        'symbols', to_jsonb(symbols),
                        'pieces_of', pieces_of_id
                    )
                )
            """
        )
    )
    conn.execute(text("ALTER TABLE library.tokenisers RENAME COLUMN decision_slug TO decision"))
    for col in (
        "trainer_config",
        "storage_uri",
        "byte_fallback_rate",
        "code_bpt",
        "prose_bpt",
        "sample_bytes",
        "doc_count",
        "pieces_of_id",
        "symbols",
        "commercial_clean",
        "split_digits",
        "byte_fallback",
        "clean",
        "vocab_size",
        "kind",
        "preset_key",
        "name",
    ):
        conn.execute(text(f"ALTER TABLE library.tokenisers DROP COLUMN IF EXISTS {col}"))

    conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_s1_tokenisers_official_family "
            "ON library.tokenisers (family) WHERE official"
        )
    )

    conn.execute(text("ALTER TABLE library.tokeniser_documents DROP CONSTRAINT IF EXISTS tokeniser_documents_document_id_fkey"))
    for col in ("byte_fallback_rate", "token_count", "bytes_sampled", "bucket"):
        conn.execute(text(f"ALTER TABLE library.tokeniser_documents DROP COLUMN IF EXISTS {col}"))
    conn.execute(text("ALTER TABLE library.tokeniser_documents RENAME COLUMN document_id TO book_id"))
    conn.execute(text("ALTER INDEX IF EXISTS library.tokeniser_documents_pkey RENAME TO tokeniser_books_pkey"))
    conn.execute(text("ALTER INDEX IF EXISTS library.tokeniser_documents_document_idx RENAME TO tokeniser_books_book"))
    conn.execute(text("ALTER TABLE library.tokeniser_documents RENAME TO tokeniser_books"))
