"""Consolidate library.licences & groups, rename library.books -> library.documents, add fleet.run_documents, and drop obsolete branches/variations/configs.

Revision ID: x9f0a1b2c3d4
Revises: w8e9f0a1b2c3
Create Date: 2026-12-06 10:28:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

revision: str = "x9f0a1b2c3d4"
down_revision: str | Sequence[str] | None = "w8e9f0a1b2c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    from nothingup.corpus import licences as lic_mod

    conn = op.get_bind()

    # ---- 1. Drop obsolete Ogden-era branch / variation / config / selection / measure tables -----------------
    conn.execute(text("DROP TABLE IF EXISTS library.configs CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.variations CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.branches CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.book_selections CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.book_measures CASCADE"))

    # ---- 2. Create library.licences, library.licence_groups, library.licence_group_members ------------------
    op.create_table(
        "licences",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("spdx", sa.Text(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("short_label", sa.Text(), nullable=False),
        sa.Column("reader_label", sa.Text(), nullable=False),
        sa.Column("commercial_allowed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("requires_attribution", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("share_alike", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("no_derivatives", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("kindle_redistributable", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("readable_on_site", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("posture", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False, server_default=""),
        sa.Column("nuances", sa.Text(), nullable=False, server_default=""),
        sa.CheckConstraint(
            "posture IN ('commercial_clean', 'commercial_attributed', 'non_commercial', 'unprovenanced')",
            name="licences_posture_check",
        ),
        schema="library",
    )

    op.create_table(
        "licence_groups",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("badge", sa.Text(), nullable=False, server_default=""),
        sa.Column("commercial_allowed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("summary", sa.Text(), nullable=False, server_default=""),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        schema="library",
    )

    op.create_table(
        "licence_group_members",
        sa.Column(
            "group_id",
            sa.Text(),
            sa.ForeignKey("library.licence_groups.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "licence_id",
            sa.Text(),
            sa.ForeignKey("library.licences.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        schema="library",
    )
    op.create_index("licence_group_members_licence_idx", "licence_group_members", ["licence_id"], schema="library")

    # Seed licences, groups, and group memberships idempotently
    for lic in lic_mod.LICENCES_SEED:
        conn.execute(
            text(
                """
                INSERT INTO library.licences (
                    id, spdx, name, short_label, reader_label,
                    commercial_allowed, requires_attribution, share_alike, no_derivatives,
                    kindle_redistributable, readable_on_site, posture, url, nuances
                ) VALUES (
                    :id, :spdx, :name, :short_label, :reader_label,
                    :commercial_allowed, :requires_attribution, :share_alike, :no_derivatives,
                    :kindle_redistributable, :readable_on_site, :posture, :url, :nuances
                )
                ON CONFLICT (id) DO UPDATE SET
                    spdx = EXCLUDED.spdx,
                    name = EXCLUDED.name,
                    short_label = EXCLUDED.short_label,
                    reader_label = EXCLUDED.reader_label,
                    commercial_allowed = EXCLUDED.commercial_allowed,
                    requires_attribution = EXCLUDED.requires_attribution,
                    share_alike = EXCLUDED.share_alike,
                    no_derivatives = EXCLUDED.no_derivatives,
                    kindle_redistributable = EXCLUDED.kindle_redistributable,
                    readable_on_site = EXCLUDED.readable_on_site,
                    posture = EXCLUDED.posture,
                    url = EXCLUDED.url,
                    nuances = EXCLUDED.nuances
                """
            ),
            lic.as_dict(),
        )

    for grp in lic_mod.LICENCE_GROUPS_SEED:
        conn.execute(
            text(
                """
                INSERT INTO library.licence_groups (id, label, badge, commercial_allowed, summary, description)
                VALUES (:id, :label, :badge, :commercial_allowed, :summary, :description)
                ON CONFLICT (id) DO UPDATE SET
                    label = EXCLUDED.label,
                    badge = EXCLUDED.badge,
                    commercial_allowed = EXCLUDED.commercial_allowed,
                    summary = EXCLUDED.summary,
                    description = EXCLUDED.description
                """
            ),
            grp.as_dict(),
        )

    for gid, member_ids in lic_mod.GROUP_MEMBERS_SEED.items():
        for lid in member_ids:
            conn.execute(
                text(
                    """
                    INSERT INTO library.licence_group_members (group_id, licence_id)
                    VALUES (:gid, :lid)
                    ON CONFLICT DO NOTHING
                    """
                ),
                {"gid": gid, "lid": lid},
            )

    # ---- 3. Rename library.books -> library.documents & add licence_id, wing, collection --------------------
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF to_regclass('library.books') IS NOT NULL AND to_regclass('library.documents') IS NULL THEN
                    ALTER TABLE library.books RENAME TO documents;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER INDEX IF EXISTS library.books_pkey RENAME TO documents_pkey"))
    conn.execute(text("ALTER INDEX IF EXISTS library.books_source RENAME TO documents_source"))
    conn.execute(text("ALTER INDEX IF EXISTS library.books_sha1 RENAME TO documents_sha1"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'books_filetype_check'
                      AND conrelid = 'library.documents'::regclass
                ) THEN
                    ALTER TABLE library.documents RENAME CONSTRAINT books_filetype_check TO documents_filetype_check;
                END IF;
            END $$;
            """
        )
    )

    conn.execute(text("ALTER TABLE library.documents ADD COLUMN IF NOT EXISTS licence_id text"))
    conn.execute(text("ALTER TABLE library.documents ADD COLUMN IF NOT EXISTS wing text"))
    conn.execute(text("ALTER TABLE library.documents ADD COLUMN IF NOT EXISTS collection text"))
    conn.execute(text("ALTER TABLE library.documents ADD COLUMN IF NOT EXISTS storage_uri text NOT NULL DEFAULT ''"))
    conn.execute(text("ALTER TABLE library.documents ADD COLUMN IF NOT EXISTS is_held_out boolean NOT NULL DEFAULT false"))

    # Backfill licence_id from rights (including legacy aliases) and source defaults
    alias_pairs = list(lic_mod.LEGACY_ALIASES.items())
    for raw_alias, canonical_id in alias_pairs:
        conn.execute(
            text("UPDATE library.documents SET licence_id = :cid WHERE rights = :raw AND licence_id IS NULL"),
            {"raw": raw_alias, "cid": canonical_id},
        )
    conn.execute(
        text(
            """
            UPDATE library.documents d
            SET licence_id = l.id
            FROM library.licences l
            WHERE d.licence_id IS NULL
              AND lower(btrim(d.rights)) = l.id
            """
        )
    )
    for src_key, default_lid in lic_mod.SOURCE_DEFAULT_LICENCE.items():
        conn.execute(
            text("UPDATE library.documents SET licence_id = :lid WHERE licence_id IS NULL AND source = :src"),
            {"src": src_key, "lid": default_lid},
        )
    conn.execute(text("UPDATE library.documents SET licence_id = 'unprovenanced' WHERE licence_id IS NULL"))

    for src_key, default_wing in lic_mod.SOURCE_DEFAULT_WING.items():
        conn.execute(
            text("UPDATE library.documents SET wing = :wing WHERE wing IS NULL AND source = :src"),
            {"src": src_key, "wing": default_wing},
        )

    conn.execute(text("ALTER TABLE library.documents ALTER COLUMN licence_id SET DEFAULT 'unprovenanced'"))
    conn.execute(text("ALTER TABLE library.documents ALTER COLUMN licence_id SET NOT NULL"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'documents_licence_id_fkey'
                      AND conrelid = 'library.documents'::regclass
                ) THEN
                    ALTER TABLE library.documents
                      ADD CONSTRAINT documents_licence_id_fkey
                      FOREIGN KEY (licence_id) REFERENCES library.licences(id) NOT VALID;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER TABLE library.documents VALIDATE CONSTRAINT documents_licence_id_fkey"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS documents_licence_idx ON library.documents (licence_id)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS documents_wing_idx ON library.documents (wing)"))

    # Refresh library.corpus_books view onto library.documents and expose library.corpus_documents
    conn.execute(text("DROP VIEW IF EXISTS library.corpus_books"))
    conn.execute(
        text(
            """
            CREATE VIEW library.corpus_books AS
            SELECT DISTINCT cl.corpus,
                   d.id AS book,
                   d.language,
                   d.nation,
                   d."set",
                   d.filetype
            FROM library.corpus_lists cl
            JOIN library.list_rows lr ON lr.list = cl.list_path
            JOIN library.documents d ON d.id = lr.book
            """
        )
    )
    conn.execute(text("DROP VIEW IF EXISTS library.corpus_documents"))
    conn.execute(
        text(
            """
            CREATE VIEW library.corpus_documents AS
            SELECT DISTINCT cl.corpus,
                   d.id AS document_id,
                   d.language,
                   d.nation,
                   d."set",
                   d.filetype,
                   d.licence_id,
                   d.wing
            FROM library.corpus_lists cl
            JOIN library.list_rows lr ON lr.list = cl.list_path
            JOIN library.documents d ON d.id = lr.book
            """
        )
    )

    # ---- 3b. Rename library.book_metadata -> library.document_metadata (keyed by document_id, no dup license)
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF to_regclass('library.book_metadata') IS NOT NULL
                   AND to_regclass('library.document_metadata') IS NULL THEN
                    ALTER TABLE library.book_metadata RENAME TO document_metadata;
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
                      AND table_name = 'document_metadata'
                      AND column_name = 'book_id'
                ) THEN
                    ALTER TABLE library.document_metadata RENAME COLUMN book_id TO document_id;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER INDEX IF EXISTS library.book_metadata_pkey RENAME TO document_metadata_pkey"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'book_metadata_book_id_fkey'
                      AND conrelid = 'library.document_metadata'::regclass
                ) THEN
                    ALTER TABLE library.document_metadata
                      RENAME CONSTRAINT book_metadata_book_id_fkey TO document_metadata_document_id_fkey;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER TABLE library.document_metadata DROP COLUMN IF EXISTS license"))

    # ---- 3c. Link Postgres documents to Hugging Face tokenised shards (library.document_shards) -------------
    op.create_table(
        "document_shards",
        sa.Column(
            "document_id",
            sa.Text(),
            sa.ForeignKey("library.documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "tokeniser_id",
            sa.Text(),
            sa.ForeignKey("library.tokenisers.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("shard_uri", sa.Text(), nullable=False),
        sa.Column("chunk_uri", sa.Text(), nullable=False, server_default=""),
        sa.Column("token_count", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("byte_size", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("sha256", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="library",
    )
    op.create_index("document_shards_tokeniser_idx", "document_shards", ["tokeniser_id"], schema="library")

    # ---- 4. Create fleet.run_documents and backfill from fleet.run_stages + library.list_rows ---------------
    op.create_table(
        "run_documents",
        sa.Column("run_id", sa.Text(), sa.ForeignKey("fleet.runs.run_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("phase", sa.Text(), nullable=False, server_default="pretraining", primary_key=True),
        sa.Column("stage_name", sa.Text(), nullable=False, server_default="main", primary_key=True),
        sa.Column(
            "document_id",
            sa.Text(),
            sa.ForeignKey("library.documents.id", ondelete="RESTRICT"),
            primary_key=True,
        ),
        sa.Column("wing", sa.Text(), nullable=True),
        sa.Column("weight", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("passes", sa.Float(), nullable=False, server_default="1.0"),
        schema="fleet",
    )
    op.create_index("run_documents_document_idx", "run_documents", ["document_id"], schema="fleet")
    op.create_index("run_documents_run_wing_idx", "run_documents", ["run_id", "wing"], schema="fleet")

    conn.execute(
        text(
            """
            INSERT INTO fleet.run_documents (run_id, phase, stage_name, document_id, wing, weight, passes)
            SELECT DISTINCT ON (rs.run_id, rs.phase, rs.name, d.id)
                   rs.run_id,
                   rs.phase,
                   rs.name,
                   d.id,
                   d.wing,
                   1.0,
                   GREATEST(COALESCE(rs.passes, 1), 1)::double precision
            FROM fleet.run_stages rs
            JOIN library.list_rows lr ON lr.list = rs.list_path
            JOIN library.documents d ON d.id = lr.book
            WHERE rs.list_path IS NOT NULL AND lr.book IS NOT NULL
            ON CONFLICT DO NOTHING
            """
        )
    )


def downgrade() -> None:
    conn = op.get_bind()

    op.drop_table("run_documents", schema="fleet")
    op.drop_table("document_shards", schema="library")

    # Restore library.book_metadata
    conn.execute(text("ALTER TABLE library.document_metadata ADD COLUMN IF NOT EXISTS license text DEFAULT 'unknown'"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'document_metadata_document_id_fkey'
                      AND conrelid = 'library.document_metadata'::regclass
                ) THEN
                    ALTER TABLE library.document_metadata
                      RENAME CONSTRAINT document_metadata_document_id_fkey TO book_metadata_book_id_fkey;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER INDEX IF EXISTS library.document_metadata_pkey RENAME TO book_metadata_pkey"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = 'library'
                      AND table_name = 'document_metadata'
                      AND column_name = 'document_id'
                ) THEN
                    ALTER TABLE library.document_metadata RENAME COLUMN document_id TO book_id;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF to_regclass('library.document_metadata') IS NOT NULL
                   AND to_regclass('library.book_metadata') IS NULL THEN
                    ALTER TABLE library.document_metadata RENAME TO book_metadata;
                END IF;
            END $$;
            """
        )
    )

    conn.execute(text("DROP VIEW IF EXISTS library.corpus_documents"))
    conn.execute(text("DROP VIEW IF EXISTS library.corpus_books"))

    conn.execute(text("DROP INDEX IF EXISTS library.documents_wing_idx"))
    conn.execute(text("DROP INDEX IF EXISTS library.documents_licence_idx"))
    conn.execute(text("ALTER TABLE library.documents DROP CONSTRAINT IF EXISTS documents_licence_id_fkey"))
    conn.execute(text("ALTER TABLE library.documents DROP COLUMN IF EXISTS is_held_out"))
    conn.execute(text("ALTER TABLE library.documents DROP COLUMN IF EXISTS storage_uri"))
    conn.execute(text("ALTER TABLE library.documents DROP COLUMN IF EXISTS collection"))
    conn.execute(text("ALTER TABLE library.documents DROP COLUMN IF EXISTS wing"))
    conn.execute(text("ALTER TABLE library.documents DROP COLUMN IF EXISTS licence_id"))

    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'documents_filetype_check'
                      AND conrelid = 'library.documents'::regclass
                ) THEN
                    ALTER TABLE library.documents RENAME CONSTRAINT documents_filetype_check TO books_filetype_check;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(text("ALTER INDEX IF EXISTS library.documents_sha1 RENAME TO books_sha1"))
    conn.execute(text("ALTER INDEX IF EXISTS library.documents_source RENAME TO books_source"))
    conn.execute(text("ALTER INDEX IF EXISTS library.documents_pkey RENAME TO books_pkey"))
    conn.execute(
        text(
            """
            DO $$ BEGIN
                IF to_regclass('library.documents') IS NOT NULL AND to_regclass('library.books') IS NULL THEN
                    ALTER TABLE library.documents RENAME TO books;
                END IF;
            END $$;
            """
        )
    )
    conn.execute(
        text(
            """
            CREATE VIEW library.corpus_books AS
            SELECT DISTINCT cl.corpus,
                   b.id AS book,
                   b.language,
                   b.nation,
                   b."set",
                   b.filetype
            FROM library.corpus_lists cl
            JOIN library.list_rows lr ON lr.list = cl.list_path
            JOIN library.books b ON b.id = lr.book
            """
        )
    )

    op.drop_table("licence_group_members", schema="library")
    op.drop_table("licence_groups", schema="library")
    op.drop_table("licences", schema="library")

    op.create_table(
        "branches",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False, server_default=""),
        sa.Column("ordinal", sa.Integer(), nullable=False, server_default="0"),
        schema="library",
    )
    op.create_table(
        "variations",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("branch_key", sa.Text(), sa.ForeignKey("library.branches.key", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("about", sa.Text(), nullable=False, server_default=""),
        sa.Column("ordinal", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("list_path", sa.Text(), nullable=True),
        sa.Column("spec", postgresql.JSONB(), nullable=True),
        sa.Column("is_all", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("derived_from", sa.Text(), nullable=True),
        sa.Column("draft", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        schema="library",
    )
    op.create_table(
        "configs",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("branch_key", sa.Text(), sa.ForeignKey("library.branches.key", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("about", sa.Text(), nullable=False, server_default=""),
        sa.Column("choices", postgresql.JSONB(), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("created_by", sa.Text(), nullable=False, server_default=""),
        schema="library",
    )
    op.create_index("library_configs_branch", "configs", ["branch_key", sa.text("created_at DESC")], schema="library")

    op.create_table(
        "book_measures",
        sa.Column("book_id", sa.Text(), sa.ForeignKey("library.books.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("repeat_rate", sa.Float(), nullable=True),
        sa.Column("variety", sa.Float(), nullable=True),
        sa.Column("words", sa.Integer(), nullable=True),
        sa.Column("name_repeat", sa.Float(), nullable=True),
        sa.Column("name_density", sa.Float(), nullable=True),
        schema="library",
    )
    op.create_index("book_measures_book", "book_measures", ["book_id"], schema="library")
    op.create_table(
        "book_selections",
        sa.Column("name", sa.Text(), primary_key=True),
        sa.Column("params", postgresql.JSONB(), nullable=False),
        sa.Column("list_path", sa.Text(), nullable=True),
        sa.Column("list_sha1", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="library",
    )
