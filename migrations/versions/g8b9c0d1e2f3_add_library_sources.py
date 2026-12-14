"""Create library.sources with canonical licence_id, FK from library.documents, and source-licence inheritance trigger.

Revision ID: g8b9c0d1e2f3
Revises: f7a8b9c0d1e2
Create Date: 2026-12-07 08:25:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text

revision: str = "g8b9c0d1e2f3"
down_revision: str | Sequence[str] | None = "f7a8b9c0d1e2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    from nothingup.corpus import library_sources

    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = 0"))

    # 1. Create library.sources table
    op.create_table(
        "sources",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("publisher", sa.Text(), nullable=False, server_default=""),
        sa.Column("publisher_key", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "licence_id",
            sa.Text(),
            sa.ForeignKey("library.licences.id"),
            nullable=False,
            server_default="unprovenanced",
        ),
        sa.Column("is_mixed_licence", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("licence_notes", sa.Text(), nullable=False, server_default=""),
        sa.Column("rights_raw", sa.Text(), nullable=False, server_default=""),
        sa.Column("wing", sa.Text(), nullable=True),
        sa.Column("nation", sa.Text(), nullable=False, server_default=""),
        sa.Column("status", sa.Text(), nullable=False, server_default="admitted"),
        sa.Column("kind", sa.Text(), nullable=False, server_default=""),
        sa.Column("adapter", sa.Text(), nullable=False, server_default=""),
        sa.Column("holds", sa.Text(), nullable=False, server_default=""),
        sa.Column("access", sa.Text(), nullable=False, server_default=""),
        sa.Column("after_rule", sa.Text(), nullable=False, server_default=""),
        sa.Column("url", sa.Text(), nullable=False, server_default=""),
        sa.Column("how", sa.Text(), nullable=False, server_default=""),
        sa.Column("unsigned", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="library",
    )
    op.create_index("sources_licence_idx", "sources", ["licence_id"], schema="library")
    op.create_index("sources_status_idx", "sources", ["status"], schema="library")
    op.create_index("sources_wing_idx", "sources", ["wing"], schema="library")

    # 2. Seed all canonical sources idempotently
    seed = library_sources.seed_rows()
    if seed:
        conn.execute(
            text(
                """
                INSERT INTO library.sources (
                    id, name, publisher, publisher_key, licence_id, is_mixed_licence,
                    licence_notes, rights_raw, wing, nation, status, kind, adapter,
                    holds, access, after_rule, url, how, unsigned
                ) VALUES (
                    :id, :name, :publisher, :publisher_key, :licence_id, :is_mixed_licence,
                    :licence_notes, :rights_raw, :wing, :nation, :status, :kind, :adapter,
                    :holds, :access, :after_rule, :url, :how, :unsigned
                )
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    publisher = EXCLUDED.publisher,
                    publisher_key = EXCLUDED.publisher_key,
                    licence_id = EXCLUDED.licence_id,
                    is_mixed_licence = EXCLUDED.is_mixed_licence,
                    licence_notes = EXCLUDED.licence_notes,
                    rights_raw = EXCLUDED.rights_raw,
                    wing = EXCLUDED.wing,
                    nation = EXCLUDED.nation,
                    status = EXCLUDED.status,
                    kind = EXCLUDED.kind,
                    adapter = EXCLUDED.adapter,
                    holds = EXCLUDED.holds,
                    access = EXCLUDED.access,
                    after_rule = EXCLUDED.after_rule,
                    url = EXCLUDED.url,
                    how = EXCLUDED.how,
                    unsigned = EXCLUDED.unsigned,
                    updated_at = now()
                """
            ),
            seed,
        )

    # 3. Backfill any uncatalogued source already referenced by library.documents so the FK never fails
    conn.execute(
        text(
            """
            INSERT INTO library.sources (id, name, licence_id, is_mixed_licence, status, kind)
            SELECT d.source,
                   d.source,
                   CASE WHEN count(DISTINCT d.licence_id) = 1 THEN min(d.licence_id) ELSE 'unprovenanced' END,
                   count(DISTINCT d.licence_id) > 1,
                   'internal',
                   'backfill'
            FROM library.documents d
            LEFT JOIN library.sources s ON s.id = d.source
            WHERE s.id IS NULL
            GROUP BY d.source
            ON CONFLICT (id) DO NOTHING
            """
        )
    )

    # 4. Repair unprovenanced drift on library.documents for single-licence sources
    conn.execute(
        text(
            """
            UPDATE library.documents d
            SET licence_id = s.licence_id
            FROM library.sources s
            WHERE s.id = d.source
              AND d.licence_id = 'unprovenanced'
              AND NOT s.is_mixed_licence
              AND s.licence_id <> 'unprovenanced'
            """
        )
    )

    # 5. Enforce FK from library.documents.source -> library.sources.id
    op.create_foreign_key(
        "documents_source_fkey",
        "documents",
        "sources",
        ["source"],
        ["id"],
        source_schema="library",
        referent_schema="library",
        ondelete="RESTRICT",
    )

    # 6. Auto-inherit source licence on insert/update when a single-licence source doc arrives unprovenanced
    conn.execute(
        text(
            """
            CREATE OR REPLACE FUNCTION library.documents_inherit_source_licence()
            RETURNS trigger
            LANGUAGE plpgsql AS $$
            DECLARE
                src_lic text;
                src_mixed boolean;
            BEGIN
                IF NEW.licence_id IS NULL OR NEW.licence_id = '' OR NEW.licence_id = 'unprovenanced' THEN
                    SELECT s.licence_id, s.is_mixed_licence
                      INTO src_lic, src_mixed
                      FROM library.sources s
                     WHERE s.id = NEW.source;
                    IF FOUND AND NOT src_mixed AND src_lic IS NOT NULL AND src_lic <> 'unprovenanced' THEN
                        NEW.licence_id := src_lic;
                    END IF;
                END IF;
                RETURN NEW;
            END;
            $$;
            """
        )
    )
    conn.execute(
        text(
            """
            DROP TRIGGER IF EXISTS trg_documents_inherit_source_licence ON library.documents;
            CREATE TRIGGER trg_documents_inherit_source_licence
            BEFORE INSERT OR UPDATE OF source, licence_id ON library.documents
            FOR EACH ROW
            EXECUTE FUNCTION library.documents_inherit_source_licence();
            """
        )
    )
    conn.execute(text("ANALYZE library.sources"))


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TRIGGER IF EXISTS trg_documents_inherit_source_licence ON library.documents"))
    conn.execute(text("DROP FUNCTION IF EXISTS library.documents_inherit_source_licence()"))
    op.drop_constraint("documents_source_fkey", "documents", schema="library", type_="foreignkey")
    op.drop_index("sources_wing_idx", table_name="sources", schema="library")
    op.drop_index("sources_status_idx", table_name="sources", schema="library")
    op.drop_index("sources_licence_idx", table_name="sources", schema="library")
    op.drop_table("sources", schema="library")
