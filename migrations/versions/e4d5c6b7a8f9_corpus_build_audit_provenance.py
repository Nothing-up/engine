"""Add audit provenance columns to library.corpus_build_sources and library.corpus_build_audit view.

Revision ID: e4d5c6b7a8f9
Revises: d3b4c5e6f7a8
"""

from alembic import op

revision = "e4d5c6b7a8f9"
down_revision = "d3b4c5e6f7a8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE library.corpus_build_sources
            ADD COLUMN IF NOT EXISTS licence_id text,
            ADD COLUMN IF NOT EXISTS tokens bigint,
            ADD COLUMN IF NOT EXISTS documents bigint,
            ADD COLUMN IF NOT EXISTS source_url text,
            ADD COLUMN IF NOT EXISTS notes text
        """
    )

    op.execute(
        """
        CREATE OR REPLACE VIEW library.corpus_build_audit AS
        SELECT
            cb.id AS corpus_build_id,
            cb.name AS build_name,
            cb.kind AS build_kind,
            cb.asset_uri,
            cb.manifest_uri,
            cb.sha256 AS build_sha256,
            cb.tokens AS build_tokens,
            cb.documents AS build_documents,
            cb.tokeniser_id,
            cbs.source_key,
            cbs.label AS source_label,
            cbs.share,
            cbs.wing_key,
            cbs.room_key,
            cbs.bookcase_key,
            COALESCE(cbs.licence_id, ls.licence_id) AS licence_id,
            lic.short_label AS licence_label,
            lic.commercial_allowed,
            cbs.tokens AS source_tokens,
            cbs.documents AS source_documents,
            COALESCE(cbs.source_url, ls.url) AS source_url,
            cbs.notes
        FROM library.corpus_builds cb
        JOIN library.corpus_build_sources cbs
            ON cbs.corpus_build_id = cb.id
        LEFT JOIN library.sources ls
            ON ls.id = cbs.source_key
        LEFT JOIN library.licences lic
            ON lic.id = COALESCE(cbs.licence_id, ls.licence_id)
        """
    )


def downgrade() -> None:
    op.execute("DROP VIEW IF EXISTS library.corpus_build_audit")
    op.execute(
        """
        ALTER TABLE library.corpus_build_sources
            DROP COLUMN IF EXISTS notes,
            DROP COLUMN IF EXISTS source_url,
            DROP COLUMN IF EXISTS documents,
            DROP COLUMN IF EXISTS tokens,
            DROP COLUMN IF EXISTS licence_id
        """
    )
