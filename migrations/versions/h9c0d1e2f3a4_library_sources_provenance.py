"""Add distillation/teaching provenance columns to library.sources and seed taught-* vertical packs.

Revision ID: h9c0d1e2f3a4
Revises: g8b9c0d1e2f3
Create Date: 2026-12-07 08:40:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text

revision: str = "h9c0d1e2f3a4"
down_revision: str | Sequence[str] | None = "g8b9c0d1e2f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    from nothingup.corpus import library_sources

    conn = op.get_bind()

    op.add_column(
        "sources",
        sa.Column("origin_kind", sa.Text(), nullable=False, server_default="external"),
        schema="library",
    )
    op.add_column("sources", sa.Column("teacher_model_id", sa.Text(), nullable=True), schema="library")
    op.add_column("sources", sa.Column("grader_model_id", sa.Text(), nullable=True), schema="library")
    op.add_column("sources", sa.Column("teaching_job_id", sa.Text(), nullable=True), schema="library")
    op.add_column("sources", sa.Column("parent_run_id", sa.Text(), nullable=True), schema="library")

    op.create_check_constraint(
        "sources_origin_kind_check",
        "sources",
        "origin_kind IN ('external', 'derived', 'teaching', 'distillation', 'pipeline', 'internal')",
        schema="library",
    )
    op.create_index("sources_origin_kind_idx", "sources", ["origin_kind"], schema="library")

    # Upsert all canonical seeded sources (including updated origin_kind / teacher / grader and taught-* packs)
    seed = library_sources.seed_rows()
    if seed:
        conn.execute(
            text(
                """
                INSERT INTO library.sources (
                    id, name, publisher, publisher_key, licence_id, is_mixed_licence,
                    licence_notes, rights_raw, wing, nation, status, kind, origin_kind,
                    teacher_model_id, grader_model_id, teaching_job_id, parent_run_id,
                    adapter, holds, access, after_rule, url, how, unsigned
                ) VALUES (
                    :id, :name, :publisher, :publisher_key, :licence_id, :is_mixed_licence,
                    :licence_notes, :rights_raw, :wing, :nation, :status, :kind, :origin_kind,
                    :teacher_model_id, :grader_model_id, :teaching_job_id, :parent_run_id,
                    :adapter, :holds, :access, :after_rule, :url, :how, :unsigned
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
                    origin_kind = EXCLUDED.origin_kind,
                    teacher_model_id = COALESCE(EXCLUDED.teacher_model_id, library.sources.teacher_model_id),
                    grader_model_id = COALESCE(EXCLUDED.grader_model_id, library.sources.grader_model_id),
                    teaching_job_id = COALESCE(EXCLUDED.teaching_job_id, library.sources.teaching_job_id),
                    parent_run_id = COALESCE(EXCLUDED.parent_run_id, library.sources.parent_run_id),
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

    # Classify any existing dynamic user-pack-* or taught-* sources
    conn.execute(
        text(
            "UPDATE library.sources SET origin_kind = 'pipeline'"
            " WHERE id LIKE 'user-pack-%' AND origin_kind = 'external'"
        )
    )
    conn.execute(
        text(
            "UPDATE library.sources SET origin_kind = 'teaching'"
            " WHERE id LIKE 'taught-%' AND origin_kind = 'external'"
        )
    )
    conn.execute(text("ANALYZE library.sources"))


def downgrade() -> None:
    op.drop_index("sources_origin_kind_idx", table_name="sources", schema="library")
    op.drop_constraint("sources_origin_kind_check", "sources", schema="library", type_="check")
    op.drop_column("sources", "parent_run_id", schema="library")
    op.drop_column("sources", "teaching_job_id", schema="library")
    op.drop_column("sources", "grader_model_id", schema="library")
    op.drop_column("sources", "teacher_model_id", schema="library")
    op.drop_column("sources", "origin_kind", schema="library")
