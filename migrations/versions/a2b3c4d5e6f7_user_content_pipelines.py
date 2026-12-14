"""User content & regional shard pipelines: `fleet.content_pipelines`.

Revision ID: a2b3c4d5e6f7
Revises: a2c3d4e5f6a7
Create Date: 2026-12-06 20:10:00.000000

Allows logged-in accounts (`public.dash_logins.username`) to define custom or regional domain pipelines
(e.g. US Healthcare: OpenFDA, CMS/ICD-10, NLM MedlinePlus, ClinicalTrials.gov, PubMed Central OA, HF datasets,
GitHub docs, HTTPS feeds, or uploaded files), run decontamination + tokenisation, and push `.npy` + `.bytes`
chunks directly into Hugging Face shard buckets (`hf://buckets/...`) linked in `library.document_shards`.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a2b3c4d5e6f7"
down_revision: str | Sequence[str] | None = "a2c3d4e5f6a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "fleet"
OWNER = "public.dash_logins.username"


def upgrade() -> None:
    op.create_table(
        "content_pipelines",
        sa.Column("pipeline_id", sa.Text(), primary_key=True),
        sa.Column("owner_username", sa.Text(), sa.ForeignKey(OWNER, ondelete="CASCADE"), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("template_id", sa.Text(), nullable=True),
        sa.Column("vertical", sa.Text(), nullable=False, server_default="health"),
        sa.Column("region", sa.Text(), nullable=False, server_default="US"),
        sa.Column("wing", sa.Text(), nullable=False, server_default="knowledge"),
        sa.Column("licence_id", sa.Text(), nullable=False, server_default="cc-by-4.0"),
        sa.Column("visibility", sa.Text(), nullable=False, server_default="private"),
        sa.Column("target_sizes", postgresql.JSONB(), nullable=False, server_default=sa.text("'[\"70m\"]'::jsonb")),
        sa.Column("custom_hf_uri", sa.Text(), nullable=True),
        sa.Column("sources", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("status", sa.Text(), nullable=False, server_default="draft"),
        sa.Column("stats", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("shard_manifests", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("last_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("name <> '' and slug <> ''", name="content_pipelines_named_check"),
        sa.CheckConstraint("visibility in ('private','shared')", name="content_pipelines_visibility_check"),
        sa.CheckConstraint(
            "status in ('draft','running','sharded','failed')",
            name="content_pipelines_status_check",
        ),
        sa.CheckConstraint(
            "wing in ('english','knowledge','skills','conversation','character')",
            name="content_pipelines_wing_check",
        ),
        sa.UniqueConstraint("owner_username", "slug", name="content_pipelines_owner_slug_uniq"),
        schema=SCHEMA,
    )
    op.create_index("content_pipelines_owner_idx", "content_pipelines", ["owner_username", "updated_at"], schema=SCHEMA)
    op.create_index("content_pipelines_vis_idx", "content_pipelines", ["visibility", "status"], schema=SCHEMA)


def downgrade() -> None:
    op.drop_table("content_pipelines", schema=SCHEMA)
