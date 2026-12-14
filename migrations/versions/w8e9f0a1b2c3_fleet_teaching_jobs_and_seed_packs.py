"""A founder's seed packs and teaching jobs: `fleet.teaching_seed_packs`, `fleet.teaching_jobs`.

Revision ID: w8e9f0a1b2c3
Revises: v7d8e9f0a1b2
Create Date: 2026-12-03 15:00:00.000000

The Factory teaching plan, Slice 4 (3 December 2026). A seed pack is what a founder uploads for the lessons to stand
on; its text is a file under data/founder_seeds/<owner>/<pack_id>/ and this row is its record: whose it is, what licence
the founder declares for it, its size and its SHA-256. A teaching job is one run of thorp/viable/s1_operations/
teach_worker.py: the teach block it was asked with, the models, where it sails, its stage, what it kept and refused,
and what it cost. Both are owned: every read and write names the account the login cookie proved, as the queue's
lines do (c8d9e0f1a2b3).

A job's stage moves queued -> dispatched -> completed | failed | cancelled; the worker's own stages (generating,
sieving, grading) are in `stats` as it reports them, since the box has no store.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "w8e9f0a1b2c3"
down_revision: str | Sequence[str] | None = "v7d8e9f0a1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "fleet"
OWNER = "public.dash_logins.username"


def upgrade() -> None:
    op.create_table(
        "teaching_seed_packs",
        sa.Column("pack_id", sa.Text(), primary_key=True),
        sa.Column("owner_username", sa.Text(), sa.ForeignKey(OWNER, ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("rights", sa.Text(), nullable=False),
        sa.Column("rows", sa.Integer(), nullable=False),
        sa.Column("chars", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("pack_id ~ '^[0-9A-Z]{26}$'", name="teaching_seed_packs_id_check"),
        sa.CheckConstraint("name <> '' and rights <> ''", name="teaching_seed_packs_named_check"),
        sa.CheckConstraint("rows > 0 and chars > 0", name="teaching_seed_packs_size_check"),
        sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name="teaching_seed_packs_sha_check"),
        sa.UniqueConstraint("owner_username", "sha256", name="teaching_seed_packs_once_each"),
        schema=SCHEMA,
    )
    op.create_index("teaching_seed_packs_owner_idx", "teaching_seed_packs", ["owner_username"], schema=SCHEMA)

    op.create_table(
        "teaching_jobs",
        sa.Column("job_id", sa.Text(), primary_key=True),
        sa.Column("owner_username", sa.Text(), sa.ForeignKey(OWNER, ondelete="CASCADE"), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("tier", sa.Text(), nullable=False),
        sa.Column("student_class_id", sa.Text(), nullable=True),
        sa.Column("student_base_id", sa.Text(), nullable=True),
        sa.Column("student_params_m", sa.Numeric(), nullable=False),
        sa.Column("spec", postgresql.JSONB(), nullable=False),
        sa.Column("teacher_id", sa.Text(), sa.ForeignKey(f"{SCHEMA}.teaching_models.id"), nullable=False),
        sa.Column("grader_id", sa.Text(), sa.ForeignKey(f"{SCHEMA}.teaching_models.id"), nullable=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="queued"),
        sa.Column("stats", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("preview_samples", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("effective_licence", sa.Text(), nullable=False),
        sa.Column("rights", sa.Text(), nullable=False),
        sa.Column("list_path", sa.Text(), nullable=True),
        sa.Column("quote", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("max_cost_usd", sa.Numeric(), nullable=False),
        sa.Column("spent_usd", sa.Numeric(), nullable=False, server_default="0"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("job_id ~ '^[0-9A-Z]{26}$'", name="teaching_jobs_id_check"),
        sa.CheckConstraint("mode in ('preview','full')", name="teaching_jobs_mode_check"),
        sa.CheckConstraint("tier in ('intermediate','advanced')", name="teaching_jobs_tier_check"),
        sa.CheckConstraint("provider in ('vast','au-dc')", name="teaching_jobs_provider_check"),
        sa.CheckConstraint(
            "status in ('queued','dispatched','completed','failed','cancelled')", name="teaching_jobs_status_check"
        ),
        sa.CheckConstraint(
            "effective_licence in ('commercial_clean','commercial_attributed','non_commercial')",
            name="teaching_jobs_licence_check",
        ),
        sa.CheckConstraint("grader_id is null or grader_id <> teacher_id", name="teaching_jobs_grader_check"),
        sa.CheckConstraint("student_params_m > 0", name="teaching_jobs_student_check"),
        sa.CheckConstraint("max_cost_usd > 0 and spent_usd >= 0", name="teaching_jobs_cost_check"),
        sa.CheckConstraint(
            "(status in ('completed','failed','cancelled')) = (finished_at is not null)",
            name="teaching_jobs_finished_check",
        ),
        sa.CheckConstraint("jsonb_typeof(spec) = 'object' and jsonb_typeof(stats) = 'object'",
                           name="teaching_jobs_json_check"),  # fmt: skip
        schema=SCHEMA,
    )
    op.create_index("teaching_jobs_owner_idx", "teaching_jobs", ["owner_username", "created_at"], schema=SCHEMA)
    op.create_index("teaching_jobs_status_idx", "teaching_jobs", ["status"], schema=SCHEMA)


def downgrade() -> None:
    op.drop_table("teaching_jobs", schema=SCHEMA)
    op.drop_table("teaching_seed_packs", schema=SCHEMA)
