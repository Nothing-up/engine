"""Add live voyage phase telemetry to s2_at_sea and sanitized error_tail to s2_queue_history.

Revision ID: q4d5e6f7a8b9
Revises: p3c4d5e6f7a8
Create Date: 2026-12-15 20:30:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "q4d5e6f7a8b9"
down_revision: str | Sequence[str] | None = "p3c4d5e6f7a8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE metasystem.s2_at_sea ADD COLUMN IF NOT EXISTS phase TEXT")
    op.execute("ALTER TABLE metasystem.s2_at_sea ADD COLUMN IF NOT EXISTS phase_detail TEXT")
    op.execute("ALTER TABLE metasystem.s2_at_sea ADD COLUMN IF NOT EXISTS instance_id BIGINT")
    op.execute("ALTER TABLE metasystem.s2_at_sea ADD COLUMN IF NOT EXISTS gpu_name TEXT")
    op.execute("ALTER TABLE metasystem.s2_at_sea ADD COLUMN IF NOT EXISTS dph DOUBLE PRECISION")
    op.execute("ALTER TABLE metasystem.s2_at_sea ADD COLUMN IF NOT EXISTS phase_updated_at TIMESTAMPTZ")
    op.execute("ALTER TABLE metasystem.s2_queue_history ADD COLUMN IF NOT EXISTS error_tail TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE metasystem.s2_queue_history DROP COLUMN IF EXISTS error_tail")
    op.execute("ALTER TABLE metasystem.s2_at_sea DROP COLUMN IF EXISTS phase_updated_at")
    op.execute("ALTER TABLE metasystem.s2_at_sea DROP COLUMN IF EXISTS dph")
    op.execute("ALTER TABLE metasystem.s2_at_sea DROP COLUMN IF EXISTS gpu_name")
    op.execute("ALTER TABLE metasystem.s2_at_sea DROP COLUMN IF EXISTS instance_id")
    op.execute("ALTER TABLE metasystem.s2_at_sea DROP COLUMN IF EXISTS phase_detail")
    op.execute("ALTER TABLE metasystem.s2_at_sea DROP COLUMN IF EXISTS phase")
