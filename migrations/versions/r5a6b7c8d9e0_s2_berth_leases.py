"""The charter's berths as leases in Postgres (16 December audit, finding 1).

Revision ID: r5a6b7c8d9e0
Revises: q4d5e6f7a8b9
Create Date: 2026-12-16 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "r5a6b7c8d9e0"
down_revision: str | Sequence[str] | None = "q4d5e6f7a8b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS metasystem.s2_berth_leases (
            slot        INTEGER PRIMARY KEY,
            run_id      TEXT NOT NULL,
            holder      TEXT NOT NULL,
            acquired_at DOUBLE PRECISION NOT NULL,
            expires_at  DOUBLE PRECISION NOT NULL
        )
        """
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS s2_berth_leases_run_id ON metasystem.s2_berth_leases (run_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS metasystem.s2_berth_leases")
