"""What alerts have been sent outside the system and when (16 December audit, finding 9), so a persistent fault is
sent once per half hour across the coordinator, the sweep job and every charter, not once per sweep.

Revision ID: s6b7c8d9e0f1
Revises: r5a6b7c8d9e0
Create Date: 2026-12-16 13:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "s6b7c8d9e0f1"
down_revision: str | Sequence[str] | None = "r5a6b7c8d9e0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS metasystem.s5_alert_dedupe (
            key     TEXT PRIMARY KEY,
            sent_at DOUBLE PRECISION NOT NULL
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS metasystem.s5_alert_dedupe")
