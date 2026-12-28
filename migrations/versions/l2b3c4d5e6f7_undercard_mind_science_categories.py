"""Add mind-science, steering, creativity, and head-census benchmark categories.

Revision ID: l2b3c4d5e6f7
Revises: k1a2b3c4d5e6
Create Date: 2026-12-28 00:45:00.000000

Adds `'attractors'`, `'creativity'`, `'heads'`, and `'steerability'` to
`fleet.benchmark_category` for the 8-round Non-Title Undercard expansion.
PostgreSQL requires `ALTER TYPE ... ADD VALUE` to execute outside a
transaction block, so each statement runs under `autocommit_block()`.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "l2b3c4d5e6f7"
down_revision: str | Sequence[str] | None = "k1a2b3c4d5e6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_CATEGORIES: tuple[str, ...] = (
    "attractors",
    "creativity",
    "heads",
    "steerability",
)


def upgrade() -> None:
    with op.get_context().autocommit_block():
        for category in _NEW_CATEGORIES:
            op.execute(
                sa.text(
                    f"ALTER TYPE fleet.benchmark_category ADD VALUE IF NOT EXISTS '{category}'"
                )
            )


def downgrade() -> None:
    # PostgreSQL does not safely support removing values from an existing enum type.
    # Leaving the added enum labels in place preserves existing rows and rollback safety.
    pass
