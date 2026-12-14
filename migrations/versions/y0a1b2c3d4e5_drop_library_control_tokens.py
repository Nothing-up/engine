"""Drop obsolete library.control_tokens and library.control_token_classes tables.

Revision ID: y0a1b2c3d4e5
Revises: x9f0a1b2c3d4
Create Date: 2026-12-06 11:05:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text

revision: str = "y0a1b2c3d4e5"
down_revision: str | Sequence[str] | None = "x9f0a1b2c3d4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS library.control_tokens CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.control_token_classes CASCADE"))


def downgrade() -> None:
    op.create_table(
        "control_token_classes",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("about", sa.Text(), nullable=False, server_default=""),
        sa.Column("ordinal", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_special", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        schema="library",
    )
    op.create_table(
        "control_tokens",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column(
            "class_key",
            sa.Text(),
            sa.ForeignKey("library.control_token_classes.key", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("about", sa.Text(), nullable=False, server_default=""),
        sa.Column("ordinal", sa.Integer(), nullable=False, server_default="0"),
        schema="library",
    )
    op.create_index("control_tokens_class", "control_tokens", ["class_key"], schema="library")
