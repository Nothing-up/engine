"""Drop deprecated console.chat_notes and console.chat_questions tables.

Revision ID: c4d5e6f7a8b9
Revises: b3c4d5e6f7a8
Create Date: 2026-12-07 07:46:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

revision: str = "c4d5e6f7a8b9"
down_revision: str | Sequence[str] | None = "b3c4d5e6f7a8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS console.chat_notes CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS console.chat_questions CASCADE"))


def downgrade() -> None:
    op.create_table(
        "chat_notes",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("session_id", sa.Text(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=True),
        sa.Column("model_key", sa.Text(), nullable=True),
        sa.Column("model_label", sa.Text(), nullable=True),
        sa.Column("run", sa.Text(), nullable=True),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("thinking", sa.Text(), nullable=True),
        sa.Column("conversation", postgresql.JSONB(), nullable=True),
        schema="console",
    )
    op.create_index(
        "chat_notes_model",
        "chat_notes",
        ["model_key", sa.text("created_at DESC")],
        schema="console",
    )
    op.create_index(
        "chat_notes_session",
        "chat_notes",
        ["session_id", sa.text("created_at DESC")],
        schema="console",
    )

    op.create_table(
        "chat_questions",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("folder", sa.Text(), nullable=False, server_default="inbox"),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=True),
        schema="console",
    )
    op.create_index(
        "chat_questions_folder",
        "chat_questions",
        ["folder", sa.text("created_at DESC")],
        schema="console",
    )
