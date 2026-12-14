"""Add s5.dash_passkey_invites table for one-time terminal passkey enrollment links.

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-11-30 09:25:00.000000
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "c3d4e5f6a7b8"
down_revision = "b2c3d4e5f6a7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS s5.dash_passkey_invites (
                token_hash bytea PRIMARY KEY,
                username text NOT NULL REFERENCES s5.dash_logins(username) ON DELETE CASCADE,
                created_at timestamptz NOT NULL DEFAULT now(),
                expires_at timestamptz NOT NULL,
                used_at timestamptz
            )
            """
        )
    )
    conn.execute(
        text("CREATE INDEX IF NOT EXISTS dash_passkey_invites_user_idx ON s5.dash_passkey_invites (username)")
    )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS s5.dash_passkey_invites"))
