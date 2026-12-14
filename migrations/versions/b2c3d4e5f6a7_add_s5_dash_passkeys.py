"""Add s5.dash_passkeys table for dashboard WebAuthn passkeys.

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-11-30 09:13:00.000000
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "b2c3d4e5f6a7"
down_revision = "a1b2c3d4e5f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS s5.dash_passkeys (
                credential_id bytea PRIMARY KEY,
                username text NOT NULL REFERENCES s5.dash_logins(username) ON DELETE CASCADE,
                public_key bytea NOT NULL,
                sign_count integer NOT NULL DEFAULT 0 CHECK (sign_count >= 0),
                label text NOT NULL DEFAULT '',
                transports text[] NOT NULL DEFAULT '{}',
                backup_eligible boolean NOT NULL DEFAULT false,
                backup_state boolean NOT NULL DEFAULT false,
                created_at timestamptz NOT NULL DEFAULT now(),
                last_used_at timestamptz
            )
            """
        )
    )
    conn.execute(
        text("CREATE INDEX IF NOT EXISTS dash_passkeys_username_idx ON s5.dash_passkeys (username)")
    )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS s5.dash_passkeys"))
