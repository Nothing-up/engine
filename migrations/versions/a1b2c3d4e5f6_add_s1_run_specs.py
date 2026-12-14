"""Add canonical s1.run_specs JSONB document store (Option A).

Revision ID: a1b2c3d4e5f6
Revises: z4f7i0l3o6r9
Create Date: 2026-11-29 15:55:00.000000
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "a1b2c3d4e5f6"
down_revision = "z4f7i0l3o6r9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS s1.run_specs (
                run_id text PRIMARY KEY,
                name text NOT NULL UNIQUE,
                schema_version integer NOT NULL DEFAULT 1,
                size text,
                charter_version integer,
                arm text,
                seed integer,
                spec jsonb NOT NULL,
                canonical_sha1 text NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now(),
                created_by text
            )
            """
        )
    )
    conn.execute(
        text("CREATE INDEX IF NOT EXISTS run_specs_charter_idx ON s1.run_specs (size, charter_version, arm)")
    )


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("DROP TABLE IF EXISTS s1.run_specs"))
