"""VSM Wave 2: move platform substrate tables into public schema.

Revision ID: h3b4c5d6e7f8
Revises: g2a3b4c5d6e7
Create Date: 2026-12-02 13:05:00.000000

Moves non-VSM substrate (dashboard auth/passkeys, cloud provider credentials, and UI
site language tables) out of `s5` into `public`. (`alembic_version` moves from `s3`
into `public` automatically in `migrations/env.py`.)
"""

from __future__ import annotations

from alembic import op

revision = "h3b4c5d6e7f8"
down_revision = "g2a3b4c5d6e7"
branch_labels = None
depends_on = None

MOVES: tuple[tuple[str, str], ...] = (
    ("s5", "dash_logins"),
    ("s5", "dash_passkeys"),
    ("s5", "dash_passkey_invites"),
    ("s5", "dash_passkey_challenges"),
    ("s5", "provider_credentials"),
    ("s5", "languages"),
    ("s5", "site_language"),
)


def upgrade() -> None:
    for old_schema, table in MOVES:
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{old_schema}.{table}') IS NOT NULL
                   AND to_regclass('public.{table}') IS NULL THEN
                    ALTER TABLE {old_schema}.{table} SET SCHEMA public;
                END IF;
            END $$;
            """
        )


def downgrade() -> None:
    for old_schema, table in reversed(MOVES):
        op.execute(f"CREATE SCHEMA IF NOT EXISTS {old_schema}")
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('public.{table}') IS NOT NULL
                   AND to_regclass('{old_schema}.{table}') IS NULL THEN
                    ALTER TABLE public.{table} SET SCHEMA {old_schema};
                END IF;
            END $$;
            """
        )
