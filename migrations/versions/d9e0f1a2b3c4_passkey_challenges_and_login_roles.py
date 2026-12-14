"""Move passkey challenges to Postgres and dash_logins role columns to Alembic (2 December).

Revision ID: d9e0f1a2b3c4
Revises: c8d9e0f1a2b3
Create Date: 2026-12-02 12:30:00.000000

1. `s5.dash_logins.role` and `monthly_credit_usd` used to be added at run time via
   `ALTER TABLE` inside `auth._ensure_role_columns()`, which breaks least-privilege
   `thorp_app` and violates S5 policy `postgres` (no run-time DDL).
2. `s5.dash_passkey_challenges` moves single-use WebAuthn challenges out of process
   RAM (`passkey._CHALLENGES`) into Postgres so multi-worker / Container Apps
   deployments verify and consume challenges atomically (`DELETE ... RETURNING`).
"""

from __future__ import annotations

from alembic import op

revision = "d9e0f1a2b3c4"
down_revision = "c8d9e0f1a2b3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE s5.dash_logins "
        "ADD COLUMN IF NOT EXISTS role text NOT NULL DEFAULT 'learner', "
        "ADD COLUMN IF NOT EXISTS monthly_credit_usd double precision NOT NULL DEFAULT 0.0"
    )
    op.execute(
        """
        DO $$ BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'dash_logins_credit_nonneg'
                  AND conrelid = 's5.dash_logins'::regclass
            ) THEN
                ALTER TABLE s5.dash_logins
                  ADD CONSTRAINT dash_logins_credit_nonneg
                  CHECK (monthly_credit_usd >= 0) NOT VALID;
            END IF;
        END $$;
        """
    )
    op.execute("ALTER TABLE s5.dash_logins VALIDATE CONSTRAINT dash_logins_credit_nonneg")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS s5.dash_passkey_challenges (
            challenge text PRIMARY KEY,
            kind text NOT NULL CHECK (kind IN ('register', 'login')),
            username text,
            rp_id text NOT NULL,
            origin text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS dash_passkey_challenges_expires_idx "
        "ON s5.dash_passkey_challenges (expires_at)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS s5.dash_passkey_challenges")
    op.execute("ALTER TABLE s5.dash_logins DROP CONSTRAINT IF EXISTS dash_logins_credit_nonneg")
    op.execute(
        "ALTER TABLE s5.dash_logins "
        "DROP COLUMN IF EXISTS monthly_credit_usd, "
        "DROP COLUMN IF EXISTS role"
    )
