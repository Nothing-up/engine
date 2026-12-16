"""The spend log names the provider and keeps the instance's own id as text (16 December audit, finding 10).

`s3_spend_events.instance` is a BigInteger: Vast's ids. Another provider's are strings. `provider` (default `vast`, which
every existing row is) and `instance_ref` (the id as text; backfilled from `instance`) let the log hold hires on any
provider; `instance` stays for Vast's, and for every reader that already keys on it.

Revision ID: t7c8d9e0f1a2
Revises: s6b7c8d9e0f1
Create Date: 2026-12-16 14:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "t7c8d9e0f1a2"
down_revision: str | Sequence[str] | None = "s6b7c8d9e0f1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE metasystem.s3_spend_events ADD COLUMN IF NOT EXISTS provider TEXT NOT NULL DEFAULT 'vast'")
    op.execute("ALTER TABLE metasystem.s3_spend_events ADD COLUMN IF NOT EXISTS instance_ref TEXT")
    op.execute("UPDATE metasystem.s3_spend_events SET instance_ref = instance::text WHERE instance_ref IS NULL AND instance IS NOT NULL")
    op.execute("CREATE INDEX IF NOT EXISTS spend_events_provider_ref ON metasystem.s3_spend_events (provider, instance_ref)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS metasystem.spend_events_provider_ref")
    op.execute("ALTER TABLE metasystem.s3_spend_events DROP COLUMN IF EXISTS instance_ref")
    op.execute("ALTER TABLE metasystem.s3_spend_events DROP COLUMN IF EXISTS provider")
