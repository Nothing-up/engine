"""Create metasystem.s4_release_alerts for Postgres-backed public release-alert signups.

Revision ID: j0f1a2b3c4d5
Revises: i9e0f1a2b3c4
Create Date: 2026-12-26 12:30:00.000000

Stores zero-PII email release-alert subscriptions submitted via `POST /api/public/release-alerts`
(from the homepage, /try, /join, and Harbour Bouts capture bar) directly in Nothing Up's Azure
Postgres database instead of Netlify Forms, with deduplicated lowercase email uniqueness and
a cryptographic 1-click unsubscribe token.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "j0f1a2b3c4d5"
down_revision: str | Sequence[str] | None = "i9e0f1a2b3c4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS metasystem.s4_release_alerts (
            id BIGSERIAL PRIMARY KEY,
            email TEXT NOT NULL,
            email_lower TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'site',
            unsubscribe_token TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'subscribed',
            subscribed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            unsubscribed_at TIMESTAMPTZ,
            confirm_sent BOOLEAN NOT NULL DEFAULT FALSE
        )
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_s4_release_alerts_email_lower
            ON metasystem.s4_release_alerts (email_lower)
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_s4_release_alerts_token
            ON metasystem.s4_release_alerts (unsubscribe_token)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_s4_release_alerts_status_source
            ON metasystem.s4_release_alerts (status, source)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS metasystem.s4_release_alerts")
