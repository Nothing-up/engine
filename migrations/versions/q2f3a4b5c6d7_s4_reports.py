"""`metasystem.s4_reports`: the fleet's written reports as rows, not files in ships/reports/ (2 December 2026).

Revision ID: q2f3a4b5c6d7
Revises: p1e2f3a4b5c6
Create Date: 2026-12-02 19:00:00.000000

Justin, 2 December: "move ships/reports into Postgres too", rows with the files removed. A report is one row: its
key (the old file's stem, e.g. `energy-arm-2026-11-19`, which is how code and docs cite it), its title (the
markdown's first heading), the day it was written, and its markdown body. `thorp.eval.arc_audit report` writes its
report here; `python -m thorp.viable.s4_intelligence.reports show <key>` prints one.
"""

from __future__ import annotations

from alembic import op

revision = "q2f3a4b5c6d7"
down_revision = "p1e2f3a4b5c6"
branch_labels = None
depends_on = None

SCHEMA = "metasystem"


def upgrade() -> None:
    op.execute(
        f"""
        CREATE TABLE {SCHEMA}.s4_reports (
            key text PRIMARY KEY CHECK (key ~ '^[a-z0-9][a-z0-9.-]*$'),
            title text NOT NULL CHECK (title <> ''),
            written date NOT NULL,
            body text NOT NULL CHECK (body <> ''),
            source text NOT NULL DEFAULT '',
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(f"CREATE INDEX s4_reports_written ON {SCHEMA}.s4_reports (written DESC, key)")


def downgrade() -> None:
    op.execute(f"DROP TABLE IF EXISTS {SCHEMA}.s4_reports")
