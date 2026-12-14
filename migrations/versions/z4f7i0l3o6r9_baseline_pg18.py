"""PostgreSQL 18 schema & reference-seed baseline (squashed at z4f7i0l3o6r9).

Revision ID: z4f7i0l3o6r9
Revises:
Create Date: 2026-11-29 11:00:00.000000
"""

from __future__ import annotations

from pathlib import Path

from alembic import op
from sqlalchemy import text

revision = "z4f7i0l3o6r9"
down_revision = None
branch_labels = None
depends_on = None

BASELINE_SQL = Path(__file__).resolve().parent.parent / "baseline_pg18.sql"


def upgrade() -> None:
    conn = op.get_bind()
    already = conn.execute(text("select to_regclass('s3.fitouts')")).scalar()
    if already is not None:
        return
    sql = BASELINE_SQL.read_text(encoding="utf-8")
    # Execute the full multi-statement PG18 baseline via psycopg's native driver connection.
    raw = conn.connection.driver_connection
    with raw.cursor() as cur:
        cur.execute(sql)


def downgrade() -> None:
    pass
