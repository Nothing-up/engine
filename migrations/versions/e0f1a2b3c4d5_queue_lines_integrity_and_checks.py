"""Harden s2.queue_lines, s3.spend_events, and s1.runs constraints (lock-safe NOT VALID + VALIDATE).

Revision ID: e0f1a2b3c4d5
Revises: d9e0f1a2b3c4
Create Date: 2026-12-02 12:35:00.000000

- `s2.queue_lines.job_id`: backfill any NULLs, set default `gen_random_uuid()::text`, enforce `NOT NULL`.
- `s2.queue_lines`: enforce `kind` allow-list (`spec`, `cmd`, `intelligence`, `wait`, `hold`, `voyage`) and
  non-blank `owner_username`.
- `s3.spend_events`: enforce `event` allow-list (`hired`, `released`, `at sea`, `kept`, `trial`, `box trial`,
  `kernel check`).
- `s1.runs`: enforce non-negative `tokens_seen` and `wall_minutes`.
"""

from __future__ import annotations

from alembic import op

revision = "e0f1a2b3c4d5"
down_revision = "d9e0f1a2b3c4"
branch_labels = None
depends_on = None


def _add_check_safe(table: str, name: str, expr: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = '{name}'
                  AND conrelid = '{table}'::regclass
            ) THEN
                ALTER TABLE {table} ADD CONSTRAINT {name} CHECK ({expr}) NOT VALID;
            END IF;
        END $$;
        """
    )
    op.execute(f"ALTER TABLE {table} VALIDATE CONSTRAINT {name}")


def upgrade() -> None:
    # 1. s2.queue_lines: job_id NOT NULL + default + kind/owner checks
    op.execute("UPDATE s2.queue_lines SET job_id = gen_random_uuid()::text WHERE job_id IS NULL")
    op.execute("ALTER TABLE s2.queue_lines ALTER COLUMN job_id SET DEFAULT gen_random_uuid()::text")
    op.execute("ALTER TABLE s2.queue_lines ALTER COLUMN job_id SET NOT NULL")
    _add_check_safe(
        "s2.queue_lines",
        "queue_lines_kind_check",
        "kind in ('spec','cmd','intelligence','wait','hold','voyage')",
    )
    _add_check_safe(
        "s2.queue_lines",
        "queue_lines_owner_not_blank",
        "owner_username is null or btrim(owner_username) <> ''",
    )

    # 2. s3.spend_events: event allow-list
    _add_check_safe(
        "s3.spend_events",
        "spend_events_event_check",
        "event in ('hired','released','at sea','kept','trial','box trial','kernel check')",
    )

    # 3. s1.runs: non-negative tokens_seen & wall_minutes
    _add_check_safe("s1.runs", "runs_tokens_seen_nonneg", "tokens_seen is null or tokens_seen >= 0")
    _add_check_safe("s1.runs", "runs_wall_minutes_nonneg", "wall_minutes is null or wall_minutes >= 0")


def downgrade() -> None:
    op.execute("ALTER TABLE s1.runs DROP CONSTRAINT IF EXISTS runs_wall_minutes_nonneg")
    op.execute("ALTER TABLE s1.runs DROP CONSTRAINT IF EXISTS runs_tokens_seen_nonneg")
    op.execute("ALTER TABLE s3.spend_events DROP CONSTRAINT IF EXISTS spend_events_event_check")
    op.execute("ALTER TABLE s2.queue_lines DROP CONSTRAINT IF EXISTS queue_lines_owner_not_blank")
    op.execute("ALTER TABLE s2.queue_lines DROP CONSTRAINT IF EXISTS queue_lines_kind_check")
    op.execute("ALTER TABLE s2.queue_lines ALTER COLUMN job_id DROP NOT NULL")
    op.execute("ALTER TABLE s2.queue_lines ALTER COLUMN job_id DROP DEFAULT")
