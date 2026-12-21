"""Add hot-path indexes on fleet.runs / public.sessions and drop redundant indexes.

Revision ID: f6b7c8d9e0f1
Revises: e4d5c6b7a8f9
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

revision = "f6b7c8d9e0f1"
down_revision = "e4d5c6b7a8f9"
branch_labels = None
depends_on = None


def _table_exists(qualified_name: str) -> bool:
    if context.is_offline_mode():
        return True
    return bool(
        op.get_bind().execute(
            text("SELECT to_regclass(:name) IS NOT NULL"),
            {"name": qualified_name},
        ).scalar()
    )


def upgrade() -> None:
    has_sessions = _table_exists("public.sessions")
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_name_status_idx "
            "ON fleet.runs (name, status, started DESC NULLS LAST)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_ship_finished_idx "
            "ON fleet.runs (ship, started DESC NULLS LAST) WHERE status = 'finished'"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_run_id_prefix_idx "
            "ON fleet.runs (run_id text_pattern_ops)"
        )
        if has_sessions:
            op.execute(
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS sessions_handle_idx "
                "ON public.sessions (handle)"
            )
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS fleet.runs_launch_idx")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS fleet.charter_stages_version_idx")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS charter_stages_version_idx "
            "ON fleet.charter_stages (charter, version)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS runs_launch_idx "
            "ON fleet.runs (launch_id)"
        )
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS public.sessions_handle_idx")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS fleet.runs_run_id_prefix_idx")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS fleet.runs_ship_finished_idx")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS fleet.runs_name_status_idx")
