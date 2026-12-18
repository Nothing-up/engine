"""Rename fleet.artifacts to fleet.run_artifacts.

It is the per-run artifact store, alongside run_documents, run_provenance,
run_state and run_steps.  Rename the table, its indexes and id sequence, and
the table label kept in the fold marks, so the SQLite ship log and Postgres
ledger keep the same table names.

Revision ID: b1c2d3e4f5a6
Revises: a0b1c2d3e4f5
"""

from alembic import op

revision = "b1c2d3e4f5a6"
down_revision = "a0b1c2d3e4f5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE fleet.artifacts RENAME TO run_artifacts")
    op.execute("ALTER INDEX fleet.artifacts_pkey RENAME TO run_artifacts_pkey")
    op.execute("ALTER INDEX fleet.artifacts_key RENAME TO run_artifacts_key")
    op.execute("ALTER INDEX fleet.artifacts_kind_run_step RENAME TO run_artifacts_kind_run_step")
    op.execute("ALTER SEQUENCE fleet.artifacts_id_seq RENAME TO run_artifacts_id_seq")
    op.execute("UPDATE metasystem.s2_fold_marks SET tbl = 'run_artifacts' WHERE tbl = 'artifacts'")


def downgrade() -> None:
    op.execute("UPDATE metasystem.s2_fold_marks SET tbl = 'artifacts' WHERE tbl = 'run_artifacts'")
    op.execute("ALTER SEQUENCE fleet.run_artifacts_id_seq RENAME TO artifacts_id_seq")
    op.execute("ALTER INDEX fleet.run_artifacts_kind_run_step RENAME TO artifacts_kind_run_step")
    op.execute("ALTER INDEX fleet.run_artifacts_key RENAME TO artifacts_key")
    op.execute("ALTER INDEX fleet.run_artifacts_pkey RENAME TO artifacts_pkey")
    op.execute("ALTER TABLE fleet.run_artifacts RENAME TO artifacts")
