"""Add lock-safe foreign keys on core run_id, book_id, and book_losses tables.

Revision ID: f1a2b3c4d5e6
Revises: e0f1a2b3c4d5
Create Date: 2026-12-02 12:40:00.000000

Uses PostgreSQL's zero-downtime two-step pattern:
  1. `ADD CONSTRAINT ... FOREIGN KEY (...) NOT VALID` (immediately enforces all new writes with
     only a brief SHARE ROW EXCLUSIVE lock, never failing on historical pre-existing orphans).
  2. `VALIDATE CONSTRAINT` (`SHARE UPDATE EXCLUSIVE`, non-blocking for reads/writes) whenever
     the child table has no historical orphans.
"""

from __future__ import annotations

from alembic import op

revision = "f1a2b3c4d5e6"
down_revision = "e0f1a2b3c4d5"
branch_labels = None
depends_on = None

# (child_table, constraint_name, child_col, parent_table, parent_col, on_delete, deferrable)
FKS: tuple[tuple[str, str, str, str, str, str, bool], ...] = (
    ("s1.book_losses", "book_losses_run_pk_fkey", "run_pk", "s1.run_keys", "run_pk", "CASCADE", False),
    ("s1.book_losses", "book_losses_book_pk_fkey", "book_pk", "s1.book_loss_keys", "book_pk", "CASCADE", False),
    ("s1.run_step_stats", "run_step_stats_run_id_fkey", "run_id", "s1.runs", "run_id", "CASCADE", False),
    ("s1.passports", "passports_run_id_fkey", "run_id", "s1.runs", "run_id", "CASCADE", False),
    ("s1.run_provenance", "run_provenance_run_id_fkey", "run_id", "s1.runs", "run_id", "CASCADE", False),
    ("s1.run_state", "run_state_run_id_fkey", "run_id", "s1.runs", "run_id", "CASCADE", False),
    ("s1.run_expedition", "run_expedition_run_id_fkey", "run_id", "s1.runs", "run_id", "CASCADE", False),
    ("s2.fold_marks", "fold_marks_run_id_fkey", "run_id", "s1.runs", "run_id", "CASCADE", True),
    ("s1.book_metadata", "book_metadata_book_id_fkey", "book_id", "s1.books", "id", "CASCADE", False),
)


def upgrade() -> None:
    for child, name, ccol, parent, pcol, on_delete, deferrable in FKS:
        defer_sql = " DEFERRABLE INITIALLY DEFERRED" if deferrable else ""
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{child}') IS NOT NULL
                   AND to_regclass('{parent}') IS NOT NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM pg_constraint
                       WHERE conname = '{name}'
                         AND conrelid = '{child}'::regclass
                   ) THEN
                    ALTER TABLE {child}
                      ADD CONSTRAINT {name}
                      FOREIGN KEY ({ccol}) REFERENCES {parent} ({pcol})
                      ON DELETE {on_delete}{defer_sql} NOT VALID;
                END IF;
            END $$;
            """
        )
        # Validate without blocking traffic whenever no pre-existing historical orphans remain.
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{child}') IS NOT NULL
                   AND EXISTS (
                       SELECT 1 FROM pg_constraint
                       WHERE conname = '{name}'
                         AND conrelid = '{child}'::regclass
                         AND NOT convalidated
                   )
                   AND NOT EXISTS (
                       SELECT 1 FROM {child} c
                       WHERE c.{ccol} IS NOT NULL
                         AND NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{pcol} = c.{ccol})
                   ) THEN
                    ALTER TABLE {child} VALIDATE CONSTRAINT {name};
                END IF;
            END $$;
            """
        )


def downgrade() -> None:
    for child, name, *_ in reversed(FKS):
        op.execute(f"ALTER TABLE IF EXISTS {child} DROP CONSTRAINT IF EXISTS {name}")
