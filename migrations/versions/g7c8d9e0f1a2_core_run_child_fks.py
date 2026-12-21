"""Add core run-child and S4 foreign keys using NOT VALID + VALIDATE CONSTRAINT.

Revision ID: g7c8d9e0f1a2
Revises: f6b7c8d9e0f1
"""

from __future__ import annotations

from alembic import op

revision = "g7c8d9e0f1a2"
down_revision = "f6b7c8d9e0f1"
branch_labels = None
depends_on = None

# (child_table, constraint_name, child_col, parent_table, parent_col, on_delete)
_FKS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("fleet.book_losses", "book_losses_run_pk_fkey", "run_pk", "fleet.run_keys", "run_pk", "CASCADE"),
    ("fleet.book_losses", "book_losses_book_pk_fkey", "book_pk", "fleet.book_loss_keys", "book_pk", "RESTRICT"),
    ("fleet.run_keys", "run_keys_run_id_fkey", "run_id", "fleet.runs", "run_id", "CASCADE"),
    ("fleet.passports", "passports_run_id_fkey", "run_id", "fleet.runs", "run_id", "CASCADE"),
    ("fleet.voyages", "voyages_run_id_fkey", "run_id", "fleet.runs", "run_id", "CASCADE"),
    ("fleet.evals", "evals_run_id_fkey", "run_id", "fleet.runs", "run_id", "CASCADE"),
    ("fleet.run_artifacts", "run_artifacts_run_id_fkey", "run_id", "fleet.runs", "run_id", "CASCADE"),
    ("metasystem.s2_fold_marks", "s2_fold_marks_run_id_fkey", "run_id", "fleet.runs", "run_id", "CASCADE"),
    ("metasystem.s3_spend_events", "s3_spend_events_run_id_fkey", "run_id", "fleet.runs", "run_id", "SET NULL"),
    ("metasystem.s4_bets", "s4_bets_round_key_fkey", "round_key", "metasystem.s4_rounds", "key", "CASCADE"),
)


def upgrade() -> None:
    # 1. Clean orphaned rows before attaching/validating constraints.
    #    IMPORTANT: delete orphaned `fleet.run_keys` (and other `fleet.runs` children)
    #    BEFORE deleting orphaned `fleet.book_losses`, otherwise removing a run_key
    #    referenced by book_losses would create a new orphan before ON DELETE CASCADE exists.
    for child in (
        "fleet.run_keys",
        "fleet.passports",
        "fleet.voyages",
        "fleet.evals",
        "fleet.run_artifacts",
        "metasystem.s2_fold_marks",
    ):
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{child}') IS NOT NULL
                   AND to_regclass('fleet.runs') IS NOT NULL THEN
                    DELETE FROM {child} c
                    WHERE NOT EXISTS (
                        SELECT 1 FROM fleet.runs p WHERE p.run_id = c.run_id
                    );
                END IF;
            END $$
            """
        )
    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('fleet.book_losses') IS NOT NULL
               AND to_regclass('fleet.run_keys') IS NOT NULL THEN
                DELETE FROM fleet.book_losses c
                WHERE NOT EXISTS (
                    SELECT 1 FROM fleet.run_keys p WHERE p.run_pk = c.run_pk
                );
            END IF;
            IF to_regclass('fleet.book_losses') IS NOT NULL
               AND to_regclass('fleet.book_loss_keys') IS NOT NULL THEN
                DELETE FROM fleet.book_losses c
                WHERE NOT EXISTS (
                    SELECT 1 FROM fleet.book_loss_keys p WHERE p.book_pk = c.book_pk
                );
            END IF;
            IF to_regclass('metasystem.s3_spend_events') IS NOT NULL
               AND to_regclass('fleet.runs') IS NOT NULL THEN
                UPDATE metasystem.s3_spend_events c
                SET run_id = NULL
                WHERE c.run_id IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM fleet.runs p WHERE p.run_id = c.run_id
                  );
            END IF;
            IF to_regclass('metasystem.s4_bets') IS NOT NULL
               AND to_regclass('metasystem.s4_rounds') IS NOT NULL THEN
                DELETE FROM metasystem.s4_bets c
                WHERE NOT EXISTS (
                    SELECT 1 FROM metasystem.s4_rounds p WHERE p.key = c.round_key
                );
            END IF;
        END $$
        """
    )

    # 2. Add each FK idempotently as NOT VALID so writes aren't blocked while scanning history.
    for child, conname, child_col, parent, parent_col, on_delete in _FKS:
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{child}') IS NOT NULL
                   AND to_regclass('{parent}') IS NOT NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM pg_constraint
                       WHERE conname = '{conname}'
                         AND conrelid = '{child}'::regclass
                   ) THEN
                    ALTER TABLE {child}
                        ADD CONSTRAINT {conname}
                        FOREIGN KEY ({child_col})
                        REFERENCES {parent} ({parent_col})
                        ON DELETE {on_delete}
                        NOT VALID;
                END IF;
            END $$
            """
        )

    # 3. Commit step 2 first (releasing SHARE ROW EXCLUSIVE) and validate each constraint
    #    in autocommit mode so validation runs non-blockingly under SHARE UPDATE EXCLUSIVE.
    with op.get_context().autocommit_block():
        for child, conname, *_ in _FKS:
            op.execute(
                f"""
                DO $$ BEGIN
                    IF to_regclass('{child}') IS NOT NULL
                       AND EXISTS (
                           SELECT 1 FROM pg_constraint
                           WHERE conname = '{conname}'
                             AND conrelid = '{child}'::regclass
                             AND NOT convalidated
                       ) THEN
                        ALTER TABLE {child} VALIDATE CONSTRAINT {conname};
                    END IF;
                END $$
                """
            )


def downgrade() -> None:
    for child, conname, *_ in reversed(_FKS):
        op.execute(f"ALTER TABLE IF EXISTS {child} DROP CONSTRAINT IF EXISTS {conname}")
