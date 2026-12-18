"""Rename the arm table to charter_experiments.

Revision ID: f8a9b0c1d2e3
Revises: e7f8a9b0c1d2
"""

from alembic import op

revision = "f8a9b0c1d2e3"
down_revision = "e7f8a9b0c1d2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE fleet.charter_variants RENAME TO charter_experiments")
    op.execute(
        """
        DO $$ DECLARE r record; BEGIN
            FOR r IN SELECT conname FROM pg_constraint
                     WHERE conrelid = 'fleet.charter_experiments'::regclass
                       AND conname LIKE 'charter_variants_%'
            LOOP
                EXECUTE format(
                    'ALTER TABLE fleet.charter_experiments RENAME CONSTRAINT %I TO %I',
                    r.conname, 'charter_experiments_' || substr(r.conname, length('charter_variants_') + 1)
                );
            END LOOP;
        END $$;
        """
    )
    op.execute(
        """
        DO $$ DECLARE r record; BEGIN
            FOR r IN SELECT indexname FROM pg_indexes
                     WHERE schemaname = 'fleet' AND tablename = 'charter_experiments'
                       AND indexname LIKE 'charter_variants_%'
            LOOP
                EXECUTE format(
                    'ALTER INDEX fleet.%I RENAME TO %I',
                    r.indexname, 'charter_experiments_' || substr(r.indexname, length('charter_variants_') + 1)
                );
            END LOOP;
        END $$;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DO $$ DECLARE r record; BEGIN
            FOR r IN SELECT indexname FROM pg_indexes
                     WHERE schemaname = 'fleet' AND tablename = 'charter_experiments'
                       AND indexname LIKE 'charter_experiments_%'
            LOOP
                EXECUTE format(
                    'ALTER INDEX fleet.%I RENAME TO %I',
                    r.indexname, 'charter_variants_' || substr(r.indexname, length('charter_experiments_') + 1)
                );
            END LOOP;
        END $$;
        """
    )
    op.execute(
        """
        DO $$ DECLARE r record; BEGIN
            FOR r IN SELECT conname FROM pg_constraint
                     WHERE conrelid = 'fleet.charter_experiments'::regclass
                       AND conname LIKE 'charter_experiments_%'
            LOOP
                EXECUTE format(
                    'ALTER TABLE fleet.charter_experiments RENAME CONSTRAINT %I TO %I',
                    r.conname, 'charter_variants_' || substr(r.conname, length('charter_experiments_') + 1)
                );
            END LOOP;
        END $$;
        """
    )
    op.execute("ALTER TABLE fleet.charter_experiments RENAME TO charter_variants")
