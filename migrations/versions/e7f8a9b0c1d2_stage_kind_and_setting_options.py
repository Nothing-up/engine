"""Name the imported stage kinds and rename components to setting_options.

Revision ID: e7f8a9b0c1d2
Revises: d6e7f8a9b0c1
"""

from alembic import op

revision = "e7f8a9b0c1d2"
down_revision = "d6e7f8a9b0c1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE fleet.charter_stages ADD COLUMN stage_kind text")
    op.execute("ALTER TABLE fleet.charter_stages DISABLE TRIGGER USER")
    op.execute(
        """
        UPDATE fleet.charter_stages
        SET stage_kind = CASE ordinal
            WHEN 1 THEN 'pretrain'
            WHEN 2 THEN 'pretrain'
            WHEN 3 THEN 'pretrain'
            WHEN 4 THEN 'pretrain'
            WHEN 5 THEN 'sft'
            WHEN 6 THEN 'simpo'
            WHEN 7 THEN 'rlvr'
        END
        WHERE charter = '100m' AND version = 3
        """
    )
    op.execute("ALTER TABLE fleet.charter_stages ENABLE TRIGGER USER")
    op.execute(
        "ALTER TABLE fleet.charter_stages ADD CONSTRAINT charter_stages_kind_check "
        "CHECK (stage_kind IS NULL OR stage_kind IN ('pretrain','sft','simpo','rlvr'))"
    )
    op.execute("ALTER TABLE fleet.components RENAME TO setting_options")
    op.execute(
        """
        DO $$
        DECLARE r record;
        BEGIN
            FOR r IN
                SELECT conname FROM pg_constraint
                WHERE conrelid = 'fleet.setting_options'::regclass
                  AND conname LIKE 'components_%'
            LOOP
                EXECUTE format(
                    'ALTER TABLE fleet.setting_options RENAME CONSTRAINT %I TO %I',
                    r.conname, 'setting_options_' || substr(r.conname, length('components_') + 1)
                );
            END LOOP;
        END $$;
        """
    )


def downgrade() -> None:
    op.execute("ALTER TABLE fleet.setting_options RENAME TO components")
    op.execute(
        """
        DO $$
        DECLARE r record;
        BEGIN
            FOR r IN
                SELECT conname FROM pg_constraint
                WHERE conrelid = 'fleet.components'::regclass
                  AND conname LIKE 'setting_options_%'
            LOOP
                EXECUTE format(
                    'ALTER TABLE fleet.components RENAME CONSTRAINT %I TO %I',
                    r.conname, 'components_' || substr(r.conname, length('setting_options_') + 1)
                );
            END LOOP;
        END $$;
        """
    )
    op.execute("ALTER TABLE fleet.charter_stages DROP CONSTRAINT charter_stages_kind_check")
    op.execute("ALTER TABLE fleet.charter_stages DROP COLUMN stage_kind")
