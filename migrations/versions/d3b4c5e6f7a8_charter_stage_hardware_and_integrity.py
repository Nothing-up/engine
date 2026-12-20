"""Charter stages: per-stage hardware & spend profile, corpus build SHA-256, and summary view.

Adds nullable hardware & spend columns on ``fleet.charter_stages`` (with CHECK constraints),
a ``sha256`` column on ``library.corpus_builds`` as the single source of truth for corpus
integrity verification, ensures ``fleet.charters.model_key`` is present (already added by
``d6e7f8a9b0c1`` in live chains), and creates the read-only ``fleet.charter_stage_summary`` view.

Revision ID: d3b4c5e6f7a8
Revises: c2a3b4c5d6e7
"""

from alembic import op

revision = "d3b4c5e6f7a8"
down_revision = "c2a3b4c5d6e7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE fleet.charter_stages
            ADD COLUMN IF NOT EXISTS gpu text,
            ADD COLUMN IF NOT EXISTS cards integer,
            ADD COLUMN IF NOT EXISTS max_usd_per_hr double precision,
            ADD COLUMN IF NOT EXISTS spend_cap_usd double precision
        """
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'charter_stages_cards_check'
            ) THEN
                ALTER TABLE fleet.charter_stages
                    ADD CONSTRAINT charter_stages_cards_check
                    CHECK (cards IS NULL OR cards >= 1);
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'charter_stages_max_usd_per_hr_check'
            ) THEN
                ALTER TABLE fleet.charter_stages
                    ADD CONSTRAINT charter_stages_max_usd_per_hr_check
                    CHECK (max_usd_per_hr IS NULL OR max_usd_per_hr > 0);
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'charter_stages_spend_cap_usd_check'
            ) THEN
                ALTER TABLE fleet.charter_stages
                    ADD CONSTRAINT charter_stages_spend_cap_usd_check
                    CHECK (spend_cap_usd IS NULL OR spend_cap_usd > 0);
            END IF;
        END $$;
        """
    )

    op.execute(
        """
        ALTER TABLE library.corpus_builds
            ADD COLUMN IF NOT EXISTS sha256 text
        """
    )

    op.execute(
        """
        ALTER TABLE fleet.charters
            ADD COLUMN IF NOT EXISTS model_key text
        """
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'fleet' AND table_name = 'models'
            ) AND NOT EXISTS (
                SELECT 1
                FROM pg_constraint
                WHERE conname = 'charters_model_key_fkey'
            ) THEN
                ALTER TABLE fleet.charters
                    ADD CONSTRAINT charters_model_key_fkey
                    FOREIGN KEY (model_key) REFERENCES fleet.models(model_key) ON DELETE RESTRICT;
            END IF;
        END $$;
        """
    )

    op.execute(
        """
        CREATE OR REPLACE VIEW fleet.charter_stage_summary AS
        SELECT
            s.charter,
            s.version,
            v.status AS version_status,
            v.label AS version_label,
            s.ordinal,
            s.name AS stage_name,
            s.seed,
            s.parent_checkpoint,
            s.parent_use_ema,
            s.tokeniser_id,
            s.corpus_build_id,
            cb.kind AS corpus_kind,
            cb.asset_uri AS corpus_asset_uri,
            cb.asset_prefix AS corpus_asset_prefix,
            cb.sha256 AS corpus_sha256,
            s.rl ->> 'prompts_sha256' AS stage_prompts_sha256,
            s.gpu,
            s.cards,
            s.max_usd_per_hr,
            s.spend_cap_usd
        FROM fleet.charter_stages s
        JOIN fleet.charter_versions v
            ON v.charter = s.charter AND v.version = s.version
        LEFT JOIN library.corpus_builds cb
            ON cb.id = s.corpus_build_id
        """
    )


def downgrade() -> None:
    op.execute("DROP VIEW IF EXISTS fleet.charter_stage_summary")
    op.execute("ALTER TABLE library.corpus_builds DROP COLUMN IF EXISTS sha256")
    op.execute("ALTER TABLE fleet.charter_stages DROP CONSTRAINT IF EXISTS charter_stages_spend_cap_usd_check")
    op.execute("ALTER TABLE fleet.charter_stages DROP CONSTRAINT IF EXISTS charter_stages_max_usd_per_hr_check")
    op.execute("ALTER TABLE fleet.charter_stages DROP CONSTRAINT IF EXISTS charter_stages_cards_check")
    op.execute(
        """
        ALTER TABLE fleet.charter_stages
            DROP COLUMN IF EXISTS spend_cap_usd,
            DROP COLUMN IF EXISTS max_usd_per_hr,
            DROP COLUMN IF EXISTS cards,
            DROP COLUMN IF EXISTS gpu
        """
    )
