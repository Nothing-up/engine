"""Clean the obsolete charters/runs and link charters to models.

The current ship models are Ned Kelly 400k, Ned Kelly 7m, Edith Cowan 70m and
Ned Kelly 100M.  Remove the old 1m and 21m charters (and their five runs),
the 125m charter, the 100m v2 draft, and Fred Emery (500m).  Add the 100m
model row and give every remaining charter its model_key.

Revision ID: d6e7f8a9b0c1
Revises: f1e2d3c4b5a6
"""

from alembic import op

revision = "d6e7f8a9b0c1"
down_revision = "f1e2d3c4b5a6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TEMP TABLE _doomed_runs ON COMMIT DROP AS
        SELECT run_id FROM fleet.runs WHERE charter_key IN ('1m', '21m')
        """
    )
    for table in (
        "fleet.metrics",
        "fleet.metric_latest",
        "fleet.evals",
        "fleet.run_artifacts",
        "fleet.run_documents",
        "fleet.run_keys",
        "fleet.run_specs",
        "fleet.run_stages",
        "fleet.run_state",
        "fleet.run_step_stats",
        "fleet.run_provenance",
        "fleet.voyages",
        "metasystem.s2_fold_marks",
        "metasystem.s3_allocations",
        "metasystem.s3_spend_events",
    ):
        op.execute(f"DELETE FROM {table} WHERE run_id IN (SELECT run_id FROM _doomed_runs)")
    op.execute("DELETE FROM fleet.runs WHERE run_id IN (SELECT run_id FROM _doomed_runs)")

    for table in ("fleet.charter_versions", "fleet.charter_values", "fleet.charter_variants"):
        op.execute(f"ALTER TABLE {table} DISABLE TRIGGER USER")
    op.execute("DELETE FROM fleet.charter_variants WHERE charter IN ('1m', '21m', '125m')")
    op.execute("DELETE FROM fleet.charters WHERE key IN ('1m', '21m', '125m')")
    op.execute("DELETE FROM fleet.charter_versions WHERE charter = '100m' AND version = 2")
    for table in ("fleet.charter_versions", "fleet.charter_values", "fleet.charter_variants"):
        op.execute(f"ALTER TABLE {table} ENABLE TRIGGER USER")

    op.execute("DELETE FROM fleet.models WHERE model_key = 'nothing-up/fred-emery'")
    op.execute(
        """
        INSERT INTO fleet.models
            (model_key, kind, name, org, params_m, class_id, size, defaults, basis, visibility)
        VALUES
            ('nothing-up/ned-kelly-100m', 'ship', 'Ned Kelly 100M', 'Nothing Up',
             103.093157, 'ned-kelly-100m', '100m', '{}'::jsonb, '{}'::jsonb, 'public')
        """
    )

    op.execute("ALTER TABLE fleet.charters ADD COLUMN model_key text")
    op.execute(
        """
        UPDATE fleet.charters
        SET model_key = CASE key
            WHEN '300k' THEN 'nothing-up/ned-kelly-400k'
            WHEN '9m' THEN 'nothing-up/ned-kelly-7m'
            WHEN '50m' THEN 'nothing-up/edith-cowan'
            WHEN '100m' THEN 'nothing-up/ned-kelly-100m'
        END
        """
    )
    op.execute("ALTER TABLE fleet.charters ALTER COLUMN model_key SET NOT NULL")
    op.execute(
        "ALTER TABLE fleet.charters ADD CONSTRAINT charters_model_key_fkey "
        "FOREIGN KEY (model_key) REFERENCES fleet.models(model_key) ON DELETE RESTRICT"
    )
    op.execute(
        "ALTER TABLE fleet.charters ADD CONSTRAINT charters_model_key_key UNIQUE (model_key)"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE fleet.charters DROP CONSTRAINT charters_model_key_key")
    op.execute("ALTER TABLE fleet.charters DROP CONSTRAINT charters_model_key_fkey")
    op.execute("ALTER TABLE fleet.charters DROP COLUMN model_key")
    op.execute("DELETE FROM fleet.models WHERE model_key = 'nothing-up/ned-kelly-100m'")
