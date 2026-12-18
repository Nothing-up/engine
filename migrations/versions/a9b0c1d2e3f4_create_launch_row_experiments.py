"""Point create_launch_row's charter variant lookup at charter_experiments.

Revision ID: a9b0c1d2e3f4
Revises: f8a9b0c1d2e3
"""

from alembic import op

revision = "a9b0c1d2e3f4"
down_revision = "f8a9b0c1d2e3"
branch_labels = None
depends_on = None


def _swap(old: str, new: str) -> None:
    op.execute(
        f"""
        DO $$ DECLARE src text; BEGIN
            src := pg_get_functiondef('fleet.create_launch_row(text,integer,integer,text,integer)'::regprocedure);
            EXECUTE replace(src, $old${old}$old$, $new${new}$new$);
        END $$;
        """
    )


def upgrade() -> None:
    _swap("fleet.charter_variants", "fleet.charter_experiments")


def downgrade() -> None:
    _swap("fleet.charter_experiments", "fleet.charter_variants")
