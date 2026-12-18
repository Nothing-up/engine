"""Repair the model key/comma in create_launch_row after the flatten migration.

Revision ID: f3a4b5c6d7e8
Revises: e2f3a4b5c6d7
"""

from alembic import op
from sqlalchemy import text

revision = "f3a4b5c6d7e8"
down_revision = "e2f3a4b5c6d7"
branch_labels = None
depends_on = None

_OPEN_OLD = "                'seed', st.seed,\n                jsonb_strip_nulls(jsonb_build_object("
_OPEN_NEW = "                'seed', st.seed,\n                'model', jsonb_strip_nulls(jsonb_build_object("
_CLOSE_OLD = "                ))\n                'tokeniser',"
_CLOSE_NEW = "                )),\n                'tokeniser',"


def _get(conn) -> str:
    return conn.execute(
        text(
            "select pg_get_functiondef('fleet.create_launch_row(text,integer,integer,text,integer)'::regprocedure)"
        )
    ).scalar_one()


def upgrade() -> None:
    conn = op.get_bind()
    src = _get(conn)
    if "'model', jsonb_strip_nulls" in src:
        return
    if src.count(_OPEN_OLD) != 1 or src.count(_CLOSE_OLD) != 1:
        raise RuntimeError("create_launch_row is not the function this migration expects")
    fixed = src.replace(_OPEN_OLD, _OPEN_NEW).replace(_CLOSE_OLD, _CLOSE_NEW)
    conn.exec_driver_sql(fixed.replace("%", "%%"))


def downgrade() -> None:
    conn = op.get_bind()
    src = _get(conn)
    if "'model', jsonb_strip_nulls" not in src:
        return
    if src.count(_OPEN_NEW) != 1 or src.count(_CLOSE_NEW) != 1:
        raise RuntimeError("create_launch_row is not the function this migration expects")
    broken = src.replace(_OPEN_NEW, _OPEN_OLD).replace(_CLOSE_NEW, _CLOSE_OLD)
    conn.exec_driver_sql(broken.replace("%", "%%"))
