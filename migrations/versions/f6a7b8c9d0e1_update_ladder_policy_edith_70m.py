"""Purpose: update the ladder of sizes to Ned Kelly 400k, Ned Kelly 7m, Edith Cowan 70m and the new 0.5B (2 December 2026).

Justin, of the `ladder` row ("Four ships: the 400k, the 7m, the 50m and the 0.5B (keys 300k, 9m, 50m, 500m); the rest
of the old ladder is retired."): "this is no longer valid ... It's a ned kelly 400k and 7m, and then an edith 70m and
then the new 0.5B so that decision has to be updated".

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-12-02 06:43:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "f6a7b8c9d0e1"
down_revision = "e5f6a7b8c9d0"
branch_labels = None
depends_on = None

_LADDER_WAS = (
    "Four ships: the 400k, the 7m, the 50m and the 0.5B (keys 300k, 9m, 50m, 500m); "
    "the rest of the old ladder is retired."
)
_BASIS_WAS = "21 November, Justin"

_LADDER = (
    "Four ships: Ned Kelly 400k, Ned Kelly 7m, Edith Cowan 70m and the new 0.5B "
    "(keys 300k, 9m, 50m, 500m); the rest of the old ladder is retired."
)
_BASIS = "2 December, Justin"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute(
        f"update s5.company_policies set says = {_q(_LADDER)}, basis = {_q(_BASIS)} where key = 'ladder'"
    )


def downgrade() -> None:
    op.execute(
        f"update s5.company_policies set says = {_q(_LADDER_WAS)}, basis = {_q(_BASIS_WAS)} where key = 'ladder'"
    )
