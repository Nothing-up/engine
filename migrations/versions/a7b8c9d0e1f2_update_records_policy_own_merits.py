"""Purpose: update the `records` policy — each ship is judged on its own merits (2 December 2026).

Justin, of the `records` row ("The five records" / "A ship is judged on five records: smallest tool caller, talks to an
Australian as an Australian, smallest reasoner, child safe, transparent on evil."): "then this is also outdated ...
Each ship will be judged on it's own merits".

Revision ID: a7b8c9d0e1f2
Revises: f6a7b8c9d0e1
Create Date: 2026-12-02 06:51:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "a7b8c9d0e1f2"
down_revision = "f6a7b8c9d0e1"
branch_labels = None
depends_on = None

_TITLE_WAS = "The five records"
_SAYS_WAS = (
    "A ship is judged on five records: smallest tool caller, talks to an Australian as an Australian, "
    "smallest reasoner, child safe, transparent on evil."
)
_BASIS_WAS = "20 and 21 November, Justin"

_TITLE = "How a ship is judged"
_SAYS = "Each ship is judged on its own merits, not against a fixed list of five records."
_BASIS = "2 December, Justin"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute(
        f"update s5.company_policies set title = {_q(_TITLE)}, says = {_q(_SAYS)}, basis = {_q(_BASIS)} "
        "where key = 'records'"
    )


def downgrade() -> None:
    op.execute(
        f"update s5.company_policies set title = {_q(_TITLE_WAS)}, says = {_q(_SAYS_WAS)}, basis = {_q(_BASIS_WAS)} "
        "where key = 'records'"
    )
