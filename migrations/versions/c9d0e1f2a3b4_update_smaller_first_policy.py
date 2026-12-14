"""Purpose: update `smaller_first` — experiment at smaller sizes without gating larger runs (2 December 2026).

Justin, on proposal 17 ("Prove it at the smaller size first" / "A recipe is proved on a smaller ship before it is
carried to a larger one."): "It depends on the scenario. We shouldn't gate this. We should run experiments at the
smaller sizes, but each factory run will be different".

Revision ID: c9d0e1f2a3b4
Revises: b8c9d0e1f2a3
Create Date: 2026-12-02 06:58:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "c9d0e1f2a3b4"
down_revision = "b8c9d0e1f2a3"
branch_labels = None
depends_on = None

_TITLE_WAS = "Prove it at the smaller size first"
_SAYS_WAS = "A recipe is proved on a smaller ship before it is carried to a larger one."
_STATUS_WAS = "proposed"
_BASIS_WAS = "proposal 17"

_TITLE = "Experiment at smaller sizes (not gated)"
_SAYS = (
    "Run experiments at smaller sizes where helpful, but do not gate larger runs on them: "
    "it depends on the scenario, and each factory run is different."
)
_STATUS = "decided"
_BASIS = "2 December, Justin (proposal 17)"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute(
        f"update s5.company_policies set title = {_q(_TITLE)}, says = {_q(_SAYS)}, "
        f"status = {_q(_STATUS)}, basis = {_q(_BASIS)} where key = 'smaller_first'"
    )


def downgrade() -> None:
    op.execute(
        f"update s5.company_policies set title = {_q(_TITLE_WAS)}, says = {_q(_SAYS_WAS)}, "
        f"status = {_q(_STATUS_WAS)}, basis = {_q(_BASIS_WAS)} where key = 'smaller_first'"
    )
