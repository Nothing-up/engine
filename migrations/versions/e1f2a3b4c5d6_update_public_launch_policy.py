"""Purpose: adjust `public_launch` (proposal 29) for Cohort 1 sponsoring data centre GPUs (2 December 2026).

Justin, on proposal 29 ("A public site only, by 13 December"): "this decision needs adjusting ... Currently we link to
vast but after we open Cohort 1 of our accelerator programme then we'll need to link to the sponsoring Daacentre's GPUs".

Revision ID: e1f2a3b4c5d6
Revises: d0e1f2a3b4c5
Create Date: 2026-12-02 07:02:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "e1f2a3b4c5d6"
down_revision = "d0e1f2a3b4c5"
branch_labels = None
depends_on = None

_SAYS_WAS = "Only the public edition faces the internet; the dashboard stays on Justin's own devices."
_STATUS_WAS = "proposed"
_BASIS_WAS = "proposal 29"

_SAYS = (
    "Only the public edition faces the internet; the dashboard stays on Justin's own devices. "
    "Compute currently links to Vast.ai, and will move to the sponsoring data centre's GPUs once "
    "Cohort 1 of the accelerator programme opens."
)
_STATUS = "decided"
_BASIS = "2 December, Justin (proposal 29)"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute(
        f"update s5.company_policies set says = {_q(_SAYS)}, status = {_q(_STATUS)}, basis = {_q(_BASIS)} "
        "where key = 'public_launch'"
    )


def downgrade() -> None:
    op.execute(
        f"update s5.company_policies set says = {_q(_SAYS_WAS)}, status = {_q(_STATUS_WAS)}, basis = {_q(_BASIS_WAS)} "
        "where key = 'public_launch'"
    )
