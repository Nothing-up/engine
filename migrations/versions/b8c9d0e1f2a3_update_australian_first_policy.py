"""Purpose: update `australian_first` — declare Australian content share rather than requiring Australian-only (2 December 2026).

Justin, of `australian_first` ("Australian first" / "Human-written text must be Australian; the 50m is all Aussie;
code-written traces and maths come in only by explicit opt-in."): "this decision isn't applicable ... The ships must
be able to say how much australian content is in them, but it's impractical to only have australian content".

Revision ID: b8c9d0e1f2a3
Revises: a7b8c9d0e1f2
Create Date: 2026-12-02 06:56:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "b8c9d0e1f2a3"
down_revision = "a7b8c9d0e1f2"
branch_labels = None
depends_on = None

_TITLE_WAS = "Australian first"
_SAYS_WAS = (
    "Human-written text must be Australian; the 50m is all Aussie; "
    "code-written traces and maths come in only by explicit opt-in."
)
_BASIS_WAS = "21 and 22 November, Justin (decision 556)"

_TITLE = "Australian content, declared"
_SAYS = (
    "Each ship must be able to state how much Australian content it was trained on; "
    "requiring Australian-only content is impractical, so the share is measured and declared rather than mandated at 100%."
)
_BASIS = "2 December, Justin (supersedes decision 556)"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute(
        f"update s5.company_policies set title = {_q(_TITLE)}, says = {_q(_SAYS)}, basis = {_q(_BASIS)} "
        "where key = 'australian_first'"
    )


def downgrade() -> None:
    op.execute(
        f"update s5.company_policies set title = {_q(_TITLE_WAS)}, says = {_q(_SAYS_WAS)}, basis = {_q(_BASIS_WAS)} "
        "where key = 'australian_first'"
    )
