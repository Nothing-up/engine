"""Purpose: delete the `beat` company policy row (2 December 2026).

Justin, of `beat` ("What 'beat' means, and what the board shows" / proposals 32, 33 and 36): "delete this one".

Revision ID: d0e1f2a3b4c5
Revises: c9d0e1f2a3b4
Create Date: 2026-12-02 07:00:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "d0e1f2a3b4c5"
down_revision = "c9d0e1f2a3b4"
branch_labels = None
depends_on = None

_TITLE_WAS = "What 'beat' means, and what the board shows"
_SAYS_WAS = (
    "A ship beats a rival only when it is ahead on two seeds with error bars that do not overlap; "
    "whether rungs that are behind are shown on launch day."
)
_BASIS_WAS = "proposals 32, 33 and 36"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute("delete from s5.company_policies where key = 'beat'")


def downgrade() -> None:
    op.execute(
        "insert into s5.company_policies (key, company_category, title, says, status, basis, proposal_id, ordinal) "
        f"values ('beat', 'purpose', {_q(_TITLE_WAS)}, {_q(_SAYS_WAS)}, 'proposed', {_q(_BASIS_WAS)}, "
        "(select id from s5.proposals where id = 33), 5) "
        "on conflict (key) do nothing"
    )
