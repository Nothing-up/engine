"""Purpose: delete the `language_communities` company policy row (2 December 2026).

Justin, of `language_communities` ("Ask before any Aboriginal-language model" / proposal 16): "delete this one".

Revision ID: f2a3b4c5d6e7
Revises: e1f2a3b4c5d6
Create Date: 2026-12-02 07:05:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "f2a3b4c5d6e7"
down_revision = "e1f2a3b4c5d6"
branch_labels = None
depends_on = None

_TITLE_WAS = "Ask before any Aboriginal-language model"
_SAYS_WAS = "The language communities are approached before any model is built in an Aboriginal language."
_BASIS_WAS = "proposal 16"


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute("delete from s5.company_policies where key = 'language_communities'")


def downgrade() -> None:
    op.execute(
        "insert into s5.company_policies (key, company_category, title, says, status, basis, proposal_id, ordinal) "
        f"values ('language_communities', 'purpose', {_q(_TITLE_WAS)}, {_q(_SAYS_WAS)}, 'proposed', {_q(_BASIS_WAS)}, "
        "(select id from s5.proposals where id = 16), 7) "
        "on conflict (key) do nothing"
    )
