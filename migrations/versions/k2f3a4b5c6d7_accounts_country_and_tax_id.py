"""A member's country and optional business tax number, given when they register (7 December 2026).

Revision ID: k2f3a4b5c6d7
Revises: c7f4928a1b3e
Create Date: 2026-12-07 14:00:00.000000

The non-profit sells training. The country says whether a customer pays GST (Australians, once the non-profit is
registered for it) and which other country's tax may apply; the tax number (an ABN, an EU VAT number) says the
customer is a business, which can pay that tax itself. Existing accounts keep a null country until they give one.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "k2f3a4b5c6d7"
down_revision: str | Sequence[str] | None = "c7f4928a1b3e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE public.accounts
            ADD COLUMN IF NOT EXISTS country char(2) CHECK (country ~ '^[A-Z]{2}$'),
            ADD COLUMN IF NOT EXISTS tax_id text CHECK (char_length(tax_id) BETWEEN 2 AND 32)
        """
    )


def downgrade() -> None:
    op.execute("ALTER TABLE public.accounts DROP COLUMN IF EXISTS tax_id, DROP COLUMN IF EXISTS country")
