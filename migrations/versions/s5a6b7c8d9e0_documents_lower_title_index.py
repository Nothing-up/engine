"""An index on library.documents' lower-cased titles, for a shelf's rows that are matched by title.

Revision ID: s5a6b7c8d9e0
Revises: r4f5a6b7c8d9
Create Date: 2026-12-09 20:30:00.000000

9 December: `/api/library_books` resolved a shelf's rows by loading the whole register and killed the API's 4 GiB
container. It now asks only for the shelf's titles (`manifest.ids_by_title`, `lower(title) = any(...)`), which was a
9.6 s sequential scan of the million rows. Built concurrently, so gathers writing to the register are not blocked.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "s5a6b7c8d9e0"
down_revision: str | Sequence[str] | None = "r4f5a6b7c8d9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("create index concurrently if not exists documents_lower_title on library.documents (lower(title))")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("drop index concurrently if exists library.documents_lower_title")
