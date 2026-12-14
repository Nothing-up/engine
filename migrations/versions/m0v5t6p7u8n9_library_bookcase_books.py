"""A browsable copy of what each bookcase holds: library.bookcase_books (12 December 2026).

The room pages list a room's books with filters. Reading them through library.documents (whose rows carry the whole
text) cost 10 to 70 seconds a question on Azure, because the planner reads every document to find a room's few
thousand. This materialised view joins a bookcase's documents once to the light facts a page needs (title, author,
source, size, licence posture, year, land, whether a row is a packed volume), one row a document a bookcase, with
`first_in_room` and `first_in_wing` marking each document's first row in a room and in a wing so a room or a wing
counts a document once. It is refreshed (concurrently) after documents are placed: `library_tree.refresh()`.

Revision ID: m0v5t6p7u8n9
Revises: l9u4s5o6t7m8
Create Date: 2026-12-12 14:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "m0v5t6p7u8n9"
down_revision: str | Sequence[str] | None = "l9u4s5o6t7m8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    # building the view reads every placed document (about a minute on Azure), past the server's statement timeout
    conn.execute(text("SET LOCAL statement_timeout = 0"))
    conn.execute(
        text(
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS library.bookcase_books AS
            SELECT x.document_id AS id,
                   x.bookcase_key,
                   b.room_key,
                   split_part(x.bookcase_key, '/', 1) AS wing_key,
                   x.is_primary,
                   row_number() OVER (PARTITION BY x.document_id, b.room_key
                                      ORDER BY x.is_primary DESC, x.bookcase_key) = 1 AS first_in_room,
                   row_number() OVER (PARTITION BY x.document_id, split_part(x.bookcase_key, '/', 1)
                                      ORDER BY x.is_primary DESC, x.bookcase_key) = 1 AS first_in_wing,
                   d.title, d.author, d.source, d.chars, d.nation,
                   l.posture, l.reader_label, l.readable_on_site, l.kindle_redistributable,
                   m.published_year,
                   (d.title ~ ' volume [0-9]+') AS is_volume
            FROM library.document_bookcases x
            JOIN library.bookcases b ON b.key = x.bookcase_key
            JOIN library.documents d ON d.id = x.document_id
            JOIN library.licences l ON l.id = d.licence_id
            LEFT JOIN library.document_metadata m ON m.document_id = d.id
            """
        )
    )
    conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS bookcase_books_pk ON library.bookcase_books (id, bookcase_key)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS bookcase_books_bookcase ON library.bookcase_books (bookcase_key)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS bookcase_books_room ON library.bookcase_books (room_key) WHERE first_in_room"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS bookcase_books_wing ON library.bookcase_books (wing_key) WHERE first_in_wing"))


def downgrade() -> None:
    op.get_bind().execute(text("DROP MATERIALIZED VIEW IF EXISTS library.bookcase_books"))
