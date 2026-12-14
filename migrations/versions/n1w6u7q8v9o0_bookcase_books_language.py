"""library.bookcase_books carries each document's language (12 December 2026).

Justin: "in the room ... we should have a filter for language". The view the room pages read (m0v5t6p7u8n9) is rebuilt with
`language` (library.documents.language: en, grc, la, sux, ...). The swap is one transaction: readers wait for it (about a
minute and a half on Azure) and then see the new definition, a superset of the old.

Revision ID: n1w6u7q8v9o0
Revises: m0v5t6p7u8n9
Create Date: 2026-12-12 17:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "n1w6u7q8v9o0"
down_revision: str | Sequence[str] | None = "m0v5t6p7u8n9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_VIEW = """
    CREATE MATERIALIZED VIEW library.bookcase_books AS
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
           {language}
           l.posture, l.reader_label, l.readable_on_site, l.kindle_redistributable,
           m.published_year,
           (d.title ~ ' volume [0-9]+') AS is_volume
    FROM library.document_bookcases x
    JOIN library.bookcases b ON b.key = x.bookcase_key
    JOIN library.documents d ON d.id = x.document_id
    JOIN library.licences l ON l.id = d.licence_id
    LEFT JOIN library.document_metadata m ON m.document_id = d.id
"""


def _build(language: bool) -> None:
    conn = op.get_bind()
    # building reads every placed document (about a minute on Azure), past the server's statement timeout
    conn.execute(text("SET LOCAL statement_timeout = 0"))
    conn.execute(text("DROP MATERIALIZED VIEW IF EXISTS library.bookcase_books"))
    conn.execute(text(_VIEW.format(language="d.language," if language else "")))
    conn.execute(
        text("CREATE UNIQUE INDEX bookcase_books_pk ON library.bookcase_books (id, bookcase_key)")
    )
    conn.execute(
        text("CREATE INDEX bookcase_books_bookcase ON library.bookcase_books (bookcase_key)")
    )
    conn.execute(
        text(
            "CREATE INDEX bookcase_books_room ON library.bookcase_books (room_key) WHERE first_in_room"
        )
    )
    conn.execute(
        text(
            "CREATE INDEX bookcase_books_wing ON library.bookcase_books (wing_key) WHERE first_in_wing"
        )
    )


def upgrade() -> None:
    _build(language=True)


def downgrade() -> None:
    _build(language=False)
