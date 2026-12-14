"""Drop obsolete library.web_pages (3.2 GB) and library.web_publications (451 MB) tables.

Revision ID: i0d1e2f3a4b5
Revises: h9c0d1e2f3a4
Create Date: 2026-12-07 08:55:00.000000

Both tables existed exclusively for the legacy CSV-list "Publications" tab in `BooksModal` over JoeyLLM
web crawl volumes (`australian-web-1b`, `australian-web-5b`), accounting for ~3.65 GB (~70% of Azure Postgres)
with only 7 index scans total since cutover. Raw `.pages.json` page indexes remain on disk if ever needed.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "i0d1e2f3a4b5"
down_revision: str | Sequence[str] | None = "h9c0d1e2f3a4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = 0"))
    conn.execute(text("DROP TABLE IF EXISTS library.web_publications CASCADE"))
    conn.execute(text("DROP TABLE IF EXISTS library.web_pages CASCADE"))


def downgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS library.web_pages (
            book_id   text NOT NULL,
            page      integer NOT NULL,
            source    text NOT NULL,
            raw_at    integer NOT NULL,
            chars     integer NOT NULL,
            shown_at  integer NOT NULL,
            url       text,
            site      text,
            crawled   text,
            dump      text,
            PRIMARY KEY (book_id, page)
        );
        CREATE INDEX IF NOT EXISTS web_pages_site ON library.web_pages (site);
        CREATE INDEX IF NOT EXISTS web_pages_book ON library.web_pages (book_id);
        CREATE TABLE IF NOT EXISTS library.web_publications (
            list      text NOT NULL,
            list_sha1 text NOT NULL,
            site      text NOT NULL,
            pages     integer NOT NULL,
            volumes   integer NOT NULL,
            chars     bigint NOT NULL,
            first     text,
            last      text,
            PRIMARY KEY (list, site)
        );
        CREATE INDEX IF NOT EXISTS web_publications_list ON library.web_publications (list, list_sha1);
        """
    )
