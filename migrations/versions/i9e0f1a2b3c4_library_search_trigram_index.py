"""Two indexes on the Library's titles and authors, for the search across every wing.

Revision ID: i9e0f1a2b3c4
Revises: g7c8d9e0f1a2
Create Date: 2026-12-23 13:00:00.000000

`GET /api/library/search` (nothingup.corpus.library_rooms.search) looks for words anywhere in a title or an author. With
no index that reads all of library.bookcase_books, about a million rows, on a server whose disk is its slowest part.
Both indexes cover each book's primary shelf only, so a book on several shelves is found once.

- `bookcase_books_search`: a GIN trigram index over the title and author together, for a word anywhere in either.
- `bookcase_books_title`: the first 100 characters of each title, lower-cased and sorted, for the titles that begin with
  the search. Without it "mary" reads every book by a Mary to find the few titles that begin so. (100 characters, because
  a B-tree refuses an entry over about 2,700 bytes.)

- `pg_trgm` must be on the Azure server's `azure.extensions` allow-list before this runs, or CREATE EXTENSION is refused.
- Built concurrently: the room pages go on reading while it builds. A concurrent build that was cut short leaves an
  invalid index behind, which IF NOT EXISTS would keep, so an invalid one is dropped first.
- `fastupdate = off`: a refresh of the view writes straight to the index, so no search pays for a pending list.
- The indexed expressions must stay the same as `library_rooms.SEARCH_TEXT` and `SEARCH_TITLE`, or Postgres will not use
  the indexes.
"""

from collections.abc import Sequence

from alembic import context, op
from sqlalchemy import text

revision: str = "i9e0f1a2b3c4"
down_revision: str | Sequence[str] | None = "g7c8d9e0f1a2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EXPRESSION = "' ' || coalesce(title, '') || ' ' || coalesce(author, '')"
TITLE_EXPRESSION = "lower(left(title, 100)) collate \"C\""
INDEXES = ("bookcase_books_search", "bookcase_books_title")


def _left_invalid(index: str) -> bool:
    if context.is_offline_mode():
        return False
    return bool(
        op.get_bind()
        .execute(
            text("select not indisvalid from pg_index where indexrelid = to_regclass(:name)"),
            {"name": f"library.{index}"},
        )
        .scalar()
    )


def _opclass() -> str:
    """gin_trgm_ops with the schema pg_trgm lives in, which may not be on this connection's search path."""
    schema = None
    if not context.is_offline_mode():
        schema = (
            op.get_bind()
            .execute(
                text(
                    "select quote_ident(n.nspname) from pg_extension e "
                    "join pg_namespace n on n.oid = e.extnamespace where e.extname = 'pg_trgm'"
                )
            )
            .scalar()
        )
    return f"{schema or 'public'}.gin_trgm_ops"


def upgrade() -> None:
    with op.get_context().autocommit_block():
        # the build reads the whole view, past the server's statement timeout
        op.execute("set statement_timeout = 0")
        op.execute("create extension if not exists pg_trgm with schema public")
        for index in INDEXES:
            if _left_invalid(index):
                op.execute(f"drop index concurrently if exists library.{index}")
        op.execute(
            "create index concurrently if not exists bookcase_books_search on library.bookcase_books "
            f"using gin (({EXPRESSION}) {_opclass()}) with (fastupdate = off) where is_primary"
        )
        op.execute(
            "create index concurrently if not exists bookcase_books_title on library.bookcase_books "
            f"(({TITLE_EXPRESSION})) where is_primary"
        )
        # the planner keeps figures on an indexed expression only once the table is analysed
        op.execute("analyze library.bookcase_books")
        op.execute("reset statement_timeout")


def downgrade() -> None:
    # pg_trgm stays: something else may have come to use it
    with op.get_context().autocommit_block():
        for index in INDEXES:
            op.execute(f"drop index concurrently if exists library.{index}")
