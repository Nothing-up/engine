"""Fill the descriptions of Library sources a gather registered bare (name, publisher, what it holds, how it came).

Revision ID: r4f5a6b7c8d9
Revises: q3e4f5a6b7c8
Create Date: 2026-12-09 19:00:00.000000

9 December: `library.sources` is filled from `library_sources.seed_rows()` only by migrations; a gather adds a bare
row (its id, licence, wing, status). The 58 sources added since 2 December showed on /library/sources with no name,
publisher or description. This copies the seed's descriptive fields into rows whose publisher is still blank, and
leaves a row's licence, wing and status as the gather set them; a row someone has described is left alone.
"""

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "r4f5a6b7c8d9"
down_revision: str | Sequence[str] | None = "q3e4f5a6b7c8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FIELDS = ("name", "publisher", "publisher_key", "licence_notes", "rights_raw", "nation", "kind", "origin_kind",
          "adapter", "holds", "access", "after_rule", "url", "how")  # fmt: skip


def upgrade() -> None:
    from nothingup.corpus import library_sources

    conn = op.get_bind()
    blank = {r[0] for r in conn.execute(text(
        "SELECT id FROM library.sources WHERE publisher IS NULL OR publisher = ''"))}  # fmt: skip
    rows = [{k: r.get(k) for k in ("id", *FIELDS)} for r in library_sources.seed_rows()
            if r["id"] in blank and (r.get("publisher") or "").strip()]  # fmt: skip
    if rows:
        sets = ", ".join(f"{f} = :{f}" for f in FIELDS)
        conn.execute(text(f"UPDATE library.sources SET {sets}, updated_at = now() "
                          "WHERE id = :id AND (publisher IS NULL OR publisher = '')"), rows)  # fmt: skip


def downgrade() -> None:
    """Descriptions only: nothing to undo."""
