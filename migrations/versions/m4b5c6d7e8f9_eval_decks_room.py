"""library.eval_decks gets a room: each hole-card deck is filed by wing and room.

Revision ID: m4b5c6d7e8f9
Revises: l3a4b5c6d7e8
Create Date: 2026-12-08 14:00:00.000000

8 December 2026 (Justin: "are these hole cards categorised within the postgres table"): the decks were filed by
`wing` only, and three of ten had one. The v1 decks (backend/scripts/make/make_hole_card_decks_v1.py) are filed by
wing and room (world narrative, encyclopaedic, health, mining, agriculture, robotics, maths, chat...), so a ship's
bits per byte can be read room by room. A nullable column; no row is changed.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "m4b5c6d7e8f9"
down_revision: str | Sequence[str] | None = "l3a4b5c6d7e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE library.eval_decks ADD COLUMN IF NOT EXISTS room text")
    op.execute("COMMENT ON COLUMN library.eval_decks.room IS 'the room of its wing the deck reads (8 December 2026)'")


def downgrade() -> None:
    op.execute("ALTER TABLE library.eval_decks DROP COLUMN IF EXISTS room")
