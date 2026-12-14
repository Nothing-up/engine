"""Promote Ned Kelly 7M 8k tokeniser to official and prune library.tokenisers to the 4 official house tokenisers.

Revision ID: b3c4d5e6f7a8
Revises: a2b3c4d5e6f7
Create Date: 2026-12-06 22:05:00.000000

Retains strictly the 4 active/passported official house tokenisers:
  - `276c192f6fe73b4465d13175e60a6956f8767d2a` (`spm-bpe-2k`, 2,048 — Ned Kelly 400k Ogden)
  - `bc5c5da51c101c01e540b47fb8d539ac465deb1d` (`spm-bpe-8k`, 8,192 — Ned Kelly 7M Flagship)
  - `db9a6d2a98224071d28050d77512c4e15b529114` (`spm-bpe-16k`, 16,384 — Edith Cowan 70M Base A)
  - `6f872e7d723cfafef392de49e0d53a0bbfb35ba2` (`byte-bpe-32k`, 32,768 — Unified 32k Regex Byte-BPE)
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "b3c4d5e6f7a8"
down_revision: str | Sequence[str] | None = "a2b3c4d5e6f7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KEPT_OFFICIAL_IDS: tuple[str, ...] = (
    "276c192f6fe73b4465d13175e60a6956f8767d2a",
    "bc5c5da51c101c01e540b47fb8d539ac465deb1d",
    "db9a6d2a98224071d28050d77512c4e15b529114",
    "6f872e7d723cfafef392de49e0d53a0bbfb35ba2",
)


def upgrade() -> None:
    conn = op.get_bind()
    conn.execute(text("SET LOCAL statement_timeout = '120s'"))

    # 1. Promote Ned Kelly 7M's passported 8k tokeniser (`bc5c5da51c10...`) to official (`spm-bpe-8k`)
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET official = false, updated_at = now()
            WHERE preset_key = 'spm-bpe-8k' AND official AND id <> 'bc5c5da51c101c01e540b47fb8d539ac465deb1d'
            """
        )
    )
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET official = true,
                preset_key = 'spm-bpe-8k',
                name = 'Ned Kelly 7M Aussie 8k SPM-BPE',
                why = 'Official 8,192-piece SentencePiece BPE for Ned Kelly 7M flagship (marks-v1, control & AU rating marks)',
                updated_at = now()
            WHERE id = 'bc5c5da51c101c01e540b47fb8d539ac465deb1d'
            """
        )
    )

    # 2. Detach `pieces_of_id` on grafts before deleting non-kept rows (so self-FK ON DELETE RESTRICT does not block)
    conn.execute(
        text(
            """
            UPDATE library.tokenisers
            SET pieces_of_id = NULL
            WHERE id <> ALL(:kept)
            """
        ),
        {"kept": list(KEPT_OFFICIAL_IDS)},
    )

    # 3. Prune all non-official / scratch / retired tokenisers (cascades cleanly to `library.tokeniser_documents` & `document_shards`)
    conn.execute(
        text(
            """
            DELETE FROM library.tokenisers
            WHERE id <> ALL(:kept)
              AND NOT official
            """
        ),
        {"kept": list(KEPT_OFFICIAL_IDS)},
    )
    conn.execute(
        text(
            """
            DELETE FROM library.tokenisers
            WHERE id <> ALL(:kept)
            """
        ),
        {"kept": list(KEPT_OFFICIAL_IDS)},
    )


def downgrade() -> None:
    # Pruned scratch/experimental tokeniser rows are intentionally not restored on downgrade.
    pass
