"""Policy `hf_cargo` admits the house's Azure shard container beside the Hugging Face bucket.

Revision ID: q3e4f5a6b7c8
Revises: p2d3e4f5a6b7
Create Date: 2026-12-09 18:00:00.000000

Justin, 9 December: "It's not like we're not going to use azure" -- the shards go to Azure with the Library
(container `thorp-shards` in stnothinguplibrary); a Vast voyage may pull from there or from the HF bucket, still
never over the home uplink. The row is changed only while it reads as it did, so a later edit by hand is left alone.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "q3e4f5a6b7c8"
down_revision: str | Sequence[str] | None = "p2d3e4f5a6b7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

WAS = (
    "Every Vast voyage pulls its training shards from the Hugging Face shard bucket (`hf://buckets/...`, "
    "pushed with `thorp cargo push <spec>`), never over the home uplink. Cloud-megashard-only voyages "
    "already send zero shard bytes from home.",
    '2026-12-01, Justin: "we should have a rule that we only use HF and never local"',
)
NOW = (
    "Every Vast voyage pulls its training shards from the cloud shard store, the Hugging Face shard bucket "
    "(`hf://buckets/...`) or the house's Azure container (`az://thorp-shards`), pushed with `thorp cargo push "
    "<spec>`, never over the home uplink. Cloud-megashard-only voyages already send zero shard bytes from home.",
    '2026-12-01, Justin: "we should have a rule that we only use HF and never local"; 2026-12-09, Justin: '
    "\"It's not like we're not going to use azure\" (Azure allowed beside HF)",
)


def _set(was: tuple[str, str], now: tuple[str, str]) -> None:
    op.get_bind().execute(
        sa.text(
            "update metasystem.s5_policies set statement = :s, adopted = :a "
            "where key = 'hf_cargo' and statement = :ws and adopted = :wa"
        ),
        {"s": now[0], "a": now[1], "ws": was[0], "wa": was[1]},
    )


def upgrade() -> None:
    _set(WAS, NOW)


def downgrade() -> None:
    _set(NOW, WAS)
