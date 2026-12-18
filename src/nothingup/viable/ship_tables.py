"""The ship registry's table: `fleet.ship_bases` (the ship classes are folded into `fleet.models`).

`ship_bases` lives in `fleet` (Nothing Up's internal fleet spine). Declared on `models.Base` so
`alembic revision --autogenerate` sees every column, foreign key, and partial unique index.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from nothingup.viable.s3_control.models import Base

SCHEMA = "fleet"


class ShipBase(Base):
    """One frozen starting point of a class on either the `'research'` or `'commercial'` licence track."""

    __tablename__ = "ship_bases"
    __table_args__ = (
        CheckConstraint("licence_track in ('research','commercial')", name="ship_base_licence_track"),
        CheckConstraint("status in ('draft','active','control','retired')", name="ship_base_status"),
        CheckConstraint("run_spec_id is not null or run_id is not null", name="ship_base_provenance"),
        UniqueConstraint("class_id", "code", name="ship_base_class_code"),
        Index(
            "ship_bases_active_track_uidx",
            "class_id",
            "licence_track",
            unique=True,
            postgresql_where=text("status = 'active'"),
        ),
        Index("ship_bases_status_idx", "status"),
        Index("ship_bases_run_id_idx", "run_id"),
        Index("ship_bases_tokeniser_idx", "tokeniser_id"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    class_id: Mapped[str] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.models.class_id", ondelete="CASCADE"), nullable=False
    )
    code: Mapped[str] = mapped_column(Text, nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    licence_track: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="draft")
    tokeniser_id: Mapped[str] = mapped_column(
        Text, ForeignKey("library.tokenisers.id", ondelete="RESTRICT"), nullable=False
    )
    run_spec_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.run_specs.run_id", ondelete="SET NULL"), nullable=True
    )
    run_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey(f"{SCHEMA}.runs.run_id", ondelete="SET NULL"), nullable=True
    )
    supersedes: Mapped[str | None] = mapped_column(Text, ForeignKey(f"{SCHEMA}.ship_bases.id"), nullable=True)
    variant: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    model: Mapped[dict] = mapped_column(JSONB, nullable=False)
    checkpoint: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    measured: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
