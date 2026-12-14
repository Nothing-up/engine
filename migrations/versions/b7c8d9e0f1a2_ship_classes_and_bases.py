"""Ship classes and their bases as data (2 December).

A **ship class** is a family (Edith Cowan, Fred Emery, Ned Kelly). A **base** is a frozen, trained starting point
belonging to a class. Edith Cowan has two: Base A (control) and Base B (recommended), which differ in mixer — GDN
against NoPE — so the difference is a `variant` on the base, not a separate class.

Before this migration the same knowledge lived in three places: `SHIP_CLASSES` and `ShipClassId` in
`frontend/src/lib/factoryGlossary.ts`, the ternary cascade in `composeShipSpec`, and `_templates()` in
`thorp/app/dash/routes/factory.py`. A fourth class meant editing all three. After it, a class is a row.

Bases are immutable: a correction is a new row whose `supersedes` names the old one, so a passport that records a
`base_id` resolves forever.
"""

from __future__ import annotations

from alembic import op

revision = "b7c8d9e0f1a2"
down_revision = "a3b4c5d6e7f8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "create table if not exists s1.ship_classes ("
        "  id text primary key check (id ~ '^[a-z0-9-]{2,48}$'),"
        "  title text not null,"
        "  size text not null,"
        "  slug text not null unique,"
        "  defaults jsonb not null default '{}'::jsonb,"
        "  basis jsonb not null default '{}'::jsonb,"
        "  visibility text not null default 'public' check (visibility in ('public','unlisted')),"
        "  created_at timestamptz not null default now())"
    )
    op.execute(
        "create table if not exists s1.ship_bases ("
        "  id text primary key check (id ~ '^[a-z0-9.@-]{2,80}$'),"
        "  class_id text not null references s1.ship_classes(id) on delete cascade,"
        "  code text not null,"
        "  label text not null,"
        "  variant jsonb not null default '{}'::jsonb,"
        "  model jsonb not null,"
        "  checkpoint jsonb not null default '{}'::jsonb,"
        "  measured jsonb not null default '{}'::jsonb,"
        "  charter jsonb not null default '{}'::jsonb,"
        "  supersedes text references s1.ship_bases(id),"
        "  status text not null default 'recommended' check (status in ('control','recommended','retired')),"
        "  created_at timestamptz not null default now(),"
        "  unique (class_id, code))"
    )
    op.execute("create index if not exists ship_bases_class_idx on s1.ship_bases (class_id)")
    op.execute("create index if not exists ship_bases_status_idx on s1.ship_bases (status)")


def downgrade() -> None:
    op.execute("drop table if exists s1.ship_bases")
    op.execute("drop table if exists s1.ship_classes")
