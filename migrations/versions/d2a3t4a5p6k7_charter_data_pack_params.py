"""The data pack as charter parameters: data.megashards, data.megashards_prefix, data.licence (18 December 2026).

A variant's delta can only name a parameter with a spec path, so without these no arm can read another pack.

Revision ID: d2a3t4a5p6k7
Revises: c1h4r7e8n9f0
"""

from alembic import op

revision = "d2a3t4a5p6k7"
down_revision = "c1h4r7e8n9f0"
branch_labels = None
depends_on = None

PARAMS = (
    ("data.megashards", "packed shards", "The packed token shards the ship reads, by path or bucket address."),
    ("data.megashards_prefix", "shard prefix", "Where the pack sits inside its store."),
    ("data.licence", "data licence", "The licence class of what is read; the run is bound by it."),
)


def upgrade() -> None:
    for key, label, gloss in PARAMS:
        # an empty catalogue is left empty: `charter_catalogue.seed` fills it whole, these rows included
        op.execute(
            "insert into fleet.params (key, grp, label, gloss, kind, spec_path, sizes, ordinal) "
            f"select '{key}', 'reading', '{label}', $g${gloss}$g$, 'text', '{key}', '{{}}', "
            "(select max(ordinal) + 1 from fleet.params) "
            "where exists (select 1 from fleet.params) on conflict (key) do nothing"
        )
        op.execute(
            "insert into fleet.components (param, value, name, gloss, status, backends) "
            f"select '{key}', 'set', '{label}', $g${gloss}$g$, 'built', '{{mlx,torch}}' "
            f"where exists (select 1 from fleet.params where key = '{key}') on conflict (param, value) do nothing"
        )


def downgrade() -> None:
    for key, _label, _gloss in PARAMS:
        op.execute(f"delete from fleet.components where param = '{key}'")
        op.execute(f"delete from fleet.params where key = '{key}'")
