"""Record what the store already holds: the charter variants' model and base, and the hf_cargo policy's row.

Revision ID: s4b5c6d7e8f9
Revises: r3a4b5c6d7e8
Create Date: 2026-12-02 23:30:00.000000

Two pieces of the store had no migration (found 2 December by the test suite, which builds its database from the
migrations alone):

- **fleet.charter_variants**: `charter_arms.add_arm` writes `model` and `base` and accepts the kind
  `hull_experiment` since 9d19bf2d (1 December, the Factory's three modes). The Azure store was changed by hand
  that day: the two columns, their checks, the widened kind check and the rule that an experiment (either kind)
  proves something. This writes the same definitions, so on that store it changes nothing (each step is guarded
  or replaces a constraint with its identical self), and a store built from the migrations matches it.
- **metasystem.s5_policies**: the policy `hf_cargo` (8e9ac31b, 1 December; Justin: "we should have a rule that we
  only use HF and never local") is in the code with no row. The row is the code's own words, enforced at the gate,
  after the voyage policies already there. A row already present is left as it is.
- **the policy `stores`** was retired in the code on 1 December (a86fc5be; Justin): not enforced, no opt-in, its
  statement saying so. Its row still read as the live rule; it now says what the code says. Only the row as it was
  is changed, so a later edit by hand is left alone.
- **three policies the Azure store already reads as not enforced** (`fitout`, `ogden`, `prechecks`, as the code
  says) were still enforced in a store built from the migrations. Set as the Azure store has them.

The statements of eight policies differ between the code and the Azure store in both directions (the code has the
schema renames, the store has Justin's later words on `tokens`); which text is right is his call, so they are not
touched here.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "s4b5c6d7e8f9"
down_revision: str | Sequence[str] | None = "r3a4b5c6d7e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

HF_CARGO_STATEMENT = (
    "Every Vast voyage pulls its training shards from the Hugging Face shard bucket (`hf://buckets/...`, "
    "pushed with `thorp cargo push <spec>`), never over the home uplink. Cloud-megashard-only voyages "
    "already send zero shard bytes from home."
)
HF_CARGO_ADOPTED = '2026-12-01, Justin: "we should have a rule that we only use HF and never local"'
STORES_LIVE = "A run reads the ship's stores (the prose stores or the trigram stores) or opts out in words."
STORES_RETIRED = "Retired (1 December): legacy prose/trigram stores opt-in replaced by the five canonical Library Wings."
STORES_ADOPTED = "2026-11-07 15:55, Justin; retired 2026-12-01, Justin"


def _replace_check(name: str, definition: str) -> None:
    op.execute(f"alter table fleet.charter_variants drop constraint if exists {name}")
    op.execute(f"alter table fleet.charter_variants add constraint {name} check ({definition})")


def upgrade() -> None:
    op.execute("alter table fleet.charter_variants add column if not exists model text")
    op.execute("alter table fleet.charter_variants add column if not exists base text")
    _replace_check("charter_variants_model_check", "model is null or model in ('ned-kelly', 'edith-cowan', 'fred-emery')")
    _replace_check("charter_variants_base_check", "base is null or base in ('base-a', 'base-b')")
    _replace_check("charter_variants_kind_check", "kind in ('base', 'experiment', 'hull_experiment', 'rigged')")
    _replace_check("an_experiment_proves_something", "(kind in ('experiment', 'hull_experiment')) = (cardinality(proves) > 0)")
    op.execute(
        "insert into metasystem.s5_policies (key, category, statement, adopted, enforced, opt_in, ordinal, where_at) "
        "select 'hf_cargo', 'voyage', $s$" + HF_CARGO_STATEMENT + "$s$, $a$" + HF_CARGO_ADOPTED + "$a$, true, false, "
        "coalesce((select max(ordinal) from metasystem.s5_policies), 0) + 1, 'gate' "
        "on conflict (key) do nothing"
    )
    op.execute(
        "update metasystem.s5_policies set statement = $r$" + STORES_RETIRED + "$r$, adopted = $a$" + STORES_ADOPTED
        + "$a$, enforced = false, opt_in = false where key = 'stores' and statement = $l$" + STORES_LIVE + "$l$"
    )
    op.execute("update metasystem.s5_policies set enforced = false where key in ('fitout', 'ogden', 'prechecks') and enforced")


def downgrade() -> None:
    op.execute(
        "update metasystem.s5_policies set statement = $l$" + STORES_LIVE + "$l$, opt_in = true "
        "where key = 'stores' and statement = $r$" + STORES_RETIRED + "$r$"
    )
    op.execute("delete from metasystem.s5_policies where key = 'hf_cargo'")
    _replace_check("an_experiment_proves_something", "(kind = 'experiment') = (cardinality(proves) > 0)")
    _replace_check("charter_variants_kind_check", "kind in ('base', 'experiment', 'rigged')")
    op.execute("alter table fleet.charter_variants drop constraint if exists charter_variants_base_check")
    op.execute("alter table fleet.charter_variants drop constraint if exists charter_variants_model_check")
    op.execute("alter table fleet.charter_variants drop column if exists base")
    op.execute("alter table fleet.charter_variants drop column if exists model")
