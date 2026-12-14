"""Fred Emery is the 500m class; the 300m retires (decision 605).

Revision ID: t6b7c8d9e0f1
Revises: s5a6b7c8d9e0
Create Date: 2026-12-10 16:00:00.000000

10 December, Justin: "for E2, wouldn't we run that at 500m? Wouldn't we retire all references to 300m and just lock
in the 500m?", then "Yes, retire 300m". The 500m is the first public model of decision 562 (1,000 tokens a parameter).

- `fleet.models` nothing-up/fred-emery: params_m 300 -> 500.
- `fleet.ship_classes` fred-emery: size and the shape's shipSize `300m` -> `500m`; the aim names the 500m. The lock
  and its gate stay as they were (the gate is Justin's, not this migration's).
- `fleet.ship_bases` fred-emery-base-b, the 300M draft: retired. Its label and run spec stay, as history.

Registered run specs (300m@c1-hull-exp-1..4, 300m@c1-fred-emery) are records and are not touched.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "t6b7c8d9e0f1"
down_revision: str | Sequence[str] | None = "s5a6b7c8d9e0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AIM_500 = "Fred Emery 500m: the first public model, to beat Maincoder-1B on all 37 industry standards (decisions 562, 605)"
AIM_300 = "Mobile 300M 4:1 Gated DeltaNet + NoPE flagship"


def _set_size(size: str, aim: str) -> None:
    op.execute(
        f"update fleet.models set params_m = {500.0 if size == '500m' else 300.0} where model_key = 'nothing-up/fred-emery'"
    )
    op.execute(
        f"""
        update fleet.ship_classes
           set size = '{size}',
               defaults = jsonb_set(jsonb_set(defaults::jsonb, '{{size}}', '"{size}"'), '{{shape,shipSize}}', '"{size}"'),
               basis = jsonb_set(basis::jsonb, '{{aim}}', to_jsonb('{aim}'::text))
         where id = 'fred-emery'
        """
    )


def upgrade() -> None:
    _set_size("500m", AIM_500)
    op.execute(
        "update fleet.ship_bases set status = 'retired' where id = 'fred-emery-base-b' and status = 'draft'"
    )


def downgrade() -> None:
    _set_size("300m", AIM_300)
    op.execute(
        "update fleet.ship_bases set status = 'draft' where id = 'fred-emery-base-b' and status = 'retired'"
    )
