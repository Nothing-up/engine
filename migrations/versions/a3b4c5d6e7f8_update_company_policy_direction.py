"""Company policy direction: accelerator, Australian GPU data centres, Ends of Invention Lab & startup licence (2 December 2026).

Updates `s5.company_categories.about` for Purpose, Lab, Recall and Licence to reflect Justin's current overall policy
direction, adds `accelerator` (decided, under Purpose) and `startup_licence` (owed, under Licence). Garden is left
unchanged.

Revision ID: a3b4c5d6e7f8
Revises: f2a3b4c5d6e7
Create Date: 2026-12-02 07:08:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "a3b4c5d6e7f8"
down_revision = "f2a3b4c5d6e7"
branch_labels = None
depends_on = None

_ABOUT_WAS = {
    "purpose": "the ladder of sizes, the records a ship is judged on, Australian first, the book and the Training, the public launch",
    "lab": "the live rules of the machine: what a ship may read, what it is built as, how a voyage sets out, what it may cost, and what is recorded. The gate enforces them",
    "recall": "who may halt, withdraw or disable a model, on what evidence, and where the exercise is recorded",
    "licence": "the licences, the commercial approvals, the assignment of the work, contributions, the names, and other people's rights",
}

_ABOUT = {
    "purpose": (
        "helping Australia compete on the world stage through the Nothing Up accelerator: advancing education, "
        "aligning startups closely with Australian GPU data centres, and ensuring future models carry full Passport provenance"
    ),
    "lab": (
        "deep integration with Australian-owned data centres and radical simplification so any AI startup can easily "
        "build highly customised models via Ends of Invention's Lab, backed by the live gate rules"
    ),
    "recall": (
        "who may halt, withdraw or disable a model, on what evidence, and where the exercise is recorded — "
        "still needs deep thought; not yet settled"
    ),
    "licence": (
        "every startup using Ends of Invention will need a licence (terms still to be decided), alongside the open "
        "licences, commercial approvals, assignment, contributions and trade marks"
    ),
}

_ACCEL_SAYS = (
    "Create the Nothing Up accelerator so Australia competes on the world stage: advance our education aims, "
    "connect AI startups closely with Australian GPU data centres, and ensure all participating startups use "
    "Passport full provenance in their future models."
)

_STARTUP_LICENCE_SAYS = (
    "Every startup using Ends of Invention will need a licence; what that licence entails is still to be decided."
)


def _q(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    for key, about in _ABOUT.items():
        op.execute(f"update s5.company_categories set about = {_q(about)} where key = {_q(key)}")

    op.execute(
        "insert into s5.company_policies (key, company_category, title, says, status, basis, proposal_id, ordinal) "
        f"values ('accelerator', 'purpose', 'The Nothing Up accelerator', {_q(_ACCEL_SAYS)}, "
        "'decided', '2 December, Justin', null, -1) "
        "on conflict (key) do update set title = excluded.title, says = excluded.says, "
        "status = excluded.status, basis = excluded.basis"
    )
    op.execute(
        "insert into s5.company_policies (key, company_category, title, says, status, basis, proposal_id, ordinal) "
        f"values ('startup_licence', 'licence', 'Ends of Invention startup licence', {_q(_STARTUP_LICENCE_SAYS)}, "
        "'owed', '2 December, Justin', null, 12) "
        "on conflict (key) do update set title = excluded.title, says = excluded.says, "
        "status = excluded.status, basis = excluded.basis"
    )


def downgrade() -> None:
    op.execute("delete from s5.company_policies where key in ('accelerator', 'startup_licence')")
    for key, about in _ABOUT_WAS.items():
        op.execute(f"update s5.company_categories set about = {_q(about)} where key = {_q(key)}")
