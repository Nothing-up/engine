# Charter enforcement — Step 2 (18 December 2026)

This is the database and launch-row half of `charter-enforcement-plan.md`. It has been run only
on isolated test databases. Nothing in this note authorises applying it to the live database.

## What the migration adds

Revision `c1h4r7e8n9f0` adds:

- `fleet.charter_stages`: the model, tokeniser, optimiser, phases, data, evals, checkpoint policy
  and seed for one stage of a charter version, plus `parent_checkpoint` for stages after the
  first.
- `fleet.launch_rows`: immutable, content-addressed generated specs. `run_id` is the launch id.
- `fleet.create_launch_row(charter, version, stage, variant, seed)`: the only writer of launch
  rows. A draft version is refused; a later stage gets the parent checkpoint; experimental
  variants apply their delta and caps.
- `fleet.runs.charter_stage`, `fleet.runs.launch_id`, `fleet.runs.legacy`. Existing rows are
  marked legacy. A new row cannot be legacy and must reference an approved version, stage and
  launch row.
- Immutability guards for approved charter versions, values, stages and launch rows.
- `token_cap` and `spend_cap` on experimental `fleet.charter_variants`; new experiments require
  both. Existing variants are left as history.

The existing `fleet.launch_charters` table is the older expedition -> charter-version selector
and is untouched.

## Commands

Use an explicit scratch URL, never the live one:

```sh
NOTHINGUP_PG=postgresql://user@host:port/scratch python -m alembic upgrade head
NOTHINGUP_PG=... python -m nothingup charter import-locked /path/to/flagship_100m_spec.json
NOTHINGUP_PG=... python -m nothingup charter launch 100m 3 2
```

`import-locked` creates a **draft** version with 7 stages and complete Muon settings. It does not
approve it. Approval remains the existing explicit step (`charter current`, `--said "..."`, or
the Charters UI sign-off).

The import reports any stage settings the Step 1 data-path gate refuses (for example
`atomic_pack` on the rolling megashard path), and `rl` settings no trainer reads. Those are
deliberately surfaced rather than silently changed, and a stage that has one cannot launch.
`--drop-unsupported` removes the data-path ones and names them in the draft's note.

## Before and after the migration

The new rules start only once the migration is applied. Before it, runs read and write as before,
chartered specs are rendered and compared as before, and variant caps are not stored (which is
said). The box's receipt and checks (steps 3 and 4) work either way.

## Safe verification performed

- A database built only by `alembic upgrade head` passes the Postgres tests for drafts, immutable
  approved versions/values/stages/launch rows, parent checkpoints, incomplete Muon settings,
  new-run charter requirements, legacy flags and experiment caps.
- A clean restore of the 2 December real backup (its available copy has 586 runs, 168 already
  bound to charter versions) migrates without changing them; after migration all 586 are
  `legacy = true`.
- Importing the locked JSON on that copy gives version 3 as a draft and seven stages. After
  approving only that test copy, `create_launch_row` returns a deterministic launch/run id;
  a changed charter value in another approved version produces a different id.
- The live 595-run database was not available for this run and was not touched. The live
  coordinator must be redeployed and the role must be checked before applying this for real.

## Role note

`infra/main.bicep` describes `thorp_app` as the least-privilege API role, while Alembic and
backups use the admin `thorp`. The migration revokes ordinary DML on `fleet.launch_rows` when
those roles exist and grants only execution of the launch function. PostgreSQL table owners
can still disable triggers or alter tables, so the coordinator must use a non-owner runtime
role for this boundary to be hard. This must be checked before the live migration.
