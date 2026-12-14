"""VSM Wave 6: extract R1 fleet viable-system schema from remaining s1 tables and rewrite triggers.

Revision ID: l7f8a9b0c1d2
Revises: k6e7f8a9b0c1
Create Date: 2026-12-02 13:25:00.000000

Moves all 41 remaining `s1` tables and view `s1.charter_current` into `fleet`, rewrites the
6 PL/pgSQL trigger functions so their internal `s1.*` references target `fleet.*`, rebinds
their triggers, and drops the empty `s1` schema.
"""

from __future__ import annotations

from alembic import op

revision = "l7f8a9b0c1d2"
down_revision = "k6e7f8a9b0c1"
branch_labels = None
depends_on = None

TABLES: tuple[str, ...] = (
    "artifacts",
    "base_corpora",
    "base_options",
    "base_values",
    "bases",
    "book_loss_keys",
    "book_losses",
    "charter_values",
    "charter_variants",
    "charter_versions",
    "charters",
    "components",
    "crownings",
    "evals",
    "expedition_goals",
    "expedition_status",
    "expeditions",
    "families",
    "harbours",
    "launch_charters",
    "metric_latest",
    "metrics",
    "params",
    "passports",
    "run_expedition",
    "run_keys",
    "run_provenance",
    "run_specs",
    "run_stages",
    "run_state",
    "run_step_stats",
    "run_versions",
    "runs",
    "ship_bases",
    "ship_classes",
    "ships",
    "sizes",
    "table_talk",
    "voyages",
    "work",
    "yards",
)


def _create_trigger_functions(schema: str) -> None:
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION {schema}.charter_value_frozen() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        begin
          if (select status from {schema}.charter_versions where charter = old.charter and version = old.version) <> 'draft' then
            if tg_op = 'DELETE' then
              if exists (select 1 from {schema}.charter_versions where charter = old.charter and version = old.version) then
                raise exception 'charter % version % is not a draft: its values cannot be deleted', old.charter, old.version;
              end if;
              return old;
            end if;
            if new.value is distinct from old.value then
              raise exception 'charter % version % is not a draft: change a value in a new version', old.charter, old.version;
            end if;
          end if;
          if tg_op = 'DELETE' then return old; end if;
          return new;
        end $$;
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION {schema}.metric_latest_changed() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        begin
            with hit as materialized (
                select distinct l.run_id, l.name
                from old_rows o
                join {schema}.metric_latest l
                  on l.run_id = o.run_id and l.name = o.name and l.metric_id = o.id
            ), fresh as materialized (
                select h.run_id, h.name, m.step, m.value, m.ts, m.id from hit h
                cross join lateral (
                    select x.step, x.value, x.ts, x.id from {schema}.metrics x
                    where x.run_id = h.run_id and x.name = h.name
                    order by x.step desc, x.id desc limit 1
                ) m
            )
            update {schema}.metric_latest l
                set step = f.step, value = f.value, ts = f.ts, metric_id = f.id
            from fresh f where l.run_id = f.run_id and l.name = f.name;
            delete from {schema}.metric_latest l using old_rows o
                where l.run_id = o.run_id and l.name = o.name and l.metric_id = o.id
                  and not exists (
                      select 1 from {schema}.metrics x
                      where x.id = o.id and x.run_id = l.run_id and x.name = l.name
                  );
            insert into {schema}.metric_latest as l (run_id, name, step, value, ts, metric_id)
            select distinct on (n.run_id, n.name) n.run_id, n.name, n.step, n.value, n.ts, n.id
            from new_rows n
            order by n.run_id, n.name, n.step desc, n.id desc
            on conflict (run_id, name) do update
                set step = excluded.step, value = excluded.value, ts = excluded.ts, metric_id = excluded.metric_id
                where (excluded.step, excluded.metric_id) >= (l.step, l.metric_id);
            return null;
        end $$;
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION {schema}.metric_latest_emptied() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        begin
            delete from {schema}.metric_latest;
            return null;
        end $$;
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION {schema}.metric_latest_gone() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        begin
            with hit as materialized (
                select distinct l.run_id, l.name
                from old_rows o
                join {schema}.metric_latest l
                  on l.run_id = o.run_id and l.name = o.name and l.metric_id = o.id
            ), fresh as materialized (
                select h.run_id, h.name, m.step, m.value, m.ts, m.id from hit h
                cross join lateral (
                    select x.step, x.value, x.ts, x.id from {schema}.metrics x
                    where x.run_id = h.run_id and x.name = h.name
                    order by x.step desc, x.id desc limit 1
                ) m
            )
            update {schema}.metric_latest l
                set step = f.step, value = f.value, ts = f.ts, metric_id = f.id
            from fresh f where l.run_id = f.run_id and l.name = f.name;
            delete from {schema}.metric_latest l
                using old_rows o
                where l.run_id = o.run_id and l.name = o.name and l.metric_id = o.id;
            return null;
        end $$;
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION {schema}.metric_latest_put() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        begin
            insert into {schema}.metric_latest as l (run_id, name, step, value, ts, metric_id)
            select distinct on (n.run_id, n.name) n.run_id, n.name, n.step, n.value, n.ts, n.id
            from new_rows n
            order by n.run_id, n.name, n.step desc, n.id desc
            on conflict (run_id, name) do update
                set step = excluded.step, value = excluded.value, ts = excluded.ts, metric_id = excluded.metric_id
                where (excluded.step, excluded.metric_id) >= (l.step, l.metric_id);
            return null;
        end $$;
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION {schema}.metrics_book_loss_route() RETURNS trigger
            LANGUAGE plpgsql
            AS $$
        declare
            v_run_pk integer;
            v_book_pk integer;
            v_book_id text := substring(new.name from 11);
        begin
            insert into {schema}.run_keys (run_id) values (new.run_id) on conflict (run_id) do nothing;
            select run_pk into v_run_pk from {schema}.run_keys where run_id = new.run_id;
            insert into {schema}.book_loss_keys (book_id) values (v_book_id) on conflict (book_id) do nothing;
            select book_pk into v_book_pk from {schema}.book_loss_keys where book_id = v_book_id;
            insert into {schema}.book_losses (run_pk, book_pk, step, loss)
            values (v_run_pk, v_book_pk, new.step::integer, new.value)
            on conflict (run_pk, book_pk, step) do update set loss = excluded.loss;
            return null;
        end $$;
        """
    )


def _rebind_triggers(schema: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF to_regclass('{schema}.charter_values') IS NOT NULL THEN
                DROP TRIGGER IF EXISTS charter_value_frozen ON {schema}.charter_values;
                CREATE TRIGGER charter_value_frozen
                    BEFORE DELETE OR UPDATE ON {schema}.charter_values
                    FOR EACH ROW EXECUTE FUNCTION {schema}.charter_value_frozen();
            END IF;
            IF to_regclass('{schema}.metrics') IS NOT NULL THEN
                DROP TRIGGER IF EXISTS metric_latest_changed ON {schema}.metrics;
                CREATE TRIGGER metric_latest_changed
                    AFTER UPDATE ON {schema}.metrics
                    REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows
                    FOR EACH STATEMENT EXECUTE FUNCTION {schema}.metric_latest_changed();

                DROP TRIGGER IF EXISTS metric_latest_emptied ON {schema}.metrics;
                CREATE TRIGGER metric_latest_emptied
                    AFTER TRUNCATE ON {schema}.metrics
                    FOR EACH STATEMENT EXECUTE FUNCTION {schema}.metric_latest_emptied();

                DROP TRIGGER IF EXISTS metric_latest_gone ON {schema}.metrics;
                CREATE TRIGGER metric_latest_gone
                    AFTER DELETE ON {schema}.metrics
                    REFERENCING OLD TABLE AS old_rows
                    FOR EACH STATEMENT EXECUTE FUNCTION {schema}.metric_latest_gone();

                DROP TRIGGER IF EXISTS metric_latest_put ON {schema}.metrics;
                CREATE TRIGGER metric_latest_put
                    AFTER INSERT ON {schema}.metrics
                    REFERENCING NEW TABLE AS new_rows
                    FOR EACH STATEMENT EXECUTE FUNCTION {schema}.metric_latest_put();

                DROP TRIGGER IF EXISTS metrics_book_loss_route ON {schema}.metrics;
                CREATE TRIGGER metrics_book_loss_route
                    BEFORE INSERT ON {schema}.metrics
                    FOR EACH ROW WHEN ((new.name ~~ 'loss/book/%'::text))
                    EXECUTE FUNCTION {schema}.metrics_book_loss_route();
            END IF;
        END $$;
        """
    )


def _drop_trigger_functions(schema: str) -> None:
    for fn in (
        "charter_value_frozen",
        "metric_latest_changed",
        "metric_latest_emptied",
        "metric_latest_gone",
        "metric_latest_put",
        "metrics_book_loss_route",
    ):
        op.execute(f"DROP FUNCTION IF EXISTS {schema}.{fn}()")


def _drop_schema_if_empty(schema: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = '{schema}')
               AND NOT EXISTS (
                   SELECT 1 FROM pg_class c
                   JOIN pg_namespace n ON n.oid = c.relnamespace
                   WHERE n.nspname = '{schema}'
               )
               AND NOT EXISTS (
                   SELECT 1 FROM pg_proc p
                   JOIN pg_namespace n ON n.oid = p.pronamespace
                   WHERE n.nspname = '{schema}'
               )
            THEN
                EXECUTE 'DROP SCHEMA {schema}';
            END IF;
        END $$;
        """
    )


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS fleet")

    for t in TABLES:
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('s1.{t}') IS NOT NULL
                   AND to_regclass('fleet.{t}') IS NULL THEN
                    ALTER TABLE s1.{t} SET SCHEMA fleet;
                END IF;
            END $$;
            """
        )

    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('s1.charter_current') IS NOT NULL
               AND to_regclass('fleet.charter_current') IS NULL THEN
                ALTER VIEW s1.charter_current SET SCHEMA fleet;
            END IF;
        END $$;
        """
    )

    _create_trigger_functions("fleet")
    _rebind_triggers("fleet")
    _drop_trigger_functions("s1")
    _drop_schema_if_empty("s1")


def downgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS s1")

    op.execute(
        """
        DO $$ BEGIN
            IF to_regclass('fleet.charter_current') IS NOT NULL
               AND to_regclass('s1.charter_current') IS NULL THEN
                ALTER VIEW fleet.charter_current SET SCHEMA s1;
            END IF;
        END $$;
        """
    )

    for t in reversed(TABLES):
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('fleet.{t}') IS NOT NULL
                   AND to_regclass('s1.{t}') IS NULL THEN
                    ALTER TABLE fleet.{t} SET SCHEMA s1;
                END IF;
            END $$;
            """
        )

    _create_trigger_functions("s1")
    _rebind_triggers("s1")
    _drop_trigger_functions("fleet")
    _drop_schema_if_empty("fleet")
