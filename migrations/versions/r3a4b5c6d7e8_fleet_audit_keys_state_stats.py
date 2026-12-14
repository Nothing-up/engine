"""Fleet audit, 2 December: reading keys on evals and artifacts, one status per run, query statistics.

Revision ID: r3a4b5c6d7e8
Revises: q2f3a4b5c6d7
Create Date: 2026-12-02 19:10:00.000000

The audit of the `fleet` schema found:

- **evals** had no key. 76,000 of the 82,000 `task-ratings` rows carry `book_id = 'heldout'` (no code writes
  that now; ratings rows say `described:<seed>:<digest>`), so their items could not be told apart (the audit's
  first count, 75,849 "duplicates", was these distinct items under one name), and one reading (run 2037...,
  step 31794) was stored twice, row for row: 500 true copies. The second copy goes (applied to the store:
  675,976 -> 675,476 rows), each legacy row is named by its place in its reading (`heldout#0000` ...), and
  `(run_id, step, set, book_id)` becomes unique (it also serves the old `evals_run` lookups, so that index goes).
- **artifacts** had 923 extra rows at the same (run_id, kind, step, path). Readers took the latest by id, so the
  latest stays; `eval_error` rows at one step are folded into one, every error kept, oldest first. The four columns
  become unique and `artifacts_run`, their prefix, goes. Writers upsert (ledger_store.put_artifact_rows).
- **run status** could disagree with `fleet.run_state`: 16 runs read `finished` (with a passport) while their state
  still said `failed: unfinished: no passport`, written before the passport was issued, and 4 runs had no state row.
  `fleet.run_state_of(status)` is run_state.state_of in SQL; a trigger on `fleet.runs.status` keeps the state in
  step with whatever writer changes the status (the coordinator's `lost` stands against a `stopped` status, as
  run_state.sweep intends). The 20 rows are repaired, two state rows for runs that do not exist are removed, the
  state's run key is validated (the six states were already a CHECK, `run_state_known`). `fleet.passports`' run
  key stays NOT VALID: three
  passports belong to LittleLamb errands (19 November) that have no run row.
- **query statistics**: `pg_stat_statements` (the Azure server's `azure.extensions` and
  `pg_stat_statements.track = top` were set the same day). A store without the library skips it with a notice.
- two indexes were prefixes of unique keys on the same table: `expedition_goals_expedition`,
  `ship_bases_class_idx`.
"""

from __future__ import annotations

from alembic import op

revision = "r3a4b5c6d7e8"
down_revision = "q2f3a4b5c6d7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
            CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
        EXCEPTION WHEN others THEN
            RAISE NOTICE 'pg_stat_statements not created: %', SQLERRM;
        END $$
        """
    )

    # ---- evals: the legacy ratings readings, then one row a reading
    op.execute(
        """
        WITH g AS (
            SELECT id, run_id, step, "set", ce_nats, bpb, tokens, bytes,
                   row_number() OVER (PARTITION BY run_id, step, "set" ORDER BY id) AS rn,
                   count(*) OVER (PARTITION BY run_id, step, "set") AS n
            FROM fleet.evals WHERE book_id = 'heldout'
        )
        DELETE FROM fleet.evals e USING g a, g b
        WHERE e.id = a.id AND a.n % 2 = 0 AND a.rn > a.n / 2
          AND b.run_id = a.run_id AND b.step = a.step AND b."set" = a."set" AND b.rn = a.rn - a.n / 2
          AND b.ce_nats IS NOT DISTINCT FROM a.ce_nats AND b.bpb IS NOT DISTINCT FROM a.bpb
          AND b.tokens IS NOT DISTINCT FROM a.tokens AND b.bytes IS NOT DISTINCT FROM a.bytes
          AND NOT EXISTS (  -- only a reading whose second half repeats its first, row for row
              SELECT 1 FROM g x JOIN g y ON y.run_id = x.run_id AND y.step = x.step AND y."set" = x."set"
                   AND y.rn = x.rn - x.n / 2
              WHERE x.run_id = a.run_id AND x.step = a.step AND x."set" = a."set" AND x.rn > x.n / 2
                AND (y.ce_nats IS DISTINCT FROM x.ce_nats OR y.bpb IS DISTINCT FROM x.bpb)
          )
        """
    )
    op.execute(
        """
        UPDATE fleet.evals e SET book_id = 'heldout#' || lpad((g.rn - 1)::text, 4, '0')
        FROM (SELECT id, row_number() OVER (PARTITION BY run_id, step, "set" ORDER BY id) AS rn
              FROM fleet.evals WHERE book_id = 'heldout') g
        WHERE e.id = g.id
        """
    )
    op.execute(
        """
        DELETE FROM fleet.evals e USING (
            SELECT id, row_number() OVER (PARTITION BY run_id, step, "set", book_id ORDER BY id DESC) AS rn
            FROM fleet.evals
        ) d WHERE e.id = d.id AND d.rn > 1
        """
    )
    op.execute('CREATE UNIQUE INDEX evals_reading ON fleet.evals (run_id, step, "set", book_id)')
    op.execute("DROP INDEX fleet.evals_run")

    # ---- artifacts: every error said at a step in one row, else the latest
    op.execute(
        """
        UPDATE fleet.artifacts a SET text = m.text
        FROM (SELECT max(id) AS id, string_agg(text, E'\\n' ORDER BY id) AS text
              FROM fleet.artifacts WHERE kind = 'eval_error'
              GROUP BY run_id, kind, step, path HAVING count(*) > 1) m
        WHERE a.id = m.id
        """
    )
    op.execute(
        """
        DELETE FROM fleet.artifacts a USING (
            SELECT id, row_number() OVER (PARTITION BY run_id, kind, step, path ORDER BY id DESC) AS rn
            FROM fleet.artifacts
        ) d WHERE a.id = d.id AND d.rn > 1
        """
    )
    op.execute("CREATE UNIQUE INDEX artifacts_key ON fleet.artifacts (run_id, kind, step, path)")
    op.execute("DROP INDEX fleet.artifacts_run")

    # ---- one status per run
    op.execute(
        """
        CREATE FUNCTION fleet.run_state_of(status text) RETURNS text
        LANGUAGE sql IMMUTABLE AS $$
            SELECT CASE
                WHEN s = '' THEN NULL
                WHEN s IN ('running', 'chartered') THEN 'running'
                WHEN s = 'finished' THEN 'finished'
                WHEN s LIKE 'stopped%' OR s LIKE 'killed%' OR s LIKE 'failed: stopped by hand%' THEN 'stopped'
                WHEN s LIKE 'recalled%' THEN 'recalled'
                WHEN s = 'lost' THEN 'lost'
                WHEN s LIKE 'chartered:%' THEN CASE
                    WHEN btrim(substr(s, 11)) = 'home' THEN 'finished'
                    WHEN btrim(substr(s, 11)) LIKE 'overran%' THEN 'stopped'
                    ELSE 'failed' END
                ELSE 'failed'
            END
            FROM (SELECT lower(btrim(coalesce(status, ''), E' \\t\\r\\n')) AS s) x
        $$
        """
    )
    op.execute(
        """
        COMMENT ON FUNCTION fleet.run_state_of(text) IS
        'The state a fleet.runs.status string means: thorp.viable.run_state.state_of, in SQL (tests hold them equal).'
        """
    )
    op.execute("DELETE FROM fleet.run_state t WHERE NOT EXISTS (SELECT 1 FROM fleet.runs r WHERE r.run_id = t.run_id)")
    op.execute("ALTER TABLE fleet.run_state VALIDATE CONSTRAINT run_state_run_id_fkey")
    op.execute(
        """
        INSERT INTO fleet.run_state (run_id, state, reason, updated_at)
        SELECT r.run_id, fleet.run_state_of(r.status), r.status, now() FROM fleet.runs r
        WHERE fleet.run_state_of(r.status) IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM fleet.run_state t WHERE t.run_id = r.run_id)
        """
    )
    op.execute(
        """
        UPDATE fleet.run_state t SET state = fleet.run_state_of(r.status),
               reason = r.status || ' (repaired 2 December: the state had not followed the status)', updated_at = now()
        FROM fleet.runs r
        WHERE r.run_id = t.run_id AND fleet.run_state_of(r.status) IS NOT NULL
          AND t.state <> fleet.run_state_of(r.status)
          AND NOT (t.state = 'lost' AND fleet.run_state_of(r.status) = 'stopped')
          AND t.state <> 'running' AND fleet.run_state_of(r.status) <> 'running'
        """
    )
    op.execute(
        """
        CREATE FUNCTION fleet.runs_status_to_state() RETURNS trigger
        LANGUAGE plpgsql AS $$
        DECLARE st text := fleet.run_state_of(new.status);
        BEGIN
            IF st IS NULL THEN RETURN NULL; END IF;
            IF st = 'running' THEN  -- a sailing's own first row is the trainer's (run_state.started, with its
                -- heartbeat); a run with none is the start-up reaper's (reap_legacy_runs), as before
                UPDATE fleet.run_state SET state = 'running', reason = new.status, updated_at = now()
                WHERE run_id = new.run_id AND state <> 'running';
                RETURN NULL;
            END IF;
            INSERT INTO fleet.run_state AS t (run_id, state, reason, heartbeat_at, updated_at)
            VALUES (new.run_id, st, new.status, NULL, now())
            ON CONFLICT (run_id) DO UPDATE SET state = excluded.state, reason = excluded.reason, updated_at = now()
            WHERE t.state <> excluded.state AND NOT (t.state = 'lost' AND excluded.state = 'stopped');
            RETURN NULL;
        END $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER runs_status_to_state AFTER INSERT OR UPDATE OF status ON fleet.runs
        FOR EACH ROW WHEN (new.status IS NOT NULL) EXECUTE FUNCTION fleet.runs_status_to_state()
        """
    )

    # ---- indexes that were prefixes of a unique key on the same table
    op.execute("DROP INDEX IF EXISTS fleet.expedition_goals_expedition")
    op.execute("DROP INDEX IF EXISTS fleet.ship_bases_class_idx")


def downgrade() -> None:
    op.execute("CREATE INDEX IF NOT EXISTS ship_bases_class_idx ON fleet.ship_bases (class_id)")
    op.execute("CREATE INDEX IF NOT EXISTS expedition_goals_expedition ON fleet.expedition_goals (expedition_key)")
    op.execute("DROP TRIGGER IF EXISTS runs_status_to_state ON fleet.runs")
    op.execute("DROP FUNCTION IF EXISTS fleet.runs_status_to_state()")
    op.execute("DROP FUNCTION IF EXISTS fleet.run_state_of(text)")
    op.execute("CREATE INDEX IF NOT EXISTS artifacts_run ON fleet.artifacts (run_id, kind, step)")
    op.execute("DROP INDEX IF EXISTS fleet.artifacts_key")
    op.execute("CREATE INDEX IF NOT EXISTS evals_run ON fleet.evals (run_id, step)")
    op.execute("DROP INDEX IF EXISTS fleet.evals_reading")
    # the removed duplicates, the folded errors and the renamed legacy rows stay as they are; the extension stays
