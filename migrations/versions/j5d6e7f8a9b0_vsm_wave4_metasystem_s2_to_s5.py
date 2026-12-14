"""VSM Wave 4: consolidate R0 Metasystem into metasystem schema (s2_*, s3_*, s4_*, s5_*).

Revision ID: j5d6e7f8a9b0
Revises: i4c5d6e7f8a9
Create Date: 2026-12-02 13:15:00.000000

- Moves all R0 coordination (`s2_*`), control & merged audit (`s3_*`), intelligence (`s4_*`),
  and policy/algedonic (`s5_*`) tables into `metasystem`.
- Applies Beer VSM boundary fixes:
    * Algedonic channel `s2.alerts` -> `metasystem.s5_alerts`
    * Queue compliance log `s2.queue_edits` -> `metasystem.s3_queue_edits` (append-only)
    * S3* prechecks `s3.precheck_results` -> `metasystem.s3_precheck_results` (append-only)
    * Research/benchmarks (`s1.{research_findings,charter_value_findings,size_findings,
      discoveries,reference_models,size_benchmarks,goal_models}` + `s5.compute_supply`)
      -> `metasystem.s4_*`
    * Control tables (`s1.{base_policies,compute_resources,expedition_priority}` +
      `s5.{evaluators,workshop_compute}`) -> `metasystem.s3_*`
    * Approvals (`s1.base_approvals`) -> `metasystem.s5_base_approvals`
- Moves views (`s3_current_results`, `s3_readiness`, `s4_model_approaches`) and trigger
  function (`s5_proposals_decided_is_final`).
"""

from __future__ import annotations

from alembic import op

revision = "j5d6e7f8a9b0"
down_revision = "i4c5d6e7f8a9"
branch_labels = None
depends_on = None

# (old_schema, old_table, new_table_in_metasystem)
TABLE_MOVES: tuple[tuple[str, str, str], ...] = (
    # s2_* (9 tables)
    ("s2", "at_sea", "s2_at_sea"),
    ("s2", "fold_marks", "s2_fold_marks"),
    ("s2", "helm", "s2_helm"),
    ("s2", "lane_defs", "s2_lane_defs"),
    ("s2", "lanes", "s2_lanes"),
    ("s2", "queue_history", "s2_queue_history"),
    ("s2", "queue_lines", "s2_queue_lines"),
    ("s2", "schedule_firings", "s2_schedule_firings"),
    ("s2", "schedule_jobs", "s2_schedule_jobs"),
    # s3_* (19 tables; s3_audits moved in Wave 1 -> 20 total)
    ("s3", "allocations", "s3_allocations"),
    ("s3", "compositions", "s3_compositions"),
    ("s3", "cycles", "s3_cycles"),
    ("s3", "fitout_prechecks", "s3_fitout_prechecks"),
    ("s3", "fitouts", "s3_fitouts"),
    ("s3", "gate_decisions", "s3_gate_decisions"),
    ("s3", "gate_policy_decisions", "s3_gate_policy_decisions"),
    ("s3", "journey_stages", "s3_journey_stages"),
    ("s3", "journeys", "s3_journeys"),
    ("s3", "precheck_items", "s3_precheck_items"),
    ("s3", "precheck_results", "s3_precheck_results"),
    ("s3", "spend_events", "s3_spend_events"),
    ("s3", "stages", "s3_stages"),
    ("s2", "queue_edits", "s3_queue_edits"),
    ("s1", "base_policies", "s3_base_policies"),
    ("s1", "compute_resources", "s3_compute_resources"),
    ("s1", "expedition_priority", "s3_expedition_priority"),
    ("s5", "evaluators", "s3_evaluators"),
    ("s5", "workshop_compute", "s3_workshop_compute"),
    # s4_* (39 tables)
    ("s4", "arc_answers", "s4_arc_answers"),
    ("s4", "backlog", "s4_backlog"),
    ("s4", "bets", "s4_bets"),
    ("s4", "commercials", "s4_commercials"),
    ("s4", "continents", "s4_continents"),
    ("s4", "country_ai", "s4_country_ai"),
    ("s4", "country_ai_subs", "s4_country_ai_subs"),
    ("s4", "country_notes", "s4_country_notes"),
    ("s4", "documents", "s4_documents"),
    ("s4", "faction_leanings", "s4_faction_leanings"),
    ("s4", "faction_market", "s4_faction_market"),
    ("s4", "faction_registry", "s4_faction_registry"),
    ("s4", "forum_trade", "s4_forum_trade"),
    ("s4", "groupings", "s4_groupings"),
    ("s4", "hub_categories", "s4_hub_categories"),
    ("s4", "judgments", "s4_judgments"),
    ("s4", "labs", "s4_labs"),
    ("s4", "market_reads", "s4_market_reads"),
    ("s4", "media_contacts", "s4_media_contacts"),
    ("s4", "media_outlets", "s4_media_outlets"),
    ("s4", "model_facets", "s4_model_facets"),
    ("s4", "model_market", "s4_model_market"),
    ("s4", "models", "s4_models"),
    ("s4", "outside_readings", "s4_outside_readings"),
    ("s4", "overlays", "s4_overlays"),
    ("s4", "persona_master", "s4_persona_master"),
    ("s4", "persona_vectors", "s4_persona_vectors"),
    ("s4", "rounds", "s4_rounds"),
    ("s4", "startups", "s4_startups"),
    ("s4", "tests", "s4_tests"),
    ("s4", "vendors", "s4_vendors"),
    ("s1", "charter_value_findings", "s4_charter_value_findings"),
    ("s1", "discoveries", "s4_discoveries"),
    ("s1", "goal_models", "s4_goal_models"),
    ("s1", "reference_models", "s4_reference_models"),
    ("s1", "research_findings", "s4_research_findings"),
    ("s1", "size_benchmarks", "s4_size_benchmarks"),
    ("s1", "size_findings", "s4_size_findings"),
    ("s5", "compute_supply", "s4_compute_supply"),
    # s5_* (20 tables)
    ("s5", "ballots", "s5_ballots"),
    ("s5", "charter_signoffs", "s5_charter_signoffs"),
    ("s5", "charter_terms", "s5_charter_terms"),
    ("s5", "company_categories", "s5_company_categories"),
    ("s5", "company_policies", "s5_company_policies"),
    ("s5", "decision_book", "s5_decision_book"),
    ("s5", "decisions", "s5_decisions"),
    ("s5", "goal_ladder", "s5_goal_ladder"),
    ("s5", "judges", "s5_judges"),
    ("s5", "policies", "s5_policies"),
    ("s5", "policy_categories", "s5_policy_categories"),
    ("s5", "policy_exception_matches", "s5_policy_exception_matches"),
    ("s5", "policy_exceptions", "s5_policy_exceptions"),
    ("s5", "policy_switches", "s5_policy_switches"),
    ("s5", "proposals", "s5_proposals"),
    ("s5", "provider_voice", "s5_provider_voice"),
    ("s5", "providers", "s5_providers"),
    ("s5", "vote_epochs", "s5_vote_epochs"),
    ("s2", "alerts", "s5_alerts"),
    ("s1", "base_approvals", "s5_base_approvals"),
)

VIEW_MOVES: tuple[tuple[str, str, str], ...] = (
    ("s3", "current_results", "s3_current_results"),
    ("s3", "readiness", "s3_readiness"),
    ("s4", "model_approaches", "s4_model_approaches"),
)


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
    op.execute("CREATE SCHEMA IF NOT EXISTS metasystem")

    for old_s, old_t, new_t in TABLE_MOVES:
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{old_s}.{old_t}') IS NOT NULL
                   AND to_regclass('metasystem.{new_t}') IS NULL THEN
                    ALTER TABLE {old_s}.{old_t} SET SCHEMA metasystem;
                    ALTER TABLE metasystem.{old_t} RENAME TO {new_t};
                END IF;
            END $$;
            """
        )

    for old_s, old_v, new_v in VIEW_MOVES:
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{old_s}.{old_v}') IS NOT NULL
                   AND to_regclass('metasystem.{new_v}') IS NULL THEN
                    ALTER VIEW {old_s}.{old_v} SET SCHEMA metasystem;
                    ALTER VIEW metasystem.{old_v} RENAME TO {new_v};
                END IF;
            END $$;
            """
        )

    # Move & rename s5.proposals_decided_is_final() -> metasystem.s5_proposals_decided_is_final()
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (
                SELECT 1 FROM pg_proc p
                JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = 's5' AND p.proname = 'proposals_decided_is_final'
            ) THEN
                ALTER FUNCTION s5.proposals_decided_is_final() SET SCHEMA metasystem;
                ALTER FUNCTION metasystem.proposals_decided_is_final() RENAME TO s5_proposals_decided_is_final;
            END IF;
        END $$;
        """
    )

    # Protect S3* audit tables inside metasystem as append-only
    for audit_tbl in ("s3_queue_edits", "s3_precheck_results"):
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('metasystem.{audit_tbl}') IS NOT NULL THEN
                    DROP TRIGGER IF EXISTS {audit_tbl}_append_only ON metasystem.{audit_tbl};
                    CREATE TRIGGER {audit_tbl}_append_only
                        BEFORE UPDATE OR DELETE ON metasystem.{audit_tbl}
                        FOR EACH ROW EXECUTE FUNCTION metasystem.s3_audit_append_only();
                END IF;
            END $$;
            """
        )

    _drop_schema_if_empty("s4")


def downgrade() -> None:
    for sc in ("s1", "s2", "s3", "s4", "s5"):
        op.execute(f"CREATE SCHEMA IF NOT EXISTS {sc}")

    for audit_tbl in ("s3_queue_edits", "s3_precheck_results"):
        op.execute(f"DROP TRIGGER IF EXISTS {audit_tbl}_append_only ON metasystem.{audit_tbl}")

    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (
                SELECT 1 FROM pg_proc p
                JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = 'metasystem' AND p.proname = 's5_proposals_decided_is_final'
            ) THEN
                ALTER FUNCTION metasystem.s5_proposals_decided_is_final() RENAME TO proposals_decided_is_final;
                ALTER FUNCTION metasystem.proposals_decided_is_final() SET SCHEMA s5;
            END IF;
        END $$;
        """
    )

    for old_s, old_v, new_v in reversed(VIEW_MOVES):
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('metasystem.{new_v}') IS NOT NULL
                   AND to_regclass('{old_s}.{old_v}') IS NULL THEN
                    ALTER VIEW metasystem.{new_v} RENAME TO {old_v};
                    ALTER VIEW metasystem.{old_v} SET SCHEMA {old_s};
                END IF;
            END $$;
            """
        )

    for old_s, old_t, new_t in reversed(TABLE_MOVES):
        op.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('metasystem.{new_t}') IS NOT NULL
                   AND to_regclass('{old_s}.{old_t}') IS NULL THEN
                    ALTER TABLE metasystem.{new_t} RENAME TO {old_t};
                    ALTER TABLE metasystem.{old_t} SET SCHEMA {old_s};
                END IF;
            END $$;
            """
        )
