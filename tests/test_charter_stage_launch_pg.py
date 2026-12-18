"""Postgres-only checks for the 18 December charter stage/launch migration.

These run when ``NOTHINGUP_TEST_PG`` points at a scratch database that has the migrations
applied (the local `alembic upgrade head` setup). Everything runs inside a transaction that is
rolled back, so the test never leaves a charter or run behind.
"""

from __future__ import annotations

import json
import os
import re

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from nothingup.viable import ledger_store

PG = os.environ.get("NOTHINGUP_TEST_PG", "").strip()


def _refuses(c, pattern: str, fn) -> None:
    """Run one statement in a savepoint and require the database to refuse it."""
    try:
        with c.begin_nested():
            fn()
    except Exception as exc:  # noqa: BLE001 - the database's error is what is under test
        assert re.search(pattern, str(exc), re.IGNORECASE), str(exc)
    else:
        raise AssertionError(f"database did not refuse what matched {pattern!r}")


@pytest.mark.skipif(not PG, reason="needs NOTHINGUP_TEST_PG with the migrations applied")
def test_stage_launch_rows_are_generated_locked_and_run_bound(pg_url) -> None:
    engine = create_engine(pg_url)
    try:
        with engine.connect() as c:
            if not c.execute(text("select to_regclass('fleet.charter_stages')")).scalar():
                pytest.skip("test database has not had the charter stage migration applied")
            c.rollback()
            tx = c.begin()
            try:
                key = "zz-charter-enforcement-test"
                c.execute(
                    text(
                        "insert into fleet.models (model_key,kind,name,org,class_id,size,defaults,basis,visibility) "
                        "values (:m,'ship',:n,'Nothing Up',:c,'100m','{}','{}','public')"
                    ),
                    {"m": f"nothing-up/{key}", "n": key, "c": key},
                )
                c.execute(
                    text(
                        "insert into fleet.charters (key,size,ordinal,name,aim,metric,better,model_key) "
                        "values (:k,'100m',999,'Charter launch test','test','loss','lower',:m)"
                    ),
                    {"k": key, "m": f"nothing-up/{key}"},
                )
                c.execute(
                    text(
                        "insert into fleet.charter_versions (charter,version,parent,status,note,made_by,label) "
                        "values (:k,1,null,'draft','test','test','test')"
                    ),
                    {"k": key},
                )

                def add_stage(
                    ordinal: int, name: str, parent: str | None, optim: str = '{"name":"adamw","lr":0.001}'
                ) -> None:
                    c.execute(
                        text(
                            "insert into fleet.charter_stages "
                            "(charter,version,ordinal,name,seed,parent_checkpoint,model_family,model_preset,tokeniser_id,corpus_build_id,optim,phases,data,eval,checkpoint) "
                            "values (:k,1,:o,:n,42,:p,"
                            " 'gpt', '100m', '7bb89e5bf4d4c107e4de297e140df0d9f6d9e735',"
                            " 'mcp-100m-stage1-75b-2k-v1', cast(:optim as jsonb), "
                            " cast(:phases as jsonb), '{}'::jsonb, '{}'::jsonb, '{}'::jsonb)"
                        ),
                        {
                            "k": key,
                            "o": ordinal,
                            "n": name,
                            "p": parent,
                            "optim": optim,
                            "phases": '[{"name":"pretrain","until_tokens":1000}]',
                        },
                    )

                add_stage(1, "stage-one", None)
                _refuses(c, "parent_checkpoint", lambda: add_stage(2, "stage-two", None))
                add_stage(2, "stage-two", "stage-one")
                _refuses(
                    c,
                    "check constraint",
                    lambda: add_stage(3, "stage-three", "stage-two", '{"name":"adamw+muon","lr":0.001}'),
                )

                _refuses(
                    c,
                    "draft",
                    lambda: c.execute(
                        text("select * from fleet.create_launch_row(:k,1,1,'base',42)"), {"k": key}
                    ),
                )
                c.execute(
                    text(
                        "insert into fleet.charter_values (charter,version,param,value,state,note) "
                        "values (:k,1,'model.layers','25'::jsonb,'open','')"
                    ),
                    {"k": key},
                )

                # Approval is a draft -> current transition; the approved row is then immutable.
                c.execute(
                    text("update fleet.charter_versions set status='current' where charter=:k and version=1"),
                    {"k": key},
                )
                _refuses(
                    c,
                    "approved and cannot be edited",
                    lambda: c.execute(
                        text("update fleet.charter_versions set label='changed' where charter=:k and version=1"),
                        {"k": key},
                    ),
                )
                _refuses(
                    c,
                    "stages cannot be edited",
                    lambda: c.execute(
                        text("update fleet.charter_stages set name='changed' where charter=:k and ordinal=1"),
                        {"k": key},
                    ),
                )
                _refuses(
                    c,
                    "values cannot be edited",
                    lambda: c.execute(
                        text(
                            "update fleet.charter_values set value='26'::jsonb "
                            "where charter=:k and version=1 and param='model.layers'"
                        ),
                        {"k": key},
                    ),
                )

                row = c.execute(
                    text("select launch_id,run_id,spec from fleet.create_launch_row(:k,1,1,'base',42)"),
                    {"k": key},
                ).mappings().one()
                launch_id = row["launch_id"]
                assert launch_id == row["run_id"] and len(launch_id) == 40
                assert row["spec"]["chartered"]["launch_id"] == launch_id
                assert row["spec"]["chartered"]["stage"] == 1
                assert row["spec"]["optim"]["name"] == "adamw"

                row2 = c.execute(
                    text("select launch_id from fleet.create_launch_row(:k,1,1,'base',42)"), {"k": key}
                ).mappings().one()
                assert row2["launch_id"] == launch_id
                row3 = c.execute(
                    text("select launch_id,parent_checkpoint,spec from fleet.create_launch_row(:k,1,2,'base',42)"),
                    {"k": key},
                ).mappings().one()
                assert row3["parent_checkpoint"] == "stage-one"
                assert row3["spec"]["seeded_from"] == {"run": f"{key}@c1-s1-base-s42"}
                assert row3["launch_id"] != launch_id

                _refuses(
                    c,
                    "launch rows are immutable",
                    lambda: c.execute(
                        text("update fleet.runs set seed=99 where launch_id=:i"), {"i": launch_id}
                    ),
                )
                _refuses(
                    c,
                    "create_launch_row",
                    lambda: c.execute(
                        text(
                            "insert into fleet.runs (run_id,name,status,charter_key,charter_version,"
                            "charter_stage,launch_id) values "
                            "('x','x','running',:k,1,1,'x')"
                        ),
                        {"k": key},
                    ),
                )
                _refuses(
                    c,
                    "runs_new_launch_required",
                    lambda: c.execute(
                        text("insert into fleet.runs (run_id,name,status) values ('no-charter-test','x','running')")
                    ),
                )
                c.execute(
                    text(
                        "update fleet.runs set name='generated run', spec_json=:s, status='running' "
                        "where run_id=:r"
                    ),
                    {"r": launch_id, "s": json.dumps(row["spec"])},
                )
                # The coordinator's fold upserts the same row without knowing the launch columns, and must be accepted.
                with Session(bind=c, join_transaction_mode="create_savepoint") as s:
                    ledger_store.put_run(s, {"run_id": launch_id, "name": "generated run", "tokens_seen": 7})
                    s.commit()
                folded = c.execute(
                    text("select tokens_seen,launch_id,charter_stage from fleet.runs where run_id=:r"), {"r": launch_id}
                ).one()
                assert tuple(folded) == (7, launch_id, 1)
                legacy_flag = c.execute(
                    text("select legacy from fleet.runs where run_id=:r"), {"r": launch_id}
                ).scalar_one()
                assert legacy_flag is False
                _refuses(
                    c,
                    "legacy flag cannot be changed",
                    lambda: c.execute(
                        text("update fleet.runs set legacy=true where run_id=:r"), {"r": launch_id}
                    ),
                )

                # A different charter value (model.width 512 -> 640 in a new approved version)
                # generates a different launch row and run id.
                c.execute(
                    text("update fleet.charter_versions set status='retired' where charter=:k and version=1"),
                    {"k": key},
                )
                c.execute(
                    text(
                        "insert into fleet.charter_versions (charter,version,parent,status,note,made_by,label) "
                        "values (:k,2,1,'draft','changed width','test','test')"
                    ),
                    {"k": key},
                )
                c.execute(
                    text(
                        "insert into fleet.charter_stages "
                        "(charter,version,ordinal,name,seed,parent_checkpoint,model_family,model_backend,model_preset,"
                        " model_layers,model_width,model_heads,model_kv_heads,model_head_dim,model_ffn_ratio,model_context,"
                        " model_feed_forward,model_norm,model_positions,model_qk_norm,model_value_residual,model_attn_gate,"
                        " model_doc_mask,model_mtp,model_layout,tokeniser_id,corpus_build_id,optim,phases,data,eval,checkpoint,rl) "
                        "select charter,2,ordinal,name,seed,parent_checkpoint,"
                        " model_family,model_backend,model_preset,model_layers,640,model_heads,model_kv_heads,model_head_dim,"
                        " model_ffn_ratio,model_context,model_feed_forward,model_norm,model_positions,model_qk_norm,"
                        " model_value_residual,model_attn_gate,model_doc_mask,model_mtp,model_layout,"
                        " tokeniser_id,corpus_build_id,optim,phases,data,eval,checkpoint,rl "
                        "from fleet.charter_stages where charter=:k and version=1"
                    ),
                    {"k": key},
                )
                c.execute(
                    text("update fleet.charter_versions set status='current' where charter=:k and version=2"),
                    {"k": key},
                )
                changed = c.execute(
                    text("select launch_id from fleet.create_launch_row(:k,2,1,'base',42)"), {"k": key}
                ).scalar_one()
                assert changed != launch_id
            finally:
                tx.rollback()
    finally:
        engine.dispose()


@pytest.mark.skipif(not PG, reason="needs NOTHINGUP_TEST_PG with the migrations applied")
def test_new_experiment_variants_require_token_and_spend_caps(pg_url) -> None:
    engine = create_engine(pg_url)
    try:
        with engine.connect() as c:
            if not c.execute(text("select to_regclass('fleet.charter_stages')")).scalar():
                pytest.skip("test database has not had the charter stage migration applied")
            c.rollback()
            tx = c.begin()
            try:
                key = "zz-variant-cap-test"
                c.execute(
                    text(
                        "insert into fleet.models (model_key,kind,name,org,class_id,size,defaults,basis,visibility) "
                        "values (:m,'ship',:n,'Nothing Up',:c,'100m','{}','{}','public')"
                    ),
                    {"m": f"nothing-up/{key}", "n": key, "c": key},
                )
                c.execute(
                    text(
                        "insert into fleet.charters (key,size,ordinal,name,aim,metric,better,model_key) "
                        "values (:k,'100m',998,'Variant cap test','test','loss','lower',:m)"
                    ),
                    {"k": key, "m": f"nothing-up/{key}"},
                )
                c.execute(
                    text(
                        "insert into fleet.charter_versions (charter,version,parent,status,note,made_by,label) "
                        "values (:k,1,null,'draft','test','test','test')"
                    ),
                    {"k": key},
                )
                cols = (
                    "charter,key,ordinal,role,name,settings,why,rigged,kind,proves,version,delta,seeds,"
                    "token_cap,spend_cap"
                )

                def add_variant(key_: str, ordinal: int, token_cap: int | None, spend_cap: float | None) -> None:
                    c.execute(
                        text(
                            f"insert into fleet.charter_experiments ({cols}) values "
                            "(:k,:key,:o,'arm','Variant','[]'::jsonb,'',false,'experiment','{model.layers}',"
                            "1,'{}'::jsonb,'{42}',:tc,:sc)"
                        ),
                        {
                            "k": key,
                            "key": key_,
                            "o": ordinal,
                            "tc": token_cap,
                            "sc": spend_cap,
                        },
                    )

                _refuses(c, "token_cap and spend_cap", lambda: add_variant("uncapped", 1, None, None))
                add_variant("capped", 2, 1000, 5.0)
                caps = c.execute(
                    text("select token_cap,spend_cap from fleet.charter_experiments where charter=:k and key='capped'"),
                    {"k": key},
                ).one()
                assert tuple(caps) == (1000, 5.0)
            finally:
                tx.rollback()
    finally:
        engine.dispose()


@pytest.mark.skipif(not PG, reason="needs NOTHINGUP_TEST_PG with the migrations applied")
def test_approval_moves_between_current_and_retired_and_never_back_to_draft(pg_url) -> None:
    engine = create_engine(pg_url)
    try:
        with engine.connect() as c:
            if not c.execute(text("select to_regclass('fleet.charter_stages')")).scalar():
                pytest.skip("test database has not had the charter stage migration applied")
            c.rollback()
            tx = c.begin()
            try:
                key = "zz-charter-approval-test"
                c.execute(
                    text(
                        "insert into fleet.models (model_key,kind,name,org,class_id,size,defaults,basis,visibility) "
                        "values (:m,'ship',:n,'Nothing Up',:c,'100m','{}','{}','public')"
                    ),
                    {"m": f"nothing-up/{key}", "n": key, "c": key},
                )
                c.execute(
                    text(
                        "insert into fleet.charters (key,size,ordinal,name,aim,metric,better,model_key) "
                        "values (:k,'100m',998,'Approval test','test','loss','lower',:m)"
                    ),
                    {"k": key, "m": f"nothing-up/{key}"},
                )
                c.execute(
                    text(
                        "insert into fleet.charter_versions (charter,version,parent,status,note,made_by,label) "
                        "values (:k,1,null,'current','test','test','test')"
                    ),
                    {"k": key},
                )

                def move(status: str) -> None:
                    c.execute(
                        text("update fleet.charter_versions set status=:s where charter=:k and version=1"),
                        {"s": status, "k": key},
                    )

                move("retired")
                move("current")  # an earlier approved version may be taken up again
                move("current")  # and saying so twice is no edit
                _refuses(c, "cannot be edited", lambda: move("draft"))
            finally:
                tx.rollback()
    finally:
        engine.dispose()


@pytest.mark.skipif(not PG, reason="needs NOTHINGUP_TEST_PG with the migrations applied")
def test_every_catalogue_parameter_has_a_row_after_the_migrations(pg_url) -> None:
    from nothingup.viable import charter_catalogue

    engine = create_engine(pg_url)
    try:
        with engine.connect() as c:
            if not c.execute(text("select to_regclass('fleet.charter_stages')")).scalar():
                pytest.skip("test database has not had the charter stage migration applied")
            rows = {r[0] for r in c.execute(text("select key from fleet.params"))}
    finally:
        engine.dispose()
    assert rows and not {p["key"] for p in charter_catalogue.PARAMS} - rows
