"""Unit tests for Phase 6A (table-driven RL rewards & S1/S2 factoring) and Phase 7A (charter_tools & policy_seed)."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nothingup.cli import build_parser
from nothingup.corpus import charter_tools
from nothingup.kernel import rl_rewards as R
from nothingup.viable import policy_seed, store
from nothingup.viable.s1_operations import charter
from nothingup.viable.s2_coordination import lane_daemon, queue_plan

# ---------------------------------------------------------------------------
# Phase 6A.1 — rl_rewards: TextMetrics, CONSTRAINT_CHECKS, normalize_constraints, TASK_VERIFIERS
# ---------------------------------------------------------------------------


def test_text_metrics_computed_once_and_matches_rules() -> None:
    sample = "Sun shines bright. Sky stays blue.\n\n- item one\n- item two"
    m = R.TextMetrics.from_text(sample)
    assert m.body == sample
    assert m.stripped == sample.strip()
    assert m.words == ("Sun", "shines", "bright", "Sky", "stays", "blue", "item", "one", "item", "two")
    assert m.low_words[0] == "sun"
    assert len(m.paragraphs) == 2
    assert len(m.bullets) == 2
    assert len(m.sentences) >= 2
    assert R.check_if_constraint(sample, {"type": "starts_with_word", "word": "sun"}, metrics=m) is True
    assert R.check_if_constraint(sample, {"type": "no_digits"}, metrics=m) is True


def test_constraint_checks_table_covers_all_ifbench_and_ifeval_rules() -> None:
    expected_ifbench = {
        "exact_chars",
        "min_chars",
        "max_chars",
        "letter_count",
        "starts_with_word",
        "ends_with_word",
        "max_words_per_sentence",
        "min_words_per_sentence",
        "no_repeated_words",
        "punctuation_count",
        "markdown_table",
        "csv_format",
        "numbered_list",
        "no_digits",
        "all_sentences_start_with",
    }
    expected_ifeval = {
        "min_words",
        "max_words",
        "exact_words",
        "num_paragraphs",
        "min_paragraphs",
        "num_bullets",
        "min_bullets",
        "min_sentences",
        "max_sentences",
        "no_commas",
        "lowercase_only",
        "uppercase_only",
        "json_only",
        "required_keyword",
        "forbidden_word",
        "keyword_min_count",
        "postscript",
        "end_phrase",
        "title_wrapped",
        "double_quoted",
    }
    assert expected_ifbench.issubset(R.CONSTRAINT_CHECKS)
    assert expected_ifeval.issubset(R.CONSTRAINT_CHECKS)
    assert R.check_if_constraint("anything", {"type": "does_not_exist"}) is False


def test_normalize_constraints_and_reward_parity() -> None:
    raw = {
        "min_words": 2,
        "max_words": 10,
        "no_commas": True,
        "lowercase_only": True,
        "uppercase_only": False,
        "required_keywords": ["alpha", "gamma"],
        "forbidden_words": ["omega"],
        "keyword_min_count": {"alpha": 1},
        "no_digits": True,
        "no_repeated_words": "all",
        "markdown_table": False,
        "numbered_list": {"exact": 2},
        "rules": [{"type": "ends_with_word", "word": "gamma"}],
    }
    norm = R.normalize_constraints(raw)
    types = [r["type"] for r in norm]
    assert "min_words" in types
    assert "uppercase_only" not in types
    assert "markdown_table" not in types
    assert types.count("required_keyword") == 2
    assert {"type": "no_repeated_words", "scope": "all"} in norm
    assert {"type": "numbered_list", "exact": 2} in norm
    assert norm[-1] == {"type": "ends_with_word", "word": "gamma"}

    # List input passes through unchanged
    rules_list = [{"type": "no_digits"}, {"type": "starts_with_word", "word": "hello"}]
    assert R.normalize_constraints(rules_list) == rules_list

    # Scoring parity including un-stopped cap
    assert R.reward_if_constraints("<answer>hello world</answer><end>", {"lowercase_only": True, "no_commas": True, "exact_words": 2}) == 1.0
    assert R.reward_if_constraints("<answer>hello world</answer><end>", {"lowercase_only": True, "exact_words": 5}) == pytest.approx(0.25)
    assert R.reward_if_constraints("<answer>hello world</answer>", {"lowercase_only": True, "exact_words": 2}, stopped=False) == pytest.approx(0.25)


def test_task_verifiers_dispatch_table_covers_all_tasks() -> None:
    expected = {
        "ratings",
        "multi_turn_tools",
        "tools",
        "js",
        "if_constraints",
        "multi_if",
        "python_exec",
        "micro_swe_patch",
        "cruxeval_trace",
        "math_boxed",
        "grid_2d",
        "restraint",
        "when2call",
        "structured_extract",
        "policy_stateful_tools",
        "json_schema_strict",
        "js_exec_unit",
        "js_assisted_math",
        "stateful_multiturn_env",
        "watchdog_audit",
        "safety_oversight",
    }
    assert set(R.TASK_VERIFIERS.keys()) == expected

    @dataclass
    class _SBRes:
        ok: bool
        text: str

    sb = SimpleNamespace(run=lambda _code: _SBRes(True, "42"))
    assert R.composite_reward({"task": "math_boxed", "answer": "42"}, "<answer>\\boxed{42}</answer><end>", stopped=True) == 1.0
    assert R.composite_reward({"task": "ratings", "gold_rating": "PG"}, "<answer><PG></answer><end>", stopped=True) == 1.0
    assert R.composite_reward(
        {"task": "js", "answer": "42"},
        '<tool_call>{"name":"browser.js","arguments":{"code":"6*7"}}</tool_call><answer>42</answer><end>',
        stopped=True,
        sandbox=sb,
    ) == 1.0
    assert R.composite_reward(
        {"task": "if_constraints", "constraints": {"no_digits": True}},
        "<answer>clean reply</answer><end>",
        stopped=True,
    ) == 1.0
    assert R.composite_reward({"task": "exact", "answer": "ok"}, "<answer>ok</answer><end>", stopped=True) == 1.0
    assert R.composite_reward(
        {"task": "python_exec", "test_code": "assert f(2) == 4"},
        "<answer>```python\ndef f(x):\n    return x * 2\n```</answer><end>",
        stopped=True,
    ) == 1.0
    assert R.composite_reward(
        {"task": "grid_2d", "gold_grid": [[1, 0], [0, 1]]},
        "<answer>[[1, 0], [0, 1]]</answer><end>",
        stopped=True,
    ) == 1.0


# ---------------------------------------------------------------------------
# Phase 6A.2 — queue_plan, charter dataclasses, lane_daemon.tick_lanes
# ---------------------------------------------------------------------------


def test_queue_plan_pipeline_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(queue_plan, "spec_detail", lambda spec, _run=None: {"readings": {}, "schedule": {}})
    @dataclass
    class _LaneDef:
        kind: str
        enabled: bool
        note: str = ""

    fake_lane = SimpleNamespace(
        LANES=("mac", "vast"),
        TWO_AT_ONCE=("300k",),
        FILL="fill:",
        slots_of=lambda lane: 2 if lane == "mac" else 1,
        lane_defs=lambda: {"mac": _LaneDef("local", True), "vast": _LaneDef("charter", True)},
        has_key=lambda: True,
        state=lambda: {},
        is_intelligence=lambda _c: False,
        split_lane=lambda s: ("vast", s[5:].strip()) if s.startswith("vast:") else ("mac", s),
        pinned=lambda s: s.startswith(("mac:", "vast:")),
    )
    fake_qs = SimpleNamespace(at_sea=lambda: [], lines=lambda: [])
    fake_liberty = SimpleNamespace(helms=lambda _n: [])
    fake_s3 = SimpleNamespace(out_now=lambda: [], log=lambda: [])
    fake_spec_io = SimpleNamespace(
        find_spec_by_name=lambda *_a: None,
        find_spec_dict=lambda *_a: None,
        load_spec=lambda payload, _root: {"name": Path(payload).stem, "model": {"preset": "300k"}, "question": "Test?"},
    )
    fake_times = SimpleNamespace(estimate=lambda _n, _s: (30.0, "fake"))
    fake_purser = SimpleNamespace(_setup_hours=lambda: 0.1)
    fake_s5 = SimpleNamespace(terms=lambda: {"foreign_expeditions": []})

    def row_builder(name: str, ship: Any, spec: dict, state: str, n: int | None) -> dict:
        return {"n": n, "kind": "voyage", "name": name, "ship": ship or "", "preset": (spec.get("model") or {}).get("preset"), "status": state}

    at_sea = queue_plan.collect_at_sea_voyages(
        [],
        root=tmp_path,
        times=fake_times,
        now=1000.0,
        row_builder=row_builder,
        cmd_label=lambda c: (c, "step"),
        cmd_estimate=lambda _c: (10.0, "est", False),
        step_detail=lambda c: {"command": c},
        lane_mod=fake_lane,
        queue_store=fake_qs,
        spec_io=fake_spec_io,
        liberty_mod=fake_liberty,
        charter_s3=fake_s3,
    )
    assert at_sea["voyage_rows"] == []
    assert at_sea["cmd_rows"] == []

    queued = queue_plan.resolve_queued_lines(
        ["a.yaml", "b.yaml", "c.yaml"],
        root=tmp_path,
        status={},
        line_goals={},
        kept={},
        purser_mode="off",
        times=fake_times,
        lane_mod=fake_lane,
        spec_io=fake_spec_io,
        purser_mod=fake_purser,
        row_builder=row_builder,
        cmd_label=lambda c: (c, "step"),
        cmd_estimate=lambda _c: (10.0, "est", False),
        step_detail=lambda c: {"command": c},
    )
    assert len(queued) == 3

    rows, end, without = queue_plan.estimate_sailing_schedule(
        [], [], queued, now=1000.0, lane_now={}, lane_mod=fake_lane, cmd_estimate=lambda _c: (10.0, "est", False)
    )
    # Two 300k lines share mac's 2 seats (both start at 0), third starts at 30
    assert [r["starts_in_min"] for r in rows] == [0, 0, 30]
    assert end == 1060.0
    assert without == 0

    table = queue_plan.format_queue_table(
        rows, now=1000.0, end=end, without_a_time=without, purser_mode="off", kept={}, lane_mod=fake_lane, s5_charter=fake_s5
    )
    assert table["hours_left"] == 1.0
    assert len(table["rows"]) == 3
    assert [ln["lane"] for ln in table["lanes"]] == ["mac", "vast"]


def test_charter_domain_dataclasses_and_sail_outcome_unpack() -> None:
    q = charter.CharterQuote.from_dict({"offer_id": 77, "gpu": "RTX 5090", "dph": 0.45, "hours": 1.5, "cost": 0.675})
    assert q.offer_id == 77 and q.gpu == "RTX 5090" and q.to_dict()["cost"] == 0.675

    t = charter.CharterTerms.from_dict({"image": "img:v1", "overrun": 2.5})
    assert t.image == "img:v1" and t.overrun == 2.5

    pos = charter.VoyagePosition(run_id="r1", spec={"name": "s"}, prep=None, plan={"start": 12}, commit="abc", rec=None)
    assert pos.start_step == 12

    outcome = charter.SailOutcome(hire={"instance": 9}, status="home", ended=123.0, counts={"rows": 4}, failure=None)
    hire, status, ended, counts, failure = outcome
    assert hire == {"instance": 9}
    assert status == "home"
    assert ended == 123.0
    assert counts == {"rows": 4}
    assert failure is None
    assert len(outcome) == 5
    assert outcome[1] == "home"


def test_lane_daemon_tick_lanes_deterministic(tmp_path: Path) -> None:
    msgs: list[str] = []
    launched: list[str] = []

    fake_line = SimpleNamespace(text="spec/a.yaml", lane="mac", kind="spec", run_id="r1", timeout=None, routed=False)

    class _FakeProc:
        pid = 4242

        def poll(self):
            return None

    queue = ["spec/a.yaml"]

    fake_lane = SimpleNamespace(
        _unsunk=[],
        SWEEP_EVERY_S=9999.0,
        ORPHAN_EVERY_S=9999.0,
        DEFERRED_EVERY_S=9999.0,
        IDLE_ALERT_S=9999.0,
        STALL_S=9999.0,
        KINDS=("local", "charter"),
        FILL="fill:",
        _children=set(),
        _leave_sea=lambda _r: None,
        _sweep_lost=lambda *_a: None,
        pending=lambda: list(queue),
        parse=lambda _t, _s: fake_line,
        lane_defs=lambda fresh=False: None,
        enabled_lanes=lambda: ("mac",),
        kind_of=lambda _l: "local",
        capacity_for=lambda *_a: 1,
        next_for=lambda lane, lines, *_a, **_k: (lines[0], None) if lines else (None, None),
        take=lambda t: (queue.remove(t) if t in queue else None) is None or True,
        _to_sea=lambda ln, _lane, _slot, _now, _say: (queue.remove(ln.text) or True, {"text": ln.text}),
        _seat_pid=lambda *_a: None,
        _write_state=lambda *_a: None,
        _write_procs=lambda *_a: None,
        _mac_fast_fail=lambda *_a: None,
        spec_exists=lambda *_a: True,
    )

    cfg = lane_daemon.LaunchConfig(
        done=tmp_path / "done.txt",
        root=tmp_path,
        specs=tmp_path,
        poll_s=0.1,
        key=lambda: False,
        outside=lambda: False,
        launch=lambda ln: (launched.append(ln.text), _FakeProc())[1],
        say=msgs.append,
        until_empty=True,
        hired=lambda: None,
        custom=True,
    )
    state = lane_daemon.LaneState(running={"mac": []}, told={"mac": None}, swept=0.0)

    # First tick launches the queued line and returns None (not idle yet)
    assert lane_daemon.tick_lanes(cfg, state, lane_mod=fake_lane, now_mono=10.0, now_wall=100.0, now_iso="2026-12-21T00:00:00") is None
    assert launched == ["spec/a.yaml"]
    assert len(state.running["mac"]) == 1

    # Simulate process exit and empty queue -> returns "queue_empty"
    state.running["mac"][0]["proc"].poll = lambda: 0
    fake_lane._record = lambda *_a, **_k: None
    assert lane_daemon.tick_lanes(cfg, state, lane_mod=fake_lane, now_mono=20.0, now_wall=110.0, now_iso="2026-12-21T00:00:10") == "queue_empty"
    assert state.running["mac"] == []

    # Simulate store down -> returns "store_down"
    fake_lane.pending = lambda: (_ for _ in ()).throw(store.StoreDown("db offline"))
    assert lane_daemon.tick_lanes(cfg, state, lane_mod=fake_lane, now_mono=30.0, now_wall=120.0, now_iso="2026-12-21T00:00:20") == "store_down"


# ---------------------------------------------------------------------------
# Phase 7A.1 — nothingup.corpus.charter_tools
# ---------------------------------------------------------------------------


def test_charter_tools_decon_hashing_gates_and_registry(tmp_path: Path) -> None:
    # Decon: 13-gram blocking, overlap markers, Glaive detection, diversity stats
    test_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
    dc = charter_tools.Decontaminator(
        include_default_splits=False,
        overlap_markers={"custom_eval_marker_xyz"},
        extra_blocked_texts={"unit_bench": [test_text]},
    )
    assert dc.is_contaminated("prefix " + test_text + " suffix") is True
    assert dc.find_match_reason("prefix " + test_text + " suffix").startswith("13gram:")
    assert dc.is_contaminated("contains custom_eval_marker_xyz here") is True
    assert dc.is_contaminated("completely clean unrelated training sentence") is False
    assert dc.has_glaive("As an AI language model, I cannot do that.") is True
    assert dc.has_glaive("Here is the verified calculation.") is False
    assert dc.summary()["blocked_13grams"] >= 1

    # Hashing & manifest writer
    rows = [
        {"prompt": " p1 ", "q": "q1", "a": "a1"},
        {"prompt": "p1", "q": "q1", "a": "a1"},
        {"prompt": "p2", "q": "q2", "a": "a2"},
    ]
    deduped = charter_tools.dedup_prompts(rows)
    assert len(deduped) == 2
    assert charter_tools.est_tok("hello world foo bar") >= 4
    out_jsonl = tmp_path / "pack.jsonl"
    out_manifest = tmp_path / "pack.manifest.json"
    meta = charter_tools.write_jsonl_manifest(out_jsonl, deduped, manifest_path=out_manifest, extra_meta={"name": "test"})
    assert meta["rows"] == 2
    assert meta["sha256"] == charter_tools.sha256_file(out_jsonl)
    assert json.loads(out_manifest.read_text(encoding="utf-8"))["name"] == "test"

    # Gates & percentile
    assert charter_tools.percentile([10, 20, 30, 40], 0.5) in (20, 30)
    assert charter_tools._pct([], 0.9) == 0
    sft_rows = [{"q": f"q{i}", "a": f"a{i}"} for i in range(10)]
    assert charter_tools.assert_sft_gate("unit", sft_rows, verbose=False)["uniq_q_pct"] == 100.0
    with pytest.raises(AssertionError, match="SFT GATE FAIL"):
        charter_tools.assert_sft_gate("dup", [{"q": "same", "a": "same"}] * 4, verbose=False)

    simpo_rows = [{"prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}"} for i in range(5)]
    assert charter_tools.assert_simpo_gate("unit", simpo_rows, verbose=False)["uniq_r_pct"] == 100.0
    capped, dropped = charter_tools.dedup_by_chosen_cap(
        [{"chosen": "x", "rejected": "r1"}, {"chosen": "x", "rejected": "r2"}, {"chosen": "x", "rejected": "r3"}],
        max_repeat=2,
    )
    assert len(capped) == 2 and dropped == 1

    # Registry: upload (manifest.json LAST) & dry_run register_charter_packs
    ms_dir = tmp_path / "ms"
    ms_dir.mkdir()
    (ms_dir / "shard_00.bin").write_bytes(b"12345")
    (ms_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "rl.jsonl").write_text('{"p":1}\n', encoding="utf-8")

    uploaded_keys: list[str] = []
    sizes: dict[str, int] = {}

    class _FakeStore:
        def upload_file(self, path: Path, key: str) -> None:
            uploaded_keys.append(key)
            sizes[key] = path.stat().st_size

        def size(self, key: str) -> int:
            return sizes[key]

    manifest_p = tmp_path / "charter_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "size": "100m",
                "version": 6,
                "megashards": [{"local_dir": "ms", "remote_prefix": "megashards/test-v6"}],
                "sources": [{"local_path": "rl.jsonl", "remote_key": "sources/test/rl.jsonl"}],
                "corpus_builds": [{"id": "b1", "name": "Build 1", "kind": "sft"}],
                "arms": [{"arm_key": "arm-1", "stage": 5, "sets": {}}],
            }
        ),
        encoding="utf-8",
    )
    receipt = charter_tools.upload_charter_assets(manifest_p, base_dir=tmp_path, store_obj=_FakeStore(), load_env=False, log=lambda _m: None)
    assert uploaded_keys == ["megashards/test-v6/shard_00.bin", "megashards/test-v6/manifest.json", "sources/test/rl.jsonl"]
    assert "sources/test/rl.jsonl" in receipt["sources"]

    dry = charter_tools.register_charter_packs(manifest_p, dry_run=True, load_env=False)
    assert dry == {"dry_run": True, "size": "100m", "version": 6, "corpus_builds": ["b1"], "arms": ["arm-1"]}

    # Live session upsert path (fake session)
    executed: list[tuple[str, dict[str, Any]]] = []

    class _FakeSession:
        def execute(self, stmt, params):
            executed.append((str(stmt), params))

    @contextlib.contextmanager
    def _fake_sf():
        yield _FakeSession()

    manifest_builds_only = tmp_path / "builds_only.json"
    manifest_builds_only.write_text(
        json.dumps({"corpus_builds": [{"id": "cb-1", "name": "CB 1", "kind": "sft", "tokens": 1000, "documents": 50}]}),
        encoding="utf-8",
    )
    reg = charter_tools.register_charter_packs(manifest_builds_only, session_factory=_fake_sf, load_env=False)
    assert reg["corpus_builds"] == ["cb-1"]
    assert len(executed) == 1 and "on conflict (id) do update" in executed[0][0].lower()


# ---------------------------------------------------------------------------
# Phase 7A.2 — policy_seed & `nothingup db seed`
# ---------------------------------------------------------------------------


def test_policy_seed_dry_run_idempotent_upsert_and_cli(tmp_path: Path) -> None:
    # Default starter policies.yaml validates cleanly in dry-run mode
    default_res = policy_seed.seed_policies(dry_run=True)
    assert default_res["dry_run"] is True
    assert default_res["counts"]["policies"] >= 5
    assert "charter" in default_res["keys"]["policies"]

    # Custom JSON seed document & idempotent upsert capture
    seed_p = tmp_path / "policies.json"
    seed_p.write_text(
        json.dumps(
            {
                "policies": [
                    {"key": "p1", "category": "spend", "statement": "Keep spend bounded.", "ordinal": 1},
                ],
                "company_policies": [
                    {"key": "cp1", "company_category": "purpose", "title": "Accelerator", "says": "Go.", "status": "decided"},
                ],
            }
        ),
        encoding="utf-8",
    )
    executed: list[tuple[str, dict[str, Any]]] = []

    class _FakeSession:
        def execute(self, stmt, params):
            executed.append((str(stmt), params))

    @contextlib.contextmanager
    def _fake_sf():
        yield _FakeSession()

    r1 = policy_seed.seed_policies(seed_p, session_factory=_fake_sf)
    r2 = policy_seed.seed_policies(seed_p, session_factory=_fake_sf)
    assert r1["counts"] == {"policies": 1, "company_categories": 0, "company_policies": 1}
    assert r2["counts"] == r1["counts"]
    assert len(executed) == 4
    assert all("on conflict (key) do update" in sql.lower() for sql, _ in executed)

    # Invalid status rejected before writing
    bad_p = tmp_path / "bad.json"
    bad_p.write_text(
        json.dumps({"company_policies": [{"key": "x", "company_category": "purpose", "title": "Bad", "status": "bogus"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid status"):
        policy_seed.seed_policies(bad_p, dry_run=True)

    # CLI subcommand wiring
    parser = build_parser()
    args = parser.parse_args(["db", "seed", "--file", str(seed_p), "--dry-run"])
    assert args.db_cmd == "seed"
    assert args.dry_run is True
    assert args.fn(args) == 0
