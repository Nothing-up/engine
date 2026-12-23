"""The charter proven on a box (18 December 2026): the real torch trainer on a tiny pack on the CPU, the ledger
a box carries, and what the coordinator reads back. No GPU, no Postgres."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import nothingup.corpus  # noqa: F401 - the kernel's hooks
import nothingup.eval  # noqa: F401
import nothingup.viable  # noqa: F401
from nothingup.kernel import megashards, train_common
from nothingup.kernel import receipt as R
from nothingup.kernel.spec import run_id
from nothingup.viable.ledger import ShipLog
from nothingup.viable.s1_operations import box_watch
from nothingup.viable.s2_coordination import charter as s2

torch = pytest.importorskip("torch")

from nothingup.kernel import train_torch  # noqa: E402
from nothingup.kernel.train_mlx import Prepared  # noqa: E402

TOKENISER = "t" * 40
LAUNCH_ID = "a" * 40


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A box's own disk and SQLite ledger, with a tiny pack aboard."""
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    monkeypatch.setenv("NOTHINGUP_LEDGER", str(tmp_path / "ledger.sqlite"))
    monkeypatch.setenv("NOTHINGUP_DEVICE", "cpu")
    tokens = (np.arange(2048) % 250) + 1
    megashards.pack_arrays(
        [("megashard", tokens, {})], tmp_path / "pack", tokeniser_id=TOKENISER, vocab_size=256, eos_id=0,
        shard_tokens=4096,
    )  # fmt: skip
    prep = Prepared(recipe=["megashard"], eval_sets={}, tokeniser=SimpleNamespace(id=TOKENISER, vocab_size=256, eos_id=0))
    prep.books = lambda: {"megashard": SimpleNamespace(family="x", language="en", title="x")}
    return SimpleNamespace(path=tmp_path, prep=prep, rec=ShipLog(tmp_path / "ledger.sqlite", create=True))


def _spec(box, *, muon: bool = True, launch: bool = False) -> dict:
    optim = {
        "name": "adamw+muon", "lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.1, "batch_tokens": 256,
        "grad_clip": 1.0, "warmup_steps": 2, "min_lr_ratio": 0.1,
    }  # fmt: skip
    if muon:
        optim["muon"] = {"lr": 0.002, "momentum": 0.95, "weight_decay": 0.01, "decoupled_wd": True, "rms_match": True}
    spec = {
        "name": "tiny-box-run",
        "seed": 42,
        "data": {"megashards": str(box.path / "pack"), "passes": 1},
        "model": {"family": "gpt", "preset": "9m", "layers": 2, "width": 64, "heads": 4, "context": 32, "qk_norm": True},
        "optim": optim,
        "eval": {"every_steps": 1000, "evaluators": [], "sets": []},
        "checkpoint": {"every_steps": 3},
    }
    if launch:
        spec["chartered"] = {"size": "100m", "version": 3, "stage": 1, "arm": "base", "seed": 42, "launch_id": LAUNCH_ID}
    return spec


def _rows(box, sql: str) -> list[dict]:
    return box.rec.query(sql, [])


def _receipts(box) -> list[dict]:
    return [json.loads(r["text"]) for r in _rows(box, "select text from run_artifacts where kind='receipt' order by rowid")]


def _without_muon(monkeypatch) -> None:
    """Muon disabled in code while the spec still names it."""
    monkeypatch.setattr(train_torch, "make_muon", lambda *_a, **_k: (None, set()))


def test_the_trainer_writes_down_what_it_built_and_trains(box) -> None:
    spec = _spec(box)
    out = train_torch.train(spec, box.prep, rec=box.rec)
    assert out["status"] == "finished"
    (receipt,) = _receipts(box)
    assert receipt["optimizers"]["muon_tensors"] > 0
    assert receipt["optimizers"]["muon"]["learning_rate"] == 0.002
    assert receipt["data_manifest_sha256"]
    assert all(row["lr"] > 0 and row["muon_lr"] == pytest.approx(row["lr"] * 2) for row in receipt["learning_rates"])
    assert R.compare_receipt(receipt, spec) == []


def test_muon_disabled_in_code_is_stopped_before_step_one(box, monkeypatch) -> None:
    _without_muon(monkeypatch)
    with pytest.raises(R.ReceiptMismatch, match="built no Muon tensors"):
        train_torch.train(_spec(box), box.prep, rec=box.rec)
    assert _rows(box, "select * from metrics where name like 'loss%'") == []
    assert _rows(box, "select * from run_artifacts where kind='checkpoint'") == []
    assert len(_receipts(box)) == 1  # the evidence comes home with the refusal


def test_the_row_the_coordinator_puts_aboard_is_not_proof_of_an_earlier_run(box, monkeypatch) -> None:
    spec = _spec(box)
    home = ShipLog(box.path / "home.sqlite", create=True)
    s2.papers(box.path / "papers.sqlite", spec, run_id(spec), rec=home)
    aboard = ShipLog(box.path / "papers.sqlite", create=True)
    assert aboard.get_run(run_id(spec)) is not None
    assert not train_common.already_sailed(run_id(spec), aboard)
    _without_muon(monkeypatch)
    with pytest.raises(R.ReceiptMismatch):
        train_torch.train(spec, box.prep, rec=aboard)


def test_a_run_that_has_trained_is_known_aboard_by_what_the_papers_carry(box) -> None:
    spec = _spec(box)
    rid = run_id(spec)
    home = ShipLog(box.path / "home.sqlite", create=True)
    home.run({"run_id": rid, "name": spec["name"], "status": "running"})
    home.artifact(rid, 3, "checkpoint", "step-3")
    s2.papers(box.path / "papers.sqlite", spec, rid, rec=home)
    assert train_common.already_sailed(rid, ShipLog(box.path / "papers.sqlite", create=True))


def test_an_old_run_with_no_muon_settings_still_resumes(box) -> None:
    """The flagship's case: adamw+muon named, no settings, already trained. It stays on AdamW, with a warning."""
    spec = _spec(box, muon=False)
    rid = run_id(spec)
    box.rec.run({"run_id": rid, "name": spec["name"], "status": "running", "tokens_seen": 256})
    with pytest.warns(RuntimeWarning, match="legacy"):
        out = train_torch.train(spec, box.prep, rec=box.rec)
    assert out["status"] == "finished"
    assert _receipts(box)[-1]["optimizers"]["muon"] is None
    assert _receipts(box)[-1]["legacy_mismatches"]


def test_a_new_run_with_no_muon_settings_is_refused(box) -> None:
    spec = _spec(box, muon=False)
    box.rec.run({"run_id": run_id(spec), "name": spec["name"], "status": "chartered"})
    with pytest.raises(ValueError, match="muon"):
        train_torch.train(spec, box.prep, rec=box.rec)


def test_a_launch_row_never_takes_the_old_allowance(box, monkeypatch) -> None:
    spec = _spec(box, launch=True)
    box.rec.run({"run_id": LAUNCH_ID, "name": spec["name"], "status": "running", "tokens_seen": 256})
    _without_muon(monkeypatch)
    with pytest.raises(R.ReceiptMismatch):
        train_torch.train(spec, box.prep, rec=box.rec)


def test_a_first_checkpoint_without_muon_buffers_is_set_aside(box, monkeypatch) -> None:
    from nothingup.kernel import checkpoint_guard
    from nothingup.kernel.step_torch import Muon

    monkeypatch.setattr(Muon, "state_flat", lambda self: {})
    spec = _spec(box)
    with pytest.raises(checkpoint_guard.BadCheckpoint, match="no Muon buffers"):
        train_torch.train(spec, box.prep, rec=box.rec)
    steps = box.path / "data" / "checkpoints" / run_id(spec)
    assert sorted(p.name for p in steps.iterdir()) == ["step-3.rejected"]
    assert _rows(box, "select * from run_artifacts where kind='checkpoint'") == []


def test_a_resume_writes_a_second_receipt_and_both_come_home(box) -> None:
    spec = _spec(box)
    rid = run_id(spec)
    train_torch.train(spec, box.prep, rec=box.rec, stop_after=3)
    box.rec.run({"run_id": rid, "tokens_seen": 768})
    train_torch.train(spec, box.prep, rec=box.rec)
    assert [r["start_step"] for r in _receipts(box)] == [0, 3]

    home = ShipLog(box.path / "home.sqlite", create=True)
    s2.bring_home(box.path / "ledger.sqlite", rid, leg_start=3, rec=home)
    came = home.query("select step from run_artifacts where kind='receipt' order by step", [])
    assert [r["step"] for r in came] == [0, 3]  # step 3 is the leg's own start, outside `step > 3`
    s2.bring_home(box.path / "ledger.sqlite", rid, leg_start=3, rec=home)  # folding twice changes nothing
    assert len(home.query("select * from run_artifacts where kind='receipt'", [])) == 2


def test_a_changed_copy_of_the_spec_is_refused(tmp_path) -> None:
    copy = tmp_path / "run.yaml"
    copy.write_text("seed: 42\n")
    R.verify_shipped_copy(copy)  # nothing was sent with it: nothing to check
    R.write_file_fingerprint(copy)
    R.verify_shipped_copy(copy)
    copy.write_text("seed: 43\n")
    with pytest.raises(R.ShippedCopyMismatch):
        R.verify_shipped_copy(copy)


def test_the_unread_set_is_scored_with_the_held_out_loss_only(monkeypatch) -> None:
    from nothingup.kernel import train_mlx

    seen: list[tuple] = []
    monkeypatch.setattr(
        train_mlx, "run_evaluators", lambda spec, *a, total=True: seen.append((spec["eval"]["evaluators"], total))
    )
    spec = {"eval": {"every_steps": 100, "evaluators": ["bfcl", "when2call"], "sets": ["unread.csv"]}}
    train_common.score_unread(spec, "r" * 40, 7, None, None, None, lambda *_a: None)
    assert seen == []  # no launch row: the run reads on its own schedule
    spec["chartered"] = {"launch_id": "r" * 40}
    train_common.score_unread(spec, "r" * 40, 7, None, None, None, lambda *_a: None)
    assert seen == [(["ce_bpb"], False)]


def test_a_stage_with_no_unread_set_says_so_once(monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_SHIP_LOG", "1")
    lines: list[str] = []
    spec = {"eval": {"every_steps": 100, "evaluators": [], "sets": []}, "chartered": {"launch_id": "b" * 40}}
    for step in (3, 6):
        train_common.score_unread(spec, "b" * 40, step, None, None, None, lines.append)
    assert len([x for x in lines if "ALERT progress_unscored" in x]) == 1


class _LogBox:
    def __init__(self, text: str):
        self.text = text

    def sh(self, _cmd, **_kw):
        return SimpleNamespace(stdout=self.text)


def test_the_coordinator_sends_on_what_the_box_says(monkeypatch) -> None:
    sent: list[tuple] = []
    monkeypatch.setattr(box_watch.notifier, "alert", lambda msg, **kw: sent.append((kw["kind"], msg)))
    monkeypatch.setattr(box_watch, "_SENT", {})
    aboard = _LogBox(
        "[10:00:00] ALERT checkpoint_overdue: run abc: no checkpoint saved for 21.0 minutes\n"
        "[10:01:00] ALERT refused: run abc: trainer receipt does not match the launch spec\n"
    )
    for _ in range(2):
        why = box_watch.forward_box_alerts(aboard, "c" * 40, lambda *_a: None)
    assert why.startswith("run abc: trainer receipt")
    assert [kind for kind, _ in sent] == ["checkpoint_overdue", "refused"]  # once each


def test_home_repeats_the_comparison_against_the_launch_row(box, monkeypatch) -> None:
    from nothingup.viable import charter_stages

    spec = _spec(box, launch=True)
    train_torch.train(spec, box.prep, rec=box.rec)
    sent: list[str] = []
    monkeypatch.setattr(box_watch.notifier, "alert", lambda msg, **kw: sent.append(kw["kind"]))
    monkeypatch.setattr(box_watch, "_SENT", {})
    monkeypatch.setattr(charter_stages, "launch_row", lambda _id: {"spec": spec})
    assert box_watch.receipt_at_home(box.rec, spec, LAUNCH_ID, {}, lambda *_a: None) == []
    changed = {**spec, "seed": 7}
    monkeypatch.setattr(charter_stages, "launch_row", lambda _id: {"spec": changed})
    assert box_watch.receipt_at_home(box.rec, spec, LAUNCH_ID, {}, lambda *_a: None)
    assert sent == ["receipt_mismatch"]


def test_a_database_without_the_migration_still_takes_a_chartered_spec(monkeypatch) -> None:
    from nothingup.viable import charter_policy, charter_render, charter_stages

    monkeypatch.setattr(charter_render, "check", lambda _spec: ["rendered and compared"])
    spec = {"chartered": {"size": "100m", "version": 1}}
    monkeypatch.setattr(charter_stages, "database_has_launch_rows", lambda: False)
    assert charter_policy.check_chartered(spec) == ["rendered and compared"]
    monkeypatch.setattr(charter_stages, "database_has_launch_rows", lambda: True)
    assert "launch row" in charter_policy.check_chartered(spec)[0]


class _Hired:
    """A box that answers every fit-out step and then ends the trainer with `code`."""

    def __init__(self, code: int, log_text: str = ""):
        self.code, self.log_text, self.sent, self.env = code, log_text, [], {}

    def __getattr__(self, _name):  # bootstrap, sync_env, put_tar, launch, get, ...
        return lambda *_a, **_k: None

    def put(self, _root, names, *_a, **_k):
        self.sent.extend(names)

    def wait_ssh(self, **_k):
        return 1

    def line_check(self):
        return 100.0

    def finished(self, _rid):
        return self.code

    def sh(self, cmd, **_k):
        return SimpleNamespace(stdout=self.log_text if "ALERT" in cmd else "", returncode=0)


@pytest.fixture
def hire(tmp_path, monkeypatch):
    """`_sail_one` with the market, the store and the box's checks faked."""
    from nothingup.viable.s1_operations import charter, sea_trial

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    nothing = lambda *_a, **_k: None  # noqa: E731
    for name in ("card_check", "node_check", "kernel_check", "box_trial", "multi_gpu_check"):
        monkeypatch.setattr(sea_trial, name, nothing)
    monkeypatch.setattr(sea_trial, "Trial", lambda *_a, **_k: SimpleNamespace(feed=nothing, deadline=None, tps=0))
    monkeypatch.setattr(sea_trial, "cards_of", lambda _spec: 1)
    monkeypatch.setattr(sea_trial, "box_log", lambda *_a: "")
    monkeypatch.setattr(charter, "box_image", lambda _t: ("image", "test"))
    monkeypatch.setattr(charter, "stage", lambda *_a, **_k: (tmp_path / "stage").mkdir(exist_ok=True) or tmp_path / "stage")
    for name, value in (("code_carried", []), ("data_cargo", []), ("_size", 0), ("_wire_mb", 0.0)):
        monkeypatch.setattr(charter, name, lambda *_a, _v=value, **_k: _v)
    for name in ("_allow_for_cargo", "_carry_compile_cache", "_carry_box_env", "_register_home", "_phase",
                 "update_at_sea_phase", "_drop_queued_home", "capture_remote_error_tail", "_public_key"):  # fmt: skip
        monkeypatch.setattr(charter, name, nothing)
    monkeypatch.setattr(charter.store, "papers_for_box", dict)
    monkeypatch.setattr(charter.s2, "note", nothing)
    monkeypatch.setattr(charter.s2, "papers", lambda dst, *_a, **_k: dst.write_bytes(b""))
    monkeypatch.setattr(charter.s3, "record", lambda _event, **k: k)
    monkeypatch.setattr(charter, "_release", lambda *_a, **_k: (10.0, True))
    monkeypatch.setattr(charter, "keep_for", lambda *_a: None)
    monkeypatch.setattr(charter, "_last_pull", lambda *_a: {"metrics": 1})
    monkeypatch.setattr(box_watch, "_SENT", {})
    alerts: list[str] = []
    monkeypatch.setattr(box_watch.notifier, "alert", lambda _msg, **kw: alerts.append(kw["kind"]))
    rec = ShipLog(tmp_path / "home.sqlite", create=True)

    def sail(box: _Hired, spec: dict):
        rid = run_id(spec)
        rec.run({"run_id": rid, "name": spec["name"], "status": "finished" if box.code == 0 else "running"})
        vast = SimpleNamespace(
            hire=lambda *_a, **_k: 1,
            wait_running=lambda *_a, **_k: {"ssh_host": "h", "ssh_port": 1},
            show=nothing,
        )
        q = {"gpu": "RTX_4090", "dph": 0.5, "offer_id": 1, "hours": 1.0, "cost": 0.5}
        t = {"image": "image", "overrun": 2.0, "gpus": ["RTX_4090"]}
        monkeypatch.setattr(charter, "effective_disk_gb", lambda *_a: 10)
        _, status, *_ = charter._sail_one(
            spec, None, q, {"start": 0}, t, rid, "commit", rec, vast, lambda _i: box, lambda *_a: None, nothing, 0.0
        )
        return status

    return SimpleNamespace(sail=sail, alerts=alerts, rec=rec)


def _hired_spec() -> dict:
    return {"name": "hired", "seed": 1, "model": {"preset": "9m"}, "optim": {"batch_tokens": 8}, "data": {}}


def test_a_refusal_on_the_box_is_heard_at_home(hire) -> None:
    box = _Hired(1, "[10:00:00] ALERT refused: run abc: trainer receipt does not match the launch spec\n")
    status = hire.sail(box, _hired_spec())
    assert status.startswith("failed (refused: run abc")
    assert hire.alerts == ["refused"]
    assert any(name.endswith(".yaml.sha256") for name in box.sent)  # the fingerprint travelled with the spec


def test_a_mismatch_found_at_home_is_not_called_home(hire, monkeypatch) -> None:
    monkeypatch.setattr(box_watch, "receipt_at_home", lambda *_a: ["seed: differs"])
    assert hire.sail(_Hired(0), _hired_spec()) == "failed (receipt mismatch)"
    assert hire.rec.get_run(run_id(_hired_spec()))["status"] == "failed: receipt mismatch"


def test_a_good_voyage_still_comes_home(hire) -> None:
    assert hire.sail(_Hired(0), _hired_spec()) == "home"
    assert hire.alerts == []


def test_a_claim_is_verified_only_by_a_receipt_field_that_agrees(box) -> None:
    from nothingup.viable import flagship_claims as F

    spec = _spec(box)
    spec["checkpoint"]["every_minutes"] = 15
    assert {c["state"] for c in F.claims_of(spec, None)} == {"planned"}
    train_torch.train(spec, box.prep, rec=box.rec)
    by_key = {c["key"]: c for c in F.claims_of(spec, _receipts(box)[-1])}
    assert by_key["optimizer"]["state"] == "verified" and by_key["optimizer"]["value"] == "adamw+muon"
    assert by_key["checkpoint_minutes"]["state"] == "running"  # the receipt has no field for it
    assert "receipt_source" not in by_key["checkpoint_minutes"]
    other = {**spec, "model": {**spec["model"], "layers": 25}}
    assert {c["key"]: c["state"] for c in F.claims_of(other, _receipts(box)[-1])}["layers"] == "disagrees"


def test_a_receipt_is_taken_in_the_phase_the_run_is_in(box) -> None:
    """With phases, the first one's settings are applied before the receipt, and a resume reads the second's."""
    spec = _spec(box)
    spec["phases"] = [
        {"name": "one", "until_tokens": 768, "schedule": "constant", "lr_scale": 1.0, "mtp_weight": 0.2},
        {"name": "two", "until_tokens": 1024, "schedule": "constant", "lr_scale": 0.5},
    ]
    spec["model"]["mtp"] = 1
    rid = run_id(spec)
    train_torch.train(spec, box.prep, rec=box.rec, stop_after=3)
    box.rec.run({"run_id": rid, "tokens_seen": 768})
    train_torch.train(spec, box.prep, rec=box.rec)
    first, second = _receipts(box)
    assert (first["phase_index"], first["mtp_weight"]) == (0, 0.2)
    assert (second["phase_index"], second["mtp_weight"]) == (1, 0.3)
    assert second["learning_rates"][-1]["lr"] == pytest.approx(0.0005)


def test_the_whole_receipt_is_compared(box) -> None:
    spec = _spec(box)
    spec["eval"] = {"every_steps": 1000, "evaluators": [], "sets": []}
    train_torch.train(spec, box.prep, rec=box.rec)
    (receipt,) = _receipts(box)
    assert R.compare_receipt(receipt, spec) == []

    def why(change) -> str:
        wrong = json.loads(json.dumps(receipt))
        change(wrong)
        return "; ".join(R.compare_receipt(wrong, spec))

    assert "AdamW lr" in why(lambda r: r["optimizers"]["adamw"].update(learning_rate=0.5))
    assert "AdamW weight_decay" in why(lambda r: r["optimizers"]["adamw"].update(weight_decay=0.0))
    assert "layers: 1 built" in why(lambda r: r.update(layers=r["layers"][:1]))
    assert "learning rate" in why(lambda r: r["learning_rates"][-1].update(lr=0.9))
    laid_out = {**spec, "model": {**spec["model"], "layout": [{"mixer": "deltanet"}, {"mixer": "attention"}]}}
    assert "layer 0 is" in "; ".join(R.compare_receipt(receipt, laid_out, check_fingerprint=False))
    planned = {**spec, "eval": {**spec["eval"], "evaluators": ["bfcl"]}}
    assert "bfcl missing" in "; ".join(R.compare_receipt(receipt, planned, check_fingerprint=False))


def test_data_that_changes_between_hires_is_found_at_home(box) -> None:
    for step, manifest in ((0, "one"), (3, "two")):
        box.rec.artifact("d" * 40, step, "receipt", "", "", json.dumps({"phase_index": None, "data_manifest_sha256": manifest}))
    assert box_watch._data_changed(box.rec, "d" * 40)


def test_a_setting_no_trainer_reads_is_refused() -> None:
    from nothingup.kernel.rl_settings import unread_settings

    assert unread_settings({"rl": {"mode": "simpo", "rft_warmup_steps": 5, "simpo_beta": 2.0}}) == [
        "rl.rft_warmup_steps is set and no trainer reads it"
    ]
    assert unread_settings({"rl": {"mode": "grpo"}}) == [] == unread_settings({})


def test_the_unread_list_matches_the_code() -> None:
    """Every `rl` setting is read by a trainer module or is on the list; `verifiers` is a record, not a setting."""
    import re
    from pathlib import Path

    from nothingup.kernel import rl_runner
    from nothingup.kernel.rl_settings import UNREAD_RL_SETTINGS
    from nothingup.kernel.spec import RLSpec

    kernel = Path(rl_runner.__file__).parent
    code = "".join(
        (kernel / f).read_text(encoding="utf-8")
        for f in ("rl_runner.py", "grpo_torch.py", "pocket_rl.py", "rl_rewards.py")
    )
    read = {f for f in RLSpec.model_fields if re.search(rf"""(\.get\(\s*|\[\s*)["']{f}["']""", code)}
    assert set(RLSpec.model_fields) - read - {"verifiers"} == set(UNREAD_RL_SETTINGS)


def test_an_rl_stage_never_starts_from_random_weights_when_its_parent_is_missing(tmp_path, monkeypatch) -> None:
    from nothingup.kernel import rl_runner, seed_parent

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path))
    monkeypatch.setattr(seed_parent, "seed_rows", lambda *_a, **_k: {"run_id": "p" * 40})
    spec = {"seeded_from": {"run": "stage-before"}}
    assert rl_runner.parent_checkpoint({}, "c" * 40) is None
    with pytest.raises(LookupError, match="stage-before"):
        rl_runner.parent_checkpoint(spec, "c" * 40)
    from nothingup.kernel import train_mlx

    parent = train_mlx.checkpoint_root("p" * 40) / "step-5"
    parent.mkdir(parents=True)
    (parent / "state.json").write_text("{}")
    (parent / "model.safetensors").write_text("")
    (parent / "optimizer.safetensors").write_text("")  # without it a step is not a usable checkpoint
    assert rl_runner.parent_checkpoint(spec, "c" * 40) == parent


def test_a_variant_can_change_the_data_pack() -> None:
    from nothingup.viable import charter_arms
    from nothingup.viable import charter_catalogue as seed
    from nothingup.viable.charter_render import Catalogue

    cat = Catalogue(params={p["key"]: p for p in seed.PARAMS}, components={})
    stage = {"model": {"preset": "100m"}, "optim": {"name": "adamw+muon", "muon": {"lr": 0.002}},
             "data": {"megashards": "az://a", "megashards_prefix": "a", "licence": "permissive", "passes": 1}}  # fmt: skip
    sets = {"data.megashards": "az://b", "data.megashards_prefix": "b", "data.licence": "commercial",
            "optim.name": "adamw", "optim.muon": None}  # fmt: skip
    assert charter_arms._delta_problems(cat, sets) == []
    assert charter_arms._delta_problems(cat, {"data.shards": "x"})
    spec = charter_arms._staged_spec(cat, "100m", 1, stage, "arm-5", 42, sets)
    assert spec["data"] == {"megashards": "az://b", "megashards_prefix": "b", "licence": "commercial", "passes": 1}
    assert spec["optim"] == {"name": "adamw"} and stage["optim"]["muon"]  # the stage itself is untouched


def _qat_spec(box) -> dict:
    """Two phases: QAT off, then on. Groups of 8, which the tiny model's widths divide into."""
    spec = _spec(box)
    qat = {"bits": 4, "group_size": 8, "start_frac": 0.0, "embeddings": False}
    spec["phases"] = [
        {"name": "plain", "until_tokens": 768, "schedule": "constant", "lr_scale": 1.0, "qat": False},
        {"name": "rounded", "until_tokens": 1792, "schedule": "constant", "lr_scale": 0.5, "qat": qat},
    ]
    spec["model"]["ffn_ratio"] = 2.0
    return spec


def test_a_receipt_is_written_when_qat_switches_on(box) -> None:
    spec = _qat_spec(box)
    assert train_torch.train(spec, box.prep, rec=box.rec)["status"] == "finished"
    first, second = _receipts(box)
    assert (first["qat"]["enabled"], second["qat"]["enabled"]) == (False, True)
    assert (second["qat"]["group_size"], second["qat"]["missing"], second["phase_index"]) == (8, [], 1)
    assert "qat: off" in "; ".join(R.compare_receipt({**second, "qat": first["qat"]}, spec))
    assert "qat: on" in "; ".join(R.compare_receipt({**first, "qat": second["qat"]}, spec))


def test_embedding_qat_switches_on_with_the_layers_at_a_phase_boundary(box) -> None:
    """Stage 4's BF16 -> QAT phase: the tied table is rounded too, and the receipt knows it."""
    spec = _qat_spec(box)
    spec["phases"][1]["qat"]["embeddings"] = True
    assert train_torch.train(spec, box.prep, rec=box.rec)["status"] == "finished"
    first, second = _receipts(box)
    assert first["qat"]["embeddings_rounded"] is False
    assert second["qat"]["embeddings"] is True and second["qat"]["embeddings_rounded"] is True
    assert second["qat"]["missing"] == [] and R.compare_receipt(second, spec) == []
    # a receipt that says the embedding was left out is refused when the spec has it on
    problems = R.compare_receipt({**second, "qat": {**second["qat"], "embeddings": False}}, spec)
    assert "qat: embeddings is False, spec says True" in problems


def test_embedding_qat_rounds_the_tied_table_for_lookup_and_the_lm_head() -> None:
    from nothingup.kernel import quant_train
    from nothingup.kernel.models.gpt_torch import TiedEmbedding

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = TiedEmbedding(32, 64)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(64, 8, bias=False)])

        def forward(self, ids):
            return self.layers[0](self.tok(ids))

    torch.manual_seed(0)
    model = Tiny()
    handles = quant_train.enable_qat(model, bits=4, group_size=64, embeddings=True)
    assert model.tok.squeeze is not None
    rounded = quant_train.fake_quantize_group(model.tok.weight.detach(), bits=4, group_size=64)
    assert not torch.allclose(rounded, model.tok.weight)
    assert torch.equal(model.tok.table(), rounded)  # the LM head's table
    assert torch.equal(model.tok.as_linear(torch.ones(2, 64)), torch.nn.functional.linear(torch.ones(2, 64), rounded))
    ids = torch.tensor([1, 2, 3])
    assert torch.equal(model.tok(ids), torch.nn.functional.embedding(ids, rounded))  # the lookup
    state = quant_train.qat_state(model)
    assert (state["embeddings"], state["embeddings_rounded"], state["missing"]) == (True, True, [])
    # the state reads the live model: dropping the table's rounder is named in `missing`
    rounder, model.tok.squeeze = model.tok.squeeze, None
    assert quant_train.qat_state(model)["missing"] == ["tok.weight"]
    assert quant_train.qat_state(model)["embeddings_rounded"] is False
    model.tok.squeeze = rounder
    quant_train.disable_qat(handles)
    assert model.tok.squeeze is None and torch.equal(model.tok.table(), model.tok.weight)


def test_qat_removed_in_code_stops_the_run_at_the_phase(box, monkeypatch) -> None:
    monkeypatch.setattr(train_torch, "start_qat", lambda *_a, **_k: None)
    with pytest.raises(R.ReceiptMismatch, match="qat: off"):
        train_torch.train(_qat_spec(box), box.prep, rec=box.rec)


def test_hooks_added_after_compile_need_the_cache_reset() -> None:
    """Why `_switch_qat` resets torch.compile: without it QAT is attached and rounds nothing."""
    from nothingup.kernel import quant_train
    from nothingup.kernel.models.gpt_torch import TiedEmbedding

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = TiedEmbedding(16, 64)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(64, 8, bias=False)])

        def forward(self, x):
            return self.layers[0](self.tok(x))

    torch.manual_seed(0)
    torch._dynamo.reset()
    model, x = Tiny(), torch.tensor([1, 2, 3, 4])
    torch.compile(model, backend="aot_eager")(x)
    quant_train.enable_qat(model, bits=4, group_size=64, embeddings=True)
    rounded = model(x)
    torch._dynamo.reset()
    assert torch.allclose(torch.compile(model, backend="aot_eager")(x), rounded)
    assert quant_train.qat_state(model) == {
        "enabled": True, "bits": 4, "group_size": 64, "scheme": None, "embeddings": True,
        "embeddings_rounded": True, "layers": 1, "missing": [],
    }  # fmt: skip


def _seeded_spec(box, parent_id: str, *, use_ema: bool) -> dict:
    spec = _spec(box)
    spec["name"] = "tiny-box-seeded"
    spec["seed"] = 43
    spec["tokeniser"] = {"vocab": 256}
    spec["seeded_from"] = {"run": parent_id, "use_ema": use_ema}
    return spec


def test_seeded_from_use_ema_reads_the_averaged_checkpoint(box) -> None:
    parent = _spec(box)
    parent["tokeniser"] = {"vocab": 256}
    parent["optim"]["ema"] = {"decay": 0.99, "start_frac": 0.0, "every_steps": 1}
    assert train_torch.train(parent, box.prep, rec=box.rec)["status"] == "finished"
    parent_id = run_id(parent)
    ckpt = train_common.latest_checkpoint(parent_id)
    assert ckpt is not None and (ckpt / "ema.safetensors").exists()

    child = _seeded_spec(box, parent_id, use_ema=True)
    assert train_torch.train(child, box.prep, rec=box.rec)["status"] == "finished"
    receipt = _receipts(box)[-1]
    assert receipt["parent_use_ema"] is True
    assert R.compare_receipt(receipt, child) == []
    # the receipt must say the averaged copy was read when the spec asks for it
    assert "use_ema" in "; ".join(R.compare_receipt({**receipt, "parent_use_ema": False}, child))
    # ... and a receipt that is silent about it does not pass for a spec that demands use_ema
    assert "use_ema" in "; ".join(R.compare_receipt({**receipt, "parent_use_ema": None}, child))


def test_seeded_from_use_ema_never_falls_back_to_the_live_weights(box) -> None:
    parent = _spec(box)
    parent["tokeniser"] = {"vocab": 256}
    parent["optim"]["ema"] = {"decay": 0.99, "start_frac": 0.0, "every_steps": 1}
    assert train_torch.train(parent, box.prep, rec=box.rec)["status"] == "finished"
    parent_id = run_id(parent)
    ckpt = train_common.latest_checkpoint(parent_id)
    assert ckpt is not None
    (ckpt / "ema.safetensors").unlink()
    child = _seeded_spec(box, parent_id, use_ema=True)
    with pytest.raises(FileNotFoundError, match="ema.safetensors"):
        train_torch.train(child, box.prep, rec=box.rec)


class _Chars:
    """A tokeniser small enough for the tiny model."""

    id, vocab_size, eos_id = TOKENISER, 256, 0

    def encode(self, text):
        return [1 + (ord(c) % 250) for c in text]

    def decode(self, ids):
        return "".join(chr(32 + (i % 90)) for i in ids)


def _rl_spec(box) -> dict:
    spec = _spec(box, muon=False)
    spec["optim"].update(name="adamw", lr=1e-4, qat={"bits": 4, "group_size": 8})
    spec["model"]["ffn_ratio"] = 2.0
    pairs = box.path / "rl_pairs.jsonl"
    pairs.write_text("".join(json.dumps({"prompt": f"q{i}", "chosen": "yes", "rejected": "no"}) + "\n" for i in range(4)))
    spec["rl"] = {"mode": "simpo", "steps": 2, "group_size": 2, "prompts_path": str(pairs)}
    return spec


def test_an_rl_stage_trains_with_qat_and_writes_its_receipt(box) -> None:
    box.prep.tokeniser = _Chars()
    spec = _rl_spec(box)
    assert train_torch.train(spec, box.prep, rec=box.rec)["status"] == "finished"
    receipt = _receipts(box)[-1]
    assert receipt["qat"]["enabled"] and receipt["qat"]["group_size"] == 8
    assert R.compare_receipt(receipt, spec) == []


def test_an_rl_stage_without_its_qat_is_stopped(box, monkeypatch) -> None:
    from nothingup.kernel import step_torch

    box.prep.tokeniser = _Chars()
    monkeypatch.setattr(step_torch, "start_qat", lambda *_a, **_k: None)
    with pytest.raises(R.ReceiptMismatch, match="qat: off"):
        train_torch.train(_rl_spec(box), box.prep, rec=box.rec)


def test_qat_once_on_is_kept_to_release_at_import() -> None:
    from nothingup.viable import charter_stages

    qat = {"bits": 4, "group_size": 64}
    base = {"seed": 42, "data": {"passes": 1}, "model": {"family": "gpt", "preset": "9m", "context": 64},
            "optim": {"name": "adamw", "lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.1, "batch_tokens": 128},
            "eval": {"every_steps": 10, "evaluators": []}, "checkpoint": {"every_steps": 10}}  # fmt: skip
    phase = {"name": "p", "until_tokens": 100}
    raw = {"stages": [{**base, "name": "pre", "phases": [phase]}, {**base, "name": "cool", "phases": [{**phase, "qat": qat}]},
                      {**base, "name": "sft", "phases": [{**phase, "qat": False}]}, {**base, "name": "rl", "rl": {"mode": "grpo"}}]}  # fmt: skip
    pre, cool, sft, rl = charter_stages._stage_specs(raw, size="100m", version=3)
    assert "qat" not in pre["phases"][0] and not cool["_qat_kept_on"]
    assert sft["phases"][0]["qat"] == qat and rl["optim"]["qat"] == qat and sft["_qat_kept_on"]


def test_the_export_rounds_as_qat_did() -> None:
    from nothingup.kernel.export import qat_group_size

    spec = {"phases": [{"qat": False}, {"qat": {"bits": 4, "group_size": 64}}]}
    assert qat_group_size(spec) == 64 and qat_group_size({}) == 32
    with pytest.raises(ValueError, match="would not match"):
        qat_group_size(spec, 32)


def test_two_updates_move_the_ratio_off_one(monkeypatch) -> None:
    """With one update the policy ratio is exactly 1 and the clip never acts; the second compares with the first."""
    from nothingup.kernel import grpo_torch, step_torch

    torch.manual_seed(0)
    spec = {"seed": 1, "model": {"family": "gpt", "preset": "9m", "layers": 2, "width": 64, "heads": 4, "context": 64}}
    model = step_torch.build_model(spec, 256, torch.device("cpu"))
    seen: list[float] = []
    real = grpo_torch.dr_grpo_loss

    def spy(new, old, ref, mask, adv, cfg, **kw):
        seen.append(float(((new.detach() - old) * mask).abs().max()))
        return real(new, old, ref, mask, adv, cfg, **kw)

    monkeypatch.setattr(grpo_torch, "dr_grpo_loss", spy)
    cfg = grpo_torch.GRPOConfig(group_size=4, max_new=6, ppo_epochs=2, kl_beta=0.0, temperature=1.0, filter_zero_var=False)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    rewards = iter([1.0, 0.0, 0.5, 0.2])
    grpo_torch.grpo_step_torch(model, None, opt, [[1, 2, 3]], lambda *_a: next(rewards), cfg, context=64, pad_id=0)
    assert seen[0] == 0.0 and seen[1] > 0.0


def test_a_grpo_receipt_must_show_the_charters_updates() -> None:
    spec = {"rl": {"mode": "grpo", "ppo_epochs": 2}}
    assert R._rl_problems({"rl": {"ppo_epochs": 2}}, spec) == []
    assert R._rl_problems({"rl": {"ppo_epochs": 1}}, spec)


def test_dr_grpo_is_imported_with_two_updates() -> None:
    from nothingup.viable import charter_stages

    base = {"seed": 42, "data": {"passes": 1}, "model": {"family": "gpt", "preset": "9m", "context": 64},
            "optim": {"name": "adamw", "lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.1, "batch_tokens": 128},
            "eval": {"every_steps": 10, "evaluators": []}, "checkpoint": {"every_steps": 10}}  # fmt: skip
    raw = {"stages": [{**base, "name": "pairs", "rl": {"mode": "simpo"}}, {**base, "name": "drills", "rl": {"mode": "grpo"}}]}
    pairs, drills = charter_stages._stage_specs(raw, size="100m", version=3)
    assert drills["rl"]["ppo_epochs"] == 2 and drills["_two_updates"] and "ppo_epochs" not in pairs["rl"]


def test_a_launch_carries_the_hardware_without_changing_the_recipe(monkeypatch) -> None:
    from nothingup.viable import charter_render, charter_stages

    row = {"launch_id": LAUNCH_ID, "stage": 1, "spec": {"name": "n", "optim": {"name": "adamw"}, "chartered": {"launch_id": LAUNCH_ID, "stage": 1}}}
    monkeypatch.setattr(charter_stages, "create_launch_row", lambda *_a: json.loads(json.dumps(row)))
    monkeypatch.setattr(charter_stages, "launch_row", lambda _id: row)
    written: list[dict] = []
    monkeypatch.setattr(charter_render, "write", lambda spec, **_k: (written.append(spec), (None, True))[1])
    charter_stages.launch("100m", 1, 1, gpu="RTX 5090", cards=1)
    assert (written[0]["gpu"], written[0]["cards"]) == ("RTX 5090", 1) and "gpu" not in row["spec"]
    assert charter_stages.verify_launch_spec(written[0]) == []
    assert charter_stages.allowed_machine_differences(written[0]) == ["gpu", "cards"]


def test_the_locked_stages_are_corrected_at_import() -> None:
    from nothingup.viable import charter_stages

    def stage(name, **extra):
        return {"name": name, "optim": {"batch_tokens": 262144, "warmup_steps": 0}, "model": {},
                "checkpoint": {"keep_every": 38000}, "eval": {"evaluators": ["arc_easy", "bfcl"]}, **extra}  # fmt: skip

    stages = [stage("s1"), stage("s1-50b-validation-gate"), stage("s2"),
              stage("pairs", rl={"mode": "simpo", "prompts_per_step": 32, "steps": 450}),
              stage("drills", rl={"mode": "grpo", "prompts_per_step": 16})]  # fmt: skip
    said = charter_stages.apply_decisions(stages)
    one, gate, two, pairs, drills = stages
    assert one["optim"]["warmup_steps"] == 2000 and one["model"]["doc_mask"] and gate["model"] == {}
    assert gate["_parent"] == "s1@190000" and two["_parent"] == "s1" and pairs["_parent"] == "s2"
    assert all(s["eval"]["evaluators"] == ["arc_ai2", "bfcl"] for s in stages)
    assert pairs["rl"]["steps"] == 469 and pairs["rl"]["max_sequence_tokens"] == 1152
    assert drills["rl"]["max_think_tokens"] == 90 and len(drills["rl"]["prompts_sha256"]) == 64
    assert said


def test_a_kept_checkpoint_is_written_whatever_the_cadence() -> None:
    spec = {"checkpoint": {"every_steps": 7000, "keep_every": 38000}}
    assert train_common.checkpoint_due(spec, 190000, 300000)
    assert not train_common.checkpoint_due(spec, 190001, 300000)


def test_every_drill_is_seen_once_before_any_repeats() -> None:
    from nothingup.kernel import grpo_torch

    queue = grpo_torch.DifficultyPromptQueue([{}] * 10, seed=1)
    assert sorted(i for step in range(3) for i in queue.next_indices(step, 4))[:10] == [0, 0, 1, 1, 2, 3, 4, 5, 6, 7]
    assert {i for step in range(3) for i in queue.next_indices(step, 4)} == set(range(10))


def test_a_simpo_pair_is_never_filled_in_or_cut(box) -> None:
    from nothingup.kernel import rl_runner

    with pytest.raises(ValueError, match="missing"):
        rl_runner._simpo_pairs([{"prompt": "p", "chosen": "c"}], 0, 1)
    box.prep.tokeniser = _Chars()
    spec = _rl_spec(box)
    spec["rl"].update(max_sequence_tokens=16, prompts_path=str(box.path / "pairs.jsonl"), prompts_per_step=1)
    spec["chartered"] = {"size": "100m", "version": 3, "stage": 1, "arm": "base", "seed": 42, "launch_id": "e" * 40}
    (box.path / "pairs.jsonl").write_text(json.dumps({"prompt": "p" * 40, "chosen": "yes", "rejected": "no"}))
    with pytest.raises(ValueError, match="none is cut"):
        train_torch.train(spec, box.prep, rec=box.rec)


def test_related_rows_includes_sailing_parent_when_step_is_in_cloud_store(tmp_path, monkeypatch) -> None:
    from nothingup.kernel import object_store
    from nothingup.viable.s2_coordination import charter as s2

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    bucket = tmp_path / "bucket"
    parent_rid = "2" * 40
    ck = bucket / "checkpoints" / parent_rid / "step-38000"
    ck.mkdir(parents=True)
    (ck / "state.json").write_text(json.dumps({"step": 38000}))
    (ck / "model.safetensors").write_bytes(b"m")
    (ck / "ema.safetensors").write_bytes(b"e")
    (ck / object_store.COMPLETE_MARKER).write_text(json.dumps({"step": 38000, "files": {}}))
    monkeypatch.setenv("NOTHINGUP_OBJECT_STORE", f"file://{bucket}")

    class _Rec:
        def get_run(self, rid):
            return {"run_id": parent_rid, "name": "100m@c5-s1-base-s44", "status": "sailing"} if rid == parent_rid else None

        def get_run_by_name(self, *_a, **_k):
            return None

        def query(self, *_a, **_k):
            return []

    spec = {"seeded_from": {"run": parent_rid, "step": 38000, "use_ema": True}}
    rows = s2.related_rows(spec, rec=_Rec())
    assert [r["run_id"] for r in rows] == [parent_rid]


def test_maybe_pull_seed_cloud_checkpoint_fetches_ema_from_bucket(tmp_path, monkeypatch) -> None:
    from nothingup.kernel import object_store, seed_parent
    from nothingup.kernel.step_torch import _maybe_pull_seed_cloud_checkpoint

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    bucket = tmp_path / "bucket"
    parent_rid = "3" * 40
    src = tmp_path / "src_ckpt" / "step-38000"
    src.mkdir(parents=True)
    (src / "state.json").write_text(json.dumps({"step": 38000, "tokens_seen": 1000, "wall_seconds": 1.0}))
    (src / "model.safetensors").write_bytes(b"model-bytes" * 4)
    (src / "optimizer.safetensors").write_bytes(b"opt-bytes" * 4)
    (src / "ema.safetensors").write_bytes(b"ema-bytes" * 4)
    store = object_store.LocalObjectStore(f"file://{bucket}")
    up = object_store.AsyncCheckpointUploader(store, parent_rid, log=lambda *_: None, sleep=lambda _s: None)
    up.enqueue(src)
    assert up.flush(timeout=20)
    up.close()

    class _Rec:
        def get_run(self, rid):
            return {"run_id": parent_rid, "name": "100m@c5-s1-base-s44", "status": "sailing"} if rid == parent_rid else None

    monkeypatch.setattr(train_common, "reader", lambda: _Rec())
    seed = {"run": parent_rid, "step": 38000, "use_ema": True}
    got = _maybe_pull_seed_cloud_checkpoint(seed, store, lambda *_a: None)
    assert got is not None
    assert (got / "ema.safetensors").read_bytes() == b"ema-bytes" * 4
    assert seed_parent.seed_rows(seed, "seeded_from", rec=_Rec())["run_id"] == parent_rid
