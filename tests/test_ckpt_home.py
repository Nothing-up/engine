"""The bucket as the copy of record (16 December audit, finding 5): no checkpoint crosses Vast's line while the bucket has
it, the ship is released first and home fetches what it reads afterwards, a re-plan starts from the bucket's newest
committed step, and old steps leave the bucket only when a spec asks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.kernel import object_store as O
from nothingup.kernel import train_common as T
from nothingup.viable.s1_operations import ckpt_home

RID = "r" * 40


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "home"))
    monkeypatch.delenv("NOTHINGUP_OBJECT_STORE", raising=False)
    O._UNCONFIRMED.clear()
    return tmp_path


@pytest.fixture
def store(home):
    return O.LocalObjectStore(f"file://{home / 'bucket'}")


def write_ckpt(root: Path, step: int, **state) -> Path:
    d = root / f"step-{step}"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(f"w{step}".encode() * 20)
    (d / "optimizer.safetensors").write_bytes(f"o{step}".encode() * 20)
    (d / "state.json").write_text(json.dumps({"step": step, **state}))
    return d


def commit(store, root: Path, step: int, keep_last=None, keep_every=0, **state) -> O.AsyncCheckpointUploader:
    d = write_ckpt(root, step, **state)
    up = O.AsyncCheckpointUploader(store, RID, log=lambda *_: None, sleep=lambda s: None, keep_last=keep_last, keep_every=keep_every)
    up.enqueue(d)
    assert up.flush(timeout=20)
    up.close()
    return up


# ------------------------------------------------------------------ when the rsync can be skipped


def need(store, plan, mid_run):
    return ckpt_home.rsync_needed(object(), RID, mid_run=mid_run, store=store, plan=plan)


def test_without_a_store_the_old_pull_stands(home):
    assert ckpt_home.rsync_needed(object(), RID, mid_run=False, store=None, plan=([], "step-5"))[0] is True


def test_if_the_box_cannot_be_asked_the_old_pull_stands(store):
    assert need(store, None, mid_run=False)[0] is True and need(store, None, mid_run=True)[0] is True


def test_at_the_end_nothing_is_pulled_when_the_bucket_holds_the_newest_step(store, home):
    commit(store, home / "src", 100)
    commit(store, home / "src", 200)
    skip, why = need(store, ([], "step-200"), mid_run=False)[0], need(store, ([], "step-200"), mid_run=False)[1]
    assert skip is False and "step-200" in why


def test_at_the_end_a_step_only_the_box_has_is_pulled(store, home):
    commit(store, home / "src", 100)
    got, why = need(store, ([], "step-200"), mid_run=False)
    assert got is True and "200" in why


def test_at_the_end_every_plateau_must_be_committed_too(store, home):
    commit(store, home / "src", 200)
    got, why = need(store, (["step-100"], "step-200"), mid_run=False)
    assert got is True and "100" in why
    commit(store, home / "src", 100)
    assert need(store, (["step-100"], "step-200"), mid_run=False)[0] is False


def test_a_half_uploaded_step_does_not_count(store, home):
    p = store._path(f"checkpoints/{RID}/step-300/state.json")
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    assert need(store, ([], "step-300"), mid_run=False)[0] is True


def test_mid_run_nothing_is_pulled_while_the_bucket_has_a_committed_step(store, home):
    commit(store, home / "src", 100)
    got, why = need(store, ([], "step-250"), mid_run=True)  # step-250 is still uploading: step-100 is the insurance
    assert got is False and "step-100" in why


def test_mid_run_the_pull_stays_as_insurance_when_the_bucket_has_nothing(store):
    got, why = need(store, ([], "step-100"), mid_run=True)
    assert got is True and "none committed" in why


def test_mid_run_with_no_checkpoint_yet_there_is_nothing_to_pull(store):
    assert need(store, ([], None), mid_run=True)[0] is False


# ------------------------------------------------------------------ what comes down after the release


def test_home_fetches_the_newest_step_and_the_plateaus_only(store, home):
    src = home / "src"
    commit(store, src, 100, plateau=True)
    commit(store, src, 200)
    commit(store, src, 300)
    root = home / "dst" / RID
    got = ckpt_home.fetch_home(RID, store=store, root=root, log=lambda *_: None)
    assert sorted(d.name for d in got) == ["step-100", "step-300"]  # not step-200: nothing reads it
    assert (root / "step-300" / "optimizer.safetensors").is_file()  # the whole step, so a resume can use it
    assert O.verify_checkpoint_dir(root / "step-300", None) is None


def test_a_step_already_home_is_not_fetched_again(store, home):
    commit(store, home / "src", 300)
    root = home / "dst" / RID
    ckpt_home.fetch_home(RID, store=store, root=root, log=lambda *_: None)
    assert ckpt_home.fetch_home(RID, store=store, root=root, log=lambda *_: None) == []


def test_a_fetch_that_fails_is_said_and_never_raises(store, home):
    commit(store, home / "src", 300)
    store._path(f"checkpoints/{RID}/step-300/model.safetensors").write_bytes(b"short")
    said: list[str] = []
    assert ckpt_home.fetch_home(RID, store=store, root=home / "dst" / RID, log=said.append) == []
    assert any("skipped" in m or "no cloud checkpoint" in m for m in said)


def test_cloud_headless_mode_skips_local_fetch_home(store, home, monkeypatch):
    commit(store, home / "src", 300)
    monkeypatch.setenv("THORP_MODE", "internet")
    said: list[str] = []
    got = ckpt_home.fetch_home(RID, store=store, root=home / "dst" / RID, log=said.append)
    assert got == []
    assert not (home / "dst" / RID).exists()
    assert any("ephemeral disk" in m for m in said)


def test_with_no_store_nothing_is_fetched(home):
    assert ckpt_home.fetch_home(RID, store=None, root=home / "dst") == []


def test_an_empty_bucket_fetches_nothing(store, home):
    assert ckpt_home.fetch_home(RID, store=store, root=home / "dst", log=lambda *_: None) == []


# ------------------------------------------------------------------ where a re-plan starts


def test_a_replan_after_a_restart_starts_from_the_bucket(store, home):
    commit(store, home / "src", 4000)
    assert T.latest_checkpoint(RID) is None  # the coordinator's disk was wiped
    assert ckpt_home.home_step(RID, store=store) == 4000


def test_a_newer_local_checkpoint_wins(store, home):
    commit(store, home / "src", 4000)
    write_ckpt(T.checkpoint_root(RID), 5000)
    assert ckpt_home.home_step(RID, store=store) == 5000


def test_with_no_store_and_no_checkpoint_it_is_step_zero(home):
    assert ckpt_home.home_step(RID, store=None) == 0


def test_a_bucket_that_cannot_be_listed_falls_back_to_the_local_step(home):
    class Down:
        def list_prefix(self, prefix):
            raise ConnectionError("down")

    write_ckpt(T.checkpoint_root(RID), 700)
    assert ckpt_home.home_step(RID, store=Down()) == 700


# ------------------------------------------------------------------ the bring-home itself


class FakeBox:
    def __init__(self):
        self.gets: list[str] = []
        self.get_kw: list[tuple[str, dict]] = []

    def sh(self, cmd, **kw):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def get(self, src, dst, **kw):
        self.gets.append(src)
        self.get_kw.append((src, kw))
        return False


@pytest.mark.parametrize("need_rsync", [True, False])
def test_bring_home_pulls_checkpoints_only_when_the_bucket_cannot_stand_in(home, monkeypatch, need_rsync):
    from nothingup.viable.s1_operations import charter_poll as cp

    pulled = []
    monkeypatch.setattr(cp, "pull_checkpoints", lambda box, rid, dst, mid_run=False: pulled.append((rid, mid_run)))
    monkeypatch.setattr(ckpt_home, "rsync_needed", lambda box, rid, mid_run: (need_rsync, "because"))
    said: list[str] = []
    box = FakeBox()
    box._say = said.append
    rec = SimpleNamespace()
    cp.bring_home(box, RID, 0, rec, {"instance": 1, "dph": 1.0}, "abc", mid_run=False)
    assert bool(pulled) is need_rsync
    assert any("stay in the bucket" in m for m in said) is (not need_rsync)
    # the logs and the ledger still come home either way
    assert any(g.endswith(f"{RID}.log") for g in box.gets) and any("ledger" in g for g in box.gets)
    # and with the steps left in the bucket, what is not a step (the deferred evaluators' eval-<step> snapshots, the compile
    # cache) is still pulled: the bucket never held it
    non_step = [kw for src, kw in box.get_kw if src == f"data/checkpoints/{RID}/" and kw.get("exclude") == ("step-*", "*.tmp")]
    assert bool(non_step) is (not need_rsync)


# ------------------------------------------------------------------ pruning the bucket (opt-in)


def steps_in(store) -> list[int]:
    return O.committed_steps(store, RID)


def test_nothing_is_deleted_from_the_bucket_unless_the_spec_asks(store, home):
    for n in (100, 200, 300, 400):
        commit(store, home / "src", n)
    assert steps_in(store) == [100, 200, 300, 400]


def test_cloud_keep_last_keeps_the_newest_few(store, home):
    for n in (100, 200, 300, 400):
        commit(store, home / "src", n, keep_last=2)
    assert steps_in(store) == [300, 400]
    assert not list(store._path(f"checkpoints/{RID}/step-100").glob("*")) if store._path(f"checkpoints/{RID}/step-100").exists() else True


def test_plateaus_and_milestones_stay_in_the_bucket(store, home):
    commit(store, home / "src", 100, keep_last=1, keep_every=250, plateau=True)
    for n in (200, 250, 300, 400):
        commit(store, home / "src", n, keep_last=1, keep_every=250)
    assert steps_in(store) == [100, 250, 400]  # the plateau, the multiple of 250, and the newest


def test_a_step_still_uploading_is_never_pruned(store, home):
    commit(store, home / "src", 100)
    O._UNCONFIRMED.setdefault(RID, {})["step-150"] = home / "src" / "step-150"
    commit(store, home / "src", 200, keep_last=1)
    assert 100 not in steps_in(store) and 200 in steps_in(store)
    # step-150 was never committed, so there is nothing of it to prune; it stays unconfirmed for its own upload
    assert O.unconfirmed_steps(RID) == {150}


def test_a_step_is_uncommitted_before_its_files_go(store, home):
    """A half-deleted step must never look committed: its marker goes first."""
    commit(store, home / "src", 100)
    order: list[str] = []
    real = store.delete_keys
    store.delete_keys = lambda keys: (order.extend(k.rsplit("/", 1)[-1] for k in keys), real(keys))[1]  # type: ignore[method-assign]
    O.delete_step(store, RID, 100)
    assert order[0] == O.COMPLETE_MARKER and set(order[1:]) == {"model.safetensors", "optimizer.safetensors", "state.json"}


def test_pull_checkpoint_can_ask_for_one_step(store, home):
    commit(store, home / "src", 100)
    commit(store, home / "src", 200)
    root = home / "dst"
    assert O.pull_checkpoint(store, RID, root, log=lambda *_: None, step=100).name == "step-100"
    assert O.pull_checkpoint(store, RID, root, log=lambda *_: None, step=999) is None
    assert O.pull_checkpoint(store, RID, root, log=lambda *_: None).name == "step-200"


# ------------------------------------------------------------------ the review's findings (PR #1)


def test_a_box_with_only_an_unfinished_checkpoint_has_nothing_to_pull(store):
    """C10: a lone `step-100.tmp` made `need` empty and `max(need)` raised, aborting the log and ledger pull."""
    got, why = need(store, ([], "step-100.tmp"), mid_run=False)
    assert got is False and "no finished checkpoint" in why


def test_the_boxs_plan_names_phase_boundaries_as_well_as_plateaus(tmp_path):
    import shlex
    import subprocess
    import sys

    from nothingup.viable.s1_operations import charter_poll as cp

    root = tmp_path / "data" / "checkpoints" / RID
    for name, state in (("step-100", {"plateau": True}), ("step-200", {"phase_boundary": True}), ("step-300", {}), ("step-400.tmp", {})):
        (root / name).mkdir(parents=True)
        (root / name / "state.json").write_text(json.dumps(state))
    seen = {}

    class B:
        def sh(self, cmd, **kw):
            inner = shlex.split(cmd.split(" -c ", 1)[1])[0]
            seen["out"] = subprocess.run([sys.executable, "-c", inner], cwd=tmp_path, capture_output=True, text=True)
            return seen["out"]

    plateau, latest = cp._remote_checkpoint_plan(B(), RID)
    assert sorted(plateau) == ["step-100", "step-200"] and latest == "step-300"


def test_steps_not_yet_scored_come_home_with_the_voyage(store, home, monkeypatch):
    for n in (100, 200, 300):
        commit(store, home / "src", n)
    monkeypatch.setattr(ckpt_home, "unscored", lambda rid: {200})
    got = ckpt_home.fetch_home(RID, store=store, root=home / "dst" / RID, log=lambda *_: None)
    assert sorted(d.name for d in got) == ["step-200", "step-300"]  # the newest, and the one `thorp score` still has to read


def test_the_voyages_own_stale_checkpoint_is_not_carried_when_the_bucket_has_a_newer_one(home, monkeypatch):
    from nothingup.viable.s1_operations import charter_poll as cp

    write_ckpt(T.checkpoint_root(RID), 1000)
    spec = {"model": {"preset": "x"}}
    monkeypatch.setattr(ckpt_home, "home_step", lambda rid, store=None: 1000)
    assert any("step-1000" in f for f in cp.checkpoints_carried(RID, spec, SimpleNamespace()))
    monkeypatch.setattr(ckpt_home, "home_step", lambda rid, store=None: 5000)  # the bucket moved on while the box trained
    assert not any(f"{RID}/step-1000" in f for f in cp.checkpoints_carried(RID, spec, SimpleNamespace()))
