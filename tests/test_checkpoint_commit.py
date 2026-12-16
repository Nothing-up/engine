"""Committed checkpoints (16 December audit, finding 2): a step in the bucket counts only once `_COMPLETE` is written
after every file; resume takes the newest committed step, verifies it, and falls back one step at a time."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nothingup.kernel import object_store as O
from nothingup.kernel import train_common as T
from nothingup.kernel.step_torch import _maybe_pull_cloud_checkpoint

RID = "r" * 40


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "home"))
    O._UNCONFIRMED.clear()
    return tmp_path


@pytest.fixture
def store(home):
    return O.LocalObjectStore(f"file://{home / 'bucket'}")


def write_ckpt(root: Path, step: int, *, model=True, optimizer=True, payload: bytes | None = None) -> Path:
    d = root / f"step-{step}"
    d.mkdir(parents=True)
    blob = payload if payload is not None else f"weights-{step}".encode() * 50
    if model:
        (d / "model.safetensors").write_bytes(blob)
    if optimizer:
        (d / "optimizer.safetensors").write_bytes(blob[::-1])
    (d / "state.json").write_text(json.dumps({"step": step}))
    return d


def commit(store, root: Path, step: int, **kw) -> Path:
    d = write_ckpt(root, step, **kw)
    up = O.AsyncCheckpointUploader(store, RID, log=lambda *_: None, sleep=lambda s: None)
    up.enqueue(d)
    assert up.flush(timeout=20)
    up.close()
    return d


def put_raw(store, step: int, files: dict[str, bytes]) -> None:
    """Files placed straight in the bucket, as an interrupted or pre-marker upload leaves them."""
    for name, data in files.items():
        p = store._path(f"checkpoints/{RID}/step-{step}/{name}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def pull(store):
    return _maybe_pull_cloud_checkpoint(RID, store, log=lambda *_: None)


# ------------------------------------------------------------------ resume


def test_half_uploaded_newest_step_is_skipped(home, store):
    """The audit's reproduction: step-200 has only state.json and the model; resume must use step-100."""
    commit(store, home / "src", 100)
    put_raw(store, 200, {"state.json": b'{"step": 200}', "model.safetensors": b"x" * 10})
    got = pull(store)
    assert got is not None and got.name == "step-100"
    assert T.latest_checkpoint(RID).name == "step-100"


def test_committed_step_with_a_truncated_file_falls_back(home, store):
    commit(store, home / "src", 100)
    commit(store, home / "src", 200)
    f = store._path(f"checkpoints/{RID}/step-200/model.safetensors")
    f.write_bytes(f.read_bytes()[:-5])  # the bucket lost the tail of a file after the commit
    assert pull(store).name == "step-100"


def test_committed_step_with_a_flipped_byte_falls_back(home, store):
    commit(store, home / "src", 100)
    commit(store, home / "src", 200)
    f = store._path(f"checkpoints/{RID}/step-200/optimizer.safetensors")
    raw = bytearray(f.read_bytes())
    raw[0] ^= 0xFF  # same size, different content: only the sha256 sees it
    f.write_bytes(bytes(raw))
    assert pull(store).name == "step-100"


def test_failed_pull_leaves_no_partial_directory(home, store):
    commit(store, home / "src", 100)
    f = store._path(f"checkpoints/{RID}/step-100/model.safetensors")
    f.write_bytes(b"short")
    assert pull(store) is None
    root = T.checkpoint_root(RID)
    assert T.latest_checkpoint(RID) is None
    assert not list(root.glob("*step-100*")) if root.exists() else True


def test_checkpoints_written_before_commits_still_resume(home, store):
    full = {"state.json": b"{}", "model.safetensors": b"m" * 8, "optimizer.safetensors": b"o" * 8}
    put_raw(store, 100, full)
    put_raw(store, 200, {"state.json": b"{}", "model.safetensors": b"m"})  # half: no optimizer
    put_raw(store, 300, full)
    assert pull(store).name == "step-300"


def test_legacy_half_upload_is_skipped_to_an_older_legacy_step(home, store):
    full = {"state.json": b"{}", "model.safetensors": b"m" * 8, "optimizer.safetensors": b"o" * 8}
    put_raw(store, 100, full)
    put_raw(store, 200, {"state.json": b"{}", "model.safetensors": b"m"})
    assert pull(store).name == "step-100"


def test_committed_step_beats_a_newer_unmarked_one(home, store):
    commit(store, home / "src", 100)
    put_raw(store, 200, {"state.json": b"{}", "model.safetensors": b"m", "optimizer.safetensors": b"o"})
    assert [c for c in O.resume_candidates(store, RID)] == [(100, True)]
    assert pull(store).name == "step-100"


def test_nothing_in_the_bucket_resumes_nothing(home, store):
    assert pull(store) is None


# ------------------------------------------------------------------ upload


class Recording(O.LocalObjectStore):
    def __init__(self, uri):
        super().__init__(uri)
        self.calls: list[str] = []
        self.fail_uploads = 0

    def upload_file(self, local, key):
        self.calls.append(key.rsplit("/", 1)[-1])
        if self.fail_uploads > 0:
            self.fail_uploads -= 1
            raise OSError("the line dropped")
        super().upload_file(local, key)


@pytest.fixture
def rec(home):
    return Recording(f"file://{home / 'bucket'}")


def test_marker_is_written_after_every_other_file(home, rec):
    commit(rec, home / "src", 100)
    assert rec.calls[-1] == O.COMPLETE_MARKER
    assert O.COMPLETE_MARKER not in rec.calls[:-1]
    manifest = O.read_manifest(rec, RID, 100)
    assert set(manifest["files"]) == {"model.safetensors", "optimizer.safetensors", "state.json"}
    assert manifest["step"] == 100


def test_upload_is_retried_after_a_dropped_line(home, rec):
    rec.fail_uploads = 2
    commit(rec, home / "src", 100)
    assert pull(rec).name == "step-100"


def test_upload_that_never_works_is_not_marked_and_stays_unpruned(home, rec, monkeypatch):
    rec.fail_uploads = 10_000
    root = T.checkpoint_root(RID)
    for step in (100, 200, 300):
        write_ckpt(root, step)
    msgs: list[str] = []
    up = O.AsyncCheckpointUploader(rec, RID, log=msgs.append, sleep=lambda s: None)
    up.enqueue(root / "step-100")
    assert up.flush(timeout=20) is False
    assert not rec._path(f"checkpoints/{RID}/step-100/{O.COMPLETE_MARKER}").exists()
    assert O.unconfirmed_steps(RID) == {100}
    assert any("not committed" in m for m in msgs)
    # retention keeps step-100 (the only copy) although only the newest 1 is asked for
    monkeypatch.setattr(T, "pinned_steps", lambda *a, **k: set())
    monkeypatch.setattr(T, "unscored_steps", lambda *a, **k: set())
    doomed = {d.name for d in T.prune_checkpoints(RID, 1, 0, apply=False, look=object())}
    assert doomed == {"step-200"}
    up.close()


def test_a_failed_checkpoint_is_sent_again_with_the_next_one(home, rec):
    rec.fail_uploads = 10_000
    root = T.checkpoint_root(RID)
    for step in (100, 200):
        write_ckpt(root, step)
    up = O.AsyncCheckpointUploader(rec, RID, log=lambda *_: None, sleep=lambda s: None)
    up.enqueue(root / "step-100")
    assert up.flush(timeout=20) is False
    rec.fail_uploads = 0
    up.enqueue(root / "step-200")
    assert up.flush(timeout=20) is True  # flush no longer ends the worker, and 100 went again
    assert up.committed == ["step-200", "step-100"] or set(up.committed) == {"step-100", "step-200"}
    assert O.unconfirmed_steps(RID) == set()
    up.close()


def test_old_marker_is_removed_before_the_files_are_replaced(home, rec):
    """A marker left by an earlier voyage over the same step must not call half-sent files complete."""
    commit(rec, home / "src", 100)
    marker = rec._path(f"checkpoints/{RID}/step-100/{O.COMPLETE_MARKER}")
    assert marker.exists()
    d = T.checkpoint_root(RID) / "step-100"
    write_ckpt(T.checkpoint_root(RID), 100, payload=b"different weights" * 40)
    rec.fail_uploads = 10_000
    up = O.AsyncCheckpointUploader(rec, RID, log=lambda *_: None, sleep=lambda s: None)
    up.enqueue(d)
    assert up.flush(timeout=20) is False
    assert not marker.exists()
    up.close()


def test_flush_waits_longer_for_bigger_checkpoints(home, store, monkeypatch):
    up = O.AsyncCheckpointUploader(store, RID, log=lambda *_: None)
    monkeypatch.setattr(up, "pending_bytes", lambda: 0)
    assert up.flush_timeout() == 300.0
    monkeypatch.setattr(up, "pending_bytes", lambda: int(6e9))  # a 6 GB checkpoint at 10 MB/s, doubled, and a minute
    assert up.flush_timeout() == pytest.approx(2 * 6e9 / 10e6 + 60)
    up.close()
