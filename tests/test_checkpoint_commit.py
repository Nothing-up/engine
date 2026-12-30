"""Committed checkpoints (16 December audit, finding 2): a step in the bucket counts only once `_COMPLETE` is written
after every file; resume takes the newest committed step, verifies it, and falls back one step at a time."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nothingup.kernel import object_store as O
from nothingup.kernel import train_common as T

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
    """The resume, as the box runs it (step_torch's wrapper needs torch, which CI does not install: see the test below)."""
    return O.pull_checkpoint(store, RID, T.checkpoint_root(RID), log=lambda *_: None)


def test_the_torch_loops_wrapper_is_the_same_resume(home, store):
    pytest.importorskip("resource")  # step_torch reads the process limits: POSIX only
    pytest.importorskip("torch")
    from nothingup.kernel.step_torch import _maybe_pull_cloud_checkpoint

    commit(store, home / "src", 100)
    put_raw(store, 200, {"state.json": b"{}", "model.safetensors": b"x"})
    assert _maybe_pull_cloud_checkpoint(RID, store, log=lambda *_: None).name == "step-100"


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


# ------------------------------------------------------------------ the review's findings (PR #1)


class RawPrefix(O.LocalObjectStore):
    """A store whose listing is a raw string-prefix match, as Azure's `name_starts_with`, S3's `Prefix` and Hugging Face's are."""

    def list_prefix(self, prefix):
        every = [str(f.relative_to(self.root)).replace("\\", "/") for f in self.root.rglob("*") if f.is_file()]
        return sorted(k for k in every if k.startswith(prefix))


def test_pulling_step_100_does_not_drag_in_step_1000(home):
    """C4: `sync_down("…/step-100")` listed by raw prefix also matched `step-1000/` and `step-10000/`, and downloaded each of
    them into a stray subfolder (tens of GB on a real run)."""
    store = RawPrefix(f"file://{home / 'bucket'}")
    commit(store, home / "src", 100)
    commit(store, home / "src", 1000)
    root = home / "dst"
    got = O.pull_checkpoint(store, RID, root, log=lambda *_: None, step=100)
    assert got.name == "step-100"
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert files == ["step-100/model.safetensors", "step-100/optimizer.safetensors", "step-100/state.json"], files


def test_sync_down_takes_only_the_directory(home):
    store = RawPrefix(f"file://{home / 'bucket'}")
    for name in ("pack", "pack-extra", "packs/inner"):
        p = store._path(f"{name}/f.bin")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())
    got = store.sync_down("pack", home / "d")
    assert [p.name for p in got] == ["f.bin"] and (home / "d" / "f.bin").read_bytes() == b"pack"
    assert not (home / "d" / "-extra").exists() and not (home / "d" / "s").exists()


def test_a_legacy_step_without_its_model_is_not_resumed_from(home, store):
    """H12: `state.json` and `optimizer.safetensors` passed, and `load_master` then died on the missing weights."""
    put_raw(store, 100, {"state.json": b"{}", "model.safetensors": b"m", "optimizer.safetensors": b"o"})
    put_raw(store, 200, {"state.json": b"{}", "optimizer.safetensors": b"o"})
    assert [c for c in O.resume_candidates(store, RID)] == [(100, False)]


def test_a_local_checkpoint_older_than_the_buckets_does_not_win(home, store):
    """C5: a re-hired box is carried home's last checkpoint, which can be thousands of steps behind what the first box committed."""
    commit(store, home / "src", 5000)
    root = T.checkpoint_root(RID)
    write_ckpt(root, 1000)  # the stale copy that came aboard
    assert T.latest_checkpoint(RID).name == "step-1000"
    got = O.pull_newer_checkpoint(store, RID, root, 1000, log=lambda *_: None)
    assert got.name == "step-5000" and T.latest_checkpoint(RID).name == "step-5000"


def test_a_corrupt_newest_bucket_step_falls_back_to_the_next_newer_than_the_disk(home, store):
    """Review round 2: it tried only the newest step, so one that failed its checksum left the box on the stale local step
    though an intact, newer one was in the bucket."""
    for n in (2000, 3000):
        commit(store, home / "src", n)
    store._path(f"checkpoints/{RID}/step-3000/model.safetensors").write_bytes(b"torn")  # fails the manifest's sha256
    root = T.checkpoint_root(RID)
    write_ckpt(root, 1000)
    got = O.pull_newer_checkpoint(store, RID, root, 1000, log=lambda *_: None)
    assert got is not None and got.name == "step-2000"


def test_when_every_newer_bucket_step_is_corrupt_the_local_one_is_kept(home, store):
    for n in (2000, 3000):
        commit(store, home / "src", n)
        store._path(f"checkpoints/{RID}/step-{n}/model.safetensors").write_bytes(b"torn")
    root = T.checkpoint_root(RID)
    write_ckpt(root, 1000)
    said: list[str] = []
    assert O.pull_newer_checkpoint(store, RID, root, 1000, log=said.append) is None
    assert T.latest_checkpoint(RID).name == "step-1000" and any("resuming from it" in m for m in said)


def test_a_step_no_newer_than_the_disk_is_never_tried(home, store):
    for n in (1000, 2000):
        commit(store, home / "src", n)
    store._path(f"checkpoints/{RID}/step-2000/model.safetensors").write_bytes(b"torn")
    root = T.checkpoint_root(RID)
    write_ckpt(root, 1000)
    assert O.pull_newer_checkpoint(store, RID, root, 1000, log=lambda *_: None) is None  # step-1000 is the disk's own
    assert not (root / "step-1000" / ".pulled").exists() and [p.name for p in root.iterdir()] == ["step-1000"]


def test_a_local_checkpoint_as_new_as_the_bucket_is_kept(home, store):
    commit(store, home / "src", 1000)
    root = T.checkpoint_root(RID)
    write_ckpt(root, 1000)
    assert O.pull_newer_checkpoint(store, RID, root, 1000, log=lambda *_: None) is None
    assert O.pull_newer_checkpoint(store, RID, root, 2000, log=lambda *_: None) is None  # local is newer
    assert O.pull_newer_checkpoint(O.LocalObjectStore(f"file://{home / 'empty'}"), RID, root, 1000, log=lambda *_: None) is None


def test_an_unreadable_bucket_leaves_the_local_checkpoint_alone(home):
    class Down:
        uri = "x"

        def list_prefix(self, p):
            raise ConnectionError("down")

    assert O.pull_newer_checkpoint(Down(), RID, T.checkpoint_root(RID), 1000, log=lambda *_: None) is None


class FakeS3Client:
    def __init__(self):
        self.calls, self.fail = [], None

    def delete_objects(self, Bucket, Delete):  # noqa: N803 - boto3's own argument names
        self.calls.append((Bucket, [o["Key"] for o in Delete["Objects"]], Delete.get("Quiet")))
        return {"Errors": [self.fail]} if self.fail else {}


def s3_store(client):
    st = O.S3ObjectStore("s3://bkt/pfx")
    st._client = lambda: client  # type: ignore[method-assign]
    return st


def test_s3_deletes_in_batches_of_a_thousand():
    """C9: `S3ObjectStore` inherited `delete_keys` that raised NotImplementedError: the store check, a stale marker's removal
    and `cloud_keep_last` all failed on s3:// and R2."""
    c = FakeS3Client()
    s3_store(c).delete_keys([f"checkpoints/r/step-{i}/state.json" for i in range(2500)])
    assert [len(call[1]) for call in c.calls] == [1000, 1000, 500]
    assert c.calls[0][0] == "bkt" and c.calls[0][1][0] == "pfx/checkpoints/r/step-0/state.json" and c.calls[0][2] is True


def test_s3_delete_of_nothing_makes_no_call_and_a_missing_key_is_no_error():
    c = FakeS3Client()
    s3_store(c).delete_keys([])
    assert c.calls == []
    c.fail = {"Code": "NoSuchKey", "Message": "gone"}
    s3_store(c).delete_keys(["a"])  # already gone: what was asked for
    c.fail = {"Code": "AccessDenied", "Message": "no"}
    with pytest.raises(OSError, match="AccessDenied"):
        s3_store(c).delete_keys(["a"])


def test_async_uploader_deduplicates_concurrent_and_post_commit_enqueues(home, rec):
    """Duplicate enqueues of the same checkpoint step (e.g. async writer + trainer loop) must upload once."""
    root = T.checkpoint_root(RID)
    d = write_ckpt(root, 100)
    up = O.AsyncCheckpointUploader(rec, RID, log=lambda *_: None, sleep=lambda _s: None)
    up.enqueue(d)
    up.enqueue(d)  # duplicate while queued/in-flight
    assert up.flush(timeout=20) is True
    assert up.committed == ["step-100"]
    uploads_after_first = len(rec.calls)
    # Re-enqueuing an already-committed step on the same uploader must no-op (zero extra egress)
    up.enqueue(d)
    assert up.flush(timeout=20) is True
    assert up.committed == ["step-100"]
    assert len(rec.calls) == uploads_after_first
    up.close()


def test_trainer_skips_duplicate_upload_when_engine_handles_async_upload(tmp_path):
    """When StepEngine.handles_async_upload is True, TrainerEngine must not double-enqueue before async save finishes."""
    from nothingup.kernel.trainer import StepResult, TrainerEngine, TrainerRuntime

    enqueued: list[Path] = []

    class _Uploader:
        def enqueue(self, p: Path) -> None:
            enqueued.append(p)

        def flush(self) -> bool:
            return True

    class _Rec:
        def artifact(self, *_a, **_kw) -> None:
            pass

        def run(self, *_a, **_kw) -> None:
            pass

        def event(self, *_a, **_kw) -> None:
            pass

    class _Engine:
        def __init__(self, async_upload: bool) -> None:
            self.handles_async_upload = async_upload

        def step_item(self, _item) -> StepResult:
            return StepResult(loss=1.0, tokens=16, lr=1e-3, extras={"step": 1, "tokens_seen": 16})

        def run_eval(self, _step: int) -> dict[str, float]:
            return {}

        def save_checkpoint(self, step: int, _toks: int, _wall: float, **_kw) -> Path:
            return tmp_path / f"step-{step}"

    spec = {"checkpoint": {"every_steps": 1}, "optim": {"batch_tokens": 16}, "eval": {}}
    # Async writer owns upload -> TrainerEngine must NOT double-enqueue
    rt = TrainerRuntime(
        loader=[object()],
        rec=_Rec(),
        log=lambda _s: None,
        ckpt_uploader=_Uploader(),
        is_main=True,
    )
    TrainerEngine(
        run_id="r1",
        spec=spec,
        engine=_Engine(async_upload=True),
        total_steps=1,
        start_step=0,
        tokens_seen=0,
        wall_before=0.0,
        runtime=rt,
    ).run()
    assert enqueued == []

    # Sync writer -> TrainerEngine MUST still enqueue
    rt_sync = TrainerRuntime(
        loader=[object()],
        rec=_Rec(),
        log=lambda _s: None,
        ckpt_uploader=_Uploader(),
        is_main=True,
    )
    TrainerEngine(
        run_id="r2",
        spec=spec,
        engine=_Engine(async_upload=False),
        total_steps=1,
        start_step=0,
        tokens_seen=0,
        wall_before=0.0,
        runtime=rt_sync,
    ).run()
    assert enqueued == [tmp_path / "step-1"]
