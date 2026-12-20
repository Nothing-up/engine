"""Unit tests for checkpoint cargo cloud-skipping, exact seed step matching, and zstd level."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import nothingup.corpus  # noqa: F401 - register kernel hooks
import nothingup.eval  # noqa: F401
import nothingup.viable  # noqa: F401
from nothingup.kernel import object_store, paths
from nothingup.viable.s1_operations import cargo, charter_poll, ckpt_home
from nothingup.viable.s2_coordination import charter as s2

RID = "c" * 40
PARENT_RID = "p" * 40


class _FakeCloudStore:
    def __init__(self, committed: dict[str, list[int]], keys: set[str]):
        self.uri = "az://thorp-runs"
        self._committed = committed
        self._keys = keys

    def exists(self, key: str) -> bool:
        return key.lstrip("/") in self._keys


def _write_local_ckpt(rid: str, step: int, *, ema: bool = True) -> Path:
    d = paths.checkpoints_dir() / rid / f"step-{step}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"m")
    (d / "optimizer.safetensors").write_bytes(b"o")
    if ema:
        (d / "ema.safetensors").write_bytes(b"e")
    return d


def test_data_cargo_skips_own_checkpoint_when_committed_in_cloud(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    _write_local_ckpt(RID, 500)
    spec = {
        "data": {"megashards": "az://thorp-shards/megashards/pack", "passes": 1},
        "eval": {"evaluators": []},
    }
    monkeypatch.setattr(s2, "related_rows", lambda sp, rec: [])

    # Without cloud store -> local checkpoint IS carried
    monkeypatch.setattr(ckpt_home, "_store", lambda: None)
    assert any(f"{RID}/step-500/" in f for f in cargo.data_cargo(spec, None, RID, SimpleNamespace()))

    # With cloud store lacking step-500 -> local checkpoint IS still carried
    store_missing = _FakeCloudStore({RID: []}, set())
    monkeypatch.setattr(ckpt_home, "_store", lambda: store_missing)
    monkeypatch.setattr(object_store, "committed_steps", lambda st, r: list(st._committed.get(r, [])))
    assert any(f"{RID}/step-500/" in f for f in cargo.data_cargo(spec, None, RID, SimpleNamespace()))

    # With cloud store holding committed step-500 -> skipped from cargo!
    store_has = _FakeCloudStore({RID: [500]}, {f"checkpoints/{RID}/step-500/model.safetensors"})
    monkeypatch.setattr(ckpt_home, "_store", lambda: store_has)
    assert cargo.data_cargo(spec, None, RID, SimpleNamespace()) == []


def test_seeded_from_explicit_step_never_falls_back_to_latest_local_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    # Coordinator disk has step-9044 (latest), NOT step-7600 (which lives in Azure Blob Storage)
    _write_local_ckpt(PARENT_RID, 9044, ema=True)
    spec = {
        "data": {"megashards": "az://thorp-shards/megashards/pack", "passes": 1},
        "seeded_from": {"run": PARENT_RID, "step": 7600, "use_ema": True},
        "eval": {"evaluators": []},
    }
    monkeypatch.setattr(s2, "related_rows", lambda sp, rec: [{"run_id": PARENT_RID, "name": "parent"}])

    # Even with NO cloud store configured, must NOT fall back to packing step-9044
    monkeypatch.setattr(ckpt_home, "_store", lambda: None)
    assert charter_poll.checkpoints_carried(RID, spec, SimpleNamespace()) == []
    assert cargo.data_cargo(spec, None, RID, SimpleNamespace()) == []

    # With cloud store holding step-7600 (and still step-9044 locally), still must NOT pack step-9044
    store = _FakeCloudStore(
        {PARENT_RID: [7600, 9044]},
        {f"checkpoints/{PARENT_RID}/step-7600/ema.safetensors"},
    )
    monkeypatch.setattr(ckpt_home, "_store", lambda: store)
    monkeypatch.setattr(object_store, "committed_steps", lambda st, r: list(st._committed.get(r, [])))
    assert cargo.data_cargo(spec, None, RID, SimpleNamespace()) == []

    # When exact step-7600 IS on local disk and cloud already has step-7600 + ema.safetensors -> skipped!
    _write_local_ckpt(PARENT_RID, 7600, ema=True)
    assert cargo.data_cargo(spec, None, RID, SimpleNamespace()) == []

    # When exact step-7600 IS on local disk and cloud lacks ema.safetensors -> local step-7600 IS carried (not 9044!)
    store_no_ema = _FakeCloudStore(
        {PARENT_RID: [7600, 9044]},
        {f"checkpoints/{PARENT_RID}/step-7600/model.safetensors"},
    )
    monkeypatch.setattr(ckpt_home, "_store", lambda: store_no_ema)
    carried = cargo.data_cargo(spec, None, RID, SimpleNamespace())
    assert any(f"{PARENT_RID}/step-7600/" in f for f in carried)
    assert not any("step-9044" in f for f in carried)


def test_seeded_from_latest_skips_when_matching_latest_committed_in_cloud(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    _write_local_ckpt(PARENT_RID, 1200, ema=True)
    spec = {
        "data": {"megashards": "az://thorp-shards/megashards/pack", "passes": 1},
        "seeded_from": {"run": PARENT_RID, "use_ema": True},
        "eval": {"evaluators": []},
    }
    monkeypatch.setattr(s2, "related_rows", lambda sp, rec: [{"run_id": PARENT_RID, "name": "parent"}])
    monkeypatch.setattr(object_store, "committed_steps", lambda st, r: list(st._committed.get(r, [])))

    # Cloud holds older step-800 only -> keep carrying newer local step-1200
    monkeypatch.setattr(
        ckpt_home,
        "_store",
        lambda: _FakeCloudStore({PARENT_RID: [800]}, {f"checkpoints/{PARENT_RID}/step-800/ema.safetensors"}),
    )
    assert any(f"{PARENT_RID}/step-1200/" in f for f in cargo.data_cargo(spec, None, RID, SimpleNamespace()))

    # Cloud holds matching latest step-1200 with ema.safetensors -> skip packing!
    monkeypatch.setattr(
        ckpt_home,
        "_store",
        lambda: _FakeCloudStore({PARENT_RID: [800, 1200]}, {f"checkpoints/{PARENT_RID}/step-1200/ema.safetensors"}),
    )
    assert cargo.data_cargo(spec, None, RID, SimpleNamespace()) == []


def test_packed_uses_zstd_level_3_by_default_and_respects_env_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("NOTHINGUP_CARGO_ZSTD_LEVEL", raising=False)
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.bin").write_bytes(b"hello world" * 10)

    seen_cmds: list[list[str]] = []

    class _FakeTar:
        def __init__(self, *a, **k):
            self.stdout = SimpleNamespace(close=lambda: None)
            self.stderr = SimpleNamespace(read=lambda: b"")
            self.returncode = 0

        def wait(self):
            return 0

        def kill(self):
            pass

    def _fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"compressed")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(subprocess, "Popen", _FakeTar)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    logs: list[str] = []
    out1 = cargo.packed(root, ["a.bin"], log=logs.append)
    assert out1.exists()
    assert seen_cmds[0][:3] == ["zstd", "-3", "-T0"]
    assert any("zstd -3" in line for line in logs)

    # Env override works (and clamps invalid/extreme values cleanly)
    (root / "b.bin").write_bytes(b"more data")
    monkeypatch.setenv("NOTHINGUP_CARGO_ZSTD_LEVEL", "7")
    cargo.packed(root, ["a.bin", "b.bin"], log=logs.append)
    assert seen_cmds[1][:3] == ["zstd", "-7", "-T0"]

    assert cargo.cargo_zstd_level() == 7
    monkeypatch.setenv("NOTHINGUP_CARGO_ZSTD_LEVEL", "99")
    assert cargo.cargo_zstd_level() == 19
    monkeypatch.setenv("NOTHINGUP_CARGO_ZSTD_LEVEL", "bad")
    assert cargo.cargo_zstd_level() == 3
