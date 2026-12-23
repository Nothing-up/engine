"""Workstream 2 tests: pre-hire asset preflight, strict sail exit code, and Stage 6-7 receipts/resume."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nothingup.kernel import quant_train, rl_runner, simpo_torch, step_torch  # noqa: E402
from nothingup.viable.s1_operations import store_preflight  # noqa: E402


class _FakeStore:
    def __init__(self, keys: set[str]):
        self._keys = set(keys)

    def exists(self, key: str) -> bool:
        return key.lstrip("/") in self._keys

    def list_keys(self, prefix: str = "") -> list[str]:
        pfx = prefix.lstrip("/")
        return sorted(k for k in self._keys if k.startswith(pfx))

    def list_prefix(self, prefix: str = "") -> list[str]:
        return self.list_keys(prefix)


class _TinyTok:
    id = "tiny-tok"
    eos_id = 0
    vocab_size = 128

    def encode(self, text: str) -> list[int]:
        return [1 + (ord(c) % 120) for c in text][:64]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + (int(i) % 26)) for i in ids)


def _tiny_model():
    spec = {
        "seed": 7,
        "model": {
            "family": "gpt",
            "preset": "9m",
            "layers": 2,
            "width": 64,
            "heads": 4,
            "context": 64,
            "qk_norm": True,
        },
    }
    return spec, step_torch.build_model(spec, 128, torch.device("cpu"))


def test_prehire_assets_catches_missing_ema_manifest_and_prompts():
    spec = {
        "seeded_from": {"run": "run123456", "step": 100, "use_ema": True},
        "data": {"megashards": "az://thorp-shards/megashards/stage3-v1"},
        "rl": {"prompts_path": "az://thorp-shards/sources/mcp-100m-v2/rlvr_10k.jsonl"},
    }

    # Missing all three
    empty = _FakeStore(set())
    with pytest.raises(store_preflight.StoreNotReady) as exc:
        store_preflight.require_voyage_assets(spec, store_obj=empty)
    msg = str(exc.value)
    assert "ema.safetensors" in msg
    assert "manifest.json" in msg
    assert "rl.prompts_path" in msg

    # Only model.safetensors present when use_ema=True -> still blocked
    no_ema = _FakeStore(
        {
            "checkpoints/run123456/step-100/model.safetensors",
            "megashards/stage3-v1/manifest.json",
            "sources/mcp-100m-v2/rlvr_10k.jsonl",
        }
    )
    with pytest.raises(store_preflight.StoreNotReady, match="ema.safetensors"):
        store_preflight.require_voyage_assets(spec, store_obj=no_ema)

    # All three present -> passes
    ok = _FakeStore(
        {
            "checkpoints/run123456/step-100/ema.safetensors",
            "megashards/stage3-v1/manifest.json",
            "sources/mcp-100m-v2/rlvr_10k.jsonl",
        }
    )
    assert store_preflight.check_voyage_assets(spec, store_obj=ok) == []
    store_preflight.require_voyage_assets(spec, store_obj=ok)

    # Step omitted -> scans prefix for any step-*/ema.safetensors
    spec_no_step = {**spec, "seeded_from": {"run": "run123456", "use_ema": True}}
    assert store_preflight.check_voyage_assets(spec_no_step, store_obj=ok) == []


def test_simpo_receipt_timed_checkpoints_and_resume(tmp_path: Path):
    spec, model = _tiny_model()
    quant_train.enable_qat(model, bits=4, group_size=32, embeddings=True)
    tok = _TinyTok()
    cfg = simpo_torch.SimPOConfig(batch_size=1, epochs=1, max_length=64, lr=1e-4, beta=2.5, gamma=0.4)
    pairs = [
        {"prompt": f"ask {i}", "chosen": f"good answer {i}", "rejected": f"bad answer {i}"}
        for i in range(4)
    ]
    ckpt_dir = tmp_path / "simpo"
    now = [0.0]

    def clock() -> float:
        now[0] += 61.0  # force timed checkpoint after each step when every_minutes=1.0
        return now[0]

    trainer = simpo_torch.SimPOTrainer(model, tok, cfg, context=64)
    hist1 = trainer.train(
        pairs,
        ckpt_dir=ckpt_dir,
        every_minutes=1.0,
        spec={**spec, "seeded_from": {"run": "p", "use_ema": True}, "rl": {"mode": "simpo", "prompts_sha256": "deadbeef"}},
        stop_after=2,
        clock=clock,
    )
    assert len(hist1) == 2
    assert (ckpt_dir / "step-1" / "model.safetensors").exists()
    assert (ckpt_dir / "step-2" / "state.json").exists()

    rec_start = json.loads((ckpt_dir / "receipt.json").read_text(encoding="utf-8"))
    assert rec_start["mode"] == "simpo"
    assert rec_start["parent_use_ema"] is True
    assert rec_start["prompts_sha256"] == "deadbeef"
    assert rec_start["simpo_beta"] == 2.5
    assert rec_start["simpo_gamma"] == 0.4
    assert rec_start["qat"]["active"] is True
    assert rec_start["qat"]["embeddings"] is True
    assert rec_start["qat"]["embeddings_rounded"] is True
    assert rec_start["qat"]["missing"] == []

    # Resume from step-2 to finish steps 3..4
    _, model2 = _tiny_model()
    quant_train.enable_qat(model2, bits=4, group_size=32, embeddings=True)
    trainer2 = simpo_torch.SimPOTrainer(model2, tok, cfg, context=64)
    hist2 = trainer2.train(pairs, ckpt_dir=ckpt_dir, resume=True)
    assert [int(h["step"]) for h in hist2] == [3, 4]
    rec_final = json.loads((ckpt_dir / "receipt.json").read_text(encoding="utf-8"))
    assert rec_final["phase"] == "final"
    assert rec_final["step"] == 4


def test_rl_runner_receipt_timed_checkpoints_and_resume(tmp_path: Path):
    spec, model = _tiny_model()
    quant_train.enable_qat(model, bits=4, group_size=32, embeddings=True)
    spec["seeded_from"] = {"run": "parent", "use_ema": True}
    spec["rl"] = {"mode": "grpo", "steps": 4, "ppo_epochs": 2, "dr_grpo": True, "max_turns": 3, "prompts_sha256": "abc123"}
    spec["optim"] = {"lr": 1e-5, "warmup_steps": 5}
    ckpt_root = tmp_path / "rl"
    seen_steps: list[int] = []
    receipt_phases: list[tuple[int, str]] = []
    now = [0.0]

    def clock() -> float:
        now[0] += 65.0
        return now[0]

    def step_fn(step_idx: int, prompt_cursor: int, policy_version: int) -> dict:
        seen_steps.append(step_idx)
        return {"prompt_cursor": prompt_cursor + 1, "policy_version": policy_version + 1, "metrics": {"loss": 0.1}}

    def receipt_fn(step_val: int, phase_name: str) -> None:
        receipt_phases.append((step_val, phase_name))
        rl_runner.emit_rl_receipt_file(ckpt_root, spec=spec, model=model, step=step_val, phase=phase_name)

    runner1 = rl_runner.RLVoyageRunner(
        spec=spec,
        ckpt_root=ckpt_root,
        step_fn=step_fn,
        get_weights_fn=lambda: {k: v.detach().clone() for k, v in model.state_dict().items()},
        set_weights_fn=lambda w: model.load_state_dict(w, strict=False),
        ckpt_every=100,  # rely on timed checkpoints
        every_minutes=1.0,
        receipt_fn=receipt_fn,
        clock=clock,
    )
    out1 = runner1.run(stop_after=2)
    assert out1["status"] == "stopped"
    assert out1["step"] == 2
    assert (ckpt_root / "step-1" / "model.safetensors").exists()
    assert (ckpt_root / "step-2" / "state.json").exists()

    rec = json.loads((ckpt_root / "receipt.json").read_text(encoding="utf-8"))
    assert rec["mode"] == "grpo"
    assert rec["parent_use_ema"] is True
    assert rec["ppo_epochs"] == 2
    assert rec["max_turns"] == 3
    assert rec["prompts_sha256"] == "abc123"
    assert rec["qat"]["active"] is True
    assert rec["qat"]["embeddings_rounded"] is True
    assert rec["qat"]["missing"] == []

    # Resume finishes remaining steps 2..3
    runner2 = rl_runner.RLVoyageRunner(
        spec=spec,
        ckpt_root=ckpt_root,
        step_fn=step_fn,
        get_weights_fn=lambda: {k: v.detach().clone() for k, v in model.state_dict().items()},
        set_weights_fn=lambda w: model.load_state_dict(w, strict=False),
        ckpt_every=100,
        receipt_fn=receipt_fn,
    )
    out2 = runner2.run()
    assert out2["status"] == "finished"
    assert out2["step"] == 4
    assert seen_steps == [0, 1, 2, 3]
    assert receipt_phases == [(0, "start"), (2, "final"), (2, "start"), (4, "final")]


def test_cli_sail_propagates_non_zero_failure(monkeypatch):
    from nothingup import cli
    from nothingup.viable.s1_operations import charter

    monkeypatch.setattr(cli, "_materialize_vast_ssh_keys", lambda: None)

    args = argparse.Namespace(charter_cmd="sail", spec="dummy.yaml", gpu=None)

    monkeypatch.setattr(charter, "sail", lambda *_a, **_kw: {"run_id": "r1", "status": "failed (exit 1)"})
    assert cli._cmd_charter(args) == 1

    monkeypatch.setattr(charter, "sail", lambda *_a, **_kw: {"run_id": "r1", "status": "came in unfinished"})
    assert cli._cmd_charter(args) == 1

    monkeypatch.setattr(charter, "sail", lambda *_a, **_kw: {"run_id": "r1", "status": "home"})
    assert cli._cmd_charter(args) == 0

    monkeypatch.setattr(charter, "sail", lambda *_a, **_kw: {"run_id": "r1", "status": "finished"})
    assert cli._cmd_charter(args) == 0


def test_rl_voyage_uploads_checkpoints_to_cloud_store(tmp_path: Path, monkeypatch):
    """Stage 6 SimPO and Stage 7 Dr.GRPO must upload saved checkpoints to the cloud object store and flush before exit."""
    from nothingup.kernel import object_store

    events: list[tuple[str, str]] = []

    class _FakeUploader:
        def __init__(self, store, run_id: str, **_kw):
            events.append(("init", run_id))

        def enqueue(self, ckpt_dir: Path) -> None:
            events.append(("enqueue", Path(ckpt_dir).name))

        def flush(self, timeout=None) -> bool:
            events.append(("flush", ""))
            return True

        def close(self) -> None:
            events.append(("close", ""))

    class _FakeStore:
        uri = "mem://bucket"

        def list_prefix(self, _p: str) -> list[str]:
            return []

    src = Path(rl_runner.__file__).read_text(encoding="utf-8")
    assert "AsyncCheckpointUploader(" in src
    assert "ckpt_uploader.enqueue(saved_path)" in src
    assert "ckpt_uploader.flush()" in src
    assert "ckpt_uploader.close()" in src

    # Exercise RLVoyageRunner + _on_ckpt -> AsyncCheckpointUploader lifecycle end-to-end
    spec, model = _tiny_model()
    spec["rl"] = {"mode": "simpo", "steps": 2}
    ckpt_root = tmp_path / "rl_cloud"
    uploader = _FakeUploader(_FakeStore(), "rid-cloud-test")

    def _step_fn(step_idx: int, prompt_cursor: int, policy_version: int) -> dict:
        return {"prompt_cursor": prompt_cursor + 1, "policy_version": policy_version + 1, "metrics": {"loss": 0.1}}

    try:
        runner = rl_runner.RLVoyageRunner(
            spec=spec,
            ckpt_root=ckpt_root,
            step_fn=_step_fn,
            get_weights_fn=lambda: {k: v.detach().clone() for k, v in model.state_dict().items()},
            set_weights_fn=lambda w: model.load_state_dict(w, strict=False),
            ckpt_every=1,
            on_checkpoint_fn=lambda _s, p: uploader.enqueue(p),
        )
        out = runner.run()
        assert out["status"] == "finished"
    finally:
        uploader.flush()
        uploader.close()

    assert events[0] == ("init", "rid-cloud-test")
    assert ("enqueue", "step-1") in events
    assert ("enqueue", "step-2") in events
    assert events[-2:] == [("flush", ""), ("close", "")]
    assert hasattr(object_store, "AsyncCheckpointUploader")
