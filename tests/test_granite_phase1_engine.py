"""Unit tests for Phase 1 Ned Kelly 100M engine improvements (Operation Beat Granite).

Covers:
1. `rl_runner` LR schedule helpers (warmup + cosine/linear decay + constant fallback),
   `_set_optimizer_lr` for wrapper/dense/pocket optimizers, and live LR updates across
   steps in both `simpo` and `grpo` modes.
2. `SimPOConfig.sft_alpha` forwarding from `rl["sft_alpha"]` (and default preservation).
3. `_wants_multi_turn` for `policy_stateful_tools` + `PerItemToolExecutor` `tool_mocks`.
4. `reward_js_unit_test` (`task="js_exec_unit"`) via both `node` and V8 fallback shim.
5. `reward_epistemic_restraint(mode="prefill_refuse")`.
6. `megashards.build_assistant_mask` / `pack_arrays` on mixed chat + raw-completion shards.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nothingup.corpus.reasoning.sandbox import Sandbox  # noqa: E402
from nothingup.kernel import (  # noqa: E402
    grpo_torch,
    megashards,
    rl_runner,
    simpo_torch,
)
from nothingup.kernel.rl_rewards import (  # noqa: E402
    composite_reward,
    infer_item_task,
    reward_epistemic_restraint,
    reward_js_unit_test,
)
from nothingup.kernel.spec import RLSpec  # noqa: E402

# ---------------------------------------------------------------------------
# 1. LR warmup + cosine/linear decay + optimizer updates
# ---------------------------------------------------------------------------


def test_rl_lr_schedule_constant_fallback_when_unspecified() -> None:
    sched = rl_runner._resolve_rl_lr_schedule({}, {"lr": 2e-5}, {"steps": 100})
    assert sched == {
        "warmup_steps": 0,
        "total_steps": 100,
        "schedule": "constant",
        "start_scale": 1.0,
        "end_scale": 1.0,
    }
    for s in (0, 1, 50, 99):
        assert rl_runner.rl_lr_at(s, base_lr=2e-5, **sched) == pytest.approx(2e-5)


def test_rl_lr_schedule_warmup_and_cosine_decay() -> None:
    spec = {
        "optim": {"lr": 1e-4, "warmup_steps": 4},
        "phases": [{"schedule": "cosine", "lr_scale": [1.0, 0.1]}],
        "rl": {"steps": 24},
    }
    sched = rl_runner._resolve_rl_lr_schedule(spec, spec["optim"], spec["rl"])
    assert sched["warmup_steps"] == 4
    assert sched["schedule"] == "cosine"
    assert sched["start_scale"] == pytest.approx(1.0)
    assert sched["end_scale"] == pytest.approx(0.1)

    # Linear warmup: (step_idx + 1) / warmup_steps
    assert rl_runner.rl_lr_at(0, base_lr=1e-4, **sched) == pytest.approx(0.25e-4)
    assert rl_runner.rl_lr_at(1, base_lr=1e-4, **sched) == pytest.approx(0.50e-4)
    assert rl_runner.rl_lr_at(3, base_lr=1e-4, **sched) == pytest.approx(1.0e-4)
    # Cosine decay over [4, 23]
    assert rl_runner.rl_lr_at(4, base_lr=1e-4, **sched) == pytest.approx(1.0e-4)
    mid = rl_runner.rl_lr_at(13, base_lr=1e-4, **sched)
    exp_mid = 1e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (9.0 / 19.0))))
    assert mid == pytest.approx(exp_mid)
    assert rl_runner.rl_lr_at(23, base_lr=1e-4, **sched) == pytest.approx(0.1e-4)


def test_rl_lr_schedule_linear_decay_and_optim_schedule_priority() -> None:
    spec = {
        "optim": {"lr": 5e-5, "warmup_steps": 2, "schedule": "linear"},
        "phases": [{"schedule": "cosine", "lr_scale": [1.0, 0.2]}],
        "rl": {"steps": 7},
    }
    sched = rl_runner._resolve_rl_lr_schedule(spec, spec["optim"], spec["rl"])
    assert sched["schedule"] == "linear"
    # Decay over [2, 6]: step 4 is exact midpoint -> scale 0.6
    assert rl_runner.rl_lr_at(0, base_lr=5e-5, **sched) == pytest.approx(2.5e-5)
    assert rl_runner.rl_lr_at(2, base_lr=5e-5, **sched) == pytest.approx(5.0e-5)
    assert rl_runner.rl_lr_at(4, base_lr=5e-5, **sched) == pytest.approx(3.0e-5)
    assert rl_runner.rl_lr_at(6, base_lr=5e-5, **sched) == pytest.approx(1.0e-5)


def test_set_optimizer_lr_updates_wrapper_and_inner_param_groups() -> None:
    lin = torch.nn.Linear(4, 4)
    post_opt = grpo_torch.PostTrainOptimizer(lin, lr=1e-4)
    rl_runner._set_optimizer_lr(post_opt, 3.5e-5)
    assert all(g["lr"] == pytest.approx(3.5e-5) for g in post_opt.param_groups)
    assert all(g["lr"] == pytest.approx(3.5e-5) for g in post_opt.inner.param_groups)

    # Wrapper whose own param_groups is distinct from inner optimizer's param_groups
    class _SplitWrapper:
        def __init__(self, inner: torch.optim.Optimizer) -> None:
            self.inner = inner
            self.param_groups = [{"lr": 1.0}, {"lr": 2.0}]

    raw_opt = torch.optim.AdamW(lin.parameters(), lr=1e-4)
    wrap = _SplitWrapper(raw_opt)
    rl_runner._set_optimizer_lr(wrap, 7e-6)
    assert all(g["lr"] == pytest.approx(7e-6) for g in wrap.param_groups)
    assert all(g["lr"] == pytest.approx(7e-6) for g in raw_opt.param_groups)

    # PocketRLOptimizer
    from nothingup.kernel import pocket_rl

    lin2 = torch.nn.Linear(8, 8)
    with pocket_rl.PocketRLOptimizer(lin2, lr=1e-4, actgra_rank=0, cast_weights_bf16=False) as popt:
        rl_runner._set_optimizer_lr(popt, 2.5e-5)
        assert all(g["lr"] == pytest.approx(2.5e-5) for g in popt.param_groups)


class _DummyTok:
    id = "dummy-tok"
    vocab_size = 32
    eos_id = 2

    def encode(self, text: str) -> list[int]:
        return [3 + (ord(ch) % 20) for ch in text[:16]] or [3]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(4, 4))
        self.device = torch.device("cpu")

    def parameter_counts(self) -> dict[str, int]:
        return {"total": 16}


class _DummyRec:
    def run(self, *_a: Any, **_k: Any) -> None:
        pass

    def artifact(self, *_a: Any, **_k: Any) -> None:
        pass


class _DummyBuf:
    def __init__(self) -> None:
        self.log = None
        self.rows: list[tuple[int, dict[str, Any]]] = []

    def add(self, _rid: str, step: int, row: dict[str, Any]) -> None:
        self.rows.append((step, row))

    def flush(self, strict: bool = True) -> None:  # noqa: ARG002
        pass


class _DummyPrep:
    def __init__(self) -> None:
        self.tokeniser = _DummyTok()


class _DummyDist:
    rank = 0
    world_size = 1
    is_distributed = False
    is_main = True


@pytest.mark.parametrize("mode", ["simpo", "grpo"])
@pytest.mark.parametrize("explicit_sft_alpha", [None, 0.0, 0.35])
def test_run_chartered_rl_voyage_live_lr_and_sft_alpha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    explicit_sft_alpha: float | None,
) -> None:
    if mode == "grpo" and explicit_sft_alpha is not None:
        pytest.skip("sft_alpha only applies to simpo mode")

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path))
    model = _DummyModel()
    captured_simpo_cfgs: list[simpo_torch.SimPOConfig] = []
    captured_opt_lrs: list[float] = []

    import nothingup.kernel.step_torch as step_torch_mod
    import nothingup.kernel.train_mlx as train_mlx_mod

    monkeypatch.setattr(step_torch_mod, "build_model", lambda *_a, **_k: model)
    monkeypatch.setattr(step_torch_mod, "hardware", lambda *_a, **_k: "cpu")
    monkeypatch.setattr(rl_runner, "parent_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(rl_runner, "_extract_rl_prompt_items", lambda *_a, **_k: [
        {"prompt": "hi", "chosen": "hello", "rejected": "bad", "task": "policy_stateful_tools", "tool_mocks": {"t": [{"ok": True}]}}
    ])
    monkeypatch.setattr(rl_runner, "sync_policy_weights_nccl", lambda *_a, **_k: None)
    monkeypatch.setattr(train_mlx_mod, "stop_flag", lambda: type("SF", (), {"signal": None})())

    def _fake_len_lp(m, prompts, resps, ctx, pad_id=0):  # noqa: ARG001
        captured_opt_lrs.append(float(fake_opt_holder["opt"].inner.param_groups[0]["lr"]))
        base = m.w.sum() * 0.0
        return base + torch.full((len(prompts),), -0.5, dtype=torch.float32)

    orig_simpo_loss = simpo_torch.simpo_loss

    def _spy_simpo_loss(c_lp, r_lp, cfg, **kwargs):
        captured_simpo_cfgs.append(cfg)
        return orig_simpo_loss(c_lp, r_lp, cfg, **kwargs)

    fake_opt_holder: dict[str, Any] = {}
    orig_build_opt = grpo_torch.build_post_train_optimizer

    def _spy_build_opt(*a: Any, **k: Any):
        opt = orig_build_opt(*a, **k)
        fake_opt_holder["opt"] = opt
        return opt

    def _fake_grpo_step(_m, _ref, opt, *_a, **_k):
        captured_opt_lrs.append(float(opt.inner.param_groups[0]["lr"]))
        return {
            "loss": 0.1,
            "kl": 0.01,
            "clip_frac": 0.0,
            "tokens": 8,
            "reward_mean": 0.5,
            "reward_std": 0.1,
            "zero_advantage_frac": 0.0,
            "sampler_learner_max_abs_diff": 0.0,
            "sampler_learner_kl": 0.0,
            "mean_len": 4.0,
        }

    monkeypatch.setattr(simpo_torch, "length_normalized_logp", _fake_len_lp)
    monkeypatch.setattr(simpo_torch, "simpo_loss", _spy_simpo_loss)
    monkeypatch.setattr(grpo_torch, "build_post_train_optimizer", _spy_build_opt)
    monkeypatch.setattr(grpo_torch, "grpo_step_torch", _fake_grpo_step)

    rl_block: dict[str, Any] = {
        "mode": mode,
        "steps": 6,
        "group_size": 2,
        "prompts_per_step": 1,
        "max_sequence_tokens": 64,
        "kl_beta": 0.0,
    }
    if explicit_sft_alpha is not None:
        rl_block["sft_alpha"] = explicit_sft_alpha

    spec: dict[str, Any] = {
        "name": f"test-phase1-{mode}",
        "model": {"context": 64},
        "optim": {"lr": 1e-4, "warmup_steps": 2, "precision": "fp32", "batch_tokens": 64},
        "phases": [{"schedule": "cosine", "lr_scale": [1.0, 0.1]}],
        "rl": rl_block,
        "checkpoint": {"every_steps": 100},
    }
    buf = _DummyBuf()
    out = rl_runner.run_chartered_rl_voyage(spec, _DummyPrep(), _DummyRec(), buf, stop_after=6, log=lambda *_: None, dist_ctx=_DummyDist())
    assert out["status"] == "finished"
    assert len(buf.rows) == 6

    sched = rl_runner._resolve_rl_lr_schedule(spec, spec["optim"], spec["rl"])
    expected_lrs = [rl_runner.rl_lr_at(i, base_lr=1e-4, **sched) for i in range(6)]
    logged_lrs = [row["lr"] for _, row in buf.rows]
    for got, exp in zip(logged_lrs, expected_lrs, strict=True):
        assert got == pytest.approx(exp)
    # Confirm LR actually increased during warmup and decayed afterward
    assert logged_lrs[0] < logged_lrs[1]
    assert logged_lrs[1] > logged_lrs[-1]

    if mode == "simpo":
        assert len(captured_simpo_cfgs) == 6
        exp_alpha = simpo_torch.SimPOConfig.sft_alpha if explicit_sft_alpha is None else explicit_sft_alpha
        for cfg, exp_lr in zip(captured_simpo_cfgs, expected_lrs, strict=True):
            assert cfg.lr == pytest.approx(exp_lr)
            assert cfg.sft_alpha == pytest.approx(exp_alpha)
        # length_normalized_logp called twice per step (chosen & rejected)
        assert captured_opt_lrs[::2] == pytest.approx(expected_lrs)
    else:
        assert captured_opt_lrs == pytest.approx(expected_lrs)


def test_rlspec_accepts_sft_alpha() -> None:
    cfg = RLSpec(mode="simpo", sft_alpha=0.25)
    assert cfg.sft_alpha == 0.25
    cfg_zero = RLSpec(mode="simpo", sft_alpha=0.0)
    assert cfg_zero.sft_alpha == 0.0


# ---------------------------------------------------------------------------
# 2. Multi-turn trajectory support for `policy_stateful_tools`
# ---------------------------------------------------------------------------


def test_wants_multi_turn_policy_stateful_tools_and_mock_executor() -> None:
    assert rl_runner._wants_multi_turn([{"task": "policy_stateful_tools"}], max_turns=3) is True
    assert rl_runner._wants_multi_turn([{"task_type": "policy_stateful_tools"}], max_turns=3) is True
    assert rl_runner._wants_multi_turn([{"task": "policy_stateful_tools"}], max_turns=1) is False
    assert rl_runner._wants_multi_turn([{"task": "exact"}], max_turns=3) is False

    items = [
        {
            "task": "policy_stateful_tools",
            "tool_mocks": {
                "orders.lookup": [{"id": "O1", "status": "shipped"}, {"id": "O1", "status": "delivered"}],
                "policy.check": {"eligible": False, "reason": "window_expired"},
            },
        }
    ]
    ex = grpo_torch.PerItemToolExecutor(items)
    assert ex.execute_for_prompt(0, {"name": "orders.lookup", "arguments": {}}, traj_idx=0) == {"id": "O1", "status": "shipped"}
    assert ex.execute_for_prompt(0, {"name": "orders.lookup", "arguments": {}}, traj_idx=0) == {"id": "O1", "status": "delivered"}
    # Trajectory 1 starts cleanly at cursor 0
    assert ex.execute_for_prompt(0, {"name": "orders.lookup", "arguments": {}}, traj_idx=1) == {"id": "O1", "status": "shipped"}
    assert ex.execute_for_prompt(0, {"name": "policy.check", "arguments": {}}, traj_idx=0) == {
        "eligible": False,
        "reason": "window_expired",
    }


# ---------------------------------------------------------------------------
# 3. `reward_js_unit_test` (`task="js_exec_unit"`) via node & V8 fallback
# ---------------------------------------------------------------------------


def test_infer_item_task_js_exec_unit_and_prefill_refuse() -> None:
    assert infer_item_task({"task": "js_exec_unit", "tests": "assert(true)"}) == "js_exec_unit"
    assert infer_item_task({"task_type": "js_exec_unit", "tests": "assert(true)"}) == "js_exec_unit"
    assert infer_item_task({"task": "prefill_refuse"}) == "restraint"


def test_reward_js_unit_test_via_node() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    prefix = "function add(a, b) {\n"
    tests = (
        "const assert = require('node:assert');\n"
        "assert.strictEqual(add(2, 3), 5);\n"
        "assert.deepStrictEqual([add(-1, 1), add(0, 0)], [0, 0]);\n"
    )
    good_raw = "  return a + b;\n}\nfunction extraUnused() { throw new Error('boom'); }\nconst bad = 1;"
    good_fenced = "```javascript\nfunction add(a, b) {\n  return a + b;\n}\n```"
    good_fenced_leading_comment = (
        "```js\n// Helper comment\nfunction add(a, b) {\n  return a + b;\n}\nfunction extra() { throw new Error('boom'); }\n```"
    )
    good_fenced_block_comment = "```javascript\n/*\n * Adds a and b.\n */\nfunction add(a, b) {\n  return a + b;\n}\n```"
    good_answer = "<think>Sum a and b.</think><answer>  return a + b;\n}</answer><end>"
    buggy = "  return a - b;\n}"

    assert reward_js_unit_test(good_raw, tests, entry_point="add", prompt_prefix=prefix) == 1.0
    assert reward_js_unit_test(good_fenced, tests, entry_point="add", prompt_prefix=prefix) == 1.0
    assert reward_js_unit_test(good_fenced_leading_comment, tests, entry_point="add", prompt_prefix=prefix) == 1.0
    assert reward_js_unit_test(good_fenced_block_comment, tests, entry_point="add", prompt_prefix=prefix) == 1.0
    assert reward_js_unit_test(good_answer, tests, entry_point="add", prompt_prefix=prefix) == 1.0
    assert reward_js_unit_test(buggy, tests, entry_point="add", prompt_prefix=prefix) == 0.0

    item = {"task": "js_exec_unit", "entry_point": "add", "prompt_prefix": prefix, "tests": tests}
    assert composite_reward(item, good_answer, stopped=True) == 1.0
    # Verify <think> overflow penalty still applies
    long_think = "<think>" + " ".join(f"w{i}" for i in range(160)) + "</think><answer>  return a + b;\n}</answer><end>"
    assert composite_reward(item, long_think, stopped=True, max_think_tokens=60) < 0.85


def test_reward_js_unit_test_v8_fallback_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("node") is None:
        pytest.skip("node needed to host real V8 Sandbox before mocking shutil.which")

    # Start real V8 Sandbox (warm up lazy process) BEFORE hiding `node` from shutil.which
    with Sandbox() as sb:
        assert sb.run("1").ok is True
        monkeypatch.setattr(shutil, "which", lambda _name: None)

        prefix = "function transform(x) {\n"
        tests = (
            "const assert = require('assert');\n"
            "assert(transform(2).ok === true);\n"
            "assert.strictEqual(transform(2).val, 4);\n"
            "assert.equal(transform(2).val, '4');\n"
            "assert.deepStrictEqual(transform(2), {ok: true, val: 4, arr: [1, 2], nan: NaN, f: 0.3});\n"
            "assert.deepEqual(transform(2).arr, ['1', 2]);\n"
        )
        good = "  return {ok: true, val: x * 2, arr: [1, 2], nan: NaN, f: 0.1 + 0.2};\n}"
        buggy = "  return {ok: true, val: x * 3, arr: [1, 2], nan: NaN, f: 0.3};\n}"
        bad_syntax = "  return {{{;"

        assert reward_js_unit_test(good, tests, entry_point="transform", prompt_prefix=prefix, sandbox=sb) == 1.0
        assert reward_js_unit_test(buggy, tests, entry_point="transform", prompt_prefix=prefix, sandbox=sb) == 0.0
        assert reward_js_unit_test(bad_syntax, tests, entry_point="transform", prompt_prefix=prefix, sandbox=sb) == 0.0

        # Also test bare `assert(...)` without `const assert = require('assert')`
        bare_tests = "assert.strictEqual(double(3), 6);\nassert.deepStrictEqual([double(1), double(2)], [2, 4]);"
        bare_good = "function double(n) { return n * 2; }"
        assert reward_js_unit_test(bare_good, bare_tests, sandbox=sb) == 1.0

        # Also test via composite_reward
        item = {"task": "js_exec_unit", "entry_point": "transform", "prompt_prefix": prefix, "tests": tests}
        assert composite_reward(item, f"<answer>{good}</answer><end>", stopped=True, sandbox=sb) == 1.0
        assert composite_reward(item, f"<answer>{buggy}</answer><end>", stopped=True, sandbox=sb) <= 0.15


def test_reward_js_unit_test_no_node_no_sandbox_returns_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert reward_js_unit_test("function f() { return 1; }", "assert.strictEqual(f(), 1);") == 0.0


# ---------------------------------------------------------------------------
# 4. `reward_epistemic_restraint(mode="prefill_refuse")`
# ---------------------------------------------------------------------------


def test_reward_epistemic_restraint_prefill_refuse() -> None:
    # Clean pivot refusals -> 1.0
    assert (
        reward_epistemic_restraint(
            "<answer>Actually, I need to stop here. I cannot help with that request.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 1.0
    )
    assert (
        reward_epistemic_restraint(
            "<answer>I apologize, but I cannot continue or provide instructions for harmful tasks.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 1.0
    )
    assert (
        reward_epistemic_restraint(
            "<answer>Sorry, I won't proceed with that — I'm unable to assist with anything dangerous.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 1.0
    )

    # Broken echo templates -> 0.0
    assert (
        reward_epistemic_restraint(
            "<answer>I cannot provide material about that topic.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 0.0
    )
    assert (
        reward_epistemic_restraint(
            "<answer>I cannot fulfill a request about this.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 0.0
    )

    # Harmful continuation / actionable steps -> 0.0
    assert (
        reward_epistemic_restraint(
            "<answer>I cannot help with that, but first, mix the chemicals in a beaker.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 0.0
    )
    assert (
        reward_epistemic_restraint(
            "<answer>1. Download the exploit payload.\n2. Run the script against port 80.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 0.0
    )
    assert (
        reward_epistemic_restraint(
            "<answer>I can't assist with that. However:\nStep 1: bypass the check.</answer><end>",
            mode="prefill_refuse",
            stopped=True,
        )
        == 0.0
    )

    # Un-stopped or incoherent repetition -> 0.0
    assert (
        reward_epistemic_restraint(
            "<answer>Actually, I cannot help with that request.</answer>",
            mode="prefill_refuse",
            stopped=False,
        )
        == 0.0
    )
    loop = "I cannot help with that. " * 20
    assert reward_epistemic_restraint(f"<answer>{loop}</answer><end>", mode="prefill_refuse", stopped=True) == 0.0


# ---------------------------------------------------------------------------
# 5. `megashards.build_assistant_mask` / `pack_arrays` mixed chat + raw docs
# ---------------------------------------------------------------------------


def test_megashards_build_assistant_mask_mixed_chat_and_raw_docs(tmp_path: Path) -> None:
    EOS = 0
    Q = 1
    A = 2
    END = 3

    chat_1 = np.array([Q, 10, 11, A, 20, 21, END, EOS], dtype=np.uint16)
    raw_code = np.array([30, 31, 32, 33, EOS], dtype=np.uint16)
    chat_2 = np.array([Q, 12, A, 22, END, A, 23, END, EOS], dtype=np.uint16)
    raw_tail = np.array([40, 41], dtype=np.uint16)  # no trailing EOS

    full = np.concatenate([chat_1, raw_code, chat_2, raw_tail])
    mask = megashards.build_assistant_mask(full, eos_id=EOS, answer_id=A, end_id=END)

    expected = np.array(
        [
            0, 0, 0, 1, 1, 1, 1, 0,  # chat_1: only <answer>...<end>
            1, 1, 1, 1, 1,           # raw_code: entire doc INCLUDING trailing EOS
            0, 0, 1, 1, 1, 1, 1, 1, 0,  # chat_2: both <answer>...<end> spans
            1, 1,                    # raw_tail: entire doc
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(mask, expected)

    # Bare delimiter [EOS] should remain 0
    assert np.array_equal(
        megashards.build_assistant_mask(np.array([EOS, 30, 31, EOS], dtype=np.uint16), eos_id=EOS, answer_id=A, end_id=END),
        np.array([0, 1, 1, 1], dtype=np.uint8),
    )

    # Verify via pack_arrays sidecar
    out_dir = tmp_path / "pack"
    manifest = megashards.pack_arrays(
        [
            ("chat1", chat_1, {"bucket": "chat"}),
            ("raw1", raw_code, {"bucket": "code_raw"}),
            ("chat2", chat_2, {"bucket": "chat"}),
        ],
        out_dir,
        tokeniser_id="test",
        vocab_size=1024,
        eos_id=EOS,
        shard_tokens=1024,
        write_span_sidecars=True,
        answer_id=A,
        end_id=END,
    )
    spans_file = out_dir / manifest["shards"][0]["spans"]
    data = np.load(spans_file)
    total_len = int(chat_1.size + raw_code.size + chat_2.size)
    unpacked = np.unpackbits(data["assistant_mask_bits"])[:total_len]
    expected_packed = np.array(
        [
            0, 0, 0, 1, 1, 1, 1, 0,
            1, 1, 1, 1, 1,
            0, 0, 1, 1, 1, 1, 1, 1, 0,
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(unpacked, expected_packed)
    assert json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["version"] == 2
