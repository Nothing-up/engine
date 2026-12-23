"""Charter v12.1 post-training engine upgrade unit tests (Workstream 3a)."""

from __future__ import annotations

import json
import math
import shutil

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel import grpo_loss, rl_rewards, rl_runner, simpo_torch  # noqa: E402
from nothingup.kernel import spec as spec_mod  # noqa: E402


class _TinyDeltaNetLike(nn.Module):
    def __init__(self, width: int = 8, heads: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)
        self.delta = nn.Module()
        self.delta.A_log = nn.Parameter(torch.zeros(heads))
        self.delta.dt_bias = nn.Parameter(torch.zeros(heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.exp(-self.delta.A_log).mean() + self.delta.dt_bias.mean()
        return self.proj(x) * (1.0 + 0.1 * scale)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, width: int = 16) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.cfg = type("Cfg", (), {"context": 32})()
        self.emb = nn.Embedding(vocab, width)
        self.ln = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.layers = nn.ModuleList([_TinyDeltaNetLike(width=width, heads=2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = self.ln(h + 0.05 * self.layers[0](h))
        return self.head(h)


class _TinyTok:
    eos_id = 0

    def encode(self, text: str) -> list[int]:
        return [1 + (ord(ch) % 28) for ch in text[:12]] or [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + (int(i) % 26)) for i in ids)


def test_deltanet_decay_lr_scale_param_groups_and_ratio_preservation() -> None:
    torch.manual_seed(0)
    model = _TinyDeltaNetLike()
    init_proj = model.proj.weight.detach().clone()
    init_a = model.delta.A_log.detach().clone()
    init_dt = model.delta.dt_bias.detach().clone()

    spec = {"optim": {"deltanet_decay_lr_scale": 0.1}}
    opt = grpo_loss.build_post_train_optimizer(model, spec, lr=1e-2, weight_decay=0.0)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2)
    assert opt.param_groups[0]["lr_scale"] == pytest.approx(1.0)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-3)
    assert opt.param_groups[1]["lr_scale"] == pytest.approx(0.1)

    # Scheduler update scales all groups proportionally while preserving 0.1x ratio
    rl_runner._set_optimizer_lr(opt, 5e-3)
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)
    assert opt.param_groups[1]["lr"] == pytest.approx(5e-4)

    # Run a step with identical gradient magnitudes on all parameters
    x = torch.ones(2, 8)
    loss = model(x).sum()
    loss.backward()
    # Set uniform unit grads so AdamW step magnitude reflects exact LR ratio directly
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()

    delta_proj = (model.proj.weight - init_proj).abs().mean().item()
    delta_a = (model.delta.A_log - init_a).abs().mean().item()
    delta_dt = (model.delta.dt_bias - init_dt).abs().mean().item()
    assert delta_a == pytest.approx(0.1 * delta_proj, rel=1e-4)
    assert delta_dt == pytest.approx(0.1 * delta_proj, rel=1e-4)

    # Second scheduler change preserves ratio after step as well
    rl_runner._set_optimizer_lr(opt, 2e-4)
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-4)
    assert opt.param_groups[1]["lr"] == pytest.approx(2e-5)

    # Default scale=1.0 keeps a single param group (backward compatible)
    opt_default = grpo_loss.PostTrainOptimizer(model, lr=1e-3)
    assert len(opt_default.param_groups) == 1
    assert opt_default.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_simpo_nll_anchor_and_ref_kl_dpo_loss_and_backward() -> None:
    # Exact backward-compatible defaults
    cfg_base = simpo_torch.SimPOConfig(beta=2.0, gamma=0.5, sft_alpha=0.1)
    assert cfg_base.nll_anchor_coef == 0.0
    assert cfg_base.ref_kl_beta == 0.0

    c_lp = torch.tensor([-1.2, -0.8], requires_grad=True)
    r_lp = torch.tensor([-1.5, -1.6], requires_grad=True)
    ref_c = torch.tensor([-1.3, -1.0])
    ref_r = torch.tensor([-1.4, -1.2])

    # NLL anchor adds exactly nll_anchor_coef * (-chosen_lp).mean()
    loss_no_nll, st0 = simpo_torch.simpo_loss(c_lp, r_lp, simpo_torch.SimPOConfig(beta=2.0, gamma=0.5, sft_alpha=0.0))
    loss_with_nll, st1 = simpo_torch.simpo_loss(
        c_lp, r_lp, simpo_torch.SimPOConfig(beta=2.0, gamma=0.5, sft_alpha=0.0, nll_anchor_coef=0.5)
    )
    expected_nll = 0.5 * (-c_lp.detach()).mean().item()
    assert st1["nll_anchor"] == pytest.approx(expected_nll, abs=1e-6)
    assert (loss_with_nll - loss_no_nll).item() == pytest.approx(expected_nll, abs=1e-6)
    assert st0["nll_anchor"] == 0.0

    # KL-anchored DPO margin: -logsigmoid(ref_kl_beta * ((pi_c - ref_c) - (pi_r - ref_r))) + nll_anchor
    cfg_dpo = simpo_torch.SimPOConfig(sft_alpha=0.0, nll_anchor_coef=0.25, ref_kl_beta=0.5)
    dpo_loss, st_dpo = simpo_torch.simpo_loss(c_lp, r_lp, cfg_dpo, ref_chosen_lp=ref_c, ref_rejected_lp=ref_r)
    exp_margin = (c_lp - ref_c) - (r_lp - ref_r)
    exp_total = -F.logsigmoid(0.5 * exp_margin).mean() + 0.25 * (-c_lp).mean()
    assert dpo_loss.item() == pytest.approx(exp_total.item(), abs=1e-6)
    assert st_dpo["margin"] == pytest.approx(exp_margin.mean().item(), abs=1e-6)
    assert "dpo_kl" in st_dpo
    dpo_loss.backward()
    assert c_lp.grad is not None and torch.isfinite(c_lp.grad).all()
    assert r_lp.grad is not None and torch.isfinite(r_lp.grad).all()

    # End-to-end SimPOTrainer step with CpuStreamedRef and deltanet_decay_lr_scale
    torch.manual_seed(7)
    model = _TinyLM()
    tok = _TinyTok()
    trainer = simpo_torch.SimPOTrainer(
        model,
        tok,
        simpo_torch.SimPOConfig(
            lr=1e-3,
            sft_alpha=0.0,
            nll_anchor_coef=0.2,
            ref_kl_beta=0.5,
            deltanet_decay_lr_scale=0.1,
            max_length=32,
        ),
        context=32,
    )
    assert trainer.ref_model is not None
    assert len(trainer.opt.param_groups) == 2
    assert trainer.opt.param_groups[1]["lr"] == pytest.approx(1e-4)

    batch = [([0, 1, 2, 3], [4, 5, 6], [7, 8, 9])]
    st_step = trainer.step(batch)
    # On step 0, policy == ref, so DPO margin is 0 and pref loss == ln(2)
    assert st_step["margin"] == pytest.approx(0.0, abs=1e-5)
    assert st_step["simpo_loss"] == pytest.approx(math.log(2.0), abs=1e-5)
    assert st_step["grad_norm"] >= 0.0
    assert math.isfinite(st_step["loss"])

    # After step 0, policy moved away from frozen reference copy
    st_step2 = trainer.step(batch)
    assert math.isfinite(st_step2["loss"])
    assert "dpo_kl" in st_step2


def test_simpo_microbatch_precomputed_ref_matches_full_batch() -> None:
    torch.manual_seed(11)
    model = _TinyLM()
    ref_wrap = grpo_loss.CpuStreamedRef(model)
    # Perturb policy slightly away from frozen reference copy so DPO margins are non-zero
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))

    enc_pairs = [
        ([0, 1, 2, 3], [4, 5, 6], [7, 8, 9]),
        ([0, 2, 4], [5, 6, 7], [8, 9, 10]),
        ([0, 3, 5], [6, 7], [1, 2, 3]),
    ]
    s_cfg = simpo_torch.SimPOConfig(sft_alpha=0.0, nll_anchor_coef=0.1, ref_kl_beta=0.5, max_length=32)
    ctx = 32
    pad_id = 0
    chunk = 1

    # Full-batch reference + loss + grads
    all_p = [p for p, _, _ in enc_pairs]
    all_c = [c for _, c, _ in enc_pairs]
    all_r = [r for _, _, r in enc_pairs]
    ref_c_full = simpo_torch.ref_length_normalized_logp(ref_wrap, model, all_p, all_c, ctx, micro_batch=len(enc_pairs), pad_id=pad_id)
    ref_r_full = simpo_torch.ref_length_normalized_logp(ref_wrap, model, all_p, all_r, ctx, micro_batch=len(enc_pairs), pad_id=pad_id)
    model.train()
    model.zero_grad(set_to_none=True)
    c_full = simpo_torch.length_normalized_logp(model, all_p, all_c, ctx, pad_id=pad_id)
    r_full = simpo_torch.length_normalized_logp(model, all_p, all_r, ctx, pad_id=pad_id)
    loss_full, st_full = simpo_torch.simpo_loss(c_full, r_full, s_cfg, ref_chosen_lp=ref_c_full, ref_rejected_lp=ref_r_full)
    loss_full.backward()
    grads_full = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    # Precomputed micro-batched ref (2 calls total, outside grad accumulation loop) + sliced accumulation
    swap_calls = {"n": 0}
    orig_compute = ref_wrap.compute_logps

    def _counting_compute(*args, **kwargs):
        swap_calls["n"] += 1
        return orig_compute(*args, **kwargs)

    ref_wrap.compute_logps = _counting_compute  # type: ignore[method-assign]
    ref_c_all = simpo_torch.ref_length_normalized_logp(ref_wrap, model, all_p, all_c, ctx, micro_batch=chunk, pad_id=pad_id)
    ref_r_all = simpo_torch.ref_length_normalized_logp(ref_wrap, model, all_p, all_r, ctx, micro_batch=chunk, pad_id=pad_id)
    assert swap_calls["n"] == 2
    model.train()
    model.zero_grad(set_to_none=True)
    loss_mb_sum = 0.0
    for at in range(0, len(enc_pairs), chunk):
        part = enc_pairs[at : at + chunk]
        c_lp = simpo_torch.length_normalized_logp(model, [p for p, _, _ in part], [c for _, c, _ in part], ctx, pad_id=pad_id)
        r_lp = simpo_torch.length_normalized_logp(model, [p for p, _, _ in part], [r for _, _, r in part], ctx, pad_id=pad_id)
        l_mb, st_mb = simpo_torch.simpo_loss(
            c_lp,
            r_lp,
            s_cfg,
            ref_chosen_lp=ref_c_all[at : at + chunk],
            ref_rejected_lp=ref_r_all[at : at + chunk],
        )
        share = len(part) / len(enc_pairs)
        (l_mb * share).backward()
        loss_mb_sum += float(st_mb["loss"]) * share

    assert swap_calls["n"] == 2
    assert loss_mb_sum == pytest.approx(st_full["loss"], abs=1e-5)
    for k, g_ref in grads_full.items():
        g_mb = dict(model.named_parameters())[k].grad
        assert g_mb is not None
        assert torch.allclose(g_mb, g_ref, atol=1e-5, rtol=1e-4)

    # Also verify non-DPO reward_acc branch preserves exact chosen_lp > rejected_lp comparison
    c_t = torch.tensor([-1.0, -2.0])
    r_t = torch.tensor([-1.5, -1.5])
    _, st_plain = simpo_torch.simpo_loss(c_t, r_t, simpo_torch.SimPOConfig(beta=2.0, gamma=0.5))
    assert st_plain["reward_acc"] == pytest.approx(0.5)


def test_reward_js_assisted_math_variants() -> None:
    def _fake_sandbox(code: str):
        if "17 * 13 + 10" in code:
            return {"ok": True, "result": 231}
        if "100 + 20" in code:
            return {"ok": True, "result": 120}
        return {"ok": False, "error": "bad expr"}

    # Full pass: sandbox output (+0.40) + final answer after </tool_response> (+0.60) = 1.0
    good = (
        '<tool_call>{"name":"js.eval","arguments":{"code":"17 * 13 + 10"}}</tool_call>'
        '<tool_response>{"ok":true,"result":231}</tool_response>'
        "<answer>231</answer><end>"
    )
    assert rl_rewards.reward_js_assisted_math(good, "231", sandbox=_fake_sandbox) == pytest.approx(1.0)

    # Partial without tool: final answer (+0.60) - no JS tool penalty (-0.30) = +0.30
    no_tool_right = "<answer>231</answer><end>"
    assert rl_rewards.reward_js_assisted_math(no_tool_right, "231", sandbox=_fake_sandbox) == pytest.approx(0.30)

    # Wrong calc with tool (1 call): 0.0
    wrong_with_tool = (
        '<tool_call>{"name":"browser.js","arguments":{"code":"100 + 20"}}</tool_call>'
        '<tool_response>{"ok":true,"result":120}</tool_response>'
        "<answer>120</answer><end>"
    )
    assert rl_rewards.reward_js_assisted_math(wrong_with_tool, "231", sandbox=_fake_sandbox) == pytest.approx(0.0)

    # Wrong calc without tool: -0.30 penalty
    wrong_no_tool = "<answer>999</answer><end>"
    assert rl_rewards.reward_js_assisted_math(wrong_no_tool, "231", sandbox=_fake_sandbox) == pytest.approx(-0.30)

    # More than 2 tool calls incurs -0.30 penalty even when answer matches
    too_many = (
        '<tool_call>{"name":"js","arguments":{"code":"100 + 20"}}</tool_call>'
        '<tool_call>{"name":"js","arguments":{"code":"100 + 20"}}</tool_call>'
        '<tool_call>{"name":"js","arguments":{"code":"17 * 13 + 10"}}</tool_call>'
        '<tool_response>{"ok":true,"result":231}</tool_response>'
        "<answer>231</answer><end>"
    )
    assert rl_rewards.reward_js_assisted_math(too_many, "231", sandbox=_fake_sandbox) == pytest.approx(0.70)

    # Dispatcher check via infer_item_task / composite_reward
    item = {"task": "js_assisted_math", "gold_str": "231"}
    assert rl_rewards.infer_item_task(item) == "js_assisted_math"
    assert rl_rewards.composite_reward(item, good, stopped=True, sandbox=_fake_sandbox) == pytest.approx(1.0)
    assert rl_runner._wants_multi_turn([item], max_turns=3) is True

    # Real Node vm sandbox fallback when sandbox=None
    if shutil.which("node"):
        assert rl_rewards.reward_js_assisted_math(good, "231") == pytest.approx(1.0)


def test_reward_stateful_multiturn_shaped_and_abstention_penalty() -> None:
    item = {
        "task": "stateful_multiturn_env",
        "turns": [
            {"expected_calls": [{"name": "fs.mkdir", "arguments": {"dir": "logs"}}]},
            {"kind": "miss_func", "expected_calls": []},
        ],
    }
    assert rl_rewards.infer_item_task(item) == "stateful_multiturn_env"
    assert rl_runner._wants_multi_turn([item], max_turns=3) is True

    # Explicit <turn> spans: both turns match + clean stop -> 0.25 + 0.25 + 0.50 = 1.00
    good_turns = (
        '<turn><tool_call>{"name":"fs.mkdir","arguments":{"dir":"logs"}}</tool_call><answer>Created.<end>'
        "<turn><answer>That tool is not available.<end>"
    )
    assert rl_rewards.reward_stateful_multiturn(good_turns, item, stopped=True) == pytest.approx(1.0)

    # Unclean stop omits +0.50 completion bonus -> 0.50
    assert rl_rewards.reward_stateful_multiturn(good_turns, item, stopped=False) == pytest.approx(0.50)

    # False tool call on miss_func turn -> +0.25 - 0.50 = -0.25
    false_call_miss_func = (
        '<turn><tool_call>{"name":"fs.mkdir","arguments":{"dir":"logs"}}</tool_call><answer>Created.<end>'
        '<turn><tool_call>{"name":"fs.delete","arguments":{"dir":"logs"}}</tool_call><answer>Deleted.<end>'
    )
    assert rl_rewards.reward_stateful_multiturn(false_call_miss_func, item, stopped=True) == pytest.approx(-0.25)

    # Single miss_param abstention turn with false tool call -> -0.50
    miss_param_item = {"task": "stateful_multiturn_env", "turns": [{"kind": "miss_param", "expected_calls": []}]}
    bad_param = '<tool_call>{"name":"crm.refund","arguments":{"order_id":"1"}}</tool_call>'
    assert rl_rewards.reward_stateful_multiturn(bad_param, miss_param_item, stopped=True) == pytest.approx(-0.50)

    # Flat transcript without <turn>: turn 0 matches (+0.25), turn 1 false call (-0.50)
    flat_bad = (
        '<tool_call>{"name":"fs.mkdir","arguments":{"dir":"logs"}}</tool_call>'
        '<tool_call>{"name":"fs.rm","arguments":{"dir":"logs"}}</tool_call>'
    )
    assert rl_rewards.reward_stateful_multiturn(flat_bad, item, stopped=True) == pytest.approx(-0.25)

    # Partial progress on 2-call episode: turn 0 matches (+0.25), turn 1 missing -> +0.25
    two_call_item = {
        "task": "stateful_multiturn_env",
        "turns": [
            {"expected_calls": [{"name": "fs.mkdir", "arguments": {"dir": "logs"}}]},
            {"expected_calls": [{"name": "fs.touch", "arguments": {"file": "a.log"}}]},
        ],
    }
    partial_flat = '<tool_call>{"name":"fs.mkdir","arguments":{"dir":"logs"}}</tool_call>'
    assert rl_rewards.reward_stateful_multiturn(partial_flat, two_call_item, stopped=True) == pytest.approx(0.25)


def test_reward_multi_turn_anti_repeat_and_configurable_penalties() -> None:
    expected = [{"name": "crm.find", "arguments": {"email": "a@b.com"}}]
    dup_trace = (
        '<tool_call>{"name":"crm.find","arguments":{"email":"a@b.com"}}</tool_call>'
        '<tool_call>{"name":"crm.find","arguments":{"email":"a@b.com"}}</tool_call>'
        "<answer>Done<end>"
    )
    # Default repeat_call_penalty=0.50 + extra_call_penalty=0.15 -> 1.0 - 0.15 - 0.50 = 0.35
    s_dup = rl_rewards.reward_multi_turn_tools(dup_trace, expected)
    assert s_dup == pytest.approx(0.35, abs=1e-6)

    # Stronger Charter v12.1 penalties via kwargs (extra_call_penalty=0.40, repeat_call_penalty=0.50) -> clamped 0.0
    s_dup_strict = rl_rewards.reward_multi_turn_tools(
        dup_trace, expected, repeat_call_penalty=0.50, extra_call_penalty=0.40
    )
    assert s_dup_strict == pytest.approx(0.10, abs=1e-6)

    # Extra key penalty configurable (e.g. 0.35)
    extra_key_trace = '<tool_call>{"name":"crm.find","arguments":{"email":"a@b.com","extra":1}}</tool_call><answer>Done<end>'
    assert rl_rewards.reward_multi_turn_tools(extra_key_trace, expected, extra_key_penalty=0.35) == pytest.approx(0.65)

    # Expected duplicates are NOT penalized as repeats
    exp_dup = [
        {"name": "crm.ping", "arguments": {"id": 1}},
        {"name": "crm.ping", "arguments": {"id": 1}},
    ]
    valid_dup_trace = (
        '<tool_call>{"name":"crm.ping","arguments":{"id":1}}</tool_call>'
        '<tool_call>{"name":"crm.ping","arguments":{"id":1}}</tool_call>'
        "<answer>Done<end>"
    )
    assert rl_rewards.reward_multi_turn_tools(valid_dup_trace, exp_dup) == pytest.approx(1.0)


def test_runspec_accepts_c12_1_fields_and_preserves_legacy_run_id() -> None:
    base = {
        "name": "legacy-test",
        "data": {"recipe": "au"},
        "model": {"family": "gpt", "preset": "9m", "context": 128},
        "optim": {"name": "adamw", "lr": 1e-4},
    }
    r_base = spec_mod.RunSpec.from_dict(base)
    r_new = spec_mod.RunSpec.from_dict(
        {
            **base,
            "optim": {**base["optim"], "deltanet_decay_lr_scale": 0.1},
            "rl": {
                "mode": "simpo",
                "nll_anchor_coef": 0.25,
                "ref_kl_beta": 0.1,
                "repeat_call_penalty": 0.5,
                "extra_call_penalty": 0.4,
                "extra_key_penalty": 0.35,
            },
        }
    )
    r_new.check_backend("torch")
    assert r_new.optim.deltanet_decay_lr_scale == 0.1
    assert r_new.rl is not None
    assert r_new.rl.nll_anchor_coef == 0.25
    assert r_new.rl.ref_kl_beta == 0.1
    assert r_new.rl.extra_call_penalty == 0.4
    assert r_new.rl.extra_key_penalty == 0.35
    assert r_new.rl.repeat_call_penalty == 0.5
    assert r_base.run_id != r_new.run_id
    assert json.loads(r_base.canonical())["optim"] == {"lr": 1e-4, "name": "adamw"}
