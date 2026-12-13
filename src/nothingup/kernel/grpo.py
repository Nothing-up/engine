"""GRPO for a harness turn: group-relative policy optimisation on the model's own tool/think trajectories.

This is the harness-adapters idea from the HF post (RL inside your own harness on your own task distribution),
implemented on the fleet's own machinery rather than the blog's LoRA-on-a-27B recipe: full weights (no adapter, which
is pointless below 50m parameters), reward = the harness's own pass/fail plus a length penalty, and the trajectories
are the multi-turn `agent_loop.run_turn` rolls the browser tools already run.

The math is DeepSeekMath's GRPO (arXiv:2402.03300), reduced to what a small model can use:

- **group** G completions are sampled per prompt (temperature > 0);
- the **advantage** is the reward normalised within its group: (r - mean(G)) / std(G);
- the **policy objective** is -mean_i [ A_i * mean_t log pi(token_{i,t} | prefix) ], i.e. push up the log-likelihood
  of the tokens that produced an above-average reward and push down the rest, per token;
- a **KL penalty** to a frozen reference model keeps the policy from drifting off its pretrained shape: the k3
  estimator k3(x) = exp(x) - x - 1 with x = log pi - log pi_ref, summed per token, times `kl_beta`.

The reference model is the checkpoint the voyage was seeded from, frozen (`stop_gradient`), so the first GRPO step
has a target and later steps have something to stay near.

What is validated here, honestly: the pure parts — advantage normalisation, the k3 KL, the objective, the reward —
are unit-tested with no GPU and no store (tests/kernel/test_grpo.py). The MLX rollout and step (`sample_turn`, `grpo_step`)
are written to run against the same `model` forward the trainer uses; they recompute the policy's log-likelihoods
WITH the gradient (the sampled logps are detached), which is the piece a smoke run on the Mac must confirm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from nothingup.kernel import protocols as marks

# ---------------------------------------------------------------- the pure math


def group_advantage(rewards: list[float]) -> list[float]:
    """(r - mean) / std over the group, with the std floored so an all-equal group gives zero advantage rather
    than a division by zero. One group = the G completions of one prompt."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var) if var > 1e-12 else 1.0
    return [(r - mean) / std for r in rewards]


def k3_kl(logp: float, ref_logp: float) -> float:
    """The per-token unbiased KL estimator GRPO uses: exp(x) - x - 1 with x = log pi - log pi_ref. Always >= 0,
    and zero exactly where the two policies agree. Summed over a sequence's tokens it is the sequence's KL."""
    x = logp - ref_logp
    return math.exp(x) - x - 1.0


def per_sequence_objective(logps: list[float], ref_logps: list[float], advantage: float, kl_beta: float) -> float:
    """One sequence's contribution to the loss the step minimises: the (negative) policy gradient, plus the KL.

    -sum_t logp_t is the cross-entropy the step lowers for the tokens that beat their group's average and raises
    for the rest, weighted by the advantage; the KL term is added per token. `kl_beta` is the paper's beta.
    """
    if not logps:
        return 0.0
    policy = sum(logps) / len(logps)
    kl = sum(k3_kl(lp, rp) for lp, rp in zip(logps, ref_logps, strict=True)) / len(logps)
    return -advantage * policy + kl_beta * kl


def group_objectives(
    rewards: list[float], logps_by_seq: list[list[float]], ref_logps_by_seq: list[list[float]], kl_beta: float
) -> list[float]:
    """The per-sequence objectives for a batch grouped by prompt: `rewards` is flattened over prompts, and
    `logps_by_seq`/`ref_logps_by_seq` are the flattened token log-likelihoods in the same order."""
    advantages = group_advantage(rewards)
    return [
        per_sequence_objective(lp, rp, adv, kl_beta)
        for lp, rp, adv in zip(logps_by_seq, ref_logps_by_seq, advantages, strict=True)
    ]


# ---------------------------------------------------------------- the reward


def turn_reward(item: dict, got: dict, n_tokens: int, *, length_coef: float = 0.0, max_new: int = 1) -> float:
    """The harness's own verdict, made a scalar: 1.0 when the turn is right (first move and answer), minus a length
    penalty in [0, length_coef] on how many pieces the ship wrote. `length_coef` is the blog's "fewer tokens" dial:
    zero gives pure accuracy, positive trades a little accuracy for shorter thinking/tool chains.

    The verdict reuses the browser tools' own graders, so the reward is the same definition the eval receipts use.
    """
    from nothingup.kernel import protocols

    browser_tools = protocols.require_hook("eval_browser_tools_mod")()

    right = 1.0 if (browser_tools.first_right(item, got) and browser_tools.answer_right(item, got)) else 0.0
    length = n_tokens / max(1, max_new) if max_new else 0.0
    return right - length_coef * length


# ---------------------------------------------------------------- the rollout


@dataclass
class Rollout:
    """One sampled turn: what the ship wrote (as the tokens and their log-likelihoods under the policy, one entry
    per `write` call the loop made), the loop's verdict, and the scalar reward."""

    got: dict
    record: list = field(default_factory=list)  # [(prefix_ids, written_ids, logps), ...]
    reward: float = 0.0
    n_tokens: int = 0


def _closed(wrote: str, stopped: bool) -> str:
    """The same re-append the browser tools use: an open call gets its close mark back, anything else its end mark."""
    if not stopped:
        return wrote
    if wrote.rfind(marks.TOOL_CALL_OPEN) > wrote.rfind(marks.TOOL_CALL_CLOSE):
        return wrote + marks.TOOL_CALL_CLOSE
    return wrote + marks.END


def sample_ids(model, tok, prefix_ids: list[int], *, context: int, temperature: float, max_new: int,
               stops=(), seed: int = 0) -> tuple[list[int], list[float], bool]:
    """Sample up to `max_new` pieces after `prefix_ids`, recording each piece's logp under the policy.

    The one sampler both rollouts use: `sample_turn` re-encodes a growing turn text each call, the reasoning
    rollout keeps a single prefix. Returns (written, logps, stopped), where `stopped` means it wrote a stop piece.
    """
    import mlx.core as mx

    stop_set = {int(i) for i in stops}
    key = mx.random.key(seed)
    out: list[int] = []
    logps: list[float] = []
    for i in range(max_new):
        x = mx.array([(prefix_ids + out)[-context:]])
        logits = model(x)[0, -1].astype(mx.float32)
        z = logits / temperature
        logp = z - mx.logsumexp(z, axis=-1, keepdims=True)
        if temperature == 0:
            token = int(mx.argmax(logp).item())  # type: ignore[arg-type]
        else:
            token = int(mx.random.categorical(logp, key=mx.random.split(key, max_new)[i]).item())  # type: ignore[arg-type]
        logps.append(float(logp[token].item()))  # type: ignore[arg-type]
        out.append(token)
        if token in stop_set:
            return out, logps, True
    return out, logps, False


def sample_turn(model, tok, item, world, *, context: int, temperature: float, max_new: int,
                max_calls: int = 4, check_call=None, news_name=None, think: str = "on", seed: int = 0,
                tools_block: str = "") -> Rollout:
    """Sample one full multi-turn trajectory for `item`, recording every token the policy wrote and its logp.

    The `write` callback the loop calls is a temperature sampler: at each step it draws the next piece from
    softmax(logits / T) and records log pi(piece). The loop (agent_loop.run_turn) drives the tool calls and feeds
    results back, so this is the same turn the browser evaluator grades, but sampled instead of greedy and with the
    policy's own log-likelihoods attached for the gradient.
    """
    stops = [i for mk in (marks.TOOL_CALL_CLOSE, marks.END, marks.TOOL_RESPONSE_OPEN)
             if len(ids := tok.encode(mk)) == 1 for i in ids]  # fmt: skip
    stop_set = set(stops)
    record: list[tuple[list[int], list[int], list[float]]] = []

    def write(text: str) -> tuple[str, bool]:
        ids = [tok.eos_id] + tok.encode(text)
        out, logps, stopped = sample_ids(
            model, tok, ids, context=context, temperature=temperature, max_new=max_new,
            stops=stop_set, seed=seed + len(record),
        )
        record.append((ids, out, logps))
        return _closed(tok.decode(out), stopped), stopped

    from nothingup.kernel import protocols

    agent_loop = protocols.require_hook("agent_loop_mod")()

    got = agent_loop.run_turn(
        item, write, world,
        tools_block=tools_block, max_calls=max_calls, check_call=check_call, news_name=news_name, think=think,
    )
    n_tokens = sum(len(out) for _, out, _ in record)
    return Rollout(got=got, record=record, reward=0.0, n_tokens=n_tokens)


def reasoning_rollout(model, tok, item, *, context: int, temperature: float, max_new: int,
                      length_coef: float = 0.0, clean: str = "marks-v1", seed: int = 0) -> Rollout:
    """Sample one reasoning chain and reward it: 1.0 if the answer is right, minus a short-chain penalty.

    The prefix is the reasoning evaluator's own ask (`<question>Q<think>`), so the reward is the same definition the
    `reasoning` eval receipts use: the chain is right when its answer matches the item's gold after `norm`. This is
    the first target of Path A because it needs no tool world and no JS sandbox: just the held-out chains.
    """
    from nothingup.kernel import protocols

    reasoning_eval = protocols.require_hook("eval_reasoning_mod")()

    prefix = [tok.eos_id] + tok.encode(reasoning_eval.asked(str(item["prompt"]), True, clean))
    end_id = tok.encode(marks.END)
    stops = [end_id[0]] if len(end_id) == 1 else []
    out, logps, _stopped = sample_ids(
        model, tok, prefix, context=context, temperature=temperature, max_new=max_new, stops=stops, seed=seed,
    )
    ans, _thought = reasoning_eval.answer_of(tok.decode(out), think=True)
    right = reasoning_eval.norm(ans) == reasoning_eval.norm(str(item.get("answer") or ""))
    n = len(out)
    reward = (1.0 if right else 0.0) - length_coef * (n / max(1, max_new))
    return Rollout(
        got={"answer": ans, "right": right, "key": item.get("key")},
        record=[(prefix, out, logps)],
        reward=reward,
        n_tokens=n,
    )


def ref_logps(model, tok, record, context: int) -> list[list[float]]:
    """The reference model's log-likelihood for each token the policy wrote, one forward per `write` call.

    For a prefix P and written tokens O, the model's logits at position len(P)+j-1 predict O[j]; the reference is
    read off those positions under `stop_gradient`, so it contributes no gradient. This is the same per-token
    sequence `logps` has, under the frozen policy, so the k3 KL is a per-token difference.
    """
    import mlx.core as mx

    out: list[list[float]] = []
    for ids, written, _ in record:
        if not written:
            out.append([])
            continue
        seq = (ids + written)[-context:]
        start = len(seq) - len(written)
        logits = mx.stop_gradient(model(mx.array([seq]))[0]).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        out.append([float(lp[start + j - 1, t].item()) for j, t in enumerate(written)])  # type: ignore[arg-type]
    return out


def _policy_logps(mdl, tok, record, context: int) -> list:
    """The policy's log-likelihood for each token it wrote, recomputed WITH the graph (the sampled values are
    detached). This is the piece the gradient flows through: forward the model on the exact prefix+written
    sequence and gather the logp of each written token, so `grpo_step`'s loss is differentiable w.r.t. the weights.
    """
    import mlx.core as mx

    out = []
    for ids, written, _ in record:
        if not written:
            out.append(mx.zeros((0,)))
            continue
        seq = (ids + written)[-context:]
        start = len(seq) - len(written)
        logits = mdl(mx.array([seq]))[0].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picks = mx.stack([lp[start + j - 1, t] for j, t in enumerate(written)])
        out.append(picks)
    return out


def grpo_step(model, ref, tok, items, world=None, cfg: dict | None = None, *, step: int = 0, seed: int = 0,
              opt=None, rollout_fn=None, context: int | None = None) -> dict:
    """One GRPO update: sample a group per item, grade them, and step the policy.

    `cfg` keys: group, temperature, max_new, kl_beta, length_penalty, context, max_calls, think; used only when
    `rollout_fn` is not given (the harness default below). `rollout_fn(item, g) -> Rollout` is the plug: a rollout
    sets `record`, `n_tokens` and `reward`, and the rest of the step is the same for the browser turn or the
    reasoning chain. `opt` is the fleet's optimizer (None only for a smoke run: the gradients are then returned,
    not applied). Returns the metrics to log.
    """
    import mlx.core as mx
    import mlx.nn as nn

    cfg = cfg or {}
    group = int(cfg.get("group", 8))
    kl_beta = float(cfg.get("kl_beta", 0.04))
    context = int(context or cfg.get("context") or 1024)

    if rollout_fn is None:
        temperature = float(cfg.get("temperature", 1.0))
        max_new = int(cfg.get("max_new", 96))
        length_coef = float(cfg.get("length_penalty", 0.0))
        max_calls = int(cfg.get("max_calls", 4))
        assert world is not None

        def _default_rollout(item, g):
            r = sample_turn(
                model, tok, item, world(item), context=context, temperature=temperature, max_new=max_new,
                max_calls=max_calls, check_call=cfg.get("check_call"), news_name=cfg.get("news_name"),
                think=cfg.get("think", "on"), seed=seed + g, tools_block=cfg.get("tools_block", ""),
            )
            r.reward = turn_reward(item, r.got, r.n_tokens, length_coef=length_coef, max_new=max_new)
            return r

        rollout_fn = _default_rollout

    rollouts: list[Rollout] = [rollout_fn(item, g) for item in items for g in range(group)]
    rewards: list[float] = [r.reward for r in rollouts]
    advantages = group_advantage(rewards)
    # the reference's log-likelihoods, per rollout, flattened over the write calls in rollout order
    ref_rows = [[rp for row in ref_logps(ref, tok, r.record, context) for rp in row] for r in rollouts]

    def loss_fn(mdl):
        objs = []
        for r, ref_row, adv in zip(rollouts, ref_rows, advantages, strict=True):
            calls = _policy_logps(mdl, tok, r.record, context)
            flat = mx.concatenate([c for c in calls if c.size > 0]) if calls else mx.zeros((0,))
            if flat.size == 0 or not ref_row:
                continue
            ref_arr = mx.array(ref_row)
            pol = flat.mean()
            kl = mx.mean(mx.exp(flat - ref_arr) - (flat - ref_arr) - 1.0)
            objs.append(-adv * pol + kl_beta * kl)
        return mx.mean(mx.stack(objs)) if objs else mx.array(0.0)

    vg = nn.value_and_grad(model, loss_fn)
    value, grads = vg(model)
    if opt is not None:
        opt.update(model, grads)

    kl = sum(k3_kl(lp, rp) for r, ref_row in zip(rollouts, ref_rows, strict=True)
             for lp, rp in zip([lp for _, _, lps in r.record for lp in lps], ref_row, strict=True))
    n = max(1, sum(len(r.record) for r in rollouts) or 1)
    return {
        "grpo/reward_mean": float(sum(rewards) / max(1, len(rewards))),
        "grpo/advantage_abs_mean": float(sum(abs(a) for a in advantages) / max(1, len(advantages))),
        "grpo/loss": float(value.item()),
        "grpo/kl_mean": float(kl / n),
        "grpo/group": group,
    }
