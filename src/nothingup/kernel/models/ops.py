"""What the evaluators ask of a model, on either backend: numpy in, numpy out.

Each function's MLX branch is the code the evaluators ran before the PyTorch backend existed, moved here
unchanged, so an MLX voyage's scores are what they were; the torch branch computes the same quantity in
PyTorch, under no_grad, on the model's device. A model is torch when it says so (`backend = "torch"`,
thorp/models/gpt_torch.py); anything else (Nothing Up's MLX GPT, the outside models of smoking_qwen.py and
outside_deck.py) is MLX. MLX is imported only when an MLX model is read, so a CUDA box needs none.
"""

from __future__ import annotations

import contextlib

import numpy as np


def is_torch(model) -> bool:
    return getattr(model, "backend", "mlx") == "torch"


@contextlib.contextmanager
def _reading(model):
    import torch

    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield torch
    finally:
        model.train(was)


def _np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def attention_patterns(model, toks) -> list[np.ndarray]:
    """Every head's attention weights: a list per layer of (batch, heads, time, time)."""
    if is_torch(model):
        with _reading(model):
            return [_np(p) for p in model.attention_patterns(toks)]
    import mlx.core as mx

    out = []
    for p in model.attention_patterns(mx.array(toks)):
        mx.eval(p)
        out.append(np.array(p))
    return out


def hidden(model, toks) -> list[np.ndarray]:
    """The residual stream after each layer, float32: a list of (batch, time, width)."""
    if is_torch(model):
        with _reading(model):
            return [_np(h) for h in model.hidden(toks)]
    import mlx.core as mx

    hs = model.hidden(mx.array(toks))
    mx.eval(hs)
    return [np.array(h.astype(mx.float32)) for h in hs]


def pooled_hidden(model, toks, mask: np.ndarray | None = None) -> np.ndarray:
    """(batch, layers, width): the residual stream after each layer, averaged over time (over the positions
    where `mask`, (batch, time, 1), is 1, when given)."""
    if is_torch(model):
        with _reading(model) as torch:
            hs = model.hidden(toks)
            if mask is None:
                f = torch.stack([h.float().mean(dim=1) for h in hs], dim=1)
            else:
                mm = torch.as_tensor(mask, dtype=torch.float32, device=model.device)
                f = torch.stack([(h.float() * mm).sum(dim=1) / mm.sum(dim=1) for h in hs], dim=1)
            return _np(f)
    import mlx.core as mx

    hs = model.hidden(mx.array(toks))
    if mask is None:
        feats = mx.stack([h.astype(mx.float32).mean(axis=1) for h in hs], axis=1)
    else:
        mm = mx.array(mask)
        feats = mx.stack(
            [(h.astype(mx.float32) * mm).sum(axis=1) / mm.sum(axis=1) for h in hs], axis=1
        )
    mx.eval(feats)
    return np.array(feats)


_LOGIT_CHUNK_TOKENS = 512


def _chunked_ce_and_top(model, x, yt, *, need_top: bool, torch):
    """Memory-bounded exact cross-entropy (+ optional top-1 match) via `forward_hidden` + sliced `project_logits`.

    Cuts peak logit memory on 100K-vocab 4K/8K `niah_bpb` evals by ~55x (11 GiB -> ~200 MiB) with bit-identical math.
    """
    if hasattr(model, "forward_hidden") and hasattr(model, "project_logits"):
        h = model.forward_hidden(x)
        T = int(h.shape[1])
        ce_parts = []
        top_parts = []
        for s in range(0, T, _LOGIT_CHUNK_TOKENS):
            e = min(T, s + _LOGIT_CHUNK_TOKENS)
            lg = model.project_logits(h[:, s:e, :]).float()
            ys = yt[:, s:e]
            ce_parts.append(torch.nn.functional.cross_entropy(lg.transpose(1, 2), ys, reduction="none"))
            if need_top:
                top_parts.append(lg.argmax(dim=-1) == ys)
        ce = torch.cat(ce_parts, dim=1)
        top = torch.cat(top_parts, dim=1) if need_top else None
        return ce, top
    logits = model(x).float()
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), yt, reduction="none")
    top = (logits.argmax(dim=-1) == yt) if need_top else None
    return ce, top


def token_ce(model, x, y) -> np.ndarray:
    """(batch, time) nats: the cross-entropy of each target y[b, t] after x[b, :t + 1]."""
    if is_torch(model):
        with _reading(model) as torch:
            yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=model.device)
            ce, _ = _chunked_ce_and_top(model, x, yt, need_top=False, torch=torch)
            return _np(ce)
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(mx.array(x)).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, mx.array(y), reduction="none")
    mx.eval(ce)
    return np.array(ce)


def token_ce_top(model, x, y) -> tuple[np.ndarray, np.ndarray]:
    """(batch, time) nats on y, as token_ce, and whether y was the likeliest piece there (27 November: the needle
    test's exact recall)."""
    if is_torch(model):
        with _reading(model) as torch:
            yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=model.device)
            ce, top = _chunked_ce_and_top(model, x, yt, need_top=True, torch=torch)
            return _np(ce), _np(top)
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(mx.array(x)).astype(mx.float32)
    yt = mx.array(y)
    ce = nn.losses.cross_entropy(logits, yt, reduction="none")
    top = mx.argmax(logits, axis=-1) == yt
    mx.eval(ce, top)
    return np.array(ce), np.array(top)


def log_probs(model, x) -> np.ndarray:
    """(batch, time, vocab) log-probabilities of the next piece."""
    if is_torch(model):
        with _reading(model) as torch:
            return _np(torch.log_softmax(model(x).float(), dim=-1))
    import mlx.core as mx

    logits = model(mx.array(x)).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    return np.array(lp)


def token_stats(model, x, y, qmask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per predicted position: the entropy, the loss on y, and the probability on the pieces in qmask."""
    if is_torch(model):
        with _reading(model) as torch:
            logp = torch.log_softmax(model(x).float(), dim=-1)
            p = logp.exp()
            qm = torch.as_tensor(qmask.astype(np.float32), device=model.device)
            yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=model.device)
            h = -(p * logp).sum(dim=-1)
            ce = -logp.gather(-1, yt[..., None])[..., 0]
            return _np(h), _np(ce), _np((p * qm).sum(dim=-1))
    import mlx.core as mx

    qm = mx.array(qmask.astype(np.float32))
    lg = model(mx.array(x)).astype(mx.float32)
    logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    p = mx.exp(logp)
    h = -(p * logp).sum(axis=-1)
    ce = -mx.take_along_axis(logp, mx.array(y)[..., None], axis=-1)[..., 0]
    pq = (p * qm).sum(axis=-1)
    mx.eval(h, ce, pq)
    return np.array(h), np.array(ce), np.array(pq)


def lens_log_probs(model, toks, pos: int = -1) -> list[np.ndarray]:
    """Per layer, the logit lens at one position: log-probabilities (batch, vocab) read off the residual
    stream after that layer through the final norm and the tied output layer."""
    if is_torch(model):
        with _reading(model) as torch:
            return [
                _np(torch.log_softmax(model.lens(h[:, pos, :]).float(), dim=-1))
                for h in model.hidden(toks)
            ]
    import mlx.core as mx

    out = []
    for h in model.hidden(mx.array(toks)):
        lg = model.tok.as_linear(model.ln_f(h[:, pos, :])).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        mx.eval(lp)
        out.append(np.array(lp))
    return out


def softmax_top(model, x, top: int) -> tuple[np.ndarray, np.ndarray]:
    """For one sequence (1, time): the next-piece probabilities (time, vocab) and the `top` likeliest
    pieces at each position (time, top), likeliest first."""
    if is_torch(model):
        with _reading(model) as torch:
            probs = torch.softmax(model(x)[0].float(), dim=-1)
            return _np(probs), torch.argsort(-probs, dim=-1)[:, :top].cpu().numpy()
    import mlx.core as mx

    logits = model(mx.array(x))[0].astype(mx.float32)
    probs = mx.softmax(logits, axis=-1)
    top_ = mx.argsort(-probs, axis=-1)[:, :top]
    mx.eval(probs, top_)
    return np.array(probs), np.array(top_)


def last_logits(model, x) -> np.ndarray:
    """(batch, vocab) float32: the logits at the last position (torch only; the MLX samplers keep their
    own code, keyed by MLX's generator)."""
    with _reading(model):
        return _np(model(x)[:, -1])


# ---------------------------------------------------------------- generation with a key/value cache
#
# 11 November (the architecture audit, item 5): every evaluator that writes (samples, laws, arc, ifeval, answers)
# ran one full forward pass over the whole window for every piece it wrote, at batch 1, the logits copied to numpy
# each time. The Decoder below gives the same last-position logits from a key/value cache: the prompt is read once,
# in one forward pass, and each later piece costs one position. The samplers keep their own code and their own draws
# (MLX's keys, numpy's generator), so only where the logits come from changes.
#
# Used for GREEDY writing only. On a tiny model the cached and full passes give the same pieces, greedy and sampled,
# on both backends (tests/kernel/test_offline_eval.py). On the 1m's own checkpoint in bf16 the logits differ by up to 0.3
# (a unit or two in bf16's last place at that size): greedy still wrote the same 7 x 200 pieces, but 6 of 7
# temperature-0.8 continuations parted within 200 pieces. So a sampled loop (laws, samples at 0.8, ARC's second
# attempt) keeps the full pass, `Decoder(..., cache=False)`, and its numbers stay what they were.
#
# The cache is exact only while the whole sequence fits the context: past it the old code slides a window, so every
# position moves and nothing cached is valid. There, and for any model that is not our GPT (the outside models), it
# falls back to the old full forward pass on the window, call for call. NOTHINGUP_GENERATE_CACHE=0 forces that path.


def _cacheable(model) -> bool:
    import dataclasses
    import os

    from nothingup.kernel.models import registry

    if os.environ.get("NOTHINGUP_GENERATE_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    # Native model-owned caching (24 November): every PyTorch GPT and GPTExt now implements `new_cache()` +
    # `forward_step()`, covering attention, GQA, QK-norm, SwiGLU, RMSNorm, Mamba-2, DeltaNet/KDA, hybrid
    # layouts, sliding windows, sandwich norm, value residual, loop, and share with zero duplicated code!
    if is_torch(model) and hasattr(model, "new_cache") and hasattr(model, "forward_step"):
        return True
    from nothingup.kernel.models.gpt_mlx import GPT

    if type(model) is not GPT:
        return False
    cfg = getattr(model, "cfg", None)
    if cfg is None or getattr(cfg, "ext", ""):
        return False
    defaults = {f.name: f.default for f in dataclasses.fields(registry.GPTConfig)}
    if any(getattr(cfg, k, defaults[k]) != defaults[k] for k in registry.HULL_SWITCHES):
        return False
    if getattr(cfg, "positions", "learned") not in ("learned", "rope") or getattr(model, "loop", 1) != 1:
        return False
    return all(getattr(b, "attn", None) is not None for b in getattr(model, "layers", ()))


class Decoder:
    """seqs -> the logits after each sequence's last piece, (batch, vocab) float32: an mx.array for an MLX model,
    numpy for a torch one, exactly what the old loops computed from `model(window)[:, -1]` (to float tolerance:
    one query against the cache is not the same kernel as the full causal pass, so the last bits can differ).

    Call it with the sequences grown by one piece each since the last call (all the same length), as a writing
    loop does; anything else (the first call, a new batch, sequences that do not extend the last ones) reads the
    sequences afresh. `cached` says whether the cache is in use at all."""

    def __init__(self, model, context: int, cache: bool = True):
        self.model, self.context = model, int(context)
        self.cached = cache and _cacheable(model)
        self.kv: list | None = None
        self.n = 0
        self.last: list[int] = []

    def __call__(self, seqs):
        lens = {len(s) for s in seqs}
        n = lens.pop() if len(lens) == 1 else 0
        if not self.cached or n == 0 or n > self.context:
            self.kv = None
            return self._full([list(s)[-self.context:] for s in seqs])
        grown = (
            self.kv is not None
            and n == self.n + 1
            and len(seqs) == len(self.last)
            and all(s[self.n - 1] == t for s, t in zip(seqs, self.last, strict=True))
        )
        if grown:
            out = self._step([[s[-1]] for s in seqs], self.n)
        else:
            self.kv = None
            out = self._step([list(s) for s in seqs], 0)
        self.n, self.last = n, [s[-1] for s in seqs]
        return out

    def _full(self, windows):
        if is_torch(self.model):
            return last_logits(self.model, windows)
        import mlx.core as mx

        return self.model(mx.array(windows))[:, -1].astype(mx.float32)

    def _step(self, toks, offset: int):
        return (self._step_torch if is_torch(self.model) else self._step_mlx)(toks, offset)

    def _step_mlx(self, toks, offset: int):
        """GPT.__call__ of gpt_mlx.py, the new positions only, their keys and values joined to the cache's."""
        import mlx.core as mx

        m = self.model
        t = mx.array(toks)
        B, T = t.shape
        x = m.tok(t)
        if not m.rotary:
            x = x + m.pos(mx.arange(offset, offset + T))
        kv = []
        for i, b in enumerate(m.layers):
            a = b.attn
            h = b.ln1(x)
            if a.kv_heads == a.heads:
                q, k, v = mx.split(a.qkv(h), 3, axis=-1)
            else:
                q, k, v = a.q_proj(h), a.k_proj(h), a.v_proj(h)
            q = q.reshape(B, T, a.heads, a.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, a.kv_heads, a.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, a.kv_heads, a.head_dim).transpose(0, 2, 1, 3)
            if a.rope is not None:
                q, k = a.rope(q, offset=offset), a.rope(k, offset=offset)
            if self.kv is not None:
                pk, pv = self.kv[i]
                k, v = mx.concatenate([pk, k], axis=2), mx.concatenate([pv, v], axis=2)
            y = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=a.head_dim**-0.5, mask="causal" if T > 1 else None
            )
            x = x + a.proj(y.transpose(0, 2, 1, 3).reshape(B, T, -1))
            x = x + b.mlp(b.ln2(x))
            kv.append((k, v))
        logits = m.tok.as_linear(m.ln_f(x))[:, -1].astype(mx.float32)
        mx.eval(logits, kv)
        self.kv = kv
        return logits

    def _step_torch(self, toks, offset: int):
        """Native model-owned incremental cached step (supports GPT and all GPTExt hybrid/SSM/GQA hulls)."""
        m = self.model
        with _reading(m):
            if self.kv is None or offset == 0:
                self.kv = m.new_cache()
            logits = m.forward_step(toks, self.kv)
            return _np(logits[:, -1])


def batched_generate_torch(
    model,
    prompts: list[list[int]],
    max_new: int,
    context: int,
    *,
    stop_ids: set[int] | tuple[int, ...] = (),
    stop_sequences: tuple[tuple[int, ...], ...] = (),
    temperature: float = 0.0,
    seed: int = 0,
    pad_id: int = 0,
    logit_processor=None,
    group_size: int = 1,
    cache_state: tuple | None = None,
    return_state: bool = False,
    include_stop_token: bool = False,
    return_logps: bool = False,
):
    """Left-padded, KV/SSM-cached batched generation on PyTorch (20-100x faster evals & GRPO rollouts).

    Handles variable-length prompts in one GPU batch by left-padding shorter prompts with `pad_id`,
    supplying exact per-row `position_ids` (starting at 0 for each prompt's first real token) and an
    attention mask + `valid_mask` that prevents real tokens and recurrent DeltaNet/Mamba states
    from advancing on left-pad or post-`<end>` positions.

    Upgrades (Rocket RLVR):
    - `include_stop_token=True`: appends sampled `<end>` stop tokens to `outs[b]` so RL/SimPO
      puts policy gradient on `<end>` itself.
    - `return_logps=True`: returns per-token sampling log-probabilities (`list[list[float]]`)
      directly from the rollout pass for Truncated Importance Sampling & zero-redundant-forward
      PPO epoch 0.
    """
    import inspect

    import torch
    import torch.nn.functional as F

    if not prompts:
        if return_state and return_logps:
            return [], [], None, []
        if return_state:
            return [], [], None
        if return_logps:
            return [], [], []
        return [], []
    stops = {int(s) for s in stop_ids}
    stop_seqs = tuple(tuple(int(t) for t in seq) for seq in stop_sequences if seq)
    G = max(1, int(group_size))
    B_in = len(prompts)
    dev = model.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    _accepts_valid_mask = "valid_mask" in inspect.signature(model.forward_step).parameters

    if cache_state is not None:
        cache, prev_valid, prev_pos = cache_state
        trimmed = [list(p) for p in prompts]
        lens = [len(p) for p in trimmed]
        max_p = max(lens)
        pad_lens = [max_p - ln for ln in lens]
        inp = torch.full((B_in, max_p), int(pad_id), dtype=torch.long, device=dev)
        pos = torch.zeros((B_in, max_p), dtype=torch.long, device=dev)
        valid_new = torch.zeros((B_in, max_p), dtype=torch.bool, device=dev)
        for b, (seq, pl) in enumerate(zip(trimmed, pad_lens, strict=True)):
            if seq:
                inp[b, pl:] = torch.tensor(seq, dtype=torch.long, device=dev)
                pos[b, pl:] = prev_pos[b] + torch.arange(len(seq), dtype=torch.long, device=dev)
                valid_new[b, pl:] = True
        old_k = prev_valid.shape[1]
        q_idx = torch.arange(max_p, device=dev)[:, None]
        k_idx = torch.arange(max_p, device=dev)[None, :]
        causal_new = k_idx <= q_idx
        new_part = causal_new[None, :, :] & valid_new[:, None, :]
        old_part = prev_valid[:, None, :].expand(B_in, max_p, old_k)
        prefill_mask = torch.cat([old_part, new_part], dim=-1)
        # Ensure pad query rows attend to themselves so softmax never sees an all-False row
        diag = torch.eye(max_p, dtype=torch.bool, device=dev)[None, :, :]
        prefill_mask[:, :, old_k:] = prefill_mask[:, :, old_k:] | diag
        prefill_mask = prefill_mask.unsqueeze(1)
        valid_keys = torch.cat([prev_valid, valid_new], dim=1)
        cur_pos = prev_pos + torch.tensor(lens, dtype=torch.long, device=dev)
        prefill_valid = valid_new
    else:
        trimmed = [list(p)[-context:] for p in prompts]
        lens = [len(p) for p in trimmed]
        max_p = max(lens)
        pad_lens = [max_p - ln for ln in lens]
        inp = torch.full((B_in, max_p), int(pad_id), dtype=torch.long, device=dev)
        pos = torch.zeros((B_in, max_p), dtype=torch.long, device=dev)
        valid = torch.zeros((B_in, max_p), dtype=torch.bool, device=dev)
        for b, (seq, pl) in enumerate(zip(trimmed, pad_lens, strict=True)):
            inp[b, pl:] = torch.tensor(seq, dtype=torch.long, device=dev)
            pos[b, pl:] = torch.arange(len(seq), dtype=torch.long, device=dev)
            valid[b, pl:] = True

        # Build causal + pad-exclusion mask for prefill: (B_in, 1, max_p, max_p)
        q_idx = torch.arange(max_p, device=dev)[:, None]
        k_idx = torch.arange(max_p, device=dev)[None, :]
        causal = k_idx <= q_idx
        prefill_mask = causal[None, :, :] & valid[:, None, :]
        # Ensure pad rows attend to themselves so softmax never sees an all-False row (NaN)
        diag = torch.eye(max_p, dtype=torch.bool, device=dev)[None, :, :]
        prefill_mask = (prefill_mask | diag).unsqueeze(1)
        cache = model.new_cache()
        valid_keys = valid
        cur_pos = torch.tensor(lens, dtype=torch.long, device=dev)
        prefill_valid = valid

    B = B_in * G
    outs: list[list[int]] = [[] for _ in range(B)]
    out_logps: list[list[float]] = [[] for _ in range(B)]
    finished = [False] * B

    with _reading(model):
        step_kw = {"valid_mask": prefill_valid} if _accepts_valid_mask else {}
        logits = model.forward_step(inp, cache, attn_mask=prefill_mask, position_ids=pos, **step_kw)[:, -1].float()
        if G > 1:
            cache = cache.repeat_interleave(G)
            logits = logits.repeat_interleave(G, dim=0)
            valid_keys = valid_keys.repeat_interleave(G, dim=0)
            cur_pos = cur_pos.repeat_interleave(G)
        for step_idx in range(max_new):
            if logit_processor is not None:
                logits = logit_processor(step_idx, outs, logits)
            if temperature <= 0.0:
                nxt = torch.argmax(logits, dim=-1)
                tok_lps = F.log_softmax(logits, dim=-1).gather(-1, nxt.unsqueeze(-1)).squeeze(-1) if return_logps else None
            else:
                scaled = logits / float(temperature)
                probs = torch.softmax(scaled, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                # Raw policy log-prob (unscaled logits) so sampler_logps matches learner batched_completion_logps
                tok_lps = F.log_softmax(logits, dim=-1).gather(-1, nxt.unsqueeze(-1)).squeeze(-1) if return_logps else None
            nxt_list = nxt.tolist()
            lp_list = tok_lps.tolist() if tok_lps is not None else None
            step_valid_list = [False] * B
            for b, tok_id in enumerate(nxt_list):
                if finished[b]:
                    continue
                if tok_id in stops:
                    if include_stop_token:
                        outs[b].append(int(tok_id))
                        if lp_list is not None:
                            out_logps[b].append(float(lp_list[b]))
                    finished[b] = True
                else:
                    outs[b].append(int(tok_id))
                    if lp_list is not None:
                        out_logps[b].append(float(lp_list[b]))
                    if stop_seqs and any(
                        len(outs[b]) >= len(seq) and tuple(outs[b][-len(seq) :]) == seq for seq in stop_seqs
                    ):
                        finished[b] = True
                    else:
                        step_valid_list[b] = True
            if all(finished):
                break
            step_valid = torch.tensor(step_valid_list, dtype=torch.bool, device=dev)
            valid_keys = torch.cat([valid_keys, step_valid[:, None]], dim=1)
            step_mask = valid_keys[:, None, None, :]  # (B, 1, 1, T_k)
            # Ensure finished rows still attend to at least one key so softmax stays finite
            step_pos = cur_pos[:, None]
            cur_pos = cur_pos + step_valid.long()
            dec_kw = {"valid_mask": step_valid[:, None]} if _accepts_valid_mask else {}
            logits = model.forward_step(nxt[:, None], cache, attn_mask=step_mask, position_ids=step_pos, **dec_kw)[:, -1].float()
    if return_state and return_logps:
        return outs, finished, (cache, valid_keys, cur_pos), out_logps
    if return_state:
        return outs, finished, (cache, valid_keys, cur_pos)
    if return_logps:
        return outs, finished, out_logps
    return outs, finished


def _truncate_kv_cache(cache, keep_len: int) -> None:
    """Roll back an attention-only `ModelCache` to `keep_len` tokens after speculative draft rejection."""
    for lc in cache.layers:
        if lc.k is not None and lc.k.shape[2] > keep_len:
            lc.k = lc.k[:, :, :keep_len].contiguous()
        if lc.v is not None and lc.v.shape[2] > keep_len:
            lc.v = lc.v[:, :, :keep_len].contiguous()
        for slot in ("latent", "k_rope", "index_k"):  # (3 December) latent attention's notes and RoPE keys, and sparse
            # attention's scorer keys, time on axis 2
            t = getattr(lc, slot, None)
            if t is not None and t.shape[2] > keep_len:
                setattr(lc, slot, t[:, :, :keep_len].contiguous())
        if lc.branch_kv is not None:
            lc.branch_kv = [
                (bk[:, :, :keep_len].contiguous(), bv[:, :, :keep_len].contiguous())
                for bk, bv in lc.branch_kv
            ]
    cache.seq_len = int(keep_len)


def speculative_generate_torch(
    model,
    prompt_ids: list[int],
    max_new: int,
    context: int,
    *,
    stop_ids: set[int] | tuple[int, ...] = (),
    pad_id: int = 0,
) -> tuple[list[int], bool, dict[str, float]]:
    """Lossless MTP self-speculative greedy decoding on PyTorch (zero external draft model).

    Uses `model.mtp_heads` (`k = 1..model.mtp`) to draft `K` next tokens from the trunk hidden state and
    verifies all `K` tokens in ONE parallel trunk forward pass. Exact greedy equivalence: every emitted
    token is provably identical to standard autoregressive greedy decoding while advancing up to `K + 1`
    tokens per forward pass. Falls back cleanly to standard cached decoding when `mtp == 0` or the hull
    contains non-rollbackable recurrent SSM/DeltaNet layers.
    """
    import torch

    stops = {int(s) for s in stop_ids}
    mtp = int(getattr(model, "mtp", 0) or 0)
    can_rollback = (
        mtp > 0
        and hasattr(model, "forward_step_hidden")
        and hasattr(model, "draft_mtp")
        and all(getattr(b, "ssm", None) is None and getattr(b, "delta", None) is None for b in getattr(model, "layers", []))
    )
    if not can_rollback or max_new <= 0:
        gen_res = batched_generate_torch(
            model, [list(prompt_ids)], max_new, context, stop_ids=stops, temperature=0.0, pad_id=pad_id
        )
        outs, fins = gen_res[0], gen_res[1]
        n = len(outs[0]) if outs else 0
        return (outs[0] if outs else []), (fins[0] if fins else False), {
            "steps": float(max(1, n)),
            "drafted": 0.0,
            "accepted": 0.0,
            "tokens_per_step": 1.0,
        }

    dev = model.device
    trimmed = list(prompt_ids)[-context:]
    if not trimmed:
        return [], False, {"steps": 0.0, "drafted": 0.0, "accepted": 0.0, "tokens_per_step": 0.0}

    out: list[int] = []
    stopped = False
    steps = 0
    drafted = 0
    accepted = 0
    cache = model.new_cache()

    with _reading(model):
        inp = torch.tensor([trimmed], dtype=torch.long, device=dev)
        logits, h = model.forward_step_hidden(inp, cache)
        steps += 1
        first = int(torch.argmax(logits[0, -1]).item())
        if first in stops:
            return [], True, {"steps": 1.0, "drafted": 0.0, "accepted": 0.0, "tokens_per_step": 1.0}
        out.append(first)
        h_cur = h[:, -1:]

        while len(out) < max_new and cache.seq_len < context - 1:
            rem = max_new - len(out)
            room = context - cache.seq_len - 1
            k_want = min(mtp, rem, room)
            drafts = model.draft_mtp(h_cur, torch.tensor([[out[-1]]], dtype=torch.long, device=dev))[:k_want]
            drafted += len(drafts)

            cache_len = cache.seq_len
            verify_toks = [out[-1], *drafts]
            v_inp = torch.tensor([verify_toks], dtype=torch.long, device=dev)
            v_logits, v_h = model.forward_step_hidden(v_inp, cache)
            steps += 1

            mismatch = False
            for j, d_tok in enumerate(drafts):
                pred = int(torch.argmax(v_logits[0, j]).item())
                if pred == d_tok:
                    accepted += 1
                    if pred in stops:
                        stopped = True
                        _truncate_kv_cache(cache, cache_len + 1 + j)
                        mismatch = True
                        break
                    out.append(pred)
                    if len(out) >= max_new:
                        _truncate_kv_cache(cache, cache_len + 1 + j)
                        mismatch = True
                        break
                else:
                    _truncate_kv_cache(cache, cache_len + 1 + j)
                    if pred in stops:
                        stopped = True
                    else:
                        out.append(pred)
                        h_cur = v_h[:, j : j + 1]
                    mismatch = True
                    break

            if not mismatch and not stopped and len(out) < max_new:
                # All K drafts accepted: emit the free bonus token from v_logits[0, len(drafts)]
                bonus = int(torch.argmax(v_logits[0, len(drafts)]).item())
                if bonus in stops:
                    stopped = True
                else:
                    out.append(bonus)
                    h_cur = v_h[:, len(drafts) : len(drafts) + 1]
            if stopped:
                break

    stats = {
        "steps": float(steps),
        "drafted": float(drafted),
        "accepted": float(accepted),
        "tokens_per_step": float(len(out) / max(1, steps)),
    }
    return out, stopped, stats


def _rope_torch(rope, x, offset: int):
    """gpt_torch.RoPE.forward for positions offset .. offset + time - 1 (the same angles, the same casts)."""
    import torch

    T, half = x.shape[-2], rope.dims // 2
    inv = rope.base ** (-torch.arange(half, dtype=torch.float32, device=x.device) * 2 / rope.dims)
    pos = torch.arange(offset, offset + T, dtype=torch.float32, device=x.device)
    ang = pos[:, None] * inv[None, :]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half : rope.dims]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out if rope.dims == x.shape[-1] else torch.cat([out, x[..., rope.dims :]], dim=-1)
