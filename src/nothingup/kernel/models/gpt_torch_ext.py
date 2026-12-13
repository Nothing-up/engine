"""The full extended hull in PyTorch (`gpt_ext.GPTExt` parity for CUDA 50M and 500M runs).

Upgrades (24 November architectural overhaul):
- Fixes P0 GQA bug (`enable_gqa=(self.kv_heads != self.heads)` in `AttnX.forward`).
- Fused `RMSNorm` with fp32 variance accumulation (`F.rms_norm`).
- Cached `RoPE` with intra-document resets (`doc_mask`) and dynamic YaRN/ABF stretching (`set_stretch`).
- Full CUDA parity with `gpt_ext.GPTExt`: `layout`, `pattern`, `ffn_layout`, sliding `window`,
  `norm_place` (`pre`, `post`, `sandwich`), `value_residual`, `deltanet` / `kda` (Gated DeltaNet & Kimi
  Delta Attention), `mamba2`, `parallel`, `branch` (Multi-Branch Transformer), `loop`, `share`,
  `embed_dim` (factorised), `unet_skips`, and `attn_gate: softplus`.
- Optional Triton kernels (fla-core) on CUDA, only where NOTHINGUP_KERNELS names them, with the pure-PyTorch chunked path
  as the default (26 November: they used to switch on whenever installed).
- Opt-in true µP (`model.mup`, `model.mup_base_width`): width-scaled init, `1/head_dim` attention scale,
  output logit multiplier `base_width / width`, and `mup_lr_scales()` for per-parameter LR scaling.
- Native `ModelCache` / `LayerCache` + `forward_step()` for KV cache, Mamba-2 recurrent state, and
  DeltaNet recurrent state (20-100x faster evals, chat, and GRPO rollouts).
- `forward_hidden()` + `grad_checkpoint` for zero-materialization fused linear cross-entropy & long contexts.

3 December 2026 (docs/specs/cuda-architecture-methods-plan-2026-12-03.md, steps 0 and 1):
- `MoE`, `gpt_ext.MoE` weight for weight (`feed_forward: moe`), with `dispatch: grouped` beside the Mac's dense one.
- A block's own loss terms come back through `return_aux=True` (and through activation checkpointing) for the loop to
  add (`has_aux`); `KeepsState` is training state that is not a weight: float32 buffers outside the optimiser, saved
  beside the weights (`state_tensors`, `update_state`).
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from nothingup.kernel.models import components
from nothingup.kernel.models.gpt_torch import LayerCache, LayerNorm, ModelCache, RoPE, TiedEmbedding
from nothingup.kernel.models.packing import (
    doc_causal_mask_torch,
    doc_ids_and_positions_torch,
    flash_varlen_doc_attn_torch,
    flex_doc_block_mask_torch,
)

# Optional Triton kernels on CUDA (26 November). They were used whenever their package happened to be installed; now
# only the ones NOTHINGUP_KERNELS names ("mamba", "delta"), which the charter sets on a box only after `nothingup.kernel_check`
# has held the kernel to this file's own PyTorch path there (the same sums, no worse against a float64 reference, and
# faster). Without it every layer runs the PyTorch path below, as every voyage before this date did. `mamba_ssm` was
# never installed on a box and is no longer read: Mamba-2's scan is fla-core's simple GLA (the `mamba` group).


def kernels() -> frozenset[str]:
    import os

    raw = os.environ.get("NOTHINGUP_KERNELS")
    if raw is not None:
        return frozenset(k.strip() for k in raw.split(",") if k.strip())
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    if prof is None:
        return frozenset()
    active: set[str] = set()
    if prof.selected_kernels.get("ssm_scan") == "fla_simple_gla":
        active.add("mamba")
    if prof.selected_kernels.get("delta_rule") == "fla_gated_delta_rule":
        active.add("delta")
    return frozenset(active)


def fla_simple_gla():
    """fla-core's chunked simple-GLA kernel (Triton, MIT), or None when it is not installed or cannot load."""
    try:
        from fla.ops.simple_gla import chunk_simple_gla  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - no fla, or no triton (this Mac)
        return None
    return chunk_simple_gla


def fla_delta_rule():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    return chunk_gated_delta_rule


def softplus_gate(x: torch.Tensor) -> torch.Tensor:
    """softplus with beta = ln 2: log_2(1 + 2^x), 1 at x = 0 (identity gate at init). Matches gpt_ext."""
    return torch.log1p(torch.exp(x.float() * math.log(2.0))) / math.log(2.0)


EPS = 1e-5


class RMSNorm(nn.Module):
    """MLX's nn.RMSNorm(width) with fp32 variance accumulation (uses PyTorch fused F.rms_norm when available)."""

    def __init__(self, dim: int, eps: float = EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def norm_of(cfg) -> nn.Module:
    return RMSNorm(cfg.width) if getattr(cfg, "norm", "layernorm") == "rmsnorm" else LayerNorm(cfg.width)


def ffn_hidden(width: int, kind: str, ratio: float | None) -> int:
    """gpt_ext.ffn_hidden, to the same number: a ratio of the width, else 8/3 for gated kinds and 4 elsewhere."""
    if ratio:
        return max(1, int(round(ratio * width)))
    return int(round(8 * width / 3)) if kind in ("swiglu", "geglu") else 4 * width


class FFN(nn.Module):
    """gelu and relu2 (two matrices); swiglu and geglu (three, gated)."""

    def __init__(self, width: int, kind: str, hidden: int):
        super().__init__()
        self.kind = kind
        if kind in ("swiglu", "geglu"):
            self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            return self.down(F.silu(self.gate(x)) * self.up(x))
        if self.kind == "geglu":
            return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))
        if self.kind == "relu2":
            return self.down(F.relu(self.up(x)).square())
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class KeepsState(nn.Module):
    """A module with training state that is not a weight (3 December 2026, docs/specs/cuda-architecture-methods-plan).

    The state is a persistent buffer named in `STATE`: a routing bias, say, that a rule sets after each step rather than
    a gradient. Being a buffer, it is outside `named_parameters()`, so the optimiser, Muon, ZeRO-1, gradient overlap,
    EMA and growth never see it (a frozen parameter would still have been decayed: the loop hands every parameter
    without a gradient a zero one, and AdamW's weight decay moves it). It is kept in float32 whatever the model is cast
    to, since a bf16 copy would round away the small steps such a rule takes. `GPTExt.state_tensors()` names it for
    checkpoints, `step_torch.set_weights` loads it, and the loop calls `update_state` after each optimiser step."""

    STATE: tuple[str, ...] = ()
    FLOAT32: tuple[str, ...] = ()  # unsaved buffers kept float32 too (running counts: bf16 holds integers only to 256)

    def _apply(self, fn, recurse=True):
        keep = {
            n: cast(torch.Tensor, self._buffers[n]) for n in self.STATE + self.FLOAT32 if self._buffers.get(n) is not None
        }
        super()._apply(fn, recurse)
        for n, old in keep.items():
            # the moved buffer says where the module went; the values are the float32 ones from before the cast
            self._buffers[n] = old.to(device=cast(torch.Tensor, self._buffers[n]).device, dtype=torch.float32)
        return self

    def update_state(self, reduce=None) -> None:
        """After an optimiser step, in training only. `reduce(t, op="mean")` reduces a tensor over the cards by mean,
        sum, min or max (None on one card)."""


class MoE(KeepsState):
    """`gpt_ext.MoE` in PyTorch, weight for weight (3 December 2026, step 1 of the CUDA architecture plan).

    A router sends each piece to its top `top_k` of `experts` small GELU feed-forwards, and every piece to the
    `shared_experts`. Each expert's hidden width is the dense layer's over (top_k + shared), so the parameters that read
    a piece cost about what the dense layer's did. The balancing loss is Switch's, E * sum(fraction routed * mean router
    probability) * `aux_weight` (0.01); `capacity` (a factor on the even share) drops the pieces an expert is sent past
    it, later pieces first.

    `dispatch: dense` (the Mac's, and the default): every expert reads every piece and the gate zeroes the rest.
    `dispatch: grouped`: the pieces are sorted by expert and each expert reads only its own, the same sums to float
    tolerance for 1/E of the expert compute. In BF16 (CUDA and CPU) it runs `F.grouped_mm` with on-device `scatter_add_`
    offsets (zero host syncs, zero `torch.compile` graph breaks); in FP32 or unaligned toy widths it falls back to
    per-expert slices.

    `route` returns the output and the weighted balancing loss; `forward` the output alone. `use` (not saved) is the
    share of the pieces each expert was sent at the last pass, for `GPTExt.moe_use` and the expert-use evaluator.

    Step 2 (CUDA only; Wang et al. 2024, arXiv 2408.15664; DeepSeek-V3):
    - `scores: sigmoid` scores each expert on its own (sigmoid of the router's logit) instead of a softmax across them;
      the chosen experts' weights are their scores over the chosen scores' sum (with top_k 1, the score itself, so the
      router still learns from the gate). The balancing loss then reads each piece's scores normalised to sum to 1.
    - `balance: bias` keeps the experts evenly used with no loss: each expert has a bias (`route_bias`, float32 state,
      starting at 0) added to the scores for choosing the experts only; the weights use the scores without it. After
      each optimiser step, with c the pieces each expert was chosen for over the step (summed over the micro-batches,
      averaged over the cards): bias += bias_rate * sign(mean(c) - c). `aux_weight` defaults to 0 with it (DeepSeek-V3
      keeps a small one, 1e-4, which can be named). The bias is part of the routing at inference too; it only moves
      when the loop calls `update_state`.
    - `balance: loss` (the default) is the Switch loss alone, as on the Mac.

    Step 3 (CUDA only; Jianlin Su, kexue.fm/archives/11619; Kimi K3 §2.3.3; Marin, 9 November 2026):
    - `balance: quantile` sets the bias in one go instead of nudging it. The bias is added to the router's raw logits
      (Marin's choice), for choosing only. A piece's cut-off for expert j is the top_k-th biased logit among the other
      experts (its (top_k + 1)-th overall if it chose j, its top_k-th if not): j is chosen exactly when its own biased
      logit beats it. The margin is j's unbiased logit minus that cut-off. After each optimiser step every expert's
      bias becomes minus the (1 - top_k / experts) quantile of its margins over the step, less the biases' mean: with
      the others' biases held, each expert would then be chosen by top_k / experts of the pieces. There is no rate.
      (The plan's one cut-off for every expert, the (top_k + 1)-th, overstates the margins of the experts a piece did
      not choose; it closed about half the gap a step, this about two thirds: within 5% of even after three steps.)
    - `quantile_bins` (1000) is how the quantile is found across cards: each card counts its margins into that many
      bins per expert between a range all cards share (`q_range`, saved: the last step's live minimum and maximum over
      the cards, widened by a tenth each side; [-16, 16] before the first step, wide enough that a skewed router's
      first step is not lost to the end bins), the counts are summed over the cards, and the quantile is read off with
      a straight line inside its bin. `quantile_bins: 0` keeps every margin for the exact quantile: one card only, for
      tests and small runs (a step's most recent `EXACT_KEEP` pieces, a million, when it has more).

    Step 4 (CUDA only; LatentMoE, arXiv 2601.18089; Nemotron 3 Super):
    - `latent` (a width below the model's): one projection down (`latent_down`) and one up (`latent_up`) per layer,
      shared by its routed experts, which read and write at the latent width. The router reads the full-width input;
      the shared experts stay full width and skip both projections:
      y = sum of shared(x) + latent_up(sum over the chosen i of w_i * expert_i(latent_down(x))). Narrower experts are
      cheaper, so a layer can afford more of them, and more chosen, for the same compute.
    - `latent_norm`: an RMSNorm on the weighted sum before the way up (Kimi K3's steadier form).
    - `expert`: the experts' kind, gelu (the Mac's), swiglu (three matrices) or relu2 (Nemotron's); shared ones too.
    - `expert_hidden`: each expert's hidden width, routed and shared; unset, the dense hidden over (top_k + shared).
      LatentMoE grows the experts and top_k together and keeps each expert's size, which this names."""

    STATE = ("route_bias", "q_range")
    FLOAT32 = ("load", "q_hist", "q_live")

    def __init__(self, width: int, dense_hidden: int, moe: dict):
        super().__init__()
        self.E, self.k = int(moe["experts"]), int(moe["top_k"])
        if self.k > self.E:
            raise ValueError(f"model.moe.top_k ({self.k}) is more than its experts ({self.E})")
        self.n_shared = int(moe.get("shared_experts", 0))
        self.scores = str(moe.get("scores") or "softmax")
        if self.scores not in ("softmax", "sigmoid"):
            raise ValueError(f"model.moe.scores must be softmax or sigmoid, not {self.scores!r}")
        self.balance = str(moe.get("balance") or "loss")
        if self.balance not in ("loss", "bias", "quantile"):
            raise ValueError(f"model.moe.balance must be loss, bias or quantile, not {self.balance!r}")
        if self.balance == "quantile" and self.k >= self.E:
            raise ValueError("model.moe.balance: quantile needs top_k below experts (each piece's cut-off is its "
                             "top_k + 1-th expert)")
        self.bias_rate = float(moe.get("bias_rate", 0.001))
        self.bins = int(moe.get("quantile_bins", 1000))
        if self.bins < 0 or self.bins == 1:
            raise ValueError(f"model.moe.quantile_bins must be 0 (exact) or at least 2, not {self.bins}")
        self.aux_weight = float(moe.get("aux_weight", 0.01 if self.balance == "loss" else 0.0))
        self.capacity = float(moe["capacity"]) if moe.get("capacity") else None
        self.dispatch = str(moe.get("dispatch") or "dense")
        if self.dispatch not in ("dense", "grouped"):
            raise ValueError(f"model.moe.dispatch must be dense or grouped, not {self.dispatch!r}")
        self.expert = str(moe.get("expert") or "gelu")
        if self.expert not in ("gelu", "swiglu", "relu2"):
            raise ValueError(f"model.moe.expert must be gelu, swiglu or relu2, not {self.expert!r}")
        self.latent = int(moe.get("latent") or 0)
        if self.latent and not 0 < self.latent < width:
            raise ValueError(f"model.moe.latent ({self.latent}) must be narrower than the width ({width})")
        self.use_latent_norm = bool(moe.get("latent_norm", False))
        if self.use_latent_norm and not self.latent:
            raise ValueError("model.moe.latent_norm needs model.moe.latent")
        if moe.get("expert_hidden") is not None and int(moe["expert_hidden"]) < 1:
            raise ValueError(f"model.moe.expert_hidden must be at least 1, not {moe['expert_hidden']}")
        eh = int(moe.get("expert_hidden") or max(1, int(round(dense_hidden / (self.k + self.n_shared)))))
        self.router = nn.Linear(width, self.E, bias=False)  # the router always reads the full width
        ew = self.latent or width
        if self.latent:  # LatentMoE: one way down and one way up, shared by the layer's routed experts
            self.latent_down = nn.Linear(width, self.latent, bias=False)
            self.latent_up = nn.Linear(self.latent, width, bias=False)
            if self.use_latent_norm:
                self.latent_norm = RMSNorm(self.latent)
        self.experts = nn.ModuleList([FFN(ew, self.expert, eh) for _ in range(self.E)])
        self.shared = nn.ModuleList([FFN(width, self.expert, eh) for _ in range(self.n_shared)])  # full width
        self.register_buffer("use", torch.zeros(self.E), persistent=False)
        if self.balance == "bias":
            self.register_buffer("route_bias", torch.zeros(self.E))  # saved: the routing at inference reads it
            # this card's choices since the last update; never broadcast between cards (GPTExt.local_buffers)
            self.register_buffer("load", torch.zeros(self.E), persistent=False)
        if self.balance == "quantile":
            self.register_buffer("route_bias", torch.zeros(self.E))  # on the raw logits
            # the bins' range, the same on every card: row 0 the lows, row 1 the highs (saved, so a resume bins alike)
            self.register_buffer("q_range", torch.tensor([[-16.0] * self.E, [16.0] * self.E]))
            # this card's own, since the last update (GPTExt.local_buffers): the counts, and the live low and high
            self.register_buffer("q_hist", torch.zeros(self.E, max(self.bins, 1)), persistent=False)
            self.register_buffer("q_live", torch.tensor([[math.inf] * self.E, [-math.inf] * self.E]), persistent=False)
            self._margins: list[torch.Tensor] = []  # quantile_bins: 0, the exact quantile's margins
            self._kept = 0  # the pieces those margins cover

    # quantile_bins: 0 keeps a step's margins whole, at most this many pieces of them (the most recent). A loop that
    # trains without stepping the state (GRPO, SimPO, distillation) never empties the list, so without a bound it
    # grew by a tensor every forward for the whole voyage; a million pieces is far finer than any bins.
    EXACT_KEEP = 1 << 20

    def _count_margins(self, m: torch.Tensor) -> None:
        """This step's margins (N, E), into this card's bins (or kept whole for the exact quantile)."""
        live = cast(torch.Tensor, self.q_live)
        live[0] = torch.minimum(live[0], m.min(0).values)
        live[1] = torch.maximum(live[1], m.max(0).values)
        if self.bins == 0:
            self._margins.append(m.clone())
            self._kept += m.shape[0]
            while len(self._margins) > 1 and self._kept - self._margins[0].shape[0] >= self.EXACT_KEEP:
                self._kept -= self._margins.pop(0).shape[0]  # the oldest, once the rest still fill the bound
            return
        rng = cast(torch.Tensor, self.q_range)
        width = (rng[1] - rng[0]) / self.bins
        at = torch.floor((m - rng[0]) / width).clamp(0, self.bins - 1).long()  # out of range: the end bins
        cast(torch.Tensor, self.q_hist).scatter_add_(1, at.t(), torch.ones_like(m).t())

    def quantile(self, reduce=None) -> torch.Tensor | None:
        """Each expert's (1 - top_k / experts) quantile of the step's margins, over the cards; None when no piece
        was seen since the last update."""
        q = 1.0 - self.k / self.E
        if self.bins == 0:
            if reduce is not None:
                raise ValueError("model.moe.quantile_bins: 0 (the exact quantile) is for one card; name bins for more")
            if not self._margins:
                return None
            return torch.quantile(torch.cat(self._margins), q, dim=0)
        hist = cast(torch.Tensor, self.q_hist)
        h = reduce(hist, "sum") if reduce is not None else hist
        total = h.sum(1)
        if float(total.min()) <= 0:
            return None
        rng = cast(torch.Tensor, self.q_range)
        width = (rng[1] - rng[0]) / self.bins
        cum = torch.cumsum(h, 1)
        target = (q * total)[:, None]
        b = (cum < target).sum(1).clamp(max=self.bins - 1)  # the bin the quantile falls in
        before = torch.where(b > 0, cum.gather(1, (b - 1).clamp(min=0)[:, None]).squeeze(1), torch.zeros_like(total))
        inside = h.gather(1, b[:, None]).squeeze(1)
        frac = ((target.squeeze(1) - before) / inside.clamp(min=1e-9)).clamp(0.0, 1.0)
        return rng[0] + (b.float() + frac) * width

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        xf = x.reshape(-1, C)
        N = xf.shape[0]
        logits = self.router(xf).float()
        probs = torch.softmax(logits, dim=-1) if self.scores == "softmax" else torch.sigmoid(logits)
        if self.balance == "bias":
            # the bias chooses; the unbiased scores weigh (and carry the router's gradient)
            idx = torch.topk(probs.detach() + cast(torch.Tensor, self.route_bias), self.k, dim=-1).indices
            w = probs.gather(1, idx)
        elif self.balance == "quantile":
            # the bias on the raw logits chooses; each expert's cut-off is the top_k-th biased logit of the others:
            # the (top_k + 1)-th for an expert the piece chose, the top_k-th for one it did not
            raw = logits.detach()
            top = torch.topk(raw + cast(torch.Tensor, self.route_bias), self.k + 1, dim=-1)
            idx = top.indices[:, : self.k]
            w = probs.gather(1, idx)
            if self.training:
                with torch.no_grad():
                    chosen = torch.zeros_like(raw, dtype=torch.bool).scatter_(1, idx, True)
                    cut = torch.where(chosen, top.values[:, self.k : self.k + 1], top.values[:, self.k - 1 : self.k])
                    self._count_margins(raw - cut)
        else:
            w, idx = torch.topk(probs, self.k, dim=-1)
        if self.k > 1:
            w = w / (w.sum(-1, keepdim=True) + 1e-9)
        onehot = F.one_hot(idx, self.E).float()  # (N, k, E)
        assign = onehot.sum(1)  # (N, E): 1 where a piece is sent to an expert
        if self.balance == "bias" and self.training:
            with torch.no_grad():  # the step's choices, before capacity drops any (Wang et al. count the choices)
                cast(torch.Tensor, self.load).add_(assign.sum(0))
        gate = (onehot * w[..., None]).sum(1)
        if self.capacity:
            room = max(1, math.ceil(self.capacity * N * self.k / self.E))
            keep = (torch.cumsum(assign, dim=0) * assign <= room).float()
            gate, assign = gate * keep, assign * keep
        frac = (assign.sum(0) / (N * self.k)).detach()
        if self.aux_weight > 0:
            share = probs if self.scores == "softmax" else probs / (probs.sum(-1, keepdim=True) + 1e-9)
            aux = self.E * (frac * share.mean(0)).sum() * self.aux_weight
        else:
            aux = logits.new_zeros(())
        with torch.no_grad():
            cast(torch.Tensor, self.use).copy_(frac)
        xe = self.latent_down(xf) if self.latent else xf  # what the routed experts read (N, latent or C)
        if self.dispatch == "dense":
            outs = torch.stack([e(xe) for e in self.experts], dim=1)  # (N, E, latent or C)
            y = (outs * gate[..., None].to(outs.dtype)).sum(1)
        else:
            flat = idx.reshape(-1)  # (N * k,): piece-major, as repeat_interleave lays the pieces out
            order = torch.argsort(flat, stable=True)
            xs = xe.repeat_interleave(self.k, dim=0)[order].contiguous()
            up_w0 = cast(nn.Linear, cast(FFN, self.experts[0]).up).weight
            use_gmm = (
                hasattr(F, "grouped_mm")
                and xs.dtype == torch.bfloat16
                and up_w0.dtype == torch.bfloat16
                and (not xs.is_cuda or (xs.shape[-1] % 16 == 0 and up_w0.shape[0] % 16 == 0))
            )
            if use_gmm:
                gmm = F.grouped_mm
                counts_i32 = torch.zeros(self.E, device=flat.device, dtype=torch.int32).scatter_add_(
                    0, flat, torch.ones_like(flat, dtype=torch.int32)
                )
                offs = counts_i32.cumsum(0).to(torch.int32)
                w_up = torch.stack([cast(nn.Linear, cast(FFN, e).up).weight for e in self.experts], dim=0)
                w_down = torch.stack([cast(nn.Linear, cast(FFN, e).down).weight for e in self.experts], dim=0)
                if self.expert == "swiglu":
                    w_gate = torch.stack([cast(nn.Linear, cast(FFN, e).gate).weight for e in self.experts], dim=0)
                    h = F.silu(gmm(xs, w_gate.transpose(-2, -1), offs=offs)) * gmm(xs, w_up.transpose(-2, -1), offs=offs)
                elif self.expert == "relu2":
                    h = F.relu(gmm(xs, w_up.transpose(-2, -1), offs=offs)).square()
                else:
                    h = F.gelu(gmm(xs, w_up.transpose(-2, -1), offs=offs), approximate="tanh")
                routed = gmm(h.contiguous(), w_down.transpose(-2, -1), offs=offs)
                inv = torch.empty_like(order)
                inv[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
                out = routed[inv].view(N, self.k, xe.shape[-1])
            else:
                counts = torch.bincount(flat, minlength=self.E).tolist()
                parts, at = [], 0
                for j, c in enumerate(counts):
                    if c:
                        parts.append(self.experts[j](xs[at : at + c]))
                        at += c
                out = torch.cat(parts)[torch.argsort(order)].view(N, self.k, xe.shape[-1])
            y = (out * gate.gather(1, idx)[..., None].to(out.dtype)).sum(1)
        if self.latent:  # the weighted sum, back up to the full width (through an RMSNorm with latent_norm)
            y = self.latent_up(self.latent_norm(y) if self.use_latent_norm else y)
        for s in self.shared:
            y = y + s(xf)
        return y.reshape(B, T, C), aux

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.route(x)[0]

    def update_state(self, reduce=None) -> None:
        """`balance: bias`: each expert's bias moves one `bias_rate` toward an even load (Wang et al. 2024, eq. 4).
        Only the sign of the load error is read, so the scale of the counts (micro-batches, cards, a block run twice
        under activation checkpointing) does not matter; averaging over the cards makes every card's bias the same.

        `balance: quantile`: each bias is set to minus its expert's margin quantile, less the mean, and the bins' range
        moves to this step's live range over the cards, widened a tenth each side. The counts' scale does not matter
        here either (a block run twice counts every margin twice)."""
        if self.balance == "quantile":
            with torch.no_grad():
                qv = self.quantile(reduce)
                live = cast(torch.Tensor, self.q_live)
                if qv is not None:
                    bias = -qv
                    cast(torch.Tensor, self.route_bias).copy_(bias - bias.mean())
                    lo = reduce(live[0], "min") if reduce is not None else live[0]
                    hi = reduce(live[1], "max") if reduce is not None else live[1]
                    pad = torch.clamp((hi - lo) * 0.1, min=1e-3)
                    cast(torch.Tensor, self.q_range).copy_(torch.stack([lo - pad, hi + pad]))
                cast(torch.Tensor, self.q_hist).zero_()
                live[0].fill_(math.inf)
                live[1].fill_(-math.inf)
                self._margins.clear()
                self._kept = 0
            return
        if self.balance != "bias":
            return
        load = cast(torch.Tensor, self.load)
        c = reduce(load) if reduce is not None else load
        with torch.no_grad():  # no pieces seen: every error is 0 and so is every sign (no host read)
            cast(torch.Tensor, self.route_bias).add_(self.bias_rate * torch.sign(c.mean() - c))
        load.zero_()


def res_mix(query: torch.Tensor, norm: nn.Module, sources: list[torch.Tensor]) -> torch.Tensor:
    """Block attention residuals' read (Moonshot, arXiv 2603.15031): softmax over the sources of query . RMSNorm(source),
    then the weighted sum of the sources un-normalised. A zero query is the plain average. One source is itself (a
    softmax over one is exactly 1), still through the query, so no parameter falls out of the graph."""
    v = torch.stack(sources)  # (S, B, T, C)
    logits = torch.einsum("d,sbtd->sbt", query.to(v.dtype), norm(v)).float()
    return torch.einsum("sbt,sbtd->btd", torch.softmax(logits, dim=0).to(v.dtype), v)


class AttnX(nn.Module):
    """Attention with decoupled head_dim, GQA (`enable_gqa=True`), QK-norm, cached RoPE, sliding window,
    value residual, softplus output gate, intra-document masking, µP scaling, and native KV caching."""

    def __init__(self, cfg, e: dict):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = getattr(cfg, "kv_heads", 0) or cfg.heads
        self.head_dim = int(e.get("head_dim") or cfg.width // cfg.heads)
        hd = self.head_dim
        positions = e.get("positions") or cfg.positions
        if positions == "alibi":
            raise NotImplementedError("positions alibi is not built for CUDA")
        if self.kv_heads == cfg.heads:
            self.qkv = nn.Linear(cfg.width, 3 * cfg.heads * hd, bias=False)
        else:
            assert cfg.heads % self.kv_heads == 0, "query heads must divide into KV groups"
            self.q_proj = nn.Linear(cfg.width, cfg.heads * hd, bias=False)
            self.k_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
            self.v_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
        self.proj = nn.Linear(cfg.heads * hd, cfg.width, bias=False)
        self.rope = RoPE(hd, base=float(e.get("rope_base", 10000.0))) if positions == "rope" else None
        if getattr(cfg, "qk_norm", False):
            self.q_norm = RMSNorm(hd)
            self.k_norm = RMSNorm(hd)
        self.value_residual = bool(getattr(cfg, "value_residual", False))
        if self.value_residual:
            self.vmix = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self._gate_window_sink(cfg, e, score_dim=hd)

    def _gate_window_sink(self, cfg, e: dict, score_dim: int) -> None:
        """What plain attention and latent attention (MLA) share: the output gate, the window, the sinks and the scale.
        `score_dim` is the width a query and a key meet at (a head's, or with MLA a head's plus its RoPE part)."""
        self.attn_gate = e.get("attn_gate")
        # softplus (K2-Horizon) starts as the base, softplus(0; ln 2) = 1; sigmoid (3 December, step 7 of the CUDA
        # plan; Instella's gated MLA) starts at one half: its weights start at zero, as no reference gives a start
        if self.attn_gate in ("softplus", "sigmoid"):
            self.gate_proj = nn.Linear(cfg.width, self.heads * self.head_dim, bias=False)
            nn.init.zeros_(self.gate_proj.weight)
        self.window = int(e["window"]) if e.get("window") else None
        # (3 December, step 5 of the CUDA plan; gpt-oss) one learned sink a query head: true starts it at 0
        sink = e.get("attn_sink")
        if sink is not None and sink is not False:
            start = 0.0 if sink is True else float(sink)
            self.sinks = nn.Parameter(torch.full((cfg.heads,), start, dtype=torch.float32))
        self.mup = bool(e.get("mup", False))
        # Standard attention: 1 / sqrt(d); µP attention: 1 / d (Yang et al., Tensor Programs V)
        self.attn_scale = (1.0 / score_dim) if self.mup else (score_dim**-0.5)

    # the LayerCache fields this attention keeps: keys and values (latent attention keeps its note and RoPE key)
    CACHE = ("k", "v")

    def input_projs(self) -> list[nn.Linear]:
        """The matrices that read the layer's input (initialised at the hidden std; `proj` writes the residual)."""
        return [self.qkv] if self.kv_heads == self.heads else [self.q_proj, self.k_proj, self.v_proj]

    def needs_dense_mask(self) -> bool:
        """Whether a document mask must be the dense one: neither FlexAttention's block mask nor FlashAttention's
        variable-length kernel carries a window or a sink."""
        return bool(self.window) or self.has_sink()

    def _window_mask(self, T_q: int, T_k: int, device: torch.device) -> torch.Tensor | None:
        if not self.window:
            return None
        # Query position i corresponds to key position (T_k - T_q) + i
        q_pos = torch.arange(T_k - T_q, T_k, device=device)[:, None]
        k_pos = torch.arange(T_k, device=device)[None, :]
        allowed = (k_pos <= q_pos) & ((q_pos - k_pos) < self.window)
        return allowed.unsqueeze(0).unsqueeze(0)  # (1, 1, T_q, T_k) bool

    def has_sink(self) -> bool:
        return hasattr(self, "sinks")

    def sink_softmax(self, scores: torch.Tensor, head: int | None = None) -> torch.Tensor:
        """The attention weights with the sink in the softmax and its column dropped (they may sum to less than 1):
        what the lenses read. `scores` is (..., H, T_q, T_k) with masked places at -inf, or one head's (..., T_q,
        T_k) with `head` named."""
        if not self.has_sink():
            return torch.softmax(scores, dim=-1)
        s = self.sinks.float()
        col = (s[head] if head is not None else s[:, None, None]).expand_as(scores[..., :1])
        return torch.softmax(torch.cat([scores, col.to(scores.dtype)], dim=-1), dim=-1)[..., :-1]

    def _sink_attention(self, q, k, v, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """gpt-oss's sink by the reference road: one zero key and value appended, and the sink in that column of an
        additive mask, never masked. A zero value adds nothing to the output, so the sink only takes a share of the
        softmax. The dense mask gives up SDPA's causal fast path."""
        B, H, T, _ = q.shape
        Tk = k.shape[2]
        q_pos = torch.arange(Tk - T, Tk, device=q.device)[:, None]
        k_pos = torch.arange(Tk, device=q.device)[None, :]
        allowed = k_pos <= q_pos
        if self.window:
            allowed = allowed & ((q_pos - k_pos) < self.window)
        allowed = allowed[None, None]  # (1, 1, T, Tk)
        extra = None
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                allowed = allowed & attn_mask
            else:
                extra = attn_mask
        bias = torch.zeros(allowed.shape, dtype=q.dtype, device=q.device).masked_fill(~allowed, float("-inf"))
        if extra is not None:
            bias = bias + extra.to(q.dtype)
        bias = bias.expand(max(bias.shape[0], 1), H, T, Tk)
        col = self.sinks.to(q.dtype)[None, :, None, None].expand(bias.shape[0], H, T, 1)
        mask = torch.cat([bias, col], dim=-1)
        zk = k.new_zeros(B, k.shape[1], 1, k.shape[3])
        zv = v.new_zeros(B, v.shape[1], 1, v.shape[3])
        return F.scaled_dot_product_attention(
            q, torch.cat([k, zk], 2), torch.cat([v, zv], 2), attn_mask=mask, scale=self.attn_scale,
            enable_gqa=self.kv_heads != self.heads,
        )

    def qk(self, x: torch.Tensor, repeat: bool = True, offset: int = 0, position_ids: torch.Tensor | None = None):
        B, T, _ = x.shape
        H, KV, hd = self.heads, self.kv_heads, self.head_dim
        if KV == H:
            q, k, v = torch.split(self.qkv(x), hd * H, dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.reshape(B, T, H, hd).transpose(1, 2)
        k = k.reshape(B, T, KV, hd).transpose(1, 2)
        v = v.reshape(B, T, KV, hd).transpose(1, 2)
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, offset=offset, position_ids=position_ids)
            k = self.rope(k, offset=offset, position_ids=position_ids)
        if repeat and KV != H:
            g = H // KV
            k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        return q, k, v

    def run(
        self,
        x: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        offset: int = 0,
        block_mask=None,
        flex_attn=None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        q, k, v = self.qk(x, repeat=False, offset=offset, position_ids=position_ids)
        own = v
        if self.value_residual and v1 is not None:
            vm = self.vmix.to(v.dtype)
            v = vm * v + (1.0 - vm) * v1
        if kv_cache is not None:
            pk, pv = kv_cache
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            if self.window and k.shape[2] > self.window:
                k = k[:, :, -self.window :]
                v = v[:, :, -self.window :]
        y = self._attend(q, k, v, attn_mask=attn_mask, block_mask=block_mask, flex_attn=flex_attn,
                         cached=kv_cache is not None)
        return self._out(y, x), own, (k, v)

    def _attend(self, q, k, v, *, attn_mask=None, block_mask=None, flex_attn=None, cached: bool = False) -> torch.Tensor:
        """The heads' outputs, (B, T, heads x value width), by the sink road, FlexAttention's block mask or SDPA."""
        B, _, T, _ = q.shape
        use_gqa = self.kv_heads != self.heads
        if self.has_sink():
            y = self._sink_attention(q, k, v, attn_mask)
        elif block_mask is not None and flex_attn is not None and not cached and not self.window:
            y = flex_attn(q, k, v, block_mask=block_mask, scale=self.attn_scale, enable_gqa=use_gqa)
        else:
            mask = attn_mask
            if self.window:
                wmask = self._window_mask(T, k.shape[2], q.device)
                if wmask is not None:
                    mask = wmask if mask is None else (mask & wmask)
            is_causal = mask is None and (T > 1)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=is_causal, scale=self.attn_scale, enable_gqa=use_gqa
            )
        return y.transpose(1, 2).reshape(B, T, self.heads * v.shape[-1])

    def _out(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The gate, read from the layer's normed input `x`, then the output projection."""
        if self.attn_gate == "softplus":
            y = y * softplus_gate(self.gate_proj(x)).to(y.dtype)
        elif self.attn_gate == "sigmoid":
            y = y * torch.sigmoid(self.gate_proj(x).float()).to(y.dtype)
        return self.proj(y)

    def forward(self, x: torch.Tensor, v1: torch.Tensor | None = None) -> torch.Tensor:
        return self.run(x, v1)[0]


class MLA(AttnX):
    """Multi-head latent attention (3 December, step 7 of the CUDA plan; DeepSeek-V2, arXiv 2405.04434, eqs 9-19, read
    against DeepSeek-V3's inference/model.py and Instella-MoE's gated MLA). A mixer of its own, `mla`.

    Each piece leaves a compressed note `c = RMSNorm(kv_down(h))` (`kv_rank` wide) and one RoPE key `rope(k_rope(h))`
    (`rope_dim` wide) shared by every head; the heads' content keys and values are read back out of the note
    (`k_up`, `v_up`). Queries are `q_proj(h)`, or `q_up(RMSNorm(q_down(h)))` when `q_rank` is set, each head's split
    into a content part and a RoPE part. A head scores [content ; RoPE] against [content ; RoPE], scaled by
    1 / sqrt(head size + rope_dim). The cache keeps the note and the RoPE key only: kv_rank + rope_dim numbers a piece
    a layer, where plain attention keeps 2 x heads x head size. This is the plain road (the keys and values are made
    in full every step); the absorbed road DeepSeek serves with is a speed-up of the same sums."""

    CACHE = ("latent", "k_rope")

    def __init__(self, cfg, e: dict):
        nn.Module.__init__(self)
        m = e.get("mla") or {}
        H = self.heads = self.kv_heads = cfg.heads
        clash = [name for name, on in (("kv_heads", (getattr(cfg, "kv_heads", 0) or H) != H),
                                       ("qk_norm", bool(getattr(cfg, "qk_norm", False))),
                                       ("value_residual", bool(getattr(cfg, "value_residual", False)))) if on]  # fmt: skip
        if clash:
            raise ValueError(f"mixer mla cannot be combined with {', '.join(clash)} (not in its first version)")
        if (e.get("positions") or cfg.positions) != "rope":
            raise ValueError("mixer mla carries position in a RoPE part of each key: its layers' positions must be rope")
        hd = self.head_dim = int(e.get("head_dim") or cfg.width // H)
        self.kv_rank = int(m.get("kv_rank") or 4 * hd)
        self.q_rank = int(m.get("q_rank") or 0)
        r = self.rope_dim = int(m.get("rope_dim") or max(2, hd // 4 * 2))
        if r % 2:
            raise ValueError(f"model.mla.rope_dim must be even (RoPE turns pairs), not {r}")
        if self.q_rank:
            self.q_down = nn.Linear(cfg.width, self.q_rank, bias=False)
            self.q_down_norm = RMSNorm(self.q_rank)
            self.q_up = nn.Linear(self.q_rank, H * (hd + r), bias=False)
        else:
            self.q_proj = nn.Linear(cfg.width, H * (hd + r), bias=False)
        self.kv_down = nn.Linear(cfg.width, self.kv_rank, bias=False)
        self.kv_norm = RMSNorm(self.kv_rank)
        self.k_rope = nn.Linear(cfg.width, r, bias=False)
        self.k_up = nn.Linear(self.kv_rank, H * hd, bias=False)
        self.v_up = nn.Linear(self.kv_rank, H * hd, bias=False)
        self.proj = nn.Linear(H * hd, cfg.width, bias=False)
        self.rope = RoPE(r, base=float(e.get("rope_base", 10000.0)))
        self.value_residual = False
        self._gate_window_sink(cfg, e, score_dim=hd + r)

    def input_projs(self) -> list[nn.Linear]:
        qs = [self.q_down, self.q_up] if self.q_rank else [self.q_proj]
        return [*qs, self.kv_down, self.k_rope, self.k_up, self.v_up]

    def needs_dense_mask(self) -> bool:
        """Always: a query and a key are wider than a value, which FlashAttention's variable-length kernel does not
        take; FlexAttention's block mask may, and can follow behind kernel_check."""
        return True

    def note(self, x: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None):
        """What a piece leaves in the cache: the normed note (B, 1, T, kv_rank) and the RoPE key (B, 1, T, rope_dim)."""
        c = self.kv_norm(self.kv_down(x)).unsqueeze(1)
        kr = self.rope(self.k_rope(x).unsqueeze(1), offset=offset, position_ids=position_ids)
        return c, kr

    def keys(self, c: torch.Tensor, kr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Every head's keys [content ; RoPE] and values, read back out of the notes."""
        B, _, T, _ = c.shape
        H, hd = self.heads, self.head_dim
        k = self.k_up(c[:, 0]).reshape(B, T, H, hd).transpose(1, 2)
        v = self.v_up(c[:, 0]).reshape(B, T, H, hd).transpose(1, 2)
        return torch.cat([k, kr.expand(B, H, T, self.rope_dim)], dim=-1), v

    def query(self, x: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_up(self.q_down_norm(self.q_down(x))) if self.q_rank else self.q_proj(x)
        q = q.reshape(B, T, self.heads, self.head_dim + self.rope_dim).transpose(1, 2)
        content, pos = q.split([self.head_dim, self.rope_dim], dim=-1)
        return torch.cat([content, self.rope(pos, offset=offset, position_ids=position_ids)], dim=-1)

    def qk(self, x: torch.Tensor, repeat: bool = True, offset: int = 0, position_ids: torch.Tensor | None = None):
        k, v = self.keys(*self.note(x, offset, position_ids))
        return self.query(x, offset, position_ids), k, v

    def run(
        self,
        x: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        offset: int = 0,
        block_mask=None,
        flex_attn=None,
    ) -> tuple[torch.Tensor, None, tuple[torch.Tensor, torch.Tensor]]:
        q = self.query(x, offset, position_ids)
        c, kr = self.note(x, offset, position_ids)
        if kv_cache is not None:  # the cached notes and RoPE keys, then this step's
            c, kr = torch.cat([kv_cache[0], c], dim=2), torch.cat([kv_cache[1], kr], dim=2)
            if self.window and c.shape[2] > self.window:
                c, kr = c[:, :, -self.window :], kr[:, :, -self.window :]
        k, v = self.keys(c, kr)
        y = self._attend(q, k, v, attn_mask=attn_mask, block_mask=block_mask, flex_attn=flex_attn,
                         cached=kv_cache is not None)
        return self._out(y, x), None, (c, kr)


SPARSE_MODES = ("off", "warm", "on")


class Indexer(nn.Module):
    """Sparse attention's scorer (3 December, step 8 of the CUDA plan): a cheap scorer picks which earlier pieces a
    layer's attention may read, applied as a mask on its scores. The mask is the reference (correct, and it saves
    nothing); the saving would come from gathering only the chosen keys, a kernel to follow behind kernel_check.

    `kind: token` (DeepSeek-V3.2's lightning indexer, arXiv 2512.02556): `index_heads` small heads score each earlier
    piece by sum_h w_h relu(q_h . k), with one key a piece shared by the heads and the weights read from the piece
    itself; the top `top_k` pieces are kept, one choice for all heads. `kind: block` (MiniMax, arXiv 2606.13392):
    each key/value group scores each block of `block` pieces by a plain dot product with the block's mean key, and
    keeps its top `top_k` blocks, the query's own block always.

    The scorer reads a detached copy of the layer's input, so it learns only from its own loss: the KL divergence
    from the main attention (its heads' weights averaged, detached) to the scorer's softmax, over the pieces (or
    blocks) the query may read, returned for the loop to add (`aux`). In `warm` the attention stays full and only the
    scorer learns; in `on` the choice is applied and the KL is taken over the chosen set; `off` reads nothing. The
    choice is a stable sort, so it is the same every time (GLM-5: a non-deterministic top-k broke RL)."""

    CHUNK = 256  # queries a slice, for the KL's target, which is made with no gradient

    def __init__(self, cfg, e: dict, attn: AttnX):
        super().__init__()
        sp = e["sparse_attn"]
        self.kind = sp.get("kind") or "token"
        self.top_k = int(sp["top_k"])
        self.d = int(sp.get("index_dim") or 32)
        self.block = int(sp.get("block") or 64)
        self.kl_weight = float(sp.get("kl_weight") or 1.0)
        self.mode = "on"
        rope_d = self.d // 4 * 2  # RoPE on the first half of each scoring vector, as DeepSeek's indexer turns a part
        self.rope = RoPE(rope_d, base=float(e.get("rope_base", 10000.0))) if attn.rope is not None and rope_d else None
        if self.kind == "token":
            self.heads = int(sp.get("index_heads") or 4)
            self.wq = nn.Linear(cfg.width, self.heads * self.d, bias=False)
            self.wk = nn.Linear(cfg.width, self.d, bias=False)
            self.k_norm = RMSNorm(self.d)
            self.wts = nn.Linear(cfg.width, self.heads, bias=False)
        else:
            self.heads = attn.kv_heads  # one scorer a key/value group
            self.wq = nn.Linear(cfg.width, self.heads * self.d, bias=False)
            self.wk = nn.Linear(cfg.width, self.heads * self.d, bias=False)

    def _turn(self, t: torch.Tensor, offset: int, position_ids: torch.Tensor | None) -> torch.Tensor:
        if self.rope is None:
            return t
        r = self.rope.dims
        return torch.cat([self.rope(t[..., :r], offset=offset, position_ids=position_ids), t[..., r:]], dim=-1)

    def keys(self, h: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        """What a piece leaves in the cache, (B, 1 or groups, T, index_dim)."""
        B, T, _ = h.shape
        if self.kind == "token":
            k = self.k_norm(self.wk(h)).unsqueeze(1)
        else:
            k = self.wk(h).reshape(B, T, self.heads, self.d).transpose(1, 2)
        return self._turn(k, offset, position_ids)

    def scores(self, h: torch.Tensor, keys: torch.Tensor, offset: int = 0, position_ids: torch.Tensor | None = None):
        """token: (B, T, Tk), one score a query and an earlier piece; block: (B, groups, T, blocks)."""
        B, T, _ = h.shape
        q = self._turn(self.wq(h).reshape(B, T, self.heads, self.d).transpose(1, 2), offset, position_ids)
        if self.kind == "token":  # sum_h w_h relu(q_h . k), DeepSeek's scale
            s = torch.relu(q.float() @ keys.float().transpose(-1, -2))  # (B, Hi, T, Tk)
            w = self.wts(h).float() * (self.heads**-0.5) * (self.d**-0.5)  # (B, T, Hi)
            return torch.einsum("bht,bhts->bts", w.transpose(1, 2), s)
        Tk = keys.shape[2]
        nb = -(-Tk // self.block)
        pad = nb * self.block - Tk
        kp = F.pad(keys.float(), (0, 0, 0, pad)).reshape(B, self.heads, nb, self.block, self.d)
        n = F.pad(torch.ones(Tk, device=h.device), (0, pad)).reshape(nb, self.block).sum(-1)
        kb = kp.sum(3) / n[None, None, :, None]  # each block's mean key
        return (q.float() @ kb.transpose(-1, -2)) * (self.d**-0.5)

    def select(self, s: torch.Tensor, allowed: torch.Tensor, Tk: int) -> torch.Tensor:
        """The chosen keys as a mask (B, 1 or groups, T, Tk). `allowed` (B or 1, 1, T, Tk) is what the query may read."""
        T = allowed.shape[2]
        if self.kind == "token":
            ok = allowed[:, 0].expand(s.shape)
            ranked = torch.argsort(s.masked_fill(~ok, float("-inf")), dim=-1, descending=True, stable=True)
            chosen = torch.zeros_like(ok).scatter(-1, ranked[..., : min(self.top_k, Tk)], True) & ok
            return chosen[:, None]
        nb = s.shape[-1]
        q_blk = (torch.arange(Tk - T, Tk, device=s.device) // self.block)[:, None]  # (T, 1)
        b_idx = torch.arange(nb, device=s.device)[None, :]
        visible, own = b_idx <= q_blk, b_idx == q_blk
        ranked = torch.argsort(s.masked_fill(~visible, float("-inf")).masked_fill(own, float("inf")), dim=-1,
                               descending=True, stable=True)  # fmt: skip
        blk = torch.zeros_like(s, dtype=torch.bool).scatter(-1, ranked[..., : min(self.top_k, nb)], True) & visible
        key_blk = torch.arange(Tk, device=s.device) // self.block
        return blk[..., key_blk] & allowed

    def kl(self, h: torch.Tensor, attn: AttnX, s: torch.Tensor, keep: torch.Tensor, position_ids) -> torch.Tensor:
        """KL(main attention || scorer) over the pieces in `keep` (B, 1 or groups, T, T), averaged over the queries.
        The target is the main attention's weights, its heads averaged (a block scorer's: its group's heads, summed
        over each block), made in slices of queries with no gradient."""
        B, T, _ = h.shape
        with torch.no_grad():
            q, k, _ = attn.qk(h, position_ids=position_ids)
            H = q.shape[1]
            parts = []
            for a in range(0, T, self.CHUNK):
                sc = (q[:, :, a : a + self.CHUNK] @ k.transpose(-1, -2)).float() * attn.attn_scale
                kp = keep[:, :, a : a + self.CHUNK]
                kp = kp.repeat_interleave(H // kp.shape[1], dim=1) if kp.shape[1] > 1 else kp
                p = torch.softmax(sc.masked_fill(~kp, float("-inf")), dim=-1)
                if self.kind == "token":
                    parts.append(p.mean(1))  # (B, c, T)
                else:
                    g = p.reshape(B, self.heads, H // self.heads, p.shape[2], T).mean(2)
                    nb = s.shape[-1]
                    pad = nb * self.block - T
                    parts.append(F.pad(g, (0, pad)).reshape(*g.shape[:-1], nb, self.block).sum(-1))
            target = torch.cat(parts, dim=-2)
        if self.kind == "token":
            ok = keep[:, 0]
        else:  # a block is in the set when any of its pieces is
            nb = s.shape[-1]
            ok = F.pad(keep, (0, nb * self.block - T)).reshape(*keep.shape[:-1], nb, self.block).any(-1)
        logq = torch.log_softmax(s.masked_fill(~ok, float("-inf")), dim=-1)
        term = torch.where(target > 0, target * (torch.log(target.clamp_min(1e-30)) - logq.masked_fill(~ok, 0.0)),
                           torch.zeros_like(target))  # fmt: skip
        return term.sum(-1).mean()

    def forward(
        self,
        h: torch.Tensor,
        attn: AttnX,
        *,
        attn_mask: torch.Tensor | None = None,
        cache: LayerCache | None = None,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(the mask the attention reads, or the one it was given; the KL term, when training)."""
        if self.mode == "off":
            return attn_mask, None
        x = h.detach()
        T = x.shape[1]
        keys = self.keys(x, offset, position_ids)
        if cache is not None:
            if cache.index_k is not None:
                keys = torch.cat([cache.index_k, keys], dim=2)
            if attn.window and keys.shape[2] > attn.window:
                keys = keys[:, :, -attn.window :]
            cache.index_k = keys
        Tk = keys.shape[2]
        q_pos = torch.arange(Tk - T, Tk, device=x.device)[:, None]
        k_pos = torch.arange(Tk, device=x.device)[None, :]
        allowed = k_pos <= q_pos
        if attn.window:
            allowed = allowed & ((q_pos - k_pos) < attn.window)
        allowed = allowed[None, None]
        if attn_mask is not None:
            allowed = allowed & (attn_mask if attn_mask.dtype == torch.bool else attn_mask > float("-inf"))
        s = self.scores(x, keys, offset, position_ids)
        chosen = self.select(s, allowed, Tk)
        loss = None
        if self.training and torch.is_grad_enabled() and cache is None:
            loss = self.kl(x, attn, s, allowed if self.mode == "warm" else chosen, position_ids) * self.kl_weight
        if self.mode == "warm":
            return attn_mask, loss
        heads = attn.heads
        mask = chosen.repeat_interleave(heads // chosen.shape[1], dim=1) if chosen.shape[1] > 1 else chosen
        return mask, loss


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """(..., T) -> (..., T, T): the sum of x over (s, t] for s <= t, minus infinity above the diagonal."""
    T = x.shape[-1]
    c = torch.cumsum(x, dim=-1)
    d = c[..., :, None] - c[..., None, :]
    return torch.where(
        torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)),
        d,
        torch.full_like(d, -float("inf")),
    )


def causal_conv(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    K: int,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """A depthwise causal convolution over time: x (B,T,C), w (C,K,1), b (C), optionally masked by `doc_ids`.

    When `doc_ids` is provided, uses a `torch.compile`-friendly zero-copy `unfold` window with a
    single vectorized causal document-boundary mask rather than a per-lag Python tensor-allocation loop.
    """
    if doc_ids is None:
        xp = F.pad(x.transpose(1, 2), (K - 1, 0))
        return F.conv1d(xp, w.reshape(w.shape[0], 1, w.shape[1]), b, groups=x.shape[-1]).transpose(1, 2)
    B, T, C = x.shape
    wf = w.reshape(C, K).to(x.dtype)
    if K <= 1:
        return x * wf[:, 0].view(1, 1, C) + b.to(x.dtype).view(1, 1, C)
    x_pad = F.pad(x, (0, 0, K - 1, 0))  # (B, T + K - 1, C)
    x_win = x_pad.unfold(1, K, 1)  # (B, T, C, K) zero-copy strided view
    doc_pad = F.pad(doc_ids, (K - 1, 0), value=-1)  # (B, T + K - 1)
    doc_win = doc_pad.unfold(1, K, 1)  # (B, T, K)
    valid = (doc_win == doc_ids.unsqueeze(-1)).to(x.dtype)  # (B, T, K)
    out = (x_win * valid.unsqueeze(2) * wf.view(1, 1, C, K)).sum(dim=-1)
    return out + b.to(x.dtype).view(1, 1, C)


def _doc_starts(doc_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Boolean `(B, T)` mask that is True at token `t > 0` where a new packed document starts."""
    if doc_ids is None or doc_ids.shape[1] <= 1:
        return None
    starts = torch.zeros_like(doc_ids, dtype=torch.bool)
    starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    return starts


def ssd(
    x,
    dt,
    A,
    Bm,
    Cm,
    D,
    chunk: int = 64,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    """The Mamba-2 state-space duality, chunked: fla-core's BF16 Tensor-Core kernel when NOTHINGUP_KERNELS names
    "mamba" on CUDA (`ssd_gla`), else the PyTorch path in float32 (`ssd_torch`), both supporting `<eos>` resets."""
    if x.is_cuda and "mamba" in kernels():
        kernel = fla_simple_gla()
        if kernel is not None:
            return ssd_gla(x, dt, A, Bm, Cm, D, kernel, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
    return ssd_torch(x, dt, A, Bm, Cm, D, chunk, doc_ids=doc_ids)


def ssd_gla(
    x,
    dt,
    A,
    Bm,
    Cm,
    D,
    kernel,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    """Simple GLA mapping for Mamba-2 (`fla.ops.simple_gla.chunk_simple_gla`).

    Keeps `q, k, v` in compute dtype (`bfloat16` on CUDA for Tensor Core acceleration) while keeping
    log-decay `g = dt * A` in `float32`, and passes `cu_seqlens` (or applies `<eos>` log-decay resets)
    so recurrent state never bleeds across packed documents.
    """
    B, T, H, _ = x.shape
    N = Bm.shape[-1]
    cdtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
    dt_f = dt.float()
    g = (dt_f * A.float()[None, None, :]).contiguous()
    if cu_seqlens is not None:
        q = Cm.to(cdtype).unsqueeze(2).expand(B, T, H, N).reshape(1, B * T, H, N).contiguous()
        k = Bm.to(cdtype).unsqueeze(2).expand(B, T, H, N).reshape(1, B * T, H, N).contiguous()
        v = (x.float() * dt_f[..., None]).to(cdtype).reshape(1, B * T, H, x.shape[-1]).contiguous()
        g_flat = g.reshape(1, B * T, H).contiguous()
        o, _ = kernel(q, k, v, g_flat, scale=1.0, cu_seqlens=cu_seqlens)
        o = o.reshape(B, T, H, x.shape[-1])
    else:
        starts = _doc_starts(doc_ids)
        if starts is not None:
            g = torch.where(starts.unsqueeze(-1), torch.full_like(g, -40.0), g)
        q = Cm.to(cdtype).unsqueeze(2).expand(B, T, H, N).contiguous()
        k = Bm.to(cdtype).unsqueeze(2).expand(B, T, H, N).contiguous()
        v = (x.float() * dt_f[..., None]).to(cdtype).contiguous()
        o, _ = kernel(q, k, v, g, scale=1.0)
    return o.float() + x.float() * D.float()[None, None, :, None]


def ssd_torch(
    x,
    dt,
    A,
    Bm,
    Cm,
    D,
    chunk: int = 64,
    dtype: torch.dtype = torch.float32,
    *,
    doc_ids: torch.Tensor | None = None,
):
    """The Mamba-2 state-space duality, chunked, in PyTorch (with exact `<eos>`-reset when `doc_ids` is set)."""
    B, T, H, P = x.shape
    Q = min(chunk, T)
    pad = (-T) % Q
    x, dt, Bm, Cm = (a.to(dtype) for a in (x, dt, Bm, Cm))
    if dtype != torch.float32:
        A, D = A.to(dtype), D.to(dtype)
    skip = x * D[None, None, :, None]
    a_raw = dt * A[None, None, :]
    starts = _doc_starts(doc_ids)
    if starts is not None:
        reset_val = -500.0 if dtype == torch.float64 else -40.0
        a_raw = torch.where(starts.unsqueeze(-1), torch.full_like(a_raw, reset_val), a_raw)
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        a_raw = F.pad(a_raw, (0, 0, 0, pad))
        Bm = F.pad(Bm, (0, 0, 0, pad))
        Cm = F.pad(Cm, (0, 0, 0, pad))
    nc = (T + pad) // Q
    X = (x * dt[..., None]).reshape(B, nc, Q, H, P)
    a = a_raw.reshape(B, nc, Q, H).permute(0, 3, 1, 2)
    Bc, Cc = Bm.reshape(B, nc, Q, -1), Cm.reshape(B, nc, Q, -1)
    acs = torch.cumsum(a, dim=-1)
    L = torch.exp(_segsum(a))
    y_diag = torch.einsum("bcln,bcsn,bhcls,bcshp->bclhp", Cc, Bc, L, X)
    decay = torch.exp(acs[..., -1:] - acs)
    states = torch.einsum("bcln,bhcl,bclhp->bchpn", Bc, decay, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    last = F.pad(acs[..., -1], (1, 0))
    decay_chunk = torch.exp(_segsum(last))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    y_off = torch.einsum("bcln,bchpn,bhcl->bclhp", Cc, states, torch.exp(acs))
    y = (y_diag + y_off).reshape(B, nc * Q, H, P)[:, :T]
    return y + skip


class Mamba2(nn.Module):
    """gpt_ext.Mamba2 for CUDA with O(1)-memory incremental step decoding (`forward_step`)."""

    def __init__(self, cfg, e: dict):
        super().__init__()
        m = e.get("mamba") or {}
        W = cfg.width
        self.d_inner = int(m.get("expand", 2)) * W
        self.H = int(m.get("heads") or max(1, self.d_inner // 32))
        if self.d_inner % self.H:
            raise NotImplementedError("model.mamba.heads must divide expand x width")
        self.P = self.d_inner // self.H
        self.N = int(m.get("d_state", 16))
        self.K = int(m.get("d_conv", 4))
        self.chunk = int(m.get("chunk", 64))
        conv_dim = self.d_inner + 2 * self.N
        self.in_proj = nn.Linear(W, 2 * self.d_inner + 2 * self.N + self.H, bias=False)
        self.conv_w = nn.Parameter(torch.randn(conv_dim, self.K, 1) / math.sqrt(self.K))
        self.conv_b = nn.Parameter(torch.zeros(conv_dim))
        self.A_log = nn.Parameter(torch.log(torch.rand(self.H) * 15 + 1))
        dt0 = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))
        self.D = nn.Parameter(torch.ones(self.H))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, W, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        di, N = self.d_inner, self.N
        z, xbc, dt = torch.split(self.in_proj(x), [di, di + 2 * N, self.H], dim=-1)
        xbc = F.silu(causal_conv(xbc, self.conv_w, self.conv_b, self.K, doc_ids=doc_ids))
        xs, Bm, Cm = torch.split(xbc, [di, N, N], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias)
        A = -torch.exp(self.A_log)
        y = ssd(
            xs.reshape(B, T, self.H, self.P),
            dt,
            A,
            Bm,
            Cm,
            self.D,
            self.chunk,
            doc_ids=doc_ids,
            cu_seqlens=cu_seqlens,
        ).reshape(B, T, di)
        return self.out_proj(self.norm(y.to(x.dtype) * F.silu(z)))

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Incremental prefill or 1-token recurrent step updating `cache.conv_state` and `cache.ssm_state`.

        When `valid_mask` (`(B, T)` bool) is provided, left-pad and post-`<end>` positions are strict
        no-ops on both `conv_state` and `ssm_state`, ensuring exact parity with right-padded `forward`.
        """
        B, T, _ = x.shape
        di, N, K = self.d_inner, self.N, self.K
        conv_dim = di + 2 * N
        z, xbc_raw, dt = torch.split(self.in_proj(x), [di, conv_dim, self.H], dim=-1)
        has_pad = valid_mask is not None and not bool(valid_mask.all())
        if not has_pad:
            if cache.conv_state is None:
                conv_in = F.pad(xbc_raw.transpose(1, 2), (K - 1, 0))
            else:
                conv_in = torch.cat([cache.conv_state, xbc_raw.transpose(1, 2)], dim=-1)
            cache.conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
            xbc = F.silu(F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2))
        else:
            assert valid_mask is not None
            buf = (
                torch.zeros((B, conv_dim, max(0, K - 1)), dtype=xbc_raw.dtype, device=x.device)
                if cache.conv_state is None
                else cache.conv_state
            )
            wf = self.conv_w.reshape(conv_dim, K).to(xbc_raw.dtype)
            bf = self.conv_b.to(xbc_raw.dtype)
            conv_outs = []
            for t in range(T):
                xt = xbc_raw[:, t, :]  # (B, conv_dim)
                win = torch.cat([buf, xt.unsqueeze(-1)], dim=-1) if K > 1 else xt.unsqueeze(-1)
                yt = F.silu((win * wf.unsqueeze(0)).sum(dim=-1) + bf.unsqueeze(0))
                conv_outs.append(yt)
                if K > 1:
                    vt = valid_mask[:, t].view(B, 1, 1)
                    next_buf = win[:, :, 1:]
                    buf = torch.where(vt, next_buf, buf)
            cache.conv_state = buf
            xbc = torch.stack(conv_outs, dim=1)
        xs, Bm, Cm = torch.split(xbc, [di, N, N], dim=-1)
        xs = xs.reshape(B, T, self.H, self.P).float()
        Bm, Cm = Bm.float(), Cm.float()
        dt = F.softplus(dt.float() + self.dt_bias)
        A = -torch.exp(self.A_log.float())
        h = cache.ssm_state
        if h is None:
            h = torch.zeros((B, self.H, self.P, N), dtype=torch.float32, device=x.device)
        outs = []
        for t in range(T):
            decay = torch.exp(dt[:, t] * A[None])[..., None, None]
            h_new = h * decay + (dt[:, t][..., None, None] * xs[:, t][..., None]) * Bm[:, t][:, None, None, :]
            if has_pad:
                assert valid_mask is not None
                h = torch.where(valid_mask[:, t].view(B, 1, 1, 1), h_new, h)
            else:
                h = h_new
            outs.append((h * Cm[:, t][:, None, None, :]).sum(-1) + xs[:, t] * self.D.float()[None, :, None])
        cache.ssm_state = h
        y = torch.stack(outs, dim=1).reshape(B, T, di)
        return self.out_proj(self.norm(y.to(x.dtype) * F.silu(z)))


# ---------------------------------------------------------------- Gated DeltaNet & KDA (CUDA parity with gpt_ext)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def delta_rule_torch(
    q,
    k,
    v,
    g,
    beta,
    chunk: int = 32,
    *,
    doc_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    _force_torch: bool = False,
):
    """Chunked Gated DeltaNet in PyTorch (with `<eos>` reset when `doc_ids`/`cu_seqlens` is set).

    Note: `DeltaNet.forward` already pre-scales `q` by `D ** -0.5`, so `fla`'s
    `chunk_gated_delta_rule` MUST receive `scale=1.0` (matching `ssd_gla` and `forward_step`).
    """
    if not _force_torch and q.is_cuda and "delta" in kernels():
        kernel = fla_delta_rule()
        if kernel is not None:
            cdtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else torch.float32
            if cu_seqlens is not None:
                B, T, H, Dk = q.shape
                Dv = v.shape[-1]
                out, _ = kernel(
                    q.to(cdtype).reshape(1, B * T, H, Dk),
                    k.to(cdtype).reshape(1, B * T, H, Dk),
                    v.to(cdtype).reshape(1, B * T, H, Dv),
                    g.float().reshape(1, B * T, H),
                    beta.float().reshape(1, B * T, H),
                    scale=1.0,
                    cu_seqlens=cu_seqlens,
                )
                return out.reshape(B, T, H, Dv)
            g_in = g.float()
            starts = _doc_starts(doc_ids)
            if starts is not None:
                g_in = torch.where(starts.unsqueeze(-1), torch.full_like(g_in, -40.0), g_in)
            out, _ = kernel(q.to(cdtype), k.to(cdtype), v.to(cdtype), g_in, beta.float(), scale=1.0)
            return out
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    C = min(chunk, T)
    pad = (-T) % C
    q, k, v, g, beta = (a.float() for a in (q, k, v, g, beta))
    starts = _doc_starts(doc_ids)
    if starts is not None:
        g = torch.where(starts.unsqueeze(-1), torch.full_like(g, -40.0), g)
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    n = (T + pad) // C
    sh = lambda a: a.reshape(B, n, C, H, -1).permute(0, 3, 1, 2, 4)  # noqa: E731
    q, k, v = sh(q), sh(k), sh(v)
    g = g.reshape(B, n, C, H).permute(0, 3, 1, 2)
    beta = beta.reshape(B, n, C, H).permute(0, 3, 1, 2)
    G = torch.cumsum(g, dim=-1)
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    strict = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.float32), diagonal=-1)
    incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool))
    diff = G[..., :, None] - G[..., None, :]
    decay = torch.exp(torch.where(incl, diff, torch.full_like(diff, -float("inf"))))
    A = (beta[..., None] * (k @ k.transpose(-1, -2)) * decay) * strict
    inv = eye - A
    P = -A
    m = 1
    while m < C:
        P = P @ P
        inv = inv @ (eye + P)
        m *= 2
    value = inv @ (v * beta[..., None])
    k_cum = inv @ (k * (beta * torch.exp(G))[..., None])
    qk = (q @ k.transpose(-1, -2)) * decay
    qg = q * torch.exp(G)[..., None]
    kd = k * torch.exp(G[..., -1:] - G)[..., None]
    S = torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    outs = []
    for i in range(n):
        d = value[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qg[:, :, i] @ S + qk[:, :, i] @ d)
        S = S * torch.exp(G[:, :, i, -1])[..., None, None] + kd[:, :, i].transpose(-1, -2) @ d
    o = torch.stack(outs, dim=2)
    return o.permute(0, 2, 3, 1, 4).reshape(B, n * C, H, Dv)[:, :T]


def delta_rule_channel_torch(q, k, v, g, beta, chunk: int = 16, *, doc_ids: torch.Tensor | None = None):
    """Channel-wise decay DeltaNet (Kimi Delta Attention) matching gpt_ext.delta_rule_channel."""
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    C = min(chunk, T)
    pad = (-T) % C
    q, k, v, g, beta = (a.float() for a in (q, k, v, g, beta))
    starts = _doc_starts(doc_ids)
    if starts is not None:
        g = torch.where(starts[..., None, None], torch.full_like(g, -40.0), g)
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    n = (T + pad) // C
    sh = lambda a: a.reshape(B, n, C, H, -1).permute(0, 3, 1, 2, 4)  # noqa: E731
    q, k, v, g = sh(q), sh(k), sh(v), sh(g)
    beta = beta.reshape(B, n, C, H).permute(0, 3, 1, 2)
    G = torch.cumsum(g, dim=-2)
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    strict = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.float32), diagonal=-1)
    incl = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.float32))
    ke, kn, qe = k * torch.exp(G), k * torch.exp(-G), q * torch.exp(G)
    A = ((ke * beta[..., None]) @ kn.transpose(-1, -2)) * strict
    inv, P, m = eye - A, -A, 1
    while m < C:
        P = P @ P
        inv = inv @ (eye + P)
        m *= 2
    value = inv @ (v * beta[..., None])
    k_cum = inv @ (ke * beta[..., None])
    qk = (qe @ kn.transpose(-1, -2)) * incl
    kd = k * torch.exp(G[..., -1:, :] - G)
    S = torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    outs = []
    for i in range(n):
        d = value[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qe[:, :, i] @ S + qk[:, :, i] @ d)
        S = torch.exp(G[:, :, i, -1])[..., None] * S + kd[:, :, i].transpose(-1, -2) @ d
    o = torch.stack(outs, dim=2)
    return o.permute(0, 2, 3, 1, 4).reshape(B, n * C, H, Dv)[:, :T]


class DeltaNet(nn.Module):
    """Gated DeltaNet / Kimi Delta Attention (exact parameter-name parity with gpt_ext.DeltaNet)."""

    def __init__(self, cfg, e: dict, channel: bool = False):
        super().__init__()
        m = e.get("deltanet") or {}
        self.channel = channel
        W = cfg.width
        self.H = int(m.get("heads") or cfg.heads)
        self.D = int(m.get("head_dim") or e.get("head_dim") or max(4, W // self.H))
        self.K = int(m.get("d_conv", 4))
        self.chunk = int(m.get("chunk", 16 if channel else 32))
        self.allow_neg_eigval = bool(m.get("allow_neg_eigval", False))
        inner = self.H * self.D
        self.qkv = nn.Linear(W, 3 * inner, bias=False)
        self.b_proj = nn.Linear(W, self.H, bias=False)
        self.a_proj = nn.Linear(W, inner if channel else self.H, bias=False)
        self.z_proj = nn.Linear(W, inner, bias=False)
        self.conv_w = nn.Parameter(torch.randn(3 * inner, self.K, 1) / math.sqrt(self.K))
        self.conv_b = nn.Parameter(torch.zeros(3 * inner))
        gshape = (inner,) if channel else (self.H,)
        self.A_log = nn.Parameter(torch.log(torch.rand(gshape) * 15 + 1))
        dt0 = torch.exp(torch.rand(gshape) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))
        self.norm = RMSNorm(self.D)
        self.out_proj = nn.Linear(inner, W, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.H, self.D
        qkv = F.silu(causal_conv(self.qkv(x), self.conv_w, self.conv_b, self.K, doc_ids=doc_ids))
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        q, k = l2norm(q.float()) * (D**-0.5), l2norm(k.float())
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * torch.sigmoid(self.b_proj(x).float())
        g = -torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        if self.channel:
            g = torch.clamp(g, min=-0.5).reshape(B, T, H, D)
            o = delta_rule_channel_torch(q, k, v, g, beta, self.chunk, doc_ids=doc_ids).to(x.dtype)
        else:
            o = delta_rule_torch(q, k, v, g, beta, self.chunk, doc_ids=doc_ids, cu_seqlens=cu_seqlens).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))

    def forward_step(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """O(1)-memory recurrent DeltaNet/KDA decoding step.

        When `valid_mask` (`(B, T)` bool) is provided, left-pad and post-`<end>` positions are strict
        no-ops on both `delta_conv_state` and `delta_state`, ensuring exact bit-level parity with
        right-padded `forward_hidden` and unlocking incremental multi-turn caching on hybrid hulls.
        """
        B, T, _ = x.shape
        H, D, K = self.H, self.D, self.K
        conv_dim = 3 * H * D
        raw_qkv = self.qkv(x)
        has_pad = valid_mask is not None and not bool(valid_mask.all())
        if not has_pad:
            if cache.delta_conv_state is None:
                conv_in = F.pad(raw_qkv.transpose(1, 2), (K - 1, 0))
            else:
                conv_in = torch.cat([cache.delta_conv_state, raw_qkv.transpose(1, 2)], dim=-1)
            cache.delta_conv_state = conv_in[:, :, -(K - 1) :] if K > 1 else conv_in[:, :, :0]
            qkv = F.silu(F.conv1d(conv_in, self.conv_w.reshape(conv_dim, 1, K), self.conv_b, groups=conv_dim).transpose(1, 2))
        else:
            assert valid_mask is not None
            buf = (
                torch.zeros((B, conv_dim, max(0, K - 1)), dtype=raw_qkv.dtype, device=x.device)
                if cache.delta_conv_state is None
                else cache.delta_conv_state
            )
            wf = self.conv_w.reshape(conv_dim, K).to(raw_qkv.dtype)
            bf = self.conv_b.to(raw_qkv.dtype)
            conv_outs = []
            for t in range(T):
                xt = raw_qkv[:, t, :]
                win = torch.cat([buf, xt.unsqueeze(-1)], dim=-1) if K > 1 else xt.unsqueeze(-1)
                yt = F.silu((win * wf.unsqueeze(0)).sum(dim=-1) + bf.unsqueeze(0))
                conv_outs.append(yt)
                if K > 1:
                    vt = valid_mask[:, t].view(B, 1, 1)
                    next_buf = win[:, :, 1:]
                    buf = torch.where(vt, next_buf, buf)
            cache.delta_conv_state = buf
            qkv = torch.stack(conv_outs, dim=1)
        q, k, v = (a.reshape(B, T, H, D) for a in torch.chunk(qkv, 3, dim=-1))
        q, k, v = l2norm(q.float()) * (D**-0.5), l2norm(k.float()), v.float()
        beta_scale = 2.0 if self.allow_neg_eigval else 1.0
        beta = beta_scale * torch.sigmoid(self.b_proj(x).float())
        g = -torch.exp(self.A_log.float()) * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        if self.channel:
            g = torch.clamp(g, min=-0.5).reshape(B, T, H, D)
        S = cache.delta_state
        if S is None:
            S = torch.zeros((B, H, D, D), dtype=torch.float32, device=x.device)
        outs = []
        for t in range(T):
            if self.channel:
                S_dec = S * torch.exp(g[:, t])[..., None]
            else:
                S_dec = S * torch.exp(g[:, t])[..., None, None]
            kv = (S_dec * k[:, t][..., None]).sum(2)
            delta = (v[:, t] - kv) * beta[:, t][..., None]
            S_new = S_dec + k[:, t][..., None] * delta[:, :, None, :]
            if has_pad:
                assert valid_mask is not None
                S = torch.where(valid_mask[:, t].view(B, 1, 1, 1), S_new, S)
            else:
                S = S_new
            outs.append((S * q[:, t][..., None]).sum(2))
        cache.delta_state = S
        o = torch.stack(outs, dim=1).to(x.dtype)
        z = self.z_proj(x).reshape(B, T, H, D)
        return self.out_proj((self.norm(o) * F.silu(z)).reshape(B, T, H * D))


class Block(nn.Module):
    """Full gpt_ext.BlockX parity in PyTorch: pre/post/sandwich norm, hybrid mixers, branch, DeltaNet/KDA."""

    def __init__(self, cfg, e: dict, entry: dict | None = None):
        super().__init__()
        if entry is None:
            kind = components.MIXER_NAMES.get(e.get("mixer") or getattr(cfg, "mixer", "attention"), "attn")
            ffn = e.get("feed_forward") or getattr(cfg, "feed_forward", "gelu")
            layer_e = e
        else:
            kind, ffn = entry["kind"], entry["ffn"]
            layer_e = {
                **e,
                **{
                    k: v
                    for k, v in entry.items()
                    if k in ("window", "positions", "head_dim", "moe", "mamba", "deltanet", "branches", "attn_sink")
                },
            }
        place = layer_e.get("norm_place", "pre")
        if place not in ("pre", "post", "sandwich"):
            raise NotImplementedError(f"model.norm_place {place!r} is unsupported")
        if ffn not in ("gelu", "swiglu", "geglu", "relu2", "moe", "none"):
            raise NotImplementedError(f"feed_forward {ffn!r} is not built for CUDA")
        self.kind = kind
        self.place = place
        # (3 December, step 7 of the CUDA plan) `mla` is latent attention, held where attention is: the lenses, the
        # cache and the head tools read it as they read attention
        self.attn = MLA(cfg, layer_e) if kind == "mla" else AttnX(cfg, layer_e) if kind in ("attn", "parallel", "branch") else None
        if kind == "branch":
            n = int(layer_e.get("branches") or 2)
            self.branch_attns = nn.ModuleList([AttnX(cfg, layer_e) for _ in range(max(1, n - 1))])
        else:
            self.branch_attns = None
        self.ssm = Mamba2(cfg, layer_e) if kind in ("ssm", "parallel") else None
        self.delta = DeltaNet(cfg, layer_e, channel=(kind == "kda")) if kind in ("deltanet", "kda") else None
        # (3 December, step 8 of the CUDA plan) sparse attention's scorer, on attention and latent attention layers
        self.indexer = Indexer(cfg, layer_e, self.attn) if layer_e.get("sparse_attn") and kind in ("attn", "mla") else None
        if kind != "ffn_only":
            self.ln1 = norm_of(cfg)
            if self.place == "sandwich":
                self.ln1b = norm_of(cfg)
        self.ffn_kind = ffn
        self.mlp: FFN | MoE | None = None
        if ffn != "none":
            hidden = ffn_hidden(cfg.width, ffn, layer_e.get("ffn_ratio"))
            if ffn == "moe":
                if not layer_e.get("moe"):
                    raise ValueError("a layer uses a mixture of experts: model.moe needs experts and top_k")
                self.mlp = MoE(cfg.width, hidden, layer_e["moe"])
            else:
                self.mlp = FFN(cfg.width, ffn, hidden)
            self.ln2 = norm_of(cfg)
            if self.place == "sandwich":
                self.ln2b = norm_of(cfg)
        # (3 December, step 6 of the CUDA plan) block attention residuals: each sublayer owns a query, zero at the
        # start (a plain average of its sources), and an RMSNorm the sources are scored through
        self.attn_res = bool(layer_e.get("attn_res"))
        if self.attn_res:
            if kind != "ffn_only":
                self.res1 = nn.Parameter(torch.zeros(cfg.width))
                self.res1_norm = RMSNorm(cfg.width)
            if self.mlp is not None:
                self.res2 = nn.Parameter(torch.zeros(cfg.width))
                self.res2_norm = RMSNorm(cfg.width)

    def res_input(self, which: int, sources: list[torch.Tensor]) -> torch.Tensor:
        """A sublayer's input under block attention residuals: its query scores each source through its RMSNorm (no
        scaling, as the reference's pseudocode has it), a softmax over the sources, and the weighted sum of the sources
        as they are. `which` is 1 for the mixer, 2 for the feed-forward."""
        return res_mix(getattr(self, f"res{which}"), getattr(self, f"res{which}_norm"), sources)

    def res_step(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor | None,
        v1: torch.Tensor | None = None,
        *,
        aux: list | None = None,
        **kw,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`step` under block attention residuals: the sources are the finished blocks (the embedding first) and the
        current block's running sum once it has one; each sublayer reads its mix of them through its usual pre-norm and
        adds its output to the running sum, which comes back. There is no residual stream beside it."""
        own = None
        if self.kind != "ffn_only":
            h = self.res_input(1, blocks + ([partial] if partial is not None else []))
            y, own = self._mix(self.ln1(h), v1, aux=aux, **kw)
            partial = y if partial is None else partial + y
        if self.mlp is not None:
            h = self.res_input(2, blocks + ([partial] if partial is not None else []))
            y = self.ffn_out(self.ln2(h), aux)
            partial = y if partial is None else partial + y
        assert partial is not None
        return partial, own

    def mix_input(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.place == "post" else self.ln1(x)

    def ffn_out(self, h: torch.Tensor, aux: list | None = None) -> torch.Tensor:
        """The feed-forward's output on its input `h`, without the residual add (the mixer's is `_mix`). A mixture of
        experts appends its weighted balancing loss to `aux` when one is given."""
        if isinstance(self.mlp, MoE):
            y, a = self.mlp.route(h)
            if aux is not None:
                aux.append(a)
            return y
        return cast(FFN, self.mlp)(h)

    def _mix(
        self,
        h: torch.Tensor,
        v1: torch.Tensor | None,
        *,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: LayerCache | None = None,
        offset: int = 0,
        block_mask=None,
        flex_attn=None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        aux: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        outs, own = [], None
        if self.attn is not None:
            ck, cv = self.attn.CACHE  # keys and values, or latent attention's notes and RoPE keys
            got = (getattr(cache, ck), getattr(cache, cv)) if cache is not None else (None, None)
            kv = got if got[0] is not None and got[1] is not None else None
            mask = attn_mask
            if self.indexer is not None:  # sparse attention: the scorer's choice, and its KL term while training
                mask, kl = self.indexer(h, self.attn, attn_mask=attn_mask, cache=cache, offset=offset,
                                        position_ids=position_ids)  # fmt: skip
                if kl is not None and aux is not None:
                    aux.append(kl)
            a, own, new_kv = self.attn.run(
                h,
                v1,
                attn_mask=mask,
                position_ids=position_ids,
                kv_cache=kv,
                offset=offset,
                block_mask=block_mask,
                flex_attn=flex_attn,
            )
            if cache is not None:
                setattr(cache, ck, new_kv[0])
                setattr(cache, cv, new_kv[1])
            outs.append(a)
        if self.branch_attns is not None:
            new_bkv = []
            for bi, ba in enumerate(self.branch_attns):
                bkv = cache.branch_kv[bi] if (cache is not None and cache.branch_kv is not None) else None
                bo, _, nb = cast(AttnX, ba).run(
                    h,
                    v1,
                    attn_mask=attn_mask,
                    position_ids=position_ids,
                    kv_cache=bkv,
                    offset=offset,
                    block_mask=block_mask,
                    flex_attn=flex_attn,
                )
                outs.append(bo)
                new_bkv.append(nb)
            if cache is not None:
                cache.branch_kv = new_bkv
        if self.ssm is not None:
            outs.append(
                self.ssm.forward_step(h, cache, valid_mask=valid_mask)
                if cache is not None
                else self.ssm(h, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
            )
        if self.delta is not None:
            outs.append(
                self.delta.forward_step(h, cache, valid_mask=valid_mask)
                if cache is not None
                else self.delta(h, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
            )
        y = outs[0]
        for o in outs[1:]:
            y = y + o
        return y, own

    def step(
        self,
        x: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: LayerCache | None = None,
        offset: int = 0,
        block_mask=None,
        flex_attn=None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        aux: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.attn_res:
            # (3 December) a reader that walks the layers itself and adds each to one stream (a steering test, a lens
            # written by hand) would read a model this ship is not: the model's own walk is GPTExt._walk_res
            raise NotImplementedError(
                "model.attn_res (block attention residuals): a block is walked by GPTExt._walk_res (Block.res_step), "
                "not Block.step: there is no one residual stream to add its output to"
            )
        own = None
        if self.kind != "ffn_only":
            y, own = self._mix(
                self.mix_input(x),
                v1,
                attn_mask=attn_mask,
                position_ids=position_ids,
                cache=cache,
                offset=offset,
                block_mask=block_mask,
                flex_attn=flex_attn,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                valid_mask=valid_mask,
                aux=aux,
            )
            x = self.ln1(x + y) if self.place == "post" else x + (self.ln1b(y) if self.place == "sandwich" else y)
        if self.mlp is not None:
            if self.place == "post":
                x = self.ln2(x + self.ffn_out(x, aux))
            else:
                y = self.ffn_out(self.ln2(x), aux)
                x = x + (self.ln2b(y) if self.place == "sandwich" else y)
        return x, own

    def forward(self, x: torch.Tensor, v1: torch.Tensor | None = None) -> torch.Tensor:
        return self.step(x, v1)[0]


class MTPHead(nn.Module):
    """Lightweight Multi-Token Prediction (MTP) auxiliary head (DeepSeek-V3 style, zero inference cost).

    Combines normalized previous hidden state `h` with normalized target embedding `e` via a gated
    linear projection back to `width`, then shares the model's tied `output_weight()` for predicting
    horizon `t + k + 1`. Discarded cleanly at inference via `inference_state_dict()`.
    """

    def __init__(self, width: int):
        super().__init__()
        self.h_norm = RMSNorm(width)
        self.e_norm = RMSNorm(width)
        self.proj = nn.Linear(2 * width, width, bias=False)
        self.out_norm = RMSNorm(width)

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.h_norm(h), self.e_norm(next_emb)], dim=-1)
        return self.out_norm(h + self.proj(x))


class GPTExt(nn.Module):
    backend = "torch"
    """Full `gpt_ext.GPTExt` in PyTorch: hybrid layouts, GQA, DeltaNet/KDA, Mamba-2, sliding window,
    sandwich norm, value residual, µP, doc masking, activation checkpointing, and native KV+SSM caching."""

    def __init__(self, cfg):
        nn.Module.__init__(self)
        e = components.decode(getattr(cfg, "ext", "")) or {}
        self.cfg, self.e = cfg, e
        self.mup = bool(e.get("mup", False))
        self.mup_base_width = int(e.get("mup_base_width") or 64)
        self.width_mult = (cfg.width / self.mup_base_width) if self.mup else 1.0
        self.doc_mask = bool(e.get("doc_mask", False))
        self.grad_checkpoint = False

        edim = int(e.get("embed_dim") or cfg.width)
        self.factorised = edim != cfg.width
        self.untied = e.get("embeddings") == "untied"
        self.tok = TiedEmbedding(cfg.vocab, edim) if not self.untied else nn.Embedding(cfg.vocab, edim)
        if self.factorised:
            self.embed_up = nn.Linear(edim, cfg.width, bias=False)
            self.embed_down = nn.Linear(cfg.width, edim, bias=False)
        if self.untied:
            self.head = nn.Linear(edim, cfg.vocab, bias=False)
        self.rotary = cfg.positions != "learned"
        if not self.rotary:
            self.pos = nn.Embedding(cfg.context, cfg.width)

        plan = components.layer_plan(cfg, e)
        every = int((e.get("share") or {}).get("every") or 1)
        unique = math.ceil(cfg.layers / every)
        made = [Block(cfg, e, plan[i * every]) for i in range(unique)]
        self.every = every
        # the unique blocks only, as gpt_ext.GPTExt holds them, so the two backends name their weights alike
        # (layers.0, layers.1, ...) and a shared hull's weights move between them; stack() repeats each `every` times
        self.layers = nn.ModuleList(made)
        self.loop = int(getattr(cfg, "loop", 1) or 1)
        self.ln_f = norm_of(cfg)
        self.unet = bool(e.get("unet_skips"))
        if self.unet:
            self.skip_w = nn.Parameter(torch.ones(max(1, cfg.layers * self.loop // 2)))
        self.mtp = int(e.get("mtp") or 0)
        if self.mtp > 0:
            self.mtp_heads = nn.ModuleList([MTPHead(cfg.width) for _ in range(self.mtp)])
        # (3 December, step 6 of the CUDA plan) block attention residuals: the final norm's own query and RMSNorm
        ar = e.get("attn_res") or {}
        self.attn_res = bool(ar)
        self.res_block = int(ar.get("block") or 0) if ar else 0
        if self.attn_res:
            clash = [name for name, on in (("unet_skips", self.unet), ("share", every > 1), ("loop above 1", self.loop > 1),
                                           ("norm_place other than pre", any(cast(Block, m).place != "pre" for m in made)))
                     if on]  # fmt: skip
            if clash:
                raise ValueError(f"model.attn_res cannot be combined with {', '.join(clash)} (not in its first version)")
            if not 1 <= self.res_block <= cfg.layers:
                raise ValueError(f"model.attn_res.block ({self.res_block}) must be between 1 and the layers ({cfg.layers})")
            self.res_f = nn.Parameter(torch.zeros(cfg.width))
            self.res_f_norm = RMSNorm(cfg.width)
        self._init()

    def stack(self) -> list[Block]:
        once = [cast(Block, b) for b in self.layers for _ in range(self.every)][: self.cfg.layers]
        return [b for _ in range(self.loop) for b in once]

    def depth(self) -> int:
        return self.cfg.layers * self.loop

    def attention_layers(self) -> list[int]:
        return [i for i, b in enumerate(self.stack()) if b.attn is not None]

    def set_stretch(self, rope_base: float | None = None, yarn_factor: float | None = None) -> None:
        seen = set()
        for mod in self.layers:
            b = cast(Block, mod)
            if id(b) in seen:
                continue
            seen.add(id(b))
            if b.attn is not None and b.attn.rope is not None:
                b.attn.rope.set_stretch(rope_base=rope_base, yarn_factor=yarn_factor)
            if b.branch_attns is not None:
                for ba_mod in b.branch_attns:
                    ba = cast(AttnX, ba_mod)
                    if ba.rope is not None:
                        ba.rope.set_stretch(rope_base=rope_base, yarn_factor=yarn_factor)

    @torch.no_grad()
    def _init(self):
        base_std = 0.02
        # In µP: hidden matrix init scales by 1 / sqrt(width_mult), embeddings stay O(1) std
        hidden_std = base_std / math.sqrt(self.width_mult) if self.mup else base_std
        resid = hidden_std / math.sqrt(2 * self.cfg.layers * self.loop)
        nn.init.normal_(self.tok.weight, std=base_std)
        if not self.rotary:
            nn.init.normal_(self.pos.weight, std=base_std)
        for lin in [getattr(self, n) for n in ("embed_up", "embed_down") if hasattr(self, n)]:
            nn.init.normal_(lin.weight, std=hidden_std)
        if self.untied:
            # µP readout initialized to 0 or scaled by 1/width_mult for zero-shot transfer
            if self.mup:
                nn.init.zeros_(self.head.weight)
            else:
                nn.init.normal_(self.head.weight, std=base_std)
        for b in {id(x): cast(Block, x) for x in self.layers}.values():
            pairs: list[tuple[nn.Linear, float]] = []
            attns: list[AttnX] = ([b.attn] if b.attn is not None else []) + (
                [cast(AttnX, ba) for ba in b.branch_attns] if b.branch_attns is not None else []
            )
            for a in attns:
                pairs += [(lin, hidden_std) for lin in a.input_projs()] + [(a.proj, resid)]
            if b.ssm is not None:
                pairs += [(b.ssm.in_proj, hidden_std), (b.ssm.out_proj, resid)]
            if b.delta is not None:
                d = b.delta
                pairs += [
                    (d.qkv, hidden_std),
                    (d.b_proj, hidden_std),
                    (d.a_proj, hidden_std),
                    (d.z_proj, hidden_std),
                    (d.out_proj, resid),
                ]
            if isinstance(b.mlp, MoE):
                # gpt_ext's: the router and each expert's up at the hidden std, each expert's down at the residual's
                pairs.append((b.mlp.router, hidden_std))
                lat = b.mlp.latent > 0
                if lat:  # (step 4) the way up writes the residual; the routed experts' downs then write the latent
                    pairs += [(b.mlp.latent_down, hidden_std), (b.mlp.latent_up, resid)]
                for ex in [*b.mlp.experts, *b.mlp.shared]:
                    ex = cast(FFN, ex)
                    writes_residual = not lat or ex in list(b.mlp.shared)
                    pairs += [(ex.up, hidden_std), (ex.down, resid if writes_residual else hidden_std)]
                    if hasattr(ex, "gate"):  # a swiglu expert's third matrix
                        pairs.append((ex.gate, hidden_std))
            elif b.mlp is not None:
                pairs += [(b.mlp.up, hidden_std), (b.mlp.down, resid)]
                if hasattr(b.mlp, "gate"):
                    pairs.append((b.mlp.gate, hidden_std))
            for lin, s in pairs:
                nn.init.normal_(lin.weight, std=s)
        if self.mtp > 0:
            for mh in self.mtp_heads:
                nn.init.normal_(cast(MTPHead, mh).proj.weight, std=resid)

    def mup_lr_scales(self) -> dict[str, float]:
        """Per-parameter µP LR multipliers: hidden 2-D matrices scale by 1 / width_mult, embeddings & 1-D stay 1.0."""
        if not self.mup:
            return {}
        inv = 1.0 / self.width_mult
        return {
            k: (inv if (k.startswith("layers.") and p.ndim >= 2) else 1.0)
            for k, p in self.named_parameters()
        }

    @property
    def device(self):
        return self.tok.weight.device

    def embed(self, tokens, offset: int = 0, position_ids: torch.Tensor | None = None):
        x = self.tok(tokens)
        if self.factorised:
            x = self.embed_up(x)
        if self.rotary:
            return x
        if position_ids is not None:
            return x + self.pos(position_ids.clamp(0, self.cfg.context - 1))
        return x + self.pos(torch.arange(offset, offset + tokens.shape[1], device=tokens.device))

    def output_weight(self) -> torch.Tensor:
        return self.head.weight if self.untied else cast(TiedEmbedding, self.tok).table()

    def logits_scale(self) -> float:
        return (1.0 / self.width_mult) if self.mup else 1.0

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_f(x)
        if self.factorised:
            x = self.embed_down(x)
        out = self.head(x) if self.untied else cast(TiedEmbedding, self.tok).as_linear(x)
        return out * self.logits_scale() if self.mup else out

    def _walk(
        self,
        x: torch.Tensor,
        *,
        visit=None,
        keep=None,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: ModelCache | None = None,
        offset: int = 0,
        block_mask=None,
        flex_attn=None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        aux: list | None = None,
    ) -> torch.Tensor:
        """The stack, block by block. `aux`, when given, collects each block's extra loss terms (a mixture of experts'
        balancing loss), returned through the checkpoint as an output so recomputation cannot lose them."""
        if self.attn_res:
            return self._walk_res(
                x, visit=visit, keep=keep, cache=cache, aux=aux, attn_mask=attn_mask, position_ids=position_ids,
                offset=offset, block_mask=block_mask, flex_attn=flex_attn, doc_ids=doc_ids, cu_seqlens=cu_seqlens,
                valid_mask=valid_mask,
            )
        v1, skips = None, []
        stack = self.stack()
        D = len(stack)
        n_enc = D // 2 if self.unet else 0
        for i, b in enumerate(stack):
            if self.unet and i >= n_enc and skips:
                x = x + self.skip_w[i - n_enc].to(x.dtype) * skips.pop()
            if visit is not None:
                visit(i, b, x)
            lc = cache.layers[i] if cache is not None else None
            if self.grad_checkpoint and self.training and cache is None and not self.unet:
                # (27 November) the block's own values come back out of the checkpoint and the first layer's go in.
                # Until this date a checkpointed block was run with no first-layer values and handed none on, so a
                # value-residual hull under grad_checkpoint never mixed the first layer's values in: it trained a
                # different model from the one the same spec trains without checkpointing.
                def run(h, first, blk=b):
                    acc: list = []
                    out, own_ = blk.step(
                        h,
                        first,
                        attn_mask=attn_mask,
                        position_ids=position_ids,
                        block_mask=block_mask,
                        flex_attn=flex_attn,
                        doc_ids=doc_ids,
                        cu_seqlens=cu_seqlens,
                        aux=acc,
                    )
                    return out, own_, (torch.stack(acc).sum() if acc else None)

                x, own, extra = grad_ckpt(run, x, v1, use_reentrant=False)
                if extra is not None and aux is not None:
                    aux.append(extra)
            else:
                x, own = b.step(
                    x,
                    v1,
                    attn_mask=attn_mask,
                    position_ids=position_ids,
                    cache=lc,
                    offset=offset,
                    block_mask=block_mask,
                    flex_attn=flex_attn,
                    doc_ids=doc_ids,
                    cu_seqlens=cu_seqlens,
                    valid_mask=valid_mask,
                    aux=aux,
                )
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if self.unet and i < n_enc:
                skips.append(x)
            if keep is not None:
                keep.append(x)
            if getattr(self, "break_between_blocks", False) and self.training:
                # (26 November) one compiled graph a block, so a block's gradients are finished while the block below
                # is still in backward: distributed.GradOverlap sends them to the other cards meanwhile. Uncompiled,
                # graph_break does nothing.
                torch._dynamo.graph_break()
        return x

    def _walk_res(
        self,
        x: torch.Tensor,
        *,
        visit=None,
        keep=None,
        cache: ModelCache | None = None,
        aux: list | None = None,
        offset: int = 0,
        valid_mask: torch.Tensor | None = None,
        **kw,
    ) -> torch.Tensor:
        """The stack under block attention residuals (3 December, step 6 of the CUDA plan; Moonshot, arXiv
        2603.15031). The sources start as the embedding alone; each layer adds its sublayers' outputs to the current
        block's running sum, and every `attn_res.block` layers that sum is closed into a source of its own. What comes
        out is the final query's (`res_f`) mix of the sources, for ln_f and the head. A piece's sources are its own, so
        the cached step needs nothing new. Under grad_checkpoint the sources go into each block as tensor inputs."""
        blocks: list[torch.Tensor] = [x]
        partial: torch.Tensor | None = None
        v1 = None
        n = self.res_block
        for i, b in enumerate(self.stack()):
            if visit is not None:  # what the mixer reads, before its pre-norm (the lenses apply mix_input to it)
                visit(i, b, b.res_input(1, blocks + ([partial] if partial is not None else []))
                      if b.kind != "ffn_only" else (partial if partial is not None else x))
            lc = cache.layers[i] if cache is not None else None
            if self.grad_checkpoint and self.training and cache is None:

                def run(first, part, *srcs, blk=b):
                    acc: list = []
                    out, own_ = blk.res_step(list(srcs), part, first, aux=acc, **kw)
                    return out, own_, (torch.stack(acc).sum() if acc else None)

                partial, own, extra = grad_ckpt(run, v1, partial, *blocks, use_reentrant=False)
                if extra is not None and aux is not None:
                    aux.append(extra)
            else:
                partial, own = b.res_step(blocks, partial, v1, aux=aux, cache=lc, offset=offset,
                                          valid_mask=valid_mask, **kw)  # fmt: skip
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if (i + 1) % n == 0:
                blocks.append(partial)
                partial = None
            if keep is not None:  # the stream the head would read if the stack ended here
                keep.append(res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else [])))
            if getattr(self, "break_between_blocks", False) and self.training:
                torch._dynamo.graph_break()
        return res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else []))

    def forward_hidden(
        self,
        tokens,
        *,
        eos_id: int | None = None,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        return_aux: bool = False,
    ):
        """The final hidden state (after ln_f). With `return_aux`, `(hidden, aux)`: aux is the sum of the blocks' extra
        loss terms, a scalar (zero for a model that has none), for the loop to add to its loss (`has_aux`)."""
        tokens = self._tokens(tokens)
        block_mask = None
        flex_attn = None
        if self.doc_mask and (eos_id is not None or doc_ids is not None) and attn_mask is None:
            if doc_ids is None or position_ids is None:
                assert eos_id is not None
                doc_ids, position_ids = doc_ids_and_positions_torch(tokens, int(eos_id))
            # a window, a sink or latent attention (3 December) needs the dense mask: neither block mask carries them
            has_window = any(
                (b.attn is not None and b.attn.needs_dense_mask())
                or b.indexer is not None  # sparse attention's choice is a dense mask (3 December)
                or (b.branch_attns is not None and any(cast(AttnX, ba).needs_dense_mask() for ba in b.branch_attns))
                for b in (cast(Block, m) for m in self.layers)
            )
            if not has_window:
                # FlashAttention's variable-length kernel when asked for and there (NOTHINGUP_FLASH_VARLEN=1), then
                # FlexAttention's block mask, then the dense mask: the same attention, three ways (27 November)
                if eos_id is not None or (cu_seqlens is not None and max_seqlen is not None):
                    block_mask, flex_attn = flash_varlen_doc_attn_torch(
                        tokens,
                        int(eos_id) if eos_id is not None else 0,
                        self.tok.weight.dtype,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                    )
                if block_mask is None:
                    block_mask, flex_attn = flex_doc_block_mask_torch(doc_ids)
            if block_mask is None:
                if eos_id is not None:
                    attn_mask = doc_causal_mask_torch(tokens, eos_id)
                else:
                    B, T = doc_ids.shape
                    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=doc_ids.device))
                    same = doc_ids[:, :, None] == doc_ids[:, None, :]
                    attn_mask = (same & causal[None, :, :]).unsqueeze(1)
        aux: list | None = [] if return_aux else None
        x = self._walk(
            self.embed(tokens, position_ids=position_ids),
            attn_mask=attn_mask,
            position_ids=position_ids,
            block_mask=block_mask,
            flex_attn=flex_attn,
            doc_ids=doc_ids if self.doc_mask else None,
            cu_seqlens=cu_seqlens if self.doc_mask else None,
            aux=aux,
        )
        x = self.ln_f(x)
        if self.factorised:
            x = self.embed_down(x)
        if aux is not None:
            return x, (torch.stack([a.float() for a in aux]).sum() if aux else x.new_zeros((), dtype=torch.float32))
        return x

    def forward(
        self,
        tokens,
        *,
        eos_id: int | None = None,
        return_hidden: bool = False,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        return_aux: bool = False,
    ):
        """The logits (or with `return_hidden` the hidden state); with `return_aux`, `(that, aux)` (`forward_hidden`)."""
        got = self.forward_hidden(
            tokens,
            eos_id=eos_id,
            position_ids=position_ids,
            doc_ids=doc_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            return_aux=return_aux,
        )
        h, aux = got if return_aux else (got, None)
        if return_hidden:
            return (h, aux) if return_aux else h
        out = self.head(h) if self.untied else cast(TiedEmbedding, self.tok).as_linear(h)
        out = out * self.logits_scale() if self.mup else out
        return (out, aux) if return_aux else out

    # -- extra losses, expert use and state that is not a weight (3 December 2026)
    def has_aux(self) -> bool:
        """Whether a block adds a loss term of its own (a mixture of experts' balancing loss, sparse attention's
        scorer KL): the loop then asks the forward for it with `return_aux=True` and adds it to the step's loss."""
        return any(isinstance(cast(Block, b).mlp, MoE) or cast(Block, b).indexer is not None for b in self.layers)

    def indexers(self) -> list[Indexer]:
        return [cast(Indexer, cast(Block, b).indexer) for b in self.layers if cast(Block, b).indexer is not None]

    def set_sparse_mode(self, mode: str) -> None:
        """Sparse attention's phase (3 December, step 8): off (full attention, the scorer idle), warm (full attention,
        the scorer learning from its KL alone; the loop holds every other weight still) or on (the scorer's choice)."""
        if mode not in SPARSE_MODES:
            raise ValueError(f"sparse attention's mode is one of {list(SPARSE_MODES)}, not {mode!r}")
        for ix in self.indexers():
            ix.mode = mode

    def moe_use(self) -> dict[int, list[float]]:
        """The share of the pieces each expert was sent at the last forward pass, by layer (gpt_ext.GPTExt.moe_use)."""
        return {
            i: [float(v) for v in cast(torch.Tensor, cast(MoE, cast(Block, b).mlp).use).tolist()]
            for i, b in enumerate(self.layers)
            if isinstance(cast(Block, b).mlp, MoE)
        }

    def state_tensors(self) -> dict[str, torch.Tensor]:
        """Training state that is not a weight, by its name in a checkpoint (`KeepsState`). Empty for every model
        before this date, so their checkpoints are unchanged."""
        out: dict[str, torch.Tensor] = {}
        for name, mod in self.named_modules():
            if isinstance(mod, KeepsState):
                for n in mod.STATE:
                    buf = mod._buffers.get(n)
                    if buf is not None:
                        out[f"{name}.{n}" if name else n] = buf
        return out

    def local_buffers(self) -> list[str]:
        """Buffers that are each card's own (the experts' running counts and last shares): DDP must not overwrite them
        with the first card's before each forward (`distributed.wrap_model`)."""
        return [n for n, _ in self.named_buffers() if n.rsplit(".", 1)[-1] in ("load", "use", "q_hist", "q_live")]

    def update_state(self, reduce=None) -> None:
        """Each `KeepsState` module's rule, once per optimiser step (a shared block once)."""
        for mod in self.modules():
            if isinstance(mod, KeepsState):
                mod.update_state(reduce)

    def new_cache(self) -> ModelCache:
        return ModelCache.empty(self.depth())

    def forward_step_hidden(
        self,
        tokens,
        cache: ModelCache,
        *,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Incremental cached step returning `(logits, post_ln_f_hidden)` for MTP self-speculative decoding."""
        tokens = self._tokens(tokens)
        offset = cache.seq_len
        x = self.embed(tokens, offset=offset, position_ids=position_ids)
        x = self._walk(
            x,
            attn_mask=attn_mask,
            position_ids=position_ids,
            cache=cache,
            offset=offset,
            valid_mask=valid_mask,
        )
        cache.seq_len += tokens.shape[1]
        h = self.ln_f(x)
        h_out = self.embed_down(h) if self.factorised else h
        out = self.head(h_out) if self.untied else cast(TiedEmbedding, self.tok).as_linear(h_out)
        if self.mup:
            out = out * self.logits_scale()
        return out, h

    def forward_step(
        self,
        tokens,
        cache: ModelCache,
        *,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_step_hidden(
            tokens,
            cache,
            attn_mask=attn_mask,
            position_ids=position_ids,
            valid_mask=valid_mask,
        )[0]

    @torch.no_grad()
    def draft_mtp(self, h_last: torch.Tensor, first_tok: torch.Tensor) -> list[int]:
        """Draft up to `self.mtp` speculative next tokens from trunk hidden state `h_last` `(1, 1, C)` + `first_tok`."""
        if self.mtp <= 0:
            return []
        cur_h = h_last
        cur_tok = first_tok
        drafts: list[int] = []
        w_out = self.output_weight()
        scale = self.logits_scale()
        for head in self.mtp_heads:
            emb = self.tok(cur_tok)
            if self.factorised:
                emb = self.embed_up(emb)
            cur_h = head(cur_h, emb)
            h_out = self.embed_down(cur_h) if self.factorised else cur_h
            lg = F.linear(h_out[:, -1], w_out)
            if scale != 1.0:
                lg = lg * scale
            nxt = int(torch.argmax(lg, dim=-1).item())
            drafts.append(nxt)
            cur_tok = torch.tensor([[nxt]], dtype=torch.long, device=h_last.device)
        return drafts

    def hidden(self, tokens) -> list:
        tokens = self._tokens(tokens)
        out: list = []
        self._walk(self.embed(tokens), keep=out)
        return out

    def _causal_bias(self, b: Block, T: int, device: torch.device) -> torch.Tensor:
        q_idx = torch.arange(T, device=device)[:, None]
        k_idx = torch.arange(T, device=device)[None, :]
        allowed = k_idx <= q_idx
        if b.attn is not None and b.attn.window:
            allowed = allowed & ((q_idx - k_idx) < b.attn.window)
        return torch.where(allowed, torch.zeros((T, T), device=device), torch.full((T, T), float("-inf"), device=device))

    def forward_attending(self, tokens, picks: dict[int, list[int]]):
        tokens = self._tokens(tokens)
        T = tokens.shape[1]
        have = set(self.attention_layers())
        bad = sorted(set(picks) - have)
        if bad:
            raise ValueError(f"layers {bad} have no attention: nothing to pin there")
        pats = {}

        def visit(li, b, x):
            if li in picks:
                a = b.attn
                q, k, _ = a.qk(b.mix_input(x))
                mask = self._causal_bias(b, T, x.device)
                for h in picks[li]:
                    s = (q[:, h] @ k[:, h].transpose(1, 2)).float() * a.attn_scale
                    pats[(li, h)] = a.sink_softmax(s + mask, head=h)  # with a sink, its share left out

        x = self._walk(self.embed(tokens), visit=visit)
        return self.logits(x), pats

    def attention_patterns(self, tokens) -> list:
        tokens = self._tokens(tokens)
        T = tokens.shape[1]
        out = []

        def visit(li, b, x):
            if b.attn is None:
                return
            q, k, _ = b.attn.qk(b.mix_input(x))
            mask = self._causal_bias(b, T, x.device)
            scores = (q @ k.transpose(-1, -2)).float() * b.attn.attn_scale + mask
            out.append(b.attn.sink_softmax(scores))  # with a sink, its share left out (rows sum below 1)

        self._walk(self.embed(tokens), visit=visit)
        return out

    def mtp_loss(
        self,
        h: torch.Tensor,
        y: torch.Tensor,
        *,
        loss_mask: torch.Tensor | None = None,
        chunk: int | None = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Zero-materialization Multi-Token Prediction auxiliary CE loss over horizons `1..self.mtp`."""
        if self.mtp <= 0 or h.shape[1] <= 1:
            return torch.zeros((), dtype=torch.float32, device=h.device)
        if chunk is None:
            chunk = 16384 if h.is_cuda else 4096
        w_out = self.output_weight()
        scale = self.logits_scale()
        cur_h = h
        losses = []
        T = y.shape[1]
        from nothingup.kernel import liger

        flce = liger.flce(h.device.type)
        for k, head in enumerate(self.mtp_heads, 1):
            if T <= k:
                break
            # Predict y[:, k:] given cur_h[:, :-1] and embedding of y[:, k-1 : T-1]
            prev_tok = y[:, k - 1 : T - 1].clamp(min=0)
            tgt = y[:, k:]
            if loss_mask is not None:
                tgt = torch.where(loss_mask[:, k:] > 0, tgt, ignore_index)
            emb = self.tok(prev_tok)
            if self.factorised:
                emb = self.embed_up(emb)
            cur_h = head(cur_h[:, :-1], emb)
            h_out = self.embed_down(cur_h) if self.factorised else cur_h
            B_k, T_k, C_k = h_out.shape
            fh = h_out.reshape(B_k * T_k, C_k)
            fy = tgt.reshape(B_k * T_k)
            if flce is not None:
                losses.append(liger.linear_ce(flce, fh, w_out, fy, scale=scale, ignore_index=ignore_index)[0].float())
                continue
            ce_parts = []
            for i in range(0, B_k * T_k, chunk):
                lc = F.linear(fh[i : i + chunk], w_out)
                if scale != 1.0:
                    lc = lc * scale
                ce_parts.append(
                    F.cross_entropy(lc.float(), fy[i : i + chunk], reduction="none", ignore_index=ignore_index)
                )
            ce_k = torch.cat(ce_parts).reshape(B_k, T_k)
            valid = (tgt != ignore_index).to(ce_k.dtype)
            losses.append((ce_k * valid).sum() / torch.clamp(valid.sum(), min=1.0))
        if not losses:
            return torch.zeros((), dtype=torch.float32, device=h.device)
        return torch.stack(losses).mean()

    def inference_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict with training-only MTP heads stripped (zero inference parameter overhead)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("mtp_heads.")}

    def _tokens(self, tokens) -> torch.Tensor:
        """Anything array-like (numpy, a list, a tensor) as int64 tokens on the model's device."""
        if isinstance(tokens, torch.Tensor):
            return tokens.to(self.device, torch.long)
        import numpy as np

        return torch.as_tensor(np.asarray(tokens), dtype=torch.long, device=self.device)

    def lens(self, h):
        """The logit lens: the output layer read off a residual stream."""
        return self.logits(h)

    def layer_names(self) -> list[str]:
        return [f"layers.{i}" for i in range(len(self.layers))]

    def param_groups(self) -> dict[str, str]:
        groups = {"tok": "tok.", "pos": "pos."}
        for i in range(len(self.layers)):
            groups[f"layer_{i}"] = f"layers.{i}."
            groups[f"layer_{i}/attn"] = f"layers.{i}.attn."
            groups[f"layer_{i}/mlp"] = f"layers.{i}.mlp."
        return groups

    def parameter_counts(self) -> dict[str, int]:
        # Count unique parameters (shared blocks counted once)
        total = sum(p.numel() for p in self.parameters())
        mtp_p = sum(p.numel() for n, p in self.named_parameters() if n.startswith("mtp_heads."))
        emb = self.tok.weight.numel() + (0 if self.rotary else self.pos.weight.numel())
        if self.untied:
            emb += self.head.weight.numel()
        out = {"total": total, "embedding": emb, "non_embedding": total - emb}
        if mtp_p:
            out["mtp"] = mtp_p
            out["inference_total"] = total - mtp_p
        return out
