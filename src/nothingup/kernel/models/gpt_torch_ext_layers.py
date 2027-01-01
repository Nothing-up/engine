"""Attention, MLA, Indexer, and Mixture-of-Experts layers for `gpt_torch_ext`."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from nothingup.kernel.models.gpt_torch import LayerCache, RoPE
from nothingup.kernel.models.gpt_torch_ext_mhc import fused_or_torch_res_mix
from nothingup.kernel.models.gpt_torch_ext_path import (
    forgetting_attn_fla_or_torch,
    path_attn_fla_or_torch,
    prewarm_path_fox_probes,
)
from nothingup.kernel.models.gpt_torch_ext_primitives import (
    FFN,
    KeepsState,
    RMSNorm,
    apply_deadzone,
    fused_linear_split,
    softplus_gate,
)
from nothingup.kernel.models.gpt_torch_ext_ssm import l2norm
from nothingup.kernel.models.packing import _flash_varlen_attn


class MoE(KeepsState):
    """`gpt_ext.MoE` in PyTorch, weight for weight (3 December 2026, step 1 of the CUDA architecture plan).

    A router sends each piece to its top `top_k` of `experts` small GELU feed-forwards, and every piece to the
    `shared_experts`. Each expert's hidden width is the dense layer's over (top_k + shared), so the parameters that read
    a piece cost about what the dense layer's did. The balancing loss is Switch's, E * sum(fraction routed * mean router
    probability) * `aux_weight` (0.01); `capacity` (a factor on the even share) drops the pieces an expert is sent past
    it, later pieces first.

    `dispatch: auto` (default): resolves to `grouped` whenever `experts > top_k` and `capacity is None`, otherwise `dense`.
    `dispatch: dense`: every expert reads every piece and the gate zeroes the rest.
    `dispatch: grouped`: the pieces are sorted by expert and each expert reads only its own, the same sums to float
    tolerance for 1/E of the expert compute. In BF16 (pure BF16 weights or BF16 autocast, CUDA and CPU) it runs
    `F.grouped_mm` with on-device `scatter_add_` offsets (zero host syncs, zero `torch.compile` graph breaks) and
    fuses SwiGLU `gate` + `up` into a single grouped GEMM; in FP32 or unaligned toy widths it falls back to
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
    FLOAT32 = ("load", "q_hist", "q_live", "_deadzone_tau_buf")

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
        raw_dispatch = str(moe.get("dispatch") or "auto")
        if raw_dispatch not in ("auto", "dense", "grouped"):
            raise ValueError(f"model.moe.dispatch must be auto, dense or grouped, not {raw_dispatch!r}")
        if raw_dispatch == "auto":
            self.dispatch = "grouped" if (self.E > self.k and self.capacity is None) else "dense"
        else:
            self.dispatch = raw_dispatch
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
        self._deadzone_tau_val: float = 0.0
        self._deadzone_active: bool = False
        self.deadzone_mode: str = "soft"
        self.register_buffer("_deadzone_tau_buf", torch.tensor(0.0, dtype=torch.float32), persistent=False)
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

    @property
    def deadzone_tau(self) -> float:
        return self._deadzone_tau_val

    @deadzone_tau.setter
    def deadzone_tau(self, value: float) -> None:
        v = float(value)
        if v < 0.0:
            raise ValueError(f"deadzone tau must be >= 0.0, got {value!r}")
        self._deadzone_tau_val = v
        self._deadzone_active = v > 0.0
        with torch.no_grad():
            self._deadzone_tau_buf.fill_(v)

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

    def _has_quant_or_hook(self) -> bool:
        """Detect post-init quantization wrappers, monkey-patched forwards, or forward hooks on routed experts."""
        is_swiglu = self.expert == "swiglu"
        for e in self.experts:
            ffn = cast(FFN, e)
            up = ffn.up
            if (
                type(up) is not nn.Linear
                or "forward" in up.__dict__
                or up._forward_pre_hooks
                or up._forward_hooks
                or type(up.weight.data) is not torch.Tensor
            ):
                return True
            down = ffn.down
            if (
                type(down) is not nn.Linear
                or "forward" in down.__dict__
                or down._forward_pre_hooks
                or down._forward_hooks
                or type(down.weight.data) is not torch.Tensor
            ):
                return True
            if is_swiglu:
                gate = getattr(ffn, "gate", None)
                if gate is not None and (
                    type(gate) is not nn.Linear
                    or "forward" in gate.__dict__
                    or gate._forward_pre_hooks
                    or gate._forward_hooks
                    or type(gate.weight.data) is not torch.Tensor
                ):
                    return True
        return False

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
            up_m0 = cast(nn.Linear, cast(FFN, self.experts[0]).up)
            up_w0 = up_m0.weight
            in_bf16_autocast = (
                xs.dtype == torch.bfloat16
                and torch.is_autocast_enabled(xs.device.type)
                and torch.get_autocast_dtype(xs.device.type) == torch.bfloat16
            )
            use_gmm = (
                hasattr(F, "grouped_mm")
                and xs.device.type in ("cuda", "cpu")
                and xs.dtype == torch.bfloat16
                and (up_w0.dtype == torch.bfloat16 or (in_bf16_autocast and up_w0.dtype == torch.float32))
                and (not xs.is_cuda or (xs.shape[-1] % 16 == 0 and up_w0.shape[0] % 16 == 0))
                and not self._has_quant_or_hook()
            )
            if use_gmm:
                gmm = F.grouped_mm
                counts_i32 = torch.zeros(self.E, device=flat.device, dtype=torch.int32).scatter_add_(
                    0, flat, torch.ones_like(flat, dtype=torch.int32)
                )
                offs = counts_i32.cumsum(0).to(torch.int32)
                w_down = torch.stack([cast(nn.Linear, cast(FFN, e).down).weight for e in self.experts], dim=0)
                if w_down.dtype != xs.dtype:
                    w_down = w_down.to(xs.dtype)
                if self.expert == "swiglu":
                    w_gate_up = torch.stack(
                        [
                            torch.cat(
                                (
                                    cast(nn.Linear, cast(FFN, e).gate).weight,
                                    cast(nn.Linear, cast(FFN, e).up).weight,
                                ),
                                dim=0,
                            )
                            for e in self.experts
                        ],
                        dim=0,
                    )
                    if w_gate_up.dtype != xs.dtype:
                        w_gate_up = w_gate_up.to(xs.dtype)
                    g, u = gmm(xs, w_gate_up.transpose(-2, -1), offs=offs).chunk(2, dim=-1)
                    h = F.silu(g) * u
                else:
                    w_up = torch.stack([cast(nn.Linear, cast(FFN, e).up).weight for e in self.experts], dim=0)
                    if w_up.dtype != xs.dtype:
                        w_up = w_up.to(xs.dtype)
                    if self.expert == "relu2":
                        h = F.relu(gmm(xs, w_up.transpose(-2, -1), offs=offs)).square()
                    else:
                        h = F.gelu(gmm(xs, w_up.transpose(-2, -1), offs=offs), approximate="tanh")
                if self._deadzone_active:
                    h = apply_deadzone(h, self._deadzone_tau_buf, self.deadzone_mode)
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

    def set_deadzone(self, tau: float, mode: str = "soft") -> None:
        if float(tau) < 0.0:
            raise ValueError(f"deadzone tau must be >= 0.0, got {tau!r}")
        if mode not in ("soft", "hard_ste"):
            raise ValueError(f"deadzone mode must be 'soft' or 'hard_ste', got {mode!r}")
        self.deadzone_tau = float(tau)
        self.deadzone_mode = mode
        for ex in (*self.experts, *self.shared):
            ffn = cast(FFN, ex)
            ffn.deadzone_tau = self.deadzone_tau
            ffn.deadzone_mode = mode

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


def res_mix(
    query: torch.Tensor,
    norm: nn.Module,
    sources: list[torch.Tensor],
    *,
    output_norm: nn.Module | None = None,
) -> torch.Tensor:
    """Block attention residuals' read (Moonshot, arXiv 2603.15031): softmax over the sources of query . RMSNorm(source),
    then the weighted sum of the sources un-normalised, optionally fusing a trailing pre-RMSNorm on CUDA via
    `fla.ops.attnres.fused_attnres`."""
    return fused_or_torch_res_mix(query, norm, sources, output_norm=output_norm)


class AttnX(nn.Module):
    """Attention with decoupled head_dim, GQA (`enable_gqa=True`), QK-norm, cached RoPE, PaTH data-dependent
    Householder positions, FoX forgetting gate, sliding window, value residual, softplus output gate,
    intra-document masking, µP scaling, and native KV caching."""

    def __init__(self, cfg, e: dict, layer_idx: int = 0):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = getattr(cfg, "kv_heads", 0) or cfg.heads
        self.head_dim = int(e.get("head_dim") or cfg.width // cfg.heads)
        hd = self.head_dim
        positions = e.get("positions") or cfg.positions
        if positions == "alibi":
            raise NotImplementedError("positions alibi is not built for CUDA")
        self.use_path = positions == "path"
        self.diff_attn = bool(e.get("diff_attn", False))
        if self.diff_attn:
            if hd % 2 != 0:
                raise ValueError(f"diff_attn requires an even head_dim, got {hd}")
            if self.use_path:
                raise ValueError("diff_attn cannot be combined with positions: path")
        self.use_forget_gate = bool(e.get("attn_forget_gate", False))
        fb = e.get("attn_forget_bias", getattr(cfg, "attn_forget_bias", False))
        self.use_forget_bias = bool(self.use_forget_gate and fb)
        if isinstance(fb, dict):
            self.forget_bias_min_hl = float(fb.get("min_half_life", 16.0))
            self.forget_bias_max_hl = float(fb.get("max_half_life", 4096.0))
        else:
            self.forget_bias_min_hl = 16.0
            self.forget_bias_max_hl = 4096.0
        if self.use_forget_bias and not (0.0 < self.forget_bias_min_hl <= self.forget_bias_max_hl):
            raise ValueError(
                f"attn_forget_bias requires 0 < min_half_life <= max_half_life, "
                f"got ({self.forget_bias_min_hl}, {self.forget_bias_max_hl})"
            )
        if self.kv_heads == cfg.heads:
            self.qkv = nn.Linear(cfg.width, 3 * cfg.heads * hd, bias=False)
        else:
            assert cfg.heads % self.kv_heads == 0, "query heads must divide into KV groups"
            self.q_proj = nn.Linear(cfg.width, cfg.heads * hd, bias=False)
            self.k_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
            self.v_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
        if self.use_path:
            self.w_proj = nn.Linear(cfg.width, self.kv_heads * hd, bias=False)
            self.beta_proj = nn.Linear(cfg.width, self.kv_heads, bias=False)
        if self.use_forget_gate:
            self.forget_proj = nn.Linear(cfg.width, self.heads, bias=self.use_forget_bias)
            if self.use_forget_bias:
                self.init_forget_bias()
        self.proj = nn.Linear(cfg.heads * hd, cfg.width, bias=False)
        qk_dim = hd // 2 if self.diff_attn else hd
        self.rope = RoPE(qk_dim, base=float(e.get("rope_base", 10000.0))) if positions == "rope" else None
        if getattr(cfg, "qk_norm", False):
            self.q_norm = RMSNorm(qk_dim)
            self.k_norm = RMSNorm(qk_dim)
        self.value_residual = bool(getattr(cfg, "value_residual", False))
        if self.value_residual:
            self.vmix = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        if self.diff_attn:
            d_half = hd // 2
            self.lambda_init = (
                float(e["diff_attn_lambda_init"])
                if e.get("diff_attn_lambda_init") is not None
                else (0.8 - 0.6 * math.exp(-0.3 * int(layer_idx)))
            )
            self.lambda_q1 = nn.Parameter(torch.empty(d_half).normal_(mean=0.0, std=0.1))
            self.lambda_k1 = nn.Parameter(torch.empty(d_half).normal_(mean=0.0, std=0.1))
            self.lambda_q2 = nn.Parameter(torch.empty(d_half).normal_(mean=0.0, std=0.1))
            self.lambda_k2 = nn.Parameter(torch.empty(d_half).normal_(mean=0.0, std=0.1))
            self.subln = RMSNorm(hd)
        self._gate_window_sink(cfg, e, score_dim=qk_dim)
        if self.has_sink() and (self.use_path or self.use_forget_gate):
            raise ValueError("attn_sink cannot be combined with positions: path or attn_forget_gate")
        if (self.use_path or self.use_forget_gate) and torch.cuda.is_available():
            prewarm_path_fox_probes()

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

    def init_forget_bias(self) -> None:
        """Initialize `forget_proj.bias` to log-spaced half-lives across query heads.

        Head `h in [0..H-1]` gets `hl_h = min_hl * (max_hl / min_hl) ** (h / max(1, H - 1))`,
        keep probability `p_h = 2 ** (-1 / hl_h)`, and logit bias `log(p_h / (1 - p_h))` so
        `F.logsigmoid(bias[h]) == -ln(2) / hl_h` exactly.
        """
        if (
            not getattr(self, "use_forget_bias", False)
            or self.forget_proj.bias is None
            or self.forget_proj.bias.is_meta
        ):
            return
        H = self.heads
        min_hl, max_hl = self.forget_bias_min_hl, self.forget_bias_max_hl
        vals: list[float] = []
        for h in range(H):
            frac = h / max(1, H - 1)
            hl_h = min_hl * ((max_hl / min_hl) ** frac)
            p_h = 2.0 ** (-1.0 / hl_h)
            vals.append(math.log(p_h / (1.0 - p_h)))
        with torch.no_grad():
            self.forget_proj.bias.copy_(
                torch.tensor(vals, dtype=self.forget_proj.bias.dtype, device=self.forget_proj.bias.device)
            )

    def input_projs(self) -> list[nn.Linear]:
        """The matrices that read the layer's input (initialised at the hidden std; `proj` writes the residual)."""
        projs = [self.qkv] if self.kv_heads == self.heads else [self.q_proj, self.k_proj, self.v_proj]
        if self.use_path:
            projs.extend([self.w_proj, self.beta_proj])
        if self.use_forget_gate:
            projs.append(self.forget_proj)
        return projs

    def needs_dense_mask(self, *, allow_window_sparse: bool = False) -> bool:
        """Whether a document mask must be the dense one.

        Sinks always require the dense path; sliding `window` also does unless the caller opts into a
        sparse sliding-window backend (`allow_window_sparse=True`, e.g. FA varlen `window_size` or FlexAttention).
        """
        if self.has_sink():
            return True
        return bool(self.window) and not allow_window_sparse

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

    def diff_lambda(self) -> torch.Tensor:
        """Compute Differential Attention cancellation scalar lambda in fp32."""
        lam1 = torch.exp((self.lambda_q1.float() * self.lambda_k1.float()).sum())
        lam2 = torch.exp((self.lambda_q2.float() * self.lambda_k2.float()).sum())
        return lam1 - lam2 + self.lambda_init

    def qk(self, x: torch.Tensor, repeat: bool = True, offset: int = 0, position_ids: torch.Tensor | None = None):
        B, T, _ = x.shape
        H, KV, hd = self.heads, self.kv_heads, self.head_dim
        if KV == H:
            q, k, v = torch.split(self.qkv(x), hd * H, dim=-1)
        else:
            q, k, v = fused_linear_split(self, "_fused_qkv", x, (self.q_proj, self.k_proj, self.v_proj))
        q = q.reshape(B, T, H, hd).transpose(1, 2)
        k = k.reshape(B, T, KV, hd).transpose(1, 2)
        v = v.reshape(B, T, KV, hd).transpose(1, 2)
        if self.diff_attn:
            q1, q2 = q.chunk(2, dim=-1)
            k1, k2 = k.chunk(2, dim=-1)
            if hasattr(self, "q_norm"):
                q1, q2 = self.q_norm(q1), self.q_norm(q2)
                k1, k2 = self.k_norm(k1), self.k_norm(k2)
            if self.rope is not None:
                q1 = self.rope(q1, offset=offset, position_ids=position_ids)
                q2 = self.rope(q2, offset=offset, position_ids=position_ids)
                k1 = self.rope(k1, offset=offset, position_ids=position_ids)
                k2 = self.rope(k2, offset=offset, position_ids=position_ids)
            q = torch.cat([q1, q2], dim=-1)
            k = torch.cat([k1, k2], dim=-1)
        else:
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
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cache: LayerCache | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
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
        path_w: torch.Tensor | None = None
        path_beta: torch.Tensor | None = None
        forget_g: torch.Tensor | None = None
        if self.use_path:
            path_w = l2norm(self.w_proj(x).reshape(B, T, self.kv_heads, self.head_dim).float()).transpose(1, 2)
            path_beta = (2.0 * torch.sigmoid(self.beta_proj(x).float())).transpose(1, 2)
            if valid_mask is not None:
                path_beta = torch.where(valid_mask[:, None, :], path_beta, torch.zeros_like(path_beta))
            if cache is not None:
                if cache.path_w is not None and cache.path_beta is not None:
                    path_w = torch.cat([cache.path_w, path_w], dim=2)
                    path_beta = torch.cat([cache.path_beta, path_beta], dim=2)
                if self.window and path_w.shape[2] > self.window:
                    path_w = path_w[:, :, -self.window :]
                    path_beta = path_beta[:, :, -self.window :]
                cache.path_w = path_w
                cache.path_beta = path_beta
        if self.use_forget_gate:
            forget_g = F.logsigmoid(self.forget_proj(x).float()).transpose(1, 2)
            if valid_mask is not None:
                forget_g = torch.where(valid_mask[:, None, :], forget_g, torch.zeros_like(forget_g))
            if cache is not None:
                if cache.attn_g is not None:
                    forget_g = torch.cat([cache.attn_g, forget_g], dim=2)
                if self.window and forget_g.shape[2] > self.window:
                    forget_g = forget_g[:, :, -self.window :]
                cache.attn_g = forget_g
        y = self._attend(
            q,
            k,
            v,
            attn_mask=attn_mask,
            block_mask=block_mask,
            flex_attn=flex_attn,
            cached=kv_cache is not None,
            doc_ids=doc_ids,
            cu_seqlens=cu_seqlens,
            path_w=path_w,
            path_beta=path_beta,
            forget_g=forget_g,
        )
        return self._out(y, x), own, (k, v)

    def _attend_heads(
        self,
        q,
        k,
        v,
        *,
        attn_mask=None,
        block_mask=None,
        flex_attn=None,
        cached: bool = False,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        path_w: torch.Tensor | None = None,
        path_beta: torch.Tensor | None = None,
        forget_g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-head attention output `(B, H, T, v_dim)` via PaTH/FoX, sinks, FlexAttention, or SDPA."""
        _, _, T, _ = q.shape
        use_gqa = self.kv_heads != self.heads
        if self.use_path:
            assert path_w is not None and path_beta is not None
            return path_attn_fla_or_torch(
                q,
                k,
                v,
                path_w,
                path_beta,
                g=forget_g,
                scale=self.attn_scale,
                attn_mask=attn_mask,
                doc_ids=doc_ids,
                window=self.window,
                cu_seqlens=cu_seqlens,
                cached=cached,
            )
        if self.use_forget_gate:
            assert forget_g is not None
            return forgetting_attn_fla_or_torch(
                q,
                k,
                v,
                forget_g,
                scale=self.attn_scale,
                attn_mask=attn_mask,
                doc_ids=doc_ids,
                window=self.window,
                cu_seqlens=cu_seqlens,
                cached=cached,
            )
        if self.has_sink():
            return self._sink_attention(q, k, v, attn_mask)
        if block_mask is not None and flex_attn is not None and not cached:
            if self.window and flex_attn is _flash_varlen_attn:
                return flex_attn(
                    q, k, v, block_mask=block_mask, scale=self.attn_scale, enable_gqa=use_gqa, window=self.window
                )
            if not self.window or not isinstance(block_mask, tuple):
                return flex_attn(q, k, v, block_mask=block_mask, scale=self.attn_scale, enable_gqa=use_gqa)
            mask = attn_mask
            wmask = self._window_mask(T, k.shape[2], q.device)
            if wmask is not None:
                mask = wmask if mask is None else (mask & wmask)
            is_causal = mask is None and (T > 1)
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=is_causal, scale=self.attn_scale, enable_gqa=use_gqa
            )
        mask = attn_mask
        if self.window:
            wmask = self._window_mask(T, k.shape[2], q.device)
            if wmask is not None:
                mask = wmask if mask is None else (mask & wmask)
        if mask is None and cached and T > 1 and k.shape[2] > T:
            Tk = k.shape[2]
            q_pos = torch.arange(Tk - T, Tk, device=q.device)[:, None]
            k_pos = torch.arange(Tk, device=q.device)[None, :]
            mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        is_causal = mask is None and (T > 1)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=is_causal, scale=self.attn_scale, enable_gqa=use_gqa
        )

    def _attend(
        self,
        q,
        k,
        v,
        *,
        attn_mask=None,
        block_mask=None,
        flex_attn=None,
        cached: bool = False,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        path_w: torch.Tensor | None = None,
        path_beta: torch.Tensor | None = None,
        forget_g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The heads' outputs, (B, T, heads x value width), by PaTH/FoX, sinks, FlexAttention's block mask or SDPA."""
        B, _, T, _ = q.shape
        if self.diff_attn:
            q1, q2 = q.chunk(2, dim=-1)
            k1, k2 = k.chunk(2, dim=-1)
            y1 = self._attend_heads(
                q1,
                k1,
                v,
                attn_mask=attn_mask,
                block_mask=block_mask,
                flex_attn=flex_attn,
                cached=cached,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                path_w=path_w,
                path_beta=path_beta,
                forget_g=forget_g,
            )
            y2 = self._attend_heads(
                q2,
                k2,
                v,
                attn_mask=attn_mask,
                block_mask=block_mask,
                flex_attn=flex_attn,
                cached=cached,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                path_w=path_w,
                path_beta=path_beta,
                forget_g=forget_g,
            )
            lam = self.diff_lambda()
            y = (1.0 - self.lambda_init) * self.subln(y1 - lam.to(y1.dtype) * y2)
        else:
            y = self._attend_heads(
                q,
                k,
                v,
                attn_mask=attn_mask,
                block_mask=block_mask,
                flex_attn=flex_attn,
                cached=cached,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                path_w=path_w,
                path_beta=path_beta,
                forget_g=forget_g,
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
        self.use_path = False
        self.use_forget_gate = False
        self.use_forget_bias = False
        self._gate_window_sink(cfg, e, score_dim=hd + r)

    def input_projs(self) -> list[nn.Linear]:
        qs = [self.q_down, self.q_up] if self.q_rank else [self.q_proj]
        return [*qs, self.kv_down, self.k_rope, self.k_up, self.v_up]

    def needs_dense_mask(self, *, allow_window_sparse: bool = False) -> bool:  # noqa: ARG002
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
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cache: LayerCache | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, tuple[torch.Tensor, torch.Tensor]]:
        del doc_ids, cu_seqlens, cache, valid_mask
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


