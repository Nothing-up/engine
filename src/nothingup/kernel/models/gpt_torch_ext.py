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
from nothingup.kernel.models.gpt_torch import LayerCache, ModelCache, TiedEmbedding
from nothingup.kernel.models.gpt_torch_ext_layers import (  # noqa: F401
    MLA,
    SPARSE_MODES,
    AttnX,
    Indexer,
    MoE,
    res_mix,
)
from nothingup.kernel.models.gpt_torch_ext_mhc import (  # noqa: F401
    MHCSublayer,
    prewarm_mhc_attnres_probes,
    sinkhorn_knopp,
)
from nothingup.kernel.models.gpt_torch_ext_primitives import (  # noqa: F401
    EPS,
    FFN,
    KeepsState,
    RMSNorm,
    ffn_hidden,
    fla_delta_rule,
    fla_simple_gla,
    kernels,
    norm_of,
    softplus_gate,
)
from nothingup.kernel.models.gpt_torch_ext_ssm import (  # noqa: F401
    DeltaNet,
    Mamba2,
    _doc_starts,
    _segsum,
    causal_conv,
    delta_rule_channel_torch,
    delta_rule_torch,
    l2norm,
    ssd,
    ssd_gla,
    ssd_torch,
)
from nothingup.kernel.models.gpt_torch_ext_ssm_v2 import (  # noqa: F401
    GDN2,
    LogLinearAttn,
    gdn2_fla_or_torch,
    gdn2_torch,
    kda_fla_or_torch,
    log_linear_attn_torch,
    log_linear_fla_or_torch,
)
from nothingup.kernel.models.packing import (
    _flash_varlen_supports_window,
    cu_seqlens_torch,
    doc_causal_mask_torch,
    doc_ids_and_positions_torch,
    flash_varlen_doc_attn_torch,
    flex_doc_block_mask_torch,
)

_SELECTIVE_SAVE_OPS: tuple | None = None


def _get_selective_save_ops() -> tuple:
    global _SELECTIVE_SAVE_OPS
    if _SELECTIVE_SAVE_OPS is None:
        aten = torch.ops.aten
        ops = []
        for name in (
            "mm",
            "addmm",
            "bmm",
            "_scaled_mm",
            "_scaled_dot_product_flash_attention",
            "_scaled_dot_product_efficient_attention",
        ):
            pkt = getattr(aten, name, None)
            op = getattr(pkt, "default", None) if pkt is not None else None
            if op is not None:
                ops.append(op)
        _SELECTIVE_SAVE_OPS = tuple(ops)
    return _SELECTIVE_SAVE_OPS


def _selective_ckpt_policy(_ctx, func, *_args, **_kwargs):
    from torch.utils.checkpoint import CheckpointPolicy

    if func in _get_selective_save_ops():
        return CheckpointPolicy.MUST_SAVE
    fname = str(func)
    if (fname.startswith("nothingup.") or fname.startswith("nothingup::")) and not (
        fname.endswith("_bwd.default")
        or fname.endswith("_bwd_o1.default")
        or fname.endswith("_bwd")
        or fname.endswith("_bwd_o1")
    ):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _selective_ckpt_context_fn():
    from torch.utils.checkpoint import create_selective_checkpoint_contexts

    return create_selective_checkpoint_contexts(_selective_ckpt_policy)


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
                    if k
                    in (
                        "window",
                        "positions",
                        "head_dim",
                        "moe",
                        "mamba",
                        "deltanet",
                        "gdn2",
                        "log_linear",
                        "branches",
                        "attn_sink",
                        "attn_forget_gate",
                        "attn_forget_bias",
                        "mhc",
                    )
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
        self.gdn2 = GDN2(cfg, layer_e) if kind == "gdn2" else None
        self.log_linear = LogLinearAttn(cfg, layer_e) if kind == "log_linear" else None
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
            if torch.cuda.is_available():
                prewarm_mhc_attnres_probes()
        # DeepSeek Manifold-Constrained Hyper-Connections (mHC, arXiv:2512.24880): N parallel residual streams
        mhc_cfg = layer_e.get("mhc")
        self.mhc = bool(mhc_cfg)
        if self.mhc:
            streams = int(mhc_cfg.get("streams") or 4)
            siters = int(mhc_cfg.get("sinkhorn_iters") or 20)
            dyn = bool(mhc_cfg.get("dynamic", True))
            if kind != "ffn_only":
                self.mhc1 = MHCSublayer(cfg.width, streams=streams, sinkhorn_iters=siters, dynamic=dyn)
            if self.mlp is not None:
                self.mhc2 = MHCSublayer(cfg.width, streams=streams, sinkhorn_iters=siters, dynamic=dyn)
            if torch.cuda.is_available():
                prewarm_mhc_attnres_probes()

    def res_input(
        self,
        which: int,
        sources: list[torch.Tensor],
        *,
        output_norm: nn.Module | None = None,
    ) -> torch.Tensor:
        """A sublayer's input under block attention residuals: its query scores each source through its RMSNorm (no
        scaling, as the reference's pseudocode has it), a softmax over the sources, and the weighted sum of the sources
        as they are (optionally fusing the trailing pre-RMSNorm on CUDA). `which` is 1 for the mixer, 2 for the FFN."""
        return res_mix(getattr(self, f"res{which}"), getattr(self, f"res{which}_norm"), sources, output_norm=output_norm)

    def res_step(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor | None,
        v1: torch.Tensor | None = None,
        *,
        aux: list | None = None,
        ffn_ckpt: bool = False,
        **kw,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`step` under block attention residuals: the sources are the finished blocks (the embedding first) and the
        current block's running sum once it has one; each sublayer reads its mix of them through its usual pre-norm and
        adds its output to the running sum, which comes back. There is no residual stream beside it."""
        own = None
        if self.kind != "ffn_only":
            h_norm = self.res_input(1, blocks + ([partial] if partial is not None else []), output_norm=self.ln1)
            y, own = self._mix(h_norm, v1, aux=aux, **kw)
            partial = y if partial is None else partial + y
        if self.mlp is not None:
            h_norm = self.res_input(2, blocks + ([partial] if partial is not None else []), output_norm=self.ln2)
            y = self.ffn_out(h_norm, aux, ffn_ckpt=ffn_ckpt)
            partial = y if partial is None else partial + y
        assert partial is not None
        return partial, own

    def mhc_step(
        self,
        X: torch.Tensor,
        v1: torch.Tensor | None = None,
        *,
        aux: list | None = None,
        ffn_ckpt: bool = False,
        **kw,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`step` under DeepSeek mHC: `X` has shape `(B, T, N, C)` (`N` doubly-stochastic residual streams)."""
        own = None
        if self.kind != "ffn_only":
            pre1, post1, mix1 = self.mhc1.coeffs(X)
            h1 = self.mhc1.read(X, pre1, output_norm=self.ln1)
            y1, own = self._mix(h1, v1, aux=aux, **kw)
            X = self.mhc1.write(X, y1, post1, mix1)
        if self.mlp is not None:
            pre2, post2, mix2 = self.mhc2.coeffs(X)
            h2 = self.mhc2.read(X, pre2, output_norm=self.ln2)
            y2 = self.ffn_out(h2, aux, ffn_ckpt=ffn_ckpt)
            X = self.mhc2.write(X, y2, post2, mix2)
        return X, own

    def mhc_res_step(
        self,
        X: torch.Tensor,
        shelves: list[torch.Tensor],
        v1: torch.Tensor | None = None,
        *,
        aux: list | None = None,
        ffn_ckpt: bool = False,
        **kw,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Combined DeepSeek mHC (N parallel doubly-stochastic streams) + Collapsed-Shelf Block AttnRes:
        each sublayer reads its live N-stream collapse `h_live = mhc.read(X, pre)` and performs a learned
        softmax depth-attention read over all earlier saved 1-stream block shelves `[*shelves, h_live]`
        (fusing the trailing pre-RMSNorm via `fla.ops.attnres.fused_attnres` on CUDA), then writes the
        sublayer output back into all N Sinkhorn-mixed streams."""
        own = None
        if self.kind != "ffn_only":
            pre1, post1, mix1 = self.mhc1.coeffs(X)
            h1_live = self.mhc1.read(X, pre1)
            h1 = self.res_input(1, [*shelves, h1_live], output_norm=self.ln1)
            y1, own = self._mix(h1, v1, aux=aux, **kw)
            X = self.mhc1.write(X, y1, post1, mix1)
        if self.mlp is not None:
            pre2, post2, mix2 = self.mhc2.coeffs(X)
            h2_live = self.mhc2.read(X, pre2)
            h2 = self.res_input(2, [*shelves, h2_live], output_norm=self.ln2)
            y2 = self.ffn_out(h2, aux, ffn_ckpt=ffn_ckpt)
            X = self.mhc2.write(X, y2, post2, mix2)
        return X, own

    def mix_input(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.place == "post" else self.ln1(x)

    def ffn_out(self, h: torch.Tensor, aux: list | None = None, *, ffn_ckpt: bool = False) -> torch.Tensor:
        """The feed-forward's output on its input `h`, without the residual add (the mixer's is `_mix`). A mixture of
        experts appends its weighted balancing loss to `aux` when one is given."""
        if isinstance(self.mlp, MoE):
            y, a = self.mlp.route(h)
            if aux is not None:
                aux.append(a)
            return y
        mlp_mod = cast(FFN, self.mlp)
        if ffn_ckpt and self.training and torch.is_grad_enabled():
            return grad_ckpt(mlp_mod, h, use_reentrant=False)
        return mlp_mod(h)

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
        ffn_ckpt: bool = False,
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
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                cache=cache,
                valid_mask=valid_mask,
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
                    doc_ids=doc_ids,
                    cu_seqlens=cu_seqlens,
                    valid_mask=valid_mask,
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
        if self.gdn2 is not None:
            outs.append(
                self.gdn2.forward_step(h, cache, valid_mask=valid_mask)
                if cache is not None
                else self.gdn2(h, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
            )
        if self.log_linear is not None:
            outs.append(
                self.log_linear.forward_step(h, cache, valid_mask=valid_mask)
                if cache is not None
                else self.log_linear(h, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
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
        ffn_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.attn_res:
            # (3 December) a reader that walks the layers itself and adds each to one stream (a steering test, a lens
            # written by hand) would read a model this ship is not: the model's own walk is GPTExt._walk_res
            raise NotImplementedError(
                "model.attn_res (block attention residuals): a block is walked by GPTExt._walk_res (Block.res_step), "
                "not Block.step: there is no one residual stream to add its output to"
            )
        if self.mhc:
            raise NotImplementedError(
                "model.mhc (DeepSeek mHC): a block is walked by GPTExt._walk_mhc (Block.mhc_step), "
                "not Block.step: mHC maintains N parallel residual streams"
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
                x = self.ln2(x + self.ffn_out(x, aux, ffn_ckpt=ffn_ckpt))
            else:
                y = self.ffn_out(self.ln2(x), aux, ffn_ckpt=ffn_ckpt)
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
        self.grad_checkpoint_mode: str = "off"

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
        # DeepSeek Manifold-Constrained Hyper-Connections (mHC, arXiv:2512.24880)
        mhc_cfg = e.get("mhc") or {}
        self.mhc = bool(mhc_cfg)
        self.mhc_streams = int(mhc_cfg.get("streams") or 4) if self.mhc else 0
        if self.mhc:
            clash = [
                name
                for name, on in (
                    ("unet_skips", self.unet),
                    ("share", every > 1),
                    ("loop above 1", self.loop > 1),
                    ("norm_place other than pre", any(cast(Block, m).place != "pre" for m in made)),
                )
                if on
            ]
            if clash:
                raise ValueError(f"model.mhc cannot be combined with {', '.join(clash)}")
            if not 1 <= self.mhc_streams <= 8:
                raise ValueError(f"model.mhc.streams ({self.mhc_streams}) must be between 1 and 8")
        # Optional sovereign multimodal projectors (Phase 4: SigLIP-2 / Whisper grafting onto GPTExt)
        vis_cfg = e.get("vision") if isinstance(e.get("vision"), dict) else None
        aud_cfg = e.get("audio") if isinstance(e.get("audio"), dict) else None
        self.vision_projector: nn.Module | None = None
        self.audio_projector: nn.Module | None = None
        if vis_cfg or aud_cfg:
            from nothingup.kernel.models.multimodal import ProjectorConfig, build_torch_projector

            if vis_cfg:
                self.vision_projector = build_torch_projector(
                    ProjectorConfig(
                        modality="image",
                        in_dim=int(vis_cfg.get("hidden_size") or 768),
                        out_dim=cfg.width,
                        kind=str(vis_cfg.get("projector") or "mlp2x_gelu"),
                    )
                )
            if aud_cfg and str(aud_cfg.get("projector") or "mlp2x_gelu") != "discrete_codec":
                self.audio_projector = build_torch_projector(
                    ProjectorConfig(
                        modality="audio",
                        in_dim=int(aud_cfg.get("hidden_size") or 768),
                        out_dim=cfg.width,
                        kind=str(aud_cfg.get("projector") or "mlp2x_gelu"),
                    )
                )
        self._init()

    def set_multimodal_freeze(
        self,
        *,
        freeze_backbone: bool | None = None,
        train_projectors: bool | None = None,
    ) -> dict[str, int]:
        """Toggle trainable weights across text hull vs multimodal projectors for two-stage grafting phases."""
        proj_ids: set[int] = set()
        for mod in (self.vision_projector, self.audio_projector):
            if mod is not None:
                proj_ids.update(id(p) for p in mod.parameters())
        trainable = frozen = 0
        for p in self.parameters():
            is_proj = id(p) in proj_ids
            if is_proj and train_projectors is not None:
                p.requires_grad_(bool(train_projectors))
            elif (not is_proj) and freeze_backbone is not None:
                p.requires_grad_(not bool(freeze_backbone))
            if p.requires_grad:
                trainable += p.numel()
            else:
                frozen += p.numel()
        return {"trainable_params": trainable, "frozen_params": frozen}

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
            if b.gdn2 is not None:
                g2 = b.gdn2
                pairs += [
                    (g2.qkv, hidden_std),
                    (g2.b_proj, hidden_std),
                    (g2.w_proj, hidden_std),
                    (g2.a_proj, hidden_std),
                    (g2.z_proj, hidden_std),
                    (g2.out_proj, resid),
                ]
            if b.log_linear is not None:
                ll = b.log_linear
                pairs += [
                    (ll.q_proj, hidden_std),
                    (ll.k_proj, hidden_std),
                    (ll.v_proj, hidden_std),
                    (ll.a_proj, hidden_std),
                    (ll.level_proj, hidden_std),
                    (ll.z_proj, hidden_std),
                    (ll.out_proj, resid),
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
            for a in attns:
                if a.use_forget_gate and getattr(a, "use_forget_bias", False):
                    a.init_forget_bias()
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

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Project post-`ln_f` (and post-`embed_down`) hidden states `h` into vocabulary logits."""
        out = self.head(h) if self.untied else cast(TiedEmbedding, self.tok).as_linear(h)
        return out * self.logits_scale() if self.mup else out

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_f(x)
        if self.factorised:
            x = self.embed_down(x)
        return self.project_logits(x)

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
        block_mask_by_window: dict[int | None, object] | None = None,
        flex_attn=None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        aux: list | None = None,
        steer: tuple[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The stack, block by block. `aux`, when given, collects each block's extra loss terms (a mixture of experts'
        balancing loss), returned through the checkpoint as an output so recomputation cannot lose them."""
        if self.mhc and self.attn_res:
            return self._walk_mhc_res(
                x, visit=visit, keep=keep, cache=cache, aux=aux, attn_mask=attn_mask, position_ids=position_ids,
                offset=offset, block_mask=block_mask, block_mask_by_window=block_mask_by_window,
                flex_attn=flex_attn, doc_ids=doc_ids, cu_seqlens=cu_seqlens,
                valid_mask=valid_mask, steer=steer,
            )
        if self.attn_res:
            return self._walk_res(
                x, visit=visit, keep=keep, cache=cache, aux=aux, attn_mask=attn_mask, position_ids=position_ids,
                offset=offset, block_mask=block_mask, block_mask_by_window=block_mask_by_window,
                flex_attn=flex_attn, doc_ids=doc_ids, cu_seqlens=cu_seqlens,
                valid_mask=valid_mask, steer=steer,
            )
        if self.mhc:
            return self._walk_mhc(
                x, visit=visit, keep=keep, cache=cache, aux=aux, attn_mask=attn_mask, position_ids=position_ids,
                offset=offset, block_mask=block_mask, block_mask_by_window=block_mask_by_window,
                flex_attn=flex_attn, doc_ids=doc_ids, cu_seqlens=cu_seqlens,
                valid_mask=valid_mask, steer=steer,
            )
        v1, skips = None, []
        stack = self.stack()
        D = len(stack)
        n_enc = D // 2 if self.unet else 0
        ckpt_on = (
            self.grad_checkpoint_mode != "ffn_only"
            and (self.grad_checkpoint or self.grad_checkpoint_mode in ("full", "selective"))
            and self.training
        )
        ffn_ckpt_on = self.grad_checkpoint_mode == "ffn_only" and self.training
        ckpt_kw: dict = {"use_reentrant": False}
        if self.grad_checkpoint_mode == "selective":
            ckpt_kw["context_fn"] = _selective_ckpt_context_fn
        from nothingup.kernel import execution as _exec_mod

        active_prof = _exec_mod.get_active_profile() if ckpt_on else None
        for i, b in enumerate(stack):
            if self.unet and i >= n_enc and skips:
                x = x + self.skip_w[i - n_enc].to(x.dtype) * skips.pop()
            if visit is not None:
                visit(i, b, x)
            lc = cache.layers[i] if cache is not None else None
            b_bm = (
                block_mask_by_window.get(b.attn.window if b.attn is not None else None, block_mask)
                if block_mask_by_window is not None
                else block_mask
            )
            if ckpt_on and cache is None and not self.unet:
                # (27 November) the block's own values come back out of the checkpoint and the first layer's go in.
                # Until this date a checkpointed block was run with no first-layer values and handed none on, so a
                # value-residual hull under grad_checkpoint never mixed the first layer's values in: it trained a
                # different model from the one the same spec trains without checkpointing.
                def run(h, first, blk=b, bm=b_bm, prof=active_prof):
                    acc: list = []
                    with _exec_mod.activate_profile(prof):
                        out, own_ = blk.step(
                            h,
                            first,
                            attn_mask=attn_mask,
                            position_ids=position_ids,
                            block_mask=bm,
                            flex_attn=flex_attn,
                            doc_ids=doc_ids,
                            cu_seqlens=cu_seqlens,
                            aux=acc,
                        )
                    return out, own_, (torch.stack(acc).sum() if acc else None)

                x, own, extra = grad_ckpt(run, x, v1, **ckpt_kw)
                if extra is not None and aux is not None:
                    aux.append(extra)
            else:
                step_aux: list | None = [] if aux is not None else None
                x, own = b.step(
                    x,
                    v1,
                    attn_mask=attn_mask,
                    position_ids=position_ids,
                    cache=lc,
                    offset=offset,
                    block_mask=b_bm,
                    flex_attn=flex_attn,
                    doc_ids=doc_ids,
                    cu_seqlens=cu_seqlens,
                    valid_mask=valid_mask,
                    aux=step_aux,
                    ffn_ckpt=ffn_ckpt_on,
                )
                if step_aux:
                    assert aux is not None
                    aux.extend(step_aux)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if steer is not None and i == steer[0]:
                x = x + steer[1].to(device=x.device, dtype=x.dtype)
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
        block_mask=None,
        block_mask_by_window: dict[int | None, object] | None = None,
        steer: tuple[int, torch.Tensor] | None = None,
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
        ckpt_on = (
            self.grad_checkpoint_mode != "ffn_only"
            and (self.grad_checkpoint or self.grad_checkpoint_mode in ("full", "selective"))
            and self.training
        )
        ffn_ckpt_on = self.grad_checkpoint_mode == "ffn_only" and self.training
        ckpt_kw: dict = {"use_reentrant": False}
        if self.grad_checkpoint_mode == "selective":
            ckpt_kw["context_fn"] = _selective_ckpt_context_fn
        from nothingup.kernel import execution as _exec_mod

        active_prof = _exec_mod.get_active_profile() if ckpt_on else None
        for i, b in enumerate(self.stack()):
            if visit is not None:  # what the mixer reads, before its pre-norm (the lenses apply mix_input to it)
                visit(i, b, b.res_input(1, blocks + ([partial] if partial is not None else []))
                      if b.kind != "ffn_only" else (partial if partial is not None else x))
            lc = cache.layers[i] if cache is not None else None
            b_bm = (
                block_mask_by_window.get(b.attn.window if b.attn is not None else None, block_mask)
                if block_mask_by_window is not None
                else block_mask
            )
            if ckpt_on and cache is None:

                def run(first, part, *srcs, blk=b, bm=b_bm, prof=active_prof):
                    acc: list = []
                    with _exec_mod.activate_profile(prof):
                        out, own_ = blk.res_step(list(srcs), part, first, aux=acc, block_mask=bm, **kw)
                    return out, own_, (torch.stack(acc).sum() if acc else None)

                partial, own, extra = grad_ckpt(run, v1, partial, *blocks, **ckpt_kw)
                if extra is not None and aux is not None:
                    aux.append(extra)
            else:
                step_aux = [] if aux is not None else None
                partial, own = b.res_step(blocks, partial, v1, aux=step_aux, ffn_ckpt=ffn_ckpt_on, cache=lc, offset=offset,
                                          valid_mask=valid_mask, block_mask=b_bm, **kw)  # fmt: skip
                if step_aux:
                    assert aux is not None
                    aux.extend(step_aux)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if (i + 1) % n == 0:
                blocks.append(partial)
                partial = None
            if steer is not None and i == steer[0]:
                dv = steer[1].to(device=x.device, dtype=x.dtype)
                if partial is not None:
                    partial = partial + dv
                else:
                    blocks[-1] = blocks[-1] + dv
            if keep is not None:  # the stream the head would read if the stack ended here
                keep.append(res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else [])))
            if getattr(self, "break_between_blocks", False) and self.training:
                torch._dynamo.graph_break()
        return res_mix(self.res_f, self.res_f_norm, blocks + ([partial] if partial is not None else []))

    def _walk_mhc(
        self,
        x: torch.Tensor,
        *,
        visit=None,
        keep=None,
        cache: ModelCache | None = None,
        aux: list | None = None,
        offset: int = 0,
        valid_mask: torch.Tensor | None = None,
        block_mask=None,
        block_mask_by_window: dict[int | None, object] | None = None,
        steer: tuple[int, torch.Tensor] | None = None,
        **kw,
    ) -> torch.Tensor:
        """The stack under DeepSeek mHC: expands `(B, T, C) -> (B, T, N, C)`, steps each block with
        Sinkhorn-Knopp doubly-stochastic stream mixing, and reduces back via `mean(dim=-2)` before `ln_f`."""
        X = x.unsqueeze(-2).expand(*x.shape[:-1], self.mhc_streams, x.shape[-1]).contiguous()
        v1 = None
        ckpt_on = (
            self.grad_checkpoint_mode != "ffn_only"
            and (self.grad_checkpoint or self.grad_checkpoint_mode in ("full", "selective"))
            and self.training
        )
        ffn_ckpt_on = self.grad_checkpoint_mode == "ffn_only" and self.training
        ckpt_kw: dict = {"use_reentrant": False}
        if self.grad_checkpoint_mode == "selective":
            ckpt_kw["context_fn"] = _selective_ckpt_context_fn
        from nothingup.kernel import execution as _exec_mod

        active_prof = _exec_mod.get_active_profile() if ckpt_on else None
        for i, b in enumerate(self.stack()):
            if visit is not None:
                if b.kind != "ffn_only":
                    pre1, _, _ = b.mhc1.coeffs(X)
                    visit(i, b, b.mhc1.read(X, pre1))
                else:
                    visit(i, b, X.mean(dim=-2))
            lc = cache.layers[i] if cache is not None else None
            b_bm = (
                block_mask_by_window.get(b.attn.window if b.attn is not None else None, block_mask)
                if block_mask_by_window is not None
                else block_mask
            )
            if ckpt_on and cache is None:

                def run(streams_in, first, blk=b, bm=b_bm, prof=active_prof):
                    acc: list = []
                    with _exec_mod.activate_profile(prof):
                        out, own_ = blk.mhc_step(streams_in, first, aux=acc, block_mask=bm, **kw)
                    return out, own_, (torch.stack(acc).sum() if acc else None)

                X, own, extra = grad_ckpt(run, X, v1, **ckpt_kw)
                if extra is not None and aux is not None:
                    aux.append(extra)
            else:
                step_aux = [] if aux is not None else None
                X, own = b.mhc_step(
                    X,
                    v1,
                    aux=step_aux,
                    ffn_ckpt=ffn_ckpt_on,
                    cache=lc,
                    offset=offset,
                    valid_mask=valid_mask,
                    block_mask=b_bm,
                    **kw,
                )
                if step_aux:
                    assert aux is not None
                    aux.extend(step_aux)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if steer is not None and i == steer[0]:
                X = X + steer[1].to(device=X.device, dtype=X.dtype)
            if keep is not None:
                keep.append(X.mean(dim=-2))
            if getattr(self, "break_between_blocks", False) and self.training:
                torch._dynamo.graph_break()
        return X.mean(dim=-2)

    def _walk_mhc_res(
        self,
        x: torch.Tensor,
        *,
        visit=None,
        keep=None,
        cache: ModelCache | None = None,
        aux: list | None = None,
        offset: int = 0,
        valid_mask: torch.Tensor | None = None,
        block_mask=None,
        block_mask_by_window: dict[int | None, object] | None = None,
        steer: tuple[int, torch.Tensor] | None = None,
        **kw,
    ) -> torch.Tensor:
        """Combined DeepSeek mHC (N parallel doubly-stochastic streams) + Collapsed-Shelf Block AttnRes:
        maintains N live streams `X: (B, T, N, C)` layer-to-layer while saving a collapsed 1-stream
        block summary `X.mean(dim=-2)` every `res_block` layers into `shelves` (starting with Shelf 0 =
        raw embeddings `x`). Every sublayer attends over `[*shelves, h_live]`, and the stack output
        blends all shelves via `res_f` before `ln_f`."""
        shelves: list[torch.Tensor] = [x]
        X = x.unsqueeze(-2).expand(*x.shape[:-1], self.mhc_streams, x.shape[-1]).contiguous()
        v1 = None
        n = self.res_block
        stack = self.stack()
        ckpt_on = (
            self.grad_checkpoint_mode != "ffn_only"
            and (self.grad_checkpoint or self.grad_checkpoint_mode in ("full", "selective"))
            and self.training
        )
        ffn_ckpt_on = self.grad_checkpoint_mode == "ffn_only" and self.training
        ckpt_kw: dict = {"use_reentrant": False}
        if self.grad_checkpoint_mode == "selective":
            ckpt_kw["context_fn"] = _selective_ckpt_context_fn
        from nothingup.kernel import execution as _exec_mod

        active_prof = _exec_mod.get_active_profile() if ckpt_on else None
        for i, b in enumerate(stack):
            if visit is not None:
                if b.kind != "ffn_only":
                    pre1, _, _ = b.mhc1.coeffs(X)
                    h1_live = b.mhc1.read(X, pre1)
                    visit(i, b, b.res_input(1, [*shelves, h1_live]))
                else:
                    visit(i, b, X.mean(dim=-2))
            lc = cache.layers[i] if cache is not None else None
            b_bm = (
                block_mask_by_window.get(b.attn.window if b.attn is not None else None, block_mask)
                if block_mask_by_window is not None
                else block_mask
            )
            if ckpt_on and cache is None:

                def run(streams_in, first, *srcs, blk=b, bm=b_bm, prof=active_prof):
                    acc: list = []
                    with _exec_mod.activate_profile(prof):
                        out, own_ = blk.mhc_res_step(streams_in, list(srcs), first, aux=acc, block_mask=bm, **kw)
                    return out, own_, (torch.stack(acc).sum() if acc else None)

                X, own, extra = grad_ckpt(run, X, v1, *shelves, **ckpt_kw)
                if extra is not None and aux is not None:
                    aux.append(extra)
            else:
                step_aux = [] if aux is not None else None
                X, own = b.mhc_res_step(
                    X,
                    shelves,
                    v1,
                    aux=step_aux,
                    ffn_ckpt=ffn_ckpt_on,
                    cache=lc,
                    offset=offset,
                    valid_mask=valid_mask,
                    block_mask=b_bm,
                    **kw,
                )
                if step_aux:
                    assert aux is not None
                    aux.extend(step_aux)
            if v1 is None and own is not None and b.attn is not None and b.attn.value_residual:
                v1 = own
            if steer is not None and i == steer[0]:
                X = X + steer[1].to(device=X.device, dtype=X.dtype)
            closed_shelf = (i + 1) % n == 0
            if closed_shelf:
                shelves.append(X.mean(dim=-2))
            if keep is not None:
                final_srcs = shelves if closed_shelf else [*shelves, X.mean(dim=-2)]
                keep.append(res_mix(self.res_f, self.res_f_norm, final_srcs))
            if getattr(self, "break_between_blocks", False) and self.training:
                torch._dynamo.graph_break()
        final_srcs = shelves if (len(stack) % n == 0) else [*shelves, X.mean(dim=-2)]
        return res_mix(self.res_f, self.res_f_norm, final_srcs)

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
        apply_embed_down: bool = True,
        media_embeds: torch.Tensor | None = None,
        media_mask: torch.Tensor | None = None,
        media_modality: str = "image",
    ):
        """The final hidden state (after ln_f). With `return_aux`, `(hidden, aux)`: aux is the sum of the blocks' extra
        loss terms, a scalar (zero for a model that has none), for the loop to add to its loss (`has_aux`)."""
        tokens = self._tokens(tokens)
        block_mask = None
        block_mask_by_window: dict[int | None, object] | None = None
        flex_attn = None
        if self.doc_mask and (eos_id is not None or doc_ids is not None) and attn_mask is None:
            if doc_ids is None or position_ids is None:
                assert eos_id is not None
                doc_ids, position_ids = doc_ids_and_positions_torch(tokens, int(eos_id))
            layer_list = [cast(Block, m) for m in self.layers]
            # Sinks, MLA, and sparse indexers always require dense masks; sliding windows can use FA varlen or FlexAttention.
            must_dense = any(
                (b.attn is not None and b.attn.needs_dense_mask(allow_window_sparse=True))
                or b.indexer is not None
                or (
                    b.branch_attns is not None
                    and any(cast(AttnX, ba).needs_dense_mask(allow_window_sparse=True) for ba in b.branch_attns)
                )
                for b in layer_list
            )
            if not must_dense:
                windows: set[int | None] = set()
                for b in layer_list:
                    if b.attn is not None:
                        windows.add(b.attn.window)
                    if b.branch_attns is not None:
                        for ba in b.branch_attns:
                            windows.add(cast(AttnX, ba).window)
                has_win = any(w is not None and w > 0 for w in windows)
                # FlashAttention varlen (when enabled and supports window_size for windowed layers)
                if (eos_id is not None or (cu_seqlens is not None and max_seqlen is not None)) and (
                    not has_win or _flash_varlen_supports_window()
                ):
                    first_win = next((w for w in windows if w is not None and w > 0), None) if has_win else None
                    block_mask, flex_attn = flash_varlen_doc_attn_torch(
                        tokens,
                        int(eos_id) if eos_id is not None else 0,
                        self.tok.weight.dtype,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        window=first_win,
                    )
                if block_mask is None:
                    if not has_win:
                        block_mask, flex_attn = flex_doc_block_mask_torch(doc_ids)
                    else:
                        bm_map: dict[int | None, object] = {}
                        flex_fn = None
                        ok = True
                        for w in windows:
                            bm_w, fn_w = flex_doc_block_mask_torch(doc_ids, window=w)
                            if bm_w is None or fn_w is None:
                                ok = False
                                break
                            bm_map[w] = bm_w
                            flex_fn = fn_w
                        if ok and flex_fn is not None:
                            flex_attn = flex_fn
                            if len(bm_map) == 1:
                                block_mask = next(iter(bm_map.values()))
                            else:
                                block_mask_by_window = bm_map
                                block_mask = bm_map.get(None, next(iter(bm_map.values())))
            if block_mask is not None and isinstance(block_mask, tuple) and cu_seqlens is None:
                cu_seqlens = block_mask[0]
            if (
                cu_seqlens is None
                and tokens.is_cuda
                and eos_id is not None
                and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
                and any(
                    b.delta is not None
                    or b.gdn2 is not None
                    or b.log_linear is not None
                    or (b.attn is not None and (getattr(b.attn, "use_path", False) or getattr(b.attn, "use_forget_gate", False)))
                    for b in layer_list
                )
            ):
                cu_seqlens, _ = cu_seqlens_torch(tokens, int(eos_id))
            needs_dense_attn_mask = any(
                (
                    b.attn is not None
                    and not (getattr(b.attn, "use_path", False) or getattr(b.attn, "use_forget_gate", False))
                )
                or b.branch_attns is not None
                or b.indexer is not None
                for b in layer_list
            )
            if block_mask is None and (needs_dense_attn_mask or cu_seqlens is None or not tokens.is_cuda):
                if eos_id is not None:
                    attn_mask = doc_causal_mask_torch(tokens, eos_id)
                else:
                    B, T = doc_ids.shape
                    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=doc_ids.device))
                    same = doc_ids[:, :, None] == doc_ids[:, None, :]
                    attn_mask = (same & causal[None, :, :]).unsqueeze(1)
        aux: list | None = [] if return_aux else None
        h_in = self.embed(tokens, position_ids=position_ids)
        if media_embeds is not None and media_mask is not None:
            proj = self.audio_projector if media_modality == "audio" else self.vision_projector
            m_proj = proj(media_embeds) if proj is not None else media_embeds
            mask_bool = media_mask.to(dtype=torch.bool, device=h_in.device)
            n_slots = int(mask_bool.sum().item())
            if n_slots != int(m_proj.shape[0]):
                raise ValueError(f"media_mask slots ({n_slots}) != projected media vectors ({m_proj.shape[0]})")
            h_in = h_in.clone()
            h_in[mask_bool] = m_proj.to(dtype=h_in.dtype, device=h_in.device)
        x = self._walk(
            h_in,
            attn_mask=attn_mask,
            position_ids=position_ids,
            block_mask=block_mask,
            block_mask_by_window=block_mask_by_window,
            flex_attn=flex_attn,
            doc_ids=doc_ids if self.doc_mask else None,
            cu_seqlens=cu_seqlens if self.doc_mask else None,
            aux=aux,
        )
        x = self.ln_f(x)
        if self.factorised and apply_embed_down:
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
        apply_embed_down: bool = True,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        return_aux: bool = False,
        media_embeds: torch.Tensor | None = None,
        media_mask: torch.Tensor | None = None,
        media_modality: str = "image",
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
            apply_embed_down=apply_embed_down,
            media_embeds=media_embeds,
            media_mask=media_mask,
            media_modality=media_modality,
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
        steer: tuple[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Incremental cached step returning `(logits, post_ln_f_hidden)` for MTP / steered decoding."""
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
            steer=steer,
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
        steer: tuple[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.forward_step_hidden(
            tokens,
            cache,
            attn_mask=attn_mask,
            position_ids=position_ids,
            valid_mask=valid_mask,
            steer=steer,
        )[0]

    def forward_steered(self, tokens, layer: int, vec: torch.Tensor) -> torch.Tensor:
        """Uncompiled residual-stream activation steering pass across `_walk`, `_walk_res`, and `_walk_mhc`."""
        tokens = self._tokens(tokens)
        x = self._walk(self.embed(tokens), steer=(int(layer), vec))
        return self.logits(x)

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
        token_frac: float = 1.0,
        step_offset: int = 0,
    ) -> torch.Tensor:
        """Zero-materialization Multi-Token Prediction auxiliary CE loss over horizons `1..self.mtp`.

        When `token_frac < 1.0`, evaluates a deterministic constant-shape strided subset of sequence
        positions (rotated by `step_offset % stride`) to cut the MTP LM-head tax with zero Dynamo
        recompiles. For `self.mtp == 1`, slices before `self.tok`, `head`, `embed_down`, and CE so
        both MTPHead and LM-head FLOPs drop by `1 - 1/stride`.
        """
        tf = float(token_frac)
        if not math.isfinite(tf) or tf <= 0.0 or tf > 1.0:
            raise ValueError(f"token_frac must be in (0.0, 1.0], got {token_frac!r}")
        if self.mtp <= 0 or h.shape[1] <= 1:
            return torch.zeros((), dtype=torch.float32, device=h.device)
        if chunk is None:
            chunk = 2048
        stride = 1 if tf >= 1.0 else max(1, int(round(1.0 / tf)))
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
            T_k = T - k
            use_stride = stride > 1 and T_k >= stride
            if use_stride:
                n_sub = T_k // stride
                offset = int(step_offset) % stride
                sl = slice(offset, offset + n_sub * stride, stride)
            else:
                sl = slice(None)
                n_sub = T_k

            # Predict y[:, k:] given cur_h[:, :-1] and embedding of y[:, k-1 : T-1]
            prev_tok = y[:, k - 1 : T - 1].clamp(min=0)
            tgt = y[:, k:]
            if loss_mask is not None:
                tgt = torch.where(loss_mask[:, k:] > 0, tgt, ignore_index)

            if self.mtp == 1 and use_stride:
                # Fast path: single horizon -> slice BEFORE tok, head, embed_down, and CE
                prev_tok = prev_tok[:, sl]
                tgt = tgt[:, sl]
                h_in = cur_h[:, :-1][:, sl]
                emb = self.tok(prev_tok)
                if self.factorised:
                    emb = self.embed_up(emb)
                h_out = head(h_in, emb)
                if self.factorised:
                    h_out = self.embed_down(h_out)
                B_k = h_out.shape[0]
                T_eval = n_sub
            else:
                emb = self.tok(prev_tok)
                if self.factorised:
                    emb = self.embed_up(emb)
                cur_h = head(cur_h[:, :-1], emb)
                h_out = self.embed_down(cur_h) if self.factorised else cur_h
                if use_stride:
                    h_out = h_out[:, sl]
                    tgt = tgt[:, sl]
                B_k = h_out.shape[0]
                T_eval = h_out.shape[1]

            if tgt.numel() == 0:
                continue

            C_k = h_out.shape[-1]
            fh = h_out.contiguous().reshape(B_k * T_eval, C_k)
            fy = tgt.contiguous().reshape(B_k * T_eval)
            if flce is not None:
                l_k = liger.linear_ce(flce, fh, w_out, fy, scale=scale, ignore_index=ignore_index)[0].float()
                if loss_mask is not None:
                    l_k = torch.nan_to_num(l_k, nan=0.0)
                losses.append(l_k)
                continue
            ce_parts = []
            for i in range(0, B_k * T_eval, chunk):
                lc = F.linear(fh[i : i + chunk], w_out)
                if scale != 1.0:
                    lc = lc * scale
                ce_parts.append(
                    F.cross_entropy(lc.float(), fy[i : i + chunk], reduction="none", ignore_index=ignore_index)
                )
            ce_k = torch.cat(ce_parts).reshape(B_k, T_eval)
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
