"""Multi-GPU distributed training primitives (DDP & FSDP2) for `thorp/train_torch.py`.

Launch with `torchrun --nproc_per_node=8 -m thorp run <spec>` on an 8xH100 node.
When run outside `torchrun` (`WORLD_SIZE <= 1`), every method is a zero-overhead single-process no-op.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass(frozen=True)
class DistContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    backend: str = ""

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def rank_of_env() -> tuple[int, int]:
    """(rank, world size) as torchrun or Slurm (`srun` on Cray EX / Setonix) set them; (0, 1) outside distributed run."""
    if "WORLD_SIZE" in os.environ:
        return int(os.environ.get("RANK", "0") or 0), max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    slurm_ntasks = int(os.environ.get("SLURM_NTASKS", "1") or 1)
    if slurm_ntasks > 1 and os.environ.get("MASTER_ADDR"):
        return int(os.environ.get("SLURM_PROCID", "0") or 0), slurm_ntasks
    return 0, 1


def local_rank_of_env(rank: int = 0) -> int:
    """Local GPU/GCD index on the node (`LOCAL_RANK` under torchrun, or `SLURM_LOCALID` under Cray `srun`)."""
    if "LOCAL_RANK" in os.environ:
        return int(os.environ.get("LOCAL_RANK", str(rank)) or 0)
    if "SLURM_LOCALID" in os.environ:
        return int(os.environ.get("SLURM_LOCALID", "0") or 0)
    return rank


def timeout_hours() -> float:
    """How long a card waits on the others at a collective (26 November). The other cards wait at their next step
    while the main card reads the evaluations and writes a checkpoint; NCCL's default of ten minutes would kill a
    voyage whose reading ran long. NOTHINGUP_DIST_TIMEOUT_H overrides the two hours."""
    try:
        return max(0.1, float(os.environ.get("NOTHINGUP_DIST_TIMEOUT_H", "2")))
    except ValueError:
        return 2.0


def init_distributed(device_type: str = "cuda") -> DistContext:
    """Initialise `torch.distributed` when `WORLD_SIZE > 1` (e.g. launched via `torchrun`)."""
    from datetime import timedelta

    rank, world = rank_of_env()
    if world <= 1:
        return DistContext()
    local_rank = local_rank_of_env(rank)
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))
    want = os.environ.get("NOTHINGUP_DEVICE", "")
    on_cuda = device_type == "cuda" and torch.cuda.is_available() and not want.startswith("cpu")
    backend = "nccl" if on_cuda else "gloo"
    if not dist.is_initialized():
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, rank=rank, world_size=world,
                                timeout=timedelta(hours=timeout_hours()))  # fmt: skip
    return DistContext(rank=rank, local_rank=local_rank, world_size=world, backend=backend)


def cleanup_distributed(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def device_for(ctx: DistContext) -> torch.device:
    want = (os.environ.get("NOTHINGUP_DEVICE") or "").strip()
    if ctx.is_distributed and torch.cuda.is_available() and (not want or want == "cuda"):
        return torch.device(f"cuda:{ctx.local_rank}")
    if want:
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device(f"cuda:{ctx.local_rank}") if ctx.is_distributed else torch.device("cuda")
    return torch.device("cpu")


def unwrap(model: nn.Module) -> nn.Module:
    inner = getattr(model, "module", None)
    return inner if isinstance(inner, nn.Module) else model


def wrap_model(model: nn.Module, ctx: DistContext, strategy: str = "ddp") -> nn.Module:
    """Wrap `model` in DDP (default for 50M-500M dense) or FSDP2 (`fully_shard`) when `world_size > 1`."""
    if not ctx.is_distributed:
        return model
    if strategy == "fsdp2":
        from torch.distributed._composable.fsdp import fully_shard

        for layer in getattr(model, "layers", []):
            fully_shard(layer)
        fully_shard(model)
        return model
    local = getattr(model, "local_buffers", None)
    own = local() if callable(local) else []
    if own:  # (3 December) each card's own counts (a mixture of experts' load): not broadcast from the first card
        nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, own)
    if ctx.backend == "nccl":
        return nn.parallel.DistributedDataParallel(model, device_ids=[ctx.local_rank], output_device=ctx.local_rank)
    return nn.parallel.DistributedDataParallel(model)


def shard_batch(x: torch.Tensor, y: torch.Tensor, ctx: DistContext) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically slice a global `(B, T)` batch across ranks so every GPU processes `B // world_size` rows."""
    if not ctx.is_distributed:
        return x, y
    B = x.shape[0]
    if B % ctx.world_size != 0:
        raise ValueError(f"global batch rows ({B}) must divide evenly by world_size ({ctx.world_size})")
    per = B // ctx.world_size
    s = slice(ctx.rank * per, (ctx.rank + 1) * per)
    return x[s], y[s]


def all_reduce_mean(tensor: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    if not ctx.is_distributed:
        return tensor
    out = tensor.clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return out / ctx.world_size


def all_reduce_op(tensor: torch.Tensor, ctx: DistContext, op: str = "mean") -> torch.Tensor:
    """A copy of `tensor` reduced over the cards by `op`: mean, sum, min or max (3 December: the experts' routing
    state, whose quantile bins are summed and whose live range is a min and a max)."""
    if op == "mean":
        return all_reduce_mean(tensor, ctx)
    if not ctx.is_distributed:
        return tensor
    ops = {"sum": dist.ReduceOp.SUM, "min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX}
    if op not in ops:
        raise ValueError(f"all_reduce_op: op must be mean, sum, min or max, not {op!r}")
    out = tensor.clone()
    dist.all_reduce(out, op=ops[op])
    return out


def all_reduce_weighted_mean(tensor: torch.Tensor, local_weight: float, ctx: DistContext) -> torch.Tensor:
    """Weighted average across ranks with zero `.item()` GPU sync stalls."""
    if not ctx.is_distributed:
        return tensor
    w_t = torch.tensor(float(max(0.0, local_weight)), dtype=torch.float64, device=tensor.device)
    t64 = tensor.detach().to(torch.float64)
    pair = torch.stack([t64 * w_t, w_t])
    dist.all_reduce(pair, op=dist.ReduceOp.SUM)
    out = torch.where(pair[1] > 0.0, pair[0] / pair[1].clamp_min(1.0), t64)
    return out.to(tensor.dtype)


def all_reduce_weighted_grads(grads: dict[str, torch.Tensor], local_weight: float, ctx: DistContext) -> float:
    """Token-count-weighted float32 gradient all-reduce (exact multi-GPU parity for `optim.loss_mask`).

    Each rank scales its local mean gradient by `local_weight` (supervised token count), sums across all
    ranks in float32, and divides by the global supervised token count. Returns global weight.
    """
    if not ctx.is_distributed:
        return float(local_weight)
    keys = sorted(grads)
    if not keys:
        return float(local_weight)
    dev = grads[keys[0]].device
    w = float(max(0.0, local_weight))
    w_t = torch.tensor([w], dtype=torch.float64, device=dev)
    dist.all_reduce(w_t, op=dist.ReduceOp.SUM)
    total_w = float(w_t.item())
    scale = w if total_w > 0.0 else 1.0
    denom = total_w if total_w > 0.0 else float(ctx.world_size)
    flat = torch.cat([grads[k].reshape(-1).float() * scale for k in keys])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(denom)
    at = 0
    for k in keys:
        n = grads[k].numel()
        grads[k] = flat[at : at + n].view_as(grads[k]).to(grads[k].dtype)
        at += n
    return total_w


GRAD_DTYPE_ENV = "NOTHINGUP_GRAD_DTYPE"


def grad_comm_dtype() -> torch.dtype:
    """The dtype the cards' gradients cross the wire in (27 November): NOTHINGUP_GRAD_DTYPE=fp32 (the default: one step
    on N cards is one step on one card, tests/kernel/test_cards.py) or bf16, which halves the bytes of every all-reduce. Each
    card still sums its own micro-steps in float32 (`drain_grads`); with bf16 that float32 sum is rounded once to bf16
    for the trip, the cards' rounded gradients are summed in bf16, and the mean is taken back in float32. A setting of
    the box, not the voyage: a bf16 voyage's weights are bf16 already, but the gradient's last bits are no longer the
    one-card gradient's."""
    raw_env = os.environ.get(GRAD_DTYPE_ENV)
    if raw_env is not None and raw_env.strip():
        want = raw_env.strip().lower()
    else:
        from nothingup.kernel import execution

        prof = execution.get_active_profile()
        want = prof.grad_comm_dtype if prof is not None else "fp32"
    if want in ("fp32", "float32", "f32"):
        return torch.float32
    if want in ("bf16", "bfloat16"):
        return torch.bfloat16
    raise ValueError(f"{GRAD_DTYPE_ENV}={want!r}: fp32 or bf16")


def compile_blocks_wanted() -> bool:
    """Whether a compiled model is cut into one graph a block when the gradients are sent during backward
    (`GradOverlap`). NOTHINGUP_COMPILE_BLOCKS=0 (27 November) keeps the one whole graph: the cut costs the fusion across
    blocks, and a big batch already hides the all-reduce behind its backward pass. Default 1, as built on 26 November."""
    return os.environ.get("NOTHINGUP_COMPILE_BLOCKS", "1") != "0"


MUON_SHARD_ENV = "NOTHINGUP_MUON_SHARD"


def muon_shard_wanted(ctx: DistContext) -> bool:
    """NOTHINGUP_MUON_SHARD=1 on several cards: Muon's Newton-Schulz passes are shared over the cards (`train_torch.Muon`)."""
    return ctx.is_distributed and os.environ.get(MUON_SHARD_ENV, "0") == "1"


def sum_owned(flat: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    """A buffer each element of which exactly one card filled (the rest left zero), summed over the cards in place:
    every card then holds every element, bit for bit as its owner made it (x + 0 is x in any float format)."""
    if ctx.is_distributed:
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    return flat


def barrier(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.barrier()


def all_reduce_grads(grads: dict[str, torch.Tensor], ctx: DistContext) -> None:
    """The cards' gradients averaged, in place, in float32 (26 November).

    The torch loop does not wrap the model in DDP: DDP sums the cards' gradients in the parameters' own dtype (bf16
    for a bf16 voyage), a rounding a single card never makes. Here every card's float32 gradient (`grads`, the
    accumulated micro-steps) goes into one flat float32 buffer, in the same key order on every card, is summed once
    and divided by the cards, and is written back. Each card took the mean over its own equal share of the windows,
    so the mean of the cards' means is the whole batch's mean: one step on N cards is one step on one card."""
    if not ctx.is_distributed:
        return
    keys = sorted(grads)
    wire = grad_comm_dtype()
    flat = torch.cat([grads[k].reshape(-1).float() for k in keys])
    if wire != torch.float32:  # NOTHINGUP_GRAD_DTYPE=bf16: half the bytes on the wire, the mean taken back in float32
        sent = flat.to(wire)
        dist.all_reduce(sent, op=dist.ReduceOp.SUM)
        flat = sent.float()
    else:
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(ctx.world_size)
    at = 0
    for k in keys:
        n = grads[k].numel()
        grads[k] = flat[at : at + n].view_as(grads[k]).to(grads[k].dtype)
        at += n


OVERLAP_ENV = "NOTHINGUP_GRAD_OVERLAP"
BUCKET_MB = 25.0


def overlap_wanted() -> bool:
    """NOTHINGUP_GRAD_OVERLAP=1 (or active `execution.grad_overlap == "on"`): send gradients while backward runs (GradOverlap)."""
    raw = os.environ.get(OVERLAP_ENV)
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    from nothingup.kernel import execution

    prof = execution.get_active_profile()
    if prof is not None:
        if prof.grad_overlap == "on":
            return True
        if prof.grad_overlap == "off":
            return False
    return False


def zero1_overlap_wanted() -> bool:
    """NOTHINGUP_ZERO1_OVERLAP (default '1'): overlap ZeRO-1 bucketed reduce-scatter with backward & free unowned grads immediately."""
    return os.environ.get("NOTHINGUP_ZERO1_OVERLAP", "1") != "0"


class GradOverlap:
    """`all_reduce_grads`, begun during the last micro-step's backward pass rather than after it (26 November).

    The 70m flagship's profile on 2 x RTX 5090: the float32 all-reduce of its 66.6M gradients took ~33 ms of each
    146 ms step, after the backward pass, while the cards sat idle. Here each parameter's gradient, as autograd finishes
    it (a post-accumulate hook), is drained into its float32 sum exactly as `drain_grads` drains it; the parameters are
    grouped into buckets of ~25 MB in the order backward finishes them (the last layers first), and a bucket whose
    gradients are all in is summed across the cards at once (an asynchronous all-reduce), in bucket order on every
    card, while backward goes on with the layers below. `finish` waits for every bucket and divides by the cards.

    Nothing about the sums changes: each card's float32 gradient is the same tensor `drain_grads` makes, and each
    element is summed across the cards once, in float32, as the one flat all-reduce sums it. Only when the sum is sent
    moves. A model compiled whole finishes every gradient at the end of one backward graph, so the hooks all fire there
    and nothing overlaps (it is then as fast as before, not faster); compiling block by block (NOTHINGUP_COMPILE_BLOCKS=1,
    the default; `compile_blocks_wanted`) is what gives the hooks a block's gradients while the next block's backward
    runs. NOTHINGUP_GRAD_DTYPE=bf16 sends each bucket in bf16 (`grad_comm_dtype`): then the sums are no longer float32's."""

    def __init__(self, params: dict[str, torch.Tensor], ctx: DistContext, bucket_mb: float = BUCKET_MB):
        self.ctx = ctx
        self.params = params
        self.wire = grad_comm_dtype()
        names = list(params)[::-1]  # registration order reversed: roughly the order backward finishes them
        limit = max(1, int(bucket_mb * 1e6 / 4))
        self.buckets: list[list[str]] = []
        cur: list[str] = []
        size = 0
        for k in names:
            n = params[k].numel()
            if cur and size + n > limit:
                self.buckets.append(cur)
                cur, size = [], 0
            cur.append(k)
            size += n
        if cur:
            self.buckets.append(cur)
        self.bucket_of = {k: i for i, b in enumerate(self.buckets) for k in b}
        self.into: dict[str, torch.Tensor] | None = None
        self.ready: list[int] = []
        self.sent: list[tuple[torch.Tensor, Any]] = []
        self.handles = [p.register_post_accumulate_grad_hook(self._hook) for p in params.values()]
        self._key = {id(p): k for k, p in params.items()}

    def arm(self, into: dict[str, torch.Tensor]) -> None:
        """Before the step's last backward: the hooks drain into `into` and send each bucket as it fills."""
        self.into = into
        self.ready = [0] * len(self.buckets)
        self.sent = []

    def _hook(self, p: torch.Tensor) -> None:
        if self.into is None or p.grad is None:
            return
        k = self._key[id(p)]
        g = p.grad.float()
        if k in self.into:
            self.into[k].add_(g)
        else:
            self.into[k] = g
        p.grad = None
        b = self.bucket_of[k]
        self.ready[b] += 1
        self._send_ready()

    def _send_ready(self) -> None:
        # strictly in bucket order, so every card makes the same collectives in the same order
        while len(self.sent) < len(self.buckets) and self.ready[len(self.sent)] == len(self.buckets[len(self.sent)]):
            self._send(len(self.sent))

    def _send(self, b: int) -> None:
        into = self.into
        assert into is not None
        parts = []
        for k in self.buckets[b]:
            if k not in into:  # no gradient this step (a part the step did not use): zeros, as the loop's own fallback
                into[k] = torch.zeros(self.params[k].shape, dtype=torch.float32, device=self.params[k].device)
            parts.append(into[k].reshape(-1))
        flat = torch.cat(parts)
        if self.wire != torch.float32:
            flat = flat.to(self.wire)
        work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True) if self.ctx.is_distributed else None
        self.sent.append((flat, work))

    def finish(self) -> None:
        """After the backward pass: the buckets that did not fill (parameters with no gradient this step) are sent in
        order, every bucket is waited for, divided by the cards and written back into `into`."""
        into = self.into
        if into is None:
            return
        while len(self.sent) < len(self.buckets):
            self._send(len(self.sent))
        for b, (flat, work) in enumerate(self.sent):
            if work is not None:
                work.wait()
            if flat.dtype != torch.float32:
                flat = flat.float()
            flat.div_(self.ctx.world_size)
            at = 0
            for k in self.buckets[b]:
                n = into[k].numel()
                into[k] = flat[at : at + n].view(into[k].shape)
                at += n
        self.into = None

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def broadcast_from_main(tensors: dict[str, torch.Tensor], ctx: DistContext) -> None:
    """Every card starts from the main card's tensors (in place). Each card builds the same weights from the same
    seed and reads the same checkpoint, so this should move nothing; it makes sure."""
    if not ctx.is_distributed:
        return
    for k in sorted(tensors):
        dist.broadcast(tensors[k], src=0)


def main_says(flags: list[float], ctx: DistContext, device) -> list[float]:
    """The main card's flags, on every card (a stop signal, a recall): the cards take one decision a step, so no card
    is left waiting at a collective the others have walked away from."""
    if not ctx.is_distributed:
        return flags
    t = torch.tensor(flags, dtype=torch.float32, device=device)
    dist.broadcast(t, src=0)
    return t.tolist()


def dist_strategy(spec: dict | None = None) -> str:
    """Return active multi-GPU strategy: `'zero1'`, `'fsdp2'`, or `'ddp'`."""
    env = os.environ.get("NOTHINGUP_DIST_STRATEGY", "").strip().lower()
    if env in ("zero1", "fsdp2", "ddp"):
        return env
    if spec is not None and (spec.get("optim") or {}).get("zero1"):
        return "zero1"
    return "ddp"


def _ns5_zero1(
    X: torch.Tensor,
    steps: int = 5,
    use_bf16: bool = False,
    *,
    method: str = "ns5",
    use_sym_xxt: bool = True,
) -> torch.Tensor:
    """Newton-Schulz / Polar Express orthogonalization matching `step_torch.Muon`."""
    from nothingup.kernel import triton_kernels

    return triton_kernels.muon_orthogonalize(
        X, steps=steps, use_bf16=use_bf16, method=method, use_sym_xxt=use_sym_xxt
    )


class Zero1ShardedOptimizer:
    """ZeRO-1 sharded FP32 master weights + Thorp-exact AdamW / Muon state across data-parallel ranks.

    Cuts static multi-GPU optimizer + master VRAM from ~12-28 B/param down to `2 + 14/W` B/param
    while preserving exact single-GPU mathematical parity with `train_torch.AdamW` (decoupled decay
    first on all params, `bias_correction=False`) and `train_torch.Muon` (`v = mu*v + (1-mu)*g`,
    Nesterov, NS5, width scaling) and 100% compatible `safetensors` checkpoint keys
    (`<param>.m`, `<param>.v`, `step`, `learning_rate`, `muon:<param>.v`, `muon:step`).
    """

    def __init__(
        self,
        params: dict[str, torch.nn.Parameter],
        ctx: DistContext,
        *,
        initial_master: dict[str, torch.Tensor] | None = None,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        grad_clip: float = 1.0,
        muon_keys: set[str] | None = None,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_weight_decay: float = 0.01,
        muon_nesterov: bool = True,
        muon_ns_steps: int | None = None,
        muon_rms_match: bool = False,
        muon_decoupled_wd: bool = False,
        comm_dtype: torch.dtype | None = None,
        muon_ortho: str = "ns5",
        fused_optimizer: str = "auto",
        owner_model: torch.nn.Module | None = None,
    ):
        self.params = dict(params)
        self._owner_model = owner_model
        self.ctx = ctx
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.muon_keys = set(muon_keys or ())
        self.muon_lr = float(muon_lr)
        self.muon_momentum = float(muon_momentum)
        self.muon_weight_decay = float(muon_weight_decay)
        self.muon_nesterov = bool(muon_nesterov)
        self.muon_ortho = str(muon_ortho or "ns5").strip().lower()
        self.muon_ns_steps = (
            int(muon_ns_steps)
            if muon_ns_steps is not None
            else (4 if self.muon_ortho == "polar_express" else 5)
        )
        self.muon_rms_match = bool(muon_rms_match)
        self.muon_decoupled_wd = bool(muon_decoupled_wd)
        self.comm_dtype = comm_dtype
        self.fused_optimizer = str(fused_optimizer or "auto").strip().lower()
        self.step_count = 0
        self.muon_step_count = 0

        # Deterministic balanced partitioning across ranks (sorted keys)
        self.all_keys = sorted(self.params)
        W = max(1, ctx.world_size)
        self.rank_keys: list[list[str]] = [[] for _ in range(W)]
        self.owner: dict[str, int] = {}
        rank_loads = [0] * W
        muon_sorted = [k for k in self.all_keys if k in self.muon_keys]
        adam_sorted = sorted([k for k in self.all_keys if k not in self.muon_keys], key=lambda k: -self.params[k].numel())
        for idx, k in enumerate(muon_sorted):
            r = idx % W
            self.rank_keys[r].append(k)
            self.owner[k] = r
            rank_loads[r] += self.params[k].numel()
        for k in adam_sorted:
            r = min(range(W), key=lambda i: rank_loads[i])
            self.rank_keys[r].append(k)
            self.owner[k] = r
            rank_loads[r] += self.params[k].numel()
        for r in range(W):
            self.rank_keys[r].sort()

        self.owned_keys: list[str] = self.rank_keys[ctx.rank]
        self.chunk_sizes = [sum(self.params[k].numel() for k in self.rank_keys[r]) for r in range(W)]
        self.max_chunk = max(self.chunk_sizes, default=0)
        # 16M elements (~32 MB in BF16) per all-gather bucket to keep peak HBM O(bucket) instead of O(model)
        self.all_gather_bucket_elems = int(os.environ.get("NOTHINGUP_ZERO1_BUCKET_ELEMS", str(16 * 1024 * 1024)))
        self._overlap_handles: list = []
        self._overlap_hooks: list = []
        self._overlap_owned: dict[str, torch.Tensor] | None = None
        self._overlap_weight: float | None = None
        self._overlap_flush: Any = None

        # Hold FP32 master weights and optimizer states ONLY for this rank's owned shard
        self.master: dict[str, torch.Tensor] = {}
        for k in self.owned_keys:
            src = initial_master[k] if (initial_master is not None and k in initial_master) else self.params[k]
            self.master[k] = src.detach().float().clone().to(self.params[k].device)
        self.m: dict[str, torch.Tensor] = {}
        self.v: dict[str, torch.Tensor] = {}
        self.muon_buf: dict[str, torch.Tensor] = {}
        for k in self.owned_keys:
            if k in self.muon_keys:
                self.muon_buf[k] = torch.zeros_like(self.master[k])
            else:
                self.m[k] = torch.zeros_like(self.master[k])
                self.v[k] = torch.zeros_like(self.master[k])

    def _reduce_scatter_grads(
        self, grads: dict[str, torch.Tensor], *, local_weight: float | None = None
    ) -> dict[str, torch.Tensor]:
        """Reduce-scatter averaged gradients so this rank receives only its owned shard."""
        W = self.ctx.world_size
        if W <= 1:
            return {
                k: (grads[k].detach().float().clone() if k in grads else torch.zeros_like(self.master[k]))
                for k in self.owned_keys
            }
        dev = next(iter(self.params.values())).device
        dtype = self.comm_dtype or (grad_comm_dtype() if dev.type == "cuda" else torch.float32)

        weight_scale = 1.0
        denom = float(W)
        if local_weight is not None:
            w = float(max(0.0, local_weight))
            w_t = torch.tensor([w], dtype=torch.float64, device=dev)
            dist.all_reduce(w_t, op=dist.ReduceOp.SUM)
            total_w = float(w_t.item())
            if total_w > 0.0:
                weight_scale = w
                denom = total_w

        chunks = []
        for r in range(W):
            parts = [
                (
                    (grads[k].detach().float() * weight_scale).to(dtype)
                    if k in grads
                    else torch.zeros_like(self.params[k], dtype=dtype)
                ).reshape(-1)
                for k in self.rank_keys[r]
            ]
            cat = torch.cat(parts) if parts else torch.empty(0, dtype=dtype, device=dev)
            if cat.numel() < self.max_chunk:
                cat = torch.cat([cat, torch.zeros(self.max_chunk - cat.numel(), dtype=dtype, device=dev)])
            chunks.append(cat)

        if self.ctx.backend == "nccl":
            send_buf = torch.cat(chunks)
            recv_buf = torch.empty(self.max_chunk, dtype=dtype, device=dev)
            dist.reduce_scatter_tensor(recv_buf, send_buf, op=dist.ReduceOp.SUM)
            recv_buf = recv_buf.float().div_(denom)
        else:
            full = torch.cat(chunks).float()
            dist.all_reduce(full, op=dist.ReduceOp.SUM)
            full.div_(denom)
            start = self.ctx.rank * self.max_chunk
            recv_buf = full[start : start + self.max_chunk]

        owned: dict[str, torch.Tensor] = {}
        at = 0
        for k in self.owned_keys:
            n = self.params[k].numel()
            owned[k] = recv_buf[at : at + n].view_as(self.master[k]).clone()
            at += n
        return owned

    def _all_gather_weights_fp8(self) -> None:
        """Owner-rank pre-quantized rowwise FP8 (`float8_e4m3fn`) weight all-gather for 2-D `layers.*` matrices.

        Cuts PCIe weight-gather traffic ~2x (1 B/param + 1 fp32 scale per row) when `NOTHINGUP_ZERO1_FP8_GATHER=1`.
        Non-2D / embedding parameters fall back to standard bucketed compute-dtype gather.
        """
        W = self.ctx.world_size
        sample_p = next(iter(self.params.values()))
        dev, cdtype = sample_p.device, sample_p.dtype
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)

        def _is_fp8_key(k: str) -> bool:
            return k.startswith("layers.") and self.params[k].ndim == 2

        # 1. Rowwise FP8 gather for 2-D hidden matrices (transferred as raw uint8 view for Gloo + NCCL portability)
        fp8_keys_by_rank = [[k for k in self.rank_keys[r] if _is_fp8_key(k)] for r in range(W)]
        max_fp8 = max((sum(self.params[k].numel() for k in ks) for ks in fp8_keys_by_rank), default=0)
        max_rows = max((sum(self.params[k].shape[0] for k in ks) for ks in fp8_keys_by_rank), default=0)

        if max_fp8 > 0:
            q_parts: list[torch.Tensor] = []
            s_parts: list[torch.Tensor] = []
            for k in fp8_keys_by_rank[self.ctx.rank]:
                w_f32 = self.master[k].float()
                amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                scale = (amax / fp8_max).squeeze(-1)  # (rows,) float32
                q = (w_f32 / scale[:, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                q_parts.append(q.view(torch.uint8).reshape(-1))
                s_parts.append(scale.reshape(-1))
            q_send = torch.cat(q_parts) if q_parts else torch.empty(0, dtype=torch.uint8, device=dev)
            if q_send.numel() < max_fp8:
                q_send = torch.cat([q_send, torch.zeros(max_fp8 - q_send.numel(), dtype=torch.uint8, device=dev)])
            s_send = torch.cat(s_parts) if s_parts else torch.empty(0, dtype=torch.float32, device=dev)
            if s_send.numel() < max_rows:
                s_send = torch.cat([s_send, torch.ones(max_rows - s_send.numel(), dtype=torch.float32, device=dev)])

            if self.ctx.backend == "nccl":
                q_recv = torch.empty(W * max_fp8, dtype=torch.uint8, device=dev)
                s_recv = torch.empty(W * max_rows, dtype=torch.float32, device=dev)
                dist.all_gather_into_tensor(q_recv, q_send)
                dist.all_gather_into_tensor(s_recv, s_send)
            else:
                q_list = [torch.empty_like(q_send) for _ in range(W)]
                s_list = [torch.empty_like(s_send) for _ in range(W)]
                dist.all_gather(q_list, q_send)
                dist.all_gather(s_list, s_send)
                q_recv = torch.cat(q_list)
                s_recv = torch.cat(s_list)

            for r in range(W):
                q_at = r * max_fp8
                s_at = r * max_rows
                for k in fp8_keys_by_rank[r]:
                    p = self.params[k]
                    rows, cols = p.shape
                    n = rows * cols
                    q_slice = q_recv[q_at : q_at + n].view(torch.float8_e4m3fn).view(rows, cols)
                    s_slice = s_recv[s_at : s_at + rows].view(rows, 1)
                    p.copy_((q_slice.float() * s_slice).to(cdtype))
                    q_at += n
                    s_at += rows

        # 2. Standard gather for non-FP8 keys (embeddings, norms, 1-D params)
        other_keys_by_rank = [[k for k in self.rank_keys[r] if not _is_fp8_key(k)] for r in range(W)]
        max_other = max((sum(self.params[k].numel() for k in ks) for ks in other_keys_by_rank), default=0)
        if max_other > 0:
            parts = [self.master[k].to(cdtype).reshape(-1) for k in other_keys_by_rank[self.ctx.rank]]
            send_buf = torch.cat(parts) if parts else torch.empty(0, dtype=cdtype, device=dev)
            if send_buf.numel() < max_other:
                send_buf = torch.cat([send_buf, torch.zeros(max_other - send_buf.numel(), dtype=cdtype, device=dev)])
            if self.ctx.backend == "nccl":
                recv_buf = torch.empty(W * max_other, dtype=cdtype, device=dev)
                dist.all_gather_into_tensor(recv_buf, send_buf)
            else:
                gathered = [torch.empty_like(send_buf) for _ in range(W)]
                dist.all_gather(gathered, send_buf)
                recv_buf = torch.cat(gathered)
            for r in range(W):
                at = r * max_other
                for k in other_keys_by_rank[r]:
                    n = self.params[k].numel()
                    self.params[k].copy_(recv_buf[at : at + n].view_as(self.params[k]))
                    at += n

    def _all_gather_weights(self) -> None:
        """Cast owned FP32 master weights to compute dtype and bucket-all-gather into `self.params`.

        Slices the flat per-rank buffer into `self.all_gather_bucket_elems` chunks (~32 MB in BF16)
        so peak HBM overhead stays O(bucket) instead of O(full model). When `NOTHINGUP_ZERO1_FP8_GATHER=1`,
        pre-quantizes 2-D `layers.*` matrices to rowwise `float8_e4m3fn` before `all_gather` (~2x less PCIe traffic).
        """
        W = self.ctx.world_size
        with torch.no_grad():
            if W <= 1:
                for k in self.owned_keys:
                    self.params[k].copy_(self.master[k])
                self._invalidate_fused_caches()
                return
            if os.environ.get("NOTHINGUP_ZERO1_FP8_GATHER", "0") == "1" and hasattr(torch, "float8_e4m3fn"):
                self._all_gather_weights_fp8()
                self._invalidate_fused_caches()
                return
            sample_p = next(iter(self.params.values()))
            dev, cdtype = sample_p.device, sample_p.dtype
            parts = [self.master[k].to(cdtype).reshape(-1) for k in self.owned_keys]
            send_full = torch.cat(parts) if parts else torch.empty(0, dtype=cdtype, device=dev)
            if send_full.numel() < self.max_chunk:
                send_full = torch.cat(
                    [send_full, torch.zeros(self.max_chunk - send_full.numel(), dtype=cdtype, device=dev)]
                )

            # Precompute (key, offset, numel) per rank so each bucket copies directly into params
            rank_spans: list[list[tuple[str, int, int]]] = []
            for r in range(W):
                spans: list[tuple[str, int, int]] = []
                at = 0
                for k in self.rank_keys[r]:
                    n = self.params[k].numel()
                    spans.append((k, at, n))
                    at += n
                rank_spans.append(spans)

            b_elems = max(1, int(self.all_gather_bucket_elems))
            for b_start in range(0, self.max_chunk, b_elems):
                b_end = min(self.max_chunk, b_start + b_elems)
                b_len = b_end - b_start
                send_slice = send_full[b_start:b_end].contiguous()
                if self.ctx.backend == "nccl":
                    recv_buf = torch.empty(W * b_len, dtype=cdtype, device=dev)
                    dist.all_gather_into_tensor(recv_buf, send_slice)
                else:
                    gathered = [torch.empty_like(send_slice) for _ in range(W)]
                    dist.all_gather(gathered, send_slice)
                    recv_buf = torch.cat(gathered)

                for r in range(W):
                    r_base = r * b_len
                    for k, off, n in rank_spans[r]:
                        lo = max(off, b_start)
                        hi = min(off + n, b_end)
                        if lo < hi:
                            dst_lo = lo - off
                            dst_hi = hi - off
                            src_lo = r_base + (lo - b_start)
                            src_hi = r_base + (hi - b_start)
                            self.params[k].view(-1)[dst_lo:dst_hi].copy_(recv_buf[src_lo:src_hi])
            self._invalidate_fused_caches()

    def _invalidate_fused_caches(self) -> None:
        owner = getattr(self, "_owner_model", None)
        if owner is not None:
            from nothingup.kernel.models.gpt_torch_ext_primitives import invalidate_fused_cache

            invalidate_fused_cache(owner)

    def has_overlap_handles(self) -> bool:
        return bool(self._overlap_handles or self._overlap_flush is not None)

    def arm_backward_hooks(
        self, into: dict[str, torch.Tensor] | None = None, *, local_weight: float | None = None
    ) -> None:
        """Arm post-accumulate gradient hooks on the final micro-step for true zero-unsharded-grad overlap.

        Groups parameters into ~32 MB per-owner buckets and launches async `dist.reduce` (to each
        parameter's owning rank) as soon as every parameter in a bucket has accumulated its gradient,
        immediately setting `param.grad = None` on all ranks so unowned gradients are freed during
        backward without ever allocating a full-model FP32 `acc_grads` or `grads` dict. When
        `local_weight` is provided (e.g. masked-loss valid token count), each bucket is scaled by
        `local_weight` before reduction and divided by the global sum of weights in `_finish_overlap_grads`.
        """
        if not self.ctx.is_distributed or self.ctx.world_size <= 1:
            return
        self._clear_overlap_hooks()
        W = self.ctx.world_size
        dev = next(iter(self.params.values())).device
        dtype = self.comm_dtype or (grad_comm_dtype() if dev.type == "cuda" else torch.float32)
        b_elems = max(1, int(self.all_gather_bucket_elems))
        weight_scale: float | None = float(max(0.0, local_weight)) if local_weight is not None else None
        self._overlap_weight = weight_scale

        # Build per-owner buckets so each bucket reduces directly to its owning rank
        buckets: list[tuple[int, list[str]]] = []
        for owner in range(W):
            cur: list[str] = []
            cur_n = 0
            for k in self.rank_keys[owner]:
                n = self.params[k].numel()
                if cur and cur_n + n > b_elems:
                    buckets.append((owner, cur))
                    cur, cur_n = [], 0
                cur.append(k)
                cur_n += n
            if cur:
                buckets.append((owner, cur))

        key_to_bucket: dict[str, int] = {}
        remaining: list[int] = []
        bucket_grads: list[dict[str, torch.Tensor]] = []
        for bi, (_, ks) in enumerate(buckets):
            remaining.append(len(ks))
            bucket_grads.append({})
            for k in ks:
                key_to_bucket[k] = bi

        self._overlap_owned = {}
        self._overlap_handles = []
        next_bi = [0]

        def _launch_bucket(bi: int) -> None:
            owner, ks = buckets[bi]
            bg = bucket_grads[bi]
            parts = []
            for k in ks:
                if k in bg:
                    t = bg.pop(k)
                elif into is not None and k in into:
                    t = into.pop(k).detach().to(dtype)
                elif (g := self.params[k].grad) is not None:
                    t = g.detach().to(dtype)
                    self.params[k].grad = None
                else:
                    t = torch.zeros_like(self.params[k], dtype=dtype)
                parts.append(t.reshape(-1))
            bg.clear()
            flat = torch.cat(parts)
            del parts
            if weight_scale is not None:
                flat = (flat.float() * weight_scale).to(dtype)
            work = dist.reduce(flat, dst=owner, op=dist.ReduceOp.SUM, async_op=True)
            self._overlap_handles.append((work, owner, ks, flat))

        def _drain_ready() -> None:
            # Strictly in deterministic bucket order across all ranks so two ranks never issue
            # dist.reduce(..., dst=owner) in opposite order (which deadlocks NCCL).
            while next_bi[0] < len(buckets) and remaining[next_bi[0]] == 0:
                _launch_bucket(next_bi[0])
                next_bi[0] += 1

        def _flush_remaining() -> None:
            while next_bi[0] < len(buckets):
                _launch_bucket(next_bi[0])
                next_bi[0] += 1

        self._overlap_flush = _flush_remaining

        for k, p in self.params.items():
            if not p.requires_grad or k not in key_to_bucket:
                continue
            bi = key_to_bucket[k]

            def _hook(param, _k=k, _bi=bi):
                if param.grad is not None:
                    g = param.grad.detach()
                    if into is not None and _k in into:
                        into[_k].add_(g.float())
                        bucket_grads[_bi][_k] = into.pop(_k).to(dtype)
                    else:
                        bucket_grads[_bi][_k] = g.to(dtype)
                    param.grad = None
                remaining[_bi] -= 1
                if remaining[_bi] == 0:
                    _drain_ready()

            self._overlap_hooks.append(p.register_post_accumulate_grad_hook(_hook))

    def _clear_overlap_hooks(self) -> None:
        for h in self._overlap_hooks:
            h.remove()
        self._overlap_hooks.clear()

    def _finish_overlap_grads(self, *, local_weight: float | None = None) -> dict[str, torch.Tensor] | None:
        if not self._overlap_handles and self._overlap_owned is None and self._overlap_flush is None:
            return None
        self._clear_overlap_hooks()
        if self._overlap_flush is not None:
            flush_fn = self._overlap_flush
            self._overlap_flush = None
            flush_fn()
        w_local = self._overlap_weight if self._overlap_weight is not None else local_weight
        denom: float | torch.Tensor
        if w_local is not None:
            dev = next(iter(self.params.values())).device
            total_w = torch.tensor([float(max(0.0, w_local))], dtype=torch.float64, device=dev)
            dist.all_reduce(total_w, op=dist.ReduceOp.SUM)
            denom = total_w.clamp_min(1.0).to(torch.float32)
        else:
            denom = float(self.ctx.world_size)
        owned: dict[str, torch.Tensor] = {}
        for work, owner, ks, flat in self._overlap_handles:
            work.wait()
            if owner == self.ctx.rank:
                flat_f = flat.float().div_(denom)
                at = 0
                for k in ks:
                    n = self.params[k].numel()
                    owned[k] = flat_f[at : at + n].view_as(self.master[k]).clone()
                    at += n
        self._overlap_handles.clear()
        self._overlap_owned = None
        self._overlap_weight = None
        for k in self.owned_keys:
            if k not in owned:
                owned[k] = torch.zeros_like(self.master[k])
        return owned

    @torch.no_grad()
    def reduce_and_clip(
        self, grads: dict[str, torch.Tensor], *, local_weight: float | None = None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Reduce-scatter gradients to owned shards, clip by exact global norm (no `.item()` GPU sync), and return `(owned_grads, global_norm_tensor)`."""
        overlapped = self._finish_overlap_grads(local_weight=local_weight)
        if overlapped is not None:
            owned_grads = overlapped
        else:
            self._clear_overlap_hooks()
            self._overlap_handles.clear()
            self._overlap_owned = None
            self._overlap_weight = None
            self._overlap_flush = None
            owned_grads = self._reduce_scatter_grads(grads, local_weight=local_weight)
        dev = next(iter(self.params.values())).device
        if owned_grads:
            sq_list = [(g * g).sum(dtype=torch.float64) for g in owned_grads.values()]
            sq_t = torch.stack(sq_list).sum().reshape(1)
        else:
            sq_t = torch.zeros(1, dtype=torch.float64, device=dev)
        if self.ctx.is_distributed:
            dist.all_reduce(sq_t, op=dist.ReduceOp.SUM)
        global_norm = sq_t.sqrt().squeeze(0).to(torch.float32)
        if self.grad_clip > 0.0 and owned_grads:
            scale = torch.clamp(self.grad_clip / (global_norm + 1e-6), max=1.0)
            torch._foreach_mul_(list(owned_grads.values()), scale)
        return owned_grads, global_norm

    @torch.no_grad()
    def apply_owned(
        self,
        owned_grads: dict[str, torch.Tensor],
        *,
        lr: float | None = None,
        muon_lr: float | None = None,
        lr_scales: dict[str, float] | None = None,
        muon_scales: dict[str, float] | None = None,
        inherit: dict | None = None,
        seed_mode: str | None = None,
        seed_lr_scale: float = 0.1,
    ) -> None:
        """Apply Thorp-exact AdamW and Muon updates on owned FP32 master weights, then all-gather compute weights."""
        use_lr = self.lr if lr is None else float(lr)
        use_muon_lr = self.muon_lr if muon_lr is None else float(muon_lr)
        self.lr = use_lr
        self.muon_lr = use_muon_lr
        b1, b2 = self.betas
        eps, wd = self.eps, self.weight_decay
        use_bf16 = os.environ.get("NOTHINGUP_MUON_BF16", "1") != "0"

        if inherit and seed_mode == "slow":
            s = float(seed_lr_scale)
            masks = inherit.get("mask") or {}
            for k in self.owned_keys:
                if k in masks and k in owned_grads:
                    mk = masks[k]
                    owned_grads[k].mul_(mk * s + (1.0 - mk))

        adam_owned = [k for k in self.owned_keys if k not in self.muon_keys and k in owned_grads]
        muon_owned = [k for k in self.owned_keys if k in self.muon_keys and k in owned_grads]

        self.step_count += 1
        if adam_owned:
            from nothingup.kernel.step_torch import adamw_weight_decay

            adam_wds = [adamw_weight_decay(k, wd) for k in adam_owned]
            if self.fused_optimizer != "eager":
                from nothingup.kernel import triton_kernels

                triton_kernels.fused_adamw_step(
                    [self.master[k] for k in adam_owned],
                    [owned_grads[k] for k in adam_owned],
                    [self.m[k] for k in adam_owned],
                    [self.v[k] for k in adam_owned],
                    lr=use_lr,
                    beta1=b1,
                    beta2=b2,
                    weight_decay=wd,
                    weight_decays=adam_wds if any(w != wd for w in adam_wds) else None,
                    eps=eps,
                    lr_scales=[float(lr_scales.get(k, 1.0)) for k in adam_owned] if lr_scales else None,
                    seed=self.step_count,
                    use_triton=(self.fused_optimizer in ("auto", "triton")),
                )
            else:
                for k, kwd in zip(adam_owned, adam_wds, strict=True):
                    klr = use_lr * float(lr_scales.get(k, 1.0)) if lr_scales else use_lr
                    p, g, m_t, v_t = self.master[k], owned_grads[k], self.m[k], self.v[k]
                    if kwd:
                        p.mul_(1.0 - klr * kwd)
                    m_t.mul_(b1).add_(g, alpha=1.0 - b1)
                    v_t.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    p.sub_(klr * m_t / (v_t.sqrt() + eps))

        if self.muon_keys:
            self.muon_step_count += 1
        if muon_owned:
            from nothingup.kernel import triton_kernels

            mu, mwd = self.muon_momentum, self.muon_weight_decay
            by_shape: dict[tuple[int, int, int], list[tuple[str, torch.Tensor]]] = {}
            for k in muon_owned:
                p, g, v = self.master[k], owned_grads[k].to(torch.float32), self.muon_buf[k]
                if mwd and not self.muon_decoupled_wd:
                    g = g + mwd * p
                v.mul_(mu).add_(g, alpha=1.0 - mu)
                u = (g + mu * v) if self.muon_nesterov else v
                splits = 3 if (k.endswith((".delta.qkv.weight", ".gdn2.qkv.weight")) and p.shape[0] % 3 == 0) else 1
                by_shape.setdefault((p.shape[0] // splits, p.shape[1], splits), []).append((k, u))
            for (rows, cols, splits), items in by_shape.items():
                if splits > 1:
                    raw = [s for _, u in items for s in u.chunk(splits, dim=0)]
                    stacked = triton_kernels.muon_orthogonalize(
                        torch.stack(raw, dim=0),
                        steps=self.muon_ns_steps,
                        use_bf16=use_bf16,
                        method=self.muon_ortho,
                        use_sym_xxt=True,
                    )
                    us = [torch.cat([stacked[i * splits + s_idx] for s_idx in range(splits)], dim=0) for i in range(len(items))]
                elif len(items) == 1:
                    us = [
                        triton_kernels.muon_orthogonalize(
                            items[0][1],
                            steps=self.muon_ns_steps,
                            use_bf16=use_bf16,
                            method=self.muon_ortho,
                            use_sym_xxt=True,
                        )
                    ]
                else:
                    stacked = triton_kernels.muon_orthogonalize(
                        torch.stack([u for _, u in items], dim=0),
                        steps=self.muon_ns_steps,
                        use_bf16=use_bf16,
                        method=self.muon_ortho,
                        use_sym_xxt=True,
                    )
                    us = [stacked[i] for i in range(len(items))]
                scale = (
                    0.2 * (max(rows, cols) ** 0.5)
                    if self.muon_rms_match
                    else (max(1.0, rows / cols) ** 0.5)
                )
                for (k, _), u in zip(items, us, strict=True):
                    p = self.master[k]
                    k_scale = float(muon_scales.get(k, 1.0)) if muon_scales else 1.0
                    if mwd and self.muon_decoupled_wd:
                        p.mul_(1.0 - use_muon_lr * k_scale * mwd)
                    p.sub_(u.to(p.dtype), alpha=use_muon_lr * k_scale * scale)

        if inherit and seed_mode == "freeze":
            masks = inherit.get("mask") or {}
            vals = inherit.get("values") or {}
            for k in self.owned_keys:
                if k in masks and k in vals:
                    mk = masks[k]
                    self.master[k].copy_(self.master[k] * (1.0 - mk) + vals[k] * mk)

        self._all_gather_weights()

    def step(
        self,
        grads: dict[str, torch.Tensor],
        *,
        lr: float | None = None,
        muon_lr: float | None = None,
        lr_scales: dict[str, float] | None = None,
        muon_scales: dict[str, float] | None = None,
    ) -> float:
        """Execute one ZeRO-1 sharded optimizer step and return exact global pre-clip grad norm."""
        owned_grads, global_norm = self.reduce_and_clip(grads)
        self.apply_owned(owned_grads, lr=lr, muon_lr=muon_lr, lr_scales=lr_scales, muon_scales=muon_scales)
        return float(global_norm.item())

    @torch.no_grad()
    def global_param_norm(self) -> float:
        """Exact global FP32 master parameter L2 norm across all ranks."""
        dev = next(iter(self.params.values())).device
        if self.master:
            sq_t = torch.stack([(p * p).sum(dtype=torch.float64) for p in self.master.values()]).sum().reshape(1)
        else:
            sq_t = torch.zeros(1, dtype=torch.float64, device=dev)
        if self.ctx.is_distributed:
            dist.all_reduce(sq_t, op=dist.ReduceOp.SUM)
        return float(sq_t.item() ** 0.5)

    @torch.no_grad()
    def gather_master_cpu(self) -> dict[str, torch.Tensor]:
        """Stream full FP32 master weights onto rank 0 CPU (`O(largest tensor)` peak HBM)."""
        full_master: dict[str, torch.Tensor] = {}
        for k in self.all_keys:
            src = self.owner[k]
            p = self.params[k]
            buf = (
                self.master[k].detach().float().contiguous()
                if self.ctx.rank == src
                else torch.empty(p.shape, dtype=torch.float32, device=p.device)
            )
            if self.ctx.is_distributed:
                dist.broadcast(buf, src=src)
            if self.ctx.is_main:
                full_master[k] = buf.cpu()
        return full_master

    @torch.no_grad()
    def gather_metrics_state(
        self, owned_grads: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Stream full FP32 master weights and clipped gradients onto rank 0 CPU for `Sieves` logging."""
        full_master = self.gather_master_cpu()
        full_grads: dict[str, torch.Tensor] = {}
        for k in self.all_keys:
            src = self.owner[k]
            p = self.params[k]
            gbuf = (
                owned_grads[k].detach().float().contiguous()
                if (self.ctx.rank == src and k in owned_grads)
                else torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            )
            if self.ctx.is_distributed:
                dist.broadcast(gbuf, src=src)
            if self.ctx.is_main:
                full_grads[k] = gbuf.cpu()
        return full_master, full_grads

    @torch.no_grad()
    def gather_dict_np(self, owned_tensors: dict[str, torch.Tensor]) -> dict[str, object]:
        """Stream an owned tensor dictionary (e.g. sharded EMA weights) onto rank 0 as NumPy arrays."""
        out: dict[str, object] = {}
        for k in self.all_keys:
            src = self.owner[k]
            p = self.params[k]
            buf = (
                owned_tensors[k].detach().float().to(p.device).contiguous()
                if (self.ctx.rank == src and k in owned_tensors)
                else torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            )
            if self.ctx.is_distributed:
                dist.broadcast(buf, src=src)
            if self.ctx.is_main:
                out[k] = buf.cpu().numpy()
        return out

    def gather_state(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Stream full FP32 master weights & Thorp-format optimizer state onto rank 0 (`O(largest tensor)` peak HBM)."""
        full_master: dict[str, torch.Tensor] = {}
        full_opt: dict[str, torch.Tensor] = {}
        if self.ctx.is_main:
            full_opt["step"] = torch.tensor(self.step_count, dtype=torch.int64)
            full_opt["learning_rate"] = torch.tensor(self.lr, dtype=torch.float32)
            if self.muon_keys:
                full_opt["muon:step"] = torch.tensor(self.muon_step_count, dtype=torch.int64)
                full_opt["muon:learning_rate"] = torch.tensor(self.muon_lr, dtype=torch.float32)
        for k in self.all_keys:
            src = self.owner[k]
            p = self.params[k]
            buf = (
                self.master[k].detach().float().contiguous()
                if self.ctx.rank == src
                else torch.empty(p.shape, dtype=torch.float32, device=p.device)
            )
            if self.ctx.is_distributed:
                dist.broadcast(buf, src=src)
            if self.ctx.is_main:
                full_master[k] = buf.cpu()
            if k in self.muon_keys:
                mbuf = (
                    self.muon_buf[k].detach().float().contiguous()
                    if self.ctx.rank == src
                    else torch.empty(p.shape, dtype=torch.float32, device=p.device)
                )
                if self.ctx.is_distributed:
                    dist.broadcast(mbuf, src=src)
                if self.ctx.is_main:
                    full_opt[f"muon:{k}.v"] = mbuf.cpu()
            else:
                for suffix, store in (("m", self.m), ("v", self.v)):
                    sbuf = (
                        store[k].detach().float().contiguous()
                        if self.ctx.rank == src
                        else torch.empty(p.shape, dtype=torch.float32, device=p.device)
                    )
                    if self.ctx.is_distributed:
                        dist.broadcast(sbuf, src=src)
                    if self.ctx.is_main:
                        full_opt[f"{k}.{suffix}"] = sbuf.cpu()
        return full_master, full_opt

    def gather_flat_np(self) -> tuple[dict[str, object], dict[str, object]]:
        """Stream full checkpoint dicts as NumPy arrays matching `save_checkpoint` / `safetensors` layout."""
        import numpy as np

        fm, fo = self.gather_state()
        if not self.ctx.is_main:
            return {}, {}
        master_np: dict[str, object] = {k: v.numpy() for k, v in fm.items()}
        opt_np: dict[str, object] = {}
        for k, v in fo.items():
            if k in ("step", "muon:step"):
                opt_np[k] = np.array(int(v.item()), dtype=np.uint64)
            elif k in ("learning_rate", "muon:learning_rate"):
                opt_np[k] = np.array(float(v.item()), dtype=np.float32)
            else:
                opt_np[k] = v.numpy()
        return master_np, opt_np

    def load_state(self, full_master: dict[str, torch.Tensor], full_opt: dict[str, torch.Tensor]) -> None:
        """Load full checkpoint state onto each rank's owned shard and sync compute weights."""
        if "step" in full_opt:
            self.step_count = int(full_opt["step"].item())
        if "muon:step" in full_opt:
            self.muon_step_count = int(full_opt["muon:step"].item())
        elif "step" in full_opt and self.muon_keys:
            self.muon_step_count = self.step_count
        for k in self.owned_keys:
            dev = self.master[k].device
            if k in full_master:
                self.master[k].copy_(full_master[k].to(dev, dtype=torch.float32))
            if k in self.muon_keys:
                mk = f"muon:{k}.v" if f"muon:{k}.v" in full_opt else f"muon.{k}"
                if mk in full_opt:
                    self.muon_buf[k].copy_(full_opt[mk].to(dev, dtype=torch.float32))
            else:
                mk = f"{k}.m" if f"{k}.m" in full_opt else f"m.{k}"
                vk = f"{k}.v" if f"{k}.v" in full_opt else f"v.{k}"
                if mk in full_opt:
                    self.m[k].copy_(full_opt[mk].to(dev, dtype=torch.float32))
                if vk in full_opt:
                    self.v[k].copy_(full_opt[vk].to(dev, dtype=torch.float32))
        self._all_gather_weights()

    def load_flat_np(self, flat: dict, dev: torch.device) -> None:
        """Load `optimizer.safetensors` numpy dict (`train_torch.load_flat`) onto owned shards."""
        import numpy as np

        if "step" in flat:
            self.step_count = int(np.asarray(flat["step"]).reshape(-1)[0])
        if "muon:step" in flat:
            self.muon_step_count = int(np.asarray(flat["muon:step"]).reshape(-1)[0])
        elif "step" in flat and self.muon_keys:
            self.muon_step_count = self.step_count
        for k in self.owned_keys:
            if k in self.muon_keys:
                mk = f"muon:{k}.v"
                if mk in flat:
                    self.muon_buf[k].copy_(torch.from_numpy(np.asarray(flat[mk], dtype=np.float32)).to(dev))
            else:
                if f"{k}.m" in flat:
                    self.m[k].copy_(torch.from_numpy(np.asarray(flat[f"{k}.m"], dtype=np.float32)).to(dev))
                if f"{k}.v" in flat:
                    self.v[k].copy_(torch.from_numpy(np.asarray(flat[f"{k}.v"], dtype=np.float32)).to(dev))
