"""Latent Mixture-of-Recursions (MoR) router & config for `gpt_torch_ext`.

Splits the stack into Prelude -> Shared Looped Core (up to `max_loops` iterations with
cross-loop Block AttnRes working memory shelves & mHC stream stability) -> Coda.

Supports:
- `router="token"`: causal per-token learned continuation gates `p_{b,t,r} = sigmoid(g_r(h_{b,t}))`,
  optional straight-through top-k capacity masking, and ponder-cost regularization.
- `router="fixed"`: static `max_loops` recursion across all tokens.
- `input_inject=True`: Geiping et al. *Huginn*-style anchor re-injection with zero-initialized
  projection (`inject_proj`), preserving exact identity at step 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from nothingup.kernel.models.gpt_torch_ext_primitives import RMSNorm


@dataclass(frozen=True)
class MoRConfig:
    """Validated configuration for Mixture-of-Recursions looped core."""

    prelude: int
    core: int
    coda: int
    max_loops: int
    router: str = "token"
    capacity: float | None = None
    ponder_weight: float = 0.0
    input_inject: bool = True

    @classmethod
    def from_dict(cls, d: dict, n_layers: int) -> MoRConfig:
        prelude = int(d["prelude"])
        core = int(d["core"])
        coda = int(d["coda"])
        max_loops = int(d["max_loops"])
        router = str(d.get("router") or "token")
        capacity = float(d["capacity"]) if d.get("capacity") is not None else None
        ponder_weight = float(d.get("ponder_weight", 0.0))
        input_inject = bool(d.get("input_inject", max_loops > 1))
        if prelude < 0 or coda < 0:
            raise ValueError(f"model.mor prelude ({prelude}) and coda ({coda}) must be >= 0")
        if core < 1:
            raise ValueError(f"model.mor.core ({core}) must be >= 1")
        if prelude + core + coda != n_layers:
            raise ValueError(
                f"model.mor prelude ({prelude}) + core ({core}) + coda ({coda}) != layers ({n_layers})"
            )
        if not (1 <= max_loops <= 8):
            raise ValueError(f"model.mor.max_loops ({max_loops}) must be in [1, 8]")
        if router not in ("token", "fixed"):
            raise ValueError(f"model.mor.router must be 'token' or 'fixed', not {router!r}")
        if capacity is not None and not (0.0 < capacity <= 1.0):
            raise ValueError(f"model.mor.capacity ({capacity}) must be in (0.0, 1.0]")
        if ponder_weight < 0.0:
            raise ValueError(f"model.mor.ponder_weight ({ponder_weight}) must be >= 0.0")
        return cls(
            prelude=prelude,
            core=core,
            coda=coda,
            max_loops=max_loops,
            router=router,
            capacity=capacity,
            ponder_weight=ponder_weight,
            input_inject=input_inject,
        )


class MoRRouter(nn.Module):
    """Per-token recursion router, zero-init prelude anchor injector, and ponder regularizer."""

    def __init__(self, width: int, cfg: MoRConfig):
        super().__init__()
        self.width = int(width)
        self.cfg = cfg
        if cfg.router == "token" and cfg.max_loops > 1:
            self.gates = nn.ModuleList([nn.Linear(self.width, 1, bias=True) for _ in range(cfg.max_loops - 1)])
        else:
            self.gates = nn.ModuleList()
        if cfg.input_inject and cfg.max_loops > 1:
            self.inject_norm = RMSNorm(self.width)
            self.inject_proj = nn.Linear(self.width, self.width, bias=False)
        else:
            self.inject_norm = None
            self.inject_proj = None
        self.last_mean_loops: float = 1.0
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, base_std: float = 0.02, hidden_std: float | None = None) -> None:
        _ = hidden_std
        for gate in self.gates:
            nn.init.normal_(gate.weight, std=base_std)
            nn.init.zeros_(gate.bias)
        if self.inject_norm is not None:
            nn.init.ones_(self.inject_norm.weight)
        if self.inject_proj is not None:
            # Exact zero-init -> prelude anchor injection starts as an exact identity transform
            nn.init.zeros_(self.inject_proj.weight)

    def inject_delta(self, anchor: torch.Tensor) -> torch.Tensor | None:
        """Compute prelude-anchor re-injection delta `(B, T, C)` (or `None` if disabled)."""
        if self.inject_proj is None or self.inject_norm is None:
            return None
        a_ctx = anchor.mean(dim=-2) if anchor.ndim == 4 else anchor
        return self.inject_proj(self.inject_norm(a_ctx))

    def inject_anchor(self, state: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        """Add normalized, projected prelude anchor into single-stream or mHC core entry state."""
        inj = self.inject_delta(anchor)
        if inj is None:
            return state
        if state.ndim == 4:
            return state + inj.unsqueeze(-2).to(dtype=state.dtype)
        return state + inj.to(dtype=state.dtype)

    def compute_gate(
        self,
        loop_idx: int,
        state: torch.Tensor,
        alive: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute causal continuation gate `g_r` `(B, T, 1)` and updated `alive` for loop `loop_idx >= 1`.

        When `capacity < 1.0` and `T > 1`, applies straight-through top-k token capacity selection
        during training and hard top-k masking during eval.
        """
        if self.cfg.router == "fixed":
            ones = torch.ones_like(alive)
            return ones, alive
        h_ctx = state.mean(dim=-2) if state.ndim == 4 else state
        p_r = torch.sigmoid(self.gates[loop_idx - 1](h_ctx).float())  # (B, T, 1)
        new_alive = alive * p_r
        g_r = new_alive
        cap = self.cfg.capacity
        if cap is not None and cap < 1.0 and state.shape[1] > 1:
            T = state.shape[1]
            k_cap = max(1, int(math.ceil(cap * T)))
            scores = g_r.squeeze(-1)  # (B, T)
            topk_idx = torch.topk(scores, k_cap, dim=-1).indices
            hard = torch.zeros_like(scores).scatter_(1, topk_idx, 1.0).unsqueeze(-1)
            if self.training:
                g_r = g_r + (hard - g_r).detach()
            else:
                g_r = hard * g_r
        return g_r, new_alive

    @staticmethod
    def blend(prev_state: torch.Tensor, next_state: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Blend previous loop output and current loop output by causal per-token gate `gate`."""
        g = gate.unsqueeze(-1).to(prev_state.dtype) if prev_state.ndim == 4 else gate.to(prev_state.dtype)
        return prev_state + g * (next_state - prev_state)

    def record_ponder(self, expected_loops: torch.Tensor, aux: list | None) -> None:
        mean_l = expected_loops.mean()
        if not torch.compiler.is_compiling():
            self.last_mean_loops = float(mean_l.detach().item())
        if self.cfg.ponder_weight > 0.0 and aux is not None:
            aux.append(self.cfg.ponder_weight * mean_l)


__all__ = ["MoRConfig", "MoRRouter"]
