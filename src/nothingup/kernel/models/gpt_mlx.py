"""Unified MLX GPT entrypoint — re-exports `GPTExt` as `GPT` (Phase 3 hull unification)."""

from __future__ import annotations

from nothingup.kernel.models.gpt_ext import FFN as MLP
from nothingup.kernel.models.gpt_ext import AttnX as Attention
from nothingup.kernel.models.gpt_ext import BlockX as Block
from nothingup.kernel.models.gpt_ext import GPTExt as GPT
from nothingup.kernel.models.gpt_ext import _norm
from nothingup.kernel.models.registry import GPTConfig

__all__ = ["GPTConfig", "GPT", "Attention", "MLP", "Block", "_norm"]
