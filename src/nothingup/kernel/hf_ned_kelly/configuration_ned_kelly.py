"""Configuration for Ned Kelly hybrid parallel Attention + Mamba-2 language models (Nothing Up)."""

from __future__ import annotations

from transformers import PretrainedConfig


class NedKellyConfig(PretrainedConfig):
    """Configuration class for Nothing Up's Ned Kelly (7M) and Edith Cowan (70M) parallel Attention + Mamba-2 hulls."""

    model_type = "ned_kelly"

    def __init__(
        self,
        vocab_size: int = 8192,
        hidden_size: int = 192,
        intermediate_size: int = 512,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 4,
        num_key_value_heads: int | None = None,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        qk_norm: bool = True,
        tie_word_embeddings: bool = True,
        mixer: str = "parallel",
        feed_forward: str = "swiglu",
        mamba_expand: int = 2,
        mamba_d_inner: int | None = None,
        mamba_heads: int | None = None,
        mamba_head_dim: int | None = None,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_chunk_size: int = 64,
        bos_token_id: int = 4,
        eos_token_id: int | list[int] = 8,
        pad_token_id: int = 0,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads or num_attention_heads)
        self.head_dim = int(head_dim or (self.hidden_size // self.num_attention_heads))
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.qk_norm = bool(qk_norm)
        self.mixer = str(mixer)
        self.feed_forward = str(feed_forward)
        self.mamba_expand = int(mamba_expand)
        self.mamba_d_inner = int(mamba_d_inner or (self.mamba_expand * self.hidden_size))
        self.mamba_heads = int(mamba_heads or max(1, self.mamba_d_inner // 32))
        self.mamba_head_dim = int(mamba_head_dim or (self.mamba_d_inner // self.mamba_heads))
        self.mamba_d_state = int(mamba_d_state)
        self.mamba_d_conv = int(mamba_d_conv)
        self.mamba_chunk_size = int(mamba_chunk_size)
        kwargs.setdefault("bos_token_id", bos_token_id)
        kwargs.setdefault("eos_token_id", eos_token_id)
        kwargs.setdefault("pad_token_id", pad_token_id)
        kwargs.setdefault("tie_word_embeddings", tie_word_embeddings)
        super().__init__(**kwargs)
