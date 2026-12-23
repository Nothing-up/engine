"""Configuration for Nothing Up hybrid Gated DeltaNet + Global NoPE/RoPE language models (Option C)."""

from __future__ import annotations

from transformers import PretrainedConfig


class NothingUpGDNConfig(PretrainedConfig):
    """Configuration for Nothing Up's 4:1 Gated DeltaNet (neg-eigval) + Global NoPE architecture."""

    model_type = "nothingup_gdn"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 512,
        intermediate_size: int = 1408,
        num_hidden_layers: int = 25,
        layer_types: list[str] | None = None,
        num_attention_heads: int = 4,
        num_key_value_heads: int | None = 2,
        head_dim: int | None = 128,
        max_position_embeddings: int = 8192,
        rms_norm_eps: float = 1e-5,
        positions: str = "nope",
        rope_theta: float = 10000.0,
        qk_norm: bool = True,
        value_residual: bool = True,
        attn_gate: str | None = "softplus",
        feed_forward: str = "swiglu",
        tie_word_embeddings: bool = True,
        deltanet_heads: int = 4,
        deltanet_head_dim: int = 128,
        deltanet_conv: int = 4,
        allow_neg_eigval: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int | list[int] = 2,
        pad_token_id: int = 0,
        use_cache: bool = True,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        if layer_types is None:
            # Default 4:1 Gated DeltaNet (`linear_attention`) + Global Attention (`full_attention`)
            layer_types = [
                "full_attention" if ((i + 1) % 5 == 0) else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        # Accept legacy aliases ('deltanet'/'attention') and normalize to transformers-5 standard names
        norm_map = {"deltanet": "linear_attention", "attention": "full_attention"}
        self.layer_types = [norm_map.get(str(t), str(t)) for t in layer_types]
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads or num_attention_heads)
        self.head_dim = int(head_dim or (self.hidden_size // self.num_attention_heads))
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.positions = str(positions)
        self.rope_theta = float(rope_theta)
        self.qk_norm = bool(qk_norm)
        self.value_residual = bool(value_residual)
        self.attn_gate = str(attn_gate) if attn_gate else None
        self.feed_forward = str(feed_forward)
        self.deltanet_heads = int(deltanet_heads)
        self.deltanet_head_dim = int(deltanet_head_dim)
        self.deltanet_conv = int(deltanet_conv)
        self.allow_neg_eigval = bool(allow_neg_eigval)
        self.use_cache = bool(use_cache)
        kwargs.setdefault("bos_token_id", bos_token_id)
        kwargs.setdefault("eos_token_id", eos_token_id)
        kwargs.setdefault("pad_token_id", pad_token_id)
        kwargs.setdefault("tie_word_embeddings", tie_word_embeddings)
        kwargs.setdefault("use_cache", self.use_cache)
        super().__init__(**kwargs)
