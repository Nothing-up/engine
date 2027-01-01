"""Single typed `RunSpec` contract (Pydantic v2) and declarative backend capability checks.

Replaces the three drifting spec validators (`run.schema.json`, `spec_keys.KNOWN`, and
`train_torch.HONOURED`/`UNSUPPORTED`) with one strict Pydantic v2 model hierarchy that:
  1. Preserves exact byte-for-byte `canonical()` and 40-char SHA-1 `run_id` across every
     existing spec under `ships/specs/` via `exclude_unset=True`.
  2. Rejects unknown typo keys immediately (`extra="forbid"`).
  3. Declares per-field and per-value backend support (`mlx`, `torch`, `web`) in one place.
  4. Auto-generates `thorp/schemas/run.schema.json` (`python -m nothingup.kernel.spec --write-schema`).
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

Number = StrictInt | StrictFloat
Backends = tuple[Literal["mlx", "torch", "web"], ...]

# Every setting Muon's construction needs. Defaults here are how a spec silently became AdamW
# (18 December): a name without these values is not a recipe, so there is nothing to fall back to.
MUON_REQUIRED = ("lr", "momentum", "weight_decay", "decoupled_wd", "rms_match")
MUON_NAMES = ("adamw+muon", "muon")

NOT_HASHED: tuple[str, ...] = (
    "name",
    "scratch",
    "ship",
    "experiment",
    "question",
    "fitout",
    "charter",
    "gpu",
    "cards",
    "expedition",
    "chartered",
    "schema_version",
    "profile",
    "score_aboard",
    "score_aboard_every",
    "params",
    "execution",
    "residency",
    "provider",
)


class UnsupportedSpec(ValueError):
    """Raised when a valid `RunSpec` asks for a field or value a backend does not support."""


# The three surfaces the Factory offers over one spec (2 December). A field's tier is *who may set it*, not what it
# is called: Beginner is the Bench (three decisions), Intermediate is choosing among vetted options, Advanced is the
# yard. The tier travels into the JSON Schema (`x-tier`) so the validator and the page read one source of truth.
TIER_BEGINNER = "beginner"
TIER_INTERMEDIATE = "intermediate"
TIER_ADVANCED = "advanced"
TIERS: tuple[str, ...] = (TIER_BEGINNER, TIER_INTERMEDIATE, TIER_ADVANCED)


def spec_field(
    default: Any = ...,
    *,
    backends: Backends = ("mlx", "torch"),
    hashed: bool = True,
    description: str = "",
    deprecated: bool = False,
    tier: str = TIER_ADVANCED,
    **kwargs: Any,
) -> Any:
    if tier not in TIERS:
        raise ValueError(f"unknown spec tier {tier!r}; choose from {', '.join(TIERS)}")
    extra: dict[str, Any] = {"x-backends": list(backends), "x-hashed": hashed, "x-tier": tier}
    if deprecated:
        extra["deprecated"] = True
    return Field(
        default,
        description=description or None,
        json_schema_extra=extra,
        **kwargs,
    )


class SpecModel(BaseModel):
    """Strict typed spec block with read-only Mapping compatibility during migration."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)

    def __getitem__(self, key: str) -> Any:
        try:
            val = getattr(self, key)
        except AttributeError as e:
            raise KeyError(key) from e
        if val is None and key not in self.model_fields_set:
            raise KeyError(key)
        return val

    def get(self, key: str, default: Any = None) -> Any:
        if key in self.model_fields_set:
            return getattr(self, key)
        val = getattr(self, key, None)
        return default if val is None else val

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self.model_fields_set)

    def keys(self) -> list[str]:
        return [k for k in type(self).model_fields if k in self.model_fields_set]

    def items(self) -> list[tuple[str, Any]]:
        return [(k, getattr(self, k)) for k in self.keys()]

    def values(self) -> list[Any]:
        return [getattr(self, k) for k in self.keys()]

    def __iter__(self) -> Iterator[str]:  # type: ignore[override]
        return iter(self.keys())

    def to_raw_dict(self) -> dict[str, Any]:
        """Exact unset-preserving dump matching original JSON/YAML keys and int/float types."""
        return self.model_dump(mode="python", exclude_unset=True, by_alias=True)


# ---------------------------------------------------------------- Envelope / Metadata Sub-Models


class FitoutRef(SpecModel):
    key: str = spec_field(..., min_length=1)
    variation: str | None = spec_field(None)


class CharteredRef(SpecModel):
    """Charter attribution: Model (ship class) -> Base (A/B) -> Arm / Hull Experiment on the current charter version."""

    size: str = spec_field(..., min_length=1)
    version: StrictInt | str = spec_field(...)
    arm: str = spec_field(..., min_length=1)
    seed: StrictInt = spec_field(...)
    # A stage launch carries its stage ordinal and the content-addressed launch id from
    # fleet.create_launch_row.  Older chartered specs do not set these; their run ids stay
    # exactly what they were.
    stage: StrictInt | None = spec_field(None, ge=1)
    variant: str | None = spec_field(None)
    launch_id: str | None = spec_field(None, min_length=1)
    model: Literal["ned-kelly", "ostrom", "hargrave", "fred-emery"] | str | None = spec_field(
        None,
        description="Canonical ship class / model name (e.g. 'ned-kelly', 'ostrom', 'fred-emery'; legacy alias 'hargrave' accepted).",
    )
    base: str | None = spec_field(
        None,
        description="Foundation base target (e.g. 'base-a', 'base-b').",
    )
    kind: Literal["base", "hull_experiment", "fitout", "experiment", "rigged"] | None = spec_field(
        None,
        description="Arm role: 'hull_experiment' races challenger hulls on the current charter without bumping version.",
    )
    note: str | None = spec_field(None)


class ProfileSpec(SpecModel):
    after: StrictInt | None = spec_field(None, ge=0)
    steps: StrictInt | None = spec_field(None, ge=1)
    trace: StrictBool | None = spec_field(None)


class ExecutionSpec(SpecModel):
    """Non-hashed hardware & kernel execution policy (auto-tuned without altering `run_id`)."""

    kernels: Literal["auto", "strict_eager"] | list[str] = spec_field(
        "auto",
        hashed=False,
        description="Kernel selection policy: 'auto' negotiates fastest verified kernels, 'strict_eager' uses pure PyTorch, or explicit list.",
    )
    dist_strategy: Literal["auto", "ddp", "zero1"] = spec_field(
        "auto",
        backends=("torch",),
        hashed=False,
        description="Distributed training strategy ('auto' selects zero1 when world_size > 1).",
    )
    grad_comm_dtype: Literal["bf16", "fp32"] = spec_field(
        "bf16",
        backends=("torch",),
        hashed=False,
        description="Wire dtype for gradient all-reduce between GPUs.",
    )
    sync_every: StrictInt = spec_field(
        16,
        ge=1,
        backends=("torch",),
        hashed=False,
        description="Read scalar metrics from GPU every N steps to avoid host sync stalls.",
    )
    ema_device: Literal["auto", "cpu", "gpu"] = spec_field(
        "auto",
        backends=("torch",),
        hashed=False,
        description="Device for EMA shadow weights ('auto' offloads to pinned CPU when params >= 30M).",
    )
    defer_generative_evals: StrictBool = spec_field(
        True,
        hashed=False,
        description="Defer slow generative evaluations off-box while keeping fast tensor-loss readings on-box.",
    )
    tensor_core_align: Literal[16, 64, 128] | None = spec_field(
        None,
        hashed=False,
        description="Optional Tensor Core width alignment multiple (16, 64, or 128) enforced at render/quote time.",
    )
    compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] = spec_field(
        "default",
        backends=("torch",),
        hashed=False,
        description="torch.compile mode for forward/step graphs.",
    )
    compile_step: StrictBool = spec_field(
        False,
        backends=("torch",),
        hashed=False,
        description="Compile the full forward + loss step graph (including MTP/aux losses when no Python schedules run).",
    )
    cuda_graphs: Literal["off", "auto", "step"] = spec_field(
        "off",
        backends=("torch",),
        hashed=False,
        description="Static micro-step CUDA graph capture mode ('off', 'auto', or 'step').",
    )
    fused_optimizer: Literal["auto", "triton", "foreach", "eager"] = spec_field(
        "auto",
        backends=("torch",),
        hashed=False,
        description="Optimizer kernel backend ('auto', 'triton', 'foreach', or 'eager').",
    )
    muon_ortho: Literal["ns5", "polar_express"] = spec_field(
        "ns5",
        backends=("torch",),
        hashed=False,
        description="Muon orthogonalization schedule ('ns5' or 'polar_express').",
    )
    fused_projections: StrictBool = spec_field(
        False,
        backends=("torch",),
        hashed=False,
        description="Fuse parallel bias-free linear projections (gate/up, q/k/v, DeltaNet in-projections) without changing state_dict().",
    )
    grad_buffer: Literal["auto", "flat", "dict"] = spec_field(
        "auto",
        backends=("torch",),
        hashed=False,
        description="Gradient accumulation storage ('auto', 'flat' contiguous FP32 FlatGradBuffer, or 'dict').",
    )
    selective_ckpt: Literal["off", "ffn_only", "cheap_ops", "full"] = spec_field(
        "off",
        backends=("torch",),
        hashed=False,
        description="Activation checkpointing mode ('off', 'ffn_only' FFN-only recompute, 'cheap_ops' selective recompute, or 'full').",
    )
    grad_overlap: Literal["auto", "on", "off"] = spec_field(
        "auto",
        backends=("torch",),
        hashed=False,
        description="Overlap bucketed gradient all-reduce with backward ('auto', 'on', or 'off').",
    )
    fp8_backend: Literal["auto", "torchao", "transformer_engine"] = spec_field(
        "auto",
        backends=("torch",),
        hashed=False,
        description="FP8/NVFP4 linear training backend ('auto', 'torchao', or 'transformer_engine').",
    )


class DepartureSpec(SpecModel):
    field: str | None = spec_field(None)
    why: str | None = spec_field(None)
    value: Any = spec_field(None)
    from_value: Any = spec_field(None, alias="from")
    to_value: Any = spec_field(None, alias="to")


# ---------------------------------------------------------------- Data & Tokeniser Sub-Models


class StageSpec(SpecModel):
    name: str | None = spec_field(None)
    recipe: str | None = spec_field(None)
    passes: Number | None = spec_field(None)
    selection: str | None = spec_field(None)
    mix: Any = spec_field(None)
    include_unknown_for: Any = spec_field(None)
    megashards: str | None = spec_field(None)
    megashards_prefix: str | None = spec_field(None)


class DataSpec(SpecModel):
    recipe: str | None = spec_field(
        None,
        deprecated=True,
        description="Deprecated legacy CSV list path; runs now tag library.documents directly in fleet.run_documents.",
    )
    passes: Number | None = spec_field(None)
    order: str | None = spec_field(None)
    turns: str | None = spec_field(None)
    refuse: list[str] | None = spec_field(None)
    clean: str | None = spec_field(None)
    opt_in: str | list[str] | None = spec_field(None, deprecated=True)
    first: str | None = spec_field(None)
    first_repeats: StrictInt | None = spec_field(None)
    stages: list[StageSpec] | None = spec_field(None)
    mix: StrictBool | str | dict[str, Any] | None = spec_field(None)
    megashards: str | None = spec_field(None)
    megashards_prefix: str | None = spec_field(None)
    train_on: str | None = spec_field(None)
    # Explicit document IDs from library.documents tagged onto fleet.run_documents.
    document_ids: list[str] | None = spec_field(
        None,
        tier=TIER_INTERMEDIATE,
        description="Explicit library.documents IDs included in this run (tagged directly on fleet.run_documents).",
    )
    # The five-wing diet, as weights that sum to 1 (2 December). A Beginner moves five sliders; this is where the
    # choice is recorded and hashed, so two diets are two runs.
    shares: dict[str, float] | None = spec_field(None, tier=TIER_BEGINNER)
    # Beginner licence intent ('commercial' vs 'research'): hashed so commercial-clean vs full-research diets stay distinct.
    licence: Literal["commercial", "research"] | None = spec_field(None, tier=TIER_BEGINNER)
    # Industry vertical focus packs selected on the Bench (multiselect; hashed when non-empty).
    verticals: list[Literal["robotics", "agriculture", "mining", "health", "other"]] | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="Industry vertical focus packs selected on the Bench.",
    )
    other_vertical: str | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        hashed=False,
        description="Optional custom domain note when 'other' is selected on the Bench.",
    )
    # Logged-in user or community-shared HF shard pipeline pack IDs (`public.content_pipelines`).
    user_packs: list[str] | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="User-created or shared content pipeline pack IDs included in this run.",
    )
    # Continuous Simple Scratch planner fields (15 December 2026): target token budget, capability purposes,
    # domain tags, and per-bookcase Postgres Library allocation plan.
    target_tokens: StrictInt | None = spec_field(
        None,
        ge=1,
        tier=TIER_BEGINNER,
        description="Total pretraining token budget chosen for this run.",
    )
    purposes: list[str] | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="Selected capability purpose keys guiding Library mix weights.",
    )
    domain_tags: list[str] | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="Optional domain tags mapped onto canonical Postgres Library bookcases.",
    )
    library_plan: dict[str, Any] | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="Resolved Wing -> Room -> Bookcase allocation plan (tokens, passes, sampling fractions).",
    )
    tool_calling: StrictBool | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="Whether to train structured tool-calling traces and declare tool-calling control tokens.",
    )
    reasoning: StrictBool | None = spec_field(
        None,
        tier=TIER_BEGINNER,
        description="Whether to train explicit chain-of-thought reasoning traces and declare reasoning control tokens.",
    )


class TokeniserSpec(SpecModel):
    model_config = ConfigDict(extra="allow", frozen=False, populate_by_name=True)

    kind: str | None = spec_field(None, tier=TIER_INTERMEDIATE)
    vocab: StrictInt | None = spec_field(None, ge=1, tier=TIER_INTERMEDIATE)
    byte_fallback: StrictBool | None = spec_field(None, tier=TIER_INTERMEDIATE)
    train_on: str | None = spec_field(None)
    symbols: list[str] | None = spec_field(None)
    split_digits: StrictBool | None = spec_field(None, tier=TIER_INTERMEDIATE)
    id: str | None = spec_field(None, tier=TIER_INTERMEDIATE)
    model: str | None = spec_field(None)
    official: str | None = spec_field(None, tier=TIER_INTERMEDIATE)


class CorpusSpec(SpecModel):
    model_config = ConfigDict(extra="allow", frozen=False, populate_by_name=True)

    grouping: str | None = spec_field(None)
    key: str | None = spec_field(None)
    language: str | None = spec_field(None)
    makeup: str | None = spec_field(None)
    nation: str | None = spec_field(None)


# ---------------------------------------------------------------- Model Sub-Models


class StretchSpec(SpecModel):
    to: StrictInt = spec_field(..., ge=1)
    at: Number = spec_field(...)
    rope_base: Number | None = spec_field(None)
    yarn_factor: Number | None = spec_field(None)


class MambaSpec(SpecModel):
    model_config = ConfigDict(extra="allow", frozen=False, populate_by_name=True)

    heads: StrictInt | None = spec_field(None)
    d_state: StrictInt | None = spec_field(None)
    d_conv: StrictInt | None = spec_field(None)
    expand: Number | None = spec_field(None)
    chunk: StrictInt | None = spec_field(None)


class DeltaNetSpec(SpecModel):
    model_config = ConfigDict(extra="allow", frozen=False, populate_by_name=True)

    heads: StrictInt | None = spec_field(None)
    head_dim: StrictInt | None = spec_field(None)
    d_conv: StrictInt | None = spec_field(None)
    chunk: StrictInt | None = spec_field(None)
    allow_neg_eigval: StrictBool | None = spec_field(None)


class VisionEncoderSpec(SpecModel):
    """Optional vision encoder & multimodal projector grafted onto a sovereign Nothing Up hull."""

    encoder: str = spec_field(
        "google/siglip2-base-patch16-224",
        min_length=1,
        tier=TIER_INTERMEDIATE,
        description="Permissive pretrained vision encoder ID (e.g. SigLIP-2) or 'patch_embed' for native early fusion.",
    )
    hidden_size: StrictInt = spec_field(768, ge=64, tier=TIER_INTERMEDIATE)
    patch_size: StrictInt = spec_field(16, ge=4, tier=TIER_INTERMEDIATE)
    image_size: StrictInt = spec_field(224, ge=32, tier=TIER_INTERMEDIATE)
    projector: Literal["mlp2x_gelu", "mlp2x_swiglu", "linear", "perceiver"] = spec_field(
        "mlp2x_gelu",
        tier=TIER_INTERMEDIATE,
        description="Connector architecture projecting vision features into the hull's embedding width.",
    )
    freeze_encoder: StrictBool = spec_field(True, tier=TIER_INTERMEDIATE)
    sentinel_token: str = spec_field("<image>", min_length=1, tier=TIER_ADVANCED)


class AudioEncoderSpec(SpecModel):
    """Optional audio encoder & projector (or discrete codec) grafted onto a sovereign Nothing Up hull."""

    encoder: str = spec_field(
        "openai/whisper-small",
        min_length=1,
        tier=TIER_INTERMEDIATE,
        description="Permissive audio encoder ID or discrete neural audio codec (e.g. 'mimi-8cb').",
    )
    hidden_size: StrictInt = spec_field(768, ge=64, tier=TIER_INTERMEDIATE)
    sample_rate: StrictInt = spec_field(16000, ge=8000, le=48000, tier=TIER_INTERMEDIATE)
    projector: Literal["mlp2x_gelu", "linear", "discrete_codec"] = spec_field(
        "mlp2x_gelu",
        tier=TIER_INTERMEDIATE,
    )
    freeze_encoder: StrictBool = spec_field(True, tier=TIER_INTERMEDIATE)
    sentinel_token: str = spec_field("<audio>", min_length=1, tier=TIER_ADVANCED)


class ModelSpec(SpecModel):
    family: str | None = spec_field(None)
    preset: str | None = spec_field(None)
    layers: StrictInt | None = spec_field(None, ge=1)
    width: StrictInt | None = spec_field(None, ge=1)
    heads: StrictInt | None = spec_field(None, ge=1)
    kv_heads: StrictInt | None = spec_field(None, ge=0)
    head_dim: StrictInt | None = spec_field(None, ge=1)
    context: StrictInt | None = spec_field(None, ge=1)
    embed_dim: StrictInt | None = spec_field(None, ge=1)
    embeddings: str | None = spec_field(None)
    ffn_ratio: Number | None = spec_field(None)
    positions: Literal["learned", "rope", "nope", "alibi", "path"] | None = spec_field(None)
    mixer: str | None = spec_field(None)
    feed_forward: str | None = spec_field(None)
    norm: str | None = spec_field(None)
    norm_place: str | None = spec_field(None)
    qk_norm: StrictBool | None = spec_field(None)
    attn_gate: str | StrictBool | None = spec_field(None)
    attn_forget_gate: StrictBool | None = spec_field(
        None,
        backends=("torch",),
        description="FoX forgetting-gate log decay on attention layers",
    )
    attn_forget_bias: StrictBool | dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="Multi-scale FoX forgetting-gate logit bias: true or {min_half_life?, max_half_life?}",
    )
    attn_res: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="block attention residuals: {block: layers in a block, per_stream?, express_lane?}",
    )
    engram: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="DeepSeek Engram O(1) hashed N-gram memory: {layers, table_size, ngram_orders?, num_heads?, embed_dim?, conv_kernel?}",
    )
    mor: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="Mixture-of-Recursions looped core: {prelude, core, coda, max_loops, router?, capacity?, ponder_weight?, input_inject?}",
    )
    deltaproduct: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="Rank-n_h Gated DeltaProduct settings: {heads?, head_dim?, n_householder?, d_conv?, allow_neg_eigval?}",
    )
    titans: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="Titans neural fast-weight memory settings: {heads?, head_dim?, mem_hidden?, d_conv?, chunk_size?}",
    )
    diff_attn: StrictBool | None = spec_field(
        None,
        backends=("torch",),
        description="Differential Attention (DiffAttn) on attention layers",
    )
    mhc: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="DeepSeek manifold-constrained hyper-connections: {streams?, sinkhorn_iters?, dynamic?}",
    )
    attn_sink: StrictBool | Number | None = spec_field(
        None, backends=("torch",), description="a learned attention sink a query head: true (from 0) or a start value"
    )
    rope_base: Number | None = spec_field(None)
    loop: StrictInt | None = spec_field(None)
    share: Any = spec_field(None)
    value_residual: StrictBool | None = spec_field(None)
    unet_skips: StrictBool | None = spec_field(None)
    window: StrictInt | None = spec_field(None)
    doc_mask: StrictBool | None = spec_field(None)
    mup: StrictBool | None = spec_field(None)
    mup_base_width: StrictInt | None = spec_field(None)
    mtp: StrictInt | None = spec_field(None)
    backend: str | None = spec_field(None)
    cache_gb: Number | None = spec_field(None)
    core: str | None = spec_field(None)
    core_settings: dict[str, Any] | None = spec_field(None)
    stretch: StretchSpec | None = spec_field(None)
    mamba: MambaSpec | None = spec_field(None)
    deltanet: DeltaNetSpec | None = spec_field(None)
    gdn2: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="Gated DeltaNet-2 settings: {heads?, head_dim?, d_conv?, chunk?, allow_neg_eigval?}",
    )
    log_linear: dict[str, Any] | None = spec_field(
        None,
        backends=("torch",),
        description="Log-Linear GDN settings: {heads?, kv_heads?, head_dim?, d_conv?, max_levels?}",
    )
    layout: list[Any] | None = spec_field(None)
    pattern: Any = spec_field(None)
    ffn_layout: Any = spec_field(None)
    moe: dict[str, Any] | None = spec_field(None)
    mla: dict[str, Any] | None = spec_field(
        None, backends=("torch",), description="multi-head latent attention's sizes: {kv_rank?, q_rank?, rope_dim?}"
    )
    sparse_attn: dict[str, Any] | None = spec_field(
        None, backends=("torch",),
        description="sparse attention: {top_k, kind?: token|block, index_heads?, index_dim?, block?, kl_weight?}",
    )
    vision: VisionEncoderSpec | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_INTERMEDIATE,
        description="Optional vision encoder + projector grafted onto this hull for multimodal training.",
    )
    audio: AudioEncoderSpec | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_INTERMEDIATE,
        description="Optional audio encoder + projector (or discrete codec) attached to this hull.",
    )

    @model_validator(mode="after")
    def _validate_model_cross_fields(self) -> ModelSpec:
        if self.stretch is not None:
            if self.positions is not None and self.positions != "rope":
                raise ValueError("model.stretch requires model.positions == 'rope'")
            if self.context is not None and self.stretch.to <= self.context:
                raise ValueError(f"model.stretch.to ({self.stretch.to}) must be > model.context ({self.context})")
        return self


# ---------------------------------------------------------------- Optimiser Sub-Models


class MuonSpec(SpecModel):
    lr: Number | None = spec_field(None)
    momentum: Number | None = spec_field(None)
    weight_decay: Number | None = spec_field(None)
    decoupled_wd: StrictBool | None = spec_field(None)
    rms_match: StrictBool | None = spec_field(None)
    normuon: StrictBool | None = spec_field(None)
    normuon_beta2: Number | None = spec_field(None, gt=0.0, lt=1.0)
    cautious_wd: StrictBool | None = spec_field(None)
    qk_clip_tau: Number | None = spec_field(None, gt=0.0)

    @model_validator(mode="after")
    def _warn_muon_wd(self) -> MuonSpec:
        if self.rms_match and self.decoupled_wd and self.lr is not None and self.weight_decay is not None:
            if float(self.lr) * float(self.weight_decay) > 5e-4:
                warnings.warn(
                    f"optim.muon: lr * weight_decay = {float(self.lr) * float(self.weight_decay):.2e} > 5e-4 "
                    "with rms_match=True and decoupled_wd=True",
                    stacklevel=2,
                )
        return self


class QATSpec(SpecModel):
    bits: StrictInt | None = spec_field(None)
    group_size: StrictInt | None = spec_field(None)
    start_frac: Number | None = spec_field(None)
    scheme: str | None = spec_field(None)
    embeddings: StrictBool | None = spec_field(None)


class EMASpec(SpecModel):
    decay: Number | None = spec_field(None)
    start_frac: Number | None = spec_field(None)
    every_steps: StrictInt | None = spec_field(None)
    device: Literal["gpu", "cpu"] | None = spec_field(None)


class DistillTopKSpec(SpecModel):
    path: str | None = spec_field(None)
    alpha: Number | None = spec_field(None)
    temperature: Number | None = spec_field(None)
    kl_mode: Literal["forward", "reverse", "jsd"] | None = spec_field(None)
    jsd_beta: Number | None = spec_field(None, gt=0.0, lt=1.0)
    confidence_gate: Literal["none", "teacher_beats_student", "soft_target_prob"] = spec_field("none")
    base_replay_kd_mode: Literal["kd", "ce_only"] | None = spec_field(None)
    watchdog_kd_mode: Literal["kd", "ce_only"] | None = spec_field(None)
    voice_kd_mode: Literal["kd", "ce_only"] | None = spec_field(None)
    selective_kd_mode: Literal["all", "reasoning_pillar_only"] | None = spec_field(None)
    kd_skip_markers: list[str] | None = spec_field(None)
    remap_im_end_to_student_end: StrictBool | None = spec_field(
        None,
        description="Remap teacher `<|im_end|>` top-K probability mass onto student single-token `<end>`.",
    )
    teacher_im_end_id: StrictInt | None = spec_field(
        None,
        ge=1,
        description="Override teacher `<|im_end|>` token ID for stop-token remapping (default 100265).",
    )


class DistillOnlineSpec(SpecModel):
    teacher_model: str = spec_field(..., min_length=1)
    k: StrictInt = spec_field(64, ge=4, le=256)
    alpha: Number = spec_field(0.5, ge=0.0, le=1.0)
    alpha_end: Number | None = spec_field(None, ge=0.0, le=1.0)
    anneal_end_frac: Number = spec_field(1.0, gt=0.0, le=1.0)
    temperature: Number = spec_field(1.0, gt=0.0)
    kl_mode: Literal["forward", "reverse", "jsd"] = spec_field("jsd")
    jsd_beta: Number = spec_field(0.5, gt=0.0, lt=1.0)
    confidence_gate: Literal["none", "teacher_beats_student", "soft_target_prob"] = spec_field("none")
    teacher_vocab: StrictInt | None = spec_field(None, ge=1)
    attn_implementation: str | None = spec_field(None)
    use_compile: StrictBool = spec_field(False)
    dtype: Literal["bf16", "fp16", "fp32"] = spec_field("bf16")
    chunk_tokens: StrictInt | None = spec_field(None, ge=256)
    base_replay_kd_mode: Literal["kd", "ce_only"] | None = spec_field(None)
    watchdog_kd_mode: Literal["kd", "ce_only"] | None = spec_field(None)
    voice_kd_mode: Literal["kd", "ce_only"] | None = spec_field(None)
    selective_kd_mode: Literal["all", "reasoning_pillar_only"] | None = spec_field(None)
    kd_skip_markers: list[str] | None = spec_field(None)
    remap_im_end_to_student_end: StrictBool | None = spec_field(
        None,
        description="Remap teacher `<|im_end|>` top-K probability mass onto student single-token `<end>`.",
    )
    teacher_im_end_id: StrictInt | None = spec_field(
        None,
        ge=1,
        description="Override teacher `<|im_end|>` token ID for stop-token remapping (default 100265).",
    )


class TeacherSpec(SpecModel):
    run: str | None = spec_field(None)
    alpha: Number | None = spec_field(None)
    temperature: Number | None = spec_field(None)


class CopyWeightSpec(SpecModel):
    alpha: Number | None = spec_field(None)
    kind: str | None = spec_field(None)


class AlignPairSpec(SpecModel):
    layer: StrictInt | None = spec_field(None)
    head: StrictInt | None = spec_field(None)
    teacher: Any = spec_field(None)


class AlignAdaptSpec(SpecModel):
    method: str | None = spec_field(None, backends=("torch",))
    metric: str | None = spec_field(None, backends=("torch",))
    lower: StrictBool | Number | None = spec_field(None, backends=("torch",))
    tolerance: Number | None = spec_field(None, backends=("torch",))
    rise: Number | None = spec_field(None, backends=("torch",))
    back: Number | None = spec_field(None, backends=("torch",))
    keep: Number | None = spec_field(None, backends=("torch",))
    windows: StrictInt | None = spec_field(None, backends=("torch",))
    every: StrictInt | None = spec_field(None, backends=("torch",))
    alpha: Number | None = spec_field(None, backends=("torch",))
    max_weight: Number | None = spec_field(None, backends=("torch",))
    ratio: Number | None = spec_field(None, backends=("torch",))
    lr: Number | None = spec_field(None, backends=("torch",))


class AlignAdaptiveSpec(SpecModel):
    every: StrictInt | None = spec_field(None, backends=("mlx",))
    heads: Any = spec_field(None, backends=("mlx",))
    pool: Any = spec_field(None, backends=("mlx",))


class AlignSpec(SpecModel):
    maps: str | None = spec_field(None)
    weight: Number | None = spec_field(None)
    hold: Number | None = spec_field(None)
    fade: Number | None = spec_field(None)
    floor: Number | None = spec_field(None)
    release: Number | None = spec_field(None)
    windows: StrictInt | None = spec_field(None)
    pairs: list[AlignPairSpec] | None = spec_field(None)
    adapt: AlignAdaptSpec | None = spec_field(None, backends=("torch",))
    adaptive: AlignAdaptiveSpec | StrictBool | None = spec_field(None, backends=("mlx",))


class ScaffoldHeadSpec(SpecModel):
    card: str | None = spec_field(None)
    fade: Number | None = spec_field(None)
    floor: Number | None = spec_field(None)
    from_: Any = spec_field(None, alias="from")
    head: StrictInt | None = spec_field(None)
    hold: Number | None = spec_field(None)
    layer: StrictInt | None = spec_field(None)
    release: Number | None = spec_field(None)
    teacher_head: StrictInt | None = spec_field(None)
    teacher_layer: StrictInt | None = spec_field(None)


class ScaffoldProbeSpec(SpecModel):
    at: Number | None = spec_field(None)
    steps: StrictInt | None = spec_field(None)
    to: Any = spec_field(None)


class ScaffoldSampleSpec(SpecModel):
    length: StrictInt | None = spec_field(None)
    windows: StrictInt | None = spec_field(None)


class ScaffoldRiddleItemSpec(SpecModel):
    from_: Any = spec_field(None, alias="from")
    head: StrictInt | None = spec_field(None)
    item_count: StrictInt | None = spec_field(None, alias="items")
    kinds: list[str] | str | None = spec_field(None)
    layer: StrictInt | None = spec_field(None)
    pool: Any = spec_field(None)
    seed: StrictInt | None = spec_field(None, tier=TIER_INTERMEDIATE)
    weight: Number | None = spec_field(None)


class ScaffoldRiddlesSpec(SpecModel):
    bridge: ScaffoldRiddleItemSpec | None = spec_field(None)
    comparator: ScaffoldRiddleItemSpec | None = spec_field(None)


class ScaffoldSpec(SpecModel):
    fade: Number | None = spec_field(None)
    floor: Number | None = spec_field(None)
    heads: list[ScaffoldHeadSpec] | None = spec_field(None)
    hold: Number | None = spec_field(None)
    probes: list[ScaffoldProbeSpec] | None = spec_field(None)
    release: Number | None = spec_field(None)
    riddles: ScaffoldRiddlesSpec | None = spec_field(None)
    sample: ScaffoldSampleSpec | None = spec_field(None)
    weight: Number | None = spec_field(None)


class DecisionSlotSpec(SpecModel):
    """Ordinal/categorical structured decision slot (e.g. `<rate>` -> `<G>..<RC>` with EMD loss)."""

    trigger_token: str = spec_field(..., min_length=1)
    classes: list[str] = spec_field(..., min_length=2)
    ordered: StrictBool = spec_field(True)
    emd_weight: Number = spec_field(0.25, ge=0.0)
    label_smoothing: Number = spec_field(0.02, ge=0.0, lt=1.0)
    class_weights: list[Number] | None = spec_field(None)


class DecisionLossSpec(SpecModel):
    """Generalized StructuredDecisionLoss plugin configuration (`optim.decision_loss`)."""

    slots: list[DecisionSlotSpec] = spec_field(..., min_length=1)
    weight: Number = spec_field(1.0, ge=0.0)


class OptimSpec(SpecModel):
    name: Literal["adamw", "adamw+muon", "muon"] | None = spec_field(None)
    lr: Number | None = spec_field(None)
    betas: list[Number] | None = spec_field(None)
    weight_decay: Number | None = spec_field(None)
    warmup_steps: StrictInt | None = spec_field(None)
    schedule: Literal["cosine", "wsd", "wsd-slope", "constant", "linear"] | None = spec_field(None)
    cooldown: Number | None = spec_field(None)
    min_lr_ratio: Number | None = spec_field(None)
    batch_tokens: StrictInt | None = spec_field(None)
    micro_batch: StrictInt | None = spec_field(None)
    grad_clip: Number | None = spec_field(None)
    grad_checkpoint: StrictBool | None = spec_field(None)
    loss_mask: Literal["assistant"] | None = spec_field(None)
    precision: Literal["bf16", "fp32"] | None = spec_field(None)
    z_loss: Number | None = spec_field(None)
    mtp_weight: Number | None = spec_field(None)
    mtp_token_frac: Number | None = spec_field(
        None,
        gt=0.0,
        le=1.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Deterministic strided fraction of sequence positions evaluated by MTP loss (e.g. 0.25 for 4x cheaper MTP).",
    )
    fp8: StrictBool | Literal["auto", "rowwise", "tensorwise", "rowwise_with_gw_hp", "mxfp8", "nvfp4"] | None = spec_field(None)
    zero1: StrictBool | None = spec_field(None, backends=("torch",))
    deltanet_decay_lr_scale: Number | None = spec_field(
        None,
        gt=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="LR multiplier applied to DeltaNet/SSM decay parameters (*.A_log, *.dt_bias).",
    )
    mhc_routing_lr_scale: Number | None = spec_field(
        None,
        gt=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="LR multiplier applied to DeepSeek mHC Sinkhorn routing parameters (*.mhc1.*, *.mhc2.*).",
    )
    muon: MuonSpec | None = spec_field(None)
    qat: QATSpec | StrictBool | None = spec_field(None)
    ema: EMASpec | Number | None = spec_field(None)
    distill_topk: DistillTopKSpec | None = spec_field(None)
    distill_online: DistillOnlineSpec | None = spec_field(None, backends=("torch",))
    teacher: TeacherSpec | None = spec_field(None)
    copy_weight: CopyWeightSpec | None = spec_field(None)
    align: AlignSpec | None = spec_field(None)
    scaffold: ScaffoldSpec | None = spec_field(None)
    decision_loss: DecisionLossSpec | None = spec_field(None)

    @model_validator(mode="after")
    def _validate_muon(self, info: ValidationInfo) -> OptimSpec:
        """An optimiser named Muon must carry the whole block, and AdamW must not carry one.

        The validation context's ``allow_legacy_muon`` is only used by the loader for an
        already-sailed run id: those specs must remain loadable enough to resume, but can never
        be launched as a new run. New specs always take this strict path.
        """
        allow_legacy = bool((info.context or {}).get("allow_legacy_muon"))
        wants_muon = self.name in MUON_NAMES
        if wants_muon:
            missing = [
                key
                for key in MUON_REQUIRED
                if self.muon is None or getattr(self.muon, key) is None
            ]
            if missing and not allow_legacy:
                raise ValueError(
                    f"optim.name={self.name!r} needs optim.muon with "
                    f"{', '.join(MUON_REQUIRED)}; missing: {', '.join(missing)}"
                )
        elif self.muon is not None and not allow_legacy:
            raise ValueError(
                "optim.muon is set but optim.name is not a Muon optimiser "
                f"(got {self.name!r}); use optim.name='adamw+muon'"
            )
        return self


# ---------------------------------------------------------------- Eval, Checkpoint & Aux Sub-Models


class LightEvalSpec(SpecModel):
    evaluators: list[str] | None = spec_field(None)
    every_steps: StrictInt | None = spec_field(None)
    options: dict[str, Any] | None = spec_field(None)


class EvalSpec(SpecModel):
    sets: list[str] | None = spec_field(None)
    every_steps: StrictInt | None = spec_field(None)
    evaluators: list[str] | None = spec_field(None)
    light: LightEvalSpec | None = spec_field(None)
    options: dict[str, Any] | None = spec_field(None)
    offline: list[str] | StrictBool | None = spec_field(None)
    targets: dict[str, Any] | None = spec_field(None)


class CheckpointSpec(SpecModel):
    every_steps: StrictInt | None = spec_field(None)
    # a checkpoint is also due when this many minutes of wall time have passed since the last (16 December, audit
    # finding 8): the work a preemption loses depends on the clock, not on how many steps a card makes in it
    every_minutes: StrictInt | None = spec_field(None)
    keep_last: StrictInt | None = spec_field(None)
    keep_every: StrictInt | None = spec_field(None)
    # the newest N committed checkpoints stay in the bucket (plus every plateau, phase boundary and `keep_every`
    # step); older ones are deleted after each commit. Unset (the default): nothing is ever deleted from the bucket
    cloud_keep_last: StrictInt | None = spec_field(None)
    save_plateau: StrictBool | None = spec_field(None)


class MilestoneSpec(SpecModel):
    at: Number | None = spec_field(None)
    step: StrictInt | None = spec_field(None)
    metric: str | None = spec_field(None)
    at_least: Number | None = spec_field(None)
    at_most: Number | None = spec_field(None)
    if_missed: str | None = spec_field(None)
    why: str | None = spec_field(None)


class SeededFromSpec(SpecModel):
    run: str | None = spec_field(None)
    step: StrictInt | None = spec_field(None)
    mode: str | None = spec_field(None)
    lr_scale: Number | None = spec_field(None)
    use_ema: StrictBool | None = spec_field(None)
    inherit_optimizer: StrictBool | None = spec_field(None)


class TransplantSpec(SpecModel):
    from_run: str | None = spec_field(None)
    star: str | None = spec_field(None)
    pos: StrictBool | None = spec_field(None)
    tok: StrictBool | None = spec_field(None)
    below: StrictBool | None = spec_field(None)
    ln: StrictBool | None = spec_field(None)


class LedgerSpec(SpecModel):
    flush_every: StrictInt | None = spec_field(None)


class ThinkingSpec(SpecModel):
    open: str | None = spec_field(None)
    close: str | None = spec_field(None)
    share: Number | None = spec_field(None)


class ToolsSpec(SpecModel):
    set: list[str] | str | None = spec_field(None)
    about: str | None = spec_field(None)


class PhaseSpec(SpecModel):
    """Composable training curriculum phase (Pretrain -> Mid-Train -> Long-Context / DroPE)."""

    name: str = spec_field(..., min_length=1)
    until_frac: Number | None = spec_field(None, gt=0.0, le=1.0)
    until_tokens: StrictInt | None = spec_field(None, ge=1)
    save_checkpoint: StrictBool = spec_field(True)
    context: StrictInt | None = spec_field(None, ge=1)
    positions: Literal["learned", "rope", "nope", "alibi", "path"] | None = spec_field(None)
    rope_base: Number | None = spec_field(None)
    yarn_factor: Number | None = spec_field(None)
    batch_tokens: StrictInt | None = spec_field(None, ge=1)
    micro_batch: StrictInt | None = spec_field(None, ge=1)
    schedule: Literal["wsd-slope", "wsd", "cosine", "linear", "constant"] | None = spec_field(None)
    lr_scale: list[Number] | Number | None = spec_field(None)
    mtp_weight: Number | None = spec_field(None, ge=0.0)
    mtp_token_frac: Number | None = spec_field(
        None,
        gt=0.0,
        le=1.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Deterministic strided fraction of sequence positions evaluated by MTP loss (e.g. 0.25 for 4x cheaper MTP).",
    )
    fp8: StrictBool | Literal["auto", "rowwise", "tensorwise", "rowwise_with_gw_hp", "mxfp8", "nvfp4"] | None = spec_field(None)
    qat: QATSpec | StrictBool | None = spec_field(None)
    loss_mask: Literal["assistant", "none"] | None = spec_field(None)
    mix_weights: dict[str, Number] | None = spec_field(None)
    min_span_tokens: StrictInt | None = spec_field(None, ge=1)
    max_span_tokens: StrictInt | None = spec_field(None, ge=1)
    short_replay_frac: Number | None = spec_field(None, ge=0.0, le=1.0)
    atomic_pack: StrictBool | None = spec_field(None)
    # (3 December, step 8 of the CUDA plan) sparse attention's phase: warm trains the scorer alone on full attention
    sparse: Literal["off", "warm", "on"] | None = spec_field(None, backends=("torch",))
    # Multimodal two-stage grafting switches (Stage 1: freeze_backbone=True, train_projectors=True; Stage 2: joint SFT)
    freeze_backbone: StrictBool | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_INTERMEDIATE,
        description="Freeze text hull weights during this phase (e.g. Stage 1 multimodal projector alignment).",
    )
    train_projectors: StrictBool | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_INTERMEDIATE,
        description="Enable gradient updates on multimodal vision/audio projectors during this phase.",
    )
    ffn_deadzone_tau: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        description="Optional Cammarata cooldown FFN deadzone threshold (0.0 disables).",
    )
    ffn_deadzone_mode: Literal["soft", "hard_ste"] | None = spec_field(
        None,
        backends=("torch",),
        description="FFN deadzone mode: 'soft' or 'hard_ste'.",
    )

    @model_validator(mode="after")
    def _validate_span_bounds(self) -> PhaseSpec:
        if (
            self.min_span_tokens is not None
            and self.max_span_tokens is not None
            and self.min_span_tokens > self.max_span_tokens
        ):
            raise ValueError(
                f"phase {self.name!r}: min_span_tokens ({self.min_span_tokens}) > max_span_tokens ({self.max_span_tokens})"
            )
        return self


class RLSpec(SpecModel):
    """Chartered Rocket-grade RLVR voyage specification (Path B)."""

    mode: Literal["rft", "grpo", "simpo", "rft_then_grpo"] = spec_field("grpo")
    placement: Literal["auto", "colocated", "disaggregated"] = spec_field("auto", hashed=False)
    steps: StrictInt = spec_field(600, ge=1)
    rft_warmup_steps: StrictInt | None = spec_field(None, ge=0)
    group_size: StrictInt = spec_field(16, ge=1)
    prompts_per_step: StrictInt | None = spec_field(None, ge=1)
    max_turns: StrictInt = spec_field(3, ge=1)
    max_completion_tokens: StrictInt | None = spec_field(None, ge=1)
    ppo_epochs: StrictInt | None = spec_field(None, ge=1)
    temperature: Number | None = spec_field(None, gt=0.0)
    clip_eps: Number = spec_field(0.2, gt=0.0)
    clip_eps_high: Number = spec_field(0.28, gt=0.0)
    kl_beta: Number = spec_field(0.01, ge=0.0)
    simpo_beta: Number | None = spec_field(None, gt=0.0)
    simpo_gamma: Number | None = spec_field(None, ge=0.0)
    sft_alpha: Number | None = spec_field(None, ge=0.0)
    nll_anchor_coef: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Additional CPO/ORPO-style NLL anchor weight on chosen responses in SimPO/DPO.",
    )
    ref_kl_beta: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="When > 0, anchors SimPO/DPO against frozen initial SFT reference weights with DPO beta = ref_kl_beta.",
    )
    loss_mode: Literal["auto", "simpo", "kl_dpo", "apo_zero"] | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Preference loss mode: 'auto' (legacy), 'simpo', 'kl_dpo', or 'apo_zero' (D'Oosterlinck et al. 2025).",
    )
    gspo: StrictBool | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Enable Qwen3 Group Sequence Policy Optimization (sequence-level ratio clipping).",
    )
    dynamic_sampling: StrictBool | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Enable DAPO Dynamic Sampling to re-sample/replace zero-variance prompt groups.",
    )
    dynamic_sampling_max_rounds: StrictInt | None = spec_field(
        None,
        ge=1,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Maximum dynamic sampling rounds per RL step when dynamic_sampling=True.",
    )
    opd_alpha: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="On-Policy Distillation (OPD / Direct-OPD) auxiliary weight (0.0 disables).",
    )
    opd_mode: Literal["reverse_kl", "direct_opd"] | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="On-Policy Distillation objective: 'reverse_kl' (k3) or 'direct_opd'.",
    )
    repeat_call_penalty: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Anti-repeat penalty per duplicate (name, canonical_args) tool call beyond expected multiplicity.",
    )
    extra_call_penalty: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Penalty per unexpected extra tool call in multi-turn tool rewards.",
    )
    extra_key_penalty: Number | None = spec_field(
        None,
        ge=0.0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Penalty per unexpected extra argument key in multi-turn tool rewards.",
    )
    dr_grpo: StrictBool = spec_field(True)
    staleness_max: StrictInt = spec_field(4, ge=0)
    sync_weights_every: StrictInt = spec_field(2, ge=1)
    filter_zero_var: StrictBool = spec_field(True)
    tis_cap: Number = spec_field(4.0, gt=0.0)
    optim_mode: Literal["auto", "dense", "pocket"] | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_INTERMEDIATE,
        description=(
            "Post-training optimizer mode: 'dense' keeps FP32 master weights + uncompressed AdamW; "
            "'pocket' enables PocketRL (arXiv:2611.37942) ActGRA + quantized BF16 rounding remainder; "
            "'auto' selects 'dense' below 1B params and 'pocket' at >= 1B."
        ),
    )
    actgra_rank: StrictInt | None = spec_field(
        None,
        ge=0,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="ActGRA input-activation QR projection rank r (default 128 in pocket mode; 0 disables ActGRA).",
    )
    actgra_refit_every: StrictInt | None = spec_field(
        None,
        ge=1,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Refit ActGRA basis Q via randomized range finder every T optimizer steps (default 8).",
    )
    remainder_bits: Literal[4, 8] | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Sub-ULP BF16 rounding remainder width in pocket mode (default: 8-bit at < 3B, 4-bit at >= 3B).",
    )
    prompts_path: str | None = spec_field(None)
    prompt_source: str | None = spec_field(None)
    prompts_sha256: str | None = spec_field(None, min_length=64)
    max_sequence_tokens: StrictInt | None = spec_field(None, ge=16)
    max_think_tokens: StrictInt | None = spec_field(None, ge=1)
    think_mode: Literal["auto", "never", "adaptive", "concise"] | None = spec_field(
        None,
        backends=("torch",),
        tier=TIER_ADVANCED,
        description="Dynamic <think> routing mode: auto | never | adaptive | concise (None preserves legacy budget check).",
    )
    think_overflow_penalty: Number | None = spec_field(None, ge=0.0, le=1.0, backends=("torch",), tier=TIER_ADVANCED)
    think_loop_penalty: Number | None = spec_field(None, ge=0.0, le=1.0, backends=("torch",), tier=TIER_ADVANCED)
    unnecessary_think_penalty: Number | None = spec_field(None, ge=0.0, le=0.5, backends=("torch",), tier=TIER_ADVANCED)
    concise_efficiency_bonus: Number | None = spec_field(None, ge=0.0, le=0.25, backends=("torch",), tier=TIER_ADVANCED)
    verifiers: list[str] = spec_field(
        default_factory=lambda: [
            "v8_sandbox",
            "ontology_v2",
            "json_schema_ast",
            "when2call_restraint",
            "au_ratings",
        ]
    )


class TeachSpec(SpecModel):
    """Taught text for this voyage: one open model writes lessons from the founder's seeds, code checks them, a second
    model from another lab grades what code cannot (3 December 2026, the Factory teaching plan).

    The catalogue of teachers and graders is `fleet.teaching_models`; the band, the licence gate and the quote are
    `nothingup.viable.teaching`. Intermediate picks among vetted options; the yard's fields tune the writing itself.
    """

    # -- intermediate: choosing among vetted options
    recipe: Literal[
        "domain_qa_abstain", "tool_calling", "classification_triage", "concise_reasoning", "code_synthesis"
    ] = spec_field(..., tier=TIER_INTERMEDIATE, description="What kind of lesson the teacher writes.")
    licence_posture: Literal["commercial_clean", "commercial_attributed", "non_commercial"] = spec_field(
        ...,
        tier=TIER_INTERMEDIATE,
        description="The loosest licence the founder will accept; any ingredient stricter than this refuses the spec.",
    )
    seed_refs: list[str] = spec_field(
        ...,
        min_length=1,
        tier=TIER_INTERMEDIATE,
        description="Library list paths (lists/...) or uploaded seed packs (seed:<owner>/<pack_id>) the lessons stand on.",
    )
    teacher: str = spec_field(..., min_length=1, tier=TIER_INTERMEDIATE, description="fleet.teaching_models id.")
    deterministic_graders: list[
        Literal["json_schema_ast", "python_exec", "v8_sandbox", "if_constraints", "epistemic_restraint", "heldout_leak"]
    ] | None = spec_field(
        None,
        tier=TIER_INTERMEDIATE,
        description="Code checks run on CPU before any model grades; unset takes the recipe's defaults.",
    )
    model_grader: str | None = spec_field(
        None,
        tier=TIER_INTERMEDIATE,
        description="fleet.teaching_models id from a different family than the teacher; unset when code checks suffice.",
    )
    target_tokens: StrictInt = spec_field(
        ...,
        ge=1,
        tier=TIER_INTERMEDIATE,
        description="Accepted tokens wanted; intermediate takes one of the vetted steps (teaching.TOKEN_STEPS).",
    )
    residency: Literal["any", "au-only"] = spec_field(
        "any", tier=TIER_INTERMEDIATE, description="'au-only' keeps seeds and lessons on Australian hosts."
    )

    # -- advanced: the yard
    custom_system_prompt: str | None = spec_field(None)
    temperature: Number | None = spec_field(None, gt=0.0, le=2.0)
    max_completion_tokens: StrictInt | None = spec_field(None, ge=1)
    min_grader_score: Number | None = spec_field(None, ge=0.0, le=1.0)
    abstain_twin_share: Number | None = spec_field(None, ge=0.0, le=1.0)
    benign_twin_share: Number | None = spec_field(None, ge=0.0, le=1.0)
    allow_out_of_band: StrictBool | None = spec_field(None)
    logit_bridge_teacher: str | None = spec_field(None, min_length=1)
    provider: Literal["auto", "vast", "au-dc", "azure-au", "nci-gadi", "pawsey-setonix"] | None = spec_field(None)

    @model_validator(mode="after")
    def _validate_teach(self) -> TeachSpec:
        if self.model_grader is not None and self.model_grader == self.teacher:
            raise ValueError(f"teach: the teacher {self.teacher!r} may not grade its own lessons")
        twins = (self.abstain_twin_share or 0.0) + (self.benign_twin_share or 0.0)
        if twins >= 1.0:
            raise ValueError(f"teach: abstain and benign twins take {twins:.2f} of the lessons; leave room for the asks")
        if self.residency == "au-only" and self.provider in ("vast",):
            raise ValueError("teach: residency 'au-only' cannot run on provider 'vast'")
        return self


class ModalitiesSpec(SpecModel):
    """Multimodal input declaration and tower trainability policy (`RunSpec.modalities`).

    Unset on text-only runs so existing canonical hashes and `run_id` values remain byte-identical.
    """

    inputs: list[Literal["text", "image", "audio"]] = spec_field(
        default_factory=lambda: ["text"],
        tier=TIER_BEGINNER,
        description="Modalities supplied by the dataset (text, image, audio).",
    )
    train_scope: Literal["decoder_only", "decoder_and_projector", "all_towers"] | None = spec_field(
        None,
        tier=TIER_INTERMEDIATE,
        description="Which parameter groups train on a multimodal checkpoint.",
    )
    max_image_pixels: StrictInt | None = spec_field(
        None,
        ge=1024,
        tier=TIER_INTERMEDIATE,
        description="Maximum resized image pixel budget (width * height) per frame.",
    )
    audio_sample_rate: StrictInt | None = spec_field(
        None,
        ge=8000,
        le=48000,
        tier=TIER_INTERMEDIATE,
        description="Target audio resampling rate in Hz (default 16000).",
    )

    @model_validator(mode="after")
    def _validate_modalities(self) -> ModalitiesSpec:
        if not self.inputs:
            raise ValueError("modalities.inputs must include at least one modality (e.g. 'text')")
        seen: list[Literal["text", "image", "audio"]] = []
        for mod in self.inputs:
            if mod not in seen:
                seen.append(mod)
        self.inputs = seen
        return self


# ---------------------------------------------------------------- Value-Level Backend Constraints


BACKEND_VALUE_CONSTRAINTS: dict[str, dict[str, tuple[str, tuple[Any, ...]]]] = {
    "torch": {
        "model.mixer": (
            "only attention, mamba2, deltanet, kda, gdn2, log_linear, deltaproduct, titans, titans_memory, parallel, branch and mla are built for CUDA (gpt_torch_ext)",
            ("attention", "attn", "ssm", "mamba2", "deltanet", "kda", "gdn2", "log_linear", "log_linear_gdn", "deltaproduct", "titans", "titans_memory", "parallel", "branch", "mla", "ffn_only", "none"),
        ),
        "model.feed_forward": (
            "only gelu, swiglu, geglu, relu2, moe and none are built for CUDA",
            ("gelu", "swiglu", "geglu", "relu2", "moe", "none"),
        ),
        "model.positions": (
            "only rope, learned, nope and path positions are built for CUDA",
            ("rope", "learned", "nope", "path"),
        ),
    },
    "mlx": {},
}


# ---------------------------------------------------------------- Root RunSpec


class RunSpec(SpecModel):
    # Non-hashed envelope / labels
    schema_version: StrictInt | None = spec_field(None, ge=1, hashed=False)
    name: str = spec_field(..., min_length=1, hashed=False, tier=TIER_BEGINNER)
    ship: str | None = spec_field(None, hashed=False, tier=TIER_BEGINNER)
    experiment: str | None = spec_field(None, hashed=False, tier=TIER_BEGINNER)
    question: str | None = spec_field(None, hashed=False, tier=TIER_BEGINNER)
    expedition: str | None = spec_field(None, hashed=False)
    fitout: str | FitoutRef | None = spec_field(None, hashed=False, tier=TIER_INTERMEDIATE)
    charter: str | dict[str, Any] | None = spec_field(None, hashed=False)
    gpu: str | None = spec_field(None, hashed=False, tier=TIER_INTERMEDIATE)
    cards: StrictInt | None = spec_field(None, hashed=False, tier=TIER_INTERMEDIATE)
    chartered: CharteredRef | None = spec_field(None, hashed=False)
    profile: StrictBool | ProfileSpec | dict[str, Any] | None = spec_field(None, hashed=False)
    score_aboard: list[str] | StrictBool | None = spec_field(None, hashed=False)
    score_aboard_every: StrictInt | None = spec_field(None, hashed=False)
    params: StrictInt | dict[str, Any] | None = spec_field(None, hashed=False)
    execution: ExecutionSpec | None = spec_field(None, hashed=False)
    residency: Literal["any", "au-only"] | None = spec_field(
        None,
        hashed=False,
        tier=TIER_BEGINNER,
        description="'au-only' keeps training and data on Australian sovereign hosts.",
    )
    provider: Literal["auto", "vast", "au-dc", "azure-au", "nci-gadi", "pawsey-setonix"] | None = spec_field(
        None,
        hashed=False,
        tier=TIER_INTERMEDIATE,
        description="Compute provider pool ('auto', 'vast', 'au-dc', 'azure-au', 'nci-gadi', or 'pawsey-setonix').",
    )

    # Core hashed blocks
    seed: StrictInt | None = spec_field(None, tier=TIER_INTERMEDIATE)
    data: DataSpec = spec_field(..., tier=TIER_BEGINNER)
    tokeniser: TokeniserSpec | None = spec_field(None, tier=TIER_INTERMEDIATE)
    model: ModelSpec = spec_field(...)
    optim: OptimSpec = spec_field(...)
    eval: EvalSpec | None = spec_field(None, tier=TIER_INTERMEDIATE)
    checkpoint: CheckpointSpec | None = spec_field(None)
    milestones: list[MilestoneSpec] | None = spec_field(None)
    seeded_from: SeededFromSpec | None = spec_field(None)
    transplant: TransplantSpec | None = spec_field(None)
    ledger: LedgerSpec | None = spec_field(None)
    corpus: CorpusSpec | str | None = spec_field(None)
    thinking: ThinkingSpec | None = spec_field(None)
    tools: ToolsSpec | None = spec_field(None, tier=TIER_BEGINNER)
    post: dict[str, Any] | None = spec_field(None, tier=TIER_INTERMEDIATE)
    goal: str | StrictInt | None = spec_field(None)
    sop: str | None = spec_field(None)
    departures: list[Any] | dict[str, Any] | None = spec_field(None)
    phases: list[PhaseSpec] | None = spec_field(None, tier=TIER_INTERMEDIATE)
    rl: RLSpec | None = spec_field(None, tier=TIER_INTERMEDIATE)
    # Taught text (3 December): what she reads that an open teacher wrote for her. Hashed, because a different teacher
    # or seed is a different diet; unset on every spec before it, so no existing run id moves.
    teach: TeachSpec | None = spec_field(None, tier=TIER_INTERMEDIATE)

    # What a fine-tune is *for* (2 December): the repair target and the method, never a pipeline stage. Unset on a
    # pretrain; setting it is what makes the run a fine-tune, so it is hashed.
    repair: dict[str, Any] | None = spec_field(None, tier=TIER_BEGINNER)
    # Optional open Hugging Face Hub base model for fine-tuning (7 December): unset on Nothing Up base runs so
    # existing run_ids remain byte-identical.
    hf_base: dict[str, Any] | None = spec_field(None, backends=("mlx", "torch"), tier=TIER_BEGINNER)
    # Optional multimodal inputs & tower-training policy: unset on text-only runs so existing run_ids never move.
    modalities: ModalitiesSpec | None = spec_field(None, backends=("mlx", "torch"), tier=TIER_BEGINNER)
    # Raised from random weights rather than fitted out of a released base (2 December). A label, not a setting: her
    # model and data already say what she is, so it does not move the run id — but a leaderboard must be able to rank
    # scratch runs apart from fitted-out ones, because they are a harder task.
    scratch: StrictBool | None = spec_field(None, hashed=False, tier=TIER_BEGINNER)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        s = str(v)
        if not s:
            raise ValueError("name must not be empty")
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in s):
            raise ValueError(f"name must not contain whitespace or control characters: {v!r}")
        if ":" in s or s.lower().startswith(("cmd:", "hold:", "wait:")):
            raise ValueError(f"name must not contain ':' or command/queue prefixes: {v!r}")
        if ".." in s:
            raise ValueError(f"name must not contain '..': {v!r}")
        return s

    @model_validator(mode="after")
    def _validate_residency(self) -> RunSpec:
        if self.residency == "au-only" and self.provider in ("vast",):
            raise ValueError("residency 'au-only' cannot run on provider 'vast'")
        return self

    @classmethod
    def from_dict(cls, doc: dict[str, Any], *, allow_legacy_muon: bool = False) -> RunSpec:
        return cls.model_validate(
            doc,
            context={"allow_legacy_muon": True} if allow_legacy_muon else None,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> RunSpec:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            doc = json.loads(text)
        else:
            import yaml

            doc = yaml.safe_load(text)
        return cls.model_validate(doc)

    def canonical(self) -> str:
        raw = self.to_raw_dict()
        return json.dumps(
            {k: v for k, v in raw.items() if k not in NOT_HASHED},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @property
    def run_id(self) -> str:
        from nothingup.kernel.models import sizes

        if self.chartered is not None:
            if self.chartered.launch_id:
                return self.chartered.launch_id
            size = self.chartered.size
            size = sizes.KEPT.get(size, size) if isinstance(size, str) else size
            body = f"chartered:{size}@{self.chartered.version}+{self.chartered.arm}+s{self.chartered.seed}"
            return hashlib.sha1(body.encode()).hexdigest()
        return hashlib.sha1(self.canonical().encode()).hexdigest()

    def check_backend(self, backend: Literal["mlx", "torch"]) -> None:
        """Verify every set field and value is supported by `backend`, raising `UnsupportedSpec`."""
        problems: list[str] = []
        value_rules = BACKEND_VALUE_CONSTRAINTS.get(backend, {})

        def _walk(obj: BaseModel, prefix: str = "") -> None:
            for fname in obj.model_fields_set:
                finfo = type(obj).model_fields.get(fname)
                if finfo is None:
                    continue
                val = getattr(obj, fname)
                if val is None:
                    continue
                alias = finfo.alias or fname
                path = f"{prefix}.{alias}" if prefix else alias
                extra = finfo.json_schema_extra if isinstance(finfo.json_schema_extra, dict) else {}
                allowed_backends = extra.get("x-backends")
                if isinstance(allowed_backends, (list, tuple)) and backend not in allowed_backends:
                    problems.append(f"{path} (only supported on {', '.join(str(b) for b in allowed_backends)})")
                    continue
                if path in value_rules:
                    reason, allowed_vals = value_rules[path]
                    if val not in allowed_vals and val != [] and val != {}:
                        problems.append(f"{path} ({reason})")
                if isinstance(val, BaseModel):
                    _walk(val, path)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, BaseModel):
                            _walk(item, path + "[]")

        _walk(self)
        moe = self.model.moe or {}
        if moe:  # (3 December) the experts' settings are checked here, not first when a hired box builds the model
            from nothingup.kernel.models import components

            try:
                components.ext_switches({"moe": moe})
            except ValueError as e:
                problems.append(str(e))
            else:  # LatentMoE's two, which the model makes when it is built: one needs the width (the spec's or its preset's)
                from nothingup.kernel.models import registry as _registry

                if moe.get("latent_norm") and not moe.get("latent"):
                    problems.append("model.moe.latent_norm needs model.moe.latent")
                width = self.model.width or _registry.PRESETS.get(str(self.model.preset or ""), {}).get("width")
                if moe.get("latent") and width and int(moe["latent"]) >= int(width):
                    problems.append(f"model.moe.latent ({int(moe['latent'])}) must be narrower than the width ({int(width)})")
        res = self.model.attn_res or {}
        if res:  # (3 December) block attention residuals' two limits the model makes only when it is built
            from nothingup.kernel.models import registry as _registry

            if (self.model.loop or 1) > 1:
                problems.append("model.attn_res cannot be combined with loop above 1 (not in its first version)")
            layers = (
                len(self.model.layout)
                if isinstance(self.model.layout, list) and self.model.layout
                else self.model.layers or _registry.PRESETS.get(str(self.model.preset or ""), {}).get("layers")
            )
            block = res.get("block")
            if isinstance(block, int) and not isinstance(block, bool) and layers and block > int(layers):
                problems.append(f"model.attn_res.block ({block}) must be between 1 and the layers ({int(layers)})")
        mhc = self.model.mhc
        if mhc is not None:
            if (self.model.loop or 1) > 1:
                problems.append("model.mhc cannot be combined with loop above 1 (not in its first version)")
            streams = mhc.get("streams")
            if streams is not None and (
                isinstance(streams, bool) or not isinstance(streams, int) or not (1 <= streams <= 8)
            ):
                problems.append(f"model.mhc.streams ({streams!r}) must be an integer between 1 and 8")
            clash = [k for k in ("unet_skips", "share") if getattr(self.model, k, None)] + (
                ["norm_place"] if self.model.norm_place not in (None, "pre") else []
            )
            if clash:
                problems.append(f"model.mhc cannot be combined with {', '.join(clash)} (not in its first version)")
        if backend == "mlx":  # (3 December) a layer's own sink, in a layout or a pattern: the Mac model refuses it when built
            from nothingup.kernel.models import components as _components

            for key in ("layout", "pattern"):
                named = getattr(self.model, key)
                if named is None:
                    continue
                try:
                    entries = _components.ext_switches({key: named}).get(key)
                except ValueError:
                    continue  # a layout or pattern that does not read is refused where it is built, in its own words
                items = (
                    entries
                    if isinstance(entries, list)
                    else list(entries.values())
                    if isinstance(entries, dict)
                    else []
                )
                if any(isinstance(en, dict) and en.get("attn_sink") not in (None, False) for en in items):
                    problems.append(f"model.{key} names a layer's own attn_sink (only supported on torch)")
                if any(isinstance(en, dict) and en.get("attn_forget_gate") for en in items):
                    problems.append(f"model.{key} names attn_forget_gate (only supported on torch)")
                if any(isinstance(en, dict) and en.get("attn_forget_bias") for en in items):
                    problems.append(f"model.{key} names attn_forget_bias (only supported on torch)")
        if backend == "mlx":  # (3 December) the experts' CUDA-only routing choices, inside the model.moe block
            for key, off in (("scores", "softmax"), ("balance", "loss"), ("bias_rate", None), ("quantile_bins", None),
                             ("latent", None), ("latent_norm", False), ("expert", "gelu"), ("expert_hidden", None)):
                if moe.get(key) not in (None, off):
                    problems.append(f"model.moe.{key} (only supported on torch)")
        if backend == "mlx":  # (3 December, step 7) latent attention, in the mixer, a layout or a pattern; the sigmoid gate
            if self.model.attn_gate == "sigmoid":
                problems.append("model.attn_gate: sigmoid (only supported on torch)")
            if self.model.positions == "path":
                problems.append("model.positions: path (only supported on torch)")
            if self.model.mixer in ("gdn2", "log_linear", "log_linear_gdn"):
                problems.append(f"model.mixer: {self.model.mixer} (only supported on torch)")
            from nothingup.kernel.models import components

            raw_model = self.model.to_raw_dict()
            try:
                ext = components.ext_switches(raw_model)
            except ValueError:
                ext = {}  # the switches' own faults are the model's to raise; this asks only where mla is
            if components.uses_mla(ext):
                problems.append("model.mixer: mla, multi-head latent attention (only supported on torch)")
            try:
                if self.model.mixer != "gdn2" and components.uses_gdn2(raw_model):
                    problems.append("model.mixer: gdn2 in layout/pattern (only supported on torch)")
                if self.model.mixer not in ("log_linear", "log_linear_gdn") and components.uses_log_linear(raw_model):
                    problems.append("model.mixer: log_linear in layout/pattern (only supported on torch)")
                if self.model.positions != "path" and components.uses_path_attn(raw_model):
                    problems.append("model.positions: path in layout/pattern (only supported on torch)")
            except ValueError:
                pass
        if backend == "mlx" and self.modalities is not None:
            if "audio" in self.modalities.inputs:
                problems.append(
                    "modalities.inputs: audio (only supported on torch; mlx supports text and image via mlx_vlm)"
                )
        if backend == "torch" and self.model.family is not None:
            from nothingup.kernel.models import registry

            if self.model.family not in registry.TORCH_FAMILIES:
                problems.append(
                    f"model.family (no torch model of the family {self.model.family!r}; "
                    f"have: {', '.join(sorted(registry.TORCH_FAMILIES))})"
                )
        if problems:
            raise UnsupportedSpec(
                f"the {backend} loop cannot honour {self.name}: {'; '.join(problems)}"
            )


def known_paths(backend: Literal["mlx", "torch"] | None = None) -> frozenset[str]:
    """Introspect `RunSpec` to return all valid dotted field paths (optionally filtered by `backend`)."""
    import types
    import typing

    out: set[str] = set()

    def _unwrap_models(ann: Any) -> list[tuple[type[BaseModel], bool]]:
        found: list[tuple[type[BaseModel], bool]] = []
        origin = typing.get_origin(ann)
        if origin in (typing.Union, types.UnionType):
            for arg in typing.get_args(ann):
                found.extend(_unwrap_models(arg))
        elif origin is list:
            for arg in typing.get_args(ann):
                for m, _ in _unwrap_models(arg):
                    found.append((m, True))
        elif isinstance(ann, type) and issubclass(ann, BaseModel):
            found.append((ann, False))
        return found

    def _visit(model_cls: type[BaseModel], prefix: str = "") -> None:
        for fname, finfo in model_cls.model_fields.items():
            alias = finfo.alias or fname
            path = f"{prefix}.{alias}" if prefix else alias
            extra = finfo.json_schema_extra if isinstance(finfo.json_schema_extra, dict) else {}
            allowed = extra.get("x-backends")
            if backend is not None and isinstance(allowed, (list, tuple)) and backend not in allowed:
                continue
            out.add(path)
            for sub_cls, is_list in _unwrap_models(finfo.annotation):
                _visit(sub_cls, path + "[]" if is_list else path)

    _visit(RunSpec)
    return frozenset(out)


def canonical(spec: dict[str, Any] | RunSpec) -> str:
    if isinstance(spec, RunSpec):
        return spec.canonical()
    return json.dumps(
        {k: v for k, v in spec.items() if k not in NOT_HASHED},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def run_id(spec: dict[str, Any] | RunSpec) -> str:
    if isinstance(spec, RunSpec):
        return spec.run_id
    from nothingup.kernel.models import sizes

    ch = spec.get("chartered") or {}
    if ch:
        if ch.get("launch_id"):
            return str(ch["launch_id"])
        size = ch.get("size")
        size = sizes.KEPT.get(size, size) if isinstance(size, str) else size
        body = f"chartered:{size}@{ch.get('version')}+{ch.get('arm')}+s{ch.get('seed')}"
        return hashlib.sha1(body.encode()).hexdigest()
    return hashlib.sha1(canonical(spec).encode()).hexdigest()


def format_validation_error(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        segs: list[str] = []
        for x in e.get("loc", ()):
            if isinstance(x, int) and segs:
                segs[-1] = segs[-1] + "[]"
            else:
                segs.append(str(x))
        loc = ".".join(segs)
        msg = "a key this loop has not been taught" if e.get("type") == "extra_forbidden" else e.get("msg", "invalid")
        parts.append(f"{loc} ({msg})" if loc else msg)
    return "; ".join(parts)


def schema_dict() -> dict[str, Any]:
    """Auto-generated JSON Schema for `RunSpec`."""
    s = RunSpec.model_json_schema()
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return s


def write_schema(path: Path | None = None) -> Path:
    out = path or (Path(__file__).resolve().parent / "schemas" / "run.schema.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(schema_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    if "--write-schema" in sys.argv:
        dest = write_schema()
        print(f"wrote {dest}")
    else:
        print(json.dumps(schema_dict(), indent=2, sort_keys=True))
