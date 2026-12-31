"""Explicit domain state dataclasses for the PyTorch training loop (`VoyageContext`).

Separates:
- `VoyageSpec`: immutable run & execution configuration parsed from the voyage spec.
- `VoyageResources`: long-lived handles (model, optimizer, stream, distributed context, loggers, async writers).
- `StepCursor`: explicit mutable per-step cursor replacing scattered `nonlocal` bindings and 1-element list boxes.
- `VoyageContext`: thin facade bundling `spec`, `resources`, and `cursor` for clean 1-to-2-arg helper calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VoyageSpec:
    """Immutable run and execution configuration for a single PyTorch voyage."""

    run_id: str
    spec: dict[str, Any]
    total_steps: int
    start_step: int
    tokeniser_id: str
    precision: str = "bf16"
    exec_profile: Any = None
    every_eval: int = 0
    light_every: int = 0
    keep_every: int = 0
    sync_every: int = 1
    defer_all_evals: bool = False
    offline: list[str] = field(default_factory=list)
    deferred_gen_evals: list[str] = field(default_factory=list)
    plateau_step: int | None = None
    boundary_steps: frozenset[int] = field(default_factory=frozenset)
    z_weight: float = 0.0
    mtp_depth: int = 0
    has_state: bool = False
    has_aux: bool = False
    pre_sharded: bool = False
    legacy_resume: bool = False
    want_compile: bool = False
    compile_mode: str = "default"
    ema_cfg: Any = None
    ema_decay: float = 0.999
    ema_start_step: int = 0
    ema_every: int = 1
    qat_cfg: Any = None
    qat_start_step: int = 0
    stretch_cfg: dict[str, Any] | None = None
    seed: dict[str, Any] | None = None
    inherit: Any = None
    ckpt: Any = None
    curriculum_inputs: tuple[int, int] = (0, 0)
    n_params: int = 0
    loss_mask_mode: str | None = None
    sc: Any = None
    riddle_cfg: Any = None
    staged: bool = False
    probing: bool = False
    teach: Any = None
    cw: Any = None
    dtk_alpha: float = 0.5
    dtk_alpha_end: float | None = None
    dtk_anneal_end_frac: float = 1.0
    dtk_temp: float = 1.0
    dtk_kl_mode: str = "forward"
    dtk_jsd_beta: float = 0.5
    dtk_conf_gate: str = "none"
    dl_weight: float = 0.0
    decision_slots: list[dict[str, Any]] = field(default_factory=list)
    doc_eos_id: int | None = None
    bg_doc_eos: int | None = None
    mup_scales: dict[str, Any] = field(default_factory=dict)
    stop_after: int | None = None
    use_fused_head: bool = False
    liger_on: bool = False
    grad_clip: float = 1.0
    o_cfg: dict[str, Any] = field(default_factory=dict)
    m_cfg: dict[str, Any] = field(default_factory=dict)
    fp8_backend: str = "auto"
    muon_ortho: str = "ns5"
    use_flat_grad_buffer: bool = False
    cuda_graphs_mode: str = "off"


@dataclass
class VoyageResources:
    """Long-lived handles owned by a PyTorch voyage."""

    raw_model: Any
    master: dict[str, Any]
    params: dict[str, Any]
    opt: Any
    muon: Any = None
    muon_keys: Any = field(default_factory=set)
    stream: Any = None
    prep: Any = None
    dev: Any = None
    dist_ctx: Any = None
    cloud_store: Any = None
    ckpt_uploader: Any = None
    async_ckpt_writer: Any = None
    async_scorer: Any = None
    ema_cpu_runner: Any = None
    zero1_opt: Any = None
    curriculum_ctrl: Any = None
    aligner: Any = None
    adapt: Any = None
    teacher: Any = None
    dtk_reader: Any = None
    online_teacher: Any = None
    markers: Any = None
    overlap: Any = None
    profiler: Any = None
    sieves: Any = None
    books: Any = None
    buf: Any = None
    rec: Any = None
    log: Any = None
    run_state: Any = None
    stop: Any = None
    span_ids: Any = None
    phase_span_ids: Any = None
    bg_loss_mask_fn: Any = None
    distributed_mod: Any = None
    packing_mod: Any = None
    lr_fn: Any = None
    empty_f32: Any = None
    one_f32: Any = None
    grad_buffer: Any = None
    cuda_graph_runner: Any = None


@dataclass
class StepCursor:
    """Explicit mutable per-step cursor (replaces `nonlocal` bindings and 1-element list boxes)."""

    step: int = 0
    tokens_seen: int = 0
    stretch_applied: bool = False
    qat_enabled: bool = False
    fp8_active: bool = False
    fp8_recipe: str | None = None
    ema_updates: int = 0
    ema_weights: dict[str, Any] | None = None
    mtp_weight: float = 0.0
    mtp_token_frac: float = 1.0
    last_xy: tuple[Any, Any] = (None, None)
    active_phase_loss_mask: str | None = None
    base_o_pass: dict[str, Any] = field(default_factory=dict)
    active_o_pass: dict[str, Any] = field(default_factory=dict)
    sparse_hold: dict[str, Any] | None = None
    fwd: Any = None
    pending: list[dict[str, Any]] = field(default_factory=list)
    aux_last: list[Any] = field(default_factory=list)
    mtp_last: dict[str, Any] = field(default_factory=dict)
    dtk_last: dict[str, float] = field(default_factory=dict)
    decision_last: dict[str, Any] = field(default_factory=dict)
    head_last: dict[str, Any] = field(default_factory=dict)


@dataclass
class VoyageContext:
    """Facade bundling immutable spec, long-lived resources, and mutable step cursor."""

    spec: VoyageSpec
    resources: VoyageResources
    cursor: StepCursor = field(default_factory=StepCursor)

    @property
    def is_main(self) -> bool:
        dist_ctx = self.resources.dist_ctx
        return True if dist_ctx is None else bool(dist_ctx.is_main)


@dataclass
class UnpackedBatch:
    """Output of `unpack_batch`."""

    batch: Any
    x: Any
    y: Any
    doc_meta: Any = None
    valid_count: float | None = None
    tk_batch: Any = None


@dataclass
class ScheduleState:
    """Output of `advance_schedules`."""

    lr: float
    sw: float
    hw_list: list[float]
    hw: Any
    on: Any
    idle: bool


@dataclass
class AuxBatches:
    """Output of `prepare_auxiliary_batches`."""

    rb: dict[str, Any]
    tk_batch: Any
    hw_align: list[float]
    aw_now: float
    split: bool
    local_w: float | None
    use_zero1_overlap: bool


@dataclass
class BackwardResult:
    """Output of `forward_backward_microbatches`."""

    loss_mean: Any
    per_window: Any
    sl: Any
    grads: dict[str, Any]
    owned_grads: dict[str, Any] | None
    gnorm: Any
    loss_all: Any
    ce_t: Any
    mtp_t: Any
    packed_t: Any
    has_mtp_t: bool
    dtk_ce_t: Any = None
    dtk_kl_t: Any = None
    has_dtk_t: bool = False


@dataclass
class OptimizerStepResult:
    """Output of `apply_optimizer_and_ema`."""

    drained: list[dict[str, Any]]
    gnorm_v: float
    loss_all_v: float
    ce_v: float
    mtp_v: float | None
    pw: list[float]
    dtk_ce_v: float | None = None
    dtk_kl_v: float | None = None
