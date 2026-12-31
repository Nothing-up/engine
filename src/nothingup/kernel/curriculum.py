"""Composable 3-Stage Phase Curriculum DAG (`Pretrain -> Mid-Train -> Long-Context / DroPE`).

Compiles `spec["phases"]` (or legacy `model.stretch` + `optim.schedule` + `optim.qat` when
`spec["phases"]` is unset) into an ordered sequence of `ResolvedPhase` windows with:
  - Per-phase context, positions (`"rope"` -> `"none"` / `"nope"` DroPE transition), `rope_base`, `yarn_factor`
  - Per-phase batch size, schedule (`wsd-slope`, `cosine`, `linear`, `constant`), `(start_mult, end_mult)` LR scale
  - Per-phase `fp8`, `qat`, `loss_mask`, and wing `mix_weights`
  - Automatic `"phase_boundary"` checkpoint pinning for multi-seed branching and FP32 `thorp soup`
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResolvedPhase:
    index: int
    name: str
    start_step: int
    end_step: int
    save_checkpoint: bool
    context: int
    positions: str
    rope_base: float | None
    yarn_factor: float | None
    batch_tokens: int
    micro_batch: int | None
    schedule: str
    lr_start_mult: float
    lr_end_mult: float
    fp8: Any
    qat: Any
    loss_mask: str | None
    mix_weights: dict[str, float] | None
    min_span_tokens: int | None = None
    max_span_tokens: int | None = None
    short_replay_frac: float | None = None
    atomic_pack: bool | None = None
    mtp_weight: float | None = None
    mtp_token_frac: float | None = None
    sparse: str | None = None  # (3 December) sparse attention's phase: off, warm or on; None leaves it as it was
    freeze_backbone: bool | None = None
    train_projectors: bool | None = None
    ffn_deadzone_tau: float | None = None
    ffn_deadzone_mode: str | None = None
    cooldown_frac: float = 0.0
    min_lr_ratio: float = 0.0
    save_plateau: bool = False

    @property
    def num_steps(self) -> int:
        return max(1, self.end_step - self.start_step)


def _parse_lr_scale(raw: Any) -> tuple[float, float]:
    if raw is None:
        return (1.0, 1.0)
    if isinstance(raw, (int, float)):
        v = float(raw)
        return (v, v)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (float(raw[0]), float(raw[1]))
    raise ValueError(f"phase.lr_scale must be a number or 2-element [start, end] pair, got {raw!r}")


def _to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "to_raw_dict"):
        return obj.to_raw_dict()
    return dict(obj)


class CurriculumController:
    """Drives phase boundaries, LR multipliers, DroPE/RoPE transitions, and live stream reconfiguration."""

    def __init__(self, phases: list[ResolvedPhase], *, total_steps: int):
        if not phases:
            raise ValueError("CurriculumController requires at least one ResolvedPhase")
        self.phases = list(phases)
        self.total_steps = max(1, int(total_steps))
        self._last_applied_phase: int = -1

    @classmethod
    def from_spec(
        cls,
        spec: dict[str, Any],
        *,
        total_steps: int,
        tokens_per_step: int | None = None,
    ) -> CurriculumController:
        total_steps = max(1, int(total_steps))
        m = _to_dict(spec.get("model"))
        o = _to_dict(spec.get("optim"))
        base_ctx = int(m.get("context") or 2048)
        base_pos = str(m.get("positions") or "rope")
        base_rope = float(m["rope_base"]) if m.get("rope_base") is not None else None
        base_bt = int(o.get("batch_tokens") or tokens_per_step or base_ctx)
        base_mb = int(o["micro_batch"]) if o.get("micro_batch") is not None else None
        base_sched = str(o.get("schedule") or "cosine")
        base_fp8 = o.get("fp8")
        base_qat = o.get("qat")
        base_mask = o.get("loss_mask")
        tps = int(tokens_per_step or base_bt)

        raw_phases = spec.get("phases")
        if raw_phases:
            resolved: list[ResolvedPhase] = []
            cur = 0
            for idx, item in enumerate(raw_phases):
                p = _to_dict(item)
                if p.get("until_tokens") is not None:
                    end = min(total_steps, max(cur + 1, int(round(int(p["until_tokens"]) / max(1, tps)))))
                elif p.get("until_frac") is not None:
                    end = min(total_steps, max(cur + 1, int(round(total_steps * float(p["until_frac"])))))
                else:
                    end = total_steps
                if idx == len(raw_phases) - 1 and p.get("until_tokens") is None and p.get("until_frac") is None:
                    # the last phase runs to the end of the voyage only when it names no end of its own: a phase
                    # with `until_tokens` bounds the voyage (1 December: the hull screen's 2.5B cap was silently
                    # stretched to the whole 11.38B diet because this overwrote the resolved end)
                    end = total_steps
                l0, l1 = _parse_lr_scale(p.get("lr_scale"))
                raw_pos = p.get("positions")
                if raw_pos == "none":
                    raise ValueError(
                        f"phase {p.get('name') or idx!r}: use canonical positions='nope' (never 'none')"
                    )
                pos = str(raw_pos or base_pos)
                p_bt = int(p.get("batch_tokens") or base_bt)
                prev_pos = resolved[-1].positions if resolved else base_pos
                total_voyage_tokens = total_steps * tps
                if idx > 0 and prev_pos == "rope" and pos == "nope" and total_voyage_tokens >= 2_000_000_000:
                    recovery_tokens = max(1, end - cur) * p_bt
                    if recovery_tokens < 2_000_000_000:
                        raise ValueError(
                            f"DroPE ('rope' -> 'nope') in phase {p.get('name') or idx!r} requires >= 2,000,000,000 "
                            f"recovery tokens (got {recovery_tokens:,}); use yarn_factor/rope_base for shorter tails"
                        )
                lm = p.get("loss_mask", base_mask)
                if lm == "none":
                    lm = None
                mw_raw = p.get("mix_weights")
                mw = {str(k): float(v) for k, v in mw_raw.items()} if isinstance(mw_raw, dict) else None
                resolved.append(
                    ResolvedPhase(
                        index=idx,
                        name=str(p.get("name") or f"phase_{idx}"),
                        start_step=cur,
                        end_step=end,
                        save_checkpoint=bool(p.get("save_checkpoint", True)),
                        context=int(p.get("context") or base_ctx),
                        positions=pos,
                        rope_base=float(p["rope_base"]) if p.get("rope_base") is not None else base_rope,
                        yarn_factor=float(p["yarn_factor"]) if p.get("yarn_factor") is not None else None,
                        batch_tokens=int(p.get("batch_tokens") or base_bt),
                        micro_batch=int(p["micro_batch"]) if p.get("micro_batch") is not None else base_mb,
                        schedule=str(p.get("schedule") or base_sched),
                        lr_start_mult=l0,
                        lr_end_mult=l1,
                        fp8=p["fp8"] if "fp8" in p else base_fp8,
                        qat=p["qat"] if "qat" in p else base_qat,
                        loss_mask=lm,
                        mix_weights=mw,
                        min_span_tokens=int(p["min_span_tokens"]) if p.get("min_span_tokens") is not None else None,
                        max_span_tokens=int(p["max_span_tokens"]) if p.get("max_span_tokens") is not None else None,
                        short_replay_frac=float(p["short_replay_frac"]) if p.get("short_replay_frac") is not None else None,
                        atomic_pack=bool(p["atomic_pack"]) if p.get("atomic_pack") is not None else None,
                        mtp_weight=float(p["mtp_weight"]) if p.get("mtp_weight") is not None else None,
                        mtp_token_frac=float(p["mtp_token_frac"]) if p.get("mtp_token_frac") is not None else None,
                        sparse=str(p["sparse"]) if p.get("sparse") is not None else None,
                        freeze_backbone=bool(p["freeze_backbone"]) if p.get("freeze_backbone") is not None else None,
                        train_projectors=bool(p["train_projectors"]) if p.get("train_projectors") is not None else None,
                        ffn_deadzone_tau=(
                            float(p["ffn_deadzone_tau"]) if p.get("ffn_deadzone_tau") is not None else None
                        ),
                        ffn_deadzone_mode=(
                            str(p["ffn_deadzone_mode"]) if p.get("ffn_deadzone_mode") is not None else None
                        ),
                        cooldown_frac=float(
                            p["cooldown"]
                            if p.get("cooldown") is not None
                            else (o.get("cooldown") if o.get("cooldown") is not None else 0.0)
                        ),
                        min_lr_ratio=float(
                            p["min_lr_ratio"]
                            if p.get("min_lr_ratio") is not None
                            else (o.get("min_lr_ratio") if o.get("min_lr_ratio") is not None else 0.0)
                        ),
                        save_plateau=bool(p.get("save_plateau", False)),
                    )
                )
                cur = end
                if cur >= total_steps and idx < len(raw_phases) - 1:
                    break
            return cls(resolved, total_steps=total_steps)

        # Seamless backward compatibility: compile legacy model.stretch & optim.qat into internal phases
        stretch = _to_dict(m.get("stretch"))
        splits: list[int] = [0]
        stretch_step: int | None = None
        if stretch.get("to") and stretch.get("at") is not None:
            at = float(stretch["at"])
            stretch_step = int(round(total_steps * at)) if at <= 1.0 else int(at)
            if 0 < stretch_step < total_steps:
                splits.append(stretch_step)
        qat_step: int | None = None
        if base_qat:
            q_frac = float(base_qat.get("start_frac", 0.9)) if isinstance(base_qat, dict) else 0.9
            qat_step = int(round(total_steps * q_frac))
            if 0 < qat_step < total_steps and qat_step not in splits:
                splits.append(qat_step)
        splits.append(total_steps)
        splits = sorted(set(splits))

        legacy_phases: list[ResolvedPhase] = []
        for idx in range(len(splits) - 1):
            s0, s1 = splits[idx], splits[idx + 1]
            in_stretch = stretch_step is not None and s0 >= stretch_step
            in_qat = qat_step is not None and s0 >= qat_step
            legacy_phases.append(
                ResolvedPhase(
                    index=idx,
                    name="stretch" if in_stretch else ("qat" if in_qat else "main"),
                    start_step=s0,
                    end_step=s1,
                    save_checkpoint=idx < len(splits) - 2,
                    context=int(stretch["to"]) if in_stretch else base_ctx,
                    positions=base_pos,
                    rope_base=float(stretch["rope_base"]) if (in_stretch and stretch.get("rope_base")) else base_rope,
                    yarn_factor=float(stretch["yarn_factor"]) if (in_stretch and stretch.get("yarn_factor")) else None,
                    batch_tokens=base_bt,
                    micro_batch=base_mb,
                    schedule=base_sched,
                    lr_start_mult=1.0,
                    lr_end_mult=1.0,
                    fp8=base_fp8,
                    qat=base_qat if in_qat else None,
                    loss_mask=base_mask,
                    mix_weights=None,
                )
            )
        return cls(legacy_phases, total_steps=total_steps)

    def phase_for_step(self, step: int) -> ResolvedPhase:
        s = max(0, min(int(step), self.total_steps - 1))
        for p in self.phases:
            if p.start_step <= s < p.end_step:
                return p
        return self.phases[-1]

    def boundary_steps(self) -> frozenset[int]:
        return frozenset(p.end_step for p in self.phases if p.save_checkpoint)

    def is_boundary(self, step: int) -> bool:
        return int(step) in self.boundary_steps()

    def lr_multiplier(self, step: int) -> float:
        p = self.phase_for_step(step)
        t = max(0.0, min(1.0, (step - p.start_step) / max(1, p.num_steps)))
        s0, s1 = p.lr_start_mult, p.lr_end_mult
        if p.schedule == "constant":
            return s0
        if p.schedule == "linear":
            return s0 + (s1 - s0) * t
        if p.schedule in ("wsd", "wsd-slope"):
            cd = max(0.0, min(1.0, float(p.cooldown_frac)))
            # When cooldown is configured inside this phase, stay on plateau [0, 1 - cd] then decay.
            # When a separate cooldown phase follows (cd == 0.0), honor [s0, s1] directly (1.0 -> 1.0 stays flat).
            if cd <= 0.0:
                return s0 + (s1 - s0) * t
            plat = 1.0 - cd
            if t <= plat:
                return s0
            prog = max(0.0, min(1.0, (t - plat) / max(1e-12, cd)))
            target = float(p.min_lr_ratio) * s0 if s1 == s0 else s1
            if p.schedule == "wsd-slope":
                return target + (s0 - target) * (1.0 - math.sqrt(prog))
            return target + (s0 - target) * (1.0 - prog)
        # cosine
        cos_t = 0.5 * (1.0 + math.cos(math.pi * t))
        return s1 + (s0 - s1) * cos_t

    def apply_phase_transition(
        self,
        step: int,
        *,
        model: Any = None,
        stream: Any = None,
        allow_legacy_discard: bool = False,
    ) -> ResolvedPhase | None:
        """Apply phase-boundary transitions (DroPE RoPE removal, RoPE stretch, stream reconfigure).

        A setting the chosen stream cannot honour refuses the voyage rather than being silently
        dropped. ``allow_legacy_discard`` is only for an already-sailed run resuming its old spec;
        it logs a warning and keeps the historical behaviour.

        Returns the newly activated `ResolvedPhase` if a transition occurred, else `None`.
        """
        p = self.phase_for_step(step)
        if p.index == self._last_applied_phase:
            return None
        self._last_applied_phase = p.index

        if model is not None:
            if p.positions in ("nope", "none"):
                # DroPE: disable RoPE on attention layers cleanly for long-context transition
                for mod in model.modules():
                    if hasattr(mod, "rope") and mod.rope is not None:
                        mod.rope = None
            elif (p.rope_base is not None or p.yarn_factor is not None) and hasattr(model, "set_stretch"):
                model.set_stretch(rope_base=p.rope_base, yarn_factor=p.yarn_factor)

        if stream is not None:
            from nothingup.kernel.errors import UnsupportedPhaseSetting

            if hasattr(stream, "reconfigure"):
                import inspect

                sig = inspect.signature(stream.reconfigure)
                accepts_varkw = any(
                    param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                )
                extra: dict[str, Any] = {}
                if accepts_varkw or "min_span_tokens" in sig.parameters:
                    extra["min_span_tokens"] = p.min_span_tokens
                if accepts_varkw or "max_span_tokens" in sig.parameters:
                    extra["max_span_tokens"] = p.max_span_tokens
                if accepts_varkw or "short_replay_frac" in sig.parameters:
                    extra["short_replay_frac"] = p.short_replay_frac
                if accepts_varkw or "atomic_pack" in sig.parameters:
                    extra["atomic_pack"] = p.atomic_pack
                try:
                    stream.reconfigure(
                        context=p.context,
                        batch_tokens=p.batch_tokens,
                        weights=p.mix_weights,
                        **extra,
                    )
                except UnsupportedPhaseSetting as e:
                    if not allow_legacy_discard:
                        raise
                    warnings.warn(
                        f"existing run resumes with phase {p.name!r}: {e}. Keeping the historical "
                        "behaviour and dropping the unsupported setting; a new run with this spec is refused.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    for key in e.settings:
                        extra.pop(key, None)
                    stream.reconfigure(
                        context=p.context,
                        batch_tokens=p.batch_tokens,
                        weights=p.mix_weights,
                        **extra,
                    )
            else:
                requested: list[str] = []
                if hasattr(stream, "context") and p.context != stream.context:
                    requested.append("context")
                if hasattr(stream, "tokens_per_step") and p.batch_tokens != stream.tokens_per_step:
                    requested.append("batch_tokens")
                if p.mix_weights is not None:
                    requested.append("mix_weights")
                for key in ("min_span_tokens", "max_span_tokens", "short_replay_frac", "atomic_pack"):
                    if getattr(p, key) not in (None, False):
                        requested.append(key)
                if requested:
                    e = UnsupportedPhaseSetting(
                        requested,
                        f"this data stream cannot reconfigure {', '.join(requested)} at a phase boundary",
                    )
                    if not allow_legacy_discard:
                        raise e
                    warnings.warn(
                        f"existing run resumes with phase {p.name!r}: {e}. Keeping the historical "
                        "behaviour and dropping the unsupported settings; a new run with this spec is refused.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        return p


def olmicro_three_stage_preset(
    *,
    stage1_ctx: int = 2048,
    stage2_ctx: int = 4096,
    stage3_ctx: int = 8192,
    use_drope: bool = False,
) -> list[dict[str, Any]]:
    """Canonical Olmicro 3-stage curriculum preset (`pretrain -> midtrain_aims -> long_context`)."""
    return [
        {
            "name": "pretrain",
            "until_frac": 0.80,
            "save_checkpoint": True,
            "context": stage1_ctx,
            "schedule": "wsd-slope",
            "lr_scale": [1.0, 0.85],
            "fp8": "auto",
            "max_span_tokens": stage1_ctx,
            "atomic_pack": True,
            "mix_weights": {"english": 0.55, "knowledge": 0.25, "code_math": 0.20},
        },
        {
            "name": "midtrain_aims",
            "until_frac": 0.92,
            "save_checkpoint": True,
            "context": stage2_ctx,
            "schedule": "linear",
            "lr_scale": [0.85, 0.20],
            "fp8": False,
            "loss_mask": "assistant",
            "max_span_tokens": stage2_ctx,
            "atomic_pack": True,
            "mix_weights": {"english": 0.30, "code_math": 0.20, "aims_tools": 0.35, "safety_ratings": 0.15},
        },
        {
            "name": "long_context",
            "until_frac": 1.0,
            "save_checkpoint": True,
            "context": stage3_ctx,
            "positions": "nope" if use_drope else "rope",
            "rope_base": 500000.0 if not use_drope else None,
            "schedule": "cosine",
            "lr_scale": [0.20, 0.02],
            "fp8": False,
            "min_span_tokens": stage2_ctx,
            "short_replay_frac": 0.30,
            "mix_weights": {"long-context": 0.40, "english": 0.25, "aims_tools": 0.25, "safety_ratings": 0.10},
        },
    ]
