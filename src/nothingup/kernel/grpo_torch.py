"""Backward-compatible re-export facade for the PyTorch Dr.GRPO / RLVR engine.

The implementation is split into focused modules:
- `nothingup.kernel.rl_rewards` — verifiable rewards, JSON-schema validation, composite scoring
- `nothingup.kernel.rl_rollout` — multi-turn tool rollouts, per-item executors, difficulty queue, RFT
- `nothingup.kernel.grpo_loss` — `GRPOConfig`, `PostTrainOptimizer`, `CpuStreamedRef`, `dr_grpo_loss`, `grpo_step_torch`
"""

from __future__ import annotations

import json  # noqa: F401 - re-exported for backward compatibility with callers using grpo_torch.json
import math  # noqa: F401 - re-exported for backward compatibility
import re  # noqa: F401 - re-exported for backward compatibility

import torch  # noqa: F401 - re-exported for backward compatibility
import torch.nn.functional as F  # noqa: F401 - re-exported for backward compatibility

from nothingup.kernel import grpo_loss as _grpo_loss
from nothingup.kernel import protocols as marks  # noqa: F401 - re-exported for backward compatibility
from nothingup.kernel.grpo_loss import (
    CpuStreamedRef,
    GRPOConfig,
    PostTrainOptimizer,
    _micro_completion_logps,
    batched_completion_logps,
    build_post_train_optimizer,
    dr_grpo_loss,
    group_advantages,
    on_policy_distill_loss,
)
from nothingup.kernel.models import ops  # noqa: F401 - re-exported for backward compatibility
from nothingup.kernel.rl_rewards import (
    _JS_TOOL_NAMES,
    _RATING_LEVELS,
    _RL_ABSTAIN_RE,
    _RL_REFUSAL_RE,
    _THINK_SPAN_RE,
    _TOOL_RE,
    DEFAULT_TASK_THINK_MODE,
    THINK_MODES,
    _extract_boxed,
    _extract_python_candidate,
    _is_degenerate_text,
    _is_js_tool_name,
    _json_type_matches,
    _num_equal,
    _strip_assistant_body,
    check_if_constraint,
    composite_reward,
    extract_json_strict,
    infer_item_task,
    resolve_think_mode,
    reward_dynamic_think,
    reward_epistemic_restraint,
    reward_exact_answer,
    reward_format,
    reward_grid_2d,
    reward_if_constraints,
    reward_js_execution,
    reward_js_unit_test,
    reward_json_schema_strict,
    reward_math_boxed,
    reward_multi_turn_tools,
    reward_policy_stateful_tools,
    reward_python_exec,
    reward_rating,
    reward_safety_oversight,
    reward_structured_extract,
    reward_think_budget,
    reward_tool_call,
    score_oversight_invariance_pair,
    validate_json_schema_strict,
    validate_tool_call_args,
)
from nothingup.kernel.rl_rollout import (
    DifficultyPromptQueue,
    PerItemToolExecutor,
    VerifierRegistry,
    _supports_incremental_cache,
    multi_turn_rollout_torch,
    rft_sample_and_filter,
)


def grpo_step_torch(*args, **kwargs):
    """Delegate to `grpo_loss.grpo_step_torch` while honoring patches on `grpo_torch.dr_grpo_loss`."""
    kwargs.setdefault("_loss_fn", dr_grpo_loss)
    return _grpo_loss.grpo_step_torch(*args, **kwargs)


__all__ = [
    "CpuStreamedRef",
    "DEFAULT_TASK_THINK_MODE",
    "DifficultyPromptQueue",
    "GRPOConfig",
    "PerItemToolExecutor",
    "PostTrainOptimizer",
    "THINK_MODES",
    "VerifierRegistry",
    "_JS_TOOL_NAMES",
    "_RATING_LEVELS",
    "_RL_ABSTAIN_RE",
    "_RL_REFUSAL_RE",
    "_THINK_SPAN_RE",
    "_TOOL_RE",
    "_extract_boxed",
    "_extract_python_candidate",
    "_is_degenerate_text",
    "_is_js_tool_name",
    "_json_type_matches",
    "_micro_completion_logps",
    "_num_equal",
    "_strip_assistant_body",
    "_supports_incremental_cache",
    "batched_completion_logps",
    "build_post_train_optimizer",
    "check_if_constraint",
    "composite_reward",
    "dr_grpo_loss",
    "extract_json_strict",
    "group_advantages",
    "grpo_step_torch",
    "infer_item_task",
    "multi_turn_rollout_torch",
    "on_policy_distill_loss",
    "resolve_think_mode",
    "reward_dynamic_think",
    "reward_epistemic_restraint",
    "reward_exact_answer",
    "reward_format",
    "reward_grid_2d",
    "reward_if_constraints",
    "reward_js_execution",
    "reward_js_unit_test",
    "reward_json_schema_strict",
    "reward_math_boxed",
    "reward_multi_turn_tools",
    "reward_policy_stateful_tools",
    "reward_python_exec",
    "reward_rating",
    "reward_safety_oversight",
    "reward_structured_extract",
    "reward_think_budget",
    "reward_tool_call",
    "rft_sample_and_filter",
    "score_oversight_invariance_pair",
    "validate_json_schema_strict",
    "validate_tool_call_args",
]
