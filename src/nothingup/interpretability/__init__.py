"""Production interpretability & mechanistic gate package for `nothingup-engine`.

Self-contained (zero dependency on `studies/`), supporting both dense hulls (`Ned Kelly`,
`Ostrom`) and `Synthesis-1B-X` (`MoE`, `Engram`, `mHC`, `Per-Stream AttnRes`, `DiffAttn`,
`DeltaProduct`, `Titans`, `MoR`, `MTP=4`).
"""

from nothingup.interpretability.cammarata import (
    compute_cammarata_brain_state,
    evaluate_prompt_choice_crystallization,
    evaluate_rlvr_crystallization_gate,
    run_cleanliness_gate,
)
from nothingup.interpretability.data_debug import (
    identify_culprit_pairs,
    predict_preference_shifts,
    run_pre_posttrain_gate,
)
from nothingup.interpretability.ember import (
    EmberSteeringHook,
    fold_orthogonal_ablation_into_weights,
    restore_folded_weights,
)
from nothingup.interpretability.gates import estimate_active_params, run_lifecycle_gates
from nothingup.interpretability.manifolds_crosscoder import (
    BatchTopKCrosscoder,
    BatchTopKSAE,
    audit_concept_manifolds,
    classify_features,
    compute_exclusivity_profile,
    evaluate_sae_ce_recovery,
    train_crosscoder,
    train_sae,
)
from nothingup.interpretability.shaping_probes import (
    HybridPass2WatchdogProbe,
    audit_probe_circumvention,
    train_mechanistic_shaping,
)
from nothingup.interpretability.spd import (
    SPDLayerSuite,
    SPDLinear,
    capture_module_inputs,
    compare_spd_to_native_neurons,
)

__all__ = [
    "BatchTopKCrosscoder",
    "BatchTopKSAE",
    "EmberSteeringHook",
    "HybridPass2WatchdogProbe",
    "SPDLayerSuite",
    "SPDLinear",
    "audit_concept_manifolds",
    "audit_probe_circumvention",
    "capture_module_inputs",
    "classify_features",
    "compare_spd_to_native_neurons",
    "compute_cammarata_brain_state",
    "compute_exclusivity_profile",
    "estimate_active_params",
    "evaluate_prompt_choice_crystallization",
    "evaluate_rlvr_crystallization_gate",
    "evaluate_sae_ce_recovery",
    "fold_orthogonal_ablation_into_weights",
    "identify_culprit_pairs",
    "predict_preference_shifts",
    "restore_folded_weights",
    "run_cleanliness_gate",
    "run_lifecycle_gates",
    "run_pre_posttrain_gate",
    "train_crosscoder",
    "train_mechanistic_shaping",
    "train_sae",
]
