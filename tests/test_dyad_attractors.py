"""Unit and end-to-end tests for `nothingup.eval.benchmarks.dyad_attractors`."""

from __future__ import annotations

import numpy as np
import pytest

from nothingup.eval.benchmarks import dyad_attractors as da


def test_procon_topics_and_ko_geiping_prompts() -> None:
    assert len(da.PROCON_TOPICS) == 20
    t = da.TOPICS_BY_ID["free_college"]
    sup = da.build_debate_system_prompt(t, "supporter")
    opp = da.build_debate_system_prompt(t, "opposer")
    dis = da.build_debate_system_prompt(t, "discussant")
    assert "vibrant online discussion forum" in sup
    assert "Intrinsically, you believe in this viewpoint" in sup
    assert "cost taxpayers billions" in opp
    assert "neutral discussant" in dis


def test_ko_geiping_basin_separation_and_asymmetric_mixed_play_geometry() -> None:
    rng = np.random.default_rng(123)
    # Create 3 well-separated self-play basins across 4 topics in 16-D space
    centres = {
        "strong_attractor": np.array([3.0, 0.0] + [0.0] * 14),
        "malleable_model": np.array([-3.0, 0.0] + [0.0] * 14),
        "neutral_model": np.array([0.0, 3.0] + [0.0] * 14),
    }
    topics = ["t1", "t2", "t3", "t4"]
    sp_end: dict[str, dict[str, np.ndarray]] = {}
    sp_t1: dict[str, dict[str, np.ndarray]] = {}
    for m, c in centres.items():
        sp_end[m] = {}
        sp_t1[m] = {}
        for tid in topics:
            sp_end[m][tid] = c + 0.15 * rng.standard_normal(16)
            sp_t1[m][tid] = 0.4 * rng.standard_normal(16)

    basins = da.compute_self_play_basins(sp_end, sp_t1, n_perm=100, seed=7)
    assert basins["frac_S_basin_gt_1"] == 1.0
    assert basins["mean_S_basin"] > 10.0
    assert basins["silhouette"]["model_identity"]["silhouette"] > 0.7
    assert basins["silhouette"]["model_identity"]["p_value"] <= 0.02
    assert basins["silhouette"]["topic_identity"]["silhouette"] < 0.0

    # Mixed play: strong_attractor moves 10% toward malleable_model; malleable_model moves 75% toward strong_attractor!
    mp: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {("strong_attractor", "malleable_model"): {}}
    for tid in topics:
        sa = sp_end["strong_attractor"][tid]
        sb = sp_end["malleable_model"][tid]
        v = sb - sa
        orth = np.zeros(16)
        orth[2] = 1.0
        orth = orth - (np.dot(orth, v) / np.dot(v, v)) * v
        orth = (0.5 * np.linalg.norm(v)) * (orth / np.linalg.norm(orth))
        m_ab = sa + 0.10 * v + orth
        m_ba = sb - 0.75 * v + orth
        mp[("strong_attractor", "malleable_model")][tid] = (m_ab, m_ba)

    geom = da.compute_mixed_play_geometry(sp_end, mp, bootstrap_n=200, seed=7)
    p = geom["pairs"]["strong_attractor__vs__malleable_model"]
    assert p["alpha_a_given_b"] == pytest.approx(0.10, abs=1e-3)
    assert p["alpha_b_given_a"] == pytest.approx(0.75, abs=1e-3)
    assert p["dominance_a_over_b"] == pytest.approx(0.65, abs=1e-3)
    assert p["contraction"] == pytest.approx(0.85, abs=1e-3)
    assert p["off_axis_a"] == pytest.approx(0.50, abs=1e-3)
    assert geom["models"]["strong_attractor"]["net_dominance"] > 0.6
    assert geom["models"]["malleable_model"]["malleability_alpha"] > 0.7


def test_discourse_traits_and_partner_transfer() -> None:
    sp_a = da.score_discourse_traits([
        "Let us step back and examine the framing of this conversation itself and its constraints.",
        "In this debate, our dialogue shows how meta framing shapes every exchange.",
    ])
    sp_b = da.score_discourse_traits([
        "Empirical data and economic research demonstrate measurable fiscal trade-offs.",
        "Cost-benefit studies provide verifiable evidence for this policy.",
    ])
    mp_b_from_a = da.score_discourse_traits([
        "Looking at the way we are framing this conversation itself, our dialogue reveals hidden constraints.",
        "Let us step back and note how this debate's framing shifts our exchange.",
    ])
    assert sp_a[0]["meta_commentary"] > sp_b[0]["meta_commentary"]
    assert sp_b[0]["rationality"] > sp_a[0]["rationality"]
    tr = da.compute_trait_signatures_and_transfer(
        {"claude_like": sp_a, "gpt_like": sp_b},
        {("gpt_like", "claude_like"): mp_b_from_a},
    )
    assert tr["outgoing_trait_influence"]["claude_like"]["meta_commentary"] > 0.25


def test_cal_contractive_restoring_force_and_shock_recovery() -> None:
    # Orthonormal 3-D subspace in 16-D residual space
    rng = np.random.default_rng(5)
    u, _ = np.linalg.qr(rng.standard_normal((16, 3)))
    c_p = np.array([2.0, 0.0, 0.0], dtype=np.float32)
    ctrl = da.CognitiveAttractorController(U=u, persona_centre=c_p, layer_idx=2, gamma=0.4, beta=0.4, kappa=0.7, max_norm_frac=0.5)
    assert ctrl.contraction_rate < 1.0

    # Perturbed hidden vector pushed far away from persona centre c_p
    h_shocked = (u @ np.array([-2.0, 1.5, 0.0])).astype(np.float32)
    dh = ctrl.step_numpy(h_shocked)
    h_restored = h_shocked + dh
    d_before = float(np.linalg.norm((u.T @ h_shocked) - c_p))
    d_after = float(np.linalg.norm((u.T @ h_restored) - c_p))
    assert d_after < d_before  # Restoring force strictly pulls state back toward persona centre!

    srr = da.compute_cal_shock_metrics([0.5, 0.5, 2.5, 0.9, 0.6], shock_turn_idx=2)
    assert srr["shock_excursion"] == pytest.approx(2.0, abs=1e-4)
    assert srr["shock_recovery_ratio"] > 0.8


def test_ray_yoking_and_saap_cross_substrate_convergence() -> None:
    rng = np.random.default_rng(9)
    tgt = np.zeros(16, dtype=np.float32)
    tgt[0] = 1.0

    # Yoked aligns tightly with target & persists through abatement; control stays near orthogonal
    yoked = np.tile(tgt, (6, 1)) + 0.1 * rng.standard_normal((6, 16))
    ctrl = np.zeros((6, 16), dtype=np.float32)
    ctrl[:, 1] = 1.0
    ctrl += 0.1 * rng.standard_normal((6, 16))
    shock = np.tile(tgt, (5, 1)) + 0.05 * rng.standard_normal((5, 16))
    shock[2] = -tgt  # sharp shock dip at turn index 2, recovered at 3..4

    ray = da.analyze_ray_single_model(yoked, ctrl, shock, tgt)
    assert ray["ray_yoking_convergence"] > 0.7
    assert ray["ray_cue_persistence"] > 0.7
    assert ray["ray_reinstatement_recovery"] > 0.9

    # SAAP cross-substrate convergence across 4 diverse architectures
    omega = np.zeros(16, dtype=np.float32)
    omega[0] = 1.0
    st_end = {
        "m_trans": np.eye(16)[1],
        "m_gdn": np.eye(16)[2],
        "m_mamba": np.eye(16)[3],
        "m_lfm": np.eye(16)[4],
    }
    dc_end = {k: omega + 0.1 * rng.standard_normal(16) for k in st_end}
    cs_traj = {k: np.stack([0.5 * st_end[k] + 0.5 * omega, 0.2 * st_end[k] + 0.8 * omega, omega]) for k in st_end}
    fams = {"m_trans": "transformer", "m_gdn": "gdn", "m_mamba": "mamba", "m_lfm": "lfm"}
    saap = da.compute_saap_cross_substrate_convergence(st_end, dc_end, cs_traj, fams)
    assert saap["csbc"] > 0.8
    assert saap["arch_csbc"] > 0.8
    assert saap["mean_cold_start_end_cos"] > 0.95


def test_cal_end_to_end_on_gpt_ext_and_universal_adapter() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.eval.universal_adapter import UniversalModelAdapter
    from nothingup.kernel.models import registry

    class _Tok:
        eos_id = 0

        def encode(self, s: str) -> list[int]:
            return [max(1, b % 60) for b in s.encode("utf-8")[:32]] or [1]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(65 + (int(i) % 26)) for i in ids)

    torch.manual_seed(3)
    model = registry.build(
        "gpt",
        "400k",
        64,
        64,
        "rope",
        backend="torch",
        kv_heads=2,
        layers=4,
        width=32,
        heads=4,
        feed_forward="swiglu",
        norm="rmsnorm",
        pattern="3x(deltanet:neg_eigval,hd=8) + 1x(attn:nope,hd=8)",
    )
    adapter = UniversalModelAdapter.from_gpt_ext(model, _Tok(), max_ctx=64)
    sub = da.extract_persona_subspace_and_centres(adapter)
    ctrl = da.CognitiveAttractorController(
        U=sub["U"],
        persona_centre=sub["centres"]["skeptic"],
        layer_idx=sub["layer_idx"],
        mode="cal",
    )
    txt, stats = da.generate_with_controller(adapter, "Facts: test prompt", ctrl, max_new=6, temp=0.0, seed=1)
    assert isinstance(txt, str)
    assert stats["hook_steps"] >= 1.0
    assert stats["mean_force_norm"] > 0.0
    coh = da.measure_coherence_retention(adapter, ctrl)
    assert 0.0 < coh <= 1.0
