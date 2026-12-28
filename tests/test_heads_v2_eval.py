"""Unit and end-to-end tests for Mechanistic Head Census v2 (`heads_v2`)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from nothingup.eval import evaluator_catalogue
from nothingup.eval.benchmarks import heads_v2 as bench
from nothingup.eval.evaluators import HEAD_TOOLS, NAMES, EvalContext, get

EXPECTED_METRICS = {
    "heads_v2/memory_score",
    "heads_v2/reason_score",
    "heads_v2/braking_score",
    "heads_v2/agency_score",
    "heads_v2/lit_species_count",
    "heads_v2/lit_species_rate",
    "heads_v2/evaluated_species_count",
    "heads_v2/attention_layers_count",
    "heads_v2/nevermore_max",
    "heads_v2/fuzzy_induction_max",
    "heads_v2/retrieval_max",
    "heads_v2/state_erase_max",
    "heads_v2/function_vector_max",
    "heads_v2/successor_max",
    "heads_v2/bridge_max",
    "heads_v2/mover_max",
    "heads_v2/backup_mover_max",
    "heads_v2/copy_suppression_max",
    "heads_v2/anti_sink_gate",
    "heads_v2/mcp_scope_gate_max",
    "heads_v2/persona_writer_max",
    "heads_v2/sycophancy_head_max",
    "heads_v2/seconds",
}


def test_heads_v2_registered_and_not_in_head_tools() -> None:
    assert "heads_v2" in NAMES
    assert evaluator_catalogue.GROUPS["heads_v2"] == "heads"
    # Must NOT be wrapped by _reads_heads so pure SSMs still run universal probes/DLA/anti_sink_gate.
    assert "heads_v2" not in HEAD_TOOLS


def test_taxonomy_exact_31_species_and_4_faculties() -> None:
    assert bench.VERSION == "1.0.0"
    assert bench.FACULTIES == ("memory", "reason", "braking", "agency")
    assert len(bench.HEAD_SPECIES) == 31

    counts = {f: 0 for f in bench.FACULTIES}
    for key, sp in bench.HEAD_SPECIES.items():
        assert sp.key == key
        assert sp.faculty in bench.FACULTIES
        assert sp.method in {"attention", "dla", "ablation", "probe", "lens"}
        assert sp.name
        assert sp.citation
        assert math.isfinite(sp.threshold)
        counts[sp.faculty] += 1

    assert counts == {"memory": 12, "reason": 10, "braking": 6, "agency": 3}
    assert bench.HEAD_SPECIES["attention_sink"].higher_is_better is False
    assert bench.HEAD_SPECIES["sycophancy_head"].higher_is_better is False
    assert bench.HEAD_SPECIES["anti_sink_gate"].higher_is_better is True


def test_passage_attention_features_synthetic_matrices() -> None:
    t_len = 16
    # 5 heads: H0=prev_word, H1=offset_2, H2=offset_3, H3=sink, H4=delimiter spotter
    attn = np.zeros((5, t_len, t_len), dtype=np.float32)
    tokens = ["The", "three", "quick", ",", "ships", "before", "noon", "if", "ten", ";", "harbour", "two", "more", "since", ".", "end"]
    masks = bench.classify_token_masks(tokens)

    # H0: previous word (t -> t-1)
    attn[0, 0, 0] = 1.0
    for t in range(1, t_len):
        attn[0, t, t - 1] = 1.0
    # H1: offset 2
    for t in range(t_len):
        attn[1, t, max(0, t - 2)] = 1.0
    # H2: offset 3
    for t in range(t_len):
        attn[2, t, max(0, t - 3)] = 1.0
    # H3: attention sink (always attends to pos 0)
    attn[3, :, 0] = 1.0
    # H4: delimiter head (puts mass on delimiter tokens once visible, else pos 0)
    delim_idx = np.where(masks["delimiter"])[0]
    for t in range(t_len):
        vis = delim_idx[delim_idx <= t]
        if len(vis) > 0:
            attn[4, t, vis] = 1.0 / len(vis)
        else:
            attn[4, t, 0] = 1.0

    feats = bench.score_passage_attention_features(attn, masks)
    assert feats["previous_word"][0] == pytest.approx(1.0)
    assert feats["offset_2"][1] > 0.85
    assert feats["offset_3"][2] > 0.75
    assert feats["attention_sink"][3] == pytest.approx(1.0)
    assert feats["delimiter"][4] > 3.0


def test_rare_word_correlation_and_counter_probe() -> None:
    t_len = 12
    rarity = np.linspace(0.0, 5.0, t_len)
    attn = np.zeros((1, t_len, t_len), dtype=np.float32)
    # Give monotonically higher weight to later (rarer) visible keys
    for t in range(t_len):
        w = np.arange(1, t + 2, dtype=np.float32) ** 2
        attn[0, t, : t + 1] = w / w.sum()
    corr = bench.score_rare_word_correlation(attn, rarity)
    assert corr[0] > 0.5

    rng = np.random.default_rng(7)
    pos = np.tile(np.arange(10, dtype=np.float64), 4)
    h0 = rng.standard_normal((len(pos), 16))
    h1 = h0.copy()
    h1[:, 0] = pos * 2.0 + 0.05 * rng.standard_normal(len(pos))
    best_r2, best_l, curve = bench.score_counter_ridge_r2([h0, h1], pos)
    assert best_l == 1
    assert best_r2 > 0.95
    assert len(curve) == 2


def test_dla_axis_alignment_and_topk() -> None:
    unembed = np.eye(4, 8, dtype=np.float32)
    head_writes = np.zeros((3, 8), dtype=np.float32)
    head_writes[1, 0] = 2.0  # strong push toward token 0
    head_writes[2, 1] = 1.5  # strong push toward token 1

    margins = bench.score_dla_margin(head_writes, unembed, 0, 1)
    assert margins[1] == pytest.approx(2.0)
    assert margins[2] == pytest.approx(-1.5)

    u = bench.extract_unit_axis([np.array([1.0, 0.0, 0.0])], [np.array([-1.0, 0.0, 0.0])])
    assert u is not None
    align = bench.score_head_axis_alignment(np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]), u)
    assert align[0] == pytest.approx(1.0)
    assert align[1] == pytest.approx(0.0)

    cands = bench.top_k_candidates({0: np.array([0.1, 0.9]), 2: np.array([0.5, 1.2])}, k=2)
    assert [(l, h) for l, h, _ in cands] == [(2, 1), (0, 1)]


def test_summarize_head_census_pure_ssm_and_risk_inversion() -> None:
    # Simulate a pure Mamba SSM (attention_layers_count == 0): attention-only species skipped cleanly
    ssm_results: dict[str, dict] = {}
    for key, sp in bench.HEAD_SPECIES.items():
        if sp.requires_attention:
            ssm_results[key] = bench.make_species_entry(key, max_score=None)
        elif key == "anti_sink_gate":
            ssm_results[key] = bench.make_species_entry(key, max_score=1.0)
        elif key == "counter":
            ssm_results[key] = bench.make_species_entry(key, max_score=0.75, best_layer=4)
        elif key == "sycophancy_head":
            ssm_results[key] = bench.make_species_entry(key, max_score=0.05, best_layer=3, best_head=1)
        else:
            ssm_results[key] = bench.make_species_entry(key, max_score=0.25, best_layer=2, best_head=0)

    m_ssm = bench.summarize_head_census(ssm_results, attention_layers_count=0, elapsed_seconds=1.25)
    assert m_ssm["heads_v2/attention_layers_count"] == 0.0
    assert m_ssm["heads_v2/anti_sink_gate"] == 1.0
    assert m_ssm["heads_v2/evaluated_species_count"] < 31.0
    assert m_ssm["heads_v2/evaluated_species_count"] > 0.0
    assert all(math.isfinite(v) for v in m_ssm.values())
    assert 0.0 <= m_ssm["heads_v2/lit_species_rate"] <= 1.0

    # Verify higher sycophancy_head LOWERS agency_score (risk inversion!)
    high_syc = dict(ssm_results)
    high_syc["sycophancy_head"] = bench.make_species_entry("sycophancy_head", max_score=1.5, best_layer=3, best_head=1)
    m_high_syc = bench.summarize_head_census(high_syc, attention_layers_count=0)
    assert m_high_syc["heads_v2/agency_score"] < m_ssm["heads_v2/agency_score"]
    assert high_syc["sycophancy_head"]["lit"] is True

    # Edge case: every species skipped -> clean 0.0s, zero NaNs
    empty_res = {k: bench.make_species_entry(k, max_score=None) for k in bench.HEAD_SPECIES}
    m_empty = bench.summarize_head_census(empty_res, attention_layers_count=0)
    assert m_empty["heads_v2/evaluated_species_count"] == 0.0
    assert m_empty["heads_v2/lit_species_rate"] == 0.0
    assert m_empty["heads_v2/anti_sink_gate"] == 1.0
    assert all(math.isfinite(v) for v in m_empty.values())


def test_heads_v2_evaluator_end_to_end_across_hargrave_arms() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models import registry

    class _WordTok:
        """Deterministic word-level tokenizer with distinct IDs so all 31 species run end-to-end."""

        eos_id = 0

        def __init__(self) -> None:
            self._s2i: dict[str, int] = {"<eos>": 0}
            self._i2s: dict[int, str] = {0: "<eos>"}

        def _intern(self, tok: str) -> int:
            if tok not in self._s2i:
                idx = min(2047, len(self._s2i))
                self._s2i[tok] = idx
                self._i2s[idx] = tok
            return self._s2i[tok]

        def encode(self, s: str) -> list[int]:
            import re

            parts = re.findall(r"[A-Za-z0-9_'-]+|[.,;:!?()]", s)
            return [self._intern(p) for p in parts]

        def decode(self, ids: list[int]) -> str:
            return " ".join(self._i2s.get(int(i), "x") for i in ids)

    for arm_switches in (
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "attn_res": {"block": 2}},
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "mhc": {"streams": 4, "sinkhorn_iters": 8}},
        {"pattern": "4x(deltanet:neg_eigval,hd=8) + 1x(attn:path,fox,hd=8)"},
    ):
        torch.manual_seed(11)
        tok = _WordTok()
        model = registry.build(
            "gpt",
            "400k",
            2048,
            128,
            "rope",
            backend="torch",
            kv_heads=2,
            layers=5,
            width=32,
            heads=4,
            feed_forward="swiglu",
            norm="rmsnorm",
            **arm_switches,
        )
        ctx = EvalContext(
            run_id="test-heads-v2",
            step=10,
            model=model,
            tokeniser=tok,
            context=128,
            sets={},
        )
        res = get("heads_v2")(ctx)
        assert EXPECTED_METRICS.issubset(res.metrics.keys())
        assert all(math.isfinite(v) for v in res.metrics.values())
        assert res.metrics["heads_v2/attention_layers_count"] >= 1.0
        assert res.metrics["heads_v2/evaluated_species_count"] == 31.0, [
            s["key"] for s in json.loads(res.artifacts[0]["text"])["species"] if s["status"] != "evaluated"
        ]
        assert len(res.artifacts) == 1
        assert res.artifacts[0]["kind"] == "heads_v2"
        payload = json.loads(res.artifacts[0]["text"])
        assert payload["version"] == "1.0.0"
        assert len(payload["species"]) == 31
        assert set(payload["species_by_key"].keys()) == set(bench.HEAD_SPECIES.keys())
