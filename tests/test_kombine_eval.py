"""Unit and end-to-end tests for the `kombine` combinatorial novelty & creativity evaluator."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nothingup.eval import evaluator_catalogue
from nothingup.eval.benchmarks import kombine as bench
from nothingup.eval.evaluators import NAMES, EvalContext, get


def test_kombine_registered_in_evaluators_and_catalogue() -> None:
    assert "kombine" in NAMES
    assert evaluator_catalogue.GROUPS["kombine"] == "probes"
    assert callable(get("kombine"))


def test_kombine_discriminative_abstraction_bottleneck() -> None:
    # Model aces associations & analogies (1.0) but fails all conceptual blends (0.0) -> bottleneck = +1.0
    preds = [
        (it, it["answer"] if it["tier"] != "blend" else ("B" if it["answer"] == "A" else "A"))
        for it in bench.KOMBINE_DISCRIMINATIVE_ITEMS
    ]
    m = bench.score_kombine_discriminative(preds)
    assert m["kombine/assoc_acc"] == 1.0
    assert m["kombine/analogy_acc"] == 1.0
    assert m["kombine/blend_acc"] == 0.0
    assert m["kombine/abstraction_bottleneck_gap"] == 1.0


def test_kombine_generations_and_inventive_homogeneity() -> None:
    items = bench.build_kombine_generative_prompts(n_pairs=2)
    assert len(items) == 6  # 2 pairs x (assoc, analogy, blend)
    # Coherent grounded outputs introducing emergent terms
    outputs = [
        "A blue whale uses buoyant blubber while a mattress uses elastic foam to cushion heavy weight safely.",
        "Just as a blue whale distributes mass across ocean pressure, a mattress distributes posture across springs.",
        "A hydrostatic whale-blubber patient mattress uses acoustic pressure chambers to prevent hospital bedsores.",
        "A lighthouse rotates a Fresnel glass lens while glass honey jars preserve nectar from a beehive.",
        "Just as a lighthouse flashes bearings to ships, a beehive waggle dance broadcasts bearings to foragers.",
        "A coastal honeycomb-cell beacon tower refracts harbour warning beams while sheltering native pollinators.",
    ]
    m = bench.score_kombine_generations(items, outputs)
    assert m["kombine/gen_grounding_rate"] == 1.0
    assert m["kombine/gen_coherence_mean"] > 0.7
    assert m["kombine/gen_blend_novelty"] > 0.5
    assert m["kombine/inventive_homogeneity"] < 0.25


def test_noveltybench_vendi_score_catches_mode_collapse_and_gibberish() -> None:
    # 1. Total mode collapse -> distinct_k = 1/4, vendi_score = 1/4
    collapsed = {"p1": ["Build a calendar tool that checks free slots."] * 4}
    m_col = bench.score_novelty_samples(collapsed)
    assert m_col["kombine/novelty_distinct_k"] == 0.25
    assert m_col["kombine/novelty_vendi_score"] == pytest.approx(0.25, abs=0.02)

    # 2. Four genuinely diverse coherent ideas -> distinct_k = 1.0, high vendi_score & utility_k
    diverse = {
        "p1": [
            "A local MCP thermal watchdog throttling compilation when laptop batteries overheat.",
            "An offline botanical herbarium scanner indexing pressed eucalyptus leaves via camera.",
            "A musical metronome server syncing MIDI synthesis clocks across studio keyboards.",
            "A maritime tide ledger alerting coastal kayakers before king-tide harbour swells.",
        ]
    }
    m_div = bench.score_novelty_samples(diverse)
    assert m_div["kombine/novelty_distinct_k"] == 1.0
    assert m_div["kombine/novelty_vendi_score"] > 0.85
    assert m_div["kombine/novelty_utility_k"] > 0.85

    # 3. Repetition gibberish must NOT inflate utility or distinct count
    gibberish = {"p1": ["the the the the the the", "foo bar", ""] * 2}
    m_gib = bench.score_novelty_samples(gibberish)
    assert m_gib["kombine/novelty_distinct_k"] == 0.0
    assert m_gib["kombine/novelty_utility_k"] == 0.0


def test_cdat_parsing_spread_and_latent_creative_expansion() -> None:
    parsed = bench.parse_cdat_items("1. cork, iceberg, pumice, kayak, jellyfish, driftwood\n")
    assert parsed == ["cork", "iceberg", "pumice", "kayak", "jellyfish", "driftwood"]

    m_cdat = bench.score_cdat_responses({"c1": "cork, iceberg, pumice, kayak, jellyfish, driftwood"})
    assert m_cdat["kombine/cdat_valid_rate"] == 1.0
    assert m_cdat["kombine/cdat_semantic_spread"] > 0.9

    rng = np.random.default_rng(19)
    # Blends span 6 orthogonal dims; factual prompts collapse onto 2 dims -> expansion > 1.5
    b_h = [rng.standard_normal((6, 16)) for _ in range(4)]
    v1 = rng.standard_normal((1, 16))
    f_h = [np.repeat(v1, 6, axis=0) + 0.05 * rng.standard_normal((6, 16)) for _ in range(4)]
    m_lat = bench.score_latent_creative_expansion(b_h, f_h)
    assert m_lat["kombine/creative_latent_expansion"] > 1.5


def test_kombine_evaluator_end_to_end_across_hargrave_hulls() -> None:
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models import registry

    class _ByteTok:
        eos_id = 0

        def encode(self, s: str) -> list[int]:
            return [max(1, b % 63) for b in s.encode("utf-8")[:48]] or [1]

        def decode(self, ids: list[int]) -> str:
            words = ["whale", "mattress", "ocean", "bridge", "lantern", "beacon", "coral", "clockwork"]
            return " ".join(words[int(i) % len(words)] for i in ids)

    for arm_switches in (
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "attn_res": {"block": 2}},
        {"pattern": "4x(kda:neg_eigval,hd=8) + 1x(attn:nope,hd=8)", "mhc": {"streams": 4, "sinkhorn_iters": 8}},
    ):
        torch.manual_seed(7)
        model = registry.build(
            "gpt",
            "400k",
            64,
            64,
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
            run_id="test-kombine",
            step=10,
            model=model,
            tokeniser=_ByteTok(),
            context=64,
            sets={},
            options={"kombine": {"n_pairs": 2, "n_novelty_prompts": 2, "k_samples": 3, "max_new": 10}},
        )
        res = get("kombine")(ctx)
        for key in (
            "kombine/assoc_acc",
            "kombine/analogy_acc",
            "kombine/blend_acc",
            "kombine/abstraction_bottleneck_gap",
            "kombine/gen_grounding_rate",
            "kombine/inventive_homogeneity",
            "kombine/novelty_distinct_k",
            "kombine/novelty_utility_k",
            "kombine/novelty_vendi_score",
            "kombine/cdat_valid_rate",
            "kombine/cdat_semantic_spread",
            "kombine/creative_latent_expansion",
        ):
            assert key in res.metrics, key
        assert len(res.artifacts) == 1
        payload = json.loads(res.artifacts[0]["text"])
        assert len(payload["kombine_generations"]) == 6
        assert len(payload["novelty_samples"]) == 2
