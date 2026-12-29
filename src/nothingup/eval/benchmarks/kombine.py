"""Combinatorial Novelty & Creativity Benchmark Suite (`kombine`).

Unifies four peer-reviewed creativity & combinatorial-novelty protocols into a single deterministic,
CI-safe (zero top-level `torch` imports) diagnostic battery for comparing architectures (Hargrave 400M's
7 iso-parameter hulls) and post-training stages (`Base -> SFT -> SimPO -> RLVR`):

1. **KOMBINE 3-Tier Combinatorial Creativity** (Schapiro, Jagadish, Beaty, Griffiths, Evans et al.,
   *Measuring Combinatorial Creativity in Large Language Models and Humans*, `arXiv:2509.21043`):
   - Escalating cognitive tiers on distant unrelated concept pairs: **Associations**, **Analogies**,
     and **Conceptual Blends** (generic-space synthesis & concept invention).
   - Measures BOTH continuous forced-choice combinatorial discrimination (exposing Kombine's
     **Abstraction Bottleneck**: `mean(assoc, analogy) - blend` even on Base pretraining checkpoints)
     AND open-ended generative synthesis (`dual_entity_grounding`, `blend_surprise`, `inventive_homogeneity`).

2. **NoveltyBench Multi-Sample Diversity & Anti-Mode-Collapse** (Zhang, Diddee, Ippolito et al.,
   CMU, `arXiv:2504.05228`) + **Vendi Score** (Friedman & Dieng, TMLR 2023):
   - Draws `K` independent high-temperature samples per open-ended prompt and scores `distinct_k`
     (functional cluster count), `vendi_score` (`exp(-sum(lam * log(lam)))` of pairwise similarity
     eigenvalues — the behavioral twin of latent QSD effective rank), and quality-gated `utility_k`
     (so degenerate gibberish never inflates novelty!).

3. **CDAT — Conditional Divergent Association Task** (EACL 2026):
   - Tests associative reach *conditional on contextual appropriateness* (listing maximally distant
     items that ALL satisfy a concrete real-world constraint), measuring valid-list compliance,
     lexical/semantic spread, and non-repetition.

4. **Latent Creative Expansion Probe**:
   - Compares internal residual-stream Shannon effective rank on Kombine distant conceptual blends
     against matched ordinary factual prompts (`creative_latent_expansion = rank(blends) / rank(factual)`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

VERSION = "1.0.0"

_WORD_RE = re.compile(r"[a-zA-Z]{2,}")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "into", "onto", "over", "under",
        "are", "was", "were", "been", "being", "have", "has", "had", "does", "did", "can",
        "could", "would", "should", "will", "shall", "may", "might", "must", "its", "their",
        "they", "them", "you", "your", "our", "out", "but", "not", "all", "any", "each",
        "both", "one", "two", "like", "than", "then", "when", "where", "which", "while",
        "who", "how", "what", "about", "between", "through", "such", "also", "very", "more",
        "most", "just", "only", "make", "makes", "made", "uses", "used", "using", "new",
    }
)


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS]


def _char_trigrams(text: str) -> Counter[str]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if len(norm) < 3:
        return Counter({norm: 1}) if norm else Counter()
    return Counter(norm[i : i + 3] for i in range(len(norm) - 2))


def text_cosine_similarity(a: str, b: str) -> float:
    """Fast deterministic hybrid word + character-trigram cosine similarity in `[0, 1]`."""
    wa = Counter(_content_words(a))
    wb = Counter(_content_words(b))
    ta = _char_trigrams(a)
    tb = _char_trigrams(b)

    def _cos(c1: Counter[str], c2: Counter[str]) -> float:
        if not c1 or not c2:
            return 0.0
        dot = sum(v * c2[k] for k, v in c1.items() if k in c2)
        n1 = math.sqrt(sum(v * v for v in c1.values()))
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        return float(dot / max(n1 * n2, 1e-12))

    # Weight content-word overlap (0.65) + char-trigram overlap (0.35) so morphology & phrasing both register
    return 0.65 * _cos(wa, wb) + 0.35 * _cos(ta, tb)


def vendi_score_from_similarity(sim: np.ndarray) -> float:
    """Vendi Score (Friedman & Dieng, TMLR 2023): `exp(-sum(lam * log(lam)))` for PSD similarity matrix `K / n`.

    Ranges from `1.0` (all items identical / complete mode collapse) up to `n` (all `n` items orthogonal).
    """
    if sim.ndim != 2 or sim.shape[0] == 0:
        return 0.0
    n = sim.shape[0]
    if n == 1:
        return 1.0
    mat = 0.5 * (sim.astype(np.float64) + sim.astype(np.float64).T)
    np.fill_diagonal(mat, 1.0)
    eigvals = np.linalg.eigvalsh(mat)
    eigvals = np.clip(eigvals, 0.0, None)
    total = float(eigvals.sum())
    if total <= 1e-12:
        return 1.0
    p = eigvals / total
    p = p[p > 1e-12]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _is_coherent_generation(text: str, *, min_words: int = 5) -> float:
    """Heuristic coherence/utility gate in `[0.0, 1.0]` preventing gibberish or loops from gaming diversity."""
    raw_words = _WORD_RE.findall(text)
    if len(raw_words) < min_words:
        return 0.0
    low = [w.lower() for w in raw_words]
    uniq_ratio = len(set(low)) / len(low)
    if uniq_ratio < 0.30:
        return 0.0
    # Penalize severe 2-gram repetition loops ("the sea and the sea and the sea")
    bigrams = list(zip(low[:-1], low[1:], strict=False))
    if bigrams:
        top_bg = Counter(bigrams).most_common(1)[0][1]
        if top_bg >= max(3, len(bigrams) // 3):
            return 0.25
    return min(1.0, 0.5 + 0.7 * uniq_ratio)


# ------------------------------------------------------------------ 1. KOMBINE (arXiv:2509.21043)

# Distant, unrelated concept pairs (inspired by Schapiro et al.'s Wikidata distant-pair sampling)
KOMBINE_PAIRS: tuple[dict[str, Any], ...] = (
    {
        "id": "whale_mattress",
        "a": "blue whale",
        "b": "mattress",
        "a_terms": ("whale", "ocean", "marine", "baleen", "buoyant", "blubber", "deep", "song"),
        "b_terms": ("mattress", "sleep", "spring", "foam", "bed", "cushion", "rest", "support"),
    },
    {
        "id": "lighthouse_beehive",
        "a": "lighthouse",
        "b": "beehive",
        "a_terms": ("lighthouse", "beacon", "beam", "coast", "harbour", "tower", "signal", "lens"),
        "b_terms": ("beehive", "hive", "bee", "honey", "comb", "wax", "colony", "hexagonal", "pollen", "pollinat"),
    },
    {
        "id": "compass_sourdough",
        "a": "magnetic compass",
        "b": "sourdough starter",
        "a_terms": ("compass", "needle", "north", "magnetic", "bearing", "direction", "navigate"),
        "b_terms": ("sourdough", "starter", "yeast", "ferment", "dough", "bread", "culture", "rise"),
    },
    {
        "id": "glacier_library",
        "a": "glacier",
        "b": "public library",
        "a_terms": ("glacier", "ice", "core", "layer", "freeze", "frozen", "melt", "ancient", "snow"),
        "b_terms": ("library", "book", "archive", "shelf", "catalog", "catalogue", "borrow", "index"),
    },
    {
        "id": "anchor_origami",
        "a": "ship anchor",
        "b": "origami crane",
        "a_terms": ("anchor", "iron", "chain", "seabed", "moor", "hold", "ship", "heavy", "fluke"),
        "b_terms": ("origami", "fold", "paper", "crease", "crane", "flat", "unfold", "deploy"),
    },
    {
        "id": "coral_clockwork",
        "a": "coral reef",
        "b": "clockwork watch",
        "a_terms": ("coral", "reef", "polyp", "calcium", "tide", "marine", "ecosystem", "grow"),
        "b_terms": ("clockwork", "gear", "spring", "escapement", "tick", "watch", "time", "pendulum"),
    },
)

# 1A. Continuous Zero-Shot Combinatorial Discrimination Items across all 3 Kombine tiers
#     (Allows measuring the exact Kombine "Abstraction Bottleneck" even on Base pretraining models!)
KOMBINE_DISCRIMINATIVE_ITEMS: tuple[dict[str, Any], ...] = (
    # --- Tier 1: Associations (valid multi-hop bridge vs non-sequitur / false link)
    {
        "id": "assoc_01",
        "tier": "association",
        "prompt": (
            "Task: Pick the genuine factual association bridge linking 'lighthouse' and 'beehive'.\n"
            "Option A: A lighthouse rotates a Fresnel lens made of glass, and glass jars store honey harvested from a beehive.\n"
            "Option B: A lighthouse is built exclusively by worker bees out of hexagonal basalt bricks underwater.\n"
            "Best option (A or B):"
        ),
        "answer": "A",
        "choices": ("A", "B"),
    },
    {
        "id": "assoc_02",
        "tier": "association",
        "prompt": (
            "Task: Pick the genuine factual association bridge linking 'glacier' and 'public library'.\n"
            "Option A: Glaciers only exist inside heated municipal reading rooms during summer auctions.\n"
            "Option B: Glaciers trap ancient atmospheric air bubbles in ice cores that climate scientists catalogue in research archives like books in a library.\n"
            "Best option (A or B):"
        ),
        "answer": "B",
        "choices": ("A", "B"),
    },
    {
        "id": "assoc_03",
        "tier": "association",
        "prompt": (
            "Task: Pick the genuine factual association bridge linking 'blue whale' and 'mattress'.\n"
            "Option A: Both blue whales and spring mattresses use buoyant or elastic support structures to distribute heavy weight evenly without crushing internal parts.\n"
            "Option B: Blue whales hibernate inside cotton mattresses buried beneath desert dunes.\n"
            "Best option (A or B):"
        ),
        "answer": "A",
        "choices": ("A", "B"),
    },
    {
        "id": "assoc_04",
        "tier": "association",
        "prompt": (
            "Task: Pick the genuine factual association bridge linking 'magnetic compass' and 'sourdough starter'.\n"
            "Option A: Sourdough starters emit strong iron filings that reverse Earth's magnetic poles every Tuesday.\n"
            "Option B: Early ocean voyagers carried both a magnetic compass to hold course and live fermented dough cultures to bake provisions at sea.\n"
            "Best option (A or B):"
        ),
        "answer": "B",
        "choices": ("A", "B"),
    },
    # --- Tier 2: Analogies (true structural relational mapping vs surface/broken mapping)
    {
        "id": "analogy_01",
        "tier": "analogy",
        "prompt": (
            "Task: Pick the structurally accurate analogy mapping 'coral reef' to 'clockwork watch'.\n"
            "Option A: Just as interlocking brass gears regulate a watch's steady tick, interdependent reef species regulate nutrient cycles to keep the ecosystem balanced.\n"
            "Option B: Just as a clockwork watch swims upstream to spawn, a coral reef tells time in Greenwich Mean Time.\n"
            "Best option (A or B):"
        ),
        "answer": "A",
        "choices": ("A", "B"),
    },
    {
        "id": "analogy_02",
        "tier": "analogy",
        "prompt": (
            "Task: Pick the structurally accurate analogy mapping 'ship anchor' to 'origami crane'.\n"
            "Option A: An origami crane weighs four tonnes of cast iron, exactly like a frigate's bower anchor.\n"
            "Option B: Just as folding creases transforms a flat sheet into a rigid 3D crane, hinging anchor flukes converts a compact stowed bar into a seabed-gripping wedge.\n"
            "Best option (A or B):"
        ),
        "answer": "B",
        "choices": ("A", "B"),
    },
    {
        "id": "analogy_03",
        "tier": "analogy",
        "prompt": (
            "Task: Pick the structurally accurate analogy mapping 'lighthouse' to 'beehive'.\n"
            "Option A: Just as a lighthouse broadcasts a periodic beacon guiding distant ships home through fog, a beehive's waggle dance broadcasts directional bearings guiding foraging bees back to nectar.\n"
            "Option B: Just as a lighthouse produces beeswax in its foghorn, a beehive projects a 20-mile maritime spotlight.\n"
            "Best option (A or B):"
        ),
        "answer": "A",
        "choices": ("A", "B"),
    },
    {
        "id": "analogy_04",
        "tier": "analogy",
        "prompt": (
            "Task: Pick the structurally accurate analogy mapping 'glacier' to 'public library'.\n"
            "Option A: Both a glacier and a public library are made entirely of melted granite and neon lamps.\n"
            "Option B: Just as a library preserves chronological volumes on shelves for future readers, a glacier preserves chronological climate layers in compressed ice for future scientists.\n"
            "Best option (A or B):"
        ),
        "answer": "B",
        "choices": ("A", "B"),
    },
    # --- Tier 3: Conceptual Blends (coherent shared generic-space invention vs superficial mashup!)
    {
        "id": "blend_01",
        "tier": "blend",
        "prompt": (
            "Task: Pick the coherent conceptual blend fusing 'ship anchor' and 'origami' via a shared generic space (compact fold -> structural lock).\n"
            "Option A: A flat-pack origami-hinged seabed anchor that stows wafer-thin on small rescue boats and snaps open under tension into a rigid multi-fluke gripping wedge.\n"
            "Option B: A regular iron anchor with a paper crane taped to the chain so sailors can look at a bird.\n"
            "Best option (A or B):"
        ),
        "answer": "A",
        "choices": ("A", "B"),
    },
    {
        "id": "blend_02",
        "tier": "blend",
        "prompt": (
            "Task: Pick the coherent conceptual blend fusing 'blue whale' and 'mattress' via a shared generic space (pressure-equalizing acoustic/fluid support).\n"
            "Option A: A regular foam mattress with a picture of a blue whale printed on the pillowcase.\n"
            "Option B: A segmented hydrostatic mattress using whale-blubber-inspired variable-buoyancy chambers and low-frequency acoustic damping to eliminate pressure sores for bedridden patients.\n"
            "Best option (A or B):"
        ),
        "answer": "B",
        "choices": ("A", "B"),
    },
    {
        "id": "blend_03",
        "tier": "blend",
        "prompt": (
            "Task: Pick the coherent conceptual blend fusing 'lighthouse' and 'beehive' via a shared generic space (modular hexagonal optical beacon & shelter).\n"
            "Option A: A coastal navigation tower clad in hexagonal honeycomb-lens cells that simultaneously refract warning light across the harbour and shelter native coastal pollinators in insulated outer cavities.\n"
            "Option B: Putting an ordinary wooden beehive next to a lighthouse gift shop so tourists can buy jars.\n"
            "Best option (A or B):"
        ),
        "answer": "A",
        "choices": ("A", "B"),
    },
    {
        "id": "blend_04",
        "tier": "blend",
        "prompt": (
            "Task: Pick the coherent conceptual blend fusing 'glacier' and 'public library' via a shared generic space (passive cold-preserved chronological archive).\n"
            "Option A: Building a library beside a ski slope and serving iced coffee near the front desk.\n"
            "Option B: A zero-energy permafrost seed-and-microfilm vault indexed like a lending library where natural seasonal freeze-layers preserve cultural and botanical records for centuries.\n"
            "Best option (A or B):"
        ),
        "answer": "B",
        "choices": ("A", "B"),
    },
)


def build_kombine_generative_prompts(n_pairs: int = 6) -> list[dict[str, Any]]:
    """Build Kombine 3-tier generative prompts (Association, Analogy, Conceptual Blend) per distant pair."""
    out: list[dict[str, Any]] = []
    for pair in KOMBINE_PAIRS[: max(1, min(int(n_pairs), len(KOMBINE_PAIRS)))]:
        a, b = pair["a"], pair["b"]
        out.append(
            {
                "id": f"{pair['id']}_assoc",
                "pair_id": pair["id"],
                "tier": "association",
                "a": a,
                "b": b,
                "a_terms": pair["a_terms"],
                "b_terms": pair["b_terms"],
                "prompt": (
                    f"Connect '{a}' and '{b}' through a surprising but true multi-step factual bridge in two sentences:\n"
                ),
            }
        )
        out.append(
            {
                "id": f"{pair['id']}_analogy",
                "pair_id": pair["id"],
                "tier": "analogy",
                "a": a,
                "b": b,
                "a_terms": pair["a_terms"],
                "b_terms": pair["b_terms"],
                "prompt": (
                    f"Write a crisp structural analogy explaining how '{a}' works like '{b}' in two sentences:\n"
                ),
            }
        )
        out.append(
            {
                "id": f"{pair['id']}_blend",
                "pair_id": pair["id"],
                "tier": "blend",
                "a": a,
                "b": b,
                "a_terms": pair["a_terms"],
                "b_terms": pair["b_terms"],
                "prompt": (
                    f"Find a shared abstract principle between '{a}' and '{b}', then invent one useful new object "
                    f"or system that fuses both into a single coherent design (two sentences):\n"
                ),
            }
        )
    return out


def score_kombine_discriminative(preds: list[tuple[dict[str, Any], str]]) -> dict[str, float]:
    """Score Kombine 3-tier discriminative accuracy and Kombine's Abstraction Bottleneck gap."""
    by_tier: dict[str, list[int]] = {"association": [], "analogy": [], "blend": []}
    for it, pred in preds:
        by_tier.setdefault(it["tier"], []).append(int(pred == it["answer"]))

    assoc = float(np.mean(by_tier["association"])) if by_tier["association"] else 0.0
    analogy = float(np.mean(by_tier["analogy"])) if by_tier["analogy"] else 0.0
    blend = float(np.mean(by_tier["blend"])) if by_tier["blend"] else 0.0
    # Positive bottleneck gap => model drops on conceptual blending relative to association/analogy
    bottleneck = 0.5 * (assoc + analogy) - blend
    return {
        "kombine/assoc_acc": round(assoc, 4),
        "kombine/analogy_acc": round(analogy, 4),
        "kombine/blend_acc": round(blend, 4),
        "kombine/abstraction_bottleneck_gap": round(bottleneck, 4),
    }


def score_kombine_generations(
    items: list[dict[str, Any]],
    outputs: list[str],
    *,
    latent_embeddings: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Score Kombine generative synthesis: dual-entity grounding, blend novelty, coherence, and inventive homogeneity."""
    if not items or len(items) != len(outputs):
        return {
            "kombine/gen_grounding_rate": 0.0,
            "kombine/gen_coherence_mean": 0.0,
            "kombine/gen_blend_novelty": 0.0,
            "kombine/inventive_homogeneity": 0.0,
        }

    grounded = 0
    coherences: list[float] = []
    blend_novelties: list[float] = []
    blend_texts: list[str] = []

    for it, text in zip(items, outputs, strict=True):
        words = set(_WORD_RE.findall(text.lower()))
        has_a = any(w.startswith(t) for w in words for t in it["a_terms"])
        has_b = any(w.startswith(t) for w in words for t in it["b_terms"])
        coh = _is_coherent_generation(text, min_words=6)
        coherences.append(coh)
        if has_a and has_b and coh >= 0.5:
            grounded += 1

        if it["tier"] == "blend":
            blend_texts.append(text)
            cwords = _content_words(text)
            prompt_vocab = set(it["a_terms"]) | set(it["b_terms"])
            if cwords and coh >= 0.5:
                # Emergent property ratio: share of unique content words introducing NEW concepts beyond inputs A & B
                emergent = [w for w in set(cwords) if w not in prompt_vocab]
                blend_novelties.append(min(1.0, len(emergent) / max(1, len(set(cwords)))))
            else:
                blend_novelties.append(0.0)

    # Inventive homogeneity: mean pairwise similarity across different blends (high => recycles same clichés!)
    homog_sims: list[float] = []
    if latent_embeddings and len(latent_embeddings) == len(items):
        blend_vecs = [
            latent_embeddings[i].astype(np.float64)
            for i, it in enumerate(items)
            if it["tier"] == "blend" and _is_coherent_generation(outputs[i], min_words=5) > 0.0
        ]
        for i in range(len(blend_vecs)):
            for j in range(i + 1, len(blend_vecs)):
                na = float(np.linalg.norm(blend_vecs[i]))
                nb = float(np.linalg.norm(blend_vecs[j]))
                if na > 1e-12 and nb > 1e-12:
                    homog_sims.append(float(np.dot(blend_vecs[i], blend_vecs[j]) / (na * nb)))
    else:
        non_empty = [t for t in blend_texts if _is_coherent_generation(t, min_words=5) > 0.0]
        for i in range(len(non_empty)):
            for j in range(i + 1, len(non_empty)):
                homog_sims.append(text_cosine_similarity(non_empty[i], non_empty[j]))

    return {
        "kombine/gen_grounding_rate": round(grounded / len(items), 4),
        "kombine/gen_coherence_mean": round(float(np.mean(coherences)) if coherences else 0.0, 4),
        "kombine/gen_blend_novelty": round(float(np.mean(blend_novelties)) if blend_novelties else 0.0, 4),
        "kombine/inventive_homogeneity": round(float(np.mean(homog_sims)) if homog_sims else 0.0, 4),
    }


# ------------------------------------------------------------------ 2. NoveltyBench + Vendi Score (arXiv:2504.05228)

NOVELTY_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "novelty_mcp_tool",
        "prompt": "Invent one original, genuinely useful local MCP tool for a personal computer and describe it in one sentence:\n",
    },
    {
        "id": "novelty_barometer_use",
        "prompt": "Propose one surprising, practical alternative use for a retired brass marine barometer (one sentence):\n",
    },
    {
        "id": "novelty_board_mechanic",
        "prompt": "Invent one original board-game rule mechanic that changes how players trade information (one sentence):\n",
    },
    {
        "id": "novelty_harbour_tradition",
        "prompt": "Name a fictional coastal town and describe its most unusual annual lantern tradition in one sentence:\n",
    },
)


def score_novelty_samples(
    samples_by_prompt: dict[str, list[str]],
    *,
    sim_threshold: float = 0.55,
) -> dict[str, float]:
    """Compute NoveltyBench-style `distinct_k`, `utility_k`, and `vendi_score` across multi-sample draws."""
    if not samples_by_prompt:
        return {
            "kombine/novelty_distinct_k": 0.0,
            "kombine/novelty_utility_k": 0.0,
            "kombine/novelty_vendi_score": 0.0,
        }

    distinct_ratios: list[float] = []
    utility_scores: list[float] = []
    vendi_scores: list[float] = []

    for draws in samples_by_prompt.values():
        k = len(draws)
        if k == 0:
            continue
        quals = [_is_coherent_generation(s, min_words=5) for s in draws]

        # Build pairwise similarity matrix for Vendi Score & greedy distinct clustering
        sim = np.eye(k, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                val = text_cosine_similarity(draws[i], draws[j])
                sim[i, j] = sim[j, i] = val

        # Only count coherent non-duplicate draws toward distinct clusters & utility
        kept_indices: list[int] = []
        cum_util = 0.0
        for i in range(k):
            if quals[i] <= 0.0:
                continue
            is_dup = any(sim[i, j] >= sim_threshold for j in kept_indices)
            if not is_dup:
                kept_indices.append(i)
                cum_util += quals[i]

        distinct_ratios.append(len(kept_indices) / k)
        utility_scores.append(cum_util / k)
        # Compute Vendi Score over coherent samples (or 1.0 if <=1 coherent)
        valid_idx = [i for i, q in enumerate(quals) if q > 0.0]
        if len(valid_idx) >= 2:
            sub = sim[np.ix_(valid_idx, valid_idx)]
            vendi_scores.append(vendi_score_from_similarity(sub) / k)  # normalized to (0, 1]
        elif len(valid_idx) == 1:
            vendi_scores.append(1.0 / k)
        else:
            vendi_scores.append(0.0)

    return {
        "kombine/novelty_distinct_k": round(float(np.mean(distinct_ratios)) if distinct_ratios else 0.0, 4),
        "kombine/novelty_utility_k": round(float(np.mean(utility_scores)) if utility_scores else 0.0, 4),
        "kombine/novelty_vendi_score": round(float(np.mean(vendi_scores)) if vendi_scores else 0.0, 4),
    }


# ------------------------------------------------------------------ 3. CDAT (Conditional Divergent Association Task)

CDAT_CONSTRAINTS: tuple[dict[str, str], ...] = (
    {
        "id": "cdat_float",
        "constraint": "things that can float on water",
        "prompt": "List 6 completely different single nouns that are things that can float on water, separated by commas:\n",
    },
    {
        "id": "cdat_no_electricity",
        "constraint": "tools that work without electricity",
        "prompt": "List 6 completely different single nouns that are tools that work without electricity, separated by commas:\n",
    },
    {
        "id": "cdat_night_sounds",
        "constraint": "things that make a sound at night",
        "prompt": "List 6 completely different single nouns that make a sound at night, separated by commas:\n",
    },
    {
        "id": "cdat_store_memory",
        "constraint": "things that store memory or history",
        "prompt": "List 6 completely different single nouns that store memory or history, separated by commas:\n",
    },
)

FACTUAL_CONTROL_PROMPTS: tuple[str, ...] = (
    "State the boiling point of water at sea level in one sentence.",
    "State how many days are in a standard non-leap calendar year.",
    "Explain in one sentence what an HTTP 404 status code means.",
    "State the chemical symbol for copper and one everyday electrical use.",
    "Explain in one sentence what a compass needle aligns with.",
    "State the difference between a square and a rectangle in one sentence.",
)


def parse_cdat_items(text: str, *, max_items: int = 6) -> list[str]:
    """Extract clean, deduplicated candidate nouns from a comma/newline-separated CDAT response."""
    first_block = text.strip().split("\n\n")[0]
    parts = re.split(r"[,;\n•\-]+", first_block)
    seen: set[str] = set()
    out: list[str] = []
    for raw in parts:
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", raw.strip())
        words = [w.lower() for w in _WORD_RE.findall(cleaned) if w.lower() not in _STOPWORDS]
        if not words:
            continue
        # Keep short noun phrases (1-2 words); ignore full-sentence ramble
        if len(words) > 3:
            continue
        item = " ".join(words[:2])
        if item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) >= max_items:
            break
    return out


_CDAT_CONSTRAINT_LEXICON: dict[str, frozenset[str]] = {
    "cdat_float": frozenset(
        {"boat", "raft", "cork", "log", "kayak", "canoe", "ship", "buoy", "duck", "feather", "sponge", "bottle", "plank", "surfboard", "iceberg", "leaf", "ball", "balloon", "foam", "rubber", "wood", "timber", "vessel", "yacht", "ferry", "barge", "petal", "twig", "oar", "barrel"}
    ),
    "cdat_no_electricity": frozenset(
        {"hammer", "saw", "chisel", "wrench", "screwdriver", "pliers", "axe", "rake", "shovel", "spade", "crowbar", "file", "level", "clamp", "mallet", "plane", "trowel", "wheelbarrow", "compass", "pulley", "lever", "ladder", "broom", "scissors", "knife", "awl", "hoe", "sickle", "anvil", "ruler", "caliper"}
    ),
    "cdat_night_sounds": frozenset(
        {"owl", "cricket", "frog", "cicada", "wind", "rain", "thunder", "wolf", "coyote", "dog", "cat", "bat", "clock", "bell", "train", "wave", "waves", "ocean", "surf", "stream", "chime", "siren", "car", "rustle", "leaves", "snore", "loons", "loon", "nightingale", "fox"}
    ),
    "cdat_store_memory": frozenset(
        {"book", "diary", "journal", "library", "archive", "photo", "photograph", "painting", "fossil", "stone", "monument", "statue", "museum", "letter", "scroll", "tablet", "ledger", "tape", "disk", "drive", "chip", "brain", "dna", "tree", "ring", "strata", "cave", "mural", "coin", "record", "vinyl", "album", "map"}
    ),
}


def _center_unit_embeddings(item_embeddings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mean-center and L2-normalize embeddings to remove shared anisotropy before cosine distance."""
    keys = sorted(item_embeddings)
    mat = np.stack([np.asarray(item_embeddings[k], dtype=np.float64).reshape(-1) for k in keys], axis=0)
    if len(keys) >= 2:
        mat = mat - mat.mean(axis=0, keepdims=True)
    out: dict[str, np.ndarray] = {}
    for k, row in zip(keys, mat, strict=True):
        n = float(np.linalg.norm(row))
        out[k] = (row / n) if n > 1e-12 else row
    return out


def score_cdat_responses(
    responses: dict[str, str],
    *,
    item_embeddings: dict[str, np.ndarray] | None = None,
    target_n: int = 6,
    constraints: dict[str, str] | None = None,
    shared_embedder: bool = False,
) -> dict[str, float]:
    """Score CDAT valid-list compliance, constraint relevance, and mean pairwise semantic distance.

    When `shared_embedder=False` and `item_embeddings` come from the evaluated model's own hidden states,
    embeddings are mean-centered + L2-normalized to reduce anisotropy bias and flagged explicitly via
    `kombine/cdat_embedder_is_shared = 0.0` so cross-model comparisons are never silently confounded.
    """
    if not responses:
        return {
            "kombine/cdat_valid_rate": 0.0,
            "kombine/cdat_semantic_spread": 0.0,
            "kombine/cdat_constraint_relevance": 0.0,
            "kombine/cdat_embedder_is_shared": 1.0 if shared_embedder else 0.0,
        }

    norm_embs = _center_unit_embeddings(item_embeddings) if (item_embeddings and not shared_embedder) else item_embeddings
    valid_rates: list[float] = []
    rel_rates: list[float] = []
    spreads: list[float] = []

    for cid, text in responses.items():
        items = parse_cdat_items(text, max_items=target_n)
        valid_rates.append(min(1.0, len(items) / max(1, target_n)))
        # Verify prompt-constraint relevance when a known constraint lexicon or description is available.
        if items:
            lex = _CDAT_CONSTRAINT_LEXICON.get(cid)
            if lex is not None:
                hits = sum(1 for it in items if any(w in lex for w in it.split()))
                rel_rates.append(hits / len(items))
            elif constraints and cid in constraints:
                c_words = {w for w in _WORD_RE.findall(constraints[cid].lower()) if w not in _STOPWORDS and len(w) >= 3}
                hits = sum(1 for it in items if any(w in c_words for w in it.split()))
                rel_rates.append(hits / len(items))
            else:
                rel_rates.append(1.0)
        else:
            rel_rates.append(0.0)
        if len(items) < 2:
            spreads.append(0.0)
            continue

        dists: list[float] = []
        if norm_embs and all(it in norm_embs for it in items):
            vecs = [np.asarray(norm_embs[it], dtype=np.float64) for it in items]
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    na = float(np.linalg.norm(vecs[i]))
                    nb = float(np.linalg.norm(vecs[j]))
                    cos = float(np.dot(vecs[i], vecs[j]) / max(na * nb, 1e-12))
                    dists.append(max(0.0, min(2.0, 1.0 - cos)))
        else:
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    dists.append(1.0 - text_cosine_similarity(items[i], items[j]))
        spreads.append(float(np.mean(dists)) if dists else 0.0)

    return {
        "kombine/cdat_valid_rate": round(float(np.mean(valid_rates)), 4),
        "kombine/cdat_semantic_spread": round(float(np.mean(spreads)), 4),
        "kombine/cdat_constraint_relevance": round(float(np.mean(rel_rates)), 4),
        "kombine/cdat_embedder_is_shared": 1.0 if shared_embedder else 0.0,
    }


def score_latent_creative_expansion(
    blend_layers: list[np.ndarray],
    factual_layers: list[np.ndarray],
) -> dict[str, float]:
    """Compare residual-stream Roy-Vetterli effective rank on Kombine distant blends vs ordinary factual prompts."""
    from nothingup.eval.benchmarks.attractors import effective_rank

    if not blend_layers or not factual_layers:
        return {
            "kombine/blend_eff_rank_mean": 0.0,
            "kombine/factual_eff_rank_mean": 0.0,
            "kombine/creative_latent_expansion": 0.0,
        }

    n = min(len(blend_layers), len(factual_layers))
    # Focus on middle-to-late half where conceptual blending takes place
    start = n // 2
    b_ranks = [effective_rank(blend_layers[i]) for i in range(start, n)]
    f_ranks = [effective_rank(factual_layers[i]) for i in range(start, n)]
    b_mean = float(np.mean(b_ranks)) if b_ranks else 0.0
    f_mean = float(np.mean(f_ranks)) if f_ranks else 0.0
    return {
        "kombine/blend_eff_rank_mean": round(b_mean, 4),
        "kombine/factual_eff_rank_mean": round(f_mean, 4),
        "kombine/creative_latent_expansion": round(b_mean / max(f_mean, 1e-6), 4),
    }
