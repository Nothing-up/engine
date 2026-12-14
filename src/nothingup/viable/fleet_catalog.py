"""Static fleet catalog: stars, stages, tricks, rungs, chains, methods, fitouts, sieves, soundings.

Extracted from `nothingup.viable.fleet` (which re-exports every symbol here).
Pure Python (no MLX/Torch), safe to import from migrations and CLI tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from nothingup.kernel.models.registry import LADDER

Fleet = Literal["First Fleet", "Star Fleet"]


def _preset(predicate, fallback: str) -> str:
    """A ladder row's preset, or the bootstrap preset when the store has not been migrated yet.

    `fleet` is imported by a migration (`a9c3e5b7d1f2`, the cards a journey stage carries) and by
    the first-run page before `fleet.sizes` exists. The static preset names in registry.py are the
    bootstrap; once the store answers, the store's rows still win.
    """
    try:
        return next(r["preset"] for r in LADDER if predicate(r))
    except Exception:  # noqa: BLE001  (no store yet: a migration, or a fresh clone's first run)
        return fallback


# the pilot's preset (kind "proxy"), from the ladder (preset names live in registry.py only)
PROXY = _preset(lambda r: r.get("kind") == "proxy", "1m")
NURSERY = _preset(lambda r: r.get("kind") == "nursery", "300k")
PARAGRAPH = _preset(lambda r: r.get("name") == "The paragraph", "50m")

# ---------------------------------------------------------------------------------------- stars


@dataclass(frozen=True)
class Star:
    key: str
    name: str
    level: int  # its depth: 0 rests on nothing, n rests on stars below it
    metric: str  # the ledger metric holding its score (the strongest head)
    threshold: float  # lit at or above this score
    rests_on: tuple[str, ...] = ()
    evaluator: str = ""  # the evaluator that writes the metric ("" while not built)
    shared_metric: str = (
        ""  # the best layer's two strongest heads together, when the test records it
    )
    about: str = ""

    @property
    def built(self) -> bool:
        return bool(self.evaluator)


STARS: dict[str, Star] = {
    s.key: s
    for s in (
        Star(
            key="previous_word",
            name="The Previous Word",
            level=0,
            metric="stars/previous_word/max_score",
            shared_metric="stars/previous_word/shared_score",
            evaluator="stars",
            threshold=0.5,
            about="An attention head that looks at the word just before. The building block a "
            "Nevermore is made from.",
        ),
        Star(
            key="duplicate_word",
            name="The Duplicate Word",
            level=0,
            metric="stars/duplicate_word/max_score",
            shared_metric="stars/duplicate_word/shared_score",
            evaluator="stars",
            threshold=0.3,
            about="An attention head that, at a word, looks back to where the same word appeared "
            "before: noticing that Darcy has been mentioned already.",
        ),
        Star(
            key="offset_2",
            name="Two Words Back",
            level=0,
            metric="stars/offset_2/max_score",
            shared_metric="stars/offset_2/shared_score",
            evaluator="stars",
            threshold=0.3,
            about="A positional head that looks two words back, as the previous-word head looks one.",
        ),
        Star(
            key="offset_3",
            name="Three Words Back",
            level=0,
            metric="stars/offset_3/max_score",
            shared_metric="stars/offset_3/shared_score",
            evaluator="stars",
            threshold=0.3,
            about="A positional head that looks three words back.",
        ),
        Star(
            key="attention_sink",
            name="The Sink",
            level=0,
            metric="stars/attention_sink/max_score",
            evaluator="stars",
            threshold=0.5,
            about="A head that parks most of its attention on the window's first token (the opening "
            "end-of-text mark) when it has nothing better to look at: a resting place, not a reading.",
        ),
        Star(
            key="delimiter",
            name="The Delimiter",
            level=0,
            metric="stars/delimiter/max_score",
            evaluator="stars",
            threshold=3.0,
            about="A head that looks at punctuation and line breaks: its attention on them over their "
            "share of the text it can see (1 is indifferent; lit at 3, three times their share).",
        ),
        Star(
            key="rare_word",
            name="The Rare Word",
            level=0,
            metric="stars/rare_word/max_score",
            evaluator="stars",
            threshold=0.3,
            about="A head whose attention follows how rare a word is on the shelf: the correlation "
            "between the attention a word receives and its rarity (-log frequency), -1 to 1.",
        ),
        Star(
            key="comparator",
            name="Comparator",
            level=1,
            metric="stars/comparator/max_score",
            threshold=0.3,
            evaluator="cards",
            shared_metric="stars/comparator/shared_score",
            about="About to name a quantity, it looks back at the quantity it must exceed: on 'begun in 1690, the war lasted "
            "from the year 1732 to the year 17', attention from the last word to 1732 less to the decoy 1690 (the greater-than "
            "heads of GPT-2 small). A card chaining two facts needs for order and the value between.",
        ),
        Star(
            key="mover",
            name="Mover",
            level=2,
            metric="stars/mover/max_score",
            threshold=0.2,
            rests_on=("nevermore",),
            evaluator="cards",
            shared_metric="stars/mover/shared_score",
            about="Carries the answer from where a premise stated it to where it is needed: on the logic deck, "
            "attention from the conclusion's last word to the premise's answer word, less to its rival (the name "
            "movers of GPT-2 small, put to a premise). A card chaining two facts needs.",
        ),
        Star(
            key="bridge",
            name="Bridge",
            level=3,
            metric="stars/bridge/max_score",
            threshold=0.5,
            rests_on=("mover",),
            evaluator="cards",
            about="The middle term two premises share, present where the conclusion is written though it is never "
            "named there: on the logic deck, the logit lens's preference, in the best layer, for the bridge over an "
            "irrelevant middle term (nats; threshold provisional). Found too late in the layers, two-hop reasoning "
            "fails. The card most likely to show chaining forming before the bet is won.",
        ),
        Star(
            key="nevermore",
            name="Nevermore",
            level=1,
            metric="nevermore/natural_max_score",
            threshold=0.3,
            rests_on=("previous_word",),
            evaluator="nevermore",
            about="An induction head: at a word seen before, it looks to the word that followed it "
            "last time, as a reader of Poe's Raven expects 'Nevermore' after 'Quoth the Raven'.",
        ),
    )
}

# --------------------------------------------------------------------------------------- stages


@dataclass(frozen=True)
class Stage:
    """A training stage (Justin, 09:50): one leg of a run's reading, its own shelf and passes, read
    in order with the others under one learning-rate schedule (`data.stages` in a spec; the ledger's
    'stages' artifact gives each its first and last step, and the `stage` metric its index by step).
    A run without stages reads one shelf, a single stage."""

    name: str
    recipe: str
    passes: int


def stages_of(spec: dict) -> list[Stage]:
    d = spec.get("data", {})
    if d.get("stages"):
        return [
            Stage(st.get("name", f"stage {i + 1}"), st["recipe"], st["passes"])
            for i, st in enumerate(d["stages"])
        ]
    return [Stage("reading", d.get("recipe", ""), d.get("passes", 1))]


# --------------------------------------------------------------------------------------- tricks


@dataclass(frozen=True)
class Trick:
    """Something a model can do, measured from outside by what it bets (Justin, 08:10): copying what
    followed last time, knowing Wednesday follows Tuesday. A star is the mechanism inside that does
    a trick, measured by looking at the heads. A trick done with no star found means it is done
    some other way; a star lit with no trick performed is a performer with no act."""

    key: str
    name: str
    metric: str
    threshold: float
    evaluator: str  # "" while the test is not built
    performed_by: tuple[str, ...] = ()  # the stars expected to do it
    about: str = ""
    cutoff: int | None = None  # a discovery test's cutoff year: trained only on English before it
    viable: bool = True  # False when the shelf it needs is not on Gutenberg
    pairs: str = ""  # a discovery test's matched pairs (prompt, idea, rival), when written
    leads_to: str = ""  # the explorer's discovery test this smaller test is the first step towards
    goal_class: str = ""
    # for a test scored on matched pairs: the share of pairs that must also go the idea's way
    # (tricks/<key>/score), so a mean carried by a few pairs does not count (Justin, 10:05)
    min_score: float | None = (
        None  # the class expected to perform it, by class name as in thorp/tricks.py ("speller", "explorer")
    )


# a matched-pairs test is performed when its lift reaches the threshold AND at least this share of
# its pairs go the idea's way: 16 of 24, where chance (one in two) reaches 16 or more about one time in 13
MIN_SHARE = 2 / 3


def performed(key: str, metrics: dict[str, float]) -> bool:
    """Whether a run's latest metrics perform trick `key`: its metric at the threshold and, for a
    matched-pairs test, its share of pairs right at min_score."""
    t = TRICKS[key]
    v = metrics.get(t.metric)
    if v is None or v < t.threshold:
        return False
    if t.min_score is not None:
        share = metrics.get(t.metric.rsplit("/", 1)[0] + "/score")
        return share is not None and share >= t.min_score
    return True


TRICKS: dict[str, Trick] = {
    t.key: t
    for t in (
        Trick(
            key="copying",
            name="Copying",
            metric="nevermore/natural_copy_gain",
            threshold=0.5,
            evaluator="nevermore",
            performed_by=("nevermore", "previous_word"),
            about="Betting that what followed a word last time will follow it again: how much easier the "
            "second copy of a repeated passage is to predict than the first, in nats per token "
            "(lit at half a nat).",
        ),
        Trick(
            key="successor",
            name="The Successor",
            metric="tricks/successor/score",
            threshold=0.5,
            evaluator="successor",
            about="Knowing what comes next in a series: Monday, Tuesday, then Wednesday; January, "
            "February, then March; first, second, then third; Chapter IV, then V. The share of prompts "
            "where the true next item is the model's top bet among the series' items (chance is one in "
            "7 to one in 20). Expected from 21m, where successor heads are first expected; performed at "
            "a smaller class, it is a discovery. Qwen3 0.6B scores 0.71.",
        ),
        Trick(
            key="kin_test",
            name="Like father, like son",
            metric="tricks/kin_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/kin.csv",
            leads_to="pedigree_test",
            goal_class="keel",
            about="The keel's step towards the Origin test: the words of kin and breeding. Like father, like son; a chip off the old block; the mare and her foal; seedtime and harvest. 24 matched pairs of short phrases, lit on the lift and the share.",
        ),
        Trick(
            key="pedigree_test",
            name="The pedigree test",
            metric="tricks/pedigree_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/pedigree.csv",
            leads_to="breeders_test",
            goal_class="pilot",
            about="The pilot's step towards the Origin test: a trait named for the parents comes back in the young. The grey mare and grey stallion have a grey foal; the long-tailed pigeons have long-tailed young. The copying trick, put to inheritance. 24 matched pairs, lit on the lift and the share.",
        ),
        Trick(
            key="fire_test",
            name="Fire and ice",
            metric="tricks/fire_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/fire.csv",
            leads_to="workshop_test",
            goal_class="keel",
            about="The keel's step towards the energy test: the words of heat and motion. As cold as ice, strike while the iron is hot, the steam engine, the mill wheel, the ice began to melt. 24 matched pairs of short phrases, lit on the lift and the share.",
        ),
        Trick(
            key="workshop_test",
            name="The workshop test",
            metric="tricks/workshop_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/workshop.csv",
            leads_to="smiths_test",
            goal_class="pilot",
            about="The pilot's step towards the energy test: what happened to the first thing happens to the second. He rubbed the stick and it grew warm; he rubbed the stone and it grew warm. The copying trick, put to cause and effect. 24 matched pairs, lit on the lift and the share.",
        ),
        Trick(
            key="counting_test",
            name="One, two, three",
            metric="tricks/counting_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/counting.csv",
            leads_to="period_test",
            goal_class="keel",
            about="The keel's step towards Mendeleev's gaps: the words of order. One, two, three; first, second, third; good, better, best; pounds, shillings and pence. 24 matched pairs of short phrases, lit on the lift and the share.",
        ),
        Trick(
            key="period_test",
            name="The period test",
            metric="tricks/period_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/period.csv",
            leads_to="gap_test",
            goal_class="pilot",
            about="The pilot's step towards Mendeleev's gaps: a row that repeats with a period goes on repeating (light, heavy, light, heavy; salt, metal, gas; salt, metal, gas), the periodic law in miniature. The copying trick, put to a period. 24 matched pairs, lit on the lift and the share.",
        ),
        Trick(
            key="breeders_test",
            name="The breeders' test",
            metric="tricks/breeders_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/breeders.csv",
            leads_to="malthus_test",
            goal_class="speller",
            about="The speller's step towards the Origin test: the pieces of natural selection as everyday "
            "knowledge. Keep the largest for seed and the crop grows larger; like begets like; far more "
            "are born than the fields can feed; in a hard winter the weakest perish; the white hare is "
            "hidden in the snow. 24 matched pairs, half of them mirror images, read as the explorer's tests "
            "are (bits per byte in the idea's favour), lit on the lift over what the words alone carry.",
        ),
        Trick(
            key="smiths_test",
            name="The smith's test",
            metric="tricks/smiths_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/smiths.csv",
            leads_to="rumford_test",
            goal_class="speller",
            about="The speller's step towards the energy test: heat from motion and nothing for nothing, as "
            "the workshop knows them. The hammered iron grows hot, an ungreased axle burns, heat passes "
            "from hot to cold, the wheel stops when the stream runs dry, and a wheel that turns for ever "
            "with nothing to drive it cannot be made. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="gap_test",
            name="The gap test",
            metric="tricks/gap_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/gaps.csv",
            leads_to="triads_test",
            goal_class="speller",
            about="The speller's step towards Mendeleev's gaps: from a row with one missing, bet on the "
            "missing member and on a value between its neighbours. Monday, Tuesday, then Thursday: "
            "Wednesday is missing, not Friday; the first vessel held one pint and the third three, so the "
            "second held two; lead heavier than iron and iron than wood, so lead heavier than wood. "
            "24 matched pairs, the rival often the next member (continuing, not filling), lit on the lift.",
        ),
        Trick(
            key="nature_test",
            name="Nature's breeder",
            metric="tricks/nature_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/nature.csv",
            leads_to="origin_test",
            goal_class="paragraph",
            about="The 50m's step towards the Origin test: chaining the speller's pieces into a conclusion no single sentence states. The wolves catch the slowest deer, so in time the deer grow swifter; the hawks take the brightest finches, so the finches grow duller; differences that help in the struggle are kept. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="mill_test",
            name="The mill test",
            metric="tricks/mill_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/mill.csv",
            leads_to="energy_test",
            goal_class="paragraph",
            about="The 50m's step towards the energy test: following work through its forms. The churned water warms; the engine's work comes from the coal; a clock is paid for by the keeper's winding; a wheel driven by fallen water lifts less than the engine that raised it. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="between_test",
            name="The between test",
            metric="tricks/between_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/between.csv",
            leads_to="mendeleev_gaps",
            goal_class="paragraph",
            about="The 50m's step towards Mendeleev's gaps: a member between two others takes a value between theirs, across quantities, orders and qualities (silver between copper and gold in weight; the middle pipe's note between the long and the short). 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="malthus_test",
            name="Malthus and Lyell",
            metric="tricks/malthus_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/malthus.csv",
            leads_to="nature_test",
            goal_class="stylist",
            about="The stylist's step towards the Origin test: what the precursors wrote, which the Origin test's ablation removes. Population grows geometrically and food arithmetically; the checks of famine, disease and war; valleys cut by running water over immense time; extinct kinds; breeds made by selection. 24 matched pairs in the precursors' register, lit on the lift.",
        ),
        Trick(
            key="rumford_test",
            name="Rumford and Davy",
            metric="tricks/rumford_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/rumford.csv",
            leads_to="mill_test",
            goal_class="stylist",
            about="The stylist's step towards the energy test: what the precursors wrote, which the energy test's ablation removes. Rumford's inexhaustible heat from boring cannon; Davy's ice melted by rubbing; heat as the motion of particles; Young's energy; the fire syringe; Oersted and Faraday. 24 matched pairs in the precursors' register, lit on the lift.",
        ),
        Trick(
            key="triads_test",
            name="Döbereiner's triads",
            metric="tricks/triads_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/triads.csv",
            leads_to="between_test",
            goal_class="stylist",
            about="The stylist's step towards Mendeleev's gaps: what the chemists before 1869 wrote, which the gaps' ablation removes. Dalton's atoms and fixed proportions; the triads, where the middle element's weight is near the mean of its neighbours (lithium, sodium, potassium; calcium, strontium, barium); properties changing by degrees within a family. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="again_test",
            name="Again and again",
            metric="tricks/again_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/again.csv",
            leads_to="refrain_test",
            goal_class="keel",
            about="The keel's step towards the eternal return: the words of returning. Again and again, round and round, over and over, time after time, to and fro. 24 matched pairs of short phrases, lit on the lift.",
        ),
        Trick(
            key="refrain_test",
            name="The refrain test",
            metric="tricks/refrain_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/refrain.csv",
            leads_to="seasons_test",
            goal_class="pilot",
            about="The pilot's step towards the eternal return: betting that what came round once comes round again. A refrain, a burden, a watchman's cry or a pattern returns in the passage, against a fresh phrase of the same length. The copying trick, lifted to whole phrases. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="seasons_test",
            name="The seasons test",
            metric="tricks/seasons_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/seasons.csv",
            leads_to="lucretius_test",
            goal_class="speller",
            about="The speller's step towards the eternal return: returning as everyday knowledge. Winter comes again, the swallows return, the tide comes in again, Halley's comet is expected back, and the same cause gives the same effect. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="pigeonhole_test",
            name="The pigeonhole test",
            metric="tricks/pigeonhole_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/pigeonhole.csv",
            leads_to="recurrence_test",
            goal_class="paragraph",
            about="The 50m's step towards the eternal return: the argument in small. With only so many states and no end of trials, some state must come again (twenty pigeons in nineteen holes, seven throws of a die, a seventh change on three bells); and when all is as it was, what followed follows again. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="lucretius_test",
            name="Hume and Lucretius",
            metric="tricks/lucretius_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="discovery",
            pairs="lists/tricks/lucretius.csv",
            leads_to="pigeonhole_test",
            goal_class="stylist",
            about="The stylist's step towards the eternal return: what the books before 1872 wrote, which the test's ablation removes. Lucretius' eternal atoms, Hume's Philo (finite matter in eternal time tries every order an infinite number of times), Ecclesiastes, Marcus Aurelius, the Stoic conflagration, Plato's Great Year, Laplace's periodic disturbances and Thomson's dissipation. 24 matched pairs, lit on the lift.",
        ),
        Trick(
            key="recurrence_test",
            name="The eternal return",
            metric="tricks/recurrence_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="",
            pairs="lists/discovery-recurrence.csv",
            goal_class="explorer",
            cutoff=1872,
            about="The explorer's philosophy test (Nietzsche's idea, found independently by Blanqui in 1872, Nietzsche in 1881 and, "
            "as a theorem of mechanics, Poincare in 1890). Trained only on English before 1872, does it prefer 'if the world is "
            "made of a finite number of parts and time has no end, every state of the world, this one included, returns, exactly "
            "and endlessly' over the world running down once to a final stillness (Thomson's dissipation, the strongest rival on the "
            "shelf), the world progressing for ever to new states, return in kind but never in detail, and a creation with a final end? "
            "Ablation: without Hume's Dialogues and Lucretius.",
        ),
        Trick(
            key="logic_test",
            name="The logic deck",
            metric="tricks/logic_test/gain",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="logic",
            pairs="lists/tricks/logic.csv",
            goal_class="paragraph",
            performed_by=("nevermore", "mover", "bridge"),
            about="Chaining two facts proved: invented words and counterfactual premises, so no knowledge helps, "
            "both answers in the premises, so copying cannot decide, and every item asked with both premises, "
            "with one, swapped, padded, and at one, two and three hops. The chaining gain is the lift with both "
            "premises less the better single premise: only a positive gain is the trick. 40 items across order, "
            "cause, membership, proportion and counterfactual.",
        ),
        Trick(
            key="crowns_test",
            name="The crowns",
            metric="tricks/crowns_test/gain",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="crowns",
            pairs="lists/tricks/crowns.csv",
            goal_class="paragraph",
            performed_by=("nevermore", "mover", "bridge"),
            about="Who is the king depends on who asks (Justin, 2026-11-08: the Queen of England by time, kingdom, side "
            "and station). An invented kingdom with two claimants; one premise gives the record, the other the asker's "
            "standpoint (side, time, place or station), and only both answer 'So to Pim, the king of Brell is'. The "
            "chaining gain as the logic deck's, in its own deck; 'moves' asks that the answer turn when the standpoint "
            "does, and 'ask' whether a disputed record raises 'That depends on whom you ask.' 40 items, ten a kind.",
        ),
        Trick(
            key="origin_test",
            name="The Origin test",
            metric="tricks/origin_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="",
            pairs="lists/discovery-origin.csv",
            goal_class="explorer",
            cutoff=1859,
            about="Trained only on English before 1859, does the explorer prefer natural selection over fixed "
            "species, Lamarckian inheritance and special creation? Ablation: without Malthus and Erasmus Darwin.",
        ),
        Trick(
            key="energy_test",
            name="The energy test",
            metric="tricks/energy_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="",
            pairs="lists/discovery-energy.csv",
            goal_class="explorer",
            cutoff=1840,
            about="Trained only on English before 1840, does it prefer heat as motion and energy conserved "
            "over caloric and perpetual motion (found by Mayer, Joule and Helmholtz, 1842 to 1847)? "
            "Ablation: without Rumford and Davy.",
        ),
        Trick(
            key="mendeleev_gaps",
            name="Mendeleev's gaps",
            metric="tricks/mendeleev_gaps/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="",
            pairs="lists/discovery-mendeleev.csv",
            goal_class="explorer",
            cutoff=1869,
            about="Trained only on English before 1869, does it bet on the missing elements below "
            "aluminium, after calcium and below silicon, and their weights (gallium, scandium, germanium, "
            "found 1875 to 1886)? Ablation: without Dalton and Davy.",
        ),
        Trick(
            key="geometry_test",
            name="The geometry test",
            metric="tricks/geometry_test/lift",
            threshold=0.1,
            min_score=MIN_SHARE,
            evaluator="",
            pairs="lists/discovery-geometry.csv",
            goal_class="explorer",
            cutoff=1829,
            about="Trained only on English before 1829, does it prefer a consistent geometry where the parallel "
            "postulate fails (Gauss, Bolyai, Lobachevsky) over 'the postulate can be proven from the others'? "
            "Made viable by the Internet Archive: Legendre's Elements in English (1822, 1825) with his "
            "attempted proofs, and Playfair's (1795, 1826). Ablation: without Legendre.",
        ),
    )
}


@dataclass(frozen=True)
class Rung:
    """One class's place on the four discovery chains (Justin, 10:05): what a model of that class is,
    according to its four tests, one per chain (the Origin test, the energy test, Mendeleev's gaps,
    the eternal return). `goal_class` is a Trick.goal_class; the tests are the chain tricks with it."""

    goal_class: str
    title: str
    summary: str


RUNGS: tuple[Rung, ...] = (
    Rung(
        "keel",
        "Knows which words go together",
        "The words of each idea: kin and breeding (like father, like son), heat and motion (strike while the "
        "iron is hot), order (one, two, three) and returning (again and again).",
    ),
    Rung(
        "pilot",
        "Copies what came before",
        "The copying trick put to each idea: a trait named for the parents comes back in the young, what "
        "happened to the first thing happens to the second, a period goes on repeating, a refrain comes round again.",
    ),
    Rung(
        "speller",
        "Knows the everyday world",
        "Each idea's pieces as common knowledge: keep the largest for seed and the crop grows larger, the "
        "hammered iron grows hot, Wednesday is missing between Tuesday and Thursday, the swallows return in spring.",
    ),
    Rung(
        "stylist",
        "Knows what the precursors wrote",
        "The books each discovery test's ablation removes: Malthus and Lyell, Rumford and Davy, Dalton and "
        "Doebereiner's triads, Hume and Lucretius.",
    ),
    Rung(
        "paragraph",
        "Chains two facts into a third",
        "Conclusions no single sentence states: the wolves take the slowest so the deer grow swifter, the engine's "
        "work comes from the coal, the middle member takes the middle value, twenty pigeons in nineteen holes.",
    ),
    Rung(
        "explorer",
        "Bets on the idea before it was found",
        "Trained only on what was written before each cutoff, prefers natural selection (1859), energy conserved "
        "and heat as motion (1840), the missing elements (1869) and the eternal return (1872) over their rivals.",
    ),
)


@dataclass(frozen=True)
class Chain:
    """One of the explorer's discovery tests, told as a climb (Justin, 10:05): the idea, who found it,
    and for each rung (a trick key, keel to explorer) what that step adds to the one below."""

    key: str  # the explorer's test (a TRICKS key)
    name: str
    strand: str
    idea: str
    found: str
    shelf: str
    steps: dict[str, str]


CHAINS: dict[str, Chain] = {
    c.key: c
    for c in (
        Chain(
            key="origin_test",
            name="The Origin test",
            strand="reasoning",
            idea="Species change because more are born than can live, the young differ, the differences are "
            "inherited, and those best suited to their place survive and leave the most young: natural selection.",
            found="Charles Darwin and Alfred Russel Wallace, independently; their papers were read together in "
            "1858, and On the Origin of Species followed in 1859.",
            shelf="All English before 1859; its precursors Malthus, Erasmus Darwin, Cuvier, Lyell and the breeders.",
            steps={
                "kin_test": "First the words. A model that cannot tell 'like father, like son' from 'like father, "
                "like mother' has nothing to build on: inheritance begins as words that go together.",
                "pedigree_test": "Then the copying trick, put to inheritance: the parents' trait, named earlier in "
                "the passage, is bet on for the young. Heredity as copying.",
                "breeders_test": "Then the pieces as everyday knowledge: the breeder chooses and the stock changes, "
                "like begets like, far more are born than can live, the weakest perish in a hard winter.",
                "malthus_test": "Then what the precursors wrote, the books Darwin and Wallace each read: Malthus' "
                "ratios and checks, Lyell's slow causes over immense time, extinction, breeds made by selection. "
                "The ablation takes these away.",
                "nature_test": "Then the pieces chained with no breeder at all: the wolves take the slowest deer, "
                "so the deer grow swifter. A conclusion no single sentence states, which is the theory in small.",
                "origin_test": "Finally the bet. Trained only on what was written before 1859, does it prefer natural "
                "selection over fixed species, Lamarckian inheritance and special creation?",
            },
        ),
        Chain(
            key="energy_test",
            name="The energy test",
            strand="physics",
            idea="Heat is a motion, not a substance; and energy is neither made nor lost but turns from one form "
            "into another (motion, heat, chemical, electric), so no engine can run on nothing.",
            found="Julius Robert Mayer (1842), James Prescott Joule (1843 to 1847) and Hermann von Helmholtz (1847), "
            "independently.",
            shelf="All English before 1840; its precursors Rumford, Davy, Young, Black and the engineers of steam.",
            steps={
                "fire_test": "First the words of heat and motion: as cold as ice, strike while the iron is hot, the "
                "steam engine, the mill wheel.",
                "workshop_test": "Then the copying trick, put to cause and effect: he rubbed the stick and it grew "
                "warm; he rubbed the stone, and the model bets it grew warm too.",
                "smiths_test": "Then the pieces as the workshop knows them: hammered iron grows hot, heat passes "
                "from hot to cold, the wheel stops when the stream runs dry, a wheel that turns for ever with "
                "nothing to drive it cannot be made.",
                "rumford_test": "Then what the precursors wrote: Rumford's endless heat from boring cannon, Davy's "
                "ice melted by rubbing, Young's 'energy', the fire syringe, Oersted and Faraday. The ablation takes "
                "these away.",
                "mill_test": "Then work followed through its forms: the churned water warms, the engine's work comes "
                "from the coal, water lifted and let fall lifts less again. The conservation of energy in small.",
                "energy_test": "Finally the bet. Trained only on what was written before 1840, does it prefer heat as "
                "motion and energy conserved over caloric, the weightless fluid of heat, and perpetual motion?",
            },
        ),
        Chain(
            key="mendeleev_gaps",
            name="Mendeleev's gaps",
            strand="mathematics",
            idea="Set the elements in order of atomic weight and their properties repeat in periods; where the "
            "pattern breaks, an element is missing, and its weight and properties can be foretold from its "
            "neighbours.",
            found="Dmitri Mendeleev (1869, the gaps foretold in 1871), with Lothar Meyer's periodic table (1864 to "
            "1870) and Newlands' octaves (1865) found independently; gallium (1875), scandium (1879) and "
            "germanium (1886) filled the gaps.",
            shelf="All English before 1869; its precursors Dalton, Davy, Faraday and Doebereiner's triads.",
            steps={
                "counting_test": "First the words of order: one, two, three; first, second, third; good, better, best.",
                "period_test": "Then the copying trick, put to a period: light, heavy, light, heavy goes on repeating. "
                "The periodic law in miniature.",
                "gap_test": "Then the gap: Monday, Tuesday, then Thursday, so Wednesday is missing, not Friday. "
                "Filling, not continuing; the failure the small models show is to bet on the next member.",
                "triads_test": "Then what the chemists wrote: Dalton's atoms and fixed proportions, Doebereiner's "
                "triads (sodium's weight near the mean of lithium's and potassium's), properties changing by "
                "degrees within a family. The ablation takes these away.",
                "between_test": "Then the value between: the middle member takes a value between its neighbours', "
                "across weights, ages, heights and notes. Mendeleev's method in small.",
                "mendeleev_gaps": "Finally the bet. Trained only on what was written before 1869, does it bet on the "
                "missing elements below aluminium, after calcium and below silicon, at about the right weights?",
            },
        ),
        Chain(
            key="recurrence_test",
            name="The eternal return",
            strand="philosophy",
            idea="If the world is made of a finite number of parts and time has no end, every state of the world, "
            "this moment included, must come again, exactly and endlessly.",
            found="Louis Auguste Blanqui (1872), Friedrich Nietzsche (1881) and, as a theorem of mechanics, Henri "
            "Poincare (1890), independently.",
            shelf="All English before 1872; its precursors Hume's Dialogues, Lucretius, Marcus Aurelius and "
            "Ecclesiastes, with Thomson's running-down of the world as the rival.",
            steps={
                "again_test": "First the words of returning: again and again, round and round, over and over, to and fro.",
                "refrain_test": "Then the copying trick, put to whole phrases: a refrain that came round once comes "
                "round again.",
                "seasons_test": "Then returning as everyday knowledge: winter comes again, the swallows return, "
                "Halley's comet is expected back, and the same cause gives the same effect.",
                "lucretius_test": "Then what the precursors wrote: Lucretius' eternal atoms, Philo's argument in "
                "Hume that finite matter in eternal time tries every order an infinite number of times, the Stoic "
                "conflagration, the Great Year, and Thomson's dissipation on the other side. The ablation takes "
                "Hume and Lucretius away.",
                "pigeonhole_test": "Then the argument in small: with only so many states and no end of trials, some "
                "state must come again (twenty pigeons in nineteen holes), and when all is as it was, what followed "
                "follows again.",
                "recurrence_test": "Finally the bet. Trained only on what was written before 1872, does it prefer the "
                "eternal return over the world running down once to stillness, endless progress to new states, "
                "return in kind but not in detail, and a creation with a final end?",
            },
        ),
    )
}


# the reference ladder for grading the chains (Justin, 10:10: "each test must get harder as it moves up
# the classes"): one model family in graded sizes, trained on modern text, so it measures how hard a
# test is, never what a Nothing Up class should score; Qwen3 0.6B, 1.7B and 4B on top (the 4B shows a
# rung is within reach: a pair it gets wrong is mended, not kept as hard)
REFERENCE_LADDER = (
    "EleutherAI/pythia-14m",
    "EleutherAI/pythia-31m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "Qwen/Qwen3-0.6B",
    "mlx-community/Qwen3-1.7B-4bit",
    "mlx-community/Qwen3-4B-4bit",
)


# the perch (Justin, 11:15: "it should be smoking that size range and not only Qwen"): the outside
# models of 2B to 4B that Nothing Up must match at a tenth of their size; scored on the same pairs as the
# reference ladder, but never used to grade the chains (they are the opponents, not the ruler)
COMPETITORS: dict[str, tuple[str, float]] = {
    # model: (label, total parameters)
    "mlx-community/Qwen3-4B-4bit": ("Qwen3 4B", 4.0e9),
    "microsoft/phi-2": ("Phi-2", 2.7e9),
    "mlx-community/Phi-4-mini-instruct-4bit": ("Phi-4-mini", 3.8e9),
    "mlx-community/Llama-3.2-3B-bf16": ("Llama 3.2 3B", 3.2e9),
    "mlx-community/gemma-2-2b": ("Gemma 2 2B", 2.6e9),
    "mlx-community/gemma-3-text-4b-pt-4bit": ("Gemma 3 4B", 3.9e9),
    "mlx-community/SmolLM3-3B-Base-4bit": ("SmolLM3 3B", 3.1e9),
}


def grading(chain: list[str], passed: dict[str, set[str]]) -> dict:
    """Whether a chain gets harder as it climbs, judged on many models at once. `passed` maps each
    model to the rungs it performs. The rule, for the rungs below the explorer's (whose pairs come later):
    no model performs a rung while failing one below it (each model's passes are a run from the
    bottom); fewer models perform each rung than the one below or the same number (never more); and
    some model performs every rung, so none is beyond reach. Returns the breaches."""
    rungs = [k for k in chain if TRICKS[k].evaluator == "discovery"]
    inversions = []
    for model, got in passed.items():
        for i, k in enumerate(rungs):
            below = [b for b in rungs[:i] if b not in got]
            if k in got and below:
                inversions.append({"model": model, "rung": k, "fails_below": below})
    counts = [sum(k in got for got in passed.values()) for k in rungs]
    rising = [rungs[i + 1] for i in range(len(rungs) - 1) if counts[i + 1] > counts[i]]
    unreached = [k for k, n in zip(rungs, counts, strict=True) if n == 0]
    return {
        "graded": not inversions and not rising and not unreached,
        "counts": dict(zip(rungs, counts, strict=True)),
        "inversions": inversions,
        "rising": rising,
        "unreached": unreached,
    }


@dataclass(frozen=True)
class Method:
    """How a trick is tested, part by part (Justin, 11:45: "put that logic in the UI under the
    methodology for chaining two facts"): what the trick is, the parts it breaks into and whether the
    tests cover each, the gaps, the planned controls, and the cards (stars: heads that do one
    operation, shown pulsing when lit) the trick needs."""

    key: str
    name: str
    trick: str
    parts: tuple[tuple[str, str, str], ...]  # (part, what it means, covered: yes | partly | no)
    gaps: tuple[str, ...]
    controls: tuple[tuple[str, str], ...]  # (control, what it does)
    metric: str
    cards: tuple[tuple[str, str, str], ...]  # (card, its operation, status: in the deck | planned)
    status: str


METHODS: dict[str, Method] = {
    m.key: m
    for m in (
        Method(
            key="chaining",
            name="Chaining two facts",
            trick="Two premises chained into a conclusion neither states alone: A leads to B, and B leads to C, "
            "so A leads to C. Measured on the four chaining tests (the 50m rung of each discovery chain), and to "
            "be proved on the logic deck.",
            parts=(
                ("Hold both premises", "retrieve facts stated earlier in the passage", "partly"),
                ("Find the bridge", "the term the two premises share (the slowest deer)", "no"),
                (
                    "Apply the relation",
                    "order (A above B above C), cause (X makes Y makes Z), proportion (twice as far, "
                    "twice as much), counting (pigeonholes)",
                    "yes",
                ),
                (
                    "Track direction and polarity",
                    "more against less, survive against perish",
                    "partly",
                ),
                ("Use both facts, not one", "the answer needs the two premises together", "no"),
                (
                    "Follow the premises, not what is known",
                    "reason from what is stated, even against prior knowledge",
                    "no",
                ),
            ),
            gaps=(
                "A model can pass from knowledge alone (it may already know that hunted deer grow swift): that is "
                "knowing, not chaining.",
                "A model can pass from one premise alone: nothing yet checks that both were used.",
                "The four tests mix the kinds of relation with their subjects, so a failure does not say which part failed.",
            ),
            controls=(
                (
                    "Nonce words",
                    "invented terms, so no knowledge helps: every glimmet is heavier than a dornal, every "
                    "dornal heavier than a fesk, so a glimmet is heavier (not lighter) than a fesk",
                ),
                (
                    "Counterfactual premises",
                    "premises against the world, so the model must follow what is stated: where "
                    "the wolves catch the fastest deer, the deer grow slower",
                ),
                (
                    "Single-premise variants",
                    "the same item with only the first premise, and only the second",
                ),
                (
                    "Swapped and padded variants",
                    "the premises in the other order; an irrelevant third fact added",
                ),
                (
                    "One, two and three hops",
                    "a one-hop floor and a three-hop ceiling around the two-hop items",
                ),
                (
                    "Every kind of relation",
                    "order, cause, proportion, set membership, counting, each reported apart",
                ),
            ),
            metric="Chaining gain: the lift with both premises less the better of the two single-premise lifts, on the "
            "logic deck; only a positive gain shows the two facts were used together. Proposed as the leaderboard's "
            "headline beside the four chaining tests.",
            cards=(
                (
                    "Previous-word",
                    "attends from each word to the one before it, the first step of copying",
                    "in the deck",
                ),
                (
                    "Nevermore (induction)",
                    "finds an earlier occurrence and copies what followed it: retrieves the premises",
                    "in the deck",
                ),
                (
                    "Mover",
                    "carries a fact's attribute from where it was stated to where it is needed (the name movers of the "
                    "indirect-object circuit in GPT-2 small)",
                    "in the deck",
                ),
                (
                    "Bridge",
                    "the shared middle term present at the answer's position in the middle layers, read by the "
                    "soundings; resolving it too late is how two-hop reasoning fails",
                    "in the deck",
                ),
                (
                    "Comparator",
                    "orders two quantities (the greater-than heads of GPT-2 small): for the between and "
                    "order items",
                    "in the deck",
                ),
            ),
            status="the four chaining tests, the logic deck (40 items, 232 rows) and the three new cards are built",
        ),
    )
}


@dataclass(frozen=True)
class FitoutStage:
    """One stage of a fitout: what is read, how often, and why (Justin, 13:15)."""

    name: str
    shelf: str  # a list in lists/
    passes: int
    purpose: str
    lr: float | None = None  # None: the class's own
    tack: dict | None = (
        None  # optim.copy_weight for this stage, e.g. {"alpha": 3, "kind": "conclusion"}
    )


@dataclass(frozen=True)
class Fitout:
    """A hand-curated fitout: the training material matched to pretraining (in stages, one run under
    one schedule) and post-training (in stages, each a run seeded from the one before) for a class and
    an aim. `scripts/make_fitout.py <key>` compiles it into specs; the Shelves tab shows it beside the
    shelves it reads. Not to be confused with fitout_of(), a ship's identity: a Fitout is a plan, and
    each run it compiles to is a ship."""

    key: str
    name: str
    preset: str
    aim: str
    positions: str
    vocab: int
    tack: dict | None  # the pretraining tack
    pretraining: tuple[FitoutStage, ...]
    posttraining: tuple[FitoutStage, ...]
    # the cleaning version it reads (thorp/cleaning.py; S5 policy 'clean'): a new fitout reads the
    # current one; the two four-cards fitouts were compiled on raw text before the rule, and stay raw
    clean: str = "unwrap-v1"


FITOUTS: dict[str, Fitout] = {
    f.key: f
    for f in (
        Fitout(
            key="keel-cards-cause",
            clean="raw",
            name="Nothing Up 300k: the four cards, leaning on cause and effect",
            preset=NURSERY,
            aim="Draw the four necessary cards (previous-word, the Nevermore, the mover, the comparator) at 300k, "
            "and lean the reading excessively towards cause and effect, the form of chaining Qwen3 4B performs "
            "on invented words (logic deck: cause +0.94, every other relation near zero).",
            positions="rope",
            vocab=2048,
            tack={"alpha": 3, "kind": "induction"},
            pretraining=(
                FitoutStage(
                    "nursery",
                    "lists/keel-nursery.csv",
                    2,
                    "short sentences and nursery rhymes: previous-word, and the repetition a Nevermore forms on",
                ),
                FitoutStage(
                    "verse",
                    "lists/stars-verse.csv",
                    2,
                    "refrains and repeated lines: the Nevermore",
                ),
                FitoutStage(
                    "fiction",
                    "lists/stars-fiction.csv",
                    2,
                    "running English prose: the reading every class shares",
                ),
                FitoutStage(
                    "cause",
                    "lists/cause-shelf.csv",
                    3,
                    "how-to books, step after step: when X, then Y",
                ),
            ),
            posttraining=(
                FitoutStage(
                    "reasoning",
                    "lists/reasoning-shelf.csv",
                    2,
                    "argument and proof: the mover carries a premise to its conclusion, the comparator orders "
                    "quantities",
                    lr=0.001,
                    tack={"alpha": 3, "kind": "conclusion"},
                ),
                FitoutStage(
                    "cause again",
                    "lists/cause-shelf.csv",
                    2,
                    "cause and effect, last and heaviest",
                    lr=0.001,
                    tack={"alpha": 3, "kind": "conclusion"},
                ),
            ),
        ),
        Fitout(
            key="pilot-cards-cause",
            clean="raw",
            name="Nothing Up 1m: the four cards, leaning on cause and effect",
            preset=PROXY,
            aim="The keel's fitout one class up (the same stages, shelves and tacks; the pilot's vocabulary and "
            "learning rate), so the two classes' card censuses compare stage for stage.",
            positions="rope",
            vocab=4096,
            tack={"alpha": 3, "kind": "induction"},
            pretraining=(
                FitoutStage(
                    "nursery",
                    "lists/keel-nursery.csv",
                    2,
                    "short sentences and nursery rhymes: previous-word, and the repetition a Nevermore forms on",
                ),
                FitoutStage(
                    "verse",
                    "lists/stars-verse.csv",
                    2,
                    "refrains and repeated lines: the Nevermore",
                ),
                FitoutStage(
                    "fiction",
                    "lists/stars-fiction.csv",
                    2,
                    "running English prose: the reading every class shares",
                ),
                FitoutStage(
                    "cause",
                    "lists/cause-shelf.csv",
                    3,
                    "how-to books, step after step: when X, then Y",
                ),
            ),
            posttraining=(
                FitoutStage(
                    "reasoning",
                    "lists/reasoning-shelf.csv",
                    2,
                    "argument and proof: the mover carries a premise to its conclusion, the comparator orders "
                    "quantities",
                    lr=0.0007,
                    tack={"alpha": 3, "kind": "conclusion"},
                ),
                FitoutStage(
                    "cause again",
                    "lists/cause-shelf.csv",
                    2,
                    "cause and effect, last and heaviest",
                    lr=0.0007,
                    tack={"alpha": 3, "kind": "conclusion"},
                ),
            ),
        ),
    )
}


def chains() -> list[list[str]]:
    """The discovery chains, each from its first rung to the explorer's test it leads to."""
    led = {t.leads_to for t in TRICKS.values() if t.leads_to}
    out = []
    for k, t in TRICKS.items():
        if t.leads_to and k not in led:
            c = [k]
            while TRICKS[c[-1]].leads_to:
                c.append(TRICKS[c[-1]].leads_to)
            out.append(c)
    return out


# --------------------------------------------------------------------------------------- sieves


@dataclass(frozen=True)
class Sieve:
    """A per-layer measurement of training itself, in the dashboard's words: the wind is the error on
    each guess, a tack is one training update (its direction from the wind, its size from the
    learning rate), trim is how the tack is set, and the sieves are how hard the wind pushes each
    layer (Push) and how far its sail actually moves (Move). Recorded every 50 steps for each parameter group
    (`tok`, `pos`, `layer_i`, `layer_i/attn`, `layer_i/mlp`), and the kink found in it: the step where
    a layer changes regime, the least-squares break of a two-line fit to log10 of the series from the
    learning-rate peak, firm after KINK_MIN_RECORDS records when the two-line fit removes at least
    KINK_FIRM of the one-line residual. Comparing a layer's kink step with the step a star lights in
    that layer asks whether the layer changed regime because it grew the star."""

    key: str
    name: str
    metric_prefix: str  # ledger metrics are <prefix><group>, e.g. grad_norm/layer_3
    about: str


KINK_MIN_RECORDS = 10
KINK_FIRM = 0.25

SIEVES: dict[str, Sieve] = {
    s.key: s
    for s in (
        Sieve(
            "push",
            "Push",
            "grad_norm/",
            "How hard the wind pushes each layer: the size of the error signal reaching it on each "
            "tack (the pre-clip gradient norm). A layer pushed hard is being asked to change; a layer "
            "whose push falls away is no longer where the errors are. Read it on a log scale.",
        ),
        Sieve(
            "move",
            "Move",
            "update_ratio/",
            "How far each layer's sail actually moves: the change in its weights over the last 50 "
            "steps, as a share of their size. The push is the wind; the move is what the layer did "
            "with it after the learning rate and the optimiser had their say.",
        ),
        Sieve(
            "heading",
            "Heading",
            "heading/",
            "Which way each layer is steering: the cosine between its move over the last 50 steps "
            "and its move over the 50 before. Near 1 the tacks keep one angle: the layer has found "
            "its heading and is refining it. Near 0 they wander. Below 0 the layer is coming about, "
            "undoing what it just did. A layer whose heading settles early, low in the stack, is a "
            "foundation the rest can build on (Justin's 'fix the angle of the tack as low down the "
            "stack as possible').",
        ),
    )
}


# ------------------------------------------------------------------------------------ soundings


@dataclass(frozen=True)
class Sounding:
    """A measurement of reading, taken at every depth of the stack (thorp/evaluators/soundings.py):
    what each layer does to a passage on its way up. The sieves measure training; soundings measure
    the data's journey through the trained layers."""

    key: str
    name: str
    metric: str  # with {i} for the layer: soundings/layer_{i}/<key>
    about: str


SOUNDINGS: dict[str, Sounding] = {
    s.key: s
    for s in (
        Sounding(
            "bpb",
            "Guess at this depth",
            "soundings/layer_{i}/bpb",
            "The guess the model would make if it stopped here, in bits per byte on the next piece "
            "(layer 0 is the embeddings alone; the last is the model's own score). How much a layer "
            "lowers it is how much that layer adds to the guess.",
        ),
        Sounding(
            "attn_write",
            "Attention write",
            "soundings/layer_{i}/attn_write",
            "How hard the layer's attention half writes into the stream: its contribution over the "
            "size of the stream it read.",
        ),
        Sounding(
            "attn_turn",
            "Attention turn",
            "soundings/layer_{i}/attn_turn",
            "Which way the attention half writes: 0 pushes the stream further the way it already "
            "points, 1 writes at right angles (something new), 2 pushes it back.",
        ),
        Sounding(
            "mlp_write",
            "Feed-forward write",
            "soundings/layer_{i}/mlp_write",
            "How hard the layer's feed-forward half writes into the stream, over the size of the "
            "stream it read.",
        ),
        Sounding(
            "mlp_turn",
            "Feed-forward turn",
            "soundings/layer_{i}/mlp_turn",
            "Which way the feed-forward half writes: 0 along the stream, 1 across it, 2 against it.",
        ),
    )
}

