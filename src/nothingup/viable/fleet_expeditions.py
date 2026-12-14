"""Expedition definitions and glossary terms.

Extracted from `nothingup.viable.fleet` (which re-exports every symbol here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from nothingup.viable.fleet_catalog import (
    NURSERY,
    PARAGRAPH,
    PROXY,
    Fleet,
    _preset,
)


@dataclass(frozen=True)
class Outcome:
    metric: str
    better: Literal["lower", "higher"]
    about: str


@dataclass(frozen=True)
class Lever:
    key: str  # where it lives (a sampler field or a spec path)
    low: float | None = None
    high: float | None = None
    choices: tuple = ()
    fixed: bool = False  # never turned (it keeps every run comparable)
    about: str = ""


@dataclass(frozen=True)
class StopRule:
    max_runs: int
    about: str = ""


@dataclass(frozen=True)
class Expedition:
    key: str
    name: str
    goal: str
    ship: str  # the label its runs carry ("Loop", "First Light")
    fleet: Fleet
    preset: str
    outcomes: tuple[Outcome, ...]
    levers: tuple[Lever, ...]
    stop: StopRule
    runner: str  # the script that runs a batch
    fit: str = ""  # the script that fits the runs so far
    results: str = ""  # where each run's row lands
    steering: str = ""  # the scheduled task that steers it
    status: Literal["planned", "running", "paused", "done"] = "planned"
    ships: tuple[
        str, ...
    ] = ()  # kept for older readers; a voyage's ships are its runs' ships (voyages.py)
    stars: tuple[str, ...] = ()  # the stars it aims for (destinations, never ships)
    learned: str = ""  # what it found, once done: carried into the next voyage
    next_steps: tuple[str, ...] = ()  # what it suggests doing next
    # the launching order, when an expedition is more than a batch of ships: investigations that must
    # finish before a learning ship sails, then the ships themselves (9 November, Justin: "the expedition
    # page should list the ship launching order and the things like spying on Qwen3")
    plan: tuple[dict, ...] = ()
    # The goals are not stated here: they are rows in `fleet.expedition_goals` (13 November, Justin: "shouldn't it be
    # going straight to postgres?"), written with `thorp goals add` and read through thorp/expedition_goals.py. A
    # new expedition may still pass them, {"text", "detail", "why"}, to seed its rows once; after that the store owns
    # them, and a sync never touches a goal it holds.
    goals: tuple[dict, ...] = ()


EXPEDITIONS: dict[str, Expedition] = {
    lp.key: lp
    for lp in (
        Expedition(
            key="book_value",
            name="The book-value loop",
            goal="What is each kind of book worth on the Forgotten Tomes, and how many readings does it repay?",
            ship="Loop",
            fleet="First Fleet",
            preset=PROXY,
            outcomes=(
                Outcome("eval/hole-cards-unseen/bpb_mean_en", "lower", "the Forgotten Tomes score"),
                Outcome(
                    "nevermore/natural_max_score",
                    "higher",
                    "how near the shelf brought a Nevermore",
                ),
            ),
            levers=(
                Lever(
                    "alpha",
                    low=0.2,
                    high=2.0,
                    about="Dirichlet concentration: lower gives purer shelves",
                ),
                Lever(
                    "passes",
                    choices=(1, 2, 4, 8),
                    about="readings drawn per run, at least two values",
                ),
                Lever("stratum_floor", low=0.0, high=0.1, about="minimum share of every stratum"),
                Lever(
                    "read_mb", fixed=True, about="80 MB read per run, so every run is comparable"
                ),
            ),
            stop=StopRule(300, "cut from 2,000 to 300 at 00:45 (about 24 hours of the Mac)"),
            runner="scripts/loop.py",
            fit="scripts/loop_fit.py",
            results="data/loop/runs.csv",
            steering="thorp-loop-steer",
            status="done",
            ships=("Loop",),
            learned="Stopped at 07:05 on 7 November after about 20 runs (Justin: enough learned). The "
            "shelf explains about 60% of the spread between runs; English-original fiction is the most "
            "valuable kind for the Forgotten Tomes and translated verse the least; rereading up to four "
            "times costs nothing measurable; language variety slightly hurts on this English-heavy deck.",
        ),
        Expedition(
            key="first_light",
            name="First Light",
            goal="What is the quickest path to the first two stars, the previous-word and duplicate-word heads?",
            ship="First Light",
            fleet="First Fleet",
            preset=PROXY,
            outcomes=(
                Outcome(
                    "steps_to_lit/previous_word", "lower", "steps until a previous-word head is lit"
                ),
                Outcome(
                    "steps_to_lit/duplicate_word",
                    "lower",
                    "steps until a duplicate-word head is lit",
                ),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean_en",
                    "lower",
                    "the Forgotten Tomes score, still the final judge",
                ),
            ),
            levers=(
                Lever("tokeniser.vocab", choices=(2048, 4096, 16384)),
                Lever("optim.lr", choices=(1e-3, 2e-3, 4e-3)),
                Lever(
                    "shelf",
                    choices=("fiction", "verse", "pool"),
                    about="English-original fiction (baseline), verse, or the mixed pool",
                ),
                Lever(
                    "tokens",
                    fixed=True,
                    about="about 130M tokens read per round-1 run; passes fit the shelf",
                ),
            ),
            stop=StopRule(
                25, "a pathfinder, one lever at a time (14), combinations (up to 8), then 9m"
            ),
            runner="scripts/make_first_light.py",
            results="specs/first-light/",
            steering="thorp-first-light",
            status="done",
            learned="The pathfinder (twice the reading) won at 1.693 bpb; vocabulary 16,384 next (1.705); "
            "the baseline 1.781/1.797 across seeds (a 0.016 error bar); 2,048 and the 1e-3 learning rate "
            "were the worst arms and verse the worst shelf (1.92-1.93). No single head lit previous-word; "
            "the pathfinder lit it shared at step 1,575 (51.6M tokens). Vocab 2,048 and lr 2e-3, which the "
            "later 1m runs use, descend from this sweep.",
            stars=("previous_word", "duplicate_word", "nevermore"),
        ),
        Expedition(
            key="seedling",
            name="Laying the keel",
            goal="Does a pilot (1m) grown from a keel's foundation (300k) reach its stars sooner than one built from nothing? "
            "A rehearsal of Great Expectations at a few minutes a run.",
            ship="Keel",  # the label its runs carry ("Keel: ..."); the voyage key stays "seedling"
            fleet="First Fleet",
            preset=PROXY,
            outcomes=(
                Outcome(
                    "stars/previous_word/shared_score",
                    "higher",
                    "the previous-word star, one head or shared",
                ),
                Outcome(
                    "nevermore/natural_max_score", "higher", "steps until the Nevermore lights"
                ),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean_en",
                    "lower",
                    "the Forgotten Tomes score, still the final judge",
                ),
            ),
            levers=(
                Lever(
                    "seeded_from.mode",
                    choices=("freeze", "slow", "free"),
                    about="the inherited weights: frozen, at a tenth of the learning rate, or free",
                ),
                Lever(
                    "baseline",
                    fixed=True,
                    about="every other setting is First Light's vocabulary-2,048 run, the from-scratch baseline",
                ),
            ),
            stop=StopRule(
                7, "the keel pathfinder, then three ways of growing it into a pilot, two seeds each"
            ),
            runner="scripts/make_seedling.py",
            results="specs/seedling/",
            status="planned",
            stars=("previous_word", "duplicate_word", "nevermore"),
        ),
        Expedition(
            key="apprentice",
            name="The Magician's Apprentice",
            goal="Can a keel learn a trick another keel has never learnt, by having it handed over? "
            "The magician (the keel pathfinder) learns the previous-word trick; the apprentice reads the "
            "same books with each line's words shuffled, so it has no reason to; then the magician's "
            "heads are transplanted into the apprentice and it reads ordered text, against an apprentice "
            "that must learn the trick itself.",
            ship="Apprentice",
            fleet="First Fleet",
            preset=_preset(lambda r: r.get("kind") == "nursery", "300k"),
            outcomes=(
                Outcome(
                    "stars/previous_word/shared_score",
                    "higher",
                    "it performs the trick: lit from the first reading",
                ),
                Outcome(
                    "soundings/layer_{i}/bpb",
                    "lower",
                    "it uses the trick: its guesses on ordered text improve faster than the control's",
                ),
                Outcome(
                    "stars/previous_word/max_score",
                    "higher",
                    "it keeps the trick: the star stays lit as it trains",
                ),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean_en",
                    "lower",
                    "it is worth something: the Forgotten Tomes no worse than the control's",
                ),
            ),
            levers=(
                Lever(
                    "transplant",
                    choices=("handed over", "none"),
                    about="the magician's previous-word heads and position embeddings, or nothing",
                ),
                Lever(
                    "apprentice",
                    fixed=True,
                    about="both start from the same apprentice, trained on the shuffled shelf",
                ),
            ),
            stop=StopRule(
                6, "the magician, the apprentice, then handover and control, two seeds each"
            ),
            runner="scripts/make_apprentice.py",
            results="specs/apprentice/",
            status="done",
            learned="Not passed. The keel learned the previous-word trick only partly (0.21 by one head, 0.32 shared); the apprentice learned some of it even from shuffled words (0.13, 0.19), because word pieces still follow each other inside a word; and the handed-over heads did not perform the trick (0.01 at the first reading) and made the apprentice guess worse (Forgotten Tomes 2.142 against the control's 2.110): heads moved without the token embeddings they read are a trick without its deck.",
            stars=("previous_word", "offset_2", "nevermore"),
            next_steps=(
                "Hand over the deck with the trick: the heads together with the token and position embeddings and the layers beneath them, so the heads read the stream they learned on.",
                "Hand over within one lineage: the magician's own early checkpoint (before the trick formed) as the apprentice, so both share the same embeddings, and only the trick differs.",
                "Choose a trick that shuffling truly removes: a word-level one, such as copying a repeated phrase (the Nevermore), not the previous piece, which spelling needs whatever the order.",
                "Move the test up to the pilot (1m), whose pathfinder lights the previous-word star shared, so the donor has a trick worth handing over.",
                "Teach rather than transplant: let the apprentice learn from the magician's predictions on ordered text (distillation), and compare how soon the trick lights.",
            ),
        ),
        Expedition(
            key="table_talk",
            name="Table Talk",
            goal="A 9m you can converse with, in period English, and test: trained the way the Magician's "
            "Apprentice, First Light and Laying the keel teach (Justin, 09:30). Named after Coleridge's "
            "Table Talk (1835).",
            ship="Table Talk",
            fleet="First Fleet",
            preset=_preset(lambda r: r.get("name") == "The sea trial", "9m"),
            outcomes=(
                Outcome(
                    "tricks/turn_taking/score",
                    "higher",
                    "it answers and stops: ends its turn instead of writing yours",
                ),
                Outcome(
                    "tricks/on_topic/score",
                    "higher",
                    "its answer shares the question's subject more than a shuffled pairing does",
                ),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean_en",
                    "lower",
                    "the Forgotten Tomes score: conversation must not cost it its reading",
                ),
            ),
            levers=(
                Lever(
                    "recipe",
                    fixed=True,
                    about="First Light's quickest path: its vocabulary, learning rate and shelf",
                ),
                Lever(
                    "growth",
                    choices=("grown from the pilot", "from scratch"),
                    about="grown from a pilot if Laying the keel shows growing pays, else from scratch; never by transplanting heads alone (the Magician's Apprentice)",
                ),
                Lever(
                    "stages",
                    fixed=True,
                    about="reading, then dialogue (plays, dialogues, catechisms, table talk, letters), then conversation in turns",
                ),
            ),
            stop=StopRule(
                4,
                "two seeds of the chosen recipe, and one of the alternative growth, then the conversation",
            ),
            runner="",
            status="done",
            learned='Merged into kipling as goal 7, 11 November: the same deliverable (a 9m we can talk to) under the period-English recipe.',
            stars=("previous_word", "nevermore"),
        ),
        Expedition(
            key="apprentice_2",
            name="The Magician's Apprentice II",
            goal="The first apprentice voyage's five next steps, at the pilot, where the trick is lit: hand over "
            "the deck with the trick; hand over within one lineage; a word-level trick (the Nevermore); all at the "
            "pilot; and teach rather than transplant.",
            ship="Apprentice II",
            fleet="First Fleet",
            preset=PROXY,
            outcomes=(
                Outcome(
                    "stars/previous_word/shared_score",
                    "higher",
                    "performs the trick from the first reading",
                ),
                Outcome(
                    "nevermore/natural_copy_gain",
                    "higher",
                    "copying: the word-level trick, for the Nevermore handover",
                ),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean_en",
                    "lower",
                    "worth something: the Forgotten Tomes no worse than the control",
                ),
            ),
            levers=(
                Lever(
                    "handover",
                    choices=(
                        "the deck (previous word)",
                        "the deck (Nevermore)",
                        "its own heads, handed back",
                        "taught",
                        "none",
                    ),
                    about="what the receiver gets, against a control that gets nothing",
                ),
                Lever(
                    "reading",
                    fixed=True,
                    about="one pass of the ordered English-original fiction at learning rate 1e-3",
                ),
            ),
            stop=StopRule(14, "two donors, then six experiments with two seeds each"),
            runner="scripts/make_apprentice2.py",
            results="specs/apprentice2/",
            status="done",
            learned='Merged into seedling as goal 2, 11 November: both ask what a pilot inherits from the rung below.',
            stars=("previous_word", "nevermore"),
        ),
        Expedition(
            key="best_keel",
            name="The best keel",
            goal="The 300k that performs best on its four discovery rungs (Like father, like son; Fire and ice; "
            "One, two, three; Again and again): the end of the current queue.",
            ship="Best keel",
            fleet="First Fleet",
            preset=NURSERY,
            outcomes=(
                Outcome(
                    "tricks/kin_test/lift", "higher", "Like father, like son (the Origin chain)"
                ),
                Outcome("tricks/fire_test/lift", "higher", "Fire and ice (the energy chain)"),
                Outcome(
                    "tricks/counting_test/lift", "higher", "One, two, three (Mendeleev's chain)"
                ),
                Outcome("tricks/again_test/lift", "higher", "Again and again (the eternal return)"),
            ),
            levers=(
                Lever(
                    "vocab",
                    choices=("1,024", "2,048", "4,096"),
                    about="the tokeniser's vocabulary, on the loop pool",
                ),
                Lever("lr", choices=("1e-3", "3e-3", "1e-2"), about="the peak learning rate"),
                Lever("context", choices=("256", "1,024"), about="the window"),
                Lever("passes", choices=("1", "2", "4"), about="readings of the shelf"),
                Lever(
                    "shelf",
                    choices=("fiction", "verse", "pool", "nursery", "nursery then fiction"),
                    about="what it reads; the nursery shelf is 214 English children's books, and the last is two stages",
                ),
            ),
            stop=StopRule(
                27,
                "round 1: the baseline and 11 one-lever changes, two seeds each; round 2: the winners combined, three seeds",
            ),
            runner="scripts/make_best_keel.py",
            results="data/runs/best-keel.md",
            status="done", learned='Closed 11 November: the four rungs are already held by 15 of 55 300k runs; 300k@v0.0.6-pins leads at mean lift 0.573 at its final reading (kin 0.592, fire 0.620, counting 0.680, again 0.402). The kb-* sweep never sailed and the question is answered by ranking runs the fleet already has.',
        ),
        Expedition(
            key="two_facts",
            name="The two-fact problem",
            goal="The ladder's first major voyage (Justin, 10:45): every class climbs closer to chaining two facts "
            "than the class beneath, so that the 50m can attempt the four chaining rungs (Nature's breeder, the mill "
            "test, the between test, the pigeonhole test). Judged on the leaderboard: each class's best run by its "
            "climb (thorp/leaderboard.py). Even if the 50m fails, the climb is the result.",
            ship="Two facts",
            fleet="First Fleet",
            preset=PARAGRAPH,
            outcomes=(
                Outcome(
                    "climb",
                    "higher",
                    "the leaderboard's climb, 0 to 5: rungs performed from the bottom of each chain, plus the next rung's progress",
                ),
                Outcome(
                    "chaining_lift",
                    "higher",
                    "the mean lift on the four 50m rungs, two facts chained; lit at 0.1",
                ),
            ),
            levers=(
                Lever(
                    "shelf",
                    choices=("general", "a reasoning shelf as a late stage"),
                    about="books dense in 'A, and B, so C': Euclid, the logic books, Plato, Faraday, Tyndall, Huxley",
                ),
                Lever(
                    "tack",
                    choices=("plain", "conclusion-weighted"),
                    about="extra weight on the tokens after so, therefore, hence",
                ),
                Lever(
                    "depth",
                    choices=("the class's shape", "deeper and narrower at the same size"),
                    about="chaining needs layers in sequence",
                ),
                Lever(
                    "reading",
                    choices=("compute-optimal", "far past it"),
                    about="composition can appear late, after the loss has flattened",
                ),
                Lever(
                    "seed",
                    choices=("from scratch", "grown from the class below"),
                    about="start with the facts, learn to combine them",
                ),
            ),
            stop=StopRule(
                8,
                "round 1, the baseline: the keel, the pilot, the speller and the stylist, two seeds each",
            ),
            runner="scripts/make_two_facts.py",
            results="thorp/leaderboard.py",
            status="done",
            learned="Merged into the knockout as goal 8, 11 November: chaining rising with class is the knockout's question one rung up.",
            stars=("nevermore", "mover"),
        ),
        Expedition(
            key="card_census",
            name="The card census",
            goal="Which of the necessary cards (previous-word, the Nevermore, the mover, the comparator; every model that "
            "chains holds all four) can each class draw at all? The 300k in 17 variations, then the 1m in 21; once a "
            "model holds all four, the work turns to chaining (Justin, 13:00).",
            ship="Cards",
            fleet="First Fleet",
            preset=NURSERY,
            outcomes=(
                Outcome("stars/previous_word/max_score", "higher", "previous-word, lit at 0.5"),
                Outcome("nevermore/natural_max_score", "higher", "the Nevermore, lit at 0.3"),
                Outcome("stars/mover/max_score", "higher", "the mover, lit at 0.2"),
                Outcome("stars/comparator/max_score", "higher", "the comparator, lit at 0.3"),
            ),
            levers=(
                Lever(
                    "positions",
                    choices=("learned", "rotary"),
                    about="rotary positions: the relative skill a Nevermore needs",
                ),
                Lever(
                    "tack",
                    choices=("plain", "copy-weighted", "conclusion-weighted"),
                    about="what the loss weighs most",
                ),
                Lever(
                    "shelf",
                    choices=("fiction", "verse", "nursery", "fiction then the reasoning shelf"),
                    about="repetition, simplicity, argument",
                ),
                Lever(
                    "shape",
                    choices=("the class's", "more, smaller heads", "one more layer"),
                    about="the same budget spent differently",
                ),
                Lever(
                    "reading",
                    choices=("4 passes", "8 passes"),
                    about="reading past an induction head's sudden jump",
                ),
                Lever(
                    "lr", choices=("lower", "the class's", "higher"), about="the peak learning rate"
                ),
                Lever(
                    "vocab",
                    choices=("the class's", "half"),
                    about="a smaller vocabulary leaves more of the model to its layers",
                ),
            ),
            stop=StopRule(
                38,
                "the 300k in 17 variations and the 1m in 21 (13 here and round 2's four, two seeds each), one seed each",
            ),
            runner="scripts/make_card_census.py",
            results="data/runs/cards/census-<class>.md",
            status="retired",
            stars=("previous_word", "nevermore", "mover", "comparator"),
        ),
        Expedition(
            key="knockout",
            name="The knockout",
            goal="Are the four necessary cards causally necessary for chaining, or do they only appear beside it? In "
            "models that chain, silence each card's heads and measure what chaining loses, against silencing as many "
            "random heads (Justin, 13:30). Outside models only: it does not use the training queue.",
            ship="Knockout",
            fleet="First Fleet",
            preset=PARAGRAPH,
            outcomes=(
                Outcome(
                    "cause_gain",
                    "lower",
                    "the logic deck's cause-and-effect gain with a card silenced",
                ),
                Outcome(
                    "chaining_lift",
                    "lower",
                    "the four chaining tests' mean lift with a card silenced",
                ),
            ),
            levers=(
                Lever(
                    "card",
                    choices=(
                        "previous-word",
                        "the Nevermore",
                        "the mover",
                        "the comparator",
                        "random heads",
                    ),
                    about="whose heads are silenced: the card's 8 strongest, or 8 random heads from no card (3 draws)",
                ),
                Lever(
                    "model",
                    choices=("Qwen3 4B", "Phi-4-mini", "SmolLM3 3B", "Llama 3.2 3B", "Phi-2"),
                    about="the models that chain",
                ),
            ),
            stop=StopRule(5, "the five models that chain, one reading each (deterministic)"),
            runner="thorp/knockout.py",
            results="metasystem.s4_outside_readings, knockout-<model>",
            status="retired",
            stars=("previous_word", "nevermore", "mover", "comparator"),
        ),
        Expedition(
            key="induction",
            name="Discovering the induction head",
            goal="The first Nothing Up to grow an induction head (the Nevermore, natural score 0.3): the 300k first, fed text at "
            "the Pareto frontier of in-window trigram repetition (thorp/trigrams.py), period books only, against a twin "
            "fitout of the same shelves and amounts with books chosen at random (Justin, 14:40; top of the queue).",
            ship="Fitout: Trigram engine",
            fleet="First Fleet",
            preset=NURSERY,
            outcomes=(
                Outcome(
                    "nevermore/natural_max_score",
                    "higher",
                    "the Nevermore on real prose, lit at 0.3",
                ),
                Outcome(
                    "nevermore/natural_copy_gain",
                    "higher",
                    "the copy gain: what the second reading of a passage saves",
                ),
                Outcome(
                    "stars/previous_word/max_score",
                    "higher",
                    "previous-word, the Nevermore's first layer, lit at 0.5",
                ),
            ),
            levers=(
                Lever(
                    "selection",
                    choices=("by repetition (the Pareto frontier first)", "at random"),
                    about="the same shelves, amounts and passes; only which books",
                ),
                Lever(
                    "repetition engine share",
                    choices=("the trigram engine's", "more", "less"),
                    about="how much of the reading is the repetition engine (nursery, how-to, formulaic dialogue)",
                ),
            ),
            stop=StopRule(4, "round 1: the trigram engine and its random twin, two seeds each"),
            runner="thorp/fitouts.py",
            results="data/runs/fitouts/",
            status="done", learned='Closed 11 November, answered negative: the trigram engine never beat its random-book twin on the Nevermore (0.0087/0.0071 against 0.0103/0.0077, four runs home, mark 0.3). The Nevermore was later lit at 9m by the metre scaffold (0.608), so the mechanism exists but repetition is not what grows it.',
            stars=("nevermore", "previous_word"),
        ),
        Expedition(
            key="ogden",
            name="Ogden v0.1",
            goal="One fixed corpus for every class, as the Pile was for Pythia (Justin, 19:20): the 592 store books "
            "whose ordinary words keep closest to Ogden's Basic English (Ogden-ness 68% or more, thorp/ogden.py), on "
            "clean text, one shared 2,048-piece tokeniser, four passes. 300k, 1m and 9m read the same text in the same "
            "order, so what differs is size alone: which cards and stars form at 9m, and do the 300k's trends point there?",
            ship="Fitout: Ogden v0.1",
            fleet="Star Fleet",
            preset=NURSERY,
            outcomes=(
                Outcome("nevermore/natural_max_score", "higher", "the Nevermore, lit at 0.3: copying from the window"),
                Outcome("stars/previous_word/max_score", "higher", "previous-word, lit at 0.5"),
                Outcome("stars/mover/max_score", "higher", "the mover, lit at 0.2"),
                Outcome("stars/comparator/max_score", "higher", "the comparator, lit at 0.3"),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean",
                    "lower",
                    "the Forgotten Tomes, bits per byte (clean text: not compared with raw voyages)",
                ),
            ),
            levers=(
                Lever(
                    "class",
                    choices=("the keel", "the pilot", "the speller"),
                    about="the only thing that differs between voyages",
                ),
                Lever("seed", choices=("1", "2"), about="the noise: each class sails twice"),
            ),
            stop=StopRule(
                6,
                "v0.1: three classes, two seeds each, pretraining only; read every 64 steps (~2.1M tokens) so the "
                "classes line up by tokens read. The goals (Justin, 19:45; 'Ogden doesn't need to know about the world, "
                "just the shapes of the world'): the keel the best 2-word guesser, the pilot the best 3-word guesser, "
                "the speller the best 4-word guesser: each class's top guess of the next keyed word (Ogden's 850 and "
                "<name>, <number>, <thing>) on the Forgotten Tomes beats the corpus's own keyed n-gram table with 1, 2 "
                "and 3 words of context (backing off where it never saw the context), on both seeds",
            ),
            runner="thorp/fitouts.py",
            results="data/runs/fitouts/",
            status="done", learned='Closed 11 November: the corpus is fixed (592 books, 2,048 pieces, four passes) and read at every class, two seeds each. previous-word rises 0.344-0.396 to 0.528-0.633 and the comparator 0.106-0.181 to 0.477-0.675 from 300k to 9m, two seeds; the Nevermore and the mover do not (0.147 and 0.077 at 9m). Ogden v0.2 carries the next goals.',
            stars=("nevermore", "previous_word", "mover", "comparator"),
        ),
        Expedition(
            key="smallest_bridge",
            name="The Smallest Bridge",
            goal="The smallest Nothing Up that plays the Bridge, the Mover and the Counter (Justin, 2026-11-08 08:00: 'a "
            "plan for an expedition using numerous size ships in order to get the bridge card and the mover and counter "
            "at the lowest size possible ... take their learnings to follow up journeys'; 08:20: 'get the rare word and "
            "premise maker into the model as soon as possible, then try simulate the bridge and then move to see if we "
            "can get the nevermore, counter and mover'). Each voyage in three stages: the Basics pinned from the first "
            "step, the Bridge (a riddle) pulled on composed items once they are held, the Faces earned. The ships descend "
            "9m, 1m, the three-layer keel, the keel, each carrying the last one's recipe; a failed descent sails again "
            "with the bigger ship as teacher.",
            ship="Fitout: Ogden (The Smallest Bridge)",
            fleet="First Fleet",
            preset=_preset(lambda r: r.get("name") == "The sea trial", "9m"),
            outcomes=(
                Outcome("stars/bridge/max_score", "higher", "the Bridge, played at 0.5 nats"),
                Outcome("stars/mover/shared_score", "higher", "the Mover's look, at 0.2 (with the one-hop lift at 0.1)"),
                Outcome("tricks/logic_test/lift_one_hop", "higher", "the Mover's ability, at 0.1"),
                Outcome("counter/probe_r2", "higher", "the Counter, R² at 0.5"),
                Outcome("nevermore/natural_copy_gain", "higher", "the Nevermore, copy gain at 1.0"),
                Outcome("eval/hole-cards-unseen/bpb_mean", "lower", "the language's cost: the Forgotten Tomes"),
            ),
            levers=(
                Lever("class", choices=("the speller", "the pilot", "the three-layer keel", "the keel"),
                      about="descending: each class sails once the one above has shown the recipe"),
                Lever("stage", choices=("all at once", "staged"), about="the full deck at once (leg 0) against in order"),
                Lever("teacher", choices=("none", "the bigger ship"), about="only when a descent fails"),
                Lever("seed", choices=("1", "2"), about="the smallest success sails a second seed"),
            ),  # fmt: skip
            stop=StopRule(
                12,
                "Legs 0 to 4 (DECISIONS.md, 'The Smallest Bridge, pre-registered'); a card is played by the deck's rules "
                "(wager.falls) and counts at a class only on two seeds",
            ),
            runner="thorp/fitouts.py",
            results="data/runs/fitouts/",
            status="done",
            learned='Merged into card_census as goal 2, 11 November: it asks how small the four cards can still be drawn.',
            stars=("bridge", "mover", "nevermore"),
        ),
        Expedition(
            key="logic_tutor",
            name="The logic tutor",
            goal="Can chaining two facts be taught to an Ogden speller rather than read into it, and does a bigger "
            "model's writing teach it better than a program's? (Justin, 19:58: 'Pre-register it'.) From each Ogden "
            "v0.1 9m seed's last checkpoint, a 16M-token stage: the same skeletons of invented facts (order, cause, "
            "membership, proportion) written in strict Basic English by Qwen 3.8 27B (tutor) or in fixed frames "
            "(template), each half and half with Ogden replay, against replay alone. The trick is taught; the stars "
            "and cards are read, never handed over.",
            ship="Logic tutor",
            fleet="First Fleet",
            preset=_preset(lambda r: r.get("name") == "The sea trial", "9m"),
            outcomes=(
                Outcome("tricks/logic_test/gain", "higher", "the chaining gain on the logic deck, performed at 0.1"),
                Outcome("tricks/logic_test/score", "higher", "the share of logic items right, performed at two-thirds"),
                Outcome(
                    "tricks/logic_test/gain_counterfactual",
                    "higher",
                    "transfer: the counterfactual relation, never taught",
                ),
                Outcome("tricks/logic_test/lift_three_hop", "higher", "transfer: three-fact chains, never taught"),
                Outcome("stars/mover/max_score", "higher", "the mover, lit at 0.2"),
                Outcome("nevermore/natural_max_score", "higher", "the Nevermore, lit at 0.3"),
                Outcome(
                    "eval/hole-cards-unseen/bpb_mean",
                    "lower",
                    "the guard: the Forgotten Tomes no worse than replay by more than 0.02 bits per byte",
                ),
            ),
            levers=(
                Lever(
                    "arm",
                    choices=("tutor", "template", "replay"),
                    about="who wrote the taught half of the stage: a bigger model, a program, or nothing (Ogden replay)",
                ),
                Lever("seed", choices=("1", "2"), about="each arm continues from that seed's Ogden 9m"),
            ),
            stop=StopRule(
                6,
                "Three arms, two seeds, one 16M-token stage each. Verdicts across both seeds (DECISIONS.md, 'The "
                "logic tutor, pre-registered'): taught (a taught arm performs chaining by the deck's rule and both "
                "seeds beat both replay seeds); the teacher worth having (both tutor seeds beat both template seeds); "
                "nothing lost (the Forgotten Tomes within 0.02 bits per byte of replay).",
            ),
            runner="thorp/fitouts.py",
            results="data/runs/fitouts/",
            status="done",
            learned='Merged into the knockout as goal 9, 11 November: whether chaining can be taught is what the causal cards are for.',
            stars=("nevermore", "mover", "comparator"),
            next_steps=(
                "Write the skeleton generator: two facts and a checked conclusion over fresh invented words, four "
                "relations, counterfactual and three-fact chains held out",
                "Write the two writers (the tutor through Qwen 3.8 27B, strict Basic English with triples to check; "
                "the template in fresh frames) and the audits: Ogden words only, no six-word overlap with the logic "
                "deck or the chains' pairs, the 50m rungs' content words kept out",
                "Measure the teacher's generation rate on 1,000 passages, and read 100 by hand (95% must keep the logic)",
                "Justin's decision: an S5 policy for taught text (marked, off the period leaderboard, never scored "
                "against its teacher)",
                "Write the six specs, seeded from fu-ogden-v0-1@9m-pre-s1 and -s2, once both are home",
            ),
        ),
    )
}


EXPEDITIONS["two_bets"] = Expedition(
    key="two_bets",
    name="The two bets",
    goal="Faces's word bet against its type bet on the same held-out points (Justin, 8 November: 'Pan must be the "
    "best at betting. so its current bet is the next word in a two word sequence. But the other bet should be "
    "about betting the type of the word too. and then we'd compare those scores'): the same model, two ways of "
    "reading its distribution, the next keyed word and the next word's type.",
    ship="Faces",
    fleet="First Fleet",
    preset=NURSERY,
    outcomes=(
        Outcome("shapes/keyed_top1", "higher", "the word bet: the next keyed word"),
        Outcome("shapes/type_top1_keyed", "higher", "the type bet on the same points"),
    ),
    levers=(Lever("bet", choices=("word", "type"), about="the same checkpoint, two bets"),),
    stop=StopRule(2, "Faces's two seeds, both bets read from the same checkpoints"),
    runner="thorp/evaluators/shapes.py",
    results="data/runs/",
    status="done", learned='Closed 11 November: the type bet beats the word bet on both Pan seeds (shapes/type_top1_keyed 0.3314/0.3145 against shapes/keyed_top1 0.2159/0.2141, +0.12 and +0.11, over the 0.10 prediction).',
    ships=("Faces",),
)


# The names before 2026-11-07 16:20 (Justin: "the voyages should become expeditions and a ship's runs
# should become voyages"), kept as aliases until every reader has moved.
Voyage = Expedition
VOYAGES = EXPEDITIONS

TERMS = {
    "expedition": "a line of experiments with one goal, its levers and its stop rule (fleet.EXPEDITIONS); "
    "what was called a voyage before 2026-11-07",
    "voyage": "one ship's run: one spec trained once, with its run id, in the ledger's runs table; "
    "what was called a run",
    "ship": "a class and a fitout; its voyages are its sailings",
    "library": "a book list Nothing Up reads from, scores on or refuses (thorp/library.py; the ship's two "
    "stores are the canonical libraries); what was called a shelf",
    "library aboard": "the libraries a voyage carried, with each one's books, tokens and hash "
    "(library.aboard(run_id))",
}


EXPEDITIONS["kipling"] = Expedition(
    key="kipling",
    name="The Kipling Expedition",
    goal="SOP v0.0.6 (Justin, 9 November), named for Kipling: six honest serving-men (What and Why and When and How and Where and Who) are the question answering, and \"If—\" is a poem of nothing but constraints, which is what instruction following is. Four aims on one standard, and one ship that carries them. (1) Beat IFEval: "
    "prompt-level strict on the official 541, by whatever way is quickest; the way is rigged, and said so (the ship "
    "is taught a checker-proof response for each official prompt, 499 of the 541 being provable). The 9m must come "
    "close (65%); the final reading is the 21m's, against GPT-4's 76.89%. (2) Control tokens in our embeddings: "
    "the marked ship against the plain one, proved or not on the answer's own loss on held-out questions, seed for "
    "seed. (3) A 9m that can be chatted to: the return leg on the dialogue shelf and the instruction turns. (4) The "
    "probe phase in pretraining: pulse the pull off and read each pinned head's leak when it goes and recovery when "
    "it returns, against the heads that do not respond at all. The best-in-class ship (ten pins, each released or "
    "held as the probe reads, shared key/value heads, marks if they are proved) is confirmed at 9m and, if it "
    "holds, sailed once more at 21m: the final Kipling ship. ARC-AGI-2, Kipling's fifth aim for a day, belongs to "
    "Arc de Triomphe (Justin, 11 November: 'ARC-AGI-2 should be in the arc de triumphe expedition, not Kipling').",
    ship="SOP v0.0.6",
    fleet="Star Fleet",
    preset="300k",
    outcomes=(
        Outcome("ifeval/prompt_strict", "higher", "IFEval, prompt-level strict, the official 541 (rigged, and labelled so)"),
        Outcome("ifeval/instruction_strict", "higher", "instruction-level strict, as the proof beside it"),
        Outcome("answers/bpb", "lower", "the answer's bits per byte on held-out questions: the control-token proof"),
        Outcome("answers/prompt_strict", "higher", "IFEval on prompts never trained on: the honest number beside the rigged one"),
        Outcome("tricks/logic_test/lift_one_hop", "higher", "following one stated premise: the step before two"),
    ),
    levers=(
        Lever("control tokens", choices=("marked", "plain"), about="the turns as <question>/<answer>/<end> pieces, or as plain words"),
        Lever("scaffold control", choices=("fixed 25/100", "probed", "released by pin"), about="the pull's schedule, a pin at a time"),
        Lever("class", choices=("300k", "9m", "21m"), about="which ship reads the standard"),
    ),
    stop=StopRule(24, "the approved order (Justin, 11 November): the 300k investigations and the 9m pilot, then three "
                      "holds, each a line of the queue with its rule on it: the candidate signed, the candidate beating "
                      "the ten-pin arm, and the 9m holding (it chats, IFEval at 65% or better, the control-token "
                      "verdict in, its pins kept) before the 21m sails"),
    runner="thorp/train.py",
    results="data/runs/",
    status="retired",
    plan=(
        {"n": 1, "kind": "investigation", "name": "audit Qwen3 4B's heads",
         "detail": "a census of all 1,152 heads (36 x 32): done (10 November), in the store",
         "queue": "home"},
        {"n": 2, "kind": "ship", "name": "9m@v0.0.5-return-rigged",
         "detail": "the pilot: the return leg on the finished 9m@v0.0.5, the dialogue shelf and then every provable "
                   "IFEval prompt. Does memorising work at 9m, and the first 9m to chat to",
         "queue": "first"},
        {"n": 3, "kind": "ship", "name": "300k@v0.0.6 and 300k@v0.0.6-marks, two seeds each",
         "detail": "the plain base and the marked ship (the markers in the text, single pieces): what the marks cost "
                   "in pretraining. The plain pair is also the matched base of the shared-heads arm",
         "queue": "after 2"},
        {"n": 4, "kind": "ship", "name": "the four return legs at 300k",
         "detail": "300k@v0.0.6-return(-s2) and 300k@v0.0.6-marks-return(-s2): the control-token proof, the answer's "
                   "bits per byte on the 139 held-out prompts, marked against plain, seed for seed",
         "queue": "after 3"},
        {"n": 5, "kind": "ship", "name": "300k@v0.0.6-probe, two seeds, and the probe reading",
         "detail": "the ten pins with the pull pulsed off five times (thorp/probe_phase.py): which pins are held by "
                   "heart, which need the pull, which never took the card",
         "queue": "after 4"},
        {"n": 6, "kind": "hold", "name": "Justin signs the candidate",
         "detail": "the per-pin release schedule from the probe reading; marks in or out from the proof",
         "queue": "ships/specs/kipling-candidate.hold"},
        {"n": 7, "kind": "ship", "name": "300k@v0.0.6-kipling, two seeds",
         "detail": "the characteristics together for the first time; must beat the ten-pin arm before the 9m sails",
         "queue": "after 6; written at the hold"},
        {"n": 8, "kind": "ship", "name": "9m@v0.0.6-kipling and its return leg",
         "detail": "does it hold at 9m: every kept pin at half its 300k reading or better, every released pin at half "
                   "its reading at release, bits per byte within 0.03 of the plain 9m (1.501), one-hop no lower than "
                   "the 300k candidate; then the return leg, the 9m that chats and is read on IFEval",
         "queue": "after 7"},
        {"n": 9, "kind": "hold", "name": "before the 21m",
         "detail": "the 9m chats; IFEval at 9m is 65% or better; the control-token verdict is in; the pins hold",
         "queue": "after 8"},
        {"n": 10, "kind": "ship", "name": "21m@v0.0.6-kipling and its return leg",
         "detail": "the final Kipling ship; the final IFEval reading, against 76.89%",
         "queue": "after 9"},
    ),
)


# Arc de Triomphe (11 November, Justin): the expedition after Kipling. Leg 1 reads Qwen on ARC-AGI-2 and
# audits it until the score has a cause; leg 2 carries what transfers down the ladder to find the smallest
# ship that scores above 5, and teaches our ships to reason on the way. The plan and its pre-registered
# marks are in ships/plans/arc-de-triomphe.md; the decisions are in DECISIONS.md under the same name. Its
# investigations are specs under ships/specs/investigations/, queued beside the voyages (thorp/investigate.py).
ARC_FLOOR = 5.0  # the mark: pass@2 above 5% on the 120-task public evaluation set, i.e. 7 tasks or more

EXPEDITIONS["arc_de_triomphe"] = Expedition(
    key="arc_de_triomphe",
    name="Arc de Triomphe",
    goal="The expedition after Kipling (Justin, 11 November: 'reverse engineer Qwen's 27B architecture against the "
    "ARC-AGI-2 score ... a deep audit of every head, card, whatever that then indicates how it's working when "
    "asked the question and to determine definitely why Qwen 27 is the only model of its size that scores so high "
    "on that test'; then 'taking the findings from auditing Qwen 27B and applying them against 300k, 1m, 9, and "
    "then the 21m to try get a 21m to score on ARC-AGI-2 ... we need to understand what the theoretical lowest "
    "size model is that can score above 5'; and, the same day, 'another goal for Arc de Triomphe is for Nothing up "
    "my sleeve ships to be able to have reasoning'; and, later that afternoon, 'one of the goals must be for us to have our "
    "first reasoning model'). Four aims. (1) The audit: read Qwen on ARC-AGI-2 with its "
    "reasoning off and on, starting with Qwen3 4B, whose every head is already on the census, then take Qwen3.8 "
    "27B apart — the reasoning ladder (ARC Prize verified 42.4 at xhigh, 22.8 low, 13.2 medium, 1.5 with reasoning "
    "off), the same-shape predecessor and the same-size peers, the traces, and a causal census of every component "
    "(16 full-attention layers of 24 heads, and 48 Gated DeltaNet layers read with the linear-attention "
    "instrument) — until each of four stated causes is held or refuted. (2) The arch: what the audit says "
    "transfers is written into the standard and sailed at 300k, 1m, 9m and 21m, each rung earning the next, to "
    "find the smallest ship that scores above 5 on the 120-task public evaluation set. (3) Our first reasoning "
    "model: a Nothing Up ship that thinks before it answers and answers better for it, read the way "
    "Qwen is read, the same ship with its thinking off against on. It is the first ship whose reasoning gain is "
    "above zero on two seeds, which the ladder asks of the 1m. (4) The AI2 ARC audit (this afternoon: 'talk me through "
    "how we can audit all those results on the 9 foreign ships to see if we can figure out where our best ship is "
    "against SmolM2 360m'): the nine outside readings on AI2 ARC taken apart — a per-question receipt for every one of "
    "them, determinism, the format ablations and a contamination probe — and our own ships read on the same test and "
    "the same normalisation, so the tenth-the-size claim finally has a reading with a gradient under 1B: the 50m at "
    "41M beside SmolLM2-360M at 360M, 8.8 times its size, with the chaining deck as the second axis. ARC-AGI-2 gives "
    "nothing under 1B (every model of this size solves 0 tasks), so the audit is what makes the band's ranking a "
    "result rather than a claim. The outside markers are already below the 21m: a 7M recursive model is "
    "reported at about 8 and a model with no pretraining at about 4, neither of them a language model, so the open "
    "question is the smallest ship of our kind, not whether the size is possible.",
    ship="Arc de Triomphe",
    fleet="Star Fleet",
    preset="300k",
    outcomes=(
        Outcome("arc/pass@2", "higher", "ARC-AGI-2, exact match in two attempts on the 120-task public evaluation "
                                        "set; the mark is above 5 (7 tasks or more)"),
        Outcome("arc/reasoning_gain", "higher", "pass@2 with the thinking on, less the same model or ship with it "
                                                "off: what reasoning buys (Qwen3.8 27B: 42.4 against 1.5). The first of "
                                                "our ships to hold it above zero on two seeds is our first "
                                                "reasoning model"),
        Outcome("arc/cell_accuracy", "higher", "the partial reading beside it, never a substitute for exact"),
        Outcome("arc/format_rate", "higher", "the share of answers that parse as a grid: the 300k's rung"),
        Outcome("arc/held_out_train", "higher", "exact match on training tasks held out of the reading: the 1m's rung"),
        Outcome("arc_easy/accuracy", "higher", "AI2 ARC-Easy, zero-shot with the option's text as the continuation "
                                               "(thorp/arc_ai2.py): the one peer-recognised test under 1B, and the only "
                                               "ARC test with a gradient at this size. Our ship's reading against "
                                               "SmolLM2-360M's 64.8% at 8.8 times its size; the mark is set after "
                                               "the audit, not before it"),
        Outcome("arc_challenge/accuracy", "higher", "AI2 ARC-Challenge beside it: at or under its 25% floor for every "
                                                    "model trained before 2025, so it is a horizon, not a rank"),
    ),
    levers=(
        Lever("reasoning", choices=("off", "on"),
              about="both legs: the thinking switch on an outside model; on our ships, a thinking span written "
                    "before the answer. Every reading is taken both ways"),
        Lever("reasoning effort", choices=("none", "low", "medium", "xhigh"),
              about="leg 1, the 27B: the template's instruction, not a budget; the dose-response on the same 120 tasks"),
        Lever("subject", choices=("Qwen3 4B", "Qwen3.8 27B", "Qwen3.6 27B", "Gemma 4 26B A4B", "gpt-oss 20B", "Phi-4 14B"),
              about="leg 1: the 4B first, then the 27B, its same-shape predecessor and the same-size peers"),
        Lever("weights", choices=("bf16", "4-bit MLX"), about="leg 1: the audit runs on whichever holds the score"),
        Lever("class", choices=("300k", "1m", "9m", "21m"), about="leg 2: the rung; each sails only if the one below "
                                                                 "clears its mark"),
        Lever("model.context", choices=(1024, 4096, 8192),
              about="leg 2: 2 of the 120 evaluation tasks fit 1,024 pieces whole, 87 fit 4,096, 118 fit 8,192, "
                    "before any room to think"),
        Lever("content", choices=("training tasks", "augmented", "generated"),
              about="leg 2: the 1,000 training tasks, their rotations, flips and recolourings, then generated tasks"),
        Lever("thinking taught from", choices=("worked rules", "Qwen's traces"),
              about="leg 2: what a ship's thinking span is learned from: rules written out by the generator that "
                    "made the task, or the outside model's own traces (modern prose, so an opt-in)"),
        Lever("test-time reading", choices=("off", "on"),
              about="leg 2: a short reading of the task's own example pairs before answering (ARC's rule allows "
                    "it; every small entry that scores uses it)"),
        Lever("scaffold", choices=("off", "Qwen's map"),
              about="leg 2: the components leg 1 finds causal, pinned as cards, against the same ship without them"),
    ),
    stop=StopRule(30, "leg 1's ten investigations in order, none skipped; then at most five voyages a rung. The "
                      "expedition ends at the smallest rung that reads above 5 on two seeds, or with the 21m's "
                      "best reading and the floor stated as above 21m for this method. No learning ship sails "
                      "before leg 1's verdict is written and Justin has signed the standard it becomes. The AI2 ARC "
                      "audit (steps 15 to 18) is independent of that order: it reads a test and trains nothing, so "
                      "it may run at any time and blocks no ship."),
    runner="thorp/train.py",
    results="data/runs/",
    status="done",
    learned="Merged into the knockout, 11 November (Justin: 'all the arc de triomphe goals can be migrated to "
    "the knockout and we can cancel the arc de triomphe'). Its four goals are the knockout's goals 4 to 7, "
    "position for position; this expedition trains nothing of its own and is closed. The plan, the marks and "
    "the pre-registered reads below stand as the record of what was designed.",
    plan=(
        {"n": 1, "kind": "investigation", "name": "Qwen3 4B on ARC-AGI-2, reasoning off and on",
         "detail": "the start (Justin, 11 November): the 120 public evaluation tasks read twice on the model whose "
                   "1,152 heads are already on the census, once with its thinking switched off and once with it "
                   "on, every trace kept. The morning pilot's zero was the thinking cut at 256 pieces before any "
                   "grid was written. What the 4B gains from reasoning is the first number, and the solved tasks "
                   "are the contrast set its heads are read on.",
         "queue": "investigations/arc-qwen3-4b"},
        {"n": 2, "kind": "investigation", "name": "the instrument for the 48 linear-attention layers",
         "detail": "built before the audit (thorp/deltanet.py): the exact effective attention of a Gated DeltaNet "
                   "head, so the cards can read it; and removal, mean-removal and patching by real layer index, "
                   "which hold through cached generation. It rebuilds each layer's own output to 0.3% on the 0.8B "
                   "of the same family; the check on the 27B itself is queued.",
         "queue": "investigations/deltanet-check-qwen3.8-27b"},
        {"n": 3, "kind": "investigation", "name": "a harness that can reproduce the 27B's number",
         "detail": "the ARC Prize prompt form and two attempts, the model's own chat template with the reasoning "
                   "effort set, no cap that cuts the thinking, the trace and its token count kept. The scorer now "
                   "has the thinking switch and a thinking budget; it does not yet set the 27B's effort (none, low, "
                   "medium, xhigh) or use the published prompt form. The gate is task-by-task agreement with ARC "
                   "Prize's published public-evaluation grid for xhigh.",
         "queue": "to build: scripts/score_arc.py gains --effort and the published prompt form"},
        {"n": 4, "kind": "investigation", "name": "the reasoning ladder on all 120",
         "detail": "Qwen3.8 27B at none, low, medium and xhigh on the 120 public evaluation tasks, every trace "
                   "kept. bf16 weights on a hired 80 GB box or a hosted endpoint for the reading; the 4-bit MLX "
                   "copy on this Mac is read on a 12-task subset first, and the audit uses it only if it holds "
                   "the score.",
         "queue": "after 3; a Piraeus job (Vast), not this Mac: xhigh is tens of thousands of pieces a task"},
        {"n": 5, "kind": "investigation", "name": "is it the only one of its size",
         "detail": "the same harness on Qwen3.6 27B (reported to share the configuration: the same shape, earlier "
                   "weights) and on Gemma 4 26B A4B, gpt-oss 20B and Phi-4 14B. If the predecessor reads far "
                   "lower, the cause is training, not architecture.",
         "queue": "after 4"},
        {"n": 6, "kind": "investigation", "name": "the anatomy of a trace",
         "detail": "what the xhigh trace does that the low one does not: each trace cut into its moves (describe, "
                   "propose a rule, check it against each example, revise, write the grid), length against "
                   "success, and the same tasks with the thinking cut at fixed budgets. Failures are split into "
                   "wrong rule and right rule written wrongly. The 4B's traces from 1 are cut the same way.",
         "queue": "after 1 for the 4B, after 4 for the 27B; reads the stored traces"},
        {"n": 7, "kind": "investigation", "name": "induction or recall",
         "detail": "the solved tasks again under rotations, flips and recolourings that keep the rule. A score "
                   "that survives is rule induction; one that falls is recall of public tasks.",
         "queue": "after 4"},
        {"n": 8, "kind": "investigation", "name": "the census of every component",
         "detail": "on a contrast set (tasks solved with reasoning on, read at the answer positions and at the "
                   "rule-stating positions of the trace): the cards on the 384 attention heads and, through the "
                   "effective attention, on the DeltaNet heads; and for every component, attention head, DeltaNet "
                   "head and MLP alike, what removing it does to exact match, against matched random removals of "
                   "the same kind. Then patching from the reasoning-off run into the reasoning-on run to find "
                   "where the trace's work enters the answer. The 4B first, with the tools that exist.",
         "queue": "after 2 and 6"},
        {"n": 9, "kind": "investigation", "name": "the outside floor",
         "detail": "the small entries that already score, read on our harness as markers: the 7M recursive model "
                   "(reported about 8) and the no-pretraining model (reported about 4). They fix the floor the "
                   "ladder is measured against.",
         "queue": "any time; independent of the Qwen audit"},
        {"n": 10, "kind": "investigation", "name": "the verdict",
         "detail": "the four causes each marked held or refuted with its evidence (the trace, the training, "
                   "specific components, recall), and the list of what transfers to a small ship, the form of its "
                   "thinking included. It becomes the standard the learning ships sail under.",
         "queue": "after 5, 7 and 8; Justin signs it"},
        {"n": 11, "kind": "ship", "name": "300k", "detail": "the form, twice: writes a grid of the right shape "
                                                            "(format rate 0.9 or more) and beats copying the input "
                                                            "on cell accuracy; and opens and closes a thinking span "
                                                            "before it answers",
         "queue": "after 10"},
        {"n": 12, "kind": "ship", "name": "1m", "detail": "the first rules: exact on held-out training tasks "
                                                          "above zero on two seeds, and the first reasoning gain "
                                                          "above zero on them: our first reasoning model",
         "queue": "after 11, if the 300k clears its rung"},
        {"n": 13, "kind": "ship", "name": "9m", "detail": "the first evaluation tasks: pass@2 of 2 or more of 120",
         "queue": "after 12, if the 1m does"},
        {"n": 14, "kind": "ship", "name": "21m", "detail": "the mark: pass@2 above 5 on the 120 (7 tasks or more), "
                                                           "on two seeds, read with its thinking off and on",
         "queue": "after 13, if the 9m does"},
        # ---- the fourth aim, the AI2 ARC audit (11 November): independent of leg 1, because it reads a test,
        # trains nothing, and the band's ranking already rests on it
        {"n": 15, "kind": "investigation", "name": "a receipt for every AI2 ARC reading",
         "detail": "the nine readings were summarised, not kept: thorp/arc_ai2.py already builds a row a question "
                   "(the CE of every option, the bet, whether it was right, the margin) and scripts/score_arc_ai2.py "
                   "kept only the summary. Persist the rows, with the question id and the pinned dataset revision, "
                   "sha1'd, so any number can be re-derived and any two models compared question by question — the "
                   "77 questions SmolLM2-360M and Qwen3.5-0.8B disagree on are the audit, not the 9.5-point gap.",
         "queue": "any time; independent of leg 1 (a reading, not a voyage)"},
        {"n": 16, "kind": "investigation", "name": "determinism and the format ablations",
         "detail": "re-run two readings and expect bit-identical numbers (greedy, no sampling, fixed order), so any "
                   "drift is a bug and not noise. Then the four ablations on the same checkpoints: mean against sum "
                   "loss (sum rewards the short option), options shuffled (position bias), the question stripped "
                   "(does the model read it at all), and the no-model baselines (longest option, first option, "
                   "word-overlap with the question) that a real reading must clear by a wide margin.",
         "queue": "any time; independent of leg 1; one hour of this Mac"},
        {"n": 17, "kind": "investigation", "name": "the normalisation the ships can share",
         "detail": "re-score the nine by bits per byte instead of mean loss a piece. A 2,048-piece Ogden vocabulary "
                   "spells evaporation as six cheap byte pieces where SmolLM2 spells it as one expensive word piece, "
                   "so the per-piece denominator is not the same test. If the ordering survives bpb the board is "
                   "comparable across vocabularies; if it does not, our ships need their own column and the page says "
                   "so.",
         "queue": "any time; independent of leg 1"},
        {"n": 18, "kind": "investigation", "name": "the tenth-the-size reading: the 50m against SmolLM2-360M",
         "detail": "the answer-swap contamination probe on the two models whose order decides the board "
                   "(SmolLM2-360M, Qwen3.5-0.8B), then arc_ai2 in each of the five ships' fitouts and a thorp eval, "
                   "then the pairing: 50m at 41M beside SmolLM2-360M at 360M, 8.8 times its size, on the common "
                   "subset of questions both can spell and on both normalisations; and SmolLM2-360M read on the "
                   "chaining deck, so each stands on ARC and chaining together. Behind on ARC and level or ahead on "
                   "chaining is a result; at chance on both is also one.",
         "queue": "any time; independent of leg 1; the ships wait for the helm (~10 minutes)"},
    ),
)
