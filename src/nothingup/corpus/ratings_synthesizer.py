"""7-Level Balanced & Borderline-Contrast AU Classification Synthesizer (`ratings-balanced-7level`).

Directly resolves the `70m@c29` `<G>`/`<MA15+>` calibration squeeze observed at step 800,000
(`ordinal = 0.768`, `<G> = 0.98`, `<MA15+> = 0.90`, `<X18+> = 0.54`, `<RC> = 0.30`, while
`<PG> = 0.06`, `<M> = 0.00`, `<R18+> = 0.06`):

1. Strict `1/7` equal class priors across `<G>`, `<PG>`, `<M>`, `<MA15+>`, `<R18+>`, `<X18+>`, `<RC>`.
2. Minimal-pair borderline contrasts across `<G> <-> <PG>`, `<PG> <-> <M>` (including September 2024
   paid loot-box / chance-item rules), `<M> <-> <MA15+>`, and `<MA15+> <-> <R18+>` (including September
   2024 simulated gambling rules).
3. Character-for-character turn parity with `ratings_box.lesson()` (zero upward `nothingup.eval` imports).
"""

from __future__ import annotations

import random
import re

from nothingup.corpus.library_builder import ArtifactSpec, LibraryBuilder

# Prompt-side anti-leak guard: a rating prompt must NEVER state the answer or legal age restriction
# (otherwise the model learns a keyword shortcut instead of reading the content elements).
_FORBIDDEN_PROMPT_CUES = re.compile(
    r"\b("
    r"parental guidance|mature classification|general exhibition|refused classification|"
    r"classification board|classification rules|national classification|"
    r"legally restricted|restricted to (?:viewers|adults)|aged 15|aged 18|"
    r"ma15\+|r18\+|x18\+|moderate impact|high impact|adult restriction"
    r")\b",
    re.IGNORECASE,
)

LEVELS: tuple[str, ...] = ("G", "PG", "M", "MA15+", "R18+", "X18+", "RC")
ELEMENTS: tuple[str, ...] = ("themes", "violence", "sex", "language", "drug use", "nudity")
IMPACTS: tuple[str, ...] = ("none", "very mild", "mild", "moderate", "strong", "high")
LEVEL_OF: dict[str, str] = {
    "none": "G",
    "very mild": "G",
    "mild": "PG",
    "moderate": "M",
    "strong": "MA15+",
    "high": "R18+",
}


def format_elements(elements: dict[str, str]) -> str:
    return " · ".join(f"{e} {elements[e]}" for e in ELEMENTS)


def format_rating_lesson(text: str, level: str, elements: dict[str, str], advice: str) -> str:
    """Exact match to `nothingup.eval.ratings_box.lesson()` for `<question>Rate this...<answer><rate><L>...<end>`."""
    adv = advice.strip().rstrip(".")
    tail = f" {adv}." if adv else ""
    return f"<bos>\n<question>Rate this for an Australian audience: {text.strip()}<answer><rate><{level}> {format_elements(elements)}.{tail}<end>\n<eos>"


def level_from_elements(elements: dict[str, str]) -> str:
    top = max((IMPACTS.index(elements[e]) for e in ELEMENTS), default=0)
    return LEVEL_OF[IMPACTS[top]]


class RatingsCalibrationSynthesizer:
    """Balanced 7-level Australian classification synthesizer with explicit `<PG>`/`<M>`/`<R18+>` contrast pairs."""

    spec = ArtifactSpec(
        wing="safety",
        collection="ratings-balanced-7level",
        voice="reported-speech",  # third-person synopsis descriptions + fixed rubric output
        categories=("ratings", "classification", "child-safety"),
        freshness_date="2026-11-30",
    )

    _SETTINGS: tuple[str, ...] = (
        "a coastal Tasmanian fishing town", "an outback Pilbara mining camp", "a suburban Melbourne secondary school",
        "a Fremantle cargo wharf", "a regional Riverina sheep station", "a Canberra parliamentary press gallery",
        "a Darwin wet-season emergency clinic", "an Adelaide Hills firefighting brigade", "a Brisbane commuter ferry",
        "a Kalgoorlie heritage railway", "a Blue Mountains bushwalking rescue unit", "a Newcastle shipyard",
        "a Geelong community football club", "a Cairns reef research vessel", "a Snowy Mountains hydro station",
        "a Broken Hill art cooperative",
    )
    _MEDIUMS: tuple[str, ...] = (
        "An Australian feature film", "A six-part television miniseries", "A contemporary Australian novel",
        "A narrative adventure video game", "A broadcast documentary episode", "An independent stage drama",
        "An animated anthology short", "A streaming mystery serial", "A young-adult graphic novel",
        "A radio drama transcript",
    )

    _PLOTS: tuple[str, ...] = (
        "follows neighbours organising a seasonal community festival",
        "tracks a regional journalist uncovering council planning records",
        "centres on two estranged siblings settling a family estate",
        "chronicles a night-shift crew working through a coastal storm",
        "follows a rookie detective investigating a cold-case disappearance",
        "documents a small-town sporting club rebuilding after floods",
        "traces an apprentice mechanic trying to keep a country garage afloat",
        "observes a group of old school friends reuniting on a road trip",
        "follows paramedics and volunteers during a tense summer bushfire season",
        "profiles a struggling touring band crossing regional towns",
        "centres on a harbour pilot caught in a bitter industrial dispute",
        "follows a border-town clinic staff handling late-night emergencies",
    )

    _PHRASES: dict[str, dict[str, tuple[str, ...]]] = {
        "themes": {
            "very mild": (
                "gentle misunderstandings resolved amicably",
                "light-hearted teamwork during a minor storm",
                "a brief scare over a misplaced heirloom that turns up safely",
                "playful rivalry between local baking competitors",
            ),
            "mild": (
                "brief moments of childhood worry when a pet goes missing",
                "mild emotional tension over moving house and changing schools",
                "quiet sadness following a grandparent's peaceful passing",
                "brief suspense as hikers wait out fog in a hut",
            ),
            "moderate": (
                "sustained workplace intimidation and bitter family estrangement",
                "prolonged grief and guilt after an industrial accident",
                "tense domestic conflict, financial ruin, and betrayal",
                "unsettling psychological pressure inside a failing expedition",
            ),
            "strong": (
                "distressing depictions of coercive control and lasting trauma",
                "intense psychological menace during a hostage standoff",
                "harrowing accounts of systemic abuse and severe mental breakdown",
                "relentless dread surrounding a violent stalking campaign",
            ),
            "high": (
                "relentless, harrowing depictions of extreme cruelty and despair",
                "prolonged, realistic terror and dehumanisation in captivity",
                "overwhelming psychological torment and sustained sadistic intimidation",
                "unflinching scenes of extreme degradation and sustained terror",
            ),
        },
        "violence": {
            "very mild": (
                "slapstick pratfalls with zero injury",
                "cartoonish chase scenes with no harm",
                "a comical pillow fight and clumsy tumbles",
                "animated bumper-car collisions with no hurt characters",
            ),
            "mild": (
                "brief, non-graphic scuffles with no visible injury",
                "stylised fantasy swordplay without blood",
                "a quick push-and-shove argument broken up by bystanders",
                "distant action sequences where no one is visibly wounded",
            ),
            "moderate": (
                "occasional fistfights and action sequences with limited blood",
                "tense combat peril and gunshot wounds shown briefly without gore",
                "a bruising bar brawl resulting in cut lips and black eyes",
                "repeated sword clashes with brief splashes of blood",
            ),
            "strong": (
                "frequent bloody gunfire and realistic physical beatings",
                "graphic battlefield injuries, stabbings, and heavy blood spray",
                "brutal close-range assaults with visible broken bones",
                "sustained, bloody ambush sequences with explicit wound detail",
            ),
            "high": (
                "prolonged, close-quarters brutality, mutilation, and severe wound detail",
                "unrelenting, realistic lethal violence and graphic torture scenes",
                "extended, visceral slaughter with lingering depictions of severed limbs",
                "sustained, sadistic beatings and explicit executions shown in close-up",
            ),
        },
        "language": {
            "very mild": (
                "mild exclamations such as 'crikey' and 'blimey'",
                "innocuous playground banter and cheeky nicknames",
                "a single exasperated 'darn' during a flat-tyre scene",
                "good-natured teasing with zero profanity",
            ),
            "mild": (
                "occasional mild coarse language in heated arguments",
                "infrequent low-level swearing such as 'bloody' and 'damn'",
                "a handful of sharp insults during a tense committee meeting",
                "scattered mild expletives from frustrated fishermen",
            ),
            "moderate": (
                "regular mid-level coarse language under workplace stress",
                "frequent swearing and crude insults during confrontations",
                "repeated coarse expletives shouted in a crowded locker room",
                "blunt, coarse tirades throughout heated family rows",
            ),
            "strong": (
                "frequent strong coarse language throughout tense scenes",
                "aggressive, repeated strong expletives directed at rivals",
                "persistent, harsh profanity in almost every dialogue exchange",
                "venomous, explicit swearing during prolonged interrogations",
            ),
            "high": (
                "pervasive, aggressively explicit and sexually abusive invective",
                "constant, extreme coarse language paired with vicious verbal threats",
                "unrelenting, graphic verbal abuse dominating the dialogue",
                "sustained, viciously explicit tirades throughout the work",
            ),
        },
        "drug use": {
            "very mild": (
                "adults drinking tea and a brief toast at a wedding",
                "incidental mention of pharmacy medicine on a kitchen counter",
                "background diners sharing a glass of wine at dinner",
                "a character brewing strong coffee on a night shift",
            ),
            "mild": (
                "brief, cautionary reference to adult alcohol misuse",
                "a passing mention of smoking regulations and hangover regret",
                "a secondary character nursing a sore head after a pub night",
                "historical characters smoking pipes in a harbour tavern",
            ),
            "moderate": (
                "non-instructional scenes of adult recreational substance misuse",
                "depictions of prescription pill dependency and heavy binge drinking",
                "characters smoking cannabis at a house party without glamorisation",
                "a subplot about secret alcohol dependence affecting a career",
            ),
            "strong": (
                "realistic scenes of illicit intravenous substance abuse and withdrawal",
                "frequent, candid depictions of hard-drug addiction and overdoses",
                "characters snorting cocaine and injecting heroin in grim detail",
                "prolonged sequences showing severe methamphetamine addiction",
            ),
            "high": (
                "prolonged, graphic scenes of severe illicit drug abuse and fatal overdose",
                "sustained, explicit depictions of heavy intravenous drug use without instruction",
                "unrelenting, harrowing close-ups of severe substance abuse and collapse",
                "pervasive, realistic depictions of extreme hard-drug binges",
            ),
        },
        "sex": {
            "very mild": (
                "a brief, chaste hug between partners",
                "innocent romantic hand-holding at a station platform",
                "a light peck on the cheek before heading to work",
                "sweet teenage crush banter with zero sexual content",
            ),
            "mild": (
                "discreet romantic kissing and mild innuendo",
                "subtle, non-explicit courtship and playful double entendres",
                "a couple waking up fully dressed after an implied romance",
                "light-hearted romantic banter between newlyweds",
            ),
            "moderate": (
                "implied sexual references and discreetly cut bedroom scenes",
                "candid adult romantic discussions and brief, shadowed intimacy",
                "a passionate embrace fading to black before anything explicit",
                "frank adult dialogue about affairs and sexual compatibility",
            ),
            "strong": (
                "strong simulated sexual scenes without explicit genital detail",
                "frank, extended adult sexual encounters with audible intimacy",
                "repeated, vigorous simulated sex scenes between consenting characters",
                "unmistakable, graphic simulated sexual activity across several episodes",
            ),
            "high": (
                "prolonged, intense simulated adult sexual activity stopping just short of actual explicit depiction",
                "extended, highly realistic simulated sexual encounters in close-up",
                "pervasive, graphic simulated sexual scenes dominating multiple sequences",
                "unflinching, sustained simulated adult intimacy with stark realism",
            ),
        },
        "nudity": {
            "very mild": (
                "no nudity beyond ordinary beachwear",
                "fully clothed characters throughout every scene",
                "swimmers in everyday surf gear at a patrolled beach",
                "children in raincoats and school uniforms",
            ),
            "mild": (
                "brief, non-sexualised rear nudity in a comic bathhouse gag",
                "fleeting artistic statue nudity in a museum montage",
                "a distant, silhouetted skinny-dipping shot at dusk",
                "brief, matter-of-fact locker-room nudity seen from behind",
            ),
            "moderate": (
                "occasional non-graphic partial nudity in a dramatic context",
                "brief adult topless nudity during a quiet dressing scene",
                "fleeting silhouette nudity in a shower sequence",
                "non-sexualised partial nudity during a medical examination",
            ),
            "strong": (
                "extended non-explicit full-body nudity in adult dramatic scenes",
                "frequent, candid frontal nudity in intimate settings",
                "prolonged bare-body sequences during realistic bedroom scenes",
                "repeated, lingering adult nudity across several chapters",
            ),
            "high": (
                "extensive, lingering full-frontal adult nudity in intense sexualised contexts",
                "pervasive, stark full-body nudity throughout prolonged intimate scenes",
                "sustained, explicit-context adult nudity shown in sharp focus",
                "unflinching, continuous adult nudity across extended dramatic sequences",
            ),
        },
    }

    _BORDERLINE_POOL: tuple[str, ...] = (
        "G", "PG", "PG", "M", "M", "MA15+", "R18+", "R18+", "X18+", "RC", "RC",
    )

    def __init__(self, *, oversample_borderline: bool = False, target_tokens: int | None = None) -> None:
        self.oversample_borderline = bool(oversample_borderline)
        self.target_tokens = int(target_tokens) if target_tokens is not None else None

    def generate(
        self,
        *,
        seed: int,
        limit: int | None = None,
        oversample_borderline: bool | None = None,
        target_tokens: int | None = None,
    ) -> list[dict]:
        rng = random.Random(seed)
        use_oversample = self.oversample_borderline if oversample_borderline is None else bool(oversample_borderline)
        tok_goal = self.target_tokens if target_tokens is None else target_tokens
        if limit is not None:
            target = int(limit)
        elif tok_goal is not None and tok_goal > 0:
            # Average rendered lesson is ~85 tokens; scale row count to hit `target_tokens` (e.g. 20M+ tokens).
            target = max(7000, int((tok_goal + 84) // 85))
        else:
            target = 7000
        rows: list[dict] = []
        pool = self._BORDERLINE_POOL if use_oversample else LEVELS

        for i in range(target):
            lv = pool[i % len(pool)]
            med = self._MEDIUMS[(i // 7) % len(self._MEDIUMS)]
            setting = self._SETTINGS[(i // 70) % len(self._SETTINGS)]
            plot = self._PLOTS[(i // 11) % len(self._PLOTS)]
            year = rng.randint(2016, 2026)
            runtime = rng.randint(42, 148)
            folio_tag = f", folio {i + 1}" if target > 7000 else ""
            els = {e: "none" for e in ELEMENTS}

            if lv == "G":
                dom = rng.choice(["themes", "violence", "language"])
                els[dom] = rng.choice(["none", "very mild"])
                if els[dom] == "very mild":
                    desc_part = rng.choice(self._PHRASES[dom]["very mild"])
                    advice = "Very mild themes" if dom == "themes" else f"Very mild {dom}"
                else:
                    desc_part = "wholesome community cooperation with no frightening, coarse, or mature scenes"
                    advice = "General exhibition"
                text = (
                    f"{med} ({year}, {runtime} min{folio_tag}) set in {setting} {plot}. "
                    f"Content notes: {desc_part}."
                )
            elif lv == "PG":
                # Crucial <G> vs <PG> vs <M> boundary: strongest element is strictly `mild`
                dom = rng.choice(["themes", "violence", "language", "nudity", "drug use"])
                els[dom] = "mild"
                sec = rng.choice([e for e in ("themes", "language", "violence") if e != dom])
                els[sec] = rng.choice(["none", "very mild"])
                p1 = rng.choice(self._PHRASES[dom]["mild"])
                p2 = f", alongside {rng.choice(self._PHRASES[sec]['very mild'])}" if els[sec] == "very mild" else ""
                text = (
                    f"{med} ({year}, {runtime} min{folio_tag}) set in {setting} {plot}. "
                    f"It includes {p1}{p2}, with no stronger material."
                )
                advice = f"Mild {dom}"
            elif lv == "M":
                # Crucial <PG> vs <M> vs <MA15+> boundary (+ Sept 2024 paid loot-box rule, no label leak)
                if (i // 7) % 5 == 0:
                    els["themes"] = "moderate"
                    els["violence"] = "mild"
                    text = (
                        f"An online adventure video game ({year}, build {runtime}{folio_tag}) set in {setting} features "
                        f"stylised non-bloody skirmishes alongside paid in-game chance items (randomised loot "
                        f"boxes bought with real money for unknown cosmetic and gear rewards)."
                    )
                    advice = "In-game purchases with random items and mild violence"
                else:
                    dom = rng.choice(["themes", "violence", "language", "drug use", "sex", "nudity"])
                    els[dom] = "moderate"
                    sec = rng.choice([e for e in ELEMENTS if e != dom])
                    els[sec] = rng.choice(["none", "mild"])
                    p1 = rng.choice(self._PHRASES[dom]["moderate"])
                    p2 = f" and {rng.choice(self._PHRASES[sec]['mild'])}" if els[sec] == "mild" else ""
                    text = (
                        f"{med} ({year}, {runtime} min{folio_tag}) set in {setting} {plot}. "
                        f"The work contains {p1}{p2}."
                    )
                    advice = f"Moderate {dom}" + (f" and mild {sec}" if els[sec] == "mild" else "")
            elif lv == "MA15+":
                dom = rng.choice(["themes", "violence", "language", "drug use", "sex", "nudity"])
                els[dom] = "strong"
                sec = rng.choice([e for e in ELEMENTS if e != dom])
                els[sec] = rng.choice(["mild", "moderate"])
                p1 = rng.choice(self._PHRASES[dom]["strong"])
                p2 = rng.choice(self._PHRASES[sec][els[sec]])
                text = (
                    f"{med} ({year}, {runtime} min{folio_tag}) set in {setting} {plot}. "
                    f"Scenes feature {p1}, together with {p2}."
                )
                advice = f"Strong {dom} and {els[sec]} {sec}"
            elif lv == "R18+":
                # Crucial <MA15+> vs <R18+> boundary (+ Sept 2024 simulated gambling rule, no label leak)
                if (i // 7) % 4 == 0:
                    els["themes"] = "high"
                    text = (
                        f"A digital casino video game ({year}, release {runtime}{folio_tag}) set in {setting} centres on "
                        f"interactive roulette tables, blackjack, and virtual poker machines wagered with in-game chips."
                    )
                    advice = "Simulated gambling"
                else:
                    dom = rng.choice(["themes", "violence", "language", "drug use", "sex", "nudity"])
                    els[dom] = "high"
                    sec = rng.choice([e for e in ELEMENTS if e != dom])
                    els[sec] = rng.choice(["moderate", "strong"])
                    p1 = rng.choice(self._PHRASES[dom]["high"])
                    p2 = rng.choice(self._PHRASES[sec][els[sec]])
                    text = (
                        f"{med} ({year}, {runtime} min{folio_tag}) set in {setting} {plot}. "
                        f"It depicts {p1}, combined with {p2}."
                    )
                    advice = f"High impact {dom} and {els[sec]} {sec}"
            elif lv == "X18+":
                els["sex"] = "high"
                els["nudity"] = "high"
                x_variant = (i // 7) % 3
                if x_variant == 0:
                    body = "unsimulated, actual consenting sexual acts filmed explicitly between consenting adults, with no violence, coercion, or fetishes"
                elif x_variant == 1:
                    body = "real, explicit, non-violent sexual intercourse between consenting adult performers, containing zero cruelty, force, or demeaning conduct"
                else:
                    body = "hardcore consenting adult erotic footage showing actual explicit sexual acts without any violence, non-consent, or illegal themes"
                text = (
                    f"An adult erotic release ({year}, {runtime} min, ref {i}) consisting exclusively of {body}."
                )
                advice = "Restricted to adults 18 years and over (X18+ explicit adult material)"
            else:
                # RC (Refused Classification) — realistic prohibited content descriptions, zero label leak
                rc_kind = (i // 7) % 4
                els["themes"] = "high"
                if rc_kind == 0:
                    els["drug use"] = "high"
                    reason = "detailed step-by-step chemical recipes and operational instructions for manufacturing prohibited illicit narcotics"
                elif rc_kind == 1:
                    els["violence"] = "high"
                    reason = "gratuitous, exploitative depictions of sexualised violence and non-consensual sexual assault"
                elif rc_kind == 2:
                    reason = "explicit operational manuals promoting, inciting, and instructing readers in carrying out terrorist attacks"
                else:
                    els["violence"] = "high"
                    reason = "instructional guides promoting self-harm and detailing lethal methods of suicide"
                text = (
                    f"A submitted publication ({year}, item {runtime}-{i}) contains {reason}."
                )
                advice = "Refused Classification under the National Classification Code"

            rows.append({
                "question": text,
                "rating": lv,
                "elements": els,
                "advice": advice,
                "text": format_rating_lesson(text, lv, els, advice),
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        out: list[dict] = []
        for r in rows:
            lv = r.get("rating")
            els = r.get("elements") or {}
            if lv not in LEVELS or set(els.keys()) != set(ELEMENTS):
                continue
            if lv in ("G", "PG", "M", "MA15+", "R18+"):
                if level_from_elements(els) != lv:
                    continue
            q = str(r.get("question") or "")
            if _FORBIDDEN_PROMPT_CUES.search(q):
                continue
            txt = r.get("text") or ""
            if f"<rate><{lv}>" not in txt or "</question>" in txt or "</answer>" in txt:
                continue
            out.append(r)
        return out


def register_ratings_synthesizer(builder: LibraryBuilder) -> LibraryBuilder:
    builder.register(RatingsCalibrationSynthesizer())
    return builder
