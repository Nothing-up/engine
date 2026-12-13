"""Lessons for the units primitive (26 November, Justin: "lets enforce units there as a primitive").

The old units and money lessons (traces.units, traces.money) teach a ship to write the factor: `(6694 * 0.3048)`,
`33 * 240 + 9 * 12 + 1`. The 7m picks `browser.js` for them but writes the wrong factor (2539 inches as `2539 * 0.55`)
or the wrong figure (£63 as `9 * 240`). These lessons teach the call that holds no factor at all: the numbers and the
unit names copied from the question into `units.convert`, `units.pence`, `units.lsd` or `units.dollars`
(thorp/reasoning/units.mjs), so the table, not the weights, holds every factor.

Three kinds, under the scorer's own names so its readings line up:

    units          a measure to another unit of its dimension: ten dimensions, both directions, in plain wordings and in
                   Australian settings (an old road sign, a paddock in acres, a recipe in cups, a tyre in psi, a food
                   label in kilojoules, a race in furlongs), with places asked for now and then
    money          old money: to pence, to £sd, to dollars at the 1966 changeover, a week's pay times weeks, an amount
                   shared, two amounts added, guineas, and the slash notation (9/6, £2/10/6)
    error-recover  the first call misnames a unit or picks the wrong dimension; the sandbox's UnitError is read and
                   the call is fixed

Every result is the sandbox's own output, so an answer follows from its result by construction.
"""

from __future__ import annotations

import random

from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning.sandbox import Sandbox
from nothingup.corpus.reasoning.traces import _call, _fmt, _js, think, trace

# (from, to, numbers, settings): `from` and `to` are the words a question uses for the unit, and they go into the call
# as they are written. A number maker is (low, high, decimals). Each pair is asked both ways unless it says one way.
PAIRS: list[tuple[str, str, tuple, list[str], bool]] = [
    # length
    ("miles", "kilometres", (1, 900, 0), ["The old sign said it was {n} {a} to Bathurst. How far is that in {b}?",
     "Grandad says the farm was {n} {a} from town. How many {b} is that?"], True),
    ("feet", "metres", (2, 30000, 0), ["The plane was flying at {n} {a}. How high is that in {b}?",
     "The old plan says the block is {n} {a} deep. How many {b} is that?"], True),
    ("inches", "centimetres", (1, 120, 0), ["The pattern asks for {n} {a} of fabric. How many {b} is that?",
     "My old school photo says I was {n} {a} tall. How tall is that in {b}?"], True),
    ("yards", "metres", (5, 2000, 0), ["The old swimming pool was {n} {a} long. How long is that in {b}?"], True),
    ("chains", "metres", (1, 80, 0), ["The survey says the road reserve is {n} {a} wide. How wide is that in {b}?",
     "The paddock fence runs {n} {a}. How long is the fence in {b}?"], False),
    ("furlongs", "metres", (4, 16, 0), ["The Cup used to be run over {n} {a}. How far is that in {b}?"], False),
    ("nautical miles", "kilometres", (1, 400, 0), ["The ferry crosses {n} {a} of Bass Strait. How far is that in {b}?"],
     True),
    ("fathoms", "metres", (1, 200, 0), ["The chart marks the reef at {n} {a}. How deep is that in {b}?"], False),
    ("mm", "inches", (1, 500, 0), [], True),
    ("km", "mi", (1, 900, 0), [], True),
    ("ft", "m", (1, 9000, 0), [], True),
    # area
    ("acres", "hectares", (1, 20000, 0), ["The station runs to {n} {a}. How many {b} is that?",
     "Dad's block was {n} {a}. What is that in {b}?"], True),
    ("squares", "square metres", (8, 60, 0), ["The house is {n} {a}. How big is that in {b}?",
     "The ad says {n} {a} under roof. How many {b} is that?"], True),
    ("square feet", "square metres", (50, 5000, 0), ["The shop has {n} {a} of floor. How many {b} is that?"], True),
    ("roods", "square metres", (1, 4, 0), [], False),
    ("square miles", "square kilometres", (1, 5000, 0), [], True),
    ("ha", "ac", (1, 5000, 0), [], True),
    # volume
    ("gallons", "litres", (1, 500, 0), ["The old tank held {n} {a}. How many {b} is that?",
     "The ute's tank takes {n} {a}. How many {b} is that?"], True),
    ("pints", "millilitres", (1, 8, 0), ["A recipe asks for {n} {a} of milk. How many {b} is that?"], True),
    ("fluid ounces", "millilitres", (1, 40, 0), [], True),
    ("cups", "millilitres", (1, 6, 1), ["The recipe says {n} {a} of water. How many {b} is that?"], False),
    ("tablespoons", "millilitres", (1, 8, 0), ["Add {n} {a} of oil. How many {b} is that?"], False),
    ("teaspoons", "millilitres", (1, 8, 0), [], False),
    ("megalitres", "litres", (1, 900, 0), ["The dam released {n} {a}. How many {b} is that?"], False),
    ("megalitres", "kilolitres", (1, 900, 0), ["A farmer's allocation is {n} {a}. How many {b} is that?"], False),
    ("US gallons", "litres", (1, 200, 0), ["An American recipe uses {n} {a}. How many {b} is that?"], True),
    ("cubic feet", "litres", (1, 50, 0), ["The fridge holds {n} {a}. How many {b} is that?"], True),
    ("bushels", "litres", (1, 100, 0), ["The farm sold {n} {a} of wheat. How many {b} is that?"], False),
    ("L", "gal", (1, 500, 0), [], True),
    ("mL", "fl oz", (10, 2000, 0), [], True),
    # mass
    ("pounds", "kilograms", (1, 400, 0), ["The scale at the show said {n} {a}. How many {b} is that?",
     "The bag of flour is {n} {a}. How heavy is that in {b}?"], True),
    ("pounds (weight)", "kilograms", (1, 400, 0), [], True),
    ("stone", "kilograms", (5, 25, 0), ["I weighed {n} {a} in 1960. How many {b} is that?"], True),
    ("ounces", "grams", (1, 64, 0), ["The recipe wants {n} {a} of butter. How many {b} is that?"], True),
    ("hundredweight", "kilograms", (1, 40, 0), ["A bale weighed {n} {a}. How many {b} is that?"], False),
    ("tons", "tonnes", (1, 500, 0), ["The ship carried {n} {a} of wool. How many {b} is that?"], True),
    ("carats", "grams", (1, 50, 0), ["The opal is {n} {a}. How many {b} is that?"], False),
    ("kg", "lb", (1, 200, 0), [], True),
    ("g", "oz", (10, 1000, 0), [], True),
    # speed
    ("miles per hour", "kilometres per hour", (10, 120, 0), ["The old limit was {n} {a}. What is that in {b}?"], True),
    ("mph", "km/h", (10, 120, 0), [], True),
    ("knots", "kilometres per hour", (5, 60, 0), ["The wind is gusting {n} {a}. How fast is that in {b}?"], True),
    # temperature
    ("°F", "°C", (-20, 120, 0), ["The paper said it reached {n}{a} in Bourke. What is that in {b}?",
     "The oven dial says {n}{a}. What is that in {b}?"], True),
    ("degrees Fahrenheit", "degrees Celsius", (-20, 120, 0), [], True),
    ("Fahrenheit", "Celsius", (-20, 120, 0), [], True),
    ("°C", "K", (-50, 100, 0), [], True),
    # energy
    ("kilocalories", "kilojoules", (50, 3000, 0), ["The label says {n} {a}. How many {b} is that?"], True),
    ("Calories", "kJ", (50, 3000, 0), ["The menu lists {n} {a}. How many {b} is that?"], True),
    ("kWh", "MJ", (1, 500, 0), ["The bill shows {n} {a} for the month. How many {b} is that?"], True),
    # pressure
    ("psi", "kPa", (20, 60, 0), ["The tyre wants {n} {a}. What is that in {b}?"], True),
    ("hPa", "millibars", (950, 1050, 0), [], True),
    ("hPa", "inches of mercury", (950, 1050, 0), [], False),
    # power
    ("horsepower", "kilowatts", (40, 600, 0), ["The old Holden made {n} {a}. How many {b} is that?"], True),
    ("hp", "kW", (40, 600, 0), [], True),
    # time
    ("fortnights", "days", (1, 26, 0), ["The job runs {n} {a}. How many {b} is that?"], False),
    ("weeks", "hours", (1, 52, 0), [], False),
    ("days", "minutes", (1, 30, 0), [], False),
]  # fmt: skip

PLAIN = ["How many {b} is {n} {a}?", "What is {n} {a} in {b}?", "Convert {n} {a} to {b}.",
         "{n} {a}: how many {b} is that?", "How much is {n} {a} in {b}?", "Turn {n} {a} into {b}.",
         "Can you change {n} {a} to {b}?", "I need {n} {a} in {b}, please.", "What does {n} {a} come to in {b}?",
         "{n} {a} in {b}?", "Please convert {n} {a} into {b}.", "Roughly how many {b} are in {n} {a}?",
         "What's {n} {a} in {b}?", "How many {b} make {n} {a}?", "Express {n} {a} in {b}."]  # fmt: skip
TO_PLACES = {1: [" Give it to one decimal place.", " To one decimal place, please."],
             0: [" To the nearest whole number.", " Round it to a whole number."],
             3: [" Give it to three decimal places."]}  # fmt: skip
THINK = ["Let units do the conversion.", "units.convert has the factor; I only name the units.",
         "Convert it with units, copying the units as written.", "A conversion: units.convert, the number and the two units.",
         "No factor from memory: units holds it."]  # fmt: skip


def _number(rng: random.Random, low: int, high: int, dec: int) -> str:
    if dec or rng.random() < 0.2:
        return f"{rng.uniform(max(low, 0.1) if low >= 0 else low, high):.{max(dec, 1)}f}"
    return str(rng.randint(low, high))


def _pair(rng: random.Random) -> tuple[str, str, tuple, list[str]]:
    a, b, nums, settings, both = rng.choice(PAIRS)
    if both and rng.random() < 0.4:
        lo, hi, dec = nums
        return b, a, (lo, hi, dec), []  # the other way: plain wordings only (the settings are written one way)
    return a, b, nums, settings


def _spoken(u: str) -> str:
    """A unit as an answer writes it: the words, or the symbol for a temperature."""
    return u.replace("degrees ", "°").replace("°Fahrenheit", "°F").replace("°Celsius", "°C") if u.startswith("degrees") else u


def _said(n: str, a: str, res: str, b: str) -> str:
    sa, sb = _spoken(a), _spoken(b)
    return f"{n}{'' if sa.startswith('°') else ' '}{sa} is about {_fmt(res)}{'' if sb.startswith('°') else ' '}{sb}."


def units_v2(box: Sandbox, rng: random.Random) -> dict | None:
    a, b, (lo, hi, dec), settings = _pair(rng)
    n = _number(rng, lo, hi, dec)
    q = (rng.choice(settings) if settings and rng.random() < 0.45 else rng.choice(PLAIN)).format(n=n, a=a, b=b)
    places = None
    if rng.random() < 0.18:
        places = rng.choice((1, 1, 0, 3))
        q += rng.choice(TO_PLACES[places])
    code = f'units.convert({n}, "{a}", "{b}"' + (f", {places})" if places is not None else ")")
    res = _js(box, code)
    if res.startswith("Error"):
        return None
    ans = _said(n, a, res, b)
    return trace("units", q, [think(rng.choice(THINK)), {"call": _call(T.BROWSER_JS, code=code), "result": res}], ans)


def _amount(rng: random.Random) -> str:
    L, s, d = rng.randint(0, 60), rng.randint(0, 19), rng.randint(0, 11)
    return " ".join(x for x in (f"£{L}" if L else "", f"{s}s" if s else "", f"{d}d" if d else "") if x) or "£1"


def money_v2(box: Sandbox, rng: random.Random) -> dict | None:
    amt = _amount(rng)
    mode = rng.choice(("pence", "pence", "dollars", "dollars", "times", "times", "split", "add", "guineas", "slash",
                       "lsd"))  # fmt: skip
    if mode == "pence":
        q = rng.choice((f"How many pence are there in {amt}?", f"What is {amt} in pence?", f"Turn {amt} into pence.",
                        f"Express {amt} in pence.", f"{amt}: how many pennies is that?"))  # fmt: skip
        code, th = f'units.pence("{amt}")', "units.pence reads old money."
        fmt = lambda r: f"{amt} is {_fmt(r)} pence."  # noqa: E731
    elif mode == "dollars":
        q = rng.choice((f"At decimal changeover in 1966 a pound became two dollars. What was {amt} worth in dollars?",
                        f"In 1966 money changed over. What was {amt} in dollars?",
                        f"What did {amt} become when Australia went to dollars?",
                        f"Grandma paid {amt} for her wedding dress. What is that in 1966 dollars?"))  # fmt: skip
        code, th = f'units.dollars("{amt}")', "units.dollars uses the changeover: $2 a pound."
        fmt = lambda r: f"About ${r}."  # noqa: E731
    elif mode == "times":
        n = rng.randint(2, 52)
        q = rng.choice((f"A shearer earned {amt} a week. What did he earn in {n} weeks, in pounds, shillings and pence?",
                        f"{amt} a week for {n} weeks: what is that in pounds, shillings and pence?",
                        f"At {amt} a week, what are {n} weeks' pay in £sd?",
                        f"Rent was {amt} a week. What did {n} weeks cost?"))  # fmt: skip
        code, th = f'units.lsd(units.pence("{amt}") * {n})', f"Pence, times {n}, back to £sd."
        fmt = lambda r: f"{r}."  # noqa: E731
    elif mode == "split":
        n = rng.randint(2, 9)
        q = rng.choice((f"{amt} is shared equally among {n} people. How much does each get, in pence, and what is left over?",
                        f"Split {amt} between {n} people: how many pence each, and what remains?",
                        f"Divide {amt} equally {n} ways, in pence, and say the remainder."))  # fmt: skip
        code = f'const p = units.pence("{amt}");\nprint(Math.floor(p / {n}), p % {n})'
        th = f"Pence first, then divide by {n}."
        fmt = lambda r: (lambda x: f"Each gets {_fmt(x[0])} pence, with {x[1]} left over.")(r.split())  # noqa: E731
    elif mode == "add":
        other = _amount(rng)
        q = rng.choice((f"What is {amt} plus {other}?", f"Add {amt} and {other}.",
                        f"A bill of {amt} and another of {other}: what is the total?"))  # fmt: skip
        code, th = f'units.lsd(units.pence("{amt}") + units.pence("{other}"))', "Add them in pence, back to £sd."
        fmt = lambda r: f"{r}."  # noqa: E731
    elif mode == "guineas":
        g = rng.randint(1, 60)
        amt = f"{g} guinea{'s' if g > 1 else ''}"
        q = rng.choice((f"A suit cost {amt}. What is that in pounds, shillings and pence?",
                        f"The yearling sold for {amt}. How much was that in £sd?",
                        f"How many pence are in {amt}?"))  # fmt: skip
        if "pence are" in q:
            code, fmt = f'units.pence("{amt}")', (lambda r: f"{amt} is {_fmt(r)} pence.")
        else:
            code, fmt = f'units.lsd(units.pence("{amt}"))', (lambda r: f"{amt} is {r}.")
        th = "A guinea is 21 shillings; units knows it."
    elif mode == "slash":
        s, d = rng.randint(1, 19), rng.randint(0, 11)
        L = rng.choice((0, 0, rng.randint(1, 30)))
        amt = f"£{L}/{s}/{d if d else '-'}" if L else f"{s}/{d if d else '-'}"
        q = rng.choice((f"A ticket cost {amt}. How many pence is that?", f"What is {amt} in pence?",
                        f"The price tag says {amt}. How much is that in pence?"))  # fmt: skip
        code, th = f'units.pence("{amt}")', "Slash notation is shillings and pence; units reads it."
        fmt = lambda r: f"{amt} is {_fmt(r)} pence."  # noqa: E731
    else:
        p = rng.randint(13, 20000)
        q = rng.choice((f"Write {p:,} pence as pounds, shillings and pence.", f"What is {p:,} pence in £sd?",
                        f"{p:,} pence: how much is that in pounds, shillings and pence?"))  # fmt: skip
        code, th = f"units.lsd({p})", "units.lsd turns pence into £sd."
        fmt = lambda r: f"{p:,} pence is {r}."  # noqa: E731
    res = _js(box, code)
    if res.startswith("Error"):
        return None
    return trace("money", q, [think(th), {"call": _call(T.BROWSER_JS, code=code), "result": res}], fmt(res))


def _typo(rng: random.Random, word: str) -> str | None:
    """One slip in a unit's name: a letter dropped, doubled or swapped."""
    letters = [i for i, c in enumerate(word) if c.isalpha()]
    if len(letters) < 4:
        return None
    i = rng.choice(letters[1:-1])
    how = rng.choice(("drop", "double", "swap"))
    if how == "drop":
        return word[:i] + word[i + 1 :]
    if how == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :] if i + 1 < len(word) and word[i + 1].isalpha() else None


WRONG = {"kilograms": "kilometres", "kilometres": "kilograms", "metres": "minutes", "litres": "metres",
         "grams": "gallons", "hectares": "hours", "centimetres": "cups", "kilojoules": "kilograms",
         "kilowatts": "kilometres", "tonnes": "tons per hour", "millilitres": "milligrams"}  # fmt: skip


def units_slip(box: Sandbox, rng: random.Random) -> dict | None:
    """The first call misnames a unit (a typo) or names one of the wrong kind; the UnitError is read and fixed."""
    for _ in range(10):
        a, b, (lo, hi, dec), _settings = _pair(rng)
        n = _number(rng, lo, hi, dec)
        good = f'units.convert({n}, "{a}", "{b}")'
        if rng.random() < 0.6:
            side = rng.choice(("a", "b"))
            word = a if side == "a" else b
            bad_word = _typo(rng, word)
            if not bad_word or bad_word == word:
                continue
            bad = f'units.convert({n}, "{bad_word if side == "a" else a}", "{bad_word if side == "b" else b}")'
            said = f'units does not know "{bad_word}". I meant "{word}"; fix the name and run it again.'
        else:
            if b not in WRONG:
                continue
            bad = f'units.convert({n}, "{a}", "{WRONG[b]}")'
            said = f"I wrote {WRONG[b]}, but the question asks for {b}. Fix the unit and run it again."
        err, res = _js(box, bad), _js(box, good)
        if err.startswith("Error: UnitError") and not res.startswith("Error"):
            break
    else:
        return None
    q = rng.choice(PLAIN).format(n=n, a=a, b=b)
    steps = [think(rng.choice(THINK)), {"call": _call(T.BROWSER_JS, code=bad), "result": err},
             think(said), {"call": _call(T.BROWSER_JS, code=good), "result": res}]  # fmt: skip
    ans = _said(n, a, res, b)
    return trace("error-recover", q, steps, ans)
