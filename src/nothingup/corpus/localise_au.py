"""The opted-in shelves read in Australian English (21 November 2026)

Justin, 21 November: the 7m is the Aussiest aussie (every human-written word Australian; code-written traces and openly
released shelves opted in), "not sure if traces include biases of other cultures?", then "Build them". They do: TinyGSM's
word problems were written by GPT-3.5 (dollars, miles, Thanksgiving, third grade), smol-smoltalk by other models, and the
traces quote what they were drawn from. This pass rewrites them by rule, one trace (a `<bos> ... <eos>` document) at a
time, deterministically, so a localised shelf is itself "written by code":

- every shelf: American spellings become Australian (colour, centre, metre, litre, organise, travelled, grey ...), and a
  trace that measures in imperial units (miles, pounds, gallons, inches, feet, Fahrenheit) is dropped rather than
  converted, because its numbers would no longer add up; code blocks (``` fences) and LaTeX commands are left alone.
- `problems` (TinyGSM): also the setting: first names to ones common in Australia, American places to Australian ones,
  American words to ours (mum, lollies, biscuits, postcode, footpath, petrol, holidays, "Year 3" for "3rd grade"), and a
  problem about US coins (dimes, nickels, pennies) or US holidays dropped. Names and places are swapped only here: in
  chat and in competition maths a swap could make a fact false.
"""

from __future__ import annotations

import re

SEP = "\n<eos>\n<bos>\n"

_SPELL = {
    "color": "colour", "colors": "colours", "colored": "coloured", "colorful": "colourful", "coloring": "colouring",
    "favorite": "favourite", "favorites": "favourites", "favor": "favour", "favors": "favours", "flavor": "flavour",
    "flavors": "flavours", "honor": "honour", "honors": "honours", "neighbor": "neighbour", "neighbors": "neighbours",
    "neighborhood": "neighbourhood", "behavior": "behaviour", "behaviors": "behaviours", "harbor": "harbour",
    "humor": "humour", "labor": "labour", "rumor": "rumour", "savory": "savoury", "endeavor": "endeavour",
    "center": "centre", "centers": "centres", "centered": "centred", "meter": "metre", "meters": "metres",
    "kilometer": "kilometre", "kilometers": "kilometres", "centimeter": "centimetre", "centimeters": "centimetres",
    "millimeter": "millimetre", "millimeters": "millimetres", "liter": "litre", "liters": "litres",
    "milliliter": "millilitre", "milliliters": "millilitres", "theater": "theatre", "theaters": "theatres",
    "fiber": "fibre", "gray": "grey", "jewelry": "jewellery", "aluminum": "aluminium", "catalog": "catalogue",
    "traveled": "travelled", "traveling": "travelling", "traveler": "traveller", "travelers": "travellers",
    "canceled": "cancelled", "canceling": "cancelling", "labeled": "labelled", "labeling": "labelling",
    "modeled": "modelled", "modeling": "modelling", "fueled": "fuelled", "totaled": "totalled", "leveled": "levelled",
    "organize": "organise", "organized": "organised", "organizes": "organises", "organizing": "organising",
    "organization": "organisation", "organizations": "organisations", "realize": "realise", "realized": "realised",
    "realizes": "realises", "recognize": "recognise", "recognized": "recognised", "apologize": "apologise",
    "analyze": "analyse", "analyzed": "analysed", "analyzing": "analysing", "summarize": "summarise",
    "summarized": "summarised", "minimize": "minimise", "maximize": "maximise", "optimize": "optimise",
    "optimized": "optimised", "emphasize": "emphasise", "categorize": "categorise", "prioritize": "prioritise",
    "memorize": "memorise", "customize": "customise", "finalize": "finalise", "utilize": "utilise",
    "defense": "defence", "offense": "offence", "math": "maths", "mom": "mum", "moms": "mums", "mommy": "mummy",
}  # fmt: skip
_WORDS = {  # the setting, `problems` only
    "candy": "lolly", "candies": "lollies", "cookie": "biscuit", "cookies": "biscuits", "vacation": "holiday",
    "vacations": "holidays", "sidewalk": "footpath", "gasoline": "petrol", "zip code": "postcode",
    "cell phone": "mobile phone", "parking lot": "car park", "gas station": "service station", "soda": "soft drink",
    "sodas": "soft drinks", "fries": "chips", "garbage": "rubbish", "trash": "rubbish", "eraser": "rubber",
    "erasers": "rubbers", "kindergarten": "kindy",
}  # fmt: skip
_NAMES = {
    "John": "Jack", "Sarah": "Isla", "Tom": "Tom", "Emily": "Matilda", "Rachel": "Ruby", "David": "Lachlan",
    "Lisa": "Kirra", "Mary": "Charlotte", "Alice": "Evie", "Jane": "Sienna", "Ethan": "Hamish", "Maria": "Mia",
    "Amy": "Indi", "Jake": "Cooper", "Peter": "Angus", "Michael": "Riley", "Mike": "Mick", "Tim": "Fletcher",
    "Kevin": "Darcy", "Ryan": "Hunter", "Jill": "Tahlia", "Joe": "Ned", "Karen": "Kylie", "Tyler": "Jarrah",
    "Maya": "Poppy", "Sally": "Shaz", "Samantha": "Georgia", "Lucas": "Lachie", "Sophia": "Eliza", "James": "Harrison",
    "Jason": "Bailey", "Susan": "Bronwyn", "Jacob": "Archie", "Kelly": "Kirsty", "Jerry": "Gazza", "Tina": "Tegan",
    "Hannah": "Hazel", "Dan": "Dazza", "Adam": "Hudson", "Frank": "Banjo", "Daniel": "Xavier", "Jessica": "Jasmine",
    "Cindy": "Kayla", "Jenny": "Frankie", "Laura": "Lucy", "Linda": "Leanne", "Dave": "Davo", "Chris": "Flynn",
    "Julia": "Mackenzie", "Amanda": "Shannon", "Paul": "Bluey", "Jim": "Jimmy", "Carol": "Narelle", "Rebecca": "Tahnee",
    "Jackson": "Jarrod", "Andy": "Robbo", "Andrew": "Lachlan", "Steve": "Stevo", "Matt": "Macca", "Megan": "Kiara",
    "Isabella": "Isla", "Greg": "Gazza", "Brian": "Bruce", "Tony": "Tones", "Carlos": "Kai", "Bob": "Bazza",
    "Rob": "Robbo", "Kim": "Kirra", "Jessie": "Jess", "Ashley": "Brooke", "Brittany": "Bree", "Heather": "Sheridan",
    "Justin": "Jye", "Brandon": "Brodie", "Austin": "Angus", "Chad": "Clancy", "Hunter": "Hunter",
}  # fmt: skip
_PLACES = {
    "New York City": "Sydney", "New York": "Sydney", "Los Angeles": "Brisbane", "California": "Queensland",
    "Texas": "Western Australia", "Florida": "Queensland", "Chicago": "Melbourne", "Boston": "Hobart",
    "Seattle": "Perth", "San Francisco": "Adelaide", "Miami": "the Gold Coast", "Denver": "Canberra",
    "Las Vegas": "Darwin", "Hawaii": "Bali", "Ohio": "Victoria", "Michigan": "Tasmania",
}  # fmt: skip
_IMPERIAL = re.compile(
    r"\b(?:miles?|mph|pounds?|lbs?|gallons?|ounces?|inch|inches|feet|foot|quarts?|pints?|fahrenheit|acres?)\b"
    r"|°\s?F\b|\d\s?(?:yards?|ft|oz)\b", re.I)  # fmt: skip (not a bare "oz": that is Oz, Australia)
_US_ONLY = re.compile(r"\b(?:dimes?|nickels?|penn(?:y|ies)|thanksgiving|fourth of july|super bowl|memorial day|"
                      r"labor day|presidents' day|independence day)\b", re.I)  # fmt: skip
_GRADE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th) grade(rs?)?\b", re.I)
_GRADE_WORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8}
_GRADE_W = re.compile(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth) grade(rs?)?\b", re.I)
# what a trace quotes or runs is left as it is: code fences, and the tool calls and their results (a program's `Math`,
# a lookup's query and the text it returned must still match)
_FENCE = re.compile(r"(```.*?```|<tool_call>.*?</tool_call>|<tool_response>.*?</tool_response>)", re.S)


def _case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def _table(words: dict[str, str]) -> re.Pattern:
    keys = sorted(words, key=len, reverse=True)
    return re.compile(r"(?<![\\\w])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w])", re.I)


_SPELL_RE, _WORDS_RE = _table(_SPELL), _table(_WORDS)
_NAMES_RE = re.compile(r"(?<![\\\w])(" + "|".join(sorted(_NAMES, key=len, reverse=True)) + r")(?![\w])")
_PLACES_RE = re.compile(r"(?<![\\\w])(" + "|".join(re.escape(k) for k in sorted(_PLACES, key=len, reverse=True)) + r")(?![\w])")


def _sub(table: dict[str, str], rx: re.Pattern, text: str) -> str:
    return rx.sub(lambda m: _case(m.group(1), table[m.group(1).lower()]), text)


def _prose(text: str, kind: str) -> str:
    text = _sub(_SPELL, _SPELL_RE, text)
    if kind == "problems":
        text = _sub(_WORDS, _WORDS_RE, text)
        # a name changes only when its new name is not in the problem already (John and Jack must stay two people)
        present = set(_NAMES_RE.findall(text)) | set(re.findall(r"\b[A-Z][a-z]+\b", text))
        taken: set[str] = set()
        swap = {}
        for n in sorted(set(_NAMES_RE.findall(text))):
            new = _NAMES[n]
            if new != n and new not in present and new not in taken:
                swap[n] = new
                taken.add(new)
        text = _NAMES_RE.sub(lambda m: swap.get(m.group(1), m.group(1)), text)
        text = _PLACES_RE.sub(lambda m: _PLACES[m.group(1)], text)
        text = _GRADE.sub(lambda m: f"Year {m.group(1)}" + (" student" + ("s" if m.group(2).endswith("s") else "") if m.group(2) else ""), text)
        text = _GRADE_W.sub(lambda m: f"Year {_GRADE_WORD[m.group(1).lower()]}"
                            + (" student" + ("s" if m.group(2).endswith("s") else "") if m.group(2) else ""), text)  # fmt: skip
    return text


def trace(t: str, kind: str = "prose") -> str | None:
    """One trace localised, or None when it is dropped (imperial units; for problems, US coins or holidays).
    `convert` is prose whose imperial unit is the lesson itself (22 November): the units tool's "how many kilograms is
    6755 pounds" and the money kind's pre-decimal £sd ("a shearer earned £37 16s 1d a week"), kept, spelling only."""
    plain = _FENCE.sub(" ", t)
    if (kind != "convert" and _IMPERIAL.search(plain)) or (kind == "problems" and _US_ONLY.search(plain)):
        return None
    if kind == "problems":  # the names are chosen once for the whole trace, so a question and its answer agree
        plain_parts = [p for p in _FENCE.split(t) if not _FENCE.fullmatch(p)]
        whole = _prose("\x00".join(plain_parts), kind).split("\x00")
        it = iter(whole)
        return "".join(part if _FENCE.fullmatch(part) else next(it) for part in _FENCE.split(t))
    return "".join(part if _FENCE.fullmatch(part) else _prose(part, kind) for part in _FENCE.split(t))


def book(text: str, kind: str) -> tuple[str, int, int]:
    """A book's traces localised: (text, kept, dropped)."""
    has_bos = text.startswith("<bos>\n")
    body = text[len("<bos>\n"):] if has_bos else text
    parts = body.split(SEP)
    out = [x for x in (trace(p, kind) for p in parts) if x is not None]
    joined = SEP.join(out)
    return (("<bos>\n" if has_bos else "") + joined if out else ""), len(out), len(parts) - len(out)
