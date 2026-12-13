"""General tool calling in the standard's form: tools the ship has never seen, declared in the prompt (19 November).

The five browser tools are the ship's own; this is the other half of tool calling, the one BFCL and
`tools_generalisation` measure: read the declarations a prompt carries, pick the tool whose description fits the
ask, fill its arguments from the ask, read the result, answer. And the half the field calls When2Call: when no
declared tool fits, say so rather than call one.

Each trace declares two to six tools (compact JSON Schema, `thorp/marks.py`, policy `tool_marks`), drawn from a
vocabulary of realistic everyday tools with typed parameters. The trace is:

    <tools>[…]</tools>
    <question>ask<tool_call>{"name": …, "arguments": …}</tool_call><tool_response>result</tool_response><answer>A<end>

with no `<think>`: chain-of-thought inside tool-call data made Falcon-H1-Tiny's 90M loop, and TII took it out
(ships/plans/reasoning-research-2026-11-19.md §1). Kinds: `general-call` (one call), `general-two` (two calls whose
results are joined), `general-none` (no tool fits: an answer saying so, no call).

The 32 tools `tools_generalisation` holds out (ships/lists/ned-kelly-synthetic-tools-heldout-v1.jsonl) are never
declared here, so that reading stays a test of tools no lesson showed.

    python -m thorp.reasoning.general_tools --n 250000 --name general-tools-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time

from nothingup.corpus import marks
from nothingup.kernel import paths

HELDOUT_TOOLS = "ships/lists/ned-kelly-synthetic-tools-heldout-v1.jsonl"
SHARES = {"general-call": 0.7, "general-two": 0.1, "general-none": 0.2}

CITIES = ["Perth", "Darwin", "Hobart", "Cairns", "Ballarat", "Bendigo", "Toowoomba", "Wagga Wagga", "Geelong",
          "Townsville", "Mildura", "Broome", "Albury", "Launceston", "Orange", "Dubbo", "Mackay", "Bunbury",
          "Auckland", "Singapore", "Nairobi", "Lisbon", "Osaka", "Denver", "Lima", "Oslo"]  # fmt: skip
ITEMS = ["milk", "a ute tyre", "sunscreen", "a cricket bat", "wool socks", "a kettle", "printer ink", "tea",
         "a tent", "a bike lock", "batteries", "a phone charger", "flour", "a garden hose", "rice"]  # fmt: skip
NAMES = ["Priya", "Jack", "Mei", "Tom", "Aroha", "Sam", "Fatima", "Liam", "Grace", "Noah", "Ava", "Kai"]
CODES = ["QF12", "VA845", "JQ507", "NZ103", "SQ231", "EK413"]
CURRENCIES = ["AUD", "NZD", "USD", "EUR", "GBP", "JPY", "SGD"]

# (name, description, parameters as (name, type, what), ask template, result template, answer template)
TOOLS: list[tuple] = [
    ("get_weather", "The current weather in a city.", [("city", "string", "the city")],
     "What's the weather like in {city}?", "{city}: {temp} degrees, {sky}", "It's {temp} degrees and {sky} in {city}."),
    ("get_forecast", "Tomorrow's forecast for a city.", [("city", "string", "the city")],
     "Will it rain in {city} tomorrow?", "{city} tomorrow: {rain}% chance of rain", "There's a {rain}% chance of rain in {city} tomorrow."),
    ("convert_currency", "Convert an amount from one currency to another.",
     [("amount", "number", "how much"), ("from_currency", "string", "the code to convert from"), ("to_currency", "string", "the code to convert to")],
     "How much is {amount} {cur1} in {cur2}?", "{amount} {cur1} = {conv} {cur2}", "{amount} {cur1} is about {conv} {cur2}."),
    ("get_bus_times", "The next buses from a stop.", [("stop", "string", "the stop's name")],
     "When's the next bus from {city} Central?", "next from {city} Central: {t1}, {t2}", "The next buses leave {city} Central at {t1} and {t2}."),
    ("check_stock", "Whether a shop has an item in stock.", [("item", "string", "the item"), ("store", "string", "the shop's suburb")],
     "Does the {city} shop have {item} in stock?", "{item} at {city}: {stock} in stock", "The {city} shop has {stock} of {item} in stock."),
    ("get_flight_status", "The status of a flight by its code.", [("flight", "string", "the flight code")],
     "Is flight {code} on time?", "{code}: {status}", "Flight {code} is {status}."),
    ("book_table", "Book a table at a restaurant.", [("restaurant", "string", "the restaurant"), ("people", "integer", "how many"), ("time", "string", "the time")],
     "Book a table for {people} at Rosa's at {t1}.", "booked: Rosa's, {people} people, {t1}, ref {ref}", "Done: a table for {people} at Rosa's at {t1}, reference {ref}."),
    ("send_reminder", "Set a reminder for someone.", [("person", "string", "who"), ("message", "string", "what to remind them"), ("time", "string", "when")],
     "Remind {name} to call the vet at {t1}.", "reminder set for {name} at {t1}", "I've set a reminder for {name} to call the vet at {t1}."),
    ("get_exchange_rate", "The exchange rate between two currencies.", [("base", "string", "the first code"), ("quote", "string", "the second code")],
     "What's the exchange rate from {cur1} to {cur2}?", "1 {cur1} = {rate} {cur2}", "One {cur1} buys {rate} {cur2}."),
    ("get_population", "The population of a town or city.", [("place", "string", "the place")],
     "How many people live in {city}?", "{city}: population {pop}", "About {pop} people live in {city}."),
    ("track_parcel", "Where a parcel is, by its tracking number.", [("tracking", "string", "the tracking number")],
     "Where's my parcel {ref}?", "{ref}: at the {city} depot", "Parcel {ref} is at the {city} depot."),
    ("get_tide_times", "Today's high and low tides at a beach.", [("beach", "string", "the beach")],
     "When's high tide at {city} beach?", "{city} beach: high {t1}, low {t2}", "High tide at {city} beach is at {t1}; low tide at {t2}."),
    ("find_pharmacy", "The nearest open pharmacy to a suburb.", [("suburb", "string", "the suburb")],
     "Is there a chemist open near {city}?", "open: {city} Chemist, until {t2}", "{city} Chemist is open until {t2}."),
    ("get_fuel_price", "Today's cheapest fuel price in a town.", [("town", "string", "the town"), ("fuel", "string", "the fuel type")],
     "How much is unleaded in {city} today?", "{city} unleaded: {fuel} cents a litre", "Unleaded is {fuel} cents a litre in {city} today."),
    ("count_steps", "Steps walked on a day, from the phone.", [("date", "string", "the day")],
     "How many steps did I do yesterday?", "yesterday: {pop} steps", "You walked {pop} steps yesterday."),
    ("get_uv_index", "Today's UV index in a city.", [("city", "string", "the city")],
     "What's the UV index in {city}?", "{city}: UV {uv}", "The UV index in {city} is {uv} today."),
]  # fmt: skip

NONE_ASKS = ["Can you order me a pizza?", "What's the meaning of life?", "Play some music.", "Turn off the lights.",
             "Write me a poem about the sea.", "What's my bank balance?", "Translate this into French.",
             "Open the garage door.", "Who won the footy last night?", "Book me a haircut."]  # fmt: skip


def _held_names() -> set[str]:
    p = paths.ROOT / HELDOUT_TOOLS
    if not p.exists():
        return set()
    return {t["name"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
            for t in json.loads(line)["tools"]}  # fmt: skip


def declaration(tool: tuple) -> dict:
    name, desc, params = tool[0], tool[1], tool[2]
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": {p: {"type": t, "description": w} for p, t, w in params},
                           "required": [p for p, _, _ in params]}}  # fmt: skip


def _fill(rng: random.Random) -> dict:
    c1, c2 = rng.sample(CURRENCIES, 2)
    amount = rng.choice([5, 10, 20, 50, 100, 250, 1000])
    rate = round(rng.uniform(0.4, 1.9), 3)
    return {"city": rng.choice(CITIES), "item": rng.choice(ITEMS), "name": rng.choice(NAMES), "code": rng.choice(CODES),
            "cur1": c1, "cur2": c2, "amount": amount, "rate": rate, "conv": round(amount * rate, 2),
            "temp": rng.randint(4, 41), "sky": rng.choice(["sunny", "cloudy", "windy", "raining", "clear"]),
            "rain": rng.choice([0, 10, 20, 40, 60, 80, 90]), "t1": f"{rng.randint(6, 21)}:{rng.choice(['00', '15', '30', '45'])}",
            "t2": f"{rng.randint(6, 22)}:{rng.choice(['05', '20', '35', '50'])}", "stock": rng.randint(0, 40),
            "status": rng.choice(["on time", "delayed 20 minutes", "boarding", "landed", "cancelled"]),
            "people": rng.randint(2, 8), "ref": f"{rng.choice('ABCDEFGHJK')}{rng.randint(10000, 99999)}",
            "pop": f"{rng.randint(1_200, 250_000):,}", "fuel": rng.randint(165, 225), "uv": rng.randint(1, 13)}  # fmt: skip


def _args(tool: tuple, v: dict) -> dict:
    """The arguments a right call fills from the ask's values."""
    m = {"city": v["city"], "place": v["city"], "town": v["city"], "suburb": v["city"], "beach": f"{v['city']} beach",
         "stop": f"{v['city']} Central", "store": v["city"], "item": v["item"], "amount": v["amount"],
         "from_currency": v["cur1"], "to_currency": v["cur2"], "base": v["cur1"], "quote": v["cur2"],
         "flight": v["code"], "restaurant": "Rosa's", "people": v["people"], "time": v["t1"], "person": v["name"],
         "message": "call the vet", "tracking": v["ref"], "fuel": "unleaded", "date": "yesterday"}  # fmt: skip
    return {p: m[p] for p, _, _ in tool[2]}


def make(rng: random.Random, held: set[str]) -> dict:
    kind = rng.choices(list(SHARES), weights=list(SHARES.values()))[0]
    pool = [t for t in TOOLS if t[0] not in held]
    k = rng.randint(2, 6)
    v = _fill(rng)
    if kind == "general-none":
        decl = rng.sample(pool, k)
        return {"kind": kind, "tools": [declaration(t) for t in decl], "question": rng.choice(NONE_ASKS), "steps": [],
                "answer": "None of the tools I have here can do that, so I can't help with it this time."}  # fmt: skip
    n_calls = 2 if kind == "general-two" else 1
    picks = rng.sample(pool, n_calls)
    decl = picks + rng.sample([t for t in pool if t not in picks], k - n_calls) if k > n_calls else picks
    rng.shuffle(decl)
    steps, answers, asks = [], [], []
    for tool in picks:
        steps.append({"call": {"name": tool[0], "arguments": _args(tool, v)}, "result": tool[4].format(**v)})
        asks.append(tool[3].format(**v))
        answers.append(tool[5].format(**v))
    q = asks[0] if n_calls == 1 else f"{asks[0].rstrip('?.')}, and {asks[1][0].lower()}{asks[1][1:]}"
    return {"kind": kind, "tools": [declaration(t) for t in decl], "question": q, "steps": steps,
            "answer": " ".join(answers)}  # fmt: skip


def render(t: dict) -> str:
    """The trace as the ship reads it, with its own declarations (not the five browser tools)."""
    body = "".join(marks.tool_call(s["call"]["name"], s["call"]["arguments"]) + marks.tool_response(s["result"])
                   for s in t["steps"])  # fmt: skip
    return (f"{marks.tools_block(t['tools'])}\n{marks.QUESTION_OPEN}{t['question']}{body}"
            f"{marks.ANSWER_OPEN}{t['answer']}{marks.END}")


def build(n: int, name: str, seed: int = 19, log=print) -> dict:
    rng = random.Random(seed)
    held = _held_names()
    out = paths.data_dir() / "reasoning" / name
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    kept, chars, t0 = 0, 0, time.time()
    kinds: dict[str, int] = {}
    with (out / "traces.jsonl").open("w", encoding="utf-8") as f:
        tries = 0
        while kept < n and tries < n * 5:
            tries += 1
            t = make(rng, held)
            key = hashlib.sha1(render(t).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            t["id"] = f"{name}-{kept:07d}"
            t["source"], t["rights"] = "own", "own"
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
            kept += 1
            chars += len(render(t))
            kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    report = {"name": name, "traces": kept, "chars_rendered": chars, "kinds": kinds, "held_out_tools_excluded": len(held),
              "seconds": round(time.time() - t0)}  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"general-tools: {kept:,} traces, {chars / 1e6:,.0f}M chars rendered, {kinds}; {out}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=250_000)
    ap.add_argument("--name", default="general-tools-v1")
    a = ap.parse_args(argv)
    build(a.n, a.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
