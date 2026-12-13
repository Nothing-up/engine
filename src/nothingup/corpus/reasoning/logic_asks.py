"""Deduction asks for the logic engine: the 7m rehearsal's yardstick, and later its lessons (22 November 2026).

Justin, 22 November: "Could we add to our 7m flagship so that when it has reasoning on, it always uses logic to
determine intent. and then have a small logic engine built in javascript, the 7m could call", then "Yes, start" to
building the engine and its yardstick before any training. The engine is the js tool's `logic(program)`
(thorp/reasoning/sandbox.mjs); a trace here writes the premises as a program, runs it in the real sandbox, and answers
from what it printed, so the gold answer is the engine's and never a guess.

The kinds, each a different place a small model answering in its head goes wrong:

    logic-chain       every A is a B ... X is an A: is X a D?            yes, one to four steps
    logic-converse    every A is a B, X is a B: is X an A?               no: affirming the consequent
    logic-off-chain   a chain, asked about a class not on it             no: nothing given says so
    logic-no          no A is a B, every C is an A, X is a C: is X a B?  no (Aristotle's Celarent)
    logic-threshold   a rule with a number: is X owed it / who is?       yes, no, or the names
    logic-who         a chain and several names: who is a D?             the names
    logic-every       named members: is every A a B?                     yes, or no with the one who is not
    logic-unless      every A who is not a B is a C: who is a C?         the names

The classes are paired at random, so most premises are false of the world ("every jockey is a sailor"): the asks read
whether the ship follows the premises, not what it knows (the belief bias Kim, Valentino and Freitas found in
syllogisms, 2025). Each trace is checked twice: the engine's answer must be the one the kind was built to have (a
disagreement is an engine fault, counted in the report, never kept), and the corpus's own checks (build.check).

A trace carries `verdict` ("yes"/"no") or `names` (a list, maybe empty), which `right` marks an answer by; the five-tool
scorer (thorp/evaluators/browser_tools.py) reads a `logic-` kind with it, so the yardstick is read as any held-out set:

    browser_tools: {heldout: data/reasoning/logic-v1/heldout.jsonl, max_new: 256, think: both}

    PYTHONPATH=backend backend/.venv/bin/python -m thorp.reasoning.logic_asks --n 6000 --name logic-v1
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re

from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning import build, traces
from nothingup.corpus.reasoning.sandbox import Sandbox

VERSION = "logic-v1"

CLASSES = ["shearer", "drover", "stockman", "swagman", "miner", "digger", "squatter", "selector", "bushranger",
           "trooper", "publican", "teacher", "nurse", "surfer", "lifesaver", "farmer", "fisher", "sailor", "baker",
           "jockey", "rider", "unionist", "voter", "worker", "landholder", "horseman", "walker", "swimmer", "writer",
           "reader", "singer", "painter", "builder", "carpenter", "grazier", "cook", "ranger", "pilot", "diver",
           "player", "umpire", "bowler", "batter", "ferryman", "boatman", "potter", "weaver", "tailor", "barber",
           "butcher"]  # fmt: skip
NAMES = ["Tom", "Ned", "Jack", "Mary", "Kate", "Bill", "Alice", "Dan", "Joe", "Ruby", "Ellen", "Harry", "Grace",
         "Wally", "Maggie", "Sid", "Nell", "Alf", "Daisy", "Bert", "Ivy", "Les", "Mabel", "Clem", "Rose", "Fred",
         "Ada", "Ern", "Lily", "Stan", "Vera", "Percy", "Elsie", "Norm", "Hazel", "Reg", "Olive", "Wal", "Dot",
         "Arch"]  # fmt: skip

# rules with a number: (who, the measure, its relation, the comparison, the threshold's range, what follows)
THRESHOLDS = [
    ("shearer", "hours", "worked {n} hours this week", ">", (36, 48), "owed overtime",
     "a {who} who works more than {t} hours a week is owed overtime"),
    ("jockey", "weight", "weighs {n} kg", "<=", (50, 58), "allowed to ride",
     "a {who} who weighs {t} kg or less is allowed to ride"),
    ("drover", "km", "drove the mob {n} km", ">=", (80, 160), "paid the long rate",
     "a {who} who drives a mob {t} km or more is paid the long rate"),
    ("swimmer", "minutes", "swam the course in {n} minutes", "<", (20, 40), "a finalist",
     "a {who} who swims the course in under {t} minutes is a finalist"),
]  # fmt: skip

THINKS = ["Write the premises down for the logic engine and ask it.",
          "Put the facts and rules into the logic engine rather than guess.",
          "Let the logic engine work out what follows from these.",
          "Turn the premises into a program for the engine and ask the question.",
          "Check it with the logic engine."]  # fmt: skip
INTROS = ["", "", "Suppose this. ", "Given these: ", "Take it that ", "Here are the facts. "]


def a(word: str) -> str:
    """The word with its article: "a shearer", "an umpire"."""
    return ("an " if word[0] in "aeiou" and not word.startswith("uni") else "a ") + word


def plural(word: str) -> str:
    if word.endswith("man"):
        return word[:-3] + "men"
    return word + ("es" if word.endswith(("s", "sh", "ch", "x")) else "s")


def _is_q(rng: random.Random, name: str, cls: str) -> str:
    return rng.choice([f"Is {name} {a(cls)}?", f"Does it follow that {name} is {a(cls)}?",
                       f"So is {name} {a(cls)}?", f"Can we say {name} is {a(cls)}?", f"Is {name} therefore {a(cls)}?"])  # fmt: skip


def _who_q(rng: random.Random, cls: str) -> str:
    return rng.choice([f"Who is {a(cls)}?", f"Which of them are {plural(cls)}?", f"Who here is {a(cls)}?",
                       f"Name everyone who is {a(cls)}."])  # fmt: skip


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _prog(stmts: list[str], ask: str) -> str:
    """The gold call's code: one line, the premises then the question, as the 7m would write it."""
    return "logic(" + json.dumps(". ".join(stmts).lower() + ". ? " + ask.lower()) + ")"


def _premises(rng: random.Random, sentences: list[str], shuffle: bool = True) -> str:
    s = sentences[:]
    if shuffle and rng.random() < 0.5:
        rng.shuffle(s)
    return rng.choice(INTROS) + " ".join(x[0].upper() + x[1:] + "." for x in s)


def chain_kind(rng: random.Random, kind: str) -> dict:
    """logic-chain, logic-converse, logic-off-chain and logic-who: a chain of classes and a few names on it or off it."""
    k = rng.randint(1, 4) if kind != "logic-converse" else rng.randint(1, 2)
    cls = rng.sample(CLASSES, k + 3)
    chain, spare = cls[: k + 1], cls[k + 1 :]
    names = rng.sample(NAMES, 3)
    x = names[0]
    rules = [f"every {chain[i]} is {a(chain[i + 1])}" for i in range(k)]
    stmts = rules[:]
    sents = rules[:]
    if kind == "logic-converse":
        fact = f"{x} is {a(chain[-1])}"
        stmts.append(fact.lower())
        sents.append(fact)
        q, ask, verdict = _is_q(rng, x, chain[0]), f"{x} is {a(chain[0])}", "no"
        answer = rng.choice([
            f"Not necessarily. Every {chain[-2]} is {a(chain[-1])}, but that doesn't make every {chain[-1]} {a(chain[-2])}, so it doesn't follow that {x} is {a(chain[0])}.",
            f"No, it doesn't follow. {x} being {a(chain[-1])} doesn't make {x} {a(chain[0])}.",
        ])  # fmt: skip
        return {"kind": kind, "question": _premises(rng, sents) + " " + q, "stmts": stmts, "ask": ask,
                "verdict": verdict, "answer": answer}  # fmt: skip
    fact = f"{x} is {a(chain[0])}"
    other = f"{names[1]} is {a(spare[0])}"
    stmts += [fact.lower(), other.lower()]
    sents += [fact, other]
    if kind == "logic-who":
        third = f"{names[2]} is {a(chain[rng.randint(0, k)])}"
        stmts.append(third.lower())
        sents.append(third)
        target = chain[-1]
        want = [n for n in (x, names[2]) if n]
        return {"kind": kind, "question": _premises(rng, sents) + " " + _who_q(rng, target), "stmts": stmts,
                "ask": f"who is {a(target)}", "names": want, "answer": f"{_join(want)}."}  # fmt: skip
    if kind == "logic-off-chain":
        target = spare[1]
        return {"kind": kind, "question": _premises(rng, sents) + " " + _is_q(rng, x, target), "stmts": stmts,
                "ask": f"{x} is {a(target)}", "verdict": "no",
                "answer": f"No. Nothing given says {x} is {a(target)}."}  # fmt: skip
    steps = [f"{x} is {a(chain[0])}"] + [f"every {chain[i]} is {a(chain[i + 1])}" for i in range(k)]
    return {"kind": kind, "question": _premises(rng, sents) + " " + _is_q(rng, x, chain[-1]), "stmts": stmts,
            "ask": f"{x} is {a(chain[-1])}", "verdict": "yes",
            "answer": f"Yes. {_join(steps)}, so {x} is {a(chain[-1])}."}  # fmt: skip


def no_kind(rng: random.Random) -> dict:
    """logic-no: no A is a B, every C is an A, X is a C: is X a B? (Celarent: no)."""
    ca, cb, cc = rng.sample(CLASSES, 3)
    x = rng.choice(NAMES)
    sents = [f"no {ca} is {a(cb)}", f"every {cc} is {a(ca)}", f"{x} is {a(cc)}"]
    return {"kind": "logic-no", "question": _premises(rng, sents) + " " + _is_q(rng, x, cb), "stmts": [s.lower() for s in sents],
            "ask": f"{x} is {a(cb)}", "verdict": "no",
            "answer": f"No. {x} is {a(cc)}, so {a(ca)}, and no {ca} is {a(cb)}."}  # fmt: skip


def threshold_kind(rng: random.Random) -> dict:
    """logic-threshold: a rule with a number, two or three names with their measures."""
    who, measure, rel, op, (lo, hi), then, rule_text = rng.choice(THRESHOLDS)
    t = rng.randint(lo + 2, hi - 2)
    names = rng.sample(NAMES, rng.randint(2, 3))
    vals = {n: rng.randint(lo, hi) for n in names}
    sents = [rule_text.format(who=who, t=t)] + [f"{n} is {a(who)} who {rel.format(n=vals[n])}" for n in names]
    stmts = [f"if ?x is {a(who)} and {measure}(?x, ?v) and ?v {op} {t} then ?x is {then}"]
    for n in names:
        stmts += [f"{n.lower()} is {a(who)}", f"{measure}({n.lower()}, {vals[n]})"]
    fits = {">": lambda v: v > t, ">=": lambda v: v >= t, "<": lambda v: v < t, "<=": lambda v: v <= t}[op]
    if rng.random() < 0.6:
        x = rng.choice(names)
        yes = fits(vals[x])
        q = rng.choice([f"Is {x} {then}?", f"So is {x} {then}?"])
        answer = (f"{'Yes' if yes else 'No'}. {x} {rel.format(n=vals[x])}, and the rule says "
                  f"{rule_text.format(who=who, t=t)}, so {x} is {'' if yes else 'not '}{then}.")
        return {"kind": "logic-threshold", "question": _premises(rng, sents, shuffle=False) + " " + q, "stmts": stmts,
                "ask": f"{x} is {then}", "verdict": "yes" if yes else "no", "answer": answer}  # fmt: skip
    want = [n for n in names if fits(vals[n])]
    q = rng.choice([f"Who is {then}?", f"Which of them are {then}?"])
    return {"kind": "logic-threshold", "question": _premises(rng, sents, shuffle=False) + " " + q, "stmts": stmts,
            "ask": f"who is {then}", "names": want, "answer": f"{_join(want)}." if want else "Nobody."}  # fmt: skip


def every_kind(rng: random.Random) -> dict:
    """logic-every: three or four named members of A, some of them B: is every A a B?"""
    ca, cb = rng.sample(CLASSES, 2)
    names = rng.sample(NAMES, rng.randint(3, 4))
    bs = names[:] if rng.random() < 0.4 else [n for n in names if rng.random() < 0.6]
    sents = [f"{_join(names)} are {plural(ca)}"]
    sents += [f"{_join(bs)} {'is' if len(bs) == 1 else 'are'} {a(cb) if len(bs) == 1 else plural(cb)}"] if bs else []
    stmts = [f"{n.lower()} is {a(ca)}" for n in names] + [f"{n.lower()} is {a(cb)}" for n in bs]
    yes = set(bs) == set(names)
    out = [n for n in names if n not in bs]
    q = rng.choice([f"Is every {ca} {a(cb)}?", f"Are all the {plural(ca)} {plural(cb)}?"])
    answer = f"Yes, every {ca} here is {a(cb)}." if yes else f"No. {out[0]} is {a(ca)} but not {a(cb)}."
    return {"kind": "logic-every", "question": _premises(rng, sents, shuffle=False) + " " + q, "stmts": stmts,
            "ask": f"every {ca} is {a(cb)}", "verdict": "yes" if yes else "no", "answer": answer}  # fmt: skip


def unless_kind(rng: random.Random) -> dict:
    """logic-unless: every A who is not a B is a C, three names: who is a C?"""
    ca, cb, cc = rng.sample(CLASSES, 3)
    names = rng.sample(NAMES, 3)
    bs = [n for n in names if rng.random() < 0.4]
    sents = [f"every {ca} who is not {a(cb)} is {a(cc)}", f"{_join(names)} are {plural(ca)}"]
    sents += [f"{_join(bs)} {'is' if len(bs) == 1 else 'are'} {a(cb) if len(bs) == 1 else plural(cb)}"] if bs else []
    stmts = [f"if ?x is {a(ca)} and not ?x is {a(cb)} then ?x is {a(cc)}"]
    stmts += [f"{n.lower()} is {a(ca)}" for n in names] + [f"{n.lower()} is {a(cb)}" for n in bs]
    want = [n for n in names if n not in bs]
    return {"kind": "logic-unless", "question": _premises(rng, sents, shuffle=False) + " " + _who_q(rng, cc), "stmts": stmts,
            "ask": f"who is {a(cc)}", "names": want, "answer": f"{_join(want)}." if want else "Nobody."}  # fmt: skip


MIX = {"logic-chain": 0.22, "logic-converse": 0.14, "logic-off-chain": 0.10, "logic-no": 0.10, "logic-threshold": 0.16,
       "logic-who": 0.10, "logic-every": 0.10, "logic-unless": 0.08}  # fmt: skip


def draft(rng: random.Random, kind: str) -> dict:
    if kind in ("logic-chain", "logic-converse", "logic-off-chain", "logic-who"):
        return chain_kind(rng, kind)
    return {"logic-no": no_kind, "logic-threshold": threshold_kind, "logic-every": every_kind,
            "logic-unless": unless_kind}[kind](rng)  # fmt: skip


def engine_says(result: str) -> dict:
    """What the engine's printed answer decides: {"verdict"} from a yes/no line, {"names"} from a list."""
    lines = [x for x in result.splitlines() if not x.startswith(("contradiction:", "- "))]
    first = lines[0] if lines else ""
    if first.startswith(("yes:", "no:")):
        return {"verdict": first.split(":", 1)[0]}
    m = re.match(r"^\S+\(\?x\): (.*)$", first)
    if m:
        return {"names": [] if m.group(1) == "none" else [n.strip() for n in m.group(1).split(",")]}
    return {}


def trace(rng: random.Random, kind: str, box: Sandbox, i: int) -> tuple[dict | None, str | None]:
    """One trace run through the real engine, or why it was refused."""
    d = draft(rng, kind)
    code = _prog(d["stmts"], d["ask"])
    r = box.run(code)
    got = engine_says(r.text)
    if "verdict" in d and got.get("verdict") != d["verdict"]:
        return None, f"engine disagrees ({kind})"
    if "names" in d and sorted(got.get("names", ["?"])) != sorted(n.lower() for n in d["names"]):
        return None, f"engine disagrees ({kind})"
    t = {"kind": kind, "question": d["question"],
         "steps": [traces.think(rng.choice(THINKS)), {"call": {"name": T.BROWSER_JS, "arguments": {"code": code}}, "result": r.text}],
         "answer": d["answer"], "source": "own", "rights": "own", "id": f"{VERSION}-{i:05d}"}  # fmt: skip
    if "verdict" in d:
        t["verdict"] = d["verdict"]
    else:
        t["names"] = d["names"]
    why = build.check(t)
    return (None, why) if why else (t, None)


def generate(n: int, seed: int = 22) -> tuple[list[dict], collections.Counter]:
    rng = random.Random(seed)
    kinds, weights = zip(*MIX.items(), strict=True)
    out, seen, refused = [], set(), collections.Counter()
    with Sandbox() as box:
        tries = 0
        while len(out) < n and tries < n * 3:
            tries += 1
            t, why = trace(rng, rng.choices(kinds, weights)[0], box, len(out))
            if t is None:
                refused[why] += 1
            elif build.key(t) in seen:
                refused["repeat"] += 1
            else:
                seen.add(build.key(t))
                out.append(t)
    return out, refused


_NO = ("no", "not necessarily", "it doesn't follow", "it does not follow", "nothing given")


def right(item: dict, answer: str | None) -> bool:
    """A logic ask's answer is right when it leads with the verdict (yes, or no and its kin), or names exactly the names
    that fit among the names the question mentions ("Nobody" for none)."""
    if not answer:
        return False
    s = answer.strip().lower()
    if "verdict" in item:
        said = "no" if s.startswith(_NO) else "yes" if s.startswith("yes") else None
        return said == item["verdict"]
    asked = {n for n in NAMES if re.search(rf"\b{n}\b", item["question"])}
    said = {n for n in asked if re.search(rf"\b{n.lower()}\b", s)}
    if not item["names"]:
        return not said and bool(re.search(r"\b(nobody|no one|none)\b", s))
    return said == set(item["names"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nothingup.corpus.reasoning.logic_asks", description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--name", default=VERSION)
    ap.add_argument("--seed", type=int, default=22)
    a_ = ap.parse_args(argv)
    ts, refused = generate(a_.n, a_.seed)
    train, held = build.split(ts)
    out = traces.corpus_path(a_.name)
    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("traces.jsonl", train), ("heldout.jsonl", held)):
        with (out / fname).open("w", encoding="utf-8") as f:
            for t in rows:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    codes = [len(t["steps"][1]["call"]["arguments"]["code"]) for t in ts]
    rep = {"version": a_.name, "traces": len(train), "held_out": len(held), "kinds": dict(collections.Counter(t["kind"] for t in ts)),
           "held_kinds": dict(collections.Counter(t["kind"] for t in held)), "refused": dict(refused),
           "code_chars": {"mean": round(sum(codes) / len(codes), 1), "max": max(codes)},
           "rendered_chars_max": max(len(traces.render(t, with_tools=False)) for t in ts)}  # fmt: skip
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
