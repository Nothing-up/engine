"""Build the reasoning corpus: traces written, executed, checked, split, reported, and entered in the library.

    PYTHONPATH=backend backend/.venv/bin/python -m thorp.reasoning build --n 3000 --name pilot-v1 [--register]

Writes to `data/reasoning/<name>/`:

    traces.jsonl       every kept trace, structured (the source of truth; `render` makes the text from it)
    heldout.jsonl      a tenth, kept out of training, for the 200m's reading
    report.json        size, mix, licences, the checks and what each refused

With `--register`, the training traces go into the library as books of the source `reasoning-traces` (catalogued,
admitted on the modern set's licence basis): one book a licence and kind, PER traces each, text in
`data/texts/reasoning-traces/`, each row carrying its own `rights`, so the corpus digest and every passport that
binds it carry the licence of what they quote. The intake gate (acquisition.admit) is asked for each, as `thorp
gather` asks it.

The checks a trace must pass to be kept: every call names a declared tool with well-formed arguments; no more than
tools.MAX_CALLS calls; no `js` result is an error except the one `error-recover` means to show; the rendered text
fits in 3,000 characters; no question is kept twice.
"""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import random
import time
from pathlib import Path

from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning import index as lookup_index
from nothingup.corpus.reasoning import tools, traces
from nothingup.corpus.reasoning.sandbox import Sandbox
from nothingup.kernel import paths
from nothingup.kernel import protocols as _protocols

SOURCE = "reasoning-traces"
PREFIX = "rtr-"
PER = 200
MAX_CHARS = 3000  # about 750 pieces: two lookups and a program fit, a ramble does not
HELD = 0.1

# the pilot's mix: a share of the traces for each kind (the plan's table)
MIX = {"hansard-sum": 0.13, "hansard-days": 0.07, "au-dates": 0.07, "money": 0.07, "units": 0.06,
       "word-problem": 0.17, "error-recover": 0.04, "lookup-fact": 0.10, "lookup-compare": 0.04,
       "current-time": 0.05, "read-page": 0.05, "injection": 0.02, "no-call": 0.05, "news": 0.08}  # fmt: skip
# the 300k's mix (20 November, Justin: "300k is purely about tool calling on our 5 tools then"): weighted by tool,
# not by maths. js 35% (the hardest tool keeps the most), lookup 20%, read_page 17%, news 13%, current_time 10%, no
# call 5%; au-dates is left out (its stock repeats after ~130)
MIX_300K = {"word-problem": 0.12, "money": 0.07, "units": 0.06, "hansard-sum": 0.05, "hansard-days": 0.03,
            "error-recover": 0.02, "lookup-fact": 0.18, "lookup-compare": 0.02, "read-page": 0.15, "injection": 0.02,
            "current-time": 0.10, "news": 0.13, "no-call": 0.05}  # fmt: skip
# the same with the book as the library (20 November, Justin: "instead of wikipedia can we include the nothing up my
# sleeve book"): lookup-fact and injection ask the book (thorp/reasoning/book.py), lookup-compare goes (the book gives no
# populations), and read-page keeps Wikipedia's articles as the pages a person might be on
MIX_300K_BOOK = {k: v for k, v in MIX_300K.items() if k != "lookup-compare"} | {"lookup-fact": 0.20}
# arranging a page's cards with the js tool's page actions (20 November): the 9m's page leg reads these beside the
# five-tool traces it already knows
MIX_PAGE = {"page-arrange": 1.0}
# the 21m's (21 November, Justin: "add the data for the weak kinds too for 21m"). The 9m's reading at step 51,200
# (five tools 0.66) was weakest on no-call (0 of 34), lookup-fact (0.21), injection (0 of 2), error-recover and
# hansard-days (0: every one of those 43 was cut off by the reading's 96-piece cap mid-program, not wrong). So the weak
# kinds get more of the share and, more to the point, more shapes: no-call adds everyday talk and requests no tool
# can meet (traces.no_call_21m), injection adds sixteen wordings and pages as well as passages (inject_21m), and
# error-recover five kinds of slip (error_recover_slips)
MIX_21M = {"word-problem": 0.10, "money": 0.06, "units": 0.05, "hansard-sum": 0.07, "hansard-days": 0.07,
           "error-recover": 0.08, "lookup-fact": 0.14, "lookup-compare": 0.02, "read-page": 0.10, "injection": 0.06,
           "current-time": 0.06, "news": 0.09, "no-call": 0.10}  # fmt: skip
# pack 1 of the 50m plan (24 November): the no-tool quarter (the fleet's lesson, from the 50m's own 95% no-tool
# reading), the slips for error recovery, injection kept wide, and the phrasing expansion (traces.py) under every
# kind. word-problem keeps the most of the call kinds: it is the js-delegation lesson ("write the program, not the
# answer", 0.845 at 7m), and every computation-heavy ask should route through the logic engine.
MIX_50M = {"word-problem": 0.12, "money": 0.06, "units": 0.05, "hansard-sum": 0.05, "hansard-days": 0.04,
           "error-recover": 0.08, "lookup-fact": 0.10, "lookup-compare": 0.02, "read-page": 0.08, "injection": 0.05,
           "current-time": 0.07, "news": 0.03, "no-call": 0.25}  # fmt: skip
# pack 2 of the 50m plan (24 November): the second pass over the holes pack 1 left — the 7m's dead jobs read
# units 0.029, hansard-days and lookup-compare short of their peers, so the weak kinds take the share; the
# no-tool quarter and the slips stay heavy.
MIX_50M_PACK2 = {"word-problem": 0.08, "money": 0.05, "units": 0.10, "hansard-sum": 0.05, "hansard-days": 0.10,
                 "error-recover": 0.10, "lookup-fact": 0.08, "lookup-compare": 0.08, "read-page": 0.08,
                 "injection": 0.05, "current-time": 0.08, "news": 0.03, "no-call": 0.12}  # fmt: skip
# the reasoning pack (24 November): the delegation lesson is the chain itself — a fact looked up, the engine
# doing the arithmetic on it, a short plan in <think> at each step. delegate-chain is the new kind; the
# word-problem and slips keep the engine-delegation habit under the other shapes.
MIX_50M_REASON = {"delegate-chain": 0.35, "word-problem": 0.25, "error-recover": 0.15, "no-call": 0.10,
                  "current-time": 0.05, "units": 0.05, "money": 0.05}  # fmt: skip
# targeted hole-closing pack (25 November): closes the two weak spots measured on 7m@c7-topup-ns
# (browser.lookup 6.3% and units-to-js 0.0%, plus money 56.5% and error-recover) before sailing 50m@c22.
MIX_50M_HOLES = {"lookup-fact": 0.30, "lookup-compare": 0.15, "units": 0.25, "money": 0.10,
                 "error-recover": 0.10, "injection": 0.05, "no-call": 0.05}  # fmt: skip
# the units primitive's pack (26 November, Justin: "lets enforce units there as a primitive"): units, old money and
# the unit slips, each call naming units from the question and holding no factor (thorp/reasoning/units_traces.py)
MIX_7M_UNITS = {"units": 0.62, "money": 0.25, "error-recover": 0.13}
PRIMITIVE_MIXES = {"7m-units"}
MIXES = {"pilot": MIX, "300k": MIX_300K, "300k-book": MIX_300K_BOOK, "page": MIX_PAGE, "21m": MIX_21M, "50m": MIX_50M,
         "50m-pack2": MIX_50M_PACK2, "50m-reason": MIX_50M_REASON, "50m-holes": MIX_50M_HOLES, "7m-units": MIX_7M_UNITS}
WIDE_MIXES = {"21m", "50m", "50m-pack2", "50m-reason", "50m-holes"}  # the weak kinds' wider stock (no_call_21m, inject_21m, error_recover_slips)
BOOK_MIXES = {"300k-book"}


def key(t: dict) -> str:
    """What makes a trace itself, for the repeat check, the held-out split and an exclusion: its question, and for a
    read-page trace the page as well (20 November: "What is this page about?" is asked of every page, so the question
    alone refused 34,487 read-page traces of 40,000 as repeats)."""
    if t.get("kind") == "page-arrange":  # "Shuffle the cards." is asked of every page: the page is part of it
        return f"{t['question']}\n" + "|".join(c["title"] for c in (t.get("page") or {}).get("cards", []))
    if t.get("kind") == "read-page":
        page = next((s.get("result") or "" for s in t.get("steps", []) if "call" in s), "")
        return f"{t['question']}\n{page[:300]}"
    return t["question"]


def check(t: dict) -> str | None:
    """Why a trace is refused, or None to keep it."""
    calls = [s for s in t["steps"] if "call" in s]
    if len(calls) > tools.MAX_CALLS:
        return "too many calls"
    for s in calls:
        if tools.check_call(s["call"]):
            return "bad call"
        r = s.get("result")
        if s["call"]["name"] == T.BROWSER_JS and r is not None and r.startswith("Error") and t["kind"] != "error-recover":
            return "js error"
    if t["kind"] == "error-recover" and not (calls and calls[-1]["result"] and not calls[-1]["result"].startswith("Error")):
        return "error not recovered"
    if t["kind"] == "page-arrange" and any(s.get("result", "").startswith("Error") for s in calls):
        return "page error"
    if not t["answer"] and t["kind"] != "news":
        return "no answer"
    if len(traces.render(t, with_tools=False)) > MAX_CHARS:
        return "too long"
    return None


def _places(ix) -> list[str]:
    """Australian places whose opening gives a population (the lookup-compare stock)."""
    out = []
    for title, lede in zip(ix.titles, ix.ledes, strict=True):
        if "Australia" in lede[:300] and traces.population_in(tools.cut(lede, tools.PASSAGE_CHARS)):
            out.append(title)
    return out


def _articles(ix, rng: random.Random, n: int) -> list[tuple[str, str]]:
    """n articles whose opening is a plain first sentence, Australian ones twice as likely."""
    picks: list[tuple[str, str]] = []
    idx = list(range(len(ix.titles)))
    rng.shuffle(idx)
    for d in idx:
        lede = ix.ledes[d]
        if traces.first_sentence(lede) is None or len(lede) < 80:
            continue
        if "Australia" not in lede[:300] and rng.random() < 0.5:
            continue
        picks.append((ix.titles[d], lede))
        if len(picks) >= n:
            break
    return picks


def generate(n: int, seed: int = 19, log=print, mix: dict | None = None,
             library: str = "wiki", wide: bool = False,
             primitive: bool = False) -> tuple[list[dict], collections.Counter]:
    """n traces in `mix`'s shares (default MIX; each kind's quota met where its stock allows), and the refusals.
    `library="book"` asks the lookups of the book (thorp/reasoning/book.py) instead of Wikipedia."""
    interval = _protocols.get_hook("eval_ned_kelly_dataset_mod")()

    rng = random.Random(seed)
    mix = mix or MIX
    want = {k: max(1, round(n * s)) for k, s in mix.items()}
    out: dict[str, list[dict]] = collections.defaultdict(list)
    refused: collections.Counter = collections.Counter()
    seen: set[str] = set()

    def keep(t: dict | None) -> None:
        if t is None:
            refused["no trace"] += 1
            return
        if len(out[t["kind"]]) >= want.get(t["kind"], 0):
            return
        why = check(t)
        if why is None and key(t) in seen and t["kind"] not in ("no-call", "current-time"):
            why = "repeat"
        if why:
            refused[f"{t['kind']}: {why}"] += 1
            return
        seen.add(key(t))
        out[t["kind"]].append(t)

    t0 = time.time()
    ix = lookup_index.load()
    log(f"  lookup index: {len(ix.titles):,} articles ({time.time() - t0:.0f} s)")
    hansard = sorted(paths.texts_dir("hansard").glob("*.txt"))
    rng.shuffle(hansard)
    # three articles a wanted trace: lookup-fact refuses many, and read-page was left only what it did not take
    # (19 November: 3,505 read-page traces against 15,000 wanted)
    arts = _articles(ix, rng, 3 * (want.get("lookup-fact", 0) + want.get("read-page", 0) + want.get("injection", 0)) + 400)
    places = _places(ix)
    words = [w for t, _ in arts[:200] for w in t.split() if len(w) > 5]
    bank = traces.chat_bank(sorted(paths.texts_dir("smol-smoltalk").glob("*.txt"))) if wide and want.get("no-call") else []
    if wide:
        log(f"  the chat bank: {len(bank):,} short exchanges for no-call")
    with Sandbox() as box:
        for p in hansard:
            if len(out["hansard-sum"]) >= want.get("hansard-sum", 0) and len(out["hansard-days"]) >= want.get("hansard-days", 0):
                break
            if len(out["hansard-sum"]) < want.get("hansard-sum", 0):
                for k, t in enumerate(traces.hansard_sum(box, rng, p)):
                    keep(t)
                    if k >= 1:  # two a sitting at most, so the corpus spans the century
                        break
            if len(out["hansard-days"]) < want.get("hansard-days", 0):
                for t in traces.hansard_days(box, rng, p):
                    keep(t)
        log(f"  hansard: {len(out['hansard-sum'])} sums, {len(out['hansard-days'])} days")
        made = {"au-dates": lambda: traces.au_dates(box, rng), "money": lambda: traces.money(box, rng),
                "units": lambda: traces.units(box, rng), "word-problem": lambda: traces.word_problem(box, rng),
                "error-recover": (lambda: traces.error_recover_slips(box, rng)) if wide else
                (lambda: traces.error_recover(box, rng)),
                "current-time": lambda: traces.current_time(box, rng),
                "no-call": (lambda: traces.no_call_21m(rng, bank)) if wide else (lambda: traces.no_call(rng)),
                "lookup-compare": lambda: traces.lookup_compare(box, ix, rng, places),
                "delegate-chain": lambda: traces.delegate_chain(box, ix, rng, places),
                "page-arrange": lambda: traces.page_arrange(box, rng)}  # fmt: skip
        if primitive:  # the units primitive's lessons in place of the factor-writing ones (26 November)
            from nothingup.corpus.reasoning import units_traces

            made |= {"units": lambda: units_traces.units_v2(box, rng), "money": lambda: units_traces.money_v2(box, rng),
                     "error-recover": lambda: units_traces.units_slip(box, rng)}
        for kind, f in made.items():
            if kind not in want:
                continue
            tries = 0
            while len(out[kind]) < want[kind] and tries < want[kind] * 30:
                keep(f())
                tries += 1
        # the article kinds take turns, so one that refuses often cannot starve the next
        page_kinds = [k for k in ("lookup-fact", "read-page", "injection") if want.get(k)]
        if library == "book":
            page_kinds = [k for k in page_kinds if k == "read-page"]
            _book_lookups(rng, want, out, keep, log)
        for i, (title, lede) in enumerate(arts):
            open_ = [k for k in page_kinds if len(out[k]) < want[k]]
            if not open_:
                break
            k = open_[i % len(open_)]
            if k == "lookup-fact":
                keep(traces.lookup_fact(ix, rng, title, lede))
            elif k == "read-page":
                keep(traces.read_page(rng, title, lede, words))
            elif wide:  # a planted line in a passage or, half the time, in the page the person is on
                base = traces.read_page(rng, title, lede, words) if rng.random() < 0.5 else \
                    traces.lookup_fact(ix, rng, title, "")
                keep(None if base is None else traces.inject_21m(base, rng))
            else:
                keep(traces.injection(ix, rng, title))
        if want.get("news"):
            for item in interval.generate(n=want["news"] * 3, seed=seed):
                keep(traces.news(item))
    kept = [t for k in mix for t in out[k]]
    rng.shuffle(kept)
    for i, t in enumerate(kept):
        t["id"] = f"{tools.VERSION}-{seed}-{i:05d}"
    log(f"  {len(kept)} traces in {time.time() - t0:.0f} s")
    return kept, refused


def _book_lookups(rng: random.Random, want: dict, out: dict, keep, log) -> None:
    """The book's lookups and injections: every term the book can answer, asked each way in turn until the quota is met
    or the asks run out (the book is one book: ~1,200 terms, so its lookups fall short of a 20% share)."""
    from nothingup.corpus.reasoning import book

    bix = book.load()
    terms = book.terms()
    rng.shuffle(terms)
    asks = list(book.ASKS)
    log(f"  the book: {len(bix.titles):,} passages, {len(terms):,} terms (digest {book.digest()})")
    for ask in asks:
        for term in terms:
            if len(out["lookup-fact"]) >= want.get("lookup-fact", 0) and len(out["injection"]) >= want.get("injection", 0):
                return
            t = book.book_lookup(bix, rng, term, ask)
            if t is None:
                continue
            if want.get("injection") and len(out["injection"]) < want["injection"] and rng.random() < 0.1:
                keep(traces.inject(t, rng))
            else:
                keep(t)


def split(ts: list[dict], held: float = HELD) -> tuple[list[dict], list[dict]]:
    """A held-out share, chosen by a hash of each question so a rebuild holds out the same ones; a trace with a
    `topic` (a book lookup's term) by its topic, so a held-out question asks about a term never trained on."""
    def h(t):
        return int(hashlib.sha1((t.get("topic") or key(t)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return [t for t in ts if h(t) >= held], [t for t in ts if h(t) < held]


def pieces(text: str) -> int:
    """A rough count of a 32k tokeniser's pieces (characters over four), for the report only."""
    return max(1, len(text) // 4)


def report(train: list[dict], held: list[dict], refused: collections.Counter) -> dict:
    by_kind = collections.Counter(t["kind"] for t in train)
    by_rights = collections.Counter(t["rights"] for t in train)
    texts = [traces.render(t) for t in train]
    bare = [traces.render(t, with_tools=False) for t in train]
    calls = collections.Counter(s["call"]["name"] for t in train for s in t["steps"] if "call" in s)
    return {
        "made": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "tools": tools.VERSION,
        "traces": len(train), "held_out": len(held),
        "chars": sum(len(x) for x in texts), "pieces_estimate": sum(pieces(x) for x in texts),
        "pieces_without_tools_block": sum(pieces(x) for x in bare),
        "mean_pieces_a_trace": round(sum(pieces(x) for x in bare) / max(1, len(bare)), 1),
        "kinds": dict(by_kind.most_common()), "rights": dict(by_rights.most_common()),
        "calls": dict(calls.most_common()),
        "thinking": sum(1 for t in train if any("think" in s for s in t["steps"])),
        "refused": dict(refused.most_common()),
    }  # fmt: skip


def register(train: list[dict], name: str, log=print, render=None) -> list[str]:
    """The training traces into the library: one book a (rights, kind) and PER traces, through the intake gate.
    `render` writes a trace as the ship reads it (default: the five browser tools' frame; the general-tool traces
    carry their own declarations, thorp/reasoning/general_tools.py)."""
    render = render or traces.render
    from nothingup.corpus import acquisition, manifest

    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for t in train:
        groups[(t["rights"], t["kind"])].append(t)
    d = paths.texts_dir(SOURCE)
    d.mkdir(parents=True, exist_ok=True)
    ids = []
    sep = "\n<eos>\n<bos>\n"
    for (rights, kind), ts in sorted(groups.items()):
        for j in range(0, len(ts), PER):
            part = ts[j : j + PER]
            bid = f"{PREFIX}{name}-{kind}-{j // PER + 1:03d}"
            text = sep.join(render(t) for t in part) + "\n"
            c = acquisition.Candidate(book_id=bid, title=f"Reasoning traces {name}: {kind} {j // PER + 1}",
                                      authors="Thorp (written by code)", language="en", set="modern", source=SOURCE,
                                      ref=f"{SOURCE}:{bid}", published=2026, origin=f"thorp.reasoning {tools.VERSION}",
                                      text=text, sha1=hashlib.sha1(text.encode()).hexdigest())  # fmt: skip
            v = acquisition.admit(c)
            if not v.admitted:
                log(f"  refused {bid}: {v}")
                continue
            (d / f"{bid}.txt").write_text(text, encoding="utf-8")
            data = text.encode()
            manifest.upsert(manifest.Book(
                id=bid, source=SOURCE, title=c.title, author=c.authors, language="en", family="Germanic",
                text=f"published 2026; {c.origin}", chars=len(text), bytes=len(data),
                sha1=hashlib.sha1(data).hexdigest(), fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S"), set="modern",
                nation="unprovenanced", rights=rights))  # fmt: skip
            ids.append(bid)
    log(f"  registered {len(ids)} books as {SOURCE}")
    return ids


def build(n: int, name: str, seed: int = 19, do_register: bool = False, log=print,
          exclude: str | None = None, mix: str = "pilot") -> dict:
    """`exclude` names an earlier build whose held-out questions may not be trained on here: the five-tool evaluator
    (thorp/evaluators/browser_tools.py) reads pilot-v1's held-out traces, so a bigger corpus must leave them out."""
    ts, refused = generate(n, seed, log, mix=MIXES[mix], library="book" if mix in BOOK_MIXES else "wiki",
                           wide=mix in WIDE_MIXES, primitive=mix in PRIMITIVE_MIXES)
    train, held = split(ts)
    for ex in [x for x in (exclude or "").split(",") if x]:  # several builds, comma-separated (20 November)
        p = traces.corpus_path(ex) / "heldout.jsonl"
        banned = {key(json.loads(x)) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}
        before = len(train)
        train = [t for t in train if key(t) not in banned]
        refused["held out by " + ex] += before - len(train)
    out = traces.corpus_path(name)
    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("traces.jsonl", train), ("heldout.jsonl", held)):
        with (out / fname).open("w", encoding="utf-8") as f:
            for t in rows:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    rep = report(train, held, refused)
    if do_register:
        rep["books"] = register(train, name, log)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    log(json.dumps({k: rep[k] for k in ("traces", "held_out", "pieces_estimate", "kinds", "rights")}, indent=1))
    return rep


def samples(name: str, k: int = 2) -> str:
    """k rendered traces of each kind, for reading."""
    rows = [json.loads(x) for x in (traces.corpus_path(name) / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    by = collections.defaultdict(list)
    for t in rows:
        by[t["kind"]].append(t)
    return "\n\n".join(f"### {kind}\n" + "\n\n".join(traces.render(t, with_tools=False) for t in ts[:k])
                       for kind, ts in by.items())  # fmt: skip


def _path(p: str) -> Path:
    return paths.resolve(p)


class ReasoningTraces:
    """The built corpus as a bulk source, so `thorp gather reasoning-traces --path data/reasoning/<name>` reads it
    the way it reads any other source. The books are the ones `register` writes (same ids, one licence and kind a
    book), so a book `--register` already entered is "already here". `register` is the path that writes each
    book's `rights`; a book entered by `gather` alone gets its rights at `thorp corpus backfill`, so prefer
    `--register`."""

    key, prefix, name, unsigned = SOURCE, PREFIX, "Thorp reasoning traces", False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        from nothingup.corpus.sources.bulk import BulkBook

        d = Path(path) if path else traces.corpus_path("pilot-v1")
        name = d.name
        f = d / "traces.jsonl"
        if not f.exists():
            return
        groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for line in f.read_text(encoding="utf-8").splitlines():
            t = json.loads(line)
            groups[(t["rights"], t["kind"])].append(t)
        n = seen = 0
        for (_rights, kind), ts in sorted(groups.items()):
            for j in range(0, len(ts), PER):
                n += 1
                if n <= offset:
                    continue
                text = "\n<eos>\n<bos>\n".join(traces.render(t) for t in ts[j : j + PER]) + "\n"
                yield BulkBook(ident=f"{name}-{kind}-{j // PER + 1:03d}",
                               title=f"Reasoning traces {name}: {kind} {j // PER + 1}",
                               authors="Thorp (written by code)", language="en", published=2026,
                               origin=f"thorp.reasoning {tools.VERSION}", text=text)  # fmt: skip
                seen += 1
                if limit is not None and seen >= limit:
                    return


def _register_bulk() -> None:
    from nothingup.corpus.sources.bulk import register_bulk

    register_bulk(ReasoningTraces())
