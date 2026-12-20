"""No held-out ask in a voyage's lessons (26 November, the 70m critique).

A voyage reads its readings on held-out sets (`eval.options.<evaluator>.heldout`): the tool-calling traces of
five-tools-v4, the ratings' code-written descriptions. Those sets were split from the same generators that wrote the
lessons the voyage trains on, so a lesson that repeats a held-out ask makes the reading a memory test. This reads every
held-out ask of a spec against every book of its lesson stages and counts the asks that leak.

- **What is held out:** each row of each `heldout` file. A trace is its question and its answer (the question alone is
  often a template, "Sum up this page in a line."; the answer carries the page). A rating row is its text, and only
  the code-written descriptions (`shelf: described`): the other rows are windows of shelves the voyage reads whole by
  the reading's design (thorp/evaluators/ratings.py reads the rating of a passage, not its words).
- **Which stages:** the lessons, whose books are written by code or a teacher (author "Thorp…", "the chat corpus",
  "Hugging Face…"). A shelf of real authors, Hansard or the web cannot hold a held-out ask the generators wrote.
- **What is near:** as backend/scripts/check_decay_leak.py rules a leak. An ask of eight words or more is near a book
  when at least half of its eight-word runs appear in that book; an eight-word run that three or more held-out asks
  share is their template and not counted. A shorter ask is near when a book's question (after `<question>`, up to
  `<answer>` or `<think>`) is that ask, word for word.
- **What leaks:** a near ask whose every word, in order, is in the book: copied whole. The first scan of the 70m showed
  why the two are apart: "a shed has 8 shearers … in 7 days … 6,608 sheep" was trained and "… in 5 days … 4,720
  sheep" held out, the same template with another number. A copy refuses a quote; a near ask is reported.

    PYTHONPATH=backend backend/.venv/bin/python -m thorp.heldout_leak ships/specs/voyages/50m@c22.json

writes `data/leaks/<run id>.json` and exits 1 when any ask leaks. `thorp charter quote` reads that report
(`refusal`): a spec whose report shows a leak is refused, and one with no report is quoted with a warning.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nothingup.kernel import protocols as _protocols

N = 8
LESSON_AUTHORS = ("Thorp", "the chat corpus", "Hugging Face")
_W = re.compile(r"[^a-z0-9 ]+")
_Q = re.compile(r"<question>(.*?)(?:<answer>|<think>)", re.S)
SEP = "\u2063"  # between a trace's question and answer: a word break to the scan, a part break to `copied`


def words(s: str) -> list[str]:
    return _W.sub(" ", s.lower()).split()


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def ask_of(row: dict) -> str | None:
    """A held-out row as the text a leak would copy, or None for a row that is not an ask (a shelf window)."""
    for q_key in ("question", "ask", "prompt"):
        if q_key in row and isinstance(row.get(q_key), str):
            q = str(row[q_key])
            a = row.get("answer") or row.get("expected_answer")
            return q + (SEP + str(a) if isinstance(a, str) and a else "")
    if "text" in row:
        return row["text"] if row.get("shelf") in (None, "described") else None
    return None


_DEFAULT_EVALUATOR_DECKS: dict[str, str] = {
    "ontology_v2": "heldout/ontology_v2_rbac.jsonl",
    "renvois_openbook": "heldout/renvois_openbook.jsonl",
}


def held_out(spec: dict) -> dict[str, list[str]]:
    """{evaluator: its held-out asks}, from `eval.options.<name>.heldout` plus default Ontology/Renvois decks."""
    from nothingup.kernel import paths

    out: dict[str, list[str]] = {}
    ev = spec.get("eval") or {}
    opts_map = dict(ev.get("options") or {})
    declared_evals = set(ev.get("evaluators") or []) | set((ev.get("light") or {}).get("evaluators") or [])
    for ev_name, default_rel in _DEFAULT_EVALUATOR_DECKS.items():
        if ev_name in declared_evals and ev_name not in opts_map:
            if (paths.data_dir() / default_rel).exists():
                opts_map[ev_name] = {"heldout": default_rel}

    for name, opts in sorted(opts_map.items()):
        rel = (opts or {}).get("heldout") if isinstance(opts, dict) else None
        if not rel:
            continue
        rels = rel if isinstance(rel, (list, tuple)) else [rel]
        asks: list[str] = []
        for item in rels:
            if not item:
                continue
            p = Path(item) if Path(item).is_absolute() else paths.data_dir() / str(item).removeprefix("data/")
            if p.exists():
                asks.extend(a for a in (ask_of(r) for r in _rows(p)) if a and a.strip())
        out[name] = asks
    return out


def lesson_stages(spec: dict) -> list[dict]:
    """The stages whose books are lessons (written by code or a teacher), from each list's author column."""
    from nothingup.kernel import paths

    out = []
    for st in (spec.get("data") or {}).get("stages") or []:
        if not isinstance(st, dict) or not st.get("recipe"):
            continue
        p = paths.sized_list(paths.resolve("ships") / st["recipe"]) if not Path(st["recipe"]).is_absolute() else Path(st["recipe"])
        if not p.exists():
            p = paths.resolve(st["recipe"])
        if not p.exists():
            continue
        with open(p, encoding="utf-8", newline="") as f:
            authors = {r.get("author") or "" for r in csv.DictReader(f)}
        if authors and all(a.startswith(LESSON_AUTHORS) for a in authors):
            out.append(st)
    return out


class Index:
    """The held-out asks as eight-word runs (templates dropped) and short asks, for the scan."""

    def __init__(self, asks: dict[str, list[str]]):
        self.owner: list[tuple[str, int]] = []
        self.need: list[int] = []
        self.grams: dict[tuple, list[int]] = {}
        self.short: dict[str, int] = {}
        for name, xs in asks.items():
            for i, x in enumerate(xs):
                k = len(self.owner)
                self.owner.append((name, i))
                w = words(x)
                self.need.append(max(1, len(w) - N + 1))
                if len(w) >= N:
                    for g in {tuple(w[j : j + N]) for j in range(len(w) - N + 1)}:
                        self.grams.setdefault(g, []).append(k)
                elif w:
                    self.short.setdefault(" ".join(w), k)
        for g in [g for g, ks in self.grams.items() if len(ks) >= 3]:  # a template the asks share, not one ask
            del self.grams[g]
        # an ask is near when half of its OWN runs (the template's dropped) are in a book; an ask with none of its own
        # (a short rating description made of shared phrases) is tried for a whole copy wherever its first four words
        # are (26 November: counting the dropped runs hid 165 copied descriptions of the 334 the ratings reading scores)
        own = [0] * len(self.owner)
        for ks in self.grams.values():
            for k in ks:
                own[k] += 1
        self.need = [max(1, (n + 1) // 2) for n in own]
        self.heads: dict[tuple, list[int]] = {}
        for k, n in enumerate(own):
            if n:
                continue
            w = words(asks[self.owner[k][0]][self.owner[k][1]].split(SEP)[0])
            if len(w) >= 4:
                self.heads.setdefault(tuple(w[:4]), []).append(k)

    def leaked_in(self, text: str) -> set[int]:
        w = words(text)
        seen: dict[int, set] = {}
        grams = self.grams
        for j in range(len(w) - N + 1):
            ks = grams.get(tuple(w[j : j + N]))
            if ks:
                g = tuple(w[j : j + N])
                for k in ks:
                    seen.setdefault(k, set()).add(g)
        out = {k for k, gs in seen.items() if len(gs) >= self.need[k]}
        for q in _Q.findall(text):
            k = self.short.get(" ".join(words(q)))
            if k is not None:
                out.add(k)
        return out

    def headed(self, text: str) -> set[int]:
        """The asks with no runs of their own whose first four words are in `text`: to be tried for a whole copy."""
        if not self.heads:
            return set()
        w = words(text)
        out: set[int] = set()
        for j in range(len(w) - 3):
            ks = self.heads.get(tuple(w[j : j + 4]))
            if ks:
                out.update(ks)
        return out

    def copied(self, text: str, ks: set[int], asks: dict[str, list[str]]) -> set[int]:
        """Of the asks near `text`, those copied whole: each part (a trace's question, its answer; a rating's text)
        word for word, in order, somewhere in the book. The rest share the ask's template and most of its words (a shed
        of 8 shearers for 7 days, held out for 5)."""
        flat = " " + " ".join(words(text)) + " "
        out = set()
        for k in ks:
            parts = [" " + " ".join(words(x)) + " " for x in asks[self.owner[k][0]][self.owner[k][1]].split(SEP)]
            if all(p.strip() and p in flat for p in parts):
                out.add(k)
        return out


_INDEX: Index | None = None
_ASKS: dict[str, list[str]] = {}


def _init(asks: dict[str, list[str]]) -> None:
    global _INDEX, _ASKS
    _INDEX, _ASKS = Index(asks), asks


def _scan_books(paths_: list[str]) -> list[tuple[str, list[int], list[int]]]:
    out = []
    for p in paths_:
        try:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hit = _INDEX.leaked_in(text)  # type: ignore[union-attr]
        whole = _INDEX.copied(text, hit | _INDEX.headed(text), _ASKS)  # type: ignore[union-attr]
        if hit or whole:
            out.append((p, sorted(hit | whole), sorted(whole)))
    return out


def _book_paths(recipe: str) -> list[str]:
    from nothingup.corpus import manifest
    from nothingup.kernel import train_mlx as train

    ids, _ = train.gutenberg_resolver(recipe)
    books = manifest.get_many(ids)
    out = []
    for bid in ids:
        b = books.get(bid)
        if b is not None:
            out.append(str(manifest.text_path(b.source, bid)))
    return out


def _chunks(xs: list[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def scan(spec: dict, workers: int = 8, log=print) -> dict:
    """The report: held-out asks by evaluator, the lesson stages read, and the asks each stage leaks."""
    from nothingup.kernel import train_mlx as train

    asks = held_out(spec)
    idx = Index(asks)
    rep: dict = {"run_id": train.run_id(spec), "name": spec.get("name"), "held_out": {k: len(v) for k, v in asks.items()},
                 "stages": {}, "leaks": 0}  # fmt: skip
    leaked_all: set[int] = set()
    copied_all: set[int] = set()

    def count(ks) -> dict[str, int]:
        by: dict[str, int] = {}
        for k in ks:
            by[idx.owner[k][0]] = by.get(idx.owner[k][0], 0) + 1
        return by

    with ProcessPoolExecutor(workers, initializer=_init, initargs=(asks,)) as ex:
        for st in lesson_stages(spec):
            books = _book_paths(st["recipe"])
            hits: dict[int, str] = {}
            whole: dict[int, str] = {}
            for part in ex.map(_scan_books, list(_chunks(books, 64))):
                for p, ks, cs in part:
                    for k in ks:
                        hits.setdefault(k, Path(p).name)
                    for k in cs:
                        whole.setdefault(k, Path(p).name)
            ex_of = lambda ks, where: [{"ask": asks[idx.owner[k][0]][idx.owner[k][1]][:160], "book": where[k]}  # noqa: E731
                                       for k in sorted(ks)[:3]]  # fmt: skip
            near = set(hits) - set(whole)
            rep["stages"][st["name"]] = {
                "recipe": st["recipe"], "books": len(books), "asks_copied": count(whole), "asks_near": count(near),
                **({"copied_examples": ex_of(whole, whole)} if whole else {}),
                **({"near_examples": ex_of(near, hits)} if near else {}),
            }  # fmt: skip
            leaked_all |= set(hits)
            copied_all |= set(whole)
            log(f"{st['name']}: {len(books)} books, {len(whole)} asks copied {count(whole) or ''}, {len(near)} near")
        ms_bids = megashard_book_ids(spec)
        if ms_bids:
            from nothingup.corpus import manifest

            ms_paths: list[str] = []
            for bid in ms_bids:
                try:
                    p_direct = Path(bid)
                    if p_direct.is_file():
                        ms_paths.append(str(p_direct))
                        continue
                    b = manifest.get(bid)
                    if b is not None:
                        tp = manifest.text_path(b.source, bid)
                        if tp.exists():
                            ms_paths.append(str(tp))
                except Exception:  # noqa: BLE001
                    continue
            if ms_paths:
                hits_ms: dict[int, str] = {}
                whole_ms: dict[int, str] = {}
                for part in ex.map(_scan_books, list(_chunks(ms_paths, 64))):
                    for p, ks, cs in part:
                        for k in ks:
                            hits_ms.setdefault(k, Path(p).name)
                        for k in cs:
                            whole_ms.setdefault(k, Path(p).name)
                near_ms = set(hits_ms) - set(whole_ms)
                rep["stages"]["megashards"] = {
                    "recipe": "megashards/manifest.json",
                    "books": len(ms_paths),
                    "asks_copied": count(whole_ms),
                    "asks_near": count(near_ms),
                }
                leaked_all |= set(hits_ms)
                copied_all |= set(whole_ms)
    # a leak is an ask copied whole; an ask that only shares most of its words with a lesson (the same template, other
    # numbers) is reported as near and does not refuse a quote
    rep["leaks"] = len(copied_all)
    rep["leaked_by_set"] = count(copied_all)
    rep["near"] = len(leaked_all - copied_all)
    rep["near_by_set"] = count(leaked_all - copied_all)
    return rep


def report_path(rid: str) -> Path:
    from nothingup.kernel import paths

    return paths.data_dir() / "leaks" / f"{rid}.json"


def refusal(spec: dict) -> tuple[str | None, str | None]:
    """(a refusal, a warning) for `nothingup charter quote`: refused when this spec's last scan found a leak; warned when it
    has held-out sets and no scan, or a scan of other held-out files."""
    from nothingup.kernel import spec as spec_mod

    if not held_out_names(spec):
        return None, None
    p = report_path(spec_mod.run_id(spec))
    if not p.exists():
        return None, f"no held-out leak scan for this spec (python -m nothingup.eval.heldout_leak {spec.get('name') or 'SPEC'})"
    rep = json.loads(p.read_text(encoding="utf-8"))
    if rep.get("leaks"):
        return f"{rep['leaks']} held-out asks appear in its lessons ({rep.get('leaked_by_set')}; {p})", None
    return None, None


def megashard_book_ids(spec: dict) -> list[str]:
    """Extract book IDs listed in any local megashard `manifest.json` referenced by `spec['data']`."""
    from nothingup.kernel import paths, train_common

    d = spec.get("data") or {}
    refs: list[str] = []
    for k in ("megashards", "megashards_prefix"):
        if d.get(k):
            refs.append(str(d[k]))
    if isinstance(d.get("mix"), (dict, list)):
        refs.extend(train_common._mix_refs(d["mix"]))
    for st in d.get("stages") or []:
        if isinstance(st, dict):
            for k in ("megashards", "megashards_prefix"):
                if st.get(k):
                    refs.append(str(st[k]))
            if isinstance(st.get("mix"), (dict, list)):
                refs.extend(train_common._mix_refs(st["mix"]))
    out: list[str] = []
    for ref in refs:
        p = paths.resolve(ref)
        mf = p / "manifest.json" if p.is_dir() else p
        if mf.exists() and mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                out.extend(str(b["book_id"]) for b in data.get("books") or [] if b.get("book_id"))
            except (OSError, ValueError):
                continue
    return sorted(set(out))


def ensure_clean(spec: dict, *, workers: int = 4, auto_scan: bool = True, log=print) -> dict | None:
    """Mandatory pre-quote anti-leak gate: hard-refuses any spec with `leaks > 0`.

    Checks cached leak report for `spec`, runs `scan()` when missing and `auto_scan=True`,
    and raises `ValueError` if any held-out ask leaks into training lessons or megashards.
    """
    from nothingup.kernel import train_mlx as train

    if not held_out_names(spec):
        return None
    rid = train.run_id(spec)
    p = report_path(rid)
    if p.exists():
        rep = json.loads(p.read_text(encoding="utf-8"))
    elif auto_scan:
        rep = scan(spec, workers=workers, log=log)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    else:
        raise ValueError(f"held-out leak scan missing for {spec.get('name') or rid[:12]} ({p})")
    if int(rep.get("leaks") or 0) > 0:
        raise ValueError(
            f"quote refused: {rep['leaks']} held-out asks leak into training data "
            f"({rep.get('leaked_by_set')}; report {p})"
        )
    return rep


def held_out_names(spec: dict) -> list[str]:
    from nothingup.kernel import paths

    ev = spec.get("eval") or {}
    explicit = {
        n for n, o in (ev.get("options") or {}).items() if isinstance(o, dict) and o.get("heldout")
    }
    declared = set(ev.get("evaluators") or []) | set((ev.get("light") or {}).get("evaluators") or [])
    for ev_name, default_rel in _DEFAULT_EVALUATOR_DECKS.items():
        if ev_name in declared and (paths.data_dir() / default_rel).exists():
            explicit.add(ev_name)
    return sorted(explicit)


def main(argv: list[str] | None = None) -> int:
    import argparse

    spec_io_fn = _protocols.get_hook("s2_specs_mod")
    assert spec_io_fn is not None
    spec_io = spec_io_fn()

    ap = argparse.ArgumentParser(prog="python -m nothingup.eval.heldout_leak", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("spec", help="a spec file, or its name under ships/specs (voyages/50m@c22)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    p = Path(a.spec) if Path(a.spec).exists() else spec_io.resolve_spec(a.spec)
    if p is None:
        print(f"no spec {a.spec}", file=sys.stderr)
        return 2
    spec = spec_io.load_spec_path(p) or {}
    rep = scan(spec, workers=a.workers)
    out = report_path(rep["run_id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"held out {rep['held_out']}; copied {rep['leaks']} {rep['leaked_by_set'] or ''}; near {rep['near']} "
          f"{rep['near_by_set'] or ''} -> {out}")
    return 1 if rep["leaks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
