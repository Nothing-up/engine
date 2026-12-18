"""What more than one area of the dashboard uses: the readers and helpers shared by the handlers in
`thorp.dash.routes` (27 November: moved, unchanged, out of `thorp/dash/server.py`, which still re-exports every name).
Nothing here imports an area or the server module."""

from __future__ import annotations

import json
import math
import re

from nothingup.app.dash import cache
from nothingup.kernel import paths
from nothingup.viable import ledger_read
from nothingup.viable.s4_intelligence import readings
from nothingup.viable.spec_detail import spec_detail

API_ONLY = (
    b'{"error": "this port serves the JSON API only; the dashboard is the frontend dev server '
    b'(pnpm --dir frontend dev, http://localhost:4321)"}'
)


def _finite(obj):
    """NaN and infinity become null: JSON has no NaN, and one in a payload (a reading that failed)
    would stop the browser from reading the whole response."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _metric(run: str, name: str, which: str = "last"):
    if ledger_read.ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.metric_at(run, name, which)
    order = "desc" if which == "last" else "asc"
    r = ledger_read.rows(
        f"select step, value from metrics where run_id=? and name=?"
        f" order by step {order}, rowid {order} limit 1",
        [run, name],
    )
    return r[0]["value"] if r else None


def _artifact(run: str, kind: str, latest=True):
    if ledger_read.ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.artifact(run, kind, latest)
    r = ledger_read.rows(
        f"select step, path, sha1, text from run_artifacts where run_id=? and kind=?"
        f" order by step {'desc' if latest else 'asc'}, rowid desc limit 1",
        [run, kind],
    )
    return r[0] if r else None


def _metric_name_rows(run_id: str, prefix: str) -> list[dict]:
    """[{name, step, value}] for metrics whose name starts with `prefix`, ordered by step (then id)."""
    if ledger_read.ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.metrics_matching(run_id, prefix)
    return ledger_read.rows("select name, step, value from metrics where run_id=? and name like ? order by step, rowid", [run_id, prefix + "%"])


def _artifact_rows(run_id: str, kind: str) -> list[dict]:
    """Every artifact of a kind, ordered by step (then id), as [{step, path, sha1, text}]."""
    if ledger_read.ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.artifacts_of_kind(run_id, kind)
    return ledger_read.rows("select step, path, sha1, text from run_artifacts where run_id=? and kind=? order by step, rowid", [run_id, kind])


def _metric_series_gated(run_id: str, name: str) -> list[list]:
    """[steps, values] for one named metric, the later row at one step standing (either store)."""
    if ledger_read.ledger_pg():
        from nothingup.viable import ledger_store

        return ledger_store.metric_series(run_id, name)
    rows = ledger_read.rows("select step, value from metrics where run_id=? and name=? order by step, rowid", [run_id, name])
    steps, values = [], []
    for r in rows:
        if steps and steps[-1] == r["step"]:
            values[-1] = r["value"]
        else:
            steps.append(r["step"])
            values.append(r["value"])
    return [steps, values]


def _run_row(key: str) -> dict | None:
    """A run's row, given an id (exact) or a name (the latest with that name)."""
    if ledger_read.ledger_pg():
        from nothingup.viable import ledger_store

        r = ledger_store.get_run(key)
        return r if r else ledger_read.run_row_by_name(key)
    rows = ledger_read.rows("select * from runs where run_id=? limit 1", [key])
    return rows[0] if rows else ledger_read.run_row_by_name(key)


def _last_scores(run_ids: list[str]) -> dict[str, dict[str, float]]:
    """Every run's latest eval/* and laws/* values: the last write for each name wins, as in _metric."""
    if ledger_read.ledger_pg():  # from fleet.metric_latest, every run in one query (11 November, audit item 7)
        from nothingup.app.dash import batched

        return batched.last_scores(run_ids)
    out: dict[str, dict[str, float]] = {}
    for run in run_ids:
        got: dict[str, float] = {}
        for x in _metric_name_rows(run, "eval/") + _metric_name_rows(run, "laws/"):
            got[x["name"]] = x["value"]
        out[run] = got
    return out


def _latest_ts(run_id: str):
    try:
        row = ledger_read.rows("select max(ts) as ts from metrics where run_id=:run_id", {"run_id": run_id})
        return None if not row or row[0]["ts"] is None else float(row[0]["ts"])
    except Exception:  # noqa: BLE001
        return None


def api_launch() -> dict:
    """The one expedition (12 November, Justin: the open expeditions "are all preparation for the expedition"):
    its phases, the fleet it launches, the master charter and every goal's part in the launch. The charter's
    rows are read by `spec_detail`, the voyage card's own reader, so the two cannot disagree."""
    from nothingup.viable import launch

    return launch.payload(spec_detail)


# ---- slow payloads, kept warm: the shelves take seconds to compute (they read every list and the
# catalogue), so the last result is served while a fresh one is computed in the background


def _warm(name: str, fn, ttl: float = 300.0):
    """A slow payload kept warm (thorp.dash.cache.warm): (value, busy, error), never waiting. Its copy is kept in
    data/cache; the old copy in data/warm is read until the new one exists. Its wire bytes are made on the same
    refresh (`cache.encoded`), so a big payload is serialised once, not on every request (24 November, audit #2)."""
    return cache.warm(name, fn, ttl, legacy=lambda: paths.data_dir() / "warm" / f"{name}.json", legacy_wrapped=True,
                      encode=cache.encode_json)


def api_leaderboard() -> dict:
    """The best of each class on the climb to chaining two facts (thorp.leaderboard.payload).

    Served from memory and refreshed in the background (10 November: the page took 20 s because the payload read every
    run's tricks one query at a time; a refresh still takes seconds, so no request should wait for it). A cold cache
    computes once; after that the page always gets the last payload, with its age, while a thread refreshes it every
    minute. A refresh that fails keeps the last payload and says so (thorp.dash.cache)."""
    from nothingup.app import leaderboard

    return cache.cached("leaderboard", leaderboard.payload, ttl=60.0, wait=None)


CENSUS_CARDS = ("previous_word", "nevermore", "mover", "comparator")


def _preset_of(preset: str) -> str:
    """The size's canonical preset, from a preset, a variant ('300k-l3') or a class slug ('pan').

    The URL's canonical identifier is the size (10 November, Justin: "keep the ship size the canonical URL
    identifier"), but old links and the ship's own class name still name the rung; resolve them here so an
    endpoint called with either answers the same voyage."""

    from nothingup.kernel.models.registry import LADDER

    base = preset.split("-")[0]
    if any(r["preset"] == base for r in LADDER):
        return preset
    slug = re.sub(r"[^a-z0-9]+", "-", preset.lower().removeprefix("the ")).strip("-")
    row = next(
        (r for r in LADDER if re.sub(r"[^a-z0-9]+", "-", r["name"].lower().removeprefix("the ")).strip("-") == slug),
        None,
    )
    return row["preset"] if row else preset


def _class_voyages(preset: str, limit: int = 12) -> list[dict]:
    """The class's voyages to read: Ogden's first (its fitout is the one that sails), then the latest others."""
    cls = preset.split("-")[0]
    rows = []
    for r in reversed(ledger_read.runs_rows()):  # newest first, as `order by started desc`
        if r.get("status") not in ("finished", "running"):
            continue
        spec = json.loads(r.get("spec_json") or "{}")
        rows.append(
            {
                "run_id": r["run_id"], "name": r["name"], "status": r["status"], "started": r["started"],
                "p": spec.get("model", {}).get("preset"),
                "bt": (spec.get("optim") or {}).get("batch_tokens"),
            }
        )
    seen: set[str] = set()
    mine = []
    for r in rows:  # the latest sailing of each voyage (a recalled one sails again under its name)
        if (r["p"] or "").split("-")[0] == cls and r["name"] not in seen:
            seen.add(r["name"])
            mine.append(r)
    ogden = [r for r in mine if r["name"].startswith("fu-ogden")]
    rest = [r for r in mine if not r["name"].startswith("fu-ogden")]
    return (ogden + rest)[:limit]


LOGIC_RELATIONS = ("order", "cause", "membership", "proportion", "counterfactual")
LOGIC_ABOUT = {
    "order": "two comparisons chained into a third (the Scales' ability)",
    "cause": "a chain of events: the first causes the second, the second the third",
    "membership": "all A are B, all B have C, so every A has C",
    "proportion": "twice of twice is four times, against a wrong product the premises never name",
    "counterfactual": "premises that run against the world (fire that cools water), read as stated",
}


def _logic_bands(items: dict, n_boot: int = 500) -> dict:
    """Each relation's chaining gain (both premises less the stronger single premise, from the relation's means) with
    a 90% bootstrap band over its items, the overall gain (their mean), and the one-hop lift."""
    import numpy as np

    by: dict[str, list[str]] = {}
    for k in items:
        by.setdefault(k.rsplit("-", 1)[0], []).append(k)
    rng = np.random.default_rng(0)

    def gain(ks):
        both = np.mean([items[k]["both"] for k in ks])
        return float(both - max(np.mean([items[k]["first"] for k in ks]), np.mean([items[k]["second"] for k in ks])))

    out = {}
    for rel in LOGIC_RELATIONS:
        ks = sorted(by.get(rel, []))
        if not ks:
            continue
        boots = [gain([ks[i] for i in rng.integers(0, len(ks), len(ks))]) for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [5, 95])
        right = sum(1 for k in ks if items[k]["both"] > 0 and items[k]["both"] > max(items[k]["first"], items[k]["second"]))
        out[rel] = {"gain": gain(ks), "lo": float(lo), "hi": float(hi), "items": len(ks), "chained": right}
    if out:
        out["overall"] = {"gain": float(np.mean([v["gain"] for v in out.values()]))}
    hop = [items[k]["one_hop"] for k in items if "one_hop" in items[k]]
    if hop:
        out["one_hop"] = {"gain": float(np.mean(hop))}
    return out


_logic_cache: dict[str, tuple[float, dict]] = {}


def api_class_logic(preset: str) -> dict:
    """Cached two minutes (its bands are bootstrapped over every reference model's items)."""
    import time

    hit = _logic_cache.get(preset)
    if hit and time.time() - hit[0] < 120:
        return hit[1]
    out = _class_logic(preset)
    _logic_cache[preset] = (time.time(), out)
    return out


def _class_logic(preset: str) -> dict:
    """The logic deck at a class (Justin, 2026-11-08 13:00: "each page ... needs to be able to select which deck to
    view ... the original deck of 16, but I want to see the new deck in this page too"): the 40-item logic deck, its
    five relations with an example each; the class's voyages' chaining gain on each relation with bands (the 40-item
    deck where a voyage has read it, else the 8-item deck, said which); and the reference models' (Qwen3 4B the bar)."""
    import csv

    deck_rows = list(csv.DictReader(paths.resolve("lists/tricks/logic-40.csv").open()))
    deck = []
    for rel in LOGIC_RELATIONS:
        rows = [r for r in deck_rows if r["relation"] == rel]
        ex = next((r for r in rows if r["variant"] == "both"), None)
        deck.append({"relation": rel, "about": LOGIC_ABOUT[rel], "items": len({r["item"] for r in rows}),
                     "example": ex and {"prompt": ex["prompt"], "idea": ex["idea"], "rival": ex["rival"]}})  # fmt: skip
    def art(rid, kind):
        a = _artifact(rid, kind)
        return (a["step"], json.loads(a["text"])) if a and a["text"] else (None, None)

    voyages = []
    for v in _class_voyages(preset):
        step, items = art(v["run_id"], "logic40")
        which = "40"
        if items is None:
            step, items = art(v["run_id"], "logic")
            which = "8"
        if items is None:
            continue
        voyages.append({"voyage": v["name"], "status": v["status"], "step": step, "deck": which, "gains": _logic_bands(items)})
    refs = []
    graded = readings.chain_grades()
    for _, d in readings.glob("logic-*"):
        if d.get("items40"):
            refs.append({"model": d["model"], "deck": "40", "gains": _logic_bands(d["items40"])})
    have = {x["model"] for x in refs}
    from nothingup.eval import smoking_qwen as sq

    for name, e in graded.items():
        it = (e.get("logic_test") or {}).get("items")
        if "/" in name and it and name not in have:
            refs.append({"model": name, "deck": "8", "gains": _logic_bands(it)})
    size = {**sq.REFERENCE_PARAMS}
    for x in refs:
        x["params"] = size.get(x["model"])
    refs.sort(key=lambda x: x["params"] or 0)
    return {"preset": preset, "deck": deck, "relations": list(LOGIC_RELATIONS), "mark": 0.1,
            "voyages": voyages, "references": refs, "bar": "mlx-community/Qwen3-4B-4bit"}  # fmt: skip


def api_book(book_id: str, offset: int = 0, length: int = 20000) -> dict:
    """A slice of a fetched book's stripped text (the text Nothing Up trains and scores on)."""
    from nothingup.corpus import manifest
    from nothingup.corpus.sources import load_text

    book = manifest.get(book_id)
    if book is None:
        raise LookupError(f"no book {book_id}")
    text = load_text(book_id)
    if book.source in ("australian-web-1b", "australian-web-5b"):  # each page credited (26 November)
        from nothingup.corpus.sources import open_corpus

        text = open_corpus.credited(book.source, book_id, text)
    offset = max(0, min(int(offset), len(text)))
    length = max(1000, min(int(length), 1000000))
    return {
        "book_id": book_id,
        "title": book.title,
        "author": book.author,
        "language": book.language,
        "chars": len(text),
        "offset": offset,
        "text": text[offset : offset + length],
    }


def api_book_read(book_id: str, offset: int = 0, length: int = 20000, research: int = 0) -> dict:
    """`/api/book`, the reader's text: `api_book`, but a research-only book (its licence lets the site show it, not
    use it commercially: library_cloud.rights) is served only once the visitor has said they read it for research
    (`research=1`, the reader's confirmation; 9 December, Justin: "the UI they just need to confirm they're only
    using it for research purposes"). Until then the answer carries no text, only `research_only` and the licence,
    for the reader to ask. A book the register says the site may not show (no rights recorded, or awaiting its legal
    read) is refused, a 403: since 9 December the cloud copy holds every text, so this, not the copy, is the boundary.
    A book the register does not know is served as before."""
    try:
        from nothingup.corpus import library_cloud

        r = library_cloud.rights(book_id)
    except Exception:  # noqa: BLE001 - no register here: read as before
        r = None
    if r and not r.get("readable"):
        raise PermissionError(f"{book_id}'s rights ({r.get('reader_label') or r.get('licence') or 'none recorded'}) do "
                              "not let the site show it")  # fmt: skip
    research_only = bool(r and r.get("research_only"))
    licence = {"licence": r.get("licence"), "rights_label": r.get("reader_label"), "licence_url": r.get("url")} if r else {}
    if research_only and not int(research or 0):  # the query's value may come as a string
        from nothingup.corpus import manifest

        book = manifest.get(book_id)
        if book is None:
            raise LookupError(f"no book {book_id}")
        return {"book_id": book_id, "title": book.title, "author": book.author, "chars": 0, "offset": 0, "text": "",
                "research_only": True, "confirm": True, **licence}  # fmt: skip
    return {**api_book(book_id, offset, length), "research_only": research_only, **licence}


def _fast_cache(name: str, fn, fallback, ttl: float = 60.0, watch=None):
    """The queue landing's reads, through the one cache (thorp.dash.cache): a cold start waits 1.5 s and then answers
    `fallback`, marked as computing; a computation that failed with nothing to show is a 503, not an empty page; a copy
    kept on disk is shown after a restart only while it is younger than ten times `ttl` (ten minutes at least)."""
    return cache.cached(name, fn, ttl=ttl, wait=1.5, fallback=fallback, watch=watch, keep="file",
                        legacy=lambda: paths.data_dir() / f"{name}-cache.json")
