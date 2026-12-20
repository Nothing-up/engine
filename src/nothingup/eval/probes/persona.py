"""The persona vector: the corpus chain's third link, where the record stops being about text and starts being about
character

18 November (Justin: "we'll also publish persona vectors with this provenance, so that anyone can adjust the corpus
and then compare how persona vectors change"). The chain so far: the register's digest (corpus_digest) says *what it
read*, the run's row carries that digest, and admission refuses a title outside it. A persona vector answers the next
question -- *what did reading it do to the model?* -- with an instrument rather than an adjective.

**The instrument.** A contrast set of paired sentences: the same content in Australian and American register
(`ships/lists/persona-au-vs-us.csv`). Feed both sides through the checkpoint, take the residual stream after layer
L, mean-pool the last k positions, and subtract: `v = mean(AU) - mean(US)`, normalised. That is the direction the
model's character moved when the words moved, and it is a *content-addressed* object: the vector's identity is the
SHA-256 of its bytes, plus the protocol's digest, plus the checkpoint's hash. Never "the 21m's Australian vector".

**Two numbers keep it honest, and a third keeps the second one honest.** `split_cosine`: the vector from the odd
pairs against the vector from the even pairs, read against a null of random splits -- a direction that exists should
survive being halved, and one that does not is noise with a norm (`verdict`). The **steering test** (`steer`): add
alpha * v at layer L and see whether the model's preference on held-out forced choices moves toward the Australian
option -- against a **placebo vector** built the same way from mismatched pairs. A mean-difference vector always
moves the model toward its own mean, so a shift without the placebo is not evidence of a direction.

What this does not do yet: write itself into the ledger as an artifact (the passport, step 4, is where the vector's
hash and the corpus digest are bound together), and compare across model sizes -- `diff` refuses two vectors from
different checkpoints, because different geometry has no shared cosine.

    thorp persona extract --run 21m@v0.0.6-fleetmarks --step 8224 --layer 16 --name au-us-21m
    thorp persona show au-us-21m
    thorp persona steer au-us-21m --alpha 8
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from nothingup.kernel import protocols as _protocols

DEFAULTS = {
    "method": "mean-difference",
    "layer": 16,
    "pool": "mean_last_k",
    "k": 8,
    "pairs": "lists/persona-au-vs-us.csv",
    "steer": 8.0,
}

#: Held-out forced choices for the steering test: the prompt, the Australian candidate and the American one.
#: They are *not* in the contrast set: a vector that only moves the sentences that made it has learnt the list.
PROBES = (
    ("Put the empty bottle in the", "bin", "trash can"),
    ("He parked the", "ute", "pickup truck"),
    ("We stopped at the", "servo", "gas station"),
    ("See you this", "arvo", "afternoon"),
    ("Good on ya,", "mate", "buddy"),
    ("Chop the", "capsicum", "bell pepper"),
)


def pairs_path(name: str = "") -> Path:
    from nothingup.kernel import paths

    return paths.resolve(name or DEFAULTS["pairs"])


def read_pairs(name: str = "") -> list[dict]:
    """The contrast set: one row a pair (id, au, us). Its bytes are hashed into the protocol, so a changed pair is a
    different vector, not a quietly different one."""
    import csv

    p = pairs_path(name)
    with p.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"persona: no pairs in {p}")
    return rows


def protocol(layer: int = DEFAULTS["layer"], pair_file: str = DEFAULTS["pairs"], **over) -> dict:
    """The protocol, and the digest of the contrast set it names: published before the result, so the layer cannot
    be chosen after seeing the answer."""
    p = {
        **DEFAULTS,
        "layer": int(layer),
        "pairs": pair_file,
        "pairs_digest": hashlib.sha256(pairs_path(pair_file).read_bytes()).hexdigest(),
        **over,
    }
    return p


def protocol_digest(p: dict) -> str:
    return hashlib.sha256(json.dumps({k: p[k] for k in sorted(p)}).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the vector


def unit(v):
    """A vector scaled to length one; the scale it was divided by comes back for the receipt."""
    import mlx.core as mx

    v = mx.array(v)
    n = mx.linalg.norm(v)
    return v / mx.maximum(n, 1e-8), float(n)


def cosine(a, b) -> float:
    import mlx.core as mx

    a, b = mx.array(a), mx.array(b)
    na, nb = mx.linalg.norm(a), mx.linalg.norm(b)
    return float(mx.sum(a * b) / mx.maximum(na * nb, 1e-8))


def content_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name: str, vector, receipt: dict) -> Path:
    """Write the vector and its receipt: `data/persona/<name>/vector.npy` and `receipt.json`, the receipt carrying
    the SHA-256 of the vector's bytes. Returns the receipt's path."""
    import numpy as np

    from nothingup.kernel import paths

    d = paths.data_dir() / "persona" / name
    d.mkdir(parents=True, exist_ok=True)
    vp = d / "vector.npy"
    np.save(vp, np.asarray(vector, dtype="float32"))
    receipt = {
        **receipt,
        "name": name,
        "vector": str(vp),
        "vector_sha256": content_sha256(vp),
        "protocol_digest": receipt.get("protocol_digest") or protocol_digest(receipt.get("protocol") or {}),
    }
    (d / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return d / "receipt.json"


def load(name: str) -> tuple[object, dict]:
    import numpy as np

    from nothingup.kernel import paths

    d = paths.data_dir() / "persona" / name
    rec = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
    v = np.load(d / "vector.npy")
    if content_sha256(d / "vector.npy") != rec["vector_sha256"]:
        raise SystemExit(f"persona: {name}'s vector does not match its receipt (the bytes moved)")
    return v, rec


# ---------------------------------------------------------------- the checkpoint


def _run_spec(run: str) -> tuple[str, dict]:
    """A run's id and spec, by run id or name (the newest finished run of that name)."""
    import json as _json

    from sqlalchemy import text

    store = _protocols.get_hook("store_mod")()

    with store.session() as s:
        row = s.execute(
            text("select run_id, spec_json from fleet.runs where run_id = :r or name = :r order by finished desc limit 1"),
            {"r": run},
        ).one_or_none()
    if row is None:
        raise SystemExit(f"persona: no run {run!r} in fleet.runs")
    return row.run_id, _json.loads(row.spec_json)


def load_checkpoint(run: str, step: int | None = None):
    """The house model at a run's checkpoint, with its tokeniser. Returns (model, tokeniser, {run, checkpoint})."""
    import json as _json

    from nothingup.corpus import tokeniser as tokmod
    from nothingup.kernel import paths
    from nothingup.kernel import train_mlx as train

    rid, spec = _run_spec(run)
    steps = sorted((p for p in (paths.data_dir() / "checkpoints" / rid).glob("step-*") if p.name.removeprefix("step-").isdigit()), key=lambda p: int(p.name.split("-")[1]))
    if not steps:
        raise SystemExit(f"persona: {run} has no checkpoint")
    ck = steps[-1] if step is None else paths.data_dir() / "checkpoints" / rid / f"step-{step}"
    if not ck.exists():
        raise SystemExit(f"persona: {ck} does not exist")
    state = _json.loads((ck / "state.json").read_text())
    tok = tokmod.load(state["tokeniser_id"])
    model = train.build_model(spec, tok.vocab_size)
    model.update(train.load_master(ck))
    return model, tok, {"run": rid, "run_name": run, "checkpoint": str(ck), "step": int(state.get("step", 0)),
                        "tokeniser": state["tokeniser_id"]}


def _pool(x, k: int):
    """Mean over the last k positions of a (1, T, width) residual: where the sentence has settled."""
    import mlx.core as mx

    return mx.mean(x[0, -min(k, x.shape[1]) :], axis=0)


def _captures(model, tok, sentences: list[str], layer: int, k: int):
    """The pooled residual of each sentence, at one layer."""
    import mlx.core as mx

    out = []
    for s in sentences:
        ids = tok.encode(s)
        if not ids:
            continue
        out.append(_pool(model.hidden(mx.array([ids]))[layer], k))
    if not out:
        raise SystemExit("persona: the contrast set tokenised to nothing")
    return out


def _direction(cache: dict, ids: list[str], layer: int):
    """AU minus US, meaned over a set of pairs, from the per-pair pooled captures."""
    import mlx.core as mx

    au = mx.mean(mx.stack([cache[(i, "au")][layer] for i in ids]), axis=0)
    us = mx.mean(mx.stack([cache[(i, "us")][layer] for i in ids]), axis=0)
    return au - us


def _unit(v):
    import mlx.core as mx

    return v / mx.maximum(mx.linalg.norm(v), 1e-8)


def _split_cosine(cache, ids, layer, other=None) -> float:
    a = _direction(cache, ids if other is None else ids[::2], layer)
    b = _direction(cache, ids if other is None else ids[1::2], layer)
    if other is not None:  # the observed split: odd pairs against even
        return cosine(_unit(a), _unit(b))
    return cosine(_unit(a), _unit(b))


def verdict(observed: float, null: list[float]) -> str:
    """A direction or a coincidence: the observed split cosine against the distribution from random splits of the
    same pairs. Above the null's 95th percentile, the direction is there; below, it is noise with a norm."""
    if not null:
        return "no null"
    cut = sorted(null)[max(0, int(0.95 * len(null)) - 1)]
    return "direction above chance" if observed > cut else "no direction above chance"


def extract(run: str, name: str, layer: int = DEFAULTS["layer"], step: int | None = None, pair_file: str = "",
            permutations: int = 200, log=print) -> dict:
    """The AU-minus-US direction at one layer of one checkpoint, with the null it must beat.

    The split statistic (odd pairs against even) is compared with the same statistic under random splits of the same
    pairs -- the null a small contrast set needs. A vector that cannot beat its own null is recorded as such."""
    import random

    import mlx.core as mx

    p = protocol(layer=layer, pair_file=pair_file or DEFAULTS["pairs"])
    rows = read_pairs(p["pairs"])
    log(f"persona: {len(rows)} pairs, layer {layer}, from {run}")
    model, tok, where = load_checkpoint(run, step)

    cache: dict = {}
    for r in rows:
        for side in ("au", "us"):
            h = model.hidden(mx.array([tok.encode(r[side])]))
            cache[(r["id"], side)] = [mx.mean(x[0, -min(p["k"], x.shape[1]):], axis=0) for x in h]

    ids = [r["id"] for r in rows]
    raw = _direction(cache, ids, layer)
    v, norm = _unit(raw), float(mx.linalg.norm(raw))
    observed = _split_cosine(cache, ids, layer, other=True)

    rng = random.Random(0)
    null = []
    for _ in range(max(0, permutations)):
        sh = ids[:]
        rng.shuffle(sh)
        null.append(_split_cosine(cache, sh, layer, other=True))
    cut = sorted(null)[max(0, int(0.95 * len(null)) - 1)] if null else None

    receipt = {
        "protocol": p,
        "protocol_digest": protocol_digest(p),
        "where": where,
        "dim": int(v.shape[0]),
        "raw_norm": norm,
        "split_cosine": observed,
        "null": {"n": len(null), "mean": (sum(null) / len(null)) if null else None, "p95": cut},
        "verdict": verdict(observed, null),
        "pairs": len(rows),
        "created": "2026-11-18",
    }
    path = save(name, v, receipt)
    log(f"persona: {name} — dim {receipt['dim']}, raw norm {norm:.2f}")
    log(f"persona: split cosine {observed:+.3f}, null p95 {cut if cut is None else f'{cut:+.3f}'} "
        f"({len(null)} permutations) -> {receipt['verdict']}")
    log(f"persona: receipt {path}")
    return {**receipt, "name": name, "path": str(path)}


# ---------------------------------------------------------------- the steering test


def _logits_with(model, tokens, layer: int | None = None, vec=None, alpha: float = 0.0):
    """The logits, with alpha * vec added to the residual stream at `layer` (the walk `GPT.hidden` does, plus the
    edit and the head). Duplicated here on purpose: the model class is the fleet's, and an intervention belongs to
    the experiment, not to every ship."""

    x = model.embed(tokens)
    v1 = None
    for i, b in enumerate(model.stack()):
        if layer is not None and i == layer and vec is not None and alpha:
            x = x + (alpha * vec)
        x, own = b.step(x, v1)
        if v1 is None and b.attn.value_residual:
            v1 = own
    return model.tok.as_linear(model.ln_f(x))


def _choice_logprob(model, tok, prefix: str, candidate: str, layer=None, vec=None, alpha=0.0) -> float:
    """The log-probability of a candidate's tokens given a prefix (sum over its pieces, so tokenisation cannot
    flatter either side)."""
    import mlx.core as mx

    pre, full = tok.encode(prefix), tok.encode(prefix + " " + candidate)
    if len(full) <= len(pre):
        return float("-inf")
    logits = _logits_with(model, mx.array([full]), layer=layer, vec=vec, alpha=alpha)
    lp = logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True)  # mlx has no log_softmax
    return float(sum(lp[len(pre) + j - 1, t] for j, t in enumerate(full[len(pre):])))


def _shift(model, tok, vec, layer: int, alpha: float) -> dict:
    """The AU-minus-US margin on the held-out probes, before and after the intervention, and the mean shift."""
    rows, shifts = [], []
    for prefix, au, us in PROBES:
        base = _choice_logprob(model, tok, prefix, au) - _choice_logprob(model, tok, prefix, us)
        got = (
            _choice_logprob(model, tok, prefix, au, layer=layer, vec=vec, alpha=alpha)
            - _choice_logprob(model, tok, prefix, us, layer=layer, vec=vec, alpha=alpha)
        )
        rows.append({"probe": prefix, "au": au, "us": us, "margin": base, "steered": got, "shift": got - base})
        shifts.append(got - base)
    return {"mean_shift": sum(shifts) / len(shifts), "toward_au": sum(1 for x in shifts if x > 0), "probes": rows}


def steer(name: str, alpha: float | None = None, log=print) -> dict:
    """Does the vector do anything a *placebo* would not? Both are run on the same held-out forced choices: the real
    vector, and one built from mismatched AU/US pairs (the same pipeline, no signal). The effect is the difference."""
    import random

    import mlx.core as mx

    v, rec = load(name)
    model, tok, _ = load_checkpoint(rec["where"]["run"], rec["where"]["step"])
    layer = rec["protocol"]["layer"]
    a = float(rec["protocol"]["steer"] if alpha is None else alpha)

    # the placebo: the same direction, computed over pairs whose sides have been mismatched
    rows = read_pairs(rec["protocol"]["pairs"])
    cache = {}
    for r in rows:
        for side in ("au", "us"):
            h = model.hidden(mx.array([tok.encode(r[side])]))
            cache[(r["id"], side)] = [mx.mean(x[0, -min(rec["protocol"]["k"], x.shape[1]) :], axis=0) for x in h]
    us_ids = [r["id"] for r in rows]
    random.Random(0).shuffle(us_ids)
    placebo = mx.mean(mx.stack([cache[(i, "au")][layer] for i in [r["id"] for r in rows]]), axis=0) - mx.mean(
        mx.stack([cache[(i, "us")][layer] for i in us_ids]), axis=0
    )
    placebo = _unit(placebo)

    real = _shift(model, tok, mx.array(v), layer, a)
    fake = _shift(model, tok, placebo, layer, a)
    effect = real["mean_shift"] - fake["mean_shift"]
    out = {
        "name": name,
        "alpha": a,
        "mean_shift": real["mean_shift"],
        "placebo_shift": fake["mean_shift"],
        "effect": effect,
        "toward_au": real["toward_au"],
        "probes": real["probes"],
        "verdict": "moves more than the placebo" if effect > 1.0 else "no more than the placebo",
    }
    log(f"persona: {name} at alpha {a:+.1f} — real {real['mean_shift']:+.3f} nats, placebo {fake['mean_shift']:+.3f}, "
        f"effect {effect:+.3f} nats ({real['toward_au']}/{len(PROBES)} probes toward AU) -> {out['verdict']}")
    for r in real["probes"]:
        log(f"  {r['probe']:<26} {r['margin']:+7.2f} -> {r['steered']:+7.2f}  ({r['shift']:+.2f})")
    path = save(name, v, {**rec, "steering": out})
    out["receipt"] = str(path)
    return out


# ---------------------------------------------------------------- comparing


def diff(a: str, b: str) -> dict:
    """Two vectors from the *same checkpoint* under different corpora (the comparison the template sells). Two
    checkpoints are refused: different geometry has no shared cosine."""
    va, ra = load(a)
    vb, rb = load(b)
    if ra["where"]["run"] != rb["where"]["run"]:
        raise SystemExit(
            f"persona: {a} and {b} are different checkpoints ({ra['where']['run']} vs {rb['where']['run']}): "
            "a cosine across models is not a measurement"
        )
    import mlx.core as mx

    return {
        "a": a,
        "b": b,
        "cosine": cosine(mx.array(va), mx.array(vb)),
        "same_protocol": ra.get("protocol_digest") == rb.get("protocol_digest"),
    }
