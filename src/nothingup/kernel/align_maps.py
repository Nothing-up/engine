"""Falcon's attention on the 300k's pieces: the cached targets of attention alignment, adaptive head matching and circuit
distillation (14 November 2026; Justin: "can you add a bunch more journeys for the 300k testing attention alignment,
adaptive head matching and circuit distillation. Where we need a bigger model, use the TII Falcon mini 90m").

A 300k cannot read Falcon's attention directly: Falcon reads 32,768 pieces and the 300k 2,048, so the same text is cut
differently and the two maps sit on different pieces. This builds, once and offline, the targets a 300k's heads are pulled
towards, on the 300k's own pieces:

1. windows of the 300k's own reading (its recipe's books, cleaned as it reads them, cut into its own pieces);
2. the same text read by Falcon-H1-Tiny-90M (thorp/wiring.Opened, on the CPU, so a voyage at sea keeps the GPU);
3. each chosen Falcon head's attention projected onto the 300k's pieces by character: the 300k's piece i asks with the last
   Falcon token that has ended by the end of piece i (so it never sees a character after its own), and the attention that
   token pays each earlier Falcon token is shared among the 300k's pieces that token's characters fall in, by how many of
   them each holds. The start mark Falcon is given is not text, so what it draws (the heads' resting place) is dropped and
   the row renormalised. A row with nothing left has no target.
4. each row kept as its top `k` (renormalised): the heads chosen are the sharp ones, and k = 8 holds nearly all of a row.

What is kept, under data/align/<name>/: `tokens.npy` (windows x length, the 300k's pieces), and for each target `<key>.idx.npy`
(windows x length x k, int16: which earlier piece) and `<key>.w.npy` (float16: how much), and `meta.json`. A target is a
Falcon head ("6.7": layer 6, head 7) or a group's mean ("L23:g0": layer 23, heads 0 to 3, the MiniLM-style layer target
for a student that has fewer heads than the teacher).

    python -m thorp.align_maps build ships/specs/fitouts/300k@v0.0.6-wide.yaml --name falcon90m-base@300k-wide-v1
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from nothingup.kernel import paths
from nothingup.kernel.errors import NotFound

TEACHER = "tiiuae/Falcon-H1-Tiny-90M-Base"
GROUP_LAYERS = (7, 15, 23)  # the depths a 3-layer student's layers stand in for (a third, two thirds, the top)


def root() -> Path:
    return paths.data_dir() / "align"


def store_dir(name: str) -> Path:
    return root() / name


# ---------------------------------------------------------------------------------------------------- the 300k's side


def piece_spans(tok, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """The text a window of the 300k's pieces spells, and each piece's characters [start, end) in it. Newline is a piece
    of its own; within a line, a piece's span is how far decoding the line up to it reaches, so byte pieces (a character
    spelt in several) are counted where their character appears."""
    nl = tok.newline_id
    text, spans = [], []
    pos = 0
    line: list[int] = []

    def flush():
        nonlocal pos
        prev = 0
        for k in range(len(line)):
            n = len(tok.decode(line[: k + 1]))
            spans.append((pos + prev, pos + n))
            prev = max(prev, n)
        s = tok.decode(line) if line else ""
        text.append(s)
        pos += len(s)

    for t in ids:
        if t == nl:
            flush()
            line = []
            spans.append((pos, pos + 1))
            text.append("\n")
            pos += 1
        else:
            line.append(t)
    flush()
    return "".join(text), spans


def windows(tok, books: list[str], n: int, length: int, seed: int = 0) -> list[list[int]]:
    """`n` windows of `length` of the 300k's pieces, each from a random place in a random book of its reading."""
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        text = tok.text(rng.choice(books))
        span = length * 6
        if len(text) < span:
            continue
        a = rng.randrange(0, len(text) - span)
        a = text.find(" ", a) + 1 or a  # start on a word
        ids = tok.encode(text[a : a + span])
        if len(ids) >= length:
            out.append(ids[:length])
    if len(out) < n:
        raise ValueError(f"only {len(out)} windows of {length} pieces in the reading")
    return out


# ------------------------------------------------------------------------------------------------- the projection


def overlap(t_spans: list[tuple[int, int]], s_spans: list[tuple[int, int]]) -> np.ndarray:
    """(teacher tokens, student pieces): the share of each teacher token's characters that falls in each student piece."""
    share = np.zeros((len(t_spans), len(s_spans)), dtype=np.float64)
    starts = np.array([s for s, _ in s_spans])
    ends = np.array([e for _, e in s_spans])
    for t, (a, b) in enumerate(t_spans):
        if b <= a:
            continue
        lo = np.maximum(starts, a)
        hi = np.minimum(ends, b)
        ov = np.clip(hi - lo, 0, None)
        if ov.sum():
            share[t] = ov / (b - a)
    return share


def asking_token(t_spans: list[tuple[int, int]], s_spans: list[tuple[int, int]]) -> np.ndarray:
    """For each student piece, the last teacher token that has ended by the piece's end (-1 if none): the teacher's
    position that has read exactly what the student piece has, or less, never more."""
    ends = np.array([b if b > a else -1 for a, b in t_spans])
    q = np.full(len(s_spans), -1, dtype=np.int64)
    for i, (_, e) in enumerate(s_spans):
        ok = np.nonzero((ends >= 0) & (ends <= e))[0]
        if ok.size:
            q[i] = ok.max()
    return q


def project(A: np.ndarray, share: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A teacher head's attention (teacher x teacher) as the student's (student x student): row i is the attention the
    asking token q[i] pays, shared out by share, renormalised; zero where there is no asking token or nothing left."""
    S = np.zeros((len(q), share.shape[1]), dtype=np.float64)
    ok = q >= 0
    S[ok] = A[q[ok]] @ share
    tot = S.sum(axis=1, keepdims=True)
    return np.where(tot > 0, S / np.maximum(tot, 1e-12), 0.0)


def top_k(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's k largest entries, renormalised: (idx int16, w float16)."""
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, axis=1)
    tot = w.sum(axis=1, keepdims=True)
    w = np.where(tot > 0, w / np.maximum(tot, 1e-12), 0.0)
    return idx.astype(np.int16), w.astype(np.float16)


# ---------------------------------------------------------------------------------------------------- the build


def targets_for(reading: dict) -> dict[str, list[str]]:
    """The targets worth keeping, from Falcon's own wiring reading (s4 wiring-<model>): every head with a kind or a role
    (the pool adaptive matching chooses from, and the circuit's heads), and the MiniLM-style layer groups."""
    named = [h["id"] for h in reading["heads"] if h.get("kind") or h.get("role")]
    H = int(reading["heads_n"])
    groups = {f"L{L}:g{g}": [f"{L}.{h}" for h in range(g * H // 2, (g + 1) * H // 2)] for L in GROUP_LAYERS for g in (0, 1)}
    return {**{h: [h] for h in named}, **groups}


def build(spec_path: str, name: str, n: int = 256, length: int = 512, k: int = 8, teacher: str = TEACHER,
          seed: int = 0, log=print) -> dict:
    import torch

    from nothingup.kernel import protocols
    from nothingup.kernel import train_mlx as train

    wiring = protocols.require_hook("wiring_mod")()
    readings = protocols.require_hook("readings_mod")()

    t0 = time.time()
    spec = train.load_spec(spec_path)
    prep = train.prepare(spec, log=lambda *_: None)
    tok = prep.tokeniser
    assert tok is not None
    reading = readings.get(wiring.model_key(teacher))
    if not reading:
        raise LookupError(f"{teacher} has no wiring reading: python -m nothingup.app.wiring {teacher}")
    want = targets_for(reading)
    heads = sorted({h for hs in want.values() for h in hs}, key=lambda s: tuple(int(x) for x in s.split(".")))
    layers = sorted({int(h.split(".")[0]) for h in heads})
    log(f"{len(want)} targets ({len(heads)} Falcon heads in {len(layers)} layers) on {n} windows of {length} pieces")

    from transformers import AutoTokenizer

    op, _ = wiring.opened(teacher, "cpu")
    ttok = AutoTokenizer.from_pretrained(teacher)
    wins = windows(tok, list(prep.recipe), n, length, seed)
    out = store_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    tokens = np.array(wins, dtype=np.int32)
    idx = {key: np.zeros((n, length, k), dtype=np.int16) for key in want}
    wts = {key: np.zeros((n, length, k), dtype=np.float16) for key in want}
    covered = []
    with torch.no_grad():
        for wi, ids in enumerate(wins):
            text, s_spans = piece_spans(tok, ids)
            enc = ttok(text, add_special_tokens=False, return_offsets_mapping=True)
            bos = ttok.bos_token_id if ttok.bos_token_id is not None else op.model.config.bos_token_id  # the base's tokenizer names none
            t_ids = [bos] + list(enc.input_ids)
            t_spans = [(0, 0)] + [tuple(o) for o in enc.offset_mapping]
            op.run(torch.tensor([t_ids]))
            share = overlap(t_spans, s_spans)
            q = asking_token(t_spans, s_spans)
            pats = {L: wiring.patterns(op, L)[0].float().numpy() for L in layers}  # (H, T, T)
            S = {h: project(pats[int(h.split(".")[0])][int(h.split(".")[1])], share, q) for h in heads}
            for key, hs in want.items():
                M = np.mean([S[h] for h in hs], axis=0) if len(hs) > 1 else S[hs[0]]
                idx[key][wi], wts[key][wi] = top_k(M, k)
            covered.append(float((q >= 0).mean()))
            if (wi + 1) % 32 == 0:
                log(f"  {wi + 1}/{n} windows, {time.time() - t0:.0f}s")
    np.save(out / "tokens.npy", tokens)
    for key in want:
        np.save(out / f"{key}.idx.npy", idx[key])
        np.save(out / f"{key}.w.npy", wts[key])
    meta = {
        "name": name, "teacher": teacher, "spec": spec.get("name"), "tokeniser": tok.id, "windows": n, "length": length,
        "k": k, "seed": seed, "targets": want, "rows_with_a_target": round(float(np.mean(covered)), 4),
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0),
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    log(f"kept {len(want)} targets in {out} ({time.time() - t0:.0f}s)")
    return meta


# ---------------------------------------------------------------------------------------------------- the reading side


class Maps:
    """A built store, opened for training: the windows and the targets, memory-mapped."""

    def __init__(self, name: str):
        d = store_dir(name)
        if not (d / "meta.json").exists():
            raise LookupError(f"no alignment targets named {name!r} in {root()}: python -m nothingup.kernel.align_maps build ...")
        self.meta = json.loads((d / "meta.json").read_text())
        self.tokens = np.load(d / "tokens.npy", mmap_mode="r")
        self._d = d
        self._cache: dict[str, tuple] = {}

    @property
    def keys(self) -> list[str]:
        return list(self.meta["targets"])

    def target(self, key: str) -> tuple:
        if key not in self.meta["targets"]:
            raise NotFound(f"{key!r} is not among the targets of {self.meta['name']}")
        if key not in self._cache:
            self._cache[key] = (np.load(self._d / f"{key}.idx.npy", mmap_mode="r"), np.load(self._d / f"{key}.w.npy", mmap_mode="r"))
        return self._cache[key]

    def batch(self, rows: np.ndarray, keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The windows `rows`, and for each key its targets: tokens (B, T), idx (B, P, T, k) int32, w (B, P, T, k)."""
        t = np.asarray(self.tokens[rows])
        idx = np.stack([np.asarray(self.target(key)[0][rows]) for key in keys], axis=1).astype(np.int32)
        w = np.stack([np.asarray(self.target(key)[1][rows]) for key in keys], axis=1).astype(np.float32)
        return t, idx, w


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build", help="read Falcon on a spec's text and keep its heads' attention on the spec's pieces")
    b.add_argument("spec")
    b.add_argument("--name", required=True)
    b.add_argument("--windows", type=int, default=256)
    b.add_argument("--length", type=int, default=512)
    b.add_argument("--k", type=int, default=8)
    b.add_argument("--teacher", default=TEACHER)
    a = ap.parse_args(argv)
    if a.what == "build":
        print(json.dumps(build(a.spec, a.name, a.windows, a.length, a.k, a.teacher), indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
