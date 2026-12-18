"""A recipe and a seed become a deterministic stream of training batches.

Per pass: the books are concatenated in a seeded shuffle, cut into non-overlapping windows of
context + 1 tokens, and the windows are dealt in a seeded shuffle into batches of
batch_tokens / context windows. A remainder that does not fill a batch is dropped. The stream
can start at any step, which is how a resumed run gets exactly the batches it would have had.
The concatenation is only arithmetic (11 November): each batch's windows are gathered from the books'
memmapped shards when it is asked for (Windows), so a pass never holds the corpus in memory.

A curriculum (`first`, 2026-11-06): in the first pass only, the `first` books come before the rest.
Pass 0 is then two phases: the `first` books, each read `first_repeats` times (every repeat in its
own seeded shuffle), cut into windows dealt in a seeded shuffle; then every other recipe book, as
usual. Later passes are ordinary shuffled passes over the whole recipe. With `first_repeats` 1 a
curriculum run reads exactly the tokens a shuffled run of the same recipe reads, only in another
order; with more, the extra reads come on top.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from nothingup.kernel.protocols import hook_proxy

shards = hook_proxy("shards_mod")


@dataclass
class Batch:
    step: int
    pass_index: int
    tokens: np.ndarray  # (batch, context + 1) int32
    book_index: np.ndarray  # (batch,) index into Stream.book_ids of each window's first token
    stage: int = 0  # the training stage this batch belongs to (Staged), 0 when there are none
    stages: np.ndarray | None = None  # (batch,) per-window stage index for row-level mixing (MixedRows)
    token_starts: np.ndarray | None = None  # (batch,) global token offset per window (MegashardStream + distill_topk)
    assistant_mask: np.ndarray | None = None  # (batch, context + 1) uint8 pre-indexed SFT span mask from v2 sidecar
    media_embeds: np.ndarray | None = None  # optional (N, D) pre-encoded vision/audio embeddings for multimodal splice
    media_mask: np.ndarray | None = None  # optional (batch, context + 1) uint8 sentinel positions for media_embeds

    def family_mix(self, families: list[str]) -> dict[str, float]:
        c = Counter(families[i] for i in self.book_index)
        n = sum(c.values())
        return {k: v / n for k, v in sorted(c.items())}


class Windows:
    """A pass's windows, read from the books' memmaps when asked for (11 November, the audit's item 10).

    Until then a pass concatenated every book into one int32 array, with an int32 owner per token beside
    it: about eight bytes a token held for the whole pass, fourteen at its peak, so the 32 GB Mac's ceiling
    was a corpus of 1.5–2B tokens. Here the books are laid end to end only as numbers: `parts` is one or
    more (order, windows) — the books in the order the pass reads them and how many windows of `width`
    tokens are cut from that run of books (the remainder dropped, as before); a curriculum pass has two,
    numbered on from each other. A window's tokens are gathered from the books its span covers (it may
    cross from one book into the next) and its book is the book of its first token, exactly the windows
    and owners the old concatenation gave (tests/kernel/test_data_stream.py holds the two side by side)."""

    def __init__(self, arrays: list[np.ndarray], parts: list[tuple], width: int):
        self.arrays, self.width = arrays, width
        self._parts = []  # (books in order, where each starts, where each ends) in the run's tokens
        first = [0]
        for order, n in parts:
            order = np.asarray(order, dtype=np.int64)
            lengths = np.array([len(arrays[i]) for i in order], dtype=np.int64)
            ends = np.cumsum(lengths)
            if int(n) * width > int(lengths.sum()):
                raise ValueError(f"{n} windows of {width} need more tokens than the books hold")
            self._parts.append((order, ends - lengths, ends))
            first.append(first[-1] + int(n))
        self._first = np.array(first, dtype=np.int64)
        self.books = _Books(self)

    def __len__(self) -> int:
        return int(self._first[-1])

    @property
    def shape(self) -> tuple[int, int]:
        return len(self), self.width

    def _locate(self, idx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each window's part, the part's book its first token lies in, and where in that part it starts."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        if idx.size and (idx.min() < 0 or idx.max() >= len(self)):
            raise IndexError(f"a window index outside 0..{len(self) - 1}")
        part = np.searchsorted(self._first[1:], idx, side="right")
        start = (idx - self._first[part]) * self.width
        book = np.empty(idx.size, dtype=np.int64)
        for p in np.unique(part):
            here = part == p
            # the first book whose end lies past the token (a book of no tokens is passed over)
            book[here] = np.searchsorted(self._parts[p][2], start[here], side="right")
        return part, book, start

    def owners(self, idx) -> np.ndarray:
        part, book, _ = self._locate(idx)
        out = np.empty(part.size, dtype=np.int32)
        for i, (p, j) in enumerate(zip(part.tolist(), book.tolist(), strict=True)):
            out[i] = self._parts[p][0][j]
        return out

    def __getitem__(self, idx) -> np.ndarray:
        part, book, start = self._locate(idx)
        out = np.empty((part.size, self.width), dtype=np.int32)
        for r, (p, j, s) in enumerate(zip(part.tolist(), book.tolist(), start.tolist(), strict=True)):
            order, starts, ends = self._parts[p]
            filled = 0
            while filled < self.width:  # the window's span, book by book
                a = s + filled - int(starts[j])
                take = min(self.width - filled, int(ends[j] - starts[j]) - a)
                out[r, filled : filled + take] = self.arrays[order[j]][a : a + take]
                filled += take
                j += 1
        return out


class _Books:
    """Windows.owners as an array is read: `window_book[idx]`."""

    def __init__(self, windows: Windows):
        self._w = windows

    def __len__(self) -> int:
        return len(self._w)

    def __getitem__(self, idx) -> np.ndarray:
        return self._w.owners(idx)


def open_files() -> int:
    """How many descriptors this process holds now (Linux /proc/self/fd, macOS /dev/fd); 0 where neither is listed."""
    import os

    for d in ("/proc/self/fd", "/dev/fd"):
        try:
            return len(os.listdir(d))
        except OSError:
            continue
    return 0


def room_for_files(n: int) -> int:
    """Raise this process's soft limit on open files so `n` more can be held, within its hard limit; returns the soft
    limit after. (13 November: a stream memory-maps every book's shard and keeps it open, one descriptor a book; the
    50m's shelf is 25,327 books, and a process started by launchd (the coordinator's voyages) is allowed 256 and a
    Linux box 1,024, so voyage E died at its first batch with "Too many open files". The hard limit is never touched.)"""
    try:
        import resource
    except ImportError:  # not a POSIX system: nothing to raise
        return n
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # the books, what is open already (21 November: the 7m's fourteen stages hold 50,573 shards between them, each
    # stage's stream asked room for its own books only, and the whole passed 65,536 at the first step), and room
    # for everything else the voyage opens
    want = n + open_files() + 1024
    if soft != resource.RLIM_INFINITY and soft < want:
        for target in (max(want, 65536), want):
            if hard != resource.RLIM_INFINITY:
                target = min(target, hard)
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                soft = target
                break
            except (ValueError, OSError):  # past the system's own per-process ceiling: try the bare need
                continue
    return soft


class Stream:
    def __init__(
        self,
        book_ids: list[str],
        tokeniser_id: str,
        seed: int,
        batch_tokens: int,
        context: int,
        passes: int,
        families: dict[str, str] | None = None,
        first: list[str] | None = None,
        first_repeats: int = 1,
    ):
        self.book_ids = sorted(book_ids)
        self.seed = seed
        self.context = context
        self.passes = passes
        self.batch_size = max(1, batch_tokens // context)
        self.families = [(families or {}).get(b, "") for b in self.book_ids]
        # each book is opened when a window reads it, at most shards.OPEN_AT_ONCE at a time (26 November: c22's
        # 161,958 books passed the 122,880 descriptors macOS gives a process)
        room_for_files(min(len(self.book_ids), shards.OPEN_AT_ONCE))
        self.arrays = [shards.lazy(tokeniser_id, b) for b in self.book_ids]
        self.unique_tokens = int(sum(len(a) for a in self.arrays))
        self.windows_per_pass = self.unique_tokens // (context + 1)
        self.steps_per_pass = self.windows_per_pass // self.batch_size
        self.first = sorted(set(first or []))
        missing = [b for b in self.first if b not in self.book_ids]
        if missing:
            raise ValueError(f"curriculum books not in the recipe: {missing}")
        self.first_repeats = int(first_repeats)
        if self.first:
            fi = {self.book_ids.index(b) for b in self.first}
            a_tokens = sum(len(self.arrays[i]) for i in fi) * self.first_repeats
            b_tokens = sum(len(a) for i, a in enumerate(self.arrays) if i not in fi)
            self.phase_windows = (a_tokens // (context + 1), b_tokens // (context + 1))
            pass0_windows = sum(self.phase_windows)
            pass0 = pass0_windows // self.batch_size
        else:
            pass0_windows = self.windows_per_pass
            pass0 = self.steps_per_pass
        self.pass_windows = [pass0_windows] + [self.windows_per_pass] * (passes - 1)
        self.total_windows = sum(self.pass_windows)
        self.pass_steps = [pass0] + [self.steps_per_pass] * (passes - 1)
        self.total_steps = sum(self.pass_steps)
        self.tokens_per_step = self.batch_size * context
        self._pass_cache: tuple[int, Windows, _Books, np.ndarray] | None = None

    def _curriculum_pass(self) -> tuple[Windows, _Books, np.ndarray]:
        rng = np.random.default_rng([self.seed, 0, 1])
        fi = [self.book_ids.index(b) for b in self.first]
        rest = [i for i in range(len(self.book_ids)) if i not in set(fi)]
        a_order = [int(fi[j]) for _ in range(self.first_repeats) for j in rng.permutation(len(fi))]
        b_order = [int(rest[j]) for j in rng.permutation(len(rest))]
        na, nb = self.phase_windows
        laid = Windows(self.arrays, [(a_order, na), (b_order, nb)], self.context + 1)
        deal = np.concatenate([rng.permutation(na), na + rng.permutation(nb)])
        return laid, laid.books, deal

    def _pass(self, p: int) -> tuple[Windows, _Books, np.ndarray]:
        """A pass's windows, the book of each window's first token, and the order they are dealt in. The
        windows and books are read on demand (Windows): only the seeded orders are held, never the corpus."""
        if self._pass_cache and self._pass_cache[0] == p:
            return self._pass_cache[1:]
        if self.first and p == 0:
            windows, window_book, deal = self._curriculum_pass()
            self._pass_cache = (p, windows, window_book, deal)
            return windows, window_book, deal
        rng = np.random.default_rng([self.seed, p])
        order = rng.permutation(len(self.book_ids))
        windows = Windows(self.arrays, [(order, self.windows_per_pass)], self.context + 1)
        deal = rng.permutation(self.windows_per_pass)
        self._pass_cache = (p, windows, windows.books, deal)
        return windows, windows.books, deal

    def reconfigure(self, *, context: int | None = None, batch_tokens: int | None = None, **_extra) -> None:
        """Live stage-boundary window reconfiguration (`2048 -> 4096 -> 8192`) without re-opening book memmaps."""
        unsupported = sorted(k for k, v in _extra.items() if v is not None and v is not False)
        if unsupported:
            from nothingup.kernel.errors import UnsupportedPhaseSetting

            raise UnsupportedPhaseSetting(
                unsupported,
                f"this per-book data path does not implement {', '.join(unsupported)}; "
                "the phase would train without the settings it asks for",
            )
        new_ctx = int(context) if context is not None else self.context
        cur_bt = self.tokens_per_step
        new_bt = int(batch_tokens) if batch_tokens is not None else cur_bt
        if new_ctx == self.context and new_bt == cur_bt:
            return
        self.context = new_ctx
        self.batch_size = max(1, new_bt // new_ctx)
        self.windows_per_pass = self.unique_tokens // (new_ctx + 1)
        self.steps_per_pass = self.windows_per_pass // self.batch_size
        if self.first:
            fi = {self.book_ids.index(b) for b in self.first}
            a_tokens = sum(len(self.arrays[i]) for i in fi) * self.first_repeats
            b_tokens = sum(len(a) for i, a in enumerate(self.arrays) if i not in fi)
            self.phase_windows = (a_tokens // (new_ctx + 1), b_tokens // (new_ctx + 1))
            pass0_windows = sum(self.phase_windows)
            pass0 = pass0_windows // self.batch_size
        else:
            pass0_windows = self.windows_per_pass
            pass0 = self.steps_per_pass
        self.pass_windows = [pass0_windows] + [self.windows_per_pass] * (self.passes - 1)
        self.total_windows = sum(self.pass_windows)
        self.pass_steps = [pass0] + [self.steps_per_pass] * (self.passes - 1)
        self.total_steps = sum(self.pass_steps)
        self.tokens_per_step = self.batch_size * new_ctx
        self._pass_cache = None

    def window(self, k: int) -> tuple[np.ndarray, int, int]:
        """Read the single `k`-th dealt window across this stream's passes: `(tokens (context + 1,), book_idx, pass_index)`."""
        p, local = 0, int(k)
        if self.total_windows > 0 and local >= self.total_windows:
            local %= self.total_windows
        while p < len(self.pass_windows) - 1 and local >= self.pass_windows[p]:
            local -= self.pass_windows[p]
            p += 1
        windows, window_book, deal = self._pass(p)
        idx = deal[local : local + 1]
        return windows[idx][0], int(window_book[idx][0]), p

    def batch(self, step: int) -> Batch:
        p, k = 0, step
        while p < len(self.pass_steps) - 1 and k >= self.pass_steps[p]:
            k -= self.pass_steps[p]
            p += 1
        windows, window_book, deal = self._pass(p)
        idx = deal[k * self.batch_size : (k + 1) * self.batch_size]
        return Batch(step, p, windows[idx], window_book[idx])

    def __iter__(self) -> Iterator[Batch]:
        return self.iter_from(0)

    def iter_from(self, start_step: int) -> Iterator[Batch]:
        for s in range(start_step, self.total_steps):
            yield self.batch(s)


def stream(
    recipe,
    tokeniser_id,
    seed,
    batch_tokens,
    context,
    passes,
    families=None,
    first=None,
    first_repeats=1,
) -> Stream:
    return Stream(
        recipe, tokeniser_id, seed, batch_tokens, context, passes, families, first, first_repeats
    )


class Stretched:
    """The window lengthened for the end of a voyage (12 November, kipling:9; Justin: "yeah 4096 on the 50m"). The field
    trains short and stretches late (NeoBERT: a million steps at 1,024, fifty thousand at 4,096): this reads the base
    stream to step `at` and from there a second stream over the same books at the longer window, with the same tokens
    a step (fewer, longer windows), so the step count, the schedule and the scaffold's fractions mean what they meant.
    The long windows are a fresh draw of the books under their own seed; the base stream's last steps are not read.
    Looks like the stream it wraps to the training loop, and says what it did in `record()`."""

    def __init__(self, base, long: Any, at: int, books: list[str]):
        if long.tokens_per_step != base.tokens_per_step:
            raise ValueError(
                f"the stretch reads {long.tokens_per_step} tokens a step and the voyage {base.tokens_per_step}: "
                "batch_tokens must be a whole number of the long window"
            )
        if not 0 < at < base.total_steps:
            raise ValueError(f"the stretch starts at step {at}, outside the voyage's {base.total_steps} steps")
        if long.total_steps < base.total_steps - at:
            raise ValueError(f"the long windows run to {long.total_steps} steps; the stretch needs {base.total_steps - at}")
        self.base, self.long, self.at = base, long, int(at)
        self.book_ids, self.families = base.book_ids, base.families
        self.tokens_per_step, self.unique_tokens = base.tokens_per_step, base.unique_tokens
        self.passes, self.total_steps = base.passes, base.total_steps
        self.context = long.context
        self.pre_sharded = bool(getattr(base, "pre_sharded", False) and getattr(long, "pre_sharded", False))
        index = {b: i for i, b in enumerate(base.book_ids)}
        self._remap = np.array([index[b] for b in books], dtype=np.int64)
        if hasattr(base, "record"):
            self.record = lambda: [*base.record(), self._record()]
        else:
            self.record = lambda: [self._record()]
        if hasattr(base, "manifest"):  # megashards (27 November): the loop records the pack's manifest from the stream
            self.manifest = base.manifest

    def _record(self) -> dict:
        return {"name": "stretch", "context": self.long.context, "first_step": self.at, "last_step": self.total_steps - 1,
                "tokens": (self.total_steps - self.at) * self.tokens_per_step}  # fmt: skip

    def batch(self, step: int) -> Batch:
        if step < self.at:
            return self.base.batch(step)
        b = self.long.batch(step - self.at)
        stage = self.base.stage_of(step) if hasattr(self.base, "stage_of") else 0
        # token_starts: a megashard window's place in the pack, which offline top-K distillation reads its teacher by
        return Batch(step, b.pass_index, b.tokens, self._remap[b.book_index], stage=stage, token_starts=b.token_starts)

    def iter_from(self, start_step: int):
        for s in range(start_step, self.total_steps):
            yield self.batch(s)


def stretched(base, spec: dict, tokeniser_id: str, recipes: list[list[str]], families) -> object:
    """The voyage's stream, stretched if its spec says so (`model.stretch: {to, at}`: the window `to` from the
    share `at` of the voyage on). The long windows read the recipe the voyage is reading at that step."""
    st = (spec.get("model") or {}).get("stretch") or {}
    if not st.get("to"):
        return base
    m, o = spec["model"], spec["optim"]
    if m.get("positions", "learned") != "rope":
        raise ValueError("a stretch needs rotary positions: a learned table has no rows past the base window")
    if ((o.get("scaffold") or {}).get("probes")):
        raise ValueError("a probing voyage cannot stretch: the long windows read no pinned head's distance")
    to, at = int(st["to"]), int(round(float(st["at"]) * base.total_steps))
    if to <= int(m["context"]):
        raise ValueError(f"the stretch is to {to} pieces, not past the base window of {m['context']}")
    if hasattr(base, "pack_dir") or hasattr(base, "remote_store"):
        return Stretched(base, _long_megashards(base, spec, to, at), at, list(base.book_ids))
    i = base.stage_of(at) if hasattr(base, "stage_of") else 0
    if hasattr(base, "streams") and (hasattr(base.streams[i], "pack_dir") or hasattr(base.streams[i], "remote_store")):
        st_i = base.streams[i]
        return Stretched(base, _long_megashards(st_i, spec, to, at, need_steps=base.total_steps - at), at, list(st_i.book_ids))
    books = recipes[i]
    long = Stream(books, tokeniser_id, int(spec["seed"]) * 7919 + 4096, o["batch_tokens"], to, 1, families)
    return Stretched(base, long, at, sorted(books))


def _long_megashards(base, spec: dict, to: int, at: int, *, need_steps: int | None = None):
    """The long windows of a megashard voyage (local `MegashardStream` or remote `RollingMegashardStream`):
    a second stream over the same pack at window `to`, under the stretch's own seed, for the same rank/world_size,
    without ever falling back to per-book `.npy` files."""
    from nothingup.kernel.megashards import MegashardStream, RollingMegashardStream

    o = spec["optim"]
    stretch_seed = int(spec["seed"]) * 7919 + 4096

    def make(passes: int):
        if hasattr(base, "remote_store"):
            return RollingMegashardStream(
                base.remote_store,
                base.remote_prefix,
                base.cache_dir,
                stretch_seed,
                o["batch_tokens"],
                to,
                passes,
                super_block_shards=base.super_block_shards,
                rank=base.rank,
                world_size=base.world_size,
                barrier_fn=base._barrier,
            )
        return MegashardStream(
            base.pack_dir, stretch_seed, o["batch_tokens"], to, passes, rank=base.rank, world_size=base.world_size
        )

    long = make(1)
    need = int(need_steps) if need_steps is not None else (base.total_steps - at)
    if long.steps_per_pass and long.total_steps < need:
        long = make(-(-need // long.steps_per_pass))
    return long


class Staged:
    """Training stages (2026-11-07, Justin): a run reads named stages in order, each its own shelf
    and passes (its own Stream, seeded from the run's seed and the stage's place), under one
    learning-rate schedule. Looks like a Stream to the training loop: book_ids and families are the
    union of the stages' shelves, and each batch carries its stage."""

    def __init__(self, stages: list[dict], streams: list[Stream]):
        self.stages = stages
        self.streams = streams
        self.pre_sharded = bool(streams) and all(getattr(st, "pre_sharded", False) for st in streams)
        self.book_ids = sorted({b for st in streams for b in st.book_ids})
        index = {b: i for i, b in enumerate(self.book_ids)}
        fam = {}
        for st in streams:
            fam.update(zip(st.book_ids, st.families, strict=True))
        self.families = [fam.get(b, "") for b in self.book_ids]
        self._remap = [np.array([index[b] for b in st.book_ids], dtype=np.int64) for st in streams]
        self.tokens_per_step = streams[0].tokens_per_step
        self.unique_tokens = sum(st.unique_tokens for st in streams)
        self.passes = sum(st.passes for st in streams)
        self.bounds = []  # (first step, last step + 1) of each stage
        at = 0
        for st in streams:
            self.bounds.append((at, at + st.total_steps))
            at += st.total_steps
        self.total_steps = at

    def stage_of(self, step: int) -> int:
        return next(i for i, (a, b) in enumerate(self.bounds) if a <= step < b)

    def batch(self, step: int) -> Batch:
        i = self.stage_of(step)
        b = self.streams[i].batch(step - self.bounds[i][0])
        return Batch(step, b.pass_index, b.tokens, self._remap[i][b.book_index], stage=i)

    def iter_from(self, start_step: int):
        for s in range(start_step, self.total_steps):
            yield self.batch(s)

    def record(self) -> list[dict]:
        return [
            {
                "index": i,
                "name": st.get("name", f"stage {i + 1}"),
                "recipe": st.get("recipe"),
                "passes": st.get("passes"),
                "first_step": a,
                "last_step": b - 1,
                "tokens": (b - a) * self.tokens_per_step,
            }
            for i, (st, (a, b)) in enumerate(zip(self.stages, self.bounds, strict=True))
        ]


class Mixed(Staged):
    """The stages read together, not in turn (20 November): each stage keeps its own shelf and passes, and its
    batches are spread evenly through the voyage, so a mix of sources reads at the shares its passes give. A spec
    asks for it with `data.mix: true` beside `data.stages`. Training stages in order taught the field's lesson the
    hard way (19 November): what a leg learns last wins, so a pretraining mix laid out in stages would end on
    whichever source came last.

    Step s goes to the stage whose next batch is due soonest: stage i's k-th batch is due at (k + 0.5) / n_i of the
    voyage. The order is fixed by the stages' sizes alone, so a resumed voyage reads the same batches."""

    def __init__(self, stages: list[dict], streams: list[Stream]):
        super().__init__(stages, streams)
        sizes = [st.total_steps for st in streams]
        due = np.concatenate([(np.arange(k) + 0.5) / k for k in sizes if k]) if any(sizes) else np.zeros(0)
        who = np.concatenate([np.full(k, i, dtype=np.int32) for i, k in enumerate(sizes) if k]) if any(sizes) else np.zeros(0, np.int32)
        local = np.concatenate([np.arange(k, dtype=np.int64) for k in sizes if k]) if any(sizes) else np.zeros(0, np.int64)
        order = np.argsort(due, kind="stable")
        self._who, self._local = who[order], local[order]

    def stage_of(self, step: int) -> int:
        return int(self._who[step])

    def batch(self, step: int) -> Batch:
        i = int(self._who[step])
        b = self.streams[i].batch(int(self._local[step]))
        return Batch(step, b.pass_index, b.tokens, self._remap[i][b.book_index], stage=i)

    def record(self) -> list[dict]:
        out = []
        for i, st in enumerate(self.stages):
            steps = np.nonzero(self._who == i)[0]
            out.append({
                "index": i,
                "name": st.get("name", f"stage {i + 1}"),
                "recipe": st.get("recipe"),
                "passes": st.get("passes"),
                "first_step": int(steps[0]) if len(steps) else None,
                "last_step": int(steps[-1]) if len(steps) else None,
                "tokens": int(len(steps)) * self.tokens_per_step,
                "share": round(len(steps) / max(1, self.total_steps), 4),
                "mixed": True,
            })  # fmt: skip
        return out


class MixedRows(Staged):
    """Stateless O(1)-RAM row-level stage mixing (`data.mix: "rows"`, Stage B.3).

    Schedules individual windows across `K` stages by the exact due-time rule: stage `i`'s `k`-th window
    is due at `(k + 0.5) / n_i` of the voyage (ties broken by ascending stage index `i`, matching
    `np.argsort(due, kind="stable")` bit-for-bit). Uses O(K) closed-form quota binary search
    (`_locate_window(global_idx) -> (stage_i, local_idx)`) so host RAM stays < 1 MB even at 300B+ tokens.
    """

    def __init__(self, stages: list[dict], streams: list[Stream]):
        super().__init__(stages, streams)
        self.batch_size = streams[0].batch_size
        self.context = streams[0].context
        self._sizes: list[int] = [int(st.total_windows) for st in streams]
        self._active_stages: list[tuple[int, int]] = [(i, n) for i, n in enumerate(self._sizes) if n > 0]
        total_w = sum(self._sizes)
        self.total_steps = total_w // self.batch_size
        self._used_windows = self.total_steps * self.batch_size

    def _count_lt(self, num: int, den: int) -> int:
        """Exact count of windows across all stages with `(2*k + 1) / (2*n_i) < num / den`."""
        # (2*k + 1) * den < 2 * n_i * num  <=>  2*k*den < 2*n_i*num - den
        # Largest non-negative integer k satisfying this is floor((2*n_i*num - den - 1) / (2*den)), so count = k + 1.
        tot = 0
        two_den = 2 * den
        for _, n in self._active_stages:
            rhs = 2 * n * num - den - 1
            if rhs >= 0:
                c = rhs // two_den + 1
                tot += n if c > n else c
        return tot

    def _count_le(self, num: int, den: int) -> int:
        """Exact count of windows across all stages with `(2*k + 1) / (2*n_i) <= num / den`."""
        tot = 0
        two_den = 2 * den
        for _, n in self._active_stages:
            rhs = 2 * n * num - den
            if rhs >= 0:
                c = rhs // two_den + 1
                tot += n if c > n else c
        return tot

    def _locate_window(self, global_idx: int) -> tuple[int, int]:
        """Map global window index `g` -> `(stage_i, local_idx)` in O(K log N) time and O(K) memory."""
        if not self._active_stages:
            return 0, 0
        # Binary search on t in [0, 1] using float64 midpoint to bracket the exact candidate window per stage
        lo, hi = 0.0, 1.0
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            # Count windows with (k + 0.5) / n <= mid
            cnt = 0
            for _, n in self._active_stages:
                v = mid * n - 0.5
                if v >= 0.0:
                    c = int(v) + 1
                    cnt += n if c > n else c
            if cnt <= global_idx:
                lo = mid
            else:
                hi = mid

        # Gather exact candidate windows around `lo` from every active stage and find the exact due time
        # For each stage i, the first window with (k + 0.5)/n >= lo is around floor(lo * n - 0.5).
        cands: list[tuple[int, int, int, int]] = []  # (num, den, stage_i, k) where due = num / den = (2k+1)/(2n)
        for i, n in self._active_stages:
            k0 = max(0, min(n - 1, int(lo * n - 0.5)))
            for k in (k0 - 1, k0, k0 + 1):
                if 0 <= k < n:
                    cands.append((2 * k + 1, 2 * n, i, k))

        # Sort candidates by exact rational due time (num1 * den2 < num2 * den1), tie-breaking by stage_i
        from functools import cmp_to_key

        def _cmp(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
            diff = a[0] * b[1] - b[0] * a[1]
            if diff != 0:
                return -1 if diff < 0 else 1
            return -1 if a[2] < b[2] else (1 if a[2] > b[2] else 0)

        cands.sort(key=cmp_to_key(_cmp))
        for num, den, _i, _k in cands:
            lt = self._count_lt(num, den)
            le = self._count_le(num, den)
            if lt <= global_idx < le:
                # Among all stages tied at exact rational num/den, pick the (global_idx - lt)-th in ascending stage order
                rem = global_idx - lt
                for j, nj in self._active_stages:
                    # Does stage j have a window at exact due time num/den?
                    # (2*kj + 1) * den == 2 * nj * num  =>  2*nj*num must be divisible by den, and quotient must be odd
                    prod = 2 * nj * num
                    if prod % den == 0:
                        q = prod // den
                        if q & 1:
                            kj = (q - 1) // 2
                            if 0 <= kj < nj:
                                if rem == 0:
                                    return j, kj
                                rem -= 1
        # Fallback (unreachable for valid global_idx)
        return cands[-1][2], cands[-1][3]

    def stage_of(self, step: int) -> int:
        base = int(step) * self.batch_size
        if base >= self._used_windows:
            return 0
        i, _ = self._locate_window(base)
        return i

    def batch(self, step: int) -> Batch:
        base = int(step) * self.batch_size
        end = min(base + self.batch_size, self._used_windows)
        n = max(0, end - base)
        who = np.empty(n, dtype=np.int32)
        toks = np.empty((n, self.context + 1), dtype=np.int32)
        books = np.empty(n, dtype=np.int32)
        pass_idx = 0
        for r in range(n):
            i, k = self._locate_window(base + r)
            who[r] = i
            w_toks, w_book, p = self.streams[i].window(k)
            toks[r] = w_toks
            books[r] = int(self._remap[i][w_book])
            if r == 0:
                pass_idx = p
        stage_scalar = int(Counter(who.tolist()).most_common(1)[0][0]) if n else 0
        return Batch(step, pass_idx, toks, books, stage=stage_scalar, stages=who)

    def reconfigure(
        self,
        *,
        context: int | None = None,
        batch_tokens: int | None = None,
        weights: dict[str, float] | None = None,
        **_extra,
    ) -> None:
        """Live stage-boundary context (`2k -> 4k -> 8k`) and wing/stage weight reconfiguration on `MixedRows`."""
        unsupported = sorted(k for k, v in _extra.items() if v is not None and v is not False)
        if unsupported:
            from nothingup.kernel.errors import UnsupportedPhaseSetting

            raise UnsupportedPhaseSetting(
                unsupported,
                f"the row-mixed data path does not implement {', '.join(unsupported)}; "
                "the phase would train without the settings it asks for",
            )
        new_ctx = int(context) if context is not None else self.context
        new_bt = int(batch_tokens) if batch_tokens is not None else self.tokens_per_step
        ctx_or_bt_changed = new_ctx != self.context or new_bt != self.tokens_per_step
        if ctx_or_bt_changed:
            for st in self.streams:
                st.reconfigure(context=new_ctx, batch_tokens=new_bt)
            self.context = new_ctx
            self.batch_size = self.streams[0].batch_size
            self.tokens_per_step = self.streams[0].tokens_per_step

        natural_sizes = [int(st.total_windows) for st in self.streams]
        total_w = sum(natural_sizes)
        if weights and total_w > 0:
            # Match each stage to `weights` by exact stage `name`, `wing` field, or `<wing>_*` prefix
            stage_groups: list[str | None] = []
            for st_meta in self.stages:
                sname = str(st_meta.get("name") or "")
                swing = str(st_meta.get("wing") or "")
                if sname in weights:
                    stage_groups.append(sname)
                elif swing and swing in weights:
                    stage_groups.append(swing)
                else:
                    prefix = sname.split("_", 1)[0]
                    stage_groups.append(prefix if prefix in weights else None)
            if any(g is not None for g in stage_groups):
                group_nat: dict[str, int] = {}
                for g, nat in zip(stage_groups, natural_sizes, strict=True):
                    if g is not None:
                        group_nat[g] = group_nat.get(g, 0) + nat
                active_w_sum = sum(float(weights[g]) for g in group_nat if float(weights[g]) > 0)
                if active_w_sum > 0:
                    scaled: list[int] = []
                    for g, nat in zip(stage_groups, natural_sizes, strict=True):
                        if g is not None and group_nat.get(g, 0) > 0 and float(weights.get(g, 0.0)) > 0:
                            share = (float(weights[g]) / active_w_sum) * (nat / group_nat[g])
                            scaled.append(max(1, int(round(total_w * share))) if nat > 0 else 0)
                        else:
                            scaled.append(0)
                    # Adjust largest bucket so sum(scaled) == total_w (keeps step/window indexing invariant)
                    if any(scaled):
                        top_i = max(range(len(scaled)), key=lambda idx: scaled[idx])
                        scaled[top_i] = max(1, scaled[top_i] + (total_w - sum(scaled)))
                        natural_sizes = scaled

        self._sizes = natural_sizes
        self._active_stages = [(i, n) for i, n in enumerate(self._sizes) if n > 0]
        self.total_steps = sum(self._sizes) // self.batch_size
        self._used_windows = self.total_steps * self.batch_size

    def record(self) -> list[dict]:
        out = []
        total_w = max(1, self._used_windows)
        for i, st in enumerate(self.stages):
            n = self._sizes[i]
            if n > 0 and self._used_windows > 0:
                # Count how many windows of stage i fall within [0, _used_windows)
                # Using exact last included window: find first and last step analytically
                first_pos = self._count_lt(1, 2 * n)
                # Count earlier stages tied at 1/(2n)
                for j, nj in self._active_stages:
                    if j >= i:
                        break
                    if (2 * nj) % (2 * n) == 0 and ((2 * nj) // (2 * n)) & 1:
                        first_pos += 1
                # Count included windows <= _used_windows
                # Fast binary search on local k in [0, n)
                lo_k, hi_k = 0, n
                while lo_k < hi_k:
                    mid_k = (lo_k + hi_k) // 2
                    num, den = 2 * mid_k + 1, 2 * n
                    pos = self._count_lt(num, den)
                    for j, nj in self._active_stages:
                        if j >= i:
                            break
                        prod = 2 * nj * num
                        if prod % den == 0 and ((prod // den) & 1):
                            kj = (prod // den - 1) // 2
                            if 0 <= kj < nj:
                                pos += 1
                    if pos < self._used_windows:
                        lo_k = mid_k + 1
                    else:
                        hi_k = mid_k
                nw = lo_k
                if nw > 0:
                    last_num, last_den = 2 * (nw - 1) + 1, 2 * n
                    last_pos = self._count_lt(last_num, last_den)
                    for j, nj in self._active_stages:
                        if j >= i:
                            break
                        prod = 2 * nj * last_num
                        if prod % last_den == 0 and ((prod // last_den) & 1):
                            kj = (prod // last_den - 1) // 2
                            if 0 <= kj < nj:
                                last_pos += 1
                    first_step = first_pos // self.batch_size
                    last_step = last_pos // self.batch_size
                else:
                    first_step, last_step = None, None
            else:
                nw, first_step, last_step = 0, None, None
            out.append(
                {
                    "index": i,
                    "name": st.get("name", f"stage {i + 1}"),
                    "recipe": st.get("recipe"),
                    "passes": st.get("passes"),
                    "windows": nw,
                    "first_step": first_step,
                    "last_step": last_step,
                    "tokens": nw * self.context,
                    "share": round(nw / total_w, 4),
                    "mixed": "rows",
                }
            )
        return out


def staged(data_spec: dict, stages: list[dict], streams: list[Stream]) -> Staged:
    """The stages in turn (`Staged`), batch-mixed (`mix: true` -> `Mixed`), or row-mixed (`mix: "rows"` -> `MixedRows`)."""
    mix = data_spec.get("mix")
    if mix == "rows":
        return MixedRows(stages, streams)
    return (Mixed if mix else Staged)(stages, streams)
