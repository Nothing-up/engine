"""Reasoning as search: tasks generated and verified, never read (15 November 2026).

Justin, 15 November: "I love reasoning as search for the 1m and to include it in the charter while we work on 0.1 and
it should be one of the 1m and 9m goals".

Why generated: the fleet reads pre-1930 English, and pre-1930 print holds the *premises* of reasoning and almost none of
its *traces* (ships/plans/corpus-ceiling.md, "Raising the ceiling: volume is the wrong lever"). A search task carries its
own answer, so the period rule does not govern it and no fetch can unblock it: it is the one reasoning mark on the ladder
bounded by neither the corpus ceiling nor a governance decision.

Three families, each a four-way question answered by scoring the options' own text (thorp/evaluators/search.py), the same
zero-shot continuation read as AI2 ARC:

- ``sudoku``: a 4x4 Latin square with one cell blank; the digit that completes its row, column and 2x2 block.
- ``maze``: a small grid; the number of steps in the shortest path from S to E.
- ``arc``: a 3x3 grid, its quarter-turn, and the grid after one more quarter-turn; which of four grids comes next.

Everything is deterministic from a seed, so the same (family, seed, n) is the same tasks on the Mac and on a hired box and
two seeds differ by the model and nothing else. Every item carries the data it was built from in ``meta``, and
``verify`` re-derives the answer from that data: an option that is not the answer by the family's own rule never enters a
reading (checked in tests/eval/test_search_tasks.py, and again by the evaluator before it scores).

Nothing here knows a model. Items are shaped as ``thorp.arc_ai2.score_questions`` reads them -- ``id``, ``config``,
``part``, ``question``, ``options``, ``answer`` -- so the search reading and the ARC reading are scored by one piece of
code.
"""

from __future__ import annotations

import random
from collections import deque

from nothingup.kernel.errors import NotFound

FAMILIES = ("sudoku", "maze", "arc")
OPTIONS = 4  # every family is four-way, so chance is a quarter and two families are read alike
PART = "test"
# The split rule. A training shelf takes the pool from 0 and a reading takes it from READ_OFFSET up, so a voyage can
# never be read on a task it read (16 November: the first draft of the corpus used the same seed as the evaluator, which
# would have leaked every item). A shelf larger than READ_OFFSET items a family would break it, and generate() refuses
# rather than overlap.
#
# 1,200 is set by the smallest family, measured: sudoku can make 1,536 distinct tasks from a seed (only 288 four-by-four
# grids, sixteen blanks each, and the symmetries that keep the 2x2 blocks), maze 123,803 and arc 18,251. The offset leaves
# room for a shelf of 1,200 and a reading of 40 in every family.
READ_OFFSET = 1200


# ---------------------------------------------------------------- sudoku


def _sudoku_solved(rng: random.Random) -> list[list[int]]:
    """A valid 4x4 Latin square, shuffled without breaking it: digit renaming, and rows/columns permuted inside their
    bands and stacks (so every 2x2 block is still a permutation of the four digits)."""
    digits = list(range(1, 5))
    rng.shuffle(digits)
    base = [[digits[(r * 2 + r // 2 + c) % 4] for c in range(4)] for r in range(4)]
    bands = [[0, 1], [2, 3]]
    rng.shuffle(bands)
    rows: list[int] = []
    for band in bands:
        inner = list(band)
        rng.shuffle(inner)
        rows.extend(inner)
    stacks = [[0, 1], [2, 3]]
    rng.shuffle(stacks)
    cols: list[int] = []
    for stack in stacks:
        inner = list(stack)
        rng.shuffle(inner)
        cols.extend(inner)
    return [[base[r][c] for c in cols] for r in rows]


def _sudoku(rng: random.Random, i: int) -> dict:
    grid = _sudoku_solved(rng)
    r, c = rng.randrange(4), rng.randrange(4)
    truth = grid[r][c]
    shown = [row[:] for row in grid]
    shown[r][c] = 0  # 0 is the blank; the digits are 1 to 4
    lines = "\n".join(" ".join(str(v) if v else "." for v in row) for row in shown)
    options = [1, 2, 3, 4]
    rng.shuffle(options)
    return {
        "id": f"sudoku-{i}",
        "config": "sudoku",
        "part": PART,
        "question": f"Fill the blank so every row, column and square holds 1 to 4 once:\n{lines}\nThe blank is:",
        "options": [str(v) for v in options],
        "answer": options.index(truth),
        "meta": {"grid": grid, "blank": [r, c], "truth": truth},
    }


# ---------------------------------------------------------------- maze


def _maze_walls(rng: random.Random, w: int, h: int, density: float = 0.28) -> list[list[bool]]:
    return [[rng.random() < density for _ in range(w)] for _ in range(h)]


def _bfs(walls: list[list[bool]], start: tuple[int, int], end: tuple[int, int]) -> int | None:
    """The fewest moves from start to end over open cells, or None when no path exists."""
    h, w = len(walls), len(walls[0])
    seen = {start}
    q: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
    while q:
        (r, c), d = q.popleft()
        if (r, c) == end:
            return d
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not walls[nr][nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), d + 1))
    return None


def _maze(rng: random.Random, i: int, size: int = 5, density: float = 0.28) -> dict:
    """A maze of `size` x `size` with `density` walls. The options are near the true distance, so a model cannot win by
    answering a round number; a reading held out at a *higher* density band than the shelf cannot be won by a density
    heuristic, which is the point of the parameter."""
    w = h = int(size)
    while True:
        walls = _maze_walls(rng, w, h, float(density))
        start, end = (0, 0), (h - 1, w - 1)
        walls[start[0]][start[1]] = walls[end[0]][end[1]] = False
        steps = _bfs(walls, start, end)
        if steps is not None and steps >= 3:
            break
    lines = []
    for r in range(h):
        row = []
        for c in range(w):
            if (r, c) == start:
                row.append("S")
            elif (r, c) == end:
                row.append("E")
            elif walls[r][c]:
                row.append("#")
            else:
                row.append(".")
        lines.append("".join(row))
    grid = "\n".join(lines)
    vals = {steps, steps - 1, steps + 1, steps + 2}  # all positive, since steps >= 3
    options = sorted(vals)
    rng.shuffle(options)
    return {
        "id": f"maze-{i}",
        "config": "maze",
        "part": PART,
        "question": f"# is a wall, S the start, E the end; a move is one cell up, down, left or right:\n{grid}\n"
                    f"The shortest path from S to E takes how many moves?",
        "options": [str(v) for v in options],
        "answer": options.index(steps),
        "meta": {"walls": walls, "start": list(start), "end": list(end), "steps": steps},
    }


# ---------------------------------------------------------------- arc


def _rot(g: list[list[int]]) -> list[list[int]]:
    """A quarter turn: the cell that was at (r, c) goes to (c, size-1-r)."""
    n = len(g)
    return [[g[n - 1 - c][r] for c in range(n)] for r in range(n)]


def _flip(g: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in g]


def _transpose(g: list[list[int]]) -> list[list[int]]:
    return [list(col) for col in zip(*g, strict=True)]


def _grid_text(g: list[list[int]]) -> str:
    return "/".join("".join(str(v) for v in row) for row in g)


def _arc(rng: random.Random, i: int) -> dict:
    """A rule shown once and applied once: the first grid, its quarter turn, then the turn again. The distractors are
    other simple transforms of the second grid, so a guess has to be the *rule* and not a habit about the layout."""
    while True:
        first = [[rng.randrange(3) for _ in range(3)] for _ in range(3)]
        second = _rot(first)
        truth = _rot(second)
        pool = [second, _flip(second), _transpose(second), _rot(_rot(second)), [list(r) for r in second]]
        seen = {_grid_text(truth)}
        distractors: list[list[list[int]]] = []
        rng.shuffle(pool)
        for cand in pool:
            t = _grid_text(cand)
            if t not in seen:
                seen.add(t)
                distractors.append(cand)
            if len(distractors) == OPTIONS - 1:
                break
        if len(distractors) == OPTIONS - 1:
            break
    options = [truth, *distractors]
    rng.shuffle(options)
    return {
        "id": f"arc-{i}",
        "config": "arc",
        "part": PART,
        "question": f"Each grid is the one before it given a quarter turn:\n{_grid_text(first)}\n"
                    f"{_grid_text(second)}\nWhich grid comes next?",
        "options": [_grid_text(g) for g in options],
        "answer": options.index(truth),
        "meta": {"first": first, "second": second, "truth": truth},
    }


_GEN = {"sudoku": _sudoku, "maze": _maze, "arc": _arc}


# ---------------------------------------------------------------- the shelf


def _pool(family: str, need: int, seed: int, part: str, **opts) -> list[dict]:
    """`need` *distinct* tasks of one family from a fixed seed. Distinct by question, since a small family (there are only
    288 four-by-four Latin squares) can otherwise repeat itself inside one shelf."""
    if family not in _GEN:
        raise NotFound(f"unknown search family {family!r}; the families are {', '.join(FAMILIES)}")
    rng = random.Random(f"{family}:{int(seed)}")
    out: list[dict] = []
    seen: set[str] = set()
    i = 0
    while len(out) < need:
        if i > need * 50:
            raise RuntimeError(f"the {family} family cannot make {need} distinct tasks from seed {seed}")
        item = _GEN[family](rng, i, **opts)
        i += 1
        if item["question"] in seen:
            continue
        seen.add(item["question"])
        item["part"] = part
        out.append(item)
    return out


def generate(family: str, n: int, seed: int, part: str = PART, offset: int = 0, **opts) -> list[dict]:
    """`n` tasks of one family from `offset` in the seed's pool: the same for the same arguments.

    A training shelf is `offset=0`; a reading is `offset=READ_OFFSET` (thorp/evaluators/search.py), so the two never
    share a task. A shelf that would reach past the offset is refused."""
    n, offset = max(0, int(n)), max(0, int(offset))
    if offset == 0 and n > READ_OFFSET:
        raise ValueError(
            f"a {family} training shelf of {n} would run past the reading's offset ({READ_OFFSET}): the reading would "
            "then be scored on tasks the ship read"
        )
    return _pool(family, offset + n, seed, part, **opts)[offset:]


def generate_mix(mix: dict | None, n: int, seed: int, part: str = PART, offset: int = 0, **opts) -> list[dict]:
    """`n` tasks across the families the mix names and weights (`{"arc": 2, "sudoku": 1}`): the mix the charter's
    `data.search` carries. A family with no weight is not read; an empty mix is all three, evenly."""
    weights = {k: float(v) for k, v in (mix or {}).items() if k in _GEN and float(v) > 0}
    if not weights:
        weights = {k: 1.0 for k in FAMILIES}
    total = sum(weights.values())
    out: list[dict] = []
    for family, w in weights.items():
        k = int(round(n * w / total))
        out.extend(generate(family, k, seed, part, offset, **opts.get(family, {})))
    return out[: max(0, int(n))]


def verify(item: dict) -> bool:
    """The item's own answer, re-derived from the data it was built from: the family's rule, run again.

    This is the guard the mark needs: a generated shelf that quietly contains a wrong answer would read a model as wrong
    for being right. The evaluator refuses a shelf on which this fails; tests/eval/test_search_tasks.py checks it per family.
    """
    family, meta = item.get("config"), item.get("meta") or {}
    options = item.get("options") or []
    if not options or not isinstance(item.get("answer"), int) or not 0 <= item["answer"] < len(options):
        return False
    given = options[item["answer"]]
    if family == "sudoku":
        grid, (r, c) = meta.get("grid"), meta.get("blank")
        truth = grid[r][c]
        want = set(range(1, 5)) - {truth}
        row = set(grid[r]) - {truth}
        col = {grid[i][c] for i in range(4)} - {truth}
        block = {grid[r - r % 2 + i][c - c % 2 + j] for i in range(2) for j in range(2)} - {truth}
        return given == str(truth) and row == col == block == want
    if family == "maze":
        walls = meta["walls"]
        start = tuple(meta["start"])
        end = tuple(meta["end"])
        return given == str(_bfs(walls, start, end)) and int(given) == meta["steps"]
    if family == "arc":
        first = meta["first"]
        return (
            given == _grid_text(meta["truth"])
            and _grid_text(meta["second"]) == _grid_text(_rot(first))
            and _grid_text(meta["truth"]) == _grid_text(_rot(meta["second"]))
        )
    return False


def sound(items: list[dict]) -> list[str]:
    """The ids of the items whose answer does not verify (empty when the shelf is sound)."""
    return [str(it.get("id")) for it in items if not verify(it)]


def main() -> None:
    import sys

    family = sys.argv[1] if len(sys.argv) > 1 else "sudoku"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    items = generate(family, n, 20261115)
    for it in items:
        print(it["question"])
        for j, o in enumerate(it["options"]):
            print(f"  {'*' if j == it['answer'] else ' '} {o}")
        print()
    print("unsound:", sound(items))


if __name__ == "__main__":
    main()
