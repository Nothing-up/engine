"""The Ned Kelly eval: a confusion matrix over the synthetic interval set.

Ground truth is exact, so the reading is exact-match plus a confusion matrix, nothing softer.
The same items read the checkpoint (by likelihood, ``classify_checkpoint``) and the heuristic
(the floor), so the first question — does the 300k beat the keyword table on the clock items? —
is one command:

    python -m thorp.ned_kelly eval --run 300k@c4-mix-parallel-swiglu --limit 200

With no ``--run`` the heuristic reads the set; with ``--run`` both columns print side by side.
Receipts land in ``data/ned-kelly/receipts/<name>.jsonl``, one row an item, so the confusion
matrix is reproducible and diffable.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from nothingup.eval.ned_kelly import dataset
from nothingup.eval.ned_kelly.classify import classify_checkpoint, heuristic
from nothingup.eval.ned_kelly.intervals import GRID, LABELS, aware_now
from nothingup.kernel import paths


def _rows(items: list[dict], reader) -> tuple[list[dict], dict[int, dict[int, int]], int]:
    """Each item's read, the confusion matrix (gold -> bet), and the exact-match count."""
    rows: list[dict] = []
    matrix: dict[int, dict[int, int]] = {g: {b: 0 for b in GRID} for g in GRID}
    right = 0
    for item in items:
        now = datetime.fromisoformat(item["now"])
        now = aware_now(now, item["tz"])
        bet = reader(item["utterance"], now, item["tz"])
        matrix[item["hours"]][bet] += 1
        right += int(bet == item["hours"])
        rows.append({**item, "bet": bet, "right": int(bet == item["hours"])})
    return rows, matrix, right


def _heuristic_reader(question: str, now: datetime, tz: str) -> int:
    return heuristic(question)


def _checkpoint_reader(run: str, step: int | None = None):
    def reader(question: str, now: datetime, tz: str) -> int:
        bet, _provenance = classify_checkpoint(question, now, tz, run, step)
        return bet

    return reader


def _matrix_lines(matrix: dict[int, dict[int, int]], n: int, title: str) -> list[str]:
    cols = "  ".join(f"{LABELS[b]:>7}" for b in GRID)
    lines = [f"{title} (exact-match {100 * sum(matrix[g][g] for g in GRID) / n:.1f}%, n={n})",
             f"{'gold \\ bet':<9}  {cols}"]
    for g in GRID:
        cells = "  ".join(f"{matrix[g][b]:>7}" for b in GRID)
        lines.append(f"{LABELS[g]:>9}  {cells}")
    return lines


def receipts(items: list[dict], rows: list[dict], name: str) -> Path:
    p = Path(paths.resolve("data/ned-kelly/receipts")) / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for _item, row in zip(items, rows, strict=True):
            f.write(json.dumps({**row, "receipt": name}, ensure_ascii=False) + "\n")
    return p


def evaluate(run: str | None = None, limit: int | None = None, step: int | None = None) -> dict:
    """The reading, printed and returned. ``run`` names a finished run's checkpoint."""
    items = dataset.load(limit)
    n = len(items)
    if not n:
        raise SystemExit("the dataset is empty; run `python -m nothingup.eval.ned_kelly dataset` first")
    balance = dataset.label_balance(items)
    print(f"Ned Kelly interval reading: {n} items, gold {balance}")
    started = time.perf_counter()
    h_rows, h_matrix, h_right = _rows(items, _heuristic_reader)
    print("\n".join(_matrix_lines(h_matrix, n, "heuristic (the floor)")))
    out: dict = {"heuristic": {"exact_match": h_right / n, "rows": h_rows, "receipt": None},
                 "n": n, "balance": {str(k): v for k, v in balance.items()},
                 "seconds": round(time.perf_counter() - started, 1)}
    out["heuristic"]["receipt"] = str(receipts(items, h_rows, "heuristic"))
    print(f"  receipts: {out['heuristic']['receipt']}")
    if run:
        c_rows, c_matrix, c_right = _rows(items, _checkpoint_reader(run, step))
        print()
        print("\n".join(_matrix_lines(c_matrix, n, f"checkpoint {run}")))
        out["checkpoint"] = {"exact_match": c_right / n, "rows": c_rows,
                             "receipt": str(receipts(items, c_rows, run.replace('@', '-')))}  # fmt: skip
        print(f"  receipts: {out['checkpoint']['receipt']}")
        print(f"  exact-match: heuristic {out['heuristic']['exact_match']:.3f} vs "
              f"{run} {out['checkpoint']['exact_match']:.3f} "
              f"(chance {1 / len(GRID):.3f})")
    else:
        print(f"  exact-match: {out['heuristic']['exact_match']:.3f} (chance {1 / len(GRID):.3f}); "
              f"pass --run <name> for a checkpoint reading")
    return out
