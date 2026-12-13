"""DEPRECATED legacy helper converting `data.shares` into a CSV list (`ships/lists/*.csv`).

Deprecated in favour of normalised Postgres `library.documents` + `fleet.run_documents` (`nothingup.viable.run_documents`).
Kept solely for backwards compatibility with legacy MLX local list readers (`train_mlx.py`) and historical tests.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from nothingup.kernel import paths

# A wing's reading list: the curated CSVs that exist today. `skills` has none yet — mathematics, logic and code are
# taught by the reasoning and tool synthesizers rather than by a Library shelf — so a diet that asks for skills is
# refused by name until somebody curates one.
WING_LISTS: dict[str, str | None] = {
    "english": "ships/lists/babel-english.csv",
    "knowledge": "ships/lists/knowledge-picked-v1.csv",
    "conversation": "ships/lists/conversations-marked-v1.csv",
    "character": "ships/lists/character-en.csv",
    "skills": None,
}

# Commercial-clean shelves (100% public-domain Project Gutenberg / Common Pile pre-1929) used when a Beginner
# chooses `licence: "commercial"`, so `conversations-marked-v1.csv` (Nothing Up's CC BY-NC 4.0 synthetic turns)
# is swapped for public-domain dialogues.
COMMERCIAL_WING_LISTS: dict[str, str | None] = {
    "english": "ships/lists/babel-english.csv",
    "knowledge": "ships/lists/knowledge-picked-v1.csv",
    "conversation": "ships/lists/dialogue-candidates.csv",
    "character": "ships/lists/character-en.csv",
    "skills": None,
}


def lists_for_licence(licence: str | None = None) -> dict[str, str | None]:
    """Return the wing -> CSV mapping for the given licence (`commercial` vs `research`/unset)."""
    if str(licence or "").strip().lower() == "commercial":
        return dict(COMMERCIAL_WING_LISTS)
    return dict(WING_LISTS)

# How many rows a generated diet carries: the whole available shelf, capped, so proportions hold without cycling a
# small list into nonsense.
MAX_ROWS = 50_000


class UnmixableWing(ValueError):
    """A wing with a weight and no reading list."""

    def __init__(self, wings: list[str]) -> None:
        self.wings = wings
        super().__init__(
            "the Library has no reading list for "
            + ", ".join(wings)
            + "; give the wing a weight of 0, or add its list to wing_lists.WING_LISTS"
        )


def available(licence: str | None = None) -> dict[str, str]:
    """The wings that can be mixed, and the list each reads."""
    return {w: path for w, path in lists_for_licence(licence).items() if path}


def missing(shares: dict[str, float], licence: str | None = None) -> list[str]:
    """The wings asked for that have no list, in the order the sliders declare them."""
    table = lists_for_licence(licence)
    return [w for w, v in shares.items() if float(v or 0.0) > 0 and not table.get(w)]


def _read(path: str) -> tuple[list[str], list[dict[str, str]]]:
    resolved = paths.resolve(path)
    with open(resolved, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [{k: (v or "") for k, v in row.items() if k} for row in reader]
        return list(reader.fieldnames or []), rows


def _key(shares: dict[str, float], licence: str | None = None) -> str:
    lic = str(licence or "").strip().lower()
    payload: Any = {"licence": lic, "shares": shares} if lic == "commercial" else shares
    return hashlib.sha1(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def build(shares: dict[str, float], *, licence: str | None = None) -> Path:
    """Write the weighted list for these shares and return its path. Deterministic for the same shares."""
    bad = missing(shares, licence)
    if bad:
        raise UnmixableWing(bad)
    wanted = {w: float(v) for w, v in shares.items() if float(v or 0.0) > 0}
    table = lists_for_licence(licence)

    shelves: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    for wing in wanted:
        header, rows = _read(str(table[wing]))
        if not rows:
            raise UnmixableWing([wing])
        shelves[wing] = (header, rows)

    total_available = sum(len(rows) for _h, rows in shelves.values())
    target_total = min(total_available, MAX_ROWS)
    ordering = list(WING_LISTS)  # a stable order, so the file's bytes do not depend on dict iteration
    fieldnames: list[str] = []
    for wing in ordering:
        if wing in shelves:
            for name in shelves[wing][0]:
                if name not in fieldnames:
                    fieldnames.append(name)

    key = _key(shares, licence)
    out_rows: list[dict[str, str]] = []
    for wing in ordering:
        if wing not in shelves:
            continue
        _header, rows = shelves[wing]
        want = max(1, round(wanted[wing] * target_total))
        rng = random.Random(f"{key}:{wing}")
        pool = rows[:]
        rng.shuffle(pool)
        for i in range(want):
            out_rows.append(pool[i % len(pool)])

    prefix = "shares-commercial-" if str(licence or "").strip().lower() == "commercial" else "shares-"
    dest = paths.data_dir() / "lists" / f"{prefix}{key}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    return dest


def apply(spec: dict[str, Any]) -> Path | None:
    """Turn `data.shares` into `data.recipe`. Returns the generated list, or None when there is no mix.

    Idempotent: applying twice writes the same file and sets the same recipe.
    """
    data = spec.get("data") or {}
    shares = data.get("shares")
    if not shares:
        return None
    cleaned = {str(k): float(v or 0.0) for k, v in dict(shares).items()}
    dest = build(cleaned, licence=data.get("licence"))
    data["recipe"] = str(dest)
    spec["data"] = data
    return dest
