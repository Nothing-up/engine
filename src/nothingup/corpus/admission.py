"""The loader's boundary: a title outside the manifest is refused, and the canary proves it

18 November, step 2 of the corpus chain (Justin: "what do we need to do to match them and then beat them in the
chain"). Until now the claim was prose: "a title outside the manifest is refused". It was not refused. `prepare()`
resolved a recipe to ids and `Prepared.books()` called `manifest.get_many`, which *silently dropped* every id the
register did not hold. A shelf with a mistyped id, a book fetched but never registered, or a shard from another
nation's corpus would train without a word.

This module is the word. `check()` takes the shelves a voyage is about to read, looks every id up in the register,
and raises `AdmissionRefused` naming the ones it cannot find -- before a tokeniser is trained or a page is read.

**The canary.** A refusal nobody can see proves nothing, so the house keeps one title whose bytes are on disk and
which is deliberately *not* registered: `data/texts/local/canary-foreign.txt`, an unmistakably foreign book. A
loader that reads what it finds would train on it. `thorp corpus canary` writes it, shows that the register does not
hold it, and shows that `check()` refuses it -- the boundary's receipt, re-runnable by anyone with the repository.
The test (`tests/corpus/test_admission.py`) runs the same three steps in a temporary data directory.

What this does **not** claim: that every admitted title is one nation's. That is the `nation` column's job (still
empty), and a version's rule, not the loader's. This refuses titles the register does not hold; it does not judge
the ones it does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

#: The canary: a title on disk that the register must never hold. Its text is plainly foreign (an American
#: public-domain opening) so that a loader which reads the directory is caught training on the wrong nation.
CANARY_ID = "canary-foreign"
CANARY_TEXT = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of "
    "foolishness. The canary is a foreign title kept on disk and never registered: a voyage that reads it has "
    "read outside the manifest.\n"
)
CANARY_WHY = "a foreign title whose bytes are on disk and which is deliberately not in the register"


class AdmissionRefused(RuntimeError):
    """A voyage named a title the register does not hold."""


def _shown(ids: list[str], n: int = 5) -> str:
    head = ", ".join(repr(i) for i in ids[:n])
    return head + (f" and {len(ids) - n} more" if len(ids) > n else "")


def unknown(ids: Iterable[str]) -> list[str]:
    """The ids the register does not hold, in the order given (the register's own answer, not a guess from a path)."""
    from nothingup.corpus import manifest

    wanted = list(dict.fromkeys(i for i in ids if i))
    if not wanted:
        return []
    held = manifest.get_many(wanted)
    return [i for i in wanted if i not in held]


def check(shelves: Mapping[str, Iterable[str]]) -> dict[str, int]:
    """Refuse a voyage whose shelves name titles outside the register.

    `shelves` maps a name (the recipe's path, a stage's name) to its ids. Returns {shelf: admitted} when every id is
    held; raises `AdmissionRefused` naming what is not, shelf by shelf, when any is not."""
    admitted: dict[str, int] = {}
    absent: dict[str, list[str]] = {}
    for shelf, ids in shelves.items():
        ids = list(ids)
        admitted[shelf] = len(ids)
        gone = unknown(ids)
        if gone:
            absent[shelf] = gone
    if absent:
        detail = "; ".join(f"{shelf}: {len(ids)} not in the register ({_shown(ids)})" for shelf, ids in absent.items())
        raise AdmissionRefused(
            "refused: a voyage may only read titles the register holds. " + detail
        )
    return admitted


# ---------------------------------------------------------------- the canary


def canary_path() -> Path:
    from nothingup.kernel import paths

    return paths.texts_dir("local") / f"{CANARY_ID}.txt"


def write_canary() -> Path:
    """Put the canary's bytes on disk (idempotent; it is never registered)."""
    p = canary_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(CANARY_TEXT, encoding="utf-8")
    return p


def canary() -> dict:
    """The canary's receipt: on disk, not in the register, refused by `check()`.

    Returns {id, path, on_disk, in_register, refused, why}. `refused` is the load-bearing field: True means the
    boundary held."""
    p = write_canary()
    from nothingup.corpus import manifest

    in_register = manifest.get(CANARY_ID) is not None
    refused = False
    try:
        check({"canary": [CANARY_ID]})
    except AdmissionRefused:
        refused = True
    return {
        "id": CANARY_ID,
        "path": str(p),
        "on_disk": p.exists(),
        "in_register": in_register,
        "refused": refused,
        "why": CANARY_WHY,
    }
