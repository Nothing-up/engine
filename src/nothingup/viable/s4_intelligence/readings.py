"""S4: the readings of outside models, in the store (metasystem.s4_outside_readings; was data/compare/*.json). A reading keeps
the name its file had (`deck-EleutherAI--pythia-14m`, `chain-grades`, `knockout-microsoft__phi-2`), so every
reader finds it as before: `get(name)`, `glob(pattern)`, `put(name, reading)`.

A non-finite number (NaN, infinity) cannot be held in JSON and is kept as null: no reading.
"""

from __future__ import annotations

import fnmatch
import json
import math

from nothingup.viable import store

KINDS = ("chain-grades", "knockout-deck", "knockout", "deck", "logic", "math500", "arc-ai2", "arc", "blimp", "wiring",
         "lm-eval",  # lm-eval-<model>: lm-evaluation-harness on a hired box (s1_operations.errand, 19 November)
         "evil")  # evil-<model>: the model's row on the evil board (thorp/evil_board.py, 20 November)


def kind_of(name: str) -> tuple[str, str | None]:
    """What a reading is, and of which model, from its name."""
    if name == "chain-grades":
        return "chain-grades", None
    if name.startswith("math500-"):
        return "math500", name[len("math500-"):].replace("--", "/").replace("__", "/")
    for k in KINDS[1:]:
        if name.startswith(k + "-"):
            model = name[len(k) + 1:]
            if k == "arc":  # `arc-<model>@thinking`: the same model, read with thinking on (thorp/arc.py)
                model = model.removesuffix("@thinking")
            return k, model.replace("--", "/").replace("__", "/")
    if "__" in name:  # <model>__<list>[__<clean>]: a book list scored on an outside model
        return "scored", name.split("__")[0].replace("--", "/")
    return "other", None


def _finite(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(v) for v in x]
    return x


def put(name: str, reading: dict | list) -> None:
    """A reading kept (replacing one of the same name)."""
    from nothingup.viable.records import OutsideReading

    kind, model = kind_of(name)
    doc = _finite(json.loads(json.dumps(reading, default=float)))
    with store.session() as s:
        own = reading.get("model") if isinstance(reading, dict) else None  # a list of runs has none
        s.merge(OutsideReading(name=name, kind=kind, model=own or model, reading=doc))


def get(name: str) -> dict | None:
    from nothingup.viable.records import OutsideReading

    with store.session() as s:
        r = s.get(OutsideReading, name)
        return r.reading if r else None


def models_of(kind: str) -> set[str]:
    """The models that have a reading of this kind, without loading the readings."""
    from sqlalchemy import select

    from nothingup.viable.records import OutsideReading

    with store.session() as s:
        return {m for (m,) in s.execute(select(OutsideReading.model).where(OutsideReading.kind == kind)) if m}


def glob(pattern: str) -> list[tuple[str, dict]]:
    """Every reading whose name matches the pattern (as the files were globbed: `knockout-*`), by name."""
    from sqlalchemy import select

    from nothingup.viable.records import OutsideReading

    with store.session() as s:
        rows = s.execute(select(OutsideReading.name, OutsideReading.reading).order_by(OutsideReading.name)).all()
    return [(n, r) for n, r in rows if fnmatch.fnmatchcase(n, pattern)]


def chain_grades() -> dict:
    """The chain grades' models ({model: grades}; scripts/grade_chains.py), {} before any were graded."""
    return (get("chain-grades") or {}).get("models", {})
