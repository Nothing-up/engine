"""Spec key introspection backed directly by `nothingup.kernel.spec.RunSpec`.

Replaces the hand-maintained `_known()` string table with `RunSpec` field introspection so
MLX, PyTorch, and `run.schema.json` share a single source of truth.
"""

from __future__ import annotations

from nothingup.kernel.spec import NOT_HASHED, known_paths

KNOWN = known_paths() - frozenset(NOT_HASHED)

OPAQUE = frozenset({
    "tokeniser", "departures", "post", "eval.options", "eval.light.options",
    "data.mix", "data.stages[].mix", "phases[].mix_weights",
    "model.layout", "model.pattern", "model.ffn_layout", "model.moe", "model.mamba", "model.deltanet", "model.share",
})


def walk(block: dict, path: str = ""):
    """Every key of a spec with its value, dotted ("optim.scaffold.heads[].fade")."""
    for k, v in block.items():
        p = f"{path}.{k}" if path else str(k)
        yield p, v
        if p in OPAQUE:
            continue
        if isinstance(v, dict):
            yield from walk(v, p)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    yield from walk(item, p + "[]")


def unknown(spec: dict, labels: tuple[str, ...] = ()) -> list[str]:
    """The spec's keys not declared on `RunSpec`: absent/null keys and labels are ignored."""
    found: list[str] = []
    for path, v in walk(spec):
        if v is None or path.split(".")[0] in labels:
            continue
        if any(path.startswith((f + ".", f + "[]")) for f in found):
            continue
        if path not in KNOWN:
            found.append(path)
    return found
