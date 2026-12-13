"""A size's two names: the key it was born with and the name it is shown by.

21 November 2026, Justin: "let's also retire the 1m entirely, and rename the 9m the 6m. Then we have 300k, 6m and then
our next model which is the 21m". The size measured 5,793,248 parameters (8 x 192, a 2,048-piece tokeniser, one shared
table), so it is shown as the 6m; the old name came from the first 9m build, about 9M.

A run keeps the identity it was born with. The size's **key** stays "9m": in Postgres (`fleet.sizes.preset`, the charter,
the bases, the ships), in every run id (`sha1("chartered:9m@…")`, thorp/train.py `run_id`), in data/checkpoints/<run id>
and in the spec files and queue lines already written. What is new is the **name shown**: "6m", stored as
`fleet.sizes.shown` (migration g8r2t6v0x4y7) and read by the site, the console and the renderer's new spec names.

`KEPT` is the one table that maps a name shown back to the key, and it is frozen: whatever a later rename does, a spec
that says `chartered.size: 6m` hashes as the 9m it is (tests/kernel/test_size_names.py holds the flagship to its id).
"""

from __future__ import annotations

# every name a size has been shown by -> the key it stands for. Frozen: an entry here is part of every run id of the size,
# and a name once shown stays (spec files were written as 6m@ before the 9m became the 7m the same afternoon: Justin,
# "so we'll need to rename the 6m to 7m", once the rung's next model took an 8,192-piece tokeniser, 6,972,896 parameters)
# The 300k is shown as the 400k (Justin: "Rename it 400k", over a bigger hull) and the new top rung is the 0.5B, key
# "500m" (Justin: "the next layer should be 0.5B model"), the same afternoon.
# The 50m is shown as the 70m (26 November, Justin: "we need to rename it as 70m in the codebase so it's consistent"):
# the hull it sails, 8 x 640 with attention and Mamba side by side and a shared 16,384-piece table, measured 66,640,960
# on its probe (50m@c22-probe-wide-8x640), not the 49,196,032 of the 16 x 384 hull the name was given for.
KEPT: dict[str, str] = {"6m": "9m", "7m": "9m", "400k": "300k", "0.5B": "500m", "70m": "50m"}
# the key -> the name shown now, where the store cannot be read (aboard a hired box, a test without Postgres)
SHOWN: dict[str, str] = {"300k": "400k", "9m": "7m", "500m": "0.5B", "50m": "70m"}
# a size's parameters as measured, where the size's preset shape is not the hull it sails (21 November, Justin wants the
# measured count shown): the 400k's wide hull as its voyages logged it (3 x 64, a shared 2,048-piece table; the registry
# preset's 344,064 is a formula, not a reading). The 7m's old flagship measured 5,793,248 (9m@c5-five-tool-chat-test)
# The 70m (key "50m") as its wide probe logged it on 26 November: 56,155,200 in the body, 10,485,760 in the table
MEASURED: dict[str, int] = {"300k": 362_724, "50m": 66_640_960}
# a planned hull's parameters, counted from the hull its spec builds before any voyage has sailed it: the 50m took the
# 21m's plan on 21 November ("let's align on the 50m as the next size up from 6m"), 16 x 384, four heads of 96, a shared
# 16,384-piece table (migration h9s3u7w1y5z8); the registry's "50m" preset keeps the old 32 x 320 for the old specs
# and the 7m base, the 9m charter's version 6 (8 x 192 with a shared 8,192-piece table), recorded and not yet sailed
# (the 50m's planned 49,196,032 was the 16 x 384 hull; the hull that sails is measured above, 26 November)
PLANNED: dict[str, int] = {"9m": 6_972_896}
# a rung named for a size whose hull is not drawn: about this many, for its lane, never shown as a count (the 0.5B)
NOMINAL: dict[str, int] = {"500m": 500_000_000}
# sizes retired from the ladder: they stay resolvable so their history reads (100m and 350m 18 November; 1m, 21m, 125m
# and 250m 21 November)
RETIRED: frozenset[str] = frozenset({"1m", "21m", "100m", "125m", "250m", "350m"})


def key(size: str | None) -> str:
    """The key a size is stored and hashed under: "7m" (or the earlier "6m") -> "9m"; any other name is its own key."""
    s = str(size or "")
    return KEPT.get(s, s)


def shown(size: str | None) -> str:
    """The name a size is shown by: "9m" -> "7m" (from `fleet.sizes.shown` when the store can be read); any other key is
    shown as itself. A preset variant keeps its tail ("9m-h4" -> "7m-h4")."""
    s = str(size or "")
    head, sep, tail = s.partition("-")
    name = _from_store(head) or SHOWN.get(head) or head
    return name + sep + tail


def _from_store(k: str) -> str | None:
    try:
        from nothingup.kernel import protocols

        fn = protocols.get_hook("ship_store_sizes")
        for r in (fn() if fn is not None else []):
            if r.get("preset") == k:
                return r.get("shown") or None
    except Exception:  # noqa: BLE001 - no store (a box, a bare test): the frozen table answers
        return None
    return None
