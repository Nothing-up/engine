"""Render a spec from a charter version and an arm's delta (14 November 2026, ships/plans/charter-as-base.md §3.3).

A charter version is a value for every parameter; an arm is a version plus a delta; a spec is those written at each
parameter's path in a spec, deterministically: the same inputs give the same dict, key for key, so the run id
(`train.run_id`, a sha1 of the spec less `train.NOT_HASHED`) is stable. Nothing here reads a hand-written spec back
into a charter (that is thorp/charter_import.py); nothing here touches the queue.

A value of JSON null is "not written": the key is left out and the preset's own (or the old hull's) applies. In a delta,
null removes a key the version writes.

`chartered` records where a spec came from ({size, version, arm, seed}); it is a label (train.NOT_HASHED).
The key `charter` is taken: it is a Vast hire.

    render("300k", 1)                       # the base arm of 300k's charter, version 1, as a spec dict
    validate(cat, size, values, delta)      # the problems that would stop the spec being written
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nothingup.viable import charter_catalogue as seedcat

MISSING = object()

# the order a rendered spec is written in (YAML only; the run id sorts keys)
TOP_ORDER = ("name", "expedition", "goal", "ship", "experiment", "question", "data", "tokeniser", "model", "optim",
             "seeded_from", "transplant", "post", "eval", "checkpoint", "sop", "seed", "departures", "chartered")

# the SOP blocks a departure can be declared against (sop.check): the field a changed parameter excuses
SOP_FIELD = (("data.", "content"), ("tokeniser.", "tokeniser"), ("model.context", "context"),
             ("optim.lr", "optim"), ("optim.warmup_steps", "optim"), ("optim.scaffold", "scaffold"))


# ---------------------------------------------------------------- the catalogue


@dataclass
class Catalogue:
    params: dict[str, dict]
    components: dict[tuple[str, str], dict] = field(default_factory=dict)

    @classmethod
    def from_seed(cls) -> Catalogue:
        return cls({p["key"]: dict(p) for p in seedcat.PARAMS}, {(c["param"], c["value"]): dict(c) for c in seedcat.COMPONENTS})

    @classmethod
    def load(cls) -> Catalogue:
        from sqlalchemy import text

        from nothingup.viable import store

        with store.session() as s:
            ps = [dict(r._mapping) for r in s.execute(text("select * from fleet.params order by ordinal"))]
            cs = [dict(r._mapping) for r in s.execute(text("select * from fleet.setting_options"))]
        return cls({p["key"]: p for p in ps}, {(c["param"], c["value"]): c for c in cs})

    def ordered(self) -> list[dict]:
        return sorted(self.params.values(), key=lambda p: p["ordinal"])

    def applies(self, key: str, size: str) -> bool:
        p = self.params[key]
        return not p["sizes"] or size in p["sizes"]

    def component(self, key: str, value: Any) -> dict | None:
        """The component a value of a parameter turns on: its own row, else the parameter's `set` row; None when the value
        turns nothing on (null, false, the loop's 1) or the parameter has no components at all."""
        if value is None or value is False or (key == "model.loop" and value == 1):
            return None
        if isinstance(value, bool):
            value = "true"
        c = self.components.get((key, str(value))) or self.components.get((key, seedcat.ON))
        return c


# ---------------------------------------------------------------- paths in a spec


def get_path(d: dict, path: str, default: Any = MISSING) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def set_path(d: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = copy.deepcopy(value)


def unset_path(d: dict, path: str) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.get(k)
        if not isinstance(cur, dict):
            return
    cur.pop(keys[-1], None)


def _prune(d: dict) -> dict:
    """Drop every dict that has become empty, at any depth (a key unset from the last of its parent's keys)."""
    for k, v in list(d.items()):
        if isinstance(v, dict):
            _prune(v)
            if not v:
                d.pop(k)
    return d


# ---------------------------------------------------------------- validation


def _kind_ok(kind: str, v: Any) -> bool:
    if kind == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if kind == "float":
        return isinstance(v, int | float) and not isinstance(v, bool)
    if kind == "bool":
        return isinstance(v, bool)
    if kind == "list":
        return isinstance(v, list)
    if kind == "json":
        return True  # a block, a list or a word: what the trainer reads at the path decides
    if kind in ("enum", "text"):
        return isinstance(v, str | bool) if kind == "enum" else isinstance(v, str)
    return True


def check_value(p: dict, v: Any) -> str | None:
    """Why `v` is not an allowed value of the parameter, or None."""
    if v is None:
        return None
    if p["key"] == "model.pattern" and isinstance(v, str) and v.strip():
        return None  # Block-Pattern DSL string (e.g. "4x(deltanet:neg_eigval,hd=128) + 1x(attn:nope,hd=128)")
    if not _kind_ok(p["kind"], v):
        return f"{p['key']} must be {p['kind']}, not {v!r}"
    a = p.get("allowed")
    if isinstance(a, list) and v not in a:
        return f"{p['key']} must be one of {a}, not {v!r}"
    if isinstance(a, dict) and p["kind"] in ("int", "float"):
        if ("min" in a and v < a["min"]) or ("max" in a and v > a["max"]):
            return f"{p['key']} must be between {a.get('min')} and {a.get('max')}, not {v!r}"
    return None


def effective(values: dict, delta: dict | None) -> dict:
    """The version's values with the delta applied."""
    out = dict(values)
    out.update(delta or {})
    return out


def backend_of(values: dict) -> str:
    return "torch" if values.get("model.backend") == "torch" else "mlx"


def gqa_problems(heads: int | None, kv_heads: int | None) -> list[str]:
    """The grouped-query constraint: K/V groups are a divisor of the query heads. At two query heads the only
    distinct settings are MHA (0 or 2: one K/V each) and MQA (1: both share); a middle group needs at least four."""
    if not isinstance(heads, int) or isinstance(heads, bool) or not isinstance(kv_heads, int) or isinstance(kv_heads, bool) or kv_heads <= 0:
        return []
    if kv_heads > heads:
        return [f"model.kv_heads is {kv_heads}, more key/value heads than the {heads} query heads"]
    if heads % kv_heads:
        return [f"model.kv_heads is {kv_heads}: the {heads} query heads do not divide into {kv_heads} key/value groups"]
    return []


def validate(cat: Catalogue, size: str, values: dict, delta: dict | None = None) -> list[str]:
    """Every reason these values (version plus delta) cannot be written as a spec: a parameter the catalogue does not
    know or the size does not have, a disallowed value, a component that is not built for the backend the spec sails on,
    a component's sub-parameters left incomplete. Empty when the spec can be written."""
    eff = effective(values, delta)
    out: list[str] = []
    for k in (delta or {}):
        if k not in cat.params:
            out.append(f"the delta names {k!r}, which is not a parameter")
    backend = backend_of(eff)
    for k, v in eff.items():
        p = cat.params.get(k)
        if p is None:
            out.append(f"{k!r} is not a parameter")
            continue
        if v is None:
            continue
        if not cat.applies(k, size):
            out.append(f"{k} does not apply to the {size}")
        if (why := check_value(p, v)):
            out.append(why)
            continue
        c = cat.component(k, v)
        if c is None:
            continue
        if c["status"] == "refused":
            out.append(f"{k} = {v!r}: {c['name']} is refused ({c.get('notes') or 'no reason given'})")
        elif c["status"] != "built":
            out.append(f"{k} = {v!r}: {c['name']} is {c['status']}, not built")
        elif backend not in (c.get("backends") or []):
            out.append(f"{k} = {v!r}: {c['name']} is not built for {backend} (built for {', '.join(c['backends'])})")
        subs = c.get("subparams") or {}
        if subs and isinstance(v, dict):
            # a sub-parameter's type ends in "?" when it is optional
            miss = [n for n, t in subs.items() if not str(t).endswith("?") and n not in v]
            if miss:
                out.append(f"{k}: {c['name']} needs {', '.join(miss)}")
    heads = eff.get("model.heads")
    if not isinstance(heads, int) or isinstance(heads, bool):
        from nothingup.kernel.models import registry
        heads = (registry.PRESETS.get(size) or {}).get("heads")
    out += gqa_problems(heads, eff.get("model.kv_heads"))
    # the stretch is a late context window: it must lengthen the context, at a fraction of the voyage
    st = eff.get("model.stretch")
    if isinstance(st, dict):
        to, at = st.get("to"), st.get("at")
        ctx = eff.get("model.context")
        if not isinstance(to, int) or isinstance(to, bool):
            out.append("model.stretch needs an integer `to` (the longer context)")
        elif isinstance(ctx, int) and not isinstance(ctx, bool) and to <= ctx:
            out.append(f"model.stretch `to` is {to}, not longer than the {ctx} context")
        if not isinstance(at, (int, float)) or isinstance(at, bool) or not 0 <= at < 1:
            out.append("model.stretch needs an `at` fraction from 0 up to 1")
    out += _model_problems(size, eff)
    out += _optimizer_problems(eff)
    return out


def _pins_on_attention(size: str, eff: dict, model: dict, ext: dict) -> list[str]:
    """A pin, a riddle or an alignment on a layer that has no attention is refused when the spec is rendered (the head tools address the
    attention layers by their real layer numbers)."""
    from nothingup.kernel.models import components, registry

    if not any(k in ext for k in ("layout", "pattern", "mixer")) and not (isinstance(model.get("mixer"), str)):
        return []
    preset = registry.PRESETS.get(size) or {}
    n = model.get("layers") or preset.get("layers")
    if not isinstance(n, int):
        return []

    from types import SimpleNamespace

    try:
        have = set(components.attention_positions(SimpleNamespace(layers=n, loop=int(model.get("loop") or 1),
                                                                  feed_forward=model.get("feed_forward", "gelu")), ext))
    except ValueError:
        return []  # the plan's own refusal is named by the build
    layers: list[tuple[str, int]] = []
    sc_heads = eff.get("optim.scaffold.heads") or []
    layers += [("a scaffold pin", int(h["layer"])) for h in sc_heads if isinstance(h, dict) and "layer" in h]
    for name, r in (eff.get("optim.scaffold.riddles") or {}).items() if isinstance(eff.get("optim.scaffold.riddles"), dict) else []:
        if isinstance(r, dict) and "layer" in r:
            layers.append((f"the {name} riddle", int(r["layer"])))
    al = eff.get("optim.align") or {}
    for pr in (al.get("pairs") or []) if isinstance(al, dict) else []:
        if isinstance(pr, dict) and "layer" in pr:
            layers.append(("an alignment pair", int(pr["layer"])))
    return [f"{what} is on layer {li}, which has no attention (the layers that have it: {sorted(have)})" for what, li in layers if li not in have]


def _model_problems(size: str, eff: dict) -> list[str]:
    """What the model's own checks say of these values taken together (thorp/models/components.py): a layout of the wrong length, a
    share with a layout, a layer that would do nothing. The depth is the version's own, else the preset's."""
    from nothingup.kernel.models import components, registry

    model = {k.split(".", 1)[1]: v for k, v in eff.items() if k.startswith("model.") and v is not None}
    preset = registry.PRESETS.get(size) or {}
    lv = model.get("layers") or preset.get("layers") or 0
    layers = lv if isinstance(lv, int) and not isinstance(lv, bool) else 0  # a wrong type is the value check's to name
    model.setdefault("width", preset.get("width"))
    try:
        ext = components.ext_switches(model)
    except ValueError as e:
        return [str(e)]
    out = []
    for k in ("layout", "ffn_layout"):
        if k in ext and layers and len(ext[k]) != layers:
            out.append(f"model.{k} names {len(ext[k])} layers; the model has {layers}")
    if "moe" in ext and "moe" not in (ext.get("ffn_layout") or []) and model.get("feed_forward") != "moe":
        out.append("model.moe settings are given but no layer uses a mixture of experts")
    if "moe" in (ext.get("ffn_layout") or []) or model.get("feed_forward") == "moe":
        if "moe" not in ext:
            out.append("a layer uses a mixture of experts: model.moe needs experts and top_k")
    # the plan must be buildable, and a pin must sit on a layer that has attention
    try:
        from types import SimpleNamespace

        components.layer_plan(SimpleNamespace(layers=layers or preset.get("layers") or 1, loop=int(model.get("loop") or 1),
                                              feed_forward=model.get("feed_forward", "gelu")), ext)
    except ValueError as e:
        out.append(str(e))
    out += _pins_on_attention(size, eff, model, ext)
    return out


def _optimizer_problems(eff: dict) -> list[str]:
    """The same Muon completeness rule the spec schema enforces, applied before a charter renders."""
    from nothingup.kernel.spec import MUON_NAMES, MUON_REQUIRED

    name = eff.get("optim.name")
    muon = eff.get("optim.muon")
    if name in MUON_NAMES:
        missing = [
            key
            for key in MUON_REQUIRED
            if not isinstance(muon, dict) or muon.get(key) is None
        ]
        if missing:
            return [
                f"optim.name={name!r} needs optim.muon with {', '.join(MUON_REQUIRED)}; "
                f"missing: {', '.join(missing)}"
            ]
    elif muon is not None:
        return [
            f"optim.muon is set but optim.name is not a Muon optimiser (got {name!r}); "
            "use optim.name='adamw+muon'"
        ]
    return []


# ---------------------------------------------------------------- names and departures


def spec_name(size: str, version: int, arm: str | None = None, seed: int = 1) -> str:
    base = f"{size}@c{version}" + (f"-{arm}" if arm and arm != "base" else "")
    return base + (f"-s{seed}" if seed != 1 else "")


def _field_of(key: str) -> str:
    for prefix, f in SOP_FIELD:
        if key == prefix or key.startswith(prefix):
            return f
    return key


def departures_of(cat: Catalogue, base_dep: list, delta: dict, why: str) -> list:
    """The declared departures of a rendered spec: the version's own, then one for each parameter the arm changes (the
    gate and the ledger read them). The arm's `why` names the reason; a field is declared once."""
    out = copy.deepcopy(base_dep or [])
    seen = {d.get("field") for d in out if isinstance(d, dict)}
    for k in sorted(delta):
        if k.startswith("run."):
            continue
        f = _field_of(k)
        if f in seen:
            continue
        seen.add(f)
        out.append({"field": f, "why": why or f"the arm sets {cat.params[k]['label'] if k in cat.params else k}"})
    return out


# ---------------------------------------------------------------- render


def build_spec(cat: Catalogue, values: dict, delta: dict | None = None, *, seed: int | None = None) -> dict:
    """The parameters written at their paths, in the catalogue's order; null writes nothing. The labels are added by
    `render`. `run.sop` and `run.departures` are retired from new specs (15 November); an imported arm that names one in
    its delta keeps it, so old work renders as it was."""
    from nothingup.viable import charter_catalogue as seedcat

    eff = effective(values, delta)
    delta = delta or {}
    spec: dict = {}
    # 16 November: when a version reads in stages, the stages are the recipe and a flat `data.recipe` beside them is
    # dead config (train.prepare merges the stages and never reads it). It was `lists/ogden-v0.1.csv` on the 21m, which
    # read as though the ship ate Ogden. A version with no stages still needs it.
    staged = bool(eff.get("data.stages"))
    for p in cat.ordered():
        k, path = p["key"], p["spec_path"]
        if not path or k not in eff or eff[k] is None:
            continue
        # retired from new specs, but a version that already carries a value keeps it: an imported spec's
        # sop and departures are hashed into its run id, and the renderer must reproduce them (16 November).
        if k in seedcat.RETIRED_SPEC_FIELDS and k not in delta and not eff.get(k):
            continue
        if k == "data.recipe" and staged and k not in delta:
            continue
        set_path(spec, path, eff[k])
    if seed is not None:
        spec["seed"] = int(seed)
    return _prune(spec)


def render(size: str, version: int, arm: str | None = None, seed: int | None = None, *, cat: Catalogue | None = None,
           values: dict | None = None, delta: dict | None = None, arm_row: dict | None = None) -> dict:
    """The spec of (size, charter version, arm, seed). `values`, `delta` and `arm_row` are read from the store when not
    given. Raises ValueError listing every problem when the spec cannot be written."""
    from nothingup.kernel.models import sizes as size_names
    from nothingup.viable import charter_store

    # 21 November: a size is rendered under its key ("7m", and "6m" before it, is the 9m's name shown; the store, `chartered.size` and the
    # run id keep "9m") and named by the name it is shown by, so a new voyage is `7m@c6-…`. A voyage whose spec was
    # written before the rename keeps its own name and label: re-rendering it writes the same bytes.
    size = size_names.key(size)
    cat = cat or Catalogue.load()
    if values is None:
        values = charter_store.values(size, version)
    if arm and arm != "base" and arm_row is None:
        arm_row = charter_store.arm(size, arm)
    if arm_row is not None and delta is None:
        delta = arm_row.get("delta") or {}
    delta = delta or {}
    problems = validate(cat, size, values, delta)
    if problems:
        raise ValueError("; ".join(problems))
    eff = effective(values, delta)
    seed_used = int(seed) if seed is not None else (eff.get("run.seed") if isinstance(eff.get("run.seed"), int) else 1)
    spec = build_spec(cat, values, delta, seed=seed)
    if "run.departures" not in delta:  # an imported arm carries its own, verbatim, because they are hashed
        from nothingup.viable import charter_catalogue as seedcat

        if values.get("run.departures"):
            pass  # an old version keeps what it wrote: build_spec has already set it
        elif "run.departures" in seedcat.RETIRED_SPEC_FIELDS:
            spec.pop("departures", None)  # retired from new specs
        else:
            deps = departures_of(cat, [], delta, (arm_row or {}).get("why") or "")
            if deps:
                spec["departures"] = deps
            else:
                spec.pop("departures", None)
    a = re.sub(r"@c\d+$", "", (arm_row or {}).get("key") or "base")  # a rebased arm's key carries its version
    called = called_by(size, version, a, seed_used)
    labels = {
        "name": spec_name(called, version, a, seed_used),
        "ship": f"The {called} charter, version {version}" + (f", arm {a}" if a != "base" else ", the base"),
    }
    if arm_row:
        if arm_row.get("name"):
            labels["ship"] = f"The {called} charter, version {version}: {arm_row['name']}"
        if arm_row.get("rigged") or arm_row.get("kind") == "rigged":
            labels["ship"] = "RIGGED · " + labels["ship"]  # the label the `chartered` policy looks for
        if arm_row.get("expect"):
            labels["experiment"] = arm_row["expect"]
        if arm_row.get("why"):
            labels["question"] = arm_row["why"]
    spec.update(labels)
    ch_meta: dict[str, Any] = {"size": size, "version": int(version), "arm": a, "seed": seed_used}
    if arm_row:
        if arm_row.get("model"):
            ch_meta["model"] = arm_row["model"]
        if arm_row.get("base"):
            ch_meta["base"] = arm_row["base"]
        if arm_row.get("kind") in ("hull_experiment", "fitout"):
            ch_meta["kind"] = arm_row["kind"]
    spec["chartered"] = ch_meta
    return {k: spec[k] for k in sorted(spec, key=lambda k: TOP_ORDER.index(k) if k in TOP_ORDER else len(TOP_ORDER))}


def called_by(size: str, version: int, arm: str, seed: int = 1) -> str:
    """The size's name in a voyage's name and label: the name it is shown by ("7m"), unless the voyage was already
    written under its key ("9m@c5-page-leg"), which keeps the name it was born with (21 November)."""
    from nothingup.kernel.models import sizes as size_names

    called = size_names.shown(size)
    if called != size and _born_as(spec_name(size, version, arm, seed)):
        return size
    return called


def _born_as(name: str) -> bool:
    """Whether a spec of this name was already written: a voyage born before a size was renamed keeps its name."""
    from nothingup.viable.s2_coordination import specs

    try:
        # .json too (26 November): the 50m's specs are JSON, and when the 50m became the 70m a re-render of 50m@c22
        # would have named the flagship 70m@c22 as it sailed. The rendered specs left ships/specs/voyages for
        # fleet.run_specs (Stage D.1) and the archive, so look where a spec now lives, not only on disk.
        return specs.spec_exists(f"voyages/{name}")
    except Exception:  # noqa: BLE001
        return False


def hashed(spec: dict) -> str:
    """The spec's canonical form (train.canonical: sorted, labels left out)."""
    from nothingup.kernel import train_mlx as train

    return train.canonical(spec)


# ---------------------------------------------------------------- writing


def to_yaml(spec: dict) -> str:
    import yaml

    ch = spec.get("chartered") or {}
    head = (f"# Rendered from the {ch.get('size')} base version {ch.get('version')}, arm {ch.get('arm')}, seed "
            f"{ch.get('seed')} by thorp/charter_render.py. Do not edit: change the charter and render again.\n")
    return head + yaml.safe_dump(spec, sort_keys=False, width=120, allow_unicode=True)


def write(spec: dict, directory: Path | None = None, *, created_by: str = "charter_render") -> tuple[Path | None, bool]:
    """Persist the rendered `RunSpec` in `fleet.run_specs` (Option A), and optionally export to `directory/<name>.json`.

    Idempotent: re-writing identical canonical settings returns `written=False`. `schema_version` is stamped
    in memory only — `canonical()` excludes it — so no `run_id` moves.
    """
    import contextlib
    import os

    from nothingup.kernel import paths, run_schema
    from nothingup.viable import spec_store, store

    run_schema.ensure(spec)  # stamp schema_version and hold the doc to the shape, in memory
    created_db = False
    if not store.aboard():
        if directory is None:
            _rid, created_db = spec_store.put_spec(spec, created_by=created_by)
        else:
            with contextlib.suppress(Exception):
                _, created_db = spec_store.put_spec(spec, created_by=created_by)

    export_dir = directory or (paths.resolve("specs/voyages") if os.environ.get("NOTHINGUP_EXPORT_SPECS") == "1" else None)
    if export_dir is None:
        return None, created_db

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / f"{spec['name']}.json"
    text = run_schema.json_bytes(spec)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return path, False
    path.write_text(text, encoding="utf-8")
    return path, True


def tokens_per_pass_problem(spec: dict, tokens: int | None) -> str | None:
    """A recipe that would train no step (the 14 November rote-arm bug: 19,031 tokens a pass under a 32,768-token step made
    0 steps over 1,900 passes): the tokens in one pass, times the passes, must reach one step."""
    if not tokens:
        return None
    batch = int(get_path(spec, "optim.batch_tokens", 0) or 0)
    if batch and tokens < batch:
        return (f"a pass of the list holds {tokens:,} tokens, under one {batch:,}-token step: the loop takes its steps a pass "
                f"at a time, so the voyage would train no step however many passes it reads")
    return None


def dumps(o: Any) -> str:
    return json.dumps(o, sort_keys=True, ensure_ascii=False)


def check(spec: dict) -> list[str]:
    """The gate's question of a rendered spec (policy `sop`, thorp/liberty_machine.py): a spec that carries `chartered` is held to
    its charter version, not to the SOP. It is rendered again from (size, version, arm, seed); every value must equal the
    version's or be in the arm's delta, which is to say the two must agree in every key the run id hashes. A spec with no
    `chartered` is not judged here. A charter that cannot be read (the store is down) is refused, never treated as
    agreeing."""
    ch = spec.get("chartered")
    if not ch:
        return []
    if isinstance(ch, dict) and ch.get("launch_id"):
        from nothingup.viable import charter_stages as CS

        return CS.verify_launch_spec(spec)
    from nothingup.kernel import train_mlx as train
    from nothingup.viable import charter_store, ladder, store

    # `train` adds the ladder evaluators before the gate; apply the same addition to the rendered side, or
    # every chartered Ogden voyage looks as if its eval.evaluators were changed by hand.
    ladder.ensure(spec)
    size, version, arm, seed = ch.get("size"), ch.get("version"), ch.get("arm"), ch.get("seed")
    try:
        cat = Catalogue.load()
        try:
            row = charter_store.arm_on(size, arm, int(version))
        except KeyError:  # no charter arm of that name: it may be a ship arm carrying its own delta
            row = None
        if row is None and arm and arm != "base":
            from sqlalchemy import text as _sql

            from nothingup.viable import store as _store

            with _store.session() as _s:
                got = _s.execute(
                    _sql("select delta, name from fleet.ships where role = 'arm' and size = :sz "
                         "and (key = :a or name = :a) limit 1"), {"sz": size, "a": arm}
                ).first()
            if got is not None and got[0]:
                row = {"delta": got[0], "name": got[1], "why": ""}
        charter_store.version_row(size, int(version))
        want = render(size, int(version), arm, seed, cat=cat, arm_row=row,
                      values=charter_store.values(size, int(version)))
        ladder.ensure(want)
    except store.StoreDown as e:
        return [
            f"cannot verify the {size} charter's version {version}: the charter store cannot be read ({e})"
        ]
    except KeyError as e:
        return [f"names the {size} charter's version {version}, which does not exist ({e.args[0] if e.args else e})"]
    except ValueError as e:
        return [f"the {size} charter's version {version} cannot be rendered: {e}"]
    got = json.loads(train.canonical(spec))
    out = _differ(got, json.loads(train.canonical(want)))
    if not out:
        return []
    source = f"the {size} charter's version {version}" + (f", arm {arm}" if arm and arm != "base" else "")
    return [f"is not {source}: {', '.join(out)} differ from what it renders (a value must equal the version's or be in the arm's delta)"]


def _differ(got: dict, exp: dict) -> list[str]:
    """The keys (one level down where both sides are blocks) in which a spec and its rendering disagree."""
    # old specs keep `sop`/`departures`; new specs stop writing them (15 November). `tools` is a leg field:
    # the tool leg must name its eight tools, and they are not a signed charter value.
    # `execution` is the named machine-settings block (kernels, communication, ...).  Everything
    # else, `phases` included, is the recipe and must match the version it was rendered from.
    retired = {"sop", "departures", "tools", "execution"}
    bad = [k for k in sorted(set(got) | set(exp)) if k not in retired and got.get(k) != exp.get(k)]
    out = []
    for k in bad:
        if isinstance(got.get(k), dict) and isinstance(exp.get(k), dict):
            sub = [f"{k}.{x}" for x in sorted(set(got[k]) | set(exp[k])) if got[k].get(x) != exp[k].get(x)]
            out += sub or [k]
        else:
            out.append(k)
    return out
