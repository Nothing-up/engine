"""A voyage's spec, as the card the queue opens (moved out of thorp/dash/server.py, phase 2 of
docs/reports/server-py-refactor-plan.md, 19 November 2026).

`spec_detail(spec, run)` is everything a voyage's spec fixes (the model's shape, its tokeniser, what it reads, its
optimiser and schedule, the scaffold's pins and riddles) and, once it has sailed, its latest readings; with the
helpers only it uses (`_post_training` and `_post_readings` for a leg, `_stage_rows`, `_turn_keys`, `_seeded_index`,
`_shape_params`, `_evaluator_words`) and the state they keep between calls (`_SEEDED`, `_EVAL_WORDS`,
`_SHAPE_PARAMS`, which are only ever changed in place). The launch page, the charter's import and the chat's launch
tool read the same card as the dashboard does.

`spec_detail` is the one public name; the helpers are the module's own.
"""

from __future__ import annotations

import json
import re

from nothingup.kernel import paths
from nothingup.viable import ledger_read

_SHAPE_PARAMS: dict[tuple, dict] = {}


def _shape_params(
    family: str, preset: str | None, vocab: int, context: int, positions: str, kv_heads: int,
    shape: tuple = (None, None, None),
) -> dict:
    """A preset's parameter counts for the shape a spec asks for, built once a shape and kept: the
    queue page opens every voyage's card and all of a class's arms share a shape."""
    key = (family, preset, vocab, context, positions, kv_heads, shape)
    if key not in _SHAPE_PARAMS:
        try:
            from nothingup.kernel.models import registry

            model = registry.build(family, preset, vocab, context, positions, kv_heads=kv_heads,
                                   layers=shape[0], width=shape[1], heads=shape[2])
            _SHAPE_PARAMS[key] = model.parameter_counts()
        except Exception:  # noqa: BLE001  (no MLX on a box, or a preset this code does not know)
            _SHAPE_PARAMS[key] = {}
    return _SHAPE_PARAMS[key]


_SEED_MODES = {  # thorp/train.py: what the inherited weights do during the leg
    "free": "every inherited weight keeps learning",
    "slow": "the inherited weights learn at a reduced rate",
    "freeze": "the inherited weights stay as they were",
}


_TURN_SHAPES = {  # thorp/turns.py pair()
    "marks": "<question>Q<answer>A<end>",
    "plain": "Question: Q / Answer: A",
}


_SEEDED: dict = {"key": None, "by_seed": {}}


_EVAL_WORDS: dict[str, str | None] = {}


def _seeded_index() -> dict[str, list[dict]]:
    """Every fitout spec that is seeded from another voyage, by the seed's name: the legs that follow a
    voyage. Rebuilt only when a spec file changes (the queue page is polled and there are hundreds of specs)."""
    import yaml

    files = sorted(paths.resolve("specs/fitouts").glob("*.yaml"))
    key = (len(files), max((f.stat().st_mtime_ns for f in files), default=0))
    if _SEEDED["key"] != key:
        by_seed: dict[str, list[dict]] = {}
        for f in files:
            try:
                s = yaml.safe_load(f.read_text()) or {}
            except (OSError, ValueError):
                continue
            seed = (s.get("seeded_from") or {}).get("run") if isinstance(s.get("seeded_from"), dict) else None
            if seed:
                by_seed.setdefault(seed, []).append(s)
        _SEEDED.update(key=key, by_seed=by_seed)
    return _SEEDED["by_seed"]


def _evaluator_words(name: str) -> str | None:
    """What an evaluator reads, in its own words: the first sentence of its module's docstring, read from
    the file (never imported: an evaluator pulls in MLX)."""
    if name not in _EVAL_WORDS:
        import ast

        words = None
        try:
            doc = ast.get_docstring(ast.parse((paths.BACKEND / "thorp" / "evaluators" / f"{name}.py").read_text()))
            if doc:
                words = " ".join(doc.split("\n\n")[0].split())
        except (OSError, SyntaxError):
            words = None
        _EVAL_WORDS[name] = words
    return _EVAL_WORDS[name]


def _turn_keys(recipes: list[str]) -> set[int]:
    """The IFEval prompt keys a voyage trains on: its recipes' instruction turns (`local:ifp-m-13` is key 13)."""
    import csv

    keys: set[int] = set()
    for recipe in recipes:
        try:
            with open(paths.resolve(recipe), encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    m = re.fullmatch(r"local:ifp-[a-z]+-(\d+)", str(r.get("text") or ""))
                    if m:
                        keys.add(int(m.group(1)))
        except OSError:
            continue
    return keys


def _stage_rows(data: dict) -> list[dict]:
    """A voyage's stages in the order it reads them, each with its book count (one stage when it names none)."""
    stages = data.get("stages") or [{"name": "content", "recipe": data.get("recipe"), "passes": data.get("passes")}]
    return [
        {"name": s.get("name"), "recipe": s.get("recipe"), "passes": s.get("passes", 1),
         "books": ledger_read.content_version(s.get("recipe")).get("books")}
        for s in stages
    ]


def _post_readings(spec: dict) -> dict:
    """How a leg is judged: when it is read, on which sets, and each evaluator with its own options. For
    the two readings that write answers, how many of the prompts they ask are in the leg's own training
    turns, counted from the lists: a reading on prompts the ship was trained on is not a held-out one."""
    ev = spec.get("eval") or {}
    data = spec.get("data") or {}
    options = ev.get("options") or {}
    every = ev.get("every_steps")
    trained: set[int] | None = None
    rows = []
    for name in ev.get("evaluators") or []:
        opts = options.get(name) if isinstance(options.get(name), dict) else {}
        row = {"name": name, "what": _evaluator_words(name), "options": opts, "seen": None}
        if name in ("answers", "ifeval"):
            if trained is None:
                trained = _turn_keys([s["recipe"] for s in _stage_rows(data) if s.get("recipe")])
            try:
                if name == "answers":
                    held = paths.resolve(str(opts.get("heldout") or "lists/return-heldout-v1.jsonl"))
                    asked = {json.loads(ln)["key"] for ln in held.read_text(encoding="utf-8").splitlines() if ln.strip()}
                    row["seen"] = {"n": len(asked & trained), "of": len(asked), "set": held.name}
                elif trained:
                    row["seen"] = {"n": len(trained), "of": 541, "set": "the official prompts"}
            except (OSError, ValueError, KeyError):
                row["seen"] = None
        rows.append(row)
    return {
        "every_steps": every,
        # train.py reads at `step % every == 0 or step == total`: an interval no voyage reaches is "at the end"
        "when": "once, when it docks" if every and int(every) >= 10**8 else f"every {int(every):,} steps and when it docks" if every else None,
        "sets": ev.get("sets") or [],
        "evaluators": rows,
    }


def _post_training(spec: dict) -> dict:
    """What the post-training does, for the queue's card (11 November, Justin: "in the voyage modal we need
    to see what the posttraining does"). For a leg (a spec with `seeded_from`): the voyage it starts from
    and where that voyage stands, what happens to the inherited weights, whether the scaffold still pulls,
    the turn format, the stages in order and how the leg is read. For any voyage: the legs seeded from it."""
    o = spec.get("optim") or {}
    data = spec.get("data") or {}
    sc = o.get("scaffold") or {}
    seed = spec.get("seeded_from") if isinstance(spec.get("seeded_from"), dict) else None
    out: dict = {"leg": bool(seed), "seed": None, "legs": []}
    if seed:
        row = ledger_read.run_row_by_name(seed.get("run") or "") or {}
        rid = row.get("run_id")
        try:
            seed_spec = json.loads(row.get("spec_json") or "{}")
        except ValueError:
            seed_spec = {}
        mode = seed.get("mode") or "free"
        out["seed"] = {
            "run": seed.get("run"), "mode": mode, "mode_words": _SEED_MODES.get(mode), "at_step": seed.get("step"),
            "status": ("at sea" if row.get("status") == "running" else row.get("status")) if row else None,
            "step": ledger_read.latest_step(rid) if rid else None,
            "total": ledger_read.latest(rid, "plan/total_steps") if rid else None,
            "bpb": ledger_read.latest_bpb(rid) if rid else None,
            "lr": (seed_spec.get("optim") or {}).get("lr"),
        }
        weight = sc.get("weight")
        out["pull"] = {
            "weight": weight, "pins": len(sc.get("heads") or []), "riddles": len(sc.get("riddles") or {}),
            "off": not sc or (weight is not None and float(weight) == 0.0),
        }
        fmt = data.get("turns")
        out["turns"] = {"format": fmt, "shape": _TURN_SHAPES.get(fmt)} if fmt else None
        out["stages"] = _stage_rows(data)
        out["lr"] = o.get("lr")
        out["read"] = _post_readings(spec)
        # the 50m's two abilities, as a leg declares them (12 November, the charter's thinking and tools rows)
        out["thinking"] = spec.get("thinking") or None
        out["tools"] = spec.get("tools") or None
    for leg in _seeded_index().get(spec.get("name") or "", []):
        ld = leg.get("data") or {}
        out["legs"].append({
            "name": leg.get("name"), "ship": leg.get("ship"), "mode": (leg.get("seeded_from") or {}).get("mode") or "free",
            "turns": ld.get("turns"), "lr": (leg.get("optim") or {}).get("lr"), "stages": _stage_rows(ld),
            "evaluators": (leg.get("eval") or {}).get("evaluators") or [],
        })
    return out


def spec_detail(spec: dict, run: dict | None = None) -> dict:
    """Everything a voyage's spec fixes, for the card the queue opens (11 November): the model's shape,
    its tokeniser, what it reads, its optimiser and schedule, the scaffold's pins and riddles, and, once
    it has sailed, its latest readings. Read from the spec, never inferred from the page."""
    from nothingup.kernel.models import registry

    m = spec.get("model") or {}
    o = spec.get("optim") or {}
    data = spec.get("data") or {}
    tok = spec.get("tokeniser") or {}
    sc = o.get("scaffold") or {}
    preset = m.get("preset")
    family = m.get("family") or "gpt"
    vocab = int(tok.get("vocab") or 2048)
    context = int(m.get("context") or 1024)
    positions = m.get("positions") or "learned"
    kv = int(m.get("kv_heads") or 0)
    # a spec may override its preset's layers, width and heads (thorp/train.py build_model); the card shows
    # the shape that sails, not the preset's (12 November: the wide 1m of the hull pair)
    shape = {**(registry.PRESETS.get(preset) or {}), **{k: m[k] for k in ("layers", "width", "heads") if m.get(k)}}
    run_id = (run or {}).get("run_id")
    marks = ledger_read.card_marks() if run_id else {}
    classes = ledger_read.deck_classes() if run_id else {}
    cards = []
    for h in sc.get("heads") or []:
        card = h.get("card")
        entry = {
            "card": card, "layer": h.get("layer"), "head": h.get("head"),
            "hold": h.get("hold"), "fade": h.get("fade"), "release": h.get("release"),
        }
        if run_id and card:
            peak, now = ledger_read.peak_final(run_id, ledger_read.card_metric(card))
            entry.update({
                "mark": marks.get(card), "peak": peak, "now": now,
                "stage": (classes.get(card) or {}).get("stage"),
                "suit": (classes.get(card) or {}).get("suit"),
            })
        cards.append(entry)
    readings = None
    if run_id:
        readings = {
            "step": ledger_read.latest_step(run_id), "loss": ledger_read.latest(run_id, "loss"), "bpb": ledger_read.latest_bpb(run_id),
            "chaining": ledger_read.chaining(run_id),
            "tokens_seen": (run or {}).get("tokens_seen") or ledger_read.latest(run_id, "tokens_seen"),
            "started": (run or {}).get("started"),
            "shapes": {
                "upos": ledger_read.latest(run_id, "shapes/upos_top1"),
                "keyed": ledger_read.latest(run_id, "shapes/keyed_top1"),
            },
            "cards": cards,
        }
    return {
        "model": {
            "family": family, "preset": preset, "kv_heads": kv, "context": context, "positions": positions,
            "layers": shape.get("layers"), "heads": shape.get("heads"), "width": shape.get("width"),
            "stretch": m.get("stretch") or None,
            "params": _shape_params(family, preset, vocab, context, positions, kv,
                                    tuple(m.get(k) for k in ("layers", "width", "heads"))),
        },
        "tokeniser": {
            "kind": tok.get("kind"), "vocab": vocab, "byte_fallback": tok.get("byte_fallback"),
            "train_on": tok.get("train_on"), "symbols": tok.get("symbols") or [],
        },
        "data": {
            "recipe": data.get("recipe"), "passes": data.get("passes"),
            "stages": _stage_rows(data) if data.get("stages") else [],
            "order": data.get("order"), "refuse": data.get("refuse") or [], "clean": data.get("clean"),
            "opt_in": data.get("opt_in"),
        },
        "post": _post_training(spec),
        "optim": {
            "name": o.get("name"), "lr": o.get("lr"), "warmup_steps": o.get("warmup_steps"),
            "schedule": o.get("schedule"), "min_lr_ratio": o.get("min_lr_ratio"),
            "batch_tokens": o.get("batch_tokens"), "grad_clip": o.get("grad_clip"),
            "precision": o.get("precision"), "steps": o.get("steps"),
            "weight_decay": o.get("weight_decay"), "betas": o.get("betas"),
        },
        "scaffold": {
            "weight": sc.get("weight"), "hold": sc.get("hold"), "fade": sc.get("fade"),
            "release": sc.get("release"), "heads": cards, "riddles": sc.get("riddles") or {},
        },
        "content": ledger_read.content_version(data.get("recipe")),
        # what is read and the marks it is judged against (12 November, the charter's bar: curiosity and targets)
        "eval": {"evaluators": (spec.get("eval") or {}).get("evaluators") or [],
                 "light": {"evaluators": ((spec.get("eval") or {}).get("light") or {}).get("evaluators") or []},
                 "targets": (spec.get("eval") or {}).get("targets") or {}},
        "schedule": ledger_read.schedule(spec, run_id or ""),
        "readings": readings,
    }
