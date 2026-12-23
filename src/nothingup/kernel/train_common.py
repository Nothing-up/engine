"""Shared pure-Python training orchestration helpers for both MLX (`train.py`) and CUDA (`train_torch.py`).

Extracts common schedule math, WSD plateau checkpoint calculation, YaRN/ABF context-stretch resolution,
and checkpoint metadata construction so the two training loops cannot drift apart.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import yaml

from nothingup.kernel import paths as _tc_paths
from nothingup.kernel.protocols import lazy_module as _tc_lazy

_ledger = _tc_lazy("nothingup.viable.ledger")
paths = _tc_paths


def wsd_plateau_step(total: int, optim_cfg: dict) -> int | None:
    """Exact step where WSD transitions from stable plateau to cooldown decay (None for non-WSD schedules).

    Saving a checkpoint at this exact step enables cheap multi-branch mid-training / annealing runs
    without re-running the expensive 80-85% pretraining plateau.
    """
    if optim_cfg.get("schedule", "cosine") not in ("wsd", "wsd-slope") or total <= 1:
        return None
    cool = float(optim_cfg.get("cooldown", 0.2))
    return max(1, total - max(1, int(round(cool * total))))


def stretch_schedule(spec: dict, total: int) -> dict | None:
    """Resolve `model.stretch` into `{to, at_step, rope_base, yarn_factor}` (None when disabled)."""
    st = (spec.get("model") or {}).get("stretch") or {}
    if not st.get("to"):
        return None
    to = int(st["to"])
    base_ctx = int((spec.get("model") or {}).get("context") or to)
    at_step = int(round(float(st.get("at", 0.9)) * total))
    ratio = max(1.0, to / max(1, base_ctx))
    # Default YaRN factor = context stretch ratio when rope_base isn't explicitly overridden
    rope_base = float(st["rope_base"]) if st.get("rope_base") is not None else None
    yarn_factor = float(st["yarn_factor"]) if st.get("yarn_factor") is not None else (ratio if rope_base is None else 1.0)
    return {"to": to, "at_step": at_step, "rope_base": rope_base, "yarn_factor": yarn_factor}


def checkpoint_metadata(
    *,
    run_id: str,
    step: int,
    tokens_seen: int,
    wall_seconds: float,
    tokeniser_id: str,
    total_steps: int,
    backend: str,
    extra: dict | None = None,
) -> dict:
    """Canonical `state.json` payload shared across MLX and PyTorch checkpoints."""
    out = {
        "run_id": run_id,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "wall_seconds": float(wall_seconds),
        "tokeniser_id": tokeniser_id,
        "total_steps": int(total_steps),
        "backend": backend,
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------- the loop's shared phases
#
# 27 November: `train._train` (MLX) and `train_torch._train_body` (CUDA) each wrote the phases below in full, and the
# copies had begun to differ. What follows is everything in a voyage's loop that does not touch a tensor library:
# which batches are read, the rows a run opens and closes with, what a step's metrics are called, when a reading
# and a checkpoint fall. Each loop keeps its own model, loss and optimiser step and calls these for the rest.
#
# `thorp.train` is imported inside the functions, not at the top: it imports this module, and tests patch its
# functions (`train.save_checkpoint`, `train.passport_at_end`, ...), so they are looked up when called.


def _T():
    from nothingup.kernel import train_mlx as train

    return train


def _build_mixed_megashards(
    mix_cfg,
    *,
    seed: int,
    batch_tokens: int,
    context: int,
    passes: int,
    rank: int,
    world_size: int,
    total_steps: int | None = None,
    barrier_fn=None,
    rid: str = "",
):
    import os

    from nothingup.kernel import megashards, object_store, paths

    entries: list[tuple[str, str, float]] = []
    if isinstance(mix_cfg, dict):
        for k, v in mix_cfg.items():
            s = str(k)
            w_name = Path(s.rstrip("/")).name or s
            entries.append((w_name, s, float(v)))
    elif isinstance(mix_cfg, list):
        for idx, item in enumerate(mix_cfg):
            if isinstance(item, dict):
                p = item.get("megashards") or item.get("megashards_prefix") or item.get("path")
                if p:
                    s = str(p)
                    w_name = str(item.get("name") or Path(s.rstrip("/")).name or f"wing_{idx}")
                    entries.append((w_name, s, float(item.get("weight", 1.0))))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                s = str(item[0])
                w_name = Path(s.rstrip("/")).name or f"wing_{idx}"
                entries.append((w_name, s, float(item[1])))

    shard_store_uri = (
        os.environ.get("NOTHINGUP_SHARD_STORE") or os.environ.get("NOTHINGUP_OBJECT_STORE") or ""
    ).strip()
    sb_shards = int(os.environ.get("NOTHINGUP_ROLLING_SUPER_BLOCK_SHARDS", "8") or 8)

    def _is_remote(ref: str) -> bool:
        if ref.startswith(("hf://", "az://", "s3://", "file://")):
            return True
        local = paths.resolve(ref)
        return not local.exists() and bool(shard_store_uri)

    if entries and any(_is_remote(ref) for _, ref, _ in entries):
        wings: list[megashards.WingPackSpec] = []
        weights_list: list[float] = []
        cache_ns = rid[:12] if rid else "mixed"
        for idx, (w_name, ref, w_val) in enumerate(entries):
            is_uri = ref.startswith(("hf://", "az://", "s3://", "file://"))
            if is_uri:
                store = object_store.open_store(ref)
                remote_prefix = ""
            elif paths.resolve(ref).exists():
                store = object_store.open_store(f"file://{paths.resolve(ref)}")
                remote_prefix = ""
            else:
                store = object_store.open_store(shard_store_uri)
                remote_prefix = ref.strip("/")
            if store is None:
                raise FileNotFoundError(f"wing megashard store unavailable for {ref!r}")
            cache_dir = paths.data_dir() / "rolling_cache" / cache_ns / f"{idx}_{w_name}"
            wings.append(
                megashards.WingPackSpec(
                    name=w_name,
                    remote_store=store,
                    remote_prefix=remote_prefix,
                    cache_dir=cache_dir,
                    passes=passes,
                    super_block_shards=sb_shards,
                )
            )
            weights_list.append(w_val)
        return megashards.MixedRollingMegashardStream(
            wings,
            weights_list,
            seed=seed,
            batch_tokens=batch_tokens,
            context=context,
            total_steps=total_steps,
            rank=rank,
            world_size=world_size,
            barrier_fn=barrier_fn,
        )

    packs = [
        (
            megashards.MegashardStream(
                paths.resolve(p), seed + i, batch_tokens, context, passes, rank=0, world_size=1
            ),
            w,
        )
        for i, (_, p, w) in enumerate(entries)
    ]
    return megashards.MixedMegashardStream(
        packs, seed, total_steps=total_steps, rank=rank, world_size=world_size
    )


def _mix_refs(mix_cfg) -> list[str]:
    refs: list[str] = []
    if isinstance(mix_cfg, dict):
        refs.extend(str(k) for k in mix_cfg)
    elif isinstance(mix_cfg, list):
        for item in mix_cfg:
            if isinstance(item, dict):
                ref = item.get("megashards") or item.get("megashards_prefix") or item.get("path")
                if ref:
                    refs.append(str(ref))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                refs.append(str(item[0]))
    return refs


def is_rl_spec(spec: dict) -> bool:
    """True when a RunSpec declares a chartered `rl` block (Path B: SimPO / Dr.GRPO / RFT).

    Kept in `train_common` (zero torch dependency) so the stateless CPU coordinator can plan
    and quote RL voyages without importing `rl_runner` / `torch`.
    """
    return spec.get("rl") is not None


def phase_stream_kind(spec: dict) -> str:
    """Which stream implementation `build_stream` will choose for this spec (without opening it).

    Used by the pre-hire gate to reject a phase setting the chosen implementation would discard.
    """
    d = spec.get("data") or {}
    m = spec.get("model") or {}
    stretch = m.get("stretch")
    if isinstance(stretch, dict) and stretch.get("to"):
        return "stretched"
    if isinstance(d.get("mix"), (dict, list)):
        refs = _mix_refs(d["mix"])
        shard_store_uri = (
            os.environ.get("NOTHINGUP_SHARD_STORE") or os.environ.get("NOTHINGUP_OBJECT_STORE") or ""
        ).strip()
        remote = any(
            ref.startswith(("hf://", "az://", "s3://", "file://"))
            or (not paths.resolve(ref).exists() and bool(shard_store_uri))
            for ref in refs
        )
        return "rolling" if refs and remote else "local_mixed"
    if d.get("megashards"):
        ref = str(d["megashards"]).strip()
        shard_store_uri = (os.environ.get("NOTHINGUP_SHARD_STORE") or "").strip()
        remote = ref.startswith(("hf://", "az://", "s3://", "file://")) or (
            not paths.resolve(ref).exists() and bool(shard_store_uri)
        )
        return "rolling_single" if remote else "local_megashard"
    if d.get("stages"):
        return "rows" if d.get("mix") == "rows" else "staged"
    return "plain"


PHASE_STREAM_CAPABILITIES: dict[str, set[str]] = {
    # supported by the class's reconfigure; context and batch_tokens fold into "context"/"batch_tokens"
    "rolling": {"context", "batch_tokens", "weights", "min_span_tokens", "max_span_tokens", "short_replay_frac"},
    "rolling_single": set(),  # one remote pack: RollingMegashardStream has no reconfigure (the mixed one above has)
    "local_mixed": {"context", "batch_tokens", "weights", "min_span_tokens", "max_span_tokens", "atomic_pack"},
    "local_megashard": set(),  # MegashardStream has no reconfigure
    "plain": {"context", "batch_tokens"},
    "rows": {"context", "batch_tokens", "weights"},
    "staged": set(),
    "stretched": set(),
}

_PHASE_FIELD_TO_REQUEST = {
    "mix_weights": "weights",
    "min_span_tokens": "min_span_tokens",
    "max_span_tokens": "max_span_tokens",
    "short_replay_frac": "short_replay_frac",
    "atomic_pack": "atomic_pack",
}


def phase_stream_problems(spec: dict) -> list[str]:
    """Phase settings the chosen data path cannot honour, before a hire or a training step."""
    allowed_by_kind = PHASE_STREAM_CAPABILITIES
    kind = phase_stream_kind(spec)
    allowed = allowed_by_kind.get(kind)
    if allowed is None:
        return []
    m, o = spec.get("model") or {}, spec.get("optim") or {}
    base_ctx = int(m.get("context") or 2048)
    base_batch = int(o.get("batch_tokens") or base_ctx)
    out: list[str] = []
    for idx, phase in enumerate(spec.get("phases") or []):
        if not isinstance(phase, dict):
            continue
        requested: set[str] = set()
        ctx = phase.get("context")
        if ctx is not None and int(ctx) != base_ctx:
            requested.add("context")
        bt = phase.get("batch_tokens")
        if bt is not None and int(bt) != base_batch:
            requested.add("batch_tokens")
        if phase.get("mix_weights"):
            requested.add("weights")
        for key in ("min_span_tokens", "max_span_tokens"):
            if phase.get(key) is not None:
                requested.add(key)
        if phase.get("short_replay_frac") not in (None, 0, 0.0):
            requested.add("short_replay_frac")
        if phase.get("atomic_pack"):
            requested.add("atomic_pack")
        missing = sorted(requested - allowed)
        if missing:
            name = phase.get("name") or f"phase_{idx}"
            out.append(
                f"phase {name!r} asks for {', '.join(missing)}, which the {kind} data path would discard"
            )
    return out


def strip_unsupported_phase_settings(spec: dict) -> list[str]:
    """Remove phase settings the chosen path cannot honour; return dotted paths removed.

    For an import: a locked design can be normalised to what its actual data path supports,
    with every removal named for approval rather than silently discarded at training time.
    """
    allowed = PHASE_STREAM_CAPABILITIES.get(phase_stream_kind(spec))
    if allowed is None:
        return []
    removed: list[str] = []
    for idx, phase in enumerate(spec.get("phases") or []):
        if not isinstance(phase, dict):
            continue
        for field, request in _PHASE_FIELD_TO_REQUEST.items():
            if request in allowed:
                continue
            if field not in phase:
                continue
            # A false/zero value does not request a behaviour; keep or drop it harmlessly.
            value = phase.get(field)
            if value in (None, False, 0, 0.0):
                continue
            phase.pop(field)
            removed.append(f"phases[{idx}].{field}")
    return removed


def _open_megashard_stream(
    ms_spec: str | Path,
    *,
    seed: int,
    batch_tokens: int,
    context: int,
    passes: int,
    rank: int,
    world_size: int,
    barrier_fn=None,
    rid: str = "",
):
    """Open either a local `MegashardStream` or a remote `RollingMegashardStream` (`hf://`, `az://`, `s3://`, `file://`, or `NOTHINGUP_SHARD_STORE`)."""
    import os

    from nothingup.kernel import megashards, object_store, paths

    ms_str = str(ms_spec).strip()
    is_remote_uri = ms_str.startswith(("hf://", "az://", "s3://", "file://"))
    local_dir = None if is_remote_uri else paths.resolve(ms_str)
    shard_store_uri = (os.environ.get("NOTHINGUP_SHARD_STORE") or "").strip()

    if is_remote_uri or (local_dir is not None and not local_dir.exists() and shard_store_uri):
        store = object_store.open_store(ms_str if is_remote_uri else shard_store_uri)
        if store is None:
            raise FileNotFoundError(f"megashards store unavailable for {ms_str!r}")
        remote_prefix = "" if is_remote_uri else ms_str.strip("/")
        cache_key = rid[:12] if rid else (Path(ms_str.rstrip("/")).name or "pack")
        cache_dir = paths.data_dir() / "rolling_cache" / cache_key
        sb_shards = int(os.environ.get("NOTHINGUP_ROLLING_SUPER_BLOCK_SHARDS", "8") or 8)
        return megashards.RollingMegashardStream(
            store,
            remote_prefix,
            cache_dir,
            seed,
            batch_tokens,
            context,
            passes,
            super_block_shards=sb_shards,
            rank=rank,
            world_size=world_size,
            barrier_fn=barrier_fn,
        )

    assert local_dir is not None
    return megashards.MegashardStream(
        local_dir,
        seed,
        batch_tokens,
        context,
        passes,
        rank=rank,
        world_size=world_size,
    )


def build_stream(spec: dict, prep, cards: tuple[int, int] | None = None, barrier_fn=None):
    """The voyage's batches: packed megashards (flat, rolling remote, mixed via `data.mix`, or per-stage `stages[].megashards`),
    else the stages in order, else the one recipe; then the window lengthened for the voyage's end when
    the spec says so (data.stretched). Refuses, before a step, a micro-batch the stretched window cannot divide."""
    from nothingup.kernel import data

    T = _T()
    o, m, d = spec["optim"], spec["model"], spec["data"]
    tok = prep.tokeniser
    books = prep.books()
    families = {b: books[b].family for b in books}
    stages = d.get("stages")
    rank, world_size = cards if cards is not None else (0, 1)
    rid = str(spec.get("name") or "")
    ms_top = d.get("megashards")
    ms_top_remote = bool(ms_top and str(ms_top).strip().startswith(("hf://", "az://", "s3://", "file://")))
    if isinstance(d.get("mix"), (dict, list)) and (cards is not None or not d.get("recipe")):
        stream = _build_mixed_megashards(
            d["mix"],
            seed=spec["seed"],
            batch_tokens=o["batch_tokens"],
            context=m["context"],
            passes=d.get("passes", 1),
            rank=rank,
            world_size=world_size,
            total_steps=d.get("steps"),
            barrier_fn=barrier_fn,
            rid=rid,
        )
    elif ms_top and (cards is not None or ms_top_remote):
        stream = _open_megashard_stream(
            ms_top,
            seed=spec["seed"],
            batch_tokens=o["batch_tokens"],
            context=m["context"],
            passes=d.get("passes", 1),
            rank=rank,
            world_size=world_size,
            barrier_fn=barrier_fn,
            rid=rid,
        )
    elif stages:  # training stages, read in order under one schedule (data.Staged)
        stage_streams = []
        stage_recipes = list(prep.stage_recipes) if prep.stage_recipes else [[] for _ in stages]
        for i, (st, ids) in enumerate(zip(stages, stage_recipes, strict=True)):
            st_ms = st.get("megashards")
            st_ms_remote = bool(st_ms and str(st_ms).strip().startswith(("hf://", "az://", "s3://", "file://")))
            if isinstance(st.get("mix"), (dict, list)):
                stage_streams.append(
                    _build_mixed_megashards(
                        st["mix"],
                        seed=spec["seed"] * 1000 + i,
                        batch_tokens=o["batch_tokens"],
                        context=m["context"],
                        passes=st.get("passes", 1),
                        rank=rank,
                        world_size=world_size,
                        total_steps=st.get("steps"),
                        barrier_fn=barrier_fn,
                        rid=f"{rid}_s{i}" if rid else f"s{i}",
                    )
                )
            elif st_ms and (cards is not None or st_ms_remote):
                stage_streams.append(
                    _open_megashard_stream(
                        st_ms,
                        seed=spec["seed"] * 1000 + i,
                        batch_tokens=o["batch_tokens"],
                        context=m["context"],
                        passes=st.get("passes", 1),
                        rank=rank,
                        world_size=world_size,
                        barrier_fn=barrier_fn,
                        rid=f"{rid}_s{i}" if rid else f"s{i}",
                    )
                )
            else:
                stage_streams.append(
                    data.stream(ids, tok.id, spec["seed"] * 1000 + i, o["batch_tokens"], m["context"], st["passes"], families)
                )
        stream = data.staged(d, stages, stage_streams)
        if stage_streams and all(getattr(s, "pre_sharded", False) for s in stage_streams):
            stream.pre_sharded = True
    else:
        stream = data.stream(
            prep.recipe, tok.id, spec["seed"], o["batch_tokens"], m["context"], d["passes"], families,
            first=prep.first, first_repeats=d.get("first_repeats", 1),
        )  # fmt: skip
    # the window lengthened for the voyage's end, when the spec says so (data.stretched; 12 November, kipling:9)
    stream = data.stretched(stream, spec, tok.id, list(prep.stage_recipes) if stages else [list(prep.recipe)], families)
    if o.get("micro_batch") and (m.get("stretch") or {}).get("to"):
        # the stretch reads a longer window: a micro-batch below it would fail mid-voyage, so refuse it here
        to = int(m["stretch"]["to"])
        T.micro_rows(o, to, max(1, o["batch_tokens"] // to))
    return stream


def checkpoint_state(ckpt, tokeniser_id: str) -> dict:
    """A checkpoint's `state.json`, refused when its tokeniser is not the one this sailing built: a list edited
    under the same run id would otherwise resume the weights on other pieces (11 November, item 3)."""
    import json

    from nothingup.kernel import protocols

    _v_fn = protocols.get_hook("versioning_mod")
    versioning = _v_fn() if _v_fn is not None else None

    st = json.loads((ckpt / "state.json").read_text())
    if versioning is not None and (why := versioning.tokeniser_mismatch(st, tokeniser_id)):
        raise ValueError(why)
    return st


def record_start(
    spec: dict, rid: str, prep, stream, counts: dict, rec, log, *, start: int, hardware: str, handed=None,
    megashards: bool = False,
) -> None:
    """The rows a voyage opens with: its run row as `running`, at step 0 its setup (recipe, library, held-out sets,
    tokeniser, plan; or the megashard pack's manifest), the stages and any transplant, then what the id does not pin
    (provenance) and the run's state with its heartbeat. On several cards only the main card calls this."""
    import json

    from nothingup.kernel import protocols

    _rs_fn = protocols.get_hook("run_state_mod")
    _v_fn = protocols.get_hook("versioning_mod")
    run_state = _rs_fn() if _rs_fn is not None else None
    versioning = _v_fn() if _v_fn is not None else None

    T = _T()
    rec.run(
        {
            "run_id": rid,
            "name": spec.get("name"),
            "ship": spec.get("ship"),
            "spec_json": T.canonical(spec),
            "sop_version": spec.get("sop"),
            "commit": T.git_commit(),
            "hardware": hardware,
            "status": "running",
            "started": None if (rec.get_run(rid) or {}).get("started") else T.now(),
            "corpus_sha": (prep.corpus or {}).get("digest"),
            "corpus_version": (prep.corpus or {}).get("version"),
        }
    )
    if start == 0:
        rec.truncate_after(rid, -1)
        if megashards:
            rec.artifact(rid, 0, "megashards", "", "", json.dumps({k: v for k, v in stream.manifest.items() if k != "books"}))
        else:
            T.record_setup(spec, rid, prep, stream, counts, rec)
        if hasattr(stream, "record"):  # the stages, with the steps each covers
            rec.artifact(rid, 0, "stages", "", "", json.dumps(stream.record()))
        if handed is not None:  # after the step-0 clear-out, or it is wiped (as on 7 November, 08:19)
            rec.artifact(rid, 0, "transplant", "", "", json.dumps(handed))
    # what the id does not pin, written beside it (11 November, item 3); never raises
    if versioning is not None:
        versioning.record_provenance(spec, rid, prep.tokeniser.id, rec, log, start=start)
    # the run's state (with a heartbeat) and its expedition, as rows beside it (11 November, item 11); never raises
    if run_state is not None:
        run_state.started(spec, rid, rec, log)


# ---- the scaffold's riddles and its opening line


def riddle_pools(riddle_cfg: dict, tok, context: int) -> dict:
    """Each riddle's pool of composed items; refused when an item is longer than the context."""
    if not riddle_cfg:
        return {}
    from nothingup.kernel import riddles

    makers = {"comparator": riddles.comparator_items, "bridge": riddles.bridge_items}

    def maker(k, r):  # the Bridge in all four relations, by `kinds: all` (2026-11-08, after leg 0)
        return riddles.bridge_items_all if k == "bridge" and r.get("kinds") == "all" else makers[k]

    pools = {k: maker(k, r)(tok, int(r.get("pool", 2048)), seed=int(r.get("seed", 1))) for k, r in riddle_cfg.items()}
    for k, pool in pools.items():
        if pool["tokens"].shape[1] > context:
            raise ValueError(f"the {k} riddle's items run to {pool['tokens'].shape[1]} pieces, past the context ({context})")
    return pools


def scaffold_line(sc: dict, sample, riddle_cfg: dict, pools: dict) -> str:
    """The log's one line on a metre scaffold: which heads, how long it holds, how it lets go."""
    where = ", ".join(f"{h['card']} on layer {h['layer']} head {h['head']}" for h in sc.get("heads") or [])
    until = f"faded out by {sc['fade']}" if sc.get("fade") is not None else "never released"
    if sc.get("floor"):
        until += f" to a floor of {sc['floor']}"
    if sc.get("release") is not None:
        until += f", released (weight 0) from {sc['release']}"
    return (
        f"metre scaffold: {where}; weight {sc.get('weight', 1.0)} to {sc.get('hold', 0)} of the voyage, {until}"
        + (f"; read on {sample['windows']} windows of {sample['length']}" if sample else "")
        + "".join(
            f"; riddle {k} on layer {r['layer']}" + (f" head {r['head']}" if "head" in r else " (logit lens)")
            + f", {len(pools[k]['q'])} composed items"
            for k, r in riddle_cfg.items()
        )
    )  # fmt: skip


def scaffold_staged(sc, riddle_cfg: dict) -> bool:
    """Whether any pinned head or riddle starts later than the voyage does (`from`)."""
    return bool(sc) and (any("from" in h for h in sc.get("heads") or []) or any("from" in r for r in riddle_cfg.values()))


# ---- a step's metrics


def step_vals(loss: float, lr: float, seconds: float, used: int, tokens_seen: int) -> dict:
    """The five values every step writes."""
    return {"loss": loss, "lr": lr, "step_ms": seconds * 1000, "tokens_per_s": used / seconds, "tokens_seen": tokens_seen}


def scaffold_vals(
    vals: dict, sc: dict, *, step: int, total: int, sw: float, hw_list: list, staged: bool, parts: list, idle: bool,
    probing: bool, riddle_cfg: dict,
) -> None:
    """The scaffold's weight, how far the heads are from its pattern, and the phase (0 metre, 1 fade, 2 content,
    3 release), written into `vals`. `step` is the count after this step; `parts` the loss's parts as floats."""
    T = _T()
    vals["scaffold/weight"] = sw
    for h, w in zip(sc.get("heads") or [], hw_list, strict=False):
        vals[f"scaffold/weight/{h['card']}"] = w
    if staged:
        vals["scaffold/started"] = float(sum(T.scaffold_on(step - 1, total, sc)))
    if not idle:  # a plain step computed no distance (train.pull_idle): nothing to write (the read steps still write it)
        vals["scaffold/loss"] = parts[0]
        for key, v in zip(("comparator", "bridge"), parts[1:3], strict=True):
            if key in riddle_cfg:
                vals[f"scaffold/riddle/{key}"] = v
    if probing:
        vals["scaffold/probe"] = 1.0 if T.probe_at(step - 1, total, sc) else 0.0
        for h, v in zip(sc.get("heads") or [], parts[3:], strict=False):
            vals[f"scaffold/distance/{h['card']}/l{h['layer']}h{h['head']}"] = v
    vals["scaffold/phase"] = float(("metre", "fade", "content", "release").index(T.scaffold_phase(step - 1, total, sc)))


class Sieves:
    """The per-group norms at each record (every METRICS_EVERY steps): the push is the gradient, the size is the
    weights, the move is what the optimiser made of the push since the last record, and the heading (2026-11-07) is
    the cosine between this window's move and the last one's: near 1 the tacks keep one angle, near 0 they wander,
    below 0 they come about.

    It holds the weights as they stood at the last record. `total(t)` is one array's sum as a float; `keep(flat)`
    is what must be held of the weights until the next record (a copy, where the library updates them in place)."""

    def __init__(self, groups: dict, flat: dict, step: int, total, keep=lambda flat: flat):
        self.groups, self.total, self.keep = groups, total, keep
        self.prev_flat, self.prev_step = keep(flat), step
        self.prev_delta: dict = {}

    def read(self, vals: dict, step: int, grads: dict, flat: dict) -> None:
        """Write the groups' norms into `vals`; `grads` and `flat` are the step's gradient and weights by name."""
        import math

        every = _T().METRICS_EVERY
        total, prev_flat, prev_delta = self.total, self.prev_flat, self.prev_delta

        def sq(t) -> float:
            return total(t * t)

        moved = step - self.prev_step == every
        cur = self.keep(flat)
        for g, prefix in self.groups.items():
            keys = [k for k in cur if k.startswith(prefix)]
            vals[f"grad_norm/{g}"] = math.sqrt(sum(sq(grads[k]) for k in keys if k in grads))
            pn = math.sqrt(sum(sq(cur[k]) for k in keys))
            vals[f"param_norm/{g}"] = pn
            if moved:
                un = math.sqrt(sum(sq(cur[k] - prev_flat[k]) for k in keys))
                vals[f"update_norm/{g}"] = un
                vals[f"update_ratio/{g}"] = un / pn if pn else 0.0
                if prev_delta and all(k in prev_delta for k in keys):
                    dot = sum(total((cur[k] - prev_flat[k]) * prev_delta[k]) for k in keys)
                    pdn = math.sqrt(sum(sq(prev_delta[k]) for k in keys))
                    if un and pdn:
                        vals[f"heading/{g}"] = dot / (un * pdn)
        if step % every == 0:
            self.prev_delta = {k: cur[k] - prev_flat[k] for k in cur if k in prev_flat} if moved else {}
            self.prev_flat, self.prev_step = cur, step


class BookLoss:
    """The loss per book: window losses summed per recipe book since the last record."""

    def __init__(self):
        self.loss: dict[int, float] = {}
        self.n: dict[int, int] = {}

    def add(self, book_index: list, per_window: list) -> None:
        for bi, lw in zip(book_index, per_window, strict=True):
            self.loss[bi] = self.loss.get(bi, 0.0) + lw
            self.n[bi] = self.n.get(bi, 0) + 1

    def flush(self, vals: dict, book_ids) -> None:
        for bi, n in self.n.items():
            vals[f"loss/book/{book_ids[bi]}"] = self.loss[bi] / n
        self.loss, self.n = {}, {}


def data_vals(vals: dict, stream, batch, books: BookLoss) -> None:
    """What the step read, at a record: its stage, the share of each family, and the loss per book since the last."""
    if hasattr(stream, "stages"):
        vals["stage"] = float(batch.stage)
    for fam, frac in batch.family_mix(stream.families).items():
        vals[f"data/family/{fam}"] = frac
    books.flush(vals, stream.book_ids)


# ---- readings, milestones and checkpoints


# `checkpoint.every_minutes` (16 December, audit finding 8): the work a preemption loses is the time since the last
# checkpoint, which `every_steps` fixes only on one card at one speed. The trainer measures the voyage's seconds a step
# and tightens the steps between checkpoints to fit the minutes; every caller of `checkpoint_due` (the trainer's save, the
# readings that need the weights, the zero-1 engine's gather) reads the same effective number, and all cards are given the
# main card's, so none is left at a collective the others walked past.
_EFFECTIVE_CKPT_EVERY: dict[str, int | None] = {"steps": None}
CKPT_RETUNE_STEPS = 100  # how often the trainer re-reads the pace


def checkpoint_every(spec: dict) -> int:
    """Steps between checkpoints now: the time rule's, when it has tightened the spec's `every_steps`, else the spec's."""
    return int(_EFFECTIVE_CKPT_EVERY["steps"] or spec["checkpoint"]["every_steps"])


def set_effective_checkpoint_every(n: int | None) -> None:
    _EFFECTIVE_CKPT_EVERY["steps"] = int(n) if n else None


def checkpoint_minutes(spec: dict) -> float | None:
    """The minutes between checkpoints the voyage asks for: the spec's `checkpoint.every_minutes`, else the box's
    `NOTHINGUP_CHECKPOINT_EVERY_MIN` (the charter sets it on interruptible hires), else none."""
    raw = (spec.get("checkpoint") or {}).get("every_minutes")
    if raw in (None, ""):
        raw = os.environ.get("NOTHINGUP_CHECKPOINT_EVERY_MIN")
    try:
        m = float(raw) if raw not in (None, "") else 0.0
    except (TypeError, ValueError):
        return None
    return m if m > 0 else None


def steps_for_minutes(minutes: float, step_s: float | None, configured_every: int) -> int | None:
    """The steps between checkpoints that fit `minutes` at `step_s` seconds a step, when that is fewer than the spec's
    `every_steps` (the time rule only ever tightens the interval); None when it is not, or the pace is unknown."""
    if not step_s or step_s <= 0:
        return None
    eff = max(1, int(minutes * 60.0 / step_s))
    return eff if eff < int(configured_every) else None


def checkpoint_due(spec: dict, step: int, total: int) -> bool:
    # a `keep_every` step is always written: retention can only keep what was saved, and a timed cadence
    # would pass it by
    keep = int((spec.get("checkpoint") or {}).get("keep_every") or 0)
    return step % checkpoint_every(spec) == 0 or step == total or bool(keep and step and step % keep == 0)


def read_voyage(spec: dict, rid: str, step: int, total: int, model, prep, rec, log, offline: list, master, buf,
                defer_all: bool = False) -> dict | None:  # fmt: skip
    """The reading that falls at this step, if one does: the full evaluators every `eval.every_steps` and at the
    end, else the light ones (`eval.light`, 2026-11-07: only the cheap evaluators, so a lean run can still be
    watched forming). The step's metrics are flushed first, so the evaluation, and anyone reading the store
    meanwhile, sees every step before it. None when no reading falls here.

    `defer_all` (the torch loop's NOTHINGUP_DEFER_ALL_EVALS=1 on several cards, 27 November): a reading before the last
    names every one of its evaluators offline, so none runs here and all are recorded for `thorp score`; the other
    cards never wait at a collective while the main card evaluates. The last reading stays in the loop."""
    light = spec["eval"].get("light")  # {"every_steps": N, "evaluators": [...]}, optional
    if step % spec["eval"]["every_steps"] == 0 or step == total:
        names = spec["eval"]["evaluators"]
    elif light and step % light["every_steps"] == 0:
        names = light["evaluators"]
    else:
        return None
    buf.flush()
    if defer_all and step != total:
        offline = list(names)
    return _T().evaluate_in_loop(
        spec, rid, step, model, prep, rec, log, names, offline, checkpoint_due(spec, step, total), master,
        last=step == total,
    )  # fmt: skip


def score_unread(spec: dict, rid: str, step: int, model, prep, rec, log) -> None:
    """`ce_bpb` on the books named in `eval.sets`, at a kept checkpoint of a charter stage. Only the cheap
    held-out loss: the generative evaluators keep their own schedule. A stage that names no unread set says
    so once. A run with no launch row reads on its own schedule, as before."""
    if launch_id_of(spec) is None:
        return
    ev = spec.get("eval") or {}
    if not ev.get("sets"):
        if rid not in _UNSCORED:
            _UNSCORED.add(rid)
            alert(log, "progress_unscored", f"run {rid[:12]}: its charter stage names no unread set (eval.sets), "
                  "so progress is only the training loss")  # fmt: skip
        return
    every = int(ev.get("every_steps") or 0)
    if "ce_bpb" in (ev.get("evaluators") or []) and every and step % every == 0:
        return  # the reading that fell at this step has already scored it
    only = {**spec, "eval": {**ev, "evaluators": ["ce_bpb"]}}
    _T().run_evaluators(only, rid, step, model, prep, rec, log, total=False)


_UNSCORED: set[str] = set()


def judge_milestones(ms, step: int, latest: dict | None, judged: set, rid: str, rec, log) -> str | None:
    """The voyage's milestones judged on this reading; the reason to recall it, if a missed one asks for that.
    A bug in a milestone must never cost a night's training: it is reported and the voyage sails on (the gate that
    stops a run is policy, not bookkeeping)."""
    if not (ms and latest):
        return None
    from nothingup.kernel import milestones

    try:
        verdicts = milestones.check(ms, step, latest, judged)
        if verdicts:
            milestones.record(verdicts, rid, rec, log)
            return milestones.recall_reason(verdicts)
    except Exception as e:  # noqa: BLE001
        log(f"milestones: {e.__class__.__name__}: {e}")
    return None


# ---- how a voyage ends. Each returns what `train` returns; `main` is False on a card that is not the main one,
# which writes nothing.


def end_stopped(rid: str, rec, log, *, step: int, signal, tokens_seen: int, wall: float, checkpoint: str, main: bool = True) -> dict:
    """Stopped by a signal, at a checkpoint, to be resumed."""
    if main:
        from nothingup.kernel import protocols

        _rs_fn = protocols.get_hook("run_state_mod")
        run_state = _rs_fn() if _rs_fn is not None else None

        status = f"stopped: {signal} at step {step}"
        rec.run({"run_id": rid, "status": status, "tokens_seen": tokens_seen, "wall_minutes": wall / 60, "commit": _T().git_commit()})
        log(f"stopped at step {step} by {signal}: checkpointed, to resume from {checkpoint}")
        if run_state is not None:
            run_state.ended(rid, status, rec, log)  # item 11's state row
    return {"run_id": rid, "step": step, "status": "stopped", "signal": signal}


def end_recalled(rid: str, rec, log, *, step: int, reason: str, tokens_seen: int, wall: float, main: bool = True) -> dict:
    """Recalled by a missed milestone, at a checkpoint."""
    if main:
        from nothingup.kernel import protocols

        _rs_fn = protocols.get_hook("run_state_mod")
        run_state = _rs_fn() if _rs_fn is not None else None

        T = _T()
        rec.run({"run_id": rid, "finished": T.now(), "status": f"recalled: {reason}", "tokens_seen": tokens_seen,
                 "wall_minutes": wall / 60, "commit": T.git_commit()})  # fmt: skip
        log(f"recalled at step {step}: {reason}")
        if run_state is not None:
            run_state.ended(rid, f"recalled: {reason}", rec, log)
    return {"run_id": rid, "step": step, "status": "recalled", "reason": reason}


def end_finished(rid: str, rec, log, *, step: int, tokens_seen: int, wall: float, main: bool = True) -> dict:
    """Every step read: the run row closed, then the passport's word on whether it finished."""
    if main:
        from nothingup.kernel import protocols

        _rs_fn = protocols.get_hook("run_state_mod")
        run_state = _rs_fn() if _rs_fn is not None else None

        T = _T()
        rec.run({"run_id": rid, "finished": T.now(), "status": "finished", "tokens_seen": tokens_seen,
                 "wall_minutes": wall / 60, "commit": T.git_commit()})  # fmt: skip
        log(f"finished {rid}: {tokens_seen} tokens in {wall / 60:.1f} min")
        ending = T.passport_at_end(rid, rec, log)
        if ending["status"] != "finished":
            rec.run({"run_id": rid, "status": ending["status"]})
            return {"run_id": rid, "step": step, "status": ending["status"], "why": ending["why"]}
        if run_state is not None:
            run_state.ended(rid, "finished", rec, log)
    return {"run_id": rid, "step": step, "status": "finished"}


def scaffold_setup(sc, tok, context: int, model, log, flags_of) -> tuple:
    """What a metre scaffold needs before the first step: (picks, flags, sample, riddle_cfg, pools, probing).

    `picks` are the pinned heads by layer; `flags` the metre's flags, built by `flags_of()` on the loop's own tensor
    library and only when a pinned card reads them; `sample` is {windows, length} when the pull is read on part of
    the batch (the full deck); `probing` is the probe phase. With no scaffold every one of them is empty."""
    if not sc:
        return None, None, None, {}, {}, False
    T = _T()
    T.check_scaffold(sc, model.cfg.layers, model.cfg.heads)
    picks = T.scaffold_picks(sc) if sc.get("heads") else None
    probing = bool(picks and sc.get("probes"))
    flags = flags_of() if any(h["card"] in T.KEYED or h["card"] == "rare_word" for h in sc.get("heads") or []) else None
    sample = sc.get("sample")
    riddle_cfg = sc.get("riddles") or {}
    pools = riddle_pools(riddle_cfg, tok, context)
    log(scaffold_line(sc, sample, riddle_cfg, pools))
    return picks, flags, sample, riddle_cfg, pools, probing


# ---------------------------------------------------------------- Shared pure-Python trainer utilities
# (Extracted from train_mlx.py in Phase 3 so train_torch.py has zero coupling to train_mlx.py)


def reader(*a, **k):
    return _ledger.reader(*a, **k)


CHECKPOINT_KINDS = ("checkpoint", "plateau_checkpoint", "phase_boundary_checkpoint")


def already_sailed(spec_or_rid: dict | str, rec=None) -> bool:
    """Whether this run id has really trained before: tokens read, or a checkpoint on record.

    A run row alone proves nothing. The coordinator writes one into every box's ledger before step 1
    (`s2_coordination.charter.papers`), and a voyage refused before it trains leaves one behind.
    A failed read answers False, so a store outage never looks like an existing run.
    """
    try:
        rid = spec_or_rid if isinstance(spec_or_rid, str) else run_id(spec_or_rid)
        r = rec if rec is not None else reader()
        row = r.get_run(rid)
        if row is None:
            return False
        if int(row.get("tokens_seen") or 0) > 0:
            return True
        return any(r.latest_artifact_text(rid, kind) is not None for kind in CHECKPOINT_KINDS)
    except Exception:  # noqa: BLE001 - "not known to have trained" means no legacy path
        return False


def launch_id_of(spec: dict) -> str | None:
    """The launch row a spec was generated from, or None for a spec that predates launch rows."""
    ch = spec.get("chartered")
    return str(ch["launch_id"]) if isinstance(ch, dict) and ch.get("launch_id") else None


def legacy_resume_allowed(spec: dict, rec=None) -> bool:
    """Whether this spec may keep its historical behaviour: a run that predates enforcement and has trained.
    A run generated from a launch row passed every check at launch, so it is always held to them."""
    return launch_id_of(spec) is None and already_sailed(spec, rec)


def alert(log, kind: str, message: str) -> None:
    """Something we must hear about mid-run. The line in the run's log is what the coordinator reads off a
    hired box (`charter_poll.forward_box_alerts`); at home it is also sent through S2's alarm."""
    log(f"ALERT {kind}: {message}")
    if os.environ.get("NOTHINGUP_SHIP_LOG") == "1":
        return  # aboard there is nobody to tell: home reads the line
    from nothingup.kernel import protocols

    fn = protocols.get_hook("alert_fn")
    if fn is not None:
        with contextlib.suppress(Exception):  # an alarm must not be what stops the run
            fn(message, kind=kind, severity="error", dedupe=f"{kind}:{message[:60]}")


METRICS_EVERY = 50


def load_spec(path: str | Path) -> dict:
    """A run document, from a `.json` or a legacy `.yaml` envelope.

    JSON is the format now (18 November); the YAML path stays so the pre-existing fleet still reads.
    The shape is checked before the id is computed, so a malformed document refuses the queue rather
    than failing at step forty.
    """
    from nothingup.kernel import protocols, run_schema

    resolved = paths.resolve(path)
    if resolved.exists():
        if str(resolved).endswith(".json"):
            spec = json.loads(Path(resolved).read_text(encoding="utf-8"))
        else:
            with open(resolved, encoding="utf-8") as f:
                spec = yaml.safe_load(f)
    else:
        _ss_fn = protocols.get_hook("spec_store_mod")
        spec = _ss_fn().get_spec(str(path)) if _ss_fn is not None else None
        if spec is None:
            raise FileNotFoundError(f"No such spec file or fleet.run_specs row: {resolved}")

    try:
        run_schema.ensure(spec)  # the document's shape, before the id is computed
    except run_schema.SchemaError:
        # An optimiser written before this rule may say `adamw+muon` without its settings. That spec
        # is a live run's history, not a recipe: only its already-sailed run id may load it, and
        # only with a warning. A new run (or a doc with any other shape error) is still refused.
        if not run_schema.legacy_muon_only(spec) or not legacy_resume_allowed(spec):
            raise
        run_schema.ensure(spec, allow_legacy_muon=True)
        warnings.warn(
            f"run {run_id(spec)} ({spec.get('name')}) is already in the ledger: loading its legacy "
            "optim.muon block with the old defaults so it can resume. It cannot be launched as a new run.",
            RuntimeWarning,
            stacklevel=2,
        )
    _lad_fn = protocols.get_hook("ladder_mod")
    if _lad_fn is not None:
        _lad_fn().ensure(spec)  # the Ogden/Kipling measurement contract, before the id is computed
    return spec


from nothingup.kernel.spec import NOT_HASHED, canonical  # noqa: E402, F401
from nothingup.kernel.spec import run_id as run_id  # noqa: E402, F401, F811


def set_name(list_path: str) -> str:
    return Path(list_path).stem


_hardware: str | None = None


def hardware() -> str:
    global _hardware
    if _hardware is None:
        try:
            out = subprocess.run(
                ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            j = json.loads(out)
            hw = j["SPHardwareDataType"][0]
            gpu = (j.get("SPDisplaysDataType") or [{}])[0]
            parts = [
                hw.get("machine_name", ""),
                hw.get("chip_type", ""),
                hw.get("number_processors", ""),
                f"{gpu.get('sppci_cores', '?')} GPU cores",
                hw.get("physical_memory", ""),
            ]
            _hardware = " · ".join(str(p) for p in parts if p)
        except Exception as e:  # noqa: BLE001
            _hardware = f"unknown ({e.__class__.__name__})"
    return _hardware


class Log:
    def __init__(self, path: Path | None):
        self.f = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")  # noqa: SIM115

    def __call__(self, *a):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a)
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


def _checkpoint_tokeniser(rid: str) -> str | None:
    """The tokeniser a voyage's latest checkpoint was written with, if it has one."""
    try:
        ck = latest_checkpoint(rid)
        return json.loads((ck / "state.json").read_text()).get("tokeniser_id") if ck else None
    except Exception:  # noqa: BLE001
        return None


def checkpoint_root(rid: str) -> Path:
    return paths.checkpoints_dir() / rid


def latest_checkpoint(rid: str) -> Path | None:
    root = checkpoint_root(rid)
    if not root.exists():
        return None
    # step-N only: a half-written step-N.tmp (a crash between state.json and the rename) or a pruned
    # .step-N.pruned is never a checkpoint (11 November). A checkpoint a resume can actually use needs the
    # optimizer state too: the home keeps weights+state only (the poll sync excludes the optimizer to save the
    # uplink), so a copy without it is not offered — a box resuming from it died on the missing file (1 December).
    done = [
        p
        for p in root.glob("step-*")
        if p.name[5:].isdigit()
        and (p / "state.json").exists()
        and (p / "optimizer.safetensors").exists()
    ]
    return max(done, key=lambda p: int(p.name[5:]), default=None)


def retention(spec: dict) -> tuple[int, int] | None:
    """(keep_last, keep_every) from the spec's checkpoint block, or None to keep every checkpoint. keep_last is
    at least 1 (1 when only keep_every is given); keep_every 0 keeps no milestones."""
    c = spec.get("checkpoint") or {}
    if c.get("keep_last") is None and c.get("keep_every") is None:
        return None
    return max(1, int(c.get("keep_last") or 1)), max(0, int(c.get("keep_every") or 0))


def checkpoint_steps(rid: str) -> list[int]:
    """The steps of a run's complete checkpoints (state.json written), oldest first."""
    root = checkpoint_root(rid)
    if not root.exists():
        return []
    return sorted(
        int(p.name[5:]) for p in root.glob("step-*") if p.name[5:].isdigit() and (p / "state.json").exists()
    )


def _voyages_waiting() -> list[dict]:
    """The specs of every voyage queued or at sea at home, read from the queue store + `fleet.run_specs`."""
    from nothingup.kernel import protocols

    hook = protocols.get_hook("voyages_waiting")
    return hook() if hook is not None else []


def plateau_steps(rid: str) -> set[int]:
    """The steps of a run's plateau checkpoints (state.json says `plateau: true`): the last step at the peak rate of
    a WSD voyage, the parent every later leg branches from (26 November). Kept whatever the retention, whether or not a
    voyage is waiting on it yet."""
    out: set[int] = set()
    for s in checkpoint_steps(rid):
        try:
            st = json.loads((checkpoint_root(rid) / f"step-{s}" / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(st, dict) and st.get("plateau"):
            out.add(s)
    return out


def pinned_steps(rid: str, name: str | None = None, specs: list[dict] | None = None) -> set[int]:
    """The steps of this run a queued or at-sea voyage reads by step: a `seeded_from` naming the run (by id or
    by its name; by name it may mean another run of that name, so it is kept to be safe) with a `step`."""
    specs = _voyages_waiting() if specs is None else specs
    out: set[int] = set()
    for s in specs:
        seed = s.get("seeded_from") or {}
        ref = str(seed.get("run") or "")
        if seed.get("step") is not None and ref and (ref == rid or (name and ref == name)):
            out.add(int(seed["step"]))
    return out


def phase_boundary_steps(rid: str) -> set[int]:
    """Checkpoint steps tagged `phase_boundary: true` in `state.json` (pinned for multi-seed branching & soup)."""
    out: set[int] = set()
    for s in checkpoint_steps(rid):
        p = checkpoint_root(rid) / f"step-{s}" / "state.json"
        if not p.exists():
            continue
        try:
            st = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if st.get("phase_boundary"):
            out.add(s)
    return out


def prune_plan(rid: str, keep_last: int, keep_every: int, pinned: set[int] | frozenset[int] = frozenset()) -> list[Path]:
    """The checkpoints retention would delete: neither among the newest `keep_last`, nor a multiple of
    `keep_every`, nor pinned, nor the newest, nor a plateau (`plateau_steps`), nor a phase boundary."""
    steps = checkpoint_steps(rid)
    keep = set(steps[-max(1, keep_last) :]) | set(pinned) | plateau_steps(rid) | phase_boundary_steps(rid)
    if keep_every:
        keep |= {s for s in steps if s % keep_every == 0}
    return [checkpoint_root(rid) / f"step-{s}" for s in steps if s not in keep]


def unscored_steps(rid: str, look) -> set[int]:
    """The steps whose evaluators the loop deferred (eval.offline, item 5) and `thorp score` has not yet all
    scored: a checkpoint step among them is the weights `thorp score` will read, so it is kept until then."""
    plan = offline_plan(rid, look)
    return {s for s, names in plan.items() if not set(names) <= scored_at(rid, s, look)}


def prune_checkpoints(rid: str, keep_last: int, keep_every: int, apply: bool = False, name: str | None = None,
                      look=None) -> list[Path]:  # fmt: skip
    """The checkpoints of `rid` that retention deletes, deleted when `apply`. Kept besides: a step a waiting
    voyage seeds from, and a step whose deferred evaluators are not yet scored (read from `look`, the ledger in
    hand, else the reader). Each is first renamed out of the `step-*` pattern, so a half-deleted one is never
    read as a checkpoint."""

    # a step whose upload to the bucket is not committed is the only copy: it stays until it is (audit finding 2)
    from nothingup.kernel import object_store

    pinned = (
        pinned_steps(rid, name)
        | unscored_steps(rid, look if look is not None else reader())
        | object_store.unconfirmed_steps(rid)
    )
    doomed = prune_plan(rid, keep_last, keep_every, pinned)
    if apply:
        for d in doomed:
            gone = d.with_name(f".{d.name}.pruned")
            d.rename(gone)
            shutil.rmtree(gone)
    return doomed


def retain(spec: dict, rid: str, log, look=None) -> None:
    """After a checkpoint is written: delete what the spec's retention does not keep. Never raises (a failed
    prune keeps every checkpoint, and costs disk, not the voyage)."""
    r = retention(spec)
    if r is None:
        return
    try:
        gone = prune_checkpoints(rid, *r, apply=True, name=spec.get("name"), look=look)
        if gone:
            log(f"checkpoints: pruned {', '.join(d.name for d in gone)} (keep_last {r[0]}, keep_every {r[1]})")
    except Exception as e:  # noqa: BLE001
        log(f"checkpoints: none pruned ({e.__class__.__name__}: {e})")


class Stop:
    """The flag a signal raises while a voyage trains."""

    def __init__(self):
        self.signal: str | None = None
        self.again: list[str] = []  # signals that came after the first, ignored
        self.log = None


_stops: list[Stop] = []


def stop_flag() -> Stop:
    """The flag the training loop in hand reads: the one `stoppable` set, or one no signal will raise."""
    return _stops[-1] if _stops else Stop()


class stoppable:
    """While inside, SIGTERM and SIGHUP raise `stop_flag()` instead of ending the process."""

    def __enter__(self) -> Stop:
        import signal
        import threading

        flag, self.old = Stop(), {}

        def say(text: str) -> None:
            with contextlib.suppress(Exception):  # a print inside a print is a RuntimeError: never raise here
                if flag.log:
                    flag.log(text)

        def handler(signum, frame):
            name = signal.Signals(signum).name
            if flag.signal:
                flag.again.append(name)
                say(f"{name} again, while stopping on {flag.signal}: ignored until the checkpoint is written")
                return
            flag.signal = name
            say(f"{name}: the step under way finishes, then a checkpoint, then the voyage stops")

        if threading.current_thread() is threading.main_thread():
            for sig in (s for s in (signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None):
                self.old[sig] = signal.signal(sig, handler)
        _stops.append(flag)
        return flag

    def __exit__(self, *exc) -> None:

        _stops.pop()
        for sig, was in self.old.items():
            signal.signal(sig, was)


def lr_at(step: int, total: int, o: dict) -> float:
    lr, warm, floor = o["lr"], o["warmup_steps"], o["lr"] * o["min_lr_ratio"]
    if step < warm:
        return lr * (step + 1) / warm
    sched = o.get("schedule", "cosine")
    if sched in ("wsd", "wsd-slope"):
        # warm-up, hold (or gentle 1.0 -> 0.5 glide for `wsd-slope`), then 1 - sqrt(progress) cooldown
        # (Hägele et al. 2024; 30 November `wsd-slope` to prevent late-plateau Muon oscillation stalls)
        cool = float(o.get("cooldown", 0.2))
        start = total - max(1, int(round(cool * total)))
        plateau_end = max(floor, 0.5 * lr) if sched == "wsd-slope" else lr
        if step < start:
            if sched == "wsd-slope":
                p_prog = min(1.0, max(0.0, (step - warm) / max(1, start - warm)))
                return lr - (lr - plateau_end) * p_prog
            return lr
        prog = min(1.0, (step - start) / max(1, total - start))
        return floor + (plateau_end - floor) * (1 - math.sqrt(prog))
    if sched != "cosine":
        return lr
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return floor + (lr - floor) * 0.5 * (1 + math.cos(math.pi * prog))


def scheduled_lr(o: dict, curriculum, at: int, total: int) -> float:
    """The rate step `at` trains at: the phases' schedule when there is a curriculum, else `optim.schedule`."""
    if curriculum is None:
        return lr_at(at, total, o)
    warmup = int(o.get("warmup_steps") or 0)
    ramp = min(1.0, (at + 1) / max(1, warmup)) if (warmup > 0 and at < warmup) else 1.0
    return float(o["lr"]) * ramp * curriculum.lr_multiplier(at)


def micro_rows(o: dict, window: int, rows: int) -> int:
    """The windows one micro-step reads, from `optim.micro_batch` (tokens a micro-step).

    `optim.batch_tokens` stays the EFFECTIVE batch: a micro-step's loss is divided by the number of micro-steps
    before backward, so the accumulated gradient is the full batch's, and the optimiser steps, clips and schedules
    once. Absent or null means one micro-step of the whole batch: today's behaviour, and no validation that a batch
    smaller than the window would fail (the stream floors it to one window).
    """
    if not o.get("micro_batch"):
        return rows
    micro = int(o["micro_batch"])
    if micro <= 0:
        raise ValueError(f"optim.micro_batch is {micro}: it must be a positive number of tokens")
    if micro % window:
        raise ValueError(
            f"optim.micro_batch is {micro} tokens, not a whole number of the {window}-piece window"
        )
    mr = micro // window
    if mr > rows:
        raise ValueError(
            f"optim.micro_batch is {micro} tokens ({mr} windows), more than the {rows} windows a step reads"
        )
    if rows % mr:
        raise ValueError(
            f"optim.micro_batch is {micro} tokens ({mr} windows), which does not divide the {rows} windows a step reads"
        )
    return mr


def parent_run(ref: str, what: str, log=None) -> dict:
    """A parent voyage's run row (a seed, a teacher, a heads' donor). Named by its run id (forty hex characters), it
    is that run, which must be finished; named by name, it is as it always was, the newest finished run with that
    name. A name resolves to whichever run of it finished last (11 November, the audit's item 3: 22 names are
    reused), so the id used is logged here and kept in the voyage's provenance (thorp/versioning.py)."""
    from nothingup.kernel import protocols

    _v_fn = protocols.get_hook("versioning_mod")
    versioning = _v_fn() if _v_fn is not None else None
    if versioning is not None and versioning.is_run_id(ref):
        rows = reader().get_run(ref)
        if not rows or rows.get("status") != "finished":
            raise LookupError(f"{what}: no finished run {ref}")
    else:
        rows = reader().get_run_by_name(ref, finished=True)
        if not rows:
            raise LookupError(f"{what}: no finished run named {ref!r}")
    if log is not None:
        log(f"{what}: {ref} is run {rows['run_id']}")
    return rows


CONCLUSION_WORDS = (
    "so",
    "therefore",
    "hence",
    "thus",
    "consequently",
    "accordingly",
    "follows",
    "wherefore",
)


CONCLUSION_SPAN = 8  # pieces after the word that count as its conclusion


def conclusion_ids(tok) -> list[int]:
    """The pieces that open a conclusion, as the tokeniser writes them after a space, capitalised or not."""
    out = set()
    for w in CONCLUSION_WORDS:
        for form in (w, w.capitalize()):
            ids = tok.encode(" " + form)
            if (
                len(ids) == 1
            ):  # whole-word pieces only: a fragment of a longer word would mark noise
                out.add(int(ids[0]))
    return sorted(out)


METRE_PATTERNS = (
    "previous_word", "induction", "duplicate_word", "sink", "delimiter", "words_back",
    "number_spotter", "order_word", "premise_marker", "rare_word",
)  # fmt: skip


RIDDLES = (
    "comparator",
    "bridge",
)  # the riddle cards the scaffold can pull on composed items (thorp/riddles.py)


KEYED = (
    "delimiter",
    "number_spotter",
    "order_word",
    "premise_marker",
)  # a class of pieces, read off the vocabulary


def scaffold_weight(step: int, total: int, sc: dict) -> float:
    """The scaffold's weight at this step: full to hold x total, then linearly down to its floor (0 unless set) at
    fade x total, and the floor after."""
    w = float(sc.get("weight", 1.0))
    rel = sc.get(
        "release"
    )  # the release stage (2026-11-08, the 21m): the pull off from this share of the voyage
    if rel is not None and step >= float(rel) * total:
        return 0.0
    pulse = probe_at(step, total, sc)
    scale = 1.0 if pulse is None else float(pulse.get("to", 0.0))
    fade = sc.get("fade")
    if fade is None:
        return w * scale
    floor = float(sc.get("floor", 0.0))
    hold, end = float(sc.get("hold", 0.0)) * total, float(fade) * total
    if step < hold:
        return w * scale
    if step >= end:
        return floor * scale
    return (floor + (w - floor) * (end - step) / max(end - hold, 1.0)) * scale


def probe_windows(total: int, sc: dict) -> list[tuple[int, int, dict]]:
    """The probe phase (Kipling, aim 4): `probes: [{at, steps, to}]` pulses the pull down for `steps` steps from
    `at` (a share of the voyage), to `to` times its scheduled weight (0 unless set), then lets it return. Each
    window as (first step, first step after it, the probe)."""
    out = []
    for p in sc.get("probes") or []:
        a = int(float(p["at"]) * total)
        out.append((a, a + int(p["steps"]), p))
    return out


def probe_at(step: int, total: int, sc: dict) -> dict | None:
    """The probe this step falls in, if any."""
    for a, b, p in probe_windows(total, sc):
        if a <= step < b:
            return p
    return None


def scaffold_weights(step: int, total: int, sc: dict) -> list[float]:
    """The weight of every pinned head at this step. A head may carry its own `hold`, `fade`, `floor`
    and `release`; anything it does not name falls back to the scaffold's. With no per-head overrides
    this is the old single schedule repeated, so every existing fitout is unchanged (10 November:
    the induction card needed a fade of its own while the basic cards were released)."""
    out = []
    for h in sc.get("heads") or []:
        s = dict(sc)
        for key in ("hold", "fade", "floor", "release"):
            if key in h:
                s[key] = h[key]
        out.append(scaffold_weight(step, total, s))
    return out


def pull_idle(step: int, total: int, sc: dict | None, probing: bool = False, aligned: bool = False) -> bool:
    """Whether the step about to run (0-based `step`) may be the plain step: every pinned head's weight is zero and so
    is the riddles' (19 November, the training ROI analysis: 12 hours of the week's Mac steps computed the pinned
    maps at weight zero, ~22 ms a pin a step). A pull at weight zero adds exactly zero to the gradient, so the plain
    step trains the same weights. Never while probing (its distances are read every step) or aligning (the alignment
    has its own weight), and never on a step whose readings are written (every METRICS_EVERY and the first), so
    `scaffold/loss` stays in the ledger at the sieves' cadence."""
    if not sc or probing or aligned:
        return False
    if step == 0 or (step + 1) % METRICS_EVERY == 0:
        return False
    if any(w != 0.0 for w in scaffold_weights(step, total, sc)):
        return False
    return not (sc.get("riddles") and scaffold_weight(step, total, sc) != 0.0)


def scaffold_on(step: int, total: int, sc: dict) -> list[float]:
    """1 for each scaffolded head and riddle whose start (`from`, a share of the voyage; 0 unless set) has come, else
    0 (The Smallest Bridge, 2026-11-08: the Basics first, a Stage 1 only once what it sits on is held): the heads in
    order, then the comparator and the bridge."""
    on = [1.0 if step >= float(h.get("from", 0.0)) * total else 0.0 for h in sc.get("heads") or []]
    rid = sc.get("riddles") or {}
    return on + [
        1.0 if k in rid and step >= float(rid[k].get("from", 0.0)) * total else 0.0 for k in RIDDLES
    ]


WRITERS: dict[str, tuple[str, ...]] = {
    # question_gain is not here (27 November): it reads the reply's losses and writes no text, so a box keeps it
    "tools": ("tools/",), "reasoning": ("reasoning/",), "answers": ("answers/",),
    "ifeval": ("ifeval/",), "bfcl": ("bfcl/",), "arc": ("arc/",), "search": ("search/",),
    "ned_kelly": ("ned_kelly/",), "tools_generalisation": ("tool/",), "browser_tools": ("browser_tools/",),
    "goal_ladder": ("goal_ladder/prose/",), "goal_ladder_general": ("goal_ladder/general/",),
    "goal_ladder_tools": ("goal_ladder/tools/",), "goal_ladder_terminal": ("goal_ladder/terminal/",),
}  # fmt: skip


DEFER_ABROAD_ENV = "NOTHINGUP_DEFER_ABROAD"  # "0" keeps every evaluator in the loop on a box, as before 19 November


def abroad() -> bool:
    """Whether this process trains on a hired box (it writes its own ledger, NOTHINGUP_SHIP_LOG; the charter sets it)."""
    return os.environ.get("NOTHINGUP_SHIP_LOG") == "1"


def deferred_abroad(spec: dict) -> list[str]:
    """The writing evaluators this process leaves to the Mac: `writers_deferred` on a hired box, none at home."""
    if not abroad() or os.environ.get(DEFER_ABROAD_ENV, "1") == "0":
        return []
    return writers_deferred(spec)


def writers_deferred(spec: dict) -> list[str]:
    """The writing evaluators a hired box leaves to this Mac: every one the voyage runs, in the loop or in its light
    reading, except one a milestone reads (a milestone is judged in the loop, so its evaluator must run there). Pure:
    the charter asks it at home, to price a box's readings without them."""
    ev = spec.get("eval") or {}
    ran = list(dict.fromkeys(list(ev.get("evaluators") or []) + list((ev.get("light") or {}).get("evaluators") or [])))
    read = [str(m.get("metric") or "") for m in spec.get("milestones") or [] if isinstance(m, dict)]
    # `score_aboard` (a label, 26 November, Justin: "keeping score tool calling on the box"): writers the box keeps in
    # its loop, since this Mac took over 1 h 40 min for one 50m `browser_tools` reading and the flagship makes ~60
    aboard = set(spec.get("score_aboard") or [])
    return [n for n in ran if n in WRITERS and n not in aboard and not any(r.startswith(WRITERS[n]) for r in read)]


def offline_evaluators(spec: dict) -> list[str]:
    """eval.offline, checked: the names the loop defers to `thorp score`, and on a hired box the writing evaluators
    (`deferred_abroad`). ce_bpb stays in the loop (it is the score that may stop a voyage, and the milestones read
    it); a name the loop would never run is a mistake, not a no-op."""
    ev = spec.get("eval") or {}
    off = list(ev.get("offline") or [])
    if "ce_bpb" in off:
        raise ValueError("eval.offline: ce_bpb is the loop's own score and stays in the loop")
    ran = set(ev.get("evaluators") or []) | set((ev.get("light") or {}).get("evaluators") or [])
    stray = [n for n in off if n not in ran]
    if stray:
        raise ValueError(f"eval.offline names {stray}, which are not among the voyage's evaluators")
    return off + [n for n in deferred_abroad(spec) if n not in off]


def offline_plan(rid: str, look) -> dict[int, list[str]]:
    """step -> the evaluators the loop deferred there (its `eval_offline` artifacts), in the loop's order."""
    plan: dict[int, list[str]] = {}
    for r in look.query(
        "select step, text from run_artifacts where run_id=:rid and kind='eval_offline' order by step", {"rid": rid}
    ):
        names = plan.setdefault(int(r["step"]), [])
        names += [n for n in json.loads(r["text"] or "{}").get("evaluators") or [] if n not in names]
    return plan


def scored_at(rid: str, step: int, look) -> set[str]:
    """The evaluators that have returned at a step: those with an `eval/seconds/<name>` there."""
    from nothingup.kernel import protocols

    if type(look).__name__ == "PgLedger":
        fn = protocols.get_hook("metrics_matching")
        if fn is not None:
            return {
                r["name"].removeprefix("eval/seconds/")
                for r in fn(rid, "eval/seconds/")
                if int(r["step"]) == int(step)
            }
    rows = look.query(
        "select distinct name from metrics where run_id=? and step=? and name like 'eval/seconds/%'", [rid, step]
    )
    return {r["name"].removeprefix("eval/seconds/") for r in rows}
