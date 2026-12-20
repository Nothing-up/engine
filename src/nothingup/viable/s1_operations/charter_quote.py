"""S1 charter quoting, pricing, host avoidance, hedging & pre-hire rehearsal (extracted from `charter.py`)."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable.ledger import reader
from nothingup.viable.s1_operations import sea_trial
from nothingup.viable.s1_operations.cargo import (
    TAR,
    carried_data,
    code_carried,
    list_names,
    uses_cloud_megashards_only,
    voyage_books,
    voyage_lists,
)
from nothingup.viable.s1_operations.vast import (
    API_FAULT,
    HostCannotRun,
    NoKey,
    UpWatch,
    Vast,
    VastError,
    VastUnreachable,
    api_key,
    frozen_limit,
    http_status,
    http_transport,
    rank_offers_by_value,
    transient,
)
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s4_intelligence import market
from nothingup.viable.s5_policy import charter as s5

AVOID_HOURS = 168.0
BOX_PHASES = ("provision", "ssh", "check", "code", "data", "board", "env", "trial", "shards")
HEDGE_RATE = 0.4
REHIRES = 1
REHIRES_RISKY = 3


class NoOffer(RuntimeError):
    pass


def _tar_limit() -> float:
    from nothingup.viable.s1_operations import charter as _c
    return _c.tar_limit()

def _megashard_manifest_tokens(pack_ref: str) -> int | None:
    """Read `total_tokens` directly from a local or cloud megashard `manifest.json` without downloading shards."""
    ref = str(pack_ref or "").strip()
    candidates: list[Path] = []
    if ref.startswith(("az://", "hf://", "s3://")):
        slug = ref.rstrip("/").rsplit("/", 1)[-1]
        candidates.append(paths.data_dir() / "megashards" / slug / "manifest.json")
    elif ref.startswith("file://"):
        raw = Path(ref[len("file://") :]).expanduser()
        candidates.append(raw / "manifest.json" if raw.is_dir() else raw)
    local = paths.resolve(ref)
    candidates.append(local / "manifest.json" if local.is_dir() else local)
    for mf in candidates:
        if mf.exists() and mf.is_file():
            data = json.loads(mf.read_text(encoding="utf-8"))
            return int(data.get("total_tokens") or sum(int(s.get("tokens", 0)) for s in data.get("shards") or []))
    try:
        import tempfile

        from nothingup.kernel import object_store

        is_uri = ref.startswith(("az://", "hf://", "s3://", "file://"))
        uri = ref if is_uri else (os.environ.get("NOTHINGUP_SHARD_STORE") or os.environ.get("NOTHINGUP_OBJECT_STORE") or "")
        store = object_store.open_store(uri) if uri else object_store.open_store()
        if store is not None:
            key = "manifest.json" if is_uri else f"{ref.strip('/')}/manifest.json"
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / "manifest.json"
                store.download_file(key, dst)
                data = json.loads(dst.read_text(encoding="utf-8"))
                return int(data.get("total_tokens") or sum(int(s.get("tokens", 0)) for s in data.get("shards") or []))
    except Exception:  # noqa: BLE001
        return None
    return None


def plan(spec: dict, prep) -> dict:
    """The voyage's tokens in all and from its last checkpoint on, as train.train will stream them.

    Reads local or remote wing `manifest.json` headers directly for megashard specs so zero bytes
    of training shards ever cross the home uplink at quote time.
    """
    from nothingup.kernel import data
    from nothingup.kernel import train_mlx as train

    o, m = spec["optim"], spec["model"]
    d = spec["data"]
    rid = train.run_id(spec)
    from nothingup.viable.s1_operations import ckpt_home

    start = ckpt_home.home_step(rid)  # this host's newest checkpoint or the bucket's newest committed one (a restart wipes the disk)

    # Fast path: RLSpec ("Path B" — SimPO / Dr.GRPO / RFT) with no book recipe/stream or optim.batch_tokens
    if spec.get("rl") is not None:
        from nothingup.kernel import train_common

        if train_common.is_rl_spec(spec):
            rl = spec.get("rl") or {}
            total_steps = max(1, int(rl.get("steps") or 1))
            rl_tps = int(
                o.get("batch_tokens")
                or (int(rl.get("prompts_per_step", 16)) * int(rl.get("max_sequence_tokens", 1024)))
            )
            return {
                "run_id": rid,
                "total_steps": total_steps,
                "start": start,
                "tokens_per_step": rl_tps,
                "tokens_left": max(0, total_steps - start) * rl_tps,
            }

    ctx = int(m["context"])
    batch_rows = max(1, int(o["batch_tokens"]) // ctx)
    tokens_per_step = batch_rows * ctx

    # Fast path: megashard manifest-header planning (single pack, stages, or wing mix)
    from nothingup.kernel import train_common

    ms_packs: list[tuple[str, float]] = []
    if d.get("megashards") or d.get("megashards_prefix"):
        ms_packs.append((str(d.get("megashards") or d.get("megashards_prefix")), float(d.get("passes") or 1)))
    elif isinstance(d.get("mix"), (dict, list)) and not d.get("recipe"):
        for ref in train_common._mix_refs(d["mix"]):
            ms_packs.append((str(ref), float(d.get("passes") or 1)))
    elif d.get("stages") and all(isinstance(st, dict) and (st.get("megashards") or st.get("megashards_prefix")) for st in d["stages"]):
        for st in d["stages"]:
            ms_packs.append((str(st.get("megashards") or st.get("megashards_prefix")), float(st.get("passes") or 1)))

    def _clamp_phases(total_steps: int, tps: int) -> int:
        if not spec.get("phases"):
            return total_steps
        from nothingup.kernel import curriculum as curriculum_mod

        ctrl = curriculum_mod.CurriculumController.from_spec(spec, total_steps=total_steps, tokens_per_step=tps)
        if ctrl.phases and 0 < int(ctrl.phases[-1].end_step) < total_steps:
            return int(ctrl.phases[-1].end_step)
        return total_steps

    if ms_packs:
        if (
            d.get("steps") is not None
            and not d.get("megashards")
            and not d.get("megashards_prefix")
            and isinstance(d.get("mix"), (dict, list))
        ):
            total_steps = _clamp_phases(max(1, int(d["steps"])), tokens_per_step)
            return {
                "run_id": rid,
                "total_steps": total_steps,
                "start": start,
                "tokens_per_step": tokens_per_step,
                "tokens_left": max(0, total_steps - start) * tokens_per_step,
            }
        total_windows = 0
        resolved_all = True
        for ref, passes in ms_packs:
            toks = _megashard_manifest_tokens(ref)
            if toks is None:
                resolved_all = False
                break
            total_windows += int((toks // (ctx + 1)) * passes)
        if resolved_all and total_windows > 0:
            total_steps = _clamp_phases(max(1, total_windows // batch_rows), tokens_per_step)
            return {
                "run_id": rid,
                "total_steps": total_steps,
                "start": start,
                "tokens_per_step": tokens_per_step,
                "tokens_left": max(0, total_steps - start) * tokens_per_step,
            }

    books = prep.books()
    families = {b: books[b].family for b in books}
    if spec["data"].get("stages"):
        stream = data.staged(
            spec["data"],
            spec["data"]["stages"],
            [data.stream(ids, prep.tokeniser.id, spec["seed"] * 1000 + i, o["batch_tokens"], m["context"], st["passes"], families)
             for i, (st, ids) in enumerate(zip(spec["data"]["stages"], prep.stage_recipes, strict=True))],
        )  # fmt: skip
    else:
        stream = data.stream(
            prep.recipe, prep.tokeniser.id, spec["seed"], o["batch_tokens"], m["context"], spec["data"]["passes"],
            families, first=prep.first, first_repeats=spec["data"].get("first_repeats", 1),
        )  # fmt: skip
    eff_total = _clamp_phases(stream.total_steps, stream.tokens_per_step)
    return {
        "run_id": rid,
        "total_steps": eff_total,
        "start": start,
        "tokens_per_step": stream.tokens_per_step,
        "tokens_left": max(0, eff_total - start) * stream.tokens_per_step,
    }


def _cfg(spec: dict, vocab: int):
    from nothingup.kernel.models import registry

    m = spec["model"]
    return registry.config(m["preset"], vocab, m["context"], m.get("positions", "learned"))


class _Ceilings:
    """The market when no key is in hand: every class at its ceiling, a host that just keeps the terms."""

    def search(self, gpu, terms, limit=5, avoid=frozenset(), num_gpus=1):
        return [{"offer_id": 0, "gpu": gpu, "gpu_name": gpu, "dph": float(terms["gpus"][gpu]) * max(1, int(num_gpus)),
                 "num_gpus": max(1, int(num_gpus)), "verified": True,
                 "reliability": float(terms["min_reliability"]), "inet_down": float(terms["min_inet_down_mbps"]),
                 "inet_up": float(terms["min_inet_up_mbps"]), "cuda": float(terms["min_cuda"]),
                 "disk_gb": float(terms["disk_gb"]), "geolocation": "", "machine_id": None}]  # fmt: skip

    def credit(self):
        return None


BID_MIN_HOURS = 2.0
# Empirical Stage 1 audit (Dec 2026): 8 bid preemptions on 4x RTX 5090 added a 16.1% dollar tax
# (setup + rolled-back steps + hedges) plus ~3h of wall-clock drag. Only pick a bid over on-demand
# on multi-GPU or long (>=4h) voyages when its expected cost saves at least 20%.
BID_MIN_SAVINGS_FRAC = 0.20
BID_SAVINGS_LONG_HOURS = 4.0


def bid_beats_ondemand(bid_q: dict, od_q: dict | None, *, cards: int = 1, terms: dict | None = None) -> bool:
    """Whether a `bid` quote should replace an `ondemand` quote for the same GPU class."""
    if od_q is None:
        return True
    b_cost = float(bid_q.get("expected_cost", bid_q["cost"]))
    o_cost = float(od_q.get("expected_cost", od_q["cost"]))
    hours = float(od_q.get("hours") or bid_q.get("hours") or 0.0)
    raw_frac = (terms or {}).get("bid_min_savings_frac")
    if raw_frac not in (None, ""):
        min_savings = max(0.0, min(0.9, float(raw_frac)))
    elif cards > 1 or hours >= BID_SAVINGS_LONG_HOURS:
        min_savings = BID_MIN_SAVINGS_FRAC
    else:
        min_savings = 0.0
    return b_cost < o_cost * (1.0 - min_savings)


def resolve_offer_type(terms: dict | None, quote_hours: float, *, spec: dict | None = None) -> str:
    """Resolve `offer_type` (`bid` vs `ondemand`): preserves explicit `bid`/`ondemand` terms, and when
    `offer_type` is `'auto'` (or unset in direct helper calls), selects `'bid'` for runs `>= 2.0 h`
    and `'ondemand'` for `< 2.0 h` probes and short RLVR sprints."""
    raw = str((terms or {}).get("offer_type") or "auto").strip().lower()
    if raw in ("bid", "ondemand", "on-demand"):
        return "ondemand" if raw == "on-demand" else raw
    is_rl_sprint = bool((spec or {}).get("rl")) and float(quote_hours) < BID_MIN_HOURS
    if is_rl_sprint or float(quote_hours) < BID_MIN_HOURS:
        return "ondemand"
    return "bid"


def class_of(spec: dict) -> str | None:
    """The GPU class a voyage asks for (`gpu:`, a label: it moves no run id), or None for the cheapest. (13 November:
    the deep 50m ran out of memory on an RTX 4090's 24 GB twice, drawing the scaffold's maps over 36 layers; the
    cheapest class is not always one the voyage fits in. Not `charter.gpu`: a `charter:` block is S5's request for a
    hire that carries its own quote, s5_policy/charter.check.)"""
    want = spec.get("gpu")
    return str(want) if want else None


def quote(spec_path: str, gpu: str | None = None, vast=None, resolver=None, log=print) -> dict:
    """Prepare the voyage here, read its plan and the market; returns {spec, prep, plan, quotes, market}. Without a
    Vast.ai key the market is the terms' ceilings (an upper bound, marked as such)."""
    from nothingup.kernel import train_mlx as train

    spec = train.load_spec(spec_path)
    if spec["model"].get("backend", "torch") != "torch":
        raise ValueError(f"model.backend is {spec['model']['backend']!r}: a chartered voyage sails on torch")
    gpu = gpu or class_of(spec)
    # (11 November) the torch loop refuses a spec it would only honour in part; ask it here, before the voyage is
    # prepared or a box is hired, so the refusal costs nothing. Without torch on this machine the question cannot be
    # put: the box's own loop still refuses at its first line, after the hire.
    try:
        from nothingup.kernel import train_torch
    except ImportError:
        log("charter: torch is not installed here: the spec was not read against the torch loop before the quote")
    else:
        train_torch.refuse_unsupported(spec)
    sea_trial.check_cards(spec)  # several cards: refused here what the box's loop would refuse (26 November)
    from nothingup.eval import heldout_leak

    if resolver is None or heldout_leak.report_path(train.run_id(spec)).exists():
        heldout_leak.ensure_clean(spec, auto_scan=(resolver is None), log=log)
    t = s5.terms()
    from nothingup.kernel import train_common

    prev_mo = os.environ.get("NOTHINGUP_MEGASHARD_MANIFEST_ONLY")
    data_cfg = spec.get("data") or {}
    has_ms_or_mix = bool(
        data_cfg.get("megashards")
        or (isinstance(data_cfg.get("mix"), (dict, list)) and train_common._mix_refs(data_cfg["mix"]) and not data_cfg.get("recipe"))
    )
    if resolver is None and has_ms_or_mix:
        os.environ["NOTHINGUP_MEGASHARD_MANIFEST_ONLY"] = "1"
    try:
        prep = train.prepare(spec, **({"resolver": resolver} if resolver else {}), log=log)
    finally:
        if prev_mo is None:
            os.environ.pop("NOTHINGUP_MEGASHARD_MANIFEST_ONLY", None)
        else:
            os.environ["NOTHINGUP_MEGASHARD_MANIFEST_ONLY"] = prev_mo
    p = plan(spec, prep)
    market_read = "market"
    if vast is None:
        try:
            vast = Vast(http_transport(api_key()))
        except NoKey:
            vast, market_read = _Ceilings(), "ceilings (no Vast.ai key: the terms' ceiling prices)"
    avoid = avoided_now()
    if avoid:
        log(f"charter: not hiring {', '.join(sorted(avoid))}: a box there failed before training in the last {AVOID_HOURS:.0f} h")
    qs = _priced(vast, spec, prep, p, t, gpu, avoid)
    return {"spec": spec, "prep": prep, "plan": p, "quotes": qs, "market": market_read, "vast": vast, "terms": t, "avoid": avoid}


def effective_disk_gb(terms: dict | None, spec: dict | None = None) -> int:
    """Disk allocation (GB) to request and price for a voyage: shrinks to `megashard_disk_gb` (default 40 GB)
    when `spec` streams purely from cloud megashards (`MixedRollingMegashardStream` / `MegashardStream`)."""
    t = terms or {}
    base = int(float(t.get("disk_gb") or 0))
    if spec is not None and uses_cloud_megashards_only(spec):
        ms_disk = t.get("megashard_disk_gb")
        if ms_disk not in (None, "", 0, 0.0):
            return min(base, int(float(ms_disk))) if base > 0 else int(float(ms_disk))
    return base


def _priced(vast, spec: dict, prep, p: dict, t: dict, gpu: str | None, avoid) -> list[dict]:
    """The market's quotes for this voyage, from the first provider (S5's `providers`, in order; `vast` is the client
    already in hand for the provider it names) that has an offer inside the terms; each quote says which (`provider`).
    A provider with nothing inside the terms hands over to the next; with only one, as today, its quotes stand whatever
    they break, for the gate to refuse in words."""
    from nothingup.viable.s1_operations import gpu_provider

    first = getattr(vast, "name", None) or "vast"
    names = gpu_provider.order(t)
    held = None
    for name in names:
        client = vast if name == first else gpu_provider.get(name)
        qs = _priced_from(client, spec, prep, p, t, gpu, avoid)
        for q in qs:
            q.setdefault("provider", name)
        if any(not q.get("breaks") for q in qs):
            return qs
        held = qs if held is None else held
    return held if held is not None else []


def retimed(q: dict, spec: dict, home, disk_gb: float, history: list[dict] | None, *, bid: bool = False) -> dict:
    """`q` at the voyage's own rate (`sea_trial.reprice`), with its expected cost reckoned again on the new hours. Until 17
    December `reprice` changed the hours and the cost and left `expected_cost` at the market's estimate, and the quotes were then
    ranked on it: a class this shape runs slowly on kept the standing of the faster time it was priced at."""
    out = sea_trial.reprice(q, spec, home, disk_gb)
    if out is q:
        return q  # not re-timed: its expected cost still matches its hours
    from nothingup.viable.s4_intelligence import hosts

    out.pop("expected_cost", None)
    out.pop("risk", None)
    hosts.annotate([out], history, now=time.time(), bid=bid, ckpt_h=hosts.CKPT_H)  # no history readable: the sticker, as in the market
    return out


def _priced_from(vast, spec: dict, prep, p: dict, t: dict, gpu: str | None, avoid) -> list[dict]:
    """One provider's quotes for this voyage, each with what the gate reads beside it (the week's spend, the
    credit, the ships out) and the terms it breaks: for the first hire and for a hire again after a dead box."""
    cards = sea_trial.cards_of(spec)
    disk = effective_disk_gb(t, spec)
    t_eff = {**dict(t), "disk_gb": disk}
    cfg = _cfg(spec, prep.tokeniser.vocab_size)
    preset = spec["model"]["preset"]
    many = {"cards": cards} if cards > 1 else {}
    if str(t_eff.get("offer_type") or "").strip().lower() == "auto":
        probe_t = {**t_eff, "offer_type": "ondemand"}
        probe_qs = market.quotes(vast, cfg, preset, p["tokens_left"], probe_t, gpus=[gpu] if gpu else None, avoid=avoid, **many)
        est_hours = min((float(q.get("hours") or 0.0) for q in probe_qs), default=0.0)
        resolved = resolve_offer_type(t_eff, est_hours, spec=spec)
        if resolved == "bid":
            bid_t = {**t_eff, "offer_type": "bid"}
            bid_qs = market.quotes(vast, cfg, preset, p["tokens_left"], bid_t, gpus=[gpu] if gpu else None, avoid=avoid, **many)
            # Prefer cheapest TCO per GPU class across spot (`bid`) and `ondemand` fallback
            by_gpu: dict[str, dict] = {q["gpu"]: q for q in probe_qs}
            for bq in bid_qs:
                cur = by_gpu.get(bq["gpu"])
                # a bid wins only where its expected cost beats on-demand by the required preemption margin
                if bid_beats_ondemand(bq, cur, cards=cards, terms=t_eff):
                    by_gpu[bq["gpu"]] = bq
            qs = list(by_gpu.values())
        else:
            qs = probe_qs
    else:
        qs = market.quotes(vast, cfg, preset, p["tokens_left"], t_eff, gpus=[gpu] if gpu else None, avoid=avoid, **many)
    credit = vast.credit()
    out_ = len(s3.out_now())
    spent = s3.week_spent()
    home = None
    with contextlib.suppress(Exception):
        home = reader()
    history = None
    if home is not None:
        from nothingup.viable.s4_intelligence import hosts as _hosts

        history = _hosts.read_rows()  # once: the spend log is scanned for the fit-out record, not once a quote
    for i, q in enumerate(qs):
        q.update(week_spent=spent, credit=credit, instances_out=out_, tokens=p["tokens_left"], run_id=p["run_id"], cards=cards)
        if home is not None:  # the voyage's own shape and cards, where they have sailed (sea_trial.rate, 26 November)
            q_is_bid = str(q.get("offer_type") or t_eff.get("offer_type") or "").strip().lower() == "bid"
            qs[i] = q = retimed(q, spec, home, float(disk), history, bid=q_is_bid)
        q["breaks"] = s3.violations(q, t_eff)
    qs.sort(key=lambda q: float(q.get("expected_cost", q["cost"])))
    max_usd_hr = t_eff.get("max_usd_per_hr")
    if max_usd_hr not in (None, "") and any((q.get("total_flops") or q.get("tflops")) for q in qs):
        ranked = rank_offers_by_value(
            qs,
            max_usd_per_hr=float(max_usd_hr),
            min_reliability=float(t_eff.get("min_reliability") or 0.95),
        )
        if ranked:
            return ranked
    return qs


def avoid_keys(offer_id=None, machine_id=None, provider: str = "vast") -> set[str]:
    """What a provider's search avoids for one host: its offer and, when known, its machine. Vast's keys are `o<offer>` and
    `m<machine>` as they have always been (they are on record in the spend log); another provider's carry its name
    (`runpod:o<offer>`), so an offer id from one cannot ban a different host on another."""
    pre = "" if provider in (None, "", "vast") else f"{provider}:"
    return ({f"{pre}o{offer_id}"} if offer_id is not None else set()) | ({f"{pre}m{machine_id}"} if machine_id is not None else set())


def avoided_now(rows: list[dict] | None = None, hours: float = AVOID_HOURS, now: float | None = None) -> set[str]:
    """The offers and machines whose box failed before training (released having failed in one of `BOX_PHASES`,
    not recalled) in the last `hours`, read from S3's spend log: no charter hires them again until then. Until 14
    November only `provision` and `ssh` counted, for twelve hours; a host whose network stalled the cargo or the
    environment was hired again. Older hires carry only their offer; since 12 November the hire records its machine
    too. A voyage that died at sea with a host-attributable CUDA/driver fault counts too (1 December: machine 31355
    ran at 28% of its own trial rate and then threw CUDA_ERROR_LAUNCH_FAILED, and a sea failure was not a box
    phase, so the very next hire went back to the same bad card). Never raises: no log, nothing avoided."""
    from datetime import datetime

    try:
        rows = s3.log() if rows is None else rows
    except Exception:  # noqa: BLE001
        return set()
    now = time.time() if now is None else now
    hires = {s3.ship_key(r): r for r in rows if r.get("event") == "hired"}  # by provider and id: two providers' ids may be equal
    by_instance = {r["instance"]: r for r in rows if r.get("event") == "hired" and r.get("instance") is not None}  # a release written without a provider
    host_fault = ("CUDA_ERROR", "unspecified launch failure", "Sticky error", "cudaError", "Xid", "ECC error")
    out: set[str] = set()
    for r in rows:
        slow = str(r.get("status") or "").startswith("slow host")  # its sea trial read it short (26 November)
        said = f"{r.get('why') or ''} {r.get('error') or ''} {r.get('status') or ''}"
        cuda = any(sig in said for sig in host_fault)  # a host-attributable fault, wherever it happened
        lost = "host lost" in said  # an on-demand box that went away, or a card that failed, at sea (16 December)
        if r.get("event") != "released" or (r.get("failed_in") not in BOX_PHASES and not slow and not cuda and not lost):
            continue
        if str(r.get("status") or "").startswith(("recalled", "hedged")):  # we stopped it: the host did not fail
            continue
        if "slow line" in str(r.get("why") or r.get("error") or ""):  # this Mac's uplink as much as the host (SlowLine)
            continue
        if API_FAULT in said:  # Vast.ai's API did not answer: no host was seen to fail (16 December, audit finding 3)
            continue
        try:
            at = datetime.fromisoformat(str(r.get("at"))).timestamp()
        except ValueError:
            continue
        if now - at > hours * 3600:
            continue
        h = hires.get(s3.ship_key(r)) or by_instance.get(r.get("instance")) or {}
        out |= avoid_keys(h.get("offer"), h.get("machine_id"), h.get("provider") or "vast")
    return out


def class_failure_rate(gpu: str | None) -> float | None:
    """How often a class's fit-outs died before sailing, as S4 measured it (s4_intelligence/hires.failures), or None
    when it cannot be read or has no hires. Never raises."""
    if not gpu:
        return None
    with contextlib.suppress(Exception):
        from nothingup.viable.s4_intelligence import hires as s4_hires

        return s4_hires.failures(gpu).get("rate")
    return None


def rehires_for(rate: float | None) -> int:
    """How many more boxes a voyage may hire after ones that never boarded: more on a class that often fails."""
    return REHIRES_RISKY if rate is not None and rate >= HEDGE_RATE else REHIRES


def hedge_rival(qs: list[dict], q: dict, rate: float | None, t: dict, out_now: int) -> dict | None:
    """The second offer hired beside `q` on a class whose fit-outs fail at `HEDGE_RATE` or more: the next quote on
    another machine that breaks no term, when the ships out leave a seat for both. None otherwise."""
    if rate is None or rate < HEDGE_RATE or out_now + 2 > int(t.get("max_instances") or 0):
        return None
    for r in qs:
        if r is q or r.get("offer_id") == q.get("offer_id") or r.get("breaks"):
            continue
        if q.get("machine_id") is not None and r.get("machine_id") == q.get("machine_id"):
            continue
        if (r.get("provider") or "vast") != (q.get("provider") or "vast"):
            continue  # a hedge's two boxes race on one provider: one client hires, waits for and releases both
        return r
    return None


def first_running(vast, instances: list[int], timeout: float, every: float = 10.0, sleep=time.sleep, clock=time.time) -> tuple[int, dict]:
    """The first of several hired instances to be running with an SSH address: (its id, Vast.ai's record of it).
    One that exits, goes offline, is gone, or says it can never pull its image drops out (the other keeps going);
    a poll that fails as a call can is passed over. Raises VastError when every one has dropped out or none is up by
    `timeout`; `VastUnreachable` when the last polls never reached Vast.ai (so no host was seen to fail)."""
    t0, left, last = clock(), list(instances), {}
    watches = {i: UpWatch(clock, frozen_limit(timeout)) for i in instances}
    out: dict[int, str] = {}
    while True:
        for i in list(left):
            try:
                inst = vast.show(i)
            except VastError as e:
                if http_status(e) == 404:
                    left.remove(i)
                    out[i] = "gone at Vast.ai"
                    continue
                if not transient(e):
                    raise
                watches[i].api_failed(e)
                continue
            watches[i].api_ok()
            last[i] = inst
            if inst.get("actual_status") == "running" and inst.get("ssh_host") and inst.get("ssh_port"):
                return i, inst
            if inst.get("actual_status") in ("exited", "offline"):
                left.remove(i)
                out[i] = str(inst.get("actual_status"))
                continue
            try:
                watches[i].read(i, inst)
            except HostCannotRun as e:
                left.remove(i)
                out[i] = str(e)
        if not left or clock() - t0 > timeout:
            said = "; ".join(
                f"{i}: {out[i] if i in out else repr(v.get('actual_status')) + ' ' + str(v.get('status_msg') or '')[:120]}"
                for i, v in {**{k: {} for k in instances}, **last}.items()
            )
            unseen = [w for i, w in watches.items() if w.api_error is not None and i in (left or instances)]
            if unseen and not out:
                raise VastUnreachable(f"no instance of {instances} was seen come up in {timeout:.0f} s: {API_FAULT}: {unseen[0].api_error}")
            raise VastError(f"no instance of {instances} came up in {timeout:.0f} s: {said}")
        sleep(every)


def gate(spec: dict, q: dict) -> None:
    """S3 asks S5's charter policy of the chosen quote (liberty_machine.gate_one: refused, nothing is hired)."""
    from nothingup.viable import liberty_machine

    liberty_machine.gate_one("charter", {**spec, "charter": {**(spec.get("charter") or {}), "quote": q}}, where="charter")



# ---------------------------------------------------------------- the rehearsal, before anything is hired
#
# 14 November (the Vast audit, docs/reports/vast-failures-audit-2026-11-14.md): 14 hires reached a box and died on a bug of
# ours there: a list never sent, macOS's hidden `._` files read as data, an empty register carried, too many files
# held open, a 50m too big for a 4090's memory; and voyage E spent most of its hire on its own readings. Each was
# fixed after a box was paid for. The rehearsal asks the same questions here, of the very cargo the box would get,
# before the hire: what it finds wrong refuses the voyage with the reason, and nothing is spent.

VRAM_GB = {"RTX 4090": 24.0, "RTX 5090": 32.0, "H100 SXM": 80.0, "H100 PCIE": 80.0}  # the smoke test's 23.5, 31.4, 79.2


def vram_of(q) -> float:
    """A card's memory in GB for a quote (or a bare class name): the class's table entry where there is one (tuned against
    what each class held in the smoke test), else the offer's own `vram_gb`, else 0.0. A class with neither fits nothing.
    Until 16 December an unknown class read as 1e9 GB, so a provider's new card passed every memory check unseen."""
    gpu = q if isinstance(q, str) else q.get("gpu")
    if gpu in VRAM_GB:
        return VRAM_GB[gpu]
    return float(q.get("vram_gb") or 0.0) if isinstance(q, dict) else 0.0
VRAM_MARGIN_GB = 1.0  # a measured peak this close to a class's memory is too close
EVAL_SHARE_MAX = 1.0  # readings measured to take longer than the whole quote refuse the voyage: it cannot come in on time
EVAL_SHARE_WARN = 0.5  # past this share the rehearsal says so, and the voyage sails (voyage E, read every 640 steps, sat at 56%
# of its 6.5-hour quote and came home in 5.75 hours: a quote already counts the readings in a voyage's measured rate)
REHEARSE_TAR = True  # the code cargo is built and listed (a few seconds); tests that sail many voyages turn it off


class RehearsalFailed(RuntimeError):
    """The rehearsal found what would sink the voyage on a hired box; nothing was hired."""


def missing_lists(spec: dict) -> list[str]:
    """Lists the spec names that are not files here: `voyage_lists` leaves them out, so the box would never get them."""
    out = []
    for n in list_names(spec):
        try:
            p = paths.resolve(n)
            if not p.is_file():
                # a name like `reasoning/...` lives under the data folder but resolve leaves it at the repo root
                # (evaluators/browser_tools.py resolves it the same way), so look there before declaring it missing
                alt = paths.data_dir() / n
                if alt.is_file():
                    p = alt
            if not p.is_file():
                out.append(n)
        except Exception:  # noqa: BLE001
            out.append(n)
    return out


def tar_problems(root: Path, rels: list[str], need: list[str] = (), popen=subprocess.Popen) -> list[str]:
    """The code cargo as the box would get it (`TAR`, as `Box.put_tar` makes it), listed: hidden `._` files that
    would unpack as real ones, and needed paths that are not in it."""
    import tarfile

    lst = paths.data_dir() / "charter" / f"rehearse-{os.getpid()}.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("\n".join(rels) + "\n")
    names: list[str] = []
    try:
        proc = popen(TAR + ["-cf", "-", "-C", str(root), f"--files-from={lst}"], stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, env={**os.environ, "COPYFILE_DISABLE": "1"})  # fmt: skip
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            names = [m.name for m in tf]
        proc.wait()
    finally:
        lst.unlink(missing_ok=True)
    out = []
    doubles = [n for n in names if Path(n).name.startswith("._")]
    if doubles:
        out.append(f"the code cargo holds {len(doubles)} hidden '._' file(s) that would unpack as real ones, e.g. {doubles[0]}")
    have = {n.removeprefix("./") for n in names}
    lost = [n for n in need if n not in have]
    if lost:
        out.append(f"the code cargo is missing {len(lost)} list(s) the voyage reads: {', '.join(lost[:5])}")
    return out


def book_problems(prep, carried: list[str], known=None) -> list[str]:
    """The books the voyage trains on that the box could not read: not in the register (or the register empty), or
    with neither a text nor a shard in the cargo (`carried`, relative to data/)."""
    if known is None:
        from nothingup.corpus import manifest

        known = manifest.get
    ids = set(prep.recipe) | set(getattr(prep, "first", []) or [])
    for st in getattr(prep, "stage_recipes", []) or []:
        ids |= set(st)
    if not ids:
        return ["the voyage reads no books"]
    unknown = sorted(b for b in ids if known(b) is None)
    if len(unknown) == len(ids):
        return [f"none of the voyage's {len(ids)} books is in the register: is the register empty?"]
    out = [f"{len(unknown)} book(s) the voyage reads are not in the register, e.g. {', '.join(unknown[:3])}"] if unknown else []
    stems = {Path(f).stem for f in carried if f.startswith(("shards/", "texts/"))} | {Path(f).name.removesuffix(".txt") for f in carried}
    bare = sorted(b for b in ids if b not in unknown and b not in stems and (b[2:] if b.startswith("pg") else b) not in stems)
    if bare:
        out.append(f"{len(bare)} book(s) would go aboard with neither a text nor a shard, e.g. {', '.join(bare[:3])}")
    # (26 November) the count of books is no longer a limit: a stream holds at most shards.OPEN_AT_ONCE open
    return out


def _shape(spec: dict) -> tuple:
    """What a voyage's GPU memory depends on: the hull, the window, the batch, and the scaffold's maps (13 November:
    the pinned heads' maps over 32 windows are what overflowed the 4090)."""
    m, o = spec.get("model") or {}, spec.get("optim") or {}
    sc = o.get("scaffold") or {}
    return (m.get("preset"), m.get("layers"), m.get("width"), m.get("heads"), m.get("context"), o.get("batch_tokens"),
            len(sc.get("heads") or []), sc.get("sample"), bool(sc.get("riddles")))  # fmt: skip


def _cuda_runs(rec, preset: str) -> list[dict]:
    """Runs of a size that sailed on an NVIDIA GPU (the boxes' memory is what a class must hold), with their specs."""
    out = []
    with contextlib.suppress(Exception):
        for r in rec.query(
            "select run_id, name, hardware, spec_json from runs where hardware like :pat", {"pat": "%NVIDIA%"}
        ):
            with contextlib.suppress(Exception):
                sp = json.loads(r["spec_json"]) if isinstance(r["spec_json"], str) else (r["spec_json"] or {})
                if (sp.get("model") or {}).get("preset") == preset:
                    out.append({**r, "spec": sp})
    return out


def _memory_shape(spec: dict) -> tuple:
    """`_shape` and the micro-step (`optim.micro_batch`): what a step holds at once, so a voyage that splits its batch
    is not refused for the memory of one that did not (19 November)."""
    return (*_shape(spec), (spec.get("optim") or {}).get("micro_batch"))


def _class_of_hardware(hw: str) -> str | None:
    """The hire class a run's `hardware` names ("torch ... on NVIDIA GeForce RTX 4090 · vast.ai ..."), or None."""
    hw = str(hw or "")
    for name in sorted(VRAM_GB, key=len, reverse=True):
        if name in hw:
            return name
    if "H100" in hw:
        return "H100 SXM"
    return None


def overflowed(spec: dict, rec) -> tuple[float, str, str] | None:
    """The largest card a voyage of this memory shape ran out of memory on (its run's status names an
    OutOfMemoryError): (that class's GB, the class, the run's name); None when none has. 19 November: the 250m's shape
    overflowed a 4090 at step 1 on ten hires in a row ($2.67, five more kept boxes $4.47): a voyage that dies before
    its first step leaves no `mem_gb` row, so `measured_peak_gb` never learned it and each hire tried again."""
    worst = None
    for r in _cuda_runs(rec, (spec.get("model") or {}).get("preset")):
        if _memory_shape(r["spec"]) != _memory_shape(spec):
            continue
        with contextlib.suppress(Exception):
            row = (rec.query("select status from runs where run_id=:rid", {"rid": r["run_id"]}) or [{}])[0]
            if "OutOfMemory" not in str(row.get("status") or ""):
                continue
            cls = _class_of_hardware(r.get("hardware"))
            if cls and (worst is None or VRAM_GB[cls] > worst[0]):
                worst = (VRAM_GB[cls], cls, r["name"])
    return worst


def measured_peak_gb(spec: dict, rec) -> tuple[float, str] | None:
    """The highest GPU memory (`mem_gb`) a voyage of this shape (size, layers, width, heads, window, batch and
    micro-step) has reached on a hired box, and which run; None when none has sailed."""
    best = None
    for r in _cuda_runs(rec, (spec.get("model") or {}).get("preset")):
        if _memory_shape(r["spec"]) != _memory_shape(spec):
            continue
        with contextlib.suppress(Exception):
            v = rec.query(
                "select max(value) as v from metrics where run_id=:rid and name='mem_gb'", {"rid": r["run_id"]}
            )[0]["v"]
            if v is not None and (best is None or float(v) > best[0]):
                best = (float(v), r["name"])
    return best


def _evaluators(spec: dict) -> dict[str, tuple[int, list[str]]]:
    """A voyage's two kinds of reading, each with how often it runs and its evaluators: the readings (`eval`) and the
    light readings (`eval.light`, 13 November: voyage E's every 64 steps took most of its hire). The writing
    evaluators a box leaves to this Mac (train.writers_deferred, 19 November) are not the box's time, so not here."""
    from nothingup.kernel import train_mlx as train

    e = spec.get("eval") or {}
    home = set() if os.environ.get(train.DEFER_ABROAD_ENV, "1") == "0" else set(train.writers_deferred(spec))
    out = {"readings": (int(e.get("every_steps") or 0), [n for n in e.get("evaluators") or [] if n not in home])}
    light = e.get("light") or {}
    if light:
        out["light readings"] = (int(light.get("every_steps") or 0),
                                 [n for n in light.get("evaluators") or [] if n not in home])  # fmt: skip
    return out


def eval_seconds(spec: dict, rec) -> dict[str, tuple[float, str]]:
    """The seconds one round of each kind of reading takes, as the sum of its evaluators' measured seconds
    (`eval/seconds/<evaluator>`) on hired boxes for voyages of the same shape; a kind with any evaluator never
    measured there is left out (not guessed at)."""
    kinds, runs = _evaluators(spec), [r for r in _cuda_runs(rec, (spec.get("model") or {}).get("preset")) if _shape(r["spec"]) == _shape(spec)]
    out: dict[str, tuple[float, str]] = {}
    for kind, (_, evs) in kinds.items():
        total, seen = 0.0, []
        for ev in evs:
            vals = []
            for r in runs:
                with contextlib.suppress(Exception):
                    v = rec.query(
                        "select avg(value) as v from metrics where run_id=:rid and name=:name",
                        {"rid": r["run_id"], "name": f"eval/seconds/{ev}"},
                    )[0]["v"]
                    if v is not None:
                        vals.append((float(v), r["name"]))
            if not vals:
                break
            total += sum(v for v, _ in vals) / len(vals)  # the mean of the voyages measured: one slow box is not the rule
            seen.append(vals[-1][1])
        else:
            if evs:
                out[kind] = (total, seen[0])
    return out


def rehearse(spec: dict, prep, p: dict, quotes: list[dict], rec, log=print, code: list[str] | None = None, lists: bool = True) -> dict:
    """The voyage rehearsed here before a hire: returns the quote to hire (the cheapest class its measured memory fits),
    or raises RehearsalFailed with every reason found. Nothing is hired and nothing is spent. `lists` False: the
    voyage's lists come from a resolver of its own (a test's), not from files, so they are not looked for."""
    problems: list[str] = []
    if lists and (missing := missing_lists(spec)):
        problems.append(f"the spec names list(s) that are not here, so no box would get them: {', '.join(missing[:5])}")
    if REHEARSE_TAR:
        code = code if code is not None else code_carried(spec)
        problems += tar_problems(paths.ROOT, code, need=voyage_lists(spec))
    from nothingup.viable.s1_operations import cargo as _cargo

    if not _cargo.uses_cloud_megashards_only(spec):
        with contextlib.suppress(Exception):  # the cargo's books; a library that cannot be read is said, not raised
            problems += book_problems(prep, carried_data(prep.tokeniser.id, voyage_books(prep)))
    chosen = quotes[0] if quotes else None
    over = overflowed(spec, rec)
    if over and quotes:
        roomier = [q for q in quotes if vram_of(q) > over[0]]
        if not roomier:
            problems.append(f"a voyage of this shape ran out of memory on a {over[1]} ({over[0]:.0f} GB, {over[2]}); no class "
                            f"quoted ({', '.join(q['gpu'] for q in quotes)}) is larger: split the step (optim.micro_batch) "
                            f"or name a larger class (gpu:)")  # fmt: skip
        else:
            if roomier[0] is not quotes[0]:
                log(f"charter: rehearsal: this shape ran out of memory on a {over[1]} ({over[2]}): hiring "
                    f"{roomier[0]['gpu']} instead")  # fmt: skip
            quotes = roomier
            chosen = quotes[0]
    peak = measured_peak_gb(spec, rec)
    if peak and quotes:
        fit = [q for q in quotes if vram_of(q) - VRAM_MARGIN_GB >= peak[0]]
        if not fit:
            problems.append(f"a voyage of this shape peaked at {peak[0]:.1f} GB on a hired box ({peak[1]}); no class quoted "
                            f"({', '.join(q['gpu'] for q in quotes)}) holds that with {VRAM_MARGIN_GB:.0f} GB to spare")  # fmt: skip
        elif fit[0] is not quotes[0]:
            log(f"charter: rehearsal: {quotes[0]['gpu']} holds {vram_of(quotes[0])} GB and this shape peaked at "
                f"{peak[0]:.1f} GB ({peak[1]}): hiring {fit[0]['gpu']} instead")  # fmt: skip
            chosen = fit[0]
    secs = eval_seconds(spec, rec)
    if secs and chosen and chosen.get("hours"):
        steps = max(0, int(p.get("total_steps") or 0) - int(p.get("start") or 0))
        parts, total = [], 0.0
        for kind, (every, _) in _evaluators(spec).items():
            if kind in secs and every:
                rounds = steps // every
                total += rounds * secs[kind][0]
                parts.append(f"{rounds} rounds of {kind} at {secs[kind][0]:.0f} s each (every {every} steps; measured on {secs[kind][1]})")
        share = total / (float(chosen["hours"]) * 3600)
        said = f"{' and '.join(parts)} would take {share:.0%} of the quoted {float(chosen['hours']):.1f} h"
        if share > EVAL_SHARE_MAX:
            problems.append(f"{said}: the voyage could not come in on time; read less often")
        elif share > EVAL_SHARE_WARN:
            log(f"charter: rehearsal: {said} (sailing; it is a large share)")
    if problems:
        raise RehearsalFailed("rehearsal: " + "; ".join(problems))
    log(f"charter: rehearsal passed ({'peak ' + format(peak[0], '.1f') + ' GB measured' if peak else 'no peak measured for this shape'})")
    return chosen


