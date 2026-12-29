"""S5: the charter's terms, the rules a voyage on a rented GPU sails under (2026-11-08, Justin: "i'm going to use
vast.ai can you build the code via the Liberty Machine system in order to leverage vast.ai").

A chartered voyage sails on a GPU hired from Vast.ai's marketplace instead of this Mac's: the same spec, on the
torch backend (thorp/train_torch.py), its rows and checkpoints brought home to the ledger. The terms are S5's: which
GPUs may be hired and at what ceiling an hour, from what kind of host, how much one voyage and one week may cost,
how many ships may be hired at once. The money is Justin's, so every number here is his to set: he adopted the
defaults as proposed (2026-11-08, "Adopt as proposed"; DECISIONS.md, "The charter"), and a change to any of them is
a row in metasystem.s5_charter_terms (the latest per term in force, every change kept, in whose words):

    uv run thorp charter term weekly_budget 40 --words "Justin, 8 November: ..."
    uv run thorp charter term gpus '{"RTX 4090": 0.45, "RTX 5090": 0.70}' --words "..."

The policy that holds a voyage to these terms is liberty_machine.POLICIES["charter"] (checked by S3, thorp/viable/s3_control/
charter.py); the rest of the charter is S1 (thorp/viable/s1_operations/charter.py: the voyage), S2 (s2_coordination/
charter.py: one charter at a time, the ledger brought home), S3* (s3star_audit/charter.py: nothing hired is
forgotten) and S4 (s4_intelligence/market.py: the market read).
"""

from __future__ import annotations

import json
import re

from nothingup.kernel.errors import NotFound

ADOPTED = "2026-11-08, Justin (Vast.ai chosen; the terms adopted as proposed)"

DEFAULTS: dict = {
    # the GPU classes that may be hired, by Vast.ai's gpu_name, each with its ceiling in dollars an hour
    # (the market in November 2026: a 4090 from about $0.20 to $0.50, a 5090 $0.40 to $0.65, an H100 $1.90 to
    # $2.40 on verified hosts)
    "gpus": {"RTX 4090": 0.50, "RTX 5090": 0.75, "H100 SXM": 2.60, "H100 PCIE": 2.30},
    # the host: datacenter-verified only (unverified hosts run 20-40% over their sticker, verified 3-13%),
    # reliable, with a fast enough line to carry the library up and the checkpoints home
    "verified": True,
    # countries whose hosts are never hired, by ISO code: from mainland China GHCR is blocked, so a box there answers
    # "external image source not authorised" and never pulls the image (15 December: 32 hires lost, most of them waiting
    # out the 15-minute provision limit). Hong Kong and Taiwan keep their own codes.
    "exclude_countries": ["CN"],
    # whether the object store is proved with the box's own credentials before each hire, and the Vast lane held while it
    # refuses them (s1 store_preflight, 16 December). Off only if the check itself is wrong.
    "store_preflight": True,
    # the GPU providers to quote, in order of preference (s1 gpu_provider): the first with an offer inside the terms is
    # hired from, so a second provider takes over when the first has nothing. Only `vast` has an adapter today.
    "providers": ["vast"],
    # fit-out speed-ups, both off until a box has run a voyage with them (16 December, audit finding 7):
    # `ssh_multiplex` shares one ssh connection per box between every command and poll; `overlap_cargo` sends a small data
    # cargo (up to `overlap_cargo_max_mb` on the wire) while the box's kernel and Node checks run, instead of after them
    "ssh_multiplex": False,
    "overlap_cargo": False,
    "overlap_cargo_max_mb": 400,
    "min_reliability": 0.98,
    "min_inet_down_mbps": 200,
    "min_inet_up_mbps": 100,
    # a floor only: the charter hires no host whose driver is older than the CUDA the lock's torch is built
    # against (s1 vast.required_cuda: 13.2 for torch 2.15's wheels on 12 November, when this still said 12.8)
    "min_cuda": 12.8,
    "disk_gb": 80,
    "megashard_disk_gb": 40,
    # ceiling on Vast.ai's separate `storage_cost` ($/GB/month) to block cheap-GPU / high-storage bait-and-switch hosts
    "max_storage_cost": 0.50,
    # how a box is hired: `auto` selects `bid` (Vast.ai's interruptible spot market at `bid_margin` * min_bid, with
    # automatic preemption rehire) for voyages >= 2h and `ondemand` for < 2h probes/sprints, falling back to `ondemand`
    # when no interruptible offer keeps the terms. Explicit `ondemand` or `bid` overrides `auto`.
    "offer_type": "auto",
    "bid_margin": 1.15,
    # settings a hired box trains with, from BOX_ENV_KEYS only (26 November): {"NOTHINGUP_GRAD_OVERLAP": "1"} sends the
    # cards' gradients while backward runs (thorp/distributed.py GradOverlap); {"NOTHINGUP_TORCH_COMPILE_MODE": "max-autotune-no-cudagraphs"}
    # autotunes Triton kernels on long flagship runs. Read at each hire, so a change needs no coordinator restart; a voyage
    # resumed on a new hire takes the setting in force then.
    "box_env": {"NOTHINGUP_TORCH_COMPILE_MODE": "max-autotune-no-cudagraphs"},
    "image": "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime",
    # the prebuilt box image (Dockerfile.cuda, published public-read to GHCR): the charter hires
    # `<this>:cu128` / `<this>:cuda-<hash>` / `<this>:lock-<hash>` when published, so a box arrives
    # with torch/triton/torchao/fla-core/liger-kernel/cloud wheels already baked in `/root/thorp/.venv`;
    # otherwise falls back to `image` above and syncs on the box. Empty turns it off.
    "box_image": "ghcr.io/nothing-up/nothingup-cuda",
    # the money: the week's spend (Monday to Sunday, Brisbane) and the credit kept in hand. One voyage has no ceiling of its
    # own (20 November, Justin: "i don't care about per voyage limits we should only weekly limits for now"): None,
    # so a voyage may spend what is left of the week. A number here would cap a voyage again (`voyage_cap`).
    "voyage_budget": None,
    "weekly_budget": 30.0,
    "credit_margin": 1.25,  # the account's credit must cover the quote this many times over
    # how long a hired ship may stay out: the quote's hours times this, then it is brought home and released
    "overrun": 1.5,
    "max_instances": 1,  # ships hired at once (S2)
    # how long a box whose voyage came home may wait for the next voyage the Vast lane will sail (19 November, the
    # training ROI analysis: set-up and the trip home were 8.3 minutes a hire, longer than the training on 10 of 34).
    # Kept only when such a voyage is queued and can use the class; released, costed, once this runs out. 0: never.
    "keep_box_min": 15.0,
    # the purser, S3's allocation of the backlog between local and foreign waters (DECISIONS.md, "The purser",
    # 8 November, Justin: "Accept all five"; built 12 November). `off` calls nothing; `advisory` writes its call
    # beside each line (metasystem.s3_allocations, the queue page) and routes nothing, so `vast:` lines still decide;
    # `routing` sails the lines it calls foreign on the Vast lane. Advisory for a week first, as decided.
    "purser": "advisory",
    # the expeditions whose voyages may sail abroad: a comparison is kept in one set of waters (a torch voyage
    # starts from other random weights), so every other expedition is local until Justin says
    "foreign_expeditions": ["table_talk"],
    # the smallest size the purser may send abroad (a preset of models.registry.PRESETS; empty: any). 12 November,
    # Justin: "don't send lines to 4090 for 300k and 1m, only send 9m and up to vast": the 4090 ran a 300k at 0.46
    # of this Mac's speed. A line pinned `vast:` still sails abroad: the pin is a person's decision, not the purser's.
    "foreign_min_preset": "",
    # the biggest size this Mac's lane runs (a preset of models.registry.PRESETS; empty: no ceiling). 13 November,
    # Justin, of proposal #27: "we have a fixed reserve and anything 21m and up goes to vast". A voyage above it is a
    # Vast voyage whatever its expedition (the coordinator's parse, s2 lanes.mac_ceiling), within the money terms
    # above; a line a person pins with `mac:` is the one way to sail it here. The purser's two terms above are the
    # other direction (what it may send abroad); this is what may not stay.
    "mac_max_preset": "",
    # the memory the Mac lane keeps free for models under 8B (the site's translator, the console's small models), in GB.
    # Same decision. It is a number S5 holds and the pages show: what enforces it today is `mac_max_preset`, since no
    # voyage's footprint has been measured to hold a line against it (proposal #27 asked for that measurement first).
    "mac_reserve_gb": 0.0,
    # a hire only when it brings the voyage home at least this much sooner, in hours and as a share of its wait
    "margin_hours": 1.0,
    "margin_fraction": 0.25,
    # the queue's planning cycle (12 November, Justin: "the optimal way to schedule the queue every 12 hours to
    # maximise speed and maintain the cost ceilings"): every this many hours S3* closes the last cycle's books,
    # S4 folds in what was measured, and the purser plans the next. The week's budget is released a cycle at a
    # time (what is left over the cycles left), so no cycle can spend the rest of the week's money.
    "cycle_hours": 12.0,
    # how the week's budget is released (12 November, Justin: "the daily limit on vast is overkill, i prefer just
    # the weekly limit"): `week`, the whole of what is left of the week may be spent in any cycle, so the only
    # ceiling is `weekly_budget` (with `voyage_budget` and the overrun reserve); `cycle`, what is left spread over
    # the cycles left in the week, as it was built. The cycle still plans every `cycle_hours`; only the money changes.
    "budget_release": "week",
    # the breaker (S2): this many fit-outs failing in a row on a charter lane pauses it, so a dead hour is not
    # repeated down the queue. A box that fails before its voyage sails is retried abroad, not sailed here.
    "box_failures_before_pause": 2,
    # the Mac breaker (S2, 24 November, the audit): this many local spec lines failing within five minutes of
    # launching in a row pauses the lane - a line that failed that soon never really sailed, and the next of its
    # batch will end the same way (fifteen 400k lines, all FileNotFoundError, thirty seconds each)
    "mac_failures_before_pause": 5,
    # S4's intelligence audit (the judge, Qwen3.8 27B, and a turn of the cycle) is queued at the top of the Mac lane
    # after this many lines have ended, so the 15 GB model has the Mac to itself; 0 never queues it
    "intelligence_audit_every": 5,
    # S5 policy terms migrated from ambient env vars (24 November, VSM audit #3):
    # - auto_release_orphans: whether S3*'s audit destroys orphaned Vast instances past their deadline (on by default;
    #   hard fallback TTL still prevents silent runaway billing)
    # - mac_seats: S5's seat cap for the Mac lane (None delegates to metasystem.s2_lanes.seats / metasystem.s2_lane_defs.seats)
    # - auto_backlog: whether an idle Mac lane may auto-enqueue the top valid S4 backlog item as `fill:` (off by default)
    "auto_release_orphans": True,
    "mac_seats": None,
    "auto_backlog": False,
}

PURSER_MODES = ("off", "advisory", "routing")

# S4's starting guess of what each class delivers on a small GPT (bf16, effective TFLOP/s, about 30 to 40% of the
# card's dense peak at these widths); replaced by the measured rate once a voyage of that class and preset has
# sailed (s4_intelligence.market.throughput)
EFFECTIVE_TFLOPS: dict[str, float] = {"RTX 4090": 55.0, "RTX 5090": 80.0, "H100 SXM": 220.0, "H100 PCIE": 160.0}
SETUP_HOURS = 0.35  # the ship made ready: image pulled, uv sync of torch, the library carried up, and home again


# the settings S5's `box_env` term may give a box. 27 November (the 0.5B speed plan): the FP8 recipe, the gradient
# all-reduce's dtype, Liger's fused cross-entropy, evaluations left to `thorp score`, the GPU->CPU sync interval,
# Muon's Newton-Schulz shared over the cards, one compiled graph a block, and the doc-mask attention's kernels.
BOX_ENV_KEYS = frozenset({
    "NOTHINGUP_GRAD_OVERLAP", "NOTHINGUP_TORCH_COMPILE_MODE", "NOTHINGUP_FP8_RECIPE", "NOTHINGUP_GRAD_DTYPE", "NOTHINGUP_LIGER",
    "NOTHINGUP_DEFER_ABROAD", "NOTHINGUP_DEFER_ALL_EVALS", "NOTHINGUP_SYNC_EVERY", "NOTHINGUP_MUON_SHARD", "NOTHINGUP_COMPILE_BLOCKS",
    "NOTHINGUP_FLASH_VARLEN", "NOTHINGUP_FLEX_COMPILE", "NOTHINGUP_DIST_STRATEGY", "NOTHINGUP_EMA_CPU",
    "NOTHINGUP_CHECKPOINT_EVERY_MIN",  # the interruptible-hire cadence (audit finding 8); the charter's own default is set after these
})  # fmt: skip


def image_cuda(image: str) -> float | None:
    """The CUDA version an image name carries (`...-cuda12.8-...` or a `cu128` tag), or None when it says none."""
    m = re.search(r"cuda[-_]?(\d+)\.(\d+)", image or "", re.I)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    m = re.search(r"(?<![a-z0-9])cu(\d{2})(\d)(?!\d)", image or "", re.I)
    return float(f"{m.group(1)}.{m.group(2)}") if m else None


def validate_term(term: str, value, t: dict | None = None) -> list[str]:
    """Why a proposed value for `term` should be refused (an empty list when it is fine)."""
    out: list[str] = []
    if term == "box_env":
        if not isinstance(value, dict):
            return ["box_env must be an object of {KEY: value}"]
        left = sorted(set(value) - BOX_ENV_KEYS)
        if left:
            out.append(f"box_env keys not allowed (a hired box would drop them): {left}; allowed: {sorted(BOX_ENV_KEYS)}")
    elif term == "image":
        cuda = image_cuda(str(value))
        floor = float((t or terms()).get("min_cuda") or 0.0) if cuda is not None else 0.0
        if cuda is not None and cuda < floor:
            out.append(f"image {value!r} is CUDA {cuda}, under the terms' min_cuda {floor}: the lock's torch cannot run on it")
    elif term == "exclude_countries":
        if not isinstance(value, list) or not all(isinstance(x, str) and len(x) == 2 for x in value):
            out.append("exclude_countries must be a list of two-letter ISO country codes")
    return out


def terms_problems(t: dict | None = None, over: dict | None = None) -> dict[str, list[str]]:
    """What is wrong with the terms in force, as `{"errors": [...], "warnings": [...]}`: overrides for terms that no
    longer exist, a `box_env` key a hired box would drop, an image under the CUDA floor (ignored by `terms()`), and
    advisories on unverified hosts and a slow line. Never raises."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        over = overrides() if over is None else over
        t = terms() if t is None else t
        for k in sorted(set(over) - set(DEFAULTS)):
            errors.append(f"override for {k!r}: no such term any more; it is ignored")
        left = sorted(set(over.get("box_env") or {}) - BOX_ENV_KEYS) if isinstance(over.get("box_env"), dict) else []
        if left:
            errors.append(f"box_env holds keys a hired box drops: {left}")
        if "image" in over:
            cuda = image_cuda(str(over["image"]))
            if cuda is not None and cuda < float(t.get("min_cuda") or 0.0):
                errors.append(f"the image override {over['image']!r} is CUDA {cuda}, under min_cuda {t.get('min_cuda')}: ignored")
        if not t.get("verified"):
            warnings.append("verified is off: unverified hosts are hired (they run 20 to 40% over sticker and often fail to pull the image)")
        if float(t.get("min_inet_down_mbps") or 0) < 200:
            warnings.append(f"min_inet_down_mbps is {t.get('min_inet_down_mbps')}: a 12 GB image takes over 8 min to pull on a 200 Mb/s line")
    except Exception as e:  # noqa: BLE001
        errors.append(f"the terms could not be read ({e.__class__.__name__}: {e})")
    return {"errors": errors, "warnings": warnings}


def overrides() -> dict:
    """S5's changes in force, {term: value}: the latest row per term in metasystem.s5_charter_terms (a hired box: its papers)."""
    from nothingup.viable import store

    if store.papers():
        return dict(store.read_papers().get("charter_terms") or {})
    from sqlalchemy import select

    from nothingup.viable.records import CharterTerm

    with store.session() as s:
        out = {}
        for r in s.scalars(select(CharterTerm).order_by(CharterTerm.id)):
            out[r.term] = r.value
        return out


def voyage_cap(t: dict) -> float | None:
    """One voyage's own ceiling in dollars, or None when only the week's budget binds (from 20 November)."""
    v = t.get("voyage_budget")
    return None if v in (None, "", 0, 0.0) else float(v)


def set_term(term: str, value, words: str = "", *, role: str = "sovereign") -> None:
    """A change to one term, kept (the latest in force). Gated on S5 policy sign-off (sovereign only)."""
    from nothingup.viable import rbac, store
    from nothingup.viable.records import CharterTerm

    dec = rbac.can_sign_off_policy(role)
    if not dec.allowed:
        raise PermissionError(dec.reason)
    if term not in DEFAULTS:
        raise NotFound(f"no charter term {term!r}; the terms: {sorted(DEFAULTS)}")
    bad = validate_term(term, value)
    if bad:
        raise ValueError("; ".join(bad))
    with store.session() as s:
        s.add(CharterTerm(term=term, value=value, words=words))


def terms() -> dict:
    """The terms in force: the defaults, each overridden by S5's latest change to it (a dict term merged)."""
    t = json.loads(json.dumps(DEFAULTS))
    for k, v in overrides().items():
        t[k] = {**t[k], **v} if isinstance(t.get(k), dict) and isinstance(v, dict) else v
    cuda = image_cuda(str(t.get("image") or ""))
    if cuda is not None and cuda < float(t.get("min_cuda") or 0.0):
        t["image"] = DEFAULTS["image"]  # a stale override (15 December: CUDA 12.4 under a 12.8 floor) never boots a box
    return t


def check(spec: dict) -> list[str]:
    """The policy's check (liberty_machine.POLICIES["charter"]): a spec that asks for a charter carries its quote (written by
    s1_operations.charter.quote before the gate is asked), and the quote must keep the terms. A spec that asks for
    none is not governed."""
    ch = spec.get("charter")
    if not ch:
        return []
    from nothingup.viable.s3_control import charter as s3

    q = ch.get("quote")
    if not q:
        return ["asks for a charter but carries no quote (thorp charter quote SPEC)"]
    return s3.violations(q, terms())
