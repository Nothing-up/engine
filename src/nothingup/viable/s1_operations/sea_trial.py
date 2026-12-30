"""The sea trial: how fast a hired box really is, read from the voyage's own first steps (26 November).

Three things the charter had no way to know until a voyage had run out its quote:

- **A slow host.** The same 50m spec stepped at 466 ms on one RTX 4090 (50m@c14) and 648 ms on another (50m@c15):
  39% longer, for the same price an hour, and nothing looked. Once the voyage has made its first few hundred steps
  (past the compile), its rate is read from the box's log and set beside the best this shape has made on this class
  and number of cards. A box more than `SLOW_AT` short of it is released, its host is set aside like one that never
  boarded, and another is hired: the voyage has lost a few minutes, not a third of its time. The last hire the
  charter may make is kept whatever its speed (a slow box is better than no voyage).
- **The quote.** The market prices a voyage by its size (preset), so 50m@c10-16x384 and -36x304 were quoted at the
  8x640's rate and ran 3.2x and 4.9x slower: both overran their deadlines ($5 each) and came home unfinished. A quote
  now reads the voyage's own shape first (`rate`), and the trial's measured rate re-sets the deadline and is put to
  the budget again; a voyage the budget cannot finish at its real speed is brought home at once.
- **A box that slows.** 50m@c14 stepped at 466 ms for 50,000 steps and 638 ms for its last 8,000. After the trial
  the charter keeps reading: a fall of more than `SLOWED_AT` is said in the charter's log (not acted on).

Two checks run before the cargo (26 November, the fourth ROI pass): the data cargo is the longest step of a fit-out
(the 50m's shards are ~36 GB over a ~2 MB/s uplink), so a box that cannot sail should be found before it, not after.

- **The card** (`card_check`, seconds after ssh): `nvidia-smi` on the box. A card already holding memory is another
  renter's or a dead process's: 50m@c16's two $0.148/h hires died at their first CUDA call (`cuDevicePrimaryCtxRetain`
  out of memory) after their cargo had gone aboard. Fewer cards than the voyage asks for, or a driver that cannot see
  its card, fails the same way.
- **The speed** (`box_trial`, after the code and the environment): the pass trial (`thorp/pass_trial.py`, random
  tokens, so nothing of the corpus is needed) times the voyage's own step on the box, and the box is set beside the
  best this shape has made on its class. The same gate as the sea trial (`SLOW_AT`), read an upload earlier. The pass
  trial leaves out the optimiser and the data loader, so it reads a few per cent fast and errs towards keeping a box;
  its own readings are kept (the spend log's `box trial`), and once a shape has one they are its yardstick. The sea
  trial still reads the voyage's first real steps after.

Nothing here changes what a voyage trains: it chooses and times the box only.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import statistics
import subprocess

from nothingup.viable.s1_operations.box import SlowHost

SLOW_AT = 0.80  # a box below 80% of the best rate this shape has made on its class is a slow host (NOTHINGUP_SLOW_HOST)
SWAP_H = 1.0  # hours a slow box must cost the voyage before another is worth hiring: a fit-out is about 25 minutes, and near half fail
BOX_TRIAL_FLOOR = 0.55  # when a shape is unmeasured at sea, steps below 55% of its own box_trial catch silent kernel fallbacks
SLOWED_AT = 0.75  # after the trial: a fall below 75% of the trial's own rate is said
TRIAL_SKIP = 150  # steps past the voyage's start before a reading counts (the compile and the allocator's warm-up)
TRIAL_READINGS = 6  # the log's readings (one each 50 steps) the trial takes the median of
MULTI_CARD_GUESS = 0.7  # N cards' rate as N x one card's x this, until a box of N has sailed the shape
BUSY_GB = 2.0  # a card holding more than this before anything of ours has run is in use (NOTHINGUP_BUSY_GB)
SMI = "nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits"

_STEP = re.compile(r"step (\d+)/\d+ loss \S+(?: mtp \S+)? lr \S+ (\d+) tok/s")
_CARDS = re.compile(r" x(\d+)(?:\s|$|·)")


def slow_at() -> float:
    try:
        return min(1.0, max(0.0, float(os.environ.get("NOTHINGUP_SLOW_HOST", SLOW_AT))))
    except ValueError:
        return SLOW_AT


def cards_of(spec: dict) -> int:
    return max(1, int(spec.get("cards") or 1))


def cards_of_hardware(hw: str) -> int:
    """The cards a run's `hardware` names: train_torch writes "... RTX 4090 x4 · vast.ai ..." for several."""
    m = _CARDS.search(str(hw or "").split("·")[0] + " ")
    return int(m.group(1)) if m else 1


def check_cards(spec: dict) -> None:
    """Refused at home, before a quote or a hire: what the torch loop refuses on several cards (train_torch), so a
    paid box never learns it. `data.megashards` and `optim.loss_mask` were refused here until 27 November, after the
    loop had learned both (each card reads its own slice of a pack; a masked loss's gradients are averaged by each
    card's count of supervised tokens): the list is the loop's own again."""
    n = cards_of(spec)
    if n == 1:
        return
    m, o = spec.get("model") or {}, spec.get("optim") or {}
    rows = int(o["batch_tokens"]) // int(m["context"])
    if rows % n:
        raise ValueError(f"cards: {n}: the {rows} windows a step do not share evenly over {n} cards")
    stretch_raw = m.get("stretch")
    to = int(stretch_raw.get("to") or 0) if isinstance(stretch_raw, dict) else int(stretch_raw or 0)
    if to and (int(o["batch_tokens"]) // to) % n:  # the long windows too (27 November): the loop refuses it at its first line
        raise ValueError(f"cards: {n}: the stretch's {int(o['batch_tokens']) // to} windows of {to} a step do not share evenly over {n} cards")
    for ph in spec.get("phases") or ():
        ph_ctx = int((ph if isinstance(ph, dict) else {}).get("context") or 0)
        ph_bt = int((ph if isinstance(ph, dict) else {}).get("batch_tokens") or o["batch_tokens"])
        if ph_ctx and (ph_bt // ph_ctx) % n:
            raise ValueError(
                f"cards: {n}: phase {(ph if isinstance(ph, dict) else {}).get('name')!r} has "
                f"{ph_bt // ph_ctx} windows of {ph_ctx} a step, which do not share evenly over {n} cards"
            )
    sc = o.get("scaffold") or {}
    uneven = [k for k, on in (("a scaffold's pinned heads", sc.get("heads")), ("riddles", sc.get("riddles")),
                              ("a teacher", o.get("teacher")), ("an attention alignment", o.get("align")),
                              ("optim.copy_weight", (o.get("copy_weight") or {}).get("alpha"))) if on]  # fmt: skip
    if uneven:
        raise ValueError(f"cards: {n} with {', '.join(uneven)}: not proven to train as one card does; sail it on one")


def store_check(box, rid: str, log=lambda *a: None) -> None:
    """Pre-flight check on the box when `NOTHINGUP_OBJECT_STORE` is set (Phase 5B).

    Proves the box can authenticate to `NOTHINGUP_OBJECT_STORE` using its scoped
    `/root/thorp/data/charter/<rid>.store.env` credentials and write + delete a 16-byte
    probe under `checkpoints/<rid>/.probe` before launching a multi-day run.
    """
    store_url = os.environ.get("NOTHINGUP_OBJECT_STORE", "").strip()
    if not store_url:
        return
    from nothingup.viable.s1_operations.box import remote_store_env_path

    env_path = remote_store_env_path(rid)
    probe_py = (
        "import os, tempfile; from pathlib import Path; "
        "from nothingup.kernel import object_store; "
        "st = object_store.open_store(); "
        "assert st is not None, 'NOTHINGUP_OBJECT_STORE not openable'; "
        f"key = 'checkpoints/{rid}/.probe'; "
        "tmp = Path(tempfile.mktemp()); tmp.write_bytes(b'thorp-probe-16b!'); "
        "st.upload_file(tmp, key); "
        "tmp2 = Path(tempfile.mktemp()); st.download_file(key, tmp2); "
        "assert tmp2.read_bytes() == b'thorp-probe-16b!'; "
        "st.delete_keys([key]); "
        "tmp.unlink(missing_ok=True); tmp2.unlink(missing_ok=True); "
        "print('store_check ok')"
    )
    cmd = (
        f"cd /root/thorp && "
        f"if [ -f {shlex.quote(env_path)} ]; then . {shlex.quote(env_path)}; fi && "
        f"NOTHINGUP_OBJECT_STORE={shlex.quote(store_url)} "
        f"$([ -x .venv/bin/python ] && echo .venv/bin/python || echo backend/.venv/bin/python) -c {shlex.quote(probe_py)}"
    )
    r = box.sh(cmd, check=False, timeout=90)
    if r.returncode != 0:
        raise RuntimeError(f"object-store pre-flight check failed on box: {(r.stderr or r.stdout or '').strip()[-400:]}")
    log(f"charter: object-store pre-flight probe passed on box for {rid[:12]}")


MIN_NCCL_BUSBW_GBS = 6.0  # 1 Dec, final: the floor was 15 for 8-GPU hosts. For this 2-card 70m (batch 65536, step ~0.25 s)
# the all-reduce is ~140 MB: 7.5 GB/s costs ~7% of a step, 6 GB/s ~10% — both worth sailing on. At 12 the charter threw
# back five hosts in a row (12.87, 7.47, 5.95, 3.97, 3.62, 2.98) and never reached a card pair; at 6 the ~7.5 and ~6 hosts
# pass, and genuinely broken pairs (below 6, mining risers) still fail.
MIN_SHM_MB = 4096


def _nccl_probe_script() -> str:
    """Self-contained multi-rank collective probe script (NCCL on CUDA, Gloo fallback on CPU)."""
    return (
        "import json, os, time, torch, torch.distributed as dist; "
        "use_cuda = torch.cuda.is_available(); "
        "(not use_cuda) and os.environ.__setitem__('MASTER_ADDR', '127.0.0.1'); "
        "dist.init_process_group('nccl' if use_cuda else 'gloo'); "
        "r, w = dist.get_rank(), dist.get_world_size(); "
        "lr = int(os.environ.get('LOCAL_RANK', r)); "
        "dev = torch.device(f'cuda:{lr}') if use_cuda else torch.device('cpu'); "
        "use_cuda and torch.cuda.set_device(lr); "
        "nbytes = (256 * 1024 * 1024) if use_cuda else (4 * 1024 * 1024); "
        "total_elems = max(w, (nbytes // 2 // w) * w); "
        "dt_type = torch.bfloat16 if use_cuda else torch.float32; "
        "elem_bytes = 2 if use_cuda else 4; "
        "full = torch.ones(total_elems, dtype=dt_type, device=dev); "
        "shard = torch.empty(total_elems // w, dtype=dt_type, device=dev); "
        "step = (lambda: (dist.reduce_scatter_tensor(shard, full), dist.all_gather_into_tensor(full, shard))) "
        "if use_cuda else (lambda: dist.all_reduce(full)); "
        "step(); "
        "use_cuda and torch.cuda.synchronize(dev); t0 = time.perf_counter(); "
        "iters = 10 if use_cuda else 5; "
        "[step() for _ in range(iters)]; "
        "use_cuda and torch.cuda.synchronize(dev); dt = max(1e-6, time.perf_counter() - t0); "
        "bytes_per_iter = total_elems * elem_bytes * 2 * (w - 1) / w; "
        "busbw = (bytes_per_iter * iters) / dt / 1e9; "
        "r == 0 and print('NCCL_PROBE_JSON:' + json.dumps({'busbw_gbs': round(busbw, 2), 'world_size': w, 'backend': 'nccl' if use_cuda else 'gloo'})); "
        "dist.destroy_process_group()"
    )


def _torchrun_probe_argv(
    num_procs: int,
    *,
    torchrun_bin: str = "/root/thorp/.venv/bin/torchrun",
    python_bin: str = "/root/thorp/.venv/bin/python",
    local_addr: str = "127.0.0.1",
) -> list[str]:
    """Build a valid `torchrun --standalone --nproc_per_node=N --local-addr=127.0.0.1 --no-python <python> -c <probe>` argv."""
    return [
        torchrun_bin,
        "--standalone",
        f"--nproc_per_node={int(num_procs)}",
        f"--local-addr={local_addr}",
        "--no-python",
        python_bin,
        "-c",
        _nccl_probe_script(),
    ]


def multi_gpu_check(
    box,
    num_gpus: int,
    log=lambda *a: None,
    *,
    min_busbw_gbs: float = MIN_NCCL_BUSBW_GBS,
    timeout_s: int = 45,
) -> dict:
    """Pre-cargo 8-GPU PCIe/NCCL bus-bandwidth, IOMMU P2P & `/dev/shm` gate (Phase 6.2).

    Runs immediately after `card_check` (before pulling shards) so mining-riser or broken-IOMMU hosts
    are rejected in <30 s for <$0.03:
      1. Inspects `/dev/shm`: if < 4096 MB, injects `NCCL_SHM_DISABLE=1` into `box.env`.
      2. Runs a bounded `torchrun --standalone --nproc_per_node={num_gpus} --no-python <py> -c ...`
         micro-probe timing 10 iterations of `reduce_scatter_tensor` + `all_gather_into_tensor`
         on a 256 MB BF16 buffer (with CPU `gloo` fallback for local integration testing).
      3. If standard P2P hangs/fails, retries once with `NCCL_P2P_DISABLE=1` and persists it in `box.env`
         when busbw >= `min_busbw_gbs`; otherwise raises `SlowHost`.
    """
    n = max(1, int(num_gpus))
    if n <= 1:
        return {"ok": True, "busbw_gbs": None, "shm_mb": None, "env": {}}

    env_updates: dict[str, str] = {}
    shm_mb: int | None = None
    r_shm = box.sh("df -BM /dev/shm | awk 'NR==2 {gsub(/M/,\"\",$2); print $2}'", check=False, timeout=15)
    if r_shm.returncode == 0 and (r_shm.stdout or "").strip().isdigit():
        shm_mb = int(r_shm.stdout.strip())
        if shm_mb < MIN_SHM_MB:
            env_updates["NCCL_SHM_DISABLE"] = "1"
            log(f"sea_trial: /dev/shm is {shm_mb} MB (< {MIN_SHM_MB} MB) — setting NCCL_SHM_DISABLE=1")

    probe_cmd = " ".join(shlex.quote(tok) for tok in _torchrun_probe_argv(n))

    def _run_probe(extra_env: dict[str, str]) -> tuple[bool, float | None, str]:
        env_prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in sorted(extra_env.items()))
        cmd = f"cd /root/thorp && {env_prefix}timeout 20 {probe_cmd}"
        try:
            r = box.sh(cmd, check=False, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # 1 Dec: a P2P hang left the probe spinning past the ssh window; the TimeoutExpired used to escape uncaught,
            # so the NCCL_P2P_DISABLE=1 retry below never ran and the host was abandoned with a traceback. A hung
            # probe is a failed probe: the retry (and the SlowHost after it) decides.
            return False, None, f"the {n}-GPU NCCL probe hung past {timeout_s:.0f}s (P2P hang)"
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        for line in out.splitlines():
            if "NCCL_PROBE_JSON:" in line:
                try:
                    payload = json.loads(line.split("NCCL_PROBE_JSON:", 1)[1].strip())
                    return True, float(payload["busbw_gbs"]), out
                except (ValueError, KeyError, TypeError):
                    pass
        return False, None, out.strip()[-300:]

    ok, busbw, msg = _run_probe(env_updates)
    if not ok:
        log(f"sea_trial: {n}-GPU NCCL P2P probe failed ({msg[:120]}) — retrying with NCCL_P2P_DISABLE=1")
        retry_env = {**env_updates, "NCCL_P2P_DISABLE": "1"}
        ok, busbw, msg = _run_probe(retry_env)
        if ok:
            env_updates = retry_env

    if not ok or busbw is None:
        raise SlowHost(f"{n}-GPU NCCL probe failed even with NCCL_P2P_DISABLE=1: {msg}")
    if busbw < float(min_busbw_gbs):
        raise SlowHost(
            f"{n}-GPU NCCL busbw {busbw:.2f} GB/s is below floor {min_busbw_gbs:.1f} GB/s (slow PCIe/riser host)"
        )
    if env_updates and hasattr(box, "env") and isinstance(box.env, dict):
        box.env.update(env_updates)
    log(
        f"sea_trial: {n}-GPU NCCL probe passed ({busbw:.2f} GB/s busbw"
        + (f", env={env_updates}" if env_updates else "")
        + ")"
    )
    return {"ok": True, "busbw_gbs": busbw, "shm_mb": shm_mb, "env": env_updates}


# ---------------------------------------------------------------- what this shape has made


def _speed_shape(spec: dict) -> tuple:
    """What a step's time depends on: the hull, the window, the batch and the scaffold (charter._shape), and the
    K/V heads and feed-forward."""
    from nothingup.viable.s1_operations import charter

    m = spec.get("model") or {}
    o = spec.get("optim") or {}
    return (
        *charter._shape(spec),
        m.get("kv_heads"),
        m.get("feed_forward"),
        m.get("mixer"),
        *((m.get("ffn_ratio"),) if m.get("ffn_ratio") else ()),
        *((f"mtp{m['mtp']}",) if m.get("mtp") else ()),
        *((o.get("name"),) if o.get("name") and o.get("name") != "adamw" else ()),
        *(("fp8",) if o.get("fp8") else ()),
    )


def _hull_speed_shape(spec: dict) -> tuple:
    """`_speed_shape` without `optim.batch_tokens` (index 5 of `charter._shape`): changing gradient-accumulation batch
    size on the same hull, context, mixer, MTP, and optimiser runs at essentially the same (or higher) tokens/s."""
    s = _speed_shape(spec)
    return (*s[:5], *s[6:])


def _median_rate(rec, rid: str) -> float | None:
    with contextlib.suppress(Exception):
        rows = rec.query(
            "select step, value from metrics where run_id=:rid and name='tokens_per_s' and step>:step order by value",
            {"rid": rid, "step": TRIAL_SKIP},
        )
        if len(rows) >= TRIAL_READINGS or (
            len(rows) == 1 and int(rows[0]["step"]) >= TRIAL_SKIP + TRIAL_READINGS * 50
        ):
            return float(rows[len(rows) // 2]["value"])
    return None


def measured(spec: dict, gpu: str, rec, cards: int | None = None, *, ignore_batch: bool = False) -> list[tuple[str, float]]:
    """(run name, median tokens/s) for every voyage of this speed shape on this class and number of cards, oldest
    first."""
    from nothingup.viable.s1_operations import charter

    cards = cards or cards_of(spec)
    key_fn = _hull_speed_shape if ignore_batch else _speed_shape
    want = key_fn(spec)
    out = []
    for r in charter._cuda_runs(rec, (spec.get("model") or {}).get("preset")):
        if charter._class_of_hardware(r.get("hardware")) != gpu or cards_of_hardware(r.get("hardware")) != cards:
            continue
        if key_fn(r["spec"]) != want:
            continue
        v = _median_rate(rec, r["run_id"])
        if v:
            out.append((r.get("name") or r["run_id"][:12], v))
    return out


def best(spec: dict, gpu: str, rec, cards: int | None = None) -> tuple[float, str] | None:
    """The fastest median this shape has made on this class: what a good host does."""
    got = measured(spec, gpu, rec, cards)
    if not got:
        return None
    name, v = max(got, key=lambda x: x[1])
    return v, name


def _arch_class(m: dict) -> tuple | None:
    """Architecture-family throughput signature for pre-hire `rate()` matching: distinguishes
    architectures with dramatically different step costs (PaTH attention, MoE FFN, mHC,
    Block AttnRes) when `model.layout` is used instead of legacy `model.pattern`."""
    layout = m.get("layout")
    if isinstance(layout, list) and layout:
        has_moe = bool(m.get("moe")) or any(
            isinstance(layer, dict) and str(layer.get("feed_forward") or "").strip().lower() == "moe"
            for layer in layout
        )
        has_path = any(
            isinstance(layer, dict) and str(layer.get("positions") or "").strip().lower() == "path"
            for layer in layout
        )
        has_mhc = bool(m.get("mhc"))
        has_attn_res = bool(m.get("attn_res"))
        return ("layout", has_moe, has_path, has_mhc, has_attn_res)
    pat = str(m.get("pattern") or "").strip()
    if pat:
        return ("pattern", pat)
    return None


def rate(spec: dict, gpu: str, rec) -> tuple[float, str] | None:
    """The rate to quote this voyage at on this class: the slowest of the last three voyages of its own shape (as the
    market's `throughput` is for a size); else the same hull at a different batch size on the same card count; a box of
    several cards that none has sailed, one card's times the cards times MULTI_CARD_GUESS; an unmeasured shape of a
    measured size, its matching architecture family at the same depth and context when one has sailed, else that size's
    rate scaled by the layers (the 50m's hulls stepped at 7-12 ms a window a layer whatever their width), and then the
    trial re-sets it. None: the market's own figure stands."""
    n = cards_of(spec)
    got = measured(spec, gpu, rec, n)
    if got:
        v = min(x[1] for x in got[-3:])
        return v, f"measured {v:,.0f} tokens/s on this shape ({', '.join(x[0] for x in got[-3:])})"
    hull_got = measured(spec, gpu, rec, n, ignore_batch=True)
    if hull_got:
        v = min(x[1] for x in hull_got[-3:])
        return v, f"measured {v:,.0f} tokens/s on this hull ({', '.join(x[0] for x in hull_got[-3:])})"
    if n > 1:
        one = rate({**spec, "cards": 1}, gpu, rec)
        if one:
            v = one[0] * n * MULTI_CARD_GUESS
            return v, f"{n} cards unmeasured: one card's {one[0]:,.0f} tokens/s x {n} x {MULTI_CARD_GUESS} ({one[1]})"
        return None
    from nothingup.viable.s1_operations import charter

    m = spec.get("model") or {}
    layers = int(m.get("layers") or 0)
    want_ctx = int(m.get("context") or 0)
    want_arch = _arch_class(m)
    want_ffn = str(m.get("feed_forward") or "gelu")
    same_arch_slowest = None
    same_mhc_slowest = None
    slowest = None
    for r in charter._cuda_runs(rec, m.get("preset")):
        if r["spec"].get("rl"):
            continue
        if charter._class_of_hardware(r.get("hardware")) != gpu or cards_of_hardware(r.get("hardware")) != 1:
            continue
        rm = r["spec"].get("model") or {}
        their_ctx = int(rm.get("context") or 0)
        their_arch = _arch_class(rm)
        same_arch = want_arch is not None and their_arch == want_arch
        same_mhc_family = (
            isinstance(want_arch, tuple)
            and isinstance(their_arch, tuple)
            and len(want_arch) == 5
            and len(their_arch) == 5
            and want_arch[0] == "layout"
            and their_arch[0] == "layout"
            and want_arch[:4] == their_arch[:4]  # same (has_moe, has_path, has_mhc), e.g. mHC+AttnRes -> mHC
        )
        same_ffn = str(rm.get("feed_forward") or "gelu") == want_ffn
        ctx_same = their_ctx == want_ctx or (want_ctx > 0 and their_ctx >= want_ctx and (same_arch or same_mhc_family) and same_ffn)
        their = int(rm.get("layers") or 0)
        v = _median_rate(rec, r["run_id"]) if ctx_same and their and layers else None
        if v:
            scaled = v * min(1.0, their / layers)
            if same_arch and same_ffn and their == layers:
                if their_ctx == want_ctx:
                    arch_cand = (scaled, f"measured {scaled:,.0f} tokens/s on this arch ({r.get('name')})")
                else:
                    arch_cand = (scaled, f"shape unmeasured: {r.get('name')}'s {v:,.0f} tokens/s x {their}/{layers} layers")
                if same_arch_slowest is None or scaled < same_arch_slowest[0]:
                    same_arch_slowest = arch_cand
            elif same_mhc_family and same_ffn and their == layers and their_ctx == want_ctx:
                fam_cand = (scaled, f"measured {scaled:,.0f} tokens/s on this arch ({r.get('name')})")
                if same_mhc_slowest is None or scaled < same_mhc_slowest[0]:
                    same_mhc_slowest = fam_cand
            cand = (scaled, f"shape unmeasured: {r.get('name')}'s {v:,.0f} tokens/s x {their}/{layers} layers")
            if slowest is None or scaled < slowest[0]:
                slowest = cand
    return same_arch_slowest or same_mhc_slowest or slowest


def reprice(q: dict, spec: dict, rec, disk_gb: float = 0.0) -> dict:
    """The market's quote, re-timed at this shape's own rate (`rate`) when there is one; the hours, the GPU's cost and
    the extras follow it. A shape that has sailed is quoted at its own rate either way; a guess (an unmeasured shape) is
    taken only when it is slower than the market's own, except for several cards, which the market cannot price."""
    from nothingup.viable.s4_intelligence import market

    got = None
    with contextlib.suppress(Exception):
        got = rate(spec, q["gpu"], rec)
    if not got:
        return q
    tps, how = got
    setup_h = float(q.get("setup_hours") or 0.0)
    tokens = float(q.get("tokens") or 0.0)
    if not tokens:
        return q
    hours = tokens / tps / 3600 + setup_h
    if hours <= float(q["hours"]) and not how.startswith("measured") and cards_of(spec) == 1:
        return q  # a guess is only taken when it is slower than the market's own (the market knows no box of several cards)
    ex = market.extras(q, hours, disk_gb)
    return {**q, **ex, "hours": hours, "gpu_cost": hours * q["dph"], "cost": hours * q["dph"] + ex["extra_cost"],
            "speed": how}  # fmt: skip


# ---------------------------------------------------------------- the trial at sea


def readings(log_text: str) -> list[tuple[int, float]]:
    """(step, tokens/s) from the box's run log ("step 350/1473056 loss 5.10 lr 3.00e-04 70329 tok/s mem 6.3 GB")."""
    return [(int(a), float(b)) for a, b in _STEP.findall(log_text or "")]


class Trial:
    """The trial of one hire. `feed` it the box's log each poll; it says, once, "slow" (release and hire again),
    "over budget" (bring it home) or "ok", and after that watches for a box that slows."""

    def __init__(self, spec: dict, q: dict, p: dict, t: dict, rec, hire: dict, refuse_slow: bool = True, log=print):
        self.spec, self.q, self.p, self.t, self.hire, self.log = spec, q, p, t, hire, log
        self.refuse_slow = refuse_slow
        self.start = int(p.get("start") or 0)
        self.best = None
        self.box_best = None
        with contextlib.suppress(Exception):
            self.best = best(spec, q["gpu"], rec)
        if self.best is None:
            with contextlib.suppress(Exception):
                self.box_best = trial_best(spec, q["gpu"])
        self.tps: float | None = None
        self.verdict: str | None = None
        self.deadline: float | None = None
        self.latest: float | None = None  # when the voyage's spend cap runs out: no deadline is set past it
        self._said_slowed = 0.0

    def feed(self, log_text: str, now: float) -> str | None:
        rs = [(s, v) for s, v in readings(log_text) if s > self.start + TRIAL_SKIP]
        if self.verdict is None:
            if len(rs) < TRIAL_READINGS:
                return None
            self.tps = statistics.median(v for _, v in rs[:TRIAL_READINGS * 2])
            return self._judge(max(s for s, _ in rs), now)
        if self.tps and len(rs) >= TRIAL_READINGS:
            recent = statistics.median(v for _, v in rs[-TRIAL_READINGS:])
            if recent < self.tps * SLOWED_AT and now - self._said_slowed > 3600:
                self._said_slowed = now
                self.log(f"charter: the box has slowed: {recent:,.0f} tokens/s over its last readings, against "
                         f"{self.tps:,.0f} at its trial ({recent / self.tps:.0%})")  # fmt: skip
        return None

    def _judge(self, step: int, now: float) -> str:
        from nothingup.viable.s3_control import charter as s3

        tps, gpu = float(self.tps), self.q["gpu"]
        line = f"charter: sea trial on {gpu}: {tps:,.0f} tokens/s at step {step}"
        if self.best:
            line += f", {tps / self.best[0]:.0%} of this shape's best ({self.best[0]:,.0f}, {self.best[1]})"
        batch = int((self.spec.get("optim") or {}).get("batch_tokens") or 0)
        left = max(0.0, float(self.p.get("tokens_left") or 0) - (step - self.start) * batch)
        hours_left = left / tps / 3600
        if self.best and tps < self.best[0] * slow_at():
            lost_h = hours_left - left / float(self.best[0]) / 3600
            if self.refuse_slow and left and lost_h < SWAP_H:
                line += (f": slow (under {slow_at():.0%}), kept: it costs {lost_h:.1f} h on what is left, less than "
                         f"another hire would")  # fmt: skip
            elif self.refuse_slow:
                self.verdict = "slow"
                self.log(line + f": a slow host (under {slow_at():.0%}); releasing it to hire another")
                return "slow"
            else:
                line += f": slow (under {slow_at():.0%}), kept: it is the last hire the charter may make"
        elif self.best is None and self.box_best and tps < self.box_best[0] * BOX_TRIAL_FLOOR:
            line += f", {tps / self.box_best[0]:.0%} of its box trial ({self.box_best[0]:,.0f}, {self.box_best[1]})"
            if self.refuse_slow:
                self.verdict = "slow"
                self.log(line + f": silent step regression (under {BOX_TRIAL_FLOOR:.0%} of box trial); releasing it")
                return "slow"
            line += f": slow against box trial (under {BOX_TRIAL_FLOOR:.0%}), kept: it is the last hire the charter may make"
        spent_h = (now - float(self.hire["started"])) / 3600
        cost = (spent_h + hours_left) * float(self.q["dph"])
        q2 = {**self.q, "hours": spent_h + hours_left, "cost": cost, "gpu_cost": cost}
        breaks = []
        with contextlib.suppress(Exception):
            breaks = list(s3.violations(q2, self.t))
        if breaks:
            self.verdict = "over budget"
            self.log(line + f"; at this speed the voyage is {spent_h + hours_left:.1f} h, ${cost:.2f}, which breaks "
                     f"{'; '.join(map(str, breaks))}: bringing it home")  # fmt: skip
            return "over budget"
        self.verdict = "ok"
        deadline_s = max(hours_left * float(self.t["overrun"]) * 3600 + 600.0, 900.0)  # +10m buffer (15m floor) for final eval + checkpoint save
        self.deadline = now + deadline_s
        if self.latest is not None:
            self.deadline = min(self.deadline, self.latest)
        self.log(line + f"; {hours_left:.1f} h to go, ${cost:.2f} in all (quoted {float(self.q['hours']):.1f} h, "
                 f"${float(self.q['cost']):.2f}); the deadline moves to {deadline_s / 3600:.2f} h from now")  # fmt: skip
        with contextlib.suppress(Exception):
            s3.record("trial", instance=self.hire.get("instance"), run_id=self.hire.get("run_id"), gpu=gpu,
                      tokens_per_s=tps, best=(self.best or (None,))[0], cards=cards_of(self.spec), step=step)  # fmt: skip
        return "ok"


def box_log(box, rid: str) -> str:
    """The run log's step lines on the box (the last 200), or "" when it cannot be read."""
    from nothingup.viable.s1_operations.charter import REMOTE

    with contextlib.suppress(Exception):
        r = box.sh(f"grep -E ' step [0-9]+/' {REMOTE}/data/runs/{rid}.log 2>/dev/null | tail -n 200",
                   check=False, timeout=60, quiet=True)  # fmt: skip
        return r.stdout or ""
    return ""


# ---------------------------------------------------------------- the card, before the cargo


def busy_gb() -> float:
    try:
        return max(0.0, float(os.environ.get("NOTHINGUP_BUSY_GB", BUSY_GB)))
    except ValueError:
        return BUSY_GB


def gpus_of(text: str) -> list[dict]:
    """The cards `SMI` lists ("0, NVIDIA GeForce RTX 4090, 1, 24564": index, name, MiB used, MiB in all)."""
    out = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        with contextlib.suppress(ValueError):
            out.append({"index": int(parts[0]), "name": ", ".join(parts[1:-2]),
                        "used_gb": float(parts[-2]) / 1024, "total_gb": float(parts[-1]) / 1024})  # fmt: skip
    return out


def card_check(box, spec: dict, log=print) -> list[dict] | None:
    """The box's cards, read before anything of the voyage goes aboard; a CardBusy (the host's failure, as a box that
    never boarded is) when there are fewer than the voyage asks for, one is already in use, or the driver cannot see
    them. None when it could not be read (no `sh`, no nvidia-smi on the image): nothing is refused on our own gap.
    NOTHINGUP_CARD_CHECK=0 skips it."""
    from nothingup.viable.s1_operations.charter import CardBusy

    if os.environ.get("NOTHINGUP_CARD_CHECK", "1") == "0" or not hasattr(box, "sh"):
        return None
    try:
        r = box.sh(SMI, check=False, timeout=60, quiet=True)
    except Exception as e:  # noqa: BLE001 - an ssh that fails here fails the next step too, with its own reason
        log(f"charter: the card could not be read ({e!r}); not checked")
        return None
    said = ((r.stderr or "") + " " + (r.stdout or "")).strip()
    if r.returncode == 127 or "command not found" in said:
        log("charter: no nvidia-smi on the box; the card is not checked")
        return None
    if r.returncode != 0:
        raise CardBusy(f"nvidia-smi failed on the box (exit {r.returncode}): {said[-300:]}")
    cards = gpus_of(r.stdout)
    need = cards_of(spec)
    if len(cards) < need:
        raise CardBusy(f"the box shows {len(cards)} card(s); the voyage needs {need}")
    busy = [c for c in cards[:need] if c["used_gb"] > busy_gb()]
    if busy:
        raise CardBusy("a card is already in use before the voyage: " + "; ".join(
            f"card {c['index']} holds {c['used_gb']:.1f} of {c['total_gb']:.1f} GB" for c in busy))  # fmt: skip
    log("charter: card check: " + "; ".join(f"card {c['index']} {c['name']}, {c['used_gb']:.1f} of {c['total_gb']:.1f} GB "
                                           "in use" for c in cards[:need]) + ": free")  # fmt: skip
    return cards


# ---------------------------------------------------------------- the speed, before the cargo


def shape_key(spec: dict) -> str:
    """The speed shape and the cards as one string, as the spend log's `box trial` lines carry it."""
    return json.dumps([*_speed_shape(spec), cards_of(spec)], default=str)


def trial_best(spec: dict, gpu: str, rows: list[dict] | None = None) -> tuple[float, str] | None:
    """The fastest pass-trial rate this shape and these cards have read on this class (the spend log's `box trial`)."""
    if rows is None:
        rows = []
        with contextlib.suppress(Exception):
            from nothingup.viable.s3_control import charter as s3

            rows = s3.log()
    key = shape_key(spec)
    got = [r for r in rows if r.get("event") == "box trial" and r.get("gpu") == gpu and r.get("shape") == key
           and r.get("tokens_per_s")]  # fmt: skip
    if not got:
        return None
    top = max(got, key=lambda r: float(r["tokens_per_s"]))
    return float(top["tokens_per_s"]), f"pass trial of instance {top.get('instance')}"


def box_trial(box, rid: str, spec: dict, q: dict, rec, hire: dict | None = None, refuse_slow: bool = True,
              log=print, rows: list[dict] | None = None) -> int | None:  # fmt: skip
    """The pass trial on the box, before the cargo: the pass size to sail at (as `pass_trial`), and a SlowHost when
    the box steps under `slow_at()` of this shape's best on its class: the best pass trial when one is on record,
    else the best voyage at sea. `refuse_slow` False (the charter's last hire) keeps a slow box, and says so."""
    from nothingup.viable.s1_operations.charter import SlowHost

    hired_cards = max(1, int(q.get("cards") or spec.get("cards") or 1))
    got = _run_pass_trial(box, rid, spec, log, cards=hired_cards)
    if not got:
        return None
    tps = got.get("tokens_per_s")
    if tps:
        gpu = q.get("gpu")
        ref = trial_best(spec, gpu, rows)
        if ref is None:
            with contextlib.suppress(Exception):
                ref = best(spec, gpu, rec)
        line = f"charter: box trial on {gpu}: {tps:,.0f} tokens/s"
        if ref:
            line += f", {tps / ref[0]:.0%} of this shape's best ({ref[0]:,.0f}, {ref[1]})"
        with contextlib.suppress(Exception):
            from nothingup.viable.s3_control import charter as s3

            s3.record("box trial", instance=(hire or {}).get("instance"), run_id=rid, gpu=gpu, tokens_per_s=tps,
                      shape=shape_key(spec), cards=cards_of(spec), choice=got.get("choice"))  # fmt: skip
        if ref and tps < ref[0] * slow_at():
            if refuse_slow:
                log(line + f": a slow host (under {slow_at():.0%}); releasing it before the cargo")
                raise SlowHost(f"its box trial read {tps:,.0f} tokens/s, under {slow_at():.0%} of {ref[0]:,.0f} ({ref[1]})")
            line += f": slow (under {slow_at():.0%}), kept: it is the last hire the charter may make"
        log(line)
    return _micro_of(got, spec, cards=hired_cards)


# ---------------------------------------------------------------- the kernels, before the cargo


def kernel_check(box, rid: str, spec: dict, log=print) -> str:
    """`nothingup.kernel_check` on the box, for a hull with Mamba or DeltaNet layers: the kernels it passes ("mamba", "delta",
    or ""), named in the box's NOTHINGUP_KERNELS for the pass trial and the voyage. Anything but a pass keeps the PyTorch path;
    never raises. NOTHINGUP_KERNEL_CHECK=0 skips it (the PyTorch path)."""
    from nothingup.kernel.models import components
    from nothingup.viable.s1_operations.charter import REMOTE, env_words, group_flags

    groups = getattr(box, "groups", None) or ()
    mspec = (spec or {}).get("model") or {}
    has_fla = components.uses_mamba(mspec) or components.uses_deltanet(mspec)
    if not has_fla or ("mamba" not in groups and "cuda" not in groups) or not hasattr(box, "sh") or os.environ.get("NOTHINGUP_KERNEL_CHECK", "1") == "0":
        return ""
    env_str = (
        f"NOTHINGUP_DEVICE=cuda "
        f"{env_words({k: v for k, v in (getattr(box, 'env', None) or {}).items() if k != 'NOTHINGUP_KERNELS'})}"
    ).strip()
    cmd = (
        f"cd {REMOTE}; export {env_str}; "
        f"if [ -x {REMOTE}/.venv/bin/python ]; then "
        f"{REMOTE}/.venv/bin/python -m nothingup.kernel.kernel_check data/charter/{rid}.yaml; "
        f"else UV=$(command -v uv || echo ~/.local/bin/uv); "
        f'PROJ=$([ -f backend/pyproject.toml ] && echo "--project backend" || echo ""); '
        f'"$UV" run --no-sync $PROJ {group_flags(groups)} python -m nothingup.kernel.kernel_check data/charter/{rid}.yaml; fi'
    )
    got = None
    try:
        r = box.sh(cmd, check=False, timeout=900, quiet=True)
        for line in (r.stdout or "").splitlines()[::-1]:
            with contextlib.suppress(ValueError):
                got = json.loads(line)
                break
    except Exception as e:  # noqa: BLE001
        log(f"charter: the kernel check did not run ({e!r}); the PyTorch path stands")
        return ""
    if not got:
        log(f"charter: the kernel check said nothing (exit {getattr(r, 'returncode', '?')}): {(getattr(r, 'stderr', '') or '')[-300:]}; "
            "the PyTorch path stands")  # fmt: skip
        return ""
    use = str(got.get("kernels") or "")
    if use and isinstance(getattr(box, "env", None), dict):
        box.env["NOTHINGUP_KERNELS"] = use
    log(f"charter: kernel check: {f'scans run on fla-core ({use})' if use else 'the PyTorch path stands'}: {got.get('why')}")
    with contextlib.suppress(Exception):
        from nothingup.viable.s3_control import charter as s3

        s3.record("kernel check", run_id=rid, kernels=use, why=got.get("why"), ms_torch=got.get("ms_torch"),
                  ms_kernel=got.get("ms_kernel"), error_torch=got.get("error_torch"), error_kernel=got.get("error_kernel"))  # fmt: skip
    return use


# ---------------------------------------------------------------- Node for the js sandbox (26 November)
#
# browser_tools runs the ship's `js` calls in the real sandbox (thorp/reasoning/sandbox.py), a Node process. The stock
# image has no Node: the 70m flagship's reading at step 102,400 on instance 62651442 failed "the js sandbox needs Node
# ... none is on PATH" (the box before it happened to carry one). So a box that reads browser_tools aboard gets the
# official build from nodejs.org, its SHA256 checked against the release's SHASUMS256.txt, before the voyage starts.

NODE_DIST = "https://nodejs.org/dist/latest-v24.x"  # the Mac's own major (v24); the sandbox needs 18+ (ES modules)
NODE_MIN = 18


def needs_node(spec: dict) -> bool:
    """Whether the box itself reads browser_tools (in the loop, or its light reading), so must carry Node: a writer the
    box defers to this Mac (`train.writers_deferred`) is scored here, where Node is."""
    from nothingup.kernel import train_mlx as train

    ev = spec.get("eval") or {}
    ran = set(ev.get("evaluators") or []) | set((ev.get("light") or {}).get("evaluators") or [])
    return "browser_tools" in ran and "browser_tools" not in train.writers_deferred(spec)


def node_install_cmd() -> str:
    """Node on the box's PATH (/usr/local/bin): nothing when a Node of NODE_MIN or later is there already."""
    return (
        "set -e; if command -v node >/dev/null && node -e "
        f"'process.exit(+process.versions.node.split(\".\")[0] < {NODE_MIN} ? 1 : 0)'; then node --version; exit 0; fi; "
        f"cd /tmp; curl -fsSL {NODE_DIST}/SHASUMS256.txt -o node-SHASUMS256.txt; "
        'F=$(grep -o "node-v[0-9.]*-linux-x64.tar.xz" node-SHASUMS256.txt | head -1); '
        f'curl -fsSL {NODE_DIST}/$F -o $F; grep " $F$" node-SHASUMS256.txt | sha256sum -c - >/dev/null; '
        "mkdir -p /opt/node; tar -xJf $F -C /opt/node --strip-components=1; ln -sf /opt/node/bin/node /usr/local/bin/node; "
        "rm -f $F node-SHASUMS256.txt; node --version"
    )


NODE_PROOF = (
    "from nothingup.corpus.reasoning import sandbox; r = sandbox.Sandbox().run('console.log(6*7)'); "
    "print('sandbox ok' if r.ok and r.text.strip() == '42' else f'sandbox wrong: {r!r}')"
)


def node_check(box, rid: str, spec: dict, log=print) -> str:
    """Node aboard for a voyage that reads browser_tools there, proved by one sandbox job from the box's own venv.
    Returns the Node version, or "" (not needed, or not there). Never raises: without Node only that reading fails, at
    once, while the voyage trains on, so a hire is not lost to nodejs.org; but it is said loudly."""
    from nothingup.viable.s1_operations.charter import REMOTE

    if not needs_node(spec) or not hasattr(box, "sh"):
        return ""
    try:
        r = box.sh(node_install_cmd(), check=False, timeout=600, quiet=True)
        version = ((r.stdout or "").strip().splitlines() or [""])[-1]
        p = box.sh(
            f"cd {REMOTE} && $([ -x .venv/bin/python ] && echo .venv/bin/python || echo backend/.venv/bin/python) -c {shlex.quote(NODE_PROOF)}",
            check=False, timeout=120, quiet=True,
        )
        proof = ((p.stdout or "").strip().splitlines() or [""])[-1]
    except Exception as e:  # noqa: BLE001
        log(f"charter: NO NODE ABOARD ({e!r}): browser_tools will fail at every reading on this box")
        return ""
    if r.returncode != 0 or not version.startswith("v") or proof != "sandbox ok":
        why = (proof or (r.stderr or "").strip()[-300:] or f"exit {r.returncode}")
        log(f"charter: NO NODE ABOARD ({why}): browser_tools will fail at every reading on this box")
        return ""
    log(f"charter: Node {version} aboard for the js sandbox (browser_tools reads on this box)")
    return version


# ---------------------------------------------------------------- the pass trial (item 4), run on the box


def _micro_of(got: dict, spec: dict, cards: int | None = None) -> int | None:
    choice = got.get("choice")
    if not choice:
        return None
    spec_micro = (spec.get("optim") or {}).get("micro_batch")
    if spec_micro:
        return int(choice) if int(choice) != int(spec_micro) else None
    # Spec omitted micro_batch (defaulting to 1-pass = per-card batch_tokens): still honour pass_trial's split
    # when 1-pass exceeded VRAM headroom or OOM'd on this card.
    n_cards = max(1, int(cards or spec.get("cards") or 1))
    bt = int((spec.get("optim") or {}).get("batch_tokens") or 0)
    per_card = bt // n_cards if bt else 0
    return int(choice) if (per_card and int(choice) < per_card) else None


def pass_trial(box, rid: str, spec: dict, log=print, cards: int | None = None) -> int | None:
    """The tokens one pass should read on this box (`thorp/pass_trial.py`, run on it before the voyage), or None to
    keep the spec's. NOTHINGUP_PASS_TRIAL=0 skips it."""
    got = _run_pass_trial(box, rid, spec, log, cards=cards)
    return _micro_of(got, spec, cards=cards) if got else None


def _run_pass_trial(box, rid: str, spec: dict, log=print, cards: int | None = None) -> dict | None:
    """The pass trial's JSON line from the box, or None (skipped, or it failed: the voyage keeps its spec's passes)."""
    from nothingup.viable.s1_operations.charter import REMOTE

    if os.environ.get("NOTHINGUP_PASS_TRIAL", "1") == "0":
        return None
    from nothingup.viable.s1_operations.charter import env_words, group_flags

    eager_env = "NOTHINGUP_PASS_TRIAL_EAGER=1 " if "NOTHINGUP_PASS_TRIAL_EAGER" not in (getattr(box, "env", None) or {}) else ""
    cards_env = f"NOTHINGUP_TRIAL_CARDS={int(cards)} " if cards and int(cards) > 1 else ""
    env_str = f"NOTHINGUP_DEVICE=cuda {eager_env}{cards_env}{env_words(getattr(box, 'env', None))}".strip()
    cmd = (
        f"cd {REMOTE}; export {env_str}; "
        f"if [ -x {REMOTE}/.venv/bin/python ]; then "
        f"{REMOTE}/.venv/bin/python -m nothingup.kernel.pass_trial data/charter/{rid}.yaml; "
        f"else UV=$(command -v uv || echo ~/.local/bin/uv); "
        f'PROJ=$([ -f backend/pyproject.toml ] && echo "--project backend" || echo ""); '
        f'"$UV" run --no-sync $PROJ {group_flags(getattr(box, "groups", None))} python -m nothingup.kernel.pass_trial data/charter/{rid}.yaml; fi'
    )
    try:
        r = box.sh(cmd, check=False, timeout=1200, quiet=True)
    except Exception as e:  # noqa: BLE001 - the voyage sails at the spec's passes
        log(f"charter: the pass trial did not run ({e!r}); the voyage keeps its spec's passes")
        return None
    got = None
    for line in (r.stdout or "").splitlines()[::-1]:
        with contextlib.suppress(ValueError):
            got = json.loads(line)
            break
    if not got or r.returncode != 0:
        log(f"charter: the pass trial failed (exit {r.returncode}): {(r.stderr or '')[-300:]}; the voyage keeps its spec's passes")
        return None
    log("charter: pass trial: " + "; ".join(
        f"{x['tokens']} tokens a pass {x['ms']:.0f} ms, {x['peak_gb']:.1f} GB" if x.get("ms") else f"{x['tokens']} {x.get('why')}"
        for x in got.get("results", [])) + f"; sailing at {got.get('choice')}")  # fmt: skip
    return got
