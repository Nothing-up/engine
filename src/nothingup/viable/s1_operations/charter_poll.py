"""S1 charter polling, bringing home, guarding, releasing & attaching (extracted from )."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import signal
import sqlite3
import subprocess
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable import store
from nothingup.viable.ledger import Ledger, reader
from nothingup.viable.s1_operations import box_watch, preemption, sea_trial, watchdog
from nothingup.viable.s1_operations.box import Box, BoxError
from nothingup.viable.s1_operations.vast import Vast, api_key, http_transport
from nothingup.viable.s1_operations.warm import KEEP_BOX_ENV, keep_box_limit
from nothingup.viable.s2_coordination import charter as s2
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s5_policy import charter as s5

REMOTE = "/root/thorp"
LABEL = "thorp:"
PULL_EVERY_MIN = 20
TELEMETRY_EVERY_S = 30.0

_STEP_TELEMETRY_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+loss\s+([0-9.eE+-]+)"
    r"(?:\s+mtp\s+[0-9.eE+-]+)?"
    r"\s+lr\s+\S+\s+(\d+(?:\.\d+)?)\s+tok/s"
    r"(?:\s+mem\s+([0-9.]+)\s+GB)?"
)
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Query parameters (Azure SAS sig/sv/se/sp/sr/sk, tokens, API keys)
    (re.compile(r"([?&](?:sig|sv|se|sp|sr|sk|sas|token|key|api_key|access_token|password)=)[^&\s'\"`]+", re.IGNORECASE), r"\1[REDACTED]"),
    # Postgres / HTTP basic-auth credentials in URIs
    (re.compile(r"(postgres(?:ql)?://[^:\s/@]+:)[^@\s/]+(@)", re.IGNORECASE), r"\1[REDACTED]\2"),
    (re.compile(r"(https?://[^:\s/@]+:)[^@\s/]+(@)", re.IGNORECASE), r"\1[REDACTED]\2"),
    # Bearer tokens & known token prefixes
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/-]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(?:hf_[A-Za-z0-9]{10,}|nu_live_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{12,})"), "[REDACTED_TOKEN]"),
    # Secret environment assignments
    (
        re.compile(
            r"((?:THORP_PG|NOTHINGUP_PG|VAST_API_KEY|HF_TOKEN|NOTHINGUP_BOX_HF_TOKEN|"
            r"AZURE_STORAGE_SAS_TOKEN|NOTHINGUP_AZURE_SAS|NOTHINGUP_BOX_AZURE_SAS_URL|"
            r"AWS_SECRET_ACCESS_KEY|NOTHINGUP_S3_CREDENTIALS|VAST_SSH_PRIVATE_KEY)\s*=\s*)[^\s;]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    # Private key blocks
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
)


def sanitize_log_tail(raw: str | None, *, max_lines: int = 30, max_bytes: int = 2048) -> str:
    """Keep the last `max_lines` lines / `max_bytes` bytes of a log snippet with all credentials & SAS params scrubbed."""
    if not raw:
        return ""
    lines = [ln.rstrip() for ln in str(raw).replace("\r\n", "\n").replace("\r", "\n").splitlines()]
    lines = [ln for ln in lines if ln.strip()][-max(1, int(max_lines)) :]
    text = "\n".join(lines)
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    encoded = text.encode("utf-8", errors="ignore")
    if len(encoded) > max_bytes:
        text = encoded[-max_bytes:].decode("utf-8", errors="ignore").lstrip()
    return text.strip()


def parse_latest_step_telemetry(log_text: str) -> dict | None:
    """Parse the most recent `step N/T loss X ... tok/s mem Y GB` line from a remote run log."""
    matches = _STEP_TELEMETRY_RE.findall(log_text or "")
    if not matches:
        return None
    step_s, total_s, loss_s, tps_s, mem_s = matches[-1]
    return {
        "step": int(step_s),
        "total": int(total_s),
        "loss": float(loss_s),
        "tokens_per_s": float(tps_s),
        "mem_gb": float(mem_s) if mem_s else None,
    }


def format_step_phase_detail(info: dict) -> str:
    """Format parsed step telemetry into a compact UI string."""
    step = int(info["step"])
    total = int(info["total"])
    loss = float(info["loss"])
    tps = float(info["tokens_per_s"])
    tps_str = f"{tps / 1000.0:.0f}k tok/s" if tps >= 1000.0 else f"{tps:.0f} tok/s"
    parts = [f"step {step:,} / {total:,}", f"loss {loss:.2f}", tps_str]
    if info.get("mem_gb") is not None:
        parts.append(f"{float(info['mem_gb']):.1f} GB VRAM")
    return " · ".join(parts)


def update_at_sea_phase(
    run_id: str | None,
    phase: str,
    detail: str | None = None,
    *,
    instance_id: int | None = None,
    gpu: str | None = None,
    dph: float | None = None,
) -> bool:
    """Persist live voyage phase telemetry to `metasystem.s2_at_sea`. Never raises."""
    if not run_id:
        return False
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import queue_store

        safe_detail = sanitize_log_tail(detail, max_lines=30, max_bytes=2048) if detail is not None else None
        return queue_store.update_at_sea_phase(
            run_id,
            phase,
            safe_detail,
            instance_id=instance_id,
            gpu=gpu,
            dph=dph,
        )
    return False


def update_run_live_progress(
    rid: str,
    *,
    tokens_seen: int | None = None,
    wall_minutes: float | None = None,
    status: str = "sailing",
) -> None:
    """Update `fleet.runs` live progress columns during a voyage (never overwrites a finished run)."""
    if not rid or store.aboard():
        return
    with contextlib.suppress(Exception):
        from sqlalchemy import text as sa_text

        sets = ["status = case when status = 'finished' then status else :status end"]
        params: dict = {"rid": str(rid), "status": str(status)}
        if tokens_seen is not None and int(tokens_seen) >= 0:
            sets.append("tokens_seen = greatest(coalesce(tokens_seen, 0), :tok)")
            params["tok"] = int(tokens_seen)
        if wall_minutes is not None and float(wall_minutes) >= 0:
            sets.append("wall_minutes = :wm")
            params["wm"] = round(float(wall_minutes), 2)
        with store.session() as s:
            s.execute(sa_text(f"update fleet.runs set {', '.join(sets)} where run_id = :rid"), params)


def capture_remote_error_tail(box, rid: str, fallback: str | None = None) -> str | None:
    """Read and sanitize the last 30 lines of the remote run/charter/env log on failure."""
    raw = ""
    if box is not None and hasattr(box, "sh"):
        cmd = (
            f"for f in {REMOTE}/data/charter/{rid}.stall.txt {REMOTE}/data/runs/{rid}.log {REMOTE}/data/charter/{rid}.out "
            f"{REMOTE}/data/charter/env.log; do "
            'if [ -s "$f" ]; then tail -n 30 "$f"; break; fi; done'
        )
        with contextlib.suppress(Exception):
            r = box.sh(cmd, check=False, timeout=30, quiet=True)
            raw = (r.stdout or "").strip()
    if not raw and fallback:
        raw = str(fallback)
    cleaned = sanitize_log_tail(raw, max_lines=30, max_bytes=2048)
    return cleaned or None


class Recalled(BaseException):
    """SIGTERM or SIGHUP reached a charter with a ship hired. A BaseException, as KeyboardInterrupt is, so
    that no  on the way (a failed pull that "sails on") swallows it before the release."""


class NotAttachable(RuntimeError):
    """ found no ship to take up: no such hire, its charter still alive, or the instance not up."""


def _phase(instance: int, name: str, mb: float | None = None) -> None:
    from nothingup.viable.s1_operations import charter as _c
    _c._phase(instance, name, mb)


def _pop_phases(instance: int):
    from nothingup.viable.s1_operations import charter as _c
    return _c._PHASES.pop(int(instance), None)


def _call_bring_home(*a, **k):
    from nothingup.viable.s1_operations import charter as _c
    return _c.bring_home(*a, **k)


def _pull_every_min() -> float:
    from nothingup.viable.s1_operations import charter as _c
    return float(_c.PULL_EVERY_MIN)

def checkpoints_carried(rid: str, spec: dict, rec: Ledger) -> list[str]:
    """The latest checkpoint of the voyage and of each run it reads from, relative to data/.

    Skips packing checkpoints that are already committed in cloud object storage (the GPU box pulls them
    directly via `_maybe_pull_cloud_checkpoint` / `_maybe_pull_seed_cloud_checkpoint`), and when
    `seeded_from` names an explicit `step`, never falls back to packing the parent's latest local step."""
    # each parent by its id or its name, as the papers carry it (s2.related_rows, 11 November): a parent pinned by
    # run id was looked up as a name here, found nothing, and sailed without its checkpoint
    from nothingup.kernel import object_store, seed_parent
    from nothingup.kernel import train_mlx as train
    from nothingup.viable.s1_operations import ckpt_home

    rids = [rid] + [r["run_id"] for r in s2.related_rows(spec, rec)]
    seed = spec.get("seeded_from") if isinstance(spec.get("seeded_from"), dict) else {}
    seed_ref = str(seed.get("run") or "").strip() if seed else ""
    seed_step = seed.get("step") if seed else None
    seed_want_file = "ema.safetensors" if (seed and seed.get("use_ema")) else "model.safetensors"
    seed_rid: str | None = None
    if seed_ref:
        if seed_ref in rids and seed_ref != rid:
            seed_rid = seed_ref
        else:
            with contextlib.suppress(Exception):
                srow = seed_parent._row(seed_ref, rec)
                if srow and srow.get("run_id"):
                    seed_rid = str(srow["run_id"])

    cloud_store = ckpt_home._store()
    out = []
    for r in rids:
        is_seed = seed_rid is not None and r == seed_rid
        if is_seed and seed_step is not None:
            # Explicit seed step: NEVER fall back to the parent's latest local checkpoint (it may live in cloud).
            ck = seed_parent.carried_checkpoint(spec, r)
        elif r != rid:
            ck = seed_parent.carried_checkpoint(spec, r) or train.latest_checkpoint(r)
        else:
            ck = train.latest_checkpoint(r)

        if ck and r == rid:
            local_step = int(ck.name.split("-")[1])
            skip = False
            with contextlib.suppress(Exception):
                if ckpt_home.home_step(rid) > local_step:
                    skip = True
            if not skip and cloud_store is not None:
                with contextlib.suppress(Exception):
                    committed = object_store.committed_steps(cloud_store, rid)
                    if local_step in committed or (committed and max(committed) > local_step):
                        skip = True
            if skip:
                ck = None
        elif ck and is_seed and cloud_store is not None:
            local_step = int(ck.name.split("-")[1])
            with contextlib.suppress(Exception):
                committed = object_store.committed_steps(cloud_store, r)
                cloud_has_step = (
                    (local_step in committed)
                    if seed_step is not None
                    else bool(committed and local_step == max(committed))
                )
                if cloud_has_step:
                    weight_key = f"checkpoints/{r}/step-{local_step}/{seed_want_file}"
                    exists_fn = getattr(cloud_store, "exists", None)
                    if not callable(exists_fn) or exists_fn(weight_key):
                        ck = None

        if ck:
            out += [f.relative_to(paths.data_dir()).as_posix() for f in sorted(ck.rglob("*")) if f.is_file()]
    return out


def _public_key(t: dict) -> str | None:
    env_pub = (os.environ.get("VAST_SSH_PUBLIC_KEY") or "").strip()
    if env_pub:
        if env_pub.startswith(("ssh-", "ecdsa-", "sk-")):
            return env_pub
        p_env = Path(env_pub).expanduser()
        if p_env.exists():
            return p_env.read_text().strip()
    for p in [t.get("ssh_key")] + [str(Path.home() / ".ssh" / n) for n in ("id_ed25519.pub", "id_rsa.pub")]:
        if p and Path(p).expanduser().exists():
            return Path(p).expanduser().read_text().strip()
    return None


CHECKPOINT_PULLS = 4  # tries at bringing the checkpoints home, each resuming where the last stopped
CHECKPOINT_PULL_S = 1800  # one try's bound
MAX_BOX_RESTARTS = 3  # container-reboot / silent-kill restarts allowed before failing a hire


def _get_with_retries(box, src: str, dst: Path, *, exclude: tuple[str, ...] = ()) -> None:
    """Pull `src` -> `dst` with `CHECKPOINT_PULLS` retries; falls back cleanly on test FakeBoxes without `exclude`."""
    for attempt in range(1, CHECKPOINT_PULLS + 1):
        try:
            if exclude:
                try:
                    box.get(src, dst, timeout=CHECKPOINT_PULL_S, exclude=exclude)
                except TypeError:
                    box.get(src, dst, timeout=CHECKPOINT_PULL_S)
            else:
                box.get(src, dst, timeout=CHECKPOINT_PULL_S)
            return
        except BoxError as e:
            if attempt == CHECKPOINT_PULLS:
                raise
            say = getattr(box, "_say", None)
            if say:
                say(f"checkpoint pull stopped ({e}); resuming where it stopped, try {attempt + 1} of {CHECKPOINT_PULLS}")


def _remote_checkpoint_plan(box, rid: str) -> tuple[list[str], str | None] | None:
    """Return `(plateau_steps, latest_step)` on the box, or `None` if unreachable / unsupported (`FakeBox`)."""
    if not hasattr(box, "sh"):
        return None
    inner = (
        "import json, pathlib; "
        f"root = pathlib.Path('data/checkpoints/{rid}'); "
        "steps = sorted([p for p in root.glob('step-*') if p.is_dir()], "
        "key=lambda p: int(p.name.split('-', 1)[1]) if p.name.split('-', 1)[1].isdigit() else -1) if root.exists() else []; "
        "plat = []; "
        "[plat.append(p.name) for p in steps if (p / 'state.json').exists() and "
        "(lambda st: st.get('plateau') or st.get('phase_boundary'))(json.loads((p / 'state.json').read_text()))]; "
        "print(json.dumps({'plateau': plat, 'latest': steps[-1].name if steps else None}))"
    )
    try:
        py = "$([ -x .venv/bin/python ] && echo .venv/bin/python || echo backend/.venv/bin/python)"
        r = box.sh(f"cd {REMOTE} && {py} -c {shlex.quote(inner)}", check=False, timeout=60, quiet=True)
        if r.returncode != 0 or not (r.stdout or "").strip():
            return None
        data = __import__("json").loads((r.stdout or "").strip().splitlines()[-1])
        return list(data.get("plateau") or []), data.get("latest")
    except Exception:  # noqa: BLE001
        return None


def pull_checkpoints(box, rid: str, dst: Path, *, mid_run: bool = False) -> None:
    """The voyage's checkpoints home, retried (13 November: the 21m's 1.6 GB came home at about 1.3 MB/s, the pull was
    cut at 900 s with 1.2 GB here, and the voyage was failed and sailed again from the start; a 50m's are about 6 GB).
    rsync's `--partial` keeps what arrived, so each try carries on from where the last stopped.

    When `mid_run=True` (30 November, 70m@c29 fix): pull any `plateau: true` checkpoint in full (protecting WSD decay
    seeding) plus only the single latest `step-*` weights (`exclude=('optimizer.safetensors',)`), avoiding 1800s
    multi-checkpoint timeouts and `prune_plan` vanish races while sailing."""
    if mid_run:
        plan = _remote_checkpoint_plan(box, rid)
        if plan is not None:
            plateau_steps, latest_step = plan
            for st_name in plateau_steps:
                local_st = dst / st_name
                if (local_st / "model.safetensors").exists() and (local_st / "optimizer.safetensors").exists() and (local_st / "state.json").exists():
                    continue
                _get_with_retries(box, f"data/checkpoints/{rid}/{st_name}/", local_st)
            if latest_step and latest_step not in plateau_steps:
                local_latest = dst / latest_step
                if not ((local_latest / "model.safetensors").exists() and (local_latest / "state.json").exists()):
                    _get_with_retries(
                        box,
                        f"data/checkpoints/{rid}/{latest_step}/",
                        local_latest,
                        exclude=("optimizer.safetensors",),
                    )
            return
    _get_with_retries(box, f"data/checkpoints/{rid}/", dst)


def bring_home(box, rid: str, start: int, rec: Ledger, hire: dict, commit: str, *, mid_run: bool = False) -> dict:
    """The checkpoints, the box's log and the voyage's rows, home."""
    from nothingup.kernel import train_mlx as train
    from nothingup.viable.s1_operations import ckpt_home

    say = getattr(box, "_say", None) or _say
    need, why = ckpt_home.rsync_needed(box, rid, mid_run=mid_run)
    if need:
        pull_checkpoints(box, rid, train.checkpoint_root(rid), mid_run=mid_run)
    else:
        # 16 December (audit finding 5): the bucket has them. Nothing crosses Vast's line while the GPU waits; what home
        # reads is fetched from the bucket after the ship is released (`ckpt_home.fetch_home`).
        say(f"charter: step checkpoints stay in the bucket, none pulled over Vast's line: {why}")
        if not ckpt_home.cloud_headless():
            # what is not a `step-N` (the deferred evaluators' `eval-<step>` snapshots and the compile cache) is never uploaded
            # to the bucket, so it still comes home on a workstation Mac; on the ephemeral cloud coordinator skip multi-GB blobs.
            with contextlib.suppress(Exception):
                _get_with_retries(box, f"data/checkpoints/{rid}/", train.checkpoint_root(rid), exclude=("step-*", "*.tmp"))
    if not ckpt_home.cloud_headless():
        from nothingup.kernel import compile_cache

        compile_cache.adopt(rid, log=getattr(box, "_say", None) or _say)  # the box's compiled graphs, for the next hire
    box.get(f"data/runs/{rid}.log", paths.runs_dir() / f"{rid}.box.log")
    box.get(f"data/charter/{rid}.out", paths.data_dir() / "charter" / rid / "box.out")
    gate_log = paths.data_dir() / "charter" / rid / "box-gate-log.jsonl"
    if box.get(f"data/charter/{rid}.papers.gate-log.jsonl", gate_log):  # the box's gate decisions, into metasystem.s3_gate_decisions
        store.fold_gate_log(gate_log, source=f"box papers {rid}")
    led = paths.data_dir() / "charter" / rid / "box-ledger.sqlite"
    # The box's ledger is open in WAL mode while the voyage trains. rsyncing the file (and hoping the -wal came
    # with it) produced a malformed database on the bridge's homecoming (12 November: 220k metrics recovered from
    # its dump). Ask SQLite for a consistent snapshot instead; a box whose python cannot make one falls back to
    # the old copy, and s2.bring_home recovers a malformed copy from its dump.
    snap_rel = f"data/charter/{rid}.ledger.snapshot.sqlite"
    snap = paths.data_dir() / "charter" / rid / "box-ledger.snapshot.sqlite"
    made = False
    with contextlib.suppress(Exception):
        # Prefer whichever ledger path has the voyage's rows: `box.launch()` sets NOTHINGUP_LEDGER=/root/thorp/ledger.sqlite,
        # while older boxes defaulted to `data/ledger.sqlite` via `paths.ledger_path()`.
        inner = (
            "import os, sqlite3; "
            "cands = [p for p in ('ledger.sqlite', 'data/ledger.sqlite') if os.path.exists(p)]; "
            "src = max(cands, key=lambda p: (os.path.getmtime(p), os.path.getsize(p))) if cands else 'ledger.sqlite'; "
            "s=sqlite3.connect(src); "
            f"d=sqlite3.connect('{snap_rel}'); s.backup(d); d.close(); s.close()"
        )
        py = "$([ -x .venv/bin/python ] && echo .venv/bin/python || echo backend/.venv/bin/python)"
        box.sh(f"cd {REMOTE} && {py} -c {shlex.quote(inner)}", timeout=300)
        made = box.get(snap_rel, snap)
        box.sh(f"rm -f {snap_rel}", check=False, timeout=60, quiet=True)
    if made:
        led = snap
    else:
        if not box.get("ledger.sqlite", led):
            return {}
        for side in ("-wal", "-shm"):  # a raw fallback: its last rows may be in the -wal file
            box.get(f"ledger.sqlite{side}", led.with_name(led.name + side))
    try:
        return s2.bring_home(led, rid, start, rec, commit=commit,
                             hardware=f"{_box_hardware(led, rid)} · vast.ai instance {hire['instance']} at ${hire['dph']:.3f}/h")  # fmt: skip
    except LookupError:
        return {}
    finally:
        if made:
            with contextlib.suppress(OSError):
                snap.unlink()


def _register_home(rec: Ledger, rid: str, log) -> None:
    """The voyage registered with its ship, at home (aboard there is no store to register it in)."""
    from nothingup.viable import fleet

    row = rec.get_run(rid)
    if not row:
        return
    try:
        ship = fleet.ship_of_run(row)
        log(f"charter: {row.get('name')} registered as a voyage of {ship.name} ({ship.key})")
    except Exception as e:  # noqa: BLE001  (a ship not registered never costs a voyage; said, not hidden)
        log(f"charter: {row.get('name')} not registered with its ship: {e!r}")


def _drop_queued_home(hire: dict, log) -> None:
    """Note any queued line that asks for a voyage now home (24 November, VSM audit #3): S1 never impersonates
    S2 to edit `metasystem.s2_queue_lines` directly. The S2 coordinator retires already-finished specs on its own loop."""
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import queue_store

        for row in queue_store.lines():
            if row.get("kind") == "spec" and queue_store.name_of(row) == hire.get("name"):
                log(f"charter: {row['text']!r} is still queued and its run is home; S2 will retire it as already-finished")


def _box_hardware(led: Path, rid: str) -> str:
    try:
        con = sqlite3.connect(f"file:{led}?mode=ro", uri=True)
        try:
            r = con.execute("select hardware from runs where run_id=?", (rid,)).fetchone()
        finally:
            con.close()
    except sqlite3.Error:  # a raw fallback for a malformed ledger: the fold's recovery will read it
        return "torch"
    return (r[0] if r and r[0] else "torch").replace("unknown (FileNotFoundError) · ", "")


_NO_RATE_ERROR_PREFIXES = ("slow host", "never boarded", "never booted", "fit-out", "sea trial", "box trial")
_NO_RATE_STATUS_PREFIXES = ("hedged", "refused hire", "hedge record failed") + _NO_RATE_ERROR_PREFIXES


def _should_measure_rate(status: str, error: str | None, timing: dict) -> bool:
    """Only stamp `tokens_per_s` on a released row when this box actually reached training
    and was not rejected as a slow host, hedge loser, or fit-out/boarding failure."""
    if timing.get("sailed") is False:
        return False
    if str(status or "").strip().lower().startswith(_NO_RATE_STATUS_PREFIXES):
        return False
    if str(error or "").strip().lower().startswith(_NO_RATE_ERROR_PREFIXES):
        return False
    return True


def _measured_rate(rec: Ledger, rid: str, start: int, since_ts: float | None = None) -> float | None:
    if since_ts is not None:
        rows = rec.query(
            "select value from metrics where run_id=:rid and name='tokens_per_s' and step>:step and ts>=:since_ts order by value",
            {"rid": rid, "step": start + 5, "since_ts": float(since_ts)},
        )
    else:
        rows = rec.query(
            "select value from metrics where run_id=:rid and name='tokens_per_s' and step>:step order by value",
            {"rid": rid, "step": start + 5},
        )
    return rows[len(rows) // 2]["value"] if rows else None


_LOG_PATH: list = []


def _say(*a, **k) -> None:
    """Print, flush, **and append to `data/runs/charter.log`** with a timestamp: a charter's log is read while it runs
    (9 November: two hires stalled silently — Python buffers stdout when it is a file, and the lane's log held nothing)."""
    import time

    msg = " ".join(str(x) for x in a)
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, **k, flush=True)
    try:
        from nothingup.kernel import paths

        f = _LOG_PATH[0] if _LOG_PATH else (paths.data_dir() / "runs" / "charter.log")
        _LOG_PATH[:] = [f]
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


class _Guard:
    """Whether the clean-up has begun: from then on a signal is noted and no more."""

    def __init__(self):
        self.taken: str | None = None

    def closing(self) -> None:
        self.taken = self.taken or "the clean-up"


@contextlib.contextmanager
def _recallable(log):
    """While a ship is hired, SIGTERM and SIGHUP raise `Recalled` where the charter stands (once: a second
    signal, or one that comes when the clean-up has begun, is logged and does not cut the release short).
    The handlers are put back on leaving. Outside the main thread Python allows no handler, and none is set."""
    guard = _Guard()

    def handler(signum, frame):
        name = signal.Signals(signum).name
        if guard.taken:
            # nothing here may raise into the release it interrupts: not even the log (a handler that
            # prints while the interrupted code is printing is a RuntimeError)
            with contextlib.suppress(Exception):
                log(f"charter: {name} again, during {guard.taken}: the release goes on")
            return
        guard.taken = name
        raise Recalled(name)

    old = {}
    for sig in (s for s in (signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None):
        with contextlib.suppress(ValueError):
            old[sig] = signal.signal(sig, handler)
    try:
        yield guard
    finally:
        for sig, was in old.items():
            signal.signal(sig, was)


def _watch(box, rid: str, start: int, rec: Ledger, hire: dict, commit: str, deadline: float, log, sleep, poll_s: float,
           trial=None, vast=None, offer_type: str = "on-demand", batch_tokens: int | None = None,
           home_check=None, anomaly_detector=None, anomaly_abort: bool | None = None) -> tuple[str, dict]:  # fmt: skip
    """A voyage at sea on its box, watched to its end: asked every `poll_s` whether it is in, its rows pulled
    home every PULL_EVERY_MIN. Returns (how it ended, the last mid-run pull's counts): "home", "failed (exit
    N)", or "overran" at the deadline.

    A poll the box does not answer releases nothing (11 November): each miss is logged and the box is asked
    again, until it answers or the deadline comes. A short outage on this Mac, its network or Vast.ai's ssh
    proxy is then a gap in the log, not the end of a voyage that was sailing all along."""
    counts: dict = {}
    last_pull = time.time()
    last_telemetry = 0.0
    misses, silent_since = 0, 0.0
    restarts = 0
    wd = watchdog.Watchdog(started=time.time())  # 16 December (audit finding 4): a stuck trainer, a failing card, a vanished box
    warmup_steps = int(((getattr(trial, "spec", None) or {}).get("optim") or {}).get("warmup_steps") or 0)
    ad = anomaly_detector if anomaly_detector is not None else watchdog.AnomalyDetector(warmup_steps=warmup_steps)
    abort_on_anomaly = (
        bool(anomaly_abort)
        if anomaly_abort is not None
        else (os.environ.get("NOTHINGUP_ANOMALY_CIRCUIT_BREAKER") == "1")
    )
    until = time.strftime("%d %b %H:%M", time.localtime(deadline))
    if batch_tokens is None and trial is not None:
        batch_tokens = int(((getattr(trial, "spec", None) or {}).get("optim") or {}).get("batch_tokens") or 0) or None
    while True:
        use_poll_status = (
            hasattr(box, "poll_status")
            and "finished" not in getattr(box, "__dict__", {})
            and getattr(type(box), "finished", None) is getattr(Box, "finished", object())
        )
        st_info: dict | None = None
        try:
            if use_poll_status:
                st_info = box.poll_status(rid)
                code_ = st_info.get("exit")
            else:
                code_ = box.finished(rid)
            if misses:
                log(f"charter: the box answers again, after {misses} missed poll(s) over {(time.time() - silent_since) / 60:.0f} min")
            misses = 0
        except (BoxError, subprocess.TimeoutExpired) as e:
            code_, misses = None, misses + 1
            silent_since = silent_since if misses > 1 else time.time()
            log(f"charter: the box did not answer (miss {misses}, {(time.time() - silent_since) / 60:.0f} min out of contact); "
                f"it stays hired and is asked again until its deadline, {until}: {str(e)[-200:]}")  # fmt: skip
            if misses >= 2 and vast is not None and hire.get("instance") is not None:
                is_evicted, reason = preemption.detect_preemption(vast, hire["instance"], offer_type=offer_type)
                if is_evicted:
                    kind = preemption.lost_kind(offer_type, reason)
                    log(f"charter: instance {hire['instance']} is gone ({kind}: {reason}); breaking out of watch for re-hire")
                    return f"{kind}: {reason}", counts
        if code_ is not None:
            return ("home" if code_ == 0 else f"failed (exit {code_})"), counts
        if st_info is not None and not st_info.get("alive", True):
            if restarts < MAX_BOX_RESTARTS and st_info.get("can_relaunch") and hasattr(box, "relaunch"):
                restarts += 1
                msg = (
                    f"charter: trainer died without .exit on instance {hire.get('instance')}; "
                    f"relaunching {rid}.launch.sh (restart {restarts}/{MAX_BOX_RESTARTS})"
                )
                log(msg)
                with contextlib.suppress(Exception):
                    from nothingup.viable.s2_coordination import lanes

                    lanes.alert(f"[vast] {msg}")
                if box.relaunch(rid):
                    sleep(poll_s)
                    continue
            log(f"charter: trainer died without .exit on instance {hire.get('instance')} and cannot relaunch; bringing home")
            return "failed (trainer died without .exit)", counts
        if time.time() > deadline:
            hours = (deadline - float(hire["started"])) / 3600
            log(f"charter: past its deadline, {hours:.1f} h after the hire (the quote times the overrun): bringing it home")
            return "overran", counts
        if vast is not None and hire.get("instance") is not None and not misses and wd.vast_due(time.time()):
            # Vast.ai is asked every five minutes whatever ssh says: a box can answer ssh after it has been stopped,
            # taken back or deleted, and a 404 is the answer an unreachable-box check never got
            is_evicted, reason = preemption.detect_preemption(vast, hire["instance"], offer_type=offer_type)
            if is_evicted:
                kind = preemption.lost_kind(offer_type, reason)
                log(f"charter: Vast.ai says instance {hire['instance']} is gone ({kind}: {reason}); breaking out of watch for re-hire")
                return f"{kind}: {reason}", counts
        box_log_text: str | None = None
        now_ts = time.time()
        if not misses and (trial is not None or now_ts - last_telemetry >= TELEMETRY_EVERY_S):
            with contextlib.suppress(Exception):
                box_log_text = sea_trial.box_log(box, rid)
        if box_log_text and now_ts - last_telemetry >= TELEMETRY_EVERY_S:
            last_telemetry = now_ts
            box_watch.forward_box_alerts(box, rid, log)
            telem = parse_latest_step_telemetry(box_log_text)
            if telem is not None:
                wd.feed_step(int(telem["step"]), now_ts)
                detail = format_step_phase_detail(telem)
                update_at_sea_phase(
                    rid,
                    "training",
                    detail,
                    instance_id=hire.get("instance"),
                    gpu=hire.get("gpu"),
                    dph=hire.get("dph"),
                )
                est_tokens = (telem["step"] * int(batch_tokens)) if batch_tokens else None
                wall_min = (now_ts - float(hire.get("started") or now_ts)) / 60.0
                update_run_live_progress(rid, tokens_seen=est_tokens, wall_minutes=wall_min, status="sailing")
                verdict = ad.feed(
                    step=int(telem["step"]),
                    loss=telem.get("loss"),
                    grad_norm=telem.get("grad_norm"),
                    tokens_per_s=telem.get("tokens_per_s"),
                )
                if verdict:
                    msg = f"charter: anomaly detected on instance {hire.get('instance')}: {verdict} (step {telem['step']})"
                    log(msg)
                    with contextlib.suppress(Exception):
                        from nothingup.viable.s2_coordination import lanes

                        lanes.alert(f"[vast] {msg}", kind="anomaly", severity="error", lane="vast")
                    if abort_on_anomaly:
                        return f"failed ({verdict})", counts
        if trial is not None and not misses:
            # the sea trial (26 November): the voyage's own first steps say how fast this box is; a slow host is
            # given back, a voyage the budget cannot finish at this speed comes home, and the deadline follows the speed
            said = None
            with contextlib.suppress(Exception):
                said = trial.feed(box_log_text if box_log_text is not None else sea_trial.box_log(box, rid), now_ts)
            if said in ("slow", "over budget"):
                return ("slow host" if said == "slow" else "stopped: too slow for the budget"), counts
            if said == "ok" and trial.deadline:
                deadline = trial.deadline
                until = time.strftime("%d %b %H:%M", time.localtime(deadline))
                with contextlib.suppress(Exception):  # the new deadline on record, for an `attach`
                    s3.record("at sea", instance=hire.get("instance"), run_id=rid, deadline=deadline)
        if not misses and use_poll_status and hasattr(box, "health"):
            try:
                fault = wd.feed_health(box.health(rid))
            except (BoxError, subprocess.TimeoutExpired):
                fault = None
            if fault:
                dump = box.dump_stacks(rid) if hasattr(box, "dump_stacks") else ""
                log(f"charter: instance {hire.get('instance')}: {fault}; breaking out of watch for re-hire\n{dump[-1500:]}")
                with contextlib.suppress(Exception):
                    from nothingup.viable.s2_coordination import lanes

                    lanes.alert(f"[vast] instance {hire.get('instance')}: {fault}", kind="gpu_fault", severity="error", lane="vast")
                return f"host lost: {fault}", counts
        stuck = wd.stalled(time.time()) if not misses else None
        if stuck:
            dump = box.dump_stacks(rid) if hasattr(box, "dump_stacks") else ""
            log(f"charter: the trainer on instance {hire.get('instance')} is stuck: {stuck}\n{dump[-2500:]}")
            update_at_sea_phase(rid, "stalled", sanitize_log_tail(f"{stuck}\n{dump}", max_lines=30, max_bytes=2048),
                                instance_id=hire.get("instance"), gpu=hire.get("gpu"), dph=hire.get("dph"))  # fmt: skip
            if restarts < MAX_BOX_RESTARTS and (st_info or {}).get("can_relaunch") and hasattr(box, "kill_trainer") and hasattr(box, "relaunch"):
                restarts += 1
                msg = (f"charter: restarting the stuck trainer on instance {hire.get('instance')} from its last checkpoint "
                       f"(restart {restarts}/{MAX_BOX_RESTARTS}): {stuck}")  # fmt: skip
                log(msg)
                with contextlib.suppress(Exception):
                    from nothingup.viable.s2_coordination import lanes

                    lanes.alert(f"[vast] {msg}", kind="stall", severity="warn", lane="vast")
                if box.kill_trainer(rid) and box.relaunch(rid):
                    wd.progress.reset(time.time())
                    sleep(poll_s)
                    continue
            return f"failed (stalled: {stuck})", counts
        if not misses and time.time() - last_pull > _pull_every_min() * 60:
            try:  # a failed mid-run pull must not release the box: the next pull, or the last, takes it
                try:
                    counts = _call_bring_home(box, rid, start, rec, hire, commit, mid_run=True)
                except TypeError:  # a test spy on `charter.bring_home` with positional-only signature
                    counts = _call_bring_home(box, rid, start, rec, hire, commit)
            except Exception as e:  # noqa: BLE001
                log(f"charter: a mid-run pull failed ({e!r}); sailing on")
            last_pull = time.time()
            if home_check is not None and (problems := home_check(counts)):
                return f"failed (receipt mismatch: {problems[0]})"[:240], counts
        sleep(poll_s)


def _last_pull(box, rid: str, start: int, rec: Ledger, hire: dict, commit: str, log, sleep) -> dict:
    """The last pull is the voyage: tried three times before the box is released."""
    for attempt in range(3):
        try:
            return _call_bring_home(box, rid, start, rec, hire, commit)
        except Exception as e:  # noqa: BLE001
            log(f"charter: the last pull failed (try {attempt + 1}/3): {e!r}")
            if attempt == 2:
                raise
            sleep(30)
    return {}



def _release(vast, hire: dict, status: str, rec: Ledger, log, error: str | None = None, error_tail: str | None = None) -> tuple[float, bool]:
    """Release the ship and log it, with what it cost, the rate it made and, for a hire that failed, why
    (`error`: until 12 November a lost hire's release said only "lost", and the reason was in a traceback in
    the line's own .out file, overwritten by the next try). Returns (when, whether Vast.ai took the release)."""
    instance, rid, ended = hire["instance"], hire["run_id"], time.time()
    safe_tail = sanitize_log_tail(error_tail, max_lines=30, max_bytes=2048) if error_tail else None
    if os.environ.get("NOTHINGUP_KEEP_BOX"):  # 19 November: a failure is diagnosable only if the box survives it
        mins = keep_box_limit()
        log(f"charter: KEEPING instance {instance} ({status}): NOTHINGUP_KEEP_BOX is set, so its log and traceback can "
            f"be read; it is released in {mins:.0f} min ({KEEP_BOX_ENV}) if nobody releases it first")
        hire["release"] = "kept"  # what _close says of it: kept boxes were logged as released (19 November)
        with contextlib.suppress(Exception):  # the limit on record for reap_kept; never worth the voyage
            s3.record("kept", instance=instance, run_id=rid, name=hire.get("name"), gpu=hire.get("gpu"),
                      keep_until=ended + mins * 60, status=status)  # fmt: skip
        return ended, False
    try:
        vast.release(instance)
        released = True
    except Exception as e:  # noqa: BLE001
        released = False
        hire["release"] = "failed"
        log(f"charter: RELEASE FAILED for instance {instance} ({e!r}): thorp charter audit --release-orphans")
        # 18 November (the audit): the line above was all there was, and charter.log is read by nobody until the
        # bill. The coordinator's alert (alerts.log and a notification) is imported here, not at the top: lanes is
        # S2's and imports no S1, but nothing at module level should tie the charter to the coordinator. Never raises.
        with contextlib.suppress(Exception):
            from nothingup.viable.s2_coordination import lanes

            lanes.alert(f"[vast] instance {instance} ({hire.get('name') or rid}) was NOT released after retries ({e!r}): "
                        "it is still billing",
                        kind="release_failed", severity="critical", lane="vast", dedupe=f"release-{instance}",
                        action=f"thorp charter audit --release-orphans  (or delete instance {instance} in the Vast console)")  # fmt: skip
    timing: dict = {}
    with contextlib.suppress(Exception):  # where the hire's time went (Phases); never worth the release
        ph = _pop_phases(instance)
        if ph is not None:
            timing = ph.record(ended)
    if released:
        rate = (
            _measured_rate(rec, rid, int(hire.get("start_step") or 0), since_ts=hire.get("started"))
            if rec is not None and _should_measure_rate(status, error, timing)
            else None
        )
        s3.record("released", instance=instance, run_id=rid, provider=hire.get("provider") or "vast", gpu=hire.get("gpu"), dph=hire["dph"], preset=hire.get("preset"),
                  started=hire["started"], ended=ended, cost=s3.cost_of(hire, ended), status=status, tokens_per_s=rate,
                  name=hire.get("name"), **timing,
                  **({"error": error[:600]} if error else {}),
                  **({"error_tail": safe_tail} if safe_tail else {}))  # fmt: skip
    s2.note(rid, event="released" if released else "release failed", instance=instance, status=status,
            **({"error": error[:600]} if error else {}))  # fmt: skip
    return ended, released



def _close(rec: Ledger, hire: dict, status: str, ended: float, counts: dict, log) -> dict:
    """The charter's last words and what it returns, once its ship is released."""
    rid, instance = hire["run_id"], hire["instance"]
    cost = s3.cost_of(hire, ended)
    hours = (ended - hire["started"]) / 3600
    # 19 November: a box kept for diagnosis (NOTHINGUP_KEEP_BOX), or one whose release failed, was logged here as
    # "released" with a final cost, while it went on billing; two kept boxes ran three hours unnoticed that way
    how = hire.get("release")
    if how == "kept":
        log(f"charter: {hire.get('name')} {status}; instance {instance} KEPT and still billing (NOTHINGUP_KEEP_BOX): "
            f"${cost:.2f} so far for {hours:.2f} h; released after {keep_box_limit():.0f} min, or by hand sooner: "
            f"thorp charter audit --release-orphans")
    elif how == "failed":
        log(f"charter: {hire.get('name')} {status}; instance {instance} NOT released (the release failed) and still "
            f"billing: ${cost:.2f} so far for {hours:.2f} h; thorp charter audit --release-orphans")
    elif how == "warm":
        log(f"charter: {hire.get('name')} {status}; instance {instance} kept warm for the next voyage; ${cost:.2f} for {hours:.2f} h")
    else:
        log(f"charter: {hire.get('name')} {status}; instance {instance} released; ${cost:.2f} for {hours:.2f} h")
    if status != "home" and (rec.get_run(rid) or {}).get("status") == "running":
        rec.run({"run_id": rid, "status": f"chartered: {status}"})
        # the final state beside the status (11 November, item 11); never raises
        from nothingup.viable import run_state

        run_state.ended(rid, f"chartered: {status}", rec, log)
    return {"run_id": rid, "status": status, "instance": instance, "cost": cost, "rows": counts}



def passport_at_home(rid: str, prep, log=_say) -> dict:
    """A hired voyage's passport, emitted at home once its rows are folded (19 November).

    The box cannot see the store, so it cannot claim a corpus version or emit a passport: its own end says "the
    passport is emitted at home, after the fold", and until now nothing at home did. The claim was made here, when the
    voyage was prepared for sailing (`train.prepare` -> `_corpus_to_claim`, the version that matched the register
    then); it is stamped on the run's row, and the passport is emitted as a home voyage's is. A voyage that sailed
    with no claim (the register had moved since the latest version) gets none, and says so."""
    from nothingup.corpus import corpus_digest
    from nothingup.viable import passport

    claim = getattr(prep, "corpus", None)
    if not claim:
        # Per-run fallback: if `fleet.run_documents` already tagged this run's exact Library documents, derive its
        # deterministic per-run digest directly without needing a legacy global `library.corpus_versions` snapshot.
        per_run = None
        try:
            per_run = corpus_digest.run_shape(rid)
        except Exception:  # noqa: BLE001
            per_run = None
        if per_run is not None:
            claim = {
                "version": per_run["version"],
                "digest": per_run["digest"],
                "scope": "run_documents",
            }
        else:
            log("charter: no corpus version was claimed when this voyage sailed (the library had moved since its latest "
                "recorded version), so it has no passport")
            return {"ok": False, "why": "no corpus claimed at sailing"}
    try:
        if claim.get("scope") in ("run_documents", "megashard_manifest") or corpus_digest.is_run_version(claim.get("version")):
            corpus_digest.stamp_run(rid, claim["digest"], claim.get("version"))
        else:
            corpus_digest.stamp(rid, claim["version"], allow_holes=True)  # legacy global version matched at sailing
        got = passport.emit(rid, log=log)
    except (Exception, SystemExit) as e:  # noqa: BLE001  a passport that cannot be made is reported, never a crash
        log(f"charter: the passport was not emitted at home ({e.__class__.__name__}: {e})")
        return {"ok": False, "why": str(e)}
    log(f"charter: passport at home: {got['why']}")
    return got



def hired(which: str | int) -> dict:
    """The hire still out that `which` names: an instance id, a run id (or its first six characters or more),
    a voyage's name, or the voyage's spec file. NotAttachable when none is out under that name, or two are."""
    w = str(which).strip()
    if w.endswith((".yaml", ".yml")) and Path(w).exists():
        from nothingup.kernel import train_mlx as train

        w = train.run_id(train.load_spec(w))
    out = s3.out_now()
    found = [
        h for h in out
        if w == str(h.get("instance")) or w == h.get("name")
        or (h.get("run_id") and (w == h["run_id"] or (len(w) >= 6 and str(h["run_id"]).startswith(w))))
    ]  # fmt: skip
    if len(found) != 1:
        ships = ", ".join(f"instance {h.get('instance')} ({h.get('name')}, run {str(h.get('run_id'))[:12]})" for h in out) or "none"
        raise NotAttachable(f"{'no' if not found else 'more than one'} hired ship is out as {w!r}; out now: {ships}")
    return found[0]


def sea_marks(hire: dict, rows: list[dict] | None = None) -> list[dict]:
    """The `at sea` lines of THIS voyage on its ship. A box kept warm carries one voyage after another under one instance id, so
    the marks of the instance are the marks of every voyage it has carried, and the last of them is the previous voyage's: its
    deadline had passed (the audit released a box just taken up for a new voyage) or was another's. A mark counts when it names
    this hire's run; one with no run (before 11 November) counts from this hire's start on."""
    from datetime import datetime

    rid, started = hire.get("run_id"), float(hire.get("started") or 0.0)
    out = []
    for r in s3.log() if rows is None else rows:
        if r.get("event") != "at sea" or r.get("instance") != hire.get("instance"):
            continue
        if r.get("run_id") and rid:
            if r["run_id"] != rid:
                continue
        else:
            try:
                if datetime.fromisoformat(str(r.get("at"))).timestamp() < started:
                    continue
            except ValueError:
                continue
        out.append(r)
    return out


def _deadline(hire: dict, t: dict) -> float:
    """When the ship must be brought home, whatever its state: the deadline its charter recorded when the
    voyage went to sea, else (a charter that died while fitting out, or a hire from before 11 November) the
    hire's own time plus the quote's hours times the terms' overrun, which is earlier and so errs towards
    the budget."""
    marks = [r for r in sea_marks(hire) if r.get("deadline")]
    if marks:
        return float(marks[-1]["deadline"])
    if not hire.get("quote_hours"):
        raise NotAttachable(f"the hire of instance {hire['instance']} has no quote on record, so no deadline: "
                            "release it by hand (thorp charter audit --release-orphans)")  # fmt: skip
    return float(hire["started"]) + float(hire["quote_hours"]) * float(t["overrun"]) * 3600


def ended_well(status: str) -> bool:
    """Whether a voyage's last words are a good ending for a process exit code: home, or brought home at its deadline. A box
    that failed, was lost, came in unfinished, or whose voyage was written off is not."""
    s_ = str(status or "")
    return s_ in ("home", "overran") or s_.startswith("stopped")


def attach(which: str | int, vast=None, box_factory=None, rec: Ledger | None = None, log=_say, sleep=time.sleep,
           poll_s: float = 60.0) -> dict:  # fmt: skip
    """Take up a ship that is still hired though its charter is gone (11 November): the polling, the pulls,
    the overrun deadline and the release, exactly as `sail` would have gone on with them. Nothing is hired and
    nothing is fitted out; the voyage on the box never stopped. `which` is what `hired` reads.

    It refuses, and touches nothing, when the run's charter is still alive (its berth is held) or when
    Vast.ai does not show the instance up. A voyage that came in while no one watched is brought home and its
    ship released at once; one past its deadline likewise, as the terms say.

    A box lost under it (taken back by the market, or failed) is released and said so in the release's status, and
    nothing is pulled from it: the coordinator reads that (`lanes.how_it_ended`) and queues the voyage again, to sail
    from its last checkpoint on another box. `sail` hires again itself; this command hires nothing."""
    from nothingup.kernel import train_mlx as train
    from nothingup.viable.s1_operations.preemption import box_lost
    from nothingup.viable.s3star_audit.charter import held_berths

    rec = rec or reader()
    hire = hired(which)
    rid, instance = hire["run_id"], int(hire["instance"])
    if rid in held_berths():
        raise NotAttachable(f"a charter is still sailing {rid[:12]} (its berth is held): there is nothing to take up")
    t = s5.terms()
    vast = vast or Vast(http_transport(api_key()))
    with s2.berth(t["max_instances"], rid):
        inst = vast.show(instance)
        if not (inst.get("actual_status") == "running" and inst.get("ssh_host") and inst.get("ssh_port")):
            raise NotAttachable(f"instance {instance} is not up at Vast.ai (it says {inst.get('actual_status')!r}): nothing was "
                                "touched. `thorp charter audit` closes the log for a ship that is gone, and "
                                "`--release-orphans` releases one that is there")  # fmt: skip
        actual = float(inst.get("dph_total") or 0.0)
        if actual > 0 and abs(actual - float(hire.get("dph") or 0.0)) > 1e-9:
            s3.reprice(instance, actual)
            hire["dph"] = actual
        deadline = _deadline(hire, t)
        start, commit = int(hire.get("start_step") or 0), hire.get("commit") or train.git_commit()
        box = (box_factory or (lambda i: Box(i["ssh_host"], i["ssh_port"])))(inst)
        if t.get("ssh_multiplex") and hasattr(box, "enable_multiplex"):
            box.enable_multiplex()
        with contextlib.suppress(Exception):
            box.log = log
        s2.note(rid, event="attached", instance=instance)
        with contextlib.suppress(Exception):  # the fit-out's length is the hire to its `at sea` mark, when it left one
            from datetime import datetime

            seas = sea_marks(hire)
            sea = datetime.fromisoformat(str(seas[-1]["at"])).timestamp() if seas else None
            from nothingup.viable.s1_operations import charter as _c

            _c._PHASES[instance] = _c.Phases.taken_up(float(hire["started"]), sea)
        log(f"charter: attached to instance {instance} ({hire.get('name')}, run {rid[:12]}), hired "
            f"{(time.time() - float(hire['started'])) / 3600:.1f} h ago; its deadline is {time.strftime('%d %b %H:%M', time.localtime(deadline))}")  # fmt: skip
        status, counts = "lost", {}
        spec = {}
        with contextlib.suppress(Exception):  # a launch run's id is its row's; the run's spec text omits `chartered`
            from nothingup.viable import charter_stages

            spec = (charter_stages.launch_row(rid) or {}).get("spec") or {}

        def home_check(folded: dict) -> list[str]:
            return box_watch.receipt_at_home(rec, spec, rid, folded, log)

        with _recallable(log) as guard:
            try:
                status, counts = _watch(box, rid, start, rec, hire, commit, deadline, log, sleep, poll_s, vast=vast,
                                        offer_type=str(hire.get("offer_type") or "on-demand"),  # as `sail` watches: Vast is asked, not only ssh
                                        home_check=home_check)
                if box_lost(status):  # there is no box to pull from: three tries at it raised, and the run was never closed
                    log(f"charter: instance {instance} is gone ({status}); the voyage goes back to the coordinator to sail "
                        "again from its last checkpoint")  # fmt: skip
                else:
                    _phase(instance, "home")
                    refused = box_watch.forward_box_alerts(box, rid, log)
                    if refused and status.startswith("failed"):
                        status = f"failed (refused: {refused})"[:240]
                    counts = _last_pull(box, rid, start, rec, hire, commit, log, sleep)
                    _register_home(rec, rid, log)
                    if status == "home" and home_check(counts):
                        status = "failed (receipt mismatch)"
                        rec.run({"run_id": rid, "status": "failed: receipt mismatch"})
                if status == "home" and (rec.get_run(rid) or {}).get("status") != "finished":
                    status = "came in unfinished"
                if status == "home":
                    _drop_queued_home(hire, log)
            except Recalled as e:
                status = f"recalled ({e})"
                log(f"charter: {e} while instance {instance} is hired: releasing it (what it had pulled home is kept)")
                raise
            finally:
                guard.closing()
                with contextlib.suppress(Exception):  # the scoped store credentials leave the box with it, as `sail` removes them
                    from nothingup.viable.s1_operations import box as box_mod

                    box_mod.cleanup_box_store_env(box, rid)
                ended, _ = _release(vast, hire, status, rec, log)
    from nothingup.viable.s1_operations import ckpt_home

    ckpt_home.fetch_home(rid, log)  # the ship is released: what home reads comes down from the bucket, off the GPU's clock
    return _close(rec, hire, status, ended, counts, log)
