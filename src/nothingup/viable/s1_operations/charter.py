"""S1: a chartered voyage, the same voyage on a GPU hired from Vast.ai (2026-11-08, Justin: "i'm going to use vast.ai
can you build the code via the Liberty Machine system in order to leverage vast.ai").

    thorp charter quote ships/specs/<voyage>.yaml        what it would cost on each class the terms allow
    thorp charter sail  ships/specs/<voyage>.yaml        hire, sail, bring home, release
    thorp charter attach <run id | instance | name>      take up a ship still hired whose charter died
    thorp charter audit [--release-orphans]              S3*: nothing hired is forgotten

The voyage, in order, each step owned by its system:

1. **Prepared here** (train.prepare: S3's gate on the voyage, the tokeniser, the shards), and its plan read: the
   steps left from its last checkpoint, so a voyage cut short by a lost ship sails on from where it was.
2. **Quoted** (S4, s4_intelligence.market): the cheapest offer of each class the terms allow, priced for this
   voyage's tokens; the cheapest voyage is chosen.
3. **Gated** (S3 for S5, liberty_machine.POLICIES["charter"]): the quote against the terms (the ceiling an hour, a verified and
   reliable host, the voyage's budget, the week's, the account's credit, the ships already out). Refused, nothing
   is hired.
4. **Hired** (S1, a berth held by S2): the instance created with the label `thorp:<run id>`, logged in S3's spend
   log the moment it exists, so S3* can find it if this process dies.
5. **Fitted out**: rsync and uv put aboard; the code (what git tracks of backend/ and ships/), the library the
   voyage reads (data/ without the checkpoints, the logs or the secrets; the shards and tokeniser of its own
   tokeniser only), the ship's papers (s2_coordination.charter.papers, never the whole ledger), and its last
   checkpoint and those of the runs it is seeded from or taught by.
6. **At sea**: `thorp run` on the box with NOTHINGUP_BACKEND=torch (the spec's own run id), checked every minute;
   every `pull_every_min` its checkpoints and rows are brought home (so the dashboard shows it sailing); after
   the quote's hours times the terms' overrun it is brought home and released, whatever its state.
7. **Home and released**: the checkpoints, the log and the rows brought home (s2_coordination.charter.bring_home),
   and the instance destroyed in a `finally`: a failure anywhere after the hire still releases the ship. The
   release is logged with what the voyage cost and the tokens a second it made (S4's measured rate next time).

What an outage on this Mac may and may not do to a ship (11 November, the architecture audit's item 2):

- **Lost contact releases nothing.** A poll the box does not answer is logged and tried again, every minute,
  until the box answers or the overrun deadline comes. Only the deadline (the quote times the terms' overrun,
  S5's policy, unchanged) brings a ship home unfinished. Until 11 November ten silent minutes released it.
- **SIGTERM and SIGHUP are a recall, not a death.** While a ship is hired they raise `Recalled` in the charter,
  so the same clean-up runs as for any failure: the ship is released and the release is logged with its
  instance. Before, the process died where it stood and the ship went on billing with no charter.
- **A charter that does die** (SIGKILL, a power cut) leaves its hire in S3's spend log, as it always did, and
  now the deadline too (an `at sea` event). `attach` reads them and takes up the polling, the pulls, the
  deadline and the release of the ship that is still up, where `sail` would hire a second.
"""

from __future__ import annotations

import contextlib

try:  # POSIX only: the home-uplink and warm-pool locks are flocks. Windows can import this module, not sail from it
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
import json
import os
import shlex
import shutil
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from nothingup.kernel import paths, receipt
from nothingup.viable import coordinated, store
from nothingup.viable.ledger import Ledger, reader
from nothingup.viable.s1_operations import box as box_mod
from nothingup.viable.s1_operations import (
    box_watch,
    ckpt_home,
    gpu_provider,
    preemption,
    sea_trial,
    shard_bucket,
    store_preflight,  # noqa: E402
)
from nothingup.viable.s1_operations.box import (  # noqa: F401
    Box,
    BoxError,
    CardBusy,
    NeverBoarded,
    OfferGone,
    RefusedHire,
    SlowHost,
    SlowLine,
    env_words,
    group_flags,
    groups_for,
    offer_gone,
)
from nothingup.viable.s1_operations.preemption import Preempted  # noqa: E402  (it imports this module only inside its functions)
from nothingup.viable.s1_operations.vast import (
    API_FAULT,
    HireRefused,
    HostCannotRun,
    NoKey,
    Vast,  # noqa: F401  (re-exported: the coordinator's orphan check and the S3* sweep build their client from `charter.Vast`)
    VastError,
    VastUnreachable,
)
from nothingup.viable.s2_coordination import charter as s2
from nothingup.viable.s3_control import charter as s3

REMOTE = "/root/thorp"  # the repository's root on the box: backend/, ships/, data/, ledger.sqlite
LABEL = "thorp:"  # every instance a charter hires is labelled thorp:<run id>
PULL_EVERY_MIN = 20





# Boarding (12 November, the hardening after offer 60289338): that one 4090 host refused ssh for the whole ten
# minutes on two hires five hours apart, and the charter hired it again at once each time, because it was still
# the cheapest. A healthy box answers ssh within three tries (45 s) on every hire on record.
BOARD_SSH_S = 300.0  # how long a new box's ssh is waited on before the box is given up
REFRESH_EVERY = 4  # tries of ssh between readings of the instance at Vast.ai (gone, or moved to another address)
REHIRES = 1  # a box that never boards is released and this many more are hired, each on another machine
# Four charters read the same market within the same minute, and Vast.ai's cheapest offer can be taken in the
# seconds between the reading and the hire (12 November, 21:12: `no_such_ask ... is not available` for
# 1m-control). Nothing is hired then, so nothing is spent: the next offer is tried, up to this many times.
OFFERS_GONE = 3
BID_CHECKPOINT_MIN = 12  # minutes between checkpoints on an interruptible hire, unless the spec says otherwise
API_FAULT_RETRIES = 2  # boxes hired again after Vast's API did not answer while one came up, before the voyage gives up


# host's side before training (it never came up, refused ssh, or stalled the cargo or the environment). Every box that
# did come up was running within 6.2 minutes on the stock image, so waiting 15 cost the lane the difference; a host
# that failed once was hired again twelve hours later; and the RTX 5090 failed on 58% of its hires, so a voyage on it
# waited through one dead box after another, one at a time.
PROVISION_S = 900.0  # 1 Dec: with the box image unreachable from Vast (private GHCR), a hire falls back to the stock
# pytorch image and syncs its environment on the box; two 70m hires that day were still in the instance's own start-up
# (apt setting up libsystemd0) at 391 s and were given up at 480 s before ever boarding. The prebuilt path already
# waits PROVISION_PREBUILT_S; the stock path now gets the same room, and a host that never comes up is still released.
PROVISION_PREBUILT_S = 900.0  # the prebuilt box image is about 12 GB to pull the first time a host sees it
AVOID_HOURS = 168.0  # a host whose box failed before training is not hired again for a week, by any charter
BOX_PHASES = ("provision", "ssh", "check", "code", "data", "board", "env", "trial", "shards")  # a failure before training is the host's
HEDGE_RATE = 0.4  # a class whose fit-outs fail this often: two offers are hired at once and the first up is kept
REHIRES_RISKY = 3  # and a voyage on such a class may hire again this many times, not REHIRES


# ---------------------------------------------------------------- where a hire's time goes


class Phases:
    """Where one hire's time went, measured by the charter itself as it passes each step (12 November, Justin:
    "Vast needs to make measurements not only on processing but also setup times").

    The dashboard's timing table reads the same steps back out of `data/runs/charter.log`; this is the record:
    it is written on the hire's `released` line in S3's spend log, so S4 can plan on a measured set-up instead of
    S5's constant, and so the rate at sea is the voyage's tokens over its *training* seconds, not over the hire
    less a guess. The names are the timing table's: provision, ssh, code, data, board (the manifest, the spec and
    the papers), env, then train and home. `mb` is what each transfer carried.

    A hire that ends before `train` never sailed: `failed_in` names the step it died in."""

    SETUP = ("provision", "ssh", "check", "code", "data", "board", "env", "trial", "shards", "fitout")

    def __init__(self, started: float, clock=time.time):
        self.clock, self.at, self.open = clock, float(started), "provision"
        self.seconds: dict[str, float] = {}
        self.mb: dict[str, float] = {}

    def mark(self, name: str, mb: float | None = None) -> None:
        """The step now beginning: the one before it ends here."""
        now = self.clock()
        if self.open:
            self.seconds[self.open] = self.seconds.get(self.open, 0.0) + max(0.0, now - self.at)
        self.open, self.at = name, now
        if mb is not None:
            self.mb[name] = round(float(mb), 1)

    @property
    def sailed(self) -> bool:
        return self.open in ("train", "home") or "train" in self.seconds

    def record(self, ended: float | None = None) -> dict:
        """The hire's timing as the spend log keeps it (the open step closed at `ended`, nothing changed here)."""
        ended = self.clock() if ended is None else float(ended)
        secs = dict(self.seconds)
        if self.open:
            secs[self.open] = secs.get(self.open, 0.0) + max(0.0, ended - self.at)
        return {
            "phases": {k: round(v, 1) for k, v in secs.items()},
            "mb": dict(self.mb),
            "setup_s": round(sum(v for k, v in secs.items() if k in self.SETUP), 1),
            "train_s": round(secs.get("train", 0.0), 1) if self.sailed else None,
            "home_s": round(secs["home"], 1) if "home" in secs else None,
            "sailed": self.sailed,
            "failed_in": None if self.sailed else self.open,
        }

    @classmethod
    def taken_up(cls, started: float, at_sea: float | None, clock=time.time) -> Phases:
        """For `attach`: the steps before it are not known one by one, only that the fit-out ran from the hire to
        the `at sea` mark (when there is one) and the voyage has been training since."""
        ph = cls(started, clock)
        if at_sea is not None and at_sea >= ph.at:
            ph.seconds["fitout"] = at_sea - ph.at
            ph.open, ph.at = "train", float(at_sea)
        else:
            ph.open = "fitout"
        return ph


_PHASES: dict[int, Phases] = {}  # by instance: the hires this process is sailing


def _phase(instance, name: str, mb: float | None = None) -> None:
    """Mark a step of this hire; a timing must never cost the voyage."""
    with contextlib.suppress(Exception):
        ph = _PHASES.get(int(instance))
        if ph is not None:
            ph.mark(name, mb)


# ---------------------------------------------------------------- the box


# The fitting-out deadline: the whole of bootstrap, code, data, papers and environment. A box that stops reading
# must not sit behind a hire's quote (12 November: a dead box held rsync for 18 minutes, and the overrun guard
# only runs after "at sea"). NOTHINGUP_FITOUT_MINUTES overrides it; 0 removes it (a very large checkpoint on a slow
# link, deliberately).
FITOUT_MINUTES = 30.0
TAR_MINUTES = 30.0


from nothingup.viable.s1_operations import box_image_tag as _tags  # noqa: E402


def _default_lock_path() -> Path:
    return _tags.default_lock_path(paths.ROOT)


def _default_pyproject_path() -> Path:
    return _tags.default_pyproject_path(paths.ROOT)


def _default_cuda_dockerfile_path() -> Path:
    return _tags.default_cuda_dockerfile_path(paths.ROOT)


def lock_tag(lock: Path | None = None) -> str | None:
    """The box image's tag for this lock: `lock-` and the first 12 hex of uv.lock's sha256, as the workflow
    that builds it (.github/workflows/cuda-image.yml) names it. None when the lock cannot be read."""
    return _tags.lock_tag(lock or _default_lock_path())


def cuda_lock_tag(pyproject: Path | None = None, lock: Path | None = None, dockerfile: Path | None = None) -> str | None:
    """Canonical `cuda-<hash12>` tag (`box_image_tag.cuda_lock_tag`): only the dependencies the CUDA box installs, and
    the Dockerfile, so edits to `web`, `corpus` or `tagger` never invalidate the box image. The workflow computes the
    same tag by running that module."""
    return _tags.cuda_lock_tag(
        pyproject or _default_pyproject_path(), lock or _default_lock_path(), dockerfile or _default_cuda_dockerfile_path()
    )


def image_exists(ref: str, get=None) -> bool:
    """Whether a public image is in its registry (ghcr.io's anonymous pull token, then the manifest). False on any
    failure: a charter never hires an image it could not see."""
    import httpx

    try:
        name, tag = ref.split("/", 1)[1].rsplit(":", 1)
        host = ref.split("/", 1)[0]
        get = get or (lambda u, **kw: httpx.get(u, follow_redirects=True, **kw))
        tok = get(f"https://{host}/token", params={"scope": f"repository:{name}:pull"}, timeout=15).json().get("token")
        r = get(f"https://{host}/v2/{name}/manifests/{tag}", timeout=15, headers={
            "Authorization": f"Bearer {tok}",
            "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
                      "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"})  # fmt: skip
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def box_image(t: dict, exists=image_exists) -> tuple[str, str]:
    """The image a hire sails with, and why:
    1. `<box_image>:cuda-<hash12>` (CUDA-subgraph hash, immune to web/corpus edits),
    2. `<box_image>:lock-<hash12>` (exact full-lock tag if published),
    3. `<box_image>:cu128` (pre-baked CUDA 12.8 image with baked `.venv`),
    4. `<box_image>:latest` (fast delta `uv sync --frozen --group cuda --group cloud`, <5s),
    5. stock CUDA runtime (`t["image"]`) only if GHCR is unreachable.
    """
    repo = str(t.get("box_image") or "")
    if not repo:
        return t["image"], "no box image in the terms: the environment is synced on the box"
    ctag = cuda_lock_tag()
    if ctag:
        cref = f"{repo}:{ctag}"
        if exists(cref):
            return cref, "prebuilt for this CUDA lock subgraph: torch/cuda/cloud are already aboard"
    ltag = lock_tag()
    if ltag:
        lref = f"{repo}:{ltag}"
        if exists(lref):
            return lref, "prebuilt for this lock: torch is already aboard"
    cu128_ref = f"{repo}:cu128"
    if exists(cu128_ref):
        return cu128_ref, "prebuilt CUDA 12.8 image (baked .venv fast path)"
    latest_ref = f"{repo}:latest"
    if exists(latest_ref):
        return latest_ref, "latest prebuilt box image (delta uv sync --frozen --group cuda --group cloud)"
    return t["image"], f"{repo}:latest is not reachable: the environment is synced on the box"


ENV_POLL_S = 15.0  # how often the environment sync is looked at
ENV_STALL_S = 180.0  # a sync whose network and cache have not moved for this long is stalled


def _num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def tar_limit() -> float:
    """How long one tar stream to the box may take (16 November). It was a flat 1,800 s, which a 425 MB cargo on a
    slow uplink misses by minutes even after the cargo was cut 18x; `NOTHINGUP_TAR_MINUTES` lifts it without touching the
    fitting-out deadline, which still bounds the fit-out as a whole."""
    raw = os.environ.get("NOTHINGUP_TAR_MINUTES")
    try:
        return max(0.0, float(raw)) * 60 if raw is not None else TAR_MINUTES * 60
    except ValueError:
        return TAR_MINUTES * 60


def fitout_limit() -> float:
    raw = os.environ.get("NOTHINGUP_FITOUT_MINUTES")
    if raw is None:
        return FITOUT_MINUTES * 60
    try:
        return max(0.0, float(raw)) * 60
    except ValueError:
        return FITOUT_MINUTES * 60


# macOS's tar packs a file's extended attributes (com.apple.provenance, on nearly everything) as a hidden AppleDouble
# twin, `._name`, and its own listing hides them. `TAR` is defined in `s1_operations/cargo.py`.


LINE_CHECK_MB = 8
LINE_FLOOR_MB_S = 0.2

@contextlib.contextmanager
def _uplink_lock(log=None):
    """Serialize local-to-box fit-out uploads (24 November): this Mac's uplink is ~1.8-2.1 MB/s, so 3-4
    concurrent 7m hires (1.4 GB zstd cargo + 335 MB SQLite each) split the line to 0.5-0.7 MB/s and all
    trip the 30-min fit-out deadline. Holding one lock across line_check + put_tar + put lets each box
    use the full uplink in turn while training still runs in parallel across all seats."""
    if fcntl is None:
        yield
        return
    lock_path = s2.lock_dir() / "uplink.lock"
    with lock_path.open("a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            t0 = time.time()
            if log:
                log("charter: waiting on the home uplink (another box is uploading)")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            if log:
                log(f"charter: home uplink free after {time.time() - t0:.0f}s; uploading")
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)




# ---------------------------------------------------------------- the plan and the quote

# ---------------------------------------------------------------- the voyage
from nothingup.viable.s1_operations.cargo import (  # noqa: E402, F401
    CARGO_KEEP,
    NOT_CARRIED,
    NOT_CARRIED_WORDS,
    TAR,
    _ensure_byte_counts,
    _ensure_shards,
    _secret_named,
    _size,
    _text_rel,
    _texts_the_box_needs,
    _zstd_wire,
    align_cargo,
    book_carried,
    bucket_files,
    cargo_dir,
    cargo_key,
    carried_data,
    code_carried,
    data_cargo,
    evaluator_books,
    evaluator_cargo,
    list_names,
    packed,
    resolution_texts,
    stage,
    stage_megashard_packs,
    text_files,
    uses_cloud_megashards_only,
    voyage_books,
    voyage_lists,
)
from nothingup.viable.s1_operations.charter_poll import (  # noqa: E402, F401
    NotAttachable,
    Recalled,
    _box_hardware,
    _close,
    _deadline,
    _drop_queued_home,
    _Guard,
    _last_pull,
    _measured_rate,
    _public_key,
    _recallable,
    _register_home,
    _release,
    _say,
    _watch,
    attach,
    bring_home,
    capture_remote_error_tail,
    checkpoints_carried,
    format_step_phase_detail,
    hired,
    parse_latest_step_telemetry,
    passport_at_home,
    pull_checkpoints,
    sanitize_log_tail,
    update_at_sea_phase,
    update_run_live_progress,
)
from nothingup.viable.s1_operations.charter_quote import (  # noqa: E402, F401
    EVAL_SHARE_MAX,
    EVAL_SHARE_WARN,
    REHEARSE_TAR,
    VRAM_GB,
    VRAM_MARGIN_GB,
    NoOffer,
    RehearsalFailed,
    _Ceilings,
    _cfg,
    _class_of_hardware,
    _cuda_runs,
    _evaluators,
    _memory_shape,
    _priced,
    _shape,
    avoid_keys,
    avoided_now,
    book_problems,
    class_failure_rate,
    class_of,
    effective_disk_gb,
    eval_seconds,
    first_running,
    gate,
    hedge_rival,
    measured_peak_gb,
    missing_lists,
    overflowed,
    plan,
    quote,
    rehearse,
    rehires_for,
    tar_problems,
    vram_of,
)

# ---------------------------------------------------------------- a box kept warm between voyages (19 November)
#
# The training ROI analysis: a hire's median set-up was 6.4 minutes and its trip home 1.9, for 9m voyages that trained
# 3 to 6 minutes; on 10 of 34 hires the set-up and the trip home took longer than the training. So a box whose voyage
# came home well is not released when the next line the Vast lane will sail can use it: it is kept warm for at most
# S5's `keep_box_min` minutes, and the next charter takes it in place of a hire (no provisioning, no image, no
# environment). The money stays on the record: the voyage's release closes its own cost; the warm spell is a 'hired'
# line of its own (`warm`, `warm_until`), released at no cost when a voyage takes it up (that voyage's hire starts when
# the spell did, so it pays for the wait), or released and costed by `reap_warm` when nobody has by its time.
from nothingup.viable.s1_operations.warm import (  # noqa: E402, F401
    KEEP_BOX_ENV,
    KEEP_BOX_MIN,
    WARM_LOCK,
    _keep_warm,
    _warm_for,
    _warm_lock,
    keep_box_limit,
    keep_box_minutes,
    keep_for,
    next_abroad,
    reap_kept,
    reap_warm,
    take_warm,
)


def sail(spec_path: str, gpu: str | None = None, vast=None, resolver=None, box_factory=None, rec: Ledger | None = None,
         log=_say, sleep=time.sleep, poll_s: float = 60.0) -> dict:  # fmt: skip
    """The chartered voyage, from the quote to the release. Returns what it came home with."""
    from nothingup.kernel import train_mlx as train

    coordinated.require(spec_path)  # a voyage is scheduled by the coordinator only (16 November)
    rec = rec or reader()
    q0 = quote(spec_path, gpu=gpu, vast=vast, resolver=resolver, log=log)
    spec, p, t, vast = q0["spec"], q0["plan"], q0["terms"], q0["vast"]
    gpu = gpu or class_of(spec)  # a hire again after a dead box keeps to the class the voyage needs
    clients = {getattr(vast, "name", "vast"): vast}

    def client_for(quote_: dict):
        """The client of the provider that quoted this offer (S5's `providers`: a second provider takes over when the first has nothing)."""
        name = quote_.get("provider") or getattr(vast, "name", "vast")
        if name not in clients:
            clients[name] = gpu_provider.get(name)
        return clients[name]

    rid = p["run_id"]
    try:
        existing = rec.get_run(rid)
    except Exception as e:  # noqa: BLE001 - an unreadable gate is a refusal, never a pass
        raise RehearsalFailed(
            f"the full S5 policy gate cannot read the ledger for {rid[:12]}: {e}"
        ) from e
    from nothingup.kernel import train_common

    if train_common.launch_id_of(spec):
        # the run id of a launch row is its launch id, so an edited spec keeps it: every hire, a resume included,
        # is held to the row itself
        from nothingup.viable import charter_stages, liberty_machine

        if problems := charter_stages.verify_launch_spec(spec):
            raise liberty_machine.GateRefused(f"S3 gate, policy 'charter': {'; '.join(problems)}")
    if existing is not None and train_common.already_sailed(rid, rec):
        # A policy adopted after this voyage sailed does not get applied to its resume. Say so
        # loudly: these bytes are history, not a recipe that may be launched again.
        log(
            f"charter: WARNING: {rid[:12]} is already in the ledger; resuming it with its original "
            "settings. The new-launch S5 policy gate is not re-run (a new run with this spec would be refused)."
        )
    else:
        from nothingup.viable import liberty_machine

        # The full gate, not just the quote's `charter` policy: queue-edge checks alone could be
        # bypassed by anything calling sail directly. The store must answer; gate() records the
        # decision there and raises if it cannot.
        liberty_machine.gate(spec, known_run=False, where="charter")
    if (existing or {}).get("status") == "finished":
        log(f"charter: {rid[:12]} has finished; nothing to sail")
        return {"run_id": rid, "status": "finished"}
    if isinstance(vast, _Ceilings):
        raise NoKey("a charter needs a Vast.ai key to hire (VAST_API_KEY or data/secrets/vast-api-key)")
    if not q0["quotes"]:
        raise NoOffer(f"no offer keeps the terms for {gpu or ', '.join(t['gpus'])}")
    q = rehearse(spec, q0["prep"], p, q0["quotes"], rec, log, lists=resolver is None)  # before anything is hired (14 November)
    gate(spec, q)
    if resolver is None:  # S5 policy `hf_cargo` (1 December): Vast voyages pull shards from HF, never over home uplink
        from nothingup.viable import liberty_machine

        liberty_machine.gate_one("hf_cargo", {**spec, "charter": {**(spec.get("charter") or {}), "run_id": rid}}, where="charter")
    if shard_bucket.used_for(rid):  # the box will pull the shards: they must be in the bucket, readable by its token
        v_uri = shard_bucket.voyage_uri(rid)
        if shard_bucket.needs_box_token(v_uri) and not shard_bucket.box_token(v_uri):
            where = "data/secrets/azure-box-sas-url" if v_uri.startswith("az://") else "data/secrets/hf-box-token"
            raise RehearsalFailed(f"no box key for the shard store {v_uri}: put a read-only one in {where}")
        bad = shard_bucket.problems(rid, paths.data_dir(), bucket_files(spec, q0["prep"]),
                                    shard_bucket.open_store(v_uri, token=shard_bucket.box_token(v_uri)))  # fmt: skip
        if bad:
            raise RehearsalFailed("; ".join(bad))
        log(f"charter: the shards are in {shard_bucket.voyage_uri(rid)}; the box will pull them")
    if resolver is None:  # the cargo packed while nothing is hired (21 November); a test's resolver has no library to pack
        aboard_pre = data_cargo(spec, q0["prep"], rid, rec)
        if aboard_pre:
            packed(paths.data_dir(), aboard_pre, log)
    if os.environ.get("NOTHINGUP_SKIP_STORE_PREFLIGHT") != "1":
        store_preflight.require(log)  # a store that refuses the box's credentials refuses the voyage before a hire
        if store_preflight.configured():
            store_preflight.require_voyage_assets(spec, log=log)
    commit = train.git_commit()
    avoid = set(q0.get("avoid") or ())
    never_boarded, gone, preemptions, api_faults = 0, 0, 0, 0
    preempt_times: dict[int, float] = {}
    rate = class_failure_rate(gpu or q.get("gpu"))
    rehires = rehires_for(rate)
    if rate is not None and rate >= HEDGE_RATE:
        log(f"charter: {gpu or q.get('gpu')} fit-outs fail {rate:.0%} of the time: up to {rehires} more hires, two at once where a seat allows")
    with s2.berth(t["max_instances"], rid):
        warm = None
        with contextlib.suppress(Exception):  # a box kept warm, when one fits: never worth the voyage if it cannot be read
            warm = _warm_for(vast, q0["quotes"], q, spec, rid, log)
        if warm:
            q = warm.pop("_quote")
        while True:
            if warm:
                log(f"charter: {q['gpu']} instance {warm['instance']}, kept warm, at ${q['dph']:.3f}/h, about {q['hours']:.1f} h")
            else:
                log(f"charter: {q['gpu']} offer {q['offer_id']} at ${q['dph']:.3f}/h, about {q['hours']:.1f} h, ${q['cost']:.2f} ({q['speed']}); "
                    f"{expected_words(q)}")
            rival = None
            if rate is not None and rate >= HEDGE_RATE and not warm:
                with contextlib.suppress(Exception):  # the market quotes a class's cheapest offer: ask it for the next, elsewhere
                    others = _priced(vast, spec, q0["prep"], p, t, gpu or q.get("gpu"),
                                     avoid | avoid_keys(q.get("offer_id"), q.get("machine_id"), prov(q)))  # fmt: skip
                    rival = hedge_rival(others, q, rate, t, len(s3.out_now()))
            require_cap(rid)
            try:
                hire, status, ended, counts, failure = _sail_one(spec, q0["prep"], q, p, t, rid, commit, rec, client_for(q),
                                                                  box_factory, log, sleep, poll_s, rival=rival, warm=warm,
                                                                  refuse_slow=never_boarded < rehires)  # fmt: skip
                warm = None  # a box that failed is not taken again: the next try hires
            except OfferGone as e:
                # nothing was hired: another renter took the offer between the market's reading and the hire
                gone, last = gone + 1, e
                log(f"charter: offer {q['offer_id']} was taken before it could be hired ({gone} of {OFFERS_GONE + 1}); nothing is hired")
                if gone > OFFERS_GONE:
                    raise
                avoid |= avoid_keys(q.get("offer_id"), None, prov(q))
                why = "the last offer was taken"
            except RefusedHire as e:
                # refused, though an instance was made (and released): the host, as with a box that never boarded
                never_boarded, last = never_boarded + 1, e
                log(f"charter: {e}")
                if never_boarded > rehires:
                    raise
                avoid |= avoid_keys(q.get("offer_id"), q.get("machine_id"), prov(q))
                why = f"the last host refused the hire ({never_boarded} of {rehires + 1})"
            else:
                if failure is None:
                    break
                if isinstance(failure, Preempted):
                    preemptions, last = preemptions + 1, failure
                    if preemptions > preemption.MAX_PREEMPTIONS:
                        raise failure
                    oid = failure.offer_id or q.get("offer_id")
                    if getattr(failure, "penalize_host", False):  # a box that failed on its own is set aside, not just re-hired
                        avoid |= avoid_keys(oid, getattr(failure, "machine_id", None) or q.get("machine_id"), prov(q))
                    now_ts = time.time()
                    if oid is not None:
                        prev_ts = preempt_times.get(int(oid))
                        if prev_ts is not None and (now_ts - prev_ts) <= preemption.DOUBLE_PREEMPT_WINDOW_S:
                            avoid |= avoid_keys(oid, None, prov(q))
                        preempt_times[int(oid)] = now_ts
                    # Re-plan remaining steps/hours from latest cloud/local checkpoint before hiring replacement
                    with contextlib.suppress(Exception):
                        p = plan(spec, q0["prep"])
                    why = f"spot box was preempted ({preemptions} of {preemption.MAX_PREEMPTIONS})"
                elif getattr(failure, "api_fault", False):
                    # Vast.ai's API did not answer while the box came up: the host was not seen to fail, so it is not set
                    # aside and no rehire is spent; a few of these in a row is an outage, which ends the voyage
                    api_faults, last = api_faults + 1, failure
                    if api_faults > API_FAULT_RETRIES:
                        raise failure
                    why = f"Vast's API did not answer while the last box came up ({api_faults} of {API_FAULT_RETRIES})"
                else:
                    never_boarded, last = never_boarded + 1, failure
                    if never_boarded > rehires:
                        raise failure
                    # the host, not only the offer: the box that was kept, which a hedge may have swapped
                    avoid |= getattr(failure, "avoid", None) or avoid_keys(q.get("offer_id"), q.get("machine_id"), prov(q))
                    if rival:
                        avoid |= avoid_keys(rival.get("offer_id"), rival.get("machine_id"), prov(rival))
                    why = (f"the last box was a slow host ({never_boarded} of {rehires + 1})" if isinstance(failure, SlowHost)
                           else f"the line to the last box was slow ({never_boarded} of {rehires + 1}; its host is not set aside)"
                           if isinstance(failure, SlowLine)
                           else f"the last box's card was not free ({never_boarded} of {rehires + 1})" if isinstance(failure, CardBusy)
                           else f"the last box never boarded ({never_boarded} of {rehires + 1})")  # fmt: skip
            # the market read again without what failed, and the new quote gated as the first was
            # never a smaller card than the rehearsal chose (19 November: it may have moved past one this shape overflows)
            qs = [x for x in _priced(vast, spec, q0["prep"], p, t, gpu, avoid)
                  if vram_of(x) >= vram_of(q)]  # fmt: skip
            if not qs:
                log(f"charter: no other offer keeps the terms; giving up: {why}")
                raise last
            q = qs[0]
            log(f"charter: hiring again on another offer: {why}")
            gate(spec, q)
    ckpt_home.fetch_home(rid, log)  # the ship is released: what home reads comes down from the bucket, off the GPU's clock
    out = _close(rec, hire, status, ended, counts, log)
    if status == "home":
        passport_at_home(rid, q0["prep"], log)
    return out

def unfinished_why(rec, rid: str, counts: dict | None) -> str:
    """Why a voyage whose box exited cleanly is not `finished` at home: the box's ledger was never folded in (nothing
    was brought home: a ledger the box wrote elsewhere, or a pull that found none), or the folded run says otherwise.
    Until 16 December both were the same silent "came in unfinished"."""
    row = rec.get_run(rid) or {}
    if not counts:
        return "the box's ledger was not brought home (nothing was folded in), so its rows and its end are unknown"
    return f"the folded run says {row.get('status')!r} after {counts}"


class _Background:
    """A call running on a thread, whose outcome (result or exception) is read once with `result()`."""

    def __init__(self, fn, name: str):
        self._out: list = []
        self._err: list = []

        def run() -> None:
            try:
                self._out.append(fn())
            except BaseException as e:  # noqa: BLE001 - handed to whoever reads `result()`
                self._err.append(e)

        self._th = threading.Thread(target=run, daemon=True, name=name)
        self._th.start()

    def result(self):
        """Wait for the call; its result, or its exception raised here."""
        self._th.join()
        if self._err:
            raise self._err[0]
        return self._out[0] if self._out else None


def start_background(fn, name: str = "thorp-background") -> _Background:
    return _Background(fn, name)


def prov(q: dict | None) -> str:
    """The provider a quote or a hire is on (Vast, for every line from before 16 December)."""
    return str((q or {}).get("provider") or "vast")


def expected_words(q: dict) -> str:
    """What a quote costs once risk is counted, beside its sticker price, and why (the log line and `charter quote`)."""
    risk = q.get("risk")
    if not risk or q.get("expected_cost") is None:
        return "no history to price risk from"
    return (f"expected ${float(q['expected_cost']):.2f} counting a {float(risk['failure_rate']):.0%} chance its fit-out fails "
            f"(+${float(risk['failing']):.2f}" + (f", a preemption allowance +${float(risk['preempting']):.2f}" if risk.get("preempting") else "")
            + f"; {risk['host_sailed']} of {risk['host_hires']} hire(s) of this machine sailed)")


def bid_words(q: dict) -> dict:
    """`Vast.hire`'s `price` for a quote read from the interruptible market (the term `offer_type: bid`, 27 November);
    nothing for an on-demand quote, so every hire before this date, and every fake market, is called as it was."""
    return {"price": float(q["bid_price"])} if q.get("bid_price") is not None else {}


class SpendCapReached(RuntimeError):
    """The voyage has spent the cap on its launch row (`fleet.runs.spend_cap`): it hires nothing more."""


def cap_left(rid: str) -> float | None:
    """Dollars left under the launch row's spend cap, by the spend log (including accruing in-flight hires);
    None for a voyage with no cap. A store that cannot be read raises: a cap that cannot be checked is not kept."""
    row = store.one("select spend_cap from fleet.runs where run_id = :r", r=rid)
    cap = (row or {}).get("spend_cap")
    if cap is None:
        return None
    rows = s3.log()
    released = sum(float(r.get("cost") or 0.0) for r in rows if r.get("run_id") == rid and r.get("event") == "released")
    now = time.time()
    in_flight = sum(s3.cost_of(h, now) for h in s3.out_now(rows, warm=True) if h.get("run_id") == rid)
    return float(cap) - released - in_flight


def require_cap(rid: str) -> None:
    """Refuse a hire once the cap is spent (until 20 December the cap was stored, and nothing read it)."""
    left = cap_left(rid)
    if left is not None and left <= 0:
        raise SpendCapReached(f"{rid[:12]} has spent its cap (${-left:.2f} over): nothing more is hired for it")


def _record_refused(e: HireRefused, q: dict, rid: str, spec: dict, p: dict, commit: str, log) -> None:
    """A refused hire that made an instance, put on the spend log as a hire that died in `provision`: its cost is counted,
    and `avoided_now` sets its offer and machine aside for the next `sail` too. One not yet released keeps an open hire, so
    the audit finds it. Never raises: the refusal is the failure to tell."""
    try:
        hire = s3.record("hired", instance=e.instance, run_id=rid, name=spec.get("name"), gpu=q["gpu"], dph=q["dph"],
                         preset=(spec.get("model") or {}).get("preset"), start_step=p["start"], offer=q["offer_id"],
                         machine_id=q.get("machine_id"), storage_dph=q.get("storage_dph"), started=e.asked, quote=q["cost"],
                         quote_hours=q["hours"], commit=commit, offer_type=q.get("offer_type") or "on-demand", provider=prov(q))  # fmt: skip
        if e.released:
            ended = time.time()
            s3.record("released", instance=e.instance, run_id=rid, gpu=q["gpu"], dph=q["dph"], started=e.asked, ended=ended,
                      cost=s3.cost_of(hire, ended), status="refused hire", failed_in="provision", provider=prov(q))  # fmt: skip
    except Exception as err:  # noqa: BLE001
        log(f"charter: the refused hire of instance {e.instance} could not be recorded ({err!r})")


def _hire_rival(vast, rival: dict, image: str, t: dict, rid: str, spec: dict, p: dict, commit: str, key, log) -> dict | None:
    """The hedge's second hire, on the record as the first is; None when it could not be hired (nothing is spent)."""
    try:
        instance = vast.hire(rival["offer_id"], image, effective_disk_gb(t, spec), LABEL + rid, **bid_words(rival))
    except VastError as e:
        if isinstance(e, HireRefused):
            _record_refused(e, rival, rid, spec, p, commit, log)
        log(f"charter: the hedge's second offer {rival['offer_id']} could not be hired ({e}); one box it is")
        return None
    # 18 November (the audit): the rival is hired before anything is on record, and the caller only learns of it from
    # this function's return, so a record that cannot be written used to raise with a second box out that nothing
    # held and nothing released. Whatever fails from here, the instance is released before the failure goes on
    # (and, once its hire is in the spend log, its release is logged too, so the week's spend stops counting it).
    hire = None
    try:
        s2.note(rid, event="hired", instance=instance, gpu=rival["gpu"], dph=rival["dph"], hedge=True)
        started = time.time()
        hire = s3.record("hired", instance=instance, run_id=rid, name=spec.get("name"), gpu=rival["gpu"], dph=rival["dph"],
                         preset=spec["model"]["preset"], start_step=p["start"], offer=rival["offer_id"],
                         machine_id=rival.get("machine_id"), storage_dph=rival.get("storage_dph"), started=started,
                         quote=rival["cost"], quote_hours=rival["hours"], commit=commit, setup_assumed_h=rival.get("setup_hours"),
                         offer_type=rival.get("offer_type") or "on-demand", provider=prov(rival), hedge=True)  # fmt: skip
        _PHASES[int(instance)] = Phases(started)
        if key:
            with contextlib.suppress(Exception):
                vast.attach_ssh(instance, key)
        log(f"charter: hedge: offer {rival['offer_id']} hired too, as instance {instance}; the first box running is kept")
    except BaseException as e:  # a Recalled too: it is a BaseException on purpose
        try:
            vast.release(instance)
            log(f"charter: the hedge's second box {instance} could not be recorded ({e!r}); it is released")
            if hire is not None:
                s3.record("released", instance=instance, run_id=rid, gpu=rival["gpu"], dph=rival["dph"], started=hire["started"],
                          ended=time.time(), cost=s3.cost_of(hire), status="hedge record failed")  # fmt: skip
        except Exception as e2:  # noqa: BLE001 - the original failure is the one to raise; this one is told
            log(f"charter: RELEASE FAILED for the hedge's instance {instance} ({e2!r}): thorp charter audit --release-orphans")
        raise
    return {**hire, "_quote": rival}


CARGO_MARGIN = 1.5  # the fit-out may run this many times the cargo's time at the line check's speed, plus CARGO_SLACK_S
CARGO_SLACK_S = 600.0


def _wire_mb(root, rels: list[str]) -> float:
    """The megabytes the data cargo puts on the wire: its packed zstd file when one is waiting (`pack_cargo`), else
    the raw files (an over-estimate, so the allowance errs long)."""
    with contextlib.suppress(Exception):
        mine = cargo_dir() / f"{cargo_key(root, rels)}.tar.zst"  # this voyage's own pack, as `packed` names it
        if mine.exists():
            return mine.stat().st_size / 1e6
    return _size(root, rels) / 1e6


def _allow_for_cargo(box, mb: float, line_mb_s: float | None, log) -> None:
    """The fit-out's deadline lengthened to fit `mb` at the speed the line check measured (26 November: a box on a
    line shared with the shard push read 1.0 MB/s, so its 650 MB of code and data needed ~11 minutes of a fixed
    30-minute fit-out; a slower line that passes the floor would run out the clock on a healthy box). Never shortens it."""
    with contextlib.suppress(Exception):
        if not line_mb_s or box.deadline is None or mb <= 0:
            return
        need = time.time() + mb / max(float(line_mb_s), 1e-3) * CARGO_MARGIN + CARGO_SLACK_S
        if need > box.deadline:
            log(f"charter: {mb:,.0f} MB at {line_mb_s:.1f} MB/s: the fit-out may run to {(need - time.time()) / 60:.0f} min")
            box.deadline = need


from nothingup.viable.s5_policy.charter import BOX_ENV_KEYS  # noqa: E402  (S5 owns what a `box_env` term may set)


def _spec_owned_box_env_keys(spec: dict | None) -> set[str]:
    """Return `BOX_ENV_KEYS` explicitly declared under `spec['execution']` so fleet defaults defer to them."""
    if not isinstance(spec, dict):
        return set()
    ex = spec.get("execution")
    if hasattr(ex, "to_raw_dict"):
        ex = ex.to_raw_dict()
    if not isinstance(ex, dict):
        return set()
    owned: set[str] = set()
    compile_mode = ex.get("compile_mode")
    if isinstance(compile_mode, str) and compile_mode.strip():
        owned.add("NOTHINGUP_TORCH_COMPILE_MODE")
    grad_overlap = ex.get("grad_overlap")
    if grad_overlap in ("on", "off"):
        owned.add("NOTHINGUP_GRAD_OVERLAP")
        if grad_overlap == "off":
            owned.add("NOTHINGUP_COMPILE_BLOCKS")
    if ex.get("grad_comm_dtype") in ("bf16", "fp32"):
        owned.add("NOTHINGUP_GRAD_DTYPE")
    if ex.get("dist_strategy") in ("ddp", "zero1"):
        owned.add("NOTHINGUP_DIST_STRATEGY")
    if ex.get("sync_every") is not None:
        owned.add("NOTHINGUP_SYNC_EVERY")
    if ex.get("ema_device") in ("cpu", "gpu"):
        owned.add("NOTHINGUP_EMA_CPU")
    return owned


def _carry_box_env(box, t: dict, log, spec: dict | None = None) -> None:
    """S5's `box_env` term onto the box's settings, for the keys BOX_ENV_KEYS allows (26 November); others are named
    and left off. Keys explicitly declared in `spec['execution']` defer to the spec. Never raises."""
    want = t.get("box_env") or {}
    if not isinstance(want, dict) or not isinstance(getattr(box, "env", None), dict):
        return
    owned = _spec_owned_box_env_keys(spec)
    kept = {k: str(v) for k, v in want.items() if k in BOX_ENV_KEYS and k not in owned}
    deferred = sorted(k for k in want if k in BOX_ENV_KEYS and k in owned)
    box.env.update(kept)
    left = sorted(set(want) - BOX_ENV_KEYS)
    if kept or left or deferred:
        log(
            f"charter: box settings from the terms: {kept or 'none'}"
            + (f"; deferred to spec.execution: {deferred}" if deferred else "")
            + (f"; not allowed, left off: {left}" if left else "")
        )


def _carry_compile_cache(box, spec: dict, q: dict, log) -> None:
    """The compile cache this class and shape brought home last (thorp/compile_cache.py) aboard, and its path named in
    the box's NOTHINGUP_COMPILE_CACHE either way (the voyage saves its own there for the next hire). Never raises."""
    from nothingup.kernel import compile_cache

    try:
        k = compile_cache.key(spec, q["gpu"])
        rel = compile_cache.rel(k)
        if compile_cache.home_blob(k).exists() and hasattr(box, "put"):
            box.put(paths.data_dir(), [rel], "data")
            log(f"charter: compile cache {k} aboard ({compile_cache.home_blob(k).stat().st_size / 1e6:.1f} MB)")
        if isinstance(getattr(box, "env", None), dict):
            box.env["NOTHINGUP_COMPILE_CACHE"] = f"data/{rel}"
    except Exception as e:  # noqa: BLE001 - a compile from nothing, as every hire before 26 November
        log(f"charter: no compile cache carried ({e.__class__.__name__}: {e})")


@dataclass
class CharterQuote:
    """Typed domain view of a priced GPU offer quote."""

    offer_id: Any
    gpu: str
    dph: float
    hours: float
    cost: float
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, q: dict[str, Any]) -> CharterQuote:
        return cls(
            offer_id=q.get("offer_id"),
            gpu=str(q.get("gpu") or ""),
            dph=float(q.get("dph") or 0.0),
            hours=float(q.get("hours") or 0.0),
            cost=float(q.get("cost") or 0.0),
            raw=q,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.raw


@dataclass
class VoyagePosition:
    """Typed domain context for the voyage currently being sailed."""

    run_id: str
    spec: dict[str, Any]
    prep: Any
    plan: dict[str, Any]
    commit: str
    rec: Ledger | None

    @property
    def start_step(self) -> int:
        return int(self.plan.get("start") or 0)


@dataclass
class CharterTerms:
    """Typed domain view of S5 charter terms governing a hire."""

    image: str
    overrun: float
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, t: dict[str, Any]) -> CharterTerms:
        return cls(
            image=str(t.get("image") or ""),
            overrun=float(t.get("overrun") or 1.0),
            raw=t,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.raw


@dataclass
class SailOutcome:
    """Result of one hired voyage attempt; unpacks cleanly as `(hire, status, ended, counts, failure)`."""

    hire: dict[str, Any]
    status: str
    ended: float
    counts: dict[str, Any]
    failure: NeverBoarded | None = None

    def as_tuple(self) -> tuple[dict[str, Any], str, float, dict[str, Any], NeverBoarded | None]:
        return (self.hire, self.status, self.ended, self.counts, self.failure)

    def __iter__(self) -> Iterator[Any]:
        yield from self.as_tuple()

    def __len__(self) -> int:
        return 5

    def __getitem__(self, idx: int) -> Any:
        return self.as_tuple()[idx]


def attach_and_race_rival(
    vast: Any,
    primary_instance: int,
    hire: dict[str, Any],
    quote: CharterQuote,
    position: VoyagePosition,
    terms: CharterTerms,
    *,
    image: str,
    provision_s: float,
    key: Any,
    rival: dict[str, Any] | None,
    warm: dict[str, Any] | None,
    sleep: Any,
    log: Any,
) -> tuple[int, dict[str, Any], CharterQuote, dict[str, Any], dict[str, Any] | None]:
    """Attach SSH, optionally hire a hedge rival, and race for the first running instance."""
    q = quote.to_dict()
    t = terms.to_dict()
    rid = position.run_id
    spec = position.spec
    p = position.plan
    commit = position.commit
    rec = position.rec

    if key and not warm:
        vast.attach_ssh(primary_instance, key)
    rival_hire = None
    if rival and not warm:
        rival_hire = _hire_rival(vast, rival, image, t, rid, spec, p, commit, key, log)
    try:
        if warm:
            inst = warm["inst"]
            return primary_instance, hire, quote, inst, rival_hire
        if rival_hire:
            up, inst = first_running(vast, [primary_instance, rival_hire["instance"]], timeout=provision_s, sleep=sleep)
            loser = rival_hire if up == primary_instance else hire
            if up != primary_instance:
                q = rival_hire.pop("_quote")
                quote = CharterQuote.from_dict(q)
                hire = {k: v for k, v in rival_hire.items() if k != "_quote"}
                primary_instance = up
            log(f"charter: hedge: instance {primary_instance} came up first; releasing {loser['instance']}")
            _release(vast, {k: v for k, v in loser.items() if k != "_quote"}, "hedged: the other box came up first", rec, log)
            return primary_instance, hire, quote, inst, None
        inst = vast.wait_running(primary_instance, timeout=provision_s, sleep=sleep)
        return primary_instance, hire, quote, inst, None
    except VastError as e:
        if isinstance(e, VastUnreachable):
            nb = NeverBoarded(str(e) if API_FAULT in str(e) else f"{API_FAULT}: {e}")
            nb.api_fault = True
        else:
            nb = NeverBoarded(f"the host cannot pull its image: {e}" if isinstance(e, HostCannotRun) else str(e))
            nb.avoid = avoid_keys(q.get("offer_id"), q.get("machine_id"), prov(q))
        raise nb from e


def provision_or_board_box(
    position: VoyagePosition,
    quote: CharterQuote,
    terms: CharterTerms,
    *,
    vast: Any,
    box_factory: Any,
    log: Any,
    sleep: Any,
    rival: dict[str, Any] | None = None,
    warm: dict[str, Any] | None = None,
    refuse_slow: bool = True,
    state: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any], CharterQuote, Any, dict[str, Any] | None]:
    """Stage 1: hire (or take warm) instance, record hire, race rival, board SSH, fit out cargo, and launch."""
    spec, prep, p, rid, commit, rec = (
        position.spec, position.prep, position.plan, position.run_id, position.commit, position.rec,
    )
    q, t = quote.to_dict(), terms.to_dict()
    ctx = state if state is not None else {}
    image, why_image = box_image(t)
    provision_s = PROVISION_PREBUILT_S if image != t["image"] else PROVISION_S
    if warm:
        instance = int(warm["instance"])
    else:
        log(f"charter: image {image} ({why_image})")
        try:
            if q.get("bid_price") is not None:
                log(f"charter: an interruptible bid of ${float(q['bid_price']):.3f}/h (the offer's minimum ${float(q.get('min_bid') or 0):.3f}/h): "
                    "the box is taken back if the market bids more, and the voyage is hired again from its last checkpoint")  # fmt: skip
            instance = vast.hire(q["offer_id"], image, effective_disk_gb(t, spec), LABEL + rid, **bid_words(q))
        except VastError as e:
            if offer_gone(e):
                raise OfferGone(str(e)) from e
            if isinstance(e, HireRefused):
                _record_refused(e, q, rid, spec, p, commit, log)
                raise RefusedHire(str(e)) from e
            raise

    s2.note(rid, event="hired", instance=instance, gpu=q["gpu"], dph=q["dph"], **({"warm": True} if warm else {}))
    hire: dict[str, Any] = {
        "instance": instance, "run_id": rid, "name": spec.get("name"), "gpu": q["gpu"], "dph": q["dph"],
        "started": float(warm["started"]) if warm else time.time(), "preset": spec["model"]["preset"],
        "start_step": p["start"], "provider": prov(q),
    }
    ctx.update(instance=instance, hire=hire, quote=quote, box=None, rival_hire=None)
    update_at_sea_phase(
        rid,
        "hiring",
        f"Provisioning {q['gpu']} (${q['dph']:.3f}/h, instance {instance})",
        instance_id=instance,
        gpu=q["gpu"],
        dph=q["dph"],
    )
    src = warm or q
    # Serialize budget/instance checks + hire insert via S3's Postgres advisory lock when available.
    with contextlib.ExitStack() as lock_stack:
        with contextlib.suppress(store.StoreDown, ModuleNotFoundError):
            if store.available():
                sess = lock_stack.enter_context(store.session())
                s3.hire_lock(sess)
                require_cap(rid)
        hire = s3.record("hired", **{k: v for k, v in hire.items() if k != "started"},
                         offer=src.get("offer") if warm else q["offer_id"], machine_id=src.get("machine_id"),
                         storage_dph=src.get("storage_dph"), started=hire["started"], quote=q["cost"],
                         quote_hours=q["hours"], commit=commit, setup_assumed_h=q.get("setup_hours"),
                         offer_type=q.get("offer_type") or "on-demand", expected_cost=q.get("expected_cost"),
                         **({"from_warm": warm.get("from_run")} if warm else {}))  # fmt: skip
    ctx["hire"] = hire
    _PHASES[int(instance)] = Phases(hire["started"])
    key = _public_key(t)
    instance, hire, quote, inst, rival_hire = attach_and_race_rival(
        vast, instance, hire, quote, position, terms,
        image=image, provision_s=provision_s, key=key, rival=rival, warm=warm, sleep=sleep, log=log,
    )
    ctx.update(instance=instance, hire=hire, quote=quote, rival_hire=rival_hire)
    q = quote.to_dict()
    actual = float(inst.get("dph_total") or 0.0)
    if actual > 0 and abs(actual - float(hire.get("dph") or 0.0)) > 1e-9:
        s3.reprice(instance, actual)
        hire["dph"] = actual
    box = (box_factory or (lambda i: Box(i["ssh_host"], i["ssh_port"])))(inst)
    ctx["box"] = box
    if t.get("ssh_multiplex") and hasattr(box, "enable_multiplex"):
        box.enable_multiplex()
        log("charter: one shared ssh connection per box (S5 `ssh_multiplex`)")
    try:
        box.log = log
        limit = fitout_limit()
        box.deadline = time.time() + limit if limit else None
    except Exception:
        pass
    log(f"charter: instance {instance} is up ({inst.get('ssh_host')}:{inst.get('ssh_port')}); waiting for its ssh")
    _phase(instance, "ssh")
    update_at_sea_phase(
        rid, "ssh", f"Waiting for SSH on {q['gpu']} (instance {instance})",
        instance_id=instance, gpu=q["gpu"], dph=hire["dph"],
    )
    tries = box.wait_ssh(timeout_s=BOARD_SSH_S, sleep=sleep, refresh=lambda: vast.show(instance),
                         on_denied=(lambda: vast.attach_ssh(instance, key)) if key else None)  # fmt: skip
    log(f"charter: ssh answered (try {tries}); fitting out")
    _phase(instance, "code")
    update_at_sea_phase(
        rid, "sync_code", "Bootstrapping box & syncing code",
        instance_id=instance, gpu=q["gpu"], dph=hire["dph"],
    )
    if warm and warm.get("from_run") and hasattr(box, "sh"):
        prev = shlex.quote(str(warm["from_run"]))
        box.sh(f"cd {REMOTE} && rm -rf data/checkpoints/{prev} data/charter/{prev}.*", check=False, timeout=300, quiet=True)
    with contextlib.suppress(Exception):
        box.groups = groups_for(spec)
    box.bootstrap()
    _phase(instance, "check")
    sea_trial.card_check(box, spec, log)
    st = stage(rid, spec=spec)
    with _uplink_lock(log):
        with contextlib.suppress(Exception):
            limit = fitout_limit()
            box.deadline = time.time() + limit if limit else None
        line_mb_s = box.line_check()
        code = code_carried(spec)
        _allow_for_cargo(box, _size(paths.ROOT, code) / 1e6, line_mb_s, log)
        _phase(instance, "code", _size(paths.ROOT, code) / 1e6)
        box.put_tar(paths.ROOT, code)
        (st / f"{rid}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
        (st / f"{rid}.json").write_text(json.dumps(spec, sort_keys=False, ensure_ascii=False, indent=2) + "\n")
        (st / f"{rid}.papers.json").write_text(json.dumps(store.papers_for_box(), ensure_ascii=False, indent=1))
        receipt.write_file_fingerprint(st / f"{rid}.yaml")
        box.put(st, [f"{rid}.yaml", f"{rid}.yaml.sha256", f"{rid}.json", f"{rid}.papers.json"], "data/charter")
        _carry_compile_cache(box, spec, q, log)
        _carry_box_env(box, t, log, spec=spec)
        if q.get("offer_type") == "bid" and isinstance(getattr(box, "env", None), dict):
            box.env.setdefault("NOTHINGUP_CHECKPOINT_EVERY_MIN", str(BID_CHECKPOINT_MIN))

    def put_cargo(max_mb: float | None = None) -> bool:
        with _uplink_lock(log):
            with contextlib.suppress(Exception):
                limit = fitout_limit()
                box.deadline = time.time() + limit if limit else None
            aboard = data_cargo(spec, prep, rid, rec)
            wire = _wire_mb(paths.data_dir(), aboard)
            if max_mb is not None and wire > max_mb:
                log(f"charter: the cargo is {wire:,.0f} MB on the wire, over the {max_mb:,.0f} MB sent beside the checks: it goes after the pass trial")
                return False
            _allow_for_cargo(box, wire, line_mb_s, log)
            _phase(instance, "data", _size(paths.data_dir(), aboard) / 1e6)
            box.put_tar(paths.data_dir(), aboard, "data", codec="zstd")
            _phase(instance, "board")
            s2.papers(st / "ledger.sqlite", spec, rid, rec)
            box.put(st, sorted(f.name for f in st.glob("*.sqlite") if f.name != "ledger.sqlite"), "data")
            box.put(st, ["ledger.sqlite"])
            with contextlib.suppress(OSError):
                shutil.rmtree(st)
        return True

    _phase(instance, "env")
    update_at_sea_phase(
        rid, "sync_env", "Checking baked CUDA venv / syncing dependencies",
        instance_id=instance, gpu=q["gpu"], dph=hire["dph"],
    )
    try:
        box.sync_env(
            on_progress=lambda d: update_at_sea_phase(
                rid, "sync_env", d, instance_id=instance, gpu=q["gpu"], dph=hire["dph"]
            )
        )
    except TypeError:
        box.sync_env()
    cards = sea_trial.cards_of(spec)
    if cards > 1:
        mg = sea_trial.multi_gpu_check(box, cards, log)
        if mg.get("env") and hasattr(box, "env") and isinstance(box.env, dict):
            box.env.update(mg["env"])
    cargo = None
    if t.get("overlap_cargo"):
        cargo = start_background(lambda: put_cargo(float(t.get("overlap_cargo_max_mb") or 400)), "thorp-cargo")
    sea_trial.node_check(box, rid, spec, log)
    _phase(instance, "trial")
    update_at_sea_phase(
        rid, "kernel_check", "Verifying CUDA / Triton / fla-core kernels",
        instance_id=instance, gpu=q["gpu"], dph=hire["dph"],
    )
    sea_trial.kernel_check(box, rid, spec, log)
    cargo_sent = cargo.result() if cargo is not None else False
    update_at_sea_phase(
        rid, "pass_trial", "Running eager VRAM sizing pass trial",
        instance_id=instance, gpu=q["gpu"], dph=hire["dph"],
    )
    micro = sea_trial.box_trial(box, rid, spec, q, rec, hire=hire, refuse_slow=refuse_slow, log=log)
    if not cargo_sent:
        put_cargo()
    ms_cfg = str((spec.get("data") or {}).get("megashards") or "")
    uses_rolling = uses_cloud_megashards_only(spec) or bool(
        ms_cfg
        and (
            ms_cfg.startswith(("hf://", "az://", "s3://", "file://"))
            or os.environ.get("NOTHINGUP_SHARD_STORE")
        )
    )
    if shard_bucket.used_for(rid) and not uses_rolling:
        _phase(instance, "shards")
        box.pull_shards(rid, shard_bucket.voyage_uri(rid), shard_bucket.box_token(shard_bucket.voyage_uri(rid)))
    try:
        written_env = box_mod.write_box_store_env(box, rid)
        if written_env:
            log(f"charter: wrote scoped store credentials to {written_env}")
    except Exception as e:  # noqa: BLE001
        log(f"charter: WARNING write_box_store_env failed: {e!r}")
    if os.environ.get("NOTHINGUP_OBJECT_STORE"):
        sea_trial.store_check(box, rid, log)
    box.launch(rid, **({"num_gpus": cards} if cards > 1 else {}), **({"micro_batch": micro} if micro else {}))
    with contextlib.suppress(Exception):
        box.deadline = None
    _phase(instance, "train")
    update_at_sea_phase(
        rid, "training",
        f"Launched on {q['gpu']} (micro_batch={micro or (spec.get('optim') or {}).get('micro_batch') or 'auto'})",
        instance_id=instance, gpu=q["gpu"], dph=hire["dph"],
    )
    log(f"charter: {spec.get('name')} is at sea on instance {instance}")
    return instance, hire, quote, box, rival_hire


def monitor_voyage(
    box: Any,
    instance: int,
    hire: dict[str, Any],
    position: VoyagePosition,
    quote: CharterQuote,
    terms: CharterTerms,
    *,
    vast: Any,
    log: Any,
    sleep: Any,
    poll_s: float,
    refuse_slow: bool = True,
) -> tuple[str, dict[str, Any], str | None]:
    """Stage 3: watch the running voyage until finish/failure/preemption and pull checkpoints & ledger home."""
    spec, p, rid, commit, rec = position.spec, position.plan, position.run_id, position.commit, position.rec
    q, t = quote.to_dict(), terms.to_dict()
    deadline = time.time() + max(q["hours"] * float(t["overrun"]) * 3600, 3600.0)
    left = None
    with contextlib.suppress(Exception):
        left = cap_left(rid)
    latest = None if left is None else float(hire["started"]) + max(0.0, left) / max(float(hire["dph"]), 1e-6) * 3600
    if latest is not None:
        deadline = min(deadline, latest)
    with contextlib.suppress(Exception):
        s3.record("at sea", instance=instance, run_id=rid, deadline=deadline)
    trial = sea_trial.Trial(spec, q, p, t, rec, hire, refuse_slow=refuse_slow, log=log)
    trial.latest = latest

    def home_check(folded: dict) -> list[str]:
        return box_watch.receipt_at_home(rec, spec, rid, folded, log)

    status, counts = _watch(
        box, rid, p["start"], rec, hire, commit, deadline, log, sleep, poll_s, home_check=home_check,
        trial=trial, vast=vast, offer_type=str(q.get("offer_type") or "on-demand"),
        batch_tokens=int((spec.get("optim") or {}).get("batch_tokens") or 0) or None,
    )
    if status.startswith(("preempted", "host lost")):
        cls = preemption.HostLost if status.startswith("host lost") else Preempted
        raise cls(status, offer_id=q.get("offer_id"), machine_id=q.get("machine_id"))
    if status == "slow host":
        raise SlowHost(f"its sea trial read {trial.tps:,.0f} tokens/s, under {sea_trial.slow_at():.0%} of "
                       f"{trial.best[0]:,.0f} ({trial.best[1]})")  # fmt: skip
    refused = box_watch.forward_box_alerts(box, rid, log)
    if refused and status.startswith("failed"):
        status = f"failed (refused: {refused})"[:240]
    error_tail = None
    if status.startswith("failed"):
        error_tail = capture_remote_error_tail(box, rid, fallback=status)
        update_at_sea_phase(rid, "failed", error_tail or status, instance_id=instance, gpu=q["gpu"], dph=hire["dph"])
    _phase(instance, "home")
    if not status.startswith("failed"):
        update_at_sea_phase(rid, "pulling_home", "Pulling checkpoints and ledger home", instance_id=instance, gpu=q["gpu"], dph=hire["dph"])
    counts = _last_pull(box, rid, p["start"], rec, hire, commit, log, sleep)
    _register_home(rec, rid, log)
    if status == "home" and home_check(counts):
        status = "failed (receipt mismatch)"
        rec.run({"run_id": rid, "status": "failed: receipt mismatch"})
    if status == "home" and (rec.get_run(rid) or {}).get("status") != "finished":
        log(f"charter: the run is not `finished` at home: {unfinished_why(rec, rid, counts)}")
        status = "came in unfinished"
    if status == "home":
        _drop_queued_home(hire, log)
    return status, counts, error_tail


def settle_and_release_box(
    vast: Any,
    box: Any,
    rid: str,
    hire: dict[str, Any],
    rival_hire: dict[str, Any] | None,
    terms: CharterTerms,
    rec: Ledger | None,
    *,
    status: str,
    error: str | None,
    error_tail: str | None,
    failure: NeverBoarded | None,
    log: Any,
) -> float:
    """Stage 4: clean box credentials, release any hedge rival, and keep warm or release the primary box."""
    if box is not None:
        with contextlib.suppress(Exception):
            box_mod.cleanup_box_store_env(box, rid)
    if rival_hire:
        with contextlib.suppress(Exception):
            _release(vast, {k: v for k, v in rival_hire.items() if k != "_quote"}, "hedged: released with its pair", rec, log)
    until = None
    if error is None and failure is None:
        with contextlib.suppress(Exception):
            until = keep_for(hire, status, terms.to_dict())
    if until:
        try:
            return _keep_warm(hire, status, until, rec, log)
        except Exception as e:  # noqa: BLE001
            log(f"charter: instance {hire['instance']} could not be kept warm ({e!r}); releasing it")
            hire.pop("release", None)
            ended, _ = _release(vast, hire, status, rec, log, error_tail=error_tail)
            return ended
    ended, _ = _release(vast, hire, status, rec, log, error=error, error_tail=error_tail)
    return ended


def _sail_one(spec: dict, prep, q: dict, p: dict, t: dict, rid: str, commit: str, rec: Ledger, vast, box_factory, log, sleep,
              poll_s: float, rival: dict | None = None, warm: dict | None = None,
              refuse_slow: bool = True) -> SailOutcome:  # fmt: skip
    """One hire, from hire to release; returns a `SailOutcome` (unpacks as a 5-tuple)."""
    position = VoyagePosition(run_id=rid, spec=spec, prep=prep, plan=p, commit=commit, rec=rec)
    quote_obj = CharterQuote.from_dict(q)
    terms_obj = CharterTerms.from_dict(t)
    ctx: dict[str, Any] = {"instance": None, "hire": None, "quote": quote_obj, "box": None, "rival_hire": None}
    status, counts, error, failure, error_tail = "lost", {}, None, None, None
    ended = time.time()

    with _recallable(log) as guard:
        try:
            instance, hire, quote_obj, box, rival_hire = provision_or_board_box(
                position, quote_obj, terms_obj,
                vast=vast, box_factory=box_factory, log=log, sleep=sleep,
                rival=rival, warm=warm, refuse_slow=refuse_slow, state=ctx,
            )
            status, counts, error_tail = monitor_voyage(
                box, instance, hire, position, quote_obj, terms_obj,
                vast=vast, log=log, sleep=sleep, poll_s=poll_s, refuse_slow=refuse_slow,
            )
        except (OfferGone, RefusedHire):
            raise
        except Preempted as e:
            cur_q = ctx["quote"].to_dict()
            cur_h = ctx["hire"]
            error, failure = f"preempted: {e}", e
            error_tail = capture_remote_error_tail(ctx["box"], rid, fallback=error)
            update_at_sea_phase(rid, "failed", error_tail or error, instance_id=ctx["instance"], gpu=cur_q["gpu"], dph=cur_h["dph"])
            log(f"charter: instance {ctx['instance']} was preempted by the market, releasing for re-hire: {e}")
        except SlowHost as e:
            cur_q = ctx["quote"].to_dict()
            cur_h = ctx["hire"]
            error, failure = f"slow host: {e}", e
            error_tail = capture_remote_error_tail(ctx["box"], rid, fallback=error)
            update_at_sea_phase(rid, "failed", error_tail or error, instance_id=ctx["instance"], gpu=cur_q["gpu"], dph=cur_h["dph"])
            log(f"charter: instance {ctx['instance']} is a slow host, released: {e}")
        except NeverBoarded as e:
            cur_q = ctx["quote"].to_dict()
            cur_h = ctx["hire"]
            error, failure = f"never boarded: {e}", e
            error_tail = capture_remote_error_tail(ctx["box"], rid, fallback=error)
            update_at_sea_phase(rid, "failed", error_tail or error, instance_id=ctx["instance"], gpu=cur_q["gpu"], dph=cur_h["dph"])
            log(f"charter: instance {ctx['instance']} never boarded, released: {e}")
        except Recalled as e:
            status, error = f"recalled ({e})", f"recalled ({e})"
            if ctx["instance"] is not None:
                log(f"charter: {e} while instance {ctx['instance']} is hired: releasing it (what it had pulled home is kept)")
            raise
        except Exception as e:
            if ctx["hire"] is not None:
                cur_q = ctx["quote"].to_dict()
                cur_h = ctx["hire"]
                error = f"{type(e).__name__}: {e}"
                error_tail = capture_remote_error_tail(ctx["box"], rid, fallback=error)
                update_at_sea_phase(rid, "failed", error_tail or error, instance_id=ctx["instance"], gpu=cur_q["gpu"], dph=cur_h["dph"])
                log(f"charter: {spec.get('name')} failed on instance {ctx['instance']}, releasing it: {error[-600:]}")
            raise
        finally:
            guard.closing()
            if ctx["hire"] is not None:
                ended = settle_and_release_box(
                    vast, ctx["box"], rid, ctx["hire"], ctx["rival_hire"], terms_obj, rec,
                    status=status, error=error, error_tail=error_tail, failure=failure, log=log,
                )
    return SailOutcome(hire=ctx["hire"], status=status, ended=ended, counts=counts, failure=failure)
