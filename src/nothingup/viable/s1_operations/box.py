"""Box SSH/rsync/tar transport, dependency groups, and scoped object-store credentials (`s1_operations/box.py`)."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable.s1_operations.vast import ssh_route

_SSH_USER_RE = re.compile(r"^[a-zA-Z0-9._][a-zA-Z0-9._-]{0,63}$")
_SSH_HOST_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,252}$")


def validate_ssh_user(user: str) -> str:
    """Validate an SSH username so it cannot start with `-` or inject flags/whitespace."""
    val = str(user or "").strip()
    if not _SSH_USER_RE.fullmatch(val):
        raise ValueError(f"invalid ssh_user {user!r}")
    return val


def validate_ssh_host(host: str) -> str:
    """Validate an SSH hostname or IP literal so it cannot start with `-` or inject flags/whitespace."""
    val = str(host or "").strip()
    if not _SSH_HOST_RE.fullmatch(val):
        raise ValueError(f"invalid ssh host {host!r}")
    return val

REMOTE = "/root/thorp"

# The Xid lines in the kernel log: a Vast container reads the HOST's ring buffer, with old faults and other renters' cards' in it.
# A voyage counts only the lines that are new since it launched, by the kernel's own timestamp (the count of lines is not safe: the
# ring wraps and the count falls), falling back to the count for a line with no timestamp.
_XID_LINES = "dmesg 2>/dev/null | grep -i 'NVRM: Xid'"
# "<kernel seconds of the last Xid line> <how many Xid lines there are>" now: the baseline a voyage reads past
XID_STATE_SH = _XID_LINES + r""" | awk '{ n++; if (match($0, /^\[ *[0-9.]+\]/)) t = substr($0, RSTART + 1, RLENGTH - 2) + 0 } END { printf "%.6f %d\n", t + 0, n + 0 }'"""
# the Xid lines past the baseline in $bt (seconds) and $bn (count), the last five
XID_NEW_SH = _XID_LINES + r""" | awk -v bt="${bt:-0}" -v bn="${bn:-0}" '{ n++; if (match($0, /^\[ *[0-9.]+\]/)) { if (substr($0, RSTART + 1, RLENGTH - 2) + 0 > bt + 0) print } else if (n > bn + 0) print }' | tail -5"""


_SAFE_RID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_run_id(rid: str) -> str:
    """Validate a run_id used inside remote shell paths."""
    val = str(rid or "").strip()
    if not _SAFE_RID_RE.fullmatch(val):
        raise ValueError(f"invalid run_id {rid!r}")
    return val


def launch_baseline_sh(rid: str) -> str:
    """Written at launch, before the trainer starts: the Xid baseline and the PCI ids of the box's own cards (a card that falls
    off the bus leaves `nvidia-smi`'s list, and its Xid must still be attributed to this box)."""
    qrid = shlex.quote(validate_run_id(rid))
    return (f"{XID_STATE_SH} > data/charter/{qrid}.xid.base; "
            f"(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null || true) > data/charter/{qrid}.gpu.buses; ")  # fmt: skip


def health_probe(rid: str) -> str:
    """The health round trip: `<log age s>|<util, mem MiB;...>|<Xid lines new since the launch>|<the box's cards' PCI ids;...>`.
    A box launched before the baseline existed (a rolling deploy) gets it now, so only faults from here on count."""
    qrid = shlex.quote(validate_run_id(rid))
    base, buses = f"data/charter/{qrid}.xid.base", f"data/charter/{qrid}.gpu.buses"
    return (
        f"cd {REMOTE} 2>/dev/null || true; "
        f"now=$(date +%s); m=$(stat -c %Y data/runs/{rid}.log 2>/dev/null || echo $now); echo $((now-m)); echo '|'; "
        "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\\n' ';'; echo '|'; "
        f"[ -f {base} ] || {{ {XID_STATE_SH} > {base} 2>/dev/null; }}; read bt bn < {base} 2>/dev/null; "
        f"{XID_NEW_SH}; echo '|'; "
        f"{{ [ -s {buses} ] && cat {buses} || nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null; }} | tr '\\n' ';'; true"
    )
FITOUT_MINUTES = 30.0
REFRESH_EVERY = 4
ENV_POLL_S = 15.0
ENV_STALL_S = 300.0
ENV_MAX_S = 180.0
ENV_MIN_RATE_AFTER_S = 45.0
ENV_MIN_RATE_MB_S = 5.0
BAKED_GROUPS = frozenset({"cuda", "cloud", "torch"})
BAKED_LOCK_MARKER = f"{REMOTE}/.venv/.baked-uv-lock.sha256"
TAR = ["tar", "--no-mac-metadata", "--no-xattrs"] if sys.platform == "darwin" else ["tar"]
LINE_CHECK_MB = 8
LINE_FLOOR_MB_S = 0.2


def _num(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0

BOX_STORE_SECRETS_REL = "secrets/box-object-store.env"
BOX_HF_TOKEN_REL = "secrets/hf-box-token"


def box_store_env_payload() -> str | None:
    """Return dual-store scoped credentials for a hired box (`hf://` read-only shards + `az://`/`s3://` checkpoints)."""
    lines_out: list[str] = []
    secret_file = paths.data_dir() / BOX_STORE_SECRETS_REL
    if secret_file.exists():
        txt = secret_file.read_text(encoding="utf-8").strip()
        if txt:
            lines_out.append(txt)
    if not lines_out:
        if acct := (os.environ.get("NOTHINGUP_BOX_AZURE_ACCOUNT_URL") or os.environ.get("AZURE_STORAGE_ACCOUNT_URL") or "").strip():
            lines_out.append(f"export AZURE_STORAGE_ACCOUNT_URL={shlex.quote(acct)}")
        if sas := (os.environ.get("NOTHINGUP_BOX_AZURE_SAS") or os.environ.get("AZURE_STORAGE_SAS_TOKEN") or "").strip():
            lines_out.append(f"export AZURE_STORAGE_SAS_TOKEN={shlex.quote(sas)}")
            lines_out.append(f"export NOTHINGUP_AZURE_SAS={shlex.quote(sas)}")
        if ep := (os.environ.get("NOTHINGUP_BOX_S3_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL") or "").strip():
            lines_out.append(f"export AWS_ENDPOINT_URL={shlex.quote(ep)}")
        if ak := (os.environ.get("NOTHINGUP_BOX_S3_ACCESS_KEY_ID") or "").strip():
            lines_out.append(f"export AWS_ACCESS_KEY_ID={shlex.quote(ak)}")
        if sk := (os.environ.get("NOTHINGUP_BOX_S3_SECRET_ACCESS_KEY") or "").strip():
            lines_out.append(f"export AWS_SECRET_ACCESS_KEY={shlex.quote(sk)}")
        if s3 := os.environ.get("NOTHINGUP_BOX_S3_CREDENTIALS", "").strip():
            lines_out.append(f"export NOTHINGUP_S3_CREDENTIALS={shlex.quote(s3)}")
        if store_url := os.environ.get("NOTHINGUP_OBJECT_STORE", "").strip():
            if lines_out:
                lines_out.append(f"export NOTHINGUP_OBJECT_STORE={shlex.quote(store_url)}")

    # Phase 6.3: read-only HF token for $0-egress hf:// megashard streaming
    hf_tok = (os.environ.get("NOTHINGUP_BOX_HF_TOKEN") or "").strip()
    if not hf_tok:
        hf_file = paths.data_dir() / BOX_HF_TOKEN_REL
        if hf_file.exists():
            hf_tok = hf_file.read_text(encoding="utf-8").strip()
    if hf_tok:
        lines_out.append(f"export HF_TOKEN={shlex.quote(hf_tok)}")
    if sas_url := (os.environ.get("NOTHINGUP_BOX_AZURE_SAS_URL") or "").strip():
        lines_out.append(f"export NOTHINGUP_BOX_AZURE_SAS_URL={shlex.quote(sas_url)}")
    if shard_store := os.environ.get("NOTHINGUP_SHARD_STORE", "").strip():
        lines_out.append(f"export NOTHINGUP_SHARD_STORE={shlex.quote(shard_store)}")

    return ("\n".join(lines_out) + "\n") if lines_out else None


def remote_store_env_path(rid: str) -> str:
    return f"/root/thorp/data/charter/{validate_run_id(rid)}.store.env"


def write_box_store_env(box, rid: str, payload: str | None = None) -> str | None:
    """Write scoped store credentials to `chmod 600 /root/thorp/data/charter/<rid>.store.env` via SSH stdin."""
    text = payload if payload is not None else box_store_env_payload()
    if not text:
        return None
    rpath = remote_store_env_path(rid)
    parent = str(Path(rpath).parent)
    cmd = f"mkdir -p {parent} && umask 077 && cat > {rpath} && chmod 600 {rpath}"
    if hasattr(box, "opts") and hasattr(box, "host") and hasattr(box, "user"):
        r = box.run(
            ["ssh", *box.opts, "--", f"{box.user}@{box.host}", cmd],
            input=text,
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
        if r.returncode != 0:
            raise BoxError(f"write_box_store_env failed (exit {r.returncode}): {(r.stderr or '').strip()[-400:]}")
    else:
        box.run(cmd, input=text, check=True)
    return rpath


def cleanup_box_store_env(box, rid: str) -> None:
    """Remove scoped store credentials from the box on release."""
    rpath = remote_store_env_path(rid)
    try:
        if hasattr(box, "sh"):
            box.sh(f"rm -f {rpath}", check=False, timeout=30, quiet=True)
        else:
            box.run(f"rm -f {rpath}", check=False)
    except Exception:  # noqa: BLE001
        pass


class BoxError(RuntimeError):
    """A command on the box failed; the message carries ssh's or the command's own stderr."""


class NeverBoarded(BoxError):
    """The hire never let us aboard: Vast.ai never showed it running, or its ssh never answered. Nothing of the
    voyage reached it, so it is the host that failed, and the charter may hire another (`REHIRES`).

    `api_fault` (16 December): Vast.ai's API never answered while the box came up, so no host was seen to fail: the
    charter hires again without setting the host aside or spending a rehire, and the breaker does not count it."""

    api_fault = False


class SlowHost(NeverBoarded):
    """The box boarded and trained, but its sea trial (sea_trial.Trial) read it well short of the best this shape has
    made on its class (26 November): it is the host, as with a box that never boarded, so the charter hires another.
    Since the fourth ROI pass the box trial (sea_trial.box_trial) raises it before the cargo too."""


class SlowLine(NeverBoarded):
    """The line check timed the upload to the box under the floor (Box.line_check). That is this Mac's uplink as much as
    the host's: on 26 November the shard push to Hugging Face held it at ~4 MB/s and a healthy 5090 box read under
    0.5. So the charter hires another box, as for one that never boarded, but the host is never set aside for it
    (`avoided_now` skips a slow line; Justin: "don't ban for something that's not it's fault")."""


class CardBusy(NeverBoarded):
    """The box's card was in use, missing or unseen by its driver before anything of the voyage ran
    (sea_trial.card_check, 26 November): the host's failure, so the charter hires another and avoids it."""



class RefusedHire(NeverBoarded):
    """Vast.ai refused the hire but made an instance (`vast.HireRefused`, already released): the host is set aside and
    the charter hires another. The market's cheapest offer is picked again otherwise, and refuses again."""


class OfferGone(RuntimeError):
    """Vast.ai refused the hire because the offer is no longer there: nothing was hired."""


def offer_gone(e: Exception) -> bool:
    """Whether a refused hire says the offer has gone (taken by another renter), not that the hire was wrong."""
    s = str(e).lower()
    return "no_such_ask" in s or "is not available" in s
# Failing fast (14 November, the Vast audit, docs/reports/vast-failures-audit-2026-11-14.md): of 86 hires, 31 died on the



def tar_limit() -> float:
    from nothingup.viable.s1_operations import charter

    return charter.tar_limit()


def _zstd_wire(stderr: str) -> int | None:
    from nothingup.viable.s1_operations import cargo

    return cargo._zstd_wire(stderr)


def _size(root: Path, rels: list[str]) -> int:
    from nothingup.viable.s1_operations import cargo

    return cargo._size(root, rels)


def _packed(root: Path, rels: list[str], log=print) -> Path:
    from nothingup.viable.s1_operations import cargo

    return cargo.packed(root, rels, log)


def packed(root: Path, rels: list[str], log=print) -> Path:
    return _packed(root, rels, log)


def groups_for(spec: dict) -> tuple[str, ...]:
    """The dependency groups a voyage's box syncs and runs with: `cuda` and `cloud` always
    (covering torch, liger-kernel, torchao, fla-core, and object-store streaming), plus `corpus`
    ONLY when `ifeval` runs aboard (never `tagger` / `en_core_web_sm`)."""
    out = ["cuda", "cloud"]
    ev = spec.get("eval") or {}
    eval_names = set(ev.get("evaluators") or []) | set((ev.get("light") or {}).get("evaluators") or [])
    score_aboard = spec.get("score_aboard")
    if isinstance(score_aboard, list):
        eval_names |= set(score_aboard)
    if "ifeval" in eval_names:
        out.append("corpus")
    return tuple(out)


def env_words(env: dict | None) -> str:
    """A box's own settings (NOTHINGUP_KERNELS, NOTHINGUP_COMPILE_CACHE) as the words before a command on it."""
    return "".join(f"{k}={shlex.quote(str(v))} " for k, v in sorted((env or {}).items()))


def group_flags(groups) -> str:
    return " ".join(f"--group {g}" for g in (groups or ("torch",)))


def train_command(spec_path: str, num_gpus: int = 1, remote: str = REMOTE) -> str:
    """The command that runs a voyage on a box: the baked virtualenv's `nothingup.cli train`, under `torchrun` for several
    cards. `Box.launch` runs it (with fall-backs for a box without the baked venv), and every provider's `launch_command`
    is this same one: until 16 December `compute_providers.torchrun_command` still said `thorp run --project backend`."""
    n = max(1, int(num_gpus))
    if n > 1:
        return f"{remote}/.venv/bin/torchrun --standalone --nproc_per_node={n} -m nothingup.cli train {spec_path}"
    return f"{remote}/.venv/bin/python -m nothingup.cli train {spec_path}"


def _bracketed(pattern: str) -> str:
    """`pattern` with its first letter bracketed (`charter/abc` -> `[c]harter/abc`), so a `pgrep -f` or `pkill -f` run in
    a remote shell never matches that shell's own command line."""
    return f"[{pattern[0]}]{pattern[1:]}" if pattern else pattern


class Box:
    """The hired machine, reached by ssh and rsync as root (Vast.ai's SSH)."""

    def __init__(self, host: str, port: int, key_file: str | None = None, run=subprocess.run, log=None, user: str = "root"):
        self.host = validate_ssh_host(host)
        self.port, self.run = int(port), run
        self.user = validate_ssh_user(user)
        self.log = log  # every step says when it starts and how long it took (9 November: a silent box looked stuck)
        self.deadline: float | None = None  # the end of fitting out, set by sail; no step may run past it
        self.multiplexed = False  # one shared ssh connection per box (enable_multiplex)
        self.groups: tuple[str, ...] = ("torch",)  # the dependency groups, set by sail (groups_for)
        self.env: dict[str, str] = {}  # settings of this box for the voyage (the kernel check's, the compile cache's)
        kh = paths.data_dir() / "charter" / "known_hosts"
        kh.parent.mkdir(parents=True, exist_ok=True)
        # BatchMode: never stop at a prompt (a passphrase comes from the agent or the keychain, or not at all)
        self.opts = ["-p", str(self.port), "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={kh}",
                     "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=20",
                     "-o", "BatchMode=yes"] + (["-i", key_file] if key_file else [])  # fmt: skip

    def enable_multiplex(self, persist: str = "3m") -> None:
        """Share one ssh connection per box between every command, rsync and poll (16 December, audit finding 7): each
        otherwise pays a handshake through Vast's proxy and risks a proxy hiccup being read as a missed poll. Opt-in (S5's
        `ssh_multiplex`): Vast's `ssh*.vast.ai` proxies can drop an idle connection without closing it, and a command
        sharing such a socket would hang. The guards are the existing `ServerAliveInterval=15` x 3, which makes the master
        notice a dead connection within 45 s and exit, a short `ControlPersist`, and `sh` resetting the master and trying once
        more on a connection error (exit 255)."""
        base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())  # a unix socket path is limited to ~104 bytes
        d = base / f"thorp-cm-{os.getuid()}"
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        # %C is a hash of the host, port and user: short enough for a unix socket's 104-byte path limit
        self.opts += ["-o", "ControlMaster=auto", "-o", f"ControlPath={d}/%C", "-o", f"ControlPersist={persist}"]
        self.multiplexed = True

    def _reset_master(self) -> None:
        """End this box's shared connection (and with it a socket gone stale), so the next command makes a new one."""
        with contextlib.suppress(Exception):
            self.run(["ssh", *self.opts, "-O", "exit", "--", f"{self.user}@{self.host}"], check=False, capture_output=True, text=True, timeout=15)

    def _limit(self, default: float) -> float:
        """How long one step may take: its own bound, never past the fitting-out deadline."""
        if self.deadline is None:
            return default
        left = self.deadline - time.time()
        if left <= 0:
            raise BoxError(
                f"fitting out ran past its deadline ({FITOUT_MINUTES:.0f} min, NOTHINGUP_FITOUT_MINUTES to change it): releasing the box"
            )
        return min(default, left)

    def _say(self, what: str, t0: float | None = None) -> None:
        """One line of the box's log: what it is doing, and how long that took."""
        if not self.log:
            return
        took = f" ({time.time() - t0:.1f}s)" if t0 else ""
        self.log(f"[box] {what}{took}")

    def sh(self, cmd: str, check: bool = True, timeout: float | None = 600, quiet: bool = False) -> subprocess.CompletedProcess:
        t0 = time.time()
        if quiet:  # a poll: its result is what the caller logs (12 November: the environment's progress)
            say, self.log = self.log, None
            try:
                return self.sh(cmd, check=check, timeout=timeout)
            finally:
                self.log = say
        self._say(f"ssh: {cmd[:100]}")
        limit = self._limit(timeout or 600)
        for attempt in (0, 1):
            try:
                r = self.run(["ssh", *self.opts, "--", f"{self.user}@{self.host}", cmd], check=False, capture_output=True, text=True, timeout=limit)
            except subprocess.TimeoutExpired as e:
                if self.multiplexed and attempt == 0:  # a shared connection that hangs: end it and try on a fresh one
                    self._say("ssh hung on the shared connection: resetting it and trying once more", t0)
                    self._reset_master()
                    continue
                self._say(f"ssh did not answer in {limit:.0f}s", t0)
                raise BoxError(f"ssh {self.host}:{self.port} did not answer in {limit:.0f}s (ran: {cmd[:120]})") from e
            if r.returncode == 255 and self.multiplexed and attempt == 0:  # the shared connection died under us
                self._say("ssh connection error on the shared connection: resetting it and trying once more", t0)
                self._reset_master()
                continue
            break
        self._say(f"ssh done, exit {r.returncode}", t0)
        if r.returncode != 0:
            tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[-800:]
            if tail:
                self._say(f"its words: {tail}")
        if check and r.returncode != 0:  # ssh's own words (255: it could not connect or was refused), not just a code
            raise BoxError(f"ssh {self.host}:{self.port} exit {r.returncode}: {(r.stderr or '').strip()[-600:]} (ran: {cmd[:120]})")
        return r

    def wait_ssh(self, timeout_s: float = 600, every_s: float = 15, sleep=time.sleep, on_denied=None, denied_after: int = 6,
                 refresh=None, refresh_every: int = REFRESH_EVERY) -> int:  # fmt: skip
        """Until the box answers ssh (2026-11-08: the first charter's box was "running" by Vast.ai's API but refused the
        first ssh, and the fit-out gave up at once). Vast.ai's ssh proxy and the instance's key can take a minute or more
        after "running". If the box still refuses the key after `denied_after` tries, `on_denied` (attach the key again)
        is called once. Returns the tries it took; raises NeverBoarded with ssh's last words at the timeout.

        `refresh` (the instance as Vast.ai shows it now) is read every `refresh_every` tries: an instance that has
        exited or gone is given up at once, not waited on to the timeout, and one whose ssh address has changed is
        followed to it (the address is read once, at "running", and nothing read it again before 12 November)."""
        last, tries, denied_fixed = "", max(1, int(timeout_s // every_s)), False
        for i in range(1, tries + 1):
            r = self.run(["ssh", *self.opts, "--", f"{self.user}@{self.host}", "true"], check=False, capture_output=True, text=True, timeout=60)
            if r.returncode == 0:
                return i
            last = (r.stderr or "").strip()
            if on_denied and not denied_fixed and i >= denied_after and "denied" in last.lower():
                on_denied()
                denied_fixed = True
            if refresh and i % max(1, refresh_every) == 0:
                self._follow(refresh, last)
            sleep(every_s)
        raise NeverBoarded(f"ssh {self.host}:{self.port} never answered in {timeout_s:.0f} s: {last[-600:]}")

    def _follow(self, refresh, last: str) -> None:
        """The instance read again during the wait for ssh: gone or stopped ends the wait; a new address is taken.
        A failed reading (Vast.ai's API, not the box) changes nothing."""
        try:
            inst = refresh() or {}
        except Exception as e:  # noqa: BLE001
            self._say(f"the instance could not be read at Vast.ai ({e!r}); still waiting for ssh")
            return
        state = inst.get("actual_status")
        if not inst or state in ("exited", "offline", "stopped"):
            raise NeverBoarded(f"the instance is {state or 'gone'} at Vast.ai while ssh {self.host}:{self.port} refused us: {last[-300:]}")
        route = ssh_route(inst)
        if route and route != (self.host, self.port):
            self._say(f"Vast.ai moved the box's ssh from {self.host}:{self.port} to {route[0]}:{route[1]}: following it")
            self.host, self.port = validate_ssh_host(route[0]), int(route[1])
            self.opts[self.opts.index("-p") + 1] = str(self.port)

    def _rsh(self) -> str:
        return "ssh " + " ".join(shlex.quote(o) for o in self.opts)

    def put_tar(self, root: Path, rels: list[str], dst: str = "", timeout: float | None = None,
                codec: str = "gzip") -> None:  # fmt: skip
        """The files `rels` to REMOTE/dst as **one tar over ssh** (9 November: rsync'ing 20,000 small files to the box
        took most of an hour; a single stream is minutes). Bytes are equal; the transfer is one connection, and it
        may not run forever: a box that stops reading is a failed fit-out, not a hire to wait on (12 November).

        `codec` is "gzip" (the code stream, unchanged) or "zstd" (the data stream, 16 November: 21m@c3's cargo
        compressed 843 MB to 425 MB at `zstd -19`, 47 s on this Mac; `-12` was 8% larger for 0.4 s, so `-19` is
        the choice). The wire size the log reports is zstd's own count, not the raw tar's."""
        if not rels:
            return
        if codec not in ("gzip", "zstd"):
            raise ValueError(f"unknown tar codec {codec!r}: gzip or zstd")
        timeout = tar_limit() if timeout is None else timeout  # NOTHINGUP_TAR_MINUTES, when the uplink needs longer
        t0, size = time.time(), _size(root, rels)
        label = "zstd -19" if codec == "zstd" else "gzip"
        self._say(f"tar {len(rels)} files ({size / 1e6:.1f} MB raw, {label}) to {dst or '/'}")
        lst = paths.data_dir() / "charter" / f"tar-{os.getpid()}.txt"
        lst.write_text("\n".join(rels) + "\n")
        pack = None
        wire = None
        send = None
        stream = None
        try:
            if codec == "zstd":
                # packed before the hire when the charter could (sail's prepack), else here: the box then reads a
                # file at the uplink's speed, not zstd's (21 November)
                arch = packed(root, rels, log=lambda m: self._say(m.removeprefix("charter: ")))
                wire = arch.stat().st_size
                stream = open(arch, "rb")  # noqa: SIM115 - closed in the finally below
                # zstd on the box only decompresses; tar does the unpacking, exactly as `tar xzf` did for gzip
                remote = (f"mkdir -p {REMOTE}/{dst} && zstd -d -q -c | tar -xf - -C {REMOTE}/{dst}; s=$?; "
                          f"find {REMOTE}/{dst} -name '._*' -type f -delete; exit $s")
            else:
                tar_cmd = TAR + ["-czf", "-", "-C", str(root), f"--files-from={lst}"]
                send = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        env={**os.environ, "COPYFILE_DISABLE": "1"})  # fmt: skip
                stream = send.stdout
                remote = (f"mkdir -p {REMOTE}/{dst} && tar xzf - -C {REMOTE}/{dst}; s=$?; "
                          f"find {REMOTE}/{dst} -name '._*' -type f -delete; exit $s")
            limit = self._limit(timeout)
            try:
                r = self.run(["ssh", *self.opts, "--", f"{self.user}@{self.host}", remote], stdin=stream, capture_output=True,
                             text=True, timeout=limit)  # fmt: skip
            except subprocess.TimeoutExpired as e:
                self._say(f"tar did not finish in {limit:.0f}s", t0)
                raise BoxError(
                    f"tar upload of {size / 1e6:.1f} MB did not finish in {limit:.0f}s: the box stopped reading"
                ) from e
        finally:
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
            if pack is not None:
                with contextlib.suppress(Exception):
                    pack.stdout.close()
                if pack.poll() is None:
                    pack.kill()
                pack.wait()
                err = b""
                with contextlib.suppress(Exception):
                    err = pack.stderr.read() if pack.stderr else b""
                    pack.stderr.close()
                wire = _zstd_wire(err.decode("utf-8", "replace"))
            if send is not None:
                with contextlib.suppress(Exception):
                    send.stdout.close()
                if send.poll() is None:
                    send.kill()
                send.wait()
            lst.unlink(missing_ok=True)
        if wire is not None:
            self._say(f"tar done ({len(rels)} files, {size / 1e6:.1f} MB raw, {wire / 1e6:.1f} MB wire, {label})", t0)
        else:
            self._say(f"tar done ({len(rels)} files, {size / 1e6:.1f} MB, {label})", t0)
        if r.returncode != 0:
            raise BoxError(f"tar upload failed: {(r.stderr or '').strip()[-400:]}")

    def put(self, root: Path, rels: list[str], dst: str = "", timeout: float = 1800) -> None:
        """The files `rels` (relative to `root`) to REMOTE/dst, their paths kept. Rsync's own `--timeout` ends a
        connection that stops moving, and the whole step is bounded too (12 November: a dead box held the 211 MB
        manifest for 18 minutes with no timeout at all)."""
        if not rels:
            return
        size = _size(root, rels)
        lst = paths.data_dir() / "charter" / f"files-{os.getpid()}.txt"
        lst.write_text("\n".join(rels) + "\n")
        target = f"{self.user}@{self.host}:{REMOTE}/{dst}".rstrip("/") + "/"
        t0 = time.time()
        self._say(f"rsync {len(rels)} files ({size / 1e6:.1f} MB) to {dst or '/'}")
        try:
            # compressed in transit (22 November: the 275 MB library register, a SQLite file that compresses ~4x, went
            # aboard raw; on a 0.4 MB/s box it stalled past rsync's 120 s and two 5090 fit-outs were lost)
            # Note: never pass --contimeout with `-e ssh`: GNU rsync 3.x exits 1 (daemon-only option); ssh uses ConnectTimeout=20.
            r = self.run(["rsync", "-a", "--compress", "--partial", "--timeout=120", "-e", self._rsh(),
                          f"--files-from={lst}", "--", f"{root}/", target], check=False, capture_output=True, text=True,
                         timeout=self._limit(timeout))  # fmt: skip
            if r.returncode != 0:
                err_tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[-500:]
                raise BoxError(f"rsync put failed (exit {r.returncode}): {err_tail}")
        except subprocess.TimeoutExpired as e:
            self._say(f"rsync did not finish in {timeout:.0f}s", t0)
            raise BoxError(
                f"rsync of {size / 1e6:.1f} MB did not finish in {self._limit(timeout):.0f}s: the box stopped reading"
            ) from e
        finally:
            lst.unlink(missing_ok=True)
        self._say(f"rsync done ({len(rels)} files, {size / 1e6:.1f} MB)", t0)

    def get(self, src: str, dst: Path, timeout: float = 900, *, exclude: tuple[str, ...] = ()) -> bool:
        """REMOTE/src (a folder or a file) to dst; False when it is not there yet. Bounded, compressed on the wire,
        and rsync's own `--timeout` ends a silent connection (12 November). Exit 24 (vanished source files when
        checkpoint pruning deletes an older step mid-pull) is treated as success for what arrived (30 November)."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        ex_flags = [f"--exclude={pat}" for pat in exclude]
        try:
            r = self.run(["rsync", "-a", "--compress", "--partial", "--timeout=120", *ex_flags,
                          "-e", self._rsh(), "--", f"{self.user}@{self.host}:{REMOTE}/{src}", str(dst)],
                         check=False, timeout=self._limit(timeout))  # fmt: skip
        except subprocess.TimeoutExpired as e:
            raise BoxError(f"rsync pull of {src} did not finish in {self._limit(timeout):.0f}s") from e
        return r.returncode in (0, 24)

    def bootstrap(self) -> None:
        # gcc is required by the torch run's Inductor compile (24 November: with the prebuilt image unavailable for
        # lock-b26c9783422b the hires fall back to pytorch/pytorch:...-runtime, which has no C compiler, and the
        # alignment arms died at launch on "Failed to find C compiler"). Installing build-essential where it is
        # missing keeps the compiled forward; it is skipped on any box that already carries a compiler.
        self.sh(
            "set -e; command -v rsync >/dev/null && command -v zstd >/dev/null && command -v gcc >/dev/null"
            " || (apt-get update -qq && apt-get install -y -qq rsync zstd build-essential);"
            " command -v uv >/dev/null || [ -x ~/.local/bin/uv ] || (curl -LsSf https://astral.sh/uv/install.sh | sh);"
            f" mkdir -p {REMOTE}/data/charter",
            timeout=900,
        )

    def line_check(self, mb: int = LINE_CHECK_MB, floor: float = LINE_FLOOR_MB_S) -> float:
        """The line to the box, timed before any cargo (21 November: a 5090 that advertised 200 Mbps took the 187 MB
        code at ~150 KB/s, 20 minutes, and its data ran past the fit-out's 30; the charter learnt it at the deadline).
        `mb` megabytes to /dev/null on the box; slower than `floor` MB/s is a slow line, a failed fit-out at once,
        so the box is released and another hired. Returns the MB/s it measured."""
        t0 = time.time()
        limit = mb / floor
        try:
            r = self.run(["ssh", *self.opts, "--", f"{self.user}@{self.host}", "cat > /dev/null"], input=os.urandom(mb << 20),
                         capture_output=True, timeout=limit)  # fmt: skip
        except subprocess.TimeoutExpired as e:
            raise SlowLine(f"slow line: {mb} MB took more than {limit:.0f}s (under {floor} MB/s) before any cargo") from e
        rate = mb / max(time.time() - t0, 1e-6)
        if getattr(r, "returncode", 0) != 0:
            raise BoxError(f"the line check failed: {(getattr(r, 'stderr', b'') or b'')[-300:]!r}")
        self._say(f"line: {rate:.1f} MB/s to the box ({mb} MB)", t0)
        return rate

    def _try_baked_fast_path(self, t0: float, clock=time.time) -> bool:
        """If the box image pre-baked `/root/thorp/.venv` for the exact same `uv.lock` SHA-256 and covers all
        requested dependency groups, perform an editable-only install (<2s) instead of running full `uv sync`."""
        req_groups = set(self.groups or ("cuda", "cloud"))
        if not req_groups.issubset(BAKED_GROUPS):
            return False
        check_cmd = (
            f"cd {REMOTE} && [ -f {BAKED_LOCK_MARKER} ] && [ -x {REMOTE}/.venv/bin/python ] && [ -f uv.lock ] && "
            f"BAKED=$(awk '{{print $1}}' {BAKED_LOCK_MARKER}) && "
            "CUR=$(sha256sum uv.lock 2>/dev/null | awk '{print $1}') && "
            '[ -n "$BAKED" ] && [ "$BAKED" = "$CUR" ] && echo MATCH || echo DRIFT'
        )
        r = self.sh(check_cmd, check=False, timeout=30, quiet=True)
        verdict = ((r.stdout or "").strip().splitlines() or [""])[-1].strip()
        if r.returncode != 0 or verdict != "MATCH":
            return False
        inst_cmd = (
            f"cd {REMOTE} && UV=$(command -v uv || echo ~/.local/bin/uv) && "
            f'"$UV" pip install --python {REMOTE}/.venv/bin/python --no-deps -e {REMOTE}'
        )
        r2 = self.sh(inst_cmd, check=False, timeout=60, quiet=True)
        if r2.returncode != 0:
            self._say(f"env: baked fast-path editable install failed (exit {r2.returncode}); falling back to uv sync")
            return False
        took = max(0.0, clock() - t0)
        self._say(f"environment synced via baked-image fast path ({took:.1f}s, editable --no-deps)")
        self.sync_tagger()
        return True

    def sync_env(
        self,
        sleep=time.sleep,
        every_s: float = ENV_POLL_S,
        stall_s: float = ENV_STALL_S,
        clock=time.time,
        max_s: float | None = None,
        min_rate_after_s: float = ENV_MIN_RATE_AFTER_S,
        min_rate_mb_s: float = ENV_MIN_RATE_MB_S,
        on_progress=None,
    ) -> None:
        """`uv sync` on the box, with a <2s baked-image fast path when `uv.lock` matches `.venv/.baked-uv-lock.sha256`,
        plus hard wall-clock (`NOTHINGUP_ENV_MAX_S`, default 180s) and minimum download throughput (5 MB/s after 45s)
        gates that raise `SlowLine` so sluggish hosts are evicted without tripping the `box_failures` breaker."""
        t0 = clock()
        if self._try_baked_fast_path(t0, clock=clock):
            if on_progress is not None:
                with contextlib.suppress(Exception):
                    on_progress(f"env: baked image ready ({clock() - t0:.1f}s)")
            return
        if max_s is None:
            raw_max = os.environ.get("NOTHINGUP_ENV_MAX_S")
            try:
                max_s = float(raw_max) if raw_max is not None else ENV_MAX_S
            except ValueError:
                max_s = ENV_MAX_S
        self._say(f"syncing the box's environment (uv sync {group_flags(self.groups)}): cap {max_s:.0f}s")
        log, done = f"{REMOTE}/data/charter/env.log", f"{REMOTE}/data/charter/env.exit"
        # --inexact keeps the tagger group a pre-built image carries: the shapes evaluator needs it, but a
        # GitHub 504 while fetching that wheel must not hold a GPU (it did before 9 November).
        inner = (
            f"cd {REMOTE} && UV=$(command -v uv || echo ~/.local/bin/uv) && "
            f'PROJ=$([ -f backend/pyproject.toml ] && echo "--project backend" || echo "") && '
            f'"$UV" sync $PROJ {group_flags(self.groups)} --inexact > {log} 2>&1; echo $? > {done}'
        )
        self.sh(f"rm -f {done}; nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null &", timeout=120, quiet=True)
        probe = (f"cat {done} 2>/dev/null; echo '|'; du -sm ~/.cache/uv {REMOTE}/.venv {REMOTE}/backend/.venv 2>/dev/null | awk '{{s+=$1}} END {{print s+0}}';"
                 " echo '|'; awk 'NR>2 && $1 !~ /^lo:/ {s+=$2} END {print s+0}' /proc/net/dev; echo '|';"
                 f" tail -c 2000 {log} 2>/dev/null | tr '\\r' '\\n' | grep -v '^ *$' | tail -n 1")
        last_net, last_mb, moved_at, first_net = None, None, clock(), None
        while True:
            sleep(every_s)
            elapsed = clock() - t0
            r = self.sh(probe, check=False, timeout=60, quiet=True)
            parts = [x.strip() for x in (r.stdout or "").split("|")]
            if r.returncode != 0 or len(parts) < 4:
                if max_s > 0 and elapsed > max_s:
                    self.sh("pkill -f 'uv sync' || true", check=False, timeout=60, quiet=True)
                    raise SlowLine(
                        f"slow line during uv sync: exceeded wall-clock cap ({elapsed:.0f}s > {max_s:.0f}s; ssh exit {r.returncode})"
                    )
                if clock() - moved_at > stall_s:
                    raise BoxError(f"the environment sync could not be watched for {stall_s:.0f} s (ssh exit {r.returncode}): the box stopped answering")
                continue
            code, mb, net, line = parts[0], _num(parts[1]), _num(parts[2]), parts[3][-160:]
            if code:
                took = clock() - t0
                if code.strip() != "0":
                    tail = self.sh(f"tail -n 15 {log}", check=False, timeout=60, quiet=True).stdout or ""
                    self._say(f"env: uv sync failed (exit {code}): {tail.strip()[-600:]}")
                    raise BoxError(f"uv sync on the box failed (exit {code}): {tail.strip()[-300:]}")
                self._say(f"environment synced ({took:.0f}s, {mb:,.0f} MB)")
                if on_progress is not None:
                    with contextlib.suppress(Exception):
                        on_progress(f"env: {mb:,.0f} MB synced ({took:.0f}s)")
                self.sync_tagger()
                return
            first_net = net if first_net is None else first_net
            net_mb = max(0.0, (net - first_net) / 1e6)
            rate = (net - last_net) / 1e6 / every_s if last_net is not None and net >= last_net else None
            avg_rate = net_mb / max(elapsed, 1e-6)
            if last_net is None or net != last_net or mb != last_mb:
                moved_at = clock()
            still = clock() - moved_at
            detail = (
                f"env: {mb:,.0f} MB synced ({elapsed:.0f}s)"
                + (f" · {avg_rate:.1f} MB/s avg" if elapsed > 0 else "")
            )
            if on_progress is not None:
                with contextlib.suppress(Exception):
                    on_progress(detail)
            self._say(f"env: {mb:,.0f} MB in uv's cache and venv, {net_mb:,.0f} MB taken in"
                      + (f" at {rate:.1f} MB/s" if rate is not None else "")
                      + (f"; NOTHING MOVED FOR {still:.0f}s" if still >= every_s * 2 else "")
                      + (f"; uv: {line}" if line else ""))  # fmt: skip
            if max_s > 0 and elapsed > max_s:
                self.sh("pkill -f 'uv sync' || true", check=False, timeout=60, quiet=True)
                raise SlowLine(
                    f"slow line during uv sync: exceeded wall-clock cap ({elapsed:.0f}s > {max_s:.0f}s; "
                    f"{mb:,.0f} MB in cache, {avg_rate:.1f} MB/s avg; uv: {line or 'none'})"
                )
            if (
                min_rate_after_s > 0
                and min_rate_mb_s > 0
                and elapsed >= min_rate_after_s
                and avg_rate < min_rate_mb_s
                and not any(tok in line.lower() for tok in ("building", "installed", "prepared"))
            ):
                self.sh("pkill -f 'uv sync' || true", check=False, timeout=60, quiet=True)
                raise SlowLine(
                    f"slow line during uv sync: average download {avg_rate:.2f} MB/s after {elapsed:.0f}s "
                    f"(< {min_rate_mb_s:.1f} MB/s floor; {mb:,.0f} MB in cache; uv: {line or 'none'})"
                )
            if still > stall_s:
                self.sh("pkill -f 'uv sync' || true", check=False, timeout=60, quiet=True)
                raise BoxError(f"the environment sync stalled: nothing came in for {still:.0f} s ({mb:,.0f} MB in the cache; uv's last line: {line or 'none'})")
            last_net, last_mb = net, mb

    def sync_tagger(self) -> None:
        """Install the shapes tagger (`en-core-web-sm`, its own dependency group) if the box does not have it.

        The tagger is needed at sea: every light evaluation runs `shapes`, and without the pinned model each
        reading failed with `Can't find model 'en_core_web_sm'` (12 November: the bridge's whole run lost its
        shapes). It is kept out of the main sync because the wheel is hosted on GitHub and a 504 there once held
        a box's set-up for half an hour. So: use the image's copy when it has one, otherwise fetch it with a
        five-minute bound, and never fail the fit-out for it."""
        probe = (
            f"cd {REMOTE} && if [ ! -f backend/pyproject.toml ]; then echo skipped; "
            "elif backend/.venv/bin/python -c 'import en_core_web_sm' >/dev/null 2>&1; then echo present; else "
            "(timeout 300 ~/.local/bin/uv sync --project backend --group tagger --inexact "
            "> data/charter/tagger.log 2>&1; echo $?); fi"
        )
        try:
            r = self.sh(probe, check=False, timeout=330, quiet=True)
            code = ((r.stdout or "").strip().splitlines() or [""])[-1].strip()
        except Exception as e:  # noqa: BLE001 - a missing tagger must never stop a voyage
            self._say(f"shapes tagger not installed ({e!r}); the voyage sails without shape readings")
            return
        if code in ("present", "skipped", "0"):
            if code != "skipped":
                self._say("shapes tagger ready")
            return
        tail = self.sh(f"tail -n 4 {REMOTE}/data/charter/tagger.log", check=False, timeout=60, quiet=True).stdout or ""
        self._say(f"shapes tagger not installed (exit {code or '?'}); the voyage sails without shape readings: "
                  f"{tail.strip()[-400:]}")  # fmt: skip

    def pull_shards(self, rid: str, uri: str, token: str) -> None:
        """The voyage's shards from the shard store, pulled by the box itself (26 November: the 50m's 62 GB were ~5 h
        on this Mac's uplink). The token goes on the pull's stdin, so it is in no command line, log or file on the box.
        The pull has its own allowance (NOTHINGUP_SHARD_PULL_MINUTES, 60) on top of the fitting-out deadline."""
        minutes = _num(os.environ.get("NOTHINGUP_SHARD_PULL_MINUTES", "60")) or 60.0
        if self.deadline is not None:
            self.deadline = max(self.deadline, time.time() + minutes * 60)
        limit = self._limit(minutes * 60)
        cmd = (
            f"cd {REMOTE} && UV=$(command -v uv || echo ~/.local/bin/uv) && "
            f'PROJ=$([ -f backend/pyproject.toml ] && echo "--project backend" || echo "") && '
            f'"$UV" run $PROJ {group_flags(self.groups)} python -m nothingup.viable.s1_operations.shard_bucket pull '
            f"{shlex.quote(rid)} {shlex.quote(uri)}"
        )
        t0 = time.time()
        self._say(f"shards: pulling from {uri}")
        try:
            r = self.run(["ssh", *self.opts, "--", f"{self.user}@{self.host}", cmd], input=f"{token}\n", check=False,
                         capture_output=True, text=True, timeout=limit)  # fmt: skip
        except subprocess.TimeoutExpired as e:
            self._say(f"shards: the pull did not finish in {limit:.0f}s", t0)
            raise BoxError(f"the shard pull did not finish in {limit / 60:.0f} min (NOTHINGUP_SHARD_PULL_MINUTES to change it)") from e
        said = ((r.stdout or "").strip().splitlines() or [""])[-1]
        self._say(f"shards: exit {r.returncode}{': ' + said if said else ''}", t0)
        if r.returncode != 0:
            raise BoxError(f"the shard pull failed: {((r.stderr or '') + (r.stdout or '')).strip()[-600:]}")

    def launch(self, rid: str, num_gpus: int = 1, micro_batch: int | None = None) -> None:
        """Start the voyage on the box: persist `{rid}.launch.sh` + `{rid}.pid` so any manual or automatic restart
        after a container hiccup preserves `NOTHINGUP_MICRO_BATCH`, `NOTHINGUP_GRAD_OVERLAP`, and store env (30 November).
        Invokes prebuilt `.venv/bin/torchrun` (or `uv run --no-sync`) directly so `uv` never strips prebuilt CUDA
        wheels (`flash-attn`, `liger-kernel`, `azure-storage-blob`). Omits bare `NOTHINGUP_DEVICE=cuda` on multi-GPU
        hires so each rank binds to `cuda:{LOCAL_RANK}` cleanly."""
        n = max(1, int(num_gpus))
        if n > 1:
            cmd = (
                f"if [ -x {REMOTE}/.venv/bin/torchrun ]; then "
                f"{train_command(f'data/charter/{rid}.yaml', n)}; "
                f"elif [ -x {REMOTE}/backend/.venv/bin/torchrun ]; then "
                f"{REMOTE}/backend/.venv/bin/torchrun --standalone --nproc_per_node={n} -m thorp run data/charter/{rid}.yaml; "
                f"else UV=$(command -v uv || echo ~/.local/bin/uv); \"$UV\" run --no-sync {group_flags(self.groups)} "
                f"torchrun --standalone --nproc_per_node={n} -m nothingup.cli train data/charter/{rid}.yaml; fi"
            )
        else:
            cmd = (
                f"if [ -x {REMOTE}/.venv/bin/python ]; then "
                f"{train_command(f'data/charter/{rid}.yaml', 1)}; "
                f"elif [ -x {REMOTE}/backend/.venv/bin/thorp ]; then "
                f"{REMOTE}/backend/.venv/bin/thorp run data/charter/{rid}.yaml; "
                f"else UV=$(command -v uv || echo ~/.local/bin/uv); \"$UV\" run --no-sync {group_flags(self.groups)} "
                f"python -m nothingup.cli train data/charter/{rid}.yaml; fi"
            )
        store_env = remote_store_env_path(rid)
        papers = f"{REMOTE}/data/charter/{rid}.papers.json"
        defer = "0" if os.environ.get("NOTHINGUP_DEFER_ABROAD", "1") == "0" else "1"
        env_map: dict[str, str] = {
            "NOTHINGUP_COORDINATOR": "1",
            "NOTHINGUP_BACKEND": "torch",
            "NOTHINGUP_LEDGER": f"{REMOTE}/ledger.sqlite",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "NOTHINGUP_PAPERS": papers,
            "NOTHINGUP_SHIP_LOG": "1",
            "NOTHINGUP_DEFER_ABROAD": defer,
        }
        if n == 1:
            env_map["NOTHINGUP_DEVICE"] = "cuda"
        if micro_batch:
            env_map["NOTHINGUP_MICRO_BATCH"] = str(int(micro_batch))
        for k, v in sorted((self.env or {}).items()):
            env_map[str(k)] = str(v)
        if os.environ.get("NOTHINGUP_OBJECT_STORE"):
            env_map["NOTHINGUP_OBJECT_STORE"] = os.environ["NOTHINGUP_OBJECT_STORE"]
        if os.environ.get("NOTHINGUP_SHARD_STORE"):
            env_map["NOTHINGUP_SHARD_STORE"] = os.environ["NOTHINGUP_SHARD_STORE"]

        exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env_map.items())
        launch_sh = f"data/charter/{rid}.launch.sh"
        script = (
            "#!/bin/sh\n"
            f"cd {shlex.quote(REMOTE)} || exit 1\n"
            f"rm -f data/charter/{rid}.exit\n"
            f"echo $$ > data/charter/{rid}.pid\n"
            f"trap 'ec=$?; echo $ec > data/charter/{rid}.exit' EXIT\n"
            f"{exports}\n"
            f"[ -f {shlex.quote(store_env)} ] && . {shlex.quote(store_env)}\n"
            f"{cmd} >> data/charter/{rid}.out 2>&1\n"
        )
        self.sh(
            f"cd {REMOTE}; cat > {launch_sh} << 'NOTHINGUP_LAUNCH_EOF'\n{script}NOTHINGUP_LAUNCH_EOF\n"
            f"chmod 700 {launch_sh}; {launch_baseline_sh(rid)}"
            f"nohup ./{launch_sh} > /dev/null 2>&1 < /dev/null &",
            timeout=120,
        )

    def relaunch(self, rid: str) -> bool:
        """Re-invoke the persisted `{rid}.launch.sh` after a container restart so training resumes from its latest
        checkpoint with identical `NOTHINGUP_MICRO_BATCH` / `NOTHINGUP_GRAD_OVERLAP` flags."""
        launch_sh = f"data/charter/{rid}.launch.sh"
        r = self.sh(
            f"cd {REMOTE} && [ -x {launch_sh} ] && (nohup ./{launch_sh} > /dev/null 2>&1 < /dev/null & echo relaunched)",
            check=False,
            timeout=60,
        )
        return r.returncode == 0 and "relaunched" in (r.stdout or "")

    def health(self, rid: str) -> dict:
        """One round trip (16 December, audit finding 4): how long the trainer's log has been quiet, each card's
        utilisation and memory, and any Xid lines in the kernel log (where the box lets us read it). Raises BoxError
        when ssh does not reach the box."""
        from nothingup.viable.s1_operations.watchdog import parse_health

        probe = health_probe(rid)
        r = self.sh(probe, check=False, timeout=60, quiet=True)
        if r.returncode != 0:
            raise BoxError(f"ssh {self.host}:{self.port} exit {r.returncode}: {(r.stderr or '').strip()[-300:]}")
        return parse_health(r.stdout or "")

    def dump_stacks(self, rid: str) -> str:
        """What a stuck trainer is doing, written beside its log on the box (`data/charter/<rid>.stall.txt`) and returned
        (its tail): the card, the processes, each trainer's Python stacks when `py-spy` is there, the log's last lines.
        Never raises: a box that cannot be asked returns what the failure said."""
        pat = _bracketed(f"charter/{rid}")
        probe = (
            f"cd {REMOTE} 2>/dev/null || true; out=data/charter/{rid}.stall.txt; "
            "{ date; echo '--- nvidia-smi'; nvidia-smi 2>&1 | head -40; echo '--- processes'; "
            f"ps -eo pid,etime,pcpu,stat,cmd | grep -E '{pat}|torchrun' | grep -v grep | cut -c1-200; "
            f"for p in $(pgrep -f '{pat}' | head -8); do echo \"--- py-spy dump $p\"; "
            "(command -v py-spy >/dev/null 2>&1 && py-spy dump --pid $p 2>&1 | head -60) || echo '(py-spy is not on the box)'; done; "
            f"echo '--- log tail'; tail -n 40 data/runs/{rid}.log 2>/dev/null; }} > $out 2>&1; tail -c 6000 $out"
        )
        try:
            r = self.sh(probe, check=False, timeout=90, quiet=True)
            return (r.stdout or r.stderr or "").strip()
        except Exception as e:  # noqa: BLE001
            return f"(the stall dump could not be taken: {e.__class__.__name__}: {e})"

    def kill_trainer(self, rid: str) -> bool:
        """End a stuck trainer and everything of its voyage (the launch script, torchrun, its ranks) with SIGKILL, so the
        launch script's exit trap never writes an `.exit` that would end the voyage, then clear `.pid` and `.exit`. True
        when ssh reached the box."""
        pat = _bracketed(f"charter/{rid}")
        r = self.sh(
            f"cd {REMOTE} 2>/dev/null; pkill -9 -f '{pat}'; sleep 3; rm -f data/charter/{rid}.exit data/charter/{rid}.pid; echo killed",
            check=False, timeout=60, quiet=True,
        )  # fmt: skip
        return r.returncode == 0 and "killed" in (r.stdout or "")

    def poll_status(self, rid: str) -> dict[str, int | bool | None]:
        """Single-round-trip check of `.exit`, live trainer process (`.pid` or `pgrep`), and `.launch.sh` presence.
        Detects silent container reboots / SIGKILLs that leave `.exit` absent so a hired GPU never sits idle billing."""
        probe = (
            f"cd {REMOTE} 2>/dev/null || true; "
            f"cat data/charter/{rid}.exit 2>/dev/null || true; echo '|'; "
            f"pid=$(cat data/charter/{rid}.pid 2>/dev/null || true); "
            f"if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; then echo 1; "
            f"elif pgrep -f 'charter/{rid}\\.yaml' >/dev/null 2>&1; then echo 1; "
            f"else echo 0; fi; echo '|'; "
            f"[ -x data/charter/{rid}.launch.sh ] && echo 1 || echo 0"
        )
        r = self.sh(probe, check=False, timeout=60)
        if r.returncode != 0:
            raise BoxError(f"ssh {self.host}:{self.port} exit {r.returncode}: {(r.stderr or '').strip()[-300:]}")
        parts = [p.strip() for p in (r.stdout or "").split("|")]
        raw_exit = parts[0] if parts else ""
        exit_code = int(raw_exit) if raw_exit and raw_exit.lstrip("-").isdigit() else None
        alive = (parts[1] == "1") if len(parts) > 1 else True
        can_relaunch = (parts[2] == "1") if len(parts) > 2 else False
        return {"exit": exit_code, "alive": alive, "can_relaunch": can_relaunch}

    def finished(self, rid: str) -> int | None:
        """The voyage's exit status once it has come in, else None."""
        r = self.sh(f"cat {REMOTE}/data/charter/{rid}.exit 2>/dev/null || true", check=False, timeout=60)
        if r.returncode != 0:
            # the command cannot fail (`|| true`), so this is ssh not reaching the box. Until 11 November it
            # read as "not in yet" and an unreachable box was polled in silence; now it is a miss, logged.
            raise BoxError(f"ssh {self.host}:{self.port} exit {r.returncode}: {(r.stderr or '').strip()[-300:]}")
        out = (r.stdout or "").strip()
        return int(out) if out.lstrip("-").isdigit() else None


