"""The object store, proved before a GPU is hired (16 December audit, finding 12).

A box writes its checkpoints to `NOTHINGUP_OBJECT_STORE` with the scoped credentials the charter hands it
(`box.box_store_env_payload`). `sea_trial.store_check` proves they work, but it runs on the box: in production a
read-only key and a write key missing a permission (`AuthorizationPermissionMismatch`) were found only after a GPU was
hired, booted and fitted out, so every hire that day paid for a fault the coordinator could have seen in 0.2 s.

This runs the same probe here, in a child process whose environment holds only the box's credentials (the
coordinator's own are removed, so a key the box does not have cannot make the check pass): write 16 bytes under
`checkpoints/_preflight/`, read them back, delete them. `blocked()` caches the answer for the lane, which stays closed
while the store is not ready; `require()` refuses a voyage before anything is hired."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
import time

CACHE_OK_S = 300.0  # a good answer is trusted this long
CACHE_FAIL_S = 60.0  # a bad one is asked again sooner: the fix should reopen the lane quickly
PROBE_TIMEOUT_S = 60.0

# What a box would not have: the coordinator's own ways in. The box gets only what the charter writes for it.
CREDENTIAL_VARS = (
    "AZURE_STORAGE_CONNECTION_STRING", "AZURE_STORAGE_ACCOUNT_URL", "AZURE_STORAGE_SAS_TOKEN", "AZURE_STORAGE_KEY",
    "NOTHINGUP_AZURE_SAS", "NOTHINGUP_BOX_AZURE_SAS_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN", "AWS_ENDPOINT_URL", "NOTHINGUP_S3_CREDENTIALS", "HF_TOKEN",
)  # fmt: skip

PROBE_PY = (
    "import sys, tempfile, uuid\n"
    "from pathlib import Path\n"
    "from nothingup.kernel import object_store\n"
    "st = object_store.open_store()\n"
    "assert st is not None, 'NOTHINGUP_OBJECT_STORE is not openable'\n"
    "key = 'checkpoints/_preflight/' + uuid.uuid4().hex + '.probe'\n"
    "d = Path(tempfile.mkdtemp())\n"
    "(d / 'p').write_bytes(b'thorp-probe-16b!')\n"
    "st.upload_file(d / 'p', key)\n"
    "st.download_file(key, d / 'b')\n"
    "assert (d / 'b').read_bytes() == b'thorp-probe-16b!', 'the probe did not read back as written'\n"
    "st.delete_keys([key])\n"
    "print('store_preflight ok')\n"
)

_cache: dict = {"at": 0.0, "why": None, "known": False}


class StoreNotReady(RuntimeError):
    """The object store a box would write to does not take a write, a read and a delete with the box's credentials."""


def parse_env(payload: str | None) -> dict[str, str]:
    """`export KEY='value'` lines (what `box_store_env_payload` writes) as a dict."""
    out: dict[str, str] = {}
    for line in (payload or "").splitlines():
        line = line.strip()
        if not line.startswith("export "):
            continue
        try:
            parts = shlex.split(line[len("export ") :])
        except ValueError:
            continue
        for part in parts:
            k, sep, v = part.partition("=")
            if sep and k:
                out[k] = v
    return out


def configured() -> bool:
    """Whether boxes write checkpoints to a store at all (else there is nothing to prove), and S5's `store_preflight`
    term has not switched the check off."""
    if not (os.environ.get("NOTHINGUP_OBJECT_STORE") or "").strip():
        return False
    try:
        from nothingup.viable.s5_policy import charter as s5

        return bool(s5.terms().get("store_preflight", True))
    except Exception:  # noqa: BLE001 - the terms cannot be read: the check stands
        return True


def probe_env(payload: str | None, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment the box would have: the coordinator's without its own credentials, plus the box's."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in CREDENTIAL_VARS}
    env.update(parse_env(payload))
    return env


def check(payload: str | None = None, run=subprocess.run, timeout: float = PROBE_TIMEOUT_S) -> str | None:
    """None when the store takes the probe with the box's credentials, else why not. Never raises."""
    if not configured():
        return None
    try:
        if payload is None:
            from nothingup.viable.s1_operations.box import box_store_env_payload

            payload = box_store_env_payload()
        r = run(
            [sys.executable, "-I", "-c", PROBE_PY],
            env=probe_env(payload),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"the object-store probe did not finish in {timeout:.0f} s"
    except Exception as e:  # noqa: BLE001
        return f"the object-store probe could not run ({e.__class__.__name__}: {e})"
    if r.returncode == 0:
        return None
    tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["no output"]
    return f"the box's credentials cannot use {os.environ.get('NOTHINGUP_OBJECT_STORE')}: {tail[0][:300]}"


_refreshing = threading.Event()


def _refresh(now, check_fn) -> None:
    try:
        why = check_fn()
        _cache.update(at=now(), why=why, known=True)
    finally:
        _refreshing.clear()


def blocked(now=time.time, check_fn=None, background: bool = True) -> str | None:
    """Why no box should be hired now (None when the store is ready), asked of the store at most every `CACHE_OK_S`
    (every `CACHE_FAIL_S` while it is failing). The first answer is waited for; later refreshes run on a thread and the
    last answer stands meanwhile, so the coordinator's loop never waits on a slow store. Never raises."""
    t = now()
    check_fn = check_fn or check  # looked up now, so a test (or a hot fix) can replace it
    if _cache["known"]:
        if t - _cache["at"] < (CACHE_OK_S if _cache["why"] is None else CACHE_FAIL_S):
            return _cache["why"]
        if background:
            if not _refreshing.is_set():
                _refreshing.set()
                threading.Thread(target=_refresh, args=(now, check_fn), daemon=True, name="thorp-store-preflight").start()
            return _cache["why"]
    why = check_fn()
    _cache.update(at=t, why=why, known=True)
    return why


def forget() -> None:
    """Ask the store again at the next `blocked()` (after a fix, and in tests)."""
    _cache.update(at=0.0, why=None, known=False)


def require(log=lambda *a: None) -> None:
    """Refuse a voyage before anything is hired when the store is not ready."""
    forget()
    why = blocked()
    if why:
        raise StoreNotReady(why)
    if configured():
        log("charter: the object store took a write, a read and a delete with the box's credentials")
