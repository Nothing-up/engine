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
import tempfile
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
    # the ways a client finds credentials without being handed them: a saved profile or token file, a role, the container's own
    # credentials endpoint, the Hugging Face token `hf auth login` left on this machine (21 December, review finding H14)
    "AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE", "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN", "AWS_ROLE_SESSION_NAME", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN", "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "HF_HOME", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN",
)  # fmt: skip

# The probe's temporary directory is removed however it ends (it was left in /tmp on every probe, one a minute or five on a
# coordinator that lives for weeks), and so is its object: a read that fails after the upload no longer leaves a
# `checkpoints/_preflight/<uuid>.probe` behind. A delete that fails after a good write and read is still a failed probe (a
# box that cannot delete cannot prune), but never hides the failure that came first.
PROBE_PY = (
    "import sys, tempfile, uuid\n"
    "from pathlib import Path\n"
    "from nothingup.kernel import object_store\n"
    "st = object_store.open_store()\n"
    "assert st is not None, 'NOTHINGUP_OBJECT_STORE is not openable'\n"
    "key = 'checkpoints/_preflight/' + uuid.uuid4().hex + '.probe'\n"
    "with tempfile.TemporaryDirectory() as td:\n"
    "    d = Path(td)\n"
    "    (d / 'p').write_bytes(b'thorp-probe-16b!')\n"
    "    ok = False\n"
    "    try:\n"
    "        st.upload_file(d / 'p', key)\n"
    "        st.download_file(key, d / 'b')\n"
    "        assert (d / 'b').read_bytes() == b'thorp-probe-16b!', 'the probe did not read back as written'\n"
    "        ok = True\n"
    "    finally:\n"
    "        try:\n"
    "            st.delete_keys([key])\n"
    "        except Exception:\n"
    "            if ok:\n"
    "                raise\n"
    "print('store_preflight ok')\n"
)

_cache: dict = {"at": 0.0, "why": None, "known": False}
_lock = threading.Lock()  # guards `_cache`, `_gen` and the start of a refresh: the loop, a voyage and the thread all read and write them
_gen = 0  # bumped by every answer asked for in the foreground and by `forget()`: a background refresh begun before one must not overwrite it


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


def probe_env(payload: str | None, base: dict[str, str] | None = None, home: str | None = None) -> dict[str, str]:
    """The environment the box would have: the coordinator's without its own credentials, plus the box's. With `home`, the
    probe's home directory is that (an empty one), so the AWS and Hugging Face clients cannot find the coordinator's own
    `~/.aws/credentials` or saved token and pass a check the box's credentials would fail."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in CREDENTIAL_VARS}
    if home is not None:
        env.update(HOME=home, USERPROFILE=home, XDG_CONFIG_HOME=home, XDG_CACHE_HOME=home)
    env["AWS_EC2_METADATA_DISABLED"] = "true"  # no instance-profile lookup either: the box has no such role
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
        with tempfile.TemporaryDirectory(prefix="thorp-preflight-home-") as home:
            r = run(
                [sys.executable, "-I", "-c", PROBE_PY],
                env=probe_env(payload, home=home),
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


_refreshing = threading.Event()  # set (under `_lock`) while one background refresh runs: never two


def _store(gen: int | None, at: float, why: str | None) -> bool:
    """Keep an answer. A foreground answer (`gen` None) always stands and bumps the generation; a background one stands only
    if nothing newer was kept since it began."""
    global _gen
    with _lock:
        if gen is not None and gen != _gen:
            return False
        if gen is None:
            _gen += 1
        _cache.update(at=at, why=why, known=True)
        return True


def _refresh(gen: int, now, check_fn) -> None:
    try:
        why = check_fn()
        _store(gen, now(), why)  # the time is when the answer came, not when the question began (a 60 s timeout is not already stale)
    finally:
        _refreshing.clear()


def blocked(now=time.time, check_fn=None, background: bool = True) -> str | None:
    """Why no box should be hired now (None when the store is ready), asked of the store at most every `CACHE_OK_S`
    (every `CACHE_FAIL_S` while it is failing). The first answer is waited for; later refreshes run on a thread and the
    last answer stands meanwhile, so the coordinator's loop never waits on a slow store. Never raises."""
    t = now()
    check_fn = check_fn or check  # looked up now, so a test (or a hot fix) can replace it
    start = False
    with _lock:
        known, at, why, gen = _cache["known"], _cache["at"], _cache["why"], _gen
        if known:
            if t - at < (CACHE_OK_S if why is None else CACHE_FAIL_S):
                return why
            if background:
                start = not _refreshing.is_set()
                if start:
                    _refreshing.set()
    if known and background:
        if start:
            threading.Thread(target=_refresh, args=(gen, now, check_fn), daemon=True, name="thorp-store-preflight").start()
        return why
    why = check_fn()
    _store(None, now(), why)
    return why


def forget() -> None:
    """Ask the store again at the next `blocked()` (after a fix, and in tests). A refresh already under way is discarded
    when it finishes."""
    global _gen
    with _lock:
        _gen += 1
        _cache.update(at=0.0, why=None, known=False)


def _split_cloud_uri(uri: str) -> tuple[str, str]:
    """Split `az://container/path/to/obj` into `(az://container, path/to/obj)`."""
    scheme, rest = uri.split("://", 1)
    bucket, _, key = rest.partition("/")
    return f"{scheme}://{bucket}", key.strip("/")


def _iter_data_cloud_uris(spec: dict) -> list[str]:
    """Collect `az://` / `s3://` megashard and mix prefixes declared by `spec['data']`."""
    data = spec.get("data") if isinstance(spec.get("data"), dict) else {}
    out: list[str] = []
    ms = data.get("megashards") or data.get("megashards_prefix")
    if isinstance(ms, str) and ms.startswith(("az://", "s3://")):
        out.append(ms.rstrip("/"))
    mix = data.get("mix")
    if isinstance(mix, list):
        for entry in mix:
            if isinstance(entry, str) and entry.startswith(("az://", "s3://")):
                out.append(entry.rstrip("/"))
            elif isinstance(entry, dict):
                for k in ("megashards", "prefix", "uri", "path"):
                    v = entry.get(k)
                    if isinstance(v, str) and v.startswith(("az://", "s3://")):
                        out.append(v.rstrip("/"))
                        break
    elif isinstance(mix, dict):
        for key, val in mix.items():
            if isinstance(key, str) and key.startswith(("az://", "s3://")):
                out.append(key.rstrip("/"))
            if isinstance(val, str) and val.startswith(("az://", "s3://")):
                out.append(val.rstrip("/"))
            elif isinstance(val, dict):
                for k in ("megashards", "prefix", "uri", "path"):
                    v = val.get(k)
                    if isinstance(v, str) and v.startswith(("az://", "s3://")):
                        out.append(v.rstrip("/"))
                        break
    return list(dict.fromkeys(out))


def _store_for_uri(uri: str, store_obj):
    if store_obj is not None:
        return store_obj
    from nothingup.kernel import object_store

    base, _ = _split_cloud_uri(uri)
    return object_store.open_store(base)


def check_voyage_assets(spec: dict, *, store_obj=None) -> list[str]:
    """Verify every cloud asset needed by `spec` exists using HEAD/listing checks only (no weight downloads)."""
    from nothingup.kernel import object_store

    problems: list[str] = []
    default_store = store_obj if store_obj is not None else object_store.open_store()

    # 1. seeded_from checkpoint (ema.safetensors when use_ema=True, else model.safetensors)
    seed = spec.get("seeded_from")
    if isinstance(seed, dict) and seed.get("run"):
        raw_run = str(seed["run"]).strip()
        src_rid = raw_run
        # Resolve charter stage names to run_id when the ledger is reachable (safe fallback to literal run id).
        try:
            from nothingup.kernel import seed_parent
            from nothingup.viable.ledger import reader

            row = seed_parent._row(raw_run, reader())
            if row and row.get("run_id"):
                src_rid = str(row["run_id"])
        except Exception:  # noqa: BLE001
            src_rid = raw_run
        want_file = "ema.safetensors" if seed.get("use_ema") else "model.safetensors"
        step = seed.get("step")
        if default_store is None:
            problems.append(f"seeded_from checkpoint for {raw_run!r} requires NOTHINGUP_OBJECT_STORE to be openable")
        elif step is not None:
            key = f"checkpoints/{src_rid}/step-{int(step)}/{want_file}"
            if not default_store.exists(key):
                problems.append(f"missing seeded_from checkpoint in object store: {key}")
        else:
            pfx = f"checkpoints/{src_rid}/"
            list_fn = getattr(default_store, "list_keys", None) or getattr(default_store, "list_prefix", None)
            keys = list_fn(pfx) if callable(list_fn) else []
            has_step = any(k.endswith(f"/{want_file}") and "/step-" in k for k in keys)
            if not has_step:
                problems.append(f"missing seeded_from checkpoint with {want_file} under {pfx}")

    # 2. data.megashards / data.mix cloud prefixes -> manifest.json
    for uri in _iter_data_cloud_uris(spec):
        st = _store_for_uri(uri, store_obj)
        if st is None:
            problems.append(f"cannot open object store for data prefix: {uri}")
            continue
        _, rel_prefix = _split_cloud_uri(uri)
        key = f"{rel_prefix}/manifest.json" if rel_prefix else "manifest.json"
        if not st.exists(key):
            problems.append(f"missing megashard manifest.json in object store: {uri}/manifest.json")

    # 3. rl.prompts_path when cloud URI
    rl = spec.get("rl")
    if isinstance(rl, dict):
        p_uri = rl.get("prompts_path")
        if isinstance(p_uri, str) and p_uri.startswith(("az://", "s3://")):
            st = _store_for_uri(p_uri, store_obj)
            if st is None:
                problems.append(f"cannot open object store for rl.prompts_path: {p_uri}")
            else:
                _, rel_key = _split_cloud_uri(p_uri)
                if not st.exists(rel_key):
                    problems.append(f"missing rl.prompts_path in object store: {p_uri}")

    return problems


def require_voyage_assets(spec: dict, *, store_obj=None, log=lambda *a: None) -> None:
    """Refuse to hire a GPU if any cloud asset referenced by `spec` is missing."""
    problems = check_voyage_assets(spec, store_obj=store_obj)
    if problems:
        raise StoreNotReady("pre-hire asset check failed: " + "; ".join(problems))
    log("charter: pre-hire cloud asset checks passed (seed, manifests, prompts)")


def require(log=lambda *a: None) -> None:
    """Refuse a voyage before anything is hired when the store is not ready."""
    forget()
    why = blocked()
    if why:
        raise StoreNotReady(why)
    if configured():
        log("charter: the object store took a write, a read and a delete with the box's credentials")
