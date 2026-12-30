"""Cloud Object Storage abstraction for packed megashards and async durable checkpoints.

Supports:
- **Azure Blob Storage (`az://<container>/<prefix>`)**: primary backend for Thorp (`AZURE_STORAGE_CONNECTION_STRING`
  or `AZURE_STORAGE_ACCOUNT_URL` + `AZURE_STORAGE_SAS_TOKEN` / `DefaultAzureCredential`, with `azcopy` fallback).
- **Cloudflare R2 / S3 (`s3://<bucket>/<prefix>`)**: zero-egress alternative via `boto3` + `AWS_ENDPOINT_URL`.
- **Local filesystem (`file://<path>`)**: hermetic local testing and Mac-to-NAS mirroring.

Configured via `NOTHINGUP_OBJECT_STORE`, e.g.:
    export NOTHINGUP_OBJECT_STORE="az://thorp-data/v22"
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def atomic_target(local: Path):
    """A temporary path beside `local` to download into: renamed over `local` when the block ends well, removed when
    it raises. A failed download used to leave a 0-byte `manifest.json` that the next attempt failed to parse
    (15 December)."""
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(f".{local.name}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        yield tmp
        tmp.replace(local)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class ObjectStore:
    """Minimal uniform interface for content-addressed shard & checkpoint sync."""

    def __init__(self, uri: str):
        self.uri = uri.rstrip("/")

    def _join(self, key: str) -> str:
        return key.lstrip("/")

    def exists(self, key: str) -> bool:
        raise NotImplementedError

    def upload_file(self, local: Path, key: str) -> None:
        raise NotImplementedError

    def upload_files(self, pairs: list[tuple[Path, str]], workers: int = 4) -> None:
        """Upload multiple `(local_path, remote_key)` pairs concurrently (subclasses may batch atomically)."""
        if not pairs:
            return

        def _one(item: tuple[Path, str]) -> None:
            self.upload_file(item[0], item[1])

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pairs)))) as ex:
            list(ex.map(_one, pairs))

    def download_file(self, key: str, local: Path) -> None:
        raise NotImplementedError

    def read_range(self, key: str, start: int, length: int) -> bytes:
        """`length` bytes of the object from byte `start` (one ranged GET), for reading one Parquet row group."""
        raise NotImplementedError

    def size(self, key: str) -> int:
        """The object's size in bytes."""
        raise NotImplementedError

    def list_prefix(self, prefix: str) -> list[str]:
        raise NotImplementedError

    def delete_keys(self, keys: list[str]) -> None:
        raise NotImplementedError

    def sync_up(self, local_dir: Path, prefix: str, workers: int = 8) -> list[str]:
        """Upload all files under `local_dir` to `prefix/`, skipping existing immutable shards when identical."""
        local_dir = Path(local_dir)
        files = sorted(f for f in local_dir.rglob("*") if f.is_file() and not f.name.startswith("."))
        pfx = prefix.strip("/")
        uploaded: list[str] = []

        def _one(f: Path) -> str:
            rel = str(f.relative_to(local_dir)).replace("\\", "/")
            key = f"{pfx}/{rel}" if pfx else rel
            self.upload_file(f, key)
            return key

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(files) or 1))) as ex:
            uploaded = list(ex.map(_one, files))
        return uploaded

    def sync_down(self, prefix: str, local_dir: Path, workers: int = 8, verify_manifest: bool = True) -> list[Path]:
        """Download all files under `prefix/` to `local_dir`, skipping files already present and matching sha256."""
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        pfx = prefix.strip("/")
        # the directory `pfx/`, not the string `pfx`: a listing by raw prefix (Azure, S3, Hugging Face) of `step-100` also
        # returns every key of `step-1000/` and `step-10000/`, and each of those was downloaded into a stray subfolder
        keys = [k for k in self.list_prefix(pfx + "/" if pfx else "") if not pfx or k.startswith(pfx + "/")]
        # Check manifest sha256 map if available locally to skip redundant downloads (e.g. cached volume)
        known_sha: dict[str, str] = {}
        mf = local_dir / "manifest.json"
        if verify_manifest and mf.exists():
            import json

            try:
                for sr in json.loads(mf.read_text(encoding="utf-8")).get("shards") or []:
                    known_sha[sr["name"]] = sr["sha256"]
            except Exception:
                pass

        def _one(key: str) -> Path:
            rel = key[len(pfx) :].lstrip("/") if pfx and key.startswith(pfx) else key.lstrip("/")
            dst = local_dir / rel
            if dst.exists() and rel in known_sha and _sha256(dst) == known_sha[rel]:
                return dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            self.download_file(key, tmp)
            tmp.replace(dst)
            return dst

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(keys) or 1))) as ex:
            return list(ex.map(_one, keys))


class LocalObjectStore(ObjectStore):
    """`file:///path/to/bucket` object store for local tests and NAS mirrors."""

    def __init__(self, uri: str):
        super().__init__(uri)
        raw = uri[len("file://") :] if uri.startswith("file://") else uri
        self.root = Path(raw).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / self._join(key)

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def sizes(self, keys: list[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for k in keys:
            p = self._path(k)
            if p.is_file():
                out[k] = p.stat().st_size
        return out

    def upload_file(self, local: Path, key: str) -> None:
        dst = self._path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        shutil.copy2(local, tmp)
        tmp.replace(dst)

    def download_file(self, key: str, local: Path) -> None:
        src = self._path(key)
        if not src.is_file():
            raise FileNotFoundError(f"object not found: {self.uri}/{key}")
        with atomic_target(local) as tmp:
            shutil.copy2(src, tmp)

    def read_range(self, key: str, start: int, length: int) -> bytes:
        with open(self._path(key), "rb") as f:
            f.seek(start)
            return f.read(length)

    def size(self, key: str) -> int:
        return self._path(key).stat().st_size

    def list_prefix(self, prefix: str) -> list[str]:
        base = self._path(prefix) if prefix else self.root
        if not base.exists():
            return []
        return sorted(str(f.relative_to(self.root)).replace("\\", "/") for f in base.rglob("*") if f.is_file() and not f.name.startswith("."))

    def delete_keys(self, keys: list[str]) -> None:
        for k in keys:
            self._path(k).unlink(missing_ok=True)


class AzureBlobObjectStore(ObjectStore):
    """Azure Blob Storage backend (`az://<container>/<prefix>`).

    Authenticates via `AZURE_STORAGE_CONNECTION_STRING`, or `AZURE_STORAGE_ACCOUNT_URL` (+ optional
    `AZURE_STORAGE_SAS_TOKEN` or `AZURE_STORAGE_KEY`). Uses `azure-storage-blob` when installed, and
    falls back cleanly to `azcopy` for high-throughput multi-Gbps datacenter transfers.
    """

    def __init__(self, uri: str, sas_url: str | None = None):
        """`sas_url` (9 December), when given, is the whole credential: a container link with its read-only key
        (`https://<account>.blob.core.windows.net/<container>?<sas>`), as a hired box is handed it on stdin. It
        must name this store's container."""
        super().__init__(uri)
        rest = uri[len("az://") :].strip("/")
        parts = rest.split("/", 1)
        self.container = parts[0]
        self.prefix = parts[1].strip("/") if len(parts) > 1 else ""
        self._client = None
        self._sas_url = (sas_url or "").strip() or None
        if not self._sas_url:
            env_sas = (os.environ.get("NOTHINGUP_BOX_AZURE_SAS_URL") or "").strip()
            if env_sas:
                from urllib.parse import urlsplit

                if urlsplit(env_sas).path.strip("/").split("/", 1)[0] == self.container:
                    self._sas_url = env_sas
        if self._sas_url:
            from urllib.parse import urlsplit

            path = urlsplit(self._sas_url).path.strip("/")
            if path.split("/", 1)[0] != self.container:
                raise ValueError(f"the box's container link names {path!r}, not this store's container {self.container!r}")

    def _blob_name(self, key: str) -> str:
        k = self._join(key)
        return f"{self.prefix}/{k}" if self.prefix else k

    def _container_client(self):
        if self._client is not None:
            return self._client
        try:
            from azure.storage.blob import ContainerClient  # type: ignore[import-not-found]
        except ImportError as e:
            raise ImportError(
                "Azure Blob backend requires `azure-storage-blob` (uv add azure-storage-blob) or `azcopy` on PATH"
            ) from e
        if self._sas_url:
            self._client = ContainerClient.from_container_url(self._sas_url)
            return self._client
        conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if conn:
            self._client = ContainerClient.from_connection_string(conn, container_name=self.container)
            return self._client
        account_url = os.environ.get("AZURE_STORAGE_ACCOUNT_URL")
        if not account_url:
            raise ValueError("Set AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT_URL for az:// store")
        cred = (
            os.environ.get("AZURE_STORAGE_SAS_TOKEN")
            or os.environ.get("NOTHINGUP_AZURE_SAS")
            or os.environ.get("AZURE_STORAGE_KEY")
        )
        self._client = ContainerClient(account_url=account_url, container_name=self.container, credential=cred)
        return self._client

    def exists(self, key: str) -> bool:
        return self._container_client().get_blob_client(self._blob_name(key)).exists()

    def upload_file(self, local: Path, key: str) -> None:
        bc = self._container_client().get_blob_client(self._blob_name(key))
        with open(local, "rb") as f:
            bc.upload_blob(f, overwrite=True, max_concurrency=8)

    def download_file(self, key: str, local: Path) -> None:
        bc = self._container_client().get_blob_client(self._blob_name(key))
        with atomic_target(local) as tmp, open(tmp, "wb") as f:
            bc.download_blob(max_concurrency=8).readinto(f)

    def read_range(self, key: str, start: int, length: int) -> bytes:
        bc = self._container_client().get_blob_client(self._blob_name(key))
        return bc.download_blob(offset=start, length=length).readall()

    def size(self, key: str) -> int:
        return int(self._container_client().get_blob_client(self._blob_name(key)).get_blob_properties().size)

    def delete_keys(self, keys: list[str]) -> None:
        """Deleted for good (snapshots included); a key already gone is no error."""
        from azure.core.exceptions import ResourceNotFoundError  # type: ignore[import-not-found]

        cc = self._container_client()
        for k in keys:
            try:
                cc.delete_blob(self._blob_name(k), delete_snapshots="include")
            except ResourceNotFoundError:
                pass

    def list_prefix(self, prefix: str) -> list[str]:
        full = self._blob_name(prefix) if prefix else self.prefix
        strip = f"{self.prefix}/" if self.prefix else ""
        out = []
        for b in self._container_client().list_blobs(name_starts_with=full):
            name = str(b.name)
            if strip and name.startswith(strip):
                name = name[len(strip) :]
            out.append(name)
        return sorted(out)

    def azcopy_sync_down(self, prefix: str, local_dir: Path) -> bool:
        """Optional fast-path via `azcopy copy --recursive` when `azcopy` + `AZURE_STORAGE_ACCOUNT_URL` + SAS exist."""
        url = os.environ.get("AZURE_STORAGE_ACCOUNT_URL")
        sas = (os.environ.get("AZURE_STORAGE_SAS_TOKEN") or "").lstrip("?")
        if not (shutil.which("azcopy") and url and sas):
            return False
        blob_pfx = self._blob_name(prefix)
        src = f"{url.rstrip('/')}/{self.container}/{blob_pfx}?{sas}"
        local_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["azcopy", "copy", src, str(local_dir), "--recursive=true"], check=True)
        return True


class S3ObjectStore(ObjectStore):
    """S3-compatible object store (`s3://<bucket>/<prefix>`), supporting Cloudflare R2 via `AWS_ENDPOINT_URL`."""

    def __init__(self, uri: str):
        super().__init__(uri)
        rest = uri[len("s3://") :].strip("/")
        parts = rest.split("/", 1)
        self.bucket = parts[0]
        self.prefix = parts[1].strip("/") if len(parts) > 1 else ""
        self._s3 = None

    def _key(self, key: str) -> str:
        k = self._join(key)
        return f"{self.prefix}/{k}" if self.prefix else k

    def delete_keys(self, keys: list[str]) -> None:
        """Deleted for good, 1,000 to a call (S3's limit); a key already gone is no error. Until 16 December this store had
        none, so the store check, a stale `_COMPLETE` marker's removal and `cloud_keep_last` all failed on s3:// and R2."""
        client = self._client()
        for i in range(0, len(keys), 1000):
            batch = keys[i : i + 1000]
            res = client.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": self._key(k)} for k in batch], "Quiet": True})
            errs = [e for e in (res or {}).get("Errors") or [] if e.get("Code") not in ("NoSuchKey",)]
            if errs:
                raise OSError(f"s3 delete failed for {len(errs)} key(s): {errs[0].get('Code')} {errs[0].get('Message')}")

    def _client(self):
        if self._s3 is not None:
            return self._s3
        import boto3  # type: ignore[import-not-found]

        self._s3 = boto3.client("s3", endpoint_url=os.environ.get("AWS_ENDPOINT_URL") or None)
        return self._s3

    def exists(self, key: str) -> bool:
        try:
            self._client().head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except Exception:
            return False

    def upload_file(self, local: Path, key: str) -> None:
        self._client().upload_file(str(local), self.bucket, self._key(key))

    def download_file(self, key: str, local: Path) -> None:
        with atomic_target(local) as tmp:
            self._client().download_file(self.bucket, self._key(key), str(tmp))

    def read_range(self, key: str, start: int, length: int) -> bytes:
        got = self._client().get_object(Bucket=self.bucket, Key=self._key(key), Range=f"bytes={start}-{start + length - 1}")
        return got["Body"].read()

    def size(self, key: str) -> int:
        return int(self._client().head_object(Bucket=self.bucket, Key=self._key(key))["ContentLength"])

    def list_prefix(self, prefix: str) -> list[str]:
        full = self._key(prefix) if prefix else self.prefix
        strip = f"{self.prefix}/" if self.prefix else ""
        paginator = self._client().get_paginator("list_objects_v2")
        out = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full):
            for obj in page.get("Contents") or []:
                name = str(obj["Key"])
                if strip and name.startswith(strip):
                    name = name[len(strip) :]
                out.append(name)
        return sorted(out)


class HFBucketObjectStore(ObjectStore):
    """A Hugging Face Storage Bucket (`hf://buckets/<namespace>/<bucket>/<prefix>`), 26 November: S3-like, private,
    no git history, read and written through `huggingface_hub` (already a dependency). The token is `token`, else
    HF_TOKEN, else the one `hf auth login` saved on this machine. A free account holds 100 GB private and downloads
    are not billed, which is why the 50m's 62 GB of shards went there rather than to Azure."""

    def __init__(self, uri: str, token: str | None = None):
        super().__init__(uri)
        rest = uri[len("hf://") :].strip("/")
        rest = rest.removeprefix("buckets/")
        parts = rest.split("/", 2)
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"an hf store is hf://buckets/<namespace>/<bucket>[/<prefix>], not {uri!r}")
        self.bucket_id = f"{parts[0]}/{parts[1]}"
        self.prefix = parts[2].strip("/") if len(parts) > 2 else ""
        self.token = token

    def _key(self, key: str) -> str:
        k = self._join(key)
        return f"{self.prefix}/{k}" if self.prefix else k

    def _strip(self, name: str) -> str:
        return name[len(self.prefix) + 1 :] if self.prefix and name.startswith(self.prefix + "/") else name

    def exists(self, key: str) -> bool:
        from huggingface_hub import get_bucket_paths_info

        return any(True for _ in get_bucket_paths_info(self.bucket_id, [self._key(key)], token=self.token))

    def sizes(self, keys: list[str]) -> dict[str, int]:
        """The keys that are in the bucket, with their sizes (one call a thousand keys)."""
        from huggingface_hub import get_bucket_paths_info

        return {self._strip(f.path): int(f.size) for f in get_bucket_paths_info(self.bucket_id, [self._key(k) for k in keys], token=self.token)}

    def _run_with_retry(self, fn, *, retries: int = 3) -> None:
        import time

        delays = (1.0, 3.0, 8.0)
        for attempt in range(retries + 1):
            try:
                fn()
                return
            except ConnectionError as exc:
                if attempt >= retries:
                    if os.environ.get("HTTPS_PROXY") and os.environ.get("SSL_CERT_FILE"):
                        raise ConnectionError(
                            f"{exc} (note: Rust `hf_xet` on macOS verifies against macOS Keychain and ignores "
                            f"SSL_CERT_FILE={os.environ.get('SSL_CERT_FILE')!r} behind HTTPS_PROXY; run `thorp cargo push` "
                            "directly from a native macOS terminal without proxy MITM interception)"
                        ) from exc
                    raise
                time.sleep(delays[min(attempt, len(delays) - 1)])

    def upload_file(self, local: Path, key: str) -> None:
        from huggingface_hub import batch_bucket_files

        self._run_with_retry(
            lambda: batch_bucket_files(self.bucket_id, add=[(str(local), self._key(key))], token=self.token)
        )

    def upload_files(self, pairs: list[tuple[Path, str]], workers: int = 4) -> None:
        """Batch-upload multiple files in one parallel Xet transaction via `batch_bucket_files`."""
        del workers
        if not pairs:
            return
        from huggingface_hub import batch_bucket_files

        add_list = [(str(local), self._key(key)) for local, key in pairs]
        self._run_with_retry(lambda: batch_bucket_files(self.bucket_id, add=add_list, token=self.token))

    def delete_keys(self, keys: list[str]) -> None:
        """Deleted for good (a bucket keeps no history); a key already gone is no error."""
        from huggingface_hub import batch_bucket_files

        for i in range(0, len(keys), 500):
            batch_bucket_files(self.bucket_id, delete=[self._key(k) for k in keys[i : i + 500]], token=self.token)

    def download_file(self, key: str, local: Path) -> None:
        from huggingface_hub import download_bucket_files

        with atomic_target(local) as tmp:
            download_bucket_files(self.bucket_id, [(self._key(key), str(tmp))], raise_on_missing_files=True, token=self.token)

    def list_prefix(self, prefix: str) -> list[str]:
        from huggingface_hub import list_bucket_tree

        full = self._key(prefix) if prefix else (self.prefix or None)
        return sorted(self._strip(f.path) for f in list_bucket_tree(self.bucket_id, prefix=full, recursive=True, token=self.token)
                      if getattr(f, "type", "file") == "file")  # fmt: skip


def open_shard_store() -> ObjectStore | None:
    """The store megashards are read from: `NOTHINGUP_SHARD_STORE`, else `NOTHINGUP_OBJECT_STORE`. The same order
    everywhere (train_common reads it this way): the entry point that tried the object store first sent manifest reads
    to a runs container and got 404s (15 December)."""
    return open_store((os.environ.get("NOTHINGUP_SHARD_STORE") or "").strip() or None)


def open_store(uri: str | None = None) -> ObjectStore | None:
    """Open an `ObjectStore` from `uri` or `NOTHINGUP_OBJECT_STORE`; returns None when unconfigured."""
    target = (uri or os.environ.get("NOTHINGUP_OBJECT_STORE") or "").strip()
    if not target:
        return None
    if target.startswith("az://"):
        return AzureBlobObjectStore(target)
    if target.startswith("s3://"):
        return S3ObjectStore(target)
    if target.startswith("hf://"):
        return HFBucketObjectStore(target)
    if target.startswith("file://") or target.startswith("/"):
        return LocalObjectStore(target)
    raise ValueError(f"unsupported NOTHINGUP_OBJECT_STORE scheme: {target!r} (expected az://, s3://, hf://, or file://)")


# --------------------------------------------------------------------------- committed checkpoints
#
# A checkpoint in the bucket is a directory of files uploaded in parallel, so `state.json` (small) lands long before
# `model.safetensors` and `optimizer.safetensors` (GB). A preemption mid-upload left a step that looked complete to
# a resume (it has a `state.json`) and was not, and the trainer then restarted from step 0 (16 December audit,
# finding 2). A step is committed once every file is up and its size checked: `_COMPLETE` is written last and lists
# each file's size and sha256. A resume trusts only committed steps, verifies them on download, and falls back one
# step at a time.

COMPLETE_MARKER = "_COMPLETE"
LEGACY_REQUIRED = ("state.json", "optimizer.safetensors", "model.safetensors")  # a step written before the marker existed
UPLOAD_FLOOR_BPS = 10e6  # the slowest uplink a flush plans for: 10 MB/s
UPLOAD_RETRY_DELAYS = (2.0, 8.0, 30.0)  # seconds before each retry of a failed checkpoint upload


def checkpoint_files(ckpt_dir: Path) -> list[Path]:
    """The files of a checkpoint directory that are uploaded: everything but dot-files and the marker itself."""
    ckpt_dir = Path(ckpt_dir)
    return sorted(
        f for f in ckpt_dir.rglob("*") if f.is_file() and not f.name.startswith(".") and f.name != COMPLETE_MARKER
    )


def build_manifest(ckpt_dir: Path, step: int) -> dict:
    """What `_COMPLETE` holds: the step and, for every file, its size and sha256."""
    ckpt_dir = Path(ckpt_dir)
    files = {
        str(f.relative_to(ckpt_dir)).replace("\\", "/"): {"bytes": f.stat().st_size, "sha256": _sha256(f)}
        for f in checkpoint_files(ckpt_dir)
    }
    return {"version": 1, "step": int(step), "files": files}


def step_of(name: str) -> int | None:
    """N of a directory name `step-N`; None for anything else (`step-N.tmp`, `.step-N.pruned`)."""
    if name.startswith("step-") and name[5:].isdigit():
        return int(name[5:])
    return None


def verify_checkpoint_dir(local: Path, manifest: dict | None) -> str | None:
    """Why a local checkpoint directory is not usable (None when it is). With a manifest: every file it lists is
    there with its size and sha256. Without one (a step written before the marker): the files a resume reads."""
    local = Path(local)
    if manifest is None:
        missing = [n for n in LEGACY_REQUIRED if not (local / n).is_file()]
        return f"missing {', '.join(missing)}" if missing else None
    for rel, meta in (manifest.get("files") or {}).items():
        f = local / rel
        if not f.is_file():
            return f"{rel} is missing"
        if f.stat().st_size != int(meta["bytes"]):
            return f"{rel} is {f.stat().st_size} bytes, the manifest says {meta['bytes']}"
        if _sha256(f) != meta["sha256"]:
            return f"{rel} does not match its sha256"
    for n in LEGACY_REQUIRED:
        if n not in (manifest.get("files") or {}):
            return f"the manifest lists no {n}"
    return None


def resume_candidates(store: ObjectStore, run_id: str) -> list[tuple[int, bool]]:
    """`(step, committed)` for the checkpoints of a run in the bucket, the ones to try first first: every committed
    step, newest first, then (only when none is committed) steps written before the marker existed whose required
    files are all there, newest first. A newer step without the marker beside a committed one is a half upload and
    is never offered."""
    prefix = f"checkpoints/{run_id}/"
    by_step: dict[int, set[str]] = {}
    for k in store.list_prefix(prefix):
        rel = k[len(prefix) :] if k.startswith(prefix) else k
        parts = rel.split("/")
        n = step_of(parts[0]) if len(parts) == 2 else None
        if n is not None:
            by_step.setdefault(n, set()).add(parts[1])
    committed = sorted((n for n, f in by_step.items() if COMPLETE_MARKER in f), reverse=True)
    if committed:
        return [(n, True) for n in committed]
    legacy = sorted((n for n, f in by_step.items() if all(r in f for r in LEGACY_REQUIRED)), reverse=True)
    return [(n, False) for n in legacy]


def read_manifest(store: ObjectStore, run_id: str, step: int) -> dict:
    """The `_COMPLETE` of a committed step. Raises when it cannot be read."""
    key = f"checkpoints/{run_id}/step-{step}/{COMPLETE_MARKER}"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / COMPLETE_MARKER
        store.download_file(key, tmp)
        return json.loads(tmp.read_text(encoding="utf-8"))


def pull_checkpoint(store: ObjectStore, run_id: str, root: Path, log=print, step: int | None = None) -> Path | None:
    """Bring one checkpoint of a run from the bucket into `root/step-N` and return it (None when none is usable).

    With `step`, that step only; else the newest usable one. Only a committed step counts (`_COMPLETE` written after
    every file): it is downloaded beside the real name, checked against the manifest's sizes and sha256, and renamed
    into place. One that fails is skipped and the next older one tried (when no `step` was asked for), so a preemption
    mid-upload costs one checkpoint interval, never the run. Steps written before the marker existed are used only
    when no committed step is there."""
    try:
        candidates = resume_candidates(store, run_id)
    except Exception as e:  # noqa: BLE001
        log(f"cloud checkpoint lookup skipped ({e.__class__.__name__}: {e})")
        return None
    if step is not None:
        candidates = [(n, c) for n, c in candidates if n == int(step)]
    prefix = f"checkpoints/{run_id}/"
    root = Path(root)
    for n, committed in candidates:
        dst = root / f"step-{n}"
        tmp = root / f".step-{n}.pulling"
        try:
            manifest = read_manifest(store, run_id, n) if committed else None
            shutil.rmtree(tmp, ignore_errors=True)
            store.sync_down(f"{prefix}step-{n}", tmp)
            (tmp / COMPLETE_MARKER).unlink(missing_ok=True)
            why = verify_checkpoint_dir(tmp, manifest)
            if why is not None:
                raise ValueError(why)
            if dst.exists():
                shutil.rmtree(dst)  # a local copy that was not usable
            root.mkdir(parents=True, exist_ok=True)
            tmp.rename(dst)
            log(f"pulled cloud checkpoint {dst.name} from {store.uri}" + ("" if committed else " (no marker: written before commits)"))
            return dst
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(tmp, ignore_errors=True)
            log(f"cloud checkpoint step-{n} skipped ({e.__class__.__name__}: {e})" + ("; trying an older one" if step is None else ""))
    if candidates:
        log("no cloud checkpoint was usable" + ("" if step is not None else ": starting from the beginning"))
    return None


def pull_newer_checkpoint(store: ObjectStore, run_id: str, root: Path, local_step: int | None, log=print) -> Path | None:
    """Bring the bucket's newest committed step into `root` when it is newer than the checkpoint already on this disk
    (`local_step`, or None for none), and return it; None when the local one is as new or newer, or the bucket has nothing
    newer. A box resumed after a preemption is carried the home's last checkpoint, which can be thousands of steps older than
    what the first box committed to the bucket: resuming from it would roll the run back and overwrite newer checkpoints."""
    try:
        steps = committed_steps(store, run_id)
    except Exception as e:  # noqa: BLE001
        log(f"cloud checkpoint lookup skipped ({e.__class__.__name__}: {e})")
        return None
    if not steps or (local_step is not None and steps[-1] <= local_step):
        return None
    if local_step is not None:
        log(f"the bucket holds step-{steps[-1]}, newer than this disk's step-{local_step}: resuming from the bucket's")
    for n in reversed(steps):  # newest first; one that fails its checksum is skipped for the next newer than the disk's
        if local_step is not None and n <= local_step:
            break
        got = pull_checkpoint(store, run_id, root, log, step=n)
        if got is not None:
            return got
    if local_step is not None:
        log(f"no committed step newer than this disk's step-{local_step} was usable: resuming from it")
    return None


def committed_steps(store: ObjectStore, run_id: str) -> list[int]:
    """The committed steps of a run in the bucket, oldest first."""
    return sorted(n for n, committed in resume_candidates(store, run_id) if committed)


def delete_step(store: ObjectStore, run_id: str, step: int) -> int:
    """Remove one step from the bucket: its marker first, so a half-deleted step never looks committed. Returns the
    files removed."""
    pfx = f"checkpoints/{run_id}/step-{int(step)}/"
    keys = store.list_prefix(pfx)
    marker = [k for k in keys if k.endswith("/" + COMPLETE_MARKER)]
    if marker:
        store.delete_keys(marker)
    rest = [k for k in keys if k not in marker]
    if rest:
        store.delete_keys(rest)
    return len(keys)


# Checkpoints queued or uploading, or whose upload failed: a local copy of one is the only copy, so retention
# must not prune it. Keyed by run id; read by `unconfirmed_steps`.
_UNCONFIRMED: dict[str, dict[str, Path]] = {}
_UNCONFIRMED_LOCK = threading.Lock()


def unconfirmed_steps(run_id: str) -> set[int]:
    """The steps of a run whose upload to the bucket is not yet committed."""
    with _UNCONFIRMED_LOCK:
        names = list((_UNCONFIRMED.get(run_id) or {}).keys())
    return {n for n in (step_of(x) for x in names) if n is not None}


class AsyncCheckpointUploader:
    """Non-blocking background uploader streaming checkpoints directly from GPU nodes to Azure Blob / S3.

    A checkpoint counts as uploaded only when `_COMPLETE` is in the bucket: every file is sent (retried with back-off
    when the line drops), each size is checked, and the marker is written last. Until then the local copy is
    protected from retention (`unconfirmed_steps`), and a failed one is queued again with the next checkpoint."""

    def __init__(self, store: ObjectStore, run_id: str, log=print, sleep=time.sleep, retry_delays=UPLOAD_RETRY_DELAYS,
                 keep_last: int | None = None, keep_every: int = 0):  # fmt: skip
        self.keep_last, self.keep_every = (max(1, int(keep_last)) if keep_last else None), int(keep_every or 0)
        self.store = store
        self.run_id = run_id
        self.log = log
        self._sleep = sleep
        self._delays = tuple(retry_delays)
        self._q: queue.Queue[tuple[Path, str] | None] = queue.Queue()
        self._cv = threading.Condition()
        self._inflight = 0  # queued or uploading
        self._active_names: set[str] = set()  # currently queued or uploading (dedup guard)
        self._committed_names: set[str] = set()  # already committed by this uploader instance
        self._failed: dict[str, Path] = {}  # out of retries; queued again on the next enqueue
        self.errors: list[str] = []
        self.committed: list[str] = []
        self._th = threading.Thread(target=self._run, daemon=True, name="thorp-ckpt-upload")
        self._th.start()

    # ---- the worker
    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            ckpt_dir, name = item
            ok = False
            try:
                ok = self._upload(ckpt_dir, name)
            except Exception as e:  # noqa: BLE001 - never takes the voyage down
                msg = f"async checkpoint upload failed for {name}: {e.__class__.__name__}: {e}"
                self.errors.append(msg)
                self.log(msg)
            finally:
                with self._cv:
                    self._inflight -= 1
                    self._active_names.discard(name)
                    if ok:
                        self._committed_names.add(name)
                        self._failed.pop(name, None)
                        self._forget(name)
                    else:
                        self._failed[name] = ckpt_dir
                    self._cv.notify_all()
                self._q.task_done()

    def _upload(self, ckpt_dir: Path, name: str) -> bool:
        step = step_of(name)
        pfx = f"checkpoints/{self.run_id}/{name}"
        marker = f"{pfx}/{COMPLETE_MARKER}"
        if step is None or not Path(ckpt_dir).is_dir():
            raise FileNotFoundError(f"{ckpt_dir} is not a checkpoint directory")
        # a marker left by an earlier voyage over the same step would call half-sent files complete
        with contextlib.suppress(Exception):
            self.store.delete_keys([marker])
        manifest = build_manifest(ckpt_dir, step)
        files = checkpoint_files(ckpt_dir)
        sent: set[str] = set()
        last: Exception | None = None
        for attempt in range(len(self._delays) + 1):
            try:
                todo = [(f, f"{pfx}/{str(f.relative_to(ckpt_dir)).replace(chr(92), '/')}") for f in files]
                todo = [(f, k) for f, k in todo if k not in sent]
                self.store.upload_files(todo, workers=8)
                sent.update(k for _, k in todo)
                self._check_sizes(manifest, pfx)
                self._write_marker(ckpt_dir, manifest, marker)
                self.committed.append(name)
                self.log(f"checkpoint committed to {self.store.uri}/{pfx} ({len(files)} files)")
                self._prune_cloud(step)
                return True
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < len(self._delays):
                    delay = self._delays[attempt]
                    self.log(f"checkpoint upload of {name} failed ({e.__class__.__name__}: {e}); retrying in {delay:.0f}s")
                    sent.clear()  # a failed size check means a file is not what was sent: send them all again
                    self._sleep(delay)
        msg = f"async checkpoint upload failed for {name} after {len(self._delays) + 1} tries: {last}"
        self.errors.append(msg)
        self.log(msg)
        return False

    def _prune_cloud(self, newest: int) -> None:
        """Delete committed steps the spec's cloud retention does not keep, after a step is committed. Opt-in
        (`checkpoint.cloud_keep_last`): with none set nothing is ever deleted from the bucket. Kept besides the newest
        `keep_last`: every multiple of `keep_every`, every plateau and phase-boundary step (their `state.json` says), and
        any step not yet committed. Never raises."""
        if self.keep_last is None:
            return
        try:
            steps = committed_steps(self.store, self.run_id)
            keep = set(steps[-self.keep_last :]) | {newest} | unconfirmed_steps(self.run_id)
            if self.keep_every:
                keep |= {n for n in steps if n % self.keep_every == 0}
            for n in [n for n in steps if n not in keep]:
                if self._special(n):
                    continue
                delete_step(self.store, self.run_id, n)
                self.log(f"checkpoint step-{n} deleted from the bucket (cloud_keep_last {self.keep_last})")
        except Exception as e:  # noqa: BLE001
            self.log(f"cloud checkpoint pruning skipped ({e.__class__.__name__}: {e})")

    def _special(self, step: int) -> bool:
        """A plateau or phase-boundary step: the parents later voyages branch from, never pruned."""
        try:
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "state.json"
                self.store.download_file(f"checkpoints/{self.run_id}/step-{step}/state.json", f)
                st = json.loads(f.read_text(encoding="utf-8"))
            return bool(st.get("plateau") or st.get("phase_boundary"))
        except Exception:  # noqa: BLE001 - what cannot be read is kept
            return True

    def _check_sizes(self, manifest: dict, pfx: str) -> None:
        for rel, meta in manifest["files"].items():
            try:
                got = self.store.size(f"{pfx}/{rel}")
            except NotImplementedError:
                return  # a store that cannot say: its upload raising is all there is to go on
            if got != int(meta["bytes"]):
                raise OSError(f"{rel} is {got} bytes in the bucket, {meta['bytes']} here")

    def _write_marker(self, ckpt_dir: Path, manifest: dict, key: str) -> None:
        tmp = Path(ckpt_dir).parent / f".{Path(ckpt_dir).name}.{COMPLETE_MARKER}.{os.getpid()}.tmp"
        try:
            tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            self.store.upload_file(tmp, key)
        finally:
            tmp.unlink(missing_ok=True)

    # ---- the caller's side
    def _forget(self, name: str) -> None:
        with _UNCONFIRMED_LOCK:
            (_UNCONFIRMED.get(self.run_id) or {}).pop(name, None)

    def enqueue(self, ckpt_dir: Path) -> None:
        ckpt_dir = Path(ckpt_dir)
        name = ckpt_dir.name
        to_put: list[tuple[Path, str]] = []
        with self._cv:
            again = [
                (d, n)
                for n, d in self._failed.items()
                if n != name and n not in self._active_names and n not in self._committed_names and d.is_dir()
            ]
            self._failed.clear()
            for d, n in again:
                self._active_names.add(n)
                self._inflight += 1
                to_put.append((d, n))
            if name not in self._active_names and name not in self._committed_names:
                self._active_names.add(name)
                self._inflight += 1
                to_put.append((ckpt_dir, name))
        for d, n in to_put:
            with _UNCONFIRMED_LOCK:
                _UNCONFIRMED.setdefault(self.run_id, {})[n] = d
            self._q.put((d, n))

    def pending_bytes(self) -> int:
        with _UNCONFIRMED_LOCK:
            dirs = list((_UNCONFIRMED.get(self.run_id) or {}).values())
        total = 0
        for d in dirs:
            try:
                total += sum(f.stat().st_size for f in checkpoint_files(d))
            except OSError:
                pass
        return total

    def flush_timeout(self) -> float:
        """Seconds a flush waits: the bytes still to send at 10 MB/s, doubled, and a minute, never under 5 min."""
        return max(300.0, 2 * self.pending_bytes() / UPLOAD_FLOOR_BPS + 60.0)

    def flush(self, timeout: float | None = None) -> bool:
        """Wait until every queued checkpoint is committed. True when all are; False when one failed or the wait
        ran out (it is logged, and its local copy stays). The worker keeps running: a later `enqueue` still works."""
        wait = self.flush_timeout() if timeout is None else timeout
        deadline = time.monotonic() + wait
        with self._cv:
            while self._inflight > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cv.wait(left)
            ok = self._inflight == 0 and not self._failed
            failed = sorted(self._failed)
            busy = self._inflight
        if not ok:
            self.log(
                f"checkpoint flush: not committed ({'still uploading' if busy else 'failed: ' + ', '.join(failed)}); "
                "their local copies stay"
            )
        return ok

    def close(self) -> None:
        self._q.put(None)
        self._th.join(timeout=5)
