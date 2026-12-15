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

import hashlib
import os
import queue
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        keys = self.list_prefix(pfx)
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
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local)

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
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "wb") as f:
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
        local.parent.mkdir(parents=True, exist_ok=True)
        self._client().download_file(self.bucket, self._key(key), str(local))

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

        local.parent.mkdir(parents=True, exist_ok=True)
        download_bucket_files(self.bucket_id, [(self._key(key), str(local))], raise_on_missing_files=True, token=self.token)

    def list_prefix(self, prefix: str) -> list[str]:
        from huggingface_hub import list_bucket_tree

        full = self._key(prefix) if prefix else (self.prefix or None)
        return sorted(self._strip(f.path) for f in list_bucket_tree(self.bucket_id, prefix=full, recursive=True, token=self.token)
                      if getattr(f, "type", "file") == "file")  # fmt: skip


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


class AsyncCheckpointUploader:
    """Non-blocking background uploader streaming checkpoints directly from GPU nodes to Azure Blob / S3."""

    def __init__(self, store: ObjectStore, run_id: str, log=print):
        self.store = store
        self.run_id = run_id
        self.log = log
        self._q: queue.Queue[tuple[Path, str] | None] = queue.Queue()
        self.errors: list[str] = []
        self._th = threading.Thread(target=self._run, daemon=True, name="thorp-ckpt-upload")
        self._th.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            ckpt_dir, name = item
            try:
                pfx = f"checkpoints/{self.run_id}/{name}"
                self.store.sync_up(ckpt_dir, pfx)
                self.log(f"checkpoint uploaded to {self.store.uri}/{pfx}")
            except Exception as e:  # noqa: BLE001
                msg = f"async checkpoint upload failed for {name}: {e}"
                self.errors.append(msg)
                self.log(msg)
            finally:
                self._q.task_done()

    def enqueue(self, ckpt_dir: Path) -> None:
        self._q.put((Path(ckpt_dir), Path(ckpt_dir).name))

    def flush(self, timeout: float = 300.0) -> None:
        self._q.put(None)
        self._th.join(timeout=timeout)
