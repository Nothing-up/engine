"""A voyage's shards by way of a bucket, organised by tokeniser and content scope (upgraded December 2026).

Shards are determined strictly by `(tokeniser_id, document_id)` — not by model parameter size — so models sharing a
tokeniser (for example Edith Cowan 70M Base B and Fred Emery 300M on Unified 32k `byte-bpe-32k-6f872e7d723c`) share
100% of their bucket chunks with zero duplicate uploads or storage.

Bucket directory hierarchy under `<store>` (e.g. `hf://buckets/nothing-up/thorp-shards`):
  - `cargo/chunks/<tokeniser_folder>/<licence_group>/<scope>/<leaf>-<slot:03d>-<sha256[:16]>.tar.zst`
      e.g. `cargo/chunks/byte-bpe-32k-6f872e7d723c/commercial-clean/english/english-000-4c91b02a7d81e503.tar.zst`
           `cargo/chunks/byte-bpe-32k-6f872e7d723c/commercial-attributed/knowledge/knowledge-002-91a4d7c820f31b9e.tar.zst`
           `cargo/chunks/byte-bpe-32k-6f872e7d723c/commercial-clean/core-systems/core-systems-001-77a9e013c54b9081.tar.zst`
           `cargo/chunks/byte-bpe-32k-6f872e7d723c/commercial-clean/vertical-robotics/vertical-robotics-000-8f3a19c2e4b01122.tar.zst`
           `cargo/chunks/byte-bpe-32k-6f872e7d723c/research-only/knowledge/knowledge-000-1122334455667788.tar.zst`
  - `cargo/manifests/<run_id>.json` (canonical pull manifest read by boxes)
  - `cargo/manifests/<tokeniser_folder>/<label>--<run_id[:12]>.json` (human-browsable manifest index per tokeniser)

Key ROI invariants:
  1. **Tokeniser + content-scope isolation**: browsing `cargo/chunks/` shows immediately which tokeniser and which
     wing or vertical pack every chunk belongs to, and adding books to `skills` or `vertical-robotics` never dirties
     chunks in `english` or `knowledge`.
  2. **Deterministic per-scope slot modulus**: each scope uses a fixed chunk count (`16` for large wings, `4` for
     verticals/core/conversation, `2` for character/user packs) so small packs never shatter into 64 tiny files and a
     book never moves to another slot when its wing grows.
  3. **Deterministic `zstd -3` stream compression (`.tar.zst`)**: cuts `.npy` shard logical storage & wire transfer by
     ~45%–68% (fitting 70M Base B + 300M + all verticals well inside 100 GB) while streaming straight into `tarfile`
     on box unpack with zero temporary uncompressed `.tar` on disk; legacy `.tar` chunks remain fully supported.
  4. **Parallel build, batched Xet upload, and concurrent box pull**: `push` packs chunks across CPU cores, checks
     remote presence in a single `sizes()` batch call, and uploads missing chunks in parallel Xet batches; `pull`
     downloads, SHA-256-verifies, and unpacks chunks concurrently across worker threads.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from nothingup.kernel import object_store, paths

CHUNKS = 8  # default deterministic slot modulus per (licence_group, scope) for major wings (`english`, `knowledge`, `skills`)
CHUNK_KEYS = "cargo/chunks"
MANIFEST_KEYS = "cargo/manifests"

POSTURE_TO_LICENCE_GROUP: dict[str, str] = {
    "commercial_clean": "commercial-clean",
    "commercial_attributed": "commercial-attributed",
    "non_commercial": "research-only",
    "unprovenanced": "unprovenanced",
}
VALID_LICENCE_GROUPS: frozenset[str] = frozenset(POSTURE_TO_LICENCE_GROUP.values())

KNOWN_TOKENISER_FOLDERS: dict[str, str] = {
    "6f872e7d723cfafef392de49e0d53a0bbfb35ba2": "byte-bpe-32k-6f872e7d723c",
    "db9a6d2a98224071d28050d77512c4e15b529114": "spm-bpe-16k-db9a6d2a9822",
    "bc5c5da51c101c01e540b47fb8d539ac465deb1d": "spm-bpe-8k-bc5c5da51c10",
    "276c192f6fe73b4465d13175e60a6956f8767d2a": "spm-bpe-2k-276c192f6fe7",
}

_TOKENISER_FOLDER_CACHE: dict[str, str] = dict(KNOWN_TOKENISER_FOLDERS)
_SAFE_SEG_RE = re.compile(r"[^a-zA-Z0-9._@-]+")
_DB_DOWN_UNTIL: float = 0.0


def store_uri() -> str:
    """The shard store, or "" when none is set (the charter then carries shards by tar, as before)."""
    uri = (os.environ.get("NOTHINGUP_SHARD_STORE") or "").strip()
    if uri:
        return uri
    f = paths.data_dir() / "shard-store"
    return f.read_text(encoding="utf-8").strip() if f.is_file() else ""


def folder_of(spec: dict) -> str:
    """Human model-size label of a spec ("50m@c22" -> "70m"), retained for display/reporting."""
    from nothingup.kernel.models import sizes

    k = str((spec.get("chartered") or {}).get("size") or str(spec.get("name") or "").split("@", 1)[0])
    k = sizes.key(k)
    return sizes.SHOWN.get(k, k) or "other"


def tokeniser_folder(tok_id: str) -> str:
    """Human-readable, collision-free folder slug for `tok_id` (e.g. `byte-bpe-32k-6f872e7d723c`)."""
    global _DB_DOWN_UNTIL
    tid = (tok_id or "").strip()
    if not tid:
        return "tok-unknown"
    cached = _TOKENISER_FOLDER_CACHE.get(tid)
    if cached:
        return cached
    slug: str | None = None
    if time.monotonic() >= _DB_DOWN_UNTIL:
        try:
            from sqlalchemy import text

            from nothingup.viable import store

            with store.session() as s:
                row = s.execute(
                    text("SELECT preset_key, kind, vocab_size FROM library.tokenisers WHERE id = :id"),
                    {"id": tid},
                ).first()
                if row:
                    preset = _SAFE_SEG_RE.sub("-", str(row[0] or "").strip().lower()).strip("-")
                    if preset:
                        slug = f"{preset}-{tid[:12]}"
                    else:
                        kind = _SAFE_SEG_RE.sub("-", str(row[1] or "tok").strip().lower()).strip("-")
                        vocab_k = max(1, int(row[2] or 0) // 1024)
                        slug = f"{kind}-{vocab_k}k-{tid[:12]}"
        except Exception:  # noqa: BLE001 - offline/unit-test fallback
            _DB_DOWN_UNTIL = time.monotonic() + 30.0
            slug = None
    if not slug:
        clean_tid = _SAFE_SEG_RE.sub("-", tid[:12]).strip("-") or "unknown"
        slug = f"tok-{clean_tid}"
    _TOKENISER_FOLDER_CACHE[tid] = slug
    return slug


def push_uri(spec: dict, base: str | None = None) -> str:
    """Unified bucket root where voyages push shards (isolated inside `cargo/chunks/<tokeniser_folder>/<scope>/`)."""
    del spec  # tokeniser & scope subdirectories live inside `cargo/chunks/`, enabling cross-size deduplication
    return (base if base is not None else store_uri()).rstrip("/")


def voyage_uri(rid: str) -> str:
    """The store this voyage was pushed to (its manifest says, supporting legacy `/70m` pushes), else `store_uri()`."""
    return str((local_manifest(rid) or {}).get("store") or "") or store_uri()


def used_for(rid: str) -> bool:
    """Whether this voyage takes its shards from the bucket: a store is set and the voyage was pushed (`thorp cargo push`)."""
    return bool(store_uri()) and local_manifest(rid) is not None


def box_token(uri: str | None = None) -> str:
    """The read-only key the box pulls with ("" when there is none), by the kind of store it pulls from (`uri`, else
    the configured store). Hugging Face: a read-only token (NOTHINGUP_BOX_HF_TOKEN or data/secrets/hf-box-token). Azure
    (9 December): a container link with a read-and-list key, `https://<account>.blob.core.windows.net/<container>?<sas>`
    (NOTHINGUP_BOX_AZURE_SAS_URL or data/secrets/azure-box-sas-url)."""
    uri = uri if uri is not None else store_uri()
    env, name = ("NOTHINGUP_BOX_AZURE_SAS_URL", "azure-box-sas-url") if uri.startswith("az://") else ("NOTHINGUP_BOX_HF_TOKEN", "hf-box-token")
    tok = (os.environ.get(env) or "").strip()
    if tok:
        return tok
    f = paths.data_dir() / "secrets" / name
    return f.read_text(encoding="utf-8").strip() if f.is_file() else ""


def needs_box_token(uri: str) -> bool:
    """Whether a box needs a key handed to it to pull from `uri`: the cloud stores do, a `file://` store does not."""
    return uri.startswith(("hf://", "az://"))


def open_store(uri: str | None = None, token: str | None = None) -> object_store.ObjectStore | None:
    uri = uri if uri is not None else store_uri()
    if not uri:
        return None
    if uri.startswith("hf://"):
        return object_store.HFBucketObjectStore(uri, token=token or None)
    if uri.startswith("az://") and token:  # the box: its container link is the whole credential
        return object_store.AzureBlobObjectStore(uri, sas_url=token)
    return object_store.open_store(uri)


def in_bucket(rel: str, tok_id: str) -> bool:
    """A data/ file the bucket carries: a book's shard or byte count under the voyage's tokeniser."""
    return rel.startswith(f"shards/{tok_id}/")


def _clean_scope(scope: str) -> str:
    parts = [_SAFE_SEG_RE.sub("-", seg.strip().lower()).strip("-") for seg in (scope or "").split("/")]
    parts = [p for p in parts if p and p not in (".", "..")]
    return "/".join(parts) or "general"


def _clean_label(label: str) -> str:
    cleaned = _SAFE_SEG_RE.sub("-", (label or "").strip()).strip("-")
    return cleaned[:96] or "voyage"


def chunks_for_scope(scope: str) -> int:
    """Deterministic slot modulus for `(licence_group, scope)` so books never shift slots while avoiding tiny shard files."""
    s = _clean_scope(scope)
    if s in ("english", "knowledge", "skills", "general"):
        return CHUNKS  # 8 per licence tier (~16 max across commercial-clean + commercial-attributed)
    if s == "character" or s.startswith("users/"):
        return 1
    if s in ("conversation", "core-systems") or s.startswith(("vertical-", "taught-")):
        return 2
    return 2


def chunk_of(rel: str, n: int = CHUNKS) -> int:
    book = Path(rel).name.split(".", 1)[0]
    return int(hashlib.sha1(book.encode()).hexdigest()[:8], 16) % max(1, int(n))


def _clean_licence_group(licence_group: str) -> str:
    raw = (licence_group or "").strip().lower()
    if raw in POSTURE_TO_LICENCE_GROUP:
        return POSTURE_TO_LICENCE_GROUP[raw]
    cleaned = _SAFE_SEG_RE.sub("-", raw).strip("-")
    if cleaned in VALID_LICENCE_GROUPS:
        return cleaned
    return "commercial-clean"


def chunk_key(tok_id: str, licence_group: str, scope: str, slot: int, sha256: str, ext: str = ".tar.zst") -> str:
    tdir = tokeniser_folder(tok_id)
    lgrp = _clean_licence_group(licence_group)
    cscope = _clean_scope(scope)
    leaf = cscope.rsplit("/", 1)[-1]
    return f"{CHUNK_KEYS}/{tdir}/{lgrp}/{cscope}/{leaf}-{int(slot):03d}-{sha256[:16]}{ext}"


def manifest_label_key(tok_id: str, rid: str, label: str | None) -> str | None:
    if not label:
        return None
    tdir = tokeniser_folder(tok_id)
    clabel = _clean_label(label)
    stem = clabel if clabel == rid or rid.startswith(clabel) else f"{clabel}--{rid[:12]}"
    return f"{MANIFEST_KEYS}/{tdir}/{stem}.json"


def _parse_shard_rel(rel: str) -> tuple[str, str]:
    """Return `(tok_id, doc_id)` from `shards/<tok_id>/<doc_id>.<ext>`, or `('unknown', stem)`."""
    parts = str(rel).split("/")
    if len(parts) >= 3 and parts[0] == "shards":
        tok_id = parts[1]
        doc_id = parts[2].split(".", 1)[0]
        return tok_id, doc_id
    return "unknown", Path(rel).name.split(".", 1)[0]


def resolve_metadata(
    rels: list[str],
    *,
    scopes: dict[str, str] | None = None,
    licence_groups: dict[str, str] | None = None,
    default_scope: str = "general",
    default_licence_group: str = "commercial-clean",
) -> dict[str, tuple[str, str]]:
    """Map each `rel` to `(licence_group, scope)` from `library.documents JOIN library.licences`."""
    global _DB_DOWN_UNTIL
    exp_scopes = dict(scopes or {})
    exp_lics = dict(licence_groups or {})
    doc_ids: set[str] = set()
    rel_docs: dict[str, str] = {}
    for r in rels:
        _, did = _parse_shard_rel(r)
        rel_docs[r] = did
        need_sc = r not in exp_scopes and did not in exp_scopes
        need_lg = r not in exp_lics and did not in exp_lics
        if need_sc or need_lg:
            doc_ids.add(did)

    db_scopes: dict[str, str] = {}
    db_lics: dict[str, str] = {}
    if doc_ids and time.monotonic() >= _DB_DOWN_UNTIL:
        try:
            from sqlalchemy import text

            from nothingup.viable import store

            doc_list = sorted(doc_ids)
            with store.session() as s:
                for i in range(0, len(doc_list), 10000):
                    batch = doc_list[i : i + 10000]
                    rows = s.execute(
                        text(
                            """
                            SELECT d.id, d.collection, d.wing, l.posture
                            FROM library.documents d
                            LEFT JOIN library.licences l ON l.id = d.licence_id
                            WHERE d.id = ANY(:ids)
                            """
                        ),
                        {"ids": batch},
                    ).fetchall()
                    for did, col, wing, posture in rows:
                        did_s = str(did)
                        col_s = str(col or "").strip().lower()
                        wing_s = str(wing or "").strip().lower()
                        if col_s == "core-systems" or col_s.startswith(("vertical-", "taught-")):
                            db_scopes[did_s] = _clean_scope(col_s)
                        elif wing_s:
                            db_scopes[did_s] = _clean_scope(wing_s)
                        pos_s = str(posture or "").strip().lower()
                        if pos_s in POSTURE_TO_LICENCE_GROUP:
                            db_lics[did_s] = POSTURE_TO_LICENCE_GROUP[pos_s]
                        else:
                            db_lics[did_s] = "unprovenanced"
        except Exception:  # noqa: BLE001 - offline / hermetic unit tests fall back to defaults
            _DB_DOWN_UNTIL = time.monotonic() + 30.0

    fb_scope = _clean_scope(default_scope)
    fb_lg = _clean_licence_group(default_licence_group)
    out: dict[str, tuple[str, str]] = {}
    for r in rels:
        did = rel_docs[r]
        sc = _clean_scope(exp_scopes.get(r) or exp_scopes.get(did) or db_scopes.get(did) or fb_scope)
        lg = _clean_licence_group(exp_lics.get(r) or exp_lics.get(did) or db_lics.get(did) or fb_lg)
        out[r] = (lg, sc)
    return out


def _record_path(rid: str) -> Path:
    return paths.data_dir() / "charter" / "bucket" / f"{rid}.json"


def local_manifest(rid: str) -> dict | None:
    p = _record_path(rid)
    try:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # Stateless cloud coordinator fallback: pull cargo/manifests/<rid>.json from the configured cloud shard store.
    uri = store_uri()
    if not uri:
        return None
    tok = box_token(uri)
    if needs_box_token(uri) and not tok:
        return None
    try:
        st = open_store(uri, token=tok or None)
        if st is None:
            return None
        key = f"{MANIFEST_KEYS}/{rid}.json"
        if not st.exists(key):
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        st.download_file(key, p)
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _signature(root: Path, rels: list[str], licence_group: str = "", scope: str = "", codec: str = "") -> str:
    """Names, sizes, mtimes, licence_group, scope & codec: a chunk matching its last push is never repacked."""
    h = hashlib.sha1()
    if licence_group or scope or codec:
        h.update(f"#lg={licence_group}\0scope={scope}\0codec={codec}\n".encode())
    for r in rels:
        st = (root / r).stat()
        h.update(f"{r}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _tar(root: Path, rels: list[str], out: Path) -> None:
    """The same files always make the same bytes: sorted, no times, owners or modes of their own."""
    with tarfile.open(out, "w", format=tarfile.GNU_FORMAT) as tf:
        for r in rels:
            p = root / r
            ti = tarfile.TarInfo(r)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = p.stat().st_size, 0, 0o644, 0, 0, "", ""
            with open(p, "rb") as f:
                tf.addfile(ti, f)


def _select_codec(codec: str = "auto") -> str:
    if codec == "tar":
        return "tar"
    if codec in ("auto", "zstd") and shutil.which("zstd"):
        return "zstd"
    if codec == "zstd":
        raise RuntimeError("zstd compression requested but `zstd` binary was not found on PATH")
    return "tar"


def _pack_chunk(root: Path, rels: list[str], out_stem: Path, codec: str) -> tuple[Path, str]:
    """Write deterministic `.tar.zst` (when `codec == 'zstd'`) or `.tar`, returning `(archive_path, ext)`."""
    raw_tar = out_stem.with_suffix(".tar")
    _tar(root, rels, raw_tar)
    if codec == "zstd":
        zst_path = out_stem.with_suffix(".tar.zst")
        subprocess.run(["zstd", "-3", "-q", "-f", "--rm", str(raw_tar), "-o", str(zst_path)], check=True)
        return zst_path, ".tar.zst"
    return raw_tar, ".tar"


def _unpack_chunk(archive: Path, data_dir: Path) -> None:
    """Extract `.tar.zst` (streaming `zstd -d` straight into `tarfile` with `filter='data'`) or `.tar`."""
    name = archive.name
    if name.endswith(".tar.zst") or name.endswith(".zst"):
        zstd_bin = shutil.which("zstd")
        if not zstd_bin:
            raise RuntimeError(f"cannot unpack {name}: `zstd` binary is not installed on PATH")
        proc = subprocess.Popen([zstd_bin, "-d", "-q", "-c", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdout is not None
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                tf.extractall(data_dir, filter="data")
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
        stderr = (proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "").strip()
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd decompression failed on {name} (exit {rc}): {stderr[:240]}")
        return
    with tarfile.open(archive, mode="r:*") as tf:
        tf.extractall(data_dir, filter="data")


def files_of(root: Path, rels: list[str]) -> list[list]:
    return [[r, (root / r).stat().st_size] for r in sorted(rels)]


def _existing_keys(store: object_store.ObjectStore, keys: list[str]) -> set[str]:
    if not keys:
        return set()
    if hasattr(store, "sizes"):
        return set(store.sizes(keys))
    return {k for k in keys if store.exists(k)}


def push(
    rid: str,
    root: Path,
    rels: list[str],
    store: object_store.ObjectStore,
    log=print,
    base: str | None = None,
    *,
    label: str | None = None,
    default_scope: str = "general",
    default_licence_group: str = "commercial-clean",
    scopes: dict[str, str] | None = None,
    licence_groups: dict[str, str] | None = None,
    allowed_licence_groups: set[str] | None = None,
    codec: str = "auto",
    pack_workers: int = 4,
    upload_batch: int = 4,
) -> dict:
    """Pack `rels` (relative to `root`, `data/`) into `tokeniser/licence_group/scope` `.tar.zst` chunks and upload."""
    root = Path(root)
    rels = sorted(set(rels))
    chosen_codec = _select_codec(codec)
    prev_manifest = local_manifest(rid) or {}
    before = {c.get("signature"): c for c in (prev_manifest.get("chunks") or []) if c.get("signature")}

    reused: list[dict] = []
    if base:
        bm = local_manifest(base) or {}
        base_chunks = bm.get("chunks") or []
        present_base = _existing_keys(store, [c["key"] for c in base_chunks if c.get("key")])
        for c in base_chunks:
            if c.get("key") in present_base:
                reused.append(c)
        covered = {r for c in reused for r, _ in c["files"]}
        stale = [r for c in reused for r, sz in c["files"] if (root / r).is_file() and (root / r).stat().st_size != sz]
        if stale:
            raise RuntimeError(f"{len(stale)} files differ from the base push's copies (e.g. {stale[0]}): push without --base")
        left = [r for r in rels if r not in covered]
        log(
            f"bucket: {len(reused)} chunks taken from run {base[:12]} ({sum(int(c['bytes']) for c in reused) / 1e9:.2f} GB); "
            f"{len(left):,} of {len(rels):,} files still to send"
        )
        rels = left

    rel_meta = resolve_metadata(
        rels,
        scopes=scopes,
        licence_groups=licence_groups,
        default_scope=default_scope,
        default_licence_group=default_licence_group,
    )
    if allowed_licence_groups is not None:
        disallowed = [(r, lg) for r, (lg, _) in rel_meta.items() if lg not in allowed_licence_groups]
        if disallowed:
            raise ValueError(
                f"refusing cargo push: {len(disallowed)} shard file(s) belong to disallowed licence group(s) "
                f"(allowed={sorted(allowed_licence_groups)}, e.g. {disallowed[0]})"
            )

    groups: dict[tuple[str, str, str, int], list[str]] = {}
    tok_seen: set[str] = set()
    for r in rels:
        tok_id, _ = _parse_shard_rel(r)
        tok_seen.add(tok_id)
        lg, sc = rel_meta[r]
        n_mod = chunks_for_scope(sc)
        slot = chunk_of(r, n_mod)
        groups.setdefault((tok_id, lg, sc, slot), []).append(r)

    if not tok_seen and reused:
        for c in reused:
            for r, _ in c.get("files") or []:
                tok_seen.add(_parse_shard_rel(r)[0])
    primary_tok = sorted(tok_seen)[0] if tok_seen else "unknown"

    work = paths.data_dir() / "charter" / "bucket" / "work"
    work.mkdir(parents=True, exist_ok=True)
    raw_total = sum((root / r).stat().st_size for r in rels)
    lg_seen = sorted({lg for _, lg, _, _ in groups})
    scope_counts = sorted({sc for _, _, sc, _ in groups})
    log(
        f"bucket: {len(rels):,} files ({raw_total / 1e9:.2f} GB raw) across {len(groups)} chunks "
        f"[tokeniser={tokeniser_folder(primary_tok)}, licences={','.join(lg_seen) or 'reused'}, "
        f"scopes={','.join(scope_counts) or 'reused'}, codec={chosen_codec}] -> {store.uri}"
    )

    ordered_items = sorted(groups.items())
    unchanged_candidates: dict[tuple[str, str, str, int], dict] = {}
    to_pack: list[tuple[tuple[str, str, str, int], list[str], str]] = []
    for key_tup, group in ordered_items:
        _, lg, sc, _ = key_tup
        sig = _signature(root, group, licence_group=lg, scope=sc, codec=chosen_codec)
        old = before.get(sig)
        if old and old.get("key"):
            unchanged_candidates[key_tup] = old
        else:
            to_pack.append((key_tup, group, sig))

    if unchanged_candidates:
        existing_old = _existing_keys(store, [c["key"] for c in unchanged_candidates.values()])
        for key_tup, old in list(unchanged_candidates.items()):
            if old["key"] not in existing_old:
                group = groups[key_tup]
                _, lg, sc, _ = key_tup
                to_pack.append((key_tup, group, _signature(root, group, licence_group=lg, scope=sc, codec=chosen_codec)))
                del unchanged_candidates[key_tup]

    chunks: list[dict] = list(reused) + list(unchanged_candidates.values())
    sent = 0
    dedup_saved = 0
    t_all = time.time()

    def _build_one(idx_and_item: tuple[int, tuple[tuple[str, str, str, int], list[str], str]]) -> tuple[Path, dict]:
        idx, ((tok_id, lg, sc, slot), group, sig) = idx_and_item
        stem = work / f"chunk-{os.getpid()}-{idx:04d}"
        arc_path, ext = _pack_chunk(root, group, stem, chosen_codec)
        sha = _sha256(arc_path)
        size = arc_path.stat().st_size
        raw_sz = sum((root / r).stat().st_size for r in group)
        key = chunk_key(tok_id, lg, sc, slot, sha, ext=ext)
        meta = {
            "key": key,
            "sha256": sha,
            "bytes": size,
            "raw_bytes": raw_sz,
            "codec": chosen_codec,
            "tokeniser_id": tok_id,
            "licence_group": lg,
            "scope": sc,
            "slot": slot,
            "n_chunks": chunks_for_scope(sc),
            "signature": sig,
            "files": files_of(root, group),
        }
        return arc_path, meta

    if to_pack:
        indexed = list(enumerate(to_pack))
        bsize = max(1, int(upload_batch))
        workers = max(1, min(int(pack_workers), bsize, len(indexed)))
        for start in range(0, len(indexed), bsize):
            batch_in = indexed[start : start + bsize]
            built: list[tuple[Path, dict]] = []
            try:
                if workers > 1 and len(batch_in) > 1:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        built = list(ex.map(_build_one, batch_in))
                else:
                    built = [_build_one(it) for it in batch_in]

                cand_keys = [m["key"] for _, m in built]
                already = _existing_keys(store, cand_keys)
                upload_pairs = [(arc, m["key"]) for arc, m in built if m["key"] not in already]
                already_bytes = sum(int(m["bytes"]) for _, m in built if m["key"] in already)
                dedup_saved += already_bytes

                if upload_pairs:
                    # Large chunks (>250 MB) already saturate Xet internally with parallel xorbs; commit 1 at a time
                    # so each chunk checkpoints immediately instead of holding 4.5 GB in a single Xet commit window.
                    large_batch = any(p.stat().st_size >= 250_000_000 for p, _ in upload_pairs)
                    sub_batches = [[pair] for pair in upload_pairs] if large_batch else [upload_pairs]
                    for sub in sub_batches:
                        t0 = time.time()
                        if len(sub) == 1:
                            store.upload_file(sub[0][0], sub[0][1])
                        else:
                            store.upload_files(sub, workers=min(4, len(sub)))
                        sub_bytes = sum(p.stat().st_size for p, _ in sub)
                        sent += sub_bytes
                        took = max(time.time() - t0, 1e-6)
                        sub_keys = {k for _, k in sub}
                        for _, m in built:
                            if m["key"] in sub_keys:
                                chunks.append(m)
                        _write_record(
                            rid,
                            store,
                            chunks,
                            partial=True,
                            label=label,
                            tokeniser_id=primary_tok,
                            codec=chosen_codec,
                        )
                        done_n = min(start + len(batch_in), len(indexed))
                        scopes_now = ",".join(sorted({m["scope"] for _, m in built if m["key"] in sub_keys}))
                        log(
                            f"bucket: chunk(s) [{scopes_now}] ({len(chunks)} total saved) uploaded "
                            f"({sub_bytes / 1e6:.1f} MB wire, {sub_bytes / 1e6 / took:.1f} MB/s)"
                        )
                    uploaded_keys = {k for _, k in upload_pairs}
                    for _, m in built:
                        if m["key"] not in uploaded_keys:
                            chunks.append(m)
                else:
                    if already_bytes:
                        done_n = min(start + len(batch_in), len(indexed))
                        log(
                            f"bucket: chunks {start + 1}..{done_n}/{len(indexed)} already in bucket "
                            f"({already_bytes / 1e6:.1f} MB deduplicated)"
                        )
                    for _, m in built:
                        chunks.append(m)
                    _write_record(
                        rid,
                        store,
                        chunks,
                        partial=True,
                        label=label,
                        tokeniser_id=primary_tok,
                        codec=chosen_codec,
                    )
            finally:
                for arc, _ in built:
                    arc.unlink(missing_ok=True)

    # Keep deterministic chunk ordering in the final manifest
    chunks.sort(key=lambda c: str(c.get("key") or ""))
    lbl_key = manifest_label_key(primary_tok, rid, label)
    manifest = _write_record(
        rid,
        store,
        chunks,
        partial=False,
        label=label,
        tokeniser_id=primary_tok,
        codec=chosen_codec,
        label_key=lbl_key,
    )
    mtmp = work / f"{rid}.manifest.json"
    mtmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    try:
        m_uploads: list[tuple[Path, str]] = [(mtmp, f"{MANIFEST_KEYS}/{rid}.json")]
        if lbl_key and lbl_key != f"{MANIFEST_KEYS}/{rid}.json":
            m_uploads.append((mtmp, lbl_key))
        if len(m_uploads) == 1:
            store.upload_file(m_uploads[0][0], m_uploads[0][1])
        else:
            store.upload_files(m_uploads, workers=2)
    finally:
        mtmp.unlink(missing_ok=True)

    try:
        synced = sync_document_shards(manifest, data_root=root, log=log)
        if synced:
            log(f"bucket: registered {synced:,} shard links in library.document_shards")
    except Exception:  # noqa: BLE001 - air-gapped/offline pushes still succeed without Postgres
        pass

    log(
        f"bucket: done, {sent / 1e9:.2f} GB uploaded ({dedup_saved / 1e9:.2f} GB deduplicated) in {(time.time() - t_all) / 60:.1f} min; "
        f"manifest {MANIFEST_KEYS}/{rid}.json" + (f" (+ {lbl_key})" if lbl_key else "")
    )
    return manifest


def _exact_npy_tokens(npy_path: Path | None, byte_size: int) -> int:
    """Read exact 1D token count from `.npy` header on disk when available, else fallback to uint16 byte estimate."""
    if npy_path is not None and npy_path.is_file():
        try:
            import numpy as np

            with npy_path.open("rb") as f:
                ver = np.lib.format.read_magic(f)
                shape, _, _ = (
                    np.lib.format.read_array_header_1_0(f)
                    if ver == (1, 0)
                    else np.lib.format.read_array_header_2_0(f)
                )
            if shape:
                return int(shape[0])
        except Exception:  # noqa: BLE001
            pass
    return max(0, (byte_size - 128) // 2) if byte_size > 128 else 0


def _manifest_shard_rows(manifest: dict, data_root: Path | None = None) -> list[dict]:
    """Extract unique `(document_id, tokeniser_id, shard_uri, chunk_uri, token_count, byte_size, sha256)` rows."""
    base_uri = str(manifest.get("store") or "").rstrip("/")
    if not base_uri:
        return []
    dedup: dict[tuple[str, str], dict] = {}
    for chunk in manifest.get("chunks") or []:
        ckey = str(chunk.get("key") or "").lstrip("/")
        chunk_uri = f"{base_uri}/{ckey}" if ckey else base_uri
        csha = str(chunk.get("sha256") or "")
        for entry in chunk.get("files") or []:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            rel, size = str(entry[0]), int(entry[1] or 0)
            if not rel.startswith("shards/") or not rel.endswith(".npy"):
                continue
            parts = rel.split("/")
            if len(parts) != 3:
                continue
            tok_id = parts[1]
            doc_id = parts[2][:-4]
            if not tok_id or not doc_id:
                continue
            npy_local = (data_root / rel) if data_root is not None else None
            tok_cnt = _exact_npy_tokens(npy_local, size)
            dedup[(doc_id, tok_id)] = {
                "document_id": doc_id,
                "tokeniser_id": tok_id,
                "shard_uri": f"{base_uri}/{rel}",
                "chunk_uri": chunk_uri,
                "token_count": tok_cnt,
                "byte_size": size,
                "sha256": csha,
            }
    return list(dedup.values())


def sync_document_shards(manifest: dict, *, data_root: Path | None = None, batch_size: int = 5000, log=print) -> int:
    """Upsert all `.npy` shard links from `manifest` into `library.document_shards`."""
    del log
    from sqlalchemy import text

    from nothingup.viable import store

    rows = _manifest_shard_rows(manifest, data_root=data_root)
    if not rows:
        return 0
    written = 0
    sql = text(
        """
        WITH incoming AS (
            SELECT *
            FROM unnest(
                CAST(:doc_ids AS text[]),
                CAST(:tok_ids AS text[]),
                CAST(:shard_uris AS text[]),
                CAST(:chunk_uris AS text[]),
                CAST(:token_counts AS bigint[]),
                CAST(:byte_sizes AS bigint[]),
                CAST(:sha256s AS text[])
            ) AS v(document_id, tokeniser_id, shard_uri, chunk_uri, token_count, byte_size, sha256)
        )
        INSERT INTO library.document_shards
            (document_id, tokeniser_id, shard_uri, chunk_uri, token_count, byte_size, sha256)
        SELECT i.document_id, i.tokeniser_id, i.shard_uri, i.chunk_uri, i.token_count, i.byte_size, i.sha256
        FROM incoming i
        JOIN library.documents d ON d.id = i.document_id
        JOIN library.tokenisers t ON t.id = i.tokeniser_id
        ON CONFLICT (document_id, tokeniser_id) DO UPDATE SET
            shard_uri = EXCLUDED.shard_uri,
            chunk_uri = EXCLUDED.chunk_uri,
            token_count = EXCLUDED.token_count,
            byte_size = EXCLUDED.byte_size,
            sha256 = EXCLUDED.sha256
        """
    )
    with store.session() as s:
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            res = s.execute(
                sql,
                {
                    "doc_ids": [r["document_id"] for r in chunk],
                    "tok_ids": [r["tokeniser_id"] for r in chunk],
                    "shard_uris": [r["shard_uri"] for r in chunk],
                    "chunk_uris": [r["chunk_uri"] for r in chunk],
                    "token_counts": [r["token_count"] for r in chunk],
                    "byte_sizes": [r["byte_size"] for r in chunk],
                    "sha256s": [r["sha256"] for r in chunk],
                },
            )
            written += max(0, res.rowcount or 0)
    return written


def backfill_document_shards(log=print) -> int:
    """Backfill `library.document_shards` from every pushed bucket manifest under `data/charter/bucket/*.json`."""
    bucket_dir = paths.data_dir() / "charter" / "bucket"
    if not bucket_dir.is_dir():
        return 0
    merged: dict[tuple[str, str], dict] = {}
    files = sorted(bucket_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    data_root = paths.data_dir()
    for p in files:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if m.get("partial"):
            continue
        for r in _manifest_shard_rows(m, data_root=data_root):
            merged[(r["document_id"], r["tokeniser_id"])] = r
    if not merged:
        return 0
    rows = list(merged.values())
    log(f"bucket: backfilling {len(rows):,} unique (document, tokeniser) shard links from {len(files)} manifests...")
    from sqlalchemy import text

    from nothingup.viable import store

    sql = text(
        """
        WITH incoming AS (
            SELECT *
            FROM unnest(
                CAST(:doc_ids AS text[]),
                CAST(:tok_ids AS text[]),
                CAST(:shard_uris AS text[]),
                CAST(:chunk_uris AS text[]),
                CAST(:token_counts AS bigint[]),
                CAST(:byte_sizes AS bigint[]),
                CAST(:sha256s AS text[])
            ) AS v(document_id, tokeniser_id, shard_uri, chunk_uri, token_count, byte_size, sha256)
        )
        INSERT INTO library.document_shards
            (document_id, tokeniser_id, shard_uri, chunk_uri, token_count, byte_size, sha256)
        SELECT i.document_id, i.tokeniser_id, i.shard_uri, i.chunk_uri, i.token_count, i.byte_size, i.sha256
        FROM incoming i
        JOIN library.documents d ON d.id = i.document_id
        JOIN library.tokenisers t ON t.id = i.tokeniser_id
        ON CONFLICT (document_id, tokeniser_id) DO UPDATE SET
            shard_uri = EXCLUDED.shard_uri,
            chunk_uri = EXCLUDED.chunk_uri,
            token_count = EXCLUDED.token_count,
            byte_size = EXCLUDED.byte_size,
            sha256 = EXCLUDED.sha256
        """
    )
    written = 0
    with store.session() as s:
        for i in range(0, len(rows), 5000):
            chunk = rows[i : i + 5000]
            res = s.execute(
                sql,
                {
                    "doc_ids": [r["document_id"] for r in chunk],
                    "tok_ids": [r["tokeniser_id"] for r in chunk],
                    "shard_uris": [r["shard_uri"] for r in chunk],
                    "chunk_uris": [r["chunk_uri"] for r in chunk],
                    "token_counts": [r["token_count"] for r in chunk],
                    "byte_sizes": [r["byte_size"] for r in chunk],
                    "sha256s": [r["sha256"] for r in chunk],
                },
            )
            written += max(0, res.rowcount or 0)
    log(f"bucket: backfilled {written:,} rows into library.document_shards")
    return written


def _write_record(
    rid: str,
    store,
    chunks: list[dict],
    partial: bool = False,
    *,
    label: str | None = None,
    tokeniser_id: str | None = None,
    codec: str | None = None,
    label_key: str | None = None,
) -> dict:
    scope_summary: dict[str, dict[str, int]] = {}
    licence_summary: dict[str, dict[str, int]] = {}
    for c in chunks:
        sc = str(c.get("scope") or "legacy")
        lg = str(c.get("licence_group") or "legacy")
        for bucket_map, k in ((scope_summary, sc), (licence_summary, lg)):
            entry = bucket_map.setdefault(k, {"chunks": 0, "files": 0, "bytes": 0, "raw_bytes": 0})
            entry["chunks"] += 1
            entry["files"] += len(c.get("files") or [])
            entry["bytes"] += int(c.get("bytes") or 0)
            entry["raw_bytes"] += int(c.get("raw_bytes") or c.get("bytes") or 0)

    raw_sum = sum(int(c.get("raw_bytes") or c.get("bytes") or 0) for c in chunks)
    m: dict[str, Any] = {
        "version": 2,
        "run_id": rid,
        **({"label": label} if label else {}),
        **({"tokeniser_id": tokeniser_id, "tokeniser_folder": tokeniser_folder(tokeniser_id)} if tokeniser_id else {}),
        **({"codec": codec} if codec else {}),
        **({"label_key": label_key} if label_key else {}),
        "store": store.uri,
        "partial": partial,
        "files": sum(len(c["files"]) for c in chunks),
        "bytes": sum(int(c["bytes"]) for c in chunks),
        "raw_bytes": raw_sum,
        "licence_groups": licence_summary,
        "scopes": scope_summary,
        "chunks": chunks,
    }
    p = _record_path(rid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def problems(rid: str, root: Path, rels: list[str], store: object_store.ObjectStore) -> list[str]:
    """What stops a box pulling this voyage's shards: no push, a push of other files, or chunks missing in the bucket."""
    m = local_manifest(rid)
    if not m or m.get("partial"):
        return [f"the shards are not in the bucket: run `thorp cargo push <spec>` (run {rid[:12]})"]
    have = {r: s for c in m["chunks"] for r, s in c["files"]}
    root_p = Path(root)
    local_rels = [r for r in rels if (root_p / r).is_file()]
    if local_rels:
        want = dict((r, s) for r, s in files_of(root_p, local_rels))
        if changed := [r for r, s in want.items() if have.get(r) != s]:
            return [
                f"the bucket holds another set of shards ({len(changed)} files missing or differ): run "
                f"`thorp cargo push <spec>` again"
            ]
    keys = [c["key"] for c in m["chunks"]] + [f"{MANIFEST_KEYS}/{rid}.json"]
    try:
        present = _existing_keys(store, keys)
        missing = [k for k in keys if k not in present]
    except Exception as e:  # noqa: BLE001 - a refused token reads as this, before anything is hired
        return [f"the bucket could not be read with the box's token ({e.__class__.__name__}: {str(e)[:200]})"]
    return [f"the bucket is missing {len(missing)} of the voyage's {len(keys)} objects: push again"] if missing else []


def pull(rid: str, data_dir: Path, store: object_store.ObjectStore, log=print, *, workers: int = 4) -> dict:
    """On the box: fetch manifest, then concurrently download, SHA-256-verify, and unpack missing chunks."""
    data_dir = Path(data_dir)
    work = data_dir / ".bucket-tmp"
    work.mkdir(parents=True, exist_ok=True)
    mf = work / f"{rid}.json"
    store.download_file(f"{MANIFEST_KEYS}/{rid}.json", mf)
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    finally:
        mf.unlink(missing_ok=True)

    all_chunks = list(enumerate(m.get("chunks") or [], 1))
    needed = [
        (i, c)
        for i, c in all_chunks
        if not all((data_dir / r).is_file() and (data_dir / r).stat().st_size == s for r, s in c["files"])
    ]
    # Pre-create target parent directories on the main thread so concurrent `tarfile.extractall` workers never race in `os.makedirs`
    for parent in {data_dir / Path(r).parent for _, c in needed for r, _ in c["files"]}:
        parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print_lock = threading.Lock()

    def _pull_one(item: tuple[int, dict]) -> int:
        idx, c = item
        leaf = Path(c["key"]).name
        tmp = work / f"{idx:04d}-{os.getpid()}-{leaf}"
        t0 = time.time()
        try:
            store.download_file(c["key"], tmp)
            if _sha256(tmp) != c["sha256"]:
                raise RuntimeError(f"chunk {c['key']} arrived damaged (sha256 does not match)")
            _unpack_chunk(tmp, data_dir)
        finally:
            tmp.unlink(missing_ok=True)
        nbytes = int(c["bytes"])
        took = max(time.time() - t0, 1e-6)
        with print_lock:
            print(
                f"bucket: chunk {idx}/{len(all_chunks)} [{c.get('scope') or 'cargo'}] "
                f"({nbytes / 1e6:.0f} MB, {nbytes / 1e6 / took:.0f} MB/s)",
                file=sys.stderr,
                flush=True,
            )
        return nbytes

    got = 0
    if needed:
        w = max(1, min(int(workers), len(needed)))
        if w > 1:
            with ThreadPoolExecutor(max_workers=w) as ex:
                got = sum(ex.map(_pull_one, needed))
        else:
            got = sum(_pull_one(it) for it in needed)

    took = time.time() - t_all
    log(
        f"bucket: {m['files']:,} files ready, {got / 1e9:.2f} GB pulled in {took:.0f}s"
        + (f" ({got / 1e6 / took:.0f} MB/s)" if got and took > 0 else "")
    )
    return {"files": m["files"], "pulled_bytes": got, "seconds": round(took, 1)}


def delete(rid: str, store: object_store.ObjectStore, log=print) -> dict:
    """Delete a voyage's manifest (+ label mirror) and every chunk no other completed voyage on the same store names."""
    m = local_manifest(rid)
    if not m:
        raise FileNotFoundError(f"run {rid[:12]} has no push on record (data/charter/bucket/{rid}.json)")
    kept: set[str] = set()
    for p in _record_path(rid).parent.glob("*.json"):
        if p.stem == rid:
            continue
        try:
            other = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if other.get("partial"):
            continue
        if other.get("store") == m.get("store"):
            kept |= {c["key"] for c in other.get("chunks") or [] if c.get("key")}
    chunk_keys = [c["key"] for c in m.get("chunks") or [] if c.get("key") and c["key"] not in kept]
    manifest_keys = [f"{MANIFEST_KEYS}/{rid}.json"]
    if m.get("label_key") and m["label_key"] not in manifest_keys:
        manifest_keys.append(str(m["label_key"]))
    keys = chunk_keys + manifest_keys
    freed = sum(int(c["bytes"]) for c in m.get("chunks") or [] if c.get("key") not in kept)
    shared = len(m.get("chunks") or []) - len(chunk_keys)
    log(
        f"bucket: deleting run {rid[:12]} from {store.uri}: {len(chunk_keys)} chunks ({freed / 1e9:.2f} GB) and its manifest"
        + (f"; {shared} chunks kept for other voyages" if shared > 0 else "")
    )
    store.delete_keys(keys)
    _record_path(rid).unlink(missing_ok=True)
    return {"deleted": len(keys), "freed_bytes": freed}


def summarize_bucket(store: object_store.ObjectStore) -> dict[str, Any]:
    """Summarise remote bucket objects grouped cleanly by `(tokeniser_folder, scope)`."""
    if isinstance(store, object_store.HFBucketObjectStore):
        from huggingface_hub import list_bucket_tree

        raw_items = [
            (store._strip(f.path), int(getattr(f, "size", 0) or 0))
            for f in list_bucket_tree(store.bucket_id, prefix=store.prefix or None, recursive=True, token=store.token)
            if getattr(f, "type", "file") == "file"
        ]
    else:
        keys = store.list_prefix("")
        sizes = store.sizes(keys) if hasattr(store, "sizes") else {}
        raw_items = [(k, int(sizes.get(k, 0))) for k in keys]

    groups: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    manifests_cnt = 0
    total_bytes = 0
    for path, sz in raw_items:
        total_bytes += sz
        parts = path.split("/")
        # New 3-level layout: cargo/chunks/<tok_dir>/<licence_group>/<scope...>/<file>
        if len(parts) >= 6 and parts[0] == "cargo" and parts[1] == "chunks":
            tok_dir = parts[2]
            lg = parts[3]
            scope = "/".join(parts[4:-1])
            groups[(tok_dir, lg, scope)][0] += 1
            groups[(tok_dir, lg, scope)][1] += sz
        elif len(parts) == 5 and parts[0] == "cargo" and parts[1] == "chunks":
            tok_dir = parts[2]
            groups[(tok_dir, "legacy", parts[3])][0] += 1
            groups[(tok_dir, "legacy", parts[3])][1] += sz
        elif "chunks" in parts:
            idx = parts.index("chunks")
            prefix = "/".join(parts[:idx]) or "legacy"
            groups[(f"legacy:{prefix}", "legacy", "flat-hash")][0] += 1
            groups[(f"legacy:{prefix}", "legacy", "flat-hash")][1] += sz
        elif "manifests" in parts:
            manifests_cnt += 1
        else:
            groups[("other", "other", "/".join(parts[:-1]) or ".")][0] += 1
            groups[("other", "other", "/".join(parts[:-1]) or ".")][1] += sz

    rows = [
        {"tokeniser": tok, "licence_group": lg, "scope": sc, "files": cnt, "bytes": b}
        for (tok, lg, sc), (cnt, b) in sorted(groups.items())
    ]
    return {
        "uri": store.uri,
        "total_files": len(raw_items),
        "total_bytes": total_bytes,
        "manifests": manifests_cnt,
        "groups": rows,
    }


def gc(
    base_uri: str | None = None,
    *,
    dry_run: bool = True,
    delete_partial: bool = True,
    log=print,
) -> dict[str, Any]:
    """Garbage-collect partial local manifests and any remote chunk/manifest objects unreferenced by live manifests."""
    uri = (base_uri or store_uri()).rstrip("/")
    if not uri:
        raise RuntimeError("no shard store configured")
    root_store = open_store(uri)
    if root_store is None:
        raise RuntimeError(f"could not open store {uri}")

    bdir = paths.data_dir() / "charter" / "bucket"
    live_keys: set[str] = set()
    partial_records: list[Path] = []
    if bdir.is_dir():
        for p in sorted(bdir.glob("*.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if m.get("partial") and delete_partial:
                partial_records.append(p)
                continue
            m_store = str(m.get("store") or "").rstrip("/")
            rel_pfx = ""
            if m_store.startswith(uri + "/"):
                rel_pfx = m_store[len(uri) + 1 :].strip("/")
            elif m_store != uri:
                continue

            def _qualify(k: str, _pfx: str = rel_pfx) -> str:
                k = k.lstrip("/")
                return f"{_pfx}/{k}" if _pfx else k

            rid = str(m.get("run_id") or p.stem)
            live_keys.add(_qualify(f"{MANIFEST_KEYS}/{rid}.json"))
            if m.get("label_key"):
                live_keys.add(_qualify(str(m["label_key"])))
            for c in m.get("chunks") or []:
                if c.get("key"):
                    live_keys.add(_qualify(str(c["key"])))

    if isinstance(root_store, object_store.HFBucketObjectStore):
        from huggingface_hub import list_bucket_tree

        remote_objs = {
            root_store._strip(f.path): int(getattr(f, "size", 0) or 0)
            for f in list_bucket_tree(
                root_store.bucket_id, prefix=root_store.prefix or None, recursive=True, token=root_store.token
            )
            if getattr(f, "type", "file") == "file"
        }
    else:
        rkeys = root_store.list_prefix("")
        rsizes = root_store.sizes(rkeys) if hasattr(root_store, "sizes") else {}
        remote_objs = {k: int(rsizes.get(k, 0)) for k in rkeys}

    stale_keys = sorted(k for k in remote_objs if ("/chunks/" in f"/{k}" or "/manifests/" in f"/{k}") and k not in live_keys)
    stale_bytes = sum(remote_objs[k] for k in stale_keys)
    log(
        f"bucket gc ({'dry-run' if dry_run else 'delete'}): {len(stale_keys)} unreferenced/partial remote objects "
        f"({stale_bytes / 1e9:.2f} GB) and {len(partial_records)} partial local record(s)"
    )
    if not dry_run:
        if stale_keys:
            root_store.delete_keys(stale_keys)
        for p in partial_records:
            p.unlink(missing_ok=True)
    return {
        "stale_keys": len(stale_keys),
        "freed_bytes": stale_bytes,
        "partial_records": len(partial_records),
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    """`python -m nothingup.viable.s1_operations.shard_bucket pull <run> <store>` on the box; token is line 1 of stdin."""
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 3 or a[0] != "pull":
        print(
            "usage: python -m nothingup.viable.s1_operations.shard_bucket pull <run_id> <store uri>   (token on stdin)",
            file=sys.stderr,
        )
        return 2
    token = sys.stdin.readline().strip()
    store = open_store(a[2], token=token)
    if store is None:
        print(f"error: could not open shard store {a[2]!r}", file=sys.stderr)
        return 2
    pull(a[1], paths.data_dir(), store, log=print)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
