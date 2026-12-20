"""Data, shard, and code cargo packing & staging for hired Vast boxes (`s1_operations/cargo.py`)."""

from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable.s1_operations import shard_bucket
from nothingup.viable.s1_operations.box import BoxError

TAR = ["tar", "--no-mac-metadata", "--no-xattrs"] if sys.platform == "darwin" else ["tar"]

# data/ entries never carried aboard: the checkpoints (only the voyage's own are), the logs, the local stores,
# and above all the secrets (the Vast.ai key)
NOT_CARRIED = {
    "checkpoints", "runs", "compare", "loop", "postgres", "secrets", "shards", "tokenisers", "charter",
    "acquisition", "helm.lock", "helm.json", "gate-log.jsonl", "postgres.log", "postgres-init.log", "lanes.json", "lanes.lock",
    # the sources' catalogues, the classics shelf and the local foreign models are not what a voyage trains or
    # reads on: carrying them put 8.4 GB of the 9.07 GB the 9m candidate uploaded aboard (12 November)
    "catalogue", "classics", "models",
    # never aboard a hired box (13 November): the drones' browser profile (its cookies and saved logins), the e-mail
    # accounts and their secrets, the phone's calls, and what was downloaded for the library (data/downloads: AI2's ARC
    # corpus, research use only and not to be redistributed, 2.17 GB, carried on every hire for an hour). None is read
    # by a voyage; NOT_CARRIED_WORDS below keeps anything named like a secret home as well
    "browser-profile", "browser-sites.json", "drones", "drones.json", "email-accounts.json", "email-secrets.json",
    "phone-calls.json", "personaplex.log", "downloads",
}  # fmt: skip
# a file or folder whose name says it holds a secret stays home, whatever folder it is in
NOT_CARRIED_WORDS = ("secret", "credential", "cookie", "login", "password", "token", ".env", "id_rsa", "id_ed25519")


def _secret_named(rel: str) -> bool:
    low = rel.lower()
    return any(w in low for w in NOT_CARRIED_WORDS) and not low.startswith(("tokenisers/", "shards/", "texts/"))



def _size(root: Path, rels: list[str]) -> int:
    """The bytes a transfer carries, for the log and the timing table (a file that vanished is left out)."""
    total = 0
    for rel in rels:
        try:
            total += (root / rel).stat().st_size
        except OSError:
            pass
    return total


_WIRE_UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4,
               "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4}


def _zstd_wire(stderr: str) -> int | None:
    """The compressed bytes zstd's own `-v` line reports (`... => 413.58 MiB, ...`), or None if it said none.
    The log's wire figure is zstd's count; the tar's raw size is `_size`."""
    import re

    found = re.findall(r"=>\s*([\d.]+)\s*([KMGTPE]?i?B)", stderr or "")
    if not found:
        return None
    n, unit = found[-1]
    return int(float(n) * _WIRE_UNITS.get(unit, 1))


# The data cargo packed once, before the hire (21 November). `zstd -19` is CPU-bound on this Mac: the 7m's 4.5 GB took
# 9 to 17 minutes to pack, all of it while a hired box waited on the stream, and on the RTX 5090 that wait ran fit-outs
# past their 30 minutes ("tar upload ... did not finish: the box stopped reading", 20 November, twice). A pack is keyed
# by every file's name, size and modification time, so a cargo that changes is packed again, and the newest few are kept
# for the next hire, a rehire or a hedge, and a screen's arms, which share one cargo.
CARGO_KEEP = 6
CARGO_ZSTD_LEVEL = 3
LINE_CHECK_MB = 8  # the line timed before the cargo (Box.line_check)
LINE_FLOOR_MB_S = 0.2  # lowered from 1.0 (22 November, Justin: "do it"): this Mac's uplink measured ~1.0-1.2 MB/s under
# three concurrent fit-outs, so a 1.0 floor turned away nearly every box before cargo; 0.5 accepts a slower line rather
# than rejecting every hire. (The 275 MB register stall that once motivated the floor is on the retry path, not here.)
# 0.2 since 26 November: with the shard push to Hugging Face on the uplink, healthy boxes read under 0.5 and two were
# turned away; the fit-out's deadline now follows the measured line (`_allow_for_cargo`), so the floor need only catch
# a dead line (the worst on record, 21 November, was ~0.15 MB/s).


def cargo_dir() -> Path:
    return paths.data_dir() / "charter" / "cargo"



def cargo_key(root: Path, rels: list[str]) -> str:
    import hashlib

    h = hashlib.sha1()
    for r in sorted(rels):
        st = (root / r).stat()
        h.update(f"{r}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:20]


def cargo_zstd_level() -> int:
    """Compression level for cargo archives (defaults to 3; float weights barely benefit from -19)."""
    raw = (os.environ.get("NOTHINGUP_CARGO_ZSTD_LEVEL") or "").strip()
    if not raw:
        return CARGO_ZSTD_LEVEL
    try:
        return max(1, min(19, int(raw)))
    except ValueError:
        return CARGO_ZSTD_LEVEL


def packed(root: Path, rels: list[str], log=print) -> Path:
    """The files `rels` under `root` as one `tar | zstd -<level>` file in `cargo_dir()`, packed now unless it is there."""
    out = cargo_dir() / f"{cargo_key(root, rels)}.tar.zst"
    if out.exists():
        os.utime(out)  # the newest are the ones kept
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.with_name(f".{out.name}.lock")
    try:
        import fcntl

        lock_f = open(lock_path, "a+")
    except ImportError:
        lock_f = None
    try:
        if lock_f is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        if out.exists():
            os.utime(out)
            return out
        t0 = time.time()
        level = cargo_zstd_level()
        lst = out.with_name(f".{out.name}.{os.getpid()}.txt")
        lst.write_text("\n".join(rels) + "\n")
        tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
        try:
            tar = subprocess.Popen(TAR + ["-cf", "-", "-C", str(root), f"--files-from={lst}"], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, env={**os.environ, "COPYFILE_DISABLE": "1"})  # fmt: skip
            try:
                z = subprocess.run(["zstd", f"-{level}", "-T0", "-q", "-o", str(tmp)], stdin=tar.stdout, capture_output=True)
            except FileNotFoundError as e:
                tar.kill()
                raise BoxError("zstd is not installed on this Mac: install it (brew install zstd) or the data cannot sail") from e
            finally:
                tar.stdout.close()
                tar.wait()
            if tar.returncode or z.returncode:
                raise BoxError(f"packing the cargo failed: tar {tar.returncode}, zstd {z.returncode}: "
                               f"{(tar.stderr.read() or b'').decode()[-300:]} {z.stderr.decode()[-300:]}")  # fmt: skip
            tmp.rename(out)
        finally:
            tmp.unlink(missing_ok=True)
            lst.unlink(missing_ok=True)
        log(f"charter: packed the cargo ({len(rels)} files, {_size(root, rels) / 1e6:,.0f} MB raw, "
            f"{out.stat().st_size / 1e6:,.0f} MB packed, zstd -{level}) in {time.time() - t0:.0f}s, before the hire")
        for old in sorted(cargo_dir().glob("*.tar.zst"), key=lambda p: p.stat().st_mtime, reverse=True)[CARGO_KEEP:]:
            old.unlink(missing_ok=True)
        return out
    finally:
        if lock_f is not None:
            lock_f.close()



def _collect_mix_packs(mix, packs: list[str]) -> None:
    if isinstance(mix, dict):
        for k in mix:
            if str(k) not in packs:
                packs.append(str(k))
    elif isinstance(mix, list):
        for item in mix:
            if isinstance(item, dict) and (p := item.get("megashards") or item.get("megashards_prefix") or item.get("path")):
                if str(p) not in packs:
                    packs.append(str(p))
            elif isinstance(item, (list, tuple)) and item:
                if str(item[0]) not in packs:
                    packs.append(str(item[0]))


def stage_megashard_packs(spec: dict) -> list[str]:
    """Return every megashard pack path/prefix referenced by `spec['data']` (flat, mixed, or staged)."""
    d = spec.get("data") or {}
    packs: list[str] = []
    for key in ("megashards", "megashards_prefix"):
        if v := d.get(key):
            if str(v) not in packs:
                packs.append(str(v))
    _collect_mix_packs(d.get("mix"), packs)
    for st in d.get("stages") or []:
        if isinstance(st, dict):
            for key in ("megashards", "megashards_prefix"):
                if v := st.get(key):
                    if str(v) not in packs:
                        packs.append(str(v))
            _collect_mix_packs(st.get("mix"), packs)
    return packs


def uses_cloud_megashards_only(spec: dict) -> bool:
    """True when every training source in `spec['data']` is a remote/cloud megashard pack (`hf://`, `az://`, `s3://`,
    or `NOTHINGUP_OBJECT_STORE` / `NOTHINGUP_SHARD_STORE`), OR when an `RLSpec` pulls its prompts from cloud storage
    (`az://`, `s3://`, `hf://`), so 0 bytes of training shards cross the home uplink."""
    rl = spec.get("rl")
    if isinstance(rl, dict):
        prompts_path = str(rl.get("prompts_path") or "").strip()
        if prompts_path.startswith(("az://", "s3://", "hf://")):
            return True
    d = spec.get("data") or {}
    packs = stage_megashard_packs(spec)
    if not packs:
        return False
    stages = d.get("stages") or []
    if stages and not all(isinstance(st, dict) and bool(st.get("megashards") or st.get("megashards_prefix") or st.get("mix")) for st in stages):
        return False
    has_store_env = bool(os.environ.get("NOTHINGUP_OBJECT_STORE", "").strip() or os.environ.get("NOTHINGUP_SHARD_STORE", "").strip())
    all_remote_uris = all(str(p).strip().startswith(("hf://", "az://", "s3://")) for p in packs)
    return has_store_env or all_remote_uris


def voyage_books(prep) -> set[str]:
    """The books a voyage reads, by id: its recipe, its stages and opening books, its judge sets, and the fixed
    books its evaluators read (Goldsmith's essays, the Nevermore's and the copying cards' passage). Refused books
    are checked by id alone and need no text."""
    from nothingup.eval.evaluators.nevermore import NATURAL_BOOK

    ids = set(getattr(prep, "recipe", []) or []) | set(getattr(prep, "first", []) or []) | {NATURAL_BOOK}
    for s in getattr(prep, "stage_recipes", []) or []:
        ids |= set(s)
    for s in (getattr(prep, "eval_sets", {}) or {}).values():
        ids |= set(s)
    return ids


def evaluator_books(spec: dict) -> set[str]:
    """The held-out books a spec's evaluators read by id from `ships/lists`, beside the ones `voyage_books`
    already names: today content_probe's five shelves (20 books a content type, never trained on). 16 November:
    the 21m carried 22 of the 100, so 78 of its content_probe readings on the box could only error."""
    names = set((spec.get("eval") or {}).get("evaluators") or []) | set(((spec.get("eval") or {}).get("light") or {}).get("evaluators") or [])
    if "content_probe" not in names:
        return set()
    from nothingup.eval.evaluators.content_probe import TYPES, _ids

    out: set[str] = set()
    for kind in TYPES:
        p = paths.resolve(f"ships/lists/content-probe-{kind}-v0.1.csv")
        if p.exists():
            out |= set(_ids(p))
    return out


def text_files(ids: set[str]) -> list[str]:
    """Where each book's text lies under data/ (sources: a Gutenberg book pgN is texts/gutenberg/N.txt; any
    other source's book is texts/<source>/<id>.txt), the ones that exist."""
    from nothingup.corpus import manifest

    d, out = paths.data_dir(), []
    books = manifest.get_many(ids)
    for bid in sorted(ids):
        b = books.get(bid)  # a book not in this library (a fixed evaluator book, say) is skipped
        if b is None:
            continue
        rel = f"texts/gutenberg/{int(bid[2:])}.txt" if b.source == "gutenberg" and bid.startswith("pg") else f"texts/{b.source}/{bid}.txt"
        if (d / rel).is_file():
            out.append(rel)
    return out


def _text_rel(bid: str, b) -> str:
    """A book's raw text under data/ (a Gutenberg book pgN is texts/gutenberg/N.txt; any other source's book is
    texts/<source>/<id>.txt)."""
    return f"texts/gutenberg/{int(bid[2:])}.txt" if b.source == "gutenberg" and bid.startswith("pg") else f"texts/{b.source}/{bid}.txt"


def _ensure_shards(tok_id: str, books: set[str]) -> None:
    """Write any shard the cargo is missing before it is selected, so the box never has to encode a book from
    its text at fit-out (or at its first reading): the 21m's content_probe books are not in `prepare`'s recipe
    or eval sets, and 78 of the 100 had no shard (16 November). A book whose text cannot be read is left for
    `_texts_the_box_needs`, which carries the text instead."""
    from nothingup.corpus import shards
    from nothingup.corpus import tokeniser as tokmod

    root = paths.data_dir() / "shards" / tok_id
    missing = [b for b in sorted(books) if not (root / f"{b}.npy").exists()]
    if not missing:
        return
    try:
        tok = tokmod.load(tok_id)
    except Exception:
        return
    for bid in missing:
        try:
            shards.encode(tok_id, bid, tok)
        except Exception:
            continue


def _ensure_byte_counts(tok_id: str, books: set[str]) -> None:
    """Write the `.bytes` sidecar every cleaned book needs beside its shard, so the box never has to read the
    book's raw text to count it (`Tokeniser.text_bytes`; `record_setup` and the bpb evaluators ask for every
    book's bytes at step 0). The count is the tokeniser's `stats.json` when it has it, else the text's length;
    a book with neither is left without one, and its text is carried instead."""
    from nothingup.corpus import tokeniser as tokmod

    root = paths.data_dir() / "shards" / tok_id
    try:
        tok = tokmod.load(tok_id)
    except Exception:  # a tokeniser not on this machine: the texts are the fallback (see _texts_the_box_needs)
        return
    stats = tok.stats()
    for bid in sorted(books):
        p = root / f"{bid}.bytes"
        if p.exists():
            continue
        n = (stats.get(bid) or {}).get("bytes")
        try:
            if n is None:
                tok.text_bytes(bid)  # reads the text once and writes the sidecar itself
                continue
            root.mkdir(parents=True, exist_ok=True)
            p.write_text(str(int(n)))
        except Exception:  # no text and no stat: the selection carries what it can, and the rehearsal says the rest
            continue


def _texts_the_box_needs(tok_id: str, books: set[str]) -> list[str]:
    """The raw texts a book still needs when its shard is missing (the box makes the shard from it) or its
    `.bytes` sidecar could not be written (the bpb readings would read the text); a book with both needs no
    text to train on or be read by an evaluator, because the shard is what it reads. The lists `prepare`
    resolves from raw text are `resolution_texts`, not this."""
    from nothingup.corpus import manifest

    d = paths.data_dir()
    root = d / "shards" / tok_id
    out: list[str] = []
    # Only query the register for books that are actually missing a shard or .bytes sidecar
    need = [bid for bid in sorted(books) if not (root / f"{bid}.npy").exists() or not (root / f"{bid}.bytes").exists()]
    reg = manifest.get_many(need)
    for bid in need:
        b = reg.get(bid)  # a book not in this library (a fixed evaluator book, say) is skipped
        if b is None:
            continue
        rel = _text_rel(bid, b)
        if (d / rel).is_file():
            out.append(rel)
    return out


def resolution_texts(prep) -> list[str]:
    """The raw texts `prepare` will read on the box to resolve a list or a ref, relative to data/: a
    title-matched Gutenberg list (`eval.sets`, `data.first`) and a `gutenberg:`/`archive:`/`incunabula:` ref
    are fetched or registered from the raw file, so it must be aboard. A voyage's recipe (`local:` and the bulk
    sources) resolves from the manifest and the shards, its evaluator books read shards, and a refused list is
    checked by id alone (`voyage_books`), so none of those needs text. 16 November: 21m@c3's 1,598 MB of raw
    text was mostly this, and only these few files (its eval set and its fixed evaluator book, 9.6 MB) had to
    cross."""
    from nothingup.corpus import manifest
    from nothingup.eval.evaluators.nevermore import NATURAL_BOOK

    d = paths.data_dir()
    ids = set(getattr(prep, "recipe", []) or []) | set(getattr(prep, "first", []) or []) | {NATURAL_BOOK}
    for s in getattr(prep, "stage_recipes", []) or []:
        ids |= set(s)
    for s in (getattr(prep, "eval_sets", {}) or {}).values():
        ids |= set(s)
    out: list[str] = []
    reg = manifest.get_many(ids)
    for bid in sorted(ids):
        b = reg.get(bid)
        if b is None or b.source not in ("gutenberg", "archive", "incunabula"):
            continue
        rel = _text_rel(bid, b)
        if (d / rel).is_file():
            out.append(rel)
    return out


def carried_data(tok_id: str, books: set[str] | None = None) -> list[str]:
    """data/ as the box needs it, relative to data/. With `books`, only what the voyage reads: its own
    tokeniser and shards (`books`' books only), the three catalogue files `prepare` resolves with, and the raw
    texts a book still needs aboard (its shard is missing, or its `.bytes` sidecar could not be written; the
    lists `prepare` resolves from raw text are `resolution_texts`, added by `sail`); the sources' acquisition
    dirs, the caches, the registers and the rest of the library stay home. Without `books` (or with
    NOTHINGUP_CARRY_ALL_TEXTS=1) the whole library, as before: only the checkpoints, logs and secrets are ever left
    out. SQLite files are carried as copies (`stage`).
    (8 November: P1 carried the whole 1.8 GB library, 1.65 GB of it unread, most of its 22 minutes' fitting out.
    16 November: 21m@c3's 7,751 MB was 772 MB of shards it reads, 1,598 MB of raw text already tokenised into
    those shards, 2,165 MB of AI2 ARC, 2,460 MB of newspaper and Wikipedia acquisition sources, and 756 MB of
    registers, caches and evaluator decks it never reads; the voyage carried all of it.)"""
    d = paths.data_dir()
    trim = books is not None and os.environ.get("NOTHINGUP_CARRY_ALL_TEXTS") != "1"
    if not trim:
        out = []
        for p in sorted(d.iterdir()):
            if p.name in NOT_CARRIED or p.name.startswith("charter") or p.suffix in (".sqlite-wal", ".sqlite-shm") or p.suffix == ".sqlite":
                continue
            out += [str(f.relative_to(d)) for f in ([p] if p.is_file() else sorted(p.rglob("*"))) if f.is_file()]
        # The Gutenberg catalogue is 20 MB and `prepare` needs it to resolve a recipe; the 2.3 GB catalogue cache
        # stays home. Without this the box fetched it on every fitting out and a flaky connection killed the
        # voyage (12 November: the gqa hire died in `prepare` on a ChunkedEncodingError).
        for rel in ("catalogue/pg_catalog.csv", "catalogue/authority.json", "catalogue/hf-files.json"):
            f = d / rel
            if f.is_file() and rel not in out:
                out.append(rel)
        for sub in ("tokenisers", "shards"):
            root = d / sub / tok_id
            if root.exists():
                out += [str(f.relative_to(d)) for f in sorted(root.rglob("*")) if f.is_file()]
        return [f for f in out if not _secret_named(f)]
    _ensure_shards(tok_id, books)
    _ensure_byte_counts(tok_id, books)
    out = []
    # The Gutenberg catalogue is 20 MB and `prepare` needs it to resolve a recipe; the 2.3 GB catalogue cache
    # stays home. Without this the box fetched it on every fitting out and a flaky connection killed the
    # voyage (12 November: the gqa hire died in `prepare` on a ChunkedEncodingError).
    for rel in ("catalogue/pg_catalog.csv", "catalogue/authority.json", "catalogue/hf-files.json"):
        f = d / rel
        if f.is_file():
            out.append(rel)
    for sub in ("tokenisers", "shards"):
        root = d / sub / tok_id
        if root.exists():
            files = sorted(root.rglob("*"))
            if sub == "shards":
                # only the voyage's own books' shards and their byte counts (13 November: the fleet's tokeniser holds
                # the 50m's 25,327 books, 3.45 GB, and a 9m on Ogden carried all of it; two hosts could not take it
                # inside the fit-out's 30 minutes and the breaker closed the lane). A shard left home is made again
                # on the box from its text, which is why a missing shard's text still comes.
                files = [f for f in files if f.stem in books]
            out += [str(f.relative_to(d)) for f in files if f.is_file()]
    out += _texts_the_box_needs(tok_id, books)
    return [f for f in out if not _secret_named(f)]


# What each evaluator reads under data/ on the box, beside the books' shards (16 November). Everything else its
# deck lives in ships/ and goes with the code. `arc` is ARC-AGI-2; `arc_ai2` is AI2 ARC, the 21m's reading.
EVALUATOR_DATA = {
    "arc": ("arc-agi-2",),
    "arc_ai2": ("arc-ai2",),
    "blimp": ("blimp",),
    "bfcl": ("bfcl",),
    "when2call": ("when2call",),
}


def _checkpoints_carried(rid: str, spec: dict, rec) -> list[str]:
    from nothingup.viable.s1_operations import charter

    return charter.checkpoints_carried(rid, spec, rec)


def data_cargo(spec: dict, prep, rid: str, rec) -> list[str]:
    """Every data file the voyage's box is sent, relative to data/: the books' shards and texts, the evaluators' decks,
    the pull's targets and the checkpoints it starts from. When `NOTHINGUP_OBJECT_STORE` is configured and all training
    sources use megashards (flat, mixed, or staged), training shards are pulled directly from Azure Blob / S3 on the
    box instead of uploaded over the local uplink."""
    if uses_cloud_megashards_only(spec):
        return evaluator_cargo(spec) + align_cargo(spec) + _checkpoints_carried(rid, spec, rec)
    books = voyage_books(prep) | evaluator_books(spec)
    out = (carried_data(prep.tokeniser.id, books) + resolution_texts(prep) + evaluator_cargo(spec) + align_cargo(spec)
           + _checkpoints_carried(rid, spec, rec))  # fmt: skip
    if shard_bucket.used_for(rid):  # the shards come from the bucket, on the box (`bucket_files`, `Box.pull_shards`)
        out = [f for f in out if not shard_bucket.in_bucket(f, prep.tokeniser.id)]
    return out


def bucket_files(spec: dict, prep) -> list[str]:
    """The data/ files a voyage takes from the shard store instead of the tar stream (26 November): its books'
    shards and byte counts, exactly the ones `carried_data` would have sent."""
    books = voyage_books(prep) | evaluator_books(spec)
    return [f for f in carried_data(prep.tokeniser.id, books) if shard_bucket.in_bucket(f, prep.tokeniser.id)]


def align_cargo(spec: dict) -> list[str]:
    """The pull's cached targets (`optim.align.maps`, data/align/<name>/, thorp/align_maps.py), relative to data/. 21
    November: the 7m was the first voyage with Falcon's pull to sail abroad, and its box died at the first step on
    "no alignment targets named 'falcon90m-base@7m-8k-v2'": nothing carried them."""
    name = ((spec.get("optim") or {}).get("align") or {}).get("maps")
    if not name:
        return []
    d = paths.data_dir()
    root = d / "align" / str(name)
    return sorted(str(f.relative_to(d)) for f in root.rglob("*") if f.is_file() and not f.name.startswith(".")) if root.is_dir() else []


def evaluator_cargo(spec: dict) -> list[str]:
    """The evaluator decks under data/ a spec's full and light readings open on the box, relative to data/.
    Everything else an evaluator reads is a ship's list under ships/ (the code stream) or a book's shard
    (`carried_data`): content_probe and the logic decks, ifeval and the goal ladder are all ships/; stars,
    nevermore, cards, shapes and pips read a judge book's shard, and shapes its pinned tagger lexicon. A deck
    the spec does not name is not carried (16 November: the 21m carried ARC-AGI-2, 6.8 MB, and 81 MB of tag
    tables it never opened)."""
    ev = spec.get("eval") or {}
    names = set(ev.get("evaluators") or []) | set((ev.get("light") or {}).get("evaluators") or [])
    d = paths.data_dir()
    out: list[str] = []
    for name in sorted(names):
        for sub in EVALUATOR_DATA.get(name, ()):
            root = d / sub
            if root.exists():
                # the deck itself, never Hugging Face's download cache, lock files or dotfiles: `ensure` reads
                # the parquet/JSON decks, and the cache is this Mac's, not the box's
                out += [str(f.relative_to(d)) for f in sorted(root.rglob("*"))
                        if f.is_file() and ".cache" not in f.parts and not f.name.startswith(".")]  # fmt: skip
    if "shapes" in names:  # shapes.LEXICON, tagged by the pinned tagger: one file, not the tag cache
        from nothingup.eval.evaluators import shapes
        from nothingup.viable.s2_coordination import tagger

        f = d / "tags" / tagger.TAGGER_ID / f"{shapes.LEXICON}-lexicon.json"
        if f.is_file():
            out.append(str(f.relative_to(d)))
    return [f for f in out if not _secret_named(f)]


def list_names(spec: dict) -> list[str]:
    """The lists a spec names, as written: its stages' shelves, its recipe, the decks it refuses and is scored on,
    what it reads first, what its tokeniser was trained on, and its evaluators' held-out files."""
    d = spec.get("data") or {}
    names = [st.get("recipe") for st in d.get("stages") or []] + [d.get("recipe"), d.get("first")]
    names += list(d.get("refuse") or []) + list((spec.get("eval") or {}).get("sets") or [])
    train_on = (spec.get("tokeniser") or {}).get("train_on")
    if train_on and train_on != "recipe":
        names.append(train_on)
    for opts in ((spec.get("eval") or {}).get("options") or {}).values():
        if isinstance(opts, dict):
            names += [v for k, v in opts.items() if k in ("heldout", "list", "deck") and isinstance(v, str)]
    return [n for n in names if n and isinstance(n, str)]


def voyage_lists(spec: dict) -> list[str]:
    """Every list the voyage's spec reads, as paths from the repository root: its stages' shelves, its recipe, the
    decks it refuses and is scored on, what it reads first and what its tokeniser was trained on."""
    out: list[str] = []
    for n in list_names(spec):
        if not n or not isinstance(n, str):
            continue
        with contextlib.suppress(Exception):
            f = paths.resolve(n)
            if f.is_file():
                rel = str(f.relative_to(paths.ROOT))
                if rel not in out:
                    out.append(rel)
    return out


def code_carried(spec: dict | None = None, run=subprocess.run) -> list[str]:
    """The code the box sails with: either legacy monorepo (`backend/` + `ships/`) via git, or split `nothingup-engine`
    (`src/`, `pyproject.toml`, `LICENSE`, `README.md`, `alembic.ini`, `migrations/`, optional `ships/`) even inside a
    stateless container image without `.git`."""
    files: list[str] = []
    if (paths.ROOT / "backend").is_dir() and (paths.ROOT / ".git").exists():
        def ls(*flags: str) -> list[str]:
            r = run(["git", "ls-files", *flags, "backend", "ships"], cwd=paths.ROOT, capture_output=True, text=True, check=True)
            return [f for f in r.stdout.split("\n") if f]

        files = ls()
        with contextlib.suppress(Exception):
            files += [f for f in ls("--others", "--exclude-standard") if f not in files]
        files = [f for f in files if (paths.ROOT / f).is_file()]
    else:
        for top_file in ("pyproject.toml", "LICENSE", "README.md", "alembic.ini"):
            if (paths.ROOT / top_file).is_file():
                files.append(top_file)
        for top_dir in ("src", "migrations"):
            base = paths.ROOT / top_dir
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                    continue
                files.append(str(p.relative_to(paths.ROOT)))
    for f in voyage_lists(spec or {}) + book_carried():
        if f not in files:
            files.append(f)
    return files


def book_carried() -> list[str]:
    """The book's chapters (docs/writings/<the book>, thorp/reasoning/book.py), carried to every box (26 November):
    the five-tool reading's book asks and the browser's lookup search it, and the code cargo carried only backend/ and
    ships/, so the 70m flagship's first `browser_tools` reading aboard failed on a missing folder. About 0.5 MB of
    markdown; none where the book is not on disk."""
    try:
        from nothingup.corpus.reasoning import book

        base = book.root()
        if not base.is_dir():
            return []
        return [str(p.relative_to(paths.ROOT)) for p in book.chapters(base)]
    except Exception:  # noqa: BLE001 - a book that cannot be read is not carried; the reading says what it lacks
        return []


def stage(rid: str, *, spec: dict | None = None) -> Path:
    """The files carried to a hired box: the manifest, exported from the store when the home no longer keeps a
    `data/manifest.sqlite` (12 November: the local SQLite copy was retired); any other `data/*.sqlite` is copied
    consistently. The papers' ledger is written into the same stage by `s2.papers`."""
    from nothingup.viable import manifest_store

    st = paths.data_dir() / "charter" / rid / "stage"
    if st.exists():
        shutil.rmtree(st)
    st.mkdir(parents=True)
    for db in paths.data_dir().glob("*.sqlite"):
        # the register is always exported from the store (13 November: an empty `data/manifest.sqlite`, made at 07:54
        # by a process that read the library from the file, was carried instead, and every box staged 0 books)
        if db.name == "manifest.sqlite":
            continue
        src = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        dst = sqlite3.connect(st / db.name)
        src.backup(dst)
        src.close()
        dst.close()
    if not (st / "manifest.sqlite").exists():
        spec_d = (spec or {}).get("data") or {}
        uses_megashards = bool(stage_megashard_packs(spec or {}) and not spec_d.get("recipe"))
        uses_rl = bool((spec or {}).get("rl") is not None and not spec_d.get("recipe"))
        has_eval_sets = bool(((spec or {}).get("eval") or {}).get("sets"))
        manifest_store.export_sqlite(st / "manifest.sqlite", empty=bool((uses_megashards or uses_rl) and not has_eval_sets))
    return st

