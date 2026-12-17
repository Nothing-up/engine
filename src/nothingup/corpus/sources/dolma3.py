"""Ai2's Dolma 3, the parts that pass the commercial-base test (9 December 2026).

Justin: "I don't mind if we use training on model outputs as long as we can use it for a commercial base", then
"Yes, add them" (catalog.DOLMA3_KEYS) and "ok build an adapter and start gathering". Each key reads only its own
folders of one Hugging Face repository; Dolmino's GPT, Gemini, Claude-bearing, Llama-derived and WildChat folders are
never named here, so they are never downloaded.

    dolma3-mix-150b         allenai/dolma3_mix-150B-1025          every folder but Common Crawl's adult_content
    dolma3-cranemath        allenai/dolma3_dolmino_mix-100B-1025  data/cranemath            (Qwen3)
    dolma3-megamatt         allenai/dolma3_dolmino_mix-100B-1025  data/megamatt             (Qwen3)
    dolma3-wiki-rcqa        allenai/dolma3_dolmino_mix-100B-1025  data/wiki_to_rcqa-part*   (Qwen2.5 32B Instruct)
    dolma3-qwq-traces       allenai/dolma3_dolmino_mix-100B-1025  data/qwq-reasoning-traces (QwQ-32B)
    dolma3-longmino-synth   allenai/dolma3_longmino_mix-50B-1025  data/lc_synth-*           (OLMo 2 Instruct 32B)

The second round (Justin, 9 December: "Yes, add them"), each with a row filter where only part of a folder passes:

    dolma3-nemotron-qa      data/nemotron-synth-qa          Common Crawl pages with QA pairs by Mistral NeMo 12B
    dolma3-math-books       data/dolmino-math, the Matrix   Cosmopedia-style maths textbooks (Mixtral, inferred) and
                            book_math and book_science      human-written science papers; LibreTexts rows out
                            files only
    dolma3-cranecode        data/cranecode                  Python rewritten by Qwen2.5-Coder-32B, permissive rows only

Dolmino Math's other files are never read: TinyGSM-MIND (GPT-3.5's TinyGSM underneath), the ajibawa, personahub and
MetaMath sets (GPT-written or no writer named), and a GSM8K test split (`gsm8k_socratic_test`), which would leak the
benchmark.

Rows are Dolma's jsonl.zst (`text` plus metadata); only `text` is kept. A row Ai2 has withdrawn reads "[REMOVED]" and is
skipped. Rows are packed into volumes of about open_corpus.TARGET_CHARS, one shard's rows to its own volumes, so a
volume's ident names its shard (`<shard>-<n>`) and a shard is read whole or not at all.

The mix is 136 GB compressed (about 600 GB of text), so a shard is read once: when its last volume has been taken, the
shard goes into the source's ledger (data/catalogue/dolma3/<key>.done, with its volume count) and its cached file is
deleted. A second gather skips a ledgered shard without downloading it when the shard's last volume is in the register
(so a dry run, which registers nothing, skips nothing), and `--limit N` (volumes) can take a source in batches that
each let the intake lock go.

    uv run thorp gather dolma3-cranemath --set modern --allow-unsigned
    uv run thorp gather dolma3-mix-150b --set modern --allow-unsigned --limit 2000
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, hf_download, hf_files, register_bulk, safe_id
from nothingup.corpus.sources.open_corpus import SEP, TARGET_CHARS
from nothingup.kernel import paths

MIX = "allenai/dolma3_mix-150B-1025"
DOLMINO = "allenai/dolma3_dolmino_mix-100B-1025"
LONGMINO = "allenai/dolma3_longmino_mix-50B-1025"
MIN_CHARS = 200  # shorter than this is a stub, not a page
WITHDRAWN = "[REMOVED]"


def ledger_path(key: str) -> Path:
    return paths.data_dir() / "catalogue" / "dolma3" / f"{key}.done"


def done_shards(key: str) -> dict[str, int]:
    """The ledger: each shard read to its end, and how many volumes it made."""
    p = ledger_path(key)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        tag, _, n = line.partition(" ")
        if tag and n.isdigit():
            out[tag] = int(n)
    return out


def _mark_done(key: str, shard: str, volumes: int) -> None:
    p = ledger_path(key)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(f"{shard} {volumes}\n")


def _in_register(book_id: str) -> bool:
    from nothingup.corpus import manifest

    return manifest.get(book_id) is not None


def _forget(path: Path) -> None:
    """Delete a downloaded shard from the Hugging Face cache: the blob the snapshot links to, then the link."""
    blob = path.resolve()
    for p in (blob, path):
        try:
            p.unlink()
        except FileNotFoundError:
            pass


def read_rows(path: Path) -> Iterator[dict]:
    """A Dolma jsonl.zst shard, a row at a time (pyarrow's zstd stream: no extra dependency). A row that does not
    parse, as at the end of a truncated stream, is skipped."""
    import pyarrow as pa

    with pa.input_stream(str(path), compression="zstd") as raw:
        buf = b""
        while True:
            chunk = raw.read(1 << 22)
            if not chunk:
                break
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines.pop()
            for line in lines:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        if buf.strip():
            try:
                yield json.loads(buf)
            except json.JSONDecodeError:
                pass


def permissive_code(row: dict) -> bool:
    """CraneCode keeps the licence of the code it rewrote: only rows whose source code was permissively licensed."""
    return (row.get("metadata") or {}).get("license_type") == "permissive"


def not_libretexts(row: dict) -> bool:
    """Matrix book_science carries a few LibreTexts chemistry rows (mostly non-commercial licences): out."""
    return "libre_chem" not in json.dumps(row.get("metadata") or "")


def keep_text(row: dict) -> str | None:
    t = (row.get("text") or "").strip()
    if len(t) < MIN_CHARS or t == WITHDRAWN:
        return None
    return t


def shard_tag(file: str) -> str:
    """A shard's short name for its volumes' idents: collision-safe even when long paths truncate past 100 chars."""
    folder, name = file.split("/")[-2:]
    raw = safe_id(f"{folder}.{name.removesuffix('.jsonl.zst')}", limit=250)
    if len(raw) <= 100 and len(file.split("/")) <= 3:
        return raw
    h = hashlib.sha1(file.encode("utf-8")).hexdigest()[:8]
    return f"{raw[:91]}-{h}"


class Dolma3:
    unsigned = True

    def __init__(self, key: str, prefix: str, name: str, repo: str, patterns: tuple[str, ...],
                 skip: tuple[str, ...] = (), row_ok=None):  # fmt: skip
        self.key, self.prefix, self.name, self.repo = key, prefix, name, repo
        self.patterns, self.skip, self.row_ok = patterns, skip, row_ok

    def shards(self) -> list[str]:
        out: set[str] = set()
        for pat in self.patterns:
            out.update(f for f in hf_files(self.repo, pat) if f.endswith(".jsonl.zst"))
        return sorted(f for f in out if not any(s in f for s in self.skip))

    @staticmethod
    def _ident(tag: str, n: int) -> str:
        return safe_id(f"{tag}-{n:04d}", limit=110)

    def _volume(self, tag: str, n: int, docs: list[str]) -> BulkBook:
        return BulkBook(
            ident=self._ident(tag, n),
            title=f"{self.name} · {tag} · volume {n}",
            authors="Allen Institute for AI (Dolma 3); the texts' own authors and writers",
            language="en",
            published=2025,
            origin=f"https://huggingface.co/datasets/{self.repo}",
            text=SEP.join(docs) + "\n",
            extra={"source": self.key, "rows": len(docs), "shard": tag},
        )

    def books(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        keep_cache: bool = False,
        dry_run: bool = False,
        **_,
    ) -> Iterator[BulkBook]:
        """Volumes, shard by shard, skipping completed shards in the ledger. Respects `limit` per volume and
        never mutates the ledger or deletes HF cache during `--dry-run` or partial shard exits."""
        from nothingup.corpus.sources.bulk import hf_evict

        if limit is not None and limit <= 0:
            return
        done = done_shards(self.key)
        seen = skipped = 0
        files = self.shards()
        if os.environ.get("NOTHINGUP_SHARDS_REVERSE") == "1":
            files = files[::-1]
        for file in files:
            tag = shard_tag(file)
            if tag in done and (done[tag] == 0 or _in_register(f"{self.prefix}{self._ident(tag, done[tag])}")):
                continue
            if limit is not None and seen >= limit:
                return
            path = hf_download(self.repo, file)
            n, docs, chars, kept = 0, [], 0, set()
            shard_skipped_any = False
            shard_complete = True
            for row in read_rows(path):
                if self.row_ok is not None and not self.row_ok(row):
                    continue
                t = keep_text(row)
                if not t:
                    continue
                h = hashlib.sha1(t.encode("utf-8")).digest()
                if h in kept:
                    continue
                kept.add(h)
                docs.append(t)
                chars += len(t) + len(SEP)
                if chars < TARGET_CHARS:
                    continue
                n += 1
                if skipped < offset:
                    skipped += 1
                    shard_skipped_any = True
                else:
                    yield self._volume(tag, n, docs)
                    seen += 1
                    if limit is not None and seen >= limit:
                        shard_complete = False
                        docs, chars = [], 0
                        break
                docs, chars = [], 0
            if shard_complete and docs:
                n += 1
                if skipped < offset:
                    skipped += 1
                    shard_skipped_any = True
                else:
                    yield self._volume(tag, n, docs)
                    seen += 1
            # Only mark done and evict when the whole shard was consumed in a real (non-dry-run) gather.
            if shard_complete and not dry_run and not shard_skipped_any:
                _mark_done(self.key, tag, n)
                if not keep_cache:
                    hf_evict(path)


SOURCES = (
    Dolma3("dolma3-mix-150b", "d3mix-", "Dolma 3 Mix", MIX, ("data/*/*",), skip=("common_crawl-adult_content",)),
    # The whole Olmo 3 mix, not the 150B sample (17 December 2026): same folders, same exclusions.
    Dolma3("dolma3-mix-6t", "d3mix6t-", "Dolma 3 Mix (full)", "allenai/dolma3_mix-6T", ("data/*/*",),
           skip=("common_crawl-adult_content",)),
    Dolma3("dolma3-cranemath", "d3cm-", "CraneMath", DOLMINO, ("data/cranemath/*",)),
    Dolma3("dolma3-megamatt", "d3mm-", "MegaMatt", DOLMINO, ("data/megamatt/*",)),
    Dolma3("dolma3-wiki-rcqa", "d3rc-", "Wiki to RCQA", DOLMINO, ("data/wiki_to_rcqa-part*/*",)),
    Dolma3("dolma3-qwq-traces", "d3qwq-", "QwQ reasoning traces", DOLMINO, ("data/qwq-reasoning-traces/*",)),
    Dolma3("dolma3-longmino-synth", "d3lm-", "Longmino synthetic", LONGMINO, ("data/lc_synth-*/*",)),
    Dolma3("dolma3-nemotron-qa", "d3nq-", "Nemotron synthetic QA", DOLMINO, ("data/nemotron-synth-qa/*",)),
    Dolma3("dolma3-math-books", "d3mb-", "Maths and science books (Matrix)", DOLMINO,
           ("data/dolmino-math/dolmino_math_mathcoder2-synthmath_m-a-p_Matrix_filtered-math_book_*",),
           skip=("_test",), row_ok=not_libretexts),
    Dolma3("dolma3-cranecode", "d3cc-", "CraneCode (permissive)", DOLMINO, ("data/cranecode/*",),
           row_ok=permissive_code),
)

for _src in SOURCES:
    register_bulk(_src)
