"""The ARC science corpus: grade-school science sentences, the direct diet for the ARC mark.

The Allen Institute for AI's ARC release (`ARC-V1-Feb2018.zip`) carries `ARC_Corpus.txt`: about 14
million science sentences assembled for ARC-Easy and ARC-Challenge. It is the content the ARC mark
actually asks for — short, plain, grade-school science statements — rather than newspapers or law.

Licence: the ARC dataset is CC BY-SA 4.0 (the release's own terms); the corpus is a mixture of
science text collected for research use. It is admitted on the modern set's licence basis.

    uv run thorp gather arc-corpus --set modern --limit 100
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path

from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

KEY = "arc-corpus"
PREFIX = "arc-"
NAME = "ARC science corpus"
ZIP_URL = "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip"
ZIP = "ARC-V1-Feb2018.zip"
MEMBER = "ARC-V1-Feb2018-2/ARC_Corpus.txt"
TARGET_CHARS = 1_000_000  # about 200,000 words a volume
PUBLISHED = 2018


def corpus_path() -> Path:
    """The extracted corpus text, downloaded once (about 680 MB zipped)."""
    p = paths.data_dir() / "arc" / "ARC_Corpus.txt"
    if p.exists() and p.stat().st_size > 0:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    zpath = p.parent / ZIP
    if not zpath.exists():
        import requests

        from nothingup.corpus.sources.gutenberg import USER_AGENT

        part = zpath.with_suffix(".part")
        with requests.get(ZIP_URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=900) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        with z.open(MEMBER) as src, p.open("wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    return p


def _volumes(path: Path, *, limit: int | None = None, offset: int = 0) -> Iterator[BulkBook]:
    buffers: list[str] = []
    size = 0
    n = 0
    seen = yielded = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            buffers.append(text)
            size += len(text) + 1
            if size < TARGET_CHARS:
                continue
            n += 1
            vol = BulkBook(
                ident=safe_id(f"{n:03d}"),
                title=f"{NAME} · volume {n}",
                authors="Allen Institute for AI",
                language="en",
                published=PUBLISHED,
                origin=ZIP_URL,
                text="\n".join(buffers),
                extra={"lines": len(buffers), "chars": size},
            )
            buffers, size = [], 0
            if seen < offset:
                seen += 1
                continue
            yield vol
            yielded += 1
            if limit is not None and yielded >= limit:
                return
    if buffers:
        n += 1
        if seen < offset:
            return
        yield BulkBook(
            ident=safe_id(f"{n:03d}"),
            title=f"{NAME} · volume {n}",
            authors="Allen Institute for AI",
            language="en",
            published=PUBLISHED,
            origin=ZIP_URL,
            text="\n".join(buffers),
            extra={"lines": len(buffers), "chars": size},
        )


class ARCCorpus:
    key = KEY
    prefix = PREFIX
    name = NAME
    unsigned = False

    def books(self, *, limit: int | None = None, offset: int = 0, path: str = "", **_):
        p = Path(path) if path else corpus_path()
        if p.is_dir():
            p = p / "ARC_Corpus.txt"
        if not p.exists():
            return
        yield from _volumes(p, limit=limit, offset=offset)


register_bulk(ARCCorpus())
