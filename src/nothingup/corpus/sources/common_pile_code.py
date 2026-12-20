"""Common Pile's Stack v2 Edu: educational code under permissive licences, the text held inline (9 December 2026)

Justin, 9 December ("Yes, fetch those"): code was the gap in the commercial Base B corpus, and the Stack-Edu gather (stack_edu.py)
stalled because it fetches every file from Software Heritage one at a time. Common Pile's `stackv2_edu_filtered` is
the same Stack-Edu selection (files a classifier scored as teaching code), kept only where the file's licence is
permissive, with the text in the shard. A file is read when its licence type is permissive, it is not generated or
vendored, and it is 100 KB or shorter; a Python file sharing a 13-word run with HumanEval is left out (stack_edu.clean).
Each file carries its provenance on its first line, as stack_edu.render writes it: `# owner/repo/path · MIT`.

The shards run a language at a time (Markdown, C, C++, C#, Go, Java, JavaScript, PHP, Python, ...), so a source
reads only the shards whose first file, or the next shard's first file, is in its language. Records are packed into
~4M-character volumes (packing.py).

    cd backend && uv run python scripts/make/fetch_common_pile_talk.py stackv2_edu_filtered   # 83 GB, the shards
    uv run thorp gather common-pile-code-python --set modern --allow-unsigned
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator

from nothingup.corpus.sources.bulk import hf_download, hf_files, hf_home, register_bulk
from nothingup.corpus.sources.packing import pack

REPO = "common-pile/stackv2_edu_filtered"
MAX_BYTES = 100_000  # longer is a bundle or generated data, not teaching code (stack_edu.MAX_BYTES)
LANGS = {  # our key -> (Stack's language, comment mark, name)
    "python": ("Python", "#", "Python"), "javascript": ("JavaScript", "//", "JavaScript"),
    "typescript": ("TypeScript", "//", "TypeScript"), "shell": ("Shell", "#", "Shell"),
    "c": ("C", "//", "C"), "cpp": ("C++", "//", "C++"), "rust": ("Rust", "//", "Rust"), "go": ("Go", "//", "Go"),
    "java": ("Java", "//", "Java"),
}  # fmt: skip


def shard_languages() -> dict[str, str]:
    """Each shard's first file's language, cached beside the HF file list (data/catalogue/stackv2-edu-languages.json)."""
    from nothingup.corpus.sources.base import atomic_write_text

    cache = hf_home().parent / "stackv2-edu-languages.json"
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    files = [f for f in hf_files(REPO) if f.endswith(".json.gz")]
    dirty = False
    for f in files:
        if f not in known:
            try:
                with gzip.open(hf_download(REPO, f), "rt", encoding="utf-8", errors="replace") as g:
                    first_line = g.readline()
                    known[f] = json.loads(first_line)["metadata"]["language"] if first_line.strip() else ""
            except (OSError, json.JSONDecodeError, KeyError):
                known[f] = ""
            dirty = True
    if dirty:
        atomic_write_text(cache, json.dumps(known, indent=1))
    return {f: known[f] for f in files}


def shards_for(language: str) -> list[str]:
    firsts = shard_languages()
    files = list(firsts)
    matched = [f for i, f in enumerate(files) if language in (firsts[f], firsts[files[i + 1]] if i + 1 < len(files) else None)]
    # Fallback: if a small language is wholly contained mid-shard (never appears as record 0), scan all shards.
    return matched if matched else files


def _is_truthy_flag(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("true", "1", "yes")


def readable(md: dict, language: str) -> bool:
    try:
        length = int(float(md.get("length_bytes") or 0))
    except (TypeError, ValueError):
        return False
    return (
        md.get("language") == language
        and md.get("license_type") == "permissive"
        and not _is_truthy_flag(md.get("is_generated"))
        and not _is_truthy_flag(md.get("is_vendor"))
        and 0 < length <= MAX_BYTES
    )


class CommonPileCode:
    unsigned = True  # many files, each by its own repository's authors

    def __init__(self, lang: str):
        self.language, self.comment, label = LANGS[lang]
        self.key, self.prefix = f"common-pile-code-{lang}", f"cpc{lang}-"
        self.name = f"Stack v2 Edu · {label} (Common Pile, permissive)"

    def records(self) -> Iterator[tuple[str, str | None]]:
        clean = None
        if self.language == "Python":
            from nothingup.corpus.sources.stack_edu import clean
        for f in shards_for(self.language):
            with gzip.open(hf_download(REPO, f), "rt", encoding="utf-8", errors="replace") as g:
                for line in g:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    md = r.get("metadata") or {}
                    code = (r.get("text") or "").strip("\n")
                    if not code.strip() or not readable(md, self.language):
                        continue
                    if clean is not None and not clean(code):
                        continue
                    repo_name = md.get("repo_name") or ""
                    rel_path = md.get("path") or ""
                    sep = "" if (not repo_name or not rel_path or rel_path.startswith("/")) else "/"
                    head = f"{self.comment} {repo_name}{sep}{rel_path} · {md.get('license') or 'permissive'}"
                    day = str(md.get("committer_date") or "")[:10]
                    yield f"{head}\n{code}", (day if day[:2] in ("19", "20") else None)

    def books(self, *, limit: int | None = None, offset: int = 0, **_):
        yield from pack(self.records(), key=self.key, prefix=self.prefix, name=self.name,
                        authors="Each file's repository authors (Stack v2 Edu, Common Pile)",
                        origin=f"https://huggingface.co/datasets/{REPO}", licence="permissive-per-file",
                        offset=offset, limit=limit)  # fmt: skip


SOURCES = [CommonPileCode(k) for k in LANGS]
for _s in SOURCES:
    register_bulk(_s)
