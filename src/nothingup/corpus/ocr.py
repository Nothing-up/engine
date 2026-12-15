"""OCR for the state libraries' digitised pages (16 November): images in, text out, with the engine on record.

The state libraries' bulk form is page images (IIIF/scans), not text, so a corpus needs an OCR pass. The
engine is Tesseract's CLI (local, offline, CPU): `tesseract <image> stdout -l eng`. A page is processed alone
and its text kept, so a disputed entry can be re-run page by page with the same engine version.

The pass belongs inside acquisition's S1, between the fetch and the post-fetch gate (see acquisition.py); the
manifest row's sha1 and chars are then of the OCR'd text, and the engine and version are recorded beside it.

    tesseract is not on this Mac yet: `brew install tesseract`
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def available() -> bool:
    return shutil.which("tesseract") is not None


def version() -> str:
    if not available():
        return "tesseract not installed"
    try:
        out = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, timeout=10)
        return (out.stdout or out.stderr).splitlines()[0].strip() if (out.stdout or out.stderr) else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def page(image: str | Path, lang: str = "eng", timeout: float = 120.0) -> str:
    """One page's text. Raises RuntimeError with the remedy when tesseract is absent or fails."""
    if not available():
        raise RuntimeError("tesseract is not installed: `brew install tesseract` (and `brew install tesseract-lang` for more languages)")
    try:
        out = subprocess.run(["tesseract", str(image), "stdout", "-l", lang], capture_output=True, text=True,
                             timeout=timeout)  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"tesseract failed on {image}: {e.__class__.__name__}: {e}") from e
    if out.returncode != 0:
        raise RuntimeError(f"tesseract failed on {image}: {(out.stderr or '').strip()[:200]}")
    return out.stdout


def read(image: bytes, lang: str = "eng", timeout: float = 120.0) -> str:
    """OCR raw image bytes via a temporary file."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".img", delete=True) as tmp:
        tmp.write(image)
        tmp.flush()
        return page(tmp.name, lang=lang, timeout=timeout)


def pages(images: list[str | Path], lang: str = "eng") -> str:
    """The pages joined in order, a blank line between them."""
    return "\n\n".join(page(p, lang=lang) for p in images)
