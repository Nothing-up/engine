"""S2 local Mac GPU / unified-memory admission checks (extracted from `s2_coordination/lanes.py`)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

TWO_AT_ONCE = {"300k"}  # the only preset that may share the Mac's GPU with a second line of the same size
MEDIUM_PRESETS = {"7m", "9m"}  # 7M Ned Kelly hull (~14 MB weights, ~4-6 GB MLX training footprint)
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"
MAC_MIN_FREE_GB_SMALL = 6.0  # 300k / 1m / cmd (score, evals)
MAC_MIN_FREE_GB_MEDIUM = 8.0  # 7m / 9m local runs
MAC_MIN_FREE_GB_LARGE = 16.0  # 21m / 50m / 70m+ larger local runs


def ollama_loaded(url: str = OLLAMA_PS_URL, timeout: float = 0.3) -> list[dict]:
    """Models Ollama currently holds in VRAM/unified memory (`GET /api/ps`). Empty list when Ollama is not running."""
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001  (Ollama absent, refused, or sandboxed: no conflict)
        return []
    out = []
    for m in data.get("models") or []:
        vram = float(m.get("size_vram") or 0)
        if vram > 0:
            out.append({"name": str(m.get("name") or "model"), "vram_gb": vram / 1e9})
    return out


def mac_available_gb() -> float | None:
    """Reclaimable + free unified memory on macOS in GiB (`vm_stat`), or None on non-macOS / failure."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m_ps = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m_ps.group(1)) if m_ps else 16384
    pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(rf"{key}:\s+(\d+)", out)
        if m:
            pages += int(m.group(1))
    return (pages * page_size) / (1024**3) if pages > 0 else None


def mac_min_free_gb(ln=None) -> float:
    """Minimum available unified memory before starting a local Mac job; `NOTHINGUP_MAC_MIN_FREE_GB` overrides."""
    raw = os.environ.get("NOTHINGUP_MAC_MIN_FREE_GB")
    if raw is not None:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    preset = ((ln.spec or {}).get("model") or {}).get("preset") if ln is not None else None
    if ln is not None and ln.kind == "spec" and preset and preset not in TWO_AT_ONCE:
        if preset in MEDIUM_PRESETS:
            return MAC_MIN_FREE_GB_MEDIUM
        return MAC_MIN_FREE_GB_LARGE
    return MAC_MIN_FREE_GB_SMALL


def local_gpu_busy(ln=None, *, ollama=ollama_loaded, avail_gb=mac_available_gb) -> str | None:
    """Read-only admission check for the local Mac lane (25 November): yield politely when Ollama has a model
    loaded in VRAM (e.g. Inkling local testing) or when unified memory is below the job's floor, so S2 never
    collides with interactive local GPU work. Set `NOTHINGUP_OLLAMA_YIELD=0` to disable."""
    if getattr(ln, "lane", None) == "mac" and sys.platform != "darwin":
        # The Mac lane only sails on a Mac; a coordinator on Linux (e.g. the
        # cloud container) must not start its lines inside its own container.
        # This is not about sharing the GPU with Ollama, so it holds even
        # when NOTHINGUP_OLLAMA_YIELD=0.
        return f"mac lane on a non-Mac ({sys.platform}) — holding the Mac lane"
    if os.environ.get("NOTHINGUP_OLLAMA_YIELD") == "0":
        return None
    loaded = ollama()
    if loaded:
        summary = ", ".join(f"{m['name']} ({m['vram_gb']:.1f} GB)" for m in loaded[:3])
        return f"Ollama has {summary} loaded — yielding Mac GPU until idle"
    free = avail_gb()
    need = mac_min_free_gb(ln)
    if free is not None and free < need:
        return f"Mac memory tight ({free:.1f} GB available < {need:.0f} GB needed) — holding Mac lane"
    return None
