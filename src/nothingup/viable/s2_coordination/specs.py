"""Canonical spec resolution for S2/S3/S3*/S4 (24 November 2026, VSM audit #1).

Rendered specs moved to JSON (`ships/specs/voyages/*.json`, 23 November) while legacy specs remain YAML.
Every governance reader — `lanes`, `queue_store`, `queue_plan`, `charter_policy`, `liberty_machine`
(`lint_queue`, `audit`, `_compute_expedition_states`), and `s4_intelligence/backlog` — resolves and loads
specs through this single module so no system is silently blind to `.json` voyages.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from nothingup.kernel import paths

RESERVED_PREFIXES = ("cmd", "wait", "hold", "fill")
FILL_PREFIX = "fill:"


def strip_queue_prefixes(text: str, lane_names: Iterable[str] | None = None) -> tuple[str, str, bool]:
    """Strip optional `fill:` and lane prefix (`mac:`, `vast:`, or any known lane).

    Returns `(lane, body, is_fill)`. `cmd:`, `wait:` and `hold:` are kinds of line, never lane names.
    """
    s = text.strip()
    is_fill = False
    if s.startswith(FILL_PREFIX):
        is_fill = True
        s = s[len(FILL_PREFIX) :].strip()
    m = re.match(r"([A-Za-z][A-Za-z0-9_-]*):", s)
    if m:
        head = m.group(1)
        if head == "mac":
            return "mac", s[m.end() :].strip(), is_fill
        if head not in RESERVED_PREFIXES:
            known = set(lane_names) if lane_names is not None else {"mac", "vast"}
            if head in known:
                return head, s[m.end() :].strip(), is_fill
    return "mac", s, is_fill


def resolve_spec(payload: str, specs_dir: Path | None = None) -> Path | None:
    """Resolve a spec payload (`voyages/400k@c21`, `fitouts/a`, or a path with extension) to its file.

    Prefers `.json` over `.yaml` (matching `lanes.command`), then falls back to an exact file path.
    """
    payload = (payload or "").strip()
    if not payload or payload.startswith("-"):
        return None
    root = specs_dir or paths.resolve("specs")
    for candidate in (root / f"{payload}.json", root / f"{payload}.yaml", root / payload):
        if candidate.is_file():
            return candidate
    return None


def find_spec_by_name(name: str, specs_dir: Path | None = None) -> Path | None:
    """Find a spec file anywhere under `specs_dir` by stem (`name`), preferring `.json` over `.yaml`."""
    name = (name or "").strip()
    if not name:
        return None
    root = specs_dir or paths.resolve("specs")
    if not root.exists():
        return None
    for ext in (".json", ".yaml"):
        hit = next((p for p in root.rglob(f"{name}{ext}") if p.is_file()), None)
        if hit is not None:
            return hit
    return None


def load_spec_path(path: Path | None) -> dict | None:
    """Load a `.json` or `.yaml` spec file as a dict, returning None on missing/invalid content."""
    if path is None or not path.is_file():
        return None
    if path.suffix.lower() == ".json":
        with contextlib.suppress(Exception):
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        return None
    import yaml

    with contextlib.suppress(Exception):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    return None


_ARCHIVE_CACHE: dict[Path, tuple[dict[str, dict], dict[str, dict]]] = {}


def _archive_index(specs_dir: Path | None = None) -> tuple[dict[str, dict], dict[str, dict]]:
    """Lazily load `archive_specs.jsonl.gz` into `(by_rel_path, by_name)` lookup dicts."""
    root = specs_dir or paths.resolve("specs")
    archive = root / "archive_specs.jsonl.gz"
    if archive in _ARCHIVE_CACHE:
        return _ARCHIVE_CACHE[archive]
    by_path: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    if archive.is_file():
        import gzip

        with contextlib.suppress(Exception):
            with gzip.open(archive, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    spec = row.get("spec")
                    if not isinstance(spec, dict):
                        continue
                    rel = str(row.get("path") or "")
                    stem = str(row.get("name") or "")
                    if rel:
                        by_path[rel] = spec
                        by_path[rel.removesuffix(".json").removesuffix(".yaml")] = spec
                    if stem and stem not in by_name:
                        by_name[stem] = spec
    _ARCHIVE_CACHE[archive] = (by_path, by_name)
    return by_path, by_name


def _load_from_archive(payload: str, specs_dir: Path | None = None) -> dict | None:
    key = (payload or "").strip()
    if not key:
        return None
    by_path, by_name = _archive_index(specs_dir)
    return by_path.get(key) or by_name.get(key)


def load_spec(payload: str, specs_dir: Path | None = None) -> dict | None:
    """Resolve and load a spec payload from `fleet.run_specs` (at home), on-disk `.json`/`.yaml`, or `archive_specs.jsonl.gz`."""
    from nothingup.viable import spec_store, store

    if specs_dir is not None:
        on_disk = load_spec_path(resolve_spec(payload, specs_dir))
        if on_disk is not None:
            return on_disk
        if not store.aboard():
            in_db = spec_store.get_spec(payload)
            if in_db is not None:
                return in_db
        return _load_from_archive(payload, specs_dir)

    if not store.aboard():
        in_db = spec_store.get_spec(payload)
        if in_db is not None:
            return in_db
    on_disk = load_spec_path(resolve_spec(payload, None))
    if on_disk is not None:
        return on_disk
    return _load_from_archive(payload, None)


def find_spec_dict(name: str, specs_dir: Path | None = None) -> dict | None:
    """Find and load a spec by stem `name` from `fleet.run_specs`, anywhere under `specs_dir`, or `archive_specs.jsonl.gz`."""
    from nothingup.viable import spec_store, store

    if specs_dir is not None:
        on_disk = load_spec_path(find_spec_by_name(name, specs_dir))
        if on_disk is not None:
            return on_disk
    if not store.aboard():
        in_db = spec_store.get_spec(name)
        if in_db is not None:
            return in_db
    on_disk = load_spec_path(find_spec_by_name(name, specs_dir))
    if on_disk is not None:
        return on_disk
    return _load_from_archive(name, specs_dir)


def spec_exists(payload: str, specs_dir: Path | None = None) -> bool:
    """Whether `payload` resolves in `fleet.run_specs`, on disk under `specs_dir`, or in `archive_specs.jsonl.gz`."""
    from nothingup.viable import spec_store, store

    if resolve_spec(payload, specs_dir) is not None:
        return True
    if not store.aboard() and spec_store.has_spec(payload):
        return True
    return _load_from_archive(payload, specs_dir) is not None
