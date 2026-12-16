"""The tags a box image is published under, computed without importing the engine (16 December audit, finding 7).

`.github/workflows/cuda-image.yml` runs this file as a script to name the image it builds, and the charter
(`s1_operations/charter.box_image`) calls the same functions to find it, so the two can never disagree:

    python3 src/nothingup/viable/s1_operations/box_image_tag.py          # cuda-<hash12>
    python3 src/nothingup/viable/s1_operations/box_image_tag.py lock     # lock-<hash12>

Until now the workflow published only `lock-`, `cu128` and `latest`, so the charter's first probe, `cuda-<hash>`, always
missed (an anonymous registry call and a 15 s timeout on every hire). And the coordinator's image held neither
`uv.lock` nor `Dockerfile.cuda`, so in Azure both hashes were None and the charter always fell back to `cu128`/`latest`
with a `uv sync` on the box (capped at 180 s) whenever the lock had moved on. Stdlib only."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # src/nothingup/viable/s1_operations/ -> the repository


def default_lock_path(root: Path = ROOT) -> Path:
    root_lock = root / "uv.lock"
    return root_lock if root_lock.exists() else (root / "backend" / "uv.lock")


def default_pyproject_path(root: Path = ROOT) -> Path:
    root_py = root / "pyproject.toml"
    return root_py if root_py.exists() else (root / "backend" / "pyproject.toml")


def default_cuda_dockerfile_path(root: Path = ROOT) -> Path:
    root_df = root / "Dockerfile.cuda"
    return root_df if root_df.exists() else (root / "backend" / "box" / "Dockerfile")


def lock_tag(lock: Path | None = None) -> str | None:
    """The box image's tag for this lock: `lock-` and the first 12 hex of uv.lock's sha256, as the workflow
    that builds it (.github/workflows/cuda-image.yml) names it. None when the lock cannot be read."""
    try:
        return "lock-" + hashlib.sha256((lock or default_lock_path()).read_bytes()).hexdigest()[:12]
    except OSError:
        return None


def norm_pkg_name(raw: str) -> str:
    base = re.split(r"[<>=!~;\[\s@]", raw.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def cuda_lock_tag(
    pyproject: Path | None = None,
    lock: Path | None = None,
    dockerfile: Path | None = None,
) -> str | None:
    """Canonical `cuda-<hash12>` tag hashing ONLY `[project.dependencies]`, `[dependency-groups.cuda]`,
    `[dependency-groups.cloud]`, `backend/box/Dockerfile`, and their transitive resolved packages in `uv.lock`.

    Edits to `web`, `corpus`, or `tagger` dependency groups never invalidate the CUDA box image.
    """
    py_path = pyproject or default_pyproject_path()
    lk_path = lock or default_lock_path()
    df_path = dockerfile or default_cuda_dockerfile_path()
    try:
        py = tomllib.loads(py_path.read_text(encoding="utf-8"))
        lk = tomllib.loads(lk_path.read_text(encoding="utf-8"))
        df_bytes = df_path.read_bytes() if df_path.exists() else b""
    except (OSError, ValueError):
        return None

    proj_deps = sorted(str(x) for x in (py.get("project") or {}).get("dependencies") or [])
    groups = py.get("dependency-groups") or {}
    cuda_deps = sorted(str(x) for x in groups.get("cuda") or [])
    cloud_deps = sorted(str(x) for x in groups.get("cloud") or [])

    # Build transitive closure over `uv.lock` [[package]] entries starting from project + cuda + cloud roots
    by_name: dict[str, list[dict]] = {}
    for pkg in lk.get("package") or []:
        n = norm_pkg_name(str(pkg.get("name") or ""))
        if n:
            by_name.setdefault(n, []).append(pkg)

    proj_name = norm_pkg_name(str((py.get("project") or {}).get("name") or ""))
    queue_names = {norm_pkg_name(d) for d in (proj_deps + cuda_deps + cloud_deps)}
    if proj_name:
        queue_names.add(proj_name)
    visited: set[str] = set()
    resolved_pkgs: list[dict] = []
    while queue_names:
        cur = queue_names.pop()
        if not cur or cur in visited:
            continue
        visited.add(cur)
        entries = by_name.get(cur) or []
        for ent in entries:
            resolved_pkgs.append(
                {
                    "name": ent.get("name"),
                    "version": ent.get("version"),
                    "source": ent.get("source"),
                }
            )
            for dep in ent.get("dependencies") or []:
                dn = norm_pkg_name(str(dep.get("name") if isinstance(dep, dict) else dep))
                if dn and dn not in visited:
                    queue_names.add(dn)
            if cur == proj_name:
                dev_deps = ent.get("dev-dependencies") or {}
                for grp in ("cuda", "cloud"):
                    for dep in dev_deps.get(grp) or []:
                        dn = norm_pkg_name(str(dep.get("name") if isinstance(dep, dict) else dep))
                        if dn and dn not in visited:
                            queue_names.add(dn)

    resolved_pkgs.sort(key=lambda d: (str(d.get("name") or ""), str(d.get("version") or "")))
    payload = {
        "project_dependencies": proj_deps,
        "cuda_group": cuda_deps,
        "cloud_group": cloud_deps,
        "resolved": resolved_pkgs,
        "dockerfile_sha256": hashlib.sha256(df_bytes).hexdigest(),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "cuda-" + hashlib.sha256(blob).hexdigest()[:12]


def main(argv: list[str] | None = None) -> int:
    what = (argv if argv is not None else sys.argv[1:] or ["cuda"])[0]
    tag = lock_tag() if what == "lock" else cuda_lock_tag()
    if not tag:
        print(f"no {what} tag: uv.lock, pyproject.toml or Dockerfile.cuda could not be read", file=sys.stderr)
        return 1
    print(tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
