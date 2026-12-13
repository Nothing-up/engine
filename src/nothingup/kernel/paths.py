"""Where things live (Justin, 2026-11-07: "split the repo out into front end and backend and then the ships").

The repository has three parts, and every path Nothing Up names is found in one of them:

- **backend/**: the Python package (thorp/), its tests, scripts, the Alembic migrations and alembic.ini.
- **frontend/**: the dashboard's pages (Astro; `pnpm --dir frontend dev` on 4321). `thorp dash` serves only the JSON
  API (8787), which the pages call; a build into backend/thorp/dash/static is not served by it.
- **ships/**: what the voyages are made of: specs/ (and the standing queue), lists/ (the libraries and
  decks), fitouts/ (the saved fitouts) and plans/. What the voyages found is in Postgres (metasystem.s4_reports).

Runtime state stays out of git at the repository root: data/ (NOTHINGUP_DATA) and ledger.sqlite (NOTHINGUP_LEDGER).

A path in a spec or a script ("lists/stores/prose.csv", "specs/queue.txt", "scripts/make_fitout.py") is
relative to the repository as it was, one folder: `resolve` (and `ROUTER / ...`) find it by its first part.
NOTHINGUP_SHIPS overrides where the ships live, so tests can use a temporary one.

Two folders were sorted on 2 December 2026 without renaming anything the store records:
- a list named for a size ("lists/50m-shelf-v1.csv") lives in that size's folder (lists/50m/50m-shelf-v1.csv)
  once it has been moved there; the flat place is looked at first, so a list not yet moved still resolves;
- a script ("scripts/make_7m_c8.py") is looked for in scripts/, then scripts/make/ and scripts/once/.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
ROOT = BACKEND.parent  # the repository or site-packages parent
FRONTEND = ROOT / "frontend"

SHIPS_PARTS = {"specs", "lists", "fitouts", "plans"}
BACKEND_PARTS = {"nothingup", "tests", "scripts", "migrations", "alembic.ini", "pyproject.toml", "uv.lock"}

SIZED_LIST = re.compile(r"^(\d+[km])-")  # "50m-shelf-v1.csv" -> lists/50m/
SCRIPT_FOLDERS = ("make", "once")  # scripts/make: generators; scripts/once: one-off runs and readings


def default_user_data_dir() -> Path:
    """Writable per-user application data directory on macOS, Windows, and Linux."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "org.nothingup.factory"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "NothingUp" / "Factory"
        return Path.home() / "AppData" / "Local" / "NothingUp" / "Factory"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "nothingup"
    return Path.home() / ".nothingup"


def ships_dir() -> Path:
    explicit = os.environ.get("NOTHINGUP_SHIPS")
    if explicit:
        return Path(explicit)
    repo_ships = ROOT / "ships"
    if repo_ships.is_dir():
        return repo_ships
    return default_user_data_dir() / "ships"


def data_dir() -> Path:
    explicit = os.environ.get("NOTHINGUP_DATA")
    if explicit:
        return Path(explicit)
    repo_data = ROOT / "data"
    if (ROOT / "pyproject.toml").is_file() and repo_data.is_dir():
        return repo_data
    return default_user_data_dir() / "data"


def ledger_path() -> Path:
    explicit = os.environ.get("NOTHINGUP_LEDGER")
    if explicit:
        return Path(explicit)
    return data_dir() / "ledger.sqlite"


def manifest_path() -> Path:
    return data_dir() / "manifest.sqlite"


def catalogue_dir() -> Path:
    return data_dir() / "catalogue"


def texts_dir(source: str = "gutenberg") -> Path:
    return data_dir() / "texts" / source


def tokenisers_dir() -> Path:
    return data_dir() / "tokenisers"


def shards_dir() -> Path:
    return data_dir() / "shards"


def checkpoints_dir() -> Path:
    return data_dir() / "checkpoints"


def runs_dir() -> Path:
    return data_dir() / "runs"


def fitouts_dir() -> Path:
    """The saved fitouts: ship material, kept in git (ships/fitouts), not runtime state."""
    return ships_dir() / "fitouts"


def resolve(p: str | Path) -> Path:
    """A path as specs and scripts name it, found in its part of the repository by its first part:
    specs, lists, fitouts, plans in ships/; thorp, tests, scripts, migrations in backend/; data and
    anything else at the repository root."""
    p = Path(p)
    if p.is_absolute():
        return p
    head = p.parts[0] if p.parts else ""
    if head in SHIPS_PARTS:
        return sized_list(ships_dir() / p)
    if head == "scripts" and len(p.parts) == 2:
        return script(p.parts[1])
    if head in BACKEND_PARTS:
        return BACKEND / p
    if head == "data":
        return data_dir().joinpath(*p.parts[1:])
    if head == "ledger.sqlite":
        return ledger_path()
    if head == "ships":
        return sized_list(ROOT / p)
    return ROOT / p


def sized_list(p: Path) -> Path:
    """A list directly under lists/ whose name starts with a size: the flat file if it is still there, else the one in
    the size's folder. A new list goes to the size's folder when that folder exists."""
    m = SIZED_LIST.match(p.name)
    if m is None or p.parent.name != "lists" or p.exists():
        return p
    folder = p.parent / m.group(1)
    return folder / p.name if folder.is_dir() else p


def script(name: str) -> Path:
    """A script by its file name: scripts/ itself first, then scripts/make/ and scripts/once/."""
    top = BACKEND / "scripts" / name
    if top.exists():
        return top
    for folder in SCRIPT_FOLDERS:
        q = BACKEND / "scripts" / folder / name
        if q.exists():
            return q
    return top


class _Router:
    """The repository as one folder, for code that joins paths onto it (`ROUTER / "lists" / "x.csv"`,
    `ROUTER.glob("lists/content-*.csv")`): each path goes to its part (resolve)."""

    def __truediv__(self, other: str | Path) -> Path:
        return resolve(other)

    def joinpath(self, *parts: str | Path) -> Path:
        return resolve(Path(*parts))

    def glob(self, pattern: str):
        head, _, rest = pattern.partition("/")
        if not rest:
            return ROOT.glob(pattern)
        found = list(resolve(head).glob(rest))
        m = SIZED_LIST.match(rest)
        if head == "lists" and m and "/" not in rest:  # a sized pattern also finds the lists moved to the size's folder
            found += list(resolve(head).joinpath(m.group(1)).glob(rest))
        return iter(found)

    def rglob(self, pattern: str):
        return ROOT.rglob(pattern)

    def __fspath__(self) -> str:
        return str(ROOT)

    def __str__(self) -> str:
        return str(ROOT)

    def __repr__(self) -> str:
        return f"<the repository at {ROOT}, routed by part>"


ROUTER = _Router()
