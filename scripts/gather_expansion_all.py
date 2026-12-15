#!/usr/bin/env python3
"""End-to-end resumable orchestrator to fetch and gather all 21 Library expansion sources.

Runs two concurrent workers (one for direct web/git/XML expansion sources, one for Hugging Face
Common Pile v0.1 `_filtered` streams with `prune_cache=True` to keep disk usage bounded), setting
`NOTHINGUP_GATHER_UNLOCKED` for the 21 expansion keys so they never block other Library gathers.

Examples:
    .venv/bin/python scripts/gather_expansion_all.py
    .venv/bin/python scripts/gather_expansion_all.py --track common-pile --cp-limit 50
    .venv/bin/python scripts/gather_expansion_all.py --track direct --fetch-limit 200
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import nothingup.corpus  # noqa: E402, F401
import nothingup.viable  # noqa: E402, F401
from nothingup.corpus import gather  # noqa: E402
from nothingup.corpus.sources import common_pile_open as cpo  # noqa: E402
from nothingup.corpus.sources import open_knowledge_expansion as exp  # noqa: E402
from nothingup.kernel import paths  # noqa: E402

DIRECT_ORDER: tuple[str, ...] = (
    "tool-rust-rfcs",
    "maths-oeis",
    "gov-nz-legislation",
    "sci-nasa-ntrs",
    "sci-nist-pubs",
    "gov-au-pc-reports",
    "kno-wiktionary",
    "maths-isabelle-afp",
    "kno-mit-ocw",
)

COMMON_PILE_ORDER: tuple[str, ...] = (
    "common-pile-peps",
    "common-pile-pdr",
    "common-pile-news",
    "common-pile-wikimedia-extra",
    "common-pile-bhl",
    "common-pile-regulations",
    "common-pile-usgpo",
    "common-pile-arxiv",
    "common-pile-pubmed",
    "common-pile-pes2o",
    "common-pile-caselaw",
    "common-pile-uspto",
)

_LOG_LOCK = threading.Lock()


def make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with _LOG_LOCK:
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    return log


def run_direct_track(fetch_limit: int, *, commercial_only: bool, log) -> None:
    fetcher = _REPO_ROOT / "scripts" / "expansion_fetch.py"
    keys = [k for k in DIRECT_ORDER if not (commercial_only and exp.SOURCES[k]["wall"])]
    for key in keys:
        log(f"[direct] fetching {key} (limit={fetch_limit})...")
        try:
            proc = subprocess.run(
                [sys.executable, str(fetcher), "--source", key, "--limit", str(fetch_limit)],
                capture_output=True,
                text=True,
                check=False,
            )
            for ln in (proc.stdout or "").splitlines():
                if ln.strip():
                    log(f"[direct:{key}] {ln.strip()}")
            if proc.returncode != 0:
                log(f"[direct:{key}] fetch exited {proc.returncode}: {(proc.stderr or '')[-250:]}")
        except Exception as e:  # noqa: BLE001
            log(f"[direct:{key}] fetch error: {e}")
            continue

        log(f"[direct] gathering {key} into Library...")
        try:
            gather.run(
                key,
                set_name="modern",
                allow_unsigned=True,
                log=lambda m, k=key: log(f"[gather:{k}] {m}"),
            )
        except Exception as e:  # noqa: BLE001
            log(f"[direct:{key}] gather error: {e}")


def run_common_pile_track(cp_limit: int | None, log) -> None:
    valid = {s.key for s in cpo.EXPANSION_SOURCES}
    for key in COMMON_PILE_ORDER:
        if key not in valid:
            continue
        log(f"[common-pile] gathering {key} (limit={cp_limit or 'all'}, prune_cache=True)...")
        try:
            gather.run(
                key,
                limit=cp_limit,
                set_name="modern",
                allow_unsigned=True,
                prune_cache=True,
                log=lambda m, k=key: log(f"[gather:{k}] {m}"),
            )
        except Exception as e:  # noqa: BLE001
            log(f"[common-pile:{key}] gather error: {e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and gather all 21 Library expansion sources")
    ap.add_argument("--track", choices=["all", "direct", "common-pile"], default="all")
    ap.add_argument("--fetch-limit", type=int, default=200, help="Per-source item cap for direct web/API fetchers")
    ap.add_argument(
        "--cp-limit",
        type=int,
        default=None,
        help="Optional max volumes per Common Pile source (default: gather all volumes)",
    )
    ap.add_argument("--commercial-only", action="store_true", help="Skip research-only sources (kno-mit-ocw)")
    args = ap.parse_args(argv)

    # Allow all 21 expansion sources to gather independently without contending on the global intake lock.
    existing = os.environ.get("NOTHINGUP_GATHER_UNLOCKED", "").strip()
    all_keys = " ".join((*DIRECT_ORDER, *COMMON_PILE_ORDER))
    os.environ["NOTHINGUP_GATHER_UNLOCKED"] = f"{existing} {all_keys}".strip()

    log_path = paths.data_dir() / "logs" / "expansion-gather.log"
    log = make_logger(log_path)
    log(f"Starting Library expansion orchestrator (track={args.track}, fetch_limit={args.fetch_limit}, cp_limit={args.cp_limit})")

    threads: list[threading.Thread] = []
    if args.track in ("all", "direct"):
        threads.append(
            threading.Thread(
                target=run_direct_track,
                args=(args.fetch_limit,),
                kwargs={"commercial_only": args.commercial_only, "log": log},
                name="direct-track",
            )
        )
    if args.track in ("all", "common-pile"):
        threads.append(
            threading.Thread(
                target=run_common_pile_track,
                args=(args.cp_limit, log),
                name="common-pile-track",
            )
        )

    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log("Library expansion orchestrator finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
