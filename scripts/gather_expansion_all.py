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
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

# Default to the Thorp external library volume when mounted and unset.
if not os.environ.get("NOTHINGUP_DATA") and Path("/Volumes/Thorp/thorp-data").is_dir():
    os.environ["NOTHINGUP_DATA"] = "/Volumes/Thorp/thorp-data"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import nothingup.corpus  # noqa: E402, F401
import nothingup.viable  # noqa: E402, F401
from nothingup.corpus import gather, library_sources  # noqa: E402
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
    "common-pile-arxiv",
    "common-pile-pubmed",
    "common-pile-pes2o",
    "common-pile-uspto",
    "common-pile-caselaw",
    "common-pile-wikimedia-extra",
    "common-pile-news",
    "common-pile-usgpo",
    "common-pile-regulations",
    "common-pile-bhl",
    "common-pile-peps",
    "common-pile-pdr",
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


def run_direct_track(
    fetch_limit: int,
    *,
    commercial_only: bool,
    log,
    only_keys: tuple[str, ...] | None = None,
) -> None:
    fetcher = _REPO_ROOT / "scripts" / "expansion_fetch.py"
    base = only_keys if only_keys else DIRECT_ORDER
    keys = [k for k in base if not (commercial_only and exp.SOURCES[k]["wall"])]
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


def _gather_one_cp(key: str, cp_limit: int | None, log) -> None:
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


def run_common_pile_track(cp_limit: int | None, cp_workers: int, log) -> None:
    valid = {s.key for s in cpo.EXPANSION_SOURCES}
    keys = [k for k in COMMON_PILE_ORDER if k in valid]
    workers = max(1, cp_workers)
    log(f"[common-pile] starting {len(keys)} sources across {workers} parallel workers (limit={cp_limit or 'all'})")
    if workers == 1:
        for key in keys:
            _gather_one_cp(key, cp_limit, log)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_gather_one_cp, key, cp_limit, log) for key in keys]
        for fut in as_completed(futs):
            fut.result()


def _ensure_pg_env(log) -> None:
    """Resolve NOTHINGUP_PG from Azure Container App secrets when not already set in the environment."""
    if os.environ.get("NOTHINGUP_PG") or os.environ.get("THORP_PG"):
        return
    az = shutil.which("az")
    if not az:
        return
    try:
        raw = subprocess.check_output(
            [
                az,
                "containerapp",
                "secret",
                "show",
                "-n",
                "thorp-dash",
                "-g",
                "rg-nothingup-aue",
                "--secret-name",
                "thorp-pg",
                "-o",
                "json",
            ],
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        pg = json.loads(raw)["value"]
        if pg:
            os.environ["NOTHINGUP_PG"] = pg
            log("Loaded NOTHINGUP_PG from Azure Container App secret (thorp-dash/thorp-pg).")
    except Exception as e:  # noqa: BLE001
        log(f"Note: could not load NOTHINGUP_PG via az CLI ({e}); falling back to configured store.")


def _seed_expansion_sources(keys: tuple[str, ...], log) -> None:
    """Upsert canonical metadata for all 21 expansion sources into `library.sources`."""
    try:
        from sqlalchemy import text

        from nothingup.viable import store

        rows = [r for r in library_sources.seed_rows() if r["id"] in set(keys)]
        with store.session() as s:
            for r in rows:
                s.execute(
                    text(
                        """
                        INSERT INTO library.sources (
                            id, name, publisher, publisher_key, licence_id, is_mixed_licence,
                            licence_notes, rights_raw, wing, nation, status, kind, origin_kind,
                            adapter, holds, access, after_rule, url, how, unsigned
                        ) VALUES (
                            :id, :name, :publisher, :publisher_key, :licence_id, :is_mixed_licence,
                            :licence_notes, :rights_raw, :wing, :nation, :status, :kind, :origin_kind,
                            :adapter, :holds, :access, :after_rule, :url, :how, :unsigned
                        )
                        ON CONFLICT (id) DO UPDATE SET
                            name = EXCLUDED.name,
                            publisher = EXCLUDED.publisher,
                            licence_id = EXCLUDED.licence_id,
                            licence_notes = EXCLUDED.licence_notes,
                            rights_raw = EXCLUDED.rights_raw,
                            wing = EXCLUDED.wing,
                            status = EXCLUDED.status,
                            adapter = EXCLUDED.adapter,
                            holds = EXCLUDED.holds,
                            access = EXCLUDED.access,
                            after_rule = EXCLUDED.after_rule,
                            url = EXCLUDED.url,
                            how = EXCLUDED.how,
                            unsigned = EXCLUDED.unsigned
                        """
                    ),
                    r,
                )
            s.commit()
        log(f"Upserted {len(rows)} expansion source rows into library.sources.")
    except Exception as e:  # noqa: BLE001
        log(f"Warning: could not upsert library.sources rows ({e}).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and gather all 21 Library expansion sources")
    ap.add_argument("--track", choices=["all", "direct", "common-pile"], default="all")
    ap.add_argument("--fetch-limit", type=int, default=200, help="Per-source item cap for direct web/API fetchers")
    ap.add_argument(
        "--cp-limit",
        type=int,
        default=500,
        help="Max volumes per Common Pile source (default: 500 ≈ 2 GB / ~500M tokens; pass 0 for unlimited)",
    )
    ap.add_argument(
        "--cp-workers",
        type=int,
        default=4,
        help="Number of concurrent Common Pile worker threads (default: 4)",
    )
    ap.add_argument("--commercial-only", action="store_true", help="Skip research-only sources (kno-mit-ocw)")
    ap.add_argument(
        "--direct-keys",
        default="",
        help="Optional comma-separated subset of direct source keys to fetch & gather",
    )
    args = ap.parse_args(argv)
    cp_limit = None if args.cp_limit == 0 else args.cp_limit
    only_direct = tuple(k.strip() for k in args.direct_keys.split(",") if k.strip()) or None

    # Allow all 21 expansion sources to gather independently without contending on the global intake lock.
    existing = os.environ.get("NOTHINGUP_GATHER_UNLOCKED", "").strip()
    all_tuple = (*DIRECT_ORDER, *COMMON_PILE_ORDER)
    all_keys = " ".join(all_tuple)
    os.environ["NOTHINGUP_GATHER_UNLOCKED"] = f"{existing} {all_keys}".strip()

    log_path = paths.data_dir() / "logs" / "expansion-gather.log"
    log = make_logger(log_path)
    log(
        f"Starting Library expansion orchestrator (data_dir={paths.data_dir()}, "
        f"track={args.track}, fetch_limit={args.fetch_limit}, cp_limit={cp_limit}, cp_workers={args.cp_workers})"
    )
    _ensure_pg_env(log)
    _seed_expansion_sources(all_tuple, log)

    # Pre-warm benchmark decontamination index once on the main thread before spawning worker threads.
    from nothingup.corpus.sources import plain_knowledge as pk

    log("Pre-warming benchmark decontamination index (pk.evals)...")
    ev = pk.evals()
    log(f"Decontamination index ready ({len(ev.runs):,} 8-word benchmark runs loaded).")

    threads: list[threading.Thread] = []
    if args.track in ("all", "direct"):
        threads.append(
            threading.Thread(
                target=run_direct_track,
                args=(args.fetch_limit,),
                kwargs={"commercial_only": args.commercial_only, "log": log, "only_keys": only_direct},
                name="direct-track",
            )
        )
    if args.track in ("all", "common-pile"):
        threads.append(
            threading.Thread(
                target=run_common_pile_track,
                args=(cp_limit, args.cp_workers, log),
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
