#!/usr/bin/env python3
"""End-to-end orchestrator to execute all 5 Character wing ROI levers + South African TRC into Postgres.

Mirrors `scripts/gather_expansion_all.py`:
  1. Resolves `NOTHINGUP_PG` from Azure Container App secret (`thorp-dash/thorp-pg`) if unset, and uses
     `/Volumes/Thorp/thorp-data` when mounted.
  2. Snapshots BEFORE Character wing totals from `library.bookcase_books`.
  3. Upserts all 19 new Character `library.sources` rows and aligns `au-identity` licence to `own`.
  4. Runs Lever 1 (`library_tree.sync_all`, including `classify_character()` over held stock).
  5. Gathers Lever 4 first-party commercial synthesizers (`char-who-she-is-synth`, `char-traits-dialogues`,
     `char-ratings-synth`) directly into Postgres.
  6. Fetches & gathers Lever 2 + South African TRC, Lever 3 (OA ethics, Rebus philosophy, broadened Wikisource),
     and Lever 4 external safety sets (`char-safety-wildjailbreak`, `char-safety-aegis`, `char-safety-pku-nc`).
  7. Optionally resumes `ratings-ncd` and runs Lever 5 Apache-2.0 distillation when a teacher endpoint is configured.
  8. Re-runs `library_tree.sync_all` and prints exact BEFORE vs AFTER Character wing stats by room & licence.

Examples:
    .venv/bin/python scripts/gather_character_all.py --stage lever1
    .venv/bin/python scripts/gather_character_all.py --stage all --fetch-limit 150
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import nothingup.corpus  # noqa: E402, F401
import nothingup.viable  # noqa: E402, F401
from nothingup.corpus import batch_gather, gather, library_rooms, library_tree  # noqa: E402
from nothingup.kernel import paths  # noqa: E402
from nothingup.viable import cloud_env  # noqa: E402

cloud_env.default_data_dir()
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SYNTH_SOURCES: tuple[str, ...] = (
    "char-who-she-is-synth",
    "char-traits-dialogues",
    "char-ratings-synth",
)

COMMERCIAL_FETCH_SOURCES: tuple[str, ...] = (
    "char-intl-human-rights",
    "char-open-philosophy-books",
    "char-wikisource-character",
    "char-oa-ethics-philosophy",
    "char-au-inquiries",
    "char-us-tribunals-oversight",
    "char-uk-inquiries",
    "char-safety-aegis",
    "char-safety-wildjailbreak",
)

TRC_AND_NC_SOURCES: tuple[str, ...] = (
    "char-za-trc-report",
    "char-za-trc-hearings",
    "char-za-trc-decisions",
    "char-safety-pku-nc",
)

DISTILL_SOURCES: tuple[str, ...] = (
    "char-authors-explained",
    "char-moral-reasoning",
)

ALL_CHARACTER_SOURCES: tuple[str, ...] = (
    *SYNTH_SOURCES,
    *COMMERCIAL_FETCH_SOURCES,
    *TRC_AND_NC_SOURCES,
    *DISTILL_SOURCES,
    "char-se-character-forums",
)


def make_logger(log_path: Path):
    return cloud_env.make_script_logger("", log_path)


def ensure_pg_env(log) -> None:
    cloud_env.ensure_pg_env(log=log, required=False)


def snapshot_character_wing(label: str, log) -> dict | None:
    try:
        t = library_rooms.tree()
        cw = next((w for w in t["wings"] if w["key"] == "character"), None)
        if not cw:
            return None
        log(
            f"[{label}] Character wing: docs={cw['documents']:,} | total={cw['tokens']/1e6:.2f}M tok | "
            f"commercial={cw['commercial_tokens']/1e6:.2f}M tok | research={cw['research_tokens']/1e6:.2f}M tok"
        )
        for r in cw["rooms"]:
            log(
                f"  room {r['key']:<24} docs={r['documents']:>6,} | "
                f"total={r['tokens']/1e6:>7.2f}M | comm={r['commercial_tokens']/1e6:>7.2f}M"
            )
            for bc in r["bookcases"]:
                log(
                    f"    bc {bc['key']:<26} docs={bc['documents']:>6,} | "
                    f"total={bc['tokens']/1e6:>7.2f}M | comm={bc['commercial_tokens']/1e6:>7.2f}M"
                )
        return cw
    except Exception as e:  # noqa: BLE001
        log(f"[{label}] snapshot error: {e}")
        return None


def seed_character_sources(log) -> None:
    from sqlalchemy import text

    from nothingup.viable import store

    seeded = batch_gather.seed_sources(ALL_CHARACTER_SOURCES, log=log)
    with store.session() as s:
        # Align `au-identity` first-party documents to `own` (commercial-clean)
        updated_id = s.execute(
            text(
                "UPDATE library.documents SET licence_id = 'own', rights = 'own' "
                "WHERE source = 'au-identity' AND licence_id <> 'own'"
            )
        ).rowcount
        s.execute(text("UPDATE library.sources SET licence_id = 'own' WHERE id = 'au-identity'"))
        s.commit()
    log(f"Aligned au-identity docs to own: {updated_id} (seeded={seeded}).")


def run_sync(log) -> None:
    from nothingup.viable import store

    with store.session() as s:
        res = library_tree.sync_all(s, concurrently=True)
        s.commit()
    log(
        f"library_tree.sync_all complete: placed={res['placed']} | "
        f"character_classified={res['classified'].get('character')} | "
        f"coverage_docs={res['coverage']['placed_documents']:,}/{res['coverage']['documents']:,}"
    )


def fetch_and_gather(keys: tuple[str, ...], *, fetch_limit: int, log) -> None:
    fetcher = _REPO_ROOT / "scripts" / "character_fetch.py"
    for key in keys:
        log(f"[fetch] {key} (limit={fetch_limit})...")
        proc = subprocess.run(
            [sys.executable, str(fetcher), "--source", key, "--limit", str(fetch_limit)],
            capture_output=True,
            text=True,
            check=False,
        )
        for ln in (proc.stdout or "").splitlines():
            if ln.strip():
                log(f"  [fetch:{key}] {ln.strip()}")
        if proc.returncode != 0:
            log(f"  [fetch:{key}] exit {proc.returncode}: {(proc.stderr or '')[-300:]}")
            continue
        log(f"[gather] {key}...")
        try:
            gather.run(
                key,
                set_name="modern",
                allow_unsigned=True,
                log=lambda m, k=key: log(f"  [gather:{k}] {m}"),
            )
        except Exception as e:  # noqa: BLE001
            log(f"  [gather:{key}] error: {e}")


def gather_synths(log) -> None:
    for key in SYNTH_SOURCES:
        log(f"[synth-gather] {key}...")
        try:
            gather.run(
                key,
                set_name="modern",
                allow_unsigned=True,
                log=lambda m, k=key: log(f"  [gather:{k}] {m}"),
            )
        except Exception as e:  # noqa: BLE001
            log(f"  [gather:{key}] error: {e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute Character wing expansion (Levers 1-5 + SA TRC).")
    ap.add_argument(
        "--stage",
        choices=["all", "lever1", "synths", "commercial", "trc", "ncd", "sync", "gather-only"],
        default="all",
    )
    ap.add_argument("--keys", nargs="*", default=[], help="Specific source keys for --stage gather-only")
    ap.add_argument("--skip-sync", action="store_true", help="Skip final library_tree.sync_all")
    ap.add_argument("--fetch-limit", type=int, default=100)
    ap.add_argument("--ncd-limit", type=int, default=2000)
    args = ap.parse_args(argv)

    batch_gather.unlock_gather_keys((*ALL_CHARACTER_SOURCES, "ratings-ncd"))

    log = make_logger(paths.data_dir() / "logs" / "character-gather.log")
    log(f"Starting Character wing expansion (stage={args.stage}, data_dir={paths.data_dir()})")
    ensure_pg_env(log)

    if args.stage == "gather-only":
        for key in args.keys:
            log(f"[gather-only] {key}...")
            try:
                gather.run(
                    key,
                    set_name="modern",
                    allow_unsigned=True,
                    log=lambda m, k=key: log(f"  [gather:{k}] {m}"),
                )
            except Exception as e:  # noqa: BLE001
                log(f"  [gather:{key}] error: {e}")
        if not args.skip_sync:
            run_sync(log)
            snapshot_character_wing("AFTER-GATHER", log)
        return 0

    snapshot_character_wing("BEFORE", log)
    seed_character_sources(log)

    if args.stage in ("all", "lever1", "sync"):
        run_sync(log)
        if args.stage in ("lever1", "sync"):
            snapshot_character_wing("AFTER-LEVER1", log)
            return 0

    if args.stage in ("all", "synths"):
        gather_synths(log)

    if args.stage in ("all", "commercial"):
        fetch_and_gather(COMMERCIAL_FETCH_SOURCES, fetch_limit=args.fetch_limit, log=log)

    if args.stage in ("all", "trc"):
        fetch_and_gather(TRC_AND_NC_SOURCES, fetch_limit=args.fetch_limit, log=log)

    if args.stage in ("ncd",):
        log(f"[ncd] resuming ratings-ncd (limit={args.ncd_limit})...")
        gather.run(
            "ratings-ncd",
            limit=args.ncd_limit,
            set_name="modern",
            allow_unsigned=True,
            log=lambda m: log(f"  [gather:ratings-ncd] {m}"),
        )

    run_sync(log)
    snapshot_character_wing("AFTER", log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
