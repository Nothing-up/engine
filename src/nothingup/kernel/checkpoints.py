"""The fleet's checkpoints: which saved minds are needed, which are stale, and what the last cleanup freed.

S1 operations keeps the ships; a finished run's checkpoints are what can be sailed again (a seed, a teacher, a
chat, a re-score). They are also the largest thing on the Mac. This audit joins `data/checkpoints` to the ledger
and keeps, for each preset:

- the run at sea (or chartered) now;
- the latest finished run and the best finished run (the lowest unseen hole-card bpb);
- every run a queued spec reads from (seed, teacher, heads' donor).

Everything else that finished is superseded; everything that did not finish is stale. `clean` deletes only the
delete verdicts, never a run at sea or an unknown directory, and writes `data/checkpoint-cleanup.json` so the
Liberty Machine can show what it freed (12 November, Justin: "audit and review the checkpoints ... update them in
the liberty machine and then clean it up").
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from nothingup.kernel import paths

CLEANUP = "checkpoint-cleanup.json"
BEST_METRIC = "eval/hole-cards-unseen/bpb_mean"
RECENT_HOURS = 24  # a run finished today is not stale, even if a newer one of its class has landed


def root() -> Path:
    return paths.data_dir() / "checkpoints"


def _size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _latest_step(path: Path) -> int | None:
    import re

    steps = [int(m.group(1)) for p in path.iterdir() if (m := re.fullmatch(r"step-(\d+)", p.name))]
    return max(steps) if steps else None


def _preset(run: dict) -> str:
    try:
        return ((json.loads(run.get("spec_json") or "{}").get("model") or {}).get("preset")) or "?"
    except (TypeError, ValueError):
        return "?"


def _recent(run: dict) -> bool:
    """A finished run from the last `RECENT_HOURS`: kept so a fresh result is not culled before it is read."""
    try:
        finished = datetime.fromisoformat(str(run.get("finished") or "").replace("Z", "+00:00"))
        if finished.tzinfo is None:
            finished = finished.replace(tzinfo=UTC)
        return (datetime.now(UTC) - finished).total_seconds() < RECENT_HOURS * 3600
    except (TypeError, ValueError):
        return False


def _keeps(rec) -> tuple[dict[str, str], dict[str, str], set[str], set[str], set[str]]:
    """The reasons a run is kept: at sea, latest and best per preset, queue reads, and finished in the last day."""
    from nothingup.kernel import protocols

    s2 = protocols.require_hook("s2_charter_mod")()

    runs = {r["run_id"]: r for r in rec.query("select run_id,name,status,finished,started,spec_json from runs")}
    latest: dict[str, tuple[str, str]] = {}
    for r in runs.values():
        if r.get("status") != "finished":
            continue
        p = _preset(r)
        key = str(r.get("finished") or r.get("started") or "")
        if p not in latest or key > latest[p][0]:
            latest[p] = (key, r["run_id"])
    best: dict[str, tuple[float, str]] = {}
    for row in rec.query(
        "select run_id, min(value) v from metrics where name=:name group by run_id", {"name": BEST_METRIC}
    ):
        r = runs.get(row["run_id"])
        if not r or r.get("status") != "finished":
            continue
        p = _preset(r)
        if p not in best or row["v"] < best[p][0]:
            best[p] = (row["v"], r["run_id"])
    queue: set[str] = set()
    with contextlib.suppress(Exception):
        import yaml

        queue_store = protocols.require_hook("queue_store_mod")()

        for line in queue_store.lines():
            if line.get("kind") != "spec":
                continue
            payload = str(line["payload"])
            candidates = (
                [paths.resolve(payload)]
                if payload.endswith((".json", ".yaml"))
                else [
                    paths.resolve(f"specs/{payload}.json"),
                    paths.resolve(f"specs/{payload}.yaml"),
                    paths.resolve(f"{payload}.json"),
                    paths.resolve(f"{payload}.yaml"),
                ]
            )
            p = next((c for c in candidates if c.exists()), None)
            if p is None:
                continue
            spec = (
                json.loads(p.read_text(encoding="utf-8"))
                if p.suffix == ".json"
                else (yaml.safe_load(p.read_text(encoding="utf-8")) or {})
            )
            for ref in s2.related_runs(spec):
                row = rec.get_run_by_name(ref, finished=True)
                if row:
                    queue.add(row["run_id"])
    sea: set[str] = set()
    with contextlib.suppress(Exception):
        queue_store = protocols.require_hook("queue_store_mod")()

        sea.update(r["run_id"] for r in queue_store.at_sea() if r.get("run_id"))
    with contextlib.suppress(Exception):
        s3 = protocols.require_hook("s3_charter_mod")()

        sea.update(h["run_id"] for h in s3.out_now() if h.get("run_id"))
    pinned: set[str] = set()
    with contextlib.suppress(Exception):
        cp = paths.resolve("specs/console.json")
        if cp.is_file():
            cfg = json.loads(cp.read_text(encoding="utf-8"))
            names = set(cfg.get("ships") or []) | set(cfg.get("sailing") or [])
            for name in names:
                row = rec.get_run_by_name(str(name), finished=True)
                if row:
                    pinned.add(row["run_id"])
            for rid, r in runs.items():
                if r.get("name") in names:
                    pinned.add(rid)
    recent = {rid for rid, r in runs.items() if r.get("status") == "finished" and _recent(r)}
    return (
        {v[1]: f"the latest {p}" for p, v in latest.items()},
        {v[1]: f"the best {p}" for p, v in best.items()},
        queue | pinned,
        sea,
        recent,
    )


def audit() -> dict:
    """The current checkpoint set, each with a keep/delete verdict and the reason in words."""
    from nothingup.kernel import protocols

    rec = protocols.require_hook("ledger_mod")().reader()
    runs = {r["run_id"]: r for r in rec.query("select run_id,name,status,finished,started,spec_json from runs")}
    latest, best, queue, sea, recent = _keeps(rec)
    base = root()
    entries = []
    for d in sorted(base.iterdir() if base.exists() else [], key=lambda p: p.name):
        if not d.is_dir():
            continue
        rid = d.name
        r = runs.get(rid) or {}
        reasons: list[str] = []
        if rid in sea:
            reasons.append("at sea now")
        if rid in latest:
            reasons.append(latest[rid])
        if rid in best:
            reasons.append(best[rid])
        if rid in queue:
            reasons.append("a queued voyage reads it")
        if rid in recent:
            reasons.append(f"finished in the last {RECENT_HOURS} h")
        if not r:
            reasons.append("not in the ledger: left alone")
        status = str(r.get("status") or "unknown")
        if reasons:
            verdict = "keep"
        elif status != "finished":
            verdict, reasons = "delete", [f"did not finish: {status}"]
        else:
            verdict, reasons = "delete", [f"superseded: not the latest or best {_preset(r)}"]
        entries.append(
            {
                "run_id": rid,
                "name": r.get("name") or rid,
                "preset": _preset(r) if r else "?",
                "status": status,
                "finished": r.get("finished"),
                "step": _latest_step(d),
                "bytes": _size(d),
                "verdict": verdict,
                "reasons": reasons,
            }
        )
    entries.sort(key=lambda e: (e["verdict"] != "delete", -e["bytes"], e["name"]))
    total = sum(e["bytes"] for e in entries)
    delete = sum(e["bytes"] for e in entries if e["verdict"] == "delete")
    try:
        disk = shutil.disk_usage(paths.ROOT)
        free = {"bytes": disk.free, "total": disk.total}
    except OSError:
        free = {"bytes": None, "total": None}
    return {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "root": str(base),
        "count": len(entries),
        "bytes": total,
        "kept_bytes": total - delete,
        "delete_bytes": delete,
        "delete_count": sum(1 for e in entries if e["verdict"] == "delete"),
        "disk": free,
        "entries": entries,
    }


def last_cleanup() -> dict | None:
    p = paths.data_dir() / CLEANUP
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clean(apply: bool = True) -> dict:
    """Delete the entries the audit marks delete; never a run at sea or a directory the ledger does not know.
    Writes what it did to `data/checkpoint-cleanup.json`, which the Liberty Machine shows.

    **Stopped by default** (23 November, Justin: "stop the checkpoint cleanup so we don't lose things"). The 14:19
    cleanup deleted the flagship 7m's weights — its base and its top-up — as "superseded: not the latest or best 9m",
    while ships/specs/console.json still pinned both, so the console had no model to load. The audit still runs and
    still says what it would delete; nothing is deleted unless NOTHINGUP_ALLOW_CLEANUP=1 is set for the process."""
    if os.environ.get("NOTHINGUP_ALLOW_CLEANUP") != "1":
        now = audit()
        return {"before": now, "after": now, "deleted": [], "cleanup": last_cleanup(),
                "stopped": "NOTHINGUP_ALLOW_CLEANUP is not 1: nothing was deleted"}
    before = audit()
    deleted = []
    if apply:
        base = root()
        for e in before["entries"]:
            if e["verdict"] != "delete":
                continue
            target = base / e["run_id"]
            if not target.is_dir():
                continue
            try:
                shutil.rmtree(target)
            except OSError as err:  # a file that cannot go stays, and says why
                e["error"] = str(err)
                continue
            deleted.append({k: e[k] for k in ("run_id", "name", "preset", "status", "bytes", "reasons")})
        record = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "freed_bytes": sum(e["bytes"] for e in deleted),
            "deleted": deleted,
            "before": {"count": before["count"], "bytes": before["bytes"]},
        }
        p = paths.data_dir() / CLEANUP
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(record, indent=1), encoding="utf-8")
    after = audit()
    return {"before": before, "after": after, "deleted": deleted, "cleanup": last_cleanup()}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m nothingup.kernel.checkpoints", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("what", nargs="?", default="audit", choices=["audit", "clean"])
    ap.add_argument("--apply", action="store_true", help="clean: really delete (without it, `clean` only says what it would)")
    a = ap.parse_args(argv)
    if a.what == "clean":
        # a dry run unless --apply, as `thorp checkpoints prune` is (18 November): this deleted at once
        out = clean(apply=a.apply)
        if out.get("stopped"):
            print(out["stopped"])
            return 0
        if not a.apply:
            stale = [e for e in out["before"]["entries"] if e["verdict"] == "delete"]
            print(f"dry run: {len(stale)} checkpoint(s), {sum(e['bytes'] for e in stale) / 1e9:.2f} GB would be deleted; pass --apply to delete")
            return 0
        print(f"deleted {len(out['deleted'])} checkpoint(s), {out['cleanup']['freed_bytes'] / 1e9:.2f} GB freed")
        print(f"kept {out['after']['count'] - out['after']['delete_count']} checkpoint(s), {out['after']['kept_bytes'] / 1e9:.2f} GB")
        return 0
    a_ = audit()
    print(f"{a_['count']} checkpoint(s), {a_['bytes'] / 1e9:.2f} GB; {a_['delete_count']} stale, {a_['delete_bytes'] / 1e9:.2f} GB")
    for e in a_["entries"]:
        if e["verdict"] == "delete":
            print(f"  DELETE {e['bytes'] / 1e9:6.2f} GB {e['run_id'][:12]} {e['preset']:4} {e['name'][:60]} — {'; '.join(e['reasons'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
