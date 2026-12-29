"""S2: what keeps a chartered voyage from colliding with the rest of Nothing Up.

- **The berths**: no more ships hired at once than the terms allow (s5_policy.charter "max_instances"). Each
  charter holds a berth (a lock file) from its quote to its ship's release, so two `thorp charter sail` cannot
  both read "none out" and both hire. A charter does not take this Mac's helm (liberty_machine.at_sea): its voyage is at sea
  on another GPU, and the standing queue keeps sailing here.
- **The ship's papers** (`papers`): a small ledger carried aboard, holding only what the voyage looks up: its own
  run row (so the box's gate knows the run S3 already passed here) and the runs it is seeded from, taught by or
  given heads by, with their artifacts. Never the 1.2 GB ledger itself.
- **Home** (`bring_home`): the voyage's rows from the box's ledger written into this one, the leg replacing what
  the ledger held after the step it set out from (as a resume does), never another run's rows.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import tempfile
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable.ledger import connect, reader
from nothingup.viable.s2_coordination.leases import NoBerth  # noqa: E402,F401  (the one class: a lease or a lock file refuses with it)


def lock_dir() -> Path:
    """Host-local directory for ephemeral POSIX flock files (avoids SMB/CIFS mandatory-lock EACCES on Azure Files)."""
    d = Path(tempfile.gettempdir()) / "thorp-locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def berth(max_instances: int, name: str, log=print):
    """Hold one of the berths for the length of a charter; refuse at once when every berth is taken.

    Two holds, the first where a Postgres store is configured (16 December): a lease row, which every container can
    see and which lapses by itself if its holder dies (`leases`); then a lock file in this host's temporary folder,
    as before. `name` is the run id."""
    from nothingup.viable.s2_coordination import leases

    with leases.best_effort(max_instances, name, log=log), _flock_berth(max_instances, name) as i:
        yield i


@contextlib.contextmanager
def _flock_berth(max_instances: int, name: str):
    import fcntl

    d = lock_dir()
    for i in range(max(1, int(max_instances))):
        f = open(d / f"charter-berth-{i}.lock", "a+")  # noqa: SIM115
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            f.close()
            continue
        try:
            f.seek(0)
            f.truncate()
            f.write(name)
            f.flush()
            yield i
        finally:
            f.close()
        return
    raise NoBerth(f"every berth is taken ({max_instances} ship(s) hired at once is the limit)")


def related_runs(spec: dict) -> list[str]:
    """The finished runs a voyage reads from, as the spec names them: its seed, its teacher, its heads' donor. Each
    is a name or, since 11 November, a run id (forty hex characters, train.parent_run), which pins the very run where
    a name means the newest finished run of that name; `related_rows` finds either."""
    out = []
    for key, field in (("seeded_from", "run"), ("transplant", "from_run")):
        if (spec.get(key) or {}).get(field):
            out.append(spec[key][field])
    if ((spec.get("optim") or {}).get("teacher") or {}).get("run"):
        out.append(spec["optim"]["teacher"]["run"])
    return out


def related_rows(spec: dict, rec=None) -> list[dict]:
    """The run rows of related_runs: a run id by its id, a name by the newest finished run of that name (as the
    trainer resolves them, train.parent_run). A parent not found is left out, as before."""
    from nothingup.viable import versioning

    rec = rec or reader()
    out = []
    seed = spec.get("seeded_from") or {}
    for ref in related_runs(spec):
        # a seed named at a step whose checkpoint is home may still be at sea (thorp/seed_parent.py, 26 November: the
        # 50m's aims decay leg branches from the base's plateau while the base decays)
        if ref == seed.get("run") and seed.get("step") is not None:
            from nothingup.kernel import seed_parent
            from nothingup.viable.s1_operations import ckpt_home

            row = seed_parent._row(ref, rec)
            if row and (
                seed_parent.carried_checkpoint(spec, row["run_id"]) is not None
                or ckpt_home.has_step(row["run_id"], int(seed["step"]))
            ):
                out.append(row)
                continue
        if versioning.is_run_id(ref):
            rows = rec.query("select * from runs where run_id=:ref and status='finished'", {"ref": ref})
        else:
            rows = rec.query(
                "select * from runs where name=:ref and status='finished' order by started desc", {"ref": ref}
            )
        if rows:
            out.append(rows[0])
    return out


def papers(dst: Path, spec: dict, rid: str, rec=None) -> list[str]:
    """Write the ship's papers to `dst`; returns the run ids carried (the voyage's own first)."""
    rec = rec or reader()
    if dst.exists():
        dst.unlink()
    out = connect(dst)
    carried = []
    own = rec.get_run(rid)
    row = own or {"run_id": rid, "name": spec.get("name"), "ship": spec.get("ship"), "status": "chartered"}
    from nothingup.kernel import train_common
    from nothingup.kernel import train_mlx as train

    row = {**row, "spec_json": row.get("spec_json") or train.canonical(spec)}
    _insert(out, "runs", [row])
    carried.append(rid)
    if own:  # its newest checkpoint on record: the box's proof that this run has trained before
        kinds = ", ".join(f"'{k}'" for k in train_common.CHECKPOINT_KINDS)
        last = rec.query(
            f"select * from run_artifacts where run_id=:rid and kind in ({kinds}) order by step desc limit 1", {"rid": rid}
        )
        _insert(out, "run_artifacts", last)
    for r in related_rows(spec, rec):
        _insert(out, "runs", [r])
        _insert(
            out,
            "run_artifacts",
            rec.query(
                "select * from run_artifacts where run_id=:rid and kind!='checkpoint'", {"rid": r["run_id"]}
            ),
        )
        carried.append(r["run_id"])
    out.commit()
    out.close()
    return carried


_ALLOWED_INSERT_TABLES = frozenset({"runs", "metrics", "evals", "run_artifacts"})
_ALLOWED_RUN_ARTIFACT_COLS = frozenset({"run_id", "step", "kind", "path", "sha1", "text"})


def _insert(con: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if not rows:
        return
    if table not in _ALLOWED_INSERT_TABLES:
        raise ValueError(f"disallowed SQLite table: {table!r}")
    # only the columns the box's SQLite log has (11 November): rows read from the store carry its own (`id`, the
    # yard and provenance columns of fleet.runs), and the papers of any voyage with a row or a parent at home failed on
    # them. A later run column the box's ledger also knows (the SOP version) is added, as Ledger.run adds it.
    from nothingup.viable.ledger import LATER_RUN_COLUMNS

    have = {r[1] for r in con.execute(f"pragma table_info({table})")}
    if table == "runs":
        for c in LATER_RUN_COLUMNS:
            if c not in have and any(r.get(c) is not None for r in rows):
                con.execute(f'alter table runs add column "{c}" text')
                have.add(c)
    cols = [c for c in rows[0] if c in have]
    q = f"insert or replace into {table} ({', '.join(chr(34) + c + chr(34) for c in cols)}) values ({', '.join('?' for _ in cols)})"
    con.executemany(q, [[r[c] for c in cols] for r in rows])


FOLDED = {  # the tables a fold brings home, with the columns copied (the box's SQLite schema, thorp/ledger.py)
    "metrics": ("run_id", "step", "name", "value", "ts"),
    "evals": ("run_id", "step", "set", "book_id", "ce_nats", "bpb", "tokens", "bytes"),
    "run_artifacts": ("run_id", "step", "kind", "path", "sha1", "text"),
}


def _leg_rows(src: sqlite3.Connection, t: str, rid: str, lo: int) -> list[tuple]:
    """The leg's rows of one table on the box, each (rowid, *FOLDED[t]), in rowid order (the order they were written,
    which is the order they keep at home: the later row at one step stands)."""
    cols = ", ".join(f'"{c}"' for c in FOLDED[t])
    not_receipts = " and kind!='receipt'" if t == "run_artifacts" else ""  # they come home whole (`_receipt_rows`)
    q = f"select rowid, {cols} from {t} where run_id=? and step>?{not_receipts} order by rowid"
    return [tuple(r) for r in src.execute(q, (rid, lo))]


def _receipt_rows(src: sqlite3.Connection, rid: str) -> list[dict]:
    """Every receipt the box holds for the run. A resume writes its receipt at the step it set out from,
    which the leg (`step > lo`) does not cover."""
    cols = FOLDED["run_artifacts"]
    names = ", ".join(f'"{c}"' for c in cols)
    q = f"select {names} from run_artifacts where run_id=? and kind='receipt' order by rowid"
    return [dict(zip(cols, tuple(r), strict=True)) for r in src.execute(q, (rid,))]


def _digest(rows: list[tuple]) -> str:
    import hashlib

    h = hashlib.sha1()
    for r in rows:
        h.update(repr(r).encode())
        h.update(b"\n")
    return h.hexdigest()


def _fold_sqlite(con: sqlite3.Connection, src: sqlite3.Connection, rid: str, lo: int) -> dict:
    """A SQLite ledger at home (a test's, or NOTHINGUP_LEDGER_PG=0): the leg replaced whole, in one transaction."""
    counts = {}
    with con:
        for t, cols in FOLDED.items():
            not_receipts = " and kind!='receipt'" if t == "run_artifacts" else ""
            con.execute(f"delete from {t} where run_id=? and step>?{not_receipts}", (rid, lo))
            rows = _leg_rows(src, t, rid, lo)
            con.executemany(
                f"insert into {t} ({', '.join(chr(34) + c + chr(34) for c in cols)}) values ({', '.join('?' for _ in cols)})",
                [r[1:] for r in rows],
            )
            counts[t] = len(rows)
        for r in _receipt_rows(src, rid):
            bad_cols = set(r) - _ALLOWED_RUN_ARTIFACT_COLS
            if bad_cols:
                raise ValueError(f"disallowed run_artifacts column(s): {sorted(bad_cols)}")
            cols_r = [c for c in r if c in _ALLOWED_RUN_ARTIFACT_COLS]
            con.execute("delete from run_artifacts where run_id=? and kind='receipt' and step=?", (rid, r["step"]))
            con.execute(
                f"insert into run_artifacts ({', '.join(chr(34) + c + chr(34) for c in cols_r)}) values ({', '.join('?' for _ in cols_r)})",
                [r[c] for c in cols_r],
            )
    return counts


def _fold_pg(src: sqlite3.Connection, rid: str, lo: int, run_row: dict) -> tuple[dict, dict]:
    """The leg into Postgres in ONE transaction, with the run row: per table, only the box's rows past its mark in
    metasystem.s2_fold_marks when the box still holds, up to the mark, exactly the rows folded last time (same leg, same count,
    same digest) and home holds them too; otherwise the leg's rows at home are deleted and the box's written whole
    (as every fold did before 11 November), and the mark is set again. Folding twice changes nothing. Returns (the
    leg's rows per table, what the fold did per table)."""
    from sqlalchemy import delete, select, text
    from sqlalchemy import func as sa_func

    from nothingup.viable import ledger_store as ls
    from nothingup.viable import store

    classes = {"metrics": ls.Metric, "evals": ls.Eval, "run_artifacts": ls.Artifact}
    counts, done = {}, {}
    with store.session() as s:
        # one fold of a run at a time (a mid-run pull and an attach's), held to the end of this transaction
        s.execute(text("select pg_advisory_xact_lock(hashtext('fold:' || :rid))"), {"rid": rid})
        # Write the parent fleet.runs row first so child FKs (metasystem.s2_fold_marks, fleet.run_state, etc.) are satisfied immediately
        ls.put_run(s, run_row)
        marked = s.scalar(text("select to_regclass('metasystem.s2_fold_marks') is not null"))  # before its migration: replace
        for t, cols in FOLDED.items():
            cls, rows = classes[t], _leg_rows(src, t, rid, lo)
            counts[t] = len(rows)
            mark = s.get(ls.FoldMark, (rid, t), with_for_update=True) if marked else None
            new = None
            if mark is not None and int(mark.leg_start) == lo:
                upto = [r for r in rows if r[0] <= mark.last_id]
                theirs = [cls.run_id == rid, cls.step > lo] + ([cls.kind != "receipt"] if t == "run_artifacts" else [])
                at_home = s.scalar(select(sa_func.count()).select_from(cls).where(*theirs))
                if t == "metrics":
                    at_home += ls.count_book_losses(s, rid, after_step=lo)
                if len(upto) == mark.rows == at_home and _digest(upto) == mark.digest:
                    new = rows[len(upto):]
            if new is None:  # first fold of the leg, a new box, or a box resumed past a truncation: the leg again
                gone = [cls.run_id == rid, cls.step > lo] + ([cls.kind != "receipt"] if t == "run_artifacts" else [])
                deleted = s.execute(delete(cls).where(*gone)).rowcount
                if t == "metrics":
                    deleted += ls.delete_book_losses(s, rid, after_step=lo)
                new = rows
                done[t] = {"mode": "replaced", "deleted": deleted, "inserted": len(rows)}
            else:
                done[t] = {"mode": "incremental" if new else "unchanged", "deleted": 0, "inserted": len(new)}
            if new:
                payload = [dict(zip(cols, r[1:], strict=True)) for r in new]
                if t == "metrics":
                    ls.put_metric_rows(s, payload)
                elif t == "evals":
                    ls.put_eval_rows(s, payload)  # upserts on the reading's key: a box's repeated row never doubles
                else:
                    ls.put_artifact_rows(s, payload)
            if marked:
                vals = {"leg_start": lo, "last_id": rows[-1][0] if rows else 0, "rows": len(rows), "digest": _digest(rows)}
                if mark is None:
                    s.add(ls.FoldMark(run_id=rid, tbl=t, **vals))
                elif new or done[t]["mode"] == "replaced" or any(getattr(mark, k) != v for k, v in vals.items()):
                    for k, v in vals.items():
                        setattr(mark, k, v)
                    mark.folded_at = sa_func.now()
        ls.put_artifact_rows(s, _receipt_rows(src, rid))  # upserted: folding twice changes nothing
        s.flush()
        # the box's status as its state row, in this transaction (item 11); never raises
        from nothingup.viable import run_state

        run_state.fold(s, run_row)
    return counts, done


def _quick_ok(path: Path) -> bool:
    """Whether SQLite thinks the file is whole. A copy taken while a WAL-mode ledger was being written can fail
    this even though most of its rows are recoverable (12 November: 220,143 of the bridge's metrics were)."""
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return str(con.execute("pragma quick_check").fetchone()[0]).lower() == "ok"
        finally:
            con.close()
    except sqlite3.DatabaseError:
        return False


def _recover_sqlite(path: Path) -> Path | None:
    """A readable copy of a malformed ledger, made from SQLite's own dump.

    `sqlite3 .dump` stops at the first bad page and ends in `ROLLBACK`; the statements before it are still the
    rows it could read, so committing them keeps the run and almost every metric. The recovered file is checked
    with `quick_check` before it is used. The CLI's `.recover` would be better, but the SQLite shipped on this
    Mac does not have it (12 November)."""
    import subprocess

    out = path.with_name(path.name + ".recovered")
    with contextlib.suppress(OSError):
        out.unlink()
    try:
        dump = subprocess.run(["sqlite3", str(path), ".dump"], capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired):
        return None
    sql = (dump.stdout or "").replace("ROLLBACK; -- due to errors", "COMMIT;")
    if "CREATE TABLE" not in sql:
        return None
    try:
        load = subprocess.run(["sqlite3", str(out)], input=sql, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if load.returncode != 0 or not _quick_ok(out):
        with contextlib.suppress(OSError):
            out.unlink()
        return None
    return out


def bring_home(box_ledger: Path, rid: str, leg_start: int, rec=None, **run_fields) -> dict:
    """The voyage's rows from the box's ledger into this one. What this ledger holds after `leg_start` (all of it
    when the leg set out from step 0) is the box's when the fold is done; `run_fields` (the commit, the hardware) are
    written over the box's run row. Returns the leg's rows per table, and under "fold" what each table's fold did.

    Into Postgres (11 November, the audit's item 4) the fold is one transaction, run row included, and incremental:
    a pull every 20 minutes inserts the rows the box wrote since the last one, never the whole leg again (`_fold_pg`).
    (Before, it went through PgLedger's SQLite-shaped `con`, whose delete raised ResourceClosedError: no fold into
    Postgres could have succeeded since the cut-over.) Into a SQLite ledger it replaces the leg, as before."""
    from nothingup.viable.ledger import ShipLog
    from nothingup.viable.ledger import connect as connect_ledger

    rec = rec or reader()
    box_ledger = Path(box_ledger)
    recovered = None
    if not _quick_ok(box_ledger):
        recovered = _recover_sqlite(box_ledger)
        if recovered is not None:
            print(f"[charter] {box_ledger.name} was malformed; recovered it from its dump for the fold", flush=True)
            box_ledger = recovered
    src = connect_ledger(box_ledger, readonly=True)
    try:
        src.row_factory = sqlite3.Row
        lo = leg_start if leg_start > 0 else -1
        run = src.execute("select * from runs where run_id=?", (rid,)).fetchone()
        if run is None:
            raise LookupError(f"the box's ledger has no run {rid}")
        run_row = {**dict(run), **run_fields}
        src.row_factory = None
        if isinstance(rec, ShipLog):
            counts = _fold_sqlite(rec.con, src, rid, lo)
            rec.run(run_row)
            return counts
        counts, done = _fold_pg(src, rid, lo, run_row)
        return {**counts, "fold": done}
    finally:
        src.close()
        if recovered is not None:
            with contextlib.suppress(OSError):
                recovered.unlink()


def note(rid: str, **fields) -> None:
    """A line in the voyage's own log (data/runs/<run id>.log) from the charter, beside the box's lines."""
    with contextlib.suppress(Exception):
        p = paths.runs_dir() / f"{rid}.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write("[charter] " + json.dumps(fields, ensure_ascii=False) + "\n")
