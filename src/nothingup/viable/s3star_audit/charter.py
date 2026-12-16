"""S3*: nothing hired is forgotten. Independent of the voyage that hired it, the audit reads Vast.ai's own list of
instances against S3's spend log and the berths S2 holds:

- an **orphan** is an instance labelled thorp:<run id> that no charter is sailing (its berth is not held): a
  charter that died with its ship still out, running up the bill. `release_orphans` destroys it and logs the
  release with what it cost.
- a **ghost** is a hire the log still counts as out that Vast.ai no longer lists (released by hand, or by Vast
  for want of credit): the log is closed for it, so the week's spend stops accruing it.

    uv run thorp charter audit [--release-orphans]
"""

from __future__ import annotations

import contextlib
import time

from nothingup.kernel import paths
from nothingup.viable.s1_operations.charter import LABEL
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s5_policy import charter as s5

ORPHAN_GRACE_S = 15 * 60  # a charter brings its ship home at the deadline; this much longer before a ship is called forgotten
STRAY_MIN_AGE_S = 15 * 60  # an instance with no hire on record is left alone this long: a charter may be hiring it now


def held_berths() -> set[str]:
    """The run ids whose charters are sailing now: a live lease in Postgres (any container's), or a berth lock held by
    a live process on this host."""
    out = _lock_files_held()
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import leases

        if leases.available():
            out |= leases.live_run_ids()
    return out


def _lock_files_held() -> set[str]:
    import fcntl

    from nothingup.viable.s2_coordination.charter import lock_dir

    out = set()
    for d in (lock_dir(), paths.data_dir()):
        for f in d.glob("charter-berth-*.lock"):
            with open(f, "a+") as h:
                try:
                    fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(h, fcntl.LOCK_UN)
                except (BlockingIOError, PermissionError):
                    try:
                        h.seek(0)
                        out.add(h.read().strip())
                    except OSError:
                        pass
    return out


def _found(finding: str, instance: int, run_id: str | None, action: str, cost: float | None) -> None:
    """S3*'s own record of what it found and did (metasystem.s3_audits)."""
    from nothingup.viable import store
    from nothingup.viable.records import Audit

    with store.session() as s:
        s.add(Audit(finding=finding, instance=instance, run_id=run_id, action=action, cost=cost))


def not_yet_orphan(hire: dict | None, inst: dict, now: float) -> str | None:
    """Why an instance no charter holds is not yet released (None when it may be): a hire on record is a ship with a
    deadline, which its charter brings it home at, so it is released only once that deadline and `ORPHAN_GRACE_S` have
    passed; a ship with no hire on record is released only when it is older than `STRAY_MIN_AGE_S` (a charter may be
    in the middle of hiring it). Until 16 December every ship without a berth held on this host was released, which
    would have destroyed healthy voyages whose charters were replaced with their container."""
    if hire is not None:
        try:
            from nothingup.viable.s1_operations.charter_poll import _deadline

            deadline = _deadline(hire, s5.terms())
        except Exception:  # noqa: BLE001 - a hire with no quote has no deadline: the stuck-hire alert covers it, never a release
            return "its hire has no deadline on record (release it by hand if it is forgotten)"
        if now <= deadline + ORPHAN_GRACE_S:
            left = (deadline + ORPHAN_GRACE_S - now) / 60
            return f"inside its deadline (it has {left:.0f} min to go before it is forgotten)"
        return None
    try:
        started = float(inst.get("start_date") or 0.0)
    except (TypeError, ValueError):
        started = 0.0
    if started <= 0:
        # an instance Vast.ai lists with no start date cannot be aged: a charter may have hired it a second ago, and a release
        # on a guess would destroy a brand-new hire. It waits for a person (`--release-orphans --force`) or for its hire to be
        # recorded, when the deadline decides.
        return "no hire on record and no start date to age it by: a charter may be hiring it (release it by hand if it is forgotten)"
    if now - started < STRAY_MIN_AGE_S:
        return f"started {(now - started) / 60:.0f} min ago, with no hire on record yet: a charter may be hiring it"
    return None


def _num(x) -> float:
    """A number out of whatever Vast.ai or the log gave, 0.0 when it is missing or is not one."""
    try:
        return float(x or 0.0)
    except (TypeError, ValueError):
        return 0.0


def audit(vast, release_orphans: bool = False, log=print, force: bool = False) -> dict:
    listed = [i for i in vast.instances() if str(i.get("label") or "").startswith(LABEL)]
    sailing = held_berths()
    out = s3.vast_ships(warm=True)  # Vast's ships only: Vast.ai lists no other provider's
    # 19 November: a box kept warm carries the next voyage under its first voyage's label, so the voyage it serves now
    # is the spend log's, not the label's; and a box kept warm and still in its time is not an orphan (the reaper,
    # s1 charter.reap_warm, releases it when its time runs out)
    now_run = {int(h["instance"]): h.get("run_id") for h in out}
    warm_ok = {int(h["instance"]) for h in out if h.get("warm") and float(h.get("warm_until") or 0) > time.time()}

    def active_run(i: dict) -> str:
        """The voyage a ship serves now: the spend log's, and only failing that the label's (a warm box keeps its first voyage's)."""
        return str(now_run.get(int(i["id"])) or str(i["label"])[len(LABEL):])

    orphans = [i for i in listed if int(i["id"]) not in warm_ok and active_run(i) not in sailing]
    started_of = {int(h["instance"]): h.get("started") for h in out}  # when the spend log says the ship was hired
    ids = {int(i["id"]) for i in listed}
    ghosts = [h for h in out if int(h["instance"]) not in ids]
    for g in ghosts:  # the log closed: Vast.ai no longer has it, so it costs no more
        _found("ghost", int(g["instance"]), g.get("run_id"), "closed in the spend log", s3.cost_of(g))
        s3.record("released", instance=g["instance"], provider="vast", run_id=g.get("run_id"), gpu=g.get("gpu"), dph=g.get("dph"),
                  started=g["started"], ended=time.time(), cost=s3.cost_of(g), status="gone (found by the audit)")  # fmt: skip
    released = []
    held_back: dict[int, str] = {}
    release_errors: dict[int, str] = {}  # a release that failed: the ship is still billing, and the next orphan is still released
    if release_orphans:
        now = time.time()
        for o in orphans:
            hire = next((h for h in out if int(h["instance"]) == int(o["id"])), None)
            why = None if force else not_yet_orphan(hire, o, now)  # a person's own release (`force`) waits for nothing
            if why:  # 16 December: no charter holds its lease, but its voyage may be sound, sailing on from a container
                held_back[int(o["id"])] = why  # that was replaced, and the coordinator is about to take it up again
                log(f"S3*: instance {o['id']} ({o['label']}) not released: {why}")
                continue
            oid, run = int(o["id"]), active_run(o)  # the run it serves now, not the label's (a warm box's second voyage)
            try:
                vast.release(oid)
            except Exception as e:  # noqa: BLE001 - one failed release must not leave the rest billing, or skip the money alarms
                release_errors[oid] = f"{e.__class__.__name__}: {e}"
                log(f"S3*: RELEASE FAILED for orphan instance {oid} ({o['label']}): {release_errors[oid]}")
                continue
            released.append(oid)
            try:
                started = _num(hire["started"]) if hire else _num(o.get("start_date")) or time.time()
                dph = _num(o.get("dph_total")) or _num((hire or {}).get("dph"))
                cost = max(0.0, (time.time() - started) / 3600) * dph
                s3.record("released", instance=oid, provider="vast", run_id=run, gpu=o.get("gpu_name"), dph=dph,
                          started=started, ended=time.time(), cost=cost, status="orphan released by the audit")  # fmt: skip
                _found("orphan", oid, run, "released", cost)
            except Exception as e:  # noqa: BLE001 - the ship is gone; the next audit closes the spend log's line as a ghost
                log(f"S3*: released orphan instance {oid} ({o['label']}) but could not record it: {e.__class__.__name__}: {e}")
            log(f"S3*: released orphan instance {oid} ({o['label']})")
    folded = s3.fold_billed()  # each released hire's cost as Vast.ai billed it (12 November)
    t = s5.terms()
    return {
        "billed": folded,
        "listed": [{"id": i["id"], "label": i["label"], "run_id": active_run(i), "status": i.get("actual_status"), "dph": i.get("dph_total"),
                    "start_date": i.get("start_date"), "hire_started": started_of.get(int(i["id"]))} for i in listed],
        "orphans": [int(o["id"]) for o in orphans],
        "released": released,
        "release_errors": release_errors,
        "held_back": held_back,
        "ghosts": [int(g["instance"]) for g in ghosts],
        "week_spent": s3.week_spent(),
        "weekly_budget": t["weekly_budget"],
        "credit": vast.credit(),
    }
