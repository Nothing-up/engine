"""Warm-box pool & diagnosis-kept box lifecycle (`s1_operations/warm.py`)."""

from __future__ import annotations

import contextlib

try:  # POSIX only: the home-uplink and warm-pool locks are flocks. Windows can import this module, not sail from it
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]
import os
import time

from nothingup.kernel import paths
from nothingup.viable.ledger import Ledger
from nothingup.viable.s2_coordination import charter as s2
from nothingup.viable.s3_control import charter as s3

WARM_LOCK = "charter/warm.lock"


def _class_of(spec: dict) -> str | None:
    from nothingup.viable.s1_operations import charter

    return charter.class_of(spec)


def class_of(spec: dict) -> str | None:
    return _class_of(spec)


def _measured_rate(rec: Ledger, rid: str, start_step: int, since_ts: float | None = None) -> float | None:
    from nothingup.viable.s1_operations import charter

    return charter._measured_rate(rec, rid, start_step, since_ts=since_ts)


def _pop_phase(instance: int):
    from nothingup.viable.s1_operations import charter

    return charter._PHASES.pop(int(instance), None)


def gate(spec: dict, q: dict) -> None:
    from nothingup.viable.s1_operations import charter

    charter.gate(spec, q)


# A box kept for diagnosis (NOTHINGUP_KEEP_BOX) is released after this many minutes (19 November: five kept boxes ran
# 7.7 hours and $4.47 that week, while the traceback had already come home in the run's box log).
KEEP_BOX_ENV = "NOTHINGUP_KEEP_BOX_MIN"
KEEP_BOX_MIN = 30.0


def keep_box_limit() -> float:
    try:
        return max(1.0, float(os.environ.get(KEEP_BOX_ENV) or KEEP_BOX_MIN))
    except ValueError:
        return KEEP_BOX_MIN


def reap_kept(vast, log=print, now: float | None = None, rows: list[dict] | None = None) -> list[int]:
    """Release every box kept for diagnosis past its limit (a 'kept' line's `keep_until`) that is still out, with its
    cost on the record. Returns the instances released. Never raises."""
    now = time.time() if now is None else now
    out: list[int] = []
    try:
        rows = s3.log() if rows is None else rows
        kept = {r["instance"]: r for r in rows if r["event"] == "kept" and r.get("instance") is not None}
        for h in s3.out_now(rows):
            k = kept.get(h["instance"])
            if k is None or float(k.get("keep_until") or 0) > now or float(k.get("keep_until") or 0) < float(h["started"]):
                continue
            try:
                vast.release(int(h["instance"]))
            except Exception as e:  # noqa: BLE001
                log(f"charter: the kept instance {h['instance']} could not be released ({e}); asked again next time")
                continue
            cost = s3.cost_of(h, now)
            s3.record("released", instance=h["instance"], run_id=h.get("run_id"), gpu=h.get("gpu"), dph=h.get("dph"),
                      preset=h.get("preset"), name=h.get("name"), started=h["started"], ended=now, cost=cost,
                      status=f"{k.get('status') or 'kept'}; kept for diagnosis and released at its limit")  # fmt: skip
            log(f"charter: released instance {h['instance']} ({h.get('name')}): kept for diagnosis past its "
                f"{keep_box_limit():.0f} min (${cost:.2f})")
            out.append(int(h["instance"]))
    except Exception as e:  # noqa: BLE001
        log(f"charter: reap_kept failed ({type(e).__name__}: {e})")
    return out



def keep_box_minutes(t: dict) -> float:
    """S5's `keep_box_min`: how long a box may wait for the next voyage (0: release every box, as before)."""
    with contextlib.suppress(TypeError, ValueError):
        return max(0.0, float(t.get("keep_box_min", 0.0)))
    return 0.0


def next_abroad(rid: str) -> dict | None:
    """The spec of the first queued voyage, other than `rid`, that sails on a charter lane: written there, or called
    foreign by the purser in `routing`. None when there is none (or the queue cannot be read)."""
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import lanes, queue_store
        from nothingup.viable.s3_control import purser

        calls: dict = {}
        with contextlib.suppress(Exception):
            if purser.mode() == "routing":
                calls = purser.latest()
        for text in queue_store.pending_texts():
            ln = lanes.parse(text)
            if ln.kind != "spec" or ln.fill or ln.run_id == rid or not ln.spec:
                continue
            if lanes.kind_of(ln.lane) == "charter" or (calls.get(text) or {}).get("waters") == "foreign":
                return ln.spec
    return None


def keep_for(hire: dict, status: str, t: dict, nxt=None) -> float | None:
    """When a box whose voyage just ended should be kept warm until (seconds since the epoch), or None to release it:
    the voyage came home, S5 keeps boxes, nobody asked to keep it for diagnosis, and the next voyage abroad can use this
    class (it names none, or this one)."""
    minutes = keep_box_minutes(t)
    if status != "home" or minutes <= 0 or os.environ.get("NOTHINGUP_KEEP_BOX") or hire.get("warm"):
        return None
    from nothingup.viable.s1_operations import charter

    spec = (nxt or charter.next_abroad)(hire["run_id"])
    if spec is None:
        return None
    want = class_of(spec)
    if want and want != hire.get("gpu"):
        return None
    return time.time() + minutes * 60


def _keep_warm(hire: dict, status: str, until: float, rec: Ledger, log) -> float:
    """Close the voyage's hire on the record as a release would (its cost, its rate), and open the warm spell."""
    instance, rid, ended = hire["instance"], hire["run_id"], time.time()
    timing: dict = {}
    with contextlib.suppress(Exception):
        ph = _pop_phase(instance)
        if ph is not None:
            timing = ph.record(ended)
    rate = _measured_rate(rec, rid, int(hire.get("start_step") or 0), since_ts=hire.get("started"))
    s3.record("released", instance=instance, run_id=rid, gpu=hire.get("gpu"), dph=hire["dph"], preset=hire.get("preset"),
              started=hire["started"], ended=ended, cost=s3.cost_of(hire, ended), status=status, tokens_per_s=rate,
              name=hire.get("name"), kept_warm=True, **timing)  # fmt: skip
    s3.record("hired", instance=instance, run_id=None, name="(kept warm)", gpu=hire.get("gpu"), dph=hire["dph"],
              storage_dph=hire.get("storage_dph"), machine_id=hire.get("machine_id"), offer=hire.get("offer"),
              started=ended, warm=True, warm_until=until, from_run=rid)  # fmt: skip
    s2.note(rid, event="kept warm", instance=instance, until=until)
    hire["release"] = "warm"
    log(f"charter: instance {instance} kept warm for the next voyage abroad, until {time.strftime('%H:%M', time.localtime(until))}")
    return ended


@contextlib.contextmanager
def _warm_lock():
    if fcntl is None:
        yield
        return
    lock_path = paths.data_dir() / WARM_LOCK
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def take_warm(vast, gpus: set[str], rid: str, log) -> dict | None:
    """A box kept warm whose class is in `gpus`, still in its time and running at Vast.ai, taken for `rid`: its warm
    spell is closed on the record (no cost of its own) and it is returned; None when there is none. One charter at a
    time (a lock in data/), so two never take the same box."""
    with _warm_lock():
        for w in s3.warm_now():
            if w.get("gpu") not in gpus or float(w.get("warm_until") or 0) < time.time():
                continue
            try:
                inst = vast.show(int(w["instance"]))
            except Exception as e:  # noqa: BLE001 - one box that will not answer is passed over; the reaper has it
                log(f"charter: warm instance {w['instance']} did not answer ({e}); passed over")
                continue
            if not (inst.get("actual_status") == "running" and inst.get("ssh_host") and inst.get("ssh_port")):
                continue
            s3.record("released", instance=w["instance"], run_id=None, gpu=w.get("gpu"), dph=w.get("dph"),
                      started=w["started"], ended=time.time(), cost=0.0, status=f"taken warm by {rid[:12]}")  # fmt: skip
            log(f"charter: taking instance {w['instance']} ({w.get('gpu')}), kept warm since "
                f"{time.strftime('%H:%M', time.localtime(float(w['started'])))}: no hire, no fit-out of the environment")  # fmt: skip
            return {**w, "inst": inst}
    return None


def reap_warm(vast, log=print, now: float | None = None) -> list[int]:
    """Release every box kept warm past its time (nobody took it up), with its warm spell's cost on the record.
    Returns the instances released. Never raises."""
    now = time.time() if now is None else now
    out = []
    reap_kept(vast, log, now)  # the boxes kept for diagnosis are reaped on the same five-minute round
    try:
        with _warm_lock():
            for w in s3.warm_now():
                if float(w.get("warm_until") or 0) > now:
                    continue
                try:
                    vast.release(int(w["instance"]))
                except Exception as e:  # noqa: BLE001
                    log(f"charter: the warm instance {w['instance']} could not be released ({e}); asked again next time")
                    continue
                s3.record("released", instance=w["instance"], run_id=None, gpu=w.get("gpu"), dph=w.get("dph"),
                          started=w["started"], ended=now, cost=s3.cost_of(w, now), status="warm, not taken up")  # fmt: skip
                log(f"charter: released instance {w['instance']}: kept warm and not taken up (${s3.cost_of(w, now):.2f})")
                out.append(int(w["instance"]))
    except Exception as e:  # noqa: BLE001
        log(f"charter: reap_warm failed ({type(e).__name__}: {e})")
    return out


def _warm_for(vast, quotes: list[dict], q: dict, spec: dict, rid: str, log) -> dict | None:
    """A box kept warm this voyage may board instead of a hire, taken (`take_warm`), with the quote it sails under as
    `_quote`; None when there is none. Boxes past their time are released first. A warm box qualifies when its class
    holds at least the memory of the class the rehearsal chose and its quote passes the gate as a hire would."""
    reap_warm(vast, log)
    warm = s3.warm_now()
    if not warm:
        return None
    from nothingup.viable.s1_operations.charter_quote import vram_of

    classes, need, cands = {w.get("gpu") for w in warm}, vram_of(q), {}
    for x in quotes:
        if x["gpu"] in cands or x["gpu"] not in classes or vram_of(x) < need:
            continue
        try:
            gate(spec, x)
        except Exception as e:  # noqa: BLE001 - a warm box the terms would refuse to hire is not taken either
            log(f"charter: the warm {x['gpu']} is not taken: {e}")
            continue
        cands[x["gpu"]] = x
    if not cands:
        return None
    w = take_warm(vast, set(cands), rid, log)
    if w is None:
        return None
    x = cands[w["gpu"]]
    return {**w, "_quote": {**x, "dph": float(w.get("dph") or x["dph"])}}


