"""What the coordinator hears from a hired box, and its own second look at the receipt (18 December 2026).

A box has no database and nobody to tell: it writes `ALERT <kind>: <message>` into its run log, and the
coordinator reads those lines and sends them on. The box compares its receipt before it trains; home
repeats the comparison against the launch row once the receipt is folded in.
"""

from __future__ import annotations

import contextlib
import json
import re

from nothingup.viable.s2_coordination import notifier

_LINE = re.compile(r"\] ALERT ([a-z_]+): (.*)$")
_SENT: dict[str, set[str]] = {}  # run id -> what this process has already sent on


def _tell(rid: str, kind: str, message: str, log) -> None:
    sent = _SENT.setdefault(rid, set())
    if f"{kind}: {message}" in sent:
        return
    sent.add(f"{kind}: {message}")
    log(f"charter: {kind}: {message}")
    with contextlib.suppress(Exception):  # an alarm must not be what loses the voyage
        notifier.alert(f"[vast] {message}", kind=kind, severity="error", lane="vast", dedupe=f"{kind}:{rid}")


def box_alerts(box, rid: str) -> list[tuple[str, str]]:
    """The (kind, message) alert lines in the box's run log; empty when it cannot be read."""
    from nothingup.viable.s1_operations.charter import REMOTE

    with contextlib.suppress(Exception):
        r = box.sh(f"grep -E '\\] ALERT [a-z_]+: ' {REMOTE}/data/runs/{rid}.log 2>/dev/null | tail -n 50",
                   check=False, timeout=60, quiet=True)  # fmt: skip
        return [(m.group(1), m.group(2)) for line in (r.stdout or "").splitlines() if (m := _LINE.search(line))]
    return []


def forward_box_alerts(box, rid: str, log) -> str | None:
    """Send on what the box said, once each. Returns why it refused to train, if it did."""
    refused = None
    for kind, message in box_alerts(box, rid):
        if kind == "refused":
            refused = message
        _tell(rid, kind, message, log)
    return refused


def _data_changed(rec, rid: str) -> list[str]:
    """Hires of one run, in the same phase, must have read the same data manifest."""
    rows = rec.query("select text from artifacts where run_id=:r and kind='receipt' order by step", {"r": rid})
    seen: dict = {}
    for row in rows:
        r = json.loads(row["text"])
        if r.get("data_manifest_sha256"):
            seen.setdefault(r.get("phase_index"), set()).add(r["data_manifest_sha256"])
    return ["data manifest: it changed between hires of this run"] if any(len(v) > 1 for v in seen.values()) else []


def receipt_at_home(rec, spec: dict, rid: str, counts: dict | None, log) -> list[str]:
    """The box's receipt against the launch row itself. Empty for a run that has no launch row, and for a
    reinforcement-learning stage: `rl_runner` has its own loop and writes no receipt."""
    from nothingup.kernel import receipt, train_common

    launch_id = train_common.launch_id_of(spec)
    if not launch_id or spec.get("rl") is not None:
        return []
    try:
        stored = receipt.stored_receipt(rid, rec)
        if stored is None:
            if (counts or {}).get("metrics"):
                _tell(rid, "no_receipt", f"run {rid[:12]} has trained with no receipt: its box wrote none", log)
            return []
        if stored.get("legacy_mismatches"):
            return []
        from nothingup.viable import charter_stages

        row = charter_stages.launch_row(launch_id)
        if row is None:
            problems = [f"launch row {launch_id} does not exist"]
        else:
            problems = receipt.compare_receipt(stored, row["spec"], check_fingerprint=False)
        problems += _data_changed(rec, rid)
    except Exception as e:  # noqa: BLE001 - not being able to check is said, and is not a mismatch
        _tell(rid, "receipt_unchecked", f"run {rid[:12]}: the receipt could not be checked at home: {e}", log)
        return []
    if problems:
        _tell(rid, "receipt_mismatch", f"run {rid[:12]}: the receipt differs from its launch row: " + "; ".join(problems), log)
    return problems
