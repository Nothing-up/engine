"""The receipt of one tool call (24 November 2026): what was asked, what ran, and what came back.

Why this exists. A guard and an executor that parse the same bytes differently is how an audit log ends up
naming the approved call while another one runs; the paper that measures it (Santos-Grueiro and Romero-Ruiz,
"Oops!... I Parsed It Again", arXiv:2611.30624) also gives the rule: parse each call once, keep only the
fields of the approved schema, hand exactly that to the executor, and seal it with its call id. A receipt is
that seal. It is written by the executor, after the call, from the one canonical parse: the call id, the
canonical arguments and their hash, the hash of the schema that allowed them, the hash of the bytes the
model wrote (the source), the hash of what the tool returned, who ran it, and for whom (the model, run and
checkpoint). The console shows it; ``data/receipts/calls.jsonl`` keeps it.

The two hashes are the point. ``sha256`` names the call that ran; ``source_sha256`` names the call that was
written. A guard and an executor that disagree cannot produce a receipt whose both hashes match one call, so
the log can no longer say "approved" for a call that was not the one executed. ``verify()`` recomputes the
call's hash from the receipt itself: a receipt edited after the fact does not verify.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from typing import Any

from nothingup.kernel import paths


def canonical_json(value: Any) -> str:
    """One stable spelling of a value: sorted keys, no spaces, and a value JSON cannot hold as its str.

    The same call must hash the same whichever parser built the dict, so nothing about the caller's key
    order or whitespace may reach the hash."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256(text: str | bytes) -> str:
    """The hash of a call, a schema, a source or a result."""
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def new(
    name: str,
    arguments: dict | None = None,
    *,
    schema: dict | None = None,
    source: str | bytes | None = None,
    executor: str = "",
    context: dict | None = None,
    sealed: dict | None = None,
    error: str | None = None,
) -> dict:
    """A receipt before the call runs: the canonical call and the hashes that name it.

    ``schema`` is the tool's function schema (the one the model was shown); ``source`` is the bytes the model
    wrote (the raw call text, or the body of a network call); ``sealed`` carries anything the edge adds (a
    transport body hash, a task id); ``context`` names whom the call is for (model, run, checkpoint)."""
    rec: dict[str, Any] = {
        "call_id": "call-" + secrets.token_hex(8),
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "executor": executor or "",
        "name": str(name or ""),
        "arguments": arguments if isinstance(arguments, dict) else {"value": arguments},
    }
    rec["sha256"] = sha256(canonical_json({"name": rec["name"], "arguments": rec["arguments"]}))
    if schema is not None:
        rec["schema_sha256"] = sha256(canonical_json(schema))
    if source is not None:
        rec["source_sha256"] = sha256(source)
    if sealed:
        rec.update({k: v for k, v in sealed.items() if v is not None})
    if context:
        rec["context"] = context
    if error:
        rec["error"] = str(error)
        rec["ran"] = False
    return rec


def finish(rec: dict, result: Any, *, duration_ms: float | None = None) -> dict:
    """The call landed: mark whether it ran, how long it took, and name what it returned."""
    rec["ran"] = "error" not in (result or {}) if isinstance(result, dict) else True
    rec["result_sha256"] = sha256(canonical_json(result))
    if duration_ms is not None:
        rec["duration_ms"] = round(float(duration_ms), 1)
    if "error" in rec:
        rec["ran"] = False
    elif isinstance(result, dict) and "error" in result:
        rec["error"] = str(result["error"])
    return rec


def seal(
    name: str,
    arguments: dict | None = None,
    *,
    schema: dict | None = None,
    source: str | bytes | None = None,
    executor: str = "",
    context: dict | None = None,
    result: Any = None,
    sealed: dict | None = None,
    error: str | None = None,
) -> dict:
    """One call, already run: finish the receipt and keep it."""
    rec = finish(new(name, arguments, schema=schema, source=source, executor=executor, context=context,
                     sealed=sealed, error=error), result)
    return record(rec)


def record(rec: dict) -> dict:
    """Keep the receipt in the house's file, one JSON line a call.

    A receipt that cannot be written must not fail the call (a full disk is not a tool error); the receipt
    itself says whether it was kept, and the console still shows the one it holds."""
    try:
        folder = paths.data_dir() / "receipts"
        folder.mkdir(parents=True, exist_ok=True)
        rec["kept"] = True
        with (folder / "calls.jsonl").open("a", encoding="utf-8") as f:
            f.write(canonical_json(rec) + "\n")
    except OSError:
        rec["kept"] = False
    return rec


def verify(rec: dict) -> bool:
    """The receipt names the call it says it names: recompute the hash from its own fields."""
    want = sha256(canonical_json({"name": rec.get("name") or "", "arguments": rec.get("arguments") or {}}))
    return want == rec.get("sha256")


def _median(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    mid = len(s) // 2
    return round(s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2, 1)


def stats(limit: int = 500) -> dict:
    """Aggregate recent sealed call receipts into a live Tool Health reading (25 November):
    parse failures, error rates, dropped arguments and median latency by tool and by model."""
    p = paths.data_dir() / "receipts" / "calls.jsonl"
    rows: list[dict] = []
    if p.exists():
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
            for line in lines[-max(1, min(int(limit or 500), 5000)) :]:
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        except OSError:
            rows = []
    by_tool: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    recent_errors: list[dict] = []
    total = ok = errors = unparsed = dropped_calls = 0
    all_ms: list[float] = []
    for r in rows:
        total += 1
        name = str(r.get("name") or "(unparsed)")
        is_unparsed = r.get("executor") == "console_tools.parse" or not r.get("name")
        is_ok = bool(r.get("ran")) and not is_unparsed
        has_drop = bool(r.get("dropped"))
        ms = r.get("duration_ms")
        if is_unparsed:
            unparsed += 1
        if is_ok:
            ok += 1
        else:
            errors += 1
        if has_drop:
            dropped_calls += 1
        if isinstance(ms, (int, float)):
            all_ms.append(float(ms))
        t = by_tool.setdefault(name, {"name": name, "calls": 0, "ok": 0, "errors": 0, "dropped": 0, "_ms": []})
        t["calls"] += 1
        t["ok" if is_ok else "errors"] += 1
        if has_drop:
            t["dropped"] += 1
        if isinstance(ms, (int, float)):
            t["_ms"].append(float(ms))
        ctx = r.get("context") or {}
        model = str(ctx.get("model") or ctx.get("weights") or "unknown")
        m = by_model.setdefault(model, {"model": model, "calls": 0, "ok": 0, "errors": 0, "unparsed": 0, "dropped": 0})
        m["calls"] += 1
        m["ok" if is_ok else "errors"] += 1
        if is_unparsed:
            m["unparsed"] += 1
        if has_drop:
            m["dropped"] += 1
        if not is_ok:
            recent_errors.append({
                "call_id": r.get("call_id"),
                "at": r.get("at"),
                "name": name,
                "model": model,
                "error": str(r.get("error") or "failed")[:220],
            })
    tools_list = []
    for t in by_tool.values():
        ms_vals = t.pop("_ms")
        t["median_ms"] = _median(ms_vals)
        t["ok_rate"] = round(t["ok"] / t["calls"], 3) if t["calls"] else 0.0
        tools_list.append(t)
    tools_list.sort(key=lambda x: (-x["calls"], x["name"]))
    models_list = []
    for m in by_model.values():
        m["ok_rate"] = round(m["ok"] / m["calls"], 3) if m["calls"] else 0.0
        models_list.append(m)
    models_list.sort(key=lambda x: (-x["calls"], x["model"]))
    misses_path = paths.data_dir() / "receipts" / "misses.jsonl"
    misses_count = 0
    if misses_path.exists():
        try:
            misses_count = sum(1 for ln in misses_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        except OSError:
            misses_count = 0
    return {
        "total": total,
        "ok": ok,
        "errors": errors,
        "unparsed": unparsed,
        "dropped_calls": dropped_calls,
        "ok_rate": round(ok / total, 3) if total else None,
        "median_ms": _median(all_ms),
        "misses_flagged": misses_count,
        "by_tool": tools_list,
        "by_model": models_list,
        "recent_errors": recent_errors[-10:][::-1],
    }


def capture_miss(payload: dict) -> dict:
    """Append a flagged failed tool call from the console to data/receipts/misses.jsonl so real misses
    can feed the next held-out eval or tool-leg corpus."""
    folder = paths.data_dir() / "receipts"
    folder.mkdir(parents=True, exist_ok=True)
    entry = {
        "id": "miss-" + secrets.token_hex(6),
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "call_id": str(payload.get("call_id") or ""),
        "model": str(payload.get("model") or ""),
        "question": str(payload.get("question") or "")[:1000],
        "name": str(payload.get("name") or ""),
        "arguments": payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {},
        "error": str(payload.get("error") or "")[:500],
        "note": str(payload.get("note") or "")[:500],
    }
    p = folder / "misses.jsonl"
    with p.open("a", encoding="utf-8") as f:
        f.write(canonical_json(entry) + "\n")
    count = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
    return {"saved": True, "id": entry["id"], "count": count}
