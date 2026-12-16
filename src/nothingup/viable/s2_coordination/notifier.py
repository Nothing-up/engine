"""S2 algedonic alerting & OS notification helpers (extracted from `s2_coordination/lanes.py`)."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
import urllib.request

from nothingup.kernel import paths

ALERTS = "alerts.log"  # in data/runs: what needed a person, written as the queue says it


SEVERITIES = {"info": 0, "warn": 1, "error": 2, "critical": 3}
EXTERNAL_MIN_SEVERITY = "error"  # what leaves the system for a person (NOTHINGUP_ALERT_MIN_SEVERITY changes it)
DEDUPE_S = 30 * 60  # the same alert is sent outside at most this often (NOTHINGUP_ALERT_DEDUPE_MIN, in minutes)
_memory_sent: dict[str, float] = {}


def alert(
    msg: str,
    notify: bool = True,
    *,
    kind: str = "general",
    severity: str = "warn",
    lane: str | None = None,
    line: str | None = None,
    action: str | None = None,
    dedupe: str | None = None,
) -> None:
    """S2's algedonic alarm: written to Postgres (`metasystem.s5_alerts`, read by S5's feedback inbox — 24 November,
    VSM audit #2), mirrored to `data/runs/alerts.log`, shown as a Mac notification when available, and, from 16 December
    (audit finding 9), sent to a person when it is an `error` or worse: by email and to a webhook, whichever is
    configured (`external`). `action` is the next thing to do ("thorp charter attach ..."); `dedupe` names what the alert
    is about (an instance), so a persistent fault is sent once per half hour and not once per sweep.
    Never raises: an alert must not be the thing that stops the queue."""
    if action:
        msg = f"{msg}\nNext: {action}"
    with contextlib.suppress(Exception):
        from nothingup.viable.s2_coordination import queue_store

        queue_store.record_alert(msg, kind=kind, severity=severity, lane=lane, line=line)
    with contextlib.suppress(Exception):
        external(msg, kind=kind, severity=severity, lane=lane, line=line, dedupe=dedupe)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        p = paths.data_dir() / "runs" / ALERTS
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{stamp} {msg}\n")
    except Exception:  # noqa: BLE001 - no file, no alert: the queue is what matters
        pass
    if not notify or sys.platform != "darwin":
        return
    try:
        # the message goes in as an argument, so no quoting of a voyage's name can break the notifier
        subprocess.run(  # noqa: S603
            [
                "osascript",
                "-e",
                "on run argv",
                "-e",
                'display notification (item 1 of argv) with title "Thorp queue"',
                "-e",
                "end run",
                msg,
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception:  # noqa: BLE001 - no notifier, no queue stopped
        pass


# --------------------------------------------------------------------------- outside the system (audit finding 9)
#
# In Azure an alert used to land in a Postgres table, a log file on a disk that a restart wipes, and a macOS notification
# the container has no way to show: nobody was told. Two channels, either or both:
#
#   NOTHINGUP_ALERT_EMAIL_TO       an address; sent through `viable.mail` (Resend, Postmark or Azure Communication Services,
#                                  whichever the app is configured for)
#   NOTHINGUP_ALERT_WEBHOOK_URL    a URL that takes a JSON POST (Slack's incoming webhooks, Better Stack's, ...)
#
# and one dead man's switch: `heartbeat()` pings NOTHINGUP_HEARTBEAT_URL, which an uptime monitor expects every few
# minutes (the S3* sweep calls it), so a sweep or a platform that has stopped is itself an alert.


def _min_severity() -> int:
    return SEVERITIES.get((os.environ.get("NOTHINGUP_ALERT_MIN_SEVERITY") or EXTERNAL_MIN_SEVERITY).strip().lower(), 2)


def _dedupe_s() -> float:
    try:
        return max(0.0, float(os.environ.get("NOTHINGUP_ALERT_DEDUPE_MIN", "") or DEDUPE_S / 60.0) * 60.0)
    except ValueError:
        return DEDUPE_S


def claim(key: str, now=time.time, window_s: float | None = None, session=None) -> bool:
    """Whether this process may send the alert named `key` now, and the claim that stops every other process (the
    coordinator, the sweep job, a charter) sending it again for `window_s`: one atomic upsert in Postgres. Without a
    store the claim is this process's memory."""
    window = _dedupe_s() if window_s is None else window_s
    t = float(now())
    try:
        from sqlalchemy import text

        if session is None:
            from nothingup.viable import store

            session = store.session
        with session() as s:
            got = s.execute(
                text(
                    "insert into metasystem.s5_alert_dedupe (key, sent_at) values (:k, :t) "
                    "on conflict (key) do update set sent_at = excluded.sent_at "
                    "where metasystem.s5_alert_dedupe.sent_at <= :cut returning key"
                ),
                {"k": key[:300], "t": t, "cut": t - window},
            ).first()
        return got is not None
    except Exception:  # noqa: BLE001 - no store, or the table is not migrated yet: this process's memory
        last = _memory_sent.get(key)
        if last is not None and t - last < window:
            return False
        _memory_sent[key] = t
        return True


def unclaim(key: str, session=None) -> None:
    """Give a claim back: nothing was sent, so the next alert of this kind may try again at once. Never raises."""
    _memory_sent.pop(key, None)
    with contextlib.suppress(Exception):
        from sqlalchemy import text

        if session is None:
            from nothingup.viable import store

            session = store.session
        with session() as s:
            s.execute(text("delete from metasystem.s5_alert_dedupe where key = :k"), {"k": key[:300]})


def _post_json(url: str, body: dict, timeout: float = 10.0) -> None:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "nothingup-alerts/1.0"},
    )  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - a URL the operator configured
        if r.status >= 300:
            raise RuntimeError(f"HTTP {r.status}")


def _send_email(to: str, subject: str, text: str) -> None:
    import html as _html

    from nothingup.viable import mail

    body = _html.escape(text).replace("\n", "<br>")
    mail.send(mail.MailMessage(to=to, subject=subject, text=text, html=f"<p>{body}</p>", kind="alert", meta={}))


def external(msg: str, *, kind: str = "general", severity: str = "warn", lane: str | None = None, line: str | None = None,
             dedupe: str | None = None, now=time.time, post=_post_json, email=_send_email, claim_fn=None, unclaim_fn=None) -> list[str]:  # fmt: skip
    """Send an alert to a person, if it is bad enough and has not just been sent. Returns the channels used
    (`webhook`, `email`). Never raises: a channel that fails is skipped, and the next one still goes."""
    if SEVERITIES.get(severity, 1) < _min_severity():
        return []
    webhook = (os.environ.get("NOTHINGUP_ALERT_WEBHOOK_URL") or "").strip()
    to = (os.environ.get("NOTHINGUP_ALERT_EMAIL_TO") or "").strip()
    if not (webhook or to):
        return []
    key = f"{kind}|{lane or ''}|{dedupe or line or msg[:80]}"
    if not (claim_fn or claim)(key, now):
        return []
    subject = f"[thorp {severity}] {kind}" + (f" ({lane})" if lane else "")
    used: list[str] = []
    failed: list[str] = []
    if webhook:
        try:
            post(webhook, {"text": f"*{subject}*\n{msg}", "kind": kind, "severity": severity, "lane": lane, "line": line, "message": msg})
            used.append("webhook")
        except Exception as e:  # noqa: BLE001
            failed.append(f"webhook: {e.__class__.__name__}: {e}")
    if to:
        try:
            email(to, subject, msg)
            used.append("email")
        except Exception as e:  # noqa: BLE001
            failed.append(f"email: {e.__class__.__name__}: {e}")
    if failed:
        print(f"[alert] could not send {kind!r} ({'; '.join(failed)[:300]})", file=sys.stderr, flush=True)
    if not used:
        # nothing went out: the claim that keeps a persistent fault to one alert every half hour must not be spent on an
        # alert nobody got (it was, and a critical alert's retry was then silenced for 30 minutes)
        (unclaim_fn or unclaim)(key)
    return used


def heartbeat(url: str | None = None, get=None) -> bool:
    """Ping the uptime monitor (NOTHINGUP_HEARTBEAT_URL) to say the sweep ran. False when none is set or it did not answer."""
    url = (url if url is not None else os.environ.get("NOTHINGUP_HEARTBEAT_URL") or "").strip()
    if not url:
        return False
    try:
        if get is not None:
            get(url)
        else:
            urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nothingup-alerts/1.0"}), timeout=10).close()  # noqa: S310
        return True
    except Exception:  # noqa: BLE001
        return False
