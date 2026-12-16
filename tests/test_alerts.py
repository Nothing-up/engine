"""Alerts that reach a person (16 December audit, finding 9): an error or worse goes out by email and webhook, once per
half hour however many processes raise it, with the next thing to do; a ship billing with no charter is a money alarm;
the sweep pings an uptime monitor so a sweep that stops is itself an alert.

The dedupe SQL runs on SQLite always, and on a real Postgres too when `NOTHINGUP_TEST_PG` is set."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from nothingup.viable.s2_coordination import notifier
from nothingup.viable.s3star_audit import sweep

PG = os.environ.get("NOTHINGUP_TEST_PG", "").strip()


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("NOTHINGUP_ALERT_EMAIL_TO", "NOTHINGUP_ALERT_WEBHOOK_URL", "NOTHINGUP_ALERT_MIN_SEVERITY", "NOTHINGUP_ALERT_DEDUPE_MIN",
              "NOTHINGUP_HEARTBEAT_URL"):
        monkeypatch.delenv(k, raising=False)
    notifier._memory_sent.clear()


@pytest.fixture(params=["sqlite", *(["postgres"] if PG else [])])
def db(request, pg_url):
    if request.param == "sqlite":
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        ddl = ["ATTACH DATABASE ':memory:' AS metasystem",
               "CREATE TABLE metasystem.s5_alert_dedupe (key TEXT PRIMARY KEY, sent_at DOUBLE PRECISION NOT NULL)"]  # fmt: skip
    else:
        engine = create_engine(pg_url)
        ddl = ["CREATE SCHEMA IF NOT EXISTS metasystem", "DROP TABLE IF EXISTS metasystem.s5_alert_dedupe",
               "CREATE TABLE metasystem.s5_alert_dedupe (key TEXT PRIMARY KEY, sent_at DOUBLE PRECISION NOT NULL)"]  # fmt: skip
    with engine.begin() as c:
        for stmt in ddl:
            c.exec_driver_sql(stmt)

    @contextlib.contextmanager
    def session():
        s = Session(engine, expire_on_commit=False)
        try:
            yield s
            s.commit()
        except BaseException:
            s.rollback()
            raise
        finally:
            s.close()

    yield session
    engine.dispose()


class Sent:
    def __init__(self):
        self.posts, self.emails = [], []

    def post(self, url, body, timeout=10.0):
        self.posts.append((url, body))

    def email(self, to, subject, text):
        self.emails.append((to, subject, text))


def send(sent: Sent, msg="instance 7 was NOT released", **kw):
    kw.setdefault("kind", "release_failed")
    kw.setdefault("severity", "critical")
    kw.setdefault("lane", "vast")
    return notifier.external(msg, post=sent.post, email=sent.email, claim_fn=kw.pop("claim_fn", lambda key, now: True), **kw)


# ------------------------------------------------------------------ which alerts leave, and where to


def test_nothing_leaves_when_no_channel_is_configured():
    s = Sent()
    assert send(s) == [] and not s.posts and not s.emails


def test_a_webhook_gets_the_alert_as_json(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    s = Sent()
    assert send(s, line="vast: spec-a") == ["webhook"]
    url, body = s.posts[0]
    assert url == "https://hooks.example/abc" and body["kind"] == "release_failed" and body["severity"] == "critical"
    assert "instance 7 was NOT released" in body["text"] and body["line"] == "vast: spec-a"


def test_an_email_names_the_severity_and_the_kind(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_EMAIL_TO", "ops@example.com")
    s = Sent()
    assert send(s) == ["email"]
    to, subject, text = s.emails[0]
    assert to == "ops@example.com" and subject == "[thorp critical] release_failed (vast)" and "NOT released" in text


def test_both_channels_when_both_are_configured(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_EMAIL_TO", "ops@example.com")
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    assert send(Sent()) == ["webhook", "email"]


@pytest.mark.parametrize("severity,sent", [("info", False), ("warn", False), ("error", True), ("critical", True)])
def test_only_error_and_worse_go_out_by_default(monkeypatch, severity, sent):
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    assert bool(send(Sent(), severity=severity)) is sent


def test_the_threshold_can_be_raised_or_lowered(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    monkeypatch.setenv("NOTHINGUP_ALERT_MIN_SEVERITY", "critical")
    assert send(Sent(), severity="error") == [] and send(Sent(), severity="critical") == ["webhook"]
    monkeypatch.setenv("NOTHINGUP_ALERT_MIN_SEVERITY", "warn")
    assert send(Sent(), severity="warn") == ["webhook"]


def test_a_failing_channel_does_not_stop_the_other(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_EMAIL_TO", "ops@example.com")
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    s = Sent()

    def down(url, body, timeout=10.0):
        raise ConnectionError("webhook is down")

    assert notifier.external("m", kind="k", severity="error", post=down, email=s.email, claim_fn=lambda k, n: True) == ["email"]


def test_alert_adds_the_next_action_and_never_raises(monkeypatch, tmp_path):
    from nothingup.viable.s2_coordination import queue_store

    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path))
    seen = {}
    monkeypatch.setattr(queue_store, "record_alert", lambda msg, **k: seen.update(recorded=msg))
    monkeypatch.setattr(notifier, "external", lambda msg, **k: seen.update(external=msg, kw=k))
    monkeypatch.setattr(notifier.sys, "platform", "linux")
    notifier.alert("instance 7 is billing", kind="orphan", severity="error", lane="vast", dedupe="orphan-7",
                   action="thorp charter attach run-a")  # fmt: skip
    assert seen["recorded"].endswith("Next: thorp charter attach run-a") and seen["external"] == seen["recorded"]
    assert seen["kw"]["dedupe"] == "orphan-7"
    monkeypatch.setattr(notifier, "external", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    notifier.alert("still fine", severity="error")  # an alert must never be what stops the queue


# ------------------------------------------------------------------ once per half hour, from any process


def test_the_same_alert_is_sent_once_in_the_window_and_again_after_it(db):
    t = [1_000.0]
    now = lambda: t[0]  # noqa: E731
    assert notifier.claim("orphan|vast|orphan-7", now, window_s=1800, session=db) is True
    t[0] += 600
    assert notifier.claim("orphan|vast|orphan-7", now, window_s=1800, session=db) is False  # the next sweep, ten minutes on
    assert notifier.claim("orphan|vast|orphan-8", now, window_s=1800, session=db) is True  # another instance is another alert
    t[0] += 1300
    assert notifier.claim("orphan|vast|orphan-7", now, window_s=1800, session=db) is True  # still there after half an hour
    t[0] += 10
    assert notifier.claim("orphan|vast|orphan-7", now, window_s=1800, session=db) is False


def test_without_a_store_the_claim_is_this_processs_memory():
    def no_store():
        raise RuntimeError("no Postgres store configured")

    t = [1_000.0]
    assert notifier.claim("k", lambda: t[0], window_s=60, session=no_store) is True
    assert notifier.claim("k", lambda: t[0], window_s=60, session=no_store) is False
    t[0] += 61
    assert notifier.claim("k", lambda: t[0], window_s=60, session=no_store) is True


def test_the_dedupe_key_is_the_instance_not_the_wording(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    s, seen = Sent(), []

    def claim(key, now):
        seen.append(key)
        return len(seen) == 1

    first = notifier.external("billing 3.1 h", kind="orphan", severity="error", lane="vast", dedupe="orphan-7", post=s.post, email=s.email, claim_fn=claim)
    again = notifier.external("billing 3.6 h", kind="orphan", severity="error", lane="vast", dedupe="orphan-7", post=s.post, email=s.email, claim_fn=claim)
    assert first == ["webhook"] and again == [] and seen == ["orphan|vast|orphan-7"] * 2


# ------------------------------------------------------------------ the dead man's switch


def test_heartbeat_pings_the_monitor():
    got = []
    assert notifier.heartbeat("https://uptime.example/beat/abc", get=got.append) is True and got == ["https://uptime.example/beat/abc"]
    assert notifier.heartbeat("", get=got.append) is False  # none configured


def test_heartbeat_reads_its_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_HEARTBEAT_URL", "https://uptime.example/beat/xyz")
    got = []
    assert notifier.heartbeat(get=got.append) is True and got == ["https://uptime.example/beat/xyz"]


def test_a_monitor_that_does_not_answer_is_false_not_an_error():
    def down(url):
        raise ConnectionError("down")

    assert notifier.heartbeat("https://uptime.example/beat/abc", get=down) is False


# ------------------------------------------------------------------ the sweep: money alarm and heartbeat

NOW = 2_000_000.0


@pytest.fixture
def swept(monkeypatch):
    from nothingup.viable import liberty_machine, run_state
    from nothingup.viable.s1_operations import charter as s1
    from nothingup.viable.s2_coordination import lanes, leases, queue_store
    from nothingup.viable.s3_control import charter as s3
    from nothingup.viable.s3star_audit import charter as s3star

    alerts, beats = [], []
    monkeypatch.setattr(lanes, "coordinator", lambda: {"running": True})
    monkeypatch.setattr(queue_store, "pending_texts", lambda: [])
    monkeypatch.setattr(queue_store, "enabled", lambda: False)
    monkeypatch.setattr(lanes, "has_key", lambda: True)
    monkeypatch.setattr(lanes, "auto_release_orphans", lambda: False)
    monkeypatch.setattr(lanes, "alert", lambda msg, **k: alerts.append((msg, k)))
    monkeypatch.setattr(s1, "Vast", lambda: SimpleNamespace())
    monkeypatch.setattr(s3, "warm_now", lambda: [])
    monkeypatch.setattr(liberty_machine, "lint_queue", lambda: [])
    monkeypatch.setattr(run_state, "sweep", lambda *a, **k: [])
    monkeypatch.setattr(leases, "available", lambda: True)
    monkeypatch.setattr(notifier, "heartbeat", lambda url=None, get=None: beats.append(1) or True)
    from nothingup.viable.s2_coordination import supervisor

    monkeypatch.setattr(supervisor, "coordinator_up", lambda *a, **k: True)
    ctx = SimpleNamespace(alerts=alerts, beats=beats, s3star=s3star, leases=leases, monkeypatch=monkeypatch)
    return ctx


def audit_with(ctx, listed, lapsed):
    orphans = [int(x["id"]) for x in listed]
    ctx.monkeypatch.setattr(ctx.s3star, "audit", lambda vast, release_orphans=False, log=print: {
        "orphans": orphans, "released": [], "ghosts": [], "listed": listed})  # fmt: skip
    ctx.monkeypatch.setattr(ctx.leases, "lapsed_since", lambda run_id, **k: lapsed.get(run_id))


def test_a_ship_billing_with_no_charter_for_a_quarter_hour_is_a_money_alarm(swept):
    audit_with(swept, [{"id": 7, "label": "thorp:run-a", "dph": 2.6, "start_date": NOW - 7200}], {"run-a": NOW - 20 * 60})
    out = sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert len(swept.alerts) == 1
    msg, kw = swept.alerts[0]
    assert "billing $2.60/h with no charter watching it for 20 min" in msg
    assert kw["severity"] == "error" and kw["dedupe"] == "orphan-7" and "charter attach run-a" in kw["action"]
    assert out["errors"] == []


def test_a_restart_being_taken_up_is_not_an_alarm_yet(swept):
    audit_with(swept, [{"id": 7, "label": "thorp:run-a", "dph": 2.6, "start_date": NOW - 7200}], {"run-a": NOW - 3 * 60})
    sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert swept.alerts == []


def test_a_ship_with_no_lease_on_record_is_dated_from_its_start(swept):
    audit_with(swept, [{"id": 8, "label": "thorp:run-b", "dph": 0.5, "start_date": NOW - 40 * 60},
                       {"id": 9, "label": "thorp:run-c", "dph": 0.5, "start_date": NOW - 4 * 60}], {})  # fmt: skip
    sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert [k["dedupe"] for _, k in swept.alerts] == ["orphan-8"]


def test_the_sweep_pings_the_monitor_when_it_ran_clean(swept):
    audit_with(swept, [], {})
    out = sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert swept.beats == [1] and out["heartbeat"] is True


def test_the_sweep_stays_silent_to_the_monitor_when_a_step_failed(swept, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("vast is down")

    monkeypatch.setattr(swept.s3star, "audit", boom)
    out = sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert out["errors"] and swept.beats == [] and "heartbeat" not in out


def test_a_dead_coordinator_with_lines_waiting_is_a_critical_alert_with_the_next_step(swept, monkeypatch):
    from nothingup.viable.s2_coordination import queue_store, supervisor

    audit_with(swept, [], {})
    monkeypatch.setattr(supervisor, "coordinator_up", lambda *a, **k: False)
    monkeypatch.setattr(queue_store, "pending_texts", lambda: ["vast: spec-a", "vast: spec-b"])
    out = sweep.run_sweep(log=lambda *a: None, now=NOW)
    msg, kw = swept.alerts[0]
    assert "2 line(s) are pending" in msg and kw["severity"] == "critical" and kw["kind"] == "coordinator_down"
    assert "thorp-coordinator" in kw["action"] and out["coordinator"]["via"] == "postgres leader lock"


def test_the_charter_module_gives_the_coordinator_and_the_sweep_their_vast_client():
    """Until 16 December `charter.Vast` did not exist, so the coordinator's orphan check ("the orphan check could not run:
    module has no attribute 'Vast'") and the S3* sweep's audit step failed on every run in production, and nothing was
    ever alerted about an orphaned ship."""
    from nothingup.viable.s1_operations import charter, vast

    assert charter.Vast is vast.Vast
    client = charter.Vast(transport=lambda *a, **k: {})  # the form `(make_vast or s1.Vast)()` builds, given a transport
    assert client.call is not None


# ------------------------------------------------------------------ the review's findings (PR #1)


def test_an_alert_that_could_not_be_sent_gives_its_claim_back(monkeypatch, capsys):
    """H6: the half-hour dedupe was claimed before sending, and a failed send was swallowed: a critical alert's retry was then
    silenced for 30 minutes though nobody had been told."""
    monkeypatch.setenv("NOTHINGUP_ALERT_EMAIL_TO", "ops@example.com")
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    unclaimed: list[str] = []

    def down(*a, **k):
        raise ConnectionError("no route")

    got = notifier.external("m", kind="orphan", severity="critical", lane="vast", dedupe="orphan-7", post=down, email=down,
                            claim_fn=lambda k, n: True, unclaim_fn=unclaimed.append)  # fmt: skip
    assert got == [] and unclaimed == ["orphan|vast|orphan-7"]
    err = capsys.readouterr().err
    assert "could not send 'orphan'" in err and "webhook: ConnectionError" in err and "email: ConnectionError" in err  # said, not swallowed


def test_one_channel_getting_through_keeps_the_claim(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_ALERT_EMAIL_TO", "ops@example.com")
    monkeypatch.setenv("NOTHINGUP_ALERT_WEBHOOK_URL", "https://hooks.example/abc")
    s, unclaimed = Sent(), []

    def down(*a, **k):
        raise ConnectionError("webhook is down")

    got = notifier.external("m", kind="k", severity="error", post=down, email=s.email, claim_fn=lambda k, n: True, unclaim_fn=unclaimed.append)
    assert got == ["email"] and unclaimed == [] and len(s.emails) == 1


def test_a_given_back_claim_lets_the_next_alert_send(db):
    t = [1_000.0]
    now = lambda: t[0]  # noqa: E731
    assert notifier.claim("k", now, window_s=1800, session=db) is True
    assert notifier.claim("k", now, window_s=1800, session=db) is False
    notifier.unclaim("k", session=db)
    assert notifier.claim("k", now, window_s=1800, session=db) is True


# ------------------------------------------------------------------ the sweep's money alarm, review round 2 (H7)


def audit_returning(ctx, listed, lapsed, **extra):
    orphans = [int(x["id"]) for x in listed]
    asked: list[str] = []
    ctx.monkeypatch.setattr(ctx.s3star, "audit", lambda vast, release_orphans=False, log=print: {
        "orphans": orphans, "released": [], "ghosts": [], "listed": listed, **extra})  # fmt: skip
    ctx.monkeypatch.setattr(ctx.leases, "lapsed_since", lambda run_id, **k: asked.append(run_id) or lapsed.get(run_id))
    return asked


def test_a_warm_boxes_alarm_names_the_voyage_it_serves_and_asks_after_its_lease(swept):
    """H7: the alarm, its `lapsed_since` and the `charter attach` hint used the instance's label, which for a box kept warm is
    its first voyage's: the lease asked after was not the live voyage's and the hint attached the wrong run."""
    asked = audit_returning(swept, [{"id": 7, "label": "thorp:run-a", "run_id": "run-b", "dph": 0.5, "start_date": NOW - 7200}], {"run-b": NOW - 20 * 60})
    sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert asked == ["run-b"]
    (msg, kw), = swept.alerts
    assert "attach run-b" in kw["action"] and "run-a" not in kw["action"] and "--force" in kw["action"]


def test_a_missing_start_date_does_not_silence_the_money_alarm(swept):
    """H7: with no lease record and no `start_date` the ship was dated from `now`, so its idle time read 0 and no alarm was ever
    raised. The hire's own start dates it."""
    audit_returning(swept, [{"id": 8, "label": "thorp:run-b", "run_id": "run-b", "dph": 0.5, "start_date": None, "hire_started": NOW - 40 * 60}], {})
    sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert [k["dedupe"] for _, k in swept.alerts] == ["orphan-8"] and "for 40 min" in swept.alerts[0][0]


def test_a_start_date_that_is_not_a_number_is_not_a_sweep_error(swept):
    audit_returning(swept, [{"id": 8, "label": "thorp:run-b", "run_id": "run-b", "dph": 0.5, "start_date": "soon", "hire_started": NOW - 40 * 60}], {})
    out = sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert out["errors"] == [] and len(swept.alerts) == 1


def test_a_ship_with_no_date_at_all_is_still_not_an_instant_alarm(swept):
    audit_returning(swept, [{"id": 8, "label": "thorp:run-b", "run_id": "run-b", "dph": 0.5}], {})
    sweep.run_sweep(log=lambda *a: None, now=NOW)
    assert swept.alerts == []


def test_a_failed_release_is_an_alarm_at_once_and_says_so(swept):
    """M4: the alarm waits a quarter hour for a ship a restart may still be taking up; one the audit tried and failed to release
    is not that."""
    audit_returning(swept, [{"id": 7, "label": "thorp:run-a", "run_id": "run-a", "dph": 2.6, "start_date": NOW - 120}], {"run-a": NOW - 60},
                    release_errors={7: "VastError: Vast.ai answered 503"})  # fmt: skip
    sweep.run_sweep(log=lambda *a: None, now=NOW)
    (msg, kw), = swept.alerts
    assert "release FAILED: VastError: Vast.ai answered 503" in msg and kw["dedupe"] == "orphan-7"
