"""Vast API resilience (16 December audit, findings 3 and 11): calls that can be sent again are; a failed poll does not
end the wait for a box; a host that can never pull its image is released in seconds, and neither fault is blamed on a
host that did nothing wrong."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest

from nothingup.viable.s1_operations import vast as V
from nothingup.viable.s1_operations.box import NeverBoarded
from nothingup.viable.s1_operations.charter_quote import avoided_now, first_running
from nothingup.viable.s2_coordination import lanes

# ------------------------------------------------------------------ the transport


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body if body is not None else {"ok": True}
        self.headers = headers or {}
        self.text = str(self._body)
        self.content = b"x"

    def json(self):
        return self._body


def transport(script, sleeps=None):
    """A transport over a scripted `httpx.request`: each item is a Resp or an exception to raise."""
    seq = list(script)
    sent = []

    def request(method, url, **kw):
        sent.append((method, url))
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    sleeps = sleeps if sleeps is not None else []
    call = V.http_transport("key", sleep=sleeps.append, request=request, jitter=lambda: 0.5)
    return call, sent, sleeps


def test_get_is_sent_again_after_dropped_connections():
    call, sent, sleeps = transport([httpx.ConnectError("blip"), httpx.ReadTimeout("slow"), Resp(200, {"v": 1})])
    assert call("GET", "/api/v0/instances/1/", None, None) == {"v": 1}
    assert len(sent) == 3 and sleeps == [1.0, 2.0]  # 1 s then 2 s, jitter at its middle


def test_get_is_sent_again_after_server_errors():
    call, sent, _ = transport([Resp(503), Resp(502), Resp(200, {"v": 2})])
    assert call("GET", "/api/v0/instances/1/", None, None) == {"v": 2}
    assert len(sent) == 3


def test_get_that_never_answers_raises_unreachable_after_the_back_off_is_spent():
    call, sent, sleeps = transport([httpx.ConnectError("down")] * 10)
    with pytest.raises(V.VastUnreachable):
        call("GET", "/api/v0/instances/1/", None, None)
    assert len(sent) == 6 and len(sleeps) == 5  # one try and five more, 1+2+4+8+16 s


def test_delete_and_market_search_are_retried():
    call, sent, _ = transport([Resp(502), Resp(200, {})])
    call("DELETE", "/api/v0/instances/1/", None, None)
    assert len(sent) == 2
    call, sent, _ = transport([httpx.ConnectError("blip"), Resp(200, {"offers": []})])
    assert call("POST", "/api/v0/bundles/", {}, None) == {"offers": []}
    assert len(sent) == 2


def test_hire_is_never_sent_again_by_the_transport():
    """An unanswered PUT may have made an instance: `Vast.hire` looks for it by label instead."""
    call, sent, _ = transport([httpx.ConnectError("blip"), Resp(200, {"success": True})])
    with pytest.raises(V.VastUnreachable):
        call("PUT", "/api/v0/asks/7/", {"image": "x"}, None)
    assert len(sent) == 1
    call, sent, _ = transport([Resp(503), Resp(200, {})])
    with pytest.raises(V.VastError):
        call("PUT", "/api/v0/asks/7/", {"image": "x"}, None)
    assert len(sent) == 1


def test_retry_after_is_honoured_and_capped():
    call, _, sleeps = transport([Resp(429, headers={"Retry-After": "7"}), Resp(429, headers={"Retry-After": "900"}), Resp(200)])
    call("GET", "/api/v0/instances/1/", None, None)
    assert sleeps == [7.0, V.RETRY_AFTER_MAX_S]


def test_a_refusal_is_not_retried():
    call, sent, _ = transport([Resp(404, {"error": "gone"})])
    with pytest.raises(V.VastError) as e:
        call("GET", "/api/v0/instances/1/", None, None)
    assert e.value.status == 404 and len(sent) == 1


# ------------------------------------------------------------------ waiting for a box


class FakeVast(V.Vast):
    """`show` answers from a script; each item is a dict (the instance), or an exception to raise."""

    def __init__(self, script):
        super().__init__(transport=lambda *a, **k: {})
        self.script, self.polls = list(script), 0

    def show(self, instance):
        self.polls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


RUNNING = {"actual_status": "running", "ssh_host": "h", "ssh_port": 22}


def wait(vast, timeout=900, clock=None):
    clock = clock or Clock()
    return vast.wait_running(1, timeout=timeout, every=10, sleep=clock.sleep, clock=clock)


def test_one_dropped_poll_does_not_end_the_wait():
    """The audit's reproduction: a connection error on the second poll used to raise VastUnreachable."""
    vast = FakeVast([{"actual_status": "loading"}, V.VastUnreachable("GET: blip"), RUNNING])
    assert wait(vast)["ssh_host"] == "h"


def test_server_errors_on_a_poll_are_passed_over():
    vast = FakeVast([V.VastError("GET: 503 busy", status=503), V.VastError("GET: 429 slow", status=429), RUNNING])
    assert wait(vast)["ssh_port"] == 22


def test_wait_that_only_saw_errors_raises_unreachable_not_a_host_failure():
    vast = FakeVast([V.VastUnreachable("GET: down")])
    with pytest.raises(V.VastUnreachable, match=V.API_FAULT):
        wait(vast, timeout=60)


def test_a_missing_instance_ends_the_wait_at_once():
    vast = FakeVast([V.VastError("GET /x: 404 not found", status=404)])
    with pytest.raises(V.VastGone):
        wait(vast)
    assert vast.polls == 1


def test_a_refused_key_is_not_passed_over():
    vast = FakeVast([V.VastError("GET /x: 401 no", status=401)])
    with pytest.raises(V.VastError) as e:
        wait(vast)
    assert e.value.status == 401 and vast.polls == 1


def test_exited_instance_ends_the_wait():
    vast = FakeVast([{"actual_status": "exited", "status_msg": "oom"}])
    with pytest.raises(V.VastError, match="did not come up") as e:
        wait(vast)
    assert not isinstance(e.value, V.VastUnreachable)


# ------------------------------------------------------------------ a host that cannot pull


def test_registry_refusal_ends_the_wait_in_one_poll():
    """Production, 15 December: mainland-China hosts said this within seconds and were waited on for 15 minutes."""
    vast = FakeVast([{"actual_status": "loading", "status_msg": "[ERROR] 外部镜像源未获授权"}])
    clock = Clock()
    with pytest.raises(V.HostCannotRun, match="cannot pull"):
        wait(vast, clock=clock)
    assert vast.polls == 1 and clock.t == 1000.0


@pytest.mark.parametrize("msg", ["pull access denied for x", "manifest unknown", "no space left on device", "unauthorized: authentication required"])
def test_other_fatal_messages(msg):
    vast = FakeVast([{"actual_status": "loading", "status_msg": msg}])
    with pytest.raises(V.HostCannotRun):
        wait(vast)


def test_a_pull_stuck_retrying_is_released_after_three_minutes():
    msgs = [{"actual_status": "loading", "status_msg": f"50e834ad085d: Retrying in {n % 5 + 1} seconds"} for n in range(100)]
    vast = FakeVast(msgs)
    vast.script = msgs
    clock = Clock()
    with pytest.raises(V.HostCannotRun, match="retrying"):
        wait(vast, timeout=900, clock=clock)
    assert 180 <= clock.t - 1000.0 < 200  # polls every 10 s: out at 180 s, not 900 s


def test_a_slow_pull_that_keeps_moving_is_waited_for():
    msgs = [{"actual_status": "loading", "status_msg": f"Downloading layer {n}: {n * 50} MB / 4000 MB"} for n in range(60)]
    msgs.append(RUNNING)
    vast = FakeVast(msgs)
    clock = Clock()
    assert wait(vast, timeout=900, clock=clock)["ssh_host"] == "h"
    assert clock.t - 1000.0 >= 590  # ten minutes of progress is fine


def test_a_frozen_status_while_loading_is_released_only_late_in_the_wait():
    """Review round 2 (H11): five minutes was shorter than a healthy pull of the 12 GB image on the slowest allowed line, and a
    released host is banned for seven days. The limit is most of the wait's own timeout, and never under ten minutes."""
    for timeout, lo in ((900, 720), (600, 600), (3600, 2880)):
        vast = FakeVast([{"actual_status": "loading", "status_msg": "Extracting layer"}])
        clock = Clock()
        with pytest.raises(V.HostCannotRun, match="unchanged"):
            wait(vast, timeout=timeout, clock=clock)
        assert lo <= clock.t - 1000.0 < lo + 20, (timeout, clock.t - 1000.0)


def test_a_pull_whose_status_message_stands_still_for_nine_minutes_is_waited_for():
    """The message that does not move while the layers come down is not a hung host."""
    msgs = [{"actual_status": "loading", "status_msg": "Pulling image"}] * 54 + [RUNNING]  # 540 s of one message
    vast = FakeVast(msgs)
    clock = Clock()
    assert wait(vast, timeout=900, clock=clock)["ssh_host"] == "h"
    assert clock.t - 1000.0 >= 530


def test_the_frozen_limit_follows_the_wait():
    assert V.frozen_limit(900) == 720 and V.frozen_limit(300) == V.PULL_FROZEN_S == 600 and V.frozen_limit(2400) == 1920


# ------------------------------------------------------------------ a hedged hire


def test_hedge_keeps_waiting_for_the_box_that_can_pull():
    bad = {"actual_status": "loading", "status_msg": "denied: blocked"}
    polls = {2: 0}

    def show(i):
        if i == 1:
            return bad
        polls[2] += 1
        return RUNNING if polls[2] > 3 else {"actual_status": "loading"}

    clock = Clock()
    up, inst = first_running(SimpleNamespace(show=show), [1, 2], timeout=900, sleep=clock.sleep, clock=clock)
    assert up == 2 and inst["ssh_host"] == "h"


def test_hedge_where_both_boxes_cannot_pull_raises_a_host_failure():
    bad = {"actual_status": "loading", "status_msg": "manifest unknown"}
    vast = SimpleNamespace(show=lambda i: bad)
    with pytest.raises(V.VastError) as e:
        first_running(vast, [1, 2], timeout=900, sleep=Clock().sleep, clock=Clock())
    assert not isinstance(e.value, V.VastUnreachable) and "manifest unknown" in str(e.value)


def test_hedge_poll_errors_are_passed_over_and_a_total_blackout_is_unreachable():
    calls = {"n": 0}

    def show(i):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise V.VastUnreachable("blip")
        return RUNNING

    clock = Clock()
    up, _ = first_running(SimpleNamespace(show=show), [1, 2], timeout=900, sleep=clock.sleep, clock=clock)
    assert up in (1, 2)

    def down(i):
        raise V.VastUnreachable("down")

    clock = Clock()
    with pytest.raises(V.VastUnreachable, match=V.API_FAULT):
        first_running(SimpleNamespace(show=down), [1, 2], timeout=60, sleep=clock.sleep, clock=clock)


# ------------------------------------------------------------------ who is blamed

NOW = "2026-12-16T10:00:00+00:00"
NOW_TS = datetime.fromisoformat(NOW).timestamp()


def rows(error: str, status: str = "failed (never boarded)"):
    return [
        {"event": "hired", "instance": 5, "offer": 111, "machine_id": 222, "run_id": "r1", "at": NOW},
        {"event": "released", "instance": 5, "run_id": "r1", "failed_in": "provision", "status": status, "error": error, "at": NOW},
    ]


def test_a_host_that_cannot_pull_is_set_aside():
    r = rows("never boarded: the host cannot pull its image: instance 5 cannot pull its image: denied")
    out = avoided_now(r, now=NOW_TS + 60)
    assert out == {"o111", "m222"}


def test_a_host_is_not_set_aside_for_an_api_that_did_not_answer():
    r = rows(f"never boarded: {V.API_FAULT} while instance 5 came up (30 failed polls in 900 s)")
    assert avoided_now(r, now=NOW_TS + 60) == set()


def test_charter_ends_are_classified_apart_from_host_failures():
    ln = SimpleNamespace(run_id="r1")
    api = rows(f"never boarded: {V.API_FAULT} while instance 5 came up")
    assert lanes.how_it_ended(ln, 0.0, log=api) == "api-fault"
    host = rows("never boarded: the host cannot pull its image: denied")
    assert lanes.how_it_ended(ln, 0.0, log=host) == "fitout-failed"


def test_api_faults_do_not_trip_the_breaker_until_there_is_a_run_of_them(monkeypatch):
    ln = SimpleNamespace(run_id="r1", text="vast: spec.json", name="n", routed=True)
    seat = {"line": ln, "since_ts": 0.0}
    said, retried, saved = [], [], []
    monkeypatch.setattr(lanes, "how_it_ended", lambda *a, **k: "api-fault")
    monkeypatch.setattr(lanes, "_retry_abroad", lambda ln, say: retried.append(ln.text))
    monkeypatch.setattr(lanes, "_save_breaker_state", lambda lane, st: saved.append(st))
    monkeypatch.setattr(lanes, "set_lane", lambda *a, **k: said.append(("paused", a)))
    monkeypatch.setattr(lanes, "alert", lambda *a, **k: None)
    monkeypatch.setattr(lanes, "box_failure_limit", lambda: 2)
    failures: dict[str, int] = {}
    for _ in range(lanes.API_FAULT_LIMIT - 1):
        lanes._charter_ended("vast", seat, 1, failures, lambda m: None)
    assert failures.get("vast", 0) == 0 and len(retried) == lanes.API_FAULT_LIMIT - 1 and not said
    lanes._charter_ended("vast", seat, 1, failures, lambda m: None)  # a run of them: an outage, counted as a fit-out failure
    assert failures["vast"] == 1


def test_a_charter_that_comes_home_clears_the_api_run(monkeypatch):
    ln = SimpleNamespace(run_id="r1", text="vast: spec.json", name="n", routed=True)
    monkeypatch.setattr(lanes, "_save_breaker_state", lambda *a, **k: None)
    failures = {"vast:api": 2, "vast": 1}
    lanes._charter_ended("vast", {"line": ln, "since_ts": 0.0}, 0, failures, lambda m: None)
    assert "vast:api" not in failures and failures["vast"] == 0


def test_never_boarded_carries_the_api_fault_flag():
    assert NeverBoarded("x").api_fault is False
    e = NeverBoarded("x")
    e.api_fault = True
    assert e.api_fault is True
