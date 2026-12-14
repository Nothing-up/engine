"""Offline unit tests for `nothingup.viable.s2_coordination.lanes` pure queue parsing and lane routing."""

from __future__ import annotations

from unittest.mock import patch

from nothingup.viable.s2_coordination import lanes


def test_parse_cmd_with_and_without_timeout():
    with patch("nothingup.viable.s2_coordination.lanes.lane_defs", return_value=lanes._default_defs()):
        ln = lanes.parse("cmd: echo hello")
        assert ln.kind == "cmd"
        assert ln.payload == "echo hello"
        assert ln.timeout is None
        assert ln.fill is False

        ln_min = lanes.parse("cmd:[timeout=90m] python -m something")
        assert ln_min.kind == "cmd"
        assert ln_min.timeout == 90 * 60
        assert ln_min.payload == "python -m something"

        ln_hr = lanes.parse("vast: cmd:[timeout=2h] ./run.sh")
        assert ln_hr.lane == "vast"
        assert ln_hr.timeout == 7200
        assert ln_hr.payload == "./run.sh"

        ln_sec = lanes.parse("cmd:[timeout=45s] true")
        assert ln_sec.timeout == 45


def test_parse_wait_hold_fill_and_intelligence():
    with patch("nothingup.viable.s2_coordination.lanes.lane_defs", return_value=lanes._default_defs()):
        w = lanes.parse("wait: 70m@c30")
        assert w.kind == "wait"
        assert w.payload == "70m@c30"

        h = lanes.parse("hold: founder sign-off on Base B")
        assert h.kind == "hold"
        assert h.payload == "founder sign-off on Base B"

        f = lanes.parse("fill: cmd: echo idle")
        assert f.fill is True
        assert f.kind == "cmd"
        assert f.payload == "echo idle"
        assert f.text == "fill: cmd: echo idle"

        intel = lanes.parse(f"cmd: python -m {lanes.INTELLIGENCE_MARK}")
        assert intel.kind == "intelligence"
        assert lanes.is_intelligence(intel.text)


def test_split_lane_and_pinned():
    with patch("nothingup.viable.s2_coordination.lanes.lane_defs", return_value=lanes._default_defs()):
        lane, body = lanes.split_lane("vast: voyages/70m@c30")
        assert lane == "vast"
        assert body == "voyages/70m@c30"

        default_lane, body2 = lanes.split_lane("voyages/9m@smoke")
        assert default_lane == "mac"
        assert body2 == "voyages/9m@smoke"

        assert lanes.pinned("mac: voyages/70m@c30") is True
        assert lanes.pinned("voyages/70m@c30") is False
