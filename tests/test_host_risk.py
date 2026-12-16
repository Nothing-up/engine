"""Prefer proven hosts, and price in risk (16 December audit, finding 6): a machine that has fitted out cleanly is worth
more than one nobody has seen, a failure rate is shrunk toward its class's so two bad hires cannot make a cost infinite,
the failure window forgets what a fix has cured, and `auto` takes a bid only where its expected cost beats on-demand's."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nothingup.viable.s1_operations import charter, charter_quote
from nothingup.viable.s4_intelligence import hires, hosts, market

DAY = 86400.0
NOW = 5_000_000.0


def row(machine=1, *, sailed=True, gpu="RTX 4090", ended=NOW - DAY, total_s=2400.0, setup_s=420.0, cost=0.4, kind="voyage",
        status=None, why=None, offer_type=None):  # fmt: skip
    return {"machine_id": machine, "kind": kind, "gpu": gpu, "sailed": sailed, "ended": ended, "total_s": total_s,
            "setup_s": setup_s if sailed else None, "cost": cost, "status": status or ("home" if sailed else "failed (never boarded)"),
            "why": why, "offer_type": offer_type}  # fmt: skip


# ------------------------------------------------------------------ a rate that stays finite and learns


def test_an_unknown_machine_is_its_classs_rate():
    assert hosts.failure_rate(None, 0.30) == 0.30
    assert hosts.failure_rate(hosts.HostRecord(7), 0.30) == 0.30


def test_two_clean_hires_are_worth_something_but_not_everything():
    clean = hosts.HostRecord(7, hires=2, sailed=2)
    f = hosts.failure_rate(clean, 0.30)
    assert 0.15 < f < 0.30  # (0 + 4 x 0.3) / (2 + 4) = 0.2
    assert f == pytest.approx(0.2)
    assert hosts.failure_rate(hosts.HostRecord(7, hires=40, sailed=40), 0.30) < 0.03  # forty clean hires: nearly proven


def test_two_failures_in_two_hires_is_bad_news_and_never_infinite():
    bad = hosts.HostRecord(9, hires=2, sailed=0, failed=2)
    f = hosts.failure_rate(bad, 0.30)
    assert f == pytest.approx((2 + 4 * 0.30) / (2 + 4)) and f < hosts.RATE_CAP  # 0.533: bad, and a long way from certain
    worst = hosts.shrunk(100, 100, 0.99)
    assert worst == hosts.RATE_CAP  # a certain failure costs a large, finite amount: f / (1 - f) at the cap is 5.67


def test_the_raw_rate_would_have_gone_to_infinity():
    raw = 2 / 2
    with pytest.raises(ZeroDivisionError):
        raw / (1 - raw)
    assert hosts.RATE_CAP / (1 - hosts.RATE_CAP) < 6


def test_a_class_with_no_history_is_the_prior():
    assert hosts.class_rate([], "RTX 4090") == pytest.approx(0.25)  # Beta(1, 3)
    rows = [row(i, sailed=i % 3 != 0) for i in range(30)]
    assert hosts.class_rate(rows, "RTX 4090") == pytest.approx((10 + 1) / (30 + 4))


def test_smokes_hedges_and_preemptions_are_not_fit_out_failures():
    rows = [row(1, kind="smoke", sailed=False), row(2, kind="hedge", sailed=False), row(3, sailed=False, status="failed (preempted: x)", why="preempted"),
            row(4, sailed=True)]  # fmt: skip
    # a preemption is neither a success nor the host's failure, so it is not one of the hires the rate is read over
    assert hosts.class_rate(rows, "RTX 4090") == pytest.approx((0 + 1) / (1 + 4))


# ------------------------------------------------------------------ the window


def test_the_window_is_thirty_days_or_twenty_hires_whichever_is_more():
    old = [row(i, sailed=False, ended=NOW - 90 * DAY + i) for i in range(30)]
    recent = [row(100 + i, ended=NOW - 2 * DAY + i) for i in range(25)]
    assert len(hosts.windowed(old + recent, NOW)) == 25  # 25 in the last month: all of them
    assert len(hosts.windowed(old + recent[:5], NOW)) == 20  # only 5 recent: the last 20 hires, whatever their age
    assert hosts.windowed([], NOW) == []


def timing_rows(rows: list[dict]) -> list[dict]:
    """`row`s with the rest of the fields `hires.failures` reads from a timing row."""
    full = {"run_id": "r", "name": "n", "dph": 0.5, "started": 0.0, "phases": None, "mb": {}, "train_s": None, "home_s": None,
            "source": None, "preset": None, "quote_hours": None, "quote": None, "tokens_per_s": None, "setup_assumed_h": None,
            "failed_in": None}  # fmt: skip
    return [{**full, **r, "instance": i} for i, r in enumerate(rows)]


def test_a_class_that_failed_before_a_fix_stops_carrying_it():
    before_fix = [row(i, sailed=False, ended=NOW - 60 * DAY + i, total_s=900) for i in range(40)]
    after = [row(100 + i, ended=NOW - 3 * DAY + i) for i in range(22)]
    rows = timing_rows(before_fix + after)
    windowed = hires.failures("RTX 4090", rows=rows, now=NOW)
    assert windowed["rate"] == 0.0 and windowed["hires"] == 22  # the last month: every voyage on the class hired two boxes before
    everything = hires.failures("RTX 4090", rows=rows, window=False, now=NOW)
    assert everything["rate"] == pytest.approx(40 / 62) and everything["hires"] == 62


# ------------------------------------------------------------------ a record for each machine


def test_a_machines_record_counts_its_hires_failures_and_setup():
    rows = [row(5, setup_s=300), row(5, setup_s=500), row(5, sailed=False, total_s=1000), row(5, sailed=False, total_s=30),
            row(5, sailed=False, total_s=30, status="released by hand"),
            row(5, sailed=False, status="failed (preempted)", why="preempted: exited", total_s=4000), row(6), row(None), row(7, kind="smoke")]  # fmt: skip
    rec = hosts.records(rows)
    h = rec[5]
    # a 30 s hire that never sailed is a host that failed fast and counts; a hand stop and a preemption say nothing of the machine
    assert (h.hires, h.sailed, h.failed, h.preempted, h.setup_s) == (4, 2, 2, 1, 400.0)
    assert 6 in rec and 7 not in rec and None not in rec


# ------------------------------------------------------------------ the expected cost


def quote_(dph=2.0, hours=5.0, setup_h=0.35, extra=0.2, machine=1, gpu="RTX 4090", **kw):
    return {"gpu": gpu, "dph": dph, "hours": hours, "setup_hours": setup_h, "extra_cost": extra, "cost": hours * dph + extra,
            "machine_id": machine, **kw}  # fmt: skip


def test_the_expected_cost_is_the_formula():
    q = quote_()
    e = hosts.expected_cost(q, host=None, f_class=0.2, c_failed=0.5, lam=0.0)
    assert e["expected_cost"] == pytest.approx(5.0 * 2.0 + 0.2 + 0.25 * 0.5)  # (0.2 / 0.8) x $0.50 for the setups that fail
    e = hosts.expected_cost(q, host=None, f_class=0.2, c_failed=0.5, lam=0.1, ckpt_h=0.2)
    h_train = 5.0 - 0.35
    assert e["risk"]["preempting"] == pytest.approx(0.1 * h_train * (0.35 + 0.1) * 2.0)
    assert e["expected_cost"] == pytest.approx(10.2 + 0.125 + 0.1 * h_train * 0.45 * 2.0)


def test_a_proven_machine_is_planned_on_its_own_setup_time():
    q = quote_()
    fast = hosts.HostRecord(1, hires=3, sailed=3, setup_s=240.0)  # four minutes where the class takes 21
    slow = hosts.HostRecord(1, hires=3, sailed=3, setup_s=1500.0)
    unproven = hosts.HostRecord(1, hires=1, sailed=1, setup_s=60.0)
    a = hosts.expected_cost(q, host=fast, f_class=0.2, c_failed=0.5)
    b = hosts.expected_cost(q, host=slow, f_class=0.2, c_failed=0.5)
    c = hosts.expected_cost(q, host=unproven, f_class=0.2, c_failed=0.5)
    assert a["risk"]["setup_h"] == pytest.approx(240 / 3600) and b["risk"]["setup_h"] == pytest.approx(1500 / 3600)
    assert c["risk"]["setup_h"] == pytest.approx(0.35)  # one hire is not enough to trust its own number
    assert a["expected_cost"] < b["expected_cost"]


def test_no_history_leaves_the_sticker_as_the_cost():
    qs = hosts.annotate([quote_()], None, now=NOW)
    assert qs[0]["expected_cost"] == qs[0]["cost"] and qs[0]["risk"] is None


def test_a_proven_machine_beats_a_slightly_cheaper_stranger():
    """The audit's case: the cheapest offer is a machine that has failed twice; a few percent dearer is one that has fitted
    out cleanly three times."""
    rows = [row(10, sailed=False, total_s=900, ended=NOW - 2 * DAY), row(10, sailed=False, total_s=900, ended=NOW - 1 * DAY)]
    rows += [row(20, ended=NOW - (5 + i) * DAY) for i in range(3)]
    rows += [row(30 + i, sailed=i % 4 != 0, total_s=900 if i % 4 == 0 else 2400, ended=NOW - (6 + i) * DAY) for i in range(16)]  # the class at large
    offers = [quote_(dph=1.95, machine=10), quote_(dph=1.98, machine=99), quote_(dph=2.00, machine=20)]
    hosts.annotate(offers, rows, now=NOW)
    ranked = sorted(offers, key=lambda q: q["expected_cost"])
    assert [q["machine_id"] for q in ranked] == [20, 99, 10]  # proven, then unknown, then the one that failed twice, cheapest sticker first
    assert min(offers, key=lambda q: q["cost"])["machine_id"] == 10


def test_a_bid_carries_a_preemption_allowance_and_on_demand_does_not():
    rows = [row(1, ended=NOW - DAY)]
    od = hosts.annotate([quote_(dph=2.0)], rows, now=NOW, bid=False)[0]
    bid = hosts.annotate([quote_(dph=1.2, offer_type="bid")], rows, now=NOW, bid=True)[0]
    assert od["risk"]["preempting"] == 0.0 and bid["risk"]["preempting"] > 0.0
    assert hosts.preempt_rate([]) == pytest.approx(hosts.PREEMPT_PER_H)  # the prior until bid history exists


def test_measured_preemptions_move_the_rate():
    bids = [row(1, offer_type="bid", total_s=36000.0, ended=NOW - i) for i in range(4)]
    bids += [row(2, sailed=False, offer_type="bid", total_s=7200.0, status="failed (preempted)", why="preempted: exited")] * 6
    lam = hosts.preempt_rate(bids)
    assert lam > hosts.PREEMPT_PER_H  # 6 preemptions in 146 bid hours is 0.041/h against the prior's 0.08 ... mixed with it
    assert lam == pytest.approx((6 + 1.6) / (4 * 10 + 6 * 2 + 20))


# ------------------------------------------------------------------ the market picks by it


def test_the_market_chooses_the_offer_with_the_lowest_expected_cost(monkeypatch):
    def price(cfg, preset, tokens, o, disk=0.0):
        return {**o, "hours": 5.0, "setup_hours": 0.35, "extra_cost": 0.0, "cost": 5.0 * o["dph"], "speed": "measured"}

    rows = [row(10, sailed=False, total_s=900, ended=NOW - DAY), row(10, sailed=False, total_s=900, ended=NOW - DAY),
            *[row(20, ended=NOW - (3 + i) * DAY) for i in range(3)]]  # fmt: skip
    monkeypatch.setattr(market, "price", price)
    monkeypatch.setattr(market, "_keep", lambda qs: None)
    monkeypatch.setattr(hosts, "read_rows", lambda: rows)
    monkeypatch.setattr(market.time, "time", lambda: NOW)
    offers = [{"offer_id": 1, "gpu": "RTX 4090", "dph": 0.40, "machine_id": 10}, {"offer_id": 2, "gpu": "RTX 4090", "dph": 0.41, "machine_id": 20}]
    vast = SimpleNamespace(search=lambda gpu, terms, **kw: offers)
    got = market.quotes(vast, None, "70m", 10**9, {"gpus": {"RTX 4090": 0.5}, "disk_gb": 80, "offer_type": "ondemand"})
    assert len(got) == 1 and got[0]["machine_id"] == 20 and got[0]["cost"] > min(o["dph"] for o in offers) * 5.0  # dearer sticker, proven


def test_without_history_the_market_chooses_as_it_always_did(monkeypatch):
    monkeypatch.setattr(market, "price", lambda cfg, preset, tokens, o, disk=0.0: {**o, "hours": 5.0, "setup_hours": 0.35, "extra_cost": 0.0, "cost": 5.0 * o["dph"]})
    monkeypatch.setattr(market, "_keep", lambda qs: None)
    monkeypatch.setattr(hosts, "read_rows", lambda: None)
    offers = [{"offer_id": 1, "gpu": "RTX 4090", "dph": 0.42, "machine_id": 10}, {"offer_id": 2, "gpu": "RTX 4090", "dph": 0.40, "machine_id": 20}]
    got = market.quotes(SimpleNamespace(search=lambda gpu, terms, **kw: offers), None, "70m", 10**9, {"gpus": {"RTX 4090": 0.5}, "disk_gb": 80})
    assert got[0]["offer_id"] == 2 and got[0]["expected_cost"] == got[0]["cost"]


# ------------------------------------------------------------------ `auto` takes a bid only where it is worth it


def priced(monkeypatch, od_cost, od_exp, bid_cost, bid_exp):
    def quotes(vast, cfg, preset, tokens, terms, gpus=None, avoid=frozenset(), cards=1):
        bid = terms.get("offer_type") == "bid"
        c, e = (bid_cost, bid_exp) if bid else (od_cost, od_exp)
        return [{"gpu": "RTX 4090", "offer_id": 2 if bid else 1, "dph": 1.0, "hours": 5.0, "cost": c, "expected_cost": e, "offer_type": "bid" if bid else "on-demand"}]

    monkeypatch.setattr(market, "quotes", quotes)
    monkeypatch.setattr(charter_quote, "_cfg", lambda spec, vocab: None)
    monkeypatch.setattr(charter_quote.s3, "out_now", lambda *a, **k: [])
    monkeypatch.setattr(charter_quote.s3, "week_spent", lambda *a, **k: 0.0)
    monkeypatch.setattr(charter_quote.s3, "violations", lambda q, t: [])
    monkeypatch.setattr(charter_quote, "reader", lambda: (_ for _ in ()).throw(RuntimeError("no ledger")))
    spec = {"model": {"preset": "70m"}}
    prep = SimpleNamespace(tokeniser=SimpleNamespace(vocab_size=8000))
    t = {"offer_type": "auto", "disk_gb": 80, "gpus": {"RTX 4090": 0.5}}
    vast = SimpleNamespace(credit=lambda: 50.0)
    return charter_quote._priced(vast, spec, prep, {"tokens_left": 10**9, "run_id": "r"}, t, "RTX 4090", frozenset())


def test_a_cheaper_bid_whose_expected_cost_is_higher_loses_to_on_demand(monkeypatch):
    got = priced(monkeypatch, od_cost=5.0, od_exp=5.4, bid_cost=3.0, bid_exp=6.1)  # a cheap bid, taken back often
    assert [q["offer_type"] for q in got] == ["on-demand"]


def test_a_bid_that_is_still_cheaper_once_risk_is_counted_wins(monkeypatch):
    got = priced(monkeypatch, od_cost=5.0, od_exp=5.4, bid_cost=3.0, bid_exp=3.6)
    assert [q["offer_type"] for q in got] == ["bid"]


def test_the_log_says_the_expected_cost_beside_the_sticker():
    q = quote_()
    hosts.annotate([q], [row(1, ended=NOW - DAY)], now=NOW)
    words = charter.expected_words(q)
    assert words.startswith("expected $") and "chance its fit-out fails" in words and "1 of 1 hire(s) of this machine sailed" in words
    assert charter.expected_words({"cost": 3.0}) == "no history to price risk from"


# ------------------------------------------------------------------ the record the next hire learns from


def test_a_released_hire_names_its_machine_and_kind_in_the_timings():
    hired = {"event": "hired", "instance": 5, "run_id": "r1", "gpu": "RTX 4090", "dph": 0.5, "started": 1000.0, "machine_id": 222, "offer_type": "bid", "at": "2026-12-16T10:00:00+00:00"}
    rel = {"event": "released", "instance": 5, "run_id": "r1", "gpu": "RTX 4090", "dph": 0.5, "started": 1000.0, "ended": 4000.0, "status": "failed",
           "phases": {"provision": 100.0}, "at": "2026-12-16T11:00:00+00:00"}  # fmt: skip
    r = hires._timings([hired, rel], {}, None)[0]
    assert r["machine_id"] == 222 and r["offer_type"] == "bid"


# ------------------------------------------------------------------ the review's findings (PR #1)


def test_a_machine_that_fails_fast_is_not_rewarded_with_a_lower_rate():
    """H8: a failure needed five minutes of hire to count while every hire did, so a machine that failed four times inside a
    minute each had `hires=4, failed=0` and half its class's rate: ranked above a machine nobody had hired."""
    rows = [row(5, sailed=False, total_s=45.0, ended=NOW - i * 600) for i in range(4)]
    rec = hosts.records(rows)[5]
    assert (rec.hires, rec.failed) == (4, 4)
    f = hosts.failure_rate(rec, 0.30)
    assert f > 0.30 and f == pytest.approx((4 + 4 * 0.30) / 8)
    unknown = quote_(machine=99)
    failing = quote_(machine=5)
    hosts.annotate([unknown, failing], rows, now=NOW)
    assert failing["expected_cost"] > unknown["expected_cost"]  # the fast failer ranks below a stranger


def test_the_class_rate_sees_fail_fast_failures_and_ignores_hand_stops_and_api_faults():
    fast = [row(i, sailed=False, total_s=20.0) for i in range(6)]
    stopped = [row(10 + i, sailed=False, total_s=20.0, status="recalled (SIGTERM)") for i in range(6)]
    api = [row(20 + i, sailed=False, total_s=900.0, why="never boarded: Vast API unreachable while instance 5 came up") for i in range(6)]
    slow = [row(30 + i, sailed=False, total_s=90.0, why="slow line: 0.4 MB/s") for i in range(6)]
    assert hosts.class_rate(fast + stopped + api + slow + [row(99)], "RTX 4090") == pytest.approx((6 + 1) / (7 + 4))


def test_hires_failures_counts_the_same_hires():
    rows = timing_rows([row(i, sailed=False, total_s=20.0, ended=NOW - DAY + i) for i in range(5)] + [row(50, ended=NOW - DAY)])
    f = hires.failures("RTX 4090", rows=rows, now=NOW)
    assert (f["hires"], f["failed"]) == (6, 5)  # five fail-fast failures were not hires at all before


# ------------------------------------------------------------------ review round 2: the ranking after the voyage's own rate


def _own_rate(monkeypatch, tps_by_gpu):
    from nothingup.viable.s1_operations import sea_trial

    monkeypatch.setattr(sea_trial, "rate", lambda spec, gpu, rec: (tps_by_gpu[gpu], f"measured {tps_by_gpu[gpu]:,.0f} tokens/s"))
    monkeypatch.setattr(sea_trial, "cards_of", lambda spec: 1)


def test_a_quote_re_timed_at_the_voyages_own_rate_has_its_expected_cost_reckoned_again(monkeypatch):
    """H9: `reprice` changed `hours` and `cost` and left `expected_cost` at the market's estimate for the faster time, and the
    quotes were then sorted on it: a class this shape runs slowly on stayed at the top."""
    from nothingup.viable.s1_operations import charter_quote as cq

    _own_rate(monkeypatch, {"RTX 4090": 50_000.0, "A100": 200_000.0})  # the cheap class is 4x slower on this shape
    cheap = quote_(dph=0.5, hours=5.0, gpu="RTX 4090", machine=1, tokens=3.6e9)  # priced as if it took 5 h: $2.7
    pricey = quote_(dph=1.0, hours=5.0, gpu="A100", machine=2, tokens=3.6e9)  # 3.6e9 / 200k / 3600 = 5 h + setup: $5.35
    hosts.annotate([cheap, pricey], [], now=NOW)
    stale = sorted([cheap, pricey], key=lambda q: q["expected_cost"])
    assert stale[0]["gpu"] == "RTX 4090"  # what the market believed
    a = cq.retimed(cheap, {}, object(), 0.0, [], bid=False)
    b = cq.retimed(pricey, {}, object(), 0.0, [], bid=False)
    assert a["hours"] == pytest.approx(3.6e9 / 50_000 / 3600 + 0.35) and a["expected_cost"] >= a["cost"] * 0.99
    assert a["expected_cost"] > b["expected_cost"]  # 20 h at $0.50 is $10.2: the fast class is cheaper now
    assert sorted([a, b], key=lambda q: q["expected_cost"])[0]["gpu"] == "A100"


def test_a_re_timed_quote_without_history_costs_what_it_now_costs(monkeypatch):
    from nothingup.viable.s1_operations import charter_quote as cq

    _own_rate(monkeypatch, {"RTX 4090": 50_000.0})
    q = quote_(dph=0.5, hours=5.0, machine=1, tokens=3.6e9)
    hosts.annotate([q], None, now=NOW)
    assert q["expected_cost"] == pytest.approx(q["cost"])
    out = cq.retimed(q, {}, object(), 0.0, None, bid=False)
    assert out["cost"] > q["cost"] and out["expected_cost"] == pytest.approx(out["cost"]) and out["risk"] is None


def test_a_quote_that_was_not_re_timed_is_left_as_it_was(monkeypatch):
    from nothingup.viable.s1_operations import charter_quote as cq
    from nothingup.viable.s1_operations import sea_trial

    monkeypatch.setattr(sea_trial, "rate", lambda spec, gpu, rec: None)
    q = quote_(dph=0.5, machine=1, tokens=3.6e9)
    hosts.annotate([q], [], now=NOW)
    before = dict(q)
    assert cq.retimed(q, {}, object(), 0.0, [], bid=False) is q and q == before


def test_a_bid_quote_keeps_its_preemption_allowance_when_the_term_is_auto():
    """The allowance was applied only when the whole term said `bid`, so `auto` (a mix of both kinds) priced a bid as on-demand."""
    rows = [row(1, ended=NOW - DAY)]
    bid = hosts.annotate([quote_(dph=1.2, offer_type="bid")], rows, now=NOW, bid=False)[0]
    od = hosts.annotate([quote_(dph=2.0)], rows, now=NOW, bid=False)[0]
    assert bid["risk"]["preempting"] > 0.0 and od["risk"]["preempting"] == 0.0
