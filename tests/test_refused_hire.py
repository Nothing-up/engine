"""A hire Vast.ai refuses and makes all the same (20 December): `success: false` with a `new_contract`. Five such instances
were left billing, and one machine, the market's cheapest, was picked and refused four times while `sail` crashed."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from nothingup.viable.s1_operations import charter
from nothingup.viable.s1_operations import vast as V
from nothingup.viable.s1_operations.charter_quote import avoided_now

KEY = "secret-instance-key"
REFUSED = {"success": False, "new_contract": 777, "instance_api_key": KEY}


def market(answer, release=None):
    """A client whose PUT answers `answer`; what it sends is kept."""
    sent = []

    def call(method, path, *_a, **_k):
        sent.append((method, path))
        if method == "DELETE" and release is not None:
            raise release
        return answer if method == "PUT" else {"success": True}

    return V.Vast(transport=call), sent


def hire(vast):
    return vast.hire(5, "image", 10, "thorp:run")


def test_a_refused_hire_releases_the_instance_it_made():
    vast, sent = market(REFUSED)
    with pytest.raises(V.HireRefused) as e:
        hire(vast)
    assert e.value.instance == 777 and e.value.released
    assert ("DELETE", "/api/v0/instances/777/") in sent


def test_the_instance_key_is_never_in_the_error():
    for release in (None, V.VastError("DELETE: 401 no", status=401)):
        vast, _ = market(REFUSED, release)
        with pytest.raises(V.HireRefused) as e:
            hire(vast)
        assert KEY not in str(e.value) and "instance_api_key" not in str(e.value)


def test_a_release_that_fails_is_said():
    vast, _ = market(REFUSED, V.VastError("DELETE: 401 no", status=401))
    with pytest.raises(V.HireRefused, match="RELEASE FAILED.*777") as e:
        hire(vast)
    assert not e.value.released


def test_an_ordinary_refusal_is_as_it_was():
    vast, sent = market({"success": False, "msg": "bad bid"})
    with pytest.raises(V.VastError, match="refused.*bad bid") as e:
        hire(vast)
    assert not isinstance(e.value, V.HireRefused)
    assert [m for m, _ in sent] == ["PUT"]


def test_a_good_hire_is_as_it_was():
    vast, sent = market({"success": True, "new_contract": 9})
    assert hire(vast) == 9 and [m for m, _ in sent] == ["PUT"]


# ------------------------------------------------------------------ the voyage

SPEC = {"name": "v", "seed": 1, "model": {"preset": "9m"}, "optim": {}, "data": {}}


def quoted(offer, machine):
    return {"gpu": "RTX 5090", "dph": 1.0, "offer_id": offer, "machine_id": machine, "hours": 1.0, "cost": 1.0, "speed": "x"}


@pytest.fixture
def log_rows(monkeypatch):
    rows: list[dict] = []

    def record(event, **k):
        rows.append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "event": event, **k})
        return rows[-1]

    monkeypatch.setattr(charter.s3, "record", record)
    monkeypatch.setattr(charter, "box_image", lambda _t: ("image", "test"))
    monkeypatch.setattr(charter, "effective_disk_gb", lambda *_a: 10)
    return rows


def sail_one(vast, q, log=lambda *_a: None):
    return charter._sail_one(SPEC, None, q, {"start": 0}, {"image": "image"}, "run", "commit", None, vast, None, log, lambda *_a: None, 0.0)


def test_the_machine_is_set_aside_for_the_next_voyage_too(log_rows):
    vast, _ = market(REFUSED)
    with pytest.raises(charter.RefusedHire):
        sail_one(vast, quoted(5, 42723))
    assert [r["event"] for r in log_rows] == ["hired", "released"]
    assert avoided_now(log_rows) == {"o5", "m42723"}


def test_an_instance_not_released_keeps_its_hire_open(log_rows):
    vast, _ = market(REFUSED, V.VastError("DELETE: 401 no", status=401))
    with pytest.raises(charter.RefusedHire):
        sail_one(vast, quoted(5, 42723))
    assert [r["event"] for r in log_rows] == ["hired"]


def test_a_spend_log_that_cannot_be_written_does_not_hide_the_refusal(log_rows, monkeypatch):
    def down(*_a, **_k):
        raise RuntimeError("no store")

    monkeypatch.setattr(charter.s3, "record", down)
    vast, _ = market(REFUSED)
    with pytest.raises(charter.RefusedHire):
        sail_one(vast, quoted(5, 42723))


def test_a_refused_rival_leaves_one_box_and_is_set_aside(log_rows):
    vast, sent = market(REFUSED)
    out = charter._hire_rival(vast, quoted(6, 11), "image", {}, "run", SPEC, {"start": 0}, "commit", None, lambda *_a: None)
    assert out is None and ("DELETE", "/api/v0/instances/777/") in sent
    assert avoided_now(log_rows) == {"o6", "m11"}


@pytest.fixture
def voyage(monkeypatch):
    """`sail` with everything but its hiring loop faked. `market_` is what is on offer, cheapest first."""
    market_ = [quoted(5, 42723), quoted(6, 42723), quoted(7, 8)]
    tried: list[int] = []
    good = {"offers": {7}}

    def one(_spec, _prep, q, *_a, **_k):
        tried.append(q["offer_id"])
        if q["offer_id"] not in good["offers"]:
            raise charter.RefusedHire("refused")
        return {}, "home", 0.0, {}, None

    nothing = lambda *_a, **_k: None  # noqa: E731
    plan = {"run_id": "run", "start": 0}
    terms = {"max_instances": 1}
    q0 = {"spec": SPEC, "prep": None, "plan": plan, "terms": terms, "quotes": market_[:1], "vast": SimpleNamespace(name="vast"), "avoid": set()}
    monkeypatch.setattr(charter, "quote", lambda *_a, **_k: q0)
    monkeypatch.setattr(charter, "_priced", lambda *a, **_k: [x for x in market_ if not V.avoided(x, a[-1])])
    monkeypatch.setattr(charter, "_sail_one", one)
    monkeypatch.setattr(charter, "rehearse", lambda *_a, **_k: market_[0])
    monkeypatch.setattr("nothingup.kernel.train_common.already_sailed", lambda *_a, **_k: True)
    monkeypatch.setattr(charter, "class_failure_rate", lambda *_a: None)
    monkeypatch.setattr(charter, "rehires_for", lambda *_a: 2)
    monkeypatch.setattr(charter.s2, "berth", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(charter, "_close", lambda *_a, **_k: {"status": "home"})
    for name in ("gate", "passport_at_home", "_warm_for", "expected_words", "data_cargo", "class_of"):
        monkeypatch.setattr(charter, name, nothing)
    monkeypatch.setattr(charter, "cap_left", lambda _rid: None)
    monkeypatch.setattr(charter, "vram_of", lambda *_a: 32.0)
    monkeypatch.setattr(charter.coordinated, "require", nothing)
    monkeypatch.setattr(charter.ckpt_home, "fetch_home", nothing)
    monkeypatch.setattr(charter.store_preflight, "require", nothing)
    rec = SimpleNamespace(get_run=lambda _rid: {"run_id": "run", "status": "running"})
    return SimpleNamespace(sail=lambda: charter.sail("v", rec=rec, log=nothing, resolver=object()), tried=tried, good=good)


def test_the_next_pick_is_another_machine(voyage):
    assert voyage.sail() == {"status": "home"}
    assert voyage.tried == [5, 7]  # offer 6 is the same machine as 5


def test_refusals_keep_to_the_hire_limit(voyage):
    voyage.good["offers"] = set()
    with pytest.raises(charter.RefusedHire):
        voyage.sail()
    assert voyage.tried == [5, 7]
