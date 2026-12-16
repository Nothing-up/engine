"""Charter terms (16 December audit, findings 11 and 12): hosts in excluded countries are never hired, a term that a hired
box would drop or an image under the CUDA floor is refused when it is set, and a stale override cannot boot a box."""

from __future__ import annotations

import json

import pytest

from nothingup.viable.s1_operations import vast as V
from nothingup.viable.s5_policy import charter as s5


def terms(**over) -> dict:
    t = json.loads(json.dumps(s5.DEFAULTS))
    t.update(offer_type="ondemand", **over)
    return t


def offer(i: int, geo: str, dph: float = 0.4) -> dict:
    return {"id": i, "dph_total": dph, "cuda_max_good": 13.0, "geolocation": geo, "machine_id": 1000 + i, "gpu_name": "RTX 4090",
            "num_gpus": 1, "verified": True, "reliability": 0.99, "inet_down": 900, "inet_up": 500, "disk_space": 500}


def search(offers, t):
    return V.Vast(transport=lambda m, p, b, q: {"offers": offers}).search("RTX 4090", t)


# ------------------------------------------------------------------ hosts by country


def test_hosts_in_excluded_countries_are_left_out():
    offers = [offer(1, "Shanghai, CN"), offer(2, "Stockholm, SE"), offer(3, "CN"), offer(4, "Hong Kong, HK"), offer(5, "")]
    got = [o["offer_id"] for o in search(offers, terms())]
    assert got == [2, 4, 5]  # mainland China is out, Hong Kong has its own code, an offer that names none stays


def test_the_exclusion_is_a_term():
    offers = [offer(1, "Shanghai, CN"), offer(2, "Dallas, US")]
    assert [o["offer_id"] for o in search(offers, terms(exclude_countries=[]))] == [1, 2]
    assert [o["offer_id"] for o in search(offers, terms(exclude_countries=["us"]))] == [1]


@pytest.mark.parametrize("geo,code", [("Shanghai, CN", "CN"), ("CN", "CN"), (" Sweden , se ", "SE"), (None, ""), ("", "")])
def test_country_code(geo, code):
    assert V.country_code(geo) == code


# ------------------------------------------------------------------ what may be set


def test_a_box_env_key_the_box_would_drop_is_refused():
    bad = s5.validate_term("box_env", {"THORP_GRAD_DTYPE": "bf16", "NOTHINGUP_LIGER": "1"})
    assert len(bad) == 1 and "THORP_GRAD_DTYPE" in bad[0] and "NOTHINGUP_LIGER" not in bad[0].split("allowed:")[0]
    assert s5.validate_term("box_env", {"NOTHINGUP_LIGER": "1"}) == []
    assert s5.validate_term("box_env", ["x"]) != []


def test_an_image_under_the_cuda_floor_is_refused():
    t = {"min_cuda": 12.8}
    assert s5.validate_term("image", "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", t)
    assert s5.validate_term("image", "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime", t) == []
    assert s5.validate_term("image", "ghcr.io/x/y:cu118", t)
    assert s5.validate_term("image", "ghcr.io/x/y:cu128", t) == []
    assert s5.validate_term("image", "ubuntu:24.04", t) == []  # names no CUDA: nothing to judge


def test_exclude_countries_must_be_iso_codes():
    assert s5.validate_term("exclude_countries", ["CN", "RU"]) == []
    assert s5.validate_term("exclude_countries", "CN")
    assert s5.validate_term("exclude_countries", ["China"])


def test_set_term_refuses_a_bad_value_before_it_is_stored(monkeypatch):
    from nothingup.viable import rbac

    monkeypatch.setattr(rbac, "can_sign_off_policy", lambda role: type("D", (), {"allowed": True, "reason": ""})())
    with pytest.raises(ValueError, match="not allowed"):
        s5.set_term("box_env", {"THORP_GRAD_DTYPE": "1"}, "test")  # refused before any store is opened


# ------------------------------------------------------------------ what is in force


def test_a_stale_image_override_is_ignored(monkeypatch):
    monkeypatch.setattr(s5, "overrides", lambda: {"image": "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"})
    assert s5.terms()["image"] == s5.DEFAULTS["image"]
    monkeypatch.setattr(s5, "overrides", lambda: {"image": "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"})
    assert s5.terms()["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"


def test_problems_name_every_stale_override():
    over = {
        "box_env": {"THORP_GRAD_DTYPE": "1"},
        "image": "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
        "retired_term": 1,
        "verified": False,
    }
    t = terms(**{k: v for k, v in over.items() if k in s5.DEFAULTS})
    t["verified"], t["min_inet_down_mbps"] = False, 100
    got = s5.terms_problems(t=t, over=over)
    text = " | ".join(got["errors"])
    assert "THORP_GRAD_DTYPE" in text and "cuda12.4" in text and "retired_term" in text
    assert any("verified is off" in w for w in got["warnings"]) and any("min_inet_down_mbps" in w for w in got["warnings"])


def test_clean_terms_have_no_problems():
    got = s5.terms_problems(t=terms(), over={})
    assert got == {"errors": [], "warnings": []}


# ------------------------------------------------------------------ the review's findings (PR #1)


def test_a_run_of_excluded_hosts_among_the_cheapest_does_not_empty_the_search():
    """H10: the country filter runs on what comes back, after Vast.ai's `limit` cheapest offers: thirty excluded hosts at the
    bottom of the price list left nothing for a limit of twenty-five."""
    cn = [offer(i, "Shanghai, CN", dph=0.20 + i / 1000) for i in range(1, 31)]
    se = [offer(100 + i, "Stockholm, SE", dph=0.45 + i / 1000) for i in range(5)]
    asked = []

    def transport(method, path, body=None, query=None):
        asked.append(body["limit"])
        return {"offers": sorted(cn + se, key=lambda o: o["dph_total"])[: body["limit"]]}

    got = V.Vast(transport=transport).search("RTX 4090", terms(), limit=5)
    assert [o["offer_id"] for o in got] == [100, 101, 102, 103, 104] and asked[0] >= 60
    asked.clear()
    V.Vast(transport=transport).search("RTX 4090", terms(exclude_countries=[], min_cuda=0.0), limit=5)
    assert asked[0] == 20  # nothing to filter after the fact: the query is as it was
