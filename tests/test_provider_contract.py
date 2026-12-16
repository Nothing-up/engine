"""Every GPU provider adapter passes the same contract (16 December audit, finding 10), the provider-neutral status words
mean the same on each, and a second provider takes over when the first has nothing inside the terms."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from provider_contract import MemoryProvider, MemoryWorld, VastWorld, run_contract

from nothingup.viable.s1_operations import charter, charter_quote, gpu_provider
from nothingup.viable.s1_operations import vast as V
from nothingup.viable.s1_operations.charter_quote import (
    avoid_keys,
    avoided_now,
    hedge_rival,
    vram_of,
)
from nothingup.viable.s3_control import charter as s3
from nothingup.viable.s4_intelligence import market

# ------------------------------------------------------------------ one contract, every adapter


def vast_adapter():
    w = VastWorld()
    return V.Vast(transport=w), w


def memory_adapter():
    w = MemoryWorld()
    return MemoryProvider(w), w


ADAPTERS = {"vast (a fake of its REST API)": vast_adapter, "memory (a second adapter, string ids)": memory_adapter}


@pytest.mark.parametrize("make", ADAPTERS.values(), ids=ADAPTERS.keys())
def test_the_adapter_passes_the_contract(make):
    provider, world = make()
    assert isinstance(provider, gpu_provider.GpuProvider)  # the protocol is checkable at run time
    run_contract(provider, world)


def test_vast_refs_are_integers_and_the_second_providers_are_strings():
    v, vw = vast_adapter()
    m, mw = memory_adapter()
    assert isinstance(v.hire(1, "img", 80, "thorp:a"), int)
    assert isinstance(m.hire(1, "img", 80, "thorp:a"), str)


def test_vast_names_itself():
    assert V.Vast(transport=lambda *a, **k: {}).name == "vast" and gpu_provider.get("vast").name == "vast"


# ------------------------------------------------------------------ the states mean the same everywhere


@pytest.mark.parametrize("inst,offer_type,state", [
    ({"actual_status": "running", "ssh_host": "h", "ssh_port": 22}, "on-demand", "running"),
    ({"actual_status": "running", "ssh_host": "h", "ssh_port": 22, "intended_status": "running"}, "bid", "running"),
    ({"actual_status": "running", "ssh_host": "h", "ssh_port": 22, "intended_status": "stopped"}, "bid", "preempted"),
    ({"actual_status": "running", "ssh_host": None, "ssh_port": None}, "on-demand", "provisioning"),
    ({"actual_status": "loading"}, "on-demand", "provisioning"),
    ({"actual_status": "created"}, "bid", "provisioning"),
    ({"actual_status": "exited", "intended_status": "stopped"}, "bid", "preempted"),
    ({"actual_status": "exited"}, "on-demand", "failed"),
    ({"actual_status": "offline"}, "on-demand", "failed"),
    ({"actual_status": "offline"}, "bid", "preempted"),
    ({}, "on-demand", "gone"),
    (None, "bid", "gone"),
])  # fmt: skip
def test_status_words(inst, offer_type, state):
    assert gpu_provider.status_of(inst, offer_type).state == state


def test_a_running_status_carries_its_ssh_route():
    st = gpu_provider.status_of({"actual_status": "running", "ssh_host": "ssh5.vast.ai", "ssh_port": "2222"}, "on-demand")
    assert st.state == "running" and st.ssh == ("ssh5.vast.ai", 2222)


def test_the_registry_knows_providers_by_name(monkeypatch):
    monkeypatch.setattr(gpu_provider, "_FACTORIES", dict(gpu_provider._FACTORIES))
    monkeypatch.setattr(gpu_provider, "_CLIENTS", {})
    gpu_provider.register("memory", lambda: MemoryProvider(MemoryWorld()))
    assert gpu_provider.get("memory").name == "memory" and gpu_provider.get("memory") is gpu_provider.get("memory")
    with pytest.raises(gpu_provider.ProviderError, match="no GPU provider 'nope'"):
        gpu_provider.get("nope")
    assert "memory" in gpu_provider.names() and "vast" in gpu_provider.names()


def test_the_providers_to_quote_come_from_the_terms_in_order():
    assert gpu_provider.order({}) == ["vast"] and gpu_provider.order(None) == ["vast"]
    assert gpu_provider.order({"providers": ["runpod", "vast", "runpod"]}) == ["runpod", "vast"]
    assert gpu_provider.order({"providers": []}) == ["vast"]


# ------------------------------------------------------------------ a second provider takes over


def quoting(monkeypatch, vast_quotes, other_quotes, terms_providers):
    seen = []

    def quotes(client, cfg, preset, tokens, terms, gpus=None, avoid=frozenset(), cards=1):
        seen.append(getattr(client, "name", "vast"))
        return [dict(q) for q in (vast_quotes if getattr(client, "name", "vast") == "vast" else other_quotes)]

    monkeypatch.setattr(market, "quotes", lambda client, *a, **k: quotes(client, *a, **k))
    monkeypatch.setattr(charter_quote, "_cfg", lambda spec, vocab: None)
    monkeypatch.setattr(charter_quote.s3, "out_now", lambda *a, **k: [])
    monkeypatch.setattr(charter_quote.s3, "week_spent", lambda *a, **k: 0.0)
    monkeypatch.setattr(charter_quote.s3, "violations", lambda q, t: ["a term broken"] if q.get("breaks_it") else [])
    monkeypatch.setattr(charter_quote, "reader", lambda: (_ for _ in ()).throw(RuntimeError("no ledger")))
    monkeypatch.setattr(gpu_provider, "_FACTORIES", dict(gpu_provider._FACTORIES))
    monkeypatch.setattr(gpu_provider, "_CLIENTS", {})
    gpu_provider.register("memory", lambda: MemoryProvider(MemoryWorld()))
    spec = {"model": {"preset": "70m"}}
    prep = SimpleNamespace(tokeniser=SimpleNamespace(vocab_size=8000))
    t = {"offer_type": "ondemand", "disk_gb": 80, "gpus": {"RTX 4090": 0.5}, "providers": terms_providers}
    vast = SimpleNamespace(name="vast", credit=lambda: 50.0)
    got = charter_quote._priced(vast, spec, prep, {"tokens_left": 10**9, "run_id": "r"}, t, "RTX 4090", frozenset())
    return got, seen


def q(offer_id, cost=3.0, **kw):
    return {"gpu": "RTX 4090", "offer_id": offer_id, "dph": 0.4, "hours": 5.0, "cost": cost, **kw}


def test_vast_alone_is_as_it_always_was(monkeypatch):
    got, seen = quoting(monkeypatch, [q(1)], [q(9)], ["vast"])
    assert [x["offer_id"] for x in got] == [1] and got[0]["provider"] == "vast" and seen == ["vast"]


def test_a_second_provider_quotes_only_when_the_first_has_nothing(monkeypatch):
    got, seen = quoting(monkeypatch, [q(1)], [q(9)], ["vast", "memory"])
    assert got[0]["provider"] == "vast" and seen == ["vast"]  # the first had an offer inside the terms: the second is not asked
    got, seen = quoting(monkeypatch, [], [q(9)], ["vast", "memory"])
    assert [(x["provider"], x["offer_id"]) for x in got] == [("memory", 9)] and seen == ["vast", "memory"]


def test_offers_that_break_the_terms_do_not_count_as_something(monkeypatch):
    got, _ = quoting(monkeypatch, [q(1, breaks_it=True)], [q(9)], ["vast", "memory"])
    assert got[0]["provider"] == "memory"


def test_the_preferred_provider_may_be_a_different_one(monkeypatch):
    got, seen = quoting(monkeypatch, [q(1)], [q(9)], ["memory", "vast"])
    assert got[0]["provider"] == "memory" and seen == ["memory"]


def test_if_no_provider_has_anything_inside_the_terms_the_first_is_quoted_for_the_gate_to_refuse(monkeypatch):
    got, _ = quoting(monkeypatch, [q(1, breaks_it=True)], [q(9, breaks_it=True)], ["vast", "memory"])
    assert got[0]["provider"] == "vast" and got[0]["breaks"] == ["a term broken"]


def test_a_hedge_never_pairs_boxes_from_two_providers():
    a, b = q(1, provider="vast", machine_id=1), q(2, provider="memory", machine_id=2)
    c = q(3, provider="vast", machine_id=3)
    assert hedge_rival([a, b, c], a, 0.5, {"max_instances": 5}, 0) is c


# ------------------------------------------------------------------ avoid lists, the spend log, memory


def test_vasts_avoid_keys_are_unchanged_and_another_providers_carry_its_name():
    assert avoid_keys(5, 9) == {"o5", "m9"} and avoid_keys(5, 9, "vast") == {"o5", "m9"}
    assert avoid_keys(5, 9, "runpod") == {"runpod:o5", "runpod:m9"}
    assert avoid_keys(None, None, "runpod") == set()


def test_an_offer_id_on_one_provider_never_bans_another_providers_host():
    banned = avoid_keys(5, None, "runpod")
    assert "o5" not in banned
    assert V.avoided({"offer_id": 5, "machine_id": 1}, banned) is False  # Vast's search reads only its own keys


def test_a_failure_is_set_aside_on_the_provider_it_happened_on():
    now = "2026-12-16T10:00:00+00:00"
    from datetime import datetime

    rows = [{"event": "hired", "instance": 5, "offer": 111, "machine_id": 222, "provider": "runpod", "at": now},
            {"event": "released", "instance": 5, "failed_in": "provision", "status": "failed", "error": "never boarded: x", "at": now}]  # fmt: skip
    assert avoided_now(rows, now=datetime.fromisoformat(now).timestamp() + 60) == {"runpod:o111", "runpod:m222"}
    rows[0].pop("provider")  # a line from before the column: Vast's
    assert avoided_now(rows, now=datetime.fromisoformat(now).timestamp() + 60) == {"o111", "m222"}


def test_the_ships_out_are_told_apart_by_provider_and_id():
    rows = [
        {"event": "hired", "instance": 7, "run_id": "a"},  # a line from before the column: Vast's, by integer id
        {"event": "hired", "instance": 8, "provider": "vast", "instance_ref": "8", "run_id": "b"},
        {"event": "hired", "provider": "runpod", "instance_ref": "i-1", "run_id": "c"},
        {"event": "hired", "provider": "runpod", "instance_ref": "i-2", "run_id": "d"},
        {"event": "released", "instance": 8, "provider": "vast", "instance_ref": "8", "run_id": "b"},
        {"event": "released", "provider": "runpod", "instance_ref": "i-1", "run_id": "c"},
    ]
    assert sorted(h["run_id"] for h in s3.out_now(rows)) == ["a", "d"]
    assert s3.ship_key({"instance": 7}) == ("vast", "7") and s3.ship_key({"provider": "runpod", "instance_ref": "i-9"}) == ("runpod", "i-9")


def test_the_same_id_on_two_providers_is_two_ships():
    rows = [{"event": "hired", "instance": 5, "run_id": "a"}, {"event": "hired", "provider": "runpod", "instance_ref": "5", "run_id": "b"},
            {"event": "released", "instance": 5, "run_id": "a"}]  # fmt: skip
    assert [h["run_id"] for h in s3.out_now(rows)] == ["b"]


def test_a_class_nobody_knows_fits_nothing_and_an_offers_own_memory_is_read_for_it():
    assert vram_of("RTX 4090") == 24.0 and vram_of({"gpu": "H100 SXM", "vram_gb": 12.0}) == 80.0  # the tuned table wins for a known class
    assert vram_of({"gpu": "B200", "vram_gb": 180.0}) == 180.0  # a new card: what its offer says
    assert vram_of({"gpu": "B200"}) == 0.0 and vram_of("B200") == 0.0  # and with neither, it fits nothing (it used to be 1e9 GB)


def test_an_offer_carries_its_cards_memory():
    o = V.offer({"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.4, "gpu_ram": 24564, "num_gpus": 1}, "RTX 4090", None)
    assert o["vram_gb"] == pytest.approx(24564 / 1024)


def test_the_rehire_never_goes_to_a_card_of_unknown_memory():
    known, unknown = {"gpu": "RTX 5090"}, {"gpu": "B200"}
    assert vram_of(known) >= vram_of({"gpu": "RTX 4090"}) and not vram_of(unknown) >= vram_of({"gpu": "RTX 4090"})


# ------------------------------------------------------------------ one way to launch


def test_every_provider_launches_a_voyage_the_way_a_box_does():
    from nothingup.viable import compute_providers as cp
    from nothingup.viable.s1_operations.box import Box, train_command

    one = cp.torchrun_command("data/charter/r.yaml", 1)
    many = cp.torchrun_command("data/charter/r.yaml", 4, object_store_uri="az://thorp-shards")
    assert train_command("data/charter/r.yaml", 1) in one and "NOTHINGUP_DEVICE=cuda" in one
    assert train_command("data/charter/r.yaml", 4) in many and "NOTHINGUP_OBJECT_STORE=az://thorp-shards" in many and "NOTHINGUP_DEVICE" not in many
    assert "thorp run" not in one + many and "--project backend" not in one + many  # the retired command
    sent: list[str] = []
    b = Box.__new__(Box)
    b.host, b.port, b.user, b.env, b.groups = "h", 22, "root", {}, ("torch",)
    b.sh = lambda cmd, **kw: sent.append(cmd)
    b.launch("abc", num_gpus=4)
    assert train_command("data/charter/abc.yaml", 4) in sent[0]  # the box runs the very string a provider hands out
    assert charter.prov({"provider": "runpod"}) == "runpod" and charter.prov({}) == "vast" and charter.prov(None) == "vast"
