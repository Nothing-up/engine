"""What every GPU provider adapter must do (16 December audit, finding 10), as a fake market for each adapter and the
behaviours `run_contract` holds it to. A new provider adds a `World` and a factory to `ADAPTERS` in
`test_provider_contract.py`; if it passes, the charter can hire from it.

The two worlds here: `VastWorld`, a fake of Vast.ai's REST API under the real `Vast` client (integer ids, Vast's status
words), and `MemoryWorld` with `MemoryProvider`, a second adapter written from the protocol alone (string ids, its own status
words) so the contract is shown to ask for behaviour, not for Vast's shapes."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from nothingup.viable.s1_operations import vast as V
from nothingup.viable.s1_operations.gpu_provider import InstanceStatus
from nothingup.viable.s5_policy import charter as s5

OFFER_KEYS = ("offer_id", "gpu", "dph", "num_gpus", "vram_gb", "machine_id", "geolocation", "reliability", "verified",
              "inet_down", "inet_up", "cuda", "disk_gb")  # fmt: skip


def terms(**over) -> dict:
    import json

    t = json.loads(json.dumps(s5.DEFAULTS))
    t.update(offer_type="ondemand", exclude_countries=[], **over)
    return t


# ------------------------------------------------------------------ the worlds


@dataclass
class World:
    """What a test does to a provider's market, whichever provider it is."""

    offers: list[dict] = field(default_factory=list)

    def advance(self, *_a, **_k) -> None:  # one tick: provisioning instances come up
        raise NotImplementedError

    def preempt(self, ref) -> None:  # the market takes an interruptible instance back
        raise NotImplementedError

    def vanish(self, ref) -> None:  # the provider deletes it
        raise NotImplementedError

    def lose_next_hire_answer(self) -> None:  # the hire is made, and its answer never arrives
        raise NotImplementedError


class VastWorld(World):
    """A fake of Vast.ai's REST API, used as the `Vast` client's transport."""

    def __init__(self):
        super().__init__()
        self.offers = [
            self.raw_offer(1, 0.40, machine=101),
            self.raw_offer(2, 0.35, machine=102),
            self.raw_offer(3, 0.45, machine=103),
        ]
        self.instances: dict[int, dict] = {}
        self.next_id = 7000
        self.lose_answer = False
        self.deleted: list[int] = []

    @staticmethod
    def raw_offer(i: int, dph: float, machine: int) -> dict:
        return {"id": i, "gpu_name": "RTX 4090", "dph_total": dph, "num_gpus": 1, "gpu_ram": 24564, "machine_id": machine,
                "geolocation": "Stockholm, SE", "reliability2": 0.99, "verified": True, "inet_down": 900, "inet_up": 500,
                "cuda_max_good": 13.0, "disk_space": 500, "storage_cost": 0.2}  # fmt: skip

    # the transport
    def __call__(self, method, path, body=None, query=None):
        if method == "POST" and path.startswith("/api/v0/bundles"):
            asked = (body.get("gpu_name") or {}).get("eq")
            cap = ((body.get("dph_total") or {}).get("lte")) or 1e9
            hits = [o for o in self.offers if o["gpu_name"].replace(" ", "_") in (asked, asked.replace(" ", "_")) or o["gpu_name"] == asked]
            return {"offers": sorted((o for o in hits if o["dph_total"] <= cap), key=lambda o: o["dph_total"])}
        if method == "PUT" and path.startswith("/api/v0/asks/"):
            offer_id = int(path.rstrip("/").rsplit("/", 1)[1])
            self.next_id += 1
            self.instances[self.next_id] = {"id": self.next_id, "label": body["label"], "actual_status": "loading", "intended_status": "running",
                                            "dph_total": next(o["dph_total"] for o in self.offers if o["id"] == offer_id),
                                            "gpu_name": "RTX 4090", "ssh_host": None, "ssh_port": None, "start_date": time.time(), "bid": "price" in body}  # fmt: skip
            if self.lose_answer:
                self.lose_answer = False
                raise V.VastUnreachable("PUT /asks: ReadTimeout: the answer never came")
            return {"success": True, "new_contract": self.next_id}
        if path.startswith("/api/v0/instances/") and method == "GET":
            i = int(path.rstrip("/").rsplit("/", 1)[1])
            if i not in self.instances:
                raise V.VastError(f"GET {path}: 404 not found", status=404)
            return {"instances": self.instances[i]}
        if path.startswith("/api/v1/instances/") and method == "GET":
            return {"instances": list(self.instances.values()), "next_token": None}
        if method == "DELETE" and path.startswith("/api/v0/instances/"):
            i = int(path.rstrip("/").rsplit("/", 1)[1])
            if i not in self.instances:
                raise V.VastError(f"DELETE {path}: 404 not found", status=404)
            del self.instances[i]
            self.deleted.append(i)
            return {"success": True}
        if method == "POST" and path.endswith("/ssh/"):
            return {"success": True}
        if path.startswith("/api/v0/users/current"):
            return {"credit": 12.5}
        if path.startswith("/api/v0/users/me/invoices"):
            return {"invoices": []}
        raise AssertionError(f"the fake Vast API has no {method} {path}")

    # the world
    def advance(self, *_a, **_k):
        for inst in self.instances.values():
            if inst["actual_status"] == "loading":
                inst.update(actual_status="running", ssh_host="ssh9.vast.ai", ssh_port=20000 + inst["id"] % 1000)

    def preempt(self, ref):
        self.instances[int(ref)].update(actual_status="exited", intended_status="stopped")

    def vanish(self, ref):
        self.instances.pop(int(ref), None)

    def lose_next_hire_answer(self):
        self.lose_answer = True


class MemoryProvider:
    """A second adapter, written from the protocol alone: string ids (`mem-1`), its own words for states."""

    name = "memory"

    def __init__(self, world: MemoryWorld):
        self.w = world

    def search(self, gpu, terms, limit=20, avoid=frozenset(), num_gpus=1):
        ceiling = float(terms["gpus"][gpu]) * num_gpus
        out = [o for o in self.w.offers if o["gpu"] == gpu and o["dph"] <= ceiling and f"memory:o{o['offer_id']}" not in avoid
               and f"memory:m{o['machine_id']}" not in avoid]  # fmt: skip
        return sorted(out, key=lambda o: o["dph"])[:limit]

    def hire(self, offer_id, image, disk_gb, label, onstart="", price=None):
        self.w.n += 1
        ref = f"mem-{self.w.n}"
        self.w.vms[ref] = {"label": label, "state": "BOOTING", "bid": price is not None, "tick": self.w.ticks}
        if self.w.lose:
            self.w.lose = False
            for r, v in list(self.w.vms.items()):  # what an unanswered hire may have made is looked for by its label and released
                if v["label"] == label and r not in self.w.held:
                    self.release(r)
            raise ConnectionError("the answer never came")
        self.w.held.add(ref)
        return ref

    def show(self, ref):
        if ref not in self.w.vms:
            raise KeyError(f"no such vm {ref}")
        return dict(self.w.vms[ref], id=ref)

    def status(self, ref, offer_type="on-demand") -> InstanceStatus:
        v = self.w.vms.get(ref)
        if v is None:
            return InstanceStatus("gone", "no such vm")
        if v["state"] == "UP":
            return InstanceStatus("running", "", ("mem.example", 22), dict(v))
        if v["state"] == "RECLAIMED":  # the caller says what kind of hire it was: that, not the adapter's memory, decides whose fault it is
            return InstanceStatus("preempted" if offer_type == "bid" else "failed", "reclaimed", None, dict(v))
        return InstanceStatus("provisioning", "booting", None, dict(v))

    def wait_running(self, ref, timeout=900, every=10, sleep=None, clock=None):
        for _ in range(100):
            st = self.status(ref)
            if st.state == "running":
                return st.raw
            if st.state in ("preempted", "gone", "failed"):
                raise RuntimeError(f"{ref} did not come up: {st.state} {st.reason}")
            (sleep or self.w.advance)(every)
        raise RuntimeError("timed out")

    def attach_ssh(self, ref, public_key):
        return None

    def release(self, ref):
        self.w.vms.pop(ref, None)
        self.w.held.discard(ref)

    def instances(self):
        return [{"id": r, "label": v["label"]} for r, v in self.w.vms.items()]

    def credit(self):
        return 5.0

    def charges(self):
        return []


class MemoryWorld(World):
    def __init__(self):
        super().__init__()
        self.offers = [
            {"offer_id": 1, "gpu": "RTX 4090", "dph": 0.40, "num_gpus": 1, "vram_gb": 24.0, "machine_id": 11, "geolocation": "AU", "reliability": 0.99,
             "verified": True, "inet_down": 900, "inet_up": 500, "cuda": 13.0, "disk_gb": 500},
            {"offer_id": 2, "gpu": "RTX 4090", "dph": 0.35, "num_gpus": 1, "vram_gb": 24.0, "machine_id": 12, "geolocation": "AU", "reliability": 0.99,
             "verified": True, "inet_down": 900, "inet_up": 500, "cuda": 13.0, "disk_gb": 500},
        ]  # fmt: skip
        self.vms: dict[str, dict] = {}
        self.n, self.ticks, self.lose, self.held = 0, 0, False, set()

    def advance(self, *_a, **_k):
        self.ticks += 1
        for v in self.vms.values():
            if v["state"] == "BOOTING":
                v["state"] = "UP"

    def preempt(self, ref):
        self.vms[ref]["state"] = "RECLAIMED"

    def vanish(self, ref):
        self.vms.pop(ref, None)

    def lose_next_hire_answer(self):
        self.lose = True


# ------------------------------------------------------------------ the behaviours


def run_contract(provider, world: World, *, ref_type=(int, str)) -> None:
    """Hold an adapter to the behaviours the charter relies on. Raises AssertionError saying which one it broke."""
    t = terms()
    gpu = "RTX 4090"

    # search: offers in the shared shape, cheapest first, and never one `avoid` names
    offers = provider.search(gpu, t, limit=10)
    assert offers, "search found no offer in a market that has three"
    for o in offers:
        missing = [k for k in OFFER_KEYS if k not in o]
        assert not missing, f"an offer is missing {missing}"
    assert [o["dph"] for o in offers] == sorted(o["dph"] for o in offers), "search is not cheapest first"
    assert offers[0]["vram_gb"] >= 23.0, "an offer does not carry its card's memory"
    cheapest = offers[0]
    prov = getattr(provider, "name", "vast")
    key = f"o{cheapest['offer_id']}" if prov == "vast" else f"{prov}:o{cheapest['offer_id']}"
    again = provider.search(gpu, t, limit=10, avoid=frozenset({key}))
    assert cheapest["offer_id"] not in {o["offer_id"] for o in again}, "search returned an offer that avoid names"

    # hire: a ref, listed with its label, provisioning and then running with an ssh route
    ref = provider.hire(cheapest["offer_id"], "img", 80, "thorp:run-1")
    assert isinstance(ref, ref_type), f"a ref is {type(ref).__name__}"
    assert any(str(i["id"]) == str(ref) and i["label"] == "thorp:run-1" for i in provider.instances()), "a hire is not listed with its label"
    st = provider.status(ref)
    assert st.state == "provisioning" and st.ssh is None, f"a new hire is {st.state}"
    up = provider.wait_running(ref, timeout=60, every=1, sleep=world.advance)
    assert up, "wait_running returned nothing"
    st = provider.status(ref)
    assert st.state == "running" and st.ssh and isinstance(st.ssh[1], int), f"after wait_running the hire is {st.state}"
    provider.attach_ssh(ref, "ssh-ed25519 AAAA test")

    # an interruptible instance taken back is `preempted`; an on-demand one that went away on its own is `failed`
    world.preempt(ref)
    assert provider.status(ref, "bid").state == "preempted", "a taken-back bid is not `preempted`"
    assert provider.status(ref, "on-demand").state == "failed", "an on-demand box that left is not `failed`"

    # a deleted instance is `gone`, a state and not an error
    world.vanish(ref)
    assert provider.status(ref).state == "gone", "a missing instance is not `gone`"

    # release is idempotent: an instance that is already gone is a success, and so is one that never existed
    ref2 = provider.hire(offers[-1]["offer_id"], "img", 80, "thorp:run-2")
    provider.release(ref2)
    provider.release(ref2)
    assert provider.status(ref2).state == "gone", "a released instance is still there"
    provider.release(ref)

    # an unanswered hire that may have made an instance is looked for by its label, released, and then raised
    world.lose_next_hire_answer()
    try:
        provider.hire(offers[0]["offer_id"], "img", 80, "thorp:run-3")
    except Exception:  # noqa: BLE001 - the failure's type is the adapter's own
        pass
    else:
        raise AssertionError("a hire whose answer never came did not raise")
    assert not [i for i in provider.instances() if i["label"] == "thorp:run-3"], "an unanswered hire left an instance billing under its label"

    # the account's credit is a number or None
    c = provider.credit()
    assert c is None or isinstance(c, int | float), "credit is neither a number nor None"
