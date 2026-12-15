"""S1's chandler: the Vast.ai REST API, as far as a charter needs it (docs.vast.ai/api-reference, read 2026-11-08).

    search offers   POST   /api/v0/bundles/            {"gpu_name": {"eq": ...}, ..., "order": [[f, "asc"]], "limit": n}
    hire            PUT    /api/v0/asks/{offer}/       {"image", "disk", "label", "runtype": "ssh", "onstart"}
                                                       and "price" ($/h for the whole machine) for an interruptible bid
    show            GET    /api/v0/instances/{id}/     {"instances": {...}}
    list            GET    /api/v1/instances/          paged by next_token
    release         DELETE /api/v0/instances/{id}/
    ssh key         POST   /api/v0/instances/{id}/ssh/ {"ssh_key": ...}
    credit          GET    /api/v0/users/current/      {"credit": ...}

The key is read from VAST_API_KEY, else from data/secrets/vast-api-key (data/ is never in git); it is sent only to
console.vast.ai, in the Authorization header. Every call goes through `transport`, so the tests hire from a fake
market (tests/viable/test_charter.py) and nothing here has touched the real API until Justin's key arrives: where the docs
were ambiguous (the gpu_name spelling, "RTX 4090" or "RTX_4090"; the credit field), `search` and `credit` try both.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path

from nothingup.kernel import paths

BASE = "https://console.vast.ai"

RELEASE_BACKOFF_S = (2, 5, 15, 30, 60)  # seconds waited before each new try of a release: six tries over about two minutes

Transport = Callable[[str, str, dict | None, dict | None], dict]  # (method, path, json body, query) -> json


class NoKey(RuntimeError):
    pass


class VastError(RuntimeError):
    """Vast.ai refused a call (`status`: the HTTP status), or could not be reached (VastUnreachable)."""

    def __init__(self, message: str = "", status: int | None = None):
        super().__init__(message)
        self.status = status


class VastUnreachable(VastError):
    """The call never got an answer: a connection error or a timeout. For a PUT (a hire) Vast.ai may still have
    accepted it, so the caller must look for what it made; for a DELETE or a GET it may simply be sent again."""


def key_path():
    return paths.data_dir() / "secrets" / "vast-api-key"


def api_key() -> str:
    from nothingup.viable import providers

    k = providers.vast_key()
    if not k:
        raise NoKey(f"no Vast.ai API key: set VAST_API_KEY or write it to {key_path()} (never to git)")
    return k


def http_transport(key: str | None = None, retries: int = 4) -> Transport:
    import httpx

    def call(method: str, path: str, body: dict | None = None, query: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {key or api_key()}", "Accept": "application/json"}
        for attempt in range(retries + 1):
            try:
                r = httpx.request(
                    method,
                    BASE + path,
                    json=body,
                    params=query,
                    headers=headers,
                    timeout=60,
                    follow_redirects=True,
                )
            except httpx.HTTPError as e:
                # 18 November (the audit): a connection error or a timeout escaped as a bare `requests` exception that
                # nothing above caught as a VastError; now it is one, and `Vast.release` sends it again
                raise VastUnreachable(f"{method} {path}: {type(e).__name__}: {str(e)[:200]}") from e
            if r.status_code == 429 and attempt < retries:  # "API requests too frequent"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise VastError(f"{method} {path}: {r.status_code} {r.text[:300]}", status=r.status_code)
            return r.json() if r.content else {}
        raise VastError(f"{method} {path}: still rate-limited")

    return call


def required_cuda(lock: Path | None = None) -> float:
    """The CUDA the box's torch is built against, read from backend/uv.lock (`nvidia-cuda-runtime`, as
    major.minor), or 0.0 when the lock cannot be read. A host's driver must support at least this: on 12 November
    a voyage reached the sea on a host whose driver stopped at CUDA 12.8 and died in `torch._C._cuda_init()`
    ("The NVIDIA driver on your system is too old (found version 12080)"), because the lock had moved to the
    CUDA 13.2 wheels while S5's `min_cuda` still said 12.8. The lock is the truth; the term is only a floor."""
    import re

    try:
        text = (lock or Path(__file__).resolve().parents[3] / "uv.lock").read_text(encoding="utf-8")
    except OSError:
        return 0.0
    m = re.search(r'name = "nvidia-cuda-runtime(?:-cu\d+)?"\s*\nversion = "(\d+)\.(\d+)', text)
    return float(f"{m.group(1)}.{m.group(2)}") if m else 0.0


class Vast:
    def __init__(self, transport: Transport | None = None):
        self.call = transport or http_transport()
        self._held: set[int] = set()  # the instances this client has hired and not released

    # ---- the market

    def search(
        self,
        gpu: str,
        terms: dict,
        limit: int = 20,
        avoid: frozenset | set = frozenset(),
        num_gpus: int = 1,
    ) -> list[dict]:
        """Offers of one GPU class (1 or multi-GPU node) that keep the host terms, cheapest first. With the term
        `offer_type: bid` (27 November) the interruptible market is read: an offer's price is then our bid
        (`offer`: its minimum bid times `bid_margin`, under the ceiling), and offers whose minimum bid is already
        over the ceiling are left out."""
        n = max(1, int(num_gpus))
        bid = offer_type(terms) == "bid"
        ceiling = float(terms["gpus"][gpu]) * n
        min_cuda = max(float(terms["min_cuda"]), required_cuda())
        q = {
            "num_gpus": {"eq": n},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "reliability": {"gte": float(terms["min_reliability"])},
            "inet_down": {"gte": float(terms["min_inet_down_mbps"])},
            "inet_up": {"gte": float(terms["min_inet_up_mbps"])},
            "disk_space": {"gte": float(terms["disk_gb"])},
            # a bid offer's `dph_total` is not known to be the bid's price (the docs do not say), so the ceiling is
            # held on `min_bid` there, in the query and again in `offer`
            ("min_bid" if bid else "dph_total"): {"lte": ceiling},
            "order": [["min_bid" if bid else "dph_total", "asc"]],
            "type": "bid" if bid else "ondemand",
            "limit": max(20, limit + len(avoid)),
        }
        if terms.get("verified"):
            q["verified"] = {"eq": True}
        max_sc = terms.get("max_storage_cost")
        if max_sc not in (None, "", 0, 0.0):
            q["storage_cost"] = {"lte": float(max_sc)}
        # Phase 6.2: reject mining-riser and CPU/RAM-starved hosts on >=4-GPU hires (e.g. 8x RTX 5090)
        if n >= 4:
            q["pcie_bw"] = {"gte": float(terms.get("min_pcie_bw", 24.0))}
            q["gpu_lanes"] = {"gte": int(terms.get("min_gpu_lanes", 8))}
            q["cpu_cores_effective"] = {"gte": float(terms.get("min_cpu_cores_per_gpu", 4.0)) * n}
            q["cpu_ram"] = {"gte": int(float(terms.get("min_cpu_ram_gb_per_gpu", 16.0)) * n * 1024)}
        for name in dict.fromkeys((gpu, gpu.replace(" ", "_"))):  # the docs spell it both ways
            res = self.call("POST", "/api/v0/bundles/", {**q, "gpu_name": {"eq": name}}, None)
            offers = res.get("offers") or []
            if isinstance(offers, dict):
                offers = [offers]
            if offers:
                kept = [
                    x
                    for x in (offer(o, gpu, terms if bid else None) for o in offers)
                    if not avoided(x, avoid) and float(x.get("cuda") or 0.0) >= min_cuda
                ]
                if bid:  # never a bid over the ceiling, whatever the market answered; cheapest bid first, and of
                    # two bids at the ceiling the one with more room over its minimum
                    kept = sorted((x for x in kept if x.get("bid_price") is not None), key=lambda x: (x["dph"], x["min_bid"]))
                return kept[:limit]
        return []

    # ---- a ship

    def hire(self, offer_id: int, image: str, disk_gb: int, label: str, onstart: str = "", price: float | None = None) -> int:
        """Hire an offer. With `price` (27 November) the hire is an interruptible bid at that many dollars an hour for
        the whole machine (`offer`'s `bid_price`); without it, on demand at the offer's price, as every hire before."""
        body = {"image": image, "disk": disk_gb, "label": label, "runtype": "ssh", "target_state": "running"}
        if onstart:
            body["onstart"] = onstart
        if price is not None:
            if not float(price) > 0:
                raise VastError(f"hire of offer {offer_id}: a bid of ${float(price):.3f} an hour is not a price")
            body["price"] = round(float(price), 4)
        asked = time.time()
        try:
            res = self.call("PUT", f"/api/v0/asks/{int(offer_id)}/", body, None)
        except Exception as e:  # noqa: BLE001 - sorted below: refused (Vast.ai answered), or perhaps accepted unseen
            # 18 November (the audit): a timeout after Vast.ai accepted the PUT left a labelled instance billing with
            # no local row, found only by the manual audit. A refusal is an answer and has made nothing; but no
            # answer at all (a timeout, a dropped connection) or a 5xx may have made one, so what carries this
            # hire's label is looked for and released before the failure is raised.
            if isinstance(e, VastError) and not isinstance(e, VastUnreachable) and not (http_status(e) or 0) >= 500:
                raise
            gone = self._release_strays(label, asked)
            raise VastError(
                f"hire of offer {offer_id}: no answer ({type(e).__name__}: {str(e)[:200]})"
                + (f"; released instance(s) {gone} that carried its label" if gone else "")
            ) from e
        if not res.get("success") or not res.get("new_contract"):
            raise VastError(f"hire of offer {offer_id} refused: {json.dumps(res)[:300]}")
        self._held.add(int(res["new_contract"]))
        return int(res["new_contract"])

    def _release_strays(self, label: str, since: float) -> list[int]:
        """Release every instance labelled `label` that this client did not hire and that started since `since` (when
        Vast.ai says when: a looser five minutes, for clocks), and return their ids. For a hire whose answer never
        came back: whatever it made is on no record here. Never raises (the list or a release that fails is left to the
        audit); an instance this client already holds (a hedge's first box) is never touched."""
        gone = []
        try:
            for i in self.instances():
                start = i.get("start_date")
                if i.get("label") != label or int(i["id"]) in self._held or (start and float(start) < since - 300):
                    continue
                try:
                    self.release(int(i["id"]))
                    gone.append(int(i["id"]))
                except Exception:  # noqa: BLE001 - the audit finds it
                    pass
        except Exception:  # noqa: BLE001 - the audit finds it
            pass
        return gone

    def show(self, instance: int) -> dict:
        res = self.call("GET", f"/api/v0/instances/{int(instance)}/", None, None)
        inst = res.get("instances", res)
        if isinstance(inst, list):
            inst = inst[0] if inst else {}
        return inst or {}

    def instances(self) -> list[dict]:
        out, token = [], None
        while True:
            q = {"limit": 25, **({"after_token": token} if token else {})}
            res = self.call("GET", "/api/v1/instances/", None, q)
            out += res.get("instances") or []
            token = res.get("next_token")
            if not token:
                return out

    def attach_ssh(self, instance: int, public_key: str) -> None:
        self.call("POST", f"/api/v0/instances/{int(instance)}/ssh/", {"ssh_key": public_key}, None)

    def release(self, instance: int) -> None:
        """Destroy the instance: its rental and its storage stop. Irreversible (what was not brought home is lost).

        18 November (the audit): this was one DELETE, so a Wi-Fi drop or a 502 at the end of a voyage left an H100
        billing about $62 a day until someone read charter.log. A DELETE can be sent again, so a connection error,
        a timeout, a 429 and a 5xx are retried with a backoff (RELEASE_BACKOFF_S); a 404 means the instance is
        already gone (released by hand, or by Vast.ai for want of credit), which is what was asked for. Any other
        refusal, or the last failure, is raised as a VastError."""
        path = f"/api/v0/instances/{int(instance)}/"
        for wait in (*RELEASE_BACKOFF_S, None):
            try:
                self.call("DELETE", path, None, None)
                self._held.discard(int(instance))
                return
            except Exception as e:  # noqa: BLE001 - sorted below: gone, worth another try, or the caller's to know
                if http_status(e) == 404:
                    self._held.discard(int(instance))
                    return
                if not transient(e):
                    raise
                if wait is None:
                    raise e if isinstance(e, VastError) else VastUnreachable(f"DELETE {path}: {type(e).__name__}: {e}") from e
                time.sleep(wait)

    def charges(self) -> list[dict]:
        """What Vast.ai has billed this account, a line an instance a kind a day (`charge`): the GPU's hours, the
        disk's hours, and the gigabytes moved down and up. The same lines as the invoice CSV the console exports
        (12 November: they came to $9.29 where the spend log counted $6.22, the account's `total_spend`)."""
        res = self.call("GET", "/api/v0/users/me/invoices/", None, {"inc_charges": "true"})
        return [charge(x) for x in res.get("invoices") or [] if x.get("type") == "charge"]

    def credit(self) -> float | None:
        try:
            u = self.call("GET", "/api/v0/users/current/", None, None)
        except VastError:
            return None
        for k in ("credit", "balance"):
            if isinstance(u.get(k), int | float):
                return float(u[k])
        return None

    def wait_running(self, instance: int, timeout: float = 900, every: float = 10, sleep=time.sleep) -> dict:
        """Until the instance is running with an SSH address (pulling a large image takes minutes)."""
        t0 = time.time()
        while True:
            inst = self.show(instance)
            if inst.get("actual_status") == "running" and inst.get("ssh_host") and inst.get("ssh_port"):
                return inst
            if inst.get("actual_status") in ("exited", "offline") or time.time() - t0 > timeout:
                raise VastError(f"instance {instance} did not come up: {inst.get('actual_status')!r} {inst.get('status_msg', '')}")
            sleep(every)


def http_status(e: Exception) -> int | None:
    """The HTTP status a failed call carries: `status` on a VastError, else read from its message ("DELETE /x: 404 ...")."""
    status = getattr(e, "status", None)
    if status is None:
        m = re.search(r": (\d{3}) ", str(e))
        status = int(m.group(1)) if m else None
    return status


def transient(e: Exception) -> bool:
    """Whether a failed call is worth sending again: it never got an answer (a connection error or a timeout, which
    `requests` raises as OSErrors), or Vast.ai said too frequent (429) or failed itself (5xx)."""
    if isinstance(e, VastUnreachable | OSError):
        return True
    status = http_status(e)
    return status is not None and (status == 429 or status >= 500)


def avoided(o: dict, avoid) -> bool:
    """Whether an offer (as `offer` normalises it) is one `avoid` names, by its id or its machine's."""
    return f"o{o.get('offer_id')}" in avoid or (o.get("machine_id") is not None and f"m{o['machine_id']}" in avoid)


def ssh_route(inst: dict) -> tuple[str, int] | None:
    """Where an instance's ssh answers, as Vast.ai says now: its proxy host and port, or None before it has one."""
    host, port = inst.get("ssh_host"), inst.get("ssh_port")
    return (str(host), int(port)) if host and port else None


def charge(x: dict) -> dict:
    """One billed line, as the spend reads it: the instance, its kind (gpu, storage, download, upload or other),
    the day it was billed on (UTC midnight, as Vast.ai buckets them) and the dollars."""
    d = str(x.get("description") or "").lower()
    kind = next((k for k, w in (("gpu", "gpu"), ("storage", "storage"), ("download", "download"), ("upload", "upload")) if w in d), "other")
    iid = x.get("instance_id")
    return {"instance": int(iid) if iid not in (None, "") else None, "kind": kind, "at": float(x.get("timestamp") or 0.0),
            "amount": float(x.get("amount") or 0.0), "quantity": float(x.get("quantity") or 0.0)}  # fmt: skip


OFFER_TYPES = ("ondemand", "bid", "auto")
BID_MARGIN = 1.15


def offer_type(terms: dict | None) -> str:
    """The term `offer_type`, checked: `ondemand`, `bid` (Vast.ai's interruptible market), or `auto`
    (resolved per voyage in `charter_quote._priced`; direct `Vast.search` calls treat `auto` as `ondemand`)."""
    kind = str((terms or {}).get("offer_type") or "ondemand").strip().lower()
    if kind not in OFFER_TYPES:
        raise ValueError(f"charter term offer_type {kind!r}: one of {', '.join(OFFER_TYPES)}")
    return "bid" if kind == "bid" else "ondemand"


def bid_for(o: dict, gpu: str, terms: dict) -> tuple[float | None, float | None]:
    """(the offer's minimum bid, our bid) in dollars an hour for the whole box: the minimum times the term
    `bid_margin` (so a small rise in the market does not take the box back at once), never over the class's ceiling
    times the box's cards. Our bid is None when the offer names no minimum, or its minimum is already over the
    ceiling: such an offer is not hired."""
    raw = o.get("min_bid")
    try:
        least = float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        least = None
    if least is None or least <= 0:
        return None, None
    n = max(1, int(o.get("num_gpus") or 1))
    ceiling = float(terms["gpus"][gpu]) * n
    if least > ceiling:
        return least, None
    margin = max(1.0, float(terms.get("bid_margin") or BID_MARGIN))
    return least, round(min(least * margin, ceiling), 4)


def offer(o: dict, gpu: str, terms: dict | None = None) -> dict:
    """An offer as the charter reads it. With the `terms` of a bid search (`offer_type: bid`), `dph` is our bid
    (`bid_for`), since a bid box is billed at the bid: every quote, ceiling and spend row downstream then reads the
    price that will be paid; `min_bid` and `bid_price` say how it was made, and `Vast.hire` sends `bid_price`."""
    bidding = terms is not None and offer_type(terms) == "bid"
    least, ours = bid_for(o, gpu, terms) if bidding else (None, None)
    return {
        "offer_id": int(o.get("id") or o.get("ask_contract_id")),
        "gpu": gpu,
        "gpu_name": o.get("gpu_name", gpu),
        "dph": float(ours if ours is not None else o.get("dph_total", 0.0)),
        **({"offer_type": "bid", "min_bid": least, "bid_price": ours, "dph_ondemand": float(o.get("dph_total", 0.0) or 0.0)}
           if bidding else {}),
        "num_gpus": max(1, int(o.get("num_gpus") or 1)),  # the box's cards: `dph` is the whole box's (26 November)
        "verified": bool(o.get("verified", o.get("verification") == "verified")),
        "reliability": float(o.get("reliability", o.get("reliability2", 0.0)) or 0.0),
        "inet_down": float(o.get("inet_down", 0.0) or 0.0),
        "inet_up": float(o.get("inet_up", 0.0) or 0.0),
        "cuda": float(o.get("cuda_max_good", 0.0) or 0.0),
        "disk_gb": float(o.get("disk_space", 0.0) or 0.0),
        "geolocation": o.get("geolocation", ""),
        "machine_id": o.get("machine_id"),
        # billed apart from `dph` (12 November): the disk a GB a month, the line a GB each way
        "storage_cost": float(o.get("storage_cost", 0.0) or 0.0),
        "inet_down_cost": float(o.get("inet_down_cost", 0.0) or 0.0),
        "inet_up_cost": float(o.get("inet_up_cost", 0.0) or 0.0),
    }
