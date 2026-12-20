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
import random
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


class HireRefused(VastError):
    """Vast.ai answered a hire with `success: false` and yet made an instance (`new_contract`): it bills under the run's
    label though no voyage holds it. `instance` is that instance, `asked` when it was asked for, and `released` whether
    `Vast.hire` has already let it go (20 December: five of these were left billing, one machine refusing four times)."""

    def __init__(self, message: str, instance: int, asked: float, released: bool):
        super().__init__(message)
        self.instance, self.asked, self.released = instance, asked, released


API_FAULT = "Vast API unreachable"  # what a release row says when no host was seen to fail


class VastGone(VastError):
    """Vast.ai says the instance is not there (a 404): released by hand, or by Vast.ai for want of credit."""


class HostCannotRun(VastError):
    """The instance can never come up: Vast.ai's status message says its image cannot be pulled (a registry that
    refuses the host, a missing manifest, a full disk) or the pull has stalled. It is the host that failed, and
    waiting out the rest of the provision limit finds nothing more (16 December audit, finding 11)."""


# Idempotent calls (a GET, a DELETE, the market search) are sent again when the line drops or Vast.ai fails; a hire is
# not (an unanswered PUT may have made an instance: `Vast.hire` looks for it by its label). Jittered back-off, and
# `Retry-After` when Vast.ai sends one (16 December audit, finding 3).
RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0, 16.0)
RETRY_AFTER_MAX_S = 60.0


def idempotent(method: str, path: str) -> bool:
    return method in ("GET", "DELETE") or (method == "POST" and path.startswith("/api/v0/bundles"))


def retry_delay(attempt: int, retry_after: str | None = None, jitter=random.random) -> float:
    """Seconds before try `attempt` + 1: `Retry-After` when sent (capped), else 1, 2, 4, 8, 16 s, each within 25%."""
    if retry_after:
        try:
            return min(max(float(retry_after), 0.0), RETRY_AFTER_MAX_S)
        except ValueError:
            pass
    base = RETRY_DELAYS_S[min(attempt, len(RETRY_DELAYS_S) - 1)]
    return base * (0.75 + 0.5 * jitter())


def key_path():
    return paths.data_dir() / "secrets" / "vast-api-key"


def api_key() -> str:
    from nothingup.viable import providers

    k = providers.vast_key()
    if not k:
        raise NoKey(f"no Vast.ai API key: set VAST_API_KEY or write it to {key_path()} (never to git)")
    return k


def http_transport(key: str | None = None, retries: int = 4, sleep=time.sleep, request=None, jitter=random.random) -> Transport:
    import httpx

    send = request or httpx.request

    def call(method: str, path: str, body: dict | None = None, query: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {key or api_key()}", "Accept": "application/json"}
        safe = idempotent(method, path)
        tries = max(retries, len(RETRY_DELAYS_S)) if safe else retries
        for attempt in range(tries + 1):
            try:
                r = send(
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
                # nothing above caught as a VastError; now it is one, and `Vast.release` sends it again. 16 December:
                # a call that can be sent again is, here, with a back-off, so one dropped connection is not the
                # caller's failure.
                if safe and attempt < tries:
                    sleep(retry_delay(attempt, jitter=jitter))
                    continue
                raise VastUnreachable(f"{method} {path}: {type(e).__name__}: {str(e)[:200]}") from e
            if r.status_code == 429 and attempt < tries:  # "API requests too frequent"
                sleep(retry_delay(attempt, r.headers.get("Retry-After"), jitter) if safe else 2 * (attempt + 1))
                continue
            if safe and r.status_code >= 500 and attempt < tries:
                sleep(retry_delay(attempt, r.headers.get("Retry-After"), jitter))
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
    """The Vast.ai client, and the first adapter of `gpu_provider.GpuProvider`."""

    name = "vast"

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
            # the country and CUDA terms are applied below, to what comes back: ask for more than `limit`, so a run of excluded
            # hosts among the cheapest (mainland China's) does not leave nothing after the filter
            "limit": (max(20, limit + len(avoid)) * 3 if (terms.get("exclude_countries") or min_cuda) else max(20, limit + len(avoid))),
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
        excluded = {str(c).upper() for c in terms.get("exclude_countries") or ()}
        for name in dict.fromkeys((gpu, gpu.replace(" ", "_"))):  # the docs spell it both ways
            res = self.call("POST", "/api/v0/bundles/", {**q, "gpu_name": {"eq": name}}, None)
            offers = res.get("offers") or []
            if isinstance(offers, dict):
                offers = [offers]
            if offers:
                kept = [
                    x
                    for x in (offer(o, gpu, terms if bid else None) for o in offers)
                    if not avoided(x, avoid)
                    and float(x.get("cuda") or 0.0) >= min_cuda
                    and country_code(x.get("geolocation")) not in excluded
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
            said = f"hire of offer {offer_id} refused: {json.dumps(without_secrets(res))[:300]}"
            if not res.get("new_contract"):
                raise VastError(said)
            made = int(res["new_contract"])  # refused, and made all the same: it bills until it is released
            try:
                self.release(made)
            except Exception as e:  # noqa: BLE001 - the refusal is what is raised; this is told with it
                raise HireRefused(f"{said}; RELEASE FAILED for the instance it made, {made} ({type(e).__name__}): "
                                  "thorp charter audit --release-orphans", made, asked, False) from e  # fmt: skip
            raise HireRefused(f"{said}; released the instance it made, {made}", made, asked, True)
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

    def status(self, instance: int, offer_type: str = "on-demand"):
        """The instance's state in the provider-neutral words (`gpu_provider.status_of`). A 404 is `gone`, not an error;
        any other failure to ask is raised, for the caller to retry."""
        from nothingup.viable.s1_operations.gpu_provider import InstanceStatus, status_of

        try:
            inst = self.show(instance)
        except VastError as e:
            if http_status(e) == 404:
                return InstanceStatus("gone", "instance gone at Vast (404)")
            raise
        return status_of(inst, offer_type)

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

    def wait_running(self, instance: int, timeout: float = 900, every: float = 10, sleep=time.sleep, clock=time.time) -> dict:
        """Until the instance is running with an SSH address (pulling a large image takes minutes).

        A poll that fails the way a call can (the line dropped, Vast.ai answered 5xx or 429) is passed over and tried
        again; only a definite answer ends the wait early: the instance exited, went offline or is gone (404), or its
        status message says it can never pull its image (`HostCannotRun`). Out of time with the last polls failing
        raises `VastUnreachable`, so the caller knows it never saw the host fail."""
        t0 = clock()
        watch = UpWatch(clock, frozen_limit(timeout))
        inst: dict = {}
        while True:
            try:
                inst = self.show(instance)
            except VastError as e:
                if http_status(e) == 404:
                    raise VastGone(f"instance {instance} is gone at Vast.ai ({e})") from e
                if not transient(e):
                    raise
                watch.api_failed(e)
            else:
                watch.api_ok()
                if inst.get("actual_status") == "running" and inst.get("ssh_host") and inst.get("ssh_port"):
                    return inst
                if inst.get("actual_status") in ("exited", "offline"):
                    raise VastError(f"instance {instance} did not come up: {inst.get('actual_status')!r} {inst.get('status_msg', '')}")
                watch.read(instance, inst)
            if clock() - t0 > timeout:
                raise watch.timed_out(instance, timeout, inst)
            sleep(every)


# What Vast.ai's `status_msg` says of a host that can never pull the box image. Matched case-insensitively. In
# production, hosts in mainland China answered "[ERROR] 外部镜像源未获授权" (GHCR is blocked there) in seconds and were
# waited on for the full 15 minutes (15 December).
FATAL_STATUS = (
    "unauthorized", "not authorized", "denied", "manifest unknown", "no matching manifest", "name unknown",
    "repository does not exist", "no space left", "toomanyrequests", "未获授权",
)  # fmt: skip
PULL_STALL_S = 180.0  # the same "Retrying in N seconds" this long: the pull is going nowhere
PULL_FROZEN_S = 600.0  # the very same status message this long while loading, at the least ...
PULL_FROZEN_SHARE = 0.8  # ... or this share of the wait's own timeout: what a healthy pull's message does is not known (see below)
RETRYING = re.compile(r"retrying in \d+ seconds?", re.I)


def frozen_limit(timeout: float) -> float:
    """How long one status message may stand while an instance loads before its host is called stuck. The two signals that
    were seen on 32 lost hires, a fatal text and a pull retrying for ever, are caught on their own; a message that merely stands
    still is not known to be a hung pull: the box image is 12 GB, a pull on the slowest allowed line (100 Mb/s) takes over 15
    minutes, and whether Vast.ai's message moves through it has not been read from a real pull. So this only trims the tail of
    the wait, and a healthy host is never banned for seven days on a guess."""
    return max(PULL_FROZEN_S, PULL_FROZEN_SHARE * float(timeout))


class UpWatch:
    """What a wait for `running` remembers between polls of one instance: the status message's history, and
    whether the last polls reached Vast.ai at all."""

    def __init__(self, clock=time.time, frozen_s: float = PULL_FROZEN_S):
        self.clock = clock
        self.frozen_s = float(frozen_s)
        self.msg = ""
        self.since = clock()
        self.retry_since: float | None = None
        self.api_error: Exception | None = None
        self.api_failures = 0

    def api_failed(self, e: Exception) -> None:
        self.api_error, self.api_failures = e, self.api_failures + 1

    def api_ok(self) -> None:
        self.api_error = None

    def read(self, instance: int, inst: dict) -> None:
        """Raises `HostCannotRun` when the status message is fatal, or the pull has stalled."""
        msg = str(inst.get("status_msg") or "")
        low = msg.lower()
        for bad in FATAL_STATUS:
            if bad in low:
                raise HostCannotRun(f"instance {instance} cannot pull its image: {msg.strip()[:300]}")
        now = self.clock()
        if msg != self.msg:
            self.msg, self.since = msg, now
        if RETRYING.search(msg):
            self.retry_since = self.retry_since if self.retry_since is not None else now
            if now - self.retry_since >= PULL_STALL_S:
                raise HostCannotRun(f"instance {instance}: its image pull has been retrying for {now - self.retry_since:.0f} s: {msg.strip()[:200]}")
        else:
            self.retry_since = None
        if msg and now - self.since >= self.frozen_s and inst.get("actual_status") in ("loading", "created"):
            raise HostCannotRun(f"instance {instance}: status unchanged for {now - self.since:.0f} s while loading: {msg.strip()[:200]}")

    def timed_out(self, instance: int, timeout: float, inst: dict) -> VastError:
        if self.api_error is not None:
            return VastUnreachable(f"{API_FAULT} while instance {instance} came up ({self.api_failures} failed polls in {timeout:.0f} s): {self.api_error}")
        return VastError(f"instance {instance} did not come up: {inst.get('actual_status')!r} {inst.get('status_msg', '')}")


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


def country_code(geolocation) -> str:
    """The country of an offer's `geolocation` ("Shanghai, CN", "CN", "Sweden, SE"): the text after the last comma,
    upper-cased; empty when the offer gives none."""
    g = str(geolocation or "").strip()
    return g.rsplit(",", 1)[-1].strip().upper() if g else ""


def without_secrets(res: dict) -> dict:
    """An answer fit for a log: a hire's carries the instance's own API key (`instance_api_key`)."""
    return {k: v for k, v in res.items() if not any(w in str(k).lower() for w in ("key", "token", "secret"))}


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
        # a card's memory as the offer states it (`gpu_ram`, MB a card): the charter reads this for a class it has no table
        # entry for, instead of assuming such a class always fits
        "vram_gb": float(o.get("gpu_ram", 0.0) or 0.0) / 1024.0,
        "geolocation": o.get("geolocation", ""),
        "machine_id": o.get("machine_id"),
        # billed apart from `dph` (12 November): the disk a GB a month, the line a GB each way
        "storage_cost": float(o.get("storage_cost", 0.0) or 0.0),
        "inet_down_cost": float(o.get("inet_down_cost", 0.0) or 0.0),
        "inet_up_cost": float(o.get("inet_up_cost", 0.0) or 0.0),
    }


def rank_offers_by_value(
    offers: list[dict],
    *,
    max_usd_per_hr: float | None = None,
    min_tflops: float = 0.0,
    min_reliability: float = 0.95,
) -> list[dict]:
    """Filter Vast offers by budget/TFLOPs/reliability and rank by lowest effective `$/TFLOP`.

    Accepts either raw Vast bundle dicts (`dph_total`, `total_flops`) or normalised charter offer
    dicts (`dph`, `tflops`/`total_flops`). Ties break by higher reliability, then lower hourly price.
    """
    eligible: list[tuple[tuple[float, float, float], dict]] = []
    for raw in offers:
        dph = float(raw.get("dph_total") if raw.get("dph_total") is not None else raw.get("dph", 0.0) or 0.0)
        flops = float(raw.get("total_flops") if raw.get("total_flops") is not None else raw.get("tflops", 0.0) or 0.0)
        rel = float(raw.get("reliability") if raw.get("reliability") is not None else raw.get("reliability2", 0.0) or 0.0)
        if max_usd_per_hr is not None and dph > float(max_usd_per_hr):
            continue
        if flops < float(min_tflops):
            continue
        if rel < float(min_reliability):
            continue
        usd_per_tflop = dph / max(flops, 1e-6)
        enriched = dict(raw)
        enriched["usd_per_tflop"] = usd_per_tflop
        eligible.append(((usd_per_tflop, -rel, dph), enriched))
    eligible.sort(key=lambda pair: pair[0])
    return [item for _, item in eligible]


def check_stage_spend_cap(
    spent_usd: float,
    spend_cap_usd: float | None,
    *,
    warn_frac: float = 0.85,
) -> dict[str, object]:
    """Evaluate current stage spend against its optional USD cap (`ok` | `warn` | `stop`)."""
    spent = float(spent_usd)
    if spend_cap_usd is None:
        return {
            "status": "ok",
            "spent_usd": spent,
            "spend_cap_usd": None,
            "remaining_usd": None,
        }
    cap = float(spend_cap_usd)
    remaining = cap - spent
    if cap <= 0.0 or spent >= cap:
        status = "stop"
    elif spent >= cap * float(warn_frac):
        status = "warn"
    else:
        status = "ok"
    return {
        "status": status,
        "spent_usd": spent,
        "spend_cap_usd": cap,
        "remaining_usd": remaining,
    }
