"""One lifecycle for every GPU provider (16 December audit, finding 10).

The charter was written against Vast.ai's client. Adding RunPod, Lambda or Azure GPU VMs meant touching the voyage, the
attach, the audit, the warm pool and the spend log. This is the shape a provider has to take instead: the calls the
charter already makes (`search`, `hire`, `show`, `wait_running`, `release`, `instances`, `attach_ssh`, `credit`,
`charges`), plus one normalised answer to "what state is this instance in" (`status`), so the watch, the audit and the
preemption checks no longer read Vast's own words (`actual_status`, `intended_status`).

`Vast` (s1_operations/vast.py) is the first adapter; it already had these methods. A new provider is a class with the
same methods that passes `tests/provider_contract.py`, registered here, and named in S5's `providers` term. The charter
quotes the providers in that order and hires from the first with an offer inside the terms (`charter_quote._priced`), so
a second provider takes over when the first has nothing, with no change to the voyage.

An offer is the dict `vast.offer` returns: `offer_id`, `gpu`, `dph`, `num_gpus`, `vram_gb` (a card's memory, from the
offer itself), `machine_id`, `geolocation`, `reliability`, `verified`, `inet_down`, `inet_up`, `cuda`, `disk_gb`, and for
an interruptible hire `offer_type`, `bid_price`. An instance's `ref` is the provider's own id: an int on Vast, a string
elsewhere (the spend log keeps it as text: `s3_spend_events.instance_ref`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

# provisioning: hired, not yet running; running: up with an ssh route; preempted: an interruptible instance the market
# took back (stopped or exited, and we asked for it to keep running); gone: the provider no longer has it; failed: it
# stopped or went offline on its own (an on-demand box that left, the host's fault).
InstanceState = Literal["provisioning", "running", "preempted", "gone", "failed"]
STATES: tuple[str, ...] = ("provisioning", "running", "preempted", "gone", "failed")


@dataclass(frozen=True)
class InstanceStatus:
    state: InstanceState
    reason: str = ""
    ssh: tuple[str, int] | None = None  # host and port, once running
    raw: dict = field(default_factory=dict, compare=False)  # the provider's own record, for its adapter's callers


class ProviderError(RuntimeError):
    """A provider refused a call, or could not be reached."""


class ProviderGone(ProviderError):
    """The provider says the instance is not there."""


@runtime_checkable
class GpuProvider(Protocol):
    """What the charter needs of a provider. `name` is what S5's `providers` term and the spend log call it."""

    name: str

    def search(self, gpu: str, terms: dict, limit: int = 20, avoid=frozenset(), num_gpus: int = 1) -> list[dict]:
        """Offers of one GPU class that keep the host terms, cheapest first, never one `avoid` names."""

    def hire(self, offer_id, image: str, disk_gb: int, label: str, onstart: str = "", price: float | None = None):
        """Hire an offer, labelled; returns the instance's ref. An unanswered hire that may have made an instance looks for
        what carries `label` and releases it before raising."""

    def show(self, ref) -> dict:
        """The provider's record of an instance. Raises when it is gone (`status` turns that into a state)."""

    def status(self, ref, offer_type: str = "on-demand") -> InstanceStatus:
        """The instance's state, normalised. A missing instance is `gone`, not an error."""

    def wait_running(self, ref, timeout: float = 900, every: float = 10, sleep=None, clock=None) -> dict:
        """Until it is running with an ssh route; raises when it cannot come up."""

    def attach_ssh(self, ref, public_key: str) -> None: ...

    def release(self, ref) -> None:
        """Destroy it. Idempotent: an instance already gone is a success."""

    def instances(self) -> list[dict]:
        """Every instance this account has, each with at least `id` and `label`."""

    def credit(self) -> float | None: ...

    def charges(self) -> list[dict]: ...


def status_of(inst: dict | None, offer_type: str = "on-demand") -> InstanceStatus:
    """Vast's record as a state. The words are Vast's (`actual_status`, `intended_status`); every other adapter maps its own
    to the same five states, and the watch, the audit and the preemption check read only these."""
    if not inst:
        return InstanceStatus("gone", "instance disappeared from the provider", raw=inst or {})
    actual = str(inst.get("actual_status") or "").strip().lower()
    intended = str(inst.get("intended_status") or "").strip().lower()
    host, port = inst.get("ssh_host"), inst.get("ssh_port")
    if actual == "running" and host and port and (intended in ("", "running") or offer_type != "bid"):
        return InstanceStatus("running", "", (str(host), int(port)), inst)
    if offer_type == "bid" and intended and intended != "running":
        return InstanceStatus("preempted", f"intended_status={intended}", None, inst)
    if actual in ("stopped", "exited", "offline"):
        return InstanceStatus("preempted" if offer_type == "bid" else "failed", f"actual_status={actual}", None, inst)
    if actual == "running":  # up, and no ssh route yet
        return InstanceStatus("provisioning", "running, no ssh route yet", None, inst)
    return InstanceStatus("provisioning", f"actual_status={actual or 'unknown'}", None, inst)


# ------------------------------------------------------------------ the registry

_FACTORIES: dict[str, Callable[[], GpuProvider]] = {}
_CLIENTS: dict[str, GpuProvider] = {}


def register(name: str, factory: Callable[[], GpuProvider]) -> None:
    """Make a provider available by name (S5's `providers` term). The factory is called once, on first use."""
    _FACTORIES[name] = factory
    _CLIENTS.pop(name, None)


def get(name: str) -> GpuProvider:
    if name not in _CLIENTS:
        if name not in _FACTORIES:
            raise ProviderError(f"no GPU provider {name!r} is registered (have: {', '.join(sorted(_FACTORIES)) or 'none'})")
        _CLIENTS[name] = _FACTORIES[name]()
    return _CLIENTS[name]


def names() -> list[str]:
    return sorted(_FACTORIES)


def order(terms: dict | None) -> list[str]:
    """The providers to quote, in order: S5's `providers` term (default: Vast only)."""
    raw = (terms or {}).get("providers")
    out = [str(x) for x in raw] if isinstance(raw, list | tuple) and raw else ["vast"]
    return list(dict.fromkeys(out))


def _vast() -> GpuProvider:
    from nothingup.viable.s1_operations.vast import Vast

    return Vast()


register("vast", _vast)
