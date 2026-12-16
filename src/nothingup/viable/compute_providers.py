"""Multi-provider GPU compute abstraction (`thorp/compute_providers.py`).

Decouples multi-GPU 50M/500M training from Vast.ai single-GPU SSH orchestration so Thorp can sail
identically on:
- **Vast.ai** (1x or 8x GPU marketplace via existing `nothingup.viable.s1_operations.vast`)
- **Azure ML / Azure NC/ND H100 VMs** (zero egress from Azure Blob Storage megashards!)
- **RunPod / Lambda / Prime Intellect** (reliable 8xH100 NVLink datacenter clusters for multi-day 500M runs)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ClusterSpec:
    gpu: str
    num_gpus: int = 1
    disk_gb: int = 200
    max_dph_per_gpu: float = 3.0
    region: str = ""
    image: str = "ghcr.io/demitonapp/thorp-box:latest"
    offer_type: str = "ondemand"  # or "bid": Vast.ai's interruptible market (`max_dph_per_gpu` then caps the bid)


@dataclass(frozen=True)
class Offer:
    provider: str
    offer_id: str
    gpu: str
    num_gpus: int
    dph_total: float
    region: str = ""
    reliability: float = 1.0
    offer_type: str = "ondemand"
    bid_price: float | None = None  # the bid to hire it with (`Vast.hire(..., price=)`), for an interruptible offer


class ComputeProvider(Protocol):
    name: str

    def search(self, spec: ClusterSpec, limit: int = 5) -> list[Offer]: ...
    def launch_command(self, spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str: ...


class VastProvider:
    name = "vast"

    def __init__(self, vast_client=None, terms: dict | None = None):
        self._vast = vast_client
        self._terms = terms

    def search(self, spec: ClusterSpec, limit: int = 5) -> list[Offer]:
        from nothingup.viable.s1_operations.vast import Vast
        from nothingup.viable.s5_policy import charter as s5

        t = dict(self._terms or s5.terms())
        t["disk_gb"] = max(int(t.get("disk_gb", 80)), spec.disk_gb)
        t["gpus"] = {**t.get("gpus", {}), spec.gpu: spec.max_dph_per_gpu}
        if spec.offer_type != "ondemand":
            t["offer_type"] = spec.offer_type
        client = self._vast or Vast()
        rows = client.search(spec.gpu, t, limit=limit, num_gpus=spec.num_gpus)
        return [
            Offer(
                provider=self.name,
                offer_id=str(r["offer_id"]),
                gpu=r["gpu"],
                num_gpus=spec.num_gpus,
                dph_total=float(r["dph"]),
                region=str(r.get("geolocation") or ""),
                reliability=float(r.get("reliability") or 0.0),
                offer_type=str(r.get("offer_type") or "ondemand"),
                bid_price=r.get("bid_price"),
            )
            for r in rows
        ]

    def launch_command(self, spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str:
        return torchrun_command(spec_path, num_gpus, object_store_uri=object_store_uri)


class AzureVMProvider:
    """Azure ND/NC-series GPU VM provider (same-region $0 egress with Azure Blob Storage!)."""

    name = "azure"

    SKU_MAP = {
        ("H100 SXM", 8): ("Standard_ND96isr_H100_v5", 98.32),
        ("H100 PCIE", 1): ("Standard_NC40ads_H100_v5", 6.98),
        ("H100 PCIE", 2): ("Standard_NC80adis_H100_v5", 13.96),
        ("A100", 8): ("Standard_ND96amsr_A100_v4", 32.77),
    }

    def __init__(self, region: str = "australiaeast"):
        self.region = region

    def search(self, spec: ClusterSpec, limit: int = 5) -> list[Offer]:
        hit = self.SKU_MAP.get((spec.gpu, spec.num_gpus))
        if not hit:
            return []
        sku, dph = hit
        if spec.offer_type != "ondemand" or dph > spec.max_dph_per_gpu * spec.num_gpus:  # no spot prices are listed here
            return []
        return [
            Offer(
                provider=self.name,
                offer_id=sku,
                gpu=spec.gpu,
                num_gpus=spec.num_gpus,
                dph_total=dph,
                region=spec.region or self.region,
                reliability=0.999,
            )
        ]

    def launch_command(self, spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str:
        return torchrun_command(spec_path, num_gpus, object_store_uri=object_store_uri)


class StaticSSHPoolProvider:
    """Australian data-centre SSH GPU pool (`fleet.au_dc_nodes`) executing over `s1_operations.box.Box`."""

    name = "au-dc"

    def __init__(self, nodes: list[Offer] | None = None):
        self._explicit_nodes = list(nodes) if nodes is not None else None

    def offers(self) -> list[Offer]:
        if self._explicit_nodes is not None:
            return list(self._explicit_nodes)
        from nothingup.viable.s1_operations import au_dc

        return [
            Offer(
                provider=self.name,
                offer_id=str(n["node_id"]),
                gpu=str(n["gpu_model"]),
                num_gpus=int(n["gpu_count"]),
                dph_total=float(n["dph_usd"]),
                region=f"{n['city']}, {n['state']}, {n['country']}",
                reliability=0.999,
                offer_type="ondemand",
            )
            for n in au_dc.online_nodes()
        ]

    def search(self, spec: ClusterSpec, limit: int = 5) -> list[Offer]:
        want_gpu = spec.gpu.strip().upper()
        matched = [
            o
            for o in self.offers()
            if (not want_gpu or o.gpu.upper() == want_gpu or want_gpu in o.gpu.upper())
            and o.num_gpus >= spec.num_gpus
            and (o.dph_total <= spec.max_dph_per_gpu * o.num_gpus or o.dph_total == 0.0)
        ]
        return sorted(matched, key=lambda o: o.dph_total)[:limit]

    def launch_command(self, spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str:
        return torchrun_command(spec_path, num_gpus, object_store_uri=object_store_uri)


class SlurmPoolProvider:
    """Australian data-centre Slurm scavenger pool (`fleet.au_dc_slurm_clusters`, Mode A push & Mode B bridge)."""

    name = "au-dc"

    def __init__(self, clusters: list[Offer] | None = None):
        self._explicit_clusters = list(clusters) if clusters is not None else None

    def offers(self) -> list[Offer]:
        if self._explicit_clusters is not None:
            return list(self._explicit_clusters)
        from nothingup.viable.s1_operations import slurm

        out: list[Offer] = []
        for c in slurm.online_clusters():
            # For Mode B bridges with a fresh heartbeat, prefer live `gpus_idle`; otherwise fall back to `gpu_count`.
            avail = int(c["gpus_idle"]) if (c["mode"] == "mode_b_bridge" and c.get("heartbeat_fresh") and int(c["gpus_idle"]) > 0) else int(c["gpu_count"])
            out.append(
                Offer(
                    provider=self.name,
                    offer_id=f"slurm:{c['cluster_id']}",
                    gpu=str(c["gpu_model"]),
                    num_gpus=max(1, avail),
                    dph_total=float(c["dph_usd"]),
                    region=f"{c['city']}, {c['state']}, {c['country']}",
                    reliability=0.995,
                    offer_type="preemptible",
                )
            )
        return out

    def search(self, spec: ClusterSpec, limit: int = 5) -> list[Offer]:
        want_gpu = spec.gpu.strip().upper()
        matched = [
            o
            for o in self.offers()
            if (not want_gpu or o.gpu.upper() == want_gpu or want_gpu in o.gpu.upper())
            and o.num_gpus >= spec.num_gpus
            and (o.dph_total <= spec.max_dph_per_gpu * spec.num_gpus or o.dph_total == 0.0)
        ]
        return sorted(matched, key=lambda o: o.dph_total)[:limit]

    def launch_command(self, spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str:
        return torchrun_command(spec_path, num_gpus, object_store_uri=object_store_uri)


class AustralianSovereignProvider:
    """GPU hosts whose cards, disks and network sit in Australia, for a job whose seeds, corpus or weights must not
    leave Australian jurisdiction (`residency: au-only`).

    Queries onboarded Australian datacentre Slurm scavenger clusters (`SlurmPoolProvider`) and SSH nodes
    (`StaticSSHPoolProvider` / `fleet.au_dc_nodes`) first, falling back to Azure `australiaeast` GPU VM quotes
    when needed. Vast.ai is never asked.
    """

    name = "au-dc"

    def __init__(
        self,
        nodes: list[Offer] | None = None,
        azure: AzureVMProvider | None = None,
        ssh_pool: StaticSSHPoolProvider | None = None,
        slurm_pool: SlurmPoolProvider | None = None,
    ):
        self._pool = ssh_pool or StaticSSHPoolProvider(nodes=nodes)
        self._slurm = slurm_pool or SlurmPoolProvider(clusters=[] if nodes is not None else None)
        self._azure = azure or AzureVMProvider(region="australiaeast")

    def search(self, spec: ClusterSpec, limit: int = 5) -> list[Offer]:
        own_ssh = self._pool.search(spec, limit=limit)
        own_slurm = self._slurm.search(spec, limit=limit)
        cloud = self._azure.search(spec, limit=limit) if self._azure.region == "australiaeast" else []
        return sorted(own_slurm + own_ssh + cloud, key=lambda o: o.dph_total)[:limit]

    def launch_command(self, spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str:
        return torchrun_command(spec_path, num_gpus, object_store_uri=object_store_uri)


def voyage_provider_name(residency: str | None = None, provider: str | None = None) -> str:
    """Resolve top-level `RunSpec` residency & provider (`'vast'`, `'au-dc'`, `'nci-gadi'`, or `'pawsey-setonix'`)."""
    res = (residency or "any").strip().lower()
    want = (provider or "auto").strip().lower()
    if want in ("nci-gadi", "pawsey-setonix"):
        if res not in ("any", "au-only"):
            raise ValueError(f"unknown residency {residency!r}; choose any or au-only")
        return want
    return teaching_provider_name(res, provider)


def teaching_provider_name(residency: str = "any", provider: str | None = None) -> str:
    """Which provider a teaching job hires from: 'vast' unless it must stay in Australia or names another.

    au-only goes to the Australian provider whatever was asked ('auto' included); a job that names Vast while it must
    stay in Australia is refused (TeachSpec refuses it too, so this is the second lock on the same door).
    """
    want = (provider or "auto").strip().lower()
    if residency == "au-only":
        if want == "vast":
            raise ValueError("a teaching job that must stay in Australia cannot hire on Vast.ai")
        if want in ("nci-gadi", "pawsey-setonix"):
            return want
        return "au-dc"
    if residency != "any":
        raise ValueError(f"unknown residency {residency!r}; choose any or au-only")
    return {
        "auto": "vast",
        "vast": "vast",
        "au-dc": "au-dc",
        "azure-au": "au-dc",
        "nci-gadi": "nci-gadi",
        "pawsey-setonix": "pawsey-setonix",
    }.get(want) or _unknown(want)


def _unknown(name: str) -> str:
    raise ValueError(f"unknown teaching provider {name!r} (auto, vast, au-dc, azure-au, nci-gadi, pawsey-setonix)")


def torchrun_command(spec_path: str, num_gpus: int, *, object_store_uri: str = "") -> str:
    """The launch command every provider shares: the environment a chartered voyage runs under, then `box.train_command`
    (the one `Box.launch` runs). Until 16 December this built `uv run --project backend ... thorp run`, which no box runs."""
    from nothingup.viable.s1_operations.box import train_command

    env = ["NOTHINGUP_COORDINATOR=1", "NOTHINGUP_BACKEND=torch", "NOTHINGUP_SHIP_LOG=1"]
    if int(num_gpus) <= 1:
        env.append("NOTHINGUP_DEVICE=cuda")  # several cards: each rank binds to cuda:LOCAL_RANK itself
    uri = object_store_uri or os.environ.get("NOTHINGUP_OBJECT_STORE", "")
    if uri:
        env.append(f"NOTHINGUP_OBJECT_STORE={uri}")
    return " ".join(env) + " " + train_command(spec_path, num_gpus)


def get_provider(name: str, **kwargs) -> ComputeProvider:
    if name == "vast":
        return VastProvider(**kwargs)
    if name == "azure":
        return AzureVMProvider(**kwargs)
    if name == "au-dc":
        return AustralianSovereignProvider(**kwargs)
    if name == "au-slurm":
        return SlurmPoolProvider(**kwargs)
    raise ValueError(f"unknown compute provider {name!r} (available: vast, azure, au-dc, au-slurm)")
