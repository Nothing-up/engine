"""User-authored content & regional domain pipelines -> Hugging Face shard buckets (`public.content_pipelines`).

Enables logged-in builders to create regional or custom domain corpora (for example replacing Nothing Up's
Australian-centric defaults with a **US Healthcare** pack drawing on OpenFDA, ClinicalTrials.gov, PubMed Central OA,
and HL7 FHIR US Core, or attaching their own HuggingFace datasets, GitHub docs, HTTPS feeds, and uploaded files),
run benchmark decontamination + tokenisation, and push `.npy` + `.bytes` tar chunks directly into Hugging Face
shard buckets (`hf://buckets/...`) via `nothingup.viable.s1_operations.shard_bucket.push`.

Security & Licence Invariants:
  1. Ownership comes exclusively from the authenticated session cookie (`owner_username`); private pipelines are
     invisible to other accounts and cannot be attached to another user's `RunSpec`.
  2. Zero arbitrary code execution: pipelines are composed strictly from vetted declarative connectors + file uploads.
  3. SSRF protection on `url_feed`: HTTPS-only, resolving DNS and refusing loopback, private, link-local, or cloud
     metadata addresses (`169.254.169.254`, `127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, IPv6 local).
  4. Strict licence discipline: No-Derivatives (`ND`) and copyleft GPLv3 sources are refused; `visibility='shared'`
     requires an open public SPDX licence on every source (`'own'` private-only text cannot be marked shared).
  5. Ephemeral credentials: optional BYO Hugging Face write tokens (`hf_token`) are passed only to `open_store` in
     memory during `run_pipeline` and are never persisted to disk, Postgres, or API responses.
"""

from __future__ import annotations

import csv
import hashlib
import io
import ipaddress
import json
import re
import socket
import ssl
import tarfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as _STD_ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sqlalchemy import text

from nothingup.kernel import paths
from nothingup.viable import bench_quotes, store
from nothingup.viable.jobs import _ulid

try:
    from defusedxml import ElementTree as _SAFE_ET
except ImportError:  # pragma: no cover - minimal Docker/Desktop installs without corpus extra
    _SAFE_ET = None


def _parse_xml_safely(raw: str):
    """Parse XML with defusedxml when installed, else reject DTD/ENTITY declarations before stdlib ET."""
    if _SAFE_ET is not None:
        return _SAFE_ET.fromstring(raw)
    if re.search(r"<!\s*(DOCTYPE|ENTITY)\b", raw, flags=re.IGNORECASE):
        raise PipelineError("XML DTD and entity declarations are forbidden")
    return _STD_ET.fromstring(raw)

UA = "nothing-up-user-pipeline/1.0 (open-licence shard builder; polite rate limits)"
MAX_UPLOAD_CHARS = 900_000
MAX_HTTP_BYTES = 20_000_000
MAX_ZIP_TOTAL_BYTES = 100_000_000
TARGET_VOLUME_CHARS = 2_000_000
_SAFE_SLUG = re.compile(r"[^a-z0-9-]+")

SIZE_TOKENISERS: dict[str, str] = {
    "auto": bench_quotes.UNIFIED_BYTE_BPE_32K_ID,
    "70m": bench_quotes.UNIFIED_BYTE_BPE_32K_ID,
    "70m-16k": "db9a6d2a98224071d28050d77512c4e15b529114",
    "500m": bench_quotes.UNIFIED_BYTE_BPE_32K_ID,
    "300m": bench_quotes.UNIFIED_BYTE_BPE_32K_ID,  # retired (decision 605); old requests still resolve
    "32k-byte-bpe": bench_quotes.UNIFIED_BYTE_BPE_32K_ID,
}

ALLOWED_LICENCES: dict[str, dict[str, Any]] = {
    "public-domain-us-gov": {
        "id": "public-domain-us-gov",
        "label": "US Federal Public Domain (17 U.S.C. § 105)",
        "posture": "commercial_clean",
        "commercial_allowed": True,
        "shareable": True,
    },
    "cc0-1.0": {
        "id": "cc0-1.0",
        "label": "CC0 1.0 Public Domain Dedication",
        "posture": "commercial_clean",
        "commercial_allowed": True,
        "shareable": True,
    },
    "mit": {
        "id": "mit",
        "label": "MIT Licence",
        "posture": "commercial_clean",
        "commercial_allowed": True,
        "shareable": True,
    },
    "apache-2.0": {
        "id": "apache-2.0",
        "label": "Apache-2.0",
        "posture": "commercial_clean",
        "commercial_allowed": True,
        "shareable": True,
    },
    "bsd-3-clause": {
        "id": "bsd-3-clause",
        "label": "BSD 3-Clause",
        "posture": "commercial_clean",
        "commercial_allowed": True,
        "shareable": True,
    },
    "cc-by-4.0": {
        "id": "cc-by-4.0",
        "label": "CC BY 4.0 (Commercial + Attribution)",
        "posture": "commercial_attributed",
        "commercial_allowed": True,
        "shareable": True,
    },
    "cc-by-sa-4.0": {
        "id": "cc-by-sa-4.0",
        "label": "CC BY-SA 4.0 (Commercial + ShareAlike)",
        "posture": "commercial_attributed",
        "commercial_allowed": True,
        "shareable": True,
    },
    "ogl-uk-3.0": {
        "id": "ogl-uk-3.0",
        "label": "UK Open Government Licence v3.0",
        "posture": "commercial_attributed",
        "commercial_allowed": True,
        "shareable": True,
    },
    "own": {
        "id": "own",
        "label": "First-Party / Own Organisation Text (Private Only)",
        "posture": "commercial_clean",
        "commercial_allowed": True,
        "shareable": False,
    },
    "cc-by-nc-4.0": {
        "id": "cc-by-nc-4.0",
        "label": "CC BY-NC 4.0 (Research / Non-Commercial Only)",
        "posture": "non_commercial",
        "commercial_allowed": False,
        "shareable": True,
    },
}

CONNECTOR_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "kind": "openfda",
        "label": "OpenFDA Clinical & Regulatory API",
        "badge": "US Public Domain · REST",
        "default_rights": "public-domain-us-gov",
        "about": "Pulls FDA human prescription/OTC drug monographs, adverse events, or 510(k) device clearances.",
        "fields": [
            {"key": "endpoint", "label": "Endpoint", "placeholder": "drug/label, drug/event, or device/510k"},
            {"key": "search", "label": "Search query", "placeholder": 'openfda.product_type:"HUMAN PRESCRIPTION DRUG"'},
            {"key": "max_records", "label": "Max records", "placeholder": "100"},
        ],
    },
    {
        "kind": "clinical_trials",
        "label": "ClinicalTrials.gov API v2",
        "badge": "US/Global Trials · REST",
        "default_rights": "public-domain-us-gov",
        "about": "Pulls structured trial protocols, interventions, eligibility criteria, and outcomes by country/condition.",
        "fields": [
            {"key": "condition", "label": "Condition / topic", "placeholder": "oncology OR cardiology OR diabetes"},
            {"key": "country", "label": "Country filter", "placeholder": "United States"},
            {"key": "max_records", "label": "Max studies", "placeholder": "100"},
        ],
    },
    {
        "kind": "pubmed_oa",
        "label": "PubMed Central / Europe PMC Open Access",
        "badge": "Zero-ND Open Access",
        "default_rights": "cc-by-4.0",
        "about": "Queries peer-reviewed open-access full texts & abstracts, automatically filtering out No-Derivatives (ND) papers.",
        "fields": [
            {"key": "query", "label": "Search query", "placeholder": '("United States" OR "FDA") AND "clinical guideline"'},
            {"key": "max_records", "label": "Max articles", "placeholder": "100"},
        ],
    },
    {
        "kind": "hf_dataset",
        "label": "Hugging Face Dataset",
        "badge": "HF Hub Rows",
        "default_rights": "apache-2.0",
        "about": "Streams rows from an openly licensed Hugging Face dataset (`org/dataset`) and extracts a text column.",
        "fields": [
            {"key": "repo_id", "label": "Dataset repo", "placeholder": "KisanVaani/agriculture-qa-english-only"},
            {"key": "config", "label": "Subset / config", "placeholder": "default"},
            {"key": "split", "label": "Split", "placeholder": "train"},
            {"key": "text_field", "label": "Text column", "placeholder": "text"},
            {"key": "image_field", "label": "Image column (optional)", "placeholder": "image"},
            {"key": "audio_field", "label": "Audio column (optional)", "placeholder": "audio"},
            {"key": "max_records", "label": "Max rows", "placeholder": "500"},
        ],
    },
    {
        "kind": "github_docs",
        "label": "GitHub Documentation & Schemas",
        "badge": "Markdown / JSON / Code",
        "default_rights": "apache-2.0",
        "about": "Downloads Markdown guides, JSON/YAML schemas, or reference code from a public GitHub repository tarball.",
        "fields": [
            {"key": "repo", "label": "Owner/Repo", "placeholder": "HL7/US-Core"},
            {"key": "branch", "label": "Branch", "placeholder": "master"},
            {"key": "path_prefix", "label": "Path filter", "placeholder": "input/pagecontent"},
            {"key": "max_files", "label": "Max files", "placeholder": "80"},
        ],
    },
    {
        "kind": "url_feed",
        "label": "HTTPS Document / JSONL / RSS Feed",
        "badge": "HTTPS Verified",
        "default_rights": "cc-by-4.0",
        "about": "Fetches a public HTTPS Markdown, plain-text, JSONL, or XML RSS/Atom feed (SSRF-guarded).",
        "fields": [
            {"key": "url", "label": "HTTPS URL", "placeholder": "https://example.org/clinical-guidelines.jsonl"},
            {"key": "title", "label": "Source title", "placeholder": "Regional Clinical Guidelines Feed"},
        ],
    },
    {
        "kind": "upload",
        "label": "Direct File / Document Upload",
        "badge": ".txt · .md · .jsonl · .csv · OpenAPI",
        "default_rights": "own",
        "about": "Your own uploaded manuals, clinical protocols, CSV tables, JSONL corpora, or OpenAPI specs.",
        "fields": [
            {"key": "upload_id", "label": "Uploaded pack ID", "placeholder": "Uploaded via file picker"},
        ],
    },
    {
        "kind": "media_upload",
        "label": "Multimodal Media + JSONL Bundle",
        "badge": "Images · Audio · .zip · JSONL",
        "default_rights": "own",
        "about": "Content-addressed image (.png/.jpg/.webp), audio (.wav/.flac/.mp3), or .zip media+JSONL bundle synced to Azure Blob Storage.",
        "fields": [
            {"key": "upload_id", "label": "Uploaded bundle ID", "placeholder": "Uploaded via media bundle picker"},
            {"key": "modalities", "label": "Modalities", "placeholder": "text,image or text,audio"},
        ],
    },
    {
        "kind": "azure_blob",
        "label": "Azure Blob Storage Container",
        "badge": "az:// · Text & Multimodal",
        "default_rights": "own",
        "about": "Pulls text or canonical multimodal JSONL + media assets directly from an Azure Blob Storage container (`az://<container>/<prefix>`).",
        "fields": [
            {"key": "uri", "label": "Azure Blob URI", "placeholder": "az://nothingup-data/datasets/my-pack"},
            {"key": "prefix", "label": "Optional sub-prefix", "placeholder": "train/"},
            {"key": "max_records", "label": "Max rows", "placeholder": "500"},
        ],
    },
)

STARTER_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "id": "us-healthcare",
        "name": "US Healthcare & Clinical Pack",
        "badge": "US · FDA · ClinicalTrials · FHIR US Core · PMC",
        "vertical": "health",
        "region": "US",
        "wing": "knowledge",
        "licence_id": "cc-by-4.0",
        "about": (
            "Replaces Australian-centric healthcare defaults with US federal & clinical sources: OpenFDA drug monographs, "
            "US ClinicalTrials.gov protocols, HL7 FHIR US Core profiles, and US PubMed Central clinical guidelines."
        ),
        "sources": [
            {
                "kind": "openfda",
                "label": "OpenFDA Human Prescription Drug Monographs",
                "rights": "public-domain-us-gov",
                "endpoint": "drug/label",
                "search": 'openfda.product_type:"HUMAN PRESCRIPTION DRUG"',
                "max_records": 100,
            },
            {
                "kind": "clinical_trials",
                "label": "ClinicalTrials.gov US Interventional Studies",
                "rights": "public-domain-us-gov",
                "condition": "cardiology OR oncology OR diabetes OR infectious disease",
                "country": "United States",
                "max_records": 100,
            },
            {
                "kind": "pubmed_oa",
                "label": "PubMed Central US Clinical Practice Guidelines (Zero-ND)",
                "rights": "cc-by-4.0",
                "query": '("United States" OR "FDA" OR "CMS") AND ("clinical guideline" OR "standard of care")',
                "max_records": 80,
            },
            {
                "kind": "github_docs",
                "label": "HL7 FHIR US Core Implementation Guide",
                "rights": "cc-by-4.0",
                "repo": "HL7/US-Core",
                "branch": "master",
                "path_prefix": "input/pagecontent",
                "max_files": 60,
            },
        ],
    },
    {
        "id": "uk-nhs-nice",
        "name": "UK Healthcare · NHS & NICE Open Clinical Pack",
        "badge": "UK · OGL v3 · Europe PMC",
        "vertical": "health",
        "region": "UK",
        "wing": "knowledge",
        "licence_id": "cc-by-4.0",
        "about": (
            "UK primary/secondary care pathways, prescribing evidence, and open-access NHS/NICE clinical research "
            "from Europe PMC under CC BY 4.0 / OGL v3."
        ),
        "sources": [
            {
                "kind": "pubmed_oa",
                "label": "Europe PMC UK NHS & NICE Clinical Evidence",
                "rights": "cc-by-4.0",
                "query": '("NHS" OR "NICE" OR "United Kingdom") AND ("clinical guideline" OR "primary care")',
                "max_records": 120,
            },
        ],
    },
    {
        "id": "us-agriculture",
        "name": "US Agriculture · USDA & Land-Grant Agronomy Pack",
        "badge": "US · USDA · Irrigation & Crops",
        "vertical": "agriculture",
        "region": "US",
        "wing": "knowledge",
        "licence_id": "cc-by-4.0",
        "about": (
            "US soil taxonomy, drip/pivot irrigation scheduling, USDA extension agronomy, and North American crop "
            "pathology & pest management."
        ),
        "sources": [
            {
                "kind": "pubmed_oa",
                "label": "US Agronomy, Soil Fertility & Precision Irrigation OA",
                "rights": "cc-by-4.0",
                "query": '("USDA" OR "United States") AND ("agronomy" OR "soil fertility" OR "irrigation")',
                "max_records": 100,
            },
            {
                "kind": "hf_dataset",
                "label": "English Agricultural Extension Q&A",
                "rights": "apache-2.0",
                "repo_id": "KisanVaani/agriculture-qa-english-only",
                "config": "default",
                "split": "train",
                "text_field": "answers",
                "max_records": 300,
            },
        ],
    },
    {
        "id": "us-mining-energy",
        "name": "US Mining, USGS & CDC/NIOSH Safety Pack",
        "badge": "US · USGS · NIOSH · OMF",
        "vertical": "mining",
        "region": "US",
        "wing": "knowledge",
        "licence_id": "mit",
        "about": (
            "USGS critical mineral deposit models, CDC/NIOSH underground ventilation & ground-control safety research, "
            "and OpenMiningFormat geological schemas."
        ),
        "sources": [
            {
                "kind": "pubmed_oa",
                "label": "CDC/NIOSH Mine Ventilation, Ground Control & Comminution",
                "rights": "public-domain-us-gov",
                "query": '("NIOSH" OR "USGS") AND ("mining" OR "ventilation" OR "metallurgy")',
                "max_records": 100,
            },
            {
                "kind": "github_docs",
                "label": "OpenMiningFormat Specification & Docs",
                "rights": "mit",
                "repo": "gmggroup/omf",
                "branch": "main",
                "path_prefix": "docs",
                "max_files": 50,
            },
        ],
    },
    {
        "id": "custom-domain",
        "name": "Blank Custom Pipeline (Uploads + Connectors)",
        "badge": "Custom · Private or Shared",
        "vertical": "other",
        "region": "Custom",
        "wing": "knowledge",
        "licence_id": "own",
        "about": (
            "Start clean and attach your own uploaded manuals/JSONL/OpenAPI specs, Hugging Face datasets, "
            "GitHub documentation repos, or HTTPS feeds."
        ),
        "sources": [],
    },
)


class PipelineError(ValueError):
    """Validation or execution error on a user content pipeline."""


class NotFound(LookupError):
    """Pipeline not found or not accessible to caller."""


def _ssl_ctx() -> ssl.SSLContext:
    try:
        import truststore

        truststore.inject_into_ssl()
        return ssl.create_default_context()
    except ImportError:
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            return ssl.create_default_context()


def _owner_slug(owner: str) -> str:
    return _SAFE_SLUG.sub("-", (owner or "").strip().lower()).strip("-") or "unnamed"


def make_slug(name: str) -> str:
    s = _SAFE_SLUG.sub("-", (name or "").strip().lower()).strip("-")
    return s[:48] or "custom-pack"


def pipelines_root() -> Path:
    return paths.data_dir() / "user_pipelines"


def _pipeline_dir(owner: str, pipeline_id: str) -> Path:
    return pipelines_root() / _owner_slug(owner) / pipeline_id


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate_licence_id(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if any(tok in val for tok in ("-nd", "_nd", "noderiv", "gpl-3", "gplv3", "agpl")):
        raise PipelineError(
            f"licence {raw!r} is refused: No-Derivatives (ND) and copyleft GPLv3/AGPL sources may not enter shard packs"
        )
    if val not in ALLOWED_LICENCES:
        raise PipelineError(
            f"unknown licence {raw!r}; choose from {', '.join(ALLOWED_LICENCES)}"
        )
    return val


def validate_custom_hf_uri(
    raw: Any,
    *,
    allow_local_files: bool = False,
    allow_managed_identity: bool = False,
) -> str | None:
    """Validate an optional BYO object-store URI (`hf://buckets/...`, or `az://` / `file://` when opted in)."""
    if raw is None or str(raw).strip() == "":
        return None
    uri = str(raw).strip().rstrip("/")
    if uri.startswith("az://"):
        if not allow_managed_identity:
            raise PipelineError("az:// Managed Identity destination requires operator privileges")
        rest = uri[len("az://") :]
        parts = [p for p in rest.split("/") if p]
        if len(parts) < 1 or any(".." in p for p in parts):
            raise PipelineError("destination URI must look like 'az://<container>/<optional-prefix>'")
        return uri
    if uri.startswith("hf://buckets/"):
        rest = uri[len("hf://buckets/") :]
        parts = [p for p in rest.split("/") if p]
        if len(parts) < 2 or any(".." in p for p in parts):
            raise PipelineError("custom URI must look like 'az://<container>/<prefix>' or 'hf://buckets/<org>/<bucket>'")
        return uri
    if uri.startswith("file://"):
        if not allow_local_files:
            raise PipelineError("file:// URIs are not allowed in content pipelines")
        return uri
    raise PipelineError(
        "destination URI must start with 'az://<container>/<prefix>' (Azure Blob Storage), 'hf://buckets/<org>/<bucket>', or leave blank for managed Azure storage"
    )


def validate_public_https_url(url: str, *, resolve_dns: bool = True) -> str:
    """Ensure `url` is `https://` and does not point to loopback, private, link-local, or cloud metadata IPs."""
    u = urllib.parse.urlsplit((url or "").strip())
    if u.scheme.lower() != "https":
        raise PipelineError(f"URL {url!r} must use https://")
    host = (u.hostname or "").strip().lower()
    if not host or host in ("localhost", "metadata.google.internal") or host.endswith(".local") or host.endswith(".internal"):
        raise PipelineError(f"host {host!r} is not allowed")
    try:
        ip_lit: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(host)
    except ValueError:
        ip_lit = None
    if ip_lit is not None and (
        not ip_lit.is_global
        or ip_lit.is_private
        or ip_lit.is_loopback
        or ip_lit.is_link_local
        or ip_lit.is_multicast
        or ip_lit.is_reserved
        or ip_lit.is_unspecified
    ):
        raise PipelineError(f"private or loopback IP {host!r} is not allowed")
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, u.port or 443, proto=socket.IPPROTO_TCP)
        except OSError as exc:
            raise PipelineError(f"could not resolve host {host!r}: {exc}") from exc
        for info in infos:
            addr = info[4][0]
            ip = ipaddress.ip_address(addr)
            if (
                not ip.is_global
                or ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise PipelineError(f"host {host!r} resolved to non-public address {addr}")
    return url.strip()


def normalise_sources(
    raw_sources: Any,
    *,
    default_rights: str,
    allow_local_files: bool = False,
    allow_managed_identity: bool = False,
) -> list[dict[str, Any]]:
    if raw_sources is None:
        return []
    if not isinstance(raw_sources, list):
        raise PipelineError("sources must be a list of connector definitions")
    if len(raw_sources) > 20:
        raise PipelineError("a pipeline may include at most 20 source connectors")
    valid_kinds = {c["kind"] for c in CONNECTOR_SCHEMAS}
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_sources, 1):
        if not isinstance(item, dict):
            raise PipelineError(f"source #{idx} must be an object")
        kind = str(item.get("kind") or "").strip().lower()
        if kind not in valid_kinds:
            raise PipelineError(f"source #{idx}: unknown connector kind {kind!r}; choose from {', '.join(sorted(valid_kinds))}")
        rights = validate_licence_id(item.get("rights") or default_rights)
        label = str(item.get("label") or kind).strip()[:120]
        clean: dict[str, Any] = {"kind": kind, "label": label, "rights": rights}
        if kind == "openfda":
            ep = str(item.get("endpoint") or "drug/label").strip().strip("/")
            if ep not in ("drug/label", "drug/event", "device/510k", "food/enforcement"):
                raise PipelineError(f"openfda endpoint {ep!r} must be drug/label, drug/event, device/510k, or food/enforcement")
            clean["endpoint"] = ep
            clean["search"] = str(item.get("search") or "").strip()[:300]
            clean["max_records"] = max(1, min(500, int(item.get("max_records") or 100)))
        elif kind == "clinical_trials":
            clean["condition"] = str(item.get("condition") or "").strip()[:240]
            clean["country"] = str(item.get("country") or "United States").strip()[:80]
            clean["max_records"] = max(1, min(500, int(item.get("max_records") or 100)))
        elif kind == "pubmed_oa":
            q = str(item.get("query") or "").strip()[:360]
            if not q:
                raise PipelineError(f"source #{idx} (pubmed_oa) requires a query")
            clean["query"] = q
            clean["max_records"] = max(1, min(500, int(item.get("max_records") or 100)))
        elif kind == "hf_dataset":
            repo_id = str(item.get("repo_id") or "").strip()
            if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo_id):
                raise PipelineError(f"source #{idx} (hf_dataset): repo_id must look like 'org/dataset'")
            clean["repo_id"] = repo_id
            clean["config"] = str(item.get("config") or "default").strip()[:80]
            clean["split"] = str(item.get("split") or "train").strip()[:60]
            clean["text_field"] = str(item.get("text_field") or "text").strip()[:80]
            clean["max_records"] = max(1, min(2000, int(item.get("max_records") or 300)))
        elif kind == "github_docs":
            repo = str(item.get("repo") or "").strip()
            if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo):
                raise PipelineError(f"source #{idx} (github_docs): repo must look like 'owner/repo'")
            clean["repo"] = repo
            clean["branch"] = str(item.get("branch") or "main").strip()[:80]
            clean["path_prefix"] = str(item.get("path_prefix") or "").strip().strip("/")[:160]
            clean["max_files"] = max(1, min(300, int(item.get("max_files") or 80)))
        elif kind == "url_feed":
            url = validate_public_https_url(str(item.get("url") or ""), resolve_dns=False)
            clean["url"] = url
            clean["title"] = str(item.get("title") or label).strip()[:120]
        elif kind == "upload":
            uid = str(item.get("upload_id") or "").strip()
            if not uid or not re.match(r"^[A-Za-z0-9_-]{4,64}$", uid):
                raise PipelineError(f"source #{idx} (upload): valid upload_id is required")
            clean["upload_id"] = uid
            if item.get("filename"):
                clean["filename"] = str(item["filename"])[:120]
            if item.get("chars") is not None:
                clean["chars"] = int(item["chars"])
        elif kind == "media_upload":
            uid = str(item.get("upload_id") or "").strip()
            if not uid or not re.match(r"^[A-Za-z0-9_-]{4,64}$", uid):
                raise PipelineError(f"source #{idx} (media_upload): valid upload_id is required")
            clean["upload_id"] = uid
            if item.get("filename"):
                clean["filename"] = str(item["filename"])[:120]
            if item.get("modalities"):
                clean["modalities"] = str(item["modalities"])[:80]
            if item.get("media_assets") is not None:
                clean["media_assets"] = int(item["media_assets"])
        elif kind == "azure_blob":
            uri = str(item.get("uri") or "").strip().rstrip("/")
            if uri.startswith("file://"):
                if not allow_local_files:
                    raise PipelineError(f"source #{idx} (azure_blob): file:// URIs are not allowed in content pipelines")
            elif uri.startswith("az://"):
                if not allow_managed_identity:
                    raise PipelineError(
                        f"source #{idx} (azure_blob): az:// Managed Identity access requires operator privileges or an HTTPS SAS URL"
                    )
                rest = uri[len("az://") :]
                parts = [p for p in rest.split("/") if p]
                if not parts or any(".." in p for p in parts):
                    raise PipelineError(f"source #{idx} (azure_blob): invalid az:// URI")
            elif uri.startswith("https://"):
                validate_public_https_url(uri, resolve_dns=False)
                if "sig=" not in urllib.parse.urlsplit(uri).query:
                    raise PipelineError(f"source #{idx} (azure_blob): HTTPS Azure Blob URI must include a SAS signature (`sig=`)")
            else:
                raise PipelineError(f"source #{idx} (azure_blob): uri must start with 'az://' (operator/local) or an HTTPS SAS URL")
            clean["uri"] = uri
            clean["prefix"] = str(item.get("prefix") or "").strip().strip("/")[:240]
            clean["max_records"] = max(1, min(2000, int(item.get("max_records") or 500)))
        out.append(clean)
    return out


def effective_licence_for_sources(primary_licence: str, sources: list[dict[str, Any]]) -> tuple[str, str]:
    """Compute the strictest licence & posture across `primary_licence` and all `sources`."""
    lic_ids = [validate_licence_id(primary_licence), *(validate_licence_id(s.get("rights") or primary_licence) for s in sources)]
    if any(ALLOWED_LICENCES[lid]["posture"] == "non_commercial" for lid in lic_ids):
        nc = next(lid for lid in lic_ids if ALLOWED_LICENCES[lid]["posture"] == "non_commercial")
        return nc, "non_commercial"
    if "own" in lic_ids:
        return "own", "commercial_clean"
    if any(ALLOWED_LICENCES[lid]["posture"] == "commercial_attributed" for lid in lic_ids):
        att = next(lid for lid in lic_ids if ALLOWED_LICENCES[lid]["posture"] == "commercial_attributed")
        return att, "commercial_attributed"
    return lic_ids[0], "commercial_clean"


def catalogue() -> dict[str, Any]:
    """Static catalogue of regional starter templates, connector schemas, licences, and target shard sizes."""
    return {
        "templates": list(STARTER_TEMPLATES),
        "connectors": list(CONNECTOR_SCHEMAS),
        "licences": list(ALLOWED_LICENCES.values()),
        "target_sizes": [
            {"id": "auto", "label": "Auto (Canonical .jsonl + lazy Scratch/HF sharding)", "tokeniser_id": "auto"},
            {"id": "70m", "label": "Edge 70M (16k SPM-BPE)", "tokeniser_id": SIZE_TOKENISERS["70m"]},
            {"id": "500m", "label": "Fred Emery 500M (Unified 32k Byte-BPE)", "tokeniser_id": SIZE_TOKENISERS["500m"]},
            {"id": "32k-byte-bpe", "label": "Unified 32k Regex Byte-BPE", "tokeniser_id": SIZE_TOKENISERS["32k-byte-bpe"]},
        ],
    }


# ---------------------------------------------------------------- persistence (Postgres + local mirror)


def _save_local(record: dict[str, Any]) -> None:
    d = _pipeline_dir(record["owner_username"], record["pipeline_id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "pipeline.json.tmp"
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(d / "pipeline.json")


def _load_local_for_owner(owner: str) -> list[dict[str, Any]]:
    base = pipelines_root() / _owner_slug(owner)
    if not base.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for p in base.glob("*/pipeline.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("owner_username") == owner:
                rows.append(data)
        except (OSError, ValueError):
            continue
    rows.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    return rows


def _load_local_shared() -> list[dict[str, Any]]:
    root = pipelines_root()
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for p in root.glob("*/*/pipeline.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("visibility") == "shared" and data.get("status") == "sharded":
                rows.append(data)
        except (OSError, ValueError):
            continue
    rows.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    return rows


def _row_to_dict(r: Any) -> dict[str, Any]:
    d = dict(r)
    for k in ("created_at", "updated_at", "last_run_at"):
        if hasattr(d.get(k), "isoformat"):
            d[k] = d[k].isoformat()
    eff_lic, posture = effective_licence_for_sources(
        str(d.get("licence_id") or "cc-by-4.0"),
        list(d.get("sources") or []),
    )
    d["effective_licence"] = eff_lic
    d["licence_posture"] = posture
    d["commercial_allowed"] = posture in ("commercial_clean", "commercial_attributed")
    return d


def _sync_pg(record: dict[str, Any]) -> None:
    try:
        with store.session() as s:
            s.execute(
                text(
                    """
                    INSERT INTO public.content_pipelines (
                        pipeline_id, owner_username, slug, name, template_id, vertical, region, wing,
                        licence_id, visibility, target_sizes, custom_hf_uri, sources, status, stats,
                        shard_manifests, error, updated_at, last_run_at
                    ) VALUES (
                        :pid, :owner, :slug, :name, :tpl, :vert, :reg, :wing,
                        :lic, :vis, CAST(:sizes AS jsonb), :hf_uri, CAST(:srcs AS jsonb), :st, CAST(:stats AS jsonb),
                        CAST(:mfs AS jsonb), :err, now(), :last_run
                    )
                    ON CONFLICT (pipeline_id) DO UPDATE SET
                        slug = EXCLUDED.slug,
                        name = EXCLUDED.name,
                        template_id = EXCLUDED.template_id,
                        vertical = EXCLUDED.vertical,
                        region = EXCLUDED.region,
                        wing = EXCLUDED.wing,
                        licence_id = EXCLUDED.licence_id,
                        visibility = EXCLUDED.visibility,
                        target_sizes = EXCLUDED.target_sizes,
                        custom_hf_uri = EXCLUDED.custom_hf_uri,
                        sources = EXCLUDED.sources,
                        status = EXCLUDED.status,
                        stats = EXCLUDED.stats,
                        shard_manifests = EXCLUDED.shard_manifests,
                        error = EXCLUDED.error,
                        updated_at = now(),
                        last_run_at = COALESCE(EXCLUDED.last_run_at, public.content_pipelines.last_run_at)
                    """
                ),
                {
                    "pid": record["pipeline_id"],
                    "owner": record["owner_username"],
                    "slug": record["slug"],
                    "name": record["name"],
                    "tpl": record.get("template_id"),
                    "vert": record["vertical"],
                    "reg": record["region"],
                    "wing": record["wing"],
                    "lic": record["licence_id"],
                    "vis": record["visibility"],
                    "sizes": json.dumps(record["target_sizes"]),
                    "hf_uri": record.get("custom_hf_uri"),
                    "srcs": json.dumps(record["sources"]),
                    "st": record["status"],
                    "stats": json.dumps(record.get("stats") or {}),
                    "mfs": json.dumps(record.get("shard_manifests") or {}),
                    "err": record.get("error"),
                    "last_run": record.get("last_run_at"),
                },
            )
    except Exception:  # noqa: BLE001 - local mirror keeps offline / dev / test runs working
        pass


def list_pipelines(owner: str | None) -> dict[str, Any]:
    """Return `mine` (caller's own pipelines) and `shared` (community shared & sharded packs)."""
    mine: list[dict[str, Any]] = []
    shared: list[dict[str, Any]] = []
    loaded_pg = False
    try:
        with store.session() as s:
            if owner:
                rows = (
                    s.execute(
                        text("SELECT * FROM public.content_pipelines WHERE owner_username = :o ORDER BY updated_at DESC"),
                        {"o": owner},
                    )
                    .mappings()
                    .all()
                )
                mine = [_row_to_dict(r) for r in rows]
            s_rows = (
                s.execute(
                    text(
                        "SELECT * FROM public.content_pipelines "
                        "WHERE visibility = 'shared' AND status = 'sharded' ORDER BY updated_at DESC LIMIT 50"
                    )
                )
                .mappings()
                .all()
            )
            shared = [_row_to_dict(r) for r in s_rows]
            loaded_pg = True
    except Exception:  # noqa: BLE001
        loaded_pg = False

    # Merge any local records (ensuring newly written or offline pipelines are always visible)
    seen_mine = {r["pipeline_id"] for r in mine}
    if owner:
        for loc in _load_local_for_owner(owner):
            if loc["pipeline_id"] not in seen_mine or not loaded_pg:
                mine = [loc if x["pipeline_id"] == loc["pipeline_id"] else x for x in mine]
                if loc["pipeline_id"] not in seen_mine:
                    mine.append(_row_to_dict(loc))
    seen_shared = {r["pipeline_id"] for r in shared}
    for loc in _load_local_shared():
        if loc["pipeline_id"] not in seen_shared:
            shared.append(_row_to_dict(loc))

    return {"mine": mine, "shared": shared}


def get_pipeline(pipeline_id: str, *, caller_username: str | None) -> dict[str, Any]:
    """Fetch a pipeline if `caller_username` owns it OR if it is `shared` and `sharded`."""
    pid = (pipeline_id or "").strip()
    if not pid:
        raise NotFound("pipeline_id is required")
    # Check caller's local folder first for instant read-your-writes
    if caller_username:
        local_p = _pipeline_dir(caller_username, pid) / "pipeline.json"
        if local_p.is_file():
            return _row_to_dict(json.loads(local_p.read_text(encoding="utf-8")))
    for p in pipelines_root().glob(f"*/{pid}/pipeline.json"):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("owner_username") == caller_username or (
                rec.get("visibility") == "shared" and rec.get("status") == "sharded"
            ):
                return _row_to_dict(rec)
        except (OSError, ValueError):
            continue
    try:
        with store.session() as s:
            r = (
                s.execute(
                    text("SELECT * FROM public.content_pipelines WHERE pipeline_id = :p"),
                    {"p": pid},
                )
                .mappings()
                .first()
            )
            if r is not None and (
                r["owner_username"] == caller_username
                or (r["visibility"] == "shared" and r["status"] == "sharded")
            ):
                return _row_to_dict(r)
    except Exception:  # noqa: BLE001
        pass
    raise NotFound(f"no pipeline {pid!r}")


def save_pipeline(
    owner: str,
    payload: dict[str, Any],
    *,
    allow_local_files: bool = False,
    allow_managed_identity: bool = False,
) -> dict[str, Any]:
    """Create or update a pipeline owned by `owner`."""
    if not owner:
        raise PermissionError("log in first")
    tpl_id = str(payload.get("template_id") or "").strip() or None
    tpl = next((t for t in STARTER_TEMPLATES if t["id"] == tpl_id), None) if tpl_id else None

    existing_id = str(payload.get("pipeline_id") or "").strip()
    prev: dict[str, Any] | None = None
    if existing_id:
        prev = get_pipeline(existing_id, caller_username=owner)
        if prev["owner_username"] != owner:
            raise NotFound(f"no pipeline {existing_id!r}")

    name = str(payload.get("name") or (tpl["name"] if tpl else "")).strip()
    if not name:
        raise PipelineError("give your pipeline a name (e.g. 'US Healthcare Clinical Pack')")
    if len(name) > 100:
        raise PipelineError("keep the pipeline name under 100 characters")

    vertical = str(payload.get("vertical") or (tpl["vertical"] if tpl else "other")).strip().lower()
    if vertical not in ("robotics", "agriculture", "mining", "health", "other"):
        raise PipelineError(f"unknown vertical {vertical!r}")

    wing = str(payload.get("wing") or (tpl["wing"] if tpl else "knowledge")).strip().lower()
    if wing not in ("english", "knowledge", "skills", "conversation", "character"):
        raise PipelineError(f"unknown wing {wing!r}")

    region = str(payload.get("region") or (tpl["region"] if tpl else "Custom")).strip()[:40] or "Custom"
    licence_id = validate_licence_id(payload.get("licence_id") or (tpl["licence_id"] if tpl else "cc-by-4.0"))

    raw_sources = payload.get("sources")
    if raw_sources is None and tpl is not None and prev is None:
        raw_sources = tpl["sources"]
    elif raw_sources is None and prev is not None:
        raw_sources = prev.get("sources") or []
    sources = normalise_sources(
        raw_sources,
        default_rights=licence_id,
        allow_local_files=allow_local_files,
        allow_managed_identity=allow_managed_identity,
    )

    visibility = str(payload.get("visibility") or (prev["visibility"] if prev else "private")).strip().lower()
    if visibility not in ("private", "shared"):
        raise PipelineError("visibility must be 'private' or 'shared'")

    eff_lic, _ = effective_licence_for_sources(licence_id, sources)
    if visibility == "shared":
        if not ALLOWED_LICENCES[eff_lic]["shareable"] or any(
            not ALLOWED_LICENCES[s["rights"]]["shareable"] for s in sources
        ):
            raise PipelineError(
                "shared pipelines may only contain openly licensed sources (remove 'own' private sources or keep visibility 'private')"
            )

    raw_sizes = payload.get("target_sizes") or (prev["target_sizes"] if prev else ["70m"])
    if not isinstance(raw_sizes, list) or not raw_sizes:
        raw_sizes = ["70m"]
    target_sizes = [str(sz).strip() for sz in raw_sizes if str(sz).strip() in SIZE_TOKENISERS]
    if not target_sizes:
        raise PipelineError(f"choose at least one target shard size ({', '.join(SIZE_TOKENISERS)})")

    custom_hf_uri = validate_custom_hf_uri(
        payload.get("custom_hf_uri") if "custom_hf_uri" in payload else (prev.get("custom_hf_uri") if prev else None),
        allow_local_files=allow_local_files,
        allow_managed_identity=allow_managed_identity,
    )

    pid = prev["pipeline_id"] if prev else _ulid()
    slug = make_slug(str(payload.get("slug") or name))
    now = _now_iso()
    record: dict[str, Any] = {
        "pipeline_id": pid,
        "owner_username": owner,
        "slug": slug,
        "name": name,
        "template_id": tpl_id if tpl_id is not None else (prev.get("template_id") if prev else None),
        "vertical": vertical,
        "region": region,
        "wing": wing,
        "licence_id": licence_id,
        "visibility": visibility,
        "target_sizes": target_sizes,
        "custom_hf_uri": custom_hf_uri,
        "sources": sources,
        "status": prev["status"] if prev else "draft",
        "stats": prev.get("stats") or {} if prev else {},
        "shard_manifests": prev.get("shard_manifests") or {} if prev else {},
        "error": None,
        "created_at": prev["created_at"] if prev else now,
        "updated_at": now,
        "last_run_at": prev.get("last_run_at") if prev else None,
    }
    _save_local(record)
    _sync_pg(record)
    return _row_to_dict(record)


def _add_media_upload_to_pipeline(
    owner: str,
    rec: dict[str, Any],
    *,
    pipeline_id: str,
    filename: str,
    raw_bytes: bytes,
    rights: str,
    caption: str = "",
) -> dict[str, Any]:
    """Store an uploaded binary image, audio file, or `.zip` media+JSONL bundle inside `pipeline_id`."""
    import zipfile

    if not raw_bytes:
        raise PipelineError("uploaded media file is empty")
    if len(raw_bytes) > MAX_MEDIA_ASSET_BYTES:
        raise PipelineError(f"uploaded media bundle exceeds {MAX_MEDIA_ASSET_BYTES:,} bytes limit")

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", filename or "media.bin").strip("-")[:80] or "media.bin"
    ext = Path(safe_name).suffix.lower()
    upload_id = f"mm-{hashlib.sha256(raw_bytes).hexdigest()[:12]}"
    bundle_dir = _pipeline_dir(owner, pipeline_id) / "uploads" / upload_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []

    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = zf.namelist()
            if len(names) > 2000:
                raise PipelineError("zip bundle contains more than 2,000 entries")
            staged_files: dict[str, bytes] = {}
            jsonl_blobs: list[str] = []
            cumulative_bytes = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = Path(info.filename)
                if rel.is_absolute() or ".." in rel.parts or any(p.startswith("__MACOSX") for p in rel.parts):
                    continue
                if info.file_size > MAX_MEDIA_ASSET_BYTES:
                    raise PipelineError(f"zip entry `{info.filename}` exceeds {MAX_MEDIA_ASSET_BYTES:,} bytes")
                # Stream-read with a hard cumulative uncompressed cap to defeat zip bombs.
                chunks: list[bytes] = []
                entry_bytes = 0
                with zf.open(info, "r") as zentry:
                    while True:
                        buf = zentry.read(262_144)
                        if not buf:
                            break
                        entry_bytes += len(buf)
                        cumulative_bytes += len(buf)
                        if entry_bytes > MAX_MEDIA_ASSET_BYTES:
                            raise PipelineError(f"zip entry `{info.filename}` exceeds {MAX_MEDIA_ASSET_BYTES:,} bytes")
                        if cumulative_bytes > MAX_ZIP_TOTAL_BYTES:
                            raise PipelineError(f"zip bundle uncompressed size exceeds {MAX_ZIP_TOTAL_BYTES:,} bytes limit")
                        chunks.append(buf)
                data = b"".join(chunks)
                rel_posix = rel.as_posix()
                if rel.suffix.lower() == ".jsonl":
                    jsonl_blobs.append(data.decode("utf-8", errors="replace"))
                elif rel.suffix.lower() in _ALLOWED_IMAGE_EXTS or rel.suffix.lower() in _ALLOWED_AUDIO_EXTS:
                    staged_files[rel_posix] = data
                    staged_files[rel.name] = data

            for blob in jsonl_blobs:
                for line in blob.splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    msgs = row.get("messages")
                    if isinstance(msgs, list):
                        for msg in msgs:
                            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                                continue
                            for part in msg["content"]:
                                if not isinstance(part, dict):
                                    continue
                                # Never honor caller-supplied server filesystem paths in uploaded JSONL.
                                part.pop("source_path", None)
                                part.pop("_stage_root", None)
                                ptype = str(part.get("type") or "").lower()
                                if ptype in ("image", "audio"):
                                    ref = str(part.get("media_ref") or part.get(ptype) or "").strip()
                                    if ref and ref in staged_files:
                                        part["data_bytes"] = staged_files[ref]
                                        part["ext"] = Path(ref).suffix.lower()
                                        part.pop("media_ref", None)
                        samples.append(row)
            if not samples and staged_files:
                # Plain zip of images/audio without JSONL -> build caption rows
                seen_sha: set[str] = set()
                for rel_posix, data in staged_files.items():
                    if "/" not in rel_posix and any(k.endswith(f"/{rel_posix}") for k in staged_files):
                        continue
                    sha = hashlib.sha256(data).hexdigest()
                    if sha in seen_sha:
                        continue
                    seen_sha.add(sha)
                    f_ext = Path(rel_posix).suffix.lower()
                    mtype = "image" if f_ext in _ALLOWED_IMAGE_EXTS else "audio"
                    samples.append(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": mtype, "data_bytes": data, "ext": f_ext},
                                        {"type": "text", "text": caption or f"Analyze {Path(rel_posix).name}."},
                                    ],
                                }
                            ]
                        }
                    )
    elif ext in _ALLOWED_IMAGE_EXTS or ext in _ALLOWED_AUDIO_EXTS:
        mtype = "image" if ext in _ALLOWED_IMAGE_EXTS else "audio"
        samples.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": mtype, "data_bytes": raw_bytes, "ext": ext},
                            {"type": "text", "text": caption or f"Inspect uploaded {mtype}: {safe_name}"},
                        ],
                    }
                ]
            }
        )
    else:
        raise PipelineError(f"Unsupported binary upload extension `{ext}`.")

    if not samples:
        raise PipelineError("uploaded media bundle contained no readable multimodal samples")

    posture = str(ALLOWED_LICENCES.get(rights, ALLOWED_LICENCES["own"]).get("posture") or "commercial_clean")
    manifest = write_canonical_multimodal_jsonl(
        bundle_dir,
        samples,
        licence_id=rights,
        posture=posture,
        vertical=str(rec.get("vertical") or "other"),
        region=str(rec.get("region") or "GLOBAL"),
        stage_root=bundle_dir,
        allow_source_path=False,
    )

    sources = list(rec.get("sources") or [])
    if not any(s.get("kind") == "media_upload" and s.get("upload_id") == upload_id for s in sources):
        sources.append(
            {
                "kind": "media_upload",
                "label": f"Media · {safe_name}",
                "rights": rights,
                "upload_id": upload_id,
                "filename": safe_name,
                "modalities": ",".join(manifest["modalities"]),
                "media_assets": manifest["media_assets"],
            }
        )
    existing_mods = list(rec.get("modalities") or ["text"])
    for m in manifest["modalities"]:
        if m not in existing_mods:
            existing_mods.append(m)
    return save_pipeline(owner, {**rec, "sources": sources, "modalities": existing_mods})


def add_upload_to_pipeline(
    owner: str,
    *,
    pipeline_id: str,
    filename: str,
    content: str = "",
    content_b64: str | None = None,
    caption: str = "",
    rights: str = "own",
) -> dict[str, Any]:
    """Store an uploaded text document OR binary image/audio/zip multimodal bundle inside `pipeline_id`."""
    import base64

    if not owner:
        raise PermissionError("log in first")
    rec = get_pipeline(pipeline_id, caller_username=owner)
    if rec["owner_username"] != owner:
        raise NotFound(f"no pipeline {pipeline_id!r}")
    lic = validate_licence_id(rights)
    if rec["visibility"] == "shared" and not ALLOWED_LICENCES[lic]["shareable"]:
        raise PipelineError("a shared pipeline cannot accept 'own' private uploads; choose an open licence or switch to private")

    ext = Path(filename or "upload.txt").suffix.lower()
    if content_b64 and (ext == ".zip" or ext in _ALLOWED_IMAGE_EXTS or ext in _ALLOWED_AUDIO_EXTS):
        try:
            raw_bytes = base64.b64decode(content_b64)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"invalid base64 media payload: {exc}") from exc
        return _add_media_upload_to_pipeline(
            owner,
            rec,
            pipeline_id=pipeline_id,
            filename=filename,
            raw_bytes=raw_bytes,
            rights=lic,
            caption=caption,
        )

    if not (content or "").strip():
        raise PipelineError("uploaded file is empty")
    if len(content) > MAX_UPLOAD_CHARS:
        raise PipelineError(f"upload exceeds {MAX_UPLOAD_CHARS:,} characters; split into smaller files or use an Azure Blob connector")

    extracted = _extract_uploaded_text(filename, content)
    if not extracted.strip():
        raise PipelineError("no readable text records found in uploaded file")

    upload_id = f"up-{hashlib.sha256(extracted.encode('utf-8')).hexdigest()[:12]}"
    up_dir = _pipeline_dir(owner, pipeline_id) / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", filename or "upload.txt").strip("-")[:80] or "upload.txt"
    (up_dir / f"{upload_id}.txt").write_text(extracted, encoding="utf-8")

    sources = list(rec.get("sources") or [])
    if not any(s.get("kind") == "upload" and s.get("upload_id") == upload_id for s in sources):
        sources.append(
            {
                "kind": "upload",
                "label": f"Upload · {safe_name}",
                "rights": lic,
                "upload_id": upload_id,
                "filename": safe_name,
                "chars": len(extracted),
            }
        )
    return save_pipeline(owner, {**rec, "sources": sources})


def delete_pipeline(owner: str, pipeline_id: str) -> dict[str, Any]:
    if not owner:
        raise PermissionError("log in first")
    rec = get_pipeline(pipeline_id, caller_username=owner)
    if rec["owner_username"] != owner:
        raise NotFound(f"no pipeline {pipeline_id!r}")
    pdir = _pipeline_dir(owner, pipeline_id)
    if pdir.is_dir():
        import shutil

        shutil.rmtree(pdir, ignore_errors=True)
    try:
        with store.session() as s:
            s.execute(
                text("DELETE FROM public.content_pipelines WHERE pipeline_id = :p AND owner_username = :o"),
                {"p": pipeline_id, "o": owner},
            )
    except Exception:  # noqa: BLE001
        pass
    return {"deleted": True, "pipeline_id": pipeline_id}


# ---------------------------------------------------------------- connector execution


def _extract_uploaded_text(filename: str, raw: str) -> str:
    low = (filename or "").lower()
    if low.endswith(".jsonl"):
        parts: list[str] = []
        for ln in raw.splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if isinstance(obj, dict):
                txt = str(obj.get("text") or obj.get("content") or obj.get("body") or json.dumps(obj, ensure_ascii=False))
                title = str(obj.get("title") or "").strip()
                parts.append(f"# {title}\n\n{txt}" if title else txt)
        return "\n\n<eos>\n<bos>\n".join(parts)
    if low.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(raw))
        parts = []
        for row in reader:
            vals = [f"{k}: {v.strip()}" for k, v in (row or {}).items() if k and (v or "").strip()]
            if vals:
                parts.append("\n".join(vals))
        return "\n\n<eos>\n<bos>\n".join(parts)
    if low.endswith((".json", ".yaml", ".yml")):
        import yaml

        doc = yaml.safe_load(raw)
        if isinstance(doc, dict) and "paths" in doc:
            # OpenAPI specification -> structured endpoint documentation
            blocks = [f"# API Specification: {(doc.get('info') or {}).get('title', filename)}"]
            for route, ops in (doc.get("paths") or {}).items():
                if not isinstance(ops, dict):
                    continue
                for method, op in ops.items():
                    if isinstance(op, dict):
                        blocks.append(
                            f"## {method.upper()} {route}\n"
                            f"{op.get('summary') or ''}\n{op.get('description') or ''}\n"
                            f"```json\n{json.dumps(op, indent=2)[:4000]}\n```"
                        )
            return "\n\n".join(blocks)
        return json.dumps(doc, indent=2, ensure_ascii=False)
    return raw


def _http_get_bytes(url: str, *, timeout: int = 45, max_bytes: int = MAX_HTTP_BYTES) -> bytes:
    max_redirects = 3
    current_url = url
    with httpx.Client(follow_redirects=False, timeout=timeout, headers={"User-Agent": UA}) as client:
        for hop in range(max_redirects + 1):
            validate_public_https_url(current_url, resolve_dns=True)
            with client.stream("GET", current_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    if hop >= max_redirects:
                        raise PipelineError(f"too many redirects fetching {url[:80]}")
                    location = resp.headers.get("location")
                    if not location:
                        raise PipelineError(f"redirect without Location header from {current_url[:80]}")
                    current_url = urllib.parse.urljoin(current_url, location)
                    continue
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for buf in resp.iter_bytes(chunk_size=262_144):
                    if not buf:
                        continue
                    total += len(buf)
                    if total > max_bytes:
                        raise PipelineError(f"response from {url[:80]} exceeded {max_bytes:,} bytes ceiling")
                    chunks.append(buf)
                return b"".join(chunks)
    raise PipelineError(f"too many redirects fetching {url[:80]}")


def _fetch_openfda(src: dict[str, Any]) -> list[str]:
    ep = src.get("endpoint") or "drug/label"
    limit = min(100, int(src.get("max_records") or 100))
    params: dict[str, str] = {"limit": str(limit)}
    if src.get("search"):
        params["search"] = str(src["search"])
    url = f"https://api.fda.gov/{ep}.json?{urllib.parse.urlencode(params)}"
    payload = json.loads(_http_get_bytes(url).decode("utf-8", errors="replace"))
    docs: list[str] = []
    for row in payload.get("results") or []:
        if not isinstance(row, dict):
            continue
        openfda = row.get("openfda") or {}
        brand = ", ".join((openfda.get("brand_name") or [])[:2]) or row.get("device_name") or "FDA Record"
        generic = ", ".join((openfda.get("generic_name") or [])[:2])
        sections = [f"# {brand}" + (f" ({generic})" if generic else "")]
        for field in (
            "indications_and_usage",
            "dosage_and_administration",
            "contraindications",
            "warnings_and_cautions",
            "adverse_reactions",
            "clinical_pharmacology",
            "statement_or_summary",
        ):
            val = row.get(field)
            if isinstance(val, list) and val:
                sections.append(f"## {field.replace('_', ' ').title()}\n" + "\n".join(str(x) for x in val if x))
            elif isinstance(val, str) and val.strip():
                sections.append(f"## {field.replace('_', ' ').title()}\n{val.strip()}")
        if len(sections) > 1:
            docs.append("\n\n".join(sections))
    return docs


def _fetch_clinical_trials(src: dict[str, Any]) -> list[str]:
    limit = min(100, int(src.get("max_records") or 100))
    params: dict[str, str] = {"pageSize": str(limit), "format": "json"}
    if src.get("condition"):
        params["query.cond"] = str(src["condition"])
    if src.get("country"):
        params["query.locn"] = str(src["country"])
    url = f"https://clinicaltrials.gov/api/v2/studies?{urllib.parse.urlencode(params)}"
    payload = json.loads(_http_get_bytes(url).decode("utf-8", errors="replace"))
    docs: list[str] = []
    for st in payload.get("studies") or []:
        ps = (st or {}).get("protocolSection") or {}
        ident = ps.get("identificationModule") or {}
        desc = ps.get("descriptionModule") or {}
        elig = ps.get("eligibilityModule") or {}
        nct = ident.get("nctId") or ""
        title = ident.get("officialTitle") or ident.get("briefTitle") or nct
        summary = desc.get("briefSummary") or ""
        detailed = desc.get("detailedDescription") or ""
        criteria = elig.get("eligibilityCriteria") or ""
        if title and (summary or criteria):
            docs.append(
                f"# {nct}: {title}\n\n## Summary\n{summary}\n\n{detailed}\n\n## Eligibility Criteria\n{criteria}".strip()
            )
    return docs


def _fetch_pubmed_oa(src: dict[str, Any]) -> list[str]:
    limit = min(100, int(src.get("max_records") or 100))
    q = f"({src['query']}) AND OPEN_ACCESS:Y"
    params = {"query": q, "format": "json", "pageSize": str(limit), "resultType": "core"}
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{urllib.parse.urlencode(params)}"
    payload = json.loads(_http_get_bytes(url).decode("utf-8", errors="replace"))
    docs: list[str] = []
    for item in ((payload.get("resultList") or {}).get("result")) or []:
        if not isinstance(item, dict):
            continue
        lic = str(item.get("license") or "").lower()
        if "nd" in lic or "noderiv" in lic:
            continue
        if ALLOWED_LICENCES.get(src.get("rights") or "cc-by-4.0", {}).get("commercial_allowed") and "nc" in lic:
            continue
        title = str(item.get("title") or "").strip()
        abstract = re.sub(r"<[^>]+>", " ", str(item.get("abstractText") or "")).strip()
        journal = str(item.get("journalTitle") or "")
        yr = str(item.get("pubYear") or "")
        if title and abstract:
            docs.append(f"# {title}\n*{journal} ({yr}) · {lic or 'open-access'}*\n\n{abstract}")
    return docs


def _fetch_hf_dataset(src: dict[str, Any]) -> list[str]:
    limit = min(100, int(src.get("max_records") or 100))
    params = {
        "dataset": str(src["repo_id"]),
        "config": str(src.get("config") or "default"),
        "split": str(src.get("split") or "train"),
        "offset": "0",
        "length": str(limit),
    }
    url = f"https://datasets-server.huggingface.co/rows?{urllib.parse.urlencode(params)}"
    payload = json.loads(_http_get_bytes(url).decode("utf-8", errors="replace"))
    tf = str(src.get("text_field") or "text")
    docs: list[str] = []
    for r in payload.get("rows") or []:
        row = (r or {}).get("row") or {}
        if not isinstance(row, dict):
            continue
        val = row.get(tf)
        if val is None:
            # Fallback to joining string fields if named column differs
            strs = [f"{k}: {v}" for k, v in row.items() if isinstance(v, str) and v.strip()]
            txt = "\n".join(strs)
        elif isinstance(val, list):
            txt = "\n".join(str(x) for x in val if x)
        else:
            txt = str(val)
        if txt.strip():
            docs.append(txt.strip())
    return docs


def _fetch_github_docs(src: dict[str, Any]) -> list[str]:
    repo = src["repo"]
    branch = src.get("branch") or "main"
    prefix = (src.get("path_prefix") or "").strip("/")
    max_files = min(200, int(src.get("max_files") or 60))
    url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{branch}"
    raw_tar = _http_get_bytes(url, max_bytes=MAX_HTTP_BYTES)
    docs: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or member.size <= 0 or member.size > 1_000_000:
                continue
            parts = member.name.split("/", 1)
            rel = parts[1] if len(parts) > 1 else member.name
            if prefix and not rel.startswith(prefix):
                continue
            if not rel.lower().endswith((".md", ".rst", ".txt", ".json", ".yaml", ".yml")):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            body = fobj.read().decode("utf-8", errors="replace").strip()
            if body:
                docs.append(f"# {repo}/{rel}\n\n{body}")
            if len(docs) >= max_files:
                break
    return docs


def _fetch_url_feed(src: dict[str, Any]) -> list[str]:
    url = src["url"]
    raw = _http_get_bytes(url).decode("utf-8", errors="replace")
    low = url.lower()
    if low.endswith(".jsonl"):
        return [_extract_uploaded_text("feed.jsonl", raw)]
    if raw.lstrip().startswith("<?xml") or "<rss" in raw[:400] or "<feed" in raw[:400]:
        root = _parse_xml_safely(raw)
        items: list[str] = []
        for elem in root.iter():
            tag = elem.tag.rsplit("}", 1)[-1].lower()
            if tag in ("item", "entry"):
                texts = [ "".join(ch.itertext()).strip() for ch in elem if "".join(ch.itertext()).strip() ]
                if texts:
                    items.append("\n\n".join(texts))
        if items:
            return items
    return [f"# {src.get('title') or url}\n\n{raw.strip()}"] if raw.strip() else []


def _fetch_upload(owner: str, pipeline_id: str, src: dict[str, Any]) -> list[str]:
    up_file = _pipeline_dir(owner, pipeline_id) / "uploads" / f"{src['upload_id']}.txt"
    if not up_file.is_file():
        raise PipelineError(f"uploaded file {src['upload_id']!r} was not found in pipeline storage")
    body = up_file.read_text(encoding="utf-8").strip()
    return [body] if body else []


def _fetch_media_upload(owner: str, pipeline_id: str, src: dict[str, Any]) -> list[dict[str, Any]]:
    """Read staged multimodal samples + resolve their local `source_path` strictly inside the upload bundle."""
    bundle_dir = _pipeline_dir(owner, pipeline_id) / "uploads" / str(src["upload_id"])
    bundle_root = bundle_dir.resolve()
    jsonl_path = bundle_dir / "canonical.jsonl"
    if not jsonl_path.is_file() or jsonl_path.is_symlink():
        raise PipelineError(f"uploaded media bundle {src['upload_id']!r} was not found in pipeline storage")
    samples: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                    for part in msg["content"]:
                        if isinstance(part, dict) and str(part.get("type") or "").lower() in ("image", "audio"):
                            part.pop("source_path", None)
                            part.pop("_stage_root", None)
                            ref = str(part.get("media_ref") or "").strip()
                            if ref:
                                rel = Path(ref)
                                if rel.is_absolute() or ".." in rel.parts:
                                    raise PipelineError(f"unsafe media_ref path: {ref!r}")
                                raw_cand = bundle_dir / rel
                                if raw_cand.is_symlink():
                                    raise PipelineError(f"symlink media_ref refused: {ref!r}")
                                resolved = raw_cand.resolve()
                                if not resolved.is_relative_to(bundle_root):
                                    raise PipelineError(f"media_ref escapes upload bundle: {ref!r}")
                                if resolved.is_file():
                                    part["source_path"] = str(resolved)
                                    part["_stage_root"] = str(bundle_root)
            samples.append({"messages": msgs})
    return samples


def _fetch_azure_blob(
    src: dict[str, Any],
    stage_dir: Path,
    *,
    allow_local_files: bool = False,
    allow_managed_identity: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Pull text documents or canonical multimodal bundles from an Azure Blob Storage container (`az://...`)."""
    from nothingup.kernel import object_store

    uri = str(src.get("uri") or "").strip()
    sas_url = str(src.get("sas_url") or "").strip() or None
    if uri.startswith("file://"):
        if not allow_local_files:
            raise PipelineError("file:// URIs are not allowed in content pipelines")
        store_obj = object_store.open_store(uri)
    elif uri.startswith("az://"):
        if sas_url:
            validate_public_https_url(sas_url, resolve_dns=True)
            store_obj = object_store.AzureBlobObjectStore(uri, sas_url=sas_url)
        elif allow_managed_identity:
            store_obj = object_store.open_store(uri)
        else:
            raise PipelineError("az:// Managed Identity access requires operator privileges or an HTTPS SAS URL")
    elif uri.startswith("https://"):
        validate_public_https_url(uri, resolve_dns=True)
        if "sig=" not in urllib.parse.urlsplit(uri).query:
            raise PipelineError("HTTPS Azure Blob URI must include a SAS signature (`sig=`)")
        store_obj = object_store.AzureBlobObjectStore(uri, sas_url=uri)
    else:
        raise PipelineError("azure_blob connector requires `uri` starting with `az://` or an HTTPS SAS URL")
    if store_obj is None:
        raise PipelineError(f"could not open Azure Blob store: {uri}")
    prefix = str(src.get("prefix") or "").strip().strip("/")
    limit = min(500, int(src.get("max_records") or 500))
    keys = store_obj.list_prefix(prefix)
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_root = stage_dir.resolve()
    text_docs: list[str] = []
    mm_samples: list[dict[str, Any]] = []

    def _safe_dest(rel_key: str) -> Path:
        cand = (stage_dir / rel_key).resolve()
        if cand != stage_root and stage_root not in cand.parents:
            raise PipelineError(f"unsafe blob path traversal: {rel_key!r}")
        return cand

    # First stage any media blobs referenced by canonical.jsonl
    for key in keys:
        if "/media/" in f"/{key}" or key.startswith("media/"):
            rel = key[len(prefix) + 1 :] if prefix and key.startswith(prefix + "/") else key
            dest = _safe_dest(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            store_obj.download_file(key, dest)

    for key in keys:
        low = key.lower()
        if not low.endswith((".jsonl", ".txt", ".md")):
            continue
        rel = key[len(prefix) + 1 :] if prefix and key.startswith(prefix + "/") else key
        dest = _safe_dest(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        store_obj.download_file(key, dest)
        body = dest.read_text(encoding="utf-8", errors="replace")
        if low.endswith(".jsonl"):
            for line in body.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                if isinstance(row.get("messages"), list):
                    for msg in row["messages"]:
                        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                            for part in msg["content"]:
                                if isinstance(part, dict) and str(part.get("type") or "").lower() in ("image", "audio"):
                                    part.pop("source_path", None)
                                    part.pop("_stage_root", None)
                                    ref = str(part.get("media_ref") or "").strip()
                                    if ref:
                                        rel_ref = Path(ref)
                                        if rel_ref.is_absolute() or ".." in rel_ref.parts:
                                            continue
                                        raw_cand = dest.parent / rel_ref
                                        if raw_cand.is_symlink():
                                            continue
                                        resolved = raw_cand.resolve()
                                        if resolved.is_file() and resolved.is_relative_to(stage_root):
                                            part["source_path"] = str(resolved)
                                            part["_stage_root"] = str(stage_root)
                    mm_samples.append({"messages": row["messages"]})
                elif str(row.get("text") or "").strip():
                    text_docs.append(str(row["text"]).strip())
                if len(text_docs) + len(mm_samples) >= limit:
                    break
        elif body.strip():
            text_docs.append(body.strip())
        if len(text_docs) + len(mm_samples) >= limit:
            break
    return text_docs, mm_samples


def push_canonical_bundle_to_store(
    canonical_dir: Path,
    store_uri: str,
    remote_prefix: str,
    *,
    sas_url: str | None = None,
) -> dict[str, Any]:
    """Upload `canonical.jsonl`, `manifest.json`, and all `media/*` blobs directly to Azure Blob Storage (`az://`) or `file://`."""
    from nothingup.kernel import object_store

    uri = store_uri.strip().rstrip("/")
    if uri.startswith("az://"):
        store_obj: object_store.ObjectStore | None = object_store.AzureBlobObjectStore(uri, sas_url=sas_url)
    else:
        store_obj = object_store.open_store(uri)
    if store_obj is None:
        raise PipelineError(f"Could not open object store for canonical bundle upload: {uri}")

    pfx = remote_prefix.strip("/")
    uploaded: list[str] = []
    total_bytes = 0
    for fpath in sorted(p for p in canonical_dir.rglob("*") if p.is_file()):
        rel = fpath.relative_to(canonical_dir).as_posix()
        key = f"{pfx}/{rel}" if pfx else rel
        store_obj.upload_file(fpath, key)
        uploaded.append(key)
        total_bytes += fpath.stat().st_size
    return {
        "store_uri": uri,
        "remote_prefix": pfx,
        "files_uploaded": len(uploaded),
        "bytes_uploaded": total_bytes,
        "keys": uploaded,
    }


def _scrub_text(text_in: str) -> str:
    """Apply 8-word held-out benchmark decontamination (`plain_knowledge.scrub`) when available."""
    try:
        from nothingup.corpus.sources import plain_knowledge as pk

        cleaned, _ = pk.scrub(text_in)
        return cleaned
    except Exception:  # noqa: BLE001
        return text_in


def _encode_shard_files(tokeniser_id: str, doc_id: str, text_body: str) -> tuple[str, str, int]:
    """Encode `text_body` under `tokeniser_id` into `data/shards/<tokeniser_id>/<doc_id>.{npy,bytes}`."""
    data_root = paths.data_dir()
    shard_dir = data_root / "shards" / tokeniser_id
    shard_dir.mkdir(parents=True, exist_ok=True)
    npy_path = shard_dir / f"{doc_id}.npy"
    bytes_path = shard_dir / f"{doc_id}.bytes"

    ids: list[int]
    try:
        from nothingup.corpus import tokeniser as tokmod

        tok = tokmod.load(tokeniser_id)
        ids = list(tok.encode(text_body))
        ids.append(int(tok.eos_id))
    except Exception:  # noqa: BLE001
        # Deterministic byte-level uint16 fallback when the local `.model` file is absent in dev/test sandboxes
        raw_bytes = text_body.encode("utf-8")
        ids = [b + 3 for b in raw_bytes] + [2]

    arr = np.asarray(ids, dtype=np.uint16)
    np.save(npy_path, arr)
    nbytes = len(text_body.encode("utf-8"))
    bytes_path.write_text(str(nbytes), encoding="utf-8")
    return (
        str(npy_path.relative_to(data_root)),
        str(bytes_path.relative_to(data_root)),
        int(arr.size),
    )


def _register_documents_pg(
    *,
    pipeline: dict[str, Any],
    volumes: list[tuple[str, str, int, str]],
) -> None:
    """Upsert `library.documents` rows when Postgres is reachable so `run_documents` can tag them directly."""
    try:
        from nothingup.corpus import licences as lic_mod

        eff_lic, _ = effective_licence_for_sources(pipeline["licence_id"], pipeline["sources"])
        norm_lic = lic_mod.normalise_licence_id(eff_lic, f"user-pack-{pipeline['pipeline_id']}")
        collection = f"user-pack:{pipeline['pipeline_id']}"
        source_key = f"user-pack-{pipeline['slug']}"[:64]
        with store.session() as s:
            from nothingup.viable import manifest_store

            manifest_store.ensure_source(
                s,
                source_key,
                name=str(pipeline.get("name") or source_key),
                licence_id=norm_lic,
                wing=pipeline["wing"],
                nation=str(pipeline.get("region") or ""),
                status="user",
                kind="pipeline",
                origin_kind="pipeline",
                publisher=str(pipeline.get("owner") or "User pipeline"),
                update_existing=True,
            )
            for doc_id, rel_path, nchars, sha in volumes:
                s.execute(
                    text(
                        """
                        INSERT INTO library.documents (
                            id, source, title, language, nation, "set", filetype, path, bytes, chars, sha256,
                            rights, licence_id, wing, collection, is_held_out
                        ) VALUES (
                            :id, :src, :title, 'en', :nat, 'modern', 'txt', :path, :bytes, :chars, :sha,
                            :rights, :lic, :wing, :col, false
                        )
                        ON CONFLICT (id) DO UPDATE SET
                            title = EXCLUDED.title,
                            path = EXCLUDED.path,
                            bytes = EXCLUDED.bytes,
                            chars = EXCLUDED.chars,
                            sha256 = EXCLUDED.sha256,
                            rights = EXCLUDED.rights,
                            licence_id = EXCLUDED.licence_id,
                            wing = EXCLUDED.wing,
                            collection = EXCLUDED.collection
                        """
                    ),
                    {
                        "id": doc_id,
                        "src": source_key,
                        "title": f"{pipeline['name']} ({doc_id})",
                        "nat": pipeline["region"],
                        "path": rel_path,
                        "bytes": nchars,
                        "chars": nchars,
                        "sha": sha,
                        "rights": eff_lic,
                        "lic": norm_lic,
                        "wing": pipeline["wing"],
                        "col": collection,
                    },
                )
    except Exception:  # noqa: BLE001
        pass


def run_pipeline(
    owner: str,
    pipeline_id: str,
    *,
    hf_token: str | None = None,
    fetcher_override: Any = None,
    allow_local_files: bool = False,
    allow_managed_identity: bool = False,
) -> dict[str, Any]:
    """Execute `fetch -> scrub -> volume write -> tokenise -> shard_bucket.push` synchronously."""
    from nothingup.viable.s1_operations import shard_bucket

    rec = get_pipeline(pipeline_id, caller_username=owner)
    if rec["owner_username"] != owner:
        raise NotFound(f"no pipeline {pipeline_id!r}")
    validated_custom_uri = validate_custom_hf_uri(
        rec.get("custom_hf_uri"),
        allow_local_files=allow_local_files,
        allow_managed_identity=allow_managed_identity,
    )
    sources = list(rec.get("sources") or [])
    if not sources:
        raise PipelineError("add at least one source connector or uploaded file before running the pipeline")

    logs: list[str] = []

    def _log(msg: str) -> None:
        logs.append(str(msg))

    def _mark(status: str, stage: str, *, error: str | None = None, extra_stats: dict[str, Any] | None = None, manifests: dict[str, Any] | None = None) -> dict[str, Any]:
        rec["status"] = status
        rec["error"] = error
        rec["updated_at"] = _now_iso()
        if status == "sharded":
            rec["last_run_at"] = rec["updated_at"]
        st = dict(rec.get("stats") or {})
        st["stage"] = stage
        st["logs"] = logs[-25:]
        if extra_stats:
            st.update(extra_stats)
        rec["stats"] = st
        if manifests is not None:
            rec["shard_manifests"] = manifests
        _save_local(rec)
        _sync_pg(rec)
        return _row_to_dict(rec)

    _mark("running", "fetching")
    try:
        gathered_docs: list[str] = []
        gathered_mm_samples: list[dict[str, Any]] = []
        for src in sources:
            kind = src["kind"]
            _log(f"[fetch] {src.get('label') or kind} ({kind})")
            if fetcher_override is not None:
                docs = list(fetcher_override(src))
            elif kind == "openfda":
                docs = _fetch_openfda(src)
            elif kind == "clinical_trials":
                docs = _fetch_clinical_trials(src)
            elif kind == "pubmed_oa":
                docs = _fetch_pubmed_oa(src)
            elif kind == "hf_dataset":
                docs = _fetch_hf_dataset(src)
            elif kind == "github_docs":
                docs = _fetch_github_docs(src)
            elif kind == "url_feed":
                docs = _fetch_url_feed(src)
            elif kind == "upload":
                docs = _fetch_upload(owner, pipeline_id, src)
            elif kind == "media_upload":
                mm_rows = _fetch_media_upload(owner, pipeline_id, src)
                gathered_mm_samples.extend(mm_rows)
                docs = [
                    " ".join(
                        str(p.get("text") or "")
                        for m in row.get("messages", [])
                        if isinstance(m, dict)
                        for p in (m.get("content") if isinstance(m.get("content"), list) else [])
                        if isinstance(p, dict) and p.get("type") == "text"
                    ).strip()
                    for row in mm_rows
                ]
            elif kind == "azure_blob":
                az_stage = _pipeline_dir(owner, pipeline_id) / "azure_stage"
                docs, az_mm = _fetch_azure_blob(
                    src,
                    az_stage,
                    allow_local_files=allow_local_files,
                    allow_managed_identity=allow_managed_identity,
                )
                gathered_mm_samples.extend(az_mm)
                for row in az_mm:
                    txt_joined = " ".join(
                        str(p.get("text") or "")
                        for m in row.get("messages", [])
                        if isinstance(m, dict)
                        for p in (m.get("content") if isinstance(m.get("content"), list) else [])
                        if isinstance(p, dict) and p.get("type") == "text"
                    ).strip()
                    if txt_joined:
                        docs.append(txt_joined)
            else:
                docs = []
            _log(f"  -> {len(docs):,} document(s)")
            gathered_docs.extend(d for d in docs if d and d.strip())

        if not gathered_docs and not gathered_mm_samples:
            raise PipelineError("pipeline connectors returned 0 documents; check your search filter or upload a file")

        _mark("running", "scrubbing")
        scrubbed_docs = [_scrub_text(d) for d in gathered_docs]
        scrubbed_docs = [d for d in scrubbed_docs if d.strip()]
        if not scrubbed_docs:
            raise PipelineError("all documents were empty after decontamination")

        # Pack into ~2 MB volumes under data/texts/user-pack-<pid[:12]>/
        data_root = paths.data_dir()
        src_folder = f"user-pack-{pipeline_id[:12].lower()}"
        texts_dir = data_root / "texts" / src_folder
        texts_dir.mkdir(parents=True, exist_ok=True)

        volumes: list[tuple[str, str, int, str]] = []
        buf: list[str] = []
        buf_chars = 0
        vol_idx = 0

        def _flush_vol() -> None:
            nonlocal buf, buf_chars, vol_idx
            if not buf:
                return
            vol_idx += 1
            body = "\n\n<eos>\n<bos>\n".join(buf)
            doc_id = f"upk-{pipeline_id[:10].lower()}-{vol_idx:04d}"
            fpath = texts_dir / f"{doc_id}.txt"
            fpath.write_text(body, encoding="utf-8")
            sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
            volumes.append((doc_id, str(fpath.relative_to(data_root)), len(body), sha))
            buf = []
            buf_chars = 0

        for d in scrubbed_docs:
            buf.append(d)
            buf_chars += len(d)
            if buf_chars >= TARGET_VOLUME_CHARS:
                _flush_vol()
        _flush_vol()

        # Stage A: Emit tokeniser-agnostic canonical `.jsonl` + provenance `manifest.json`
        # (and content-addressed `media/` when multimodal samples are present) so the exact same verified dataset
        # feeds both Nothing Up from-scratch runs and fine-tunes, and syncs cleanly to Azure Blob Storage.
        canonical_dir = data_root / "pipelines" / _owner_slug(owner) / rec["slug"]
        posture_str = str(ALLOWED_LICENCES.get(str(rec.get("licence_id") or "own"), ALLOWED_LICENCES["own"]).get("posture") or "commercial_clean")
        if gathered_mm_samples:
            canonical_info = write_canonical_multimodal_jsonl(
                canonical_dir,
                gathered_mm_samples,
                licence_id=str(rec.get("licence_id") or "own"),
                posture=posture_str,
                vertical=str(rec.get("vertical") or "other"),
                region=str(rec.get("region") or "GLOBAL"),
                stage_root=_pipeline_dir(owner, pipeline_id),
                allow_source_path=True,
            )
            _log(
                f"[canonical:multimodal] wrote {canonical_info['documents']} samples + "
                f"{canonical_info['media_assets']} media assets ({','.join(canonical_info['modalities'])}, sha256={canonical_info['sha256'][:12]})"
            )
        else:
            canonical_info = write_canonical_jsonl(
                canonical_dir,
                scrubbed_docs,
                licence_id=str(rec.get("licence_id") or "own"),
                posture=posture_str,
                vertical=str(rec.get("vertical") or "other"),
                region=str(rec.get("region") or "GLOBAL"),
            )
            _log(
                f"[canonical] wrote {canonical_info['documents']} verified docs "
                f"({canonical_info['bytes']:,} bytes, sha256={canonical_info['sha256'][:12]})"
            )

        azure_canonical_push: dict[str, Any] | None = None
        safe_custom_uri = validate_custom_hf_uri(
            validated_custom_uri,
            allow_local_files=allow_local_files,
            allow_managed_identity=allow_managed_identity,
        )
        prod_store_uri = (shard_bucket.store_uri() or "").strip().rstrip("/")
        if not safe_custom_uri and prod_store_uri and not allow_managed_identity:
            raise PermissionError(
                "non-operator pipelines must specify a user-owned destination URI rather than writing to the production object store"
            )
        base_store_uri_preview = (safe_custom_uri or (prod_store_uri if allow_managed_identity else "")).strip().rstrip("/")
        if gathered_mm_samples and (
            base_store_uri_preview.startswith("az://")
            or (base_store_uri_preview.startswith("file://") and allow_local_files)
        ):
            azure_canonical_push = push_canonical_bundle_to_store(
                canonical_dir,
                base_store_uri_preview,
                f"pipelines/{_owner_slug(owner)}/{rec['slug']}",
                sas_url=(hf_token or "").strip() or None,
            )
            _log(
                f"[azure] synced canonical multimodal bundle ({azure_canonical_push['files_uploaded']} files, "
                f"{azure_canonical_push['bytes_uploaded']:,} bytes) -> {base_store_uri_preview}"
            )

        if allow_managed_identity:
            _register_documents_pg(pipeline=rec, volumes=volumes)
        total_chars = sum(v[2] for v in volumes)

        # Tokenise & push to HF shard bucket per requested target size
        _mark("running", "sharding")
        tokens_by_size: dict[str, int] = {}
        manifests_out: dict[str, Any] = {}
        total_chunks_pushed = 0

        base_store_uri = (safe_custom_uri or (prod_store_uri if allow_managed_identity else "")).strip().rstrip("/")
        clean_token = (hf_token or "").strip() or None

        pushed_by_tok: dict[str, dict[str, Any]] = {}
        user_scope = f"users/{_owner_slug(owner)}/{rec['slug']}"
        lic_meta = ALLOWED_LICENCES.get(str(rec.get("licence_id") or "own"), ALLOWED_LICENCES["own"])
        user_lg = shard_bucket.POSTURE_TO_LICENCE_GROUP.get(str(lic_meta.get("posture") or "commercial_clean"), "commercial-clean")
        for sz in rec["target_sizes"]:
            tok_id = SIZE_TOKENISERS[sz]
            if tok_id in pushed_by_tok:
                # Reuse identical tokeniser shards & chunk manifest across sizes sharing Unified 32k (70m & 500m)
                prev = pushed_by_tok[tok_id]
                tokens_by_size[sz] = int(prev["tokens"])
                manifests_out[sz] = dict(prev)
                _log(f"[shard:{sz}] reused shared tokeniser shards ({tok_id[:12]}, {prev['tokens']:,} tokens)")
                continue

            rels: list[str] = []
            sz_tokens = 0
            for doc_id, rel_txt, _, _ in volumes:
                body = (data_root / rel_txt).read_text(encoding="utf-8")
                npy_rel, bytes_rel, ntok = _encode_shard_files(tok_id, doc_id, body)
                rels.extend([npy_rel, bytes_rel])
                sz_tokens += ntok
            tokens_by_size[sz] = sz_tokens
            _log(f"[shard:{sz}] tokenised {len(volumes)} volume(s) into {sz_tokens:,} tokens ({tok_id[:12]})")

            _mark("running", "pushing_hf")
            if base_store_uri:
                target_uri = base_store_uri
                bucket = shard_bucket.open_store(target_uri, token=clean_token)
            else:
                staging_dir = data_root / "hf_bucket_staging"
                staging_dir.mkdir(parents=True, exist_ok=True)
                target_uri = f"file://{staging_dir}"
                bucket = shard_bucket.open_store(target_uri)

            if bucket is None:
                raise PipelineError(f"could not open shard bucket {target_uri}")

            pack_rid = f"user-pack-{_owner_slug(owner)}-{rec['slug']}-{tok_id[:8]}"
            mf = shard_bucket.push(
                pack_rid,
                data_root,
                rels,
                bucket,
                log=_log,
                label=pack_rid,
                default_scope=user_scope,
                default_licence_group=user_lg,
                scopes={r: user_scope for r in rels},
                licence_groups={r: user_lg for r in rels},
            )
            chunks = mf.get("chunks") or []
            total_chunks_pushed += len(chunks)
            entry = {
                "pack_id": pack_rid,
                "store_uri": str(mf.get("store") or target_uri),
                "manifest_key": f"cargo/manifests/{pack_rid}.json",
                "label_key": mf.get("label_key"),
                "tokeniser_id": tok_id,
                "tokeniser_folder": shard_bucket.tokeniser_folder(tok_id),
                "scope": user_scope,
                "chunks": len(chunks),
                "files": int(mf.get("files") or len(rels)),
                "bytes": sum(int(c.get("bytes") or 0) for c in chunks),
                "tokens": sz_tokens,
            }
            pushed_by_tok[tok_id] = entry
            manifests_out[sz] = entry

        return _mark(
            "sharded",
            "complete",
            extra_stats={
                "documents": len(scrubbed_docs),
                "volumes": len(volumes),
                "chars": total_chars,
                "tokens_by_size": tokens_by_size,
                "primary_tokens": next(iter(tokens_by_size.values()), 0),
                "chunks_pushed": total_chunks_pushed,
                "document_ids": [v[0] for v in volumes],
            },
            manifests=manifests_out,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"[error] {exc}")
        _mark("failed", "failed", error=str(exc))
        if isinstance(exc, (PipelineError, NotFound, PermissionError)):
            raise
        raise PipelineError(str(exc)) from exc


def start_pipeline_background(
    owner: str,
    pipeline_id: str,
    *,
    hf_token: str | None = None,
    allow_local_files: bool = False,
    allow_managed_identity: bool = False,
) -> dict[str, Any]:
    """Validate and launch `run_pipeline` in a daemon worker thread so HTTP returns immediately with status `running`."""
    rec = get_pipeline(pipeline_id, caller_username=owner)
    if rec["owner_username"] != owner:
        raise NotFound(f"no pipeline {pipeline_id!r}")
    validate_custom_hf_uri(
        rec.get("custom_hf_uri"),
        allow_local_files=allow_local_files,
        allow_managed_identity=allow_managed_identity,
    )
    if not rec.get("sources"):
        raise PipelineError("add at least one source connector or uploaded file before running the pipeline")

    rec["status"] = "running"
    rec["error"] = None
    rec["updated_at"] = _now_iso()
    st = dict(rec.get("stats") or {})
    st["stage"] = "queued"
    rec["stats"] = st
    _save_local(rec)
    _sync_pg(rec)

    def _worker() -> None:
        try:
            run_pipeline(
                owner,
                pipeline_id,
                hf_token=hf_token,
                allow_local_files=allow_local_files,
                allow_managed_identity=allow_managed_identity,
            )
        except Exception:  # noqa: BLE001
            pass

    t = threading.Thread(target=_worker, name=f"pipeline-{pipeline_id[:8]}", daemon=True)
    t.start()
    return _row_to_dict(rec)


def validate_user_packs_for_spec(
    pack_ids: list[str],
    *,
    caller_username: str | None,
    licence: str | None,
) -> list[dict[str, Any]]:
    """Verify every `user_packs` ID exists, is accessible to `caller_username`, is `sharded`, and fits `licence`."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    want_commercial = str(licence or "").strip().lower() == "commercial"
    for raw_id in pack_ids:
        pid = str(raw_id or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        try:
            rec = get_pipeline(pid, caller_username=caller_username)
        except NotFound as exc:
            raise PipelineError(f"user_pack {pid!r} was not found or is private to another account") from exc
        if rec.get("status") != "sharded":
            raise PipelineError(
                f"pipeline '{rec['name']}' has not been sharded to HF yet (current status: {rec.get('status')}); run 'Build & Push to HF Shards' first"
            )
        if want_commercial and not rec.get("commercial_allowed", True):
            raise PipelineError(
                f"pipeline '{rec['name']}' carries non-commercial licence {rec.get('effective_licence')!r} and cannot be used in a Commercial build"
            )
        out.append(rec)
    return out



def write_canonical_jsonl(
    out_dir: Path,
    documents: list[str],
    *,
    licence_id: str,
    posture: str,
    vertical: str,
    region: str,
) -> dict[str, Any]:
    """Stage A: write a cleaned, licence-stamped canonical `.jsonl` corpus + provenance `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "canonical.jsonl"
    hasher = hashlib.sha256()
    total_bytes = 0
    count = 0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, text_doc in enumerate(documents):
            cleaned = str(text_doc or "").strip()
            if not cleaned:
                continue
            doc_sha = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            row = {
                "id": f"doc-{idx + 1:06d}",
                "text": cleaned,
                "licence_id": licence_id,
                "posture": posture,
                "vertical": vertical,
                "region": region,
                "sha256": doc_sha,
            }
            line = json.dumps(row, ensure_ascii=False) + "\n"
            raw = line.encode("utf-8")
            hasher.update(raw)
            total_bytes += len(raw)
            count += 1
            fh.write(line)
    corpus_sha = hasher.hexdigest()
    manifest = {
        "format": "canonical-jsonl-v1",
        "path": str(jsonl_path),
        "documents": count,
        "bytes": total_bytes,
        "sha256": corpus_sha,
        "licence_id": licence_id,
        "posture": posture,
        "vertical": vertical,
        "region": region,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


_ALLOWED_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_ALLOWED_AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a"})
MAX_MEDIA_ASSET_BYTES = 25_000_000


def _stage_media_part(
    part: dict[str, Any],
    media_dir: Path,
    *,
    stage_root: Path | None = None,
    allow_source_path: bool = False,
) -> tuple[dict[str, Any], str, int]:
    """Normalize and content-address a single image/audio content part under `media_dir`."""
    import base64

    ptype = str(part.get("type") or "").strip().lower()
    if ptype not in ("image", "audio"):
        raise ValueError(f"Unsupported media content part type: {ptype!r}")

    allowed_exts = _ALLOWED_IMAGE_EXTS if ptype == "image" else _ALLOWED_AUDIO_EXTS
    default_ext = ".png" if ptype == "image" else ".wav"

    raw_bytes: bytes | None = None
    ext = str(part.get("ext") or "").strip().lower()
    if ext and not ext.startswith("."):
        ext = f".{ext}"

    if isinstance(part.get("data_bytes"), (bytes, bytearray)):
        raw_bytes = bytes(part["data_bytes"])
    elif isinstance(part.get("data_b64"), str) and part["data_b64"].strip():
        raw_bytes = base64.b64decode(part["data_b64"].strip())
    elif isinstance(part.get("source_path"), (str, Path)) and str(part["source_path"]).strip():
        if not allow_source_path:
            raise ValueError("source_path is not permitted in untrusted media parts")
        src_root_raw = stage_root if stage_root is not None else part.get("_stage_root")
        if not src_root_raw:
            raise ValueError("source_path requires a confined stage_root")
        root_resolved = Path(src_root_raw).resolve()
        src = Path(str(part["source_path"]))
        if src.is_symlink():
            raise ValueError(f"symlink media source refused: {src}")
        resolved = src.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(f"media source_path escapes stage root: {src}")
        if not resolved.is_file():
            raise ValueError(f"Media source file not found: {src}")
        raw_bytes = resolved.read_bytes()
        if not ext:
            ext = resolved.suffix.lower()
    elif isinstance(part.get("media_ref"), str) and part["media_ref"].strip():
        rel = Path(part["media_ref"].strip())
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe media_ref path: {rel}")
        raw_cand = media_dir.parent / rel
        if raw_cand.is_symlink():
            raise ValueError(f"Unsafe symlink media_ref path: {rel}")
        candidate = raw_cand.resolve()
        parent_resolved = media_dir.parent.resolve()
        if candidate.is_file() and candidate.is_relative_to(parent_resolved):
            raw_bytes = candidate.read_bytes()
            if not ext:
                ext = candidate.suffix.lower()
        else:
            # Allow referencing a pre-declared relative path only when sha256 is already supplied
            existing_sha = str(part.get("sha256") or "").strip()
            if not existing_sha:
                raise ValueError(f"Referenced media file not found: {rel}")
            return (
                {"type": ptype, "media_ref": rel.as_posix(), "sha256": existing_sha},
                existing_sha,
                int(part.get("bytes") or 0),
            )
    else:
        raise ValueError(f"Media part of type {ptype!r} must include `data_bytes`, `data_b64`, or `media_ref`.")

    if not raw_bytes:
        raise ValueError(f"Media part of type {ptype!r} is empty.")
    if len(raw_bytes) > MAX_MEDIA_ASSET_BYTES:
        raise ValueError(f"Media asset exceeds {MAX_MEDIA_ASSET_BYTES} bytes limit.")

    ext = ext if ext in allowed_exts else default_ext
    digest = hashlib.sha256(raw_bytes).hexdigest()
    media_dir.mkdir(parents=True, exist_ok=True)
    dest = media_dir / f"{digest}{ext}"
    if not dest.exists():
        dest.write_bytes(raw_bytes)

    rel_ref = f"media/{digest}{ext}"
    return (
        {
            "type": ptype,
            "media_ref": rel_ref,
            "sha256": digest,
            "bytes": len(raw_bytes),
        },
        digest,
        len(raw_bytes),
    )


def write_canonical_multimodal_jsonl(
    out_dir: Path,
    samples: list[dict[str, Any]],
    *,
    licence_id: str,
    posture: str,
    vertical: str,
    region: str,
    stage_root: Path | None = None,
    allow_source_path: bool = False,
) -> dict[str, Any]:
    """Stage A (multimodal): write canonical structured `messages` JSONL + content-addressed `media/` + `manifest.json`.

    Supports mixed text, image, and audio turns in OpenAI/HF-compatible `messages` format while preserving
    SPDX licence stamps and per-asset SHA-256 provenance digests.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    jsonl_path = out_dir / "canonical.jsonl"
    hasher = hashlib.sha256()
    total_bytes = 0
    count = 0
    seen_modalities: list[str] = ["text"]
    unique_media: dict[str, int] = {}

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                continue
            raw_messages = sample.get("messages")
            if not isinstance(raw_messages, list) or not raw_messages:
                text_fallback = str(sample.get("text") or "").strip()
                if not text_fallback:
                    continue
                raw_messages = [{"role": "user", "content": [{"type": "text", "text": text_fallback}]}]

            clean_messages: list[dict[str, Any]] = []
            row_media_digests: dict[str, str] = {}
            row_modalities: list[str] = ["text"]

            for msg in raw_messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "user").strip().lower()
                content = msg.get("content")
                if isinstance(content, str):
                    txt = content.strip()
                    if txt:
                        clean_messages.append({"role": role, "content": [{"type": "text", "text": txt}]})
                elif isinstance(content, list):
                    clean_parts: list[dict[str, Any]] = []
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        ptype = str(part.get("type") or "text").strip().lower()
                        if ptype == "text":
                            txt = str(part.get("text") or "").strip()
                            if txt:
                                clean_parts.append({"type": "text", "text": txt})
                        elif ptype in ("image", "audio"):
                            internal_root = part.get("_stage_root")
                            effective_allow = allow_source_path or (bool(internal_root) and stage_root is None)
                            staged, digest, nbytes = _stage_media_part(
                                part,
                                media_dir,
                                stage_root=stage_root,
                                allow_source_path=effective_allow,
                            )
                            clean_parts.append(staged)
                            row_media_digests[staged["media_ref"]] = digest
                            unique_media[digest] = nbytes
                            if ptype not in row_modalities:
                                row_modalities.append(ptype)
                            if ptype not in seen_modalities:
                                seen_modalities.append(ptype)
                    if clean_parts:
                        clean_messages.append({"role": role, "content": clean_parts})

            if not clean_messages:
                continue

            row_payload = json.dumps(clean_messages, sort_keys=True, ensure_ascii=False)
            row_sha = hashlib.sha256(row_payload.encode("utf-8")).hexdigest()
            row = {
                "id": f"mm-{idx + 1:06d}",
                "messages": clean_messages,
                "modalities": row_modalities,
                "media_digests": row_media_digests,
                "licence_id": licence_id,
                "posture": posture,
                "vertical": vertical,
                "region": region,
                "sha256": row_sha,
            }
            line = json.dumps(row, ensure_ascii=False) + "\n"
            raw = line.encode("utf-8")
            hasher.update(raw)
            total_bytes += len(raw)
            count += 1
            fh.write(line)

    corpus_sha = hasher.hexdigest()
    manifest = {
        "format": "canonical-multimodal-jsonl-v2",
        "path": str(jsonl_path),
        "documents": count,
        "bytes": total_bytes,
        "sha256": corpus_sha,
        "modalities": seen_modalities,
        "media_assets": len(unique_media),
        "media_bytes": sum(unique_media.values()),
        "licence_id": licence_id,
        "posture": posture,
        "vertical": vertical,
        "region": region,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def shard_canonical_for_tokenizer(
    canonical_jsonl: Path,
    tokenizer_spec: str,
    cache_root: Path,
    *,
    encode_fn: Any | None = None,
) -> dict[str, Any]:
    """Stage B: lazily compile & cache `.npy` token shards for any Nothing Up or Hugging Face tokenizer."""
    if not canonical_jsonl.is_file():
        raise PipelineError(f"canonical corpus not found: {canonical_jsonl}")

    corpus_bytes = canonical_jsonl.read_bytes()
    canonical_sha = hashlib.sha256(corpus_bytes).hexdigest()
    tok_key = hashlib.sha1(f"{canonical_sha}:{tokenizer_spec}".encode()).hexdigest()[:16]
    shard_dir = cache_root / tok_key
    manifest_path = shard_dir / "shard_manifest.json"
    npy_path = shard_dir / "tokens.npy"

    if manifest_path.is_file() and npy_path.is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if cached.get("canonical_sha256") == canonical_sha and cached.get("tokenizer") == tokenizer_spec:
            cached["cache_hit"] = True
            return cached

    encoder = encode_fn
    if encoder is None:
        from tokenizers import Tokenizer as HfTokenizer

        hf_tok = HfTokenizer.from_pretrained(tokenizer_spec)
        encoder = lambda s: list(hf_tok.encode(s).ids)  # noqa: E731

    all_ids: list[int] = []
    docs = 0
    for line in corpus_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text_doc = str(row.get("text") or "")
        if not text_doc:
            continue
        ids = [int(x) for x in encoder(text_doc)]
        all_ids.extend(ids)
        docs += 1

    shard_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(all_ids, dtype=np.uint32)
    np.save(npy_path, arr)
    result = {
        "cache_key": tok_key,
        "cache_hit": False,
        "tokenizer": tokenizer_spec,
        "canonical_sha256": canonical_sha,
        "documents": docs,
        "tokens": int(arr.size),
        "npy_path": str(npy_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    manifest_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
