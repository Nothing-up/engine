#!/usr/bin/env python3
"""Wave-2 Commercial-Clean Security, Systems, Networking & Log-Forensics Corpus Ingester.

Companion to `scripts/ingest_ostrom_security_corpora.py` for Ostrom Security Beast Wave-2
(charter v3.5.3). Matches its exact Postgres schema (`library.sources`, `library.documents`,
`library.document_metadata`, and `library.text_files` via `library_cloud.record`), fail-closed
licence gate (`zero_nc_nd=True`, zero GPL/AGPL/LGPL/DRL/Elastic/Community-Spec), deduplication,
~3.8 MB deterministic volume packing, and `az://library-private` zstd-9 Parquet upload.

Six strictly commercial-clean / commercial-attributed sources:
  1. `sec-powershell-sysmon-ccby` (`cc-by-4.0`, wing=`knowledge`):
       MicrosoftDocs/PowerShell-Docs (CC-BY-4.0) + MicrosoftDocs/sysinternals (CC-BY-4.0: Sysmon,
       Autoruns, ProcMon, Process Explorer, Sigcheck, TCPView) + OTRF/OSSEM-DD Windows Event Log
       schemas (MIT: 4688, 4104, 4624, 7045, Sysmon 1-29) + palantir/windows-event-forwarding (MIT).
  2. `sec-linux-os-audit-docs` (`permissive-per-file`, wing=`knowledge`):
       osquery/osquery (dual Apache-2.0 OR GPL-2.0-only, electing Apache-2.0 + verified
       LICENSE-Apache-2.0: table schemas, docs, packs) + linux-audit/audit-documentation (CC-BY-4.0:
       auditd docs/specs) + aquasecurity/tracee (Apache-2.0: eBPF syscall docs & signatures) +
       OTRF/OSSEM-DD Linux/macOS schemas (MIT).
  3. `sec-network-packets-zeek-bsd` (`permissive-per-file`, wing=`knowledge`):
       zeek/zeek-docs (CC-BY-4.0: conn/dns/ssl/http/x509/files/quic protocol & log-schema docs) +
       corelight/zeek-community-id (BSD-3-Clause) + OISF/suricata-verify (MIT: Suricata rules &
       EVE-JSON test specs) + google/gopacket (BSD-3-Clause: TCP/UDP/TLS/DNS/HTTP packet layer docs).
  4. `sec-bash-lolbins-mit` (`permissive-per-file`, wing=`skills`):
       redcanaryco/atomic-red-team (MIT: YAML/MD only, zero binaries — PowerShell/Bash/LOLBin
       execution & cleanup mapped to ATT&CK) + dylanaraps/pure-bash-bible (MIT) + mvdan/sh
       (BSD-3-Clause: POSIX/Bash parser docs) + bats-core/bats-core (MIT) + mitre/caldera (Apache-2.0).
  5. `sec-supply-chain-osv-ccby` (`permissive-per-file`, wing=`knowledge`):
       OSV.dev bulk advisories for npm/PyPI/crates.io/Go (GHSA CC-BY-4.0, OpenSSF MAL-* Apache-2.0,
       RustSec CC0-1.0, Go vulndb BSD-3-Clause) + ossf/osv-schema (Apache-2.0) +
       CycloneDX/specification (Apache-2.0) + slsa-framework/slsa-verifier (Apache-2.0).
  6. `sec-cisa-kev-advisories-pd` (`public-domain-us-gov`, wing=`knowledge`):
       US Federal Government Public Domain (17 U.S.C. § 105): CISA KEV JSON + CISA Cybersecurity &
       ICS advisories (RSS + full HTML text) + cisagov/CSAF 2.0 machine-readable advisories (IT & OT).

Explicitly EXCLUDED on licence grounds (verified live before writing — never ingested):
  - `koalaman/shellcheck` (& wiki): GPL-3.0
  - `LOLBAS-Project/LOLBAS`: GPL-3.0
  - `GTFOBins/GTFOBins.github.io`: GPL-3.0
  - `infosecB/LOOBins`: GPL-3.0
  - `OISF/suricata`: GPL-2.0
  - `wireshark/wireshark`: GPL-2.0
  - `systemd/systemd`: GPL-2.0
  - `linux-audit/audit-userspace`: GPL-2.0
  - `secdev/scapy`: GPL-2.0
  - `slsa-framework/slsa`: Community Specification License 1.0 (not in `library.licences`)
  - Plus all Wave-1 exclusions (`elastic/detection-rules`, `SigmaHQ/sigma`, `Yara-Rules/rules`,
    `Neo23x0/signature-base`, `wazuh/wazuh`, `sec-ietf-security-rfcs`).

Examples:
    .venv/bin/python scripts/ingest_ostrom_security_beast_wave2.py --dry-run
    .venv/bin/python scripts/ingest_ostrom_security_beast_wave2.py --upload --verify
    .venv/bin/python scripts/ingest_ostrom_security_beast_wave2.py --sources sec-cisa-kev-advisories-pd --upload
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import html
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nothingup.kernel import paths  # noqa: E402

USER_AGENT = "nothingup-ostrom-security-wave2-ingester/1.0 (+https://nothingup.ai)"
TARGET_VOLUME_CHARS = 3_800_000  # fits cleanly inside library_cloud.ROW_GROUP_BYTES (4 MiB)
MIN_DOC_CHARS = 80
SEP = "\n<eos>\n<bos>\n"
SNAPSHOT_DATE = time.strftime("%Y-%m-%d")

ALLOWED_LICENCE_IDS: frozenset[str] = frozenset(
    {
        "public-domain-us-gov",
        "apache-2.0",
        "bsd-3-clause",
        "mit",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "cc0-1.0",
        "permissive-per-file",
    }
)

# Hard denylist documenting every upstream explicitly rejected on commercial/copyleft licence grounds.
EXCLUDED_UPSTREAMS: dict[str, str] = {
    # Wave-2 live-verified exclusions
    "koalaman/shellcheck": "GPL-3.0 (copyleft; shellcheck wiki also covered by GPL-3.0)",
    "LOLBAS-Project/LOLBAS": "GPL-3.0 (copyleft, disallowed in commercial Library)",
    "GTFOBins/GTFOBins.github.io": "GPL-3.0 (copyleft, disallowed in commercial Library)",
    "infosecB/LOOBins": "GPL-3.0 (copyleft, disallowed in commercial Library)",
    "OISF/suricata": "GPL-2.0 (copyleft; replaced with MIT OISF/suricata-verify rule/EVE specs)",
    "wireshark/wireshark": "GPL-2.0 (copyleft; replaced with BSD-3-Clause google/gopacket layer specs)",
    "systemd/systemd": "GPL-2.0 (copyleft, disallowed in commercial Library)",
    "linux-audit/audit-userspace": "GPL-2.0 (copyleft; replaced with CC-BY-4.0 linux-audit/audit-documentation)",
    "secdev/scapy": "GPL-2.0 (copyleft, disallowed in commercial Library)",
    "slsa-framework/slsa": "Community Specification License 1.0 (not in library.licences; replaced with Apache-2.0 slsa-verifier)",
    # Inherited Wave-1 exclusions
    "elastic/detection-rules": "Elastic License 2.0 (source-available, not OSI-permissive)",
    "SigmaHQ/sigma": "Detection Rule License (DRL) 1.1 (custom licence, not in library.licences)",
    "Yara-Rules/rules": "GPL-2.0 (copyleft, disallowed in commercial Library)",
    "Neo23x0/signature-base": "Detection Rule License (DRL) 1.1 (custom licence, not in library.licences)",
    "wazuh/wazuh": "Mixed GPL-2.0 / Apache-2.0 repository (excluded to avoid copyleft contamination)",
    "sec-ietf-security-rfcs": "IETF Trust Legal Provisions (TLP) prohibit derivative works of RFC prose (No-Derivatives)",
}

DEFAULT_SOURCES: tuple[str, ...] = (
    "sec-powershell-sysmon-ccby",
    "sec-linux-os-audit-docs",
    "sec-network-packets-zeek-bsd",
    "sec-bash-lolbins-mit",
    "sec-supply-chain-osv-ccby",
    "sec-cisa-kev-advisories-pd",
)

# ------------------------------------------------------------------------------------------------ upstream configs

POWERSHELL_SYSMON_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "MicrosoftDocs/PowerShell-Docs",
        "branch": "main",
        "licence_mode": "cc-by-4.0",
        "include_prefixes": ("reference/docs-conceptual/", "reference/7.5/Microsoft.PowerShell.Security/", "reference/7.5/Microsoft.PowerShell.Management/", "reference/7.5/Microsoft.PowerShell.Utility/"),
        "include_exts": (".md",),
        "exclude_parts": (".github", "media", "images", "assets", "archive"),
        "max_files": 1200,
    },
    {
        "repo": "MicrosoftDocs/sysinternals",
        "branch": "main",
        "licence_mode": "cc-by-4.0",
        "include_prefixes": ("sysinternals/",),
        "include_exts": (".md",),
        "exclude_parts": (".github", "media", "images", "assets"),
        "max_files": 500,
    },
    {
        "repo": "OTRF/OSSEM-DD",
        "branch": "main",
        "licence_mode": "mit",
        "include_prefixes": ("windows/",),
        "include_exts": (".yml", ".yaml", ".md"),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 1000,
    },
    {
        "repo": "palantir/windows-event-forwarding",
        "branch": "master",
        "licence_mode": "mit",
        "include_prefixes": ("",),
        "include_exts": (".md", ".xml", ".conf"),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 300,
    },
)

LINUX_OS_AUDIT_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "osquery/osquery",
        "branch": "master",
        "licence_mode": "dual-apache-2.0-or-gpl-2.0",
        "include_prefixes": ("specs/", "docs/", "packs/"),
        "include_exts": (".table", ".md", ".conf"),
        "exclude_parts": (".github", "images", "assets", "wiki"),
        "max_files": 1200,
    },
    {
        "repo": "linux-audit/audit-documentation",
        "branch": "main",
        "licence_mode": "cc-by-4.0",
        "include_prefixes": ("",),
        "include_exts": (".md", ".txt", ".rst", ".rules"),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 500,
    },
    {
        "repo": "aquasecurity/tracee",
        "branch": "main",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("docs/", "signatures/"),
        "include_exts": (".md", ".yaml", ".yml"),
        "exclude_parts": (".github", "images", "assets", "static", "public"),
        "max_files": 900,
    },
    {
        "repo": "OTRF/OSSEM-DD",
        "branch": "main",
        "licence_mode": "mit",
        "include_prefixes": ("linux/", "macos/"),
        "include_exts": (".yml", ".yaml", ".md"),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 500,
    },
)

NETWORK_PACKETS_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "zeek/zeek-docs",
        "branch": "master",
        "licence_mode": "cc-by-4.0",
        "include_prefixes": ("",),
        "include_exts": (".rst", ".md"),
        "exclude_parts": (".github", "_static", "_templates", "images", "assets"),
        "max_files": 1200,
    },
    {
        "repo": "corelight/zeek-community-id",
        "branch": "master",
        "licence_mode": "bsd-3-clause",
        "include_prefixes": ("",),
        "include_exts": (".md", ".rst", ".zeek"),
        "exclude_parts": (".github", "tests", "testing"),
        "max_files": 200,
    },
    {
        "repo": "OISF/suricata-verify",
        "branch": "master",
        "licence_mode": "mit",
        "include_prefixes": ("tests/", ""),
        "include_exts": (".rules", ".yaml", ".md", ".json"),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 1500,
        "max_member_bytes": 120_000,
    },
    {
        "repo": "google/gopacket",
        "branch": "master",
        "licence_mode": "bsd-3-clause",
        "include_prefixes": ("layers/", ""),
        "include_exts": (".go", ".md"),
        "exclude_parts": (".github", "pcapgo/testdata"),
        "max_files": 400,
        "extract_go_docs_only": True,
    },
)

BASH_LOLBINS_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "redcanaryco/atomic-red-team",
        "branch": "master",
        "licence_mode": "mit",
        "include_prefixes": ("atomics/",),
        "include_exts": (".yaml", ".yml", ".md"),
        "exclude_parts": (".github", "bin", "src", "images", "assets", "indexes"),
        "max_files": 2000,
        "max_member_bytes": 250_000,
    },
    {
        "repo": "dylanaraps/pure-bash-bible",
        "branch": "master",
        "licence_mode": "mit",
        "include_prefixes": ("",),
        "include_exts": (".md",),
        "exclude_parts": (".github",),
        "max_files": 50,
    },
    {
        "repo": "mvdan/sh",
        "branch": "master",
        "licence_mode": "bsd-3-clause",
        "include_prefixes": ("",),
        "include_exts": (".md",),
        "exclude_parts": (".github",),
        "max_files": 100,
    },
    {
        "repo": "bats-core/bats-core",
        "branch": "master",
        "licence_mode": "mit",
        "include_prefixes": ("docs/", ""),
        "include_exts": (".md", ".rst"),
        "exclude_parts": (".github", "test"),
        "max_files": 200,
    },
    {
        "repo": "mitre/caldera",
        "branch": "master",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("docs/", "data/abilities/"),
        "include_exts": (".md", ".rst", ".yml", ".yaml"),
        "exclude_parts": (".github", "static", "images", "assets"),
        "max_files": 600,
    },
)

SUPPLY_CHAIN_SPEC_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "ossf/osv-schema",
        "branch": "main",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("docs/", "validation/", ""),
        "include_exts": (".md", ".json"),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 200,
    },
    {
        "repo": "CycloneDX/specification",
        "branch": "master",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("schema/", ""),
        "include_exts": (".md", ".json"),
        "exclude_parts": (".github", "tools", "images", "assets"),
        "max_files": 150,
        "max_member_bytes": 400_000,
    },
    {
        "repo": "slsa-framework/slsa-verifier",
        "branch": "main",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("",),
        "include_exts": (".md",),
        "exclude_parts": (".github", "images", "assets"),
        "max_files": 150,
    },
)

OSV_FEEDS: tuple[dict[str, Any], ...] = (
    {
        "ecosystem": "crates.io",
        "url": "https://storage.googleapis.com/osv-vulnerabilities/crates.io/all.zip",
        "license_url": "https://raw.githubusercontent.com/rustsec/advisory-db/main/LICENSE.txt",
        "license_mode": "cc0-1.0",
        "expected_licence": "cc0-1.0",
        "max_items": 6000,
        "prioritize_malicious": True,
    },
    {
        "ecosystem": "Go",
        "url": "https://storage.googleapis.com/osv-vulnerabilities/Go/all.zip",
        "license_url": "https://raw.githubusercontent.com/golang/vulndb/master/LICENSE",
        "license_mode": "bsd-3-clause",
        "expected_licence": "bsd-3-clause",
        "max_items": 6000,
        "prioritize_malicious": True,
    },
    {
        "ecosystem": "PyPI",
        "url": "https://storage.googleapis.com/osv-vulnerabilities/PyPI/all.zip",
        "license_url": "https://raw.githubusercontent.com/pypa/advisory-database/main/LICENSE",
        "license_mode": "cc-by-4.0",
        "expected_licence": "cc-by-4.0",
        "max_items": 10000,
        "prioritize_malicious": True,
    },
    {
        "ecosystem": "npm",
        "url": "https://storage.googleapis.com/osv-vulnerabilities/npm/all.zip",
        "license_url": "https://raw.githubusercontent.com/ossf/malicious-packages/main/LICENSE",
        "license_mode": "apache-2.0",
        "expected_licence": "apache-2.0",
        "max_items": 12000,
        "prioritize_malicious": True,
    },
)

CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
CISA_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("cybersecurity-advisories", "https://www.cisa.gov/cybersecurity-advisories/cybersecurity-advisories.xml"),
    ("alerts", "https://www.cisa.gov/cybersecurity-advisories/all.xml"),
    ("ics-advisories", "https://www.cisa.gov/cybersecurity-advisories/ics-advisories.xml"),
)
CISA_CSAF_INDEXES: tuple[tuple[str, str], ...] = (
    ("IT", "https://raw.githubusercontent.com/cisagov/CSAF/develop/csaf_files/IT/white/index.txt"),
    ("OT", "https://raw.githubusercontent.com/cisagov/CSAF/develop/csaf_files/OT/white/index.txt"),
)
CISA_CSAF_RAW_BASE = "https://raw.githubusercontent.com/cisagov/CSAF/develop/csaf_files/{sector}/white/{rel}"

SOURCE_META: dict[str, dict[str, Any]] = {
    "sec-powershell-sysmon-ccby": {
        "name": "PowerShell, Sysinternals (Sysmon/Autoruns/ProcMon) & Windows Event Log Schemas",
        "publisher": "Microsoft Docs / Open Threat Research Forge / Palantir",
        "publisher_key": "",
        "licence_id": "cc-by-4.0",
        "is_mixed_licence": False,
        "licence_notes": (
            "Verified CC-BY-4.0 (MicrosoftDocs/PowerShell-Docs LICENSE.md, MicrosoftDocs/sysinternals LICENSE) "
            "plus compatible MIT telemetry repos (OTRF/OSSEM-DD LICENSE, palantir/windows-event-forwarding LICENSE.md). "
            "Zero NC/ND/GPL content. Per-repo attribution & licence printed in every doc header."
        ),
        "rights_raw": "CC-BY-4.0 (MicrosoftDocs) & MIT (OTRF/OSSEM-DD, Palantir WEF)",
        "wing": "knowledge",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-powershell-sysmon-ccby",
        "holds": (
            "Official PowerShell conceptual & Security/Management/Utility cmdlet docs, Sysinternals documentation "
            "(Sysmon, Autoruns, Process Monitor, Process Explorer, Sigcheck, TCPView), Windows Security Event Log "
            "schemas (4688, 4104, 4624, 7045, Sysmon 1-29), and Windows Event Forwarding subscription guidance"
        ),
        "access": "on disk: data/sources/ostrom-security-wave2/sec-powershell-sysmon-ccby (scripts/ingest_ostrom_security_beast_wave2.py)",
        "after_rule": (
            "Ostrom Security Beast Wave-2: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/MicrosoftDocs/PowerShell-Docs",
        "how": "GitHub HEAD tarball subset + LICENSE verification + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-ps-sysmon-",
        "author": "Microsoft Docs, OTRF & Palantir contributors",
    },
    "sec-linux-os-audit-docs": {
        "name": "Linux & macOS OS Auditing, osquery Schemas, auditd & eBPF Tracee Docs",
        "publisher": "osquery / Linux Audit / Aqua Security / OTRF",
        "publisher_key": "",
        "licence_id": "permissive-per-file",
        "is_mixed_licence": False,
        "licence_notes": (
            "Verified permissive licences per repo: osquery/osquery (dual Apache-2.0 OR GPL-2.0-only, electing "
            "Apache-2.0 + verified LICENSE-Apache-2.0), linux-audit/audit-documentation (CC-BY-4.0), "
            "aquasecurity/tracee (Apache-2.0), OTRF/OSSEM-DD linux/macos schemas (MIT). "
            "Explicitly excludes systemd/systemd (GPL-2.0) and linux-audit/audit-userspace (GPL-2.0)."
        ),
        "rights_raw": "Apache-2.0 / CC-BY-4.0 / MIT (verified per upstream repo LICENSE)",
        "wing": "knowledge",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-linux-os-audit-docs",
        "holds": (
            "osquery SQL table schemas, packs & docs, Linux auditd documentation & rules, Aqua Tracee eBPF "
            "syscall detection docs & signatures, and OSSEM-DD Linux/macOS telemetry event schemas"
        ),
        "access": "on disk: data/sources/ostrom-security-wave2/sec-linux-os-audit-docs (scripts/ingest_ostrom_security_beast_wave2.py)",
        "after_rule": (
            "Ostrom Security Beast Wave-2: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/osquery/osquery",
        "how": "GitHub HEAD tarball subset + LICENSE verification + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-linux-audit-",
        "author": "osquery, Linux Audit, Aqua Security & OTRF contributors",
    },
    "sec-network-packets-zeek-bsd": {
        "name": "Zeek Protocol/Log Schemas, Community ID, Suricata Verify & Packet Layer Docs",
        "publisher": "Zeek Project / Corelight / OISF / Google gopacket",
        "publisher_key": "",
        "licence_id": "permissive-per-file",
        "is_mixed_licence": False,
        "licence_notes": (
            "Verified permissive licences per repo: zeek/zeek-docs (CC-BY-4.0), corelight/zeek-community-id "
            "(BSD-3-Clause), OISF/suricata-verify (MIT), google/gopacket (BSD-3-Clause, doc comments & specs). "
            "Explicitly excludes OISF/suricata (GPL-2.0), wireshark/wireshark (GPL-2.0), and secdev/scapy (GPL-2.0)."
        ),
        "rights_raw": "BSD-3-Clause / CC-BY-4.0 / MIT (verified per upstream repo LICENSE)",
        "wing": "knowledge",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-network-packets-zeek-bsd",
        "holds": (
            "Zeek protocol & log-schema docs (conn/dns/ssl/http/x509/files/quic/ssh/smtp), Community ID flow "
            "hashing spec, Suricata rules & EVE-JSON verification specs, and gopacket TCP/UDP/TLS/DNS/HTTP layer docs"
        ),
        "access": "on disk: data/sources/ostrom-security-wave2/sec-network-packets-zeek-bsd (scripts/ingest_ostrom_security_beast_wave2.py)",
        "after_rule": (
            "Ostrom Security Beast Wave-2: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/zeek/zeek-docs",
        "how": "GitHub HEAD tarball subset + LICENSE verification + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-net-zeek-",
        "author": "Zeek, Corelight, OISF & gopacket contributors",
    },
    "sec-bash-lolbins-mit": {
        "name": "Permissive Bash/POSIX, Atomic Red Team & Adversary-Emulation Detection Reference",
        "publisher": "Red Canary / Dylan Araps / mvdan / bats-core / MITRE Caldera",
        "publisher_key": "",
        "licence_id": "permissive-per-file",
        "is_mixed_licence": False,
        "licence_notes": (
            "Verified permissive licences per repo: redcanaryco/atomic-red-team (MIT, YAML/MD only — zero binaries), "
            "dylanaraps/pure-bash-bible (MIT), mvdan/sh (BSD-3-Clause), bats-core/bats-core (MIT), "
            "mitre/caldera (Apache-2.0). Explicitly EXCLUDES GPL-3.0 repos: koalaman/shellcheck (& wiki), "
            "LOLBAS-Project/LOLBAS, GTFOBins/GTFOBins.github.io, and infosecB/LOOBins."
        ),
        "rights_raw": "MIT / BSD-3-Clause / Apache-2.0 (verified per upstream repo LICENSE)",
        "wing": "skills",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-bash-lolbins-mit",
        "holds": (
            "MITRE ATT&CK-mapped PowerShell/Bash/living-off-the-land execution, persistence, discovery, exfil & "
            "cleanup YAMLs (Atomic Red Team), pure Bash/POSIX idioms, POSIX shell parser docs, and Caldera docs/abilities"
        ),
        "access": "on disk: data/sources/ostrom-security-wave2/sec-bash-lolbins-mit (scripts/ingest_ostrom_security_beast_wave2.py)",
        "after_rule": (
            "Ostrom Security Beast Wave-2: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/redcanaryco/atomic-red-team",
        "how": "GitHub HEAD tarball subset (text/YAML only, zero binaries) + LICENSE verification + ~3.8 MB packing",
        "unsigned": True,
        "prefix": "sec-bash-lol-",
        "author": "Red Canary, MITRE Caldera, mvdan & bats-core contributors",
    },
    "sec-supply-chain-osv-ccby": {
        "name": "OSV.dev Malicious-Package Advisories (npm/PyPI/crates.io/Go) & Supply-Chain Specs",
        "publisher": "OpenSSF OSV / PyPA / RustSec / Go VulnDB / CycloneDX / SLSA",
        "publisher_key": "",
        "licence_id": "permissive-per-file",
        "is_mixed_licence": False,
        "licence_notes": (
            "Verified permissive licences per upstream: PyPI advisories (CC-BY-4.0, pypa/advisory-database), "
            "crates.io advisories (CC0-1.0, rustsec/advisory-db), Go advisories (BSD-3-Clause, golang/vulndb), "
            "npm MAL-* malicious packages (Apache-2.0, ossf/malicious-packages) & GHSA (CC-BY-4.0), "
            "ossf/osv-schema (Apache-2.0), CycloneDX/specification (Apache-2.0), slsa-framework/slsa-verifier (Apache-2.0). "
            "Explicitly excludes slsa-framework/slsa (Community Specification License 1.0)."
        ),
        "rights_raw": "CC-BY-4.0 / Apache-2.0 / CC0-1.0 / BSD-3-Clause (verified per upstream)",
        "wing": "knowledge",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-supply-chain-osv-ccby",
        "holds": (
            "Structured OSV.dev vulnerability & MAL-* malicious-package advisories across npm, PyPI, crates.io, "
            "and Go, plus OSV schema, CycloneDX SBOM specification, and SLSA verifier documentation"
        ),
        "access": "on disk: data/sources/ostrom-security-wave2/sec-supply-chain-osv-ccby (scripts/ingest_ostrom_security_beast_wave2.py)",
        "after_rule": (
            "Ostrom Security Beast Wave-2: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://osv.dev/",
        "how": "OSV bulk .zip feeds + GitHub spec tarballs + LICENSE verification + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-osv-sc-",
        "author": "OpenSSF OSV, PyPA, RustSec, Go, CycloneDX & SLSA contributors",
    },
    "sec-cisa-kev-advisories-pd": {
        "name": "CISA KEV Catalog, Cybersecurity/ICS Advisories & CSAF 2.0 Feed (US Gov Public Domain)",
        "publisher": "Cybersecurity and Infrastructure Security Agency (CISA — US Federal Government)",
        "publisher_key": "",
        "licence_id": "public-domain-us-gov",
        "is_mixed_licence": False,
        "licence_notes": "United States Government Work (17 U.S.C. § 105): public domain, unrestricted commercial use.",
        "rights_raw": "Public Domain (17 U.S.C. § 105 — US Federal Government)",
        "wing": "knowledge",
        "nation": "US",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-cisa-kev-advisories-pd",
        "holds": (
            "CISA Known Exploited Vulnerabilities (KEV) JSON catalog, CISA Cybersecurity & ICS Advisories "
            "(RSS + HTML full text), and cisagov/CSAF 2.0 machine-readable IT/OT security advisories"
        ),
        "access": "on disk: data/sources/ostrom-security-wave2/sec-cisa-kev-advisories-pd (scripts/ingest_ostrom_security_beast_wave2.py)",
        "after_rule": (
            "Ostrom Security Beast Wave-2: commercial_clean only, US Federal Government Public Domain (17 U.S.C. § 105)"
        ),
        "url": "https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
        "how": "CISA KEV JSON + RSS/HTML advisories + cisagov/CSAF JSON feed + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-cisa-adv-",
        "author": "CISA (US Department of Homeland Security)",
    },
}

# ================================================================================================
# LICENCE VERIFICATION GUARD (FAIL-CLOSED)
# ================================================================================================

_DISALLOWED_STRICT_RE = re.compile(
    r"\b(?:"
    r"non\s*-?\s*commercial|by[\s_-]*nc|no\s*-?\s*deriv|by[\s_-]*nd|"
    r"gnu\s+affero|agpl(?:v?\d+(?:\.\d+)?)?|lgpl(?:v?\d+(?:\.\d+)?)?|"
    r"gfdl|gnu\s+free\s+documentation|mpl(?:[\s-]?\d)?|epl(?:[\s-]?\d)?|"
    r"commons\s+clause|server\s+side\s+public\s+license|sspl|"
    r"business\s+source\s+license|bsl\s+1\.1|elastic\s+license|"
    r"detection\s+rule\s+license|drl\s+1\.\d|"
    r"community\s+specification\s+license|"
    r"proprietary|noassertion"
    r")\b",
    re.I,
)
_ALL_RIGHTS_RESERVED_RE = re.compile(r"\ball\s+rights\s+reserved\b", re.I)
_GPL_RE = re.compile(r"\b(?:gnu\s+general\s+public\s+license|gpl(?:v?\d+(?:\.\d+)?)?)\b", re.I)
_SA_RE = re.compile(r"\b(?:share[\s-]*alike|by[\s_-]*sa)\b", re.I)
_APACHE2_RE = re.compile(
    r"apache\s+license\s*,?\s*version\s+2\.0|apache\s+license\s*\n\s*version\s+2\.0|spdx-license-identifier:\s*apache-2\.0",
    re.I,
)
_MIT_RE = re.compile(r"permission\s+is\s+hereby\s+granted,\s*free\s+of\s+charge|\bmit\s+license\b", re.I)
_BSD3_RE = re.compile(r"redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms", re.I)
_BSD_ENDORSE_RE = re.compile(r"neither\s+the\s+name|endorse\s+or\s+promote\s+products", re.I)
_CCBY4_RE = re.compile(
    r"(?:^|\W)attribution\s+4\.0\s+international|"
    r"creative\s+commons\s+attribution\s+4\.0|"
    r"creativecommons\.org/licenses/by/4\.0|"
    r"spdx-license-identifier:\s*cc-by-4\.0",
    re.I,
)
_CC0_RE = re.compile(
    r"creative\s+commons\s+(?:zero|cc0)\s+1\.[0o]\s+universal|"
    r"cc0\s+1\.0\s+universal|"
    r"creativecommons\.org/publicdomain/zero/1\.0|"
    r"spdx-license-identifier:\s*cc0-1\.0",
    re.I,
)
_DUAL_APACHE_GPL_RE = re.compile(
    r"spdx-license-identifier:\s*apache-2\.0\s+or\s+gpl-2\.0(?:-only|-or-later)?|"
    r"free\s+to\s+choose\s+one\s+of\s+the\s+provided\s+licenses",
    re.I,
)


def verify_license_text(text: str, *, mode: str = "permissive", companion_apache_text: str = "") -> str | None:
    """Strictly classify and verify upstream licence text; return canonical licence ID or None.

    Fail-closed: rejects NC, ND, SA, GPL/AGPL/LGPL, DRL, Elastic, BSL, Community Spec, and
    proprietary texts. Permits classic BSD-3-Clause 'All rights reserved.' copyright header
    ONLY when paired with the full BSD redistribution + non-endorsement clauses.
    """
    if not text or len(text.strip()) < 20:
        return None
    if _DISALLOWED_STRICT_RE.search(text):
        return None

    has_bsd3 = bool(_BSD3_RE.search(text) and _BSD_ENDORSE_RE.search(text))
    if _ALL_RIGHTS_RESERVED_RE.search(text) and not has_bsd3:
        return None

    if mode == "dual-apache-2.0-or-gpl-2.0":
        if not _DUAL_APACHE_GPL_RE.search(text):
            return None
        if not companion_apache_text or _DISALLOWED_STRICT_RE.search(companion_apache_text):
            return None
        if _GPL_RE.search(companion_apache_text) or _SA_RE.search(companion_apache_text):
            return None
        if not _APACHE2_RE.search(companion_apache_text):
            return None
        return "apache-2.0"

    if _GPL_RE.search(text) or _SA_RE.search(text):
        return None

    if mode == "apache-2.0":
        return "apache-2.0" if _APACHE2_RE.search(text) else None
    if mode == "mit":
        return "mit" if _MIT_RE.search(text) else None
    if mode == "bsd-3-clause":
        return "bsd-3-clause" if has_bsd3 else None
    if mode == "cc-by-4.0":
        return "cc-by-4.0" if _CCBY4_RE.search(text) else None
    if mode == "cc0-1.0":
        return "cc0-1.0" if _CC0_RE.search(text) else None
    if mode == "permissive":
        if _APACHE2_RE.search(text):
            return "apache-2.0"
        if _MIT_RE.search(text):
            return "mit"
        if has_bsd3:
            return "bsd-3-clause"
        if _CC0_RE.search(text):
            return "cc0-1.0"
        if _CCBY4_RE.search(text):
            return "cc-by-4.0"
        return None

    raise ValueError(f"Unknown licence verification mode: {mode!r}")


def verify_repo_dir_license(repo_dir: Path, *, mode: str) -> tuple[str | None, str]:
    """Verify root LICENSE/COPYING file(s) inside an extracted repo directory."""
    if not repo_dir.is_dir():
        return None, ""
    primary_names = (
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "License.md",
        "license.md",
        "COPYING",
        "COPYING.txt",
    )
    primary_texts: list[str] = []
    for name in primary_names:
        p = repo_dir / name
        if p.is_file():
            primary_texts.append(p.read_text(encoding="utf-8", errors="replace")[:50_000])
    companion = ""
    for cname in ("LICENSE-Apache-2.0", "LICENSE-APACHE"):
        cp = repo_dir / cname
        if cp.is_file():
            companion = cp.read_text(encoding="utf-8", errors="replace")[:50_000]
            break
    joined = "\n\n".join(primary_texts)
    if not joined:
        return None, ""
    lic = verify_license_text(joined, mode=mode, companion_apache_text=companion)
    return lic, joined


# ================================================================================================
# HTTP / ARCHIVE HELPERS
# ================================================================================================


def download_file(url: str, dest: Path, *, log=print, tries: int = 4, timeout: int = 240) -> Path:
    """Download `url` to `dest` atomically with retries; skips if non-empty file exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with tmp.open("wb") as fh:
                    shutil.copyfileobj(resp, fh, length=1 << 20)
            tmp.replace(dest)
            log(f"  downloaded {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            return dest
        except Exception as exc:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            if attempt + 1 >= tries:
                raise
            wait = 2 * (2**attempt)
            log(f"  retry {attempt + 1}/{tries} for {url}: {exc} (sleeping {wait}s)")
            time.sleep(wait)
    return dest


def fetch_github_tarball_subset(
    repo: str,
    branch: str,
    dest_dir: Path,
    *,
    include_prefixes: tuple[str, ...],
    include_exts: tuple[str, ...],
    exclude_parts: tuple[str, ...],
    max_files: int | None = None,
    max_member_bytes: int = 2_000_000,
    log=print,
) -> Path:
    """Stream HEAD tarball from `codeload.github.com` and extract ONLY root LICENSE* + matching text files."""
    marker = dest_dir / ".extracted.ok"
    if marker.exists() and dest_dir.is_dir():
        return dest_dir
    tmp_dir = dest_dir.with_name(dest_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{branch}"
    log(f"  fetching tarball {repo}@{branch}...")
    tar_path = dest_dir.with_suffix(".tar.gz")
    download_file(url, tar_path, log=log, timeout=360)

    extracted_content = 0
    excl_lower = tuple(p.lower() for p in exclude_parts)
    ext_lower = tuple(e.lower() for e in include_exts)

    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            if len(parts) < 2:
                continue
            rel = PurePosixPath(*parts[1:])
            rel_str = rel.as_posix()
            name_low = rel.name.lower()

            is_root_lic = len(rel.parts) == 1 and (
                name_low.startswith("license") or name_low.startswith("copying") or name_low.startswith("notice")
            )
            if not is_root_lic:
                if max_files is not None and extracted_content >= max_files:
                    continue
                if member.size <= 0 or member.size > max_member_bytes:
                    continue
                if not any(rel_str.lower().endswith(ext) for ext in ext_lower):
                    continue
                if include_prefixes and not any(
                    (pref == "" and len(rel.parts) >= 1) or rel_str.startswith(pref) for pref in include_prefixes
                ):
                    continue
                lower_parts = [p.lower() for p in rel.parts]
                if any(any(ex == lp or (ex.endswith("-") and lp.startswith(ex)) for ex in excl_lower) for lp in lower_parts):
                    continue

            out_path = tmp_dir / rel_str
            try:
                out_path.resolve().relative_to(tmp_dir.resolve())
            except ValueError:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            with fobj, out_path.open("wb") as out_fh:
                shutil.copyfileobj(fobj, out_fh)
            if not is_root_lic:
                extracted_content += 1

    tar_path.unlink(missing_ok=True)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    tmp_dir.replace(dest_dir)
    marker.write_text(f"{repo}@{branch} extracted={extracted_content} at={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    log(f"  extracted {extracted_content:,} text file(s) from {repo}")
    return dest_dir


# ================================================================================================
# TEXT CLEANING & FORMATTERS
# ================================================================================================

_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_MD_BADGE_RE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.I)
_HTML_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|svg|header|footer|nav)\b[^>]*>.*?</\1>", re.I | re.S)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_HTML_BLOCK_TAG_RE = re.compile(r"</?(?:p|div|section|article|h[1-6]|li|tr|br|hr|pre|blockquote)\b[^>]*>", re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_GO_DOC_RE = re.compile(r"((?://[^\n]*\n)+)(?:package\s+\w+|type\s+\w+\s+struct\s*\{[^}]*\}|func\s+[^\n{]+)?", re.M)


def clean_markdown(text: str) -> str:
    """Strip YAML frontmatter, badges, HTML comments/img tags while preserving technical prose/code/tables."""
    s = text.replace("\r\n", "\n")
    s = _YAML_FRONTMATTER_RE.sub("", s, count=1)
    s = _HTML_COMMENT_RE.sub("", s)
    s = _MD_BADGE_RE.sub("", s)
    s = _HTML_IMG_RE.sub("", s)
    s = _MULTI_BLANK_RE.sub("\n\n", s)
    return s.strip()


def clean_html_to_text(raw_html: str) -> str:
    """Convert a CISA advisory HTML page into clean readable plain text."""
    s = raw_html.replace("\r\n", "\n")
    # Narrow to <main> if present to drop boilerplate chrome.
    m = re.search(r"<main\b[^>]*>(.*?)</main>", s, re.I | re.S)
    if m:
        s = m.group(1)
    s = _HTML_SCRIPT_STYLE_RE.sub(" ", s)
    s = _HTML_COMMENT_RE.sub(" ", s)
    s = _HTML_BLOCK_TAG_RE.sub("\n", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in s.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def extract_go_packet_docs(src: str) -> str:
    """Extract package/type/func doc comments and struct definitions from Go packet-layer files."""
    blocks: list[str] = []
    for m in _GO_DOC_RE.finditer(src):
        block = m.group(0).strip()
        # Skip license-only headers at top of file.
        if len(block) < 40 or ("Copyright" in block and "struct" not in block and "func" not in block):
            continue
        blocks.append(block)
    return "\n\n".join(blocks).strip()


def _parse_year(ts: str | None) -> int | None:
    if ts and len(ts) >= 4 and ts[:4].isdigit():
        return int(ts[:4])
    return None


def dedup_items(items: list[tuple[str, int | None]]) -> list[tuple[str, int | None]]:
    """Deduplicate formatted items deterministically by normalized SHA-256 content hash."""
    seen: set[str] = set()
    out: list[tuple[str, int | None]] = []
    for text, yr in items:
        clean = (text or "").strip()
        if len(clean) < MIN_DOC_CHARS:
            continue
        h = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append((clean, yr))
    return out


# ================================================================================================
# VOLUME PACKER
# ================================================================================================


@dataclass
class VolumeMeta:
    doc_id: str
    source: str
    title: str
    author: str
    licence_id: str
    wing: str
    published_year: int | None
    chars: int
    bytes_len: int
    sha1: str
    sha256: str
    origin_url: str
    path: Path


def _volume_header(source: str, title: str, extra_license_block: str = "") -> str:
    m = SOURCE_META[source]
    lines = [
        f"# {title}",
        f"Source: {m['name']} ({m['url']})",
        f"Licence: {m['licence_id']} — {m['rights_raw']}",
        f"Snapshot: {SNAPSHOT_DATE}",
    ]
    if extra_license_block:
        lines.append("")
        lines.append(extra_license_block.strip())
    lines.append("")
    return "\n".join(lines) + "\n"


def pack_documents_to_volumes(
    source: str,
    items: list[tuple[str, int | None]],
    *,
    out_dir: Path,
    extra_license_block: str = "",
    target_chars: int = TARGET_VOLUME_CHARS,
    dry_run: bool = False,
) -> list[VolumeMeta]:
    """Deduplicate and pack `(formatted_text, published_year)` items into deterministic ~3.8 MB volumes."""
    deduped = dedup_items(items)
    meta = SOURCE_META[source]
    prefix = meta["prefix"]
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[tuple[list[str], list[int]]] = []
    cur_texts: list[str] = []
    cur_years: list[int] = []
    cur_len = 0

    for clean, yr in deduped:
        add_len = len(clean) + len(SEP)
        if cur_texts and cur_len + add_len > target_chars:
            chunks.append((cur_texts, cur_years))
            cur_texts, cur_years, cur_len = [], [], 0
        cur_texts.append(clean)
        if yr is not None:
            cur_years.append(yr)
        cur_len += add_len
    if cur_texts:
        chunks.append((cur_texts, cur_years))

    volumes: list[VolumeMeta] = []
    for idx, (texts, years) in enumerate(chunks, start=1):
        doc_id = f"{prefix}{idx:04d}"
        title = f"{meta['name']} · volume {idx}"
        header = _volume_header(source, title, extra_license_block=extra_license_block)
        body = header + SEP.join(texts) + "\n"
        raw = body.encode("utf-8")
        sha1 = hashlib.sha1(raw).hexdigest()
        sha256 = hashlib.sha256(raw).hexdigest()
        pub_year = max(years) if years else None
        path = out_dir / f"{doc_id}.txt"
        if not dry_run:
            path.write_bytes(raw)
        volumes.append(
            VolumeMeta(
                doc_id=doc_id,
                source=source,
                title=title,
                author=meta["author"],
                licence_id=meta["licence_id"],
                wing=meta["wing"],
                published_year=pub_year,
                chars=len(body),
                bytes_len=len(raw),
                sha1=sha1,
                sha256=sha256,
                origin_url=meta["url"],
                path=path,
            )
        )

    if not dry_run:
        keep_names = {v.path.name for v in volumes}
        for existing in out_dir.glob(f"{prefix}*.txt"):
            if existing.name not in keep_names:
                existing.unlink(missing_ok=True)
    return volumes


# ================================================================================================
# GENERIC VERIFIED REPO COLLECTION HELPER
# ================================================================================================


def collect_verified_repos(
    stage_dir: Path,
    repos: tuple[dict[str, Any], ...],
    *,
    log=print,
) -> tuple[list[tuple[str, int | None]], list[str]]:
    """Fetch, strictly verify LICENSE, and format text documents for each repo config."""
    items: list[tuple[str, int | None]] = []
    verified_labels: list[str] = []

    for cfg in repos:
        repo = cfg["repo"]
        slug = repo.replace("/", "__")
        dest = stage_dir / slug
        try:
            fetch_github_tarball_subset(
                repo,
                cfg["branch"],
                dest,
                include_prefixes=cfg["include_prefixes"],
                include_exts=cfg["include_exts"],
                exclude_parts=cfg["exclude_parts"],
                max_files=cfg.get("max_files"),
                max_member_bytes=cfg.get("max_member_bytes", 2_000_000),
                log=log,
            )
        except Exception as exc:  # noqa: BLE001
            log(f"  [fetch FAIL] {repo}: {exc}; skipping.")
            continue

        lic, _ = verify_repo_dir_license(dest, mode=cfg["licence_mode"])
        if not lic or lic not in ALLOWED_LICENCE_IDS:
            log(f"  [licence REJECT] {repo}: mode={cfg['licence_mode']} returned {lic!r}; deleting staged files.")
            shutil.rmtree(dest, ignore_errors=True)
            continue

        verified_labels.append(f"{repo} ({lic})")
        go_docs_only = bool(cfg.get("extract_go_docs_only", False))
        count = 0
        for fp in sorted(dest.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(dest).as_posix()
            name_low = fp.name.lower()
            if rel.startswith(".") or name_low.startswith(("license", "copying", "notice")):
                continue
            raw = fp.read_text(encoding="utf-8", errors="replace")
            ext = fp.suffix.lower()
            if ext == ".md":
                body = clean_markdown(raw)
            elif ext == ".go" and go_docs_only:
                body = extract_go_packet_docs(raw)
            else:
                body = raw.strip()
            if len(body) < 120:
                continue
            lang = ext.lstrip(".") or "text"
            if lang == "conf":
                lang = "json"
            hdr = f"## [{repo}] {rel}\nLicence: {lic}\n"
            doc = f"{hdr}\n{body}" if lang in ("md", "rst", "txt") else f"{hdr}\n```{lang}\n{body}\n```"
            items.append((doc, 2026))
            count += 1
        log(f"  [licence OK] {repo} -> {lic} ({count:,} documents)")
    return items, verified_labels


# ================================================================================================
# SOURCE 5: OSV.DEV BULK ADVISORIES + SUPPLY-CHAIN SPECS
# ================================================================================================


def format_osv_record(rec: dict[str, Any], ecosystem: str, licence_id: str) -> tuple[str, int | None] | None:
    """Format one OSV 1.x JSON vulnerability or MAL-* malicious-package advisory."""
    oid = (rec.get("id") or "").strip()
    if not oid:
        return None
    if rec.get("withdrawn"):
        return None
    summary = " ".join((rec.get("summary") or "").split())
    details = (rec.get("details") or "").strip()
    if not summary and len(details) < 30:
        return None
    if len(details) > 2500:
        details = details[:2500] + "\n...[truncated]"

    published = (rec.get("published") or "")[:10]
    modified = (rec.get("modified") or "")[:10]
    yr = _parse_year(published or modified)
    is_mal = oid.startswith("MAL-")

    lines = [f"## [{'MALICIOUS PACKAGE' if is_mal else 'OSV'}] {oid} ({ecosystem})"]
    if summary:
        lines.append(f"Summary: {summary}")
    lines.append(f"Licence: {licence_id} | Published: {published or 'unknown'}")
    aliases = rec.get("aliases") or []
    if aliases:
        lines.append("Aliases: " + ", ".join(str(a) for a in aliases[:10]))

    db_spec = rec.get("database_specific") or {}
    if db_spec.get("severity"):
        lines.append(f"Severity: {db_spec['severity']}")
    cwes = db_spec.get("cwe_ids") or []
    if cwes:
        lines.append("CWEs: " + ", ".join(str(c) for c in cwes[:8]))

    affected_bits: list[str] = []
    for aff in (rec.get("affected") or [])[:6]:
        pkg = aff.get("package") or {}
        pname = pkg.get("name") or ""
        if not pname:
            continue
        ranges_txt = []
        for rng in (aff.get("ranges") or [])[:2]:
            evs = [f"{k}={v}" for ev in (rng.get("events") or [])[:4] for k, v in ev.items()]
            if evs:
                ranges_txt.append(",".join(evs))
        affected_bits.append(f"{pname} ({'; '.join(ranges_txt)})" if ranges_txt else pname)
    if affected_bits:
        lines.append("Affected: " + " | ".join(affected_bits))

    if details:
        lines.append("")
        lines.append(details)

    refs = [str(r.get("url")) for r in (rec.get("references") or []) if r.get("url")][:5]
    if refs:
        lines.append("References: " + " | ".join(refs))

    return ("\n".join(lines), yr)


def fetch_and_parse_supply_chain(stage_dir: Path, *, log=print) -> tuple[list[tuple[str, int | None]], str]:
    items: list[tuple[str, int | None]] = []
    verified_notes: list[str] = []

    for feed in OSV_FEEDS:
        eco = feed["ecosystem"]
        slug = eco.replace(".", "_")
        lic_path = download_file(feed["license_url"], stage_dir / f"LICENSE-{slug}.txt", log=log, timeout=60)
        lic_text = lic_path.read_text(encoding="utf-8", errors="replace")
        verified = verify_license_text(lic_text, mode=feed["license_mode"])
        if verified != feed["expected_licence"]:
            log(f"  [licence REJECT] OSV {eco}: expected {feed['expected_licence']}, got {verified!r}; skipping.")
            continue

        zip_path = download_file(feed["url"], stage_dir / f"osv-{slug}.zip", log=log, timeout=360)
        eco_items: list[tuple[str, int | None]] = []
        mal_names: list[str] = []
        other_names: list[str] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.endswith(".json"):
                    continue
                if nm.startswith("MAL-") or "/MAL-" in nm:
                    mal_names.append(nm)
                else:
                    other_names.append(nm)
            # Prioritize MAL-* malicious package advisories first, then newest/alphabetical GHSA/RUSTSEC/GO.
            max_items = int(feed["max_items"])
            chosen = mal_names[:max_items]
            rem = max(0, max_items - len(chosen))
            if rem:
                chosen.extend(other_names[-rem:])
            for nm in chosen:
                try:
                    rec = json.loads(zf.read(nm).decode("utf-8", errors="replace"))
                except Exception:  # noqa: BLE001
                    continue
                # In npm all.zip, GHSA records are CC-BY-4.0 while MAL-* are Apache-2.0.
                rec_lic = "apache-2.0" if str(rec.get("id", "")).startswith("MAL-") and eco in ("npm", "PyPI") else verified
                formatted = format_osv_record(rec, eco, rec_lic)
                if formatted is not None:
                    eco_items.append(formatted)
        items.extend(eco_items)
        verified_notes.append(f"OSV/{eco} ({verified}, {len(eco_items):,} advisories, {len(mal_names):,} MAL-* available)")
        log(f"  [licence OK] OSV {eco} -> {verified} ({len(eco_items):,} formatted; {len(mal_names):,} MAL-* in feed)")

    spec_items, spec_labels = collect_verified_repos(stage_dir, SUPPLY_CHAIN_SPEC_REPOS, log=log)
    items.extend(spec_items)
    verified_notes.extend(spec_labels)
    if not items:
        raise RuntimeError("No supply-chain advisories or specs passed licence verification.")
    lic_block = (
        "Verified permissive upstreams: " + "; ".join(verified_notes) + ".\n"
        "Explicitly excluded: slsa-framework/slsa (Community Specification License 1.0)."
    )
    return items, lic_block


# ================================================================================================
# SOURCE 6: CISA KEV + CYBERSECURITY/ICS ADVISORIES + CSAF 2.0 (US GOV PUBLIC DOMAIN)
# ================================================================================================


def format_kev_entry(kev: dict[str, Any]) -> tuple[str, int | None]:
    cve_id = kev.get("cveID", "")
    added = kev.get("dateAdded", "")
    lines = [
        f"## CISA KEV: {cve_id} — {kev.get('vulnerabilityName', '')}".strip(" —"),
        f"Vendor/Product: {kev.get('vendorProject', '')} / {kev.get('product', '')}",
        f"Date Added: {added} | Due Date: {kev.get('dueDate', '')} | Ransomware Use: {kev.get('knownRansomwareCampaignUse', 'Unknown')}",
        "",
        (kev.get("shortDescription") or "").strip(),
    ]
    if kev.get("requiredAction"):
        lines.append(f"Required Action: {kev['requiredAction']}")
    if kev.get("notes"):
        lines.append(f"Notes: {kev['notes']}")
    cwes = kev.get("cwes") or []
    if cwes:
        lines.append(f"CWE: {', '.join(str(c) for c in cwes)}")
    return ("\n".join(lines), _parse_year(added))


def format_csaf_advisory(doc: dict[str, Any], sector: str) -> tuple[str, int | None] | None:
    """Format one OASIS CSAF 2.0 JSON advisory published by CISA (Public Domain)."""
    meta = doc.get("document") or {}
    tracking = meta.get("tracking") or {}
    tid = (tracking.get("id") or "").strip()
    title = (meta.get("title") or "").strip()
    if not tid and not title:
        return None
    pub = (tracking.get("initial_release_date") or tracking.get("current_release_date") or "")[:10]
    yr = _parse_year(pub)

    lines = [f"## CISA CSAF ({sector}): {tid} — {title}".strip(" —")]
    if pub:
        lines.append(f"Published: {pub} | Category: {meta.get('category', '')}")

    notes = meta.get("notes") or []
    for n in notes[:6]:
        ntitle = n.get("title") or n.get("category") or "Note"
        ntext = " ".join((n.get("text") or "").split())
        if ntext:
            lines.append(f"### {ntitle}\n{ntext[:1500]}")

    for v in (doc.get("vulnerabilities") or [])[:12]:
        cve = v.get("cve") or ""
        vtitle = v.get("title") or ""
        cwe = (v.get("cwe") or {}).get("id") or ""
        vheader = f"- Vulnerability: {cve}" + (f" ({cwe})" if cwe else "") + (f" — {vtitle}" if vtitle else "")
        lines.append(vheader)
        for rem in (v.get("remediations") or [])[:3]:
            rdet = " ".join((rem.get("details") or "").split())
            if rdet:
                lines.append(f"  Remediation: {rdet[:500]}")
        for s in (v.get("scores") or [])[:1]:
            c3 = s.get("cvss_v3") or {}
            if c3.get("baseScore"):
                lines.append(f"  CVSS 3.x: {c3.get('baseScore')} {c3.get('baseSeverity', '')} {c3.get('vectorString', '')}")

    refs = [str(r.get("url")) for r in (meta.get("references") or []) if r.get("url")][:5]
    if refs:
        lines.append("References: " + " | ".join(refs))

    return ("\n".join(lines), yr)


def _fetch_text_url(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_and_parse_cisa(
    stage_dir: Path,
    *,
    max_html_advisories: int = 60,
    max_csaf_per_sector: int = 250,
    log=print,
) -> tuple[list[tuple[str, int | None]], str]:
    items: list[tuple[str, int | None]] = []

    # 1. CISA KEV JSON catalog
    kev_path = download_file(CISA_KEV_URL, stage_dir / "known_exploited_vulnerabilities.json", log=log, timeout=90)
    kev_data = json.loads(kev_path.read_text(encoding="utf-8"))
    kev_list = kev_data.get("vulnerabilities") or []
    for v in kev_list:
        if v.get("cveID"):
            items.append(format_kev_entry(v))
    log(f"  loaded CISA KEV catalog: {len(kev_list):,} entries")

    # 2. CISA RSS feeds + full HTML advisories
    seen_links: set[str] = set()
    rss_links: list[tuple[str, str, str]] = []
    for label, rss_url in CISA_RSS_FEEDS:
        try:
            xml_txt = _fetch_text_url(rss_url, timeout=25)
            root = ET.fromstring(xml_txt)
            for it in root.findall("./channel/item"):
                link = (it.findtext("link") or "").strip()
                title = (it.findtext("title") or "").strip()
                pub = (it.findtext("pubDate") or "").strip()
                if link and link not in seen_links:
                    seen_links.add(link)
                    rss_links.append((label, title, link))
                desc = clean_html_to_text(it.findtext("description") or "")
                if title and len(desc) >= 60:
                    items.append((f"## CISA {label}: {title}\nDate: {pub}\nURL: {link}\n\n{desc}", _parse_year(pub) or 2026))
        except Exception as exc:  # noqa: BLE001
            log(f"  WARNING: RSS {label} failed: {exc}")

    to_fetch = rss_links[:max_html_advisories]
    html_ok = 0
    if to_fetch:
        def _dl_adv(entry: tuple[str, str, str]) -> tuple[str, int | None] | None:
            label, title, link = entry
            try:
                raw_html = _fetch_text_url(link, timeout=20)
                text = clean_html_to_text(raw_html)
                if len(text) < 200:
                    return None
                if len(text) > 25_000:
                    text = text[:25_000] + "\n...[truncated]"
                return (f"## CISA Advisory [{label}]: {title}\nURL: {link}\n\n{text}", 2026)
            except Exception:  # noqa: BLE001
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for res in pool.map(_dl_adv, to_fetch):
                if res is not None:
                    items.append(res)
                    html_ok += 1
    log(f"  fetched CISA HTML advisories: {html_ok}/{len(to_fetch)}")

    # 3. cisagov/CSAF 2.0 machine-readable JSON advisories (IT & OT)
    csaf_ok = 0
    for sector, idx_url in CISA_CSAF_INDEXES:
        try:
            idx_txt = _fetch_text_url(idx_url, timeout=30)
            rels = [ln.strip() for ln in idx_txt.splitlines() if ln.strip().endswith(".json")]
            # index.txt is newest-first; grab top N for each sector.
            targets = rels[:max_csaf_per_sector]
        except Exception as exc:  # noqa: BLE001
            log(f"  WARNING: CSAF index {sector} failed: {exc}")
            continue

        def _dl_csaf(rel: str, sec: str = sector) -> tuple[str, int | None] | None:
            url = CISA_CSAF_RAW_BASE.format(sector=sec, rel=rel)
            try:
                doc = json.loads(_fetch_text_url(url, timeout=20))
                return format_csaf_advisory(doc, sec)
            except Exception:  # noqa: BLE001
                return None

        sector_ok = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for res in pool.map(_dl_csaf, targets):
                if res is not None:
                    items.append(res)
                    sector_ok += 1
        csaf_ok += sector_ok
        log(f"  fetched CISA CSAF {sector}: {sector_ok}/{len(targets)} advisories")

    lic_block = (
        f"US Federal Government Public Domain (17 U.S.C. § 105). "
        f"Includes CISA KEV ({len(kev_list):,} entries), {html_ok} CISA HTML advisories/alerts, "
        f"and {csaf_ok} cisagov/CSAF 2.0 IT/OT advisories."
    )
    return items, lic_block


# ================================================================================================
# POSTGRES REGISTRATION & CLOUD EXPORT (EXACT MATCH TO WAVE-1)
# ================================================================================================

_UPSERT_SOURCE_SQL = """
INSERT INTO library.sources (
    id, name, publisher, publisher_key, licence_id, is_mixed_licence,
    licence_notes, rights_raw, wing, nation, status, kind, origin_kind,
    adapter, holds, access, after_rule, url, how, unsigned
) VALUES (
    :id, :name, :publisher, :publisher_key, :licence_id, :is_mixed_licence,
    :licence_notes, :rights_raw, :wing, :nation, :status, :kind, :origin_kind,
    :adapter, :holds, :access, :after_rule, :url, :how, :unsigned
)
ON CONFLICT (id) DO UPDATE SET
    name = EXCLUDED.name,
    publisher = EXCLUDED.publisher,
    licence_id = EXCLUDED.licence_id,
    is_mixed_licence = EXCLUDED.is_mixed_licence,
    licence_notes = EXCLUDED.licence_notes,
    rights_raw = EXCLUDED.rights_raw,
    wing = EXCLUDED.wing,
    nation = EXCLUDED.nation,
    status = EXCLUDED.status,
    adapter = EXCLUDED.adapter,
    holds = EXCLUDED.holds,
    access = EXCLUDED.access,
    after_rule = EXCLUDED.after_rule,
    url = EXCLUDED.url,
    how = EXCLUDED.how,
    unsigned = EXCLUDED.unsigned,
    updated_at = now()
"""

_UPSERT_DOC_SQL = """
INSERT INTO library.documents (
    id, source, title, author, language, family, text, chars, bytes, sha1,
    fetched_at, "set", nation, rights, sha256, filetype, licence_id, wing
) VALUES (
    :id, :source, :title, :author, 'en', '', :text, :chars, :bytes, :sha1,
    :fetched_at, 'modern', :nation, :rights, :sha256, 'text', :licence_id, :wing
)
ON CONFLICT (id) DO UPDATE SET
    source = EXCLUDED.source,
    title = EXCLUDED.title,
    author = EXCLUDED.author,
    text = EXCLUDED.text,
    chars = EXCLUDED.chars,
    bytes = EXCLUDED.bytes,
    sha1 = EXCLUDED.sha1,
    fetched_at = EXCLUDED.fetched_at,
    "set" = EXCLUDED."set",
    nation = EXCLUDED.nation,
    rights = EXCLUDED.rights,
    sha256 = EXCLUDED.sha256,
    filetype = EXCLUDED.filetype,
    licence_id = EXCLUDED.licence_id,
    wing = EXCLUDED.wing
"""

_UPSERT_META_SQL = """
INSERT INTO library.document_metadata (document_id, published_year)
VALUES (:document_id, :published_year)
ON CONFLICT (document_id) DO UPDATE SET
    published_year = COALESCE(EXCLUDED.published_year, library.document_metadata.published_year)
"""


def validate_db_licences(sources: list[str], *, log=print) -> None:
    """Confirm every source's `licence_id` exists in `library.licences` with zero NC/ND posture."""
    from sqlalchemy import text as sql

    from nothingup.viable import store

    wanted = sorted({SOURCE_META[s]["licence_id"] for s in sources})
    for lid in wanted:
        if lid not in ALLOWED_LICENCE_IDS:
            raise RuntimeError(f"Licence {lid!r} is not in ALLOWED_LICENCE_IDS.")
    with store.session() as s:
        rows = (
            s.execute(
                sql("SELECT id, posture, readable_on_site FROM library.licences WHERE id = ANY(:ids)"),
                {"ids": wanted},
            )
            .mappings()
            .all()
        )
    found = {r["id"]: r for r in rows}
    for lid in wanted:
        row = found.get(lid)
        if not row:
            raise RuntimeError(f"Licence {lid!r} missing from library.licences.")
        if row["posture"] not in ("commercial_clean", "commercial_attributed"):
            raise RuntimeError(f"Licence {lid!r} has non-commercial posture {row['posture']!r}.")
        if not row["readable_on_site"]:
            raise RuntimeError(f"Licence {lid!r} is not readable_on_site.")
    summary_str = ", ".join(f"{k}={found[k]['posture']}" for k in wanted)
    log(f"Verified DB licence rows: {summary_str}")


def register_source_and_volumes(source: str, volumes: list[VolumeMeta], *, log=print) -> None:
    """Upsert `library.sources` + `library.documents` (+ optional `published_year`), removing stale IDs."""
    from sqlalchemy import text as sql

    from nothingup.viable import store

    m = SOURCE_META[source]
    src_row = {k: v for k, v in m.items() if k not in ("prefix", "author")}
    src_row["id"] = source
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    doc_rows = [
        {
            "id": v.doc_id,
            "source": source,
            "title": v.title,
            "author": v.author,
            "text": f"published {v.published_year or SNAPSHOT_DATE[:4]}; {v.origin_url}",
            "chars": v.chars,
            "bytes": v.bytes_len,
            "sha1": v.sha1,
            "fetched_at": fetched_at,
            "nation": m["nation"],
            "rights": m["licence_id"],
            "sha256": v.sha256,
            "licence_id": v.licence_id,
            "wing": v.wing,
        }
        for v in volumes
    ]
    meta_rows = [{"document_id": v.doc_id, "published_year": v.published_year} for v in volumes if v.published_year]
    keep_ids = [v.doc_id for v in volumes]

    with store.session() as s:
        s.execute(sql(_UPSERT_SOURCE_SQL), src_row)
        for i in range(0, len(doc_rows), 200):
            s.execute(sql(_UPSERT_DOC_SQL), doc_rows[i : i + 200])
        if meta_rows:
            for i in range(0, len(meta_rows), 200):
                s.execute(sql(_UPSERT_META_SQL), meta_rows[i : i + 200])
        s.execute(
            sql("DELETE FROM library.documents WHERE source = :source AND id <> ALL(:keep)"),
            {"source": source, "keep": keep_ids},
        )
        s.commit()
    log(f"[{source}] registered {len(doc_rows)} volume(s) in library.documents (licence={m['licence_id']})")


# ================================================================================================
# CLI ORCHESTRATION
# ================================================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ingest Wave-2 commercial-clean security corpora into Nothing Up Library.")
    ap.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help=f"Comma-separated source keys (default: {','.join(DEFAULT_SOURCES)}).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Parse/report stats without writing volumes/DB/cloud.")
    ap.add_argument("--fetch-only", action="store_true", help="Download and stage raw upstream data only.")
    ap.add_argument("--upload", action="store_true", help="Register in Postgres, export zstd-9 Parquet, upload to az://library-private.")
    ap.add_argument("--verify", action="store_true", help="Spot-check uploaded documents straight from az://library-private.")
    ap.add_argument("--full", action="store_true", help="Rewrite Parquet parts from scratch on export.")
    ap.add_argument("--workers", type=int, default=2, help="Upload worker threads per source (default: 2).")
    ap.add_argument("--keep-stage", action="store_true", help="Retain temporary download staging directories after ingest.")
    ap.add_argument(
        "--out-root",
        default="",
        help="Local Parquet staging root (default: <NOTHINGUP_DATA>/library-parquet).",
    )
    ap.add_argument("--log", default="", help="Optional log file path.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import nothingup.corpus  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.corpus import batch_gather, library_cloud
    from nothingup.viable import cloud_env

    cloud_env.default_data_dir()
    args = parse_args(argv)

    log_path = Path(args.log) if args.log else (paths.data_dir() / "logs" / "ingest_ostrom_security_beast_wave2.log")
    log = cloud_env.make_script_logger("ostrom-sec-w2", log_path)

    requested = [s.strip() for s in args.sources.split(",") if s.strip()]
    active_sources: list[str] = []
    for key in requested:
        if key in EXCLUDED_UPSTREAMS:
            log(f"[SKIP] {key}: {EXCLUDED_UPSTREAMS[key]}")
            continue
        if key not in SOURCE_META:
            raise SystemExit(f"Unknown source key: {key!r}. Valid keys: {', '.join(DEFAULT_SOURCES)}")
        active_sources.append(key)

    if not active_sources:
        log("No active sources selected after licence exclusions.")
        return 0

    stage_root = paths.data_dir() / "sources" / "ostrom-security-wave2"
    if not args.dry_run:
        stage_root.mkdir(parents=True, exist_ok=True)
    out_root = Path(args.out_root) if args.out_root else (paths.data_dir() / "library-parquet")
    store_uri = os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", cloud_env.DEFAULT_LIBRARY_PRIVATE_URI)

    log(
        f"Starting Ostrom Security Beast Wave-2 ingestion: sources={active_sources}, "
        f"dry_run={args.dry_run}, fetch_only={args.fetch_only}, upload={args.upload}"
    )

    if not args.dry_run and not args.fetch_only:
        cloud_env.ensure_pg_env(log=log, required=True)
        validate_db_licences(active_sources, log=log)
        if args.upload:
            cloud_env.ensure_library_private_env(store_uri=store_uri, log=log, required=True)

    summary: list[dict[str, Any]] = []
    uploaded_keys: list[str] = []

    for source in active_sources:
        t0 = time.monotonic()
        s_stage = stage_root / source
        s_stage.mkdir(parents=True, exist_ok=True)
        log(f"=== [{source}] (licence={SOURCE_META[source]['licence_id']}, wing={SOURCE_META[source]['wing']}) ===")

        if source == "sec-powershell-sysmon-ccby":
            items, labels = collect_verified_repos(s_stage, POWERSHELL_SYSMON_REPOS, log=log)
            lic_block = "Verified upstreams: " + "; ".join(labels)
        elif source == "sec-linux-os-audit-docs":
            items, labels = collect_verified_repos(s_stage, LINUX_OS_AUDIT_REPOS, log=log)
            lic_block = "Verified upstreams: " + "; ".join(labels)
        elif source == "sec-network-packets-zeek-bsd":
            items, labels = collect_verified_repos(s_stage, NETWORK_PACKETS_REPOS, log=log)
            lic_block = "Verified upstreams: " + "; ".join(labels)
        elif source == "sec-bash-lolbins-mit":
            items, labels = collect_verified_repos(s_stage, BASH_LOLBINS_REPOS, log=log)
            lic_block = (
                "Verified upstreams: " + "; ".join(labels) + "\n"
                "Excluded GPL-3.0 repos: koalaman/shellcheck, LOLBAS-Project/LOLBAS, "
                "GTFOBins/GTFOBins.github.io, infosecB/LOOBins."
            )
        elif source == "sec-supply-chain-osv-ccby":
            items, lic_block = fetch_and_parse_supply_chain(s_stage, log=log)
        elif source == "sec-cisa-kev-advisories-pd":
            items, lic_block = fetch_and_parse_cisa(s_stage, log=log)
        else:
            continue

        if args.fetch_only:
            log(f"[{source}] fetch-only complete ({len(items):,} items staged in {s_stage})")
            continue

        texts_dir = paths.texts_dir(source)
        volumes = pack_documents_to_volumes(
            source,
            items,
            out_dir=texts_dir,
            extra_license_block=lic_block,
            dry_run=args.dry_run,
        )
        total_bytes = sum(v.bytes_len for v in volumes)
        total_mb = total_bytes / 1e6
        total_chars = sum(v.chars for v in volumes)
        log(
            f"[{source}] packed {len(items):,} items -> {len(volumes)} volume(s), "
            f"{total_mb:.2f} MB ({total_chars:,} chars) in {time.monotonic() - t0:.1f}s"
        )

        row: dict[str, Any] = {
            "source": source,
            "licence_id": SOURCE_META[source]["licence_id"],
            "wing": SOURCE_META[source]["wing"],
            "items": len(items),
            "volumes": len(volumes),
            "text_bytes": total_bytes,
            "text_mb": round(total_mb, 2),
            "uploaded_mb": 0.0,
        }

        if not args.dry_run and volumes:
            register_source_and_volumes(source, volumes, log=log)
            if args.upload:
                ex = library_cloud.export_source(
                    source,
                    "private",
                    out_root,
                    full=args.full,
                    log=lambda msg, k=source: log(f"[export:{k}] {msg}"),
                )
                obj_store = library_cloud.tier_store("private")
                up = library_cloud.upload(
                    ex,
                    obj_store,
                    out_root,
                    workers=args.workers,
                    log=lambda msg, k=source: log(f"[upload:{k}] {msg}"),
                )
                library_cloud.record(ex, store_uri=store_uri, uploaded=True)
                library_cloud.prune(ex, obj_store)
                row["uploaded_mb"] = round(up["bytes"] / 1e6, 2)
                row["parquet_parts"] = len(ex.parts)
                row["missing"] = len(ex.missing)
                row["sha1_mismatch"] = len(ex.sha1_mismatch)
                uploaded_keys.append(source)
                log(
                    f"[{source}] CLOUD DONE: {len(ex.index)} vol(s), {len(ex.parts)} part(s), "
                    f"uploaded {row['uploaded_mb']:.2f} MB in {up['seconds']:.1f}s"
                )
        summary.append(row)

        if not args.keep_stage and not args.fetch_only and not args.dry_run:
            shutil.rmtree(s_stage, ignore_errors=True)
            log(f"[{source}] cleaned staging dir {s_stage}")

    if not args.keep_stage and not args.fetch_only and not args.dry_run:
        shutil.rmtree(stage_root, ignore_errors=True)

    verify_failures: list[str] = []
    if args.verify and uploaded_keys and not args.dry_run:
        log(f"Verifying cloud reads across {len(uploaded_keys)} source(s)...")
        verify_failures = batch_gather.verify_cloud_sources(uploaded_keys, log=log)

    if summary:
        log("=== WAVE-2 SUMMARY ===")
        for r in summary:
            log(f"  {r}")
    if verify_failures:
        log(f"VERIFY FAILURES: {verify_failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
