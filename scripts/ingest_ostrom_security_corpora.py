#!/usr/bin/env python3
"""Commercial-clean cybersecurity & detection corpus ingestion for the Nothing Up Library.

Fetches, verifies upstream LICENSE files programmatically, parses into rich technical volumes
(~3.8–4.0 MB each, matching `tool-mcp-spec` / `sci-nist-pubs` / `maths-oeis` conventions),
registers into Azure Postgres (`library.sources`, `library.documents`), exports zstd-9 Parquet
(`library_cloud.export_source`), and uploads to `az://library-private` (`library_cloud.upload` +
`library_cloud.record` + `library_cloud.prune`).

Strict commercial licence purity (`commercial_clean` / `commercial_attributed`, `zero_nc_nd=True`):
  - `sec-mitre-attack-apache` (`permissive-per-file`, wing=`knowledge`):
      Official MITRE ATT&CK STIX JSON (`enterprise-attack.json`, `mobile-attack.json`, `ics-attack.json`)
      from `mitre-attack/attack-stix-data` + CAPEC 2.1 STIX JSON from `mitre/cti`.
      NOTE: MITRE's LICENSE.txt is a custom royalty-free commercial-attributed licence (NOT Apache-2.0):
      it grants research, development, and commercial use provided MITRE's copyright designation and
      license text are reproduced in every copy. Rather than mislabelling it `apache-2.0`, this script
      verifies the grant verbatim, registers `licence_id='permissive-per-file'` (`commercial_attributed`),
      and embeds the full MITRE copyright designation & license text in every volume header.
  - `sec-owasp-ccbysa` (`cc-by-sa-4.0`, wing=`knowledge`):
      Verified CC-BY-SA-4.0 repos: OWASP CheatSheetSeries, OWASP Top 10 for LLM Applications,
      OWASP ASVS, OWASP WSTG, and OWASP MASVS.
  - `sec-nvd-cve-pd` (`public-domain-us-gov`, wing=`knowledge`):
      US Federal Government Public Domain (17 U.S.C. § 105): CISA Known Exploited Vulnerabilities (KEV)
      catalog + NIST NVD CVE 2.0 bulk `.json.gz` feeds (default 2018–2026).
  - `sec-sigma-yara-rules` (`apache-2.0`, wing=`skills`):
      Verified pure Apache-2.0 behavioral/syscall detection & telemetry repos:
        - `falcosecurity/rules` (Apache-2.0: syscall/process/container/file detection rules)
        - `osquery/osquery` (dual Apache-2.0 OR GPL-2.0-only, electing Apache-2.0 + verifying
          `LICENSE-Apache-2.0`: query packs, `.table` schemas, behavioral docs)
        - `trailofbits/osquery-extensions` (Apache-2.0: macOS/Linux behavioral extension queries/docs)
        - `cilium/tetragon` (Apache-2.0: eBPF syscall TracingPolicies & docs)
  - `sec-ietf-security-rfcs`:
      EXPLICITLY SKIPPED. IETF RFC prose is governed by the IETF Trust Legal Provisions (TLP), which
      forbid derivative works outside code components (No-Derivatives), matching Nothing Up's precedent
      in `src/nothingup/corpus/sources/mcp_corpus.py`.

Explicitly EXCLUDED detection rule repos (never ingested):
  - `elastic/detection-rules` (Elastic License 2.0 — not Apache-2.0 / OSI-permissive)
  - `SigmaHQ/sigma` (Detection Rule License DRL 1.1 — custom licence, not in `library.licences`)
  - `Yara-Rules/rules` (GPL-2.0 — copyleft)
  - `Neo23x0/signature-base` (Detection Rule License DRL 1.1)
  - `wazuh/wazuh` (mixed GPL-2.0 / Apache-2.0)

Examples:
    .venv/bin/python scripts/ingest_ostrom_security_corpora.py --dry-run
    .venv/bin/python scripts/ingest_ostrom_security_corpora.py --fetch-only
    .venv/bin/python scripts/ingest_ostrom_security_corpora.py --upload --verify
    .venv/bin/python scripts/ingest_ostrom_security_corpora.py --sources sec-nvd-cve-pd --limit-years 2020-2026 --upload
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nothingup.kernel import paths  # noqa: E402

USER_AGENT = "nothingup-ostrom-security-ingester/1.0 (+https://nothingup.ai)"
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

# Hard denylist documenting repositories explicitly rejected on commercial licence grounds.
EXCLUDED_UPSTREAMS: dict[str, str] = {
    "elastic/detection-rules": "Elastic License 2.0 (source-available, not OSI-permissive / Apache-2.0)",
    "SigmaHQ/sigma": "Detection Rule License (DRL) 1.1 (custom licence, not in library.licences)",
    "Yara-Rules/rules": "GPL-2.0 (copyleft, disallowed in commercial Library)",
    "Neo23x0/signature-base": "Detection Rule License (DRL) 1.1 (custom licence, not in library.licences)",
    "wazuh/wazuh": "Mixed GPL-2.0 / Apache-2.0 repository (excluded to avoid copyleft contamination)",
    "sec-ietf-security-rfcs": (
        "IETF Trust Legal Provisions (TLP) prohibit derivative works of RFC prose outside code components "
        "(matches Nothing Up's exclusion of IETF RFCs in src/nothingup/corpus/sources/mcp_corpus.py)"
    ),
}

DEFAULT_SOURCES: tuple[str, ...] = (
    "sec-mitre-attack-apache",
    "sec-owasp-ccbysa",
    "sec-nvd-cve-pd",
    "sec-sigma-yara-rules",
)

MITRE_ATTACK_FILES: tuple[tuple[str, str], ...] = (
    (
        "enterprise-attack.json",
        "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json",
    ),
    (
        "mobile-attack.json",
        "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/mobile-attack/mobile-attack.json",
    ),
    (
        "ics-attack.json",
        "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/ics-attack/ics-attack.json",
    ),
)
MITRE_ATTACK_LICENSE_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/LICENSE.txt"
MITRE_CAPEC_URL = "https://raw.githubusercontent.com/mitre/cti/master/capec/2.1/stix-capec.json"
MITRE_CAPEC_LICENSE_URL = "https://raw.githubusercontent.com/mitre/cti/master/LICENSE.txt"

CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
NVD_FEED_URL_TEMPLATE = "https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}.json.gz"

OWASP_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "OWASP/CheatSheetSeries",
        "branch": "master",
        "include_prefixes": ("cheatsheets/",),
        "include_exts": (".md",),
        "exclude_parts": ("translations", "assets", "images", "node_modules"),
    },
    {
        "repo": "OWASP/www-project-top-10-for-large-language-model-applications",
        "branch": "main",
        "include_prefixes": ("",),
        "include_exts": (".md",),
        "exclude_parts": (
            "translations",
            "archive",
            "archived",
            "assets",
            "images",
            "node_modules",
            "zh-",
            "ja-",
            "ko-",
            "es-",
            "fr-",
            "de-",
            "pt-",
            "it-",
            "ru-",
            "ar-",
            "hi-",
            "nl-",
            "pl-",
            "tr-",
            "uk-",
            "vi-",
            "id-",
            "th-",
        ),
    },
    {
        "repo": "OWASP/ASVS",
        "branch": "master",
        "include_prefixes": ("5.0/en/", "4.0/en/"),
        "include_exts": (".md",),
        "exclude_parts": ("images", "assets"),
    },
    {
        "repo": "OWASP/wstg",
        "branch": "master",
        "include_prefixes": ("document/",),
        "include_exts": (".md",),
        "exclude_parts": ("images", "assets"),
    },
    {
        "repo": "OWASP/MASVS",
        "branch": "master",
        "include_prefixes": ("Document/", "controls/"),
        "include_exts": (".md", ".yaml"),
        "exclude_parts": ("images", "assets", "translations"),
    },
)

DETECTION_REPOS: tuple[dict[str, Any], ...] = (
    {
        "repo": "falcosecurity/rules",
        "branch": "main",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("rules/", "docs/", ""),
        "include_exts": (".yaml", ".yml", ".md"),
        "exclude_parts": (".github", "tests", "images", "assets", "changelogs"),
    },
    {
        "repo": "osquery/osquery",
        "branch": "master",
        "licence_mode": "dual-apache-2.0-or-gpl-2.0",
        "include_prefixes": ("packs/", "specs/", "docs/"),
        "include_exts": (".conf", ".table", ".md"),
        "exclude_parts": (".github", "images", "assets", "wiki"),
    },
    {
        "repo": "trailofbits/osquery-extensions",
        "branch": "master",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("",),
        "include_exts": (".md", ".sql", ".conf", ".table", ".yaml", ".yml"),
        "exclude_parts": (".github", "images", "assets", "tests", "third_party"),
    },
    {
        "repo": "cilium/tetragon",
        "branch": "main",
        "licence_mode": "apache-2.0",
        "include_prefixes": ("examples/tracingpolicy/", "examples/", "docs/content/en/docs/"),
        "include_exts": (".yaml", ".yml", ".md"),
        "exclude_parts": (".github", "images", "assets", "static", "public"),
    },
)

SOURCE_META: dict[str, dict[str, Any]] = {
    "sec-mitre-attack-apache": {
        "name": "MITRE ATT&CK STIX & CAPEC Threat Knowledge Base",
        "publisher": "The MITRE Corporation",
        "publisher_key": "",
        "licence_id": "permissive-per-file",
        "is_mixed_licence": False,
        "licence_notes": (
            "Custom royalty-free MITRE ATT&CK® / CAPEC™ licence (NOT Apache-2.0): explicitly permits "
            "research, development, and commercial use provided MITRE's copyright designation and licence "
            "text are reproduced in every copy. Verbatim copyright & licence embedded in every volume header. "
            "Mapped to existing `permissive-per-file` (`commercial_attributed`) in `library.licences`."
        ),
        "rights_raw": (
            "© 2026 The MITRE Corporation. This work is reproduced and distributed with the permission "
            "of The MITRE Corporation. Royalty-free commercial-permitted ATT&CK®/CAPEC™ licence."
        ),
        "wing": "knowledge",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-mitre-attack-apache",
        "holds": (
            "Structured MITRE ATT&CK Enterprise/Mobile/ICS STIX 2.1 objects (techniques, sub-techniques, "
            "mitigations, malware, tools, intrusion sets, campaigns, data components) plus CAPEC 2.1 attack patterns"
        ),
        "access": "on disk: data/sources/ostrom-security/sec-mitre-attack-apache (scripts/ingest_ostrom_security_corpora.py)",
        "after_rule": (
            "Ostrom permissive cybersecurity corpus: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic-License content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/mitre-attack/attack-stix-data",
        "how": "STIX 2.1 JSON bulk download + cross-reference resolution + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-mitre-attack-",
        "author": "The MITRE Corporation",
    },
    "sec-owasp-ccbysa": {
        "name": "OWASP Security Guides (Cheat Sheets, LLM Top 10, ASVS, WSTG, MASVS)",
        "publisher": "OWASP Foundation",
        "publisher_key": "",
        "licence_id": "cc-by-sa-4.0",
        "is_mixed_licence": False,
        "licence_notes": (
            "Verified CC-BY-SA-4.0 (`commercial_attributed`, ShareAlike) across every admitted repository's "
            "root LICENSE/LICENSE.md/License.md file. Attribution & licence link embedded in every volume header."
        ),
        "rights_raw": "CC-BY-SA-4.0 (OWASP Foundation)",
        "wing": "knowledge",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-owasp-ccbysa",
        "holds": (
            "OWASP CheatSheetSeries, Top 10 for LLM Applications, ASVS (4.0/5.0), "
            "Web Security Testing Guide (WSTG), and Mobile Application Security Verification Standard (MASVS)"
        ),
        "access": "on disk: data/sources/ostrom-security/sec-owasp-ccbysa (scripts/ingest_ostrom_security_corpora.py)",
        "after_rule": (
            "Ostrom permissive cybersecurity corpus: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic-License content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/OWASP/CheatSheetSeries",
        "how": "GitHub HEAD tarball extract (markdown/yaml + LICENSE verification) + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-owasp-",
        "author": "OWASP Foundation contributors",
    },
    "sec-nvd-cve-pd": {
        "name": "NIST NVD CVE 2.0 & CISA Known Exploited Vulnerabilities (US Gov Public Domain)",
        "publisher": "NIST / CISA (US Federal Government)",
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
        "adapter": "sec-nvd-cve-pd",
        "holds": (
            "CISA Known Exploited Vulnerabilities (KEV) catalog and NIST NVD CVE 2.0 vulnerability advisories "
            "(2018–2026) enriched with CWEs, CVSS vectors, affected CPEs, exploitation notes, and remediation"
        ),
        "access": "on disk: data/sources/ostrom-security/sec-nvd-cve-pd (scripts/ingest_ostrom_security_corpora.py)",
        "after_rule": (
            "Ostrom permissive cybersecurity corpus: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic-License content; US Gov Public Domain bulk feeds"
        ),
        "url": "https://nvd.nist.gov/vuln/data-feeds",
        "how": "Bulk .json.gz + CISA KEV JSON download, structured advisory formatting + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-nvd-cve-",
        "author": "NIST NVD & CISA",
    },
    "sec-sigma-yara-rules": {
        "name": "Apache-2.0 Behavioral & Syscall Detection Rules (Falco, osquery, Trail of Bits, Tetragon)",
        "publisher": "CNCF / osquery / Trail of Bits / Cilium",
        "publisher_key": "",
        "licence_id": "apache-2.0",
        "is_mixed_licence": False,
        "licence_notes": (
            "Pure Apache-2.0 verified programmatically per repo: falcosecurity/rules (Apache-2.0), "
            "osquery/osquery (dual Apache-2.0 OR GPL-2.0-only, electing Apache-2.0 with verified LICENSE-Apache-2.0), "
            "trailofbits/osquery-extensions (Apache-2.0), cilium/tetragon (Apache-2.0). "
            "Explicitly excludes elastic/detection-rules (Elastic License 2.0), SigmaHQ/sigma (DRL 1.1), "
            "Yara-Rules/rules (GPL-2.0), Neo23x0/signature-base (DRL 1.1), and wazuh/wazuh (mixed GPL-2.0)."
        ),
        "rights_raw": "Apache-2.0 (verified per upstream repo LICENSE)",
        "wing": "skills",
        "nation": "",
        "status": "admitted",
        "kind": "bulk",
        "origin_kind": "external",
        "adapter": "sec-sigma-yara-rules",
        "holds": (
            "Falco runtime syscall/process/container detection YAML rules, osquery behavioral query packs "
            "and table schemas, Trail of Bits osquery extensions, and Cilium Tetragon eBPF TracingPolicies"
        ),
        "access": "on disk: data/sources/ostrom-security/sec-sigma-yara-rules (scripts/ingest_ostrom_security_corpora.py)",
        "after_rule": (
            "Ostrom permissive cybersecurity corpus: commercial_clean / commercial_attributed only, "
            "zero NC/ND/GPL/DRL/Elastic-License content; upstream LICENSE files verified programmatically"
        ),
        "url": "https://github.com/falcosecurity/rules",
        "how": "GitHub HEAD tarball extract (rules/specs/docs + LICENSE verification) + ~3.8 MB volume packing",
        "unsigned": True,
        "prefix": "sec-detect-rules-",
        "author": "Falco, osquery, Trail of Bits & Cilium Tetragon contributors",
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
    r"proprietary|noassertion|all\s+rights\s+reserved"
    r")\b",
    re.I,
)
_GPL_RE = re.compile(r"\b(?:gnu\s+general\s+public\s+license|gpl(?:v?\d+(?:\.\d+)?)?)\b", re.I)
_SA_RE = re.compile(r"\b(?:share[\s-]*alike|by[\s_-]*sa)\b", re.I)
_APACHE2_RE = re.compile(
    r"apache\s+license\s*,?\s*version\s+2\.0|apache\s+license\s*\n\s*version\s+2\.0|spdx-license-identifier:\s*apache-2\.0",
    re.I,
)
_MIT_RE = re.compile(r"permission\s+is\s+hereby\s+granted,\s*free\s+of\s+charge|\bmit\s+license\b", re.I)
_BSD3_RE = re.compile(r"redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms", re.I)
_CCBYSA4_RE = re.compile(
    r"attribution[\s-]+sharealike\s+4\.0\s+international|"
    r"creativecommons\.org/licenses/by-sa/4\.0|"
    r"spdx-license-identifier:\s*cc-by-sa-4\.0",
    re.I,
)
_DUAL_APACHE_GPL_RE = re.compile(
    r"spdx-license-identifier:\s*apache-2\.0\s+or\s+gpl-2\.0(?:-only|-or-later)?|"
    r"free\s+to\s+choose\s+one\s+of\s+the\s+provided\s+licenses",
    re.I,
)
_MITRE_COMMERCIAL_RE = re.compile(
    r"mitre\s+corporation.*non-exclusive,\s*royalty-free\s+license.*research,\s*development,\s*and\s+commercial\s+purposes",
    re.I | re.S,
)


def verify_license_text(text: str, *, mode: str = "permissive", companion_apache_text: str = "") -> str | None:
    """Strictly classify and verify upstream licence text; return canonical library licence ID or None.

    Modes:
      - `permissive`: Apache-2.0, MIT, BSD-3-Clause only (rejects SA/GPL/DRL/Elastic/NC/ND).
      - `apache-2.0`: Pure Apache-2.0 only.
      - `dual-apache-2.0-or-gpl-2.0`: Accepts ONLY explicit dual-licence election of Apache-2.0 when
        `companion_apache_text` verifies as full Apache License 2.0.
      - `cc-by-sa-4.0`: Pure CC-BY-SA-4.0 (rejects NC/ND/GPL/Elastic/DRL).
      - `mitre-commercial`: MITRE ATT&CK® / CAPEC™ custom royalty-free commercial-attributed grant
        (maps to `permissive-per-file`, rejecting NC/ND/GPL/SA/DRL/Elastic).
    """
    if not text or len(text.strip()) < 20:
        return None
    if _DISALLOWED_STRICT_RE.search(text):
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

    if _GPL_RE.search(text):
        return None

    if mode == "cc-by-sa-4.0":
        if _CCBYSA4_RE.search(text):
            return "cc-by-sa-4.0"
        return None

    if _SA_RE.search(text):
        return None

    if mode == "mitre-commercial":
        if _MITRE_COMMERCIAL_RE.search(text):
            return "permissive-per-file"
        return None

    if mode == "apache-2.0":
        return "apache-2.0" if _APACHE2_RE.search(text) else None

    if mode == "permissive":
        if _APACHE2_RE.search(text):
            return "apache-2.0"
        if _MIT_RE.search(text):
            return "mit"
        if _BSD3_RE.search(text):
            return "bsd-3-clause"
        return None

    raise ValueError(f"Unknown licence verification mode: {mode!r}")


def verify_repo_dir_license(repo_dir: Path, *, mode: str) -> tuple[str | None, str]:
    """Verify root LICENSE file(s) inside an extracted repo directory. Returns `(licence_id, raw_text)`."""
    if not repo_dir.is_dir():
        return None, ""
    primary_names = ("LICENSE", "LICENSE.md", "LICENSE.txt", "License.md", "license.md", "COPYING")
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
# HTTP / ARCHIVE HELPERS (POLITE, RESUMABLE, STREAMING)
# ================================================================================================


def download_file(url: str, dest: Path, *, log=print, tries: int = 4, timeout: int = 180) -> Path:
    """Download `url` to `dest` atomically with exponential backoff; skips if non-empty file exists."""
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
            wait = 3 * (2**attempt)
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
    log=print,
) -> Path:
    """Download HEAD tarball from `codeload.github.com` and extract only LICENSE* + matching text files."""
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
    download_file(url, tar_path, log=log, timeout=300)

    extracted = 0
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

            # Always extract root LICENSE / NOTICE files for mandatory verification.
            is_root_lic = len(rel.parts) == 1 and (
                name_low.startswith("license") or name_low.startswith("copying") or name_low.startswith("notice")
            )
            if not is_root_lic:
                if member.size <= 0 or member.size > 4_000_000:
                    continue
                if not any(rel_str.endswith(ext) for ext in ext_lower):
                    continue
                if include_prefixes and not any(
                    (pref == "" and len(rel.parts) >= 1) or rel_str.startswith(pref) for pref in include_prefixes
                ):
                    continue
                lower_parts = [p.lower() for p in rel.parts]
                if any(any(ex == lp or (ex.endswith("-") and lp.startswith(ex)) for ex in excl_lower) for lp in lower_parts):
                    continue

            out_path = tmp_dir / rel_str
            # Guard against path traversal.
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
            extracted += 1

    # Remove downloaded tarball once filtered files are safely extracted to keep disk tidy.
    tar_path.unlink(missing_ok=True)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    tmp_dir.replace(dest_dir)
    marker.write_text(f"{repo}@{branch} extracted={extracted} at={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    log(f"  extracted {extracted:,} text/license file(s) from {repo}")
    return dest_dir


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
    """Pack `(formatted_text, published_year)` items into deterministic ~3.8 MB volumes on disk."""
    meta = SOURCE_META[source]
    prefix = meta["prefix"]
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[tuple[list[str], list[int]]] = []
    cur_texts: list[str] = []
    cur_years: list[int] = []
    cur_len = 0

    for text, yr in items:
        clean = (text or "").strip()
        if len(clean) < MIN_DOC_CHARS:
            continue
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

    # Remove stale higher-numbered volume files on disk if volume count decreased.
    if not dry_run:
        keep_names = {v.path.name for v in volumes}
        for existing in out_dir.glob(f"{prefix}*.txt"):
            if existing.name not in keep_names:
                existing.unlink(missing_ok=True)
    return volumes


# ================================================================================================
# SOURCE 1: MITRE ATT&CK STIX 2.1 + CAPEC 2.1
# ================================================================================================


def _ext_id(obj: dict[str, Any], sources: tuple[str, ...]) -> str:
    for ref in obj.get("external_references") or []:
        if ref.get("source_name") in sources and ref.get("external_id"):
            return str(ref["external_id"])
    return ""


def _parse_year(ts: str | None) -> int | None:
    if ts and len(ts) >= 4 and ts[:4].isdigit():
        return int(ts[:4])
    return None


def parse_mitre_stix_bundle(bundle: dict[str, Any], domain_label: str) -> list[tuple[str, int | None]]:
    """Format a MITRE ATT&CK or CAPEC STIX 2.1 bundle into rich technical forensic documents."""
    objects = bundle.get("objects") or []
    by_id: dict[str, dict[str, Any]] = {}
    for o in objects:
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        oid = o.get("id")
        if oid:
            by_id[oid] = o

    # Build relationship adjacency maps.
    mitigations_for: dict[str, list[tuple[str, str]]] = defaultdict(list)
    mitigates_target: dict[str, list[tuple[str, str]]] = defaultdict(list)
    used_by: dict[str, list[tuple[str, str]]] = defaultdict(list)
    uses_tech: dict[str, list[tuple[str, str]]] = defaultdict(list)
    detects_for: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for o in objects:
        if o.get("type") != "relationship" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        rtype = o.get("relationship_type")
        src = by_id.get(o.get("source_ref", ""))
        tgt = by_id.get(o.get("target_ref", ""))
        if not src or not tgt:
            continue
        desc = " ".join((o.get("description") or "").split())
        if rtype == "mitigates":
            mitigations_for[tgt["id"]].append((src.get("name", ""), desc))
            mitigates_target[src["id"]].append((tgt.get("name", ""), desc))
        elif rtype == "uses":
            if tgt.get("type") == "attack-pattern":
                used_by[tgt["id"]].append((src.get("name", ""), desc))
                uses_tech[src["id"]].append((tgt.get("name", ""), desc))
        elif rtype == "detects":
            detects_for[tgt["id"]].append((src.get("name", ""), desc))

    out: list[tuple[str, int | None]] = []
    ext_sources = ("mitre-attack", "mitre-mobile-attack", "mitre-ics-attack", "capec")
    want_types = {
        "attack-pattern",
        "course-of-action",
        "malware",
        "tool",
        "intrusion-set",
        "campaign",
        "x-mitre-data-component",
    }

    for o in sorted(by_id.values(), key=lambda x: (x.get("type", ""), _ext_id(x, ext_sources), x.get("name", ""))):
        otype = o.get("type", "")
        if otype not in want_types:
            continue
        eid = _ext_id(o, ext_sources)
        name = (o.get("name") or "").strip()
        desc = (o.get("description") or "").strip()
        if not name or not desc:
            continue
        yr = _parse_year(o.get("modified") or o.get("created"))

        header = f"## [{domain_label}] {otype.upper()}: {f'{eid} — ' if eid else ''}{name}"
        lines = [header]

        if otype == "attack-pattern":
            tactics = [p.get("phase_name", "") for p in (o.get("kill_chain_phases") or []) if p.get("phase_name")]
            if tactics:
                lines.append(f"Tactics: {', '.join(tactics)}")
            platforms = o.get("x_mitre_platforms") or []
            if platforms:
                lines.append(f"Platforms: {', '.join(str(p) for p in platforms)}")
            perms = o.get("x_mitre_permissions_required") or []
            if perms:
                lines.append(f"Permissions Required: {', '.join(str(p) for p in perms)}")
            data_sources = o.get("x_mitre_data_sources") or []
            if data_sources:
                lines.append(f"Data Sources: {', '.join(str(ds) for ds in data_sources)}")
            # CAPEC-specific fields
            if o.get("x_capec_typical_severity"):
                lines.append(f"Typical Severity: {o['x_capec_typical_severity']}")
            if o.get("x_capec_likelihood_of_attack"):
                lines.append(f"Likelihood of Attack: {o['x_capec_likelihood_of_attack']}")
            cwes = [str(r.get("external_id")) for r in (o.get("external_references") or []) if r.get("source_name") == "cwe" and r.get("external_id")]
            if cwes:
                lines.append(f"Related CWEs: {', '.join(cwes)}")

            lines.append("")
            lines.append("### Description")
            lines.append(desc)

            detection = (o.get("x_mitre_detection") or "").strip()
            det_rels = detects_for.get(o["id"]) or []
            if detection or det_rels:
                lines.append("")
                lines.append("### Detection")
                if detection:
                    lines.append(detection)
                for dc_name, dc_desc in det_rels[:15]:
                    lines.append(f"- {dc_name}: {dc_desc}" if dc_desc else f"- {dc_name}")

            mits = mitigations_for.get(o["id"]) or []
            capec_mits = o.get("x_capec_mitigations") or []
            if mits or capec_mits:
                lines.append("")
                lines.append("### Mitigations")
                for m_name, m_desc in mits[:15]:
                    lines.append(f"- {m_name}: {m_desc}" if m_desc else f"- {m_name}")
                for cm in capec_mits[:15]:
                    lines.append(f"- {cm}")

            procs = used_by.get(o["id"]) or []
            if procs:
                lines.append("")
                lines.append("### Observed Procedure Examples")
                for p_name, p_desc in procs[:15]:
                    lines.append(f"- {p_name}: {p_desc}" if p_desc else f"- {p_name}")

            prereqs = o.get("x_capec_prerequisites") or []
            if prereqs:
                lines.append("")
                lines.append("### Prerequisites")
                for pr in prereqs[:10]:
                    lines.append(f"- {pr}")

        elif otype == "course-of-action":
            lines.append("")
            lines.append(desc)
            tgts = mitigates_target.get(o["id"]) or []
            if tgts:
                lines.append("")
                lines.append("### Mitigated Techniques")
                for t_name, t_desc in tgts[:25]:
                    lines.append(f"- {t_name}: {t_desc}" if t_desc else f"- {t_name}")

        elif otype in ("malware", "tool", "intrusion-set", "campaign"):
            aliases = o.get("aliases") or o.get("x_mitre_aliases") or []
            if aliases:
                lines.append(f"Aliases: {', '.join(str(a) for a in aliases)}")
            platforms = o.get("x_mitre_platforms") or []
            if platforms:
                lines.append(f"Platforms: {', '.join(str(p) for p in platforms)}")
            lines.append("")
            lines.append(desc)
            techs = uses_tech.get(o["id"]) or []
            if techs:
                lines.append("")
                lines.append("### Techniques Used")
                for t_name, t_desc in techs[:25]:
                    lines.append(f"- {t_name}: {t_desc}" if t_desc else f"- {t_name}")

        else:
            lines.append("")
            lines.append(desc)

        refs = [str(r.get("url")) for r in (o.get("external_references") or []) if r.get("url")][:6]
        if refs:
            lines.append("")
            lines.append("References: " + " | ".join(refs))

        out.append(("\n".join(lines), yr))
    return out


def fetch_and_parse_mitre(stage_dir: Path, *, log=print) -> tuple[list[tuple[str, int | None]], str]:
    """Fetch & verify MITRE ATT&CK STIX + CAPEC 2.1 JSON, returning `(items, verbatim_license_block)`."""
    lic_path = download_file(MITRE_ATTACK_LICENSE_URL, stage_dir / "LICENSE-attack.txt", log=log)
    lic_text = lic_path.read_text(encoding="utf-8", errors="replace")
    verified = verify_license_text(lic_text, mode="mitre-commercial")
    if verified != "permissive-per-file":
        raise RuntimeError(f"MITRE ATT&CK LICENSE verification failed (got {verified!r}); refusing to ingest.")
    log(f"  [licence OK] mitre-attack/attack-stix-data -> {verified} (custom royalty-free commercial MITRE grant)")

    items: list[tuple[str, int | None]] = []
    for fname, url in MITRE_ATTACK_FILES:
        fp = download_file(url, stage_dir / fname, log=log)
        bundle = json.loads(fp.read_text(encoding="utf-8"))
        domain = fname.replace(".json", "")
        parsed = parse_mitre_stix_bundle(bundle, domain)
        log(f"  parsed {domain}: {len(parsed):,} STIX objects")
        items.extend(parsed)

    # Also include CAPEC 2.1 if its LICENSE.txt passes the same MITRE commercial grant verification.
    capec_lic_path = download_file(MITRE_CAPEC_LICENSE_URL, stage_dir / "LICENSE-capec.txt", log=log)
    capec_lic_text = capec_lic_path.read_text(encoding="utf-8", errors="replace")
    if verify_license_text(capec_lic_text, mode="mitre-commercial") == "permissive-per-file":
        capec_fp = download_file(MITRE_CAPEC_URL, stage_dir / "stix-capec.json", log=log)
        capec_bundle = json.loads(capec_fp.read_text(encoding="utf-8"))
        capec_parsed = parse_mitre_stix_bundle(capec_bundle, "capec-2.1")
        log(f"  parsed capec-2.1: {len(capec_parsed):,} STIX objects")
        items.extend(capec_parsed)
    else:
        log("  [licence SKIP] mitre/cti CAPEC licence verification failed; skipping CAPEC.")

    license_block = "=== UPSTREAM LICENCE NOTICE (MITRE ATT&CK® / CAPEC™) ===\n" + lic_text.strip()
    return items, license_block


# ================================================================================================
# SOURCE 2: OWASP CC-BY-SA-4.0 GUIDES
# ================================================================================================

_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_MD_BADGE_RE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.I)
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def clean_markdown(text: str) -> str:
    """Clean markdown boilerplate (frontmatter, badges, img tags) while keeping prose/code/tables."""
    s = text.replace("\r\n", "\n")
    s = _YAML_FRONTMATTER_RE.sub("", s, count=1)
    s = _MD_BADGE_RE.sub("", s)
    s = _HTML_IMG_RE.sub("", s)
    s = _MULTI_BLANK_RE.sub("\n\n", s)
    return s.strip()


def fetch_and_parse_owasp(stage_dir: Path, *, log=print) -> tuple[list[tuple[str, int | None]], str]:
    """Fetch & verify CC-BY-SA-4.0 OWASP repos and convert markdown guides into clean text items."""
    items: list[tuple[str, int | None]] = []
    verified_repos: list[str] = []
    for cfg in OWASP_REPOS:
        repo = cfg["repo"]
        slug = repo.replace("/", "__")
        dest = stage_dir / slug
        fetch_github_tarball_subset(
            repo,
            cfg["branch"],
            dest,
            include_prefixes=cfg["include_prefixes"],
            include_exts=cfg["include_exts"],
            exclude_parts=cfg["exclude_parts"],
            log=log,
        )
        lic, _ = verify_repo_dir_license(dest, mode="cc-by-sa-4.0")
        if lic != "cc-by-sa-4.0":
            log(f"  [licence REJECT] {repo}: expected cc-by-sa-4.0, got {lic!r}; removing staging dir.")
            shutil.rmtree(dest, ignore_errors=True)
            continue
        verified_repos.append(repo)
        count = 0
        for fp in sorted(dest.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(dest).as_posix()
            if rel.startswith(".") or rel.lower().startswith(("license", "copying", "notice")):
                continue
            raw = fp.read_text(encoding="utf-8", errors="replace")
            cleaned = clean_markdown(raw) if fp.suffix.lower() == ".md" else raw.strip()
            if len(cleaned) < 200:
                continue
            doc = f"## [{repo}] {rel}\n\n{cleaned}"
            items.append((doc, 2026))
            count += 1
        log(f"  [licence OK] {repo} -> cc-by-sa-4.0 ({count:,} documents)")

    if not verified_repos:
        raise RuntimeError("No OWASP repositories passed CC-BY-SA-4.0 verification.")
    lic_block = (
        "Verified CC-BY-SA-4.0 repositories: " + ", ".join(verified_repos) + ".\n"
        "Creative Commons Attribution-ShareAlike 4.0 International (https://creativecommons.org/licenses/by-sa/4.0/)."
    )
    return items, lic_block


# ================================================================================================
# SOURCE 3: NIST NVD CVE 2.0 + CISA KEV (US GOV PUBLIC DOMAIN)
# ================================================================================================


def parse_year_range(spec: str) -> list[int]:
    """Parse `--limit-years` like `2018-2026` or `2023,2024,2025`."""
    spec = spec.strip()
    if not spec:
        return list(range(2018, 2027))
    if "-" in spec and "," not in spec:
        lo, hi = spec.split("-", 1)
        a, b = int(lo.strip()), int(hi.strip())
        if a > b:
            a, b = b, a
        return list(range(a, b + 1))
    return sorted({int(x.strip()) for x in spec.split(",") if x.strip()})


def _extract_cvss(metrics: dict[str, Any]) -> str:
    for key, label in (
        ("cvssMetricV40", "CVSS 4.0"),
        ("cvssMetricV31", "CVSS 3.1"),
        ("cvssMetricV30", "CVSS 3.0"),
        ("cvssMetricV2", "CVSS 2.0"),
    ):
        arr = metrics.get(key) or []
        if not arr:
            continue
        m = arr[0]
        data = m.get("cvssData") or {}
        score = data.get("baseScore")
        sev = data.get("baseSeverity") or m.get("baseSeverity") or ""
        vec = data.get("vectorString") or ""
        parts = [f"{label}: {score}"]
        if sev:
            parts.append(f"({sev})")
        if vec:
            parts.append(vec)
        return " ".join(parts)
    return ""


def _extract_cpes(configurations: list[dict[str, Any]], max_cpes: int = 16) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for cfg in configurations or []:
        for node in cfg.get("nodes") or []:
            for cm in node.get("cpeMatch") or []:
                if not cm.get("vulnerable", True):
                    continue
                crit = cm.get("criteria") or ""
                if not crit:
                    continue
                parts = crit.split(":")
                if len(parts) >= 6:
                    vendor, prod, ver = parts[3], parts[4], parts[5]
                    label = f"{vendor}/{prod}" + (f":{ver}" if ver not in ("*", "-") else "")
                else:
                    label = crit
                v_end_excl = cm.get("versionEndExcluding")
                v_end_incl = cm.get("versionEndIncluding")
                v_start_incl = cm.get("versionStartIncluding")
                if v_start_incl or v_end_excl or v_end_incl:
                    rng = []
                    if v_start_incl:
                        rng.append(f">={v_start_incl}")
                    if v_end_excl:
                        rng.append(f"<{v_end_excl}")
                    elif v_end_incl:
                        rng.append(f"<={v_end_incl}")
                    label += f" ({' '.join(rng)})"
                if label not in seen_set:
                    seen_set.add(label)
                    seen.append(label)
                    if len(seen) >= max_cpes:
                        return seen
    return seen


def format_nvd_cve(vuln_wrapper: dict[str, Any], kev_map: dict[str, dict[str, Any]]) -> tuple[str, int | None] | None:
    """Format one NVD CVE 2.0 record into a concise, high-signal technical security advisory."""
    cve = vuln_wrapper.get("cve") or {}
    cve_id = (cve.get("id") or "").strip()
    if not cve_id:
        return None
    status = (cve.get("vulnStatus") or "").strip()
    if status.lower() in ("rejected", "received"):
        return None

    descs = cve.get("descriptions") or []
    en_desc = next((d.get("value", "") for d in descs if d.get("lang") == "en"), "")
    en_desc = " ".join((en_desc or "").split())
    if not en_desc or en_desc.startswith("** REJECT **") or en_desc.startswith("** DISPUTED **"):
        if en_desc.startswith("** REJECT **"):
            return None
    if len(en_desc) < 25:
        return None

    published = (cve.get("published") or "")[:10]
    modified = (cve.get("lastModified") or "")[:10]
    yr = _parse_year(published)

    lines = [f"## {cve_id}"]
    meta_bits = []
    if published:
        meta_bits.append(f"Published: {published}")
    if modified and modified != published:
        meta_bits.append(f"Modified: {modified}")
    if status:
        meta_bits.append(f"Status: {status}")
    if meta_bits:
        lines.append(" | ".join(meta_bits))

    cwes: list[str] = []
    for w in cve.get("weaknesses") or []:
        for wd in w.get("description") or []:
            val = (wd.get("value") or "").strip()
            if val and val not in ("NVD-CWE-noinfo", "NVD-CWE-Other") and val not in cwes:
                cwes.append(val)
    if cwes:
        lines.append(f"CWE: {', '.join(cwes)}")

    cvss = _extract_cvss(cve.get("metrics") or {})
    if cvss:
        lines.append(cvss)

    kev = kev_map.get(cve_id)
    if kev:
        lines.append(
            f"ACTIVE EXPLOITATION (CISA KEV): added={kev.get('dateAdded', '')} "
            f"due={kev.get('dueDate', '')} ransomware={kev.get('knownRansomwareCampaignUse', 'Unknown')} "
            f"vendor={kev.get('vendorProject', '')} product={kev.get('product', '')}"
        )

    lines.append("")
    lines.append(en_desc)

    cpes = _extract_cpes(cve.get("configurations") or [])
    if cpes:
        lines.append("Affected CPEs: " + "; ".join(cpes))

    if kev:
        if kev.get("requiredAction"):
            lines.append(f"Remediation (CISA KEV): {kev['requiredAction']}")
        if kev.get("notes"):
            lines.append(f"Exploitation Notes: {kev['notes']}")

    refs = []
    for ref in (cve.get("references") or [])[:6]:
        u = ref.get("url") or ""
        tags = ",".join(ref.get("tags") or [])
        if u:
            refs.append(f"{u} [{tags}]" if tags else u)
    if refs:
        lines.append("References: " + " | ".join(refs))

    return ("\n".join(lines), yr)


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


def fetch_and_parse_nvd(stage_dir: Path, years: list[int], *, log=print) -> tuple[list[tuple[str, int | None]], str]:
    kev_path = download_file(CISA_KEV_URL, stage_dir / "known_exploited_vulnerabilities.json", log=log)
    kev_data = json.loads(kev_path.read_text(encoding="utf-8"))
    kev_list = kev_data.get("vulnerabilities") or []
    kev_map = {v["cveID"]: v for v in kev_list if v.get("cveID")}
    log(f"  loaded CISA KEV catalog: {len(kev_map):,} actively exploited vulnerabilities")

    items: list[tuple[str, int | None]] = [format_kev_entry(v) for v in kev_list if v.get("cveID")]

    for yr in years:
        url = NVD_FEED_URL_TEMPLATE.format(year=yr)
        gz_path = stage_dir / f"nvdcve-2.0-{yr}.json.gz"
        try:
            download_file(url, gz_path, log=log, timeout=300)
        except Exception as exc:  # noqa: BLE001
            log(f"  WARNING: failed to fetch NVD {yr}: {exc}; continuing with other years")
            continue
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        vulns = payload.get("vulnerabilities") or []
        kept = 0
        for vw in vulns:
            formatted = format_nvd_cve(vw, kev_map)
            if formatted is not None:
                items.append(formatted)
                kept += 1
        log(f"  parsed NVD {yr}: {kept:,}/{len(vulns):,} advisories kept")

    lic_block = (
        f"US Federal Government Public Domain (17 U.S.C. § 105). "
        f"Includes CISA KEV ({len(kev_map):,} entries) and NIST NVD CVE 2.0 feeds for years {years[0]}–{years[-1]}."
    )
    return items, lic_block


# ================================================================================================
# SOURCE 4: APACHE-2.0 BEHAVIORAL & SYSCALL DETECTION RULES
# ================================================================================================


def fetch_and_parse_detection_rules(stage_dir: Path, *, log=print) -> tuple[list[tuple[str, int | None]], str]:
    """Fetch & verify Apache-2.0 behavioral/syscall detection repos (Falco, osquery, Trail of Bits, Tetragon)."""
    items: list[tuple[str, int | None]] = []
    verified_repos: list[str] = []

    for cfg in DETECTION_REPOS:
        repo = cfg["repo"]
        slug = repo.replace("/", "__")
        dest = stage_dir / slug
        fetch_github_tarball_subset(
            repo,
            cfg["branch"],
            dest,
            include_prefixes=cfg["include_prefixes"],
            include_exts=cfg["include_exts"],
            exclude_parts=cfg["exclude_parts"],
            log=log,
        )
        lic, _ = verify_repo_dir_license(dest, mode=cfg["licence_mode"])
        if lic != "apache-2.0":
            log(f"  [licence REJECT] {repo}: expected apache-2.0, got {lic!r}; removing staging dir.")
            shutil.rmtree(dest, ignore_errors=True)
            continue
        verified_repos.append(repo)
        count = 0
        for fp in sorted(dest.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(dest).as_posix()
            if rel.startswith(".") or rel.lower().startswith(("license", "copying", "notice")):
                continue
            raw = fp.read_text(encoding="utf-8", errors="replace").strip()
            if fp.suffix.lower() == ".md":
                raw = clean_markdown(raw)
            if len(raw) < 120:
                continue
            lang = fp.suffix.lstrip(".").lower() or "text"
            if lang == "conf":
                lang = "json"
            header = f"## [{repo}] {rel}\nLicence: Apache-2.0\n"
            body = f"{header}\n{raw}" if lang == "md" else f"{header}\n```{lang}\n{raw}\n```"
            items.append((body, 2026))
            count += 1
        log(f"  [licence OK] {repo} -> apache-2.0 ({count:,} rules/specs/docs)")

    if not verified_repos:
        raise RuntimeError("No detection-rule repositories passed Apache-2.0 verification.")
    excluded_note = "; ".join(f"{k} ({v})" for k, v in EXCLUDED_UPSTREAMS.items() if k != "sec-ietf-security-rfcs")
    lic_block = (
        "Verified Apache-2.0 repositories: " + ", ".join(verified_repos) + ".\n"
        "For osquery/osquery (dual-licensed Apache-2.0 OR GPL-2.0-only), Apache-2.0 is elected and verified.\n"
        f"Excluded repos: {excluded_note}."
    )
    return items, lic_block


# ================================================================================================
# POSTGRES REGISTRATION & CLOUD EXPORT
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
    """Confirm every source's `licence_id` is in `library.licences` with a commercial posture."""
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
    ap = argparse.ArgumentParser(description="Ingest commercial-clean cybersecurity corpora into Nothing Up Library.")
    ap.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help=f"Comma-separated source keys (default: {','.join(DEFAULT_SOURCES)}).",
    )
    ap.add_argument(
        "--limit-years",
        default="2018-2026",
        help="Year range/list for NVD CVE 2.0 bulk feeds (default: 2018-2026).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Fetch/parse and report stats without writing volumes/DB/cloud.")
    ap.add_argument("--fetch-only", action="store_true", help="Download and stage raw upstream data only.")
    ap.add_argument("--upload", action="store_true", help="Register in Postgres, export zstd-9 Parquet, upload to az://library-private.")
    ap.add_argument("--verify", action="store_true", help="Spot-check uploaded documents straight from az://library-private.")
    ap.add_argument("--full", action="store_true", help="Rewrite Parquet parts from scratch on export.")
    ap.add_argument("--workers", type=int, default=2, help="Upload worker threads per source (default: 2).")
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

    log_path = Path(args.log) if args.log else (paths.data_dir() / "logs" / "ingest_ostrom_security_corpora.log")
    log = cloud_env.make_script_logger("ostrom-sec", log_path)

    requested = [s.strip() for s in args.sources.split(",") if s.strip()]
    active_sources: list[str] = []
    for key in requested:
        if key == "sec-ietf-security-rfcs":
            log(f"[SKIP] {key}: {EXCLUDED_UPSTREAMS[key]}")
            continue
        if key not in SOURCE_META:
            raise SystemExit(f"Unknown source key: {key!r}. Valid keys: {', '.join(DEFAULT_SOURCES)}")
        active_sources.append(key)

    if not active_sources:
        log("No active sources selected after licence exclusions.")
        return 0

    years = parse_year_range(args.limit_years)
    stage_root = paths.data_dir() / "sources" / "ostrom-security"
    stage_root.mkdir(parents=True, exist_ok=True)
    out_root = Path(args.out_root) if args.out_root else (paths.data_dir() / "library-parquet")
    store_uri = os.environ.get("NOTHINGUP_LIBRARY_PRIVATE", cloud_env.DEFAULT_LIBRARY_PRIVATE_URI)

    log(
        f"Starting Ostrom security corpus ingestion: sources={active_sources}, years={years[0]}-{years[-1]}, "
        f"data_dir={paths.data_dir()}, dry_run={args.dry_run}, fetch_only={args.fetch_only}, upload={args.upload}"
    )
    for ex_repo, ex_reason in EXCLUDED_UPSTREAMS.items():
        log(f"  [policy exclusion] {ex_repo}: {ex_reason}")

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

        if source == "sec-mitre-attack-apache":
            items, lic_block = fetch_and_parse_mitre(s_stage, log=log)
        elif source == "sec-owasp-ccbysa":
            items, lic_block = fetch_and_parse_owasp(s_stage, log=log)
        elif source == "sec-nvd-cve-pd":
            items, lic_block = fetch_and_parse_nvd(s_stage, years, log=log)
        elif source == "sec-sigma-yara-rules":
            items, lic_block = fetch_and_parse_detection_rules(s_stage, log=log)
        else:
            continue

        if args.fetch_only:
            log(f"[{source}] fetch-only complete ({len(items):,} parsed items staged in {s_stage})")
            continue

        texts_dir = paths.texts_dir(source)
        volumes = pack_documents_to_volumes(
            source,
            items,
            out_dir=texts_dir,
            extra_license_block=lic_block,
            dry_run=args.dry_run,
        )
        total_mb = sum(v.bytes_len for v in volumes) / 1e6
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

    verify_failures: list[str] = []
    if args.verify and uploaded_keys and not args.dry_run:
        log(f"Verifying cloud reads across {len(uploaded_keys)} source(s)...")
        verify_failures = batch_gather.verify_cloud_sources(uploaded_keys, log=log)

    if summary:
        log("=== SUMMARY ===")
        for r in summary:
            log(f"  {r}")
    if verify_failures:
        log(f"VERIFY FAILURES: {verify_failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
