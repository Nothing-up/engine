"""Unit tests for scripts/ingest_ostrom_security_beast_wave2.py (zero network or DB required)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest_ostrom_security_beast_wave2.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("ingest_ostrom_security_beast_wave2", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_mod()


class TestLicencePurityGuard:
    def test_all_wave2_sources_present_and_commercial_clean(self):
        expected = {
            "sec-powershell-sysmon-ccby",
            "sec-linux-os-audit-docs",
            "sec-network-packets-zeek-bsd",
            "sec-bash-lolbins-mit",
            "sec-supply-chain-osv-ccby",
            "sec-cisa-kev-advisories-pd",
        }
        assert set(mod.DEFAULT_SOURCES) == expected
        assert set(mod.SOURCE_META.keys()) == expected
        for key, meta in mod.SOURCE_META.items():
            assert meta["licence_id"] in mod.ALLOWED_LICENCE_IDS, key
            assert meta["licence_id"] not in (
                "cc-by-nc",
                "cc-by-nc-4.0",
                "cc-by-nc-nd",
                "cc-by-nc-sa",
                "gpl-2.0",
                "unprovenanced",
                "pending-legal-read",
            )
            assert meta["wing"] in ("knowledge", "skills"), key

    def test_excluded_upstreams_cover_gpl_and_community_spec_repos(self):
        for bad in (
            "koalaman/shellcheck",
            "LOLBAS-Project/LOLBAS",
            "GTFOBins/GTFOBins.github.io",
            "infosecB/LOOBins",
            "OISF/suricata",
            "wireshark/wireshark",
            "systemd/systemd",
            "linux-audit/audit-userspace",
            "secdev/scapy",
            "slsa-framework/slsa",
            "sec-ietf-security-rfcs",
            "elastic/detection-rules",
            "SigmaHQ/sigma",
        ):
            assert bad in mod.EXCLUDED_UPSTREAMS, bad

    def test_accepts_permissive_modes(self):
        apache = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/"
        mit = "MIT License\n\nPermission is hereby granted, free of charge, to any person."
        bsd = (
            "Copyright (c) 2012 Google, Inc. All rights reserved.\n"
            "Redistribution and use in source and binary forms, with or without modification, "
            "are permitted. Neither the name of Google nor the names of its contributors may be used."
        )
        ccby4 = "Creative Commons Attribution 4.0 International\nhttps://creativecommons.org/licenses/by/4.0/"
        cc0 = "Creative Commons Zero 1.0 Universal (CC0 1.0)\nhttps://creativecommons.org/publicdomain/zero/1.0/"

        assert mod.verify_license_text(apache, mode="apache-2.0") == "apache-2.0"
        assert mod.verify_license_text(mit, mode="mit") == "mit"
        assert mod.verify_license_text(bsd, mode="bsd-3-clause") == "bsd-3-clause"
        assert mod.verify_license_text(ccby4, mode="cc-by-4.0") == "cc-by-4.0"
        assert mod.verify_license_text(cc0, mode="cc0-1.0") == "cc0-1.0"
        for sample in (apache, mit, bsd, ccby4, cc0):
            assert mod.verify_license_text(sample, mode="permissive") in mod.ALLOWED_LICENCE_IDS

    def test_rejects_nc_nd_sa_gpl_community_spec_and_proprietary(self):
        bad_samples = [
            "Creative Commons Attribution-NonCommercial 4.0 International",
            "Creative Commons Attribution-NoDerivatives 4.0 International",
            "Creative Commons Attribution-ShareAlike 4.0 International",
            "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007",
            "GNU AFFERO GENERAL PUBLIC LICENSE Version 3",
            "GNU LESSER GENERAL PUBLIC LICENSE Version 2.1",
            "Elastic License 2.0",
            "Detection Rule License (DRL) 1.1",
            "Community Specification License 1.0",
            "Business Source License 1.1",
            "Copyright 2026 Acme Corp. All rights reserved.",
            "short",
        ]
        for text in bad_samples:
            for mode in ("permissive", "apache-2.0", "mit", "bsd-3-clause", "cc-by-4.0", "cc0-1.0"):
                assert mod.verify_license_text(text, mode=mode) is None, (mode, text)

    def test_dual_apache_gpl_requires_verified_apache_companion(self):
        dual = (
            "Free to choose one of the provided licenses.\n"
            "SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only"
        )
        apache = "Apache License\nVersion 2.0, January 2004\nTERMS AND CONDITIONS"
        assert mod.verify_license_text(dual, mode="dual-apache-2.0-or-gpl-2.0") is None
        assert (
            mod.verify_license_text(dual, mode="dual-apache-2.0-or-gpl-2.0", companion_apache_text=apache)
            == "apache-2.0"
        )

    def test_verify_repo_dir_license_copying_bsd3(self, tmp_path: Path):
        (tmp_path / "COPYING").write_text(
            "Copyright (c) 1995-2026 Regents. All rights reserved.\n"
            "Redistribution and use in source and binary forms, with or without modification.\n"
            "Neither the name of the copyright holder may be used to endorse or promote products.",
            encoding="utf-8",
        )
        lic, _ = mod.verify_repo_dir_license(tmp_path, mode="bsd-3-clause")
        assert lic == "bsd-3-clause"


class TestCleanersAndFormatters:
    def test_clean_markdown_strips_frontmatter_comments_badges_imgs(self):
        raw = (
            "---\ntitle: Sysmon\nms.date: 2026-01-01\n---\n"
            "<!-- internal comment -->\n"
            "[![build](https://img)](https://ci)\n"
            "<img src='x.png' />\n\n"
            "# Sysmon v15\n\n\n\nMonitors Event ID 1 process creation."
        )
        out = mod.clean_markdown(raw)
        assert "ms.date" not in out
        assert "internal comment" not in out
        assert "[![build]" not in out
        assert "<img" not in out
        assert out == "# Sysmon v15\n\nMonitors Event ID 1 process creation."

    def test_clean_html_to_text_narrows_to_main_and_unescapes(self):
        raw_html = (
            "<html><head><style>.a{}</style></head><body>"
            "<nav>Site Nav</nav>"
            "<main><h1>AA26-293A</h1><p>IOC: 198.51.100.7 &amp; evil.example</p>"
            "<script>alert(1)</script></main>"
            "<footer>Footer noise</footer></body></html>"
        )
        out = mod.clean_html_to_text(raw_html)
        assert "AA26-293A" in out
        assert "198.51.100.7 & evil.example" in out
        assert "Site Nav" not in out
        assert "Footer noise" not in out
        assert "alert(1)" not in out

    def test_extract_go_packet_docs(self):
        src = (
            "// Copyright 2012 Google, Inc. All rights reserved.\n"
            "// Use of this source code is governed by a BSD-style license.\n\n"
            "// TCP represents a Transmission Control Protocol header.\n"
            "// SrcPort and DstPort identify multiplexed endpoints.\n"
            "type TCP struct { SrcPort uint16 }\n"
        )
        out = mod.extract_go_packet_docs(src)
        assert "Transmission Control Protocol header" in out
        assert "type TCP struct" in out
        assert "BSD-style license" not in out

    def test_format_osv_record_malicious_and_withdrawn(self):
        mal = {
            "id": "MAL-2026-0001",
            "published": "2026-05-12T00:00:00Z",
            "aliases": ["GHSA-xxxx-yyyy-zzzz"],
            "summary": "Malicious postinstall script exfiltrating env vars",
            "details": "The package executes curl | sh inside package.json postinstall.",
            "affected": [
                {
                    "package": {"name": "evil-pkg"},
                    "ranges": [{"events": [{"introduced": "0"}]}],
                }
            ],
            "database_specific": {"severity": "CRITICAL", "cwe_ids": ["CWE-506"]},
            "references": [{"url": "https://osv.dev/vulnerability/MAL-2026-0001"}],
        }
        res = mod.format_osv_record(mal, "npm", "apache-2.0")
        assert res is not None
        text, yr = res
        assert yr == 2026
        assert "[MALICIOUS PACKAGE] MAL-2026-0001 (npm)" in text
        assert "CWE-506" in text
        assert "evil-pkg" in text

        assert mod.format_osv_record({**mal, "withdrawn": "2026-06-01T00:00:00Z"}, "npm", "apache-2.0") is None

    def test_format_csaf_advisory(self):
        doc = {
            "document": {
                "title": "Acme PLC Stack Buffer Overflow",
                "category": "csaf_vex",
                "tracking": {"id": "ICSA-26-100-01", "initial_release_date": "2026-04-10T00:00:00Z"},
                "notes": [{"category": "summary", "title": "Summary", "text": "Remote attackers may execute code."}],
                "references": [{"url": "https://www.cisa.gov/news-events/ics-advisories/icsa-26-100-01"}],
            },
            "vulnerabilities": [
                {
                    "cve": "CVE-2026-11111",
                    "cwe": {"id": "CWE-121"},
                    "title": "Stack-based Buffer Overflow",
                    "remediations": [{"details": "Upgrade firmware to v3.2.1."}],
                    "scores": [{"cvss_v3": {"baseScore": 9.8, "baseSeverity": "CRITICAL", "vectorString": "CVSS:3.1/AV:N"}}],
                }
            ],
        }
        res = mod.format_csaf_advisory(doc, "OT")
        assert res is not None
        text, yr = res
        assert yr == 2026
        assert "CISA CSAF (OT): ICSA-26-100-01" in text
        assert "CVE-2026-11111 (CWE-121)" in text
        assert "Upgrade firmware to v3.2.1." in text


class TestDedupPackerAndCli:
    def test_dedup_and_pack_volumes(self, tmp_path: Path):
        dup_item = ("Event ID 4688 process creation telemetry schema " * 10, 2025)
        item2 = ("Event ID 4104 PowerShell script block logging schema " * 10, 2026)
        vols = mod.pack_documents_to_volumes(
            "sec-powershell-sysmon-ccby",
            [dup_item, dup_item, item2, ("too short", 2026)],
            out_dir=tmp_path,
            extra_license_block="Verified CC-BY-4.0",
            target_chars=600,
        )
        assert len(vols) == 2
        assert vols[0].doc_id == "sec-ps-sysmon-0001"
        assert vols[1].doc_id == "sec-ps-sysmon-0002"
        raw0 = vols[0].path.read_bytes()
        assert hashlib.sha1(raw0).hexdigest() == vols[0].sha1
        assert hashlib.sha256(raw0).hexdigest() == vols[0].sha256
        assert "Verified CC-BY-4.0" in raw0.decode("utf-8")

        # Duplicate item must only appear once across volumes.
        combined = "\n".join(v.path.read_text(encoding="utf-8") for v in vols)
        assert combined.count("Event ID 4688 process creation") == 10

    def test_cli_skips_excluded_repos_dry_run(self, capsys):
        rc = mod.main(["--sources", "LOLBAS-Project/LOLBAS,koalaman/shellcheck", "--dry-run"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP" in out
        assert "LOLBAS-Project/LOLBAS" in out
        assert "koalaman/shellcheck" in out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
