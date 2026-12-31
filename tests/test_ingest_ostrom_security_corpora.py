"""Unit tests for scripts/ingest_ostrom_security_corpora.py (zero live network or DB required)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest_ostrom_security_corpora.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("ingest_ostrom_security_corpora", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_mod()


# ------------------------------------------------------------------------------------------------ licence guard


class TestLicenceVerificationGuard:
    def test_accepts_apache_2(self):
        lic = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/"
        assert mod.verify_license_text(lic, mode="apache-2.0") == "apache-2.0"
        assert mod.verify_license_text(lic, mode="permissive") == "apache-2.0"

    def test_accepts_mit_and_bsd3_in_permissive_mode(self):
        mit = "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy."
        bsd = "Redistribution and use in source and binary forms, with or without modification, are permitted."
        assert mod.verify_license_text(mit, mode="permissive") == "mit"
        assert mod.verify_license_text(bsd, mode="permissive") == "bsd-3-clause"
        assert mod.verify_license_text(mit, mode="apache-2.0") is None

    def test_rejects_disallowed_licences(self):
        bad_samples = [
            "Elastic License 2.0\nThe licensor grants you a non-exclusive license...",
            "Detection Rule License (DRL) 1.1\nPermission is hereby granted...",
            "GNU GENERAL PUBLIC LICENSE Version 2, June 1991",
            "GNU AFFERO GENERAL PUBLIC LICENSE Version 3",
            "Creative Commons Attribution-NonCommercial 4.0 International",
            "Creative Commons Attribution-NoDerivatives 4.0 International",
            "Business Source License 1.1",
            "All rights reserved. Proprietary software.",
        ]
        for text in bad_samples:
            assert mod.verify_license_text(text, mode="permissive") is None, text
            assert mod.verify_license_text(text, mode="apache-2.0") is None, text
            assert mod.verify_license_text(text, mode="cc-by-sa-4.0") is None, text

    def test_dual_apache_gpl_requires_verified_companion(self):
        dual = (
            "If you're using osquery you are free to choose one of the provided licenses.\n"
            "SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only"
        )
        apache_full = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/"
        assert mod.verify_license_text(dual, mode="dual-apache-2.0-or-gpl-2.0") is None
        assert mod.verify_license_text(dual, mode="dual-apache-2.0-or-gpl-2.0", companion_apache_text="nope") is None
        assert (
            mod.verify_license_text(dual, mode="dual-apache-2.0-or-gpl-2.0", companion_apache_text=apache_full)
            == "apache-2.0"
        )

    def test_cc_by_sa_4_accepted_only_in_sa_mode(self):
        text = "# Attribution-ShareAlike 4.0 International\n// SPDX-License-Identifier: CC-BY-SA-4.0\n"
        assert mod.verify_license_text(text, mode="cc-by-sa-4.0") == "cc-by-sa-4.0"
        assert mod.verify_license_text(text, mode="permissive") is None
        nc_sa = text + "\nNon-Commercial use only."
        assert mod.verify_license_text(nc_sa, mode="cc-by-sa-4.0") is None

    def test_mitre_commercial_grant_maps_honestly_to_permissive_per_file(self):
        mitre = (
            "The MITRE Corporation (MITRE) hereby grants you a non-exclusive, royalty-free license to use "
            "ATT&CK for research, development, and commercial purposes. Any copy you make for such purposes "
            "is authorized provided that you reproduce MITRE's copyright designation and this license."
        )
        assert mod.verify_license_text(mitre, mode="mitre-commercial") == "permissive-per-file"
        assert mod.verify_license_text(mitre, mode="apache-2.0") is None

    def test_verify_repo_dir_license_dual(self, tmp_path: Path):
        (tmp_path / "LICENSE").write_text(
            "SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-only\nFree to choose one of the provided licenses.",
            encoding="utf-8",
        )
        (tmp_path / "LICENSE-Apache-2.0").write_text(
            "Apache License\nVersion 2.0, January 2004\nTERMS AND CONDITIONS",
            encoding="utf-8",
        )
        lic, raw = mod.verify_repo_dir_license(tmp_path, mode="dual-apache-2.0-or-gpl-2.0")
        assert lic == "apache-2.0"
        assert "Apache-2.0" in raw

    def test_source_meta_uses_only_allowed_commercial_licences(self):
        for key, meta in mod.SOURCE_META.items():
            assert meta["licence_id"] in mod.ALLOWED_LICENCE_IDS, key
            assert meta["wing"] in ("knowledge", "skills"), key
        assert "sec-ietf-security-rfcs" in mod.EXCLUDED_UPSTREAMS
        assert "elastic/detection-rules" in mod.EXCLUDED_UPSTREAMS
        assert "SigmaHQ/sigma" in mod.EXCLUDED_UPSTREAMS
        assert "Yara-Rules/rules" in mod.EXCLUDED_UPSTREAMS


# ------------------------------------------------------------------------------------------------ parsers


class TestParsers:
    def test_mitre_stix_bundle_resolves_relationships(self):
        bundle = {
            "objects": [
                {
                    "type": "attack-pattern",
                    "id": "attack-pattern--1",
                    "name": "PowerShell",
                    "description": "Adversaries may abuse PowerShell commands and scripts.",
                    "created": "2020-02-11T00:00:00.000Z",
                    "modified": "2025-10-01T00:00:00.000Z",
                    "kill_chain_phases": [{"phase_name": "execution"}],
                    "x_mitre_platforms": ["Windows", "Linux", "macOS"],
                    "x_mitre_detection": "Monitor script block logging (Event ID 4104).",
                    "external_references": [
                        {"source_name": "mitre-attack", "external_id": "T1059.001", "url": "https://attack.mitre.org/techniques/T1059/001"}
                    ],
                },
                {
                    "type": "course-of-action",
                    "id": "course-of-action--1",
                    "name": "Disable or Remove Feature or Program",
                    "description": "Remove unused PowerShell v2 engines.",
                    "external_references": [{"source_name": "mitre-attack", "external_id": "M1042"}],
                },
                {
                    "type": "intrusion-set",
                    "id": "intrusion-set--1",
                    "name": "APT29",
                    "description": "Threat group attributed to SVR.",
                    "aliases": ["Cozy Bear"],
                    "external_references": [{"source_name": "mitre-attack", "external_id": "G0016"}],
                },
                {
                    "type": "relationship",
                    "relationship_type": "mitigates",
                    "source_ref": "course-of-action--1",
                    "target_ref": "attack-pattern--1",
                    "description": "Restrict PowerShell execution policies.",
                },
                {
                    "type": "relationship",
                    "relationship_type": "uses",
                    "source_ref": "intrusion-set--1",
                    "target_ref": "attack-pattern--1",
                    "description": "APT29 used PowerShell to stage payloads.",
                },
                {
                    "type": "attack-pattern",
                    "id": "attack-pattern--revoked",
                    "name": "Revoked Technique",
                    "description": "Should be skipped.",
                    "revoked": True,
                },
            ]
        }
        docs = mod.parse_mitre_stix_bundle(bundle, "enterprise-attack")
        assert len(docs) == 3
        tech_text, yr = next((t, y) for t, y in docs if "T1059.001" in t)
        assert yr == 2025
        assert "Tactics: execution" in tech_text
        assert "Event ID 4104" in tech_text
        assert "Disable or Remove Feature or Program" in tech_text
        assert "APT29 used PowerShell" in tech_text
        assert all("Revoked Technique" not in t for t, _ in docs)

    def test_nvd_cve_formatting_with_kev_enrichment(self):
        kev_map = {
            "CVE-2024-12345": {
                "cveID": "CVE-2024-12345",
                "vendorProject": "Acme",
                "product": "Widget",
                "dateAdded": "2024-06-01",
                "dueDate": "2024-06-22",
                "knownRansomwareCampaignUse": "Known",
                "requiredAction": "Upgrade to Widget 2.4.1 immediately.",
                "notes": "https://example.org/advisory",
            }
        }
        wrapper = {
            "cve": {
                "id": "CVE-2024-12345",
                "published": "2024-05-20T10:00:00.000",
                "lastModified": "2024-06-02T12:00:00.000",
                "vulnStatus": "Analyzed",
                "descriptions": [
                    {"lang": "en", "value": "A stack buffer overflow in Acme Widget before 2.4.1 allows remote code execution."}
                ],
                "weaknesses": [{"description": [{"value": "CWE-121"}]}],
                "metrics": {
                    "cvssMetricV31": [
                        {
                            "cvssData": {
                                "baseScore": 9.8,
                                "baseSeverity": "CRITICAL",
                                "vectorString": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
                            }
                        }
                    ]
                },
                "configurations": [
                    {
                        "nodes": [
                            {
                                "cpeMatch": [
                                    {
                                        "vulnerable": True,
                                        "criteria": "cpe:2.3:a:acme:widget:*:*:*:*:*:*:*:*",
                                        "versionEndExcluding": "2.4.1",
                                    }
                                ]
                            }
                        ]
                    }
                ],
                "references": [{"url": "https://acme.example/patch", "tags": ["Patch", "Vendor Advisory"]}],
            }
        }
        res = mod.format_nvd_cve(wrapper, kev_map)
        assert res is not None
        text, yr = res
        assert yr == 2024
        assert "## CVE-2024-12345" in text
        assert "CWE: CWE-121" in text
        assert "CVSS 3.1: 9.8 (CRITICAL)" in text
        assert "ACTIVE EXPLOITATION (CISA KEV)" in text
        assert "acme/widget (<2.4.1)" in text
        assert "Upgrade to Widget 2.4.1 immediately." in text

        rejected = {"cve": {"id": "CVE-2024-99999", "vulnStatus": "Rejected", "descriptions": [{"lang": "en", "value": "** REJECT **"}]}}
        assert mod.format_nvd_cve(rejected, {}) is None

    def test_clean_markdown_and_year_range(self):
        md = "---\ntitle: Test\n---\n\n[![badge](https://img)](https://link)\n<img src='a.png'/>\n\n# Heading\n\n\n\nBody text."
        cleaned = mod.clean_markdown(md)
        assert "title: Test" not in cleaned
        assert "<img" not in cleaned
        assert "[![badge]" not in cleaned
        assert "# Heading\n\nBody text." == cleaned
        assert mod.parse_year_range("2020-2022") == [2020, 2021, 2022]
        assert mod.parse_year_range("2024,2022,2024") == [2022, 2024]


# ------------------------------------------------------------------------------------------------ volume packer


class TestVolumePacker:
    def test_deterministic_ids_and_hashes(self, tmp_path: Path):
        items = [
            ("Item one " + "security detection " * 20, 2024),
            ("Item two " + "vulnerability mitigation " * 20, 2025),
            ("too short", 2025),
        ]
        vols = mod.pack_documents_to_volumes(
            "sec-nvd-cve-pd",
            items,
            out_dir=tmp_path,
            extra_license_block="US Gov Public Domain",
            target_chars=500,
        )
        assert len(vols) == 2
        assert vols[0].doc_id == "sec-nvd-cve-0001"
        assert vols[1].doc_id == "sec-nvd-cve-0002"
        raw0 = vols[0].path.read_bytes()
        assert hashlib.sha1(raw0).hexdigest() == vols[0].sha1
        assert hashlib.sha256(raw0).hexdigest() == vols[0].sha256
        assert "US Gov Public Domain" in raw0.decode("utf-8")
        assert vols[0].licence_id == "public-domain-us-gov"

        # Packing fewer volumes removes stale higher-numbered volume files on disk.
        vols2 = mod.pack_documents_to_volumes(
            "sec-nvd-cve-pd",
            items[:1],
            out_dir=tmp_path,
            target_chars=500,
        )
        assert len(vols2) == 1
        assert not (tmp_path / "sec-nvd-cve-0002.txt").exists()

    def test_skip_ietf_security_rfcs_in_cli(self, capsys):
        rc = mod.main(["--sources", "sec-ietf-security-rfcs", "--dry-run"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP" in out
        assert "sec-ietf-security-rfcs" in out
        assert "mcp_corpus.py" in out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
