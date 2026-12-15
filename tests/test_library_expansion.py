"""Unit tests for Common Pile v0.1 expansion, Open Knowledge / Sovereign expansion & arXiv S3 bulk ingest."""

from __future__ import annotations

import gzip
import io
import tarfile
from pathlib import Path

import pytest

from nothingup.corpus import corpus_digest, library_rooms, library_sources, library_tree, licences
from nothingup.corpus.sources import arxiv_physics, bulk, catalog
from nothingup.corpus.sources import common_pile_open as cpo
from nothingup.corpus.sources import open_knowledge_expansion as exp
from nothingup.corpus.sources import plain_knowledge as pk


def test_all_expansion_sources_registered_with_valid_licences_and_tree_rules() -> None:
    all_bulk = bulk.bulk_sources()
    cat_by_key = {entry["key"]: entry for entry in catalog.SOURCES}

    assert library_tree.tree_problems() == []
    assert library_tree.rule_problems() == []

    # 1. All 12 Common Pile v0.1 expansion sources must be strictly commercial-eligible
    assert len(cpo.EXPANSION_SOURCES) == 12
    for src in cpo.EXPANSION_SOURCES:
        key = src.key
        assert key in all_bulk, f"{key} not registered in bulk_sources()"
        assert key in cat_by_key, f"{key} missing from catalog.SOURCES"
        assert key in licences.SOURCE_DEFAULT_LICENCE, f"{key} missing from SOURCE_DEFAULT_LICENCE"
        assert key in licences.SOURCE_DEFAULT_WING, f"{key} missing from SOURCE_DEFAULT_WING"
        assert key in corpus_digest.RIGHTS_BY_SOURCE, f"{key} missing from RIGHTS_BY_SOURCE"
        assert key in library_tree.SOURCE_RULES, f"{key} missing from library_tree.SOURCE_RULES"
        assert key in library_rooms.SOURCE_LAND, f"{key} missing from library_rooms.SOURCE_LAND"
        assert key in library_sources.PUBLISHERS, f"{key} missing from library_sources.PUBLISHERS"

        lic_id = licences.SOURCE_DEFAULT_LICENCE[key]
        assert lic_id == src.licence == corpus_digest.RIGHTS_BY_SOURCE[key]
        lic_def = licences.LICENCES_BY_ID[lic_id]
        assert lic_def.commercial_allowed is True
        assert lic_def.posture in ("commercial_clean", "commercial_attributed")
        assert lic_id in licences.GROUP_MEMBERS_SEED["commercial"]
        assert cat_by_key[key]["wall"] == ""

    # 2. All 9 Open Knowledge / Formal Proof / ANZ Sovereign expansion sources
    assert len(exp.SOURCES) == 9
    for key, meta in exp.SOURCES.items():
        assert key in all_bulk, f"{key} not registered in bulk_sources()"
        assert key in cat_by_key, f"{key} missing from catalog.SOURCES"
        assert key in licences.SOURCE_DEFAULT_LICENCE, f"{key} missing from SOURCE_DEFAULT_LICENCE"
        assert key in licences.SOURCE_DEFAULT_WING, f"{key} missing from SOURCE_DEFAULT_WING"
        assert key in corpus_digest.RIGHTS_BY_SOURCE, f"{key} missing from RIGHTS_BY_SOURCE"
        assert key in library_tree.SOURCE_RULES, f"{key} missing from library_tree.SOURCE_RULES"
        assert key in library_rooms.SOURCE_LAND, f"{key} missing from library_rooms.SOURCE_LAND"
        assert key in library_sources.PUBLISHERS, f"{key} missing from library_sources.PUBLISHERS"

        lic_id = licences.SOURCE_DEFAULT_LICENCE[key]
        assert lic_id == meta["rights"] == corpus_digest.RIGHTS_BY_SOURCE[key]
        lic_def = licences.LICENCES_BY_ID[lic_id]
        if meta["wall"]:
            # Strictly lab-only (kno-mit-ocw)
            assert key in exp.RESEARCH_SOURCES
            assert lic_def.commercial_allowed is False
            assert lic_id not in licences.GROUP_MEMBERS_SEED["commercial"]
            assert lic_id in licences.GROUP_MEMBERS_SEED["research"]
            assert cat_by_key[key]["wall"] == exp.LAB_ONLY
        else:
            assert key in exp.COMMERCIAL_SOURCES
            assert lic_def.commercial_allowed is True
            assert lic_id in licences.GROUP_MEMBERS_SEED["commercial"]
            assert cat_by_key[key]["wall"] == ""


def test_common_pile_licence_gate_and_wikimedia_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    for ok in (
        "Creative Commons - Attribution - 4.0",
        "Creative Commons - Attribution Share-Alike - 4.0",
        "Creative Commons Zero 1.0",
        "Public Domain",
        "CC-BY-4.0",
        "CC BY-SA 3.0",
        "CC0 1.0",
        "MIT",
        "Apache-2.0",
    ):
        assert cpo.is_commercial_open_licence(ok) is True, f"should accept {ok!r}"

    for bad in (
        "",
        "Creative Commons - Attribution Non-Commercial - 4.0",
        "CC BY-NC-SA 4.0",
        "CC BY-ND 4.0",
        "CC BY-NC-ND 4.0",
        "All Rights Reserved",
        "arXiv nonexclusive-distrib",
        "GNU General Public License v3",
        "LGPL-2.1",
        "GFDL 1.3",
    ):
        assert cpo.is_commercial_open_licence(bad) is False, f"should reject {bad!r}"

    # Default public-domain corpora accept blank license field, yet STILL hard-reject explicit NC/ND
    assert cpo.is_commercial_open_licence("", default_public_domain=True) is True
    assert cpo.is_commercial_open_licence("CC BY-NC 4.0", default_public_domain=True) is False
    assert cpo.is_commercial_open_licence("CC BY-ND 4.0", default_public_domain=True) is False

    # Wikimedia extra keeps Wiktionary/Wikivoyage/Wikiquote/Wikinews and skips held projects
    assert cpo._is_extra_wikimedia({"metadata": {"project": "enwiktionary"}}) is True
    assert cpo._is_extra_wikimedia({"metadata": {"url": "https://en.wikivoyage.org/wiki/Sydney"}}) is True
    assert cpo._is_extra_wikimedia({"metadata": {"project": "enwiki"}}) is False
    assert cpo._is_extra_wikimedia({"metadata": {"project": "enwikibooks"}}) is False
    assert cpo._is_extra_wikimedia({"metadata": {"project": "enwikiversity"}}) is False
    assert cpo._is_extra_wikimedia({"metadata": {"project": "enwikisource"}}) is False

    # Decontamination runs on CommonPileOpen expansion sources
    fake_evals = pk.EvalRuns(n=8)
    fake_evals.add("bench", ["what is the exact mass of a proton in kilograms"])
    monkeypatch.setattr(pk, "evals", lambda: fake_evals)

    src = cpo.EXPANSION_BY_KEY["common-pile-pubmed"]
    good_para = (
        "Mitochondrial oxidative phosphorylation drives adenosine triphosphate synthesis across the inner "
        "membrane in eukaryotic cells through sequential electron transport complexes and proton gradients."
    )
    leaked_para = "This sentence repeats what is the exact mass of a proton in kilograms verbatim."
    row = {
        "text": f"{good_para}\n\n{leaked_para}",
        "metadata": {"license": "CC-BY-4.0", "title": "Cellular Energetics"},
        "created": "2024-05-10",
    }
    res = src.process_row(row)
    assert res is not None
    txt, day = res
    assert "Cellular Energetics" in txt
    assert "Mitochondrial oxidative phosphorylation" in txt
    assert "what is the exact mass of a proton in kilograms" not in txt
    assert day == "2024-05-10"


def test_rust_rfcs_and_isabelle_afp_bsd_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_evals = pk.EvalRuns(n=8)
    monkeypatch.setattr(pk, "evals", lambda: fake_evals)
    monkeypatch.setattr(exp, "expansion_root", lambda: tmp_path)

    # 1. Rust RFCs
    rfc_repo = tmp_path / "rust-rfcs" / "repo"
    (rfc_repo / "text").mkdir(parents=True)
    (rfc_repo / "LICENSE-MIT").write_text(
        "MIT License\nPermission is hereby granted, free of charge, to any person obtaining a copy",
        encoding="utf-8",
    )
    (rfc_repo / "text" / "0000-template.md").write_text("# Template\n" + ("placeholder " * 60), encoding="utf-8")
    (rfc_repo / "text" / "2094-nll.md").write_text(
        "# Non-lexical lifetimes\n\n"
        "<!-- internal comment -->\n"
        + ("Extend Rust's borrow checker to use control-flow graph liveness rather than lexical scopes. " * 6),
        encoding="utf-8",
    )
    rfc_vols = list(exp._pack_volumes("tool-rust-rfcs", exp._pieces_for_key("tool-rust-rfcs")))
    assert len(rfc_vols) == 1
    assert "Non-lexical lifetimes" in rfc_vols[0].text
    assert "0000-template" not in rfc_vols[0].text
    assert "internal comment" not in rfc_vols[0].text

    # 2. Isabelle AFP — BSD admitted, LGPL hard-rejected
    afp_dir = tmp_path / "isabelle-afp" / "thys"
    bsd_entry = afp_dir / "Prime_Number_Theorem"
    lgpl_entry = afp_dir / "Copyleft_Entry"
    bsd_entry.mkdir(parents=True)
    lgpl_entry.mkdir(parents=True)
    (bsd_entry / "LICENSE").write_text("Redistribution and use in source and binary forms (BSD-3-Clause)", encoding="utf-8")
    (lgpl_entry / "LICENSE").write_text("GNU Lesser General Public License (LGPL) version 2.1", encoding="utf-8")
    (bsd_entry / "PNT.thy").write_text(
        "theory PNT imports Complex_Main begin\n" + ("theorem prime_number_theorem: True by simp\n" * 10) + "end\n",
        encoding="utf-8",
    )
    (lgpl_entry / "Bad.thy").write_text(
        "theory Bad imports Main begin\n" + ("lemma lgpl_only_proof: True by simp\n" * 10) + "end\n",
        encoding="utf-8",
    )
    afp_vols = list(exp._pack_volumes("maths-isabelle-afp", exp._pieces_for_key("maths-isabelle-afp")))
    assert len(afp_vols) == 1
    assert "Prime_Number_Theorem" in afp_vols[0].text
    assert "lgpl_only_proof" not in afp_vols[0].text


def test_oeis_nasa_nz_legislation_and_wiktionary_parsers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_evals = pk.EvalRuns(n=8)
    monkeypatch.setattr(pk, "evals", lambda: fake_evals)
    monkeypatch.setattr(exp, "expansion_root", lambda: tmp_path)

    # 1. OEIS bulk tables
    oeis_dir = tmp_path / "oeis"
    oeis_dir.mkdir(parents=True)
    with gzip.open(oeis_dir / "names.gz", "wt", encoding="utf-8") as f:
        f.write("# OEIS names\n")
        f.write("A000045 Fibonacci numbers: F(n) = F(n-1) + F(n-2) with F(0) = 0 and F(1) = 1.\n")
        f.write("A000040 The prime numbers: positive integers with exactly two positive divisors.\n")
    with gzip.open(oeis_dir / "stripped.gz", "wt", encoding="utf-8") as f:
        f.write("# OEIS stripped\n")
        f.write("A000045 ,0,1,1,2,3,5,8,13,21,34,55,89,\n")
        f.write("A000040 ,2,3,5,7,11,13,17,19,23,29,31,\n")
    oeis_vols = list(exp._pack_volumes("maths-oeis", exp._pieces_for_key("maths-oeis")))
    assert len(oeis_vols) == 1
    assert "A000045: Fibonacci numbers" in oeis_vols[0].text
    assert "2,3,5,7,11,13" in oeis_vols[0].text

    # 2. NASA NTRS PD gate
    assert exp.is_nasa_ntrs_public_domain({"copyright_type": "NO_COPYRIGHT", "copyright_notice": ""}) is True
    assert exp.is_nasa_ntrs_public_domain({"copyright_type": "PUBLIC_DOMAIN", "copyright_restricted": True}) is False
    assert exp.is_nasa_ntrs_public_domain({"copyright_type": "PUBLISHER", "copyright_notice": "Copyright Holder IEEE"}) is False

    # 3. NZ Legislation XML
    nz_xml = """<?xml version="1.0" encoding="utf-8"?>
    <act year="1994" act.no="143">
      <cover><title>Copyright Act 1994</title></cover>
      <body>
        <part>
          <heading>Part 1: Preliminary provisions</heading>
          <prov>
            <heading>27 No copyright in certain works</heading>
            <para><text>No copyright exists in any Bill, Act, regulations, parliamentary debates, or judgments of any court or tribunal of New Zealand.</text></para>
          </prov>
        </part>
      </body>
    </act>
    """
    parsed_nz = exp.parse_nz_legislation_xml(nz_xml)
    assert parsed_nz is not None
    assert "== Copyright Act 1994 ==" in parsed_nz
    assert "27 No copyright in certain works" in parsed_nz
    assert "No copyright exists in any Bill, Act" in parsed_nz

    # 4. English Wiktionary extractor
    wikt_raw = """==English==
===Etymology===
From Middle English {{m|en|alacrity}}, from Latin [[alacritas]].

===Noun===
# Brisk and cheerful readiness; promptness in responding to a request or challenge.
#: {{ux|en|She accepted the invitation with alacrity.}}

====Translations====
* French: alacrité

==French==
===Noun===
# Should not appear in English extract.
"""
    wikt_entry = exp.extract_wiktionary_english("alacrity", wikt_raw)
    assert wikt_entry is not None
    assert "== alacrity ==" in wikt_entry
    assert "Brisk and cheerful readiness" in wikt_entry
    assert "She accepted the invitation with alacrity." in wikt_entry
    assert "French: alacrité" not in wikt_entry
    assert "Should not appear" not in wikt_entry


def test_arxiv_physics_s3_bulk_tar_ingestion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert arxiv_physics.arxiv_id_from_bulk_member("2301/2301.01234.gz") == "2301.01234"
    assert arxiv_physics.arxiv_id_from_bulk_member("0601/astro-ph0601001.gz") == "astro-ph/0601001"
    assert arxiv_physics.arxiv_id_from_bulk_member("2405/2405.99999.pdf") == "2405.99999"

    monkeypatch.setattr(arxiv_physics, "eprint_dir", lambda: tmp_path / "eprints")

    # Build a synthetic S3 bulk tarball containing:
    # 1) open physics paper with TeX tarball
    # 2) open physics paper that is PDF-only
    # 3) closed-licence paper (must be skipped completely)
    inner_tex_buf = io.BytesIO()
    with tarfile.open(fileobj=inner_tex_buf, mode="w:gz") as inner:
        tex_bytes = b"\\documentclass{article}\n\\title{Pulsars}\n\\begin{document}\nRadio pulsars spin fast.\n\\end{document}\n"
        ti = tarfile.TarInfo("main.tex")
        ti.size = len(tex_bytes)
        inner.addfile(ti, io.BytesIO(tex_bytes))
    open_tex_blob = inner_tex_buf.getvalue()

    bulk_tar = tmp_path / "arXiv_src_2401_001.tar"
    with tarfile.open(bulk_tar, "w") as tar:
        for name, blob in (
            ("2401/2401.00001.gz", open_tex_blob),
            ("2401/2401.00002.pdf", b"%PDF-1.7 fake pdf"),
            ("2401/2401.00003.gz", open_tex_blob),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))

    tally = arxiv_physics.ingest_bulk_tar(bulk_tar, open_ids={"2401.00001", "2401.00002"}, log=lambda *_: None)
    assert tally["scanned"] == 3
    assert tally["kept_tex"] == 1
    assert tally["marked_none"] == 1
    assert tally["skipped_closed"] == 1
    assert arxiv_physics.tex_path("2401.00001").exists()
    assert arxiv_physics.none_path("2401.00002").exists()
    assert not arxiv_physics.held("2401.00003")

    # Second run skips already-held papers cleanly
    tally2 = arxiv_physics.ingest_bulk_tar(bulk_tar, open_ids={"2401.00001", "2401.00002"}, log=lambda *_: None)
    assert tally2["already_held"] == 2
    assert tally2["kept_tex"] == 0
