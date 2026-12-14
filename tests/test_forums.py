"""Unit tests for intellectual forums, open peer review, and technical mailing list sources."""

from __future__ import annotations

import gzip
import mailbox
from email.message import EmailMessage
from pathlib import Path

import pytest

from nothingup.corpus import corpus_digest, library_rooms, library_sources, library_tree, licences
from nothingup.corpus.sources import bulk, catalog, forums
from nothingup.corpus.sources import plain_knowledge as pk


def test_se_packs_have_zero_overlap_with_already_held_sites() -> None:
    for pack_key, archives in forums.SE_PACK_FILES.items():
        assert archives, f"{pack_key} must have at least one archive"
        for fname in archives:
            slug = forums.se_site_slug(fname)
            assert slug not in forums.ALREADY_HELD_SE_SITES, f"duplicate SE slug {slug!r} in {pack_key}"
    # Explicitly verify required non-duplicates from preflight
    for held in (
        "engineering",
        "electronics",
        "cs",
        "stats",
        "gis",
        "robotics",
        "gardening",
        "earthscience",
        "medicalsciences",
        "bioinformatics",
        "physics",
        "chemistry",
        "biology",
        "astronomy",
    ):
        assert held in forums.ALREADY_HELD_SE_SITES


def test_library_registration_and_strict_commercial_vs_research_wall() -> None:
    all_bulk = bulk.bulk_sources()
    cat_by_key = {entry["key"]: entry for entry in catalog.SOURCES}

    assert library_tree.tree_problems() == []
    assert library_tree.rule_problems() == []

    for key, meta in forums.SOURCES.items():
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

        if meta["wall"] == "":
            assert key in forums.COMMERCIAL_SOURCES
            assert lic_def.commercial_allowed is True
            assert lic_def.posture in ("commercial_clean", "commercial_attributed")
            assert lic_id in licences.GROUP_MEMBERS_SEED["commercial"]
            assert cat_by_key[key]["wall"] == ""
        else:
            assert key in forums.RESEARCH_SOURCES
            assert meta["wall"] == forums.LAB_ONLY
            assert lic_def.commercial_allowed is False
            assert lic_def.posture == "non_commercial"
            assert lic_id not in licences.GROUP_MEMBERS_SEED["commercial"]
            assert lic_id not in licences.GROUP_MEMBERS_SEED["commercial_clean"]
            assert lic_id in licences.GROUP_MEMBERS_SEED["research"]
            assert cat_by_key[key]["wall"] == forums.LAB_ONLY


def test_se_threads_preserves_latex_and_filters_stubs() -> None:
    rows = [
        # Closed question -> must drop
        {
            "Id": "1",
            "PostTypeId": "1",
            "Score": "10",
            "ClosedDate": "2023-01-01T00:00:00",
            "Title": "Closed question",
            "Body": "<p>This question was closed as off-topic even though it has text.</p>",
            "AnswerCount": "1",
        },
        # Good maths question with LaTeX
        {
            "Id": "10",
            "PostTypeId": "1",
            "Score": "15",
            "Title": "Gaussian integral convergence for $\\int_0^\\infty e^{-x^2}\\,dx$",
            "Body": "<p>How do we prove $$\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}$$ using polar coordinates cleanly?</p>",
            "AcceptedAnswerId": "11",
            "AnswerCount": "2",
            "Tags": "<calculus><integration><real-analysis>",
        },
        # Accepted answer
        {
            "Id": "11",
            "PostTypeId": "2",
            "ParentId": "10",
            "Score": "20",
            "Body": "<p>Let $I = \\int_0^\\infty e^{-x^2}\\,dx$. Then $I^2 = \\iint_{\\mathbb{R}_+^2} e^{-(x^2+y^2)}\\,dx\\,dy$.</p>"
            "<p>Switching to polar coordinates gives $I^2 = \\frac{\\pi}{4}$, hence $I = \\frac{\\sqrt{\\pi}}{2}$.</p>",
        },
        # Low-score answer -> must drop
        {
            "Id": "12",
            "PostTypeId": "2",
            "ParentId": "10",
            "Score": "0",
            "Body": "<p>Just check Wikipedia for the standard proof of the Gaussian integral.</p>",
        },
    ]
    comments = [
        {
            "PostId": "11",
            "Score": "5",
            "Text": "Note that Tonelli's theorem justifies switching the order of integration since the integrand is strictly positive everywhere.",
        },
        {"PostId": "11", "Score": "0", "Text": "Thanks!"},
    ]
    threads = list(forums.se_threads_enhanced(rows, comments=comments, site_label="Stack Exchange: math"))
    assert len(threads) == 1
    t = threads[0]
    assert "$$\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}$$" in t
    assert "=== Accepted Answer ===" in t
    assert "Tonelli's theorem" in t
    assert "check Wikipedia" not in t
    assert "Closed question" not in t


def _sample_jats(article_lic: str, sub_lic: str = "") -> str:
    sub_perm = (
        f'<permissions><license xlink:href="{sub_lic}"><license-p>{sub_lic}</license-p></license></permissions>'
        if sub_lic
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front>
    <journal-meta><journal-title-group><journal-title>eLife</journal-title></journal-title-group></journal-meta>
    <article-meta>
      <article-id pub-id-type="doi">10.7554/eLife.99999</article-id>
      <title-group><article-title>Synaptic plasticity in cortical circuits</article-title></title-group>
      <permissions>
        <license xlink:href="{article_lic}">
          <license-p>Distributed under {article_lic}.</license-p>
        </license>
      </permissions>
      <abstract>
        <p>We investigate synaptic plasticity mechanisms across cortical layers under controlled stimulation.</p>
      </abstract>
      <abstract abstract-type="editor-assessment">
        <p>This important study provides convincing evidence that layer-specific dendritic inhibition gates plasticity windows across mouse visual cortex.</p>
      </abstract>
    </article-meta>
  </front>
  <sub-article article-type="decision-letter" id="sa1">
    <front-stub>
      <title-group><article-title>Decision letter</article-title></title-group>
      {sub_perm}
    </front-stub>
    <body>
      <p>The reviewers found the electrophysiological experiments well designed, but raised two methodological concerns regarding sample size estimation and baseline firing-rate normalization across recording sessions.</p>
      <p>Please clarify whether animal-level random effects were modeled in the mixed-effects regression and provide sensitivity curves for the exclusion threshold.</p>
    </body>
  </sub-article>
  <sub-article article-type="reply" id="sa2">
    <front-stub><title-group><article-title>Author response</article-title></title-group></front-stub>
    <body>
      <p>We thank the reviewers for these incisive statistical points. We have now fitted a hierarchical mixed-effects model with nested random intercepts per animal and per slice, confirming the primary effect size remains stable.</p>
    </body>
  </sub-article>
</article>"""


def test_open_peer_review_jats_parser_and_strict_licence_gate() -> None:
    # 1. Valid CC BY 4.0 passes
    good_xml = _sample_jats("https://creativecommons.org/licenses/by/4.0/")
    assert forums.classify_open_peer_review_licence(good_xml) == "cc-by"
    parsed = forums.parse_jats_peer_review(good_xml)
    assert parsed is not None
    assert "## eLife Assessment" in parsed["text"]
    assert "## Decision Letter" in parsed["text"]
    assert "## Author Response" in parsed["text"]
    assert "hierarchical mixed-effects model" in parsed["text"]

    # 2. CC0 passes
    cc0_xml = _sample_jats("https://creativecommons.org/publicdomain/zero/1.0/")
    assert forums.classify_open_peer_review_licence(cc0_xml) == "cc0"
    assert forums.parse_jats_peer_review(cc0_xml) is not None

    # 3. Hard-reject NC, ND, NC-ND, unlicensed, and sub-article NC/ND leaks
    for bad_lic in (
        "https://creativecommons.org/licenses/by-nc/4.0/",
        "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "https://creativecommons.org/licenses/by-nd/4.0/",
        "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        "All rights reserved by publisher",
    ):
        bad_xml = _sample_jats(bad_lic)
        assert forums.classify_open_peer_review_licence(bad_xml) is None
        assert forums.parse_jats_peer_review(bad_xml) is None

    # Sub-article NC leak inside an otherwise CC BY article must be hard-rejected
    sub_nc_xml = _sample_jats(
        "https://creativecommons.org/licenses/by/4.0/",
        sub_lic="https://creativecommons.org/licenses/by-nc/4.0/",
    )
    assert forums.classify_open_peer_review_licence(sub_nc_xml) is None
    assert forums.parse_jats_peer_review(sub_nc_xml) is None


def test_discourse_tos_verification_and_thread_formatting() -> None:
    assert forums.verify_discourse_tos(
        "<p>User contributions are licensed under Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported License.</p>"
    )
    assert not forums.verify_discourse_tos("<p>All rights reserved. Proprietary terms.</p>")

    topic = {
        "title": "Pre-RFC: Polonius borrow-checker region inference",
        "category_name": "language design",
        "pinned_globally": False,
        "posts_count": 3,
        "post_stream": {
            "posts": [
                {
                    "post_number": 1,
                    "post_type": 1,
                    "username": "alice_rust",
                    "created_at": "2026-03-01T12:00:00Z",
                    "cooked": "<p>We propose simplifying loan liveness analysis using path-sensitive origin graphs so conditional returns out of mutable borrows compile without spurious conflicts across branches.</p>"
                    "<p>Benchmarks on rustc-perf show a 3 percent median reduction in borrowck time while accepting previously rejected patterns.</p>",
                },
                {
                    "post_number": 2,
                    "post_type": 2,  # moderator action -> skipped
                    "username": "mod",
                    "created_at": "2026-03-01T13:00:00Z",
                    "cooked": "<p>Moved to language design.</p>",
                },
                {
                    "post_number": 3,
                    "post_type": 1,
                    "username": "bob_compiler",
                    "created_at": "2026-03-02T09:30:00Z",
                    "cooked": '<aside class="quote"><p>We propose simplifying loan liveness</p></aside>'
                    "<p>This interacts subtly with higher-ranked trait bounds (HRTBs) and drop-check invariants. Specifically, when a closure captures a mutable reference across an await point, the generator state machine must still prove disjointness.</p>"
                    "<p>Could we formalize the subset constraints using Datalog facts and verify soundness against MiniRust?</p>",
                },
            ]
        },
    }
    formatted = forums.format_discourse_thread(topic, site_name="Rust Internals")
    assert formatted is not None
    assert "### Post 1 — @alice_rust (2026-03-01)" in formatted
    assert "### Post 3 — @bob_compiler (2026-03-02)" in formatted
    assert "Moved to language design" not in formatted
    # Quoted text inside <aside class="quote"> should not be duplicated
    assert formatted.count("We propose simplifying loan liveness") == 1

    # Meta/announcements should be dropped
    meta_topic = {**topic, "category_name": "Announcements"}
    assert forums.format_discourse_thread(meta_topic) is None


def test_mailing_list_thread_reconstruction_pii_and_patch_stripping(tmp_path: Path) -> None:
    mbox_path = tmp_path / "linux-arch.mbox"
    mb = mailbox.mbox(str(mbox_path))

    m1 = EmailMessage()
    m1["Message-ID"] = "<root-1@kernel.org>"
    m1["From"] = "Alice Maintainer <alice@example.org>"
    m1["Date"] = "Mon, 10 Feb 2025 10:00:00 +0000"
    m1["Subject"] = "[RFC] Memory barrier semantics for lockless ring buffers"
    m1.set_content(
        "We should clarify the smp_load_acquire / smp_store_release pairing guarantees on weakly ordered architectures.\n"
        "In particular, control dependencies alone do not prevent speculative stores from becoming visible out of order.\n"
        "Please cc bob@kernel.example.com if testing on ARM64.\n"
        "\n"
        "Signed-off-by: Alice Maintainer <alice@example.org>\n"
        "---\n"
        " kernel/ring.c | 14 +++++++++-----\n"
        " 1 file changed, 9 insertions(+), 5 deletions(-)\n"
        "\n"
        "diff --git a/kernel/ring.c b/kernel/ring.c\n"
        "index 1111111..2222222 100644\n"
        "--- a/kernel/ring.c\n"
        "+++ b/kernel/ring.c\n"
        "@@ -10,4 +10,5 @@\n"
        "- old_code();\n"
        "+ new_code();\n"
    )

    m2 = EmailMessage()
    m2["Message-ID"] = "<reply-2@kernel.org>"
    m2["In-Reply-To"] = "<root-1@kernel.org>"
    m2["References"] = "<root-1@kernel.org>"
    m2["From"] = "Bob Architect <bob@example.net>"
    m2["Date"] = "Mon, 10 Feb 2025 12:30:00 +0000"
    m2["Subject"] = "Re: [RFC] Memory barrier semantics for lockless ring buffers"
    m2.set_content(
        "On Mon, Feb 10, 2025 at 10:00 AM Alice Maintainer <alice@example.org> wrote:\n"
        "> We should clarify the smp_load_acquire / smp_store_release pairing guarantees\n"
        "> on weakly ordered architectures.\n"
        "\n"
        "Agreed. On RISC-V and PowerPC, relying on a data-to-control dependency chain requires explicit documentation in memory-barriers.txt.\n"
        "Using READ_ONCE paired with smp_store_release avoids subtle compiler hoisting optimizations under LTO.\n"
        "\n"
        "Reviewed-by: Bob Architect <bob@example.net>\n"
        "-- \n"
        "Bob Architect, Kernel Systems\n"
    )

    # Bot message -> must be dropped
    m_bot = EmailMessage()
    m_bot["Message-ID"] = "<bot-3@intel.com>"
    m_bot["In-Reply-To"] = "<root-1@kernel.org>"
    m_bot["From"] = "kernel test robot <lkp@intel.com>"
    m_bot["Date"] = "Mon, 10 Feb 2025 13:00:00 +0000"
    m_bot["Subject"] = "Re: [RFC] Memory barrier semantics for lockless ring buffers"
    m_bot.set_content("Hi Alice, automated build succeeded on x86_64 allyesconfig.")

    # Pure patch message with no discussion -> must be dropped when strip_patches=True
    m_patch = EmailMessage()
    m_patch["Message-ID"] = "<patch-only@kernel.org>"
    m_patch["From"] = "Dev <dev@example.org>"
    m_patch["Date"] = "Mon, 10 Feb 2025 14:00:00 +0000"
    m_patch["Subject"] = "[PATCH] trivial fix"
    m_patch.set_content(
        "Signed-off-by: Dev <dev@example.org>\n"
        "diff --git a/a.c b/a.c\n"
        "--- a/a.c\n"
        "+++ b/a.c\n"
        "@@ -1 +1 @@\n"
        "-int x = 1;\n"
        "+int x = 2;\n"
    )

    for m in (m1, m2, m_bot, m_patch):
        mb.add(m)
    mb.flush()
    mb.close()

    # Also test .mbox.gz loading path
    gz_path = tmp_path / "linux-arch.mbox.gz"
    with mbox_path.open("rb") as src, gzip.open(gz_path, "wb") as dst:
        dst.write(src.read())

    parsed = forums.parse_mbox_messages(gz_path, list_name="linux-arch", strip_patches=True)
    assert len(parsed) == 2
    threads = list(forums.reconstruct_threads(parsed))
    assert len(threads) == 1
    t = threads[0]

    assert "### Turn 1 — Alice Maintainer (2025-02-10)" in t
    assert "### Turn 2 — Bob Architect (2025-02-10)" in t
    assert "smp_load_acquire" in t
    assert "RISC-V and PowerPC" in t
    # Quotes, diffs, trailers, signatures, bots, and raw email PII must all be absent
    assert "diff --git" not in t
    assert "Signed-off-by:" not in t
    assert "Reviewed-by:" not in t
    assert "kernel test robot" not in t
    assert "alice@example.org" not in t
    assert "bob@example.net" not in t
    assert "bob@kernel.example.com" not in t
    assert "[redacted-email]" in t
    assert "Kernel Systems" not in t


def test_bulkbook_packing_and_decontamination(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_evals = pk.EvalRuns(n=8)
    fake_evals.add("synthetic-bench", ["what is the exact mass of a proton in kilograms"])
    monkeypatch.setattr(pk, "evals", lambda: fake_evals)
    monkeypatch.setattr(forums, "TARGET_CHARS", 1200)

    pieces = [
        # Paragraph 1 hits eval -> dropped; Paragraph 2 survives
        "This paragraph repeats what is the exact mass of a proton in kilograms verbatim.\n\n"
        + ("Substantive mathematical exposition about cohomology groups and exact sequences. " * 6),
        "Second independent discussion thread about protocol congestion control and packet pacing. " * 8,
        "Third independent discussion thread about algebraic topology and spectral sequences. " * 8,
    ]
    vols = list(forums._pack_volumes("for-se-maths-logic", pieces))
    assert len(vols) >= 2
    for idx, v in enumerate(vols, 1):
        assert v.ident == f"{idx:04d}"
        assert forums.SEP in v.text
        assert "CC BY-SA 4.0" in v.text
        assert "what is the exact mass of a proton in kilograms" not in v.text
    assert sum(v.extra["left_out_for_evals"] for v in vols) == 1
    assert sum(v.extra["pieces"] for v in vols) == 3
