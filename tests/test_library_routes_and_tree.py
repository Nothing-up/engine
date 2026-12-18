"""Tests for Library API routes (`/api/library/*`, `/api/book*`, `/api/wings*`) and room placement rules."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from nothingup.corpus import library_tree
from nothingup.factory import library_routes
from nothingup.factory.server import create_app
from nothingup.kernel.errors import NotFound

# ---- Library tree & classifier unit tests ----


def test_tree_and_rules_have_no_problems():
    assert library_tree.tree_problems() == []
    assert library_tree.rule_problems() == []


def test_single_subject_sources_moved_out_of_awaiting():
    for src in ("maths-hott", "maths-judson", "kno-generics", "kno-arc-corpus", "arc-corpus"):
        assert src in library_tree.SOURCE_RULES
        assert src not in library_tree.AWAITING


def test_newly_mapped_catalogue_sources_have_rules():
    for src, expected_bc in (
        ("chronicling-america", "english/news-and-the-press/american"),
        ("trove", "english/australian-english/press"),
        ("common-pile-code-rust", "skills/code/systems-code"),
        ("common-pile-code-typescript", "skills/code/javascript"),
        ("tool-python-docs", "skills/code/python"),
        ("tool-mdn", "skills/tools-and-the-web/how-the-web-works"),
        ("tool-mlx", "skills/tools-and-the-web/linux-and-small-boxes"),
        ("maths-mathlib4", "skills/mathematics/maths-on-the-web"),
        ("maths-openstax", "skills/mathematics/maths-textbooks"),
        ("taught-health", "knowledge/science-and-health/medicine-and-health"),
        ("taught-agriculture", "knowledge/the-land/agriculture"),
        ("taught-mining", "knowledge/the-land/mining"),
        ("taught-robotics", "skills/robotics-and-machines/builders-questions"),
    ):
        puts = library_tree.SOURCE_RULES[src]
        assert puts[0].bookcase == expected_bc
        assert puts[0].primary is True

    # physics-arxiv-* routes via title rules (astro-ph -> earth-and-space, default -> physics-and-chemistry)
    assert "physics-arxiv-cc-by" in library_tree.PHYSICS_ARXIV_SOURCES
    default_physics = dict(library_tree.PHYSICS_ARXIV_TITLES)["%"]
    assert default_physics[0].bookcase == "knowledge/science-and-health/physics-and-chemistry"
    assert default_physics[0].primary is True


def test_english_expansion_sources_have_a_home():
    expected = {
        "standard-ebooks": "english/literature/general-shelf",
        "us-federal-register": "knowledge/society-law-culture/law",
        "us-ecfr": "knowledge/society-law-culture/law",
        "us-code-en": "knowledge/society-law-culture/law",
        "eu-regulations-en": "knowledge/society-law-culture/law",
        "uk-legislation-en": "knowledge/society-law-culture/law",
        "worldbank-okr-en": "knowledge/society-law-culture/economics-and-business",
        "oecd-economic-outlook-en": "knowledge/society-law-culture/economics-and-business",
        "abs-cpi-en": "knowledge/society-law-culture/economics-and-business",
        "epmc-oa-en-cc-by": "knowledge/science-and-health/medicine-and-health",
        "biorxiv-en-cc-by": "knowledge/science-and-health/life-sciences",
        "medrxiv-en-cc-by": "knowledge/science-and-health/medicine-and-health",
        "mcp-glaive-v2": "skills/tools-and-the-web/function-calling",
        "mcp-hermes-reasoning": "skills/logic-and-reasoning/reasoning-traces",
        "mcp-apigen-60k": "skills/tools-and-the-web/function-calling",
        "mcp-apis-guru-openapi": "skills/code/interface-standards",
        "mcp-swe-smith": "skills/tools-and-the-web/tool-traces",
        "mcp-toolace": "skills/tools-and-the-web/function-calling",
        "mcp-nestful": "skills/tools-and-the-web/tool-traces",
        "mcp-toucan-qwen3": "skills/tools-and-the-web/tool-traces",
        "mcp-toucan-kimi": "skills/tools-and-the-web/tool-traces",
        "mcp-toucan-sft": "skills/tools-and-the-web/tool-traces",
        "mcp-synth-universal": "skills/tools-and-the-web/tool-traces",
        "mcp-synth-longctx-4k8k": "skills/tools-and-the-web/tool-traces",
    }
    for src, bookcase in expected.items():
        assert library_tree.SOURCE_RULES[src][0].bookcase == bookcase
        assert library_tree.SOURCE_RULES[src][0].primary is True

    # These are the new English-expansion sources whose volumes are mixed in subject: they need a
    # page-level topic pass, not a whole-source room rule. Keep a fallback for unreplaced volumes.
    from nothingup.corpus import topic_repack

    for src in (
        "fineweb-full",
        "fineweb-edu-full",
        "otl-en-cc-by",
        "oapen-en-cc-by",
        "doaj-en-cc-by",
        "wikisource-en-all",
    ):
        assert src in library_tree.PACKED_FALLBACK_RULES
        assert src in topic_repack.PACKED_MULTI_SUBJECT_SOURCES
        assert src not in library_tree.SOURCE_RULES

    assert "dolma3-mix-6t" in library_tree.DOLMA_SOURCES


def test_cdla_sharing_and_unrecorded_archive_defaults():
    from nothingup.corpus import licences

    cdla = licences.LICENCES_BY_ID["cdla-sharing-1.0"]
    assert cdla.posture == "commercial_attributed"
    assert cdla.commercial_allowed is True
    assert cdla.requires_attribution is True
    assert cdla.share_alike is True
    assert "cdla-sharing-1.0" in licences.GROUP_MEMBERS_SEED["commercial"]
    assert "cdla-sharing-1.0" in licences.GROUP_MEMBERS_SEED["research"]
    assert "cdla-sharing-1.0" not in licences.GROUP_MEMBERS_SEED["commercial_clean"]
    assert licences.SOURCE_DEFAULT_LICENCE["etcsl"] == "cc-by-nc-sa"
    assert licences.SOURCE_DEFAULT_LICENCE["annomi"] == "pending-legal-read"


def test_subject_classifier_places_textbooks_and_local_lessons():
    cases = [
        ("Calculus Volume 1", "OpenStax", "openstax-calc-1", "skills/mathematics/maths-textbooks"),
        ("Anatomy and Physiology 2e", "OpenStax", "openstax-ap", "knowledge/science-and-health/medicine-and-health"),
        ("Organic Chemistry", "LibreTexts", "lt-ochem", "knowledge/science-and-health/physics-and-chemistry"),
        ("Introduction to Python Programming", "OpenStax", "openstax-py", "skills/code/python"),
        ("Principles of Macroeconomics 3e", "OpenStax", "openstax-econ", "knowledge/society-law-culture/economics-and-business"),
        ("U.S. History", "OpenStax", "openstax-ushist", "knowledge/history/the-americas"),
        ("Australian History: Colonial Foundations", "ACARA", "acara-hist", "knowledge/history/australias-past"),
        ("ROS 2 Autonomous Navigation", "Lab", "local-ros2-01", "skills/robotics-and-machines/builders-questions"),
        ("Who she is: Edith Cowan", "Nothing Up", "au-identity-01", "character/who-she-is/identity"),
        ("Chat lessons: everyday talk", "Nothing Up", "local-chat-01", "conversation/everyday-talk/chat-lessons"),
        ("Population Health for Nurses (OpenStax)", "OpenStax", "kno-openstax-population-health-001", "knowledge/science-and-health/medicine-and-health"),
        ("College Success (OpenStax)", "OpenStax", "kno-openstax-college-success-001", "knowledge/society-law-culture/education-and-work"),
        ("Introduction to Intellectual Property (OpenStax)", "OpenStax", "kno-openstax-introduction-intellectual-property-001", "knowledge/society-law-culture/law"),
        ("Foundations of Information Systems (OpenStax)", "OpenStax", "kno-openstax-nc-foundations-information-systems-001", "knowledge/technology/computing-and-ai"),
        ("Reasoning traces five-tools-v1-bare", "Lab", "aul-rtr-0001", "skills/logic-and-reasoning/reasoning-traces"),
        ("science sentences 1", "Lab", "sci-0001", "knowledge/science-and-health/science-on-the-web"),
        ("talk turns 1000 (marked)", "Lab", "talk-m-1000", "conversation/everyday-talk/chat-lessons"),
        ("tool lessons 1", "Lab", "tool3-0001", "skills/tools-and-the-web/tool-traces"),
        ("Bunnings digest", "Lab", "icon-bunnings-01", "english/australian-english/literature"),
    ]
    for title, author, doc_id, expected in cases:
        got = library_tree.subject_for(title, author, doc_id)
        assert got is not None, f"unclassified: {title}"
        assert got[0] == expected, f"{title}: expected {expected}, got {got[0]}"


def test_topic_repack_splits_classifies_and_repacks_volumes():
    from nothingup.corpus import topic_repack

    assert topic_repack.normalize_weborganizer_label("Science, Math & Tech.") == "science_math_and_technology"
    assert topic_repack.normalize_weborganizer_label("Crime & Law") == "crime_and_law"
    assert topic_repack.normalize_weborganizer_label("Adult") == topic_repack.EXCLUDED_TOPIC

    med_article = "Clinical pharmacology and patient diagnosis in hospital surgery and anatomy."
    code_article = "Writing Python functions with pytest unit tests, git modules, and REST APIs."
    law_article = "The Supreme Court verdict on constitutional legislation and contract tort law."
    packed = "\n<eos>\n<bos>\n".join([med_article, code_article, law_article])

    clf = topic_repack.LexicalTopicClassifier()
    vols, counts, excluded = topic_repack.repack_texts_in_memory([packed], clf, target_chars=500)
    assert excluded == 0
    assert counts["health"] == 1
    assert counts["software_development"] == 1
    assert counts["crime_and_law"] == 1
    assert set(vols) == {"health", "software_development", "crime_and_law"}
    for topic in vols:
        assert topic in library_tree.DOLMA_TOPICS


# ---- Library HTTP API tests (local & cloud modes) ----


def test_library_tree_and_rooms_local_mode():
    library_routes.clear_cache()
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    r = client.get("/api/library/tree")
    assert r.status_code == 200
    body = r.json()
    assert len(body["wings"]) == 5
    assert all(len(w["rooms"]) == 5 for w in body["wings"])
    assert set(body["licence_labels"]) == {"free", "credit", "noncommercial", "unrecorded"}

    r_room = client.get("/api/library/room", params={"wing": "english", "room": "australian-english"})
    assert r_room.status_code == 200
    assert r_room.json()["room"]["key"] == "australian-english"

    r_books = client.get(
        "/api/library/room_books",
        params={"wing": "english", "room": "australian-english", "source": "hansard"},
    )
    assert r_books.status_code == 200
    assert r_books.json()["books"] == []

    assert client.get("/api/library/room", params={"wing": "nope", "room": "x"}).status_code == 404
    assert client.get("/api/library/room", params={"wing": "english", "room": "nope"}).status_code == 404


def test_library_sources_and_summary_local_mode():
    library_routes.clear_cache()
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    r_src = client.get("/api/library_sources")
    assert r_src.status_code == 200
    sources = r_src.json()["sources"]
    assert len(sources) > 20
    assert all("publisher_href" in s for s in sources)

    r_sum = client.get("/api/library/summary")
    assert r_sum.status_code == 200
    assert "source_counts" in r_sum.json()


def test_library_tree_and_room_cloud_mode_delegates_to_library_rooms():
    library_routes.clear_cache()
    sample_tree = {
        "wings": [{"key": "english", "name": "English", "about": "", "rooms": [], "documents": 10, "chars": 1000, "licence": {}}],
        "library": {"documents": 12, "placed_documents": 10, "awaiting_documents": 2},
        "licence_labels": {"free": "Free for any use"},
        "unsorted": [],
    }
    sample_room = {
        "wing": {"key": "english", "name": "English", "about": ""},
        "room": {"key": "literature", "name": "Literature", "about": ""},
        "bookcases": [],
        "sources": [],
        "facets": {},
    }
    sample_books = {
        "total": 1,
        "offset": 0,
        "limit": 50,
        "sort": "title",
        "order": "asc",
        "books": [{"id": "pg1", "title": "Test Book"}],
        "facets": {},
    }

    app = create_app(local_mode=False, api_token="")
    client = TestClient(app)

    with (
        patch("nothingup.corpus.library_rooms.tree", return_value=sample_tree) as m_tree,
        patch("nothingup.corpus.library_rooms.room", return_value=sample_room) as m_room,
        patch("nothingup.corpus.library_rooms.books", return_value=sample_books) as m_books,
    ):
        r1 = client.get("/api/library/tree")
        assert r1.status_code == 200
        assert r1.json()["library"]["placed_documents"] == 10
        # Cached on second request
        r2 = client.get("/api/library/tree")
        assert r2.status_code == 200
        assert m_tree.call_count == 1

        r_room = client.get("/api/library/room", params={"wing": "english", "room": "literature"})
        assert r_room.status_code == 200
        assert r_room.json()["room"]["key"] == "literature"
        m_room.assert_called_once()

        r_books = client.get(
            "/api/library/room_books",
            params={"wing": "english", "room": "literature", "licence": "free"},
        )
        assert r_books.status_code == 200
        assert r_books.json()["total"] == 1
        m_books.assert_called_once()

    with patch("nothingup.corpus.library_rooms.room", side_effect=NotFound("no wing 'missing'")):
        assert client.get("/api/library/room", params={"wing": "missing", "room": "x"}).status_code == 404


def test_api_book_error_mapping():
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    with patch("nothingup.factory.library_routes._book_read", side_effect=LookupError("no book nope")):
        assert client.get("/api/book", params={"id": "nope"}).status_code == 404

    with patch("nothingup.factory.library_routes._book_read", side_effect=PermissionError("not readable")):
        assert client.get("/api/book", params={"id": "secret"}).status_code == 403

    with patch(
        "nothingup.factory.library_routes._book_read",
        return_value={"book_id": "pg1", "title": "Hello", "chars": 5, "offset": 0, "text": "Hello"},
    ):
        r = client.get("/api/book", params={"id": "pg1"})
        assert r.status_code == 200
        assert r.json()["text"] == "Hello"
