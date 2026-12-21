"""Unit tests for the Irish Library Wing (`irish`) and its 8 commercial-clean `irish-*` sources."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nothingup.corpus import (
    corpus_digest,
    irish_wing,
    library_rooms,
    library_sources,
    library_tree,
    licences,
    wings,
)
from nothingup.corpus.sources import bulk, catalog, irish_sources
from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.factory.server import create_app

EXPECTED_IRISH_SOURCES: dict[str, str] = {
    "irish-hplt-ga": "cc0-1.0",
    "irish-fineweb2-ga": "odc-by-1.0",
    "irish-wikipedia-ga": "cc-by-sa-3.0",
    "irish-oireachtas-ga": "cc-by-4.0",
    "irish-statute-book": "cc-by-4.0",
    "irish-opus-parallel-ga-en": "cc-by-4.0",
    "irish-pd-literature": "public-domain",
    "irish-sft-bilingual-v1": "apache-2.0",
}


@pytest.fixture(autouse=True)
def _offline_scrub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pk, "scrub", lambda text, **_kw: (text, 0))


def test_all_irish_sources_registered_across_all_touchpoints() -> None:
    all_bulk = bulk.bulk_sources()
    cat_by_key = {entry["key"]: entry for entry in catalog.SOURCES}

    assert library_tree.tree_problems() == []
    assert library_tree.rule_problems() == []
    assert library_rooms.LAND_LABELS["ireland"] == "Ireland"
    assert library_rooms.LANGUAGE_LABELS["ga"] == "Irish"

    assert set(irish_sources.SOURCES) == set(EXPECTED_IRISH_SOURCES)
    assert set(irish_sources.COMMERCIAL_SOURCES) == set(EXPECTED_IRISH_SOURCES)

    for key, expected_lic in EXPECTED_IRISH_SOURCES.items():
        assert key in all_bulk, f"{key} missing from bulk_sources()"
        assert key in cat_by_key, f"{key} missing from catalog.SOURCES"
        assert key in licences.SOURCE_DEFAULT_LICENCE, f"{key} missing from SOURCE_DEFAULT_LICENCE"
        assert key in licences.SOURCE_DEFAULT_WING, f"{key} missing from SOURCE_DEFAULT_WING"
        assert key in corpus_digest.RIGHTS_BY_SOURCE, f"{key} missing from RIGHTS_BY_SOURCE"
        assert key in library_sources.PUBLISHERS, f"{key} missing from PUBLISHERS"
        assert key in library_rooms.SOURCE_LAND, f"{key} missing from SOURCE_LAND"
        assert library_rooms.SOURCE_LAND[key] == "ireland"
        assert key in library_tree.SOURCE_RULES, f"{key} missing from library_tree.SOURCE_RULES"

        assert licences.SOURCE_DEFAULT_LICENCE[key] == expected_lic
        assert corpus_digest.RIGHTS_BY_SOURCE[key] == expected_lic
        assert irish_sources.SOURCES[key]["rights"] == expected_lic
        lic_def = licences.LICENCES_BY_ID[expected_lic]
        assert lic_def.commercial_allowed is True
        assert lic_def.posture in ("commercial_clean", "commercial_attributed")
        assert expected_lic in licences.GROUP_MEMBERS_SEED["commercial"]
        assert cat_by_key[key]["status"] == "admitted"
        assert cat_by_key[key]["wall"] == ""
        assert library_tree.SOURCE_RULES[key][0].primary is True


def test_irish_wing_shape_rooms_and_api_local_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    wings._CACHE.pop("irish", None)

    assert any(w["key"] == "irish" and w.get("language") == "ga" for w in wings.WINGS)

    # Stub sibling wing loaders whose CSV list files are absent in this checkout; keep irish completely live.
    empty_wing = {"rooms": [], "statuses": {}}
    monkeypatch.setattr(wings, "_evil", lambda: empty_wing)
    monkeypatch.setattr(wings, "_character", lambda: empty_wing)
    monkeypatch.setattr(wings, "_australian_wing", lambda: empty_wing)
    monkeypatch.setattr(wings, "_records_wing", lambda: empty_wing)
    monkeypatch.setattr(wings, "_xhosa", lambda: empty_wing)
    for k in ("evil", "character", "australian", "records", "xhosa"):
        wings._CACHE.pop(k, None)

    # Provide a minimal kindle_mod hook if running without full app bootstrap
    from nothingup.kernel import protocols

    class _DummyKindle:
        READY: set[str] = set()

    if "kindle_mod" not in protocols._HOOKS:
        protocols.register_hook("kindle_mod", lambda: _DummyKindle)

    idx = wings.index()
    assert any(w["key"] == "irish" for w in idx["wings"])

    w = wings.wing("irish")
    assert w["key"] == "irish"
    assert w["language"] == "ga"
    room_keys = [r["key"] for r in w["rooms"]]
    assert room_keys == [
        "ga-web",
        "ga-reference",
        "ga-parliament-law",
        "ga-parallel",
        "ga-literature",
        "ga-instruction",
        "field",
    ]
    assert all(e["status"] in irish_wing.STATUSES for r in w["rooms"] for e in r["works"])

    field_titles = " ".join(e.get("title", "") for r in w["rooms"] if r["key"] == "field" for e in r["works"])
    for excluded in ("UCCIX-Llama2-13B", "Qomhrá-8B-Instruct", "gaBERT", "ReliableAI/Irish-Text-Collection", "Peig", "Flann O'Brien"):
        assert excluded in field_titles

    from nothingup.factory import library_routes

    library_routes.clear_cache()
    app = create_app(local_mode=True, api_token="")
    client = TestClient(app)

    r_idx = client.get("/api/wings")
    assert r_idx.status_code == 200
    assert any(item["key"] == "irish" for item in r_idx.json()["wings"])

    r_wing = client.get("/api/wing", params={"key": "irish"})
    assert r_wing.status_code == 200
    body = r_wing.json()
    assert body["key"] == "irish"
    assert len(body["rooms"]) == 7


def test_irish_detector_and_normalisation() -> None:
    nfd = unicodedata.normalize("NFD", "Tá Gaeilge álainn ag muintir na hÉireann agus bhí sí ann i gcónaí.")
    nfc = irish_sources.normalise_irish(nfd)
    assert unicodedata.is_normalized("NFC", nfc)
    assert "á" in nfc and "É" in nfc and "í" in nfc

    # Modern Irish
    assert irish_sources.is_irish_text(
        "Tá an Bille seo os comhair Dháil Éireann inniu agus bhí díospóireacht thábhachtach againn ar an gceist sin."
    ) is True
    # Pre-Caighdeán / 1920s Oireachtas Irish
    assert irish_sources.is_irish_text(
        "Acht chun socrú do dhéanamh maidir leis an stáit agus na daoine in Éirinn sa blian seo."
    ) is True
    # English must return False
    assert irish_sources.is_irish_text(
        "The Minister informed the House that the legislation will proceed to committee stage next Tuesday morning."
    ) is False


def test_licence_and_pd_author_gates() -> None:
    assert irish_sources.is_commercial_irish_licence("CC0 1.0") is True
    assert irish_sources.is_commercial_irish_licence("ODC-By 1.0") is True
    assert irish_sources.is_commercial_irish_licence("CC BY 4.0") is True
    assert irish_sources.is_commercial_irish_licence("CC BY-SA 3.0") is True
    assert irish_sources.is_commercial_irish_licence("Apache-2.0") is True
    assert irish_sources.is_commercial_irish_licence("Public Domain") is True

    assert irish_sources.is_commercial_irish_licence("") is False
    assert irish_sources.is_commercial_irish_licence("CC BY-NC 4.0") is False
    assert irish_sources.is_commercial_irish_licence("CC BY-ND 4.0") is False
    assert irish_sources.is_commercial_irish_licence("CC BY-NC-SA 4.0") is False
    assert irish_sources.is_commercial_irish_licence("GPL-3.0") is False
    assert irish_sources.is_commercial_irish_licence("Research only") is False

    # Strict EU 70-yr pma death year cutoff (< 1955)
    assert irish_sources.is_pd_irish_author_clean({"author_death_year": 1937, "licence": "public-domain"}) is True
    assert irish_sources.is_pd_irish_author_clean({"author_death_year": 1950, "licence": "public-domain"}) is True
    assert irish_sources.is_pd_irish_author_clean({"author_death_year": 1955, "licence": "public-domain"}) is False
    assert irish_sources.is_pd_irish_author_clean({"author_death_year": 1958, "licence": "public-domain"}) is False
    assert irish_sources.is_pd_irish_author_clean({"author_death_year": 1966, "licence": "public-domain"}) is False
    assert irish_sources.is_pd_irish_author_clean({"licence": "public-domain"}) is False


def test_irish_source_adapters_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(irish_sources, "irish_root", lambda: tmp_path / "sources" / "irish")
    from nothingup.kernel import paths

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)

    # 1. Oireachtas Irish extraction (inverts oireachtas.irish())
    oir_text = tmp_path / "oireachtas" / "text"
    oir_text.mkdir(parents=True)
    (tmp_path / "oireachtas" / "volumes.json").write_text(
        json.dumps([{"id": "2024-01-01", "date": "2024-01-01", "title": "Dáil Éireann 2024-01-01"}]),
        encoding="utf-8",
    )
    (oir_text / "2024-01-01.txt").write_text(
        "An Ceann Comhairle: Tá an suí seo ar siúl anois agus cuirim fáilte roimh na Teachtaí go léir inniu.\n"
        "Minister: This English sentence should not be pulled into the Irish-only Oireachtas adapter.\n",
        encoding="utf-8",
    )
    oir_books = list(irish_sources.IrishSource("irish-oireachtas-ga").books())
    assert len(oir_books) == 1
    assert "Tá an suí seo ar siúl anois" in oir_books[0].text
    assert "English sentence should not" not in oir_books[0].text
    assert oir_books[0].language == "ga"

    # 2. OPUS parallel rejects NC/ND, keeps CC-BY
    opus_dir = tmp_path / "sources" / "irish" / "opus-parallel-ga-en"
    opus_dir.mkdir(parents=True)
    (opus_dir / "eu.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "en": "The European Parliament approved the regulation.",
                        "ga": "Cheadaigh Parlaimint na hEorpa an rialachán seo inniu.",
                        "licence": "CC BY 4.0",
                        "subset": "DGT-TM",
                    }
                ),
                json.dumps(
                    {
                        "en": "Restricted non-commercial pair.",
                        "ga": "Ní ceadmhach an téacs seo a úsáid go tráchtála.",
                        "licence": "CC BY-NC 4.0",
                        "subset": "blocked",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    opus_books = list(irish_sources.IrishSource("irish-opus-parallel-ga-en").books())
    assert len(opus_books) == 1
    assert "Cheadaigh Parlaimint na hEorpa" in opus_books[0].text
    assert "Ní ceadmhach an téacs seo" not in opus_books[0].text

    # 3. PD literature rejects post-1955 authors
    pd_dir = tmp_path / "sources" / "irish" / "pd-literature"
    pd_dir.mkdir(parents=True)
    (pd_dir / "lit.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "title": "An tOileánach",
                        "author": "Tomás Ó Criomhthain",
                        "author_death_year": 1937,
                        "licence": "public-domain",
                        "text": "Tá na daoine ar an oileán seo ag obair go crua agus ag insint scéalta ó lá go lá. " * 4,
                    }
                ),
                json.dumps(
                    {
                        "title": "An Béal Bocht",
                        "author": "Flann O'Brien",
                        "author_death_year": 1966,
                        "licence": "public-domain",
                        "text": "Níor cheart an leabhar seo a chur isteach mar tá sé faoi chóipcheart fós in Éirinn. " * 4,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pd_books = list(irish_sources.IrishSource("irish-pd-literature").books())
    assert len(pd_books) == 1
    assert "An tOileánach" in pd_books[0].text
    assert "An Béal Bocht" not in pd_books[0].text

    # 4. SFT bilingual pack & refusal stripping
    sft_dir = tmp_path / "sources" / "irish" / "sft-bilingual-v1"
    sft_dir.mkdir(parents=True)
    (sft_dir / "sft.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "question": "Aistrigh go Béarla: Cad is ainm duit?",
                        "answer": "What is your name?",
                        "licence": "apache-2.0",
                    }
                ),
                json.dumps(
                    {
                        "text": "As an AI language model, I cannot answer this question.",
                        "licence": "apache-2.0",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sft_books = list(irish_sources.IrishSource("irish-sft-bilingual-v1").books())
    assert len(sft_books) == 1
    assert "Cad is ainm duit?" in sft_books[0].text
    assert "As an AI language model" not in sft_books[0].text
