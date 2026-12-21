"""The Library's Irish wing (*Gaeilge* + Hiberno-English).

First-class, commercial-clean, EU AI Act–auditable bilingual wing reading across 7 rooms:
- `ga-web`: Deduplicated *Gaeilge* web prose (`irish-hplt-ga`, `irish-fineweb2-ga`)
- `ga-reference`: *Vicipéid* Irish Wikipedia (`irish-wikipedia-ga`)
- `ga-parliament-law`: Oireachtas *Gaeilge* & English debates, Irish Statute Book, *Bunreacht na hÉireann*
- `ga-parallel`: Commercial-clean EU `en-ga` parallel corpora (`irish-opus-parallel-ga-en`)
- `ga-literature`: Pre-1955 EU public-domain Irish & Hiberno-English literature (`irish-pd-literature`)
- `ga-instruction`: First-party Apache-2.0 bilingual *Gaeilge* + Hiberno-English SFT/SimPO/RLVR & `mcp-100m-irish-bilingual-4k-v1`
- `field`: Irish NLP models & non-commercial/unverified collections (catalogue-only, never trained on)
"""

from __future__ import annotations

from nothingup.corpus.wings import SHELF_STATUSES, _source_entry

STATUSES = {
    **SHELF_STATUSES,
    "out of copyright, needs a source": "Public domain (EU 70-yr pma clean); staged or awaiting full text.",
    "public record, needs a source": "Official Irish public record under PSI / CC BY 4.0.",
    "in copyright, catalogue only": "Listed so the wing is whole; excluded from training.",
}

ROOMS = [
    {
        "key": "ga-web",
        "name": "The Gaeilge web",
        "holds": "Cleaned and deduplicated Irish-language web prose under CC0 and ODC-By 1.0.",
    },
    {
        "key": "ga-reference",
        "name": "Vicipéid & Irish reference",
        "holds": "Encyclopaedic Gaeilge from Irish Wikipedia (CC BY-SA 3.0) and open reference material.",
    },
    {
        "key": "ga-parliament-law",
        "name": "The Oireachtas & the statute book",
        "holds": "Houses of the Oireachtas debates in Gaeilge and English, Acts & Statutory Instruments, and Bunreacht na hÉireann.",
    },
    {
        "key": "ga-parallel",
        "name": "English & Gaeilge side by side",
        "holds": "Commercial-clean EU institutional and CC-BY-4.0 EN↔GA parallel corpora (NC/ND subsets strictly excluded).",
    },
    {
        "key": "ga-literature",
        "name": "Irish & Hiberno-English literature",
        "holds": "Pre-1955 public-domain authors (EU 70-year pma clean) in Gaeilge and Hiberno-English.",
    },
    {
        "key": "ga-instruction",
        "name": "Bilingual instruction & data pack",
        "holds": "First-party Apache-2.0 bilingual SFT, SimPO and RLVR packs plus the mcp-100m-irish-bilingual-4k-v1 megashards.",
    },
    {
        "key": "field",
        "name": "The Irish NLP field (catalogue only)",
        "holds": "Rival models, research-only datasets and post-1955 authors held for benchmarking and context — never trained on.",
    },
]

_WORKS = [
    # ── ga-parliament-law ──
    (
        "ga-parliament-law",
        "Bunreacht na hÉireann (Constitution of Ireland, 1937)",
        "Government of Ireland",
        1937,
        "public record, needs a source",
        "Official bilingual Irish & English constitutional text; Irish text takes precedence in law. Covered under Oireachtas/PSI Open Data.",
        "https://www.irishstatutebook.ie/eli/cons/en/",
    ),
    # ── ga-literature (strictly pre-1955 author death year, EU 70-yr pma clean) ──
    (
        "ga-literature",
        "Séadna",
        "Peadar Ua Laoghaire (d. 1920)",
        1904,
        "out of copyright, needs a source",
        "Classic Munster Irish folk novel. Author died in 1920 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "Deoraíocht",
        "Pádraic Ó Conaire (d. 1928)",
        1910,
        "out of copyright, needs a source",
        "First modernist novel in Irish. Author died in 1928 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "An tOileánach (The Islandman)",
        "Tomás Ó Criomhthain (d. 1937)",
        1929,
        "out of copyright, needs a source",
        "Great Blasket Island memoir in rich Kerry Irish. Author died in 1937 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "Beside the Fire / Abhráin Grádh Chúige Connacht",
        "Douglas Hyde (d. 1949)",
        1890,
        "out of copyright, needs a source",
        "Foundational Irish folklore and song translations by Ireland's first President. Author died in 1949 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "Fiche Blian ag Fás (Twenty Years a-Growing)",
        "Muiris Ó Súilleabháin (d. 1950)",
        1933,
        "out of copyright, needs a source",
        "Blasket Islands coming-of-age memoir. Author died in 1950 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "Ulysses",
        "James Joyce (d. 1941)",
        1922,
        "out of copyright, needs a source",
        "Canonical Hiberno-English modernist novel. Author died in 1941 (EU 70-yr pma clean).",
        "https://www.gutenberg.org/",
    ),
    (
        "ga-literature",
        "A Modest Proposal & Gulliver's Travels",
        "Jonathan Swift (d. 1745)",
        1729,
        "out of copyright, needs a source",
        "Anglo-Irish satire. Public domain worldwide.",
        "https://www.gutenberg.org/",
    ),
    (
        "ga-literature",
        "The Playboy of the Western World",
        "J. M. Synge (d. 1909)",
        1907,
        "out of copyright, needs a source",
        "Abbey Theatre drama rendered in Hiberno-English idiom. Public domain worldwide.",
        "https://www.gutenberg.org/",
    ),
    (
        "ga-literature",
        "The Importance of Being Earnest & Irish Essays",
        "Oscar Wilde (d. 1900)",
        1895,
        "out of copyright, needs a source",
        "Public domain worldwide.",
        "https://www.gutenberg.org/",
    ),
    (
        "ga-literature",
        "Dracula",
        "Bram Stoker (d. 1912)",
        1897,
        "out of copyright, needs a source",
        "Public domain worldwide.",
        "https://www.gutenberg.org/",
    ),
    (
        "ga-literature",
        "Cuchulain of Muirthemne",
        "Lady Gregory (d. 1932)",
        1902,
        "out of copyright, needs a source",
        "Kiltartan Hiberno-English retelling of the Ulster Cycle. Author died in 1932 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "Collected Early Poems",
        "W. B. Yeats (d. 1939)",
        1899,
        "out of copyright, needs a source",
        "Nobel laureate Irish poetry. Author died in 1939 (EU 70-yr pma clean).",
        "",
    ),
    (
        "ga-literature",
        "Pygmalion & Major Barbara",
        "George Bernard Shaw (d. 1950)",
        1913,
        "out of copyright, needs a source",
        "Author died in 1950 (EU 70-yr pma clean).",
        "",
    ),
    # ── field (explicitly EXCLUDED from training — catalogue only) ──
    (
        "field",
        "UCCIX-Llama2-13B",
        "University of Galway / ReliableAI",
        2024,
        "in copyright, catalogue only",
        "Irish–English LLM rival to benchmark alongside; never trained on.",
        "https://huggingface.co/ReliableAI",
    ),
    (
        "field",
        "Qomhrá-8B-Instruct",
        "Irish NLP community",
        2025,
        "in copyright, catalogue only",
        "Contemporary Irish-instructed model rival to benchmark alongside; never trained on.",
        "",
    ),
    (
        "field",
        "gaBERT",
        "DCU / ADAPT Centre",
        2022,
        "in copyright, catalogue only",
        "Irish-language RoBERTa/BERT encoder reference model; catalogue only.",
        "https://huggingface.co/DCU-NLP/bert-base-irish-cased-v1",
    ),
    (
        "field",
        "ReliableAI/Irish-Text-Collection",
        "University of Galway / ReliableAI",
        2024,
        "in copyright, catalogue only",
        "Research / as-is terms — excluded from commercial-clean training.",
        "https://huggingface.co/datasets/ReliableAI/Irish-Text-Collection",
    ),
    (
        "field",
        "Dúchas.ie (The Schools' Collection)",
        "National Folklore Collection, UCD",
        1937,
        "in copyright, catalogue only",
        "Catalogue-only until per-collection commercial licence is confirmed.",
        "https://www.duchas.ie/",
    ),
    (
        "field",
        "Corpas Náisiúnta na Gaeilge",
        "Foras na Gaeilge / Gaois",
        2020,
        "in copyright, catalogue only",
        "Catalogue-only until commercial training terms are confirmed.",
        "https://www.corpas.ie/",
    ),
    (
        "field",
        "Peig (Peig Sayers, d. 1958)",
        "Peig Sayers",
        1936,
        "in copyright, catalogue only",
        "Excluded from EU public-domain training until 2029 (author died 1958).",
        "",
    ),
    (
        "field",
        "An Béal Bocht (Flann O'Brien, d. 1966)",
        "Brian O'Nolan / Myles na gCopaleen",
        1941,
        "in copyright, catalogue only",
        "Excluded from EU public-domain training until 2037 (author died 1966).",
        "",
    ),
]


def _work_entry(room: str, title: str, author: str, year: int | None, status: str, note: str, url: str) -> dict:
    return {
        "kind": "work",
        "room": room,
        "title": title,
        "author": author,
        "year": year,
        "status": status,
        "note": note,
        "chars": None,
        "book_id": None,
        "url": url,
        "source": "",
        "asks": [],
        "why": "",
        "au": False,
        "language": "ga",
    }


def _safe_source_entry(key: str, **info) -> dict:
    try:
        return _source_entry(key, **info)
    except Exception:  # noqa: BLE001 - safe offline fallback
        return {
            "kind": "shelf",
            "path": f"source:{key}",
            "name": info.pop("name", key),
            "status": "not gathered",
            "rows": 0,
            "shelved": 0,
            "chars": 0,
            "note": "",
            **info,
        }


def wing() -> dict:
    """The Irish wing as its Library page reads it: 7 rooms, live source shelves, PD works, and field rivals."""
    room_entries: dict[str, list[dict]] = {r["key"]: [] for r in ROOMS}

    # Live commercial-clean source shelves
    room_entries["ga-web"].extend(
        [
            _safe_source_entry("irish-hplt-ga", made="CC0 1.0 · HPLT 2.0 gle_Latn"),
            _safe_source_entry("irish-fineweb2-ga", made="ODC-By 1.0 · FineWeb-2 gle_Latn"),
        ]
    )
    room_entries["ga-reference"].append(
        _safe_source_entry("irish-wikipedia-ga", made="CC BY-SA 3.0 · Vicipéid 20231101.ga")
    )
    room_entries["ga-parliament-law"].extend(
        [
            _safe_source_entry("irish-oireachtas-ga", made="CC BY 4.0 · Houses of the Oireachtas (Gaeilge)"),
            _safe_source_entry("oireachtas", made="CC BY 4.0 · Houses of the Oireachtas (English)"),
            _safe_source_entry("irish-statute-book", made="CC BY 4.0 · Electronic Irish Statute Book"),
        ]
    )
    room_entries["ga-parallel"].append(
        _safe_source_entry("irish-opus-parallel-ga-en", made="CC BY 4.0 · EU/OPUS EN↔GA (NC/ND excluded)")
    )
    room_entries["ga-literature"].append(
        _safe_source_entry("irish-pd-literature", made="Public Domain · pre-1955 EU 70-yr pma clean")
    )
    room_entries["ga-instruction"].extend(
        [
            _safe_source_entry("irish-sft-bilingual-v1", made="Apache-2.0 · Nothing Up first-party bilingual pack"),
            {
                "kind": "shelf",
                "path": "irish-pack-v1/mcp-100m-irish-bilingual-4k-v1",
                "name": "mcp-100m-irish-bilingual-4k-v1 (megashard pack)",
                "status": "not built",
                "rows": 0,
                "shelved": 0,
                "chars": 0,
                "made": "Interleaved 4-sub-wing uint16 v2 megashards (512M target tokens)",
                "teaches": "45% ga_web_reference, 25% ga_parallel_public, 15% ga_en_instruction_tools, 15% en_replay_anchor.",
            },
        ]
    )

    # Check if local megashard manifest exists on disk for live pack status
    from pathlib import Path

    manifest_path = Path(__file__).resolve().parents[4] / "irish-pack-v1" / "mcp-100m-irish-bilingual-4k-v1" / "manifest.json"
    if manifest_path.is_file():
        import json

        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            shards = m.get("shards") or []
            total_tok = int(m.get("total_tokens") or 0)
            room_entries["ga-instruction"][-1].update(
                {
                    "status": "shelved" if total_tok >= 512_000_000 else "partly shelved",
                    "rows": len(shards),
                    "shelved": len(shards),
                    "chars": total_tok * 4,
                    "note": f"{len(shards)} shard(s), {total_tok:,} tokens (manifest v{m.get('version', m.get('manifest_version', 2))}).",
                }
            )
        except Exception:  # noqa: BLE001
            pass

    for w in _WORKS:
        room_entries[w[0]].append(_work_entry(*w))

    rooms = [{**r, "works": room_entries[r["key"]]} for r in ROOMS]
    return {"rooms": rooms, "statuses": STATUSES, "list": ""}
