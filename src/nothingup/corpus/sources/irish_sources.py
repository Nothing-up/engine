"""Irish (Gaeilge) & Hiberno-English commercial-clean corpus adapters.

Reads local/staged files under `<data_dir>/sources/irish/<group>/` (and reuses `<data_dir>/oireachtas/` for
`irish-oireachtas-ga`, inverting `oireachtas.irish()`), enforces UTF-8 NFC normalisation, Irish language
detection, strict commercial-eligible licence gating (hard-rejecting NC/ND/GPL/unverified records and post-1955
authors), applies `plain_knowledge.scrub` benchmark decontamination, and yields ~4M-char `BulkBook` volumes.

Commercial-eligible sources (`wall == ""`):
- `irish-hplt-ga`             (`cc0-1.0`)       — HPLT 2.0 Cleaned (`gle_Latn`)
- `irish-fineweb2-ga`         (`odc-by-1.0`)    — FineWeb-2 (`gle_Latn`)
- `irish-wikipedia-ga`        (`cc-by-sa-3.0`)  — Vicipéid (`wikimedia/wikipedia` `20231101.ga`)
- `irish-oireachtas-ga`       (`cc-by-4.0`)     — Houses of the Oireachtas Irish-language debates
- `irish-statute-book`        (`cc-by-4.0`)     — Electronic Irish Statute Book & Bunreacht na hÉireann
- `irish-opus-parallel-ga-en` (`cc-by-4.0`)     — EU institutional `en-ga` parallel corpora (CC-BY subsets only)
- `irish-pd-literature`       (`public-domain`) — Pre-1955 Irish & Hiberno-English public-domain authors (EU 70-yr pma)
- `irish-sft-bilingual-v1`    (`apache-2.0`)    — First-party bilingual Gaeilge + Hiberno-English instruction/tools
"""

from __future__ import annotations

import bz2
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-21"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
EU_PD_DEATH_CUTOFF = 1955  # Strictly pre-1955 deaths clear EU 70-yr pma (2026 - 71 = 1955)


def irish_root() -> Path:
    return paths.data_dir() / "sources" / "irish"


SOURCES: dict[str, dict[str, Any]] = {
    "irish-hplt-ga": {
        "group": "hplt-ga",
        "wing": "english",
        "land": "ireland",
        "prefix": "ga-hplt-",
        "language": "ga",
        "name": "HPLT 2.0 Cleaned — Irish (gle_Latn)",
        "authors": "HPLT Consortium (Common Crawl & Internet Archive contributors)",
        "publisher": "High Performance Language Technologies (HPLT)",
        "rights": "cc0-1.0",
        "licence": "CC0 1.0 Universal (HPLT/HPLT2.0_cleaned gle_Latn subset)",
        "url": "https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned",
        "holds": "Cleaned and deduplicated Gaeilge web prose (~491k docs, ~1.15 GB) from HPLT 2.0 gle_Latn.",
        "wall": "",
    },
    "irish-fineweb2-ga": {
        "group": "fineweb2-ga",
        "wing": "english",
        "land": "ireland",
        "prefix": "ga-fw2-",
        "language": "ga",
        "name": "FineWeb-2 — Irish (gle_Latn)",
        "authors": "Hugging Face FW contributors (Common Crawl)",
        "publisher": "Hugging Face (HuggingFaceFW/fineweb-2)",
        "rights": "odc-by-1.0",
        "licence": "ODC-By 1.0 (HuggingFaceFW/fineweb-2 gle_Latn subset)",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        "holds": "Deduplicated Gaeilge web corpus (~654k docs, ~843 MB) from FineWeb-2 gle_Latn.",
        "wall": "",
    },
    "irish-wikipedia-ga": {
        "group": "wikipedia-ga",
        "wing": "knowledge",
        "land": "ireland",
        "prefix": "ga-wiki-",
        "language": "ga",
        "name": "Vicipéid (Irish Wikipedia, 20231101.ga)",
        "authors": "Vicipéid contributors",
        "publisher": "Wikimedia Foundation (ga.wikipedia.org)",
        "rights": "cc-by-sa-3.0",
        "licence": "CC BY-SA 3.0 (wikimedia/wikipedia 20231101.ga)",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "holds": "Encyclopaedic Gaeilge articles (~60k pages) from Irish Wikipedia (Vicipéid).",
        "wall": "",
    },
    "irish-oireachtas-ga": {
        "group": "oireachtas-ga",
        "wing": "english",
        "land": "ireland",
        "prefix": "ga-oir-",
        "language": "ga",
        "name": "Houses of the Oireachtas Debates — Gaeilge",
        "authors": "Houses of the Oireachtas",
        "publisher": "Houses of the Oireachtas (Open Data)",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Oireachtas Open Data PSI Licence)",
        "url": "https://www.oireachtas.ie/en/open-data/",
        "holds": "Irish-language parliamentary sittings and turns from Dáil Éireann, Seanad Éireann and committees.",
        "wall": "",
    },
    "irish-statute-book": {
        "group": "statute-book",
        "wing": "knowledge",
        "land": "ireland",
        "prefix": "ga-eisb-",
        "language": "ga",
        "name": "Electronic Irish Statute Book & Bunreacht na hÉireann",
        "authors": "Office of the Attorney General / Houses of the Oireachtas",
        "publisher": "Government of Ireland (irishstatutebook.ie)",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Oireachtas / Public Sector Information Open Data PSI Licence)",
        "url": "https://www.irishstatutebook.ie/",
        "holds": "Acts of the Oireachtas, Statutory Instruments, and Bunreacht na hÉireann (Irish & English).",
        "wall": "",
    },
    "irish-opus-parallel-ga-en": {
        "group": "opus-parallel-ga-en",
        "wing": "knowledge",
        "land": "ireland",
        "prefix": "ga-opus-",
        "language": "ga",
        "name": "EU & OPUS Parallel Corpora (EN↔GA, CC-BY subsets only)",
        "authors": "EU Institutions / DGT / OPUS contributors",
        "publisher": "European Commission DGT / OPUS / eSTÓR",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (DGT-TM, EUbookshop, OPUS-100 en-ga, eSTÓR CC-BY-4.0 subsets only; NC/ND excluded)",
        "url": "https://opus.nlpl.eu/",
        "holds": "Sentence- and document-aligned English–Irish parallel text from EU institutional and CC-BY open corpora.",
        "wall": "",
    },
    "irish-pd-literature": {
        "group": "pd-literature",
        "wing": "english",
        "land": "ireland",
        "prefix": "ga-pdlit-",
        "language": "ga",
        "name": "Irish & Hiberno-English Public-Domain Literature (pre-1955)",
        "authors": "Pre-1955 Irish authors (EU 70-yr pma clean)",
        "publisher": "Nothing Up Public-Domain Irish Shelf",
        "rights": "public-domain",
        "licence": "Public Domain (EU 70-year pma clean; author death year strictly < 1955)",
        "url": "https://www.gutenberg.org/",
        "holds": "Public-domain Gaeilge and Hiberno-English classics (Ua Laoghaire, Ó Conaire, Ó Criomhthain, Hyde, Ó Súilleabháin, Swift, Wilde, Synge, Stoker, Lady Gregory, Yeats, Joyce, Shaw).",
        "wall": "",
    },
    "irish-sft-bilingual-v1": {
        "group": "sft-bilingual-v1",
        "wing": "conversation",
        "land": "ireland",
        "prefix": "ga-sft-",
        "language": "ga",
        "name": "Nothing Up Bilingual Irish SFT Pack v1",
        "authors": "Nothing Up",
        "publisher": "Nothing Up (first-party Apache-2.0)",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 (first-party bilingual Gaeilge + Hiberno-English instruction, tools & restraint)",
        "url": "https://nothingup.org/library/wings/irish",
        "holds": "First-party bilingual Gaeilge ↔ English instruction, translation, Irish public-sector tool calling, structured JSON extraction, and epistemic restraint.",
        "wall": "",
    },
}

COMMERCIAL_SOURCES: tuple[str, ...] = tuple(k for k, v in SOURCES.items() if not v["wall"])


# --------------------------------------------------------------------------------------------- text & licence helpers


_EN_STOPWORDS = frozenset(
    "the and of to that is in it for be this was have has not with on are as by we i you he she they why what from at or".split()
)
# Modern + classic / pre-Caighdeán Irish stopwords (covers 1919-1950 Oireachtas & PD literature too)
_GA_STOPWORDS = frozenset(
    (
        "agus na bhí atá tá níl ag ní seo sin acht ach chun sé sí mé leis aige dtí gur nach sa san é í ó ná mbeidh "
        "do ar le go an ina ón den don faoi thar idir mar gan más mura cé cad cén cá nuair féin eile uile go bhfuil "
        "raibh bheidh bheith cur dhéanamh rá ann anois inniu amárach inné maidir leis naomh éire éireann gaeilge "
        "gaeilgeadh dáil seanad rialtas stát lucht muintir baile fear bean leanbh lá oíche blian bliain blianta"
    ).split()
)
_FADA_CHARS = frozenset("áéíóúÁÉÍÓÚ")

_DISALLOWED_LICENCE_RE = re.compile(
    r"non[\s-]?commercial|\bby[\s_-]*nc\b|no[\s-]?deriv|\bby[\s_-]*nd\b|\bgpl\b|\blgpl\b|"
    r"\bgfdl\b|all\s+rights\s+reserved|research\s+only|as[\s-]?is\s+only|nc[\s-]?sa|nc[\s-]?nd",
    re.I,
)
_ALLOWED_LICENCE_RE = re.compile(
    r"\bcc0\b|public[\s-]?domain|\bodc[\s-]?by\b|\bapache[\s-]?2\.0\b|\bmit\b|\bbsd\b|"
    r"\bcc[\s-]?by(?:[\s-]?sa)?(?:[\s-]?[234]\.0)?\b|creative\s+commons\s+(?:attribution|zero)|"
    r"oireachtas.*psi|psi\s+licence",
    re.I,
)
_REFUSAL_RE = re.compile(
    r"as an ai language model|as a large language model|i['’]m sorry,?\s+but as an ai|"
    r"i cannot fulfill this request|docs/gdn-q4|gdn-q4",
    re.I,
)


def normalise_irish(text: str) -> str:
    """Apply UTF-8 NFC normalisation preserving síneadh fada (áéíóúÁÉÍÓÚ) and tidying line endings."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def is_irish_text(text: str, *, min_words: int = 6) -> bool:
    """Detect Modern and pre-Caighdeán Irish (Gaeilge) using stopword density and síneadh fada rate.

    Designed to invert `oireachtas.irish()` cleanly while staying accurate across short parliamentary turns,
    Vicipéid entries, and pre-1955 literature.
    """
    cleaned = normalise_irish(text)
    if not cleaned:
        return False
    # Strip speaker prefix ("An Ceann Comhairle: ...") before scoring stopwords
    body = cleaned.split(":", 1)[-1] if ":" in cleaned[:80] else cleaned
    words = [w.strip(".,;:!?\"'()[]{}«»—–-").lower() for w in body.split()]
    words = [w for w in words if w and any(ch.isalpha() for ch in w)]
    if len(words) < min_words:
        return False
    en_rate = sum(w in _EN_STOPWORDS for w in words) / len(words)
    ga_rate = sum(w in _GA_STOPWORDS for w in words) / len(words)
    fada_rate = sum(ch in _FADA_CHARS for ch in body) / len(words)
    return en_rate < 0.12 and (ga_rate >= 0.12 or (ga_rate >= 0.06 and fada_rate >= 0.25) or fada_rate >= 0.35)


def is_commercial_irish_licence(licence: str) -> bool:
    """Strict commercial-clean licence check. Hard-rejects NC, ND, GPL, LGPL, GFDL, blank or unknown terms."""
    lic = (licence or "").strip()
    if not lic:
        return False
    if _DISALLOWED_LICENCE_RE.search(lic):
        return False
    return bool(_ALLOWED_LICENCE_RE.search(lic))


def is_pd_irish_author_clean(rec: dict[str, Any]) -> bool:
    """Enforce EU 70-year post-mortem-auctoris public-domain cutoff (death year strictly < 1955)."""
    death_year = rec.get("author_death_year")
    if death_year is None:
        return False
    try:
        dy = int(death_year)
    except (TypeError, ValueError):
        return False
    if dy >= EU_PD_DEATH_CUTOFF:
        return False
    lic = str(rec.get("licence") or rec.get("license") or "public-domain").strip()
    return is_commercial_irish_licence(lic)


# --------------------------------------------------------------------------------------------- packing helpers


def _header(key: str, vol_title: str) -> str:
    s = SOURCES[key]
    return (
        f"# {vol_title}\n"
        f"Source: {s['name']} ({s['url']})\n"
        f"Licence: {s['licence']}\n"
        f"Converted to plain text by Nothing Up ({SNAPSHOT}), NFC-normalised & benchmark-decontaminated."
    )


def _pack_volumes(key: str, pieces: Iterable[str], *, published: int = 2026) -> Iterator[BulkBook]:
    s = SOURCES[key]
    buf: list[str] = []
    size = dropped_total = vol_n = 0

    def flush() -> BulkBook:
        nonlocal buf, size, dropped_total, vol_n
        vol_n += 1
        title = f"{s['name']} · volume {vol_n}"
        book = BulkBook(
            ident=safe_id(f"{vol_n:04d}"),
            title=title,
            authors=s["authors"],
            language=s["language"],
            published=published,
            origin=s["url"],
            text=SEP.join([_header(key, title), *buf]) + "\n",
            extra={
                "pieces": len(buf),
                "left_out_for_evals": dropped_total,
                "group": s["group"],
                "rights": s["rights"],
                "wall": s["wall"],
            },
        )
        buf, size, dropped_total = [], 0, 0
        return book

    for raw_piece in pieces:
        norm = normalise_irish(raw_piece)
        if not norm or _REFUSAL_RE.search(norm):
            continue
        cleaned, dropped = pk.scrub(norm, min_chars=120)
        dropped_total += dropped
        if not cleaned:
            continue
        if len(cleaned) > TARGET_CHARS:
            paras = cleaned.split("\n\n")
            chunk: list[str] = []
            csize = 0
            for p in paras:
                if chunk and csize + len(p) > TARGET_CHARS // 2:
                    sub = "\n\n".join(chunk)
                    if buf and size + len(sub) > TARGET_CHARS:
                        yield flush()
                    buf.append(sub)
                    size += len(sub) + len(SEP)
                    chunk, csize = [], 0
                chunk.append(p)
                csize += len(p) + 2
            if chunk:
                sub = "\n\n".join(chunk)
                if buf and size + len(sub) > TARGET_CHARS:
                    yield flush()
                buf.append(sub)
                size += len(sub) + len(SEP)
            continue
        if buf and size + len(cleaned) > TARGET_CHARS:
            yield flush()
        buf.append(cleaned)
        size += len(cleaned) + len(SEP)
    if buf:
        yield flush()


# --------------------------------------------------------------------------------------------- source readers


def _iter_jsonl_or_parquet_texts(
    base: Path,
    *,
    require_irish: bool = True,
    licence_gate: bool = False,
    text_field: str = "text",
) -> Iterator[str]:
    if not base.exists():
        return
    for jp in sorted(base.glob("*.jsonl")):
        with jp.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if licence_gate:
                    lic = str(rec.get("licence") or rec.get("license") or "")
                    if not is_commercial_irish_licence(lic):
                        continue
                txt = str(rec.get(text_field) or "").strip()
                if not txt:
                    continue
                if require_irish and not is_irish_text(txt):
                    continue
                title = str(rec.get("title") or "").strip()
                yield f"== {title} ==\n\n{txt}" if title else txt

    for pq_path in sorted(base.glob("*.parquet")):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return
        pf = pq.ParquetFile(pq_path)
        cols = [c for c in (text_field, "title", "licence", "license") if c in pf.schema_arrow.names]
        if text_field not in cols:
            continue
        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            for row in batch.to_pylist():
                if licence_gate:
                    lic = str(row.get("licence") or row.get("license") or "")
                    if not is_commercial_irish_licence(lic):
                        continue
                txt = str(row.get(text_field) or "").strip()
                if not txt:
                    continue
                if require_irish and not is_irish_text(txt):
                    continue
                title = str(row.get("title") or "").strip()
                yield f"== {title} ==\n\n{txt}" if title else txt


def _oireachtas_ga_pieces() -> Iterator[str]:
    """Invert `oireachtas.irish()` on `<data_dir>/oireachtas` (and also read staged `sources/irish/oireachtas-ga`)."""
    from nothingup.corpus.sources.oireachtas import irish as _oireachtas_irish

    root = paths.data_dir() / "oireachtas"
    vols_path = root / "volumes.json"
    if vols_path.is_file():
        vols = json.loads(vols_path.read_text(encoding="utf-8"))
        for v in sorted(vols, key=lambda x: (x.get("date", ""), x.get("id", ""))):
            f = root / "text" / f"{v['id']}.txt"
            if not f.exists():
                continue
            ga_lines = [
                ln for ln in f.read_text(encoding="utf-8", errors="replace").splitlines()
                if _oireachtas_irish(ln) or is_irish_text(ln)
            ]
            if ga_lines:
                yield f"{v.get('title', v['id'])}\n\n" + "\n".join(ga_lines)

    staged = irish_root() / SOURCES["irish-oireachtas-ga"]["group"]
    yield from _iter_jsonl_or_parquet_texts(staged, require_irish=True)


def _statute_book_pieces(base: Path) -> Iterator[str]:
    if not base.exists():
        return
    # JSONL records (acts, SIs, Bunreacht na hÉireann)
    yield from _iter_jsonl_or_parquet_texts(base, require_irish=False, licence_gate=True)
    # Plain XML files (eISB XML dumps)
    for xp in sorted(base.rglob("*.xml")):
        try:
            root = ET.fromstring(xp.read_text(encoding="utf-8", errors="replace"))
        except ET.ParseError:
            continue
        title = xp.stem
        texts = [re.sub(r"\s+", " ", t).strip() for t in root.itertext() if t and t.strip()]
        body = "\n".join(t for t in texts if len(t) >= 8)
        if len(body) >= 120:
            yield f"== {title} ==\n\n{body}"


def _opus_parallel_pieces(base: Path) -> Iterator[str]:
    """Read commercial-only EN↔GA parallel pairs (`en`, `ga`, `licence`) and format side-by-side blocks."""
    if not base.exists():
        return
    for jp in sorted(base.glob("*.jsonl")):
        with jp.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                lic = str(rec.get("licence") or rec.get("license") or "")
                if not is_commercial_irish_licence(lic):
                    continue
                en = normalise_irish(str(rec.get("en") or rec.get("source") or ""))
                ga = normalise_irish(str(rec.get("ga") or rec.get("target") or ""))
                if not en or not ga:
                    continue
                if not is_irish_text(ga, min_words=4):
                    continue
                subset = str(rec.get("subset") or rec.get("corpus") or "eu-ga-parallel").strip()
                yield f"== EN-GA Parallel ({subset}) ==\nEnglish: {en}\nGaeilge: {ga}"

    for pq_path in sorted(base.glob("*.parquet")):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return
        pf = pq.ParquetFile(pq_path)
        names = set(pf.schema_arrow.names)
        if not ({"en", "ga"} <= names or {"translation"} <= names):
            continue
        for batch in pf.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                lic = str(row.get("licence") or row.get("license") or "")
                if not is_commercial_irish_licence(lic):
                    continue
                if "en" in row and "ga" in row:
                    en = normalise_irish(str(row.get("en") or ""))
                    ga = normalise_irish(str(row.get("ga") or ""))
                else:
                    tr = row.get("translation") or {}
                    en = normalise_irish(str(tr.get("en") or ""))
                    ga = normalise_irish(str(tr.get("ga") or ""))
                if en and ga and is_irish_text(ga, min_words=4):
                    yield f"English: {en}\nGaeilge: {ga}"


def _pd_literature_pieces(base: Path) -> Iterator[str]:
    """Read pre-1955 Irish & Hiberno-English public-domain texts, enforcing strict EU 70-yr pma death cutoff."""
    if not base.exists():
        return
    for jp in sorted(base.glob("*.jsonl")):
        with jp.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not is_pd_irish_author_clean(rec):
                    continue
                title = str(rec.get("title") or "").strip()
                author = str(rec.get("author") or "").strip()
                body = normalise_irish(str(rec.get("text") or ""))
                if len(body) < 120:
                    continue
                dy = rec.get("author_death_year")
                yield f"== {title} ({author}, d. {dy}) ==\n\n{body}"


def _sft_bilingual_pieces(base: Path) -> Iterator[str]:
    """Read first-party Apache-2.0 bilingual SFT JSONL records (`text` or `question`/`answer` pairs)."""
    if not base.exists():
        return
    for jp in sorted(base.glob("*.jsonl")):
        with jp.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                lic = str(rec.get("licence") or rec.get("license") or "apache-2.0")
                if not is_commercial_irish_licence(lic):
                    continue
                txt = str(rec.get("text") or "").strip()
                if txt:
                    yield txt
                    continue
                q = str(rec.get("question") or "").strip()
                a = str(rec.get("answer") or "").strip()
                if q and a:
                    yield f"<question>\n{q}\n</question>\n<answer>\n{a}\n</answer>"


def _wikipedia_ga_pieces(base: Path) -> Iterator[str]:
    """Read staged Vicipéid parquet/jsonl/bz2 XML extracts."""
    if not base.exists():
        return
    yield from _iter_jsonl_or_parquet_texts(base, require_irish=True)
    for dump in sorted(base.glob("*.xml.bz2")):
        with bz2.open(dump, "rb") as fh:
            for _, el in ET.iterparse(fh, events=("end",)):
                if el.tag.rsplit("}", 1)[-1] != "page":
                    continue
                ns = next((c.text for c in el if c.tag.rsplit("}", 1)[-1] == "ns"), "")
                title = next((c.text for c in el if c.tag.rsplit("}", 1)[-1] == "title"), "")
                text_el = next((c for c in el.iter() if c.tag.rsplit("}", 1)[-1] == "text"), None)
                if (ns or "").strip() == "0" and title and text_el is not None and text_el.text:
                    body = normalise_irish(text_el.text)
                    if len(body) >= 120 and is_irish_text(body):
                        yield f"== {title.strip()} ==\n\n{body}"
                el.clear()


def _pieces_for_key(key: str) -> Iterator[str]:
    group = SOURCES[key]["group"]
    base = irish_root() / group
    if key == "irish-hplt-ga":
        return _iter_jsonl_or_parquet_texts(base, require_irish=True)
    if key == "irish-fineweb2-ga":
        return _iter_jsonl_or_parquet_texts(base, require_irish=True)
    if key == "irish-wikipedia-ga":
        return _wikipedia_ga_pieces(base)
    if key == "irish-oireachtas-ga":
        return _oireachtas_ga_pieces()
    if key == "irish-statute-book":
        return _statute_book_pieces(base)
    if key == "irish-opus-parallel-ga-en":
        return _opus_parallel_pieces(base)
    if key == "irish-pd-literature":
        return _pd_literature_pieces(base)
    if key == "irish-sft-bilingual-v1":
        return _sft_bilingual_pieces(base)
    return iter(())


class IrishSource:
    unsigned = True

    def __init__(self, key: str):
        s = SOURCES[key]
        self.key = key
        self.prefix = s["prefix"]
        self.name = s["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        seen = 0
        for i, book in enumerate(_pack_volumes(self.key, _pieces_for_key(self.key))):
            if i < offset:
                continue
            yield book
            seen += 1
            if limit is not None and seen >= limit:
                return


for _key in SOURCES:
    register_bulk(IrishSource(_key))
del _key
