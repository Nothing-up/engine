"""Option 1 topic-sharding & re-packing pipeline for packed multi-subject Library volumes.

Packed multi-subject sources (Wikipedia, FineWeb-Edu, Dolma 3 Longmino, Common Pile open textbooks) store hundreds
of unrelated articles/pages inside each ~4M-character volume (`<eos>/<bos>` separated), so a single volume cannot
honestly sit in one subject room. This module:

  1. Streams packed volumes from cloud Parquet (`library.text_index` + `library_cloud`) or local disk.
  2. Splits each volume into its individual articles/pages on `\\n<eos>\\n<bos>\\n`.
  3. Classifies each article into the 23 canonical WebOrganizer / `library_tree.DOLMA_TOPICS` subjects:
       - `weborganizer` backend: HuggingFace `WebOrganizer/TopicClassifier-NoURL` (same 24-class model Ai2 used
         for Dolma 3; `adult_content` is excluded from rooms).
       - `lexical` backend: fast zero-dependency compiled keyword scorer over the exact same 23 topics.
  4. Re-packs each `(source, topic)` stream into ~4M-character volumes titled
     `<Source Name> · topic:<topic> · volume <n>`, writes new zstd Parquet parts to `library-private`, registers
     them in `library.documents` + `library.text_index` + `library.document_bookcases`, and optionally prunes
     legacy mixed volumes that are not referenced by any historical run, tokeniser, or eval deck.

CLI:
    nothingup library repack --source common-pile-oercommons --dry-run
    nothingup library repack --source common-pile-oercommons --backend weborganizer --prune-unreferenced
    nothingup library repack --all --backend weborganizer --prune-unreferenced
"""

from __future__ import annotations

import hashlib
import re
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import text

from nothingup.corpus import library_cloud, library_tree
from nothingup.corpus.sources.open_corpus import SEP, TARGET_CHARS

# Ordered smallest-first so operators can validate end-to-end on small sources before large 40B+ char corpora.
PACKED_MULTI_SUBJECT_SOURCES: tuple[str, ...] = (
    "common-pile-oercommons",
    "kno-wikiversity",
    "dolma3-mix-150b",
    "wikipedia-simple",
    "common-pile-libretexts",
    "kno-wikibooks",
    "common-pile-pressbooks",
    "wikipedia-en",
    "common-pile-doab",
    "wikipedia-en-2026",
    "fineweb-edu",
    "dolma3-longmino-synth",
    # English-only expansion (17-18 December 2026): the four small open-textbook/book/article sets first,
    # then the two 200M-character full web sets.
    "doaj-en-cc-by",
    "wikisource-en-all",
    "oapen-en-cc-by",
    "otl-en-cc-by",
    "fineweb-edu-full",
    "fineweb-full",
)

TOPICS: tuple[str, ...] = tuple(library_tree.DOLMA_TOPICS.keys())
DEFAULT_TOPIC = "education_and_jobs"
EXCLUDED_TOPIC = "adult_content"
WEBORGANIZER_MODEL = "WebOrganizer/TopicClassifier-NoURL"

# Canonical mapping from WebOrganizer/TopicClassifier-NoURL human labels & slugs -> library_tree.DOLMA_TOPICS keys
WEBORGANIZER_LABEL_MAP: dict[str, str] = {
    "adult": EXCLUDED_TOPIC,
    "adult_content": EXCLUDED_TOPIC,
    "adult content": EXCLUDED_TOPIC,
    "art & design": "art_and_design",
    "art_and_design": "art_and_design",
    "crime & law": "crime_and_law",
    "crime_and_law": "crime_and_law",
    "education & jobs": "education_and_jobs",
    "education_and_jobs": "education_and_jobs",
    "electronics & hardware": "electronics_and_hardware",
    "electronics_and_hardware": "electronics_and_hardware",
    "entertainment": "entertainment",
    "fashion & beauty": "fashion_and_beauty",
    "fashion_and_beauty": "fashion_and_beauty",
    "finance & business": "finance_and_business",
    "finance_and_business": "finance_and_business",
    "food & dining": "food_and_dining",
    "food_and_dining": "food_and_dining",
    "games": "games",
    "health": "health",
    "history": "history_and_geography",
    "history & geography": "history_and_geography",
    "history_and_geography": "history_and_geography",
    "home & hobbies": "home_and_hobbies",
    "home_and_hobbies": "home_and_hobbies",
    "industrial": "industrial",
    "literature": "literature",
    "politics": "politics",
    "religion": "religion",
    "science, math & tech.": "science_math_and_technology",
    "science & tech.": "science_math_and_technology",
    "science, math & technology": "science_math_and_technology",
    "science_math_and_technology": "science_math_and_technology",
    "social life": "social_life",
    "social_life": "social_life",
    "software": "software",
    "software dev.": "software_development",
    "software development": "software_development",
    "software_development": "software_development",
    "sports & fitness": "sports_and_fitness",
    "sports_and_fitness": "sports_and_fitness",
    "transportation": "transportation",
    "travel & tourism": "travel_and_tourism",
    "travel_and_tourism": "travel_and_tourism",
}


def normalize_weborganizer_label(label: str) -> str:
    """Normalize a WebOrganizer classifier label to one of the 23 `DOLMA_TOPICS` keys (or `adult_content`)."""
    raw = str(label or "").strip().lower()
    if raw in WEBORGANIZER_LABEL_MAP:
        return WEBORGANIZER_LABEL_MAP[raw]
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    if slug in WEBORGANIZER_LABEL_MAP:
        return WEBORGANIZER_LABEL_MAP[slug]
    if slug in library_tree.DOLMA_TOPICS:
        return slug
    return DEFAULT_TOPIC


# --------------------------------------------------------------------------------------------------- piece splitting


_ALT_SEP = re.compile(r"\n?<eos>\s*<bos>\n?")
_WIKI_ARTICLE_SPLIT = re.compile(r"(?m)(?=^== [^\n=]+ ==[ \t]*\n\n)")


def split_pieces(raw_text: str) -> list[str]:
    """Split a packed volume into individual non-empty articles/pages.

    Handles both `<eos>/<bos>`-delimited open-corpus volumes (Dolma, FineWeb-Edu, Common Pile) and
    `== Article Title ==\\n\\n`-delimited Wikipedia dump volumes.
    """
    if not raw_text:
        return []
    if SEP in raw_text:
        parts = raw_text.split(SEP)
    elif "<eos>" in raw_text and "<bos>" in raw_text:
        parts = _ALT_SEP.split(raw_text)
    elif raw_text.lstrip().startswith("== ") and "\n== " in raw_text:
        parts = _WIKI_ARTICLE_SPLIT.split(raw_text)
    else:
        parts = [raw_text]
    out: list[str] = []
    for p in parts:
        cleaned = p.strip()
        if cleaned.startswith("<bos>"):
            cleaned = cleaned[5:].strip()
        if cleaned.endswith("<eos>"):
            cleaned = cleaned[:-5].strip()
        if not cleaned:
            continue
        if cleaned.startswith("== ") and "\n== " in cleaned:
            for sub in _WIKI_ARTICLE_SPLIT.split(cleaned):
                sub_clean = sub.strip()
                if sub_clean:
                    out.append(sub_clean)
        else:
            out.append(cleaned)
    return out


# --------------------------------------------------------------------------------------------------- classifiers


class TopicClassifier(Protocol):
    name: str

    def classify_batch(self, texts: list[str]) -> list[str]: ...


_LEXICAL_TERMS: dict[str, tuple[str, ...]] = {
    "health": (
        "medicine", "medical", "clinical", "hospital", "patient", "disease", "symptom", "diagnosis",
        "treatment", "therapy", "surgery", "anatomy", "physiology", "nursing", "pharmacology", "drug",
        "vaccine", "virus", "bacteria", "cancer", "diabetes", "heart", "brain", "immune", "cell",
        "protein", "gene", "dna", "nutrition", "mental health", "doctor", "physician", "epidemiology",
        "pathology",
    ),
    "science_math_and_technology": (
        "physics", "chemistry", "chemical", "molecule", "atom", "quantum", "thermodynamics", "gravity",
        "relativity", "optics", "biology", "species", "organism", "evolution", "ecosystem", "botany",
        "zoology", "geology", "planet", "galaxy", "astronomy", "theorem", "proof", "equation",
        "calculus", "algebra", "matrix", "polynomial", "derivative", "integral", "probability",
        "statistics", "geometry", "trigonometry", "prime number", "experiment", "hypothesis",
        "laboratory", "scientific",
    ),
    "software_development": (
        "python", "javascript", "typescript", "java", "rust", "golang", "c++", "html", "css", "sql",
        "api", "github", "git", "compiler", "algorithm", "data structure", "function", "variable",
        "class", "module", "library", "framework", "debug", "refactoring", "unit test", "deployment",
        "docker", "kubernetes", "linux", "bash", "regex", "json", "http", "rest", "graphql", "sdk",
        "repository",
    ),
    "software": (
        "software", "operating system", "windows", "macos", "android", "ios", "browser", "spreadsheet",
        "database", "cybersecurity", "encryption", "cloud computing", "artificial intelligence",
        "machine learning", "neural network", "server", "application", "plugin", "desktop", "interface",
        "download", "install", "license", "open source", "network protocol",
    ),
    "electronics_and_hardware": (
        "circuit", "transistor", "resistor", "capacitor", "voltage", "current", "semiconductor",
        "microprocessor", "cpu", "gpu", "motherboard", "fpga", "microcontroller", "arduino",
        "raspberry pi", "sensor", "oscilloscope", "pcb", "battery", "antenna", "amplifier", "diode",
        "signal processing", "hardware", "chipset", "silicon", "memory", "ram", "ssd",
    ),
    "industrial": (
        "manufacturing", "factory", "machinery", "steel", "concrete", "mining", "ore", "refinery",
        "pipeline", "construction", "structural", "turbine", "hydraulic", "pneumatic", "welding",
        "metallurgy", "aerospace", "civil engineering", "mechanical engineering", "agriculture",
        "farming", "crop", "irrigation", "livestock", "forestry", "energy grid", "solar", "wind",
    ),
    "crime_and_law": (
        "law", "legal", "court", "judge", "jury", "statute", "legislation", "constitution", "contract",
        "tort", "plaintiff", "defendant", "verdict", "appeal", "supreme court", "attorney", "lawyer",
        "prosecution", "criminal", "felony", "police", "arrest", "prison", "sentence", "copyright",
        "patent", "trademark", "regulation", "jurisdiction", "treaty", "justice", "rights",
    ),
    "politics": (
        "government", "parliament", "senate", "congress", "president", "prime minister", "election",
        "voter", "ballot", "party", "democracy", "republic", "policy", "diplomacy", "foreign policy",
        "embassy", "sanctions", "united nations", "nato", "minister", "governor", "mayor",
        "municipality", "federal", "referendum", "ideology", "cabinet", "political",
    ),
    "finance_and_business": (
        "economics", "economy", "gdp", "inflation", "recession", "central bank", "interest rate",
        "stock", "bond", "equity", "market", "investment", "investor", "revenue", "profit",
        "accounting", "balance sheet", "tax", "tariff", "trade", "export", "import", "company",
        "corporation", "startup", "entrepreneur", "management", "marketing", "supply chain", "finance",
        "banking", "budget",
    ),
    "history_and_geography": (
        "century", "ancient", "medieval", "empire", "dynasty", "kingdom", "war", "battle",
        "revolution", "colonial", "independence", "treaty", "archaeology", "historian", "chronicle",
        "civilization", "monarch", "pharaoh", "roman", "greek", "ottoman", "continent", "peninsula",
        "archipelago", "river", "mountain", "plateau", "glacier", "desert", "latitude", "longitude",
        "capital city",
    ),
    "religion": (
        "religion", "religious", "theology", "church", "cathedral", "mosque", "temple", "synagogue",
        "scripture", "bible", "quran", "torah", "buddhism", "hinduism", "christianity", "islam",
        "judaism", "prayer", "worship", "priest", "monk", "bishop", "pope", "saint", "prophet",
        "doctrine", "salvation", "philosophy", "ethics", "metaphysics", "epistemology", "moral",
    ),
    "art_and_design": (
        "painting", "sculpture", "architecture", "museum", "gallery", "canvas", "portrait", "fresco",
        "baroque", "renaissance", "impressionism", "modernism", "typography", "graphic design",
        "photography", "ceramic", "textile", "symphony", "opera", "composer", "orchestra", "piano",
        "violin", "choir", "melody", "harmony", "aesthetic", "exhibition", "artist", "architect",
    ),
    "literature": (
        "novel", "poem", "poetry", "poet", "author", "writer", "novelist", "playwright", "drama",
        "tragedy", "comedy", "sonnet", "stanza", "narrative", "protagonist", "metaphor", "allegory",
        "essay", "biography", "memoir", "manuscript", "publishing", "chapter", "anthology", "literary",
        "fiction", "satire", "rhetoric", "grammar", "syntax", "linguistics", "translation",
    ),
    "education_and_jobs": (
        "university", "college", "school", "student", "teacher", "professor", "curriculum", "syllabus",
        "degree", "diploma", "exam", "classroom", "pedagogy", "learning", "scholarship", "tuition",
        "campus", "lecture", "textbook", "homework", "career", "resume", "interview", "employment",
        "workplace", "training", "internship", "profession", "psychology", "sociology",
    ),
    "entertainment": (
        "film", "movie", "cinema", "director", "actor", "actress", "screenplay", "box office",
        "television", "episode", "season", "broadcast", "streaming", "album", "singer", "band",
        "concert", "tour", "billboard", "award", "oscar", "grammy", "celebrity", "comedy",
        "documentary", "animation", "theatre", "musical", "soundtrack",
    ),
    "games": (
        "video game", "gameplay", "multiplayer", "console", "playstation", "xbox", "nintendo",
        "esports", "chess", "checkmate", "board game", "card game", "poker", "role-playing", "rpg",
        "dungeon", "quest", "boss fight", "level design", "speedrun", "puzzle", "arcade",
        "controller", "fps", "mmorpg", "tabletop",
    ),
    "sports_and_fitness": (
        "football", "soccer", "cricket", "rugby", "basketball", "baseball", "tennis", "golf",
        "swimming", "athletics", "marathon", "olympics", "championship", "tournament", "league",
        "stadium", "coach", "referee", "goal", "wicket", "innings", "playoffs", "workout", "cardio",
        "strength training", "fitness", "yoga", "gymnastics", "boxing", "cycling", "rowing",
    ),
    "food_and_dining": (
        "recipe", "ingredient", "cooking", "baking", "chef", "restaurant", "cuisine", "dish", "sauce",
        "spice", "oven", "roast", "simmer", "boil", "fry", "dough", "flour", "cheese", "wine", "beer",
        "coffee", "tea", "breakfast", "dinner", "dessert", "pastry", "vegetable", "fruit", "meat",
        "seafood", "menu", "gastronomy", "fermentation",
    ),
    "travel_and_tourism": (
        "travel", "tourism", "tourist", "hotel", "resort", "itinerary", "passport", "visa", "airport",
        "flight", "airline", "cruise", "backpack", "hostel", "sightseeing", "landmark",
        "national park", "beach", "island", "hiking", "camping", "souvenir", "destination",
        "vacation", "holiday", "guidebook",
    ),
    "transportation": (
        "railway", "train", "locomotive", "subway", "tram", "highway", "freeway", "bridge", "tunnel",
        "automobile", "sedan", "truck", "engine", "transmission", "electric vehicle", "aviation",
        "aircraft", "runway", "helicopter", "ship", "vessel", "cargo", "port", "harbour", "freight",
        "logistics", "traffic", "maritime", "navigation",
    ),
    "home_and_hobbies": (
        "garden", "gardening", "lawn", "woodworking", "carpentry", "plumbing", "diy", "furniture",
        "interior", "renovation", "knitting", "sewing", "crochet", "quilting", "pottery", "origami",
        "beekeeping", "aquarium", "pet", "dog", "cat", "birdwatching", "stamp collecting",
        "model train", "home improvement", "kitchen", "backyard",
    ),
    "fashion_and_beauty": (
        "fashion", "clothing", "apparel", "garment", "dress", "jacket", "couture", "runway",
        "designer", "wardrobe", "fabric", "silk", "denim", "jewelry", "cosmetics", "skincare",
        "makeup", "perfume", "hairstyle", "salon", "boutique", "accessory", "footwear",
    ),
    "social_life": (
        "marriage", "wedding", "family", "parenting", "friendship", "community", "volunteer",
        "charity", "etiquette", "festival", "celebration", "tradition", "lifestyle", "dating",
        "relationship", "neighbourhood", "club", "gathering", "culture",
    ),
}

_TOPIC_LIST: tuple[str, ...] = tuple(_LEXICAL_TERMS.keys())
_TOPIC_INDEX: dict[str, int] = {t: i for i, t in enumerate(_TOPIC_LIST)}
_UNIGRAM_TOPICS: dict[str, tuple[int, ...]] = {}
_BIGRAM_TOPICS: dict[tuple[str, str], tuple[int, ...]] = {}
_BIGRAM_FIRST: set[str] = set()
_HAS_CPP_INDEX: int = _TOPIC_INDEX["software_development"]

for _topic, _terms in _LEXICAL_TERMS.items():
    _ti = _TOPIC_INDEX[_topic]
    for _term in _terms:
        if _term == "c++":
            continue
        if " " in _term:
            _a, _b = _term.split(" ", 1)
            _BIGRAM_FIRST.add(_a)
            _BIGRAM_TOPICS[(_a, _b)] = _BIGRAM_TOPICS.get((_a, _b), ()) + (_ti,)
        else:
            _UNIGRAM_TOPICS[_term] = _UNIGRAM_TOPICS.get(_term, ()) + (_ti,)

_TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)?")


class LexicalTopicClassifier:
    """Fast zero-dependency single-pass keyword classifier producing the 23 canonical `DOLMA_TOPICS` keys."""

    name = "lexical"

    def __init__(self, *, max_chars: int = 2400, default_topic: str = DEFAULT_TOPIC) -> None:
        self.max_chars = max_chars
        self.default_topic = default_topic

    def classify_one(self, piece: str) -> str:
        sample = piece[: self.max_chars].lower()
        tokens = _TOKEN_RE.findall(sample)
        if not tokens:
            return self.default_topic
        counts = [0] * len(_TOPIC_LIST)
        seen_uni = set(tokens)
        unigram_get = _UNIGRAM_TOPICS.get
        for w in seen_uni:
            tids = unigram_get(w)
            if tids is not None:
                for ti in tids:
                    counts[ti] += 1
        if "c++" in sample:
            counts[_HAS_CPP_INDEX] += 1
        if not seen_uni.isdisjoint(_BIGRAM_FIRST):
            bigram_get = _BIGRAM_TOPICS.get
            seen_bi: set[tuple[str, str]] = set()
            prev = tokens[0]
            for cur in tokens[1:]:
                if prev in _BIGRAM_FIRST:
                    pair = (prev, cur)
                    if pair not in seen_bi:
                        tids = bigram_get(pair)
                        if tids is not None:
                            seen_bi.add(pair)
                            for ti in tids:
                                counts[ti] += 1
                prev = cur
        best_score = max(counts)
        if best_score <= 0:
            return self.default_topic
        return _TOPIC_LIST[counts.index(best_score)]

    def classify_batch(self, texts: list[str]) -> list[str]:
        return [self.classify_one(t) for t in texts]


class WebOrganizerClassifier:
    """Neural 24-class topic classifier backed by HuggingFace `WebOrganizer/TopicClassifier-NoURL`."""

    name = "weborganizer"

    def __init__(
        self,
        model_id: str = WEBORGANIZER_MODEL,
        *,
        batch_size: int = 32,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(64, int(max_length))
        # TopicClassifier-NoURL ships its own configuration/model classes.  Disable its optional xformers
        # attention path: xformers is not installed in the Library environment, and the eager path gives the
        # same logits.  The dtype keyword is named torch_dtype in transformers 4 and dtype in transformers 5.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        from transformers import __version__ as transformers_version

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "use_memory_efficient_attention": False,
        }
        if int(transformers_version.split(".", 1)[0]) >= 5:
            load_kwargs["dtype"] = dtype
        else:
            load_kwargs["torch_dtype"] = dtype
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, **load_kwargs)
        self.model.to(device)
        self.model.eval()
        id2label = getattr(self.model.config, "id2label", {}) or {}
        self.id_to_topic = {int(i): normalize_weborganizer_label(lbl) for i, lbl in id2label.items()}

    def classify_batch(self, texts: list[str]) -> list[str]:
        import torch

        out: list[str] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = [t[:3000] for t in texts[i : i + self.batch_size]]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits
                preds = logits.argmax(dim=-1).tolist()
            out.extend(self.id_to_topic.get(int(p), DEFAULT_TOPIC) for p in preds)
        return out


def make_classifier(backend: str = "auto", *, batch_size: int = 32) -> TopicClassifier:
    """Instantiate the requested topic classifier (`auto`, `weborganizer`, or `lexical`)."""
    b = (backend or "auto").strip().lower()
    if b == "lexical":
        return LexicalTopicClassifier()
    if b == "weborganizer":
        return WebOrganizerClassifier(batch_size=batch_size)
    if b == "auto":
        try:
            return WebOrganizerClassifier(batch_size=batch_size)
        except Exception:  # noqa: BLE001
            return LexicalTopicClassifier()
    raise ValueError(f"Unknown topic classifier backend {backend!r}; choose 'auto', 'weborganizer', or 'lexical'")


# --------------------------------------------------------------------------------------------------- repacking


@dataclass
class RepackResult:
    source: str
    backend: str
    dry_run: bool
    input_volumes: int = 0
    input_pieces: int = 0
    input_chars: int = 0
    excluded_pieces: int = 0
    output_volumes: int = 0
    output_chars: int = 0
    pruned_volumes: int = 0
    kept_referenced_volumes: int = 0
    topics: dict[str, int] = field(default_factory=dict)
    topic_chars: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "backend": self.backend,
            "dry_run": self.dry_run,
            "input_volumes": self.input_volumes,
            "input_pieces": self.input_pieces,
            "input_chars": self.input_chars,
            "excluded_pieces": self.excluded_pieces,
            "output_volumes": self.output_volumes,
            "output_chars": self.output_chars,
            "pruned_volumes": self.pruned_volumes,
            "kept_referenced_volumes": self.kept_referenced_volumes,
            "topics": dict(sorted(self.topics.items(), key=lambda x: -x[1])),
            "topic_chars": dict(sorted(self.topic_chars.items(), key=lambda x: -x[1])),
            "seconds": round(self.seconds, 2),
        }


def _safe_prefix(source: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", source.lower()).strip("-") or "src"


def _load_unplaced_volumes(s, source: str, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Fetch unplaced packed volumes for `source` along with their cloud Parquet location."""
    lim_sql = " limit :lim" if limit and limit > 0 else ""
    params: dict[str, Any] = {"src": source}
    if limit and limit > 0:
        params["lim"] = int(limit)
    rows = (
        s.execute(
            text(
                "select d.id, d.title, d.author, d.source, d.licence_id, d.language, d.nation, d.chars, "
                "i.tier, i.key as pq_key, i.row_group, i.row_in_group, f.store_uri "
                "from library.documents d "
                "left join library.text_index i on i.document_id = d.id and i.tier = 'private' "
                "left join library.text_files f on f.tier = i.tier and f.key = i.key "
                "where d.source = :src "
                "and d.title not like '% · topic:% · volume %' "
                "and d.title not like '%olmocr_science_pdfs-adult_content%' "
                "and coalesce(d.set, '') <> 'repacked-legacy' "
                "and not exists (select 1 from library.document_bookcases x where x.document_id = d.id) "
                f"order by d.id{lim_sql}"
            ),
            params,
        )
        .mappings()
        .all()
    )
    return [dict(r) for r in rows]


def _next_part_num(s, source: str, tier: str = "private") -> int:
    rows = s.execute(
        text("select key from library.text_files where tier = :t and source = :src"),
        {"t": tier, "src": source},
    ).scalars().all()
    nums = []
    for k in rows:
        m = re.search(r"part-(\d+)\.parquet$", str(k))
        if m:
            nums.append(int(m.group(1)))
    return max(nums, default=-1) + 1


def _next_topic_vol_num(s, source: str, topic: str) -> int:
    pfx = f"{_safe_prefix(source)}-topic-{topic}-"
    rows = s.execute(
        text("select id from library.documents where source = :src and id like :like"),
        {"src": source, "like": pfx + "%"},
    ).scalars().all()
    nums = []
    for doc_id in rows:
        tail = str(doc_id).removeprefix(pfx)
        if tail.isdigit():
            nums.append(int(tail))
    return max(nums, default=0) + 1


def _prune_legacy_volumes(s, old_ids: list[str]) -> tuple[int, int]:
    """Delete legacy un-sharded volumes that are NOT referenced by any run, tokeniser, eval deck, or RESTRICT FK."""
    if not old_ids:
        return 0, 0
    refs: list[tuple[str, str, str]] = [
        ("fleet", "run_documents", "document_id"),
        ("library", "tokeniser_documents", "document_id"),
        ("library", "eval_deck_documents", "document_id"),
    ]
    seen_refs = set(refs)
    try:
        with s.begin_nested():
            fk_rows = s.execute(
                text(
                    "select ns.nspname, cls.relname, att.attname "
                    "from pg_constraint con "
                    "join pg_class cls on cls.oid = con.conrelid "
                    "join pg_namespace ns on ns.oid = cls.relnamespace "
                    "join pg_attribute att on att.attrelid = con.conrelid and att.attnum = con.conkey[1] "
                    "where con.contype = 'f' "
                    "and con.confrelid = 'library.documents'::regclass "
                    "and con.confdeltype <> 'c' "
                    "and array_length(con.conkey, 1) = 1"
                )
            ).all()
            for sch, tbl, col in fk_rows:
                key = (str(sch), str(tbl), str(col))
                if key not in seen_refs:
                    seen_refs.add(key)
                    refs.append(key)
    except Exception:  # noqa: BLE001
        pass

    referenced: set[str] = set()
    for sch, tbl, col in refs:
        if not (re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", sch) and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", tbl) and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", col)):
            continue
        try:
            with s.begin_nested():
                got = s.execute(
                    text(f'select distinct "{col}" from "{sch}"."{tbl}" where "{col}" = any(:ids)'),
                    {"ids": old_ids},
                ).scalars().all()
                referenced.update(str(x) for x in got)
        except Exception:  # noqa: BLE001
            continue

    deletable = [i for i in old_ids if i not in referenced]
    kept = [i for i in old_ids if i in referenced]
    pruned = 0
    for i in range(0, len(deletable), 1000):
        chunk = deletable[i : i + 1000]
        r = s.execute(text("delete from library.documents where id = any(:ids)"), {"ids": chunk})
        pruned += r.rowcount or 0
    if kept:
        for i in range(0, len(kept), 1000):
            chunk = kept[i : i + 1000]
            s.execute(
                text("update library.documents set set = 'repacked-legacy' where id = any(:ids)"),
                {"ids": chunk},
            )
    return pruned, len(old_ids) - pruned


def _iter_volume_texts(vols: list[dict[str, Any]], local_dir: Path | None = None):
    """Yield `(vol_dict, raw_text)` pairs, fetching each cloud Parquet row group at most once."""
    if local_dir is not None:
        for v in vols:
            p = Path(local_dir) / f"{v['id']}.txt"
            if p.is_file():
                yield v, p.read_text(encoding="utf-8", errors="replace")
        return

    import pyarrow.parquet as pq

    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for v in vols:
        if not v.get("pq_key"):
            continue
        gk = (v.get("tier") or "private", str(v["pq_key"]), int(v["row_group"]), v.get("store_uri") or "")
        groups.setdefault(gk, []).append(v)

    cols = ("id", "text")
    for (tier, pq_key, rg, store_uri), gvols in groups.items():
        obj_store = library_cloud.tier_store(tier, store_uri)
        size, md = library_cloud._footer(obj_store, pq_key)
        rf = library_cloud._RangeFile(obj_store, pq_key, size)
        rf.prefetch(*library_cloud._row_group_span(md, rg, cols))
        tbl = pq.ParquetFile(rf, metadata=md).read_row_group(rg, columns=list(cols))
        id_col = tbl.column("id")
        txt_col = tbl.column("text")
        for v in gvols:
            ri = int(v["row_in_group"])
            got_id = id_col[ri].as_py()
            if got_id != v["id"]:
                raise LookupError(f"{tier}/{pq_key} rg={rg} row={ri} holds {got_id!r}, not {v['id']!r}")
            yield v, txt_col[ri].as_py()


def repack_texts_in_memory(
    pieces_by_doc: list[str],
    classifier: TopicClassifier,
    *,
    target_chars: int = TARGET_CHARS,
) -> tuple[dict[str, list[str]], Counter[str], int]:
    """Pure in-memory helper: split packed volumes, classify every piece, and pack per topic into ~`target_chars` volumes."""
    all_pieces: list[str] = []
    for raw in pieces_by_doc:
        all_pieces.extend(split_pieces(raw))
    if not all_pieces:
        return {}, Counter(), 0
    labels = classifier.classify_batch(all_pieces)
    buffers: dict[str, list[str]] = {}
    buf_lens: dict[str, int] = {}
    volumes: dict[str, list[str]] = {}
    topic_counts: Counter[str] = Counter()
    excluded = 0
    for piece, topic in zip(all_pieces, labels, strict=True):
        if topic == EXCLUDED_TOPIC or topic not in library_tree.DOLMA_TOPICS:
            excluded += 1
            continue
        topic_counts[topic] += 1
        cur = buffers.setdefault(topic, [])
        cur_len = buf_lens.get(topic, 0)
        if cur and cur_len + len(SEP) + len(piece) > target_chars:
            volumes.setdefault(topic, []).append(SEP.join(cur))
            buffers[topic] = [piece]
            buf_lens[topic] = len(piece)
        else:
            cur.append(piece)
            buf_lens[topic] = cur_len + (len(SEP) if len(cur) > 1 else 0) + len(piece)
    for topic, cur in buffers.items():
        if cur:
            volumes.setdefault(topic, []).append(SEP.join(cur))
    return volumes, topic_counts, excluded


def repack_source(
    source: str,
    *,
    classifier: TopicClassifier | None = None,
    backend: str = "auto",
    target_chars: int = TARGET_CHARS,
    limit: int | None = None,
    chunk_size: int | None = None,
    dry_run: bool = False,
    prune_unreferenced: bool = False,
    local_dir: Path | None = None,
    refresh_view: bool = True,
    log=print,
) -> RepackResult:
    """Topic-shard and re-pack one packed multi-subject source into topic-specific volumes in Postgres + Parquet.

    When `chunk_size` is set (and `limit` is None and `not dry_run`), commits Parquet parts, DB rows, and
    legacy pruning every `chunk_size` input volumes so multi-thousand-volume corpora are fully checkpointed and
    resumable.
    """
    from nothingup.viable import store

    t0 = time.monotonic()
    clf = classifier or make_classifier(backend)

    if chunk_size and chunk_size > 0 and not limit and not dry_run:
        agg = RepackResult(source=source, backend=clf.name, dry_run=False)
        t_pieces: Counter[str] = Counter()
        t_chars: Counter[str] = Counter()
        chunk_num = 0
        while True:
            chunk_num += 1
            sub = repack_source(
                source,
                classifier=clf,
                target_chars=target_chars,
                limit=int(chunk_size),
                chunk_size=None,
                dry_run=False,
                prune_unreferenced=prune_unreferenced,
                local_dir=local_dir,
                refresh_view=False,
                log=log,
            )
            if sub.input_volumes == 0:
                break
            agg.input_volumes += sub.input_volumes
            agg.input_pieces += sub.input_pieces
            agg.input_chars += sub.input_chars
            agg.excluded_pieces += sub.excluded_pieces
            agg.output_volumes += sub.output_volumes
            agg.output_chars += sub.output_chars
            agg.pruned_volumes += sub.pruned_volumes
            agg.kept_referenced_volumes += sub.kept_referenced_volumes
            t_pieces.update(sub.topics)
            t_chars.update(sub.topic_chars)
            log(
                f"[{source}] chunk #{chunk_num} committed: +{sub.input_volumes} vols -> +{sub.output_volumes} topic vols "
                f"(cumulative {agg.input_volumes:,} -> {agg.output_volumes:,}, pruned={agg.pruned_volumes:,}, "
                f"kept_ref={agg.kept_referenced_volumes:,}, {sub.seconds:.1f}s)"
            )
            if sub.input_volumes < int(chunk_size):
                break
            if not prune_unreferenced:
                break
        agg.topics = dict(t_pieces)
        agg.topic_chars = dict(t_chars)
        if refresh_view and agg.output_volumes > 0:
            with store.session() as s:
                library_tree.refresh(s, concurrently=True)
        agg.seconds = time.monotonic() - t0
        return agg

    res = RepackResult(source=source, backend=clf.name, dry_run=dry_run)

    with store.session() as s:
        src_row = (
            s.execute(text("select id, name, licence_id, nation from library.sources where id = :id"), {"id": source})
            .mappings()
            .first()
        )
        src_name = (src_row["name"] if src_row and src_row["name"] else source)
        vols = _load_unplaced_volumes(s, source, limit=limit)
        if not vols:
            res.seconds = time.monotonic() - t0
            return res
        default_licence = (src_row["licence_id"] if src_row else None) or vols[0].get("licence_id")
        default_lang = vols[0].get("language") or "en"
        default_nation = (src_row["nation"] if src_row else None) or vols[0].get("nation")
        default_author = vols[0].get("author") or src_name
        next_part = _next_part_num(s, source)
        topic_vol_counters = {t: _next_topic_vol_num(s, source, t) for t in TOPICS}

    res.input_volumes = len(vols)

    # Stream volume by volume, classify pieces in batches, and flush topic buffers whenever they reach `target_chars`.
    # When not `dry_run`, flushed topic volumes stream directly into Parquet parts and upload to Azure Blob so peak
    # RAM stays bounded even for 50 GB+ sources.
    buffers: dict[str, list[str]] = {}
    buf_lens: dict[str, int] = {}
    topic_piece_counts: Counter[str] = Counter()
    topic_char_counts: Counter[str] = Counter()
    ready_meta: list[dict[str, Any]] = []
    processed_old_ids: list[str] = []
    written_files: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    obj_store: Any = None

    with tempfile.TemporaryDirectory(prefix="nothingup-repack-") as tmpdir:
        tmp_root = Path(tmpdir)
        part_num = next_part
        writer: Any = None
        cur_part: dict[str, Any] | None = None
        pq_buf: dict[str, list[Any]] = {c: [] for c in library_cloud.COLUMNS}
        pq_buf_bytes = 0
        pa_mod: Any = None
        pq_mod: Any = None
        pq_schema: Any = None

        if not dry_run:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pa_mod, pq_mod = pa, pq
            obj_store = library_cloud.tier_store("private")
            pq_schema = library_cloud._schema()

        def _open_part() -> None:
            nonlocal writer, cur_part, part_num
            key = f"{library_cloud.LAYOUT}/{source}/part-{part_num:05d}.parquet"
            part_num += 1
            local_p = tmp_root / Path(key).name
            cur_part = {
                "key": key,
                "local": local_p,
                "rows": 0,
                "row_groups": 0,
                "text_bytes": 0,
            }
            writer = pq_mod.ParquetWriter(
                local_p,
                pq_schema,
                compression="zstd",
                compression_level=library_cloud.ZSTD_LEVEL,
                use_dictionary=["source", "licence"],
                write_statistics=["id", "source", "licence", "published", "chars"],
            )

        def _flush_rg() -> None:
            nonlocal pq_buf, pq_buf_bytes
            if not pq_buf["id"]:
                return
            if writer is None:
                _open_part()
            assert cur_part is not None
            n = len(pq_buf["id"])
            writer.write_table(pa_mod.table(pq_buf, schema=pq_schema), row_group_size=n)
            for row_i, (doc_id, sha1) in enumerate(zip(pq_buf["id"], pq_buf["sha1"], strict=True)):
                index_rows.append(
                    {
                        "document_id": doc_id,
                        "tier": "private",
                        "key": cur_part["key"],
                        "row_group": cur_part["row_groups"],
                        "row_in_group": row_i,
                        "sha1": sha1,
                    }
                )
            cur_part["rows"] += n
            cur_part["row_groups"] += 1
            cur_part["text_bytes"] += pq_buf_bytes
            pq_buf = {c: [] for c in library_cloud.COLUMNS}
            pq_buf_bytes = 0

        def _close_part() -> None:
            nonlocal writer, cur_part
            _flush_rg()
            if writer is None or cur_part is None:
                return
            writer.close()
            writer = None
            cur_part["file_bytes"] = cur_part["local"].stat().st_size
            cur_part["sha256"] = library_cloud._sha256(cur_part["local"])
            obj_store.upload_file(cur_part["local"], cur_part["key"])
            cur_part["local"].unlink(missing_ok=True)
            written_files.append(cur_part)
            cur_part = None

        def _write_volume(meta: dict[str, Any], body: str, raw_len: int) -> None:
            nonlocal pq_buf_bytes
            if dry_run:
                return
            if pq_buf["id"] and pq_buf_bytes + raw_len > library_cloud.ROW_GROUP_BYTES:
                _flush_rg()
            if cur_part is not None and cur_part["text_bytes"] + pq_buf_bytes + raw_len > library_cloud.PART_BYTES:
                _close_part()
            pq_buf["id"].append(meta["id"])
            pq_buf["source"].append(meta["source"])
            pq_buf["licence"].append(meta["licence"])
            pq_buf["title"].append(meta["title"])
            pq_buf["published"].append(None)
            pq_buf["sha1"].append(meta["sha1"])
            pq_buf["chars"].append(meta["chars"])
            pq_buf["text"].append(body)
            pq_buf_bytes += raw_len

        def _flush_topic(topic: str) -> None:
            cur = buffers.get(topic)
            if not cur:
                return
            body = SEP.join(cur)
            vol_num = topic_vol_counters[topic]
            topic_vol_counters[topic] += 1
            doc_id = f"{_safe_prefix(source)}-topic-{topic}-{vol_num:05d}"
            title = f"{src_name} · topic:{topic} · volume {vol_num}"
            raw = body.encode("utf-8")
            meta = {
                "id": doc_id,
                "topic": topic,
                "source": source,
                "licence": default_licence,
                "title": title,
                "author": default_author,
                "language": default_lang,
                "nation": default_nation,
                "sha1": hashlib.sha1(raw).hexdigest(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "chars": len(body),
            }
            ready_meta.append(meta)
            _write_volume(meta, body, len(raw))
            res.output_volumes += 1
            res.output_chars += len(body)
            buffers[topic] = []
            buf_lens[topic] = 0

        for idx, (v, raw_text) in enumerate(_iter_volume_texts(vols, local_dir=local_dir), 1):
            processed_old_ids.append(v["id"])
            res.input_chars += len(raw_text)
            pieces = split_pieces(raw_text)
            res.input_pieces += len(pieces)
            if not pieces:
                continue
            labels = clf.classify_batch(pieces)
            for piece, topic in zip(pieces, labels, strict=True):
                if topic == EXCLUDED_TOPIC or topic not in library_tree.DOLMA_TOPICS:
                    res.excluded_pieces += 1
                    continue
                topic_piece_counts[topic] += 1
                topic_char_counts[topic] += len(piece)
                cur = buffers.setdefault(topic, [])
                cur_len = buf_lens.get(topic, 0)
                if cur and cur_len + len(SEP) + len(piece) > target_chars:
                    _flush_topic(topic)
                    buffers[topic] = [piece]
                    buf_lens[topic] = len(piece)
                else:
                    cur.append(piece)
                    buf_lens[topic] = cur_len + (len(SEP) if len(cur) > 1 else 0) + len(piece)
            if idx % 25 == 0 or idx == len(vols):
                log(f"[{source}] {idx}/{len(vols)} vols · {res.input_pieces:,} pieces -> {res.output_volumes} topic vols")

        for topic in list(buffers):
            _flush_topic(topic)

        if not dry_run:
            _close_part()

    res.topics = dict(topic_piece_counts)
    res.topic_chars = dict(topic_char_counts)

    if dry_run or not ready_meta:
        res.seconds = time.monotonic() - t0
        return res

    with store.session() as s:
        # 1. Insert new topic-sharded document rows
        doc_params = [
            {
                "id": v["id"],
                "source": v["source"],
                "title": v["title"],
                "author": v["author"],
                "language": v["language"],
                "nation": v["nation"],
                "licence_id": v["licence"],
                "sha1": v["sha1"],
                "sha256": v["sha256"],
                "chars": v["chars"],
            }
            for v in ready_meta
        ]
        for i in range(0, len(doc_params), 1000):
            s.execute(
                text(
                    "insert into library.documents "
                    "(id, source, title, author, language, nation, licence_id, sha1, sha256, chars) "
                    "values (:id, :source, :title, :author, :language, :nation, :licence_id, :sha1, :sha256, :chars) "
                    "on conflict (id) do update set title = excluded.title, chars = excluded.chars, "
                    "sha1 = excluded.sha1, sha256 = excluded.sha256"
                ),
                doc_params[i : i + 1000],
            )
        # 2. Record new Parquet files & text_index pointers
        for wf in written_files:
            s.execute(
                text(
                    "insert into library.text_files "
                    "(tier, key, source, rows, row_groups, text_bytes, file_bytes, sha256, zstd_level, store_uri) "
                    "values ('private', :key, :src, :rows, :rgs, :tb, :fb, :sha, :zl, :uri) "
                    "on conflict (tier, key) do update set rows = excluded.rows, row_groups = excluded.row_groups, "
                    "text_bytes = excluded.text_bytes, file_bytes = excluded.file_bytes, sha256 = excluded.sha256"
                ),
                {
                    "key": wf["key"],
                    "src": source,
                    "rows": wf["rows"],
                    "rgs": wf["row_groups"],
                    "tb": wf["text_bytes"],
                    "fb": wf["file_bytes"],
                    "sha": wf["sha256"],
                    "zl": library_cloud.ZSTD_LEVEL,
                    "uri": obj_store.uri,
                },
            )
        for i in range(0, len(index_rows), 2000):
            s.execute(
                text(
                    "insert into library.text_index (document_id, tier, key, row_group, row_in_group, sha1) "
                    "values (:document_id, :tier, :key, :row_group, :row_in_group, :sha1) "
                    "on conflict (document_id, tier) do update set key = excluded.key, "
                    "row_group = excluded.row_group, row_in_group = excluded.row_in_group, sha1 = excluded.sha1"
                ),
                index_rows[i : i + 2000],
            )
        # 3. Place every new topic-sharded volume directly into its room bookcase(s)
        bc_rows = []
        for v in ready_meta:
            for put in library_tree.DOLMA_TOPICS[v["topic"]]:
                bc_rows.append(
                    {
                        "id": v["id"],
                        "bc": put.bookcase,
                        "pri": put.primary,
                        "conf": put.confidence,
                    }
                )
        for i in range(0, len(bc_rows), 2000):
            s.execute(
                text(
                    "insert into library.document_bookcases (document_id, bookcase_key, is_primary, how, confidence) "
                    "values (:id, :bc, :pri, 'topic', :conf) "
                    "on conflict (document_id, bookcase_key) do nothing"
                ),
                bc_rows[i : i + 2000],
            )
        # 4. Optionally prune legacy mixed volumes not referenced by any historical run/tokeniser/eval deck
        if prune_unreferenced and processed_old_ids:
            pruned, kept = _prune_legacy_volumes(s, processed_old_ids)
            res.pruned_volumes = pruned
            res.kept_referenced_volumes = kept

    if refresh_view:
        with store.session() as s:
            library_tree.refresh(s, concurrently=True)

    res.seconds = time.monotonic() - t0
    return res
