"""A country's outside models, grouped by type and family (16 November, Justin: "this page has to group by
model families ... so fable, sonnet, gpt astro etc"; the type came next: "it should be based upon type of
model, so multimodel, text, audio, video and then underneath those we list the major labs per house lines").

A **line** is a house's named family of models — Claude, GPT, Gemini, Gemma, Llama, Qwen, Falcon — and a
**type** is what the line is for: multimodal, text, audio or video. A line may cross a type (Gemma 4 and
Gemma 3 read pictures; Gemma 2 2B does not), so the type is per model and the family is the line.

The models are two populations, and this module is where they meet:

- the **flagships** each house ships (`metasystem.s4_labs.flagship`, the names on its card), most of them not read;
- the **ships** the Reach has read (`thorp.foreign.models()`), which have pages and readings.

`MODELS` is the curated list: every name either population uses, the line it belongs to and its type. A
flag on a house's card that is not a model (a dataset, a benchmark, a framework — FineWeb, ROOTS, MLPerf)
is in `NOT_MODELS` and is left out. `test_model_families` pins that every lab's flagships and every read
ship are covered, so a new one cannot land without its line.
"""

from __future__ import annotations

import re

from nothingup.eval import foreign
from nothingup.kernel import protocols as _protocols

labs = _protocols.hook_proxy("labs_mod")

TYPES = (
    {
        "key": "multimodal",
        "name": "Multimodal",
        "blurb": "models that read pictures, screens or sound as well as text, and answer in words",
    },
    {
        "key": "text",
        "name": "Text",
        "blurb": "text in, text out: the chat, writing, code and embedding lines",
    },
    {
        "key": "audio",
        "name": "Audio",
        "blurb": "speech, sound and music: the models that hear and speak",
    },
    {
        "key": "video",
        "name": "Video",
        "blurb": "moving pictures: the world models and video generators",
    },
)
TYPE_KEYS = tuple(t["key"] for t in TYPES)

# Every model either population names, by the exact name the house gives it: its line, its type, and the
# house when the Hub files it under another owner (TII's Falcon ships are keyed `independent` on the ladder).
MODELS: dict[str, dict] = {
    # the American houses, on the Labs tab's cards
    "Gemini 4 Argon": {"line": "Gemini", "type": "multimodal"},
    "Gemma 4": {"line": "Gemma", "type": "multimodal"},
    "GPT-6 Astra": {"line": "GPT", "type": "multimodal"},
    "GPT-6.1 Sol": {"line": "GPT", "type": "multimodal"},
    "gpt-oss-20b": {"line": "gpt-oss", "type": "text"},
    "Claude Fable 5.1": {"line": "Claude", "type": "multimodal"},
    "Claude Opus 5.5": {"line": "Claude", "type": "multimodal"},
    "Claude Haiku 5.5": {"line": "Claude", "type": "multimodal"},
    "Muse Spark 1.3": {"line": "Muse", "type": "multimodal"},
    "Llama 4": {"line": "Llama", "type": "multimodal"},
    "Phi-4 14B": {"line": "Phi", "type": "text"},
    "Phi-4 mini": {"line": "Phi", "type": "text"},
    "MAI-1": {"line": "MAI", "type": "text"},
    "Grok 4.6": {"line": "Grok", "type": "multimodal"},
    "Grok 4.5": {"line": "Grok", "type": "multimodal"},
    "Nemotron 3": {"line": "Nemotron", "type": "text"},
    "Llama Nemotron": {"line": "Nemotron", "type": "text"},
    "Inkling": {"line": "Inkling", "type": "multimodal"},
    "SWE-1.5": {"line": "SWE", "type": "text"},
    "Devin": {"line": "Devin", "type": "text"},
    "Arcee Fusion": {"line": "Fusion", "type": "text"},
    "AFM-4.5B": {"line": "AFM", "type": "text"},
    "MolmoWeb": {"line": "Molmo", "type": "multimodal"},
    "Molmo 2": {"line": "Molmo", "type": "multimodal"},
    "OLMo 3": {"line": "OLMo", "type": "text"},
    "Pythia": {"line": "Pythia", "type": "text"},
    "PLaMo 3 Translate 0.8B": {"line": "PLaMo", "type": "text"},
    "GPT-NeoX": {"line": "GPT-NeoX", "type": "text"},
    "GPT-J": {"line": "GPT-J", "type": "text"},
    # China
    "Qwen3.8 27B": {"line": "Qwen", "type": "text"},
    "Qwen3.8 Flash": {"line": "Qwen", "type": "text"},
    "Qwen3.5 0.8B": {"line": "Qwen", "type": "text"},
    "DeepSeek V4 Pro": {"line": "DeepSeek", "type": "text"},
    "DeepSeek V4 Flash": {"line": "DeepSeek", "type": "text"},
    "Ling-3.2-flash": {"line": "Ling", "type": "text"},
    "Ling-3.1-flash": {"line": "Ling", "type": "text"},
    "Ling-3.0-tiny": {"line": "Ling", "type": "text"},
    "Kimi K3.1 Pro": {"line": "Kimi", "type": "text"},
    "Kimi K2.5": {"line": "Kimi", "type": "text"},
    "GLM-5.3 Flash": {"line": "GLM", "type": "text"},
    "GLM-5": {"line": "GLM", "type": "text"},
    "MiniMax-M2.5": {"line": "MiniMax", "type": "text"},
    "Hailuo 2.3": {"line": "Hailuo", "type": "video"},
    "Step-5": {"line": "Step", "type": "text"},
    "Step-3": {"line": "Step", "type": "text"},
    "Seed 2.0": {"line": "Seed", "type": "text"},
    "Seed-OSS-36B": {"line": "Seed", "type": "text"},
    "InternLM": {"line": "InternLM", "type": "text"},
    "InternVL": {"line": "InternVL", "type": "multimodal"},
    "Aquila": {"line": "Aquila", "type": "text"},
    "WuDao": {"line": "WuDao", "type": "text"},
    # France
    "Mistral OCR 4": {"line": "Mistral OCR", "type": "multimodal"},
    "Magistral 3": {"line": "Magistral", "type": "text"},
    "Codestral 4": {"line": "Codestral", "type": "text"},
    "Devstral 2": {"line": "Devstral", "type": "text"},
    "Ministral 3 8B": {"line": "Ministral", "type": "text"},
    "Pixtral 3": {"line": "Pixtral", "type": "multimodal"},
    "Voxtral 2": {"line": "Voxtral", "type": "audio"},
    "Leanstral 1.5": {"line": "Leanstral", "type": "text"},
    "Robostral Navigate": {"line": "Robostral", "type": "multimodal"},
    "Surfer-H 2": {"line": "Surfer", "type": "multimodal"},
    "Holo4": {"line": "Holo", "type": "multimodal"},
    "Holo3.1": {"line": "Holo", "type": "multimodal"},
    "Holo2": {"line": "Holo", "type": "multimodal"},
    "Moshi": {"line": "Moshi", "type": "audio"},
    "Unmute 2": {"line": "Unmute", "type": "audio"},
    "Helium": {"line": "Helium", "type": "text"},
    # Canada, the UAE and Singapore
    "Command A": {"line": "Command", "type": "text"},
    "Embed 4": {"line": "Embed", "type": "text"},
    "TRM": {"line": "TRM", "type": "text"},
    "Falcon 3": {"line": "Falcon", "type": "text"},
    "Falcon-H1": {"line": "Falcon", "type": "text"},
    "Amber 7B": {"line": "Amber", "type": "text"},
    "K2 65B": {"line": "K2", "type": "text"},
    "HRM-Text 1B": {"line": "HRM", "type": "text"},
    "HRM": {"line": "HRM", "type": "text"},
    # the rest of the Reach
    "Matilda": {"line": "Matilda", "type": "text"},
    "Maincoder-1B": {"line": "Maincoder", "type": "text"},
    "Ginan": {"line": "Ginan", "type": "text"},
    "Australis": {"line": "Australis", "type": "text"},
    "JoeyLLM": {"line": "JoeyLLM", "type": "text"},
    "GAIA-2": {"line": "GAIA", "type": "video"},
    "LINGO-2": {"line": "LINGO", "type": "multimodal"},
    "Lizzy-7B": {"line": "Lizzy", "type": "text"},
    "Endeavor 1.0": {"line": "Endeavor", "type": "text"},
    "Stable Diffusion": {"line": "Stable Diffusion", "type": "multimodal"},
    "StableLM": {"line": "StableLM", "type": "text"},
    "Stable Audio": {"line": "Stable Audio", "type": "audio"},
    "InkubaLM 0.4B": {"line": "InkubaLM", "type": "text"},
    "Vulavula": {"line": "Vulavula", "type": "audio"},
    "MzansiLM 125M": {"line": "MzansiLM", "type": "text"},
    "S5": {"line": "S5", "type": "text"},
    "S5-nano": {"line": "S5", "type": "text"},
    "Sabiá 4": {"line": "Sabiá", "type": "text"},
    # the Hub
    "SmolLM3": {"line": "SmolLM", "type": "text"},
    "SmolLM2": {"line": "SmolLM", "type": "text"},
    "BLOOM": {"line": "BLOOM", "type": "text"},
    "BLOOMZ": {"line": "BLOOM", "type": "text"},
    "StarCoder2 15B": {"line": "StarCoder", "type": "text"},
    "StarCoder 15B": {"line": "StarCoder", "type": "text"},
    "Prelude 9B": {"line": "Prelude", "type": "text"},
    "OELLM 9B": {"line": "OELLM", "type": "text"},
    "OpenCLIP": {"line": "OpenCLIP", "type": "multimodal"},
    "CLAP": {"line": "CLAP", "type": "audio"},
    "OpenAssistant 30B": {"line": "OpenAssistant", "type": "text"},
    "Occiglot-7B-EU5": {"line": "Occiglot", "type": "text"},
    "Occiglot-7B-DE-EN": {"line": "Occiglot", "type": "text"},
    "Occiglot-7B-FR-EN": {"line": "Occiglot", "type": "text"},
    # the ships the Reach has read, by the label the ladder gives them
    "Qwen3 4B": {"line": "Qwen", "type": "text"},
    "Qwen3 1.7B": {"line": "Qwen", "type": "text"},
    "Qwen3-0.6B": {"line": "Qwen", "type": "text"},
    "Gemma 3 4B": {"line": "Gemma", "type": "multimodal"},
    "Gemma 2 2B": {"line": "Gemma", "type": "text"},
    "gemma-3-270m": {"line": "Gemma", "type": "multimodal"},
    "Phi-4-mini 3.8B Instruct": {"line": "Phi", "type": "text"},
    "Phi-2": {"line": "Phi", "type": "text"},
    "Llama 3.2 3B": {"line": "Llama", "type": "text"},
    "SmolLM3 3B": {"line": "SmolLM", "type": "text"},
    "SmolLM2-360M": {"line": "SmolLM", "type": "text"},
    "pythia-410m": {"line": "Pythia", "type": "text"},
    "pythia-160m": {"line": "Pythia", "type": "text"},
    "pythia-70m": {"line": "Pythia", "type": "text"},
    "pythia-31m": {"line": "Pythia", "type": "text"},
    "pythia-14m": {"line": "Pythia", "type": "text"},
    "Falcon-H1-Tiny-90M-Base": {"line": "Falcon", "type": "text", "house": "tii"},
    "Falcon-H1-Tiny-90M-Instruct": {"line": "Falcon", "type": "text", "house": "tii"},
    "Falcon-H1-Tiny-Tool-Calling-90M": {"line": "Falcon", "type": "text", "house": "tii"},
    # the record book's two bars (16 November): the on-device caller and the compressed reasoner
    "Needle": {"line": "Needle", "type": "text", "house": "cactus"},
    "Needle 2": {"line": "Needle", "type": "text", "house": "cactus"},
    "Needle 3": {"line": "Needle", "type": "text", "house": "cactus"},
    "LittleLamb 0.3B": {"line": "LittleLamb", "type": "text", "house": "multiverse"},
    "LittleLamb-ToolCalling": {"line": "LittleLamb", "type": "text", "house": "multiverse"},
    "Pulsar 16B": {"line": "Pulsar", "type": "text", "house": "multiverse"},
    "Hypernova 60B": {"line": "Hypernova", "type": "text", "house": "multiverse"},
    # the small-model house inside BOSS Zhipin (16 November): the BFCL bar under 30B and its teacher
    "Nanbeige4-3B-Thinking": {"line": "Nanbeige", "type": "text", "house": "nanbeige"},
    "Nanbeige4-3B": {"line": "Nanbeige", "type": "text", "house": "nanbeige"},
    "Nanbeige4.3-33B": {"line": "Nanbeige", "type": "text", "house": "nanbeige"},
    "ToolMind-Web-3B": {"line": "ToolMind", "type": "text", "house": "nanbeige"},
    "CoSineVerifier-Tool-4B": {"line": "CoSine", "type": "text", "house": "nanbeige"},
}

# A house's flagships include what it publishes besides models — corpora, benchmarks, a training framework.
# They are not models, so the Models tab leaves them out; naming them keeps the coverage test honest.
NOT_MODELS = {
    "FineWeb", "ROOTS", "LAION-5B", "The Stack v2", "OASST1", "OpenCompass", "FlagAI",
    "MasakhaNER 2.0", "MasakhaPOS", "Common Crawl archive", "CommonLID",
    "MLPerf", "Croissant", "AILuminate",
    # the research houses' collections: corpora and archives, not models
    "Australian Indigenous Languages Collection", "AUSTLANG", "National Indigenous Languages Survey",
    "Living Archive of Aboriginal Languages", "PARADISEC catalogue",
    "Language Data Commons of Australia", "Australian Text Analytics Platform",
    # our own class, which is Demiton's fleet and not an outside ship
    "9m · chat and tools",
    "6m · chat and tools",  # the same class, by the names the 9m has been shown by (21 November)
    "7m · chat and tools",
}

# the ladder's lab keys that are not the house's own key
HOUSE_OF_LAB = {"eleuther": "eleutherai"}

# our own house is the fleet, not the Reach's outside models
OURS = "nothingup"


def _norm(name: str) -> str:
    """A name without its punctuation, so `SmolLM2-360M` and an approach's `SmolLM2 360M` are one model."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _line_guess(name: str) -> str:
    """The line of a model the registry does not name (a goal's approach on a fine-tune of one it does):
    its first word without a trailing version — `Falcon-H1-Tiny 90M` -> `Falcon`, `Holo4` -> `Holo`."""
    token = re.split(r"[\s\-_]", name.strip())[0]
    token = re.sub(r"\d+(?:\.\d+)*$", "", token) or token
    return token[:1].upper() + token[1:]


def _spec(name: str) -> dict:
    return MODELS.get(name) or {"line": _line_guess(name), "type": "text"}


# What a repository's pipeline says its type is; anything else is text (a corpus, a classifier, a converter).
_PIPELINE_TYPES = {
    "image-text-to-text": "multimodal", "image-to-text": "multimodal", "visual-question-answering": "multimodal",
    "text-to-image": "multimodal", "image-to-image": "multimodal", "image-segmentation": "multimodal",
    "object-detection": "multimodal",
    "video-classification": "video", "text-to-video": "video", "video-to-video": "video",
    "text-to-speech": "audio", "text-to-audio": "audio", "automatic-speech-recognition": "audio",
    "audio-to-audio": "audio", "audio-classification": "audio",
}

# A repository's own first word is its line; these are the spellings the Reach writes, plus the lines the
# Hub files that no house of the Reach ships as a flagship. A parsed line takes the known spelling.
_LINE_NAMES = {
    _norm(key): key
    for key in ("SmolVLM", "NanoWhale", "FineWeb", "FineMath", "FinePDFs", "The Stack", "Ablation", "Cosmo")
}
_LINE_NAMES.update({_norm(spec["line"]): spec["line"] for spec in MODELS.values()})
_LINE_NAMES[_norm("Stack")] = "The Stack"  # the Stack-Edu classifiers' own word
# the type a line is known by, where the Hub gives a repository no pipeline: Voxtral is spoken, Pixtral sees
_LINE_TYPES: dict[str, str] = {}
for _line_spec in MODELS.values():
    _LINE_TYPES.setdefault(_norm(_line_spec["line"]), _line_spec["type"])
_LINE_TYPES[_norm("SmolVLM")] = "multimodal"  # the vision line, which no house of the Reach ships as a flagship
# a prefix that names a repository collection, not a family
_NOT_A_LINE = {"dataset", "datasets", "model", "models", "hf", "huggingface"}


def family_of(name: str, pipeline: str = "") -> dict | None:
    """The line and type of any model or Hub repository, for a house's Models page (16 November, Justin: the
    lab's models "should inherit the model family from the countries pages").

    The country pages' registry wins: a name it knows keeps its line and type. Any other repository is read
    from its own first word, spelled as the Reach writes that line where it can (`smollm2-135m` -> SmolLM,
    `smolvlm-500m` -> SmolVLM), and typed by its pipeline (an image-text pipeline is multimodal, a speech one
    audio), text where the Hub says nothing. A first word that names a repository collection, not a family,
    gets no family (`Datasets-Metrics-Viewer-Data`)."""
    spec = MODELS.get(name)
    if spec is None:
        norm = _norm(name)
        spec = next((v for k, v in MODELS.items() if _norm(k) == norm), None)
    if spec is not None:
        return {"line": spec["line"], "type": spec["type"], "known": True}
    line = _line_guess(name)
    key = _norm(line)
    if key in _NOT_A_LINE:
        return None
    ptype = _PIPELINE_TYPES.get(pipeline) or _LINE_TYPES.get(key, "text")
    return {"line": _LINE_NAMES.get(key, line), "type": ptype, "known": False}


def _house_ships() -> dict[str, list[dict]]:
    """The read ships by house key, one per model key (the registry holds two files for Qwen3-0.6B)."""
    by: dict[str, dict[str, dict]] = {}
    for x in foreign.models():
        spec = MODELS.get(x["label"]) or MODELS.get(x["model"]) or {}
        house = spec.get("house") or HOUSE_OF_LAB.get(x["lab"], x["lab"])
        by.setdefault(house, {})[x["key"]] = x
    return {k: list(v.values()) for k, v in by.items()}


def _members(lab, ships: list[dict], approaches: list[dict]) -> dict[str, list[dict]]:
    """One house's models by line, read first and biggest first, an unread flagship after them."""
    lines: dict[str, dict[str, dict]] = {}
    index: dict[str, dict] = {}
    order: list[str] = []
    for i, name in enumerate(lab.flagship):
        if name in NOT_MODELS:
            continue
        spec = _spec(name)
        members = lines.setdefault(spec["line"], {})
        if spec["line"] not in order:
            order.append(spec["line"])
        members[name] = {"name": name, "read": False, "params": None, "key": None, "href": None, "order": i}
        index[_norm(name)] = members[name]
    for x in ships:
        spec = _spec(x["label"])
        members = lines.setdefault(spec["line"], {})
        if spec["line"] not in order:
            order.append(spec["line"])
        members[x["label"]] = {
            "name": x["label"],
            "read": True,
            "key": x["key"],
            "params": x["params"],
            "href": f"/foreign/{x['key']}",
            "chained": bool(x.get("chained")),
        }
        index[_norm(x["label"])] = members[x["label"]]
    for c in approaches:
        spec = _spec(c["name"])
        members = lines.setdefault(spec["line"], {})
        if spec["line"] not in order:
            order.append(spec["line"])
        m = index.get(_norm(c["name"]))
        if m is None:
            m = members[c["name"]] = {"name": c["name"], "read": False, "params": c["params"], "key": None, "href": None}
            index[_norm(c["name"])] = m
        # the goal that takes it up: the first is the card's door
        a = (c.get("approaches") or [{}])[0]
        m["approach"] = {"goal": a.get("goal_id", ""), "href": f"/expeditions/{a['expedition_key']}" if a.get("expedition_key") else ""}
    out: dict[str, list[dict]] = {}
    for line in order:
        members = list(lines[line].values())
        # the read ships first, biggest first, then the house's flagships in the order it names them
        members.sort(key=lambda m: (0, -(m.get("params") or 0), m["name"].lower()) if m["read"]
                     else (1, m.get("order", 10_000), m["name"].lower()))
        for m in members:
            m.pop("order", None)
        out[line] = members
    return out


def payload(country: str = "") -> dict:
    """A country's (or the Hub's) outside models as type -> house -> line -> members.

    A house with no model of a type is absent from it, and a type with no house is present with an empty
    list: the page says "none yet" rather than hiding the type it groups by."""
    ships = _house_ships()
    from nothingup.eval import outside_models

    approaches: dict[str, list[dict]] = {}
    for c in outside_models.cards(country or None):
        approaches.setdefault(c["lab_key"], []).append(c)

    types: list[dict] = [{**t, "houses": [], "models": 0, "read": 0} for t in TYPES]
    at = {t["key"]: t for t in types}
    total = read = families = 0
    # one row a house, in the Reach's order, for the Models tab's house tabs (16 November): the types payload
    # nests a house under each type it has, so it cannot be the tab list on its own
    houses: list[dict] = []
    for lab in labs.listed():
        if lab.key == OURS:
            continue
        if country and lab.country != country:
            continue
        lines = _members(lab, ships.get(lab.key, []), approaches.get(lab.key, []))
        if not lines:
            continue
        href = (f"/orbitals/hub/{lab.key}" if lab.country == "hub"
                else f"/orbitals/masaq/{lab.country}/{lab.key}")
        # a line is filed under each type its members have: Gemma 4 and Gemma 3 4B read pictures, Gemma 2 2B does not
        by_type: dict[str, list[dict]] = {}
        for line, members in lines.items():
            seen: dict[str, list[dict]] = {}
            for m in members:
                seen.setdefault(_spec(m["name"])["type"], []).append(m)
            for t, ms in seen.items():
                by_type.setdefault(t, []).append({
                    "key": line.lower().replace(" ", "-"), "name": line, "members": ms,
                    "models": len(ms), "read": sum(1 for x in ms if x["read"]),
                })
        house_models = house_read = 0
        for tkey, fams in by_type.items():
            t = at.get(tkey)
            if t is None:
                continue
            n = sum(f["models"] for f in fams)
            r = sum(f["read"] for f in fams)
            t["houses"].append({
                "key": lab.key, "name": lab.name, "short": lab.short or lab.name,
                "flag": lab.country, "country_name": lab.country_name, "blurb": lab.blurb,
                "href": href, "families": fams, "models": n, "read": r,
            })
            t["models"] += n
            t["read"] += r
            families += len(fams)
            house_models += n
            house_read += r
            total += n
            read += r
        houses.append({
            "key": lab.key, "name": lab.name, "short": lab.short or lab.name, "flag": lab.country,
            "country_name": lab.country_name, "blurb": lab.blurb, "href": href,
            "models": house_models, "read": house_read, "families": len(lines),
        })
    return {"country": country, "types": types, "houses": houses, "models": total, "read": read, "families": families}
