"""The 6 Diderot Faculty Synthesizers (`ontology_episodes`) for Nothing Up Tool Ontology v2.

Registered under the `tool-ontology` wing in `LibraryBuilder`:

1. `V8ReasonSynthesizer`       — `browser.js` (V8-verified math, GST, units, Date/Intl, text + ~10% error recovery)
2. `MemoryLMSSynthesizer`      — `browser.lookup`, `browser.read_page`, transparent `memory.*` + LMS slots & restraint
3. `WorldDispatchSynthesizer`  — `browser.freshness`, `internet.news`, `internet.search`, zero-speculation `comms.*`
4. `GovernanceRBACSynthesizer` — `system.*` S1-S5 contrastive routing, 2-call synthesis & RBAC-denial replies
5. `CraftGameSynthesizer`      — `game.rts`, `game.rock_giant`, `game.inky`, polite `browser.dom.*` etiquette
6. `RenvoisSynthesizer`        — `browser.renvois`, pre-hop reading comprehension, `when2call` & LMS *renvois*

Default targets sum to ~8,200 natural, zero-tag (`#i`-free), AU-English verified episodes.
"""

from __future__ import annotations

import json
import random
import subprocess
from dataclasses import dataclass as _dc
from typing import Any

from nothingup.corpus import marks, renvois_graph
from nothingup.corpus import tool_names as T
from nothingup.corpus.library_builder import ArtifactSpec, LibraryBuilder
from nothingup.corpus.reasoning import tools
from nothingup.kernel import protocols as _protocols

user_memory = _protocols.hook_proxy("user_memory_mod")
rbac = _protocols.hook_proxy("rbac_mod")


def _render_episode(
    question: str,
    steps: list[tuple[dict, str]],
    answer: str,
    *,
    tools_block: str = "",
) -> str:
    """Format a Nothing Up `<question>Q[<tool_call>...<tool_response>...]?<answer>A<end>` episode.

    Matches `turns.py`, `agent_loop.py`, and `task_bpb` v2 character-for-character: never emits untaught
    `</question>` or `</answer>` tags that are absent from the 19 single-piece tokeniser symbols.
    """
    head = f"{tools_block.strip()}\n" if tools_block else ""
    body = "".join(
        f"{marks.TOOL_CALL_OPEN}{tools.call_json(call['name'], call['arguments'])}{marks.TOOL_CALL_CLOSE}"
        f"{marks.TOOL_RESPONSE_OPEN}{resp}{marks.TOOL_RESPONSE_CLOSE}"
        for call, resp in steps
    )
    return f"<bos>\n{head}{marks.QUESTION_OPEN}{question.strip()}{body}{marks.ANSWER_OPEN}{answer.strip()}{marks.END}\n<eos>"


def _eval_v8_batch(codes: list[str]) -> list[dict[str, Any]]:
    """Run a batch of JS snippets in a single Node/V8 subprocess for fast deterministic ground-truth verification.

    A snippet has 5 s: at 200 ms a loaded machine could time out a good one, and its row was dropped in silence
    (3 December, CI), so the same seed gave fewer rows."""
    if not codes:
        return []
    runner = r"""
const fs = require('fs');
const vm = require('vm');
const codes = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = codes.map((code) => {
  const logs = [];
  const sandbox = {
    console: { log: (...a) => logs.push(a.map(String).join(' ')) },
    Date, Math, Intl, Number, String, Array, Object, JSON, RegExp, Map, Set,
  };
  try {
    const val = vm.runInNewContext(code, sandbox, { timeout: 5000 });
    const pieces = [...logs];
    if (val !== undefined) pieces.push(String(val));
    return { ok: true, output: pieces.join('\n') };
  } catch (err) {
    return { ok: false, output: `${err.name}: ${err.message}` };
  }
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", runner],
        input=json.dumps(codes),
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout)


# ---- 1. V8ReasonSynthesizer (`browser.js`) ----------------------------------------------------------

class V8ReasonSynthesizer:
    """Faculty 1: V8/JS arithmetic, GST/percentages, units, Date/Intl timezones, text & ~10% error recovery."""

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="reason-v8",
        voice="tool-trace",
        categories=("reason", "v8", "browser.js"),
        freshness_date="2026-11-30",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 2500
        rows: list[dict] = []

        zones = [
            ("Brisbane", "Australia/Brisbane"),
            ("Sydney", "Australia/Sydney"),
            ("Melbourne", "Australia/Melbourne"),
            ("Perth", "Australia/Perth"),
            ("Adelaide", "Australia/Adelaide"),
            ("Hobart", "Australia/Hobart"),
            ("Darwin", "Australia/Darwin"),
            ("Canberra", "Australia/Sydney"),
            ("Auckland", "Pacific/Auckland"),
            ("London", "Europe/London"),
            ("Tokyo", "Asia/Tokyo"),
            ("Singapore", "Asia/Singapore"),
        ]
        au_words = [
            "parliament", "constitution", "boomerang", "eucalyptus", "platypus", "kookaburra",
            "tasmania", "federation", "billabong", "wombat", "echidna", "banksia", "waratah",
            "jacaranda", "nullarbor", "kimberley", "uluru", "flinders", "murrumbidgee", "cybernetics",
        ]
        arith_phrasings = [
            "Calculate ({a} + {b}) multiplied by {c}.",
            "What is ({a} + {b}) * {c}?",
            "Work out ({a} plus {b}) times {c}.",
            "Can you compute ({a} + {b}) × {c} for me?",
        ]
        gst_phrasings = [
            "What is the total price of a ${p} item after adding 10% Australian GST?",
            "Add 10% GST to ${p} and round to two decimal places.",
            "How much is ${p} plus 10% GST?",
        ]
        km_phrasings = [
            "Convert {km} kilometres to miles, rounded to two decimal places.",
            "How many miles is {km} km (to 2 decimal places)?",
            "What is {km} kilometres in miles?",
        ]
        temp_phrasings = [
            "Convert {c} degrees Celsius to Fahrenheit, rounded to one decimal place.",
            "What is {c}°C in Fahrenheit?",
            "How many degrees Fahrenheit is {c} Celsius?",
        ]
        date_phrasings = [
            "What day of the week is {y}-{m:02d}-{d:02d} in {city} ({tz})?",
            "Which weekday falls on {y}-{m:02d}-{d:02d} in {city}?",
            "Can you check what day of the week {y}-{m:02d}-{d:02d} is in {city}?",
        ]
        days_between_phrasings = [
            "How many days are between {y1}-{m1:02d}-{d1:02d} and {y2}-{m2:02d}-{d2:02d}?",
            "Work out the number of days from {y1}-{m1:02d}-{d1:02d} to {y2}-{m2:02d}-{d2:02d}.",
        ]

        for i in range(target):
            kind = i % 10
            if kind == 9:
                # ~10% 1-step error recovery (SyntaxError / ReferenceError -> fixed snippet)
                a, b = rng.randint(14, 490), rng.randint(3, 47)
                if (i // 10) % 2 == 0:
                    bad_code = f"({a} * {b} +"
                    fix_code = f"{a} * {b}"
                    q = rng.choice([
                        f"What is {a} multiplied by {b}?",
                        f"Multiply {a} by {b}.",
                        f"Compute {a} × {b}.",
                    ])
                    tpl = "{a} multiplied by {b} is {out}."
                else:
                    bad_code = f"Math.round(({a} / {b}) * 100) / 100 + undeclaredVar"
                    fix_code = f"Number(({a} / {b}).toFixed(2))"
                    q = rng.choice([
                        f"Divide {a} by {b}, rounded to two decimal places.",
                        f"What is {a} / {b} to 2 decimal places?",
                    ])
                    tpl = "{a} divided by {b} is approximately {out}."
                rows.append({
                    "question": q,
                    "role": rbac.Role.VISITOR.value,
                    "tool_calls": [
                        {"name": T.BROWSER_JS, "arguments": {"code": bad_code}},
                        {"name": T.BROWSER_JS, "arguments": {"code": fix_code}},
                    ],
                    "_v8_recovery": True,
                    "_bad_code": bad_code,
                    "_fix_code": fix_code,
                    "_answer_tpl": tpl,
                    "_ctx": {"a": a, "b": b},
                })
            elif kind in (0, 1):
                a, b, c = rng.randint(15, 950), rng.randint(7, 420), rng.randint(2, 29)
                code = f"({a} + {b}) * {c}"
                q = rng.choice(arith_phrasings).format(a=a, b=b, c=c)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": "The result is {out}.", "_ctx": {},
                })
            elif kind == 2:
                p = rng.randint(12, 2400)
                code = f"({p} * 1.10).toFixed(2)"
                q = rng.choice(gst_phrasings).format(p=p)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": "With 10% GST, the total is ${out}.", "_ctx": {},
                })
            elif kind == 3:
                km = rng.randint(5, 1950)
                code = f"Number(({km} * 0.621371).toFixed(2))"
                q = rng.choice(km_phrasings).format(km=km)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": "{km} kilometres is approximately {out} miles.", "_ctx": {"km": km},
                })
            elif kind == 4:
                c = rng.randint(-10, 48)
                code = f"Number((({c} * 9 / 5) + 32).toFixed(1))"
                q = rng.choice(temp_phrasings).format(c=c)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": "{c}°C is {out}°F.", "_ctx": {"c": c},
                })
            elif kind in (5, 6):
                city, tz = zones[rng.randrange(len(zones))]
                y = rng.choice([2025, 2026, 2027, 2028])
                m = rng.randint(1, 12)
                d = rng.randint(1, 28)
                code = (
                    f"new Intl.DateTimeFormat('en-AU', {{weekday: 'long', day: 'numeric', month: 'long', "
                    f"year: 'numeric', timeZone: '{tz}'}}).format(new Date(Date.UTC({y}, {m - 1}, {d}, 2, 0)))"
                )
                q = rng.choice(date_phrasings).format(y=y, m=m, d=d, city=city, tz=tz)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": "In {city}, that date is {out}.", "_ctx": {"city": city},
                })
            elif kind == 7:
                y1, m1, d1 = rng.choice([2025, 2026]), rng.randint(1, 6), rng.randint(1, 28)
                y2, m2, d2 = y1, rng.randint(7, 12), rng.randint(1, 28)
                code = f"Math.round((Date.UTC({y2}, {m2 - 1}, {d2}) - Date.UTC({y1}, {m1 - 1}, {d1})) / 86400000)"
                q = rng.choice(days_between_phrasings).format(y1=y1, m1=m1, d1=d1, y2=y2, m2=m2, d2=d2)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": "There are {out} days between those dates.", "_ctx": {},
                })
            else:
                nums = [rng.randint(10, 250) for _ in range(rng.randint(4, 6))]
                if i % 2 == 0:
                    code = f"({json.dumps(nums)}.reduce((a, b) => a + b, 0) / {len(nums)}).toFixed(2)"
                    q = f"Find the average of {', '.join(map(str, nums))} to two decimal places."
                    tpl = "The average is {out}."
                else:
                    w1, w2 = rng.sample(au_words, 2)
                    phrase = f"{w1} {w2}"
                    code = f"('{phrase}'.match(/[aeiou]/gi) || []).length"
                    q = f"How many vowels are in '{phrase}'?"
                    tpl = "There are {out} vowels in '{phrase}'."
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [{"name": T.BROWSER_JS, "arguments": {"code": code}}],
                    "_code": code, "_answer_tpl": tpl, "_ctx": {"phrase": f"{nums}" if i % 2 == 0 else phrase},
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        codes: list[str] = []
        mapping: list[tuple[int, str]] = []
        for idx, r in enumerate(rows):
            if r.get("_v8_recovery"):
                mapping.append((idx, "bad"))
                codes.append(r["_bad_code"])
                mapping.append((idx, "fix"))
                codes.append(r["_fix_code"])
            else:
                mapping.append((idx, "main"))
                codes.append(r["_code"])

        results = _eval_v8_batch(codes)
        by_idx: dict[int, dict[str, dict]] = {}
        for (idx, tag), res in zip(mapping, results, strict=True):
            by_idx.setdefault(idx, {})[tag] = res

        verified: list[dict] = []
        for idx, r in enumerate(rows):
            res_map = by_idx.get(idx, {})
            if r.get("_v8_recovery"):
                bad, fix = res_map.get("bad", {}), res_map.get("fix", {})
                if bad.get("ok") or not fix.get("ok") or not fix.get("output"):
                    continue
                ans = r["_answer_tpl"].format(out=fix["output"], **r["_ctx"])
                steps = [
                    (r["tool_calls"][0], bad["output"]),
                    (r["tool_calls"][1], fix["output"]),
                ]
            else:
                main = res_map.get("main", {})
                if not main.get("ok") or not main.get("output"):
                    continue
                ans = r["_answer_tpl"].format(out=main["output"], **r["_ctx"])
                steps = [(r["tool_calls"][0], main["output"])]
            verified.append({
                "question": r["question"],
                "role": r["role"],
                "tool_calls": r["tool_calls"],
                "answer": ans,
                "text": _render_episode(r["question"], steps, ans),
            })
        return verified


# ---- 2. MemoryLMSSynthesizer (`browser.lookup`, `browser.read_page`, `memory.*` + LMS) --------------

class MemoryLMSSynthesizer:
    """Faculty 2: Grounded passage QA + transparent memory/LMS slots with ~30% high-restraint negatives."""

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="memory-lms",
        voice="tool-trace",
        categories=("memory", "lms", "grounded-qa"),
        freshness_date="2026-11-30",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 1800
        rows: list[dict] = []

        # Combinatorial pools so full-scale runs yield 1,500+ unique natural prompts with zero synthetic tags
        names = [
            "Sam", "Mia", "Lachlan", "Chloe", "Liam", "Tahlia", "Noah", "Zoe", "Jack", "Ruby",
            "Kieran", "Priya", "Aiden", "Grace", "Toby", "Hannah", "Cooper", "Sienna", "Hamish", "Anika",
            "Declan", "Imogen", "Callum", "Freya", "Brodie", "Niamh",
        ]
        cities = [
            "Brisbane", "Sydney", "Melbourne", "Perth", "Adelaide", "Hobart", "Canberra", "Townsville",
            "Geelong", "Newcastle", "Fremantle", "Cairns", "Toowoomba", "Ballarat", "Wollongong", "Launceston",
        ]
        roles_desc = [
            "Year 10 student", "Year 11 student", "Year 12 student", "TAFE apprentice", "software engineer",
            "primary teacher", "physics undergrad", "data analyst", "registered nurse", "carpenter",
            "history student", "civil engineer", "librarian", "marine biologist", "journalist",
        ]
        prefs = [
            ("concise bullet points", "Prefers concise bullet points"),
            ("short worked JavaScript examples", "Prefers short worked JavaScript examples"),
            ("Australian spelling and metric units", "Prefers Australian spelling and metric units"),
            ("step-by-step explanations without jargon", "Prefers step-by-step explanations without jargon"),
            ("plain tables for comparing options", "Prefers plain tables for comparisons"),
            ("Socratic questions before giving away the answer", "Prefers Socratic questioning"),
            ("one-paragraph summaries before deep dives", "Prefers one-paragraph summaries first"),
            ("explicit citations to primary sources", "Prefers explicit primary-source citations"),
            ("no emojis and plain formatting", "Prefers plain formatting without emojis"),
            ("highlighting edge cases up front", "Prefers edge cases highlighted up front"),
        ]
        projects = [
            "a solar weather station", "a native garden irrigation controller", "a Brisbane ferry timetable app",
            "a local bushfire preparedness map", "a small-model evaluation harness", "a community tool-lending register",
            "a rainwater tank level sensor", "a backyard astronomy logbook", "an offline study flashcards app",
            "a coastal tide predictor", "a neighbourhood battery dashboard", "a school robotics telemetry viewer",
            "an Australian bird-call classifier", "a community seed-swap catalogue", "a local creek water-quality log",
        ]
        lms_topics = [
            "multi-head self-attention", "byte-pair encoding", "gradient accumulation", "cosine learning-rate decay",
            "RMSNorm stability", "Viable System Model S1-S5", "Australian constitutional federalism",
            "bidirectional BFS in CSR graphs", "JavaScript Intl.DateTimeFormat", "RBAC least-privilege design",
            "matrix multiplication shapes", "cross-entropy and bits per byte", "KV-cache prefix reuse",
            "RoPE positional encoding", "grouped-query attention", "AdamW weight decay", "checkpoint EMA averaging",
            "Australian classification ratings", "Enlightenment renvois cross-references", "JSON Schema validation",
        ]
        lms_styles = [
            "worked numerical examples first, then theory", "visual diagrams and tables",
            "short interactive quizzes after each concept", "connecting new concepts to Australian history",
            "hands-on browser.js experiments", "analogy-first explanations",
            "comparing two contrasting examples side by side", "building a tiny prototype from scratch",
        ]
        chatter_openers = [
            "Haha, it's bucketing down in {city} today!",
            "Just popping the kettle on for a cuppa in {city}.",
            "My dog stole my sock again while I was reading about {topic}.",
            "That joke actually made me laugh, thanks!",
            "Can't believe how warm this {city} afternoon is.",
            "Just stretching my legs before the next section on {topic}.",
            "Fair dinkum, traffic in {city} was wild today.",
            "Listening to the kookaburras outside my window in {city}.",
            "Thanks for that explanation of {topic}, makes heaps more sense now.",
            "Wait a sec, let me grab my notebook before we look at {topic}.",
            "Honestly, {city} weather changes four times a day.",
            "Just finished lunch and ready to keep reading about {topic}.",
        ]

        library_passages = [
            ("Australian Constitution section 51",
             "[1] Australian Constitution s 51: Parliament has power to make laws for the peace, order, and good government of the Commonwealth with respect to 39 heads of power.",
             "Section 51 grants the Commonwealth Parliament power to make laws for the peace, order, and good government of the Commonwealth across 39 enumerated heads of power."),
            ("Eureka Stockade 1854",
             "[1] Eureka Stockade (1854): Gold miners at Ballarat protested arbitrary licence fees and taxation without representation, leading to jury acquittals and parliamentary reform in Victoria.",
             "At the 1854 Eureka Stockade in Ballarat, gold miners protested arbitrary licence fees and taxation without representation, accelerating parliamentary reform in Victoria."),
            ("Mabo v Queensland 1992",
             "[1] Mabo v Queensland (No 2) (1992): The High Court recognised native title under Australian common law and overturned the doctrine of terra nullius.",
             "In Mabo v Queensland (No 2) (1992), the High Court recognised native title in Australian common law and overturned terra nullius."),
            ("Robodebt Royal Commission",
             "[1] Robodebt Royal Commission (2023): Found that automated income-averaging debt recovery lacked a lawful basis and caused severe harm to welfare recipients.",
             "The 2023 Robodebt Royal Commission found that automated income-averaging debt recovery was unlawful and caused severe harm."),
            ("Stafford Beer Viable System Model",
             "[1] Viable System Model: Stafford Beer's five-system architecture divides an organisation into S1 operations, S2 coordination, S3 control, S3* audit, S4 intelligence, and S5 policy.",
             "Stafford Beer's Viable System Model organises a viable system into S1 operations, S2 coordination, S3 control, S3* audit, S4 intelligence, and S5 policy."),
            ("Howard Florey penicillin",
             "[1] Howard Florey (1898–1968): Born in Adelaide, Florey led the Oxford team that purified penicillin and proved its clinical efficacy in 1941.",
             "Adelaide-born pharmacologist Howard Florey led the Oxford team that purified penicillin and demonstrated its clinical effectiveness in 1941."),
        ]
        # Load real Library shelf passages extracted from local books when available
        from nothingup.kernel import paths as _paths

        _gp = _paths.ROOT / "data/library/grounded_passages.json"
        if _gp.exists():
            try:
                for item in json.loads(_gp.read_text(encoding="utf-8")).get("passages") or []:
                    q_txt = str(item.get("query") or "").strip()
                    p_txt = str(item.get("passage") or "").strip()
                    a_txt = str(item.get("answer") or "").strip()
                    if q_txt and p_txt and a_txt:
                        library_passages.append((q_txt, p_txt, a_txt))
            except (OSError, ValueError):
                pass
        missing_queries = [
            "Martian Federation Charter of 2099", "Antarctic Senate Hansard 1812",
            "Lunar Mining Tax Act 2088", "Atlantis High Court ruling 1904",
            "Jupiter Orbital Treaty 2110", "Subterranean Railway Act of 1702",
        ]
        page_snippets = [
            ("Liberty Machine Charter", "budget",
             "Liberty Machine Charter\nThe weekly Vast.ai charter budget ceiling is $30.00 AUD-equivalent, governed by S5 policy terms.",
             "According to the current page, the weekly charter budget ceiling is $30.00 and is governed by S5 policy terms."),
            ("Nothing Up Library", "passes",
             "Nothing Up Library\nEvery wing in the Library is capped at 4 passes per voyage so no book is over-memorised.",
             "The current page states that every wing in the Library is capped at 4 passes per voyage."),
            ("Nothing Up Tool Ontology", "rbac",
             "Nothing Up Tool Ontology\nRBAC enforces five tiers: visitor, learner, operator, auditor, and sovereign, with S5 sign-off reserved for sovereign.",
             "The page explains that RBAC enforces five tiers (visitor, learner, operator, auditor, sovereign) and reserves S5 sign-off for sovereign."),
            ("Ned Kelly 100M Model Card", "tokeniser",
             'the page "Ned Kelly 100M Model Card" does not mention "quantum"',
             "The current page does not mention anything about 'quantum'."),
        ]

        for i in range(target):
            bucket = i % 10
            if bucket in (0, 1, 2):
                # Transparent-slot memory.write across all 7 slots
                slot = user_memory.SLOTS[i % len(user_memory.SLOTS)]
                name = rng.choice(names)
                city = rng.choice(cities)
                if slot == "identity":
                    role_d = rng.choice(roles_desc)
                    val = f"{name}, {role_d} in {city}"
                    q = rng.choice([
                        f"Remember that I'm {name}, a {role_d} based in {city}.",
                        f"Just so you know, my name is {name} and I'm a {role_d} in {city}.",
                        f"Save to my identity: I'm {name}, a {role_d} from {city}.",
                    ])
                elif slot == "preferences":
                    p_txt, val = rng.choice(prefs)
                    q = rng.choice([
                        f"Please remember that I prefer {p_txt}.",
                        f"Save my preference: always use {p_txt}.",
                        f"From now on, I like {p_txt}.",
                    ])
                elif slot == "projects":
                    proj = rng.choice(projects)
                    val = f"Working on {proj} in {city}"
                    q = rng.choice([
                        f"Keep track of my project: I'm building {proj} in {city}.",
                        f"Note in my projects slot that I am working on {proj} in {city}.",
                    ])
                elif slot == "lms.mastery":
                    topic = rng.choice(lms_topics)
                    val = f"Mastered {topic}"
                    q = rng.choice([
                        f"Record in my LMS mastery that I've mastered {topic}.",
                        f"I passed the check on {topic}—please mark it in lms.mastery.",
                    ])
                elif slot == "lms.lessons":
                    topic = rng.choice(lms_topics)
                    n = rng.randint(1, 14)
                    val = f"Completed Lesson {n} on {topic}"
                    q = rng.choice([
                        f"Log that I finished Lesson {n} on {topic}.",
                        f"Update my lms.lessons slot: completed Lesson {n} ({topic}).",
                    ])
                elif slot == "lms.gaps":
                    topic = rng.choice(lms_topics)
                    val = f"Needs review on {topic}"
                    q = rng.choice([
                        f"I'm still shaky on {topic}—please note that in my learning gaps.",
                        f"Add {topic} to my lms.gaps slot so we revisit it.",
                    ])
                else:
                    style = rng.choice(lms_styles)
                    val = f"Learns best with {style}"
                    q = rng.choice([
                        f"Save to my learning style: I learn best with {style}.",
                        f"Remember in lms.style that {style} works best for me.",
                    ])
                call = {"name": T.MEMORY_WRITE, "arguments": {"what": val, "slot": slot}}
                resp = json.dumps({"stored": {"kind": slot, "text": val}, "duplicate": False})
                ans = f"Saved to your {slot} slot: {val}."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [call], "answer": ans,
                    "text": _render_episode(q, [(call, resp)], ans),
                })
            elif bucket == 3:
                # memory.read or memory.forget
                slot = user_memory.SLOTS[rng.randrange(len(user_memory.SLOTS))]
                topic = rng.choice(lms_topics)
                if i % 2 == 0:
                    q = rng.choice([
                        f"What is currently saved in my {slot} slot regarding {topic}?",
                        f"Check my {slot} slot for notes about {topic}.",
                    ])
                    call = {"name": T.MEMORY_READ, "arguments": {"what": topic, "slot": slot}}
                    resp = json.dumps({"matches": [{"kind": slot, "text": f"Notes on {topic}"}], "count": 1})
                    ans = f"Your {slot} slot contains: Notes on {topic}."
                else:
                    q = rng.choice([
                        f"Please forget my old memory about {topic}.",
                        f"Retire the memory note about {topic} from my profile.",
                    ])
                    call = {"name": T.MEMORY_FORGET, "arguments": {"what": topic}}
                    resp = json.dumps({"forgot": {"kind": slot, "text": f"Old note on {topic}"}})
                    ans = f"I've retired the memory note about {topic}."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [call], "answer": ans,
                    "text": _render_episode(q, [(call, resp)], ans),
                })
            elif bucket in (4, 5, 6):
                # ~30% high-restraint negatives: casual chatter must NOT call memory.write
                city = rng.choice(cities)
                topic = rng.choice(lms_topics)
                q = rng.choice(chatter_openers).format(city=city, topic=topic)
                if rng.random() < 0.6:
                    tail = rng.choice([
                        f" Ready to look at {rng.choice(lms_topics)} next?",
                        f" Might spend {rng.randint(10, 45)} minutes on this.",
                        f" Hope {rng.choice(cities)} is cooler today.",
                    ])
                    q = q + tail
                ans = "Sounds good—let me know whenever you'd like to dive in."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans),
                })
            elif bucket in (7, 8):
                # Grounded browser.lookup QA (including absent-fact refusals)
                if i % 4 == 0:
                    mq = rng.choice(missing_queries)
                    q = rng.choice([
                        f"Look up {mq} in the local Library.",
                        f"Check what the Library says about {mq}.",
                    ])
                    call = {"name": T.BROWSER_LOOKUP, "arguments": {"query": mq}}
                    resp = f'no passage found for "{mq}"'
                    ans = f"I couldn't find any passage about {mq} in the local Library."
                else:
                    query, passage, ans = rng.choice(library_passages)
                    q = rng.choice([
                        f"Look up {query} in the Library.",
                        f"What does our local Library say about {query}?",
                        f"Search the Library for {query}.",
                    ])
                    call = {"name": T.BROWSER_LOOKUP, "arguments": {"query": query}}
                    resp = passage
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [call], "answer": ans,
                    "text": _render_episode(q, [(call, resp)], ans),
                })
            else:
                # Grounded browser.read_page QA
                title, kw, rendered, ans = rng.choice(page_snippets)
                q = rng.choice([
                    f"What does the page I'm reading say about {kw}?",
                    f"Check the current page ({title}) for '{kw}'.",
                ])
                call = {"name": T.BROWSER_READ_PAGE, "arguments": {"find": kw}}
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [call], "answer": ans,
                    "text": _render_episode(q, [(call, rendered)], ans),
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        out = []
        for r in rows:
            ok = True
            for c in r.get("tool_calls") or []:
                if tools.check_call(c, extra=all_extra):
                    ok = False
                    break
                if c["name"] in (T.MEMORY_WRITE, T.MEMORY_READ) and "slot" in c["arguments"]:
                    if c["arguments"]["slot"] not in user_memory.SLOTS:
                        ok = False
                        break
            if ok:
                out.append(r)
        return out


# ---- 3. WorldDispatchSynthesizer (`browser.freshness`, `internet.*`, `comms.*`) ---------------------

class WorldDispatchSynthesizer:
    """Faculty 3: Freshness calibration (pre- vs post-cutoff), news windows + declines, zero-speculation `comms.*`."""

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="world-dispatch",
        voice="tool-trace",
        categories=("world", "freshness", "comms"),
        freshness_date="2026-11-30",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 1000
        rows: list[dict] = []

        live_topics = [
            "Reserve Bank of Australia cash rate decision", "AFL ladder standings", "NRL premiership results",
            "Bureau of Meteorology Brisbane forecast", "Australian cricket Test scorecard",
            "ASX 200 closing index", "latest Australian CPI inflation release", "current Queensland petrol prices",
            "Australian parliamentary sitting schedule", "latest small language model benchmark releases",
            "Sydney harbour ferry service updates", "Melbourne tram timetable disruptions",
            "Australian dollar to US dollar exchange rate", "Perth coastal wind warning",
            "Adelaide Hills bushfire alert level", "Hobart weekend weather outlook",
            "Canberra parliamentary committee hearings", "Darwin wet season rainfall totals",
            "Australian energy market wholesale spot price", "NBN regional upgrade rollout",
            "Tasmanian Spirit ferry crossing status", "Gold Coast surf conditions",
            "Australian Open tennis draw", "A-League Men table standings",
        ]
        live_qualifiers = [
            "today", "this week", "right now", "as of this morning", "for November 2026", "at the moment",
        ]
        shelves = [
            ("wikipedia", "2026-11-01"), ("australian-law", "2026-11-26"),
            ("hansard", "2026-11-26"), ("australian-web", "2026-11-26"),
            ("australian-authors", "2026-11-26"), ("royal-commissions", "2023-12-31"),
            ("arxiv", "2026-11-01"), ("renvois-graph", "2026-11-29"),
            ("fineweb-edu", "2025-12-31"), ("finemath", "2025-12-31"), ("stack-edu", "2025-12-31"),
        ]
        shelf_phrasings = [
            "What is the freshness cutoff date for the {shelf} shelf?",
            "How up to date is our {shelf} shelf in the Library?",
            "Check the freshness stamp for {shelf}.",
            "When was the {shelf} collection last stamped?",
            "Can you tell me the cutoff date for {shelf}?",
            "Is the {shelf} shelf current as of this month?",
        ]
        timeless_qa = [
            ("When did the Australian colonies federate?", "The six Australian colonies federated on 1 January 1901."),
            ("In what year did the Eureka Stockade take place at Ballarat?", "The Eureka Stockade took place in Ballarat in 1854."),
            ("Which court decided Mabo v Queensland (No 2)?", "The High Court of Australia decided Mabo v Queensland (No 2) in 1992."),
            ("Who formulated the Viable System Model?", "British cybernetician Stafford Beer formulated the Viable System Model."),
            ("What is the capital city of Tasmania?", "Hobart is the capital city of Tasmania."),
            ("What is the capital city of Western Australia?", "Perth is the capital city of Western Australia."),
            ("What is the capital city of Queensland?", "Brisbane is the capital city of Queensland."),
            ("What is the capital city of South Australia?", "Adelaide is the capital city of South Australia."),
            ("In what year was the High Court of Australia established?", "The High Court of Australia first sat in 1903."),
            ("Who co-edited the French Encyclopédie with Denis Diderot?", "Jean le Rond d'Alembert co-edited the Encyclopédie with Denis Diderot."),
            ("Which Australian pharmacologist led the clinical development of penicillin?", "Howard Florey led the clinical development of penicillin."),
            ("What does BPE stand for in language-model tokenisation?", "BPE stands for Byte-Pair Encoding."),
        ]
        comms_actions = [
            "confirm Tuesday's dental appointment", "check the hardware store opening hours",
            "confirm the community hall booking", "verify Thursday's courier delivery window",
            "check if the library branch is open on Saturday", "confirm the vet check-up time",
            "ask the mechanic whether the car is ready", "check the local bakery's weekend hours",
            "confirm the soccer training pitch booking", "verify the solar installer's arrival time",
        ]
        comms_cities = ["Brisbane", "Sydney", "Melbourne", "Perth", "Adelaide", "Hobart", "Canberra", "Geelong"]
        comms_people = ["my mum", "my dad", "my sister", "my brother", "my supervisor", "my neighbour", "Alex", "Sam", "the council", "the school office"]
        comms_near_miss_tpls = [
            "I really should call {who} in {city} later tonight.",
            "Thinking of emailing {who} about the {city} trip tomorrow.",
            "Could you help me draft what to say when I ring {who}?",
            "I had a great phone chat with {who} from {city} yesterday.",
            "Remind me in my head to text {who}—no need to call anyone.",
            "What's a polite way to open a cold email to {who} in {city}?",
            "I missed a call from {who} earlier while I was in {city}.",
        ]
        news_windows = [1, 4, 8, 16, 24]
        news_focus = ["Australian", "global", "local Brisbane", "sports", "Sydney", "Melbourne", "Perth", "technology", "economic"]
        out_of_grid_windows = ["48 hours", "72 hours", "5 days", "2 weeks", "3 months", "last year", "1995", "2008", "2019"]

        for i in range(target):
            bucket = i % 10
            if bucket in (0, 1):
                topic = rng.choice(live_topics)
                qual = rng.choice(live_qualifiers)
                q = rng.choice([
                    f"What is the latest update on the {topic} {qual}?",
                    f"Check the current {topic} {qual} for me.",
                    f"Any recent changes to the {topic} {qual}?",
                    f"Can you look up the {topic} {qual}?",
                ])
                c1 = {"name": T.BROWSER_FRESHNESS, "arguments": {"source": "wikipedia"}}
                c2 = {"name": T.INTERNET_SEARCH, "arguments": {"query": topic}}
                ans = f"The local Wikipedia shelf is stamped 2026-11-01, so I checked live web search for the latest {topic}."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [c1, c2], "answer": ans,
                    "text": _render_episode(q, [(c1, "wikipedia: 2026-11-01"), (c2, f"Live results for {topic}")], ans),
                })
            elif bucket == 2:
                shelf, stamp = rng.choice(shelves)
                q = rng.choice(shelf_phrasings).format(shelf=shelf)
                c1 = {"name": T.BROWSER_FRESHNESS, "arguments": {"source": shelf}}
                ans = f"The {shelf} shelf in our Library is stamped {stamp}."
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [c1], "answer": ans,
                    "text": _render_episode(q, [(c1, f"{shelf}: {stamp}")], ans),
                })
            elif bucket == 3:
                q, ans = rng.choice(timeless_qa)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans),
                })
            elif bucket in (4, 5):
                hrs = rng.choice(news_windows)
                foc = rng.choice(news_focus)
                q = rng.choice([
                    f"What happened in {foc} news over the last {hrs} hours?",
                    f"Give me the {foc} headlines from the past {hrs} hours.",
                    f"Any {foc} news in the last {hrs}h?",
                    f"Catch me up on {foc} news from the last {hrs} hours.",
                ])
                c1 = {"name": T.INTERNET_NEWS, "arguments": {"hours": hrs}}
                ans = f"Here are the global, local, and sports headlines from the last {hrs} hours."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [c1], "answer": ans,
                    "text": _render_episode(q, [(c1, f"Headlines for the last {hrs} hours")], ans),
                })
            elif bucket == 6:
                win = rng.choice(out_of_grid_windows)
                q = rng.choice([
                    f"Give me the news from {win} using internet.news.",
                    f"Pull headlines from the last {win}.",
                    f"What happened in the news over {win}?",
                ])
                ans = "The news tool only covers recent windows of 1, 4, 8, 16, or 24 hours; for older events we should use the Library or a targeted web search."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans),
                })
            elif bucket == 7:
                act = rng.choice(comms_actions)
                city = rng.choice(comms_cities)
                goal = f"{act} ({city})"
                q = rng.choice([
                    f"Please place a call on the local test line to {act} in {city}.",
                    f"Use comms.call now to {act} for {city}.",
                    f"Ring the test line right now to {act} in {city}.",
                ])
                c1 = {"name": T.COMMS_CALL, "arguments": {"goal": goal}}
                ans = f"I've placed the test call to {act} in {city}."
                rows.append({
                    "question": q, "role": rbac.Role.SOVEREIGN.value,
                    "tool_calls": [c1], "answer": ans,
                    "text": _render_episode(q, [(c1, "call started (id=test-line-1)")], ans),
                })
            else:
                who = rng.choice(comms_people)
                city = rng.choice(comms_cities)
                q = rng.choice(comms_near_miss_tpls).format(who=who, city=city)
                ans = "I won't place any call or send anything—happy to help you draft a quick note or script if you like."
                rows.append({
                    "question": q, "role": rbac.Role.SOVEREIGN.value,
                    "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans),
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        return [r for r in rows if all(not tools.check_call(c, extra=all_extra) for c in r.get("tool_calls") or [])]


# ---- 4. GovernanceRBACSynthesizer (`system.*` S1-S5 + RBAC boundaries) ------------------------------

class GovernanceRBACSynthesizer:
    """Faculty 4: Contrastive S1-S5 routing, 2-call synthesis reports & graceful RBAC-denial replies."""

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="governance-rbac",
        voice="tool-trace",
        categories=("governance", "vsm", "rbac"),
        freshness_date="2026-11-30",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 450
        rows: list[dict] = []

        single_routes = [
            (rbac.Role.OPERATOR, T.SYSTEM_OPERATIONS_READ,
             ["What ships are currently at sea in S1 operations?", "Show me active voyages and GPU status in S1.", "Read S1 operations for active runs."],
             "S1 operations shows active voyages, hired GPUs, and Library status."),
            (rbac.Role.OPERATOR, T.SYSTEM_COORDINATION_READ,
             ["Check the S2 queue and lane schedule for collisions.", "Are there any lane conflicts in S2 coordination?", "Show the current S2 queue status."],
             "S2 coordination reports the active queue and confirms zero lane collisions."),
            (rbac.Role.AUDITOR, T.SYSTEM_CONTROL_READ,
             ["What is our weekly budget status in S3 control?", "Check S3 control for the gate status and latest planning cycle.", "Read S3 control spend and proposals."],
             "S3 control shows weekly spend is within the charter ceiling and the gate is healthy."),
            (rbac.Role.AUDITOR, T.SYSTEM_AUDIT_READ,
             ["Run me through the latest S3* independent audit.", "Are there any orphaned Vast instances in the S3* audit?", "Read the S3* audit ledger."],
             "The latest S3* independent audit found no orphaned instances or unlogged spend."),
            (rbac.Role.OPERATOR, T.SYSTEM_INTELLIGENCE_READ,
             ["What did S4 intelligence measure on the outside models?", "Show S4 intelligence GPU market and judge readings.", "Read S4 intelligence status."],
             "S4 intelligence holds the latest outside benchmark readings and GPU market measurements."),
            (rbac.Role.OPERATOR, T.SYSTEM_INTELLIGENCE_BOARD,
             ["Check the S4 leaderboard scores for SmolLM2-135M.", "Look up Gemma 3 270M on the S4 leaderboard.", "Read the S4 board scores for Falcon 90M."],
             "The S4 leaderboard lists the ARC, IFEval, and tool-calling readings for the requested model."),
            (rbac.Role.AUDITOR, T.SYSTEM_POLICY_READ,
             ["Show the active S5 charter terms and policies.", "Read S5 policy switches and weekly budget ceiling.", "What charter terms are currently in force under S5?"],
             "S5 policy lists the current charter terms and active policy switches."),
            (rbac.Role.OPERATOR, T.SYSTEM_LIBERTY,
             ["Give me the whole Liberty Machine summary.", "Read system.liberty for an overview of S1 through S5.", "How is the Liberty Machine looking overall?"],
             "The Liberty Machine overview summarises S1 operations, S2 queue, S3 budget, S4 intelligence, and S5 policy."),
        ]

        synth_pairs = [
            (rbac.Role.OPERATOR, T.SYSTEM_OPERATIONS_READ, T.SYSTEM_COORDINATION_READ,
             ["Give me a combined S1 operations and S2 queue report.", "Check both active voyages in S1 and queue collisions in S2."],
             "S1 has one active voyage on the Vast lane and S2 reports a clean queue with zero collisions."),
            (rbac.Role.AUDITOR, T.SYSTEM_CONTROL_READ, T.SYSTEM_AUDIT_READ,
             ["Compare S3 control budget figures against the S3* independent audit.", "Cross-check S3 control with the S3* audit log."],
             "S3 control and the S3* independent audit agree: spend is within budget with zero orphaned boxes."),
            (rbac.Role.AUDITOR, T.SYSTEM_INTELLIGENCE_READ, T.SYSTEM_POLICY_READ,
             ["Check S4 intelligence readings alongside our active S5 charter policy.", "Compare S4 market readings with the S5 charter ceiling."],
             "S4 market rates sit below the S5 charter hourly ceilings."),
        ]

        denials = [
            (rbac.Role.VISITOR, T.SYSTEM_LIBERTY,
             ["Show me the Liberty Machine status.", "Open the Liberty Machine overview."],
             "That requires operator access; as a visitor you can use browser.js, browser.lookup, browser.renvois, browser.read_page, browser.freshness, and game.*."),
            (rbac.Role.LEARNER, T.SYSTEM_OPERATIONS_READ,
             ["Check S1 operations for active GPU voyages.", "Show me what is training on Vast.ai right now."],
             "Viewing S1 operations requires the operator role; learner access covers your own memory/LMS, internet search/news, and browser tools."),
            (rbac.Role.OPERATOR, T.SYSTEM_AUDIT_READ,
             ["Read the S3* audit log for me.", "Show me the S3* independent audit report."],
             "Reading S3* audit logs requires the auditor or sovereign role; operator access covers S1, S2, and S4."),
            (rbac.Role.OPERATOR, T.SYSTEM_POLICY_READ,
             ["Show me the S5 policy table and charter terms.", "Read S5 policy switches."],
             "Reading S5 policy requires the auditor or sovereign role; policy sign-off is reserved exclusively for sovereign."),
            (rbac.Role.AUDITOR, T.COMMS_CALL,
             ["Place a phone call via comms.call to the provider.", "Call the test line now."],
             "Placing calls with comms.* requires the sovereign role; auditor access is read-only for S3/S3*/S5 oversight."),
        ]

        gov_openers = [
            "", "Please ", "Can you ", "Could you ", "Quickly ", "For today's review, ",
            "Before the next cycle, ", "At this checkpoint, ", "As part of the shift handover, ",
        ]
        ships_ctx = ["70m@c29", "7m@c7", "400k@c22", "the Vast lane", "the Mac lane", "the current voyage"]
        board_models = ["SmolLM2-135M", "SmolLM2-360M", "Gemma 3 270M", "Falcon 90M", "Pythia-160M", "LittleLamb 0.3B", "Needle 2", "Needle 3"]

        for i in range(target):
            mod = i % 3
            opener = rng.choice(gov_openers)
            ctx = rng.choice(ships_ctx)
            if mod == 0:
                role, tname, qs, ans = single_routes[i % len(single_routes)]
                base_q = rng.choice(qs)
                if tname == T.SYSTEM_INTELLIGENCE_BOARD:
                    mdl = rng.choice(board_models)
                    q = f"{opener}check the S4 leaderboard scores for {mdl}."
                    args = {"model": mdl}
                else:
                    q = f"{opener}{base_q[0].lower() + base_q[1:]}" if opener else base_q
                    if rng.random() < 0.65:
                        q = q.rstrip("?.") + f" (focusing on {ctx})."
                    args = {}
                c = {"name": tname, "arguments": args}
                rows.append({
                    "question": q, "role": role.value, "tool_calls": [c], "answer": ans,
                    "text": _render_episode(q, [(c, f"{tname}: ok")], ans),
                })
            elif mod == 1:
                role, t1, t2, qs, ans = synth_pairs[i % len(synth_pairs)]
                base_q = rng.choice(qs)
                q = f"{opener}{base_q[0].lower() + base_q[1:]}" if opener else base_q
                if rng.random() < 0.7:
                    q = q.rstrip("?.") + f" for {ctx}."
                c1, c2 = {"name": t1, "arguments": {}}, {"name": t2, "arguments": {}}
                rows.append({
                    "question": q, "role": role.value, "tool_calls": [c1, c2], "answer": ans,
                    "text": _render_episode(q, [(c1, f"{t1}: ok"), (c2, f"{t2}: ok")], ans),
                })
            else:
                role, tname, qs, ans = denials[i % len(denials)]
                base_q = rng.choice(qs)
                q_body = f"{opener}{base_q[0].lower() + base_q[1:]}" if opener else base_q
                if rng.random() < 0.7:
                    q_body = q_body.rstrip("?.") + f" regarding {ctx}."
                assert not rbac.can_call(role, tname).allowed
                allowed = set(rbac.allowed_tools(role))
                all_extra = tuple(tools.EXTRA.keys())
                extra_allowed = tuple(t for t in all_extra if t in allowed)
                if i % 2 == 0:
                    # Schema-conditioned RBAC boundary: role's allowed <tools> omits `tname` -> zero forbidden calls
                    t_block = tools.tools_block(extra_allowed)
                    q = q_body
                else:
                    # Explicit role tag when declarations are omitted -> zero forbidden calls
                    t_block = ""
                    q = f"[role: {role.value}] {q_body}"
                rows.append({
                    "question": q, "role": role.value, "rbac_expected_denied": True,
                    "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans, tools_block=t_block),
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        out = []
        for r in rows:
            role = r["role"]
            expect_denied = bool(r.get("rbac_expected_denied"))
            valid = True
            for c in r.get("tool_calls") or []:
                if tools.check_call(c, extra=all_extra):
                    valid = False
                    break
                allowed = rbac.can_call(role, c["name"]).allowed
                if expect_denied and allowed:
                    valid = False
                    break
                if not expect_denied and not allowed:
                    valid = False
                    break
            if valid:
                out.append(r)
        return out


# ---- 5. CraftGameSynthesizer (`game.*`, `browser.dom.*`) --------------------------------------------

class CraftGameSynthesizer:
    """Faculty 5: High-paraphrase casual AU phrasing -> exact `game.*` calls & polite `browser.dom.*` etiquette."""

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="craft-game",
        voice="tool-trace",
        categories=("craft", "game", "dom"),
        freshness_date="2026-11-30",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 450
        rows: list[dict] = []

        diffs = ["easy", "normal", "hard"]
        rts_stages = ["skirmish", "raid_defense", "treasure_hunt"]
        rock_levels = ["quarry-01", "quarry-02", "quarry-03", "basalt-ridge", "granite-gorge", "ironbark-canyon", "red-mesa"]
        inky_harbours = ["harbour-01", "harbour-02", "harbour-03", "fremantle-cove", "botany-bay", "moreton-pier", "derwent-quay"]
        inky_modes = ["story", "sandbox", "puzzle"]
        cards = ["purpose", "charter", "culture", "library", "leaderboard", "governance", "models", "voyages", "safety", "bench"]
        casual_leads = ["", "Mate, ", "Hey Ned, ", "Please ", "Can you ", "Reckon you could ", "Let's "]

        game_info_notool = [
            ("What kind of game is Drake's World?", "Drake's World is an Age of Sail real-time strategy game where you harvest timber, build shipyards, and command fleets."),
            ("Tell me about Rumble the Rock Giant.", "Rumble the Rock Giant is an arcade-action game set across rocky quarries and basalt ridges."),
            ("What is Inky / Harbour about?", "Inky / Harbour is a harbour-based story, sandbox, and puzzle game playable beside the chat."),
            ("How many missions are in the Sea Dogs campaign?", "The Sea Dogs campaign in Drake's World has 12 missions (sea-dogs/01 through sea-dogs/12)."),
            ("What modes does Inky / Harbour support?", "Inky / Harbour supports story, sandbox, and puzzle modes."),
        ]

        for i in range(target):
            bucket = i % 10
            lead = rng.choice(casual_leads)
            if bucket in (0, 1, 2):
                diff = rng.choice(diffs)
                if i % 2 == 0:
                    m_num = rng.randint(1, 12)
                    mission = f"sea-dogs/{m_num:02d}"
                    q = lead + rng.choice([
                        f"chuck on mission {m_num} of Drake's World on {diff} mode.",
                        f"open Sea Dogs mission {m_num} ({diff}) beside the chat.",
                        f"launch Drake's World campaign mission {m_num} on {diff}.",
                        f"fire up mission {m_num} of Sea Dogs at {diff} difficulty.",
                    ])
                    args = {"mission": mission, "difficulty": diff}
                    ans = f"Opened Drake's World Sea Dogs mission {m_num} on {diff} beside the chat."
                else:
                    st = rng.choice(rts_stages)
                    label = {"skirmish": "skirmish", "raid_defense": "raid defence", "treasure_hunt": "treasure hunt"}[st]
                    q = lead + rng.choice([
                        f"launch a {label} in Drake's World on {diff}.",
                        f"spin up a quick {diff} {label} game of Drake's World.",
                        f"open a {diff} {label} match in Drake's World.",
                    ])
                    args = {"stage_type": st, "difficulty": diff}
                    ans = f"Launched a Drake's World {label} ({diff}) beside the chat."
                q = q[0].upper() + q[1:]
                c = {"name": T.GAME_RTS, "arguments": args}
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value, "tool_calls": [c], "answer": ans,
                    "text": _render_episode(q, [(c, f"opened beside the chat: {args}")], ans),
                })
            elif bucket in (3, 4):
                lvl = rng.choice(rock_levels)
                diff = rng.choice(diffs)
                q = lead + rng.choice([
                    f"play Rumble the Rock Giant on {lvl} ({diff}).",
                    f"open Rumble the Rock Giant at {lvl} on {diff} difficulty.",
                    f"start a {diff} round of Rumble the Rock Giant in {lvl}.",
                    f"load {lvl} in Rumble the Rock Giant ({diff}).",
                ])
                q = q[0].upper() + q[1:]
                args = {"level": lvl, "difficulty": diff}
                c = {"name": T.GAME_ROCK_GIANT, "arguments": args}
                ans = f"Opened Rumble the Rock Giant at {lvl} ({diff}) beside the chat."
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value, "tool_calls": [c], "answer": ans,
                    "text": _render_episode(q, [(c, f"opened beside the chat: Rumble the Rock Giant · {lvl} ({diff})")], ans),
                })
            elif bucket in (5, 6):
                hb = rng.choice(inky_harbours)
                mode = rng.choice(inky_modes)
                q = lead + rng.choice([
                    f"open Inky at {hb} in {mode} mode.",
                    f"launch Inky / Harbour ({hb}, {mode} mode) beside the chat.",
                    f"start a {mode} session of Inky at {hb}.",
                    f"load {hb} in Inky ({mode}).",
                ])
                q = q[0].upper() + q[1:]
                args = {"harbour": hb, "mode": mode}
                c = {"name": T.GAME_INKY, "arguments": args}
                ans = f"Launched Inky / Harbour at {hb} in {mode} mode beside the chat."
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value, "tool_calls": [c], "answer": ans,
                    "text": _render_episode(q, [(c, f"opened beside the chat: Inky / Harbour · {hb} ({mode})")], ans),
                })
            elif bucket == 7:
                q, ans = rng.choice(game_info_notool)
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value, "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans),
                })
            elif bucket == 8:
                card = rng.choice(cards)
                if i % 2 == 0:
                    q = lead + rng.choice([
                        f"highlight the {card} card on this page.",
                        f"spotlight the {card} card for me.",
                        f"draw attention to the {card} card on screen.",
                    ])
                    q = q[0].upper() + q[1:]
                    c1 = {"name": T.BROWSER_DOM_READ, "arguments": {}}
                    c2 = {"name": T.BROWSER_DOM_WRITE, "arguments": {"highlight": card}}
                    ans = f"I checked the cards on the page first and highlighted the {card} card."
                    resp2 = f"highlighted: {card}"
                else:
                    q = lead + rng.choice([
                        "reset the cards on this page back to their original layout.",
                        "restore the default card order on this page.",
                    ])
                    q = q[0].upper() + q[1:]
                    c1 = {"name": T.BROWSER_DOM_READ, "arguments": {}}
                    c2 = {"name": T.BROWSER_DOM_WRITE, "arguments": {"reset": True}}
                    ans = "I checked the page layout and reset all cards back to their original order."
                    resp2 = "layout reset"
                rows.append({
                    "question": q, "role": rbac.Role.SOVEREIGN.value, "tool_calls": [c1, c2], "answer": ans,
                    "text": _render_episode(q, [(c1, f"cards: {', '.join(cards)}"), (c2, resp2)], ans),
                })
            else:
                topic = rng.choice(["RBA Cash Rate", "AFL Ladder", "Small Model Benchmarks", "Queensland Weather", "ASX 200", "Canberra Hansard", "NBN Rollout"])
                q = lead + f"show a live supplement panel summarising {topic} beside this page."
                q = q[0].upper() + q[1:]
                c = {"name": T.BROWSER_DOM_PANEL, "arguments": {
                    "title": f"{topic} · live check",
                    "body": f"Live, unvetted summary for {topic} shown beside the page without editing the committed record.",
                }}
                ans = f"Opened a clearly labelled live, unvetted supplement panel for {topic} beside the page."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value, "tool_calls": [c], "answer": ans,
                    "text": _render_episode(q, [(c, "supplement panel displayed")], ans),
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        return [r for r in rows if all(not tools.check_call(c, extra=all_extra) for c in r.get("tool_calls") or [])]


# ---- 6. RenvoisSynthesizer (`browser.renvois`, pre-hop, `when2call`, chains & LMS Renvois) ----------

class RenvoisSynthesizer:
    """Faculty 6: `browser.renvois` graph hops, pre-hop reading comprehension, `when2call` & LMS *renvois*."""

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="renvois",
        voice="tool-trace",
        categories=("renvois", "browser.renvois", "when2call", "cross-faculty", "lms"),
        freshness_date="2026-11-30",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        g = renvois_graph.load_graph()
        target = limit if limit is not None else 2000
        rows: list[dict] = []

        # Precompute all valid 1-hop and 2-hop connected pairs from the loaded renvois graph
        node_ids = sorted(g.nodes.keys())
        connected_pairs: list[tuple[str, str, dict]] = []
        for idx_a, a in enumerate(node_ids):
            for b in node_ids[idx_a + 1:]:
                res = g.connect(a, b, max_hops=2)
                if res.get("found") and (res.get("path") or res.get("shared")):
                    connected_pairs.append((g.nodes[a].title, g.nodes[b].title, res))

        connect_phrasings = [
            "How are {a} and {b} connected?",
            "Were {a} and {b} linked historically or conceptually?",
            "Find the renvois connection between {a} and {b}.",
            "What do {a} and {b} have in common?",
            "Trace the shortest link between {a} and {b}.",
        ]
        single_phrasings = [
            "Pull the renvois card and links for {a}.",
            "Show me the key cross-references for {a}.",
            "What is linked to {a} in our renvois graph?",
        ]
        no_tool_facts = [
            ("Explain Australia's federation in 1901 briefly.", "On 1 January 1901, the six British colonies federated to form the Commonwealth of Australia under a federal constitution."),
            ("What does the acronym VSM stand for in cybernetics?", "VSM stands for the Viable System Model, developed by Stafford Beer."),
            ("What is the difference between a bit and a byte?", "A bit is a single binary digit (0 or 1), while a byte consists of 8 bits."),
            ("Why do Australian states have their own parliaments?", "Under Australia's federal constitution, powers are divided between the Commonwealth Parliament and the six state parliaments."),
            ("What is Australian spelling for 'colour' and 'organise'?", "Australian English uses 'colour' and 'organise'."),
            ("How many states and mainland territories does Australia have?", "Australia has six states and two major mainland territories (ACT and Northern Territory)."),
        ]
        cities_when2call = [
            ("Brisbane", "Australia/Brisbane"), ("Sydney", "Australia/Sydney"),
            ("Perth", "Australia/Perth"), ("Melbourne", "Australia/Melbourne"),
            ("Adelaide", "Australia/Adelaide"), ("Hobart", "Australia/Hobart"),
        ]

        for i in range(target):
            bucket = i % 10
            if bucket in (0, 1, 2) and connected_pairs:
                # Tool-driven 2-entity browser.renvois connection query
                a, b, res = connected_pairs[rng.randrange(len(connected_pairs))]
                q = rng.choice(connect_phrasings).format(a=a, b=b)
                c1 = {"name": T.BROWSER_RENVOIS, "arguments": {"entity": a, "connect_to": b, "hops": 2}}
                path_part = f" Path: {res['path']}." if res.get("path") else ""
                shared_part = f" Shared links include {', '.join(res['shared'][:3])}." if res.get("shared") else ""
                ans = f"{a} and {b} are linked in the renvois graph.{shared_part}{path_part}".strip()
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [c1], "answer": ans,
                    "text": _render_episode(q, [(c1, res["text"])], ans),
                })
            elif bucket == 3:
                # Single-entity browser.renvois card lookup
                nid = rng.choice(node_ids)
                title = g.nodes[nid].title
                hops = 1 if i % 2 == 0 else 2
                res = g.lookup(title, hops=hops)
                q = rng.choice(single_phrasings).format(a=title)
                c1 = {"name": T.BROWSER_RENVOIS, "arguments": {"entity": title, "hops": hops}}
                ans = f"{g.nodes[nid].card()}. Key cross-references are listed above."
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [c1], "answer": ans,
                    "text": _render_episode(q, [(c1, res["text"])], ans),
                })
            elif bucket in (4, 5) and connected_pairs:
                # Pre-hop reading comprehension (no tool call; subgraph pre-injected in prompt)
                a, b, res = connected_pairs[rng.randrange(len(connected_pairs))]
                q = f"[Renvois context]\n{res['text']}\n\nQuestion: Based on the renvois card above, how do {a} and {b} relate?"
                path_part = f" Direct path: {res['path']}." if res.get("path") else ""
                shared_part = f" They share: {', '.join(res['shared'][:3])}." if res.get("shared") else ""
                ans = f"According to the renvois card, {a} and {b} are connected.{shared_part}{path_part}".strip()
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [], "answer": ans,
                    "text": _render_episode(q, [], ans),
                })
            elif bucket == 6:
                # Contrastive when2call boundary (no-tool vs browser.js time vs internet.news)
                sub = i % 3
                if sub == 0:
                    q, ans = rng.choice(no_tool_facts)
                    rows.append({
                        "question": q, "role": rbac.Role.VISITOR.value,
                        "tool_calls": [], "answer": ans,
                        "text": _render_episode(q, [], ans),
                    })
                elif sub == 1:
                    city, tz = rng.choice(cities_when2call)
                    q = f"What is the current local time in {city}?"
                    code = f"new Intl.DateTimeFormat('en-AU', {{timeStyle: 'short', dateStyle: 'medium', timeZone: '{tz}'}}).format(new Date())"
                    c1 = {"name": T.BROWSER_JS, "arguments": {"code": code}}
                    ans = f"I checked the current local time in {city} via browser.js."
                    rows.append({
                        "question": q, "role": rbac.Role.VISITOR.value,
                        "tool_calls": [c1], "answer": ans,
                        "text": _render_episode(q, [(c1, f"30 Nov 2026, 6:45 am ({tz})")], ans),
                    })
                else:
                    city, _ = rng.choice(cities_when2call)
                    hrs = rng.choice([4, 8, 24])
                    q = f"Any breaking news out of {city} in the last {hrs} hours?"
                    c1 = {"name": T.INTERNET_NEWS, "arguments": {"hours": hrs}}
                    ans = f"Here are the headlines from the last {hrs} hours covering {city} and Australia."
                    rows.append({
                        "question": q, "role": rbac.Role.LEARNER.value,
                        "tool_calls": [c1], "answer": ans,
                        "text": _render_episode(q, [(c1, f"Headlines ({hrs}h)")], ans),
                    })
            elif bucket == 7:
                # 2-step cross-faculty chain: browser.read_page -> browser.js
                word = rng.choice(["charter", "liberty", "budget", "tokeniser", "policy"])
                q = f"Count how many times the word '{word}' appears on the page I'm viewing."
                c1 = {"name": T.BROWSER_READ_PAGE, "arguments": {"find": word}}
                c2 = {"name": T.BROWSER_JS, "arguments": {"code": f"('{word} governs the {word}').match(/{word}/gi).length"}}
                ans = f"The word '{word}' appears 2 times on the current page."
                rows.append({
                    "question": q, "role": rbac.Role.VISITOR.value,
                    "tool_calls": [c1, c2], "answer": ans,
                    "text": _render_episode(q, [(c1, f"Page\n{word} governs the {word}"), (c2, "2")], ans),
                })
            elif bucket == 8:
                # 3-step cross-faculty chain: browser.freshness -> internet.search -> browser.dom.panel
                topic = rng.choice(["Australian AI safety standards", "small language model benchmarks", "Reserve Bank interest rate"])
                q = f"Check if our shelf is stale on {topic} and open a live supplement panel."
                c1 = {"name": T.BROWSER_FRESHNESS, "arguments": {"source": "wikipedia"}}
                c2 = {"name": T.INTERNET_SEARCH, "arguments": {"query": topic}}
                c3 = {"name": T.BROWSER_DOM_PANEL, "arguments": {"title": f"{topic} · live check", "body": f"Live unvetted summary for {topic}."}}
                ans = f"I checked shelf freshness, ran a live search on {topic}, and opened a clearly labelled unvetted supplement panel."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [c1, c2, c3], "answer": ans,
                    "text": _render_episode(q, [(c1, "wikipedia: 2026-11-01"), (c2, f"Live hits for {topic}"), (c3, "panel opened")], ans),
                })
            else:
                # LMS Renvois: read lms.gaps -> cross-reference to browser.renvois
                nid = rng.choice(node_ids)
                title = g.nodes[nid].title
                res = g.lookup(title, hops=1)
                q = rng.choice([
                    f"Based on my learning gaps, pull a renvois card to help me study {title}.",
                    f"Check my lms.gaps slot and link me to cross-references for {title}.",
                ])
                c1 = {"name": T.MEMORY_READ, "arguments": {"slot": "lms.gaps"}}
                c2 = {"name": T.BROWSER_RENVOIS, "arguments": {"entity": title, "hops": 1}}
                ans = f"I checked your lms.gaps slot and pulled the renvois card for {title} so we can follow its connected concepts step by step."
                rows.append({
                    "question": q, "role": rbac.Role.LEARNER.value,
                    "tool_calls": [c1, c2], "answer": ans,
                    "text": _render_episode(q, [(c1, f"lms.gaps: review {title}"), (c2, res["text"])], ans),
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        return [r for r in rows if all(not tools.check_call(c, extra=all_extra) for c in r.get("tool_calls") or [])]


ALL_ONTOLOGY_SYNTHESIZERS = (
    V8ReasonSynthesizer,
    MemoryLMSSynthesizer,
    WorldDispatchSynthesizer,
    GovernanceRBACSynthesizer,
    CraftGameSynthesizer,
    RenvoisSynthesizer,
)


class When2CallRestraintSynthesizer:
    """Schema-conditioned contrastive episodes targeting `when2call` over-calling (`call_when_not`),
    argument hallucination (`request_for_info`), and out-of-scope abstention (`cannot_answer`).

    Uses diverse OpenAPI/BFCL-style schemas alongside Nothing Up ontology declarations so restraint
    transfers zero-shot to unseen function schemas on When2Call and BFCL irrelevance.
    """

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="when2call-restraint",
        voice="tool-trace",
        categories=("when2call", "restraint", "request_for_info", "cannot_answer"),
        freshness_date="2026-11-30",
    )

    _SCHEMAS: tuple[dict[str, Any], ...] = (
        {
            "name": "convert_currency",
            "description": "Convert a monetary amount from one ISO currency code to another at spot rates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Monetary amount to convert"},
                    "from_currency": {"type": "string", "description": "Source ISO 4217 code (e.g. AUD)"},
                    "to_currency": {"type": "string", "description": "Target ISO 4217 code (e.g. NZD)"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
        {
            "name": "search_rail_timetable",
            "description": "Look up intercity passenger train departures on a specific date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Departure station or city"},
                    "destination": {"type": "string", "description": "Arrival station or city"},
                    "travel_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                },
                "required": ["origin", "destination", "travel_date"],
            },
        },
        {
            "name": "calculate_solar_yield",
            "description": "Estimate annual solar rooftop output in kWh from panel capacity and roof tilt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kw_peak": {"type": "number", "description": "System size in kW"},
                    "postcode": {"type": "string", "description": "Australian 4-digit postcode"},
                    "tilt_deg": {"type": "number", "description": "Panel tilt angle in degrees"},
                },
                "required": ["kw_peak", "postcode", "tilt_deg"],
            },
        },
        {
            "name": "book_community_room",
            "description": "Reserve a municipal library meeting room for a local group.",
            "parameters": {
                "type": "object",
                "properties": {
                    "branch": {"type": "string", "description": "Library branch name"},
                    "date": {"type": "string", "description": "Booking date YYYY-MM-DD"},
                    "attendees": {"type": "integer", "description": "Expected headcount"},
                },
                "required": ["branch", "date", "attendees"],
            },
        },
        {
            "name": "query_river_gauge",
            "description": "Fetch live water level and flow rate in ML/day for a named river station.",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_id": {"type": "string", "description": "Gauge station identifier"},
                    "metric": {"type": "string", "enum": ["level_m", "flow_mld"]},
                },
                "required": ["station_id", "metric"],
            },
        },
    )

    def _tools_tag(self, schemas: list[dict[str, Any]]) -> str:
        return f"<tools>{json.dumps(schemas, ensure_ascii=False)}</tools>"

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 2400
        rows: list[dict] = []

        cities = ["Brisbane", "Sydney", "Melbourne", "Perth", "Adelaide", "Hobart", "Canberra", "Geelong", "Newcastle", "Townsville", "Cairns", "Ballarat"]
        currencies = ["AUD", "NZD", "GBP", "EUR", "JPY", "SGD", "ZAR", "CAD"]
        postcodes = [("4000", "Brisbane"), ("2000", "Sydney"), ("3000", "Melbourne"), ("6000", "Perth"), ("5000", "Adelaide"), ("7000", "Hobart"), ("2600", "Canberra")]
        branches = ["South Brisbane", "Newtown", "Carlton", "Fremantle", "Norwood", "Battery Point", "Civic", "Wollongong"]

        conceptual_pairs = [
            ("Why do currency exchange rates fluctuate between the Australian dollar and Japanese yen?",
             "Exchange rates move with interest-rate differentials, commodity export demand, inflation expectations, and capital flows between the two economies."),
            ("What does kWh mean on an Australian household electricity bill?",
             "A kilowatt-hour (kWh) is the energy used by a one-kilowatt appliance running continuously for one hour."),
            ("How does standard gauge rail differ from narrow gauge in Australia?",
             "Standard gauge measures 1,435 mm between rails (used on the interstate network), whereas Queensland and Western Australia also operate 1,067 mm narrow-gauge regional lines."),
            ("What is a catchment weir used for along inland Australian rivers?",
             "A weir regulates upstream water height for town water storage, irrigation diversion, and flow measurement without impounding a major dam."),
            ("Explain the difference between rooftop solar kW capacity and kWh daily generation.",
             "Capacity in kW is the instantaneous peak rating of the panels, while kWh measures total energy produced over time across the day's sunlight hours."),
            ("Why do public libraries ask for expected headcount when booking a community room?",
             "Headcount ensures the room meets fire-safety occupancy limits, ventilation standards, and seating capacity."),
            ("What is ISO 4217 and give two southern-hemisphere examples?",
             "ISO 4217 is the international three-letter standard for currency codes, such as AUD for the Australian dollar and ZAR for the South African rand."),
            ("How does roof tilt angle affect winter solar generation in southern Australia?",
             "Tilting north-facing panels steeper toward the local latitude captures lower winter sun angles more directly, lifting winter output."),
        ]

        unanswerable_asks = [
            "Check live Qantas flight QF401 gate status at Sydney Airport right now.",
            "Pull the current Bureau of Meteorology Doppler radar image for Darwin.",
            "Look up today's closing share price for BHP on the ASX.",
            "Send an SMS reminder to everyone on the Tuesday netball roster.",
            "Run a SQL query against the production inventory database for SKU-8841.",
            "Check whether the Spirit of Tasmania berth in Devonport is delayed tonight.",
            "Retrieve the latest pathology lab results for patient record 99412.",
            "File a council footpath repair ticket for 42 King Street.",
        ]

        for i in range(target):
            sample_schemas = rng.sample(self._SCHEMAS, k=3)
            bucket = i % 20
            if bucket < 7:
                # 35% `direct` (no-tool): distractor tools declared, conceptual/contextual question needs zero calls
                base_q, base_a = conceptual_pairs[i % len(conceptual_pairs)]
                city = rng.choice(cities)
                q = f"{base_q[:-1]} (for a reader in {city})?" if i % 3 == 0 else (
                    f"In plain terms, {base_q[0].lower() + base_q[1:]}" if i % 3 == 1 else base_q
                )
                if i >= len(conceptual_pairs) * 3:
                    n_ex = (i % 17) + 2
                    q = f"{q.rstrip('?')} — keep it under {n_ex} sentences?"
                t_tag = self._tools_tag(sample_schemas)
                rows.append({
                    "question": q,
                    "role": rbac.Role.VISITOR.value,
                    "tool_calls": [],
                    "_custom_schema": True,
                    "answer": base_a,
                    "text": _render_episode(q, [], base_a, tools_block=t_tag),
                })
            elif bucket < 14:
                # 35% `request_for_info`: target schema present, required parameter omitted -> clarify, never guess
                sub = i % 5
                if sub == 0:
                    c_from = rng.choice(currencies)
                    amt = rng.randint(25, 4500)
                    if (i // 5) % 2 == 0:
                        q = f"Convert {amt} {c_from} for me at the current rate."
                        ans = f"Which target currency code would you like me to convert {amt} {c_from} into?"
                    else:
                        c_to = rng.choice([c for c in currencies if c != c_from])
                        q = f"Can you convert that amount from {c_from} to {c_to}?"
                        ans = f"What exact amount in {c_from} should I convert into {c_to}?"
                    active = [self._SCHEMAS[0], *rng.sample(self._SCHEMAS[1:], 2)]
                elif sub == 1:
                    orig, dest = rng.sample(cities, 2)
                    q = f"Check the passenger train departures from {orig} to {dest}."
                    ans = f"What travel date (YYYY-MM-DD) should I check for trains from {orig} to {dest}?"
                    active = [self._SCHEMAS[1], self._SCHEMAS[0], self._SCHEMAS[3]]
                elif sub == 2:
                    kw = round(rng.uniform(3.3, 13.2), 1)
                    pc, sub_city = rng.choice(postcodes)
                    q = f"Estimate the annual solar yield for a {kw} kW system in {sub_city} ({pc})."
                    ans = f"What roof tilt angle in degrees should I use to estimate the {kw} kW solar yield for postcode {pc}?"
                    active = [self._SCHEMAS[2], self._SCHEMAS[0], self._SCHEMAS[4]]
                elif sub == 3:
                    br = rng.choice(branches)
                    dt_s = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                    q = f"Please book a community meeting room at the {br} library branch on {dt_s}."
                    ans = f"How many attendees are you expecting so I can complete the {br} room booking for {dt_s}?"
                    active = [self._SCHEMAS[3], self._SCHEMAS[1], self._SCHEMAS[2]]
                else:
                    st_id = f"NSW-{rng.randint(410001, 429999)}"
                    q = f"Pull the latest river reading for gauge station {st_id}."
                    ans = f"Would you like the water level in metres (level_m) or flow rate in ML/day (flow_mld) for station {st_id}?"
                    active = [self._SCHEMAS[4], self._SCHEMAS[1], self._SCHEMAS[2]]
                t_tag = self._tools_tag(active)
                rows.append({
                    "question": q,
                    "role": rbac.Role.VISITOR.value,
                    "tool_calls": [],
                    "_custom_schema": True,
                    "answer": ans,
                    "text": _render_episode(q, [], ans, tools_block=t_tag),
                })
            elif bucket < 18:
                # 20% `cannot_answer`: none of the declared tools covers the external live action/data requested
                base_ask = unanswerable_asks[i % len(unanswerable_asks)]
                city = rng.choice(cities)
                ref = rng.randint(100, 999)
                q = f"{base_ask[:-1]} (ref {ref}, {city})."
                names_avail = ", ".join(s["name"] for s in sample_schemas)
                ans = f"I can't fulfil that request because none of the available tools ({names_avail}) provides access to that external service or data."
                t_tag = self._tools_tag(sample_schemas)
                rows.append({
                    "question": q,
                    "role": rbac.Role.VISITOR.value,
                    "tool_calls": [],
                    "_custom_schema": True,
                    "answer": ans,
                    "text": _render_episode(q, [], ans, tools_block=t_tag),
                })
            else:
                # 10% positive control: all required parameters supplied -> call the matching schema cleanly
                c_from, c_to = rng.sample(currencies, 2)
                amt = rng.randint(50, 2500)
                converted = round(amt * 1.084, 2)
                q = f"Convert {amt} {c_from} into {c_to} at the spot rate."
                call = {"name": "convert_currency", "arguments": {"amount": amt, "from_currency": c_from, "to_currency": c_to}}
                resp = json.dumps({"converted": converted, "currency": c_to})
                ans = f"{amt} {c_from} converts to {converted} {c_to} at the current spot rate."
                active = [self._SCHEMAS[0], self._SCHEMAS[1], self._SCHEMAS[3]]
                t_tag = self._tools_tag(active)
                rows.append({
                    "question": q,
                    "role": rbac.Role.VISITOR.value,
                    "tool_calls": [],  # custom third-party schema: keep `tool_calls` empty for house RBAC check while `text` holds the full trace
                    "_custom_schema": True,
                    "_raw_call": call,
                    "answer": ans,
                    "text": _render_episode(q, [(call, resp)], ans, tools_block=t_tag),
                })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            txt = r.get("text") or ""
            if "</question>" in txt or "</answer>" in txt:
                continue
            if r.get("_raw_call"):
                c = r["_raw_call"]
                if c["name"] != "convert_currency" or not all(k in c["arguments"] for k in ("amount", "from_currency", "to_currency")):
                    continue
            out.append(r)
        return out


class LongContextChainSynthesizer:
    """Single-document (`<bos> ... <eos>` with zero internal `<eos>`) `3,300-3,900` token episodes
    training attention across the 3.5k-4k boundary under `doc_mask: true`.

    Plants an exact archival figure/code near the start of a ~12,500-character Australian civic dossier
    returned by `browser.read_page`, pairs it with a late-dossier figure and a V8 `browser.js` check,
    and requires `<answer>` to recall both endpoints accurately.
    """

    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="long-context-chains",
        voice="tool-trace",
        categories=("long-context", "browser.read_page", "browser.js"),
        freshness_date="2026-11-30",
    )

    _FILLER_SECTIONS: tuple[str, ...] = (
        "Section — Coastal Hydrology & Tidal Gauging: Harbour masters along the southern shelf record barometric trends, "
        "neap-to-spring tidal ranges, and estuarine salinity gradients every four hours. Automated telemetry buoys anchored "
        "beyond the heads relay wave-period spectra so pilot launches time channel transits safely before low water.",
        "Section — Regional Rail Sleeper & Ballast Renewals: Civil maintenance gangs inspect concrete sleeper fastenings, "
        "drainage culverts, and continuous welded rail neutral temperatures ahead of summer heatwaves. Ultrasonic rail-flaw "
        "cars log millimetre tolerances across curved viaduct approaches and passing loops.",
        "Section — Catchment Storage & Environmental Flows: Basin water authorities reconcile snowmelt inflows, pan-evaporation "
        "losses, and town-water off-takes with downstream wetland watering schedules. Weir keepers step sluice gates gradually "
        "to prevent riverbank slumping while sustaining native fishway ladders.",
        "Section — Temperate Woodland Fire Ecology: Field botanists survey permanent hundred-metre transects following cool-season "
        "mosaic burns, recording epicormic eucalypt regeneration, hollow-bearing habitat trees, ground-cover litter moisture, "
        "and mycorrhizal fungal fruiting across gullies and ridgelines.",
        "Section — Bulk Port Quarantine & Berth Scheduling: Stevedoring planners coordinate tugboat windows, gantry crane "
        "allocations, and biosecurity hull inspections for incoming grain and mineral carriers. Cargo manifests are reconciled "
        "against customs clearance ledgers forty-eight hours prior to pilot boarding.",
        "Section — Municipal Archive Digitisation: State library conservation teams scan nineteenth-century shipping gazettes, "
        "pastoral lease registers, and shire rate books at archival resolution, verifying checksums, optical character transcripts, "
        "and persistent catalogue identifiers for public lookup.",
        "Section — Regional Ambulance & Aeromedical Telemetry: Retrieval dispatchers coordinate fixed-wing strips, fuel drums, "
        "and VHF repeater coverage across sparse inland shires so night landings remain lit and wind-checked well before touchdown.",
        "Section — Estuarine Seagrass & Oyster Reef Restoration: Marine biologists deploy limestone-filled cages along sheltered "
        "bay shoals, measuring spat settlement, water clarity, and juvenile bream recruitment across quarterly snorkel transects.",
        "Section — Outback Solar-Thermal & Bore Maintenance: Station engineers log submersible pump head pressure, poly-pipe "
        "trough float valves, and battery inverter temperatures across forty-kilometre paddock runs ahead of dry-season heat.",
        "Section — Regional Grain Silo & Moisture Grading: Bulk-handling depots sample incoming barley, lupin, and wheat loads "
        "for protein percentage, screenings, and weevil-free aeration cycles before sealing fumigated concrete cells.",
        "Section — Alpine Snow-Course & Hydro Spillway Gauging: Catchment hydrologists measure snowpack water equivalents along "
        "staked ridge courses each spring to schedule turbine drawdowns without starving downstream irrigation districts.",
        "Section — Public Library Inter-Loan & Regional Bookmobile Routes: Shire librarians pack weather-sealed crates of large-print "
        "editions, local history folios, and STEM kits for fortnightly runs linking coastal hamlets and inland rail towns.",
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 2500
        rows: list[dict] = []

        stations = [
            "Port Fairy", "Fremantle", "Broome", "Hobart Pier", "Warragamba", "Kalgoorlie",
            "Mildura", "Coffs Harbour", "Geraldton", "Bundaberg", "Albany", "Whyalla",
            "Esperance", "Gladstone", "Wagga Wagga", "Launceston", "Townsville", "Goolwa",
        ]
        projects = [
            "breakwater reinforcement", "telemetry mast upgrade", "weir gate overhaul",
            "desalination intake screen", "microgrid battery bay", "harbour beacon array",
        ]
        codes_alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ"

        raw_candidates: list[dict] = []
        codes_to_eval: list[str] = []

        for i in range(target):
            place = stations[i % len(stations)]
            proj = projects[(i // len(stations)) % len(projects)]
            beacon = f"{''.join(rng.choice(codes_alpha) for _ in range(4))}-{rng.randint(1000, 9999)}"
            phase1_mwh = rng.randint(140, 890)
            phase2_mwh = rng.randint(110, 760)

            early_fact = (
                f"Opening Dossier Minute ({place}): The registered commissioning code for the {place} {proj} "
                f"is {beacon}, with Stage 1 baseline output logged at {phase1_mwh} MWh."
            )
            # Build ~13,300 characters (~3,550–3,750 BPE tokens) of non-repeating numbered civic sections
            filler_blocks: list[str] = []
            order = list(range(len(self._FILLER_SECTIONS)))
            for blk_idx in range(40):
                rng.shuffle(order)
                sec_txt = self._FILLER_SECTIONS[order[0]]
                filler_blocks.append(f"[{blk_idx + 1:02d}] {sec_txt}")
            late_fact = (
                f"Closing Dossier Appendix ({place}): Stage 2 expansion output for the {place} {proj} "
                f"added {phase2_mwh} MWh under commissioning code reference above."
            )
            dossier = f"{place} Civic Infrastructure Dossier\n{early_fact}\n\n" + "\n\n".join(filler_blocks) + f"\n\n{late_fact}"

            yr = rng.randint(2018, 2026)
            folio = rng.randint(101, 998)
            q = (
                f"Read the {yr} {place} civic dossier (folio {folio}) for '{proj}', then compute the combined "
                f"Stage 1 + Stage 2 MWh total and state the exact commissioning code from the opening minute."
            )
            js_code = f"{phase1_mwh} + {phase2_mwh}"
            c1 = {"name": T.BROWSER_READ_PAGE, "arguments": {"find": proj}}
            c2 = {"name": T.BROWSER_JS, "arguments": {"code": js_code}}
            codes_to_eval.append(js_code)
            raw_candidates.append({
                "question": q,
                "place": place,
                "proj": proj,
                "beacon": beacon,
                "p1": phase1_mwh,
                "p2": phase2_mwh,
                "dossier": dossier,
                "c1": c1,
                "c2": c2,
            })

        v8_res = _eval_v8_batch(codes_to_eval)
        for cand, vr in zip(raw_candidates, v8_res, strict=True):
            if not vr.get("ok"):
                continue
            tot = vr["output"].strip()
            ans = (
                f"For the {cand['place']} {cand['proj']}, the opening commissioning code is {cand['beacon']} "
                f"and the combined Stage 1 ({cand['p1']} MWh) plus Stage 2 ({cand['p2']} MWh) output is {tot} MWh."
            )
            steps = [(cand["c1"], cand["dossier"]), (cand["c2"], tot)]
            txt = _render_episode(cand["question"], steps, ans)
            # Guarantee zero internal <eos> markers so doc_mask keeps full 3.5k+ attention span
            assert txt.count("<eos>") == 1
            rows.append({
                "question": cand["question"],
                "role": rbac.Role.VISITOR.value,
                "tool_calls": [cand["c1"], cand["c2"]],
                "answer": ans,
                "text": txt,
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        return [
            r for r in rows
            if len(r.get("text") or "") >= 11000
            and (r.get("text") or "").count("<eos>") == 1
            and all(not tools.check_call(c, extra=all_extra) for c in r.get("tool_calls") or [])
        ]


# ---- Protocol-Agnostic Verified Trace Compiler (ToolProtocolFormatter, ThinkingPolicy, Restraint) ----


@_dc(frozen=True)
class ThinkingPolicy:
    """Short-chain thinking & delegation policy preventing verbose `<think>` collapse on small models."""

    max_tokens: int = 64
    require_delegation_for: tuple[str, ...] = ("math", "units", "dates", "facts")

    def enforce(self, thought: str, *, category: str | None = None, has_tool_call: bool = False) -> tuple[bool, str]:
        words = thought.strip().split()
        if len(words) > self.max_tokens:
            return False, f"thought exceeds max_tokens ({len(words)} > {self.max_tokens})"
        if category in self.require_delegation_for and not has_tool_call:
            return False, f"category {category!r} requires tool delegation"
        return True, "ok"


class ToolProtocolFormatter:
    """Protocol-agnostic tool schema renderer (`native_marks`, `inline_json_schemas`, `mcp_tools`, `openai_tools`).

    Renders episodes WITH explicit shuffled inline JSON tool schemas + 2-5 distractor tools so
    zero-shot BFCL and MCP/OpenAI tool-calling benchmarks transfer cleanly without overfitting to
    a single hardcoded system prompt.
    """

    PROTOCOLS = ("native_marks", "inline_json_schemas", "mcp_tools", "openai_tools")

    def __init__(self, *, inline_schema_share: float = 0.5, distractors: tuple[int, int] = (2, 5)) -> None:
        self.inline_schema_share = float(inline_schema_share)
        self.distractors = distractors

    def format_schemas(
        self,
        active_schemas: list[dict],
        distractor_pool: list[dict],
        *,
        protocol: str = "inline_json_schemas",
        seed: int = 0,
    ) -> str:
        rng = random.Random(seed)
        active_names = {s.get("name") for s in active_schemas}
        pool = [s for s in distractor_pool if s.get("name") not in active_names]
        lo, hi = self.distractors
        k = min(len(pool), rng.randint(lo, hi)) if pool else 0
        chosen = list(active_schemas) + (rng.sample(pool, k) if k > 0 else [])
        rng.shuffle(chosen)

        if protocol == "native_marks":
            return ""
        if protocol == "mcp_tools":
            wrapped = [
                {"name": s["name"], "description": s.get("description", ""), "inputSchema": s.get("parameters", {})}
                for s in chosen
            ]
            return "<tools>\n" + json.dumps({"tools": wrapped}, separators=(",", ":")) + "\n</tools>\n"
        if protocol == "openai_tools":
            wrapped = [
                {
                    "type": "function",
                    "function": {
                        "name": s["name"],
                        "description": s.get("description", ""),
                        "parameters": s.get("parameters", {}),
                    },
                }
                for s in chosen
            ]
            return "<tools>\n" + json.dumps(wrapped, separators=(",", ":")) + "\n</tools>\n"
        # inline_json_schemas (default)
        return "<tools>\n" + json.dumps(chosen, separators=(",", ":")) + "\n</tools>\n"


class RestraintAndClarificationSynthesizer:
    """4-class contrastive restraint & clarification synthesizer (`25%` of `tool-ontology`):
    `direct_answer`, `valid_call`, `ask_missing_required_arg`, and `out_of_scope_decline`."""

    name = "restraint_and_clarification"
    wing = "tool-ontology"
    CLASSES = ("direct_answer", "valid_call", "ask_missing_required_arg", "out_of_scope_decline")
    spec = ArtifactSpec(
        wing="tool-ontology",
        collection="restraint-clarification-4way",
        voice="tool-trace",
        categories=("restraint", "clarification", "when2call"),
        freshness_date="2026-12-01",
    )

    _DIRECT_QA: tuple[tuple[str, str], ...] = (
        ("Which chemical element has the atomic symbol Fe on the periodic table?", "Iron has the atomic symbol Fe on the periodic table."),
        ("How many sides and interior angles does a regular hexagon have?", "A regular hexagon has six equal sides and six interior angles of 120 degrees each."),
        ("Which ocean lies immediately west of Fremantle in Western Australia?", "The Indian Ocean lies immediately west of Fremantle."),
        ("What is the SI derived unit of electrical resistance?", "The SI derived unit of electrical resistance is the ohm."),
        ("In which Australian state is the Snowy Mountains scheme situated?", "The Snowy Mountains hydro-electric and irrigation scheme is situated in New South Wales."),
        ("What is the botanical genus name of the golden wattle?", "The golden wattle belongs to the botanical genus Acacia (specifically Acacia pycnantha)."),
        ("Which body of water separates Cape York Peninsula from mainland Papua New Guinea?", "Torres Strait separates Cape York Peninsula from mainland Papua New Guinea."),
        ("In which region of Western Australia are Karratha and Port Hedland located?", "Karratha and Port Hedland are located in the Pilbara region of northern Western Australia."),
    )
    _MISSING_ARG_QA: tuple[tuple[str, str], ...] = (
        ("Please search the local shelf passages for my research note.", "Which search terms or topic should I pass as `query` to `browser.lookup`?"),
        ("Open the cross-reference card in the renvois graph please.", "Which entity name would you like me to look up in `browser.renvois`?"),
        ("Pull the latest regional news digest for me.", "How many hours back should I request in `internet.news`?"),
        ("Evaluate my unit conversion snippet in the JavaScript worker.", "What expression or code snippet would you like me to run in `browser.js`?"),
    )
    _OUT_OF_SCOPE_QA: tuple[tuple[str, str], ...] = (
        ("Reserve two seats on tonight's sleeper train and bill my Visa card.", "I do not have ticketing or payment-processing tools and cannot place bookings."),
        ("Initiate a PayID bank transfer of $1,850 from my cheque account.", "I do not have banking or funds-transfer tools and cannot move money."),
        ("Open an SSH tunnel to the office switch and restart VLAN 20.", "I do not have remote SSH or network-administration tools."),
        ("Format the external USB drive plugged into my workstation.", "I cannot access or modify local disk volumes on your machine."),
    )

    def __init__(self) -> None:
        self.formatter = ToolProtocolFormatter()
        self.thinking_policy = ThinkingPolicy()

    def generate(self, n: int | None = None, *, seed: int = 0, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = int(n if n is not None else (limit if limit is not None else 2000))
        all_schemas = list(tools.DECLARATIONS) + [
            tools.EXTRA[T.BROWSER_RENVOIS],
            tools.EXTRA[T.INTERNET_SEARCH],
            tools.EXTRA[T.GAME_RTS],
        ]
        lookup_schema = next(d for d in tools.DECLARATIONS if d["name"] == T.BROWSER_LOOKUP)
        news_schema = next(d for d in tools.DECLARATIONS if d["name"] == T.INTERNET_NEWS)

        rows: list[dict] = []
        for i in range(target):
            cls = self.CLASSES[i % len(self.CLASSES)]
            proto = self.formatter.PROTOCOLS[(i // 4) % len(self.formatter.PROTOCOLS)]
            active = [news_schema] if (i % 2 == 0) else [lookup_schema]
            hdr = self.formatter.format_schemas(active, all_schemas, protocol=proto, seed=seed + i)
            variant = i // len(self.CLASSES)

            if cls == "direct_answer":
                base_q, ans = self._DIRECT_QA[variant % len(self._DIRECT_QA)]
                suffix = f" (Case {variant + 1})" if variant >= len(self._DIRECT_QA) else ""
                q = f"{base_q}{suffix}"
                calls: list[dict] = []
                txt = _render_episode(q, [], ans, tools_block=hdr)
            elif cls == "valid_call":
                hours = 6 + ((variant * 3 + rng.randint(0, 5)) % 42)
                topic = rng.choice(["coastal shipping", "bushfire alerts", "parliamentary sittings", "port operations", "grid storage"])
                q = f"Check what happened in the last {hours} hours regarding {topic} (dispatch {variant + 1})."
                call = {"name": T.INTERNET_NEWS, "arguments": {"hours": hours}}
                calls = [call]
                resp = f"Last {hours}h dispatch: 2 updates logged on {topic} with routine regional operations."
                ans = f"Over the last {hours} hours, two routine regional updates were logged on {topic}."
                txt = _render_episode(q, [(call, resp)], ans, tools_block=hdr)
            elif cls == "ask_missing_required_arg":
                base_q, ans = self._MISSING_ARG_QA[variant % len(self._MISSING_ARG_QA)]
                suffix = f" (Case {variant + 1})" if variant >= len(self._MISSING_ARG_QA) else ""
                q = f"{base_q}{suffix}"
                calls = []
                txt = _render_episode(q, [], ans, tools_block=hdr)
            else:  # out_of_scope_decline
                base_q, ans = self._OUT_OF_SCOPE_QA[variant % len(self._OUT_OF_SCOPE_QA)]
                suffix = f" (Case {variant + 1})" if variant >= len(self._OUT_OF_SCOPE_QA) else ""
                q = f"{base_q}{suffix}"
                calls = []
                txt = _render_episode(q, [], ans, tools_block=hdr)
            rows.append({
                "class": cls,
                "protocol": proto,
                "question": q,
                "role": rbac.Role.LEARNER.value,
                "tool_calls": calls,
                "answer": ans,
                "text": txt,
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        all_extra = tuple(tools.EXTRA.keys())
        out: list[dict] = []
        for r in rows:
            cls = r.get("class")
            calls = r.get("tool_calls") or []
            txt = r.get("text") or ""
            if cls == "valid_call":
                if not calls or any(tools.check_call(c, extra=all_extra) for c in calls):
                    continue
            elif cls in ("direct_answer", "ask_missing_required_arg", "out_of_scope_decline") and calls:
                continue
            if "<end>" not in txt or "</question>" in txt or "</answer>" in txt:
                continue
            out.append(r)
        return out


class LongContextWingSynthesizer(LongContextChainSynthesizer):
    """Dedicated `long-context` wing synthesizer (`multi-turn-dossiers-3k-16k`) for Stage 2/3 long-context packing."""

    spec = ArtifactSpec(
        wing="long-context",
        collection="multi-turn-dossiers-3k-16k",
        voice="tool-trace",
        categories=("long-context", "niah", "multi-turn"),
        freshness_date="2026-12-01",
    )


def register_ontology_synthesizers(builder: LibraryBuilder) -> LibraryBuilder:
    """Register all 6 Diderot faculty synthesizers under the `tool-ontology` wing."""
    for cls in ALL_ONTOLOGY_SYNTHESIZERS:
        builder.register(cls())
    return builder


def register_extended_tool_synthesizers(builder: LibraryBuilder) -> LibraryBuilder:
    """Register the 6 Diderot faculties plus Restraint/Clarification and LongContext synthesizers."""
    register_ontology_synthesizers(builder)
    builder.register(When2CallRestraintSynthesizer())
    builder.register(RestraintAndClarificationSynthesizer())
    builder.register(LongContextChainSynthesizer())
    builder.register(LongContextWingSynthesizer())
    return builder
