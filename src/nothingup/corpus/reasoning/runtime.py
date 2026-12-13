"""The five tools as the house runs them for a five-tool ship in the chat console (20 November 2026).

A five-tool ship (one scored by `browser_tools`) is asked in the console as the scorer asks it
(thorp/evaluators/browser_tools.py `play`): `<question>Q`, bare, then each call it closes is run here and its result
handed back as `<tool_response>…</tool_response>`, for at most `tools.MAX_CALLS` calls. Results are the corpus's own
renderings (thorp/reasoning/tools.py), so what the ship reads in the console is what it read in its lessons:

    browser.js           the sandbox (thorp/reasoning/sandbox.py), no network; with the page's movable cards when the
                         console sends them, so `page.order`, `page.shuffle` and the rest arrange them (20 November)
    browser.lookup       the library: the book, Nothing Up (thorp/reasoning/book.py), and every kept page
    browser.time         this machine's clock, in Brisbane
    browser.read_page    the page open in the console (thorp/kept_pages.py), or the paragraphs that mention `find`
    internet.news        the news window, as the one-call ship's news tool reads it (thorp/tool_leg.py)
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from zoneinfo import ZoneInfo

from nothingup.corpus import tool_names as T
from nothingup.corpus.reasoning import book, tools
from nothingup.corpus.reasoning import index as wiki

ZONE = "Australia/Brisbane"


def is_five_tool(spec: dict) -> bool:
    """A ship scored on the five browser tools: the five-tool legs (their options name it) and the flagship."""
    ev = spec.get("eval") or {}
    return "browser_tools" in (ev.get("evaluators") or []) or "browser_tools" in (ev.get("options") or {})


# Full Ontology v2 extra tools (all 6 Diderot faculties beyond the core 5 in `tools.DECLARATIONS`).
ONTOLOGY_V2_EXTRA: tuple[str, ...] = (
    T.BROWSER_RENVOIS,
    T.GAME_RTS,
    T.GAME_ROCK_GIANT,
    T.GAME_INKY,
    T.INTERNET_SEARCH,
    T.BROWSER_DOM_READ,
    T.BROWSER_DOM_PANEL,
    T.BROWSER_DOM_WRITE,
    T.MEMORY_READ,
    T.MEMORY_WRITE,
    T.MEMORY_FORGET,
    T.SYSTEM_LIBERTY,
    T.SYSTEM_OPERATIONS_READ,
    T.SYSTEM_COORDINATION_READ,
    T.SYSTEM_CONTROL_READ,
    T.SYSTEM_AUDIT_READ,
    T.SYSTEM_INTELLIGENCE_READ,
    T.SYSTEM_INTELLIGENCE_BOARD,
    T.SYSTEM_POLICY_READ,
    T.COMMS_CALL,
    T.COMMS_SAY,
    T.COMMS_HANGUP,
)


def extra_tools(spec: dict, *, role: str | None = None) -> tuple[str, ...]:
    """The tools a ship was taught beyond the five (`eval.options.browser_tools.extra`, 26 November, plus
    full Ontology v2 faculties when `ontology_v2` is in `eval.evaluators` or `eval.options`).
    When `role` is given, filters `extra` to tools permitted for that RBAC role."""
    ev = spec.get("eval") or {}
    opt = ((ev.get("options") or {}).get("browser_tools") or {}).get("extra") or ()
    out = [n for n in opt if n in tools.EXTRA]
    is_ont = "ontology_v2" in (ev.get("evaluators") or []) or "ontology_v2" in (ev.get("options") or {})
    if is_ont:
        for n in ONTOLOGY_V2_EXTRA:
            if n in tools.EXTRA and n not in out:
                out.append(n)
    if role is not None:
        from nothingup.kernel.protocols import hook_proxy

        rbac = hook_proxy("rbac_mod")
        allowed = set(rbac.allowed_tools(role))
        out = [n for n in out if n in allowed]
    return tuple(out)


# Keyword routes for compact Ontology v2 tool declaration selection on small (7m/70m) models (2 December).
# Stuffing all 27 JSON schemas (~1,530 tokens) into every chat prompt swamps a 70m model on casual turns;
# keep the core five (~303 tokens) always present and add only the RBAC-allowed extra faculties relevant to the ask.
_EXTRA_FACULTY_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(game|drake|sea\s*dogs?|skirmish|rock\s*giant|rumble|inky|harbour|play\s+a?\s*game|mission)\b", re.I),
     (T.GAME_RTS, T.GAME_ROCK_GIANT, T.GAME_INKY, T.BROWSER_GAME)),
    (re.compile(r"\b(renvois?|graph|connect(?:ed|ion)?|link(?:s|ed)?|shortest\s+path|entity|cross[\s-]ref)\b", re.I),
     (T.BROWSER_RENVOIS,)),
    (re.compile(r"\b(search|web|online|google|latest|recent|current|weather|forecast|price|score|live)\b", re.I),
     (T.INTERNET_SEARCH,)),
    (re.compile(r"\b(card|cards|dom|hide|show|highlight|rearrange|shuffle|swap|layout|panel|sidebar|reset\s+cards?)\b", re.I),
     (T.BROWSER_DOM_READ, T.BROWSER_DOM_WRITE, T.BROWSER_DOM_PANEL)),
    (re.compile(r"\b(remember|memor(?:y|ies)|forget|save\s+(?:this|that|my)|note\s+that|lms|slot|recall|preference)\b", re.I),
     (T.MEMORY_READ, T.MEMORY_WRITE, T.MEMORY_FORGET)),
    (re.compile(r"\b(liberty|queue|lane|lanes|budget|charter|voyage|audit|leaderboard|board|policy|policies|s[1-5]|vsm|operations|thorp)\b", re.I),
     (T.SYSTEM_LIBERTY, T.SYSTEM_OPERATIONS_READ, T.SYSTEM_COORDINATION_READ, T.SYSTEM_CONTROL_READ,
      T.SYSTEM_AUDIT_READ, T.SYSTEM_INTELLIGENCE_READ, T.SYSTEM_INTELLIGENCE_BOARD, T.SYSTEM_POLICY_READ)),
    (re.compile(r"\b(phone|ring|call\s+(?:me|him|her|them|the)|hang\s*up|hangup|dial|voice\s+call)\b", re.I),
     (T.COMMS_CALL, T.COMMS_SAY, T.COMMS_HANGUP)),
)


def prompt_extra_tools(
    extra: tuple[str, ...] | list[str],
    question: str,
    *,
    has_page: bool = False,
    has_cards: bool = False,
    max_extra: int = 4,
) -> tuple[str, ...]:
    """Select the relevant subset of RBAC-allowed `extra` tools to declare in `<tools>` for a chat turn.

    Legacy ships with <= 2 extra tools keep all of them unchanged. Ontology v2 ships (20+ extra tools)
    only include extra faculties triggered by the user's question (capped at `max_extra`), keeping the
    prompt compact (~300-500 tokens instead of ~1,530) while `World` still accepts any allowed tool."""
    extra_t = tuple(extra or ())
    if len(extra_t) <= 2:
        return extra_t
    q = question or ""
    allowed = set(extra_t)
    picked: list[str] = []
    for pat, names in _EXTRA_FACULTY_PATTERNS:
        if pat.search(q):
            for n in names:
                if n in allowed and n not in picked:
                    picked.append(n)
                    if len(picked) >= max_extra:
                        return tuple(picked)
    if has_cards and not picked:
        for n in (T.BROWSER_DOM_READ, T.BROWSER_DOM_WRITE):
            if n in allowed and n not in picked and len(picked) < max_extra:
                picked.append(n)
    return tuple(picked)


def declarations(spec: dict) -> bool:
    """Whether the ship is asked with the tools block, as its scorer asks it (the legs read it; the flagship, bare)."""
    return bool((((spec.get("eval") or {}).get("options") or {}).get("browser_tools") or {}).get("declarations", True))


_WIKI_BOILERPLATE = re.compile(
    r"^(?:wikiquote has|wikimedia commons has|wikisource has|wiktionary has|"
    r"works by or about\b|further information:|main article:|see also:|"
    r"external links\b|references\b|retrieved \d|archived from the original|"
    r"authority control\b|categories:)",
    re.I,
)


def _is_boilerplate(passage: str) -> bool:
    s = passage.strip()
    return len(s) < 60 and bool(_WIKI_BOILERPLATE.match(s)) or bool(_WIKI_BOILERPLATE.match(s)) and len(s) < 140


def page_passages(title: str, text: str) -> list[tuple[str, str]]:
    """A kept page cut as the book is: whole sentences, at most a passage's length each."""
    out = []
    for para in [p for p in text.split("\n") if p.strip()]:
        cur = ""
        for s in book.sentences(" ".join(para.split())):
            if cur and len(cur) + 1 + len(s) > tools.PASSAGE_CHARS:
                if not _is_boilerplate(cur):
                    out.append((title, cur))
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if len(cur) >= 40 and not _is_boilerplate(cur):
            out.append((title, cur))
    return out


def _add_doc(ix: wiki.Index, title: str, text: str) -> None:
    """One document into the index: its title and text, counted as the book counts them."""
    doc = len(ix.titles)
    ix.titles.append(title)
    ix.ledes.append(text)
    tf = Counter(wiki.words(text) + wiki.words(title) * 3)
    ix.lengths.append(sum(tf.values()))
    for w, c in tf.items():
        ix.postings.setdefault(w, []).append((doc, c))


def _facts_and_definitions() -> list[tuple[str, str]]:
    """The folded look_up/define data, now served by browser.lookup (24 November): one fact a topic, one
    definition a word. The files are the chat corpus's facts and the teacher's definitions."""
    import json

    from nothingup.kernel import paths
    from nothingup.kernel.protocols import hook_proxy

    tool_leg = hook_proxy("eval_tool_leg_mod")
    out: list[tuple[str, str]] = []
    for path, key in ((tool_leg.FACTS, "facts"), (tool_leg.TEACHING, "definitions")):
        p = paths.resolve(path)
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for k, v in (d.get(key) or {}).items():
            out.append((str(k), str(v)))
    return out


def library(pages: list[tuple[str, str]] | None = None) -> wiki.Index:
    """The book's index with any supplied page passages, the facts and the definitions added (built each ask:
    the book is ~3,000 passages, the facts and definitions one short doc each)."""
    ix = book.load()
    for title, text in pages or []:
        for t, p in page_passages(title, text):
            _add_doc(ix, t, p)
    for title, text in _facts_and_definitions():
        _add_doc(ix, title, text)
    return ix


class World:
    """Runs a five-tool ship's calls in the console. `page` is the open page ({"title", "text"}) or None."""

    def __init__(self, box, page: dict | None = None, now: dt.datetime | None = None, ix: wiki.Index | None = None,
                 cards: list[dict] | None = None, extra: tuple[str, ...] | list[str] = (),
                 role: str | None = None, caller_id: str | None = None):
        self.box, self.page = box, page
        self.extra = tuple(extra)  # tools taught beyond the five (`extra_tools`); a call to any other is refused
        self.role = role
        self.caller_id = caller_id
        self.game: dict | None = None  # the game a browser.game call opened, for the console to show
        self.now = now or dt.datetime.now(ZoneInfo(ZONE))
        self._ix = ix
        # the movable cards of the page the person is on ([{id, title}], sent by the console); `arranged` is the
        # state the ship's programs leave them in, which the console applies, or None while nothing has changed
        self.cards = [{"id": str(c["id"]), "title": str(c.get("title") or c["id"])} for c in (cards or []) if c.get("id")]
        self.arranged: dict | None = None

    def _page_now(self) -> dict | None:
        if not self.cards:
            return None
        if self.arranged is None:
            return {"cards": self.cards, "hidden": []}
        by = {c["id"]: c for c in self.cards}
        return {"cards": [by[i] for i in self.arranged["order"] if i in by], "hidden": self.arranged["hidden"]}

    @property
    def ix(self) -> wiki.Index:
        if self._ix is None:
            self._ix = library()
        return self._ix

    def _game(self, args: dict) -> str:
        """browser.game: the console's own launcher (console_tools.browser_game) makes the stage; the ship is handed
        back one line it can copy from (`render_game`), and the stage is kept in `game` for the console to open."""
        from nothingup.kernel.protocols import hook_proxy

        console_tools = hook_proxy("console_tools_mod")
        out = console_tools.browser_game(**{k: args[k] for k in ("mission", "difficulty", "stage_type") if args.get(k)})
        self.game = out["game"]
        return tools.render_game(out["summary"])

    def _console_fallback(self, name: str, args: dict) -> str:
        """Dispatch Ontology v2 faculties (`memory.*`, `internet.search`, `browser.dom.*`, `system.*`, `comms.*`)
        through `console_tools.run` with RBAC enforcement and render a compact plain-text result."""
        import json

        from nothingup.kernel.protocols import hook_proxy

        console_tools = hook_proxy("console_tools_mod")
        res = console_tools.run(name, args, role=self.role, caller_id=self.caller_id)
        if not isinstance(res, dict):
            return tools.cut(str(res), tools.PAGE_CHARS)
        if res.get("rbac_denied"):
            return f"Permission denied: {res.get('reason') or res.get('error') or name}"
        if "error" in res:
            return f"Error: {res['error']}"
        if "text" in res and isinstance(res["text"], str):
            return tools.cut(res["text"], tools.PAGE_CHARS)
        if "summary" in res and isinstance(res["summary"], str):
            return tools.cut(res["summary"], tools.PAGE_CHARS)
        return tools.cut(json.dumps(res, ensure_ascii=False), tools.PAGE_CHARS)

    def run(self, call: dict) -> str:
        name, args = call.get("name"), call.get("arguments") or {}
        if self.role is not None and isinstance(name, str) and name:
            from nothingup.kernel.protocols import hook_proxy

            rbac = hook_proxy("rbac_mod")
            dec = rbac.can_call(self.role, name)
            if not dec.allowed:
                return f"Permission denied: {dec.reason}"
        errs = tools.check_call(call, self.extra)
        if errs:
            return "Error: " + "; ".join(errs)
        if name in (T.BROWSER_GAME, T.GAME_RTS):
            return self._game(args)
        if name == T.GAME_ROCK_GIANT:
            level = args.get("level") or "quarry-01"
            diff = args.get("difficulty") or "normal"
            self.game = {"engine": "rock-giant-v1", "level": level, "difficulty": diff}
            return tools.render_game(f"Rumble the Rock Giant · {level} ({diff})")
        if name == T.GAME_INKY:
            harbour = args.get("harbour") or "harbour-01"
            mode = args.get("mode") or "story"
            self.game = {"engine": "inky-v1", "harbour": harbour, "mode": mode}
            return tools.render_game(f"Inky / Harbour · {harbour} ({mode})")
        if name == T.BROWSER_RENVOIS:
            from nothingup.corpus import renvois_graph

            return renvois_graph.query(
                args["entity"],
                connect_to=args.get("connect_to"),
                hops=int(args.get("hops") or 1),
            )["text"]
        if name == T.BROWSER_FRESHNESS:
            from nothingup.kernel.protocols import hook_proxy

            console_tools = hook_proxy("console_tools_mod")
            res = console_tools.browser_freshness(source=args.get("source"))
            if "error" in res:
                return res["error"]
            return res.get("text") or tools.render_freshness(res.get("shelves") or {}, args.get("source"))
        if name == T.BROWSER_JS:
            page = self._page_now()
            r = self.box.run(args["code"], now=self.now, page=page)
            if page is not None and r.page and r.page.get("changed"):
                was = (self.arranged or {}).get("highlight")
                self.arranged = {"order": r.page["order"], "hidden": r.page["hidden"],
                                 "highlight": r.page["highlight"] or was}
            return r.text
        if name == T.BROWSER_LOOKUP:
            return tools.render_lookup(self.ix.search(args["query"], tools.LOOKUP_K), args["query"])
        if name == T.BROWSER_TIME:
            return tools.render_time(self.now, ZONE)
        if name == T.BROWSER_READ_PAGE:
            if not self.page:
                return "there is no page open"
            return tools.render_page(self.page.get("title") or "", self.page.get("text") or "", find=args.get("find"))
        if name == T.INTERNET_NEWS:
            from nothingup.kernel.protocols import hook_proxy

            tool_leg = hook_proxy("eval_tool_leg_mod")
            return tool_leg.run(f"{T.INTERNET_NEWS}({int(args['hours'])})")
        if name in self.extra:
            return self._console_fallback(name, args)
        return f"Error: no tool named {name!r}"
