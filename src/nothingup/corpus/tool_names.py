"""The tool ontology (24 November, decision: the five namespaces).

One source for every dotted tool name the console and the five-tool ship expose, so a name is written once and
imported everywhere. `docs/specs/tool-ontology.md` is the contract; this module is its code form.
The ship's five names are the trained surface: the tool-leg corpus and its readings retarget these.
"""

from __future__ import annotations

# the six top-level namespaces (Ontology v2, 29 November: Diderot 6-faculty Nothing Up Tool Ontology)
NAMESPACES = ("browser", "internet", "memory", "system", "comms", "game")

# ---- internet ----------------------------------------------------------------------------------------
INTERNET_NEWS = "internet.news"
# the enrichment tool (25 November): search the live web for one query, for a page that looks out of date. Console
# surface only — the ship's trained five do not change, so this is inference-only and costs no retrain.
INTERNET_SEARCH = "internet.search"

# ---- browser -----------------------------------------------------------------------------------------
BROWSER_JS = "browser.js"
BROWSER_READ_PAGE = "browser.read_page"
BROWSER_LOOKUP = "browser.lookup"
BROWSER_RENVOIS = "browser.renvois"
BROWSER_FRESHNESS = "browser.freshness"
BROWSER_BROWSE = "browser.browse"
BROWSER_STATUS = "browser.status"
# Compatibility alias only — retired into browser.js (V8 Date / Intl.DateTimeFormat) in Ontology v2.
BROWSER_TIME = "browser.time"
BROWSER_DOM_READ = "browser.dom.read"
BROWSER_DOM_WRITE = "browser.dom.write"
BROWSER_DOM_THEME = "browser.dom.theme"
# the supplement panel (25 November): the model's summary of a live check, shown beside the page and labelled
# unvetted. It returns a directive the terminal renders; it never edits the page or the record.
BROWSER_DOM_PANEL = "browser.dom.panel"
# Legacy alias for game.rts — kept for backwards compatibility with earlier 7m@c7-game evals/logs.
BROWSER_GAME = "browser.game"

# ---- game --------------------------------------------------------------------------------------------
GAME_RTS = "game.rts"                  # Drake's World (Age of Sail RTS)
GAME_ROCK_GIANT = "game.rock_giant"    # Rumble the Rock Giant
GAME_INKY = "game.inky"                # Inky / Harbour
GAME_TOOLS = (GAME_RTS, GAME_ROCK_GIANT, GAME_INKY)

# ---- memory ------------------------------------------------------------------------------------------
MEMORY_READ = "memory.read"
MEMORY_WRITE = "memory.write"
MEMORY_FORGET = "memory.forget"

# ---- system ------------------------------------------------------------------------------------------
SYSTEM_LIBERTY = "system.liberty"
SYSTEM_OPERATIONS_READ = "system.operations.read"
SYSTEM_OPERATIONS_EXPEDITION = "system.operations.expedition"
SYSTEM_COORDINATION_READ = "system.coordination.read"
SYSTEM_CONTROL_READ = "system.control.read"
SYSTEM_AUDIT_READ = "system.audit.read"
SYSTEM_INTELLIGENCE_READ = "system.intelligence.read"
SYSTEM_INTELLIGENCE_BOARD = "system.intelligence.board"
SYSTEM_POLICY_READ = "system.policy.read"

# ---- comms -------------------------------------------------------------------------------------------
COMMS_CALL = "comms.call"
COMMS_SAY = "comms.say"
COMMS_HANGUP = "comms.hangup"
COMMS_EMAIL_SEND = "comms.email.send"
COMMS_EMAIL_READ = "comms.email.read"

# ---- the trained surface -----------------------------------------------------------------------------
# Legacy 5-tool ship subset (kept for backwards compatibility with earlier 7m/50m specs).
SHIP_TOOLS = (INTERNET_NEWS, BROWSER_JS, BROWSER_LOOKUP, BROWSER_TIME, BROWSER_READ_PAGE)

# Canonical active chat-terminal tool surface across all 6 namespaces (Ontology v2; excludes retired browser.time
# and unbuilt reserved stubs).
TERMINAL_TOOLS = (
    INTERNET_NEWS, INTERNET_SEARCH,
    BROWSER_JS, BROWSER_LOOKUP, BROWSER_RENVOIS, BROWSER_READ_PAGE, BROWSER_FRESHNESS,
    BROWSER_BROWSE, BROWSER_STATUS,
    BROWSER_DOM_READ, BROWSER_DOM_WRITE, BROWSER_DOM_PANEL,
    GAME_RTS, GAME_ROCK_GIANT, GAME_INKY,
    MEMORY_WRITE, MEMORY_READ, MEMORY_FORGET,
    SYSTEM_LIBERTY,
    SYSTEM_OPERATIONS_READ, SYSTEM_COORDINATION_READ, SYSTEM_CONTROL_READ,
    SYSTEM_AUDIT_READ, SYSTEM_INTELLIGENCE_READ, SYSTEM_POLICY_READ, SYSTEM_INTELLIGENCE_BOARD,
    COMMS_CALL, COMMS_SAY, COMMS_HANGUP,
)

# Compatibility aliases retained for legacy evals/logs only.
LEGACY_TOOLS = (BROWSER_TIME, BROWSER_GAME)

# every name in the ontology, for the registry and the "no such tool" message
ALL_TOOLS = (
    INTERNET_NEWS, INTERNET_SEARCH,
    BROWSER_JS, BROWSER_READ_PAGE, BROWSER_LOOKUP, BROWSER_RENVOIS, BROWSER_FRESHNESS, BROWSER_BROWSE, BROWSER_STATUS,
    BROWSER_DOM_READ, BROWSER_DOM_WRITE, BROWSER_DOM_THEME, BROWSER_DOM_PANEL,
    GAME_RTS, GAME_ROCK_GIANT, GAME_INKY,
    MEMORY_READ, MEMORY_WRITE, MEMORY_FORGET,
    SYSTEM_LIBERTY,
    SYSTEM_OPERATIONS_READ, SYSTEM_OPERATIONS_EXPEDITION,
    SYSTEM_COORDINATION_READ, SYSTEM_CONTROL_READ, SYSTEM_AUDIT_READ,
    SYSTEM_INTELLIGENCE_READ, SYSTEM_INTELLIGENCE_BOARD, SYSTEM_POLICY_READ,
    COMMS_CALL, COMMS_SAY, COMMS_HANGUP, COMMS_EMAIL_SEND, COMMS_EMAIL_READ,
)

# Canonical visitor tools (safe browser-local & game tools; mirrored by rbac.allowed_tools(Role.VISITOR))
VISITOR_TOOLS = (BROWSER_JS, BROWSER_READ_PAGE, BROWSER_LOOKUP, BROWSER_RENVOIS, BROWSER_FRESHNESS, GAME_RTS, GAME_ROCK_GIANT, GAME_INKY)


def namespace_of(name: str) -> str | None:
    """The top-level namespace a dotted name belongs to, or None when it has no namespace."""
    return name.partition(".")[0] if "." in name else None
