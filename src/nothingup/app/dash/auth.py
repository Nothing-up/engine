"""The dashboard's login (13 November, Justin: "this page http://localhost:4321/demiton should not show
expeditions and liberty machine unless i'm logged in. Happy using a username and password for now").

A username and password, set from the terminal (`thorp login set`), kept in `public.dash_logins` as a PBKDF2-SHA256 hash
(migration c3e5a7b9d1f4). Logging in gives a signed cookie, `thorp_login`, good for 30 days: `username.expiry.mac`,
the mac an HMAC-SHA256 under that login's own secret. Nothing is kept per session, so a restart of `thorp dash` keeps
everyone logged in, and setting a new password (a new secret) logs every browser out.

Who may ask (24 November, the perimeter audit's #1). Both verbs are allow-lists now, because a blocklist leaves every
new route open until someone remembers it (S5 #29: "unclassified = owner"):

- a **POST** is the owner's unless its path is in `PUBLIC_POST` (18 November, audit 2.1). The one exception is a
  first-run address (`/api/onboard/`, `OWN_CREDENTIAL_POST_PREFIXES`), which carries its own token.
- a **GET under `/api/`** is the owner's unless its path is in `PUBLIC_GET` (24 November). `PUBLIC_GET` is the list
  of reads the public edition needs (frontend/src/lib/edition.ts): the leaderboard, the library, Masaq' Reach and the
  Information Network, the museum, the decisions, the public market and provider chamber, the course. A read added
  later is the owner's until someone lists it here on purpose. `/a2a` and `/api/onboard/` keep their own tokens.

The 18 November gate was a list of gated GETs (`GATED`, 38 of 183) and every sibling read beside a gated one was open:
/api/waters and /api/constraints showed the queue and the lanes, /api/settings/cost the billing, the drone reads the
mailbox accounts, /api/chat/threads the saved chats, /api/chat the console itself, /api/client_log let any GET append
to a log. All of them are owner-only now because they are not on `PUBLIC_GET`.

`/a2a` stays reachable without the cookie (it is a protocol endpoint, not a page), but only its `help` skill answers
a caller without the login: `news`, `browse` and `phone` spend Exa credits, fly Chrome and open phone lines, so the
handler in thorp/a2a refuses them for a visitor (`owner=`).
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import secrets
import sys
import time
from http.cookies import SimpleCookie

from sqlalchemy import text

from nothingup.viable import store

COOKIE = "thorp_login"
MAX_AGE = 30 * 24 * 3600
ITERATIONS = 600_000

# The reads answered without the cookie: what the public edition (frontend/src/lib/edition.ts) needs. Anything under
# /api/ that is not here needs the login (24 November, audit #1: "unclassified = owner"). The public site keeps the
# leaderboard, the library, Masaq' Reach and the Information Network, Sleeper Service's museum, the decisions, the
# course and the public market; every one of these is a read of that material.
PUBLIC_GET: frozenset[str] = frozenset(
    {
        # the ship registry: what the Factory shows before anybody logs in (2 December)
        "/api/factory/ship-classes",
        "/api/factory/modes",
        "/api/factory/repairs",
        "/api/factory/library-eligibility",
        # what teaching would cost, which teachers fit and which licences the base allows (3 December); seeds,
        # previews, launches and the job list stay behind the login
        "/api/factory/teaching/options",
        "/api/factory/pipelines/catalogue",
        # the site's own catalogue and chrome: the language list, the image library, the document reader, the
        # decision book, the components the charter pages draw
        "/api/language",
        "/api/images",
        "/api/image",
        "/api/login",
        "/api/docs",
        "/api/doc",
        "/api/decisions",
        "/api/components",
        "/api/evaluators",
        "/api/charter/matrix",
        "/api/variant_groups",
        # the leaderboard and the records (public: outside models, the fleet's own scores, the museum's shelves)
        "/api/leaderboard",
        "/api/leaderboard/internal",
        "/api/fleet/leaderboard",
        "/api/ladder",
        "/api/ladder_chaining",
        "/api/goal_ladder",
        "/api/makeup",
        "/api/class_best",
        "/api/class_score",
        "/api/class_cards",
        "/api/class_vs",
        "/api/class_charters",
        "/api/class_charter_read",
        "/api/class_deck",
        "/api/class_logic",
        "/api/class_shapes",
        "/api/class_subjects",
        "/api/suit_ratings",
        "/api/star_points",
        "/api/scorecard",
        "/api/census",
        "/api/climb",
        "/api/chain",
        "/api/chains",
        "/api/card_deck",
        "/api/decks",
        "/api/stars_deviation",
        "/api/competitor",
        "/api/foreign",
        "/api/foreign_control_tokens",
        "/api/knockout",
        "/api/records",
        "/api/runs",
        "/api/tomes",
        "/api/heldout",
        "/api/heldout_items",
        "/api/museum",
        "/api/museum/text",
        "/api/essay",
        "/api/waypoints",
        "/api/trick",
        "/api/stages",
        "/api/sieves",
        "/api/experiment",
        "/api/bridge",
        "/api/smoking_qwen",
        "/api/model-approaches",
        "/api/model_families",
        "/api/model-market",
        "/api/labs",
        "/api/lab",
        "/api/lab_models",
        "/api/lab_model_tests",
        "/api/lab_download",
        # the Library (public since 22 November): the shelves, the catalogue, the wings, the saved configurations
        "/api/library",
        "/api/shelves",
        "/api/library_browse",
        "/api/library_browse/summary",
        "/api/library_browse/books",
        "/api/library/summary",
        "/api/library/books",
        "/api/library_books",
        "/api/library_summary",
        "/api/library_sources",
        "/api/library/plan",
        "/api/library/selections",
        "/api/library/tree",
        "/api/library/room",
        "/api/library/room_books",
        "/api/wings",
        "/api/wings/library",
        "/api/collection_books",
        "/api/book/epub",
        "/api/book/chapters",
        "/api/wing",
        "/api/wing/epub",
        "/api/flagships",
        "/api/icons",
        "/api/book",
        "/api/selection",
        # the passports a ship's page publishes (the public reads one by name)
        "/api/passports",
        "/api/passport",
        "/api/passport_books",
        "/api/voyage_page",
        # Masaq' Reach and the Information Network: the map, the countries, the factions, the forum, the magazines
        "/api/reach_index",
        "/api/continents",
        "/api/groupings",
        "/api/forum-trade",
        "/api/country-ai",
        "/api/country-notes",
        "/api/faction-registry",
        "/api/faction-leanings",
        "/api/faction-market",
        "/api/hub-categories",
        "/api/overlays",
        "/api/vendors",
        "/api/startups",
        # the public market (/orbitals/masaq/market) and the provider chamber: chamber reads open, offer leads stay owner-only
        "/api/governance/chamber",
        "/api/governance/voice",
        "/api/personas",
        "/api/heads",
        "/api/wiring",
        "/api/wiring/families",
        # the course on /new-here and the chat console's model list (the stream itself is a POST, gated to the visitor's
        # one open model by _gate)
        "/api/chat/models",
        "/api/chat/prompt",
        "/api/ask_questions",
        "/api/maths_book",
        # the voyage's own post-training page (public: the essay beside a class)
        "/api/post_training",
        # public Hugging Face preflight & NCRIS HPC (NCI Gadi / Pawsey Setonix) target descriptors
        "/api/factory/hf/preflight",
        "/api/factory/hpc/targets",
    }
)

# The reads whose address is dynamic: the decisions' slugs (the book is public), and the first run's own token-gated
# state (on a fresh clone there is no login and no store to keep one in).
PUBLIC_GET_PREFIXES: tuple[str, ...] = (
    "/api/decisions/", "/api/onboard/",
    # the internet-facing member API (25 November): its GETs carry a bearer token and guard themselves, and the
    # routes answer only where thorp.mode is internet (a local dashboard 404s them)
    "/api/v1/",
)


def is_public_get(path: str) -> bool:
    """True when a GET answers without the cookie: an exact `PUBLIC_GET` path, or one of `PUBLIC_GET_PREFIXES`."""
    return path in PUBLIC_GET or path.startswith(PUBLIC_GET_PREFIXES)


# The POST addresses answered without the cookie (18 November, audit 2.1: the gate for a POST was an allow-list of
# protected paths, 52 of 66 routes were not on it, and the Vast key, the mailbox passwords, the browser drone and the
# store switch were open). Default-deny now: a path is here only because a page of the public edition (the pages
# outside frontend/src/lib/edition.ts PRIVATE_PREFIXES) posts to it, or the protocol needs it open.
PUBLIC_POST: frozenset[str] = frozenset(
    {
        # composing a Beginner's spec is a pure preflight (a meta-device build, no GPUs): the Bench shows a visitor
        # what their choices would cost before asking them to log in and sail (2 December)
        "/api/factory/pipelines/yaml",
        "/api/factory/hf/request-support",
        "/api/factory/compose",
        "/api/factory/hpc/script",
        # logging in and out
        "/api/login",
        "/api/logout",
        "/api/login/passkey/options",
        "/api/login/passkey/verify",
        "/api/login/passkey/setup/options",
        "/api/login/passkey/setup/verify",
        "/api/login/passkey/signup/options",
        "/api/login/passkey/signup/verify",
        "/api/login/passkey/enroll/options",
        "/api/login/passkey/enroll/verify",
        # the internet-facing member API (25 November): signup and the key-for-token trade carry their own bearer
        # guard, and the routes answer only where thorp.mode is internet (a local dashboard 404s them)
        "/api/v1/register",
        "/api/v1/token",
        "/api/v1/memory/forget",
        "/api/v1/consent",
        # the learner's own record: practice, a submission, a share and its revocation
        "/api/v1/lms/note",
        "/api/v1/lms/submit",
        "/api/v1/lms/share",
        "/api/v1/lms/revoke",
        # the public market's offer form (/orbitals/masaq/market & /partners/compute), the Australian university
        # intake form (/universities), and the provider chamber's ballot and vote (/provider-chamber)
        "/api/marketplace/offer",
        "/api/universities/intake",
        "/api/governance/ballot",
        "/api/governance/vote",
        # the training course on /new-here, which runs a small sum for the visitor
        "/api/workshop/compute",
        # the fleet's A2A card says this is where agents post (JSON-RPC). The path is open (a protocol endpoint, not a
        # page) but only its `help` skill answers a caller with no cookie: thorp.a2a.handle's `owner` argument refuses
        # news/browse/phone to a visitor (24 November, audit #1: they spend Exa credits, fly Chrome, open a phone line).
        "/a2a",
    }
)

# The one chat a visitor may have without the login (20 November, Justin: "make it so you don't have to be logged in
# to talk to tii falcon 90m"). POST /api/chat/stream stays the owner's (audit 2.1) except for a request that asks
# for one of these outside models by name, with no Thorp run and a bounded answer: the 90M is small enough to run
# beside a voyage. 20 November, Justin: the terminal offers only the sailing 9m (a Thorp run: the owner's) and TII's
# reasoning Falcon-R, so Falcon-R is the one a visitor may open. A visitor's model may use only console_tools.VISITOR_TOOLS (calculate, current_time), never the
# fleet reads. Everything else the console can reach (every other model, every run) still needs the cookie.
OPEN_CHAT_MODELS: frozenset[str] = frozenset({"falcon-h1-tiny-r-90m"})
OPEN_CHAT_MAX_TOKENS = 8192  # a visitor's answer and its thinking each: the console asks 10% of a 262k window, so this clamps, never refuses


def open_chat(body) -> bool:
    """True when a chat request (the parsed body of POST /api/chat/stream) is only for an `OPEN_CHAT_MODELS` model:
    named by `model` and no `run`. The length is not asked here: `clamp_visitor` holds it to the cap."""
    return isinstance(body, dict) and not body.get("run") and str(body.get("model") or "") in OPEN_CHAT_MODELS


def clamp_visitor(body: dict) -> dict:
    """A visitor's chat request with its answer and thinking budgets held to `OPEN_CHAT_MAX_TOKENS` (the console
    sends a share of the model's whole window, ~26,000 tokens for a 262k one, which a refusal made a 401). A budget
    that is missing, rubbish, or 0 (no cap, for the owner) becomes the cap."""
    for key in ("tokens", "think_tokens"):
        try:
            asked = int(body.get(key))
        except (TypeError, ValueError):
            asked = 0
        body[key] = min(asked, OPEN_CHAT_MAX_TOKENS) if asked > 0 else OPEN_CHAT_MAX_TOKENS
    return body


# The first-run page (thorp onboard) carries its own token in a header: the gate does not ask for the cookie there,
# because a fresh clone has no login and no store to keep one in.
OWN_CREDENTIAL_POST_PREFIXES: tuple[str, ...] = ("/api/onboard/",)


# Roles that may reach operator/owner infrastructure endpoints on internet-facing deployments.
# `founder` accounts are customer/cohort builders (NOT fleet operators): they reach self-scoped
# `/api/factory/*` and `/api/settings/*` routes via `ACCOUNT_GET`/`ACCOUNT_POST` without unlocking
# operator fleet, drone, global spend log, or LMS reviewer APIs.
OPERATOR_ROLES: frozenset[str] = frozenset({"sovereign", "operator", "auditor"})

ACCOUNT_GET: frozenset[str] = frozenset({
    "/api/login/passkeys",
    "/api/settings/training_quota",
    "/api/factory/templates",
    "/api/factory/jobs",
    "/api/factory/teaching/jobs",
    "/api/factory/pipelines",
})

ACCOUNT_POST: frozenset[str] = frozenset({
    "/api/login/passkey/register/options",
    "/api/login/passkey/register/verify",
    "/api/login/passkey/delete",
    "/api/factory/inspect",
    "/api/factory/register",
    "/api/factory/jobs/cancel",
    "/api/factory/teaching/seeds",
    "/api/factory/teaching/preview",
    "/api/factory/teaching/launch",
    "/api/factory/teaching/vertical",
    "/api/factory/teaching/jobs/cancel",
    "/api/factory/pipelines/save",
    "/api/factory/pipelines/upload",
    "/api/factory/pipelines/run",
    "/api/factory/pipelines/delete",
})


def is_operator_role(role: str | None) -> bool:
    """True when `role` is an operator/privileged role (`founder`, `sovereign`, `operator`, `auditor`)."""
    return str(role or "").strip().lower() in OPERATOR_ROLES


def is_operator(username: str | None) -> bool:
    """True when `username` holds an operator/privileged role in `public.dash_logins`."""
    if not username:
        return False
    return is_operator_role(str(user_profile(username).get("role") or ""))


def is_account_route(method: str, path: str) -> bool:
    """True for self-service account routes any signed-in user (including `learner`) may call."""
    m = method.upper()
    if m in ("GET", "HEAD"):
        return path in ACCOUNT_GET
    if m == "POST":
        return path in ACCOUNT_POST
    return False


def needs_login(method: str, path: str) -> bool:
    """True when this request is answered only with the login cookie.

    A POST is the owner's outside `PUBLIC_POST` and the first-run token's addresses; a GET under `/api/` is the owner's
    outside `PUBLIC_GET` (24 November: default-deny for both verbs, an allow-list each). Every other path (the pages,
    the agent card, the onboard files) and every other method is left to its own handler."""
    m = method.upper()
    if m == "POST":
        return path not in PUBLIC_POST and not path.startswith(OWN_CREDENTIAL_POST_PREFIXES)
    if m in ("GET", "HEAD"):
        if not path.startswith("/api/"):
            return False
        return not is_public_get(path)
    return True  # a verb the app does not serve is the owner's before it is a 405


def _hash(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)


_LOGIN_ROW_TTL = 30.0
_LOGIN_ROW_CACHE: dict[str, tuple[float, dict | None]] = {}


def _row(username: str, *, fresh: bool = False) -> dict | None:
    now = time.monotonic()
    if not fresh:
        hit = _LOGIN_ROW_CACHE.get(username)
        if hit is not None and (now - hit[0]) < _LOGIN_ROW_TTL:
            return dict(hit[1]) if hit[1] is not None else None
    with store.session() as s:
        r = s.execute(
            text(
                "select username, salt, hash, iterations, secret, role, monthly_credit_usd, sponsor_pool_id "
                "from public.dash_logins where username = :u"
            ),
            {"u": username},
        ).mappings().first()
    val = dict(r) if r else None
    _LOGIN_ROW_CACHE[username] = (now, val)
    return dict(val) if val else None


def user_profile(username: str | None) -> dict[str, object]:
    """Return role, monthly training credit, and optional sponsor_pool_id for `username`."""
    from nothingup.viable import rbac

    if not username:
        return {"username": None, "role": None, "role_label": None, "monthly_credit_usd": 0.0, "sponsor_pool_id": None}
    r = _row(username)
    if not r:
        return {
            "username": username,
            "role": "learner",
            "role_label": rbac.role_label("learner"),
            "monthly_credit_usd": 0.0,
            "sponsor_pool_id": None,
        }
    role = str(r.get("role") or "learner").strip().lower()
    role_default = rbac.monthly_quota_for_role(role)
    credit = float(r.get("monthly_credit_usd") or 0.0)
    if credit < role_default:
        credit = role_default
    return {
        "username": username,
        "role": role,
        "role_label": rbac.role_label(role),
        "monthly_credit_usd": credit,
        "sponsor_pool_id": r.get("sponsor_pool_id"),
    }


def set_role(username: str, role: str, monthly_credit_usd: float | None = None) -> dict[str, object]:
    """Assign an account role (e.g. `founder`) and monthly USD training credit to an existing user."""
    from nothingup.viable import rbac

    clean_role = str(role or "learner").strip().lower()
    if clean_role not in rbac.ROLE_MONTHLY_QUOTA_USD:
        raise ValueError(f"unknown role {role!r}; choose from {', '.join(rbac.ROLE_MONTHLY_QUOTA_USD)}")
    credit = float(monthly_credit_usd) if monthly_credit_usd is not None else rbac.monthly_quota_for_role(clean_role)
    with store.session() as s:
        res = s.execute(
            text("update public.dash_logins set role = :role, monthly_credit_usd = :credit where username = :u"),
            {"role": clean_role, "credit": credit, "u": username},
        )
        if not res.rowcount:
            raise LookupError(f"no login called {username}")
    _LOGIN_ROW_CACHE.pop(username, None)
    return {
        "username": username,
        "role": clean_role,
        "role_label": rbac.role_label(clean_role),
        "monthly_credit_usd": credit,
    }


def configured() -> bool:
    """True once a login has been set: until then the page says how to set one."""
    with store.session() as s:
        return bool(s.execute(text("select exists (select 1 from public.dash_logins)")).scalar())


def set_login(username: str, password: str) -> None:
    """Make or replace a login. A new secret too, so every cookie signed for this username stops working."""
    if len(password) < 8:
        raise ValueError("a password of at least 8 characters")
    salt = secrets.token_bytes(16)
    with store.session() as s:
        s.execute(
            text(
                "insert into public.dash_logins (username, salt, hash, iterations, secret) values (:u, :salt, :hash, :it, :secret) "
                "on conflict (username) do update set salt = excluded.salt, hash = excluded.hash, "
                "iterations = excluded.iterations, secret = excluded.secret, set_at = now()"
            ),
            {"u": username, "salt": salt, "hash": _hash(password, salt, ITERATIONS), "it": ITERATIONS, "secret": secrets.token_bytes(32)},
        )
    _LOGIN_ROW_CACHE.pop(username, None)


def ensure_user(username: str) -> None:
    """Ensure a user row exists in `public.dash_logins` for passkey-only login (no usable password)."""
    with store.session() as s:
        s.execute(
            text(
                "insert into public.dash_logins (username, salt, hash, iterations, secret) "
                "values (:u, :salt, :hash, :it, :secret) "
                "on conflict (username) do nothing"
            ),
            {
                "u": username,
                "salt": secrets.token_bytes(16),
                "hash": secrets.token_bytes(32),
                "it": ITERATIONS,
                "secret": secrets.token_bytes(32),
            },
        )


def remove_login(username: str) -> bool:
    _LOGIN_ROW_CACHE.pop(username, None)
    with store.session() as s:
        return bool(s.execute(text("delete from public.dash_logins where username = :u"), {"u": username}).rowcount)


def check(username: str, password: str) -> bool:
    r = _row(username)
    if not r:
        _hash(password, b"\0" * 16, ITERATIONS)  # the same work for an unknown name, so the time says nothing
        return False
    return hmac.compare_digest(_hash(password, bytes(r["salt"]), r["iterations"]), bytes(r["hash"]))


def _mac(secret: bytes, username: str, expiry: int) -> str:
    return hmac.new(secret, f"{username}.{expiry}".encode(), hashlib.sha256).hexdigest()


def token(username: str, now: float | None = None) -> str:
    r = _row(username)
    if not r:
        raise LookupError(f"no login called {username}")
    expiry = int((now or time.time()) + MAX_AGE)
    return f"{username}.{expiry}.{_mac(bytes(r['secret']), username, expiry)}"


def user_of(tok: str, now: float | None = None) -> str | None:
    """The username a cookie value was signed for, or None if it is forged, expired or its login is gone."""
    try:
        username, expiry_s, mac = tok.rsplit(".", 2)
        expiry = int(expiry_s)
    except ValueError:
        return None
    if expiry < (now or time.time()):
        return None
    r = _row(username)
    if not r or not hmac.compare_digest(mac, _mac(bytes(r["secret"]), username, expiry)):
        return None
    return username


def cookie_value(header: str | None) -> str:
    if not header:
        return ""
    c = SimpleCookie()
    try:
        c.load(header)
    except Exception:  # noqa: BLE001  (a malformed Cookie header is no login)
        return ""
    m = c.get(COOKIE)
    return m.value if m else ""


def request_user(cookie_header: str | None) -> str | None:
    tok = cookie_value(cookie_header)
    return user_of(tok) if tok else None


def set_cookie(tok: str, secure: bool = False) -> str:
    """The login cookie. `Secure` is set when the browser reached the dash over HTTPS (24 November, audit #1): without
    it a deployment behind TLS still lets the cookie travel in the clear on any plain-http request."""
    return f"{COOKIE}={tok}; Path=/; Max-Age={MAX_AGE}; HttpOnly; SameSite=Strict" + ("; Secure" if secure else "")


def clear_cookie() -> str:
    return f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"


def main(argv: list[str]) -> int:
    """`thorp login passkey [username]` mints a one-time passkey enrollment link; `remove`; `list`."""
    from nothingup.app.dash import passkey

    p = argparse.ArgumentParser(prog="thorp login", description="the dashboard's passkey login")
    sub = p.add_subparsers(dest="what", required=True)
    sp = sub.add_parser("passkey", help="mint a one-time passkey enrollment link (no password needed)")
    sp.add_argument("username", nargs="?", default="justin")
    sp.add_argument("--url", default="http://localhost:4321", help="dashboard base URL")
    sp.add_argument("--minutes", type=int, default=15, help="link lifetime in minutes")
    s = sub.add_parser("set", help="(legacy) set or replace a password login")
    s.add_argument("username", nargs="?", default="justin")
    s = sub.add_parser("remove", help="remove a login and its passkeys")
    s.add_argument("username")
    sub.add_parser("list", help="the usernames that can log in")
    a = p.parse_args(argv)
    if a.what == "passkey":
        from urllib.parse import urlparse

        ensure_user(a.username)
        tok = passkey.create_enrollment_token(a.username, ttl_seconds=a.minutes * 60)
        base = a.url.rstrip("/")
        host = (urlparse(base).hostname or "").lower()
        enroll_path = "/login" if host in ("localhost", "127.0.0.1", "::1") else "/settings"
        print(f"Passkey enrollment link for {a.username} (valid {a.minutes} min, single-use):")
        print(f"  {base}{enroll_path}?enroll={tok}")
        return 0
    if a.what == "set":
        pw = getpass.getpass(f"password for {a.username}: ")
        if pw != getpass.getpass("again: "):
            print("the two passwords differ; nothing changed", file=sys.stderr)
            return 1
        try:
            set_login(a.username, pw)
        except ValueError as e:
            print(f"needs {e}; nothing changed", file=sys.stderr)
            return 1
        print(f"{a.username} can log in; any browser logged in as {a.username} before is logged out")
        return 0
    if a.what == "remove":
        print("removed" if remove_login(a.username) else f"no login called {a.username}")
        return 0
    with store.session() as s:
        rows = s.execute(
            text(
                "select l.username, l.set_at, count(p.credential_id) as passkeys "
                "from public.dash_logins l "
                "left join public.dash_passkeys p on p.username = l.username "
                "group by l.username, l.set_at order by l.username"
            )
        ).all()
    for u, at, pk_count in rows:
        print(f"{u}  ({pk_count} passkey{'s' if pk_count != 1 else ''})  set {at:%Y-%m-%d %H:%M}")
    if not rows:
        print("no logins yet: thorp login passkey")
    return 0
