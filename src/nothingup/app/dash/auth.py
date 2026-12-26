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
import re
import secrets
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from http.cookies import SimpleCookie

from sqlalchemy import text

from nothingup.viable import api_keys, mail, orgs, pricing, store

COOKIE = "thorp_login"
MAX_AGE = 30 * 24 * 3600
ITERATIONS = 600_000
OTP_TTL_SECONDS = 600
OTP_MAX_ATTEMPTS = 5
OTP_RATE_LIMIT = 5
OTP_RATE_WINDOW_SECONDS = 900
_TAX_ID_RE = re.compile(r"^[A-Za-z0-9 .-]{2,32}$")
_USERNAME_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_OTP_RATE_LOCK = threading.Lock()
_OTP_RATE_BUCKETS: dict[str, list[float]] = {}


class RateLimitError(RuntimeError):
    """Raised when an email or IP exceeds the OTP request rate limit (HTTP 429)."""

# The reads answered without the cookie: what the public edition (frontend/src/lib/edition.ts) needs. Anything under
# /api/ that is not here needs the login (24 November, audit #1: "unclassified = owner"). The public site keeps the
# leaderboard, the library, Masaq' Reach and the Information Network, Sleeper Service's museum, the decisions, the
# course and the public market; every one of these is a read of that material.
PUBLIC_GET: frozenset[str] = frozenset(
    {
        # health check and public factory descriptors
        "/api/health",
        "/api/factory/capabilities",
        "/api/factory/schema",
        "/api/flagship/claims",
        "/api/flagship/checkpoints",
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
        "/api/login/invite",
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
        "/api/library/search",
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
    "/api/decisions/", "/api/onboard/", "/api/charter-screen/",
    # the internet-facing member API (25 November): its GETs carry a bearer token and guard themselves, and the
    # routes answer only where thorp.mode is internet (a local dashboard 404s them)
    "/api/v1/",
)

_CHARTER_LIVE_STATUS_RE = re.compile(r"^/api/charter/[A-Za-z0-9_.-]+/live-status$")


def is_public_get(path: str) -> bool:
    """True when a GET answers without the cookie: an exact `PUBLIC_GET` path, or one of `PUBLIC_GET_PREFIXES`."""
    return path in PUBLIC_GET or path.startswith(PUBLIC_GET_PREFIXES) or bool(_CHARTER_LIVE_STATUS_RE.match(path))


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
        "/api/factory/slurm/config-preview",
        # logging in and out
        "/api/login",
        "/api/logout",
        "/api/login/email/request",
        "/api/login/email/verify",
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
        # allowlisted public MCP CORS relay (rate-limited, SSRF-guarded)
        "/api/mcp/public-proxy",
        # first-party zero-auth read-only MCP servers (CORS-open, rate-limited)
        "/api/mcp/nothingup",
        "/api/mcp/arxiv",
        # public Postgres-backed release-alert signup & 1-click unsubscribe
        "/api/public/release-alerts",
        "/api/public/release-alerts/unsubscribe",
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
OPERATOR_ROLES: frozenset[str] = frozenset({"sovereign", "operator", "auditor", "admin"})

ACCOUNT_GET: frozenset[str] = frozenset({
    "/api/login/passkeys",
    "/api/settings/training_quota",
    "/api/settings/api-keys",
    "/api/settings/billing-profile",
    "/api/partner/overview",
    "/api/factory/templates",
    "/api/factory/jobs",
    "/api/factory/teaching/jobs",
    "/api/factory/pipelines",
})

ACCOUNT_POST: frozenset[str] = frozenset({
    "/api/login/passkey/register/options",
    "/api/login/passkey/register/verify",
    "/api/login/passkey/delete",
    "/api/settings/api-keys",
    "/api/settings/api-keys/revoke",
    "/api/settings/billing-profile",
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

ACCOUNT_PREFIXES: tuple[str, ...] = ("/api/partner/",)


def is_operator_role(role: str | None) -> bool:
    """True when `role` is an operator/privileged role (`sovereign`, `operator`, `auditor`, `admin`)."""
    return str(role or "").strip().lower() in OPERATOR_ROLES


def is_operator(username: str | None) -> bool:
    """True when `username` holds an operator/privileged role in `public.dash_logins`."""
    if not username:
        return False
    return is_operator_role(str(user_profile(username).get("role") or ""))


def is_account_route(method: str, path: str) -> bool:
    """True for self-service account & partner portal routes any signed-in user may call."""
    m = method.upper()
    if path.startswith(ACCOUNT_PREFIXES):
        return True
    if m in ("GET", "HEAD"):
        return path in ACCOUNT_GET
    if m == "POST":
        return path in ACCOUNT_POST
    return False


def required_api_key_scope(method: str, path: str) -> str:
    """Which `public.api_keys.scope` (`inference`, `training`, or `full`) permits a bearer API key on `path`."""
    if path in ("/v1/models", "/v1/chat/completions", "/api/chat/stream") or path.startswith("/api/chat/"):
        return "inference"
    if (
        path.startswith("/api/factory/")
        or path.startswith("/api/runs")
        or path in ("/api/run", "/api/metrics", "/api/evals", "/api/queue", "/api/settings/training_quota")
    ):
        return "training"
    return "full"


def is_api_key_builder_route(method: str, path: str) -> bool:
    """True when a valid scoped `nu_...` API key from a builder/partner may access `path` in internet mode."""
    if path.startswith("/api/factory/lanes/") or path == "/api/factory/jobs/retry":
        return False
    if is_account_route(method, path):
        return True
    return path in ("/v1/models", "/v1/chat/completions", "/api/chat/stream") or path.startswith("/api/factory/")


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
                "select username, salt, hash, iterations, secret, role, monthly_credit_usd, "
                "sponsor_pool_id, email, billing_country, billing_tax_id "
                "from public.dash_logins where username = :u"
            ),
            {"u": username},
        ).mappings().first()
    val = dict(r) if r else None
    _LOGIN_ROW_CACHE[username] = (now, val)
    return dict(val) if val else None


def invalidate_cache(username: str | None = None) -> None:
    if username is None:
        _LOGIN_ROW_CACHE.clear()
    else:
        _LOGIN_ROW_CACHE.pop(username, None)


def user_profile(username: str | None) -> dict[str, object]:
    """Return role, email, org memberships, monthly training credit, and optional sponsor_pool_id for `username`."""
    from nothingup.viable import rbac

    if not username:
        return {
            "username": None,
            "email": None,
            "role": None,
            "role_label": None,
            "monthly_credit_usd": 0.0,
            "sponsor_pool_id": None,
            "orgs": [],
            "active_org_id": None,
        }
    r = _row(username)
    if not r:
        return {
            "username": username,
            "email": None,
            "role": "learner",
            "role_label": rbac.role_label("learner"),
            "monthly_credit_usd": 0.0,
            "sponsor_pool_id": None,
            "orgs": [],
            "active_org_id": None,
        }
    role = str(r.get("role") or "learner").strip().lower()
    role_default = rbac.monthly_quota_for_role(role)
    credit = float(r.get("monthly_credit_usd") or 0.0)
    if credit < role_default:
        credit = role_default
    user_orgs = orgs.list_user_orgs(username)
    dc_orgs = [o for o in user_orgs if o.get("kind") == "datacentre"]
    active_org_id = dc_orgs[0]["id"] if dc_orgs else (user_orgs[0]["id"] if user_orgs else None)
    return {
        "username": username,
        "email": str(r["email"]) if r.get("email") else None,
        "role": role,
        "role_label": rbac.role_label(role),
        "monthly_credit_usd": credit,
        "sponsor_pool_id": r.get("sponsor_pool_id"),
        "orgs": user_orgs,
        "active_org_id": active_org_id,
    }


def get_billing_profile(username: str) -> dict[str, str]:
    """Return `{country, tax_id}` for `username` from `public.dash_logins`."""
    r = _row(username, fresh=True)
    if not r:
        return {"country": "AU", "tax_id": ""}
    country = str(r.get("billing_country") or "AU").strip().upper() or "AU"
    tax_id = str(r.get("billing_tax_id") or "").strip()
    return {"country": country, "tax_id": tax_id}


def set_billing_profile(username: str, country: str, tax_id: str = "") -> dict[str, str]:
    """Validate 2-letter ISO country code + optional tax ID and persist on `public.dash_logins`."""
    cc = pricing.country_code(country)
    if not cc:
        raise ValueError("country must be a two-letter ISO code, such as AU, NZ or DE")
    tid = str(tax_id or "").strip()
    if tid and not _TAX_ID_RE.fullmatch(tid):
        raise ValueError("tax_id must be 2 to 32 letters, digits, spaces, dots or dashes")
    with store.session() as s:
        res = s.execute(
            text(
                "update public.dash_logins "
                "set billing_country = :cc, billing_tax_id = :tid "
                "where username = :u"
            ),
            {"cc": cc, "tid": tid, "u": username},
        )
        if not res.rowcount:
            raise LookupError(f"no login called {username}")
        s.execute(
            text("update public.accounts set country = :cc, tax_id = :tid where handle = :u"),
            {"cc": cc, "tid": tid or None, "u": username},
        )
        s.commit()
    _LOGIN_ROW_CACHE.pop(username, None)
    return {"country": cc, "tax_id": tid}


def _otp_rate_check(email: str, client_ip: str = "") -> None:
    now = time.monotonic()
    keys = [f"email:{email}"]
    if client_ip:
        keys.append(f"ip:{client_ip}")
    with _OTP_RATE_LOCK:
        for k in keys:
            recent = [t for t in _OTP_RATE_BUCKETS.get(k, []) if now - t < OTP_RATE_WINDOW_SECONDS]
            if len(recent) >= OTP_RATE_LIMIT:
                _OTP_RATE_BUCKETS[k] = recent
                raise RateLimitError("too many verification code requests; please wait a few minutes")
        for k in keys:
            recent = [t for t in _OTP_RATE_BUCKETS.get(k, []) if now - t < OTP_RATE_WINDOW_SECONDS]
            recent.append(now)
            _OTP_RATE_BUCKETS[k] = recent
        if len(_OTP_RATE_BUCKETS) > 4096:
            for k in [k for k, v in _OTP_RATE_BUCKETS.items() if not v][:1024]:
                _OTP_RATE_BUCKETS.pop(k, None)


def clear_otp_rate_limits() -> None:
    with _OTP_RATE_LOCK:
        _OTP_RATE_BUCKETS.clear()


def _hash_otp_code(code: str, salt: bytes) -> str:
    mac = hmac.new(salt, code.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{salt.hex()}:{mac}"


def _verify_otp_hash(code: str, stored: str) -> bool:
    try:
        salt_hex, expected_mac = stored.split(":", 1)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    actual = hmac.new(salt, code.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(actual, expected_mac)


def _derive_unique_username(s, email: str, requested: str | None = None) -> str:
    raw = str(requested or "").strip().lower() or email.split("@", 1)[0].lower()
    base = _USERNAME_CLEAN_RE.sub("-", raw).strip("-_")[:26]
    if len(base) < 2 or not base[0].isalnum():
        base = "u-" + (base or secrets.token_hex(3))
    candidate = base[:32]
    for _ in range(12):
        exists = s.execute(
            text("select exists (select 1 from public.dash_logins where lower(username) = lower(:u))"),
            {"u": candidate},
        ).scalar()
        if not exists:
            return candidate
        suffix = secrets.token_hex(2)
        candidate = f"{base[:27]}-{suffix}"
    return f"u-{secrets.token_hex(6)}"


def request_email_code(email: str, *, invite_token: str | None = None, client_ip: str = "") -> dict:
    """Generate and email a 6-digit OTP verification code (10m TTL, rate limited 5/15m)."""
    clean_email = orgs.clean_email(email)
    _otp_rate_check(clean_email, client_ip)

    invite_summary: dict | None = None
    invite_token_hash: str | None = None

    if invite_token and invite_token.strip():
        inv = orgs.lookup_invite(invite_token)
        if inv["email"].lower() != clean_email:
            raise ValueError("this invite was sent to a different email address")
        invite_token_hash = orgs.hash_token(invite_token)
        invite_summary = {"org_name": inv["org_name"], "org_id": inv["org_id"], "role": inv["role"]}
    else:
        pending = orgs.pending_invite_for_email(clean_email)
        if pending:
            invite_summary = {
                "org_name": pending["org_name"],
                "org_id": pending["org_id"],
                "role": pending["role"],
            }

    code = f"{secrets.randbelow(1_000_000):06d}"
    code_hash = _hash_otp_code(code, secrets.token_bytes(16))
    expires_at = datetime.now(UTC) + timedelta(seconds=OTP_TTL_SECONDS)

    with store.session() as s:
        recent_db = int(
            s.execute(
                text(
                    "select count(*)::int from public.email_otp_codes "
                    "where lower(email) = :e and created_at > now() - interval '15 minutes'"
                ),
                {"e": clean_email},
            ).scalar()
            or 0
        )
        if recent_db >= OTP_RATE_LIMIT:
            raise RateLimitError("too many verification code requests; please wait a few minutes")

        is_new = not bool(
            s.execute(
                text("select exists (select 1 from public.dash_logins where lower(email) = :e)"),
                {"e": clean_email},
            ).scalar()
        )
        s.execute(
            text(
                "update public.email_otp_codes set consumed_at = now() "
                "where lower(email) = :e and consumed_at is null"
            ),
            {"e": clean_email},
        )
        s.execute(
            text(
                "insert into public.email_otp_codes (email, code_hash, invite_token_hash, expires_at) "
                "values (:e, :h, :ith, :exp)"
            ),
            {"e": clean_email, "h": code_hash, "ith": invite_token_hash, "exp": expires_at},
        )
        s.commit()

    try:
        mail.send_login_code(clean_email, code, expires_minutes=OTP_TTL_SECONDS // 60)
    except Exception:
        # Never burn a rate-limit slot when transactional mail delivery fails
        with store.session() as s:
            s.execute(
                text("delete from public.email_otp_codes where lower(email) = :e and code_hash = :h"),
                {"e": clean_email, "h": code_hash},
            )
            s.commit()
        raise
    return {
        "sent": True,
        "expires_in": OTP_TTL_SECONDS,
        "is_new": is_new,
        "invite": invite_summary,
    }


def verify_email_code(
    email: str,
    code: str,
    *,
    username: str | None = None,
    invite_token: str | None = None,
) -> str:
    """Verify a 6-digit email OTP, create the account if new, accept invites, and return `username`."""
    clean_email = orgs.clean_email(email)
    clean_code = re.sub(r"\s+", "", str(code or "")).strip()
    if len(clean_code) != 6 or not clean_code.isdigit():
        raise ValueError("verification code must be 6 digits")

    explicit_invite: dict | None = None
    explicit_invite_hash: str | None = None
    if invite_token and invite_token.strip():
        explicit_invite = orgs.lookup_invite(invite_token)
        if explicit_invite["email"].lower() != clean_email:
            raise ValueError("this invite was sent to a different email address")
        explicit_invite_hash = orgs.hash_token(invite_token)

    with store.session() as s:
        otp = (
            s.execute(
                text(
                    "select id, code_hash, invite_token_hash, attempts, expires_at "
                    "from public.email_otp_codes "
                    "where lower(email) = :e and consumed_at is null "
                    "order by created_at desc limit 1 for update"
                ),
                {"e": clean_email},
            )
            .mappings()
            .first()
        )
        if not otp or otp["expires_at"] <= datetime.now(UTC) or int(otp["attempts"]) >= OTP_MAX_ATTEMPTS:
            raise PermissionError("verification code is invalid or expired")

        if not _verify_otp_hash(clean_code, str(otp["code_hash"])):
            next_attempts = int(otp["attempts"]) + 1
            if next_attempts >= OTP_MAX_ATTEMPTS:
                s.execute(
                    text(
                        "update public.email_otp_codes "
                        "set attempts = :a, consumed_at = now() where id = :id"
                    ),
                    {"a": next_attempts, "id": otp["id"]},
                )
            else:
                s.execute(
                    text("update public.email_otp_codes set attempts = :a where id = :id"),
                    {"a": next_attempts, "id": otp["id"]},
                )
            s.commit()
            raise PermissionError("verification code is invalid or expired")

        s.execute(
            text("update public.email_otp_codes set consumed_at = now() where id = :id"),
            {"id": otp["id"]},
        )
        otp_invite_hash = explicit_invite_hash or (str(otp["invite_token_hash"]) if otp["invite_token_hash"] else None)

        existing = (
            s.execute(
                text("select username from public.dash_logins where lower(email) = :e"),
                {"e": clean_email},
            )
            .mappings()
            .first()
        )
        if existing:
            resolved_user = str(existing["username"])
        else:
            pending_dc = False
            if explicit_invite and explicit_invite.get("org_kind") == "datacentre":
                pending_dc = True
            else:
                pending_dc = bool(
                    s.execute(
                        text(
                            "select exists ("
                            "  select 1 from public.org_invites i "
                            "  join public.orgs o on o.id = i.org_id "
                            "  where lower(i.email) = :e and o.kind = 'datacentre' "
                            "    and i.accepted_at is null and i.revoked_at is null and i.expires_at > now()"
                            ")"
                        ),
                        {"e": clean_email},
                    ).scalar()
                )
            new_role = "partner" if pending_dc else "builder"
            resolved_user = _derive_unique_username(s, clean_email, requested=username)
            s.execute(
                text(
                    "insert into public.dash_logins "
                    "(username, email, salt, hash, iterations, secret, role, monthly_credit_usd, "
                    " billing_country, billing_tax_id) "
                    "values (:u, :email, :salt, :hash, :it, :secret, :role, 0.0, 'AU', '')"
                ),
                {
                    "u": resolved_user,
                    "email": clean_email,
                    "salt": secrets.token_bytes(16),
                    "hash": secrets.token_bytes(32),
                    "it": ITERATIONS,
                    "secret": secrets.token_bytes(32),
                    "role": new_role,
                },
            )
        s.commit()

    orgs.accept_invites_for_verified_email(resolved_user, clean_email, invite_token_hash=otp_invite_hash)
    _LOGIN_ROW_CACHE.pop(resolved_user, None)
    return resolved_user


def request_api_key_user(authorization: str | None, method: str, path: str) -> dict | None:
    """Authenticate an `Authorization: Bearer nu_...` header and enforce scope for `(method, path)`."""
    raw_key = api_keys.extract_bearer_api_key(authorization)
    if not raw_key:
        return None
    req_scope = required_api_key_scope(method, path)
    return api_keys.verify_api_key(raw_key, required_scope=req_scope)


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
    """The login cookie. `SameSite=Lax` allows top-level link navigations while blocking cross-site POSTs;
    `Secure` is set when the browser reached the dash over HTTPS."""
    return f"{COOKIE}={tok}; Path=/; Max-Age={MAX_AGE}; HttpOnly; SameSite=Lax" + ("; Secure" if secure else "")


def clear_cookie() -> str:
    return f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"


def credentials_path():
    """Path to `~/.config/thorp/credentials.json` (override with `THORP_CREDENTIALS_PATH` or `NOTHINGUP_CREDENTIALS_PATH`)."""
    import os
    from pathlib import Path

    override = (os.environ.get("NOTHINGUP_CREDENTIALS_PATH") or os.environ.get("THORP_CREDENTIALS_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "thorp" / "credentials.json"


def save_cli_credentials(
    *,
    api_url: str,
    api_key: str,
    scope: str = "full",
    username: str | None = None,
    email: str | None = None,
) -> str:
    """Persist a scoped `nu_...` API key with mode 0600."""
    import json
    import os

    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "api_url": api_url.rstrip("/"),
        "api_key": api_key,
        "scope": scope,
        "username": username,
        "email": email,
        "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return str(path)


def _cli_post_json(url: str, body: dict, *, cookie: str = "") -> tuple[int, dict, str]:
    import json
    import urllib.error
    import urllib.request

    headers = {"Content-Type": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}"), resp.headers.get("Set-Cookie") or ""
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), ""


def _cli_login(argv: list[str]) -> int:
    import socket
    import webbrowser

    p = argparse.ArgumentParser(prog="nothingup login", description="authenticate the CLI and save a scoped API key")
    p.add_argument("--url", default=mail.site_url(), help="Nothing Up base URL (default: SITE_URL or https://nothingup.org)")
    p.add_argument("--email", default="", help="email address for 6-digit verification code sign-in")
    p.add_argument("--scope", choices=["full", "inference", "training"], default="full", help="API key scope")
    p.add_argument("--label", default=f"nothingup-cli ({socket.gethostname()})", help="API key label")
    p.add_argument("--browser", action="store_true", help="open /login?next=/settings/keys in the browser and paste an API key")
    p.add_argument("--no-browser", action="store_true", help="do not launch a web browser")
    a = p.parse_args(argv)
    base = a.url.rstrip("/")

    if a.browser:
        target = f"{base}/login?next=/settings/keys"
        print(f"Sign in and create a {a.scope!r} API key at:\n  {target}")
        if not a.no_browser:
            webbrowser.open(target)
        raw_key = getpass.getpass("Paste your nu_... API key: ").strip()
        if not raw_key.startswith("nu_"):
            print("error: expected an API key starting with nu_", file=sys.stderr)
            return 1
        saved = save_cli_credentials(api_url=base, api_key=raw_key, scope=a.scope)
        print(f"Saved credentials to {saved}")
        return 0

    email = (a.email or input("Email address: ")).strip().lower()
    if not email:
        print("error: email address is required", file=sys.stderr)
        return 1

    status, res, _ = _cli_post_json(f"{base}/api/login/email/request", {"email": email})
    if status != 200:
        print(f"error: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    print(f"Sent a 6-digit verification code to {email} (expires in {res.get('expires_in', 600) // 60} min).")
    code = input("6-digit verification code: ").strip()
    status, login_res, set_cookie_hdr = _cli_post_json(
        f"{base}/api/login/email/verify",
        {"email": email, "code": code},
    )
    if status != 200 or not set_cookie_hdr:
        print(f"error: {login_res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    session_cookie = set_cookie_hdr.split(";", 1)[0]
    status, key_res, _ = _cli_post_json(
        f"{base}/api/settings/api-keys",
        {"label": a.label, "scope": a.scope},
        cookie=session_cookie,
    )
    if status != 200 or not key_res.get("key"):
        print(f"error: {key_res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    saved = save_cli_credentials(
        api_url=base,
        api_key=str(key_res["key"]),
        scope=a.scope,
        username=login_res.get("username"),
        email=login_res.get("email") or email,
    )
    print(f"Signed in as {login_res.get('username') or email} and saved {a.scope!r} API key to {saved}")
    return 0


def main(argv: list[str]) -> int:
    """`nothingup login` (builder CLI auth), `passkey`, `set`, `remove`, `list`."""
    from nothingup.app.dash import passkey

    subcommands = {"cli", "passkey", "set", "remove", "list"}
    if not argv or (argv[0] not in subcommands and argv[0] not in ("-h", "--help")):
        return _cli_login(argv)
    if argv[0] == "cli":
        return _cli_login(argv[1:])

    p = argparse.ArgumentParser(prog="nothingup login", description="CLI authentication and passkey management")
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("cli", help="sign in with email OTP or browser and save a scoped API key")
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
