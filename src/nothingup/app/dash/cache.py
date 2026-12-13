"""The dashboard's one cache (phase 4a of docs/reports/server-py-refactor-plan.md, 19 November 2026).

Six hand-copied caches used to serve the last answer while a new one was computed, each with its own rules for locking,
errors and a cold start. Two things were wrong with them all. A computation that failed was swallowed: the page got the
old answer, or an empty one, with nothing logged and nothing to say how old it was (19 November, 08:19: twenty
minutes after a restart `/api/waters` answered with the copy from 06:23 the day before, and the refresh behind it
worked). And a failure was retried by every request, because the time of the last attempt was only written on success.

`cached(name, fn, ...)` is the one function. Its arguments are the rules the six copies differed in:

- `ttl`: seconds before an answer is stale. A stale answer is served while one refresh runs in the background.
- `wait`: what a cold start does. `None` waits for the computation (and raises what it raised); a number waits that
  long and then answers `fallback` (a value, or a function that makes one); `0` does not wait (see `warm`).
- `watch`: a path whose modification time makes the answer stale sooner than `ttl`.
- `keep`: where the copy lives. `"memory"`, `"file"` (`data/cache/<name>-v<N>.json`, written by a temporary file and
  `os.replace`, because `thorp dash --workers N` gives each worker its own memory and all of them the same files), or a
  `Store` (a pair of functions: the discoveries row in Postgres is one).
- `max_age`: how old a copy loaded from `keep` may be and still be shown as the answer after a restart. A copy older
  than that takes the cold path. The default is ten times `ttl` with a floor of ten minutes; `None` is no limit (the
  library pages, whose build takes a minute, keep theirs).

Three states that were one state, and what each answers:

- *Warm, the refresh failed:* the last good value, its `as_of` and the error. Logged once per failure, with the
  cache's name.
- *Cold, still computing:* the declared fallback (or the wait), marked as computing. Not an error.
- *Cold, failed:* `Unavailable`, which `asgi._answer` maps to 503 beside `TableNotBuilt` and `StoreDown`. A `StoreDown`
  from the computation passes through as itself, so the "store is down" answer the pages know stays as it is.

A failure backs off: no new attempt before `retry_after` (30 s) has passed.

How "old" and "failed" reach the page without changing any response body: the cache notes `as_of`, the error and
whether the answer is a fallback for the request being served (`notes`), and `asgi._answer`, which runs in the same
pool thread as the handler, sets `X-Thorp-As-Of`, `X-Thorp-Cache-Error` and `X-Thorp-Computing` from them.

`ttl_cache(key, seconds, fn, maxsize)` is for the keyed memos (a preset, a `runs=` string from the request): bounded,
and the oldest key goes first.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from nothingup.kernel import paths
from nothingup.viable.store import StoreDown

log = logging.getLogger("nothingup.app.dash.cache")

RETRY_AFTER = 30.0
_DEFAULT = object()


class Unavailable(Exception):
    """A cold cache whose computation failed: there is no answer, old or new. The dashboard answers 503."""

    def __init__(self, name: str, error: str):
        super().__init__(f"{name}: {error}")
        self.name = name
        self.error = error


# ---------------------------------------------------------------- where a copy is kept


class PreEncoded:
    """An answer already in its wire bytes (24 November, audit #2). A route may return one to answer without the
    response class walking the payload for NaN and serialising it again: `asgi._answer` turns it into a Response.
    Kept here, not in asgi, so `server.py` (a module of reads) does not import the web framework."""

    __slots__ = ("data", "media_type")

    def __init__(self, data: bytes, media_type: str = "application/json"):
        self.data, self.media_type = data, media_type


class Store:
    """Where a copy is kept between restarts and between workers: `load()` gives (value, seconds-since-epoch) or None;
    `save(value, at)` keeps one. A pair of functions is enough (`Store(load, save)`)."""

    def __init__(self, load: Callable[[], tuple | None], save: Callable[[object, float], None]):
        self.load, self.save = load, save


class FileStore(Store):
    """`data/cache/<name>-v<N>.json`: {"at", "value"}, written by a temporary file and `os.replace`. The version is
    part of the name (a superseded shape is another file). `legacy` is the old copy of the same cache, read (never
    written) when the new file does not exist yet, so a restart into this code does not start every page cold: its
    own age limit still applies. `legacy_wrapped` says it is {"at", "value"}; else the file is the value and its
    modification time the moment."""

    def __init__(self, name: str, version: int = 1, legacy: Path | Callable[[], Path] | None = None,
                 legacy_wrapped: bool = False):
        self.name, self.version, self._legacy, self._wrapped = name, version, legacy, legacy_wrapped

    def path(self) -> Path:
        return paths.data_dir() / "cache" / f"{self.name}-v{self.version}.json"

    def load(self):
        with contextlib.suppress(OSError, ValueError, KeyError):
            d = json.loads(self.path().read_text())
            return d["value"], float(d["at"])
        legacy = self._legacy() if callable(self._legacy) else self._legacy
        if legacy is not None:
            with contextlib.suppress(OSError, ValueError, KeyError):
                raw = json.loads(legacy.read_text())
                if self._wrapped:
                    return raw["value"], float(raw["at"])
                return raw, legacy.stat().st_mtime
        return None

    def save(self, value, at: float) -> None:
        p = self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"at": at, "value": value}, default=str))
        os.replace(tmp, p)


# ---------------------------------------------------------------- what a request noticed


_local = threading.local()


def begin() -> None:
    """Start noting for one request (the thread is reused by the pool: `asgi._answer` calls this first)."""
    _local.as_of = None
    _local.error = None
    _local.computing = False


def notes() -> dict:
    """What the cache told this request: `as_of` (the oldest answer served, seconds since the epoch, or None), the
    `error` of a refresh that failed behind it, and whether it was `computing` (a fallback, not an answer)."""
    return {"as_of": getattr(_local, "as_of", None), "error": getattr(_local, "error", None),
            "computing": bool(getattr(_local, "computing", False))}


def _note(as_of: float | None, error: str | None, computing: bool) -> None:
    if as_of is not None:
        old = getattr(_local, "as_of", None)
        _local.as_of = as_of if old is None else min(old, as_of)
    if error and not getattr(_local, "error", None):
        _local.error = error
    if computing:
        _local.computing = True


# ---------------------------------------------------------------- the entry and its own lock


class _Entry:
    """One cache's state. `lock` guards this entry only (24 November, audit #2): the process-wide `_LOCK` used to be
    held while `store.load()` read an 86 MB file or a Postgres row, so every other cached endpoint in the server
    stalled behind one slow read. `encoded` is the answer as JSON bytes, made once on each refresh, so a hot GET of a
    big payload does not walk it again to find a NaN or re-serialise it."""

    __slots__ = ("value", "has", "as_of", "busy", "error", "exc", "failed_at", "loaded", "thread", "encoded", "lock")

    def __init__(self):
        self.value = None
        self.has = False  # a value of None is not "no value": `has` says there is one
        self.as_of = 0.0
        self.busy = False
        self.error: str | None = None
        self.exc: Exception | None = None
        self.failed_at: float | None = None
        self.loaded = False  # the store has been asked once
        self.thread: threading.Thread | None = None
        self.encoded: bytes | None = None
        self.lock = threading.Lock()


# the registry only: taken to find or make an entry, never held during a computation or a store read
_LOCK = threading.Lock()
_ENTRIES: dict[str, _Entry] = {}


def clear() -> None:
    """Forget everything held in memory (tests; a store's own copy stays)."""
    with _LOCK:
        _ENTRIES.clear()
    with _TTL_LOCK:
        _TTL.clear()


def entry(name: str) -> _Entry | None:
    with _LOCK:
        return _ENTRIES.get(name)


def encoded(name: str) -> bytes | None:
    """The bytes of the entry's current answer, if they were made (the `encode` argument of `cached`/`warm`), else
    None. Read under the entry's own lock, so a refresh finishing another thread is seen whole."""
    e = entry(name)
    if e is None:
        return None
    with e.lock:
        return e.encoded


def value_of(name: str, default=None):
    """The current answer of the entry, or `default` when it has none yet (the entry's own lock)."""
    e = entry(name)
    if e is None:
        return default
    with e.lock:
        return e.value if e.has else default


def _entry_for(name: str) -> _Entry:
    with _LOCK:
        return _ENTRIES.setdefault(name, _Entry())


def _message(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _run(name: str, e: _Entry, fn, store: Store | None, encode=None) -> None:
    """The computation, in its own thread: the value (and its bytes, when the caller asks for them) or the failure is
    recorded, the copy kept, and the thread's ledger reader handed back (the one that opened it closes it)."""
    value, encoded, failure = None, None, None
    try:
        value = fn()
        if encode is not None:
            encoded = encode(value)
    except Exception as ex:  # noqa: BLE001 - recorded on the entry, logged, and raised again by whoever needs an answer
        failure = ex
    finally:
        with contextlib.suppress(Exception):
            from nothingup.viable.ledger import close_reader

            close_reader()
    at = time.time()
    if failure is not None:  # said before the entry stops being busy, so whoever sees it idle can find the line
        log.warning("cache %s: the refresh failed: %s", name, _message(failure), exc_info=failure)
    with e.lock:
        if failure is None:
            e.value, e.has, e.as_of, e.error, e.exc, e.failed_at, e.encoded = value, True, at, None, None, None, encoded
        else:
            e.error, e.exc, e.failed_at = _message(failure), failure, at
    if failure is None and store is not None:
        try:
            store.save(value, at)
        except Exception:  # noqa: BLE001 - a copy that cannot be kept is a log line, never a failed answer
            log.warning("cache %s: the copy could not be kept", name, exc_info=True)
    with e.lock:
        e.busy = False


def _start(name: str, e: _Entry, fn, store: Store | None, encode=None) -> threading.Thread:
    e.busy = True
    t = threading.Thread(target=_run, args=(name, e, fn, store, encode), daemon=True, name=f"cache-{name}")
    e.thread = t
    t.start()
    return t


def _adopt(e: _Entry, got, max_age: float | None) -> bool:
    """Take a copy from the store when it is younger than the one held and not over the age limit."""
    if not got:
        return False
    value, at = got
    if max_age is not None and time.time() - at > max_age:
        return False
    if e.has and at <= e.as_of:
        return False
    e.value, e.has, e.as_of, e.encoded = value, True, at, None
    return True


def _stale(e: _Entry, now: float, ttl: float, watch: Path | None) -> bool:
    if now - e.as_of > ttl:
        return True
    if watch is not None:
        with contextlib.suppress(OSError):
            return watch.stat().st_mtime > e.as_of
    return False


class _Answer:
    __slots__ = ("value", "has", "as_of", "busy", "error", "exc", "encoded")

    def __init__(self, e: _Entry):
        self.value, self.has, self.as_of = e.value, e.has, e.as_of
        self.busy, self.error, self.exc, self.encoded = e.busy, e.error, e.exc, e.encoded


def _load_into(e: _Entry, store: Store, max_age: float | None) -> None:
    """Ask the store for its copy *outside* the entry's lock (a store read is I/O: an 86 MB `json.loads`, a Postgres
    query), then take it under the lock. Two threads may both read; `_adopt` keeps the newer one."""
    got = store.load()
    with e.lock:
        _adopt(e, got, max_age)


def _serve(name, fn, ttl, store, max_age, watch, retry_after, wait, encode=None) -> _Answer:
    """One request's read of the cache: the state it is in, and (cold) what the computation it waited for gave."""
    e = _entry_for(name)
    now = time.time()
    with e.lock:
        cold_load = not e.has and not e.loaded and store is not None
        if cold_load:
            e.loaded = True
    if cold_load:
        _load_into(e, store, max_age)  # not under the lock, and not under the registry's
    with e.lock:
        now = time.time()
        backing_off = e.failed_at is not None and now - e.failed_at < retry_after
        stale = e.has and _stale(e, now, ttl, watch)
        reload = stale and store is not None and not e.busy
    if reload:
        _load_into(e, store, None)  # another worker may have refreshed it: its copy is shared
    with e.lock:
        now = time.time()
        backing_off = e.failed_at is not None and now - e.failed_at < retry_after
        if e.has:
            stale = _stale(e, now, ttl, watch)
            if stale and not e.busy and not backing_off:
                _start(name, e, fn, store, encode)
            return _Answer(e)
        # cold
        t = e.thread if e.busy else None
        if t is None and not backing_off:
            t = _start(name, e, fn, store, encode)
    if t is not None and wait != 0:
        t.join(wait)
    with e.lock:
        return _Answer(e)


def _failure(name: str, a: _Answer) -> Exception:
    if isinstance(a.exc, StoreDown):
        return a.exc
    return Unavailable(name, a.error or "no answer")


def encode_json(value) -> bytes:
    """The one wire encoding: NaN and infinity become null, anything json.dumps cannot take is str()-ed. The same
    bytes `asgi.FiniteJSONResponse.render` makes, computed once per cache refresh instead of once per request."""
    import math

    def finite(obj):
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: finite(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [finite(v) for v in obj]
        return obj

    return json.dumps(finite(value), default=str).encode()


def _store_of(name: str, keep, *, legacy=None, legacy_wrapped: bool = False, version: int = 1) -> Store | None:
    if keep == "memory" or keep is None:
        return None
    if keep == "file":
        return FileStore(name, version, legacy=legacy, legacy_wrapped=legacy_wrapped)
    return keep


def cached(name: str, fn, *, ttl: float, wait: float | None = None, fallback=None, watch: Path | None = None,
           keep: str | Store = "memory", max_age=_DEFAULT, retry_after: float = RETRY_AFTER,
           legacy=None, legacy_wrapped: bool = False, version: int = 1, encode=None):
    """`fn()`'s answer, from the cache named `name` (see the module's words for each argument). With `encode` the
    answer's bytes are made once per refresh too (`cached_bytes` returns them); the value is returned here."""
    store = _store_of(name, keep, legacy=legacy, legacy_wrapped=legacy_wrapped, version=version)
    limit = max(600.0, 10 * ttl) if max_age is _DEFAULT else max_age
    a = _serve(name, fn, ttl, store, limit, watch, retry_after, wait, encode)
    if a.has:
        _note(a.as_of, a.error, False)
        return a.value
    if a.error and not a.busy:  # cold, and the computation failed
        raise _failure(name, a)
    _note(None, None, True)  # cold and still computing: the fallback, said to be one
    return fallback() if callable(fallback) else fallback


def cached_bytes(name: str, fn, *, ttl: float, encode=encode_json, wait: float | None = None, fallback=None,
                 watch: Path | None = None, keep: str | Store = "memory", max_age=_DEFAULT,
                 retry_after: float = RETRY_AFTER, legacy=None, legacy_wrapped: bool = False,
                 version: int = 1) -> bytes:
    """`cached`, as its JSON bytes (24 November, audit #2): the payload is walked for NaN and serialised once per
    refresh, and every request after that returns the same bytes. For the big read endpoints, whose `render()` used
    to walk five million objects on every hit. A cold cache raises or answers `encode(fallback)` as `cached` does."""
    store = _store_of(name, keep, legacy=legacy, legacy_wrapped=legacy_wrapped, version=version)
    limit = max(600.0, 10 * ttl) if max_age is _DEFAULT else max_age
    a = _serve(name, fn, ttl, store, limit, watch, retry_after, wait, encode)
    if a.has:
        _note(a.as_of, a.error, False)
        return a.encoded if a.encoded is not None else encode(a.value)
    if a.error and not a.busy:
        raise _failure(name, a)
    _note(None, None, True)
    return encode(fallback() if callable(fallback) else fallback)


def warm(name: str, fn, ttl: float = 300.0, *, keep: str | Store = "file", max_age=None, legacy=None,
         legacy_wrapped: bool = False, version: int = 1, encode=None):
    """The warm endpoints' form (the library, the shelves, the audit): (value, busy, error), never waiting and never
    raising, because their pages read `computing` and `error` out of the answer. A cold start answers (None, True, None)
    at once. Their copy is kept on disk with no age limit by default: a build takes a minute."""
    store = _store_of(name, keep, legacy=legacy, legacy_wrapped=legacy_wrapped, version=version)
    a = _serve(name, fn, ttl, store, max_age, None, RETRY_AFTER, 0, encode)
    _note(a.as_of if a.has else None, a.error, not a.has and a.busy)  # no answer: its error is said too (2 Dec)
    return (a.value if a.has else None), a.busy, a.error


def warm_bytes(name: str, fn, ttl: float = 300.0, *, keep: str | Store = "file", max_age=None, legacy=None,
               legacy_wrapped: bool = False, version: int = 1, encode=encode_json):
    """`warm`, as its JSON bytes: (bytes | None, busy, error). `None` means there is no answer yet (the page reads its
    `computing`/`error` from the fallback the route answers). The big Library payloads use this."""
    store = _store_of(name, keep, legacy=legacy, legacy_wrapped=legacy_wrapped, version=version)
    a = _serve(name, fn, ttl, store, max_age, None, RETRY_AFTER, 0, encode)
    _note(a.as_of if a.has else None, a.error, not a.has and a.busy)  # no answer: its error is said too (2 Dec)
    if not a.has:
        return None, a.busy, a.error
    return (a.encoded if a.encoded is not None else encode(a.value)), a.busy, a.error


# ---------------------------------------------------------------- the keyed memos


_TTL: dict[object, OrderedDict] = {}
_TTL_LOCK = threading.Lock()


def ttl_cache(key, seconds: float, fn, maxsize: int = 128):
    """`fn()`, remembered for `seconds` under `key`. A key is a tuple whose first item names the cache (`("class_cards",
    preset, runs)`); each cache holds at most `maxsize` keys and drops the oldest. For answers keyed by what a request
    chose, which an unbounded dict grew with for ever. `fn` runs outside the lock, so two requests may both compute."""
    ns = key[0] if isinstance(key, tuple) else key
    now = time.time()
    with _TTL_LOCK:
        d = _TTL.setdefault(ns, OrderedDict())
        hit = d.get(key)
        if hit is not None and now - hit[0] < seconds:
            d.move_to_end(key)
            return hit[1]
    value = fn()
    with _TTL_LOCK:
        d = _TTL.setdefault(ns, OrderedDict())
        d[key] = (time.time(), value)
        d.move_to_end(key)
        while len(d) > maxsize:
            d.popitem(last=False)
    return value
