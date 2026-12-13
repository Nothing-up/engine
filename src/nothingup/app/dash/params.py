"""The query parameters each GET route declares (24 November, audit #4).

`server._build_get_table`'s handlers read the flattened query (`q["run"]`, `q.get("limit", 20)`) and a missing key was
a `KeyError` mapped to a 500: a missing `run` on `/api/metrics` looked like a server bug, and `int(q["version"])` on a
word was a 500 too. This module is the one declaration of what each route's query holds, so

- `validate()` answers 422 with FastAPI's error shape for a missing required parameter or one of the wrong type,
  before the handler is called (and the KeyError that remains is a genuine bug, still a 500, still logged), and
- the app puts the same declaration in the OpenAPI schema as typed query parameters, so `frontend/src/types/api.gen.ts`
  gains the query types the routes already have at runtime.

Only the routes declared here are validated; a route not here behaves as before (its `q["..."]` a 500), which is why the
list is added a domain at a time. Required is `True` only for a parameter the handler has no default for.
"""

from __future__ import annotations

_TYPE_NAME = {str: "string", int: "integer", float: "number", bool: "boolean"}


class Invalid(Exception):
    """One or more query parameters are missing or of the wrong type: the route answers 422 with `errors`."""

    def __init__(self, errors: list[dict]):
        super().__init__("the query parameters are not valid")
        self.errors = errors


def _error(kind: str, name: str, msg: str, value=None) -> dict:
    return {"type": kind, "loc": ["query", name], "msg": msg, "input": value}


# path -> {parameter: (type, required)}. A parameter with a default in the handler is not required here: the
# declaration says what its type is, and the handler's default stands when it is absent.
PARAMS: dict[str, dict[str, tuple[type, bool]]] = {
    # the ledger: one voyage's readings
    "/api/metrics": {"run": (str, True), "names": (str, False), "points": (str, False)},
    "/api/evals": {"run": (str, True)},
    "/api/run": {"run": (str, True)},
    "/api/series": {"runs": (str, False), "metrics": (str, False)},
    "/api/climb": {"runs": (str, False)},
    "/api/experiment": {"prefix": (str, False)},
    # the library and its shelves
    "/api/library_summary": {"path": (str, True)},
    "/api/library_books": {"path": (str, True)},
    "/api/book": {"id": (str, True), "offset": (int, False), "length": (int, False), "research": (int, False)},
    "/api/selection": {"fitout": (str, True)},
    "/api/library_browse/books": {
        "q": (str, False), "kind": (str, False), "voice": (str, False), "language": (str, False),
        "source": (str, False), "collection": (str, False), "year_min": (int, False), "year_max": (int, False),
        "ogden": (float, False), "sort": (str, False), "offset": (int, False), "limit": (int, False),
    },
    "/api/library/plan": {
        "language": (str, False), "preset": (str, False), "from": (int, False), "to": (int, False),
        "min_words": (int, False),
    },
    "/api/library/room": {
        "wing": (str, True), "room": (str, True), "licence": (str, False), "by": (str, False), "land": (str, False),
        "language": (str, False),
        "year_min": (int, False), "year_max": (int, False), "q": (str, False),
    },
    "/api/library/room_books": {
        "wing": (str, True), "room": (str, False), "bookcase": (str, False), "licence": (str, False),
        "by": (str, False), "land": (str, False), "language": (str, False), "year_min": (int, False),
        "year_max": (int, False), "q": (str, False), "sort": (str, False), "order": (str, False), "offset": (int, False), "limit": (int, False),
    },
    "/api/wing": {"key": (str, False)},
    "/api/collection_books": {
        "list": (str, True), "offset": (int, False), "limit": (int, False),
        "q": (str, False), "sort": (str, False), "order": (str, False),
        "ctx": (str, False), "mode": (str, False), "packing": (str, False), "tokeniser": (str, False),
    },
    "/api/decisions": {"q": (str, False), "limit": (int, False), "offset": (int, False)},
    # the fleet: a class, a ship, a journey
    "/api/rung": {"preset": (str, True), "limit": (int, False)},
    "/api/waypoints": {"preset": (str, True), "limit": (int, False)},
    "/api/essay": {"name": (str, True)},
    "/api/voyage": {"key": (str, True)},
    "/api/expedition": {"key": (str, True)},
    "/api/trick": {"key": (str, True)},
    "/api/chain": {"key": (str, True)},
    "/api/table/transcript": {"run": (str, True)},
    "/api/table/guesses": {"run": (str, True), "text": (str, False), "k": (int, False), "mode": (str, False)},
    "/api/observation": {"expedition": (str, False)},
    "/api/at_sea": {"expedition": (str, False)},
    "/api/expedition_plan": {"key": (str, False)},
    "/api/passport_books": {"run": (str, True)},
    "/api/passport": {"run": (str, True)},
    "/api/voyage_page": {"run": (str, True)},
    "/api/passports": {"preset": (str, False)},
    "/api/competitor": {"model": (str, True)},
    "/api/thorp": {"ship": (str, True)},
    "/api/lab": {"lab": (str, True)},
    "/api/model-market": {},
    "/api/museum/text": {"key": (str, True)},
    # the sizes: the scorecard, the cards, the deck, the charters
    "/api/class_score": {"preset": (str, True), "runs": (str, False)},
    "/api/class_cards": {"preset": (str, True), "runs": (str, False)},
    "/api/class_best": {"preset": (str, True)},
    "/api/class_deck": {"preset": (str, True)},
    "/api/class_subjects": {"preset": (str, True)},
    "/api/class_shapes": {"preset": (str, True)},
    "/api/class_vs": {"preset": (str, True), "ref": (str, False), "voyage": (str, False), "runs": (str, False)},
    "/api/class_logic": {"preset": (str, True)},
    "/api/class_charters": {"preset": (str, True), "version": (int, False)},
    "/api/class_charter_read": {"preset": (str, True), "version": (str, False), "against": (str, False)},
    "/api/variant_groups": {"preset": (str, True), "version": (int, False)},
    "/api/ask_questions": {"preset": (str, True)},
    "/api/makeup": {"preset": (str, True)},
    "/api/watch": {"preset": (str, True), "sop": (str, False), "run": (str, False)},
    "/api/depth": {"preset": (str, False), "sop": (str, False)},
    "/api/wager": {"preset": (str, True)},
    "/api/star_points": {"preset": (str, False), "runs": (str, False)},
    "/api/scorecard": {"preset": (str, False), "runs": (str, False)},
    "/api/size_verdict": {"preset": (str, False)},
    "/api/suit_ratings": {"preset": (str, False), "runs": (str, False)},
    "/api/ladder_chaining": {"sop": (str, False), "runs": (str, False)},
    "/api/logic_relation": {"preset": (str, True), "relation": (str, True)},
    "/api/goal_ladder": {"size": (str, False)},
    "/api/fitouts": {"preset": (str, False)},
    # the settings, the chat, the drones
    "/api/settings": {"fresh": (str, False)},
    "/api/settings/perf": {"range": (str, False)},
    "/api/settings/cost": {"by": (str, False)},
    "/api/chat": {},
    "/api/chat/prompt": {"model": (str, False), "run": (str, False)},
    "/api/chat/threads": {
        "q": (str, False), "folder": (str, False), "saved": (str, False),
        "limit": (int, False), "offset": (int, False), "include_messages": (str, False),
    },
    "/api/chat/thread": {"id": (str, True)},
    "/api/tools/schemas": {"compact": (str, False)},
    "/api/tools/health": {"limit": (str, False)},
    "/api/memory/context": {"q": (str, False)},
    "/api/memory/list": {"retired": (str, False)},
    "/api/lms/read": {"events": (str, False)},
    "/api/heads": {"model": (str, False)},
    "/api/wiring": {"model": (str, False)},
    "/api/wiring/families": {"country": (str, False)},
    "/api/personas": {"model": (str, False)},
    "/api/knockout": {"model": (str, False)},
    "/api/drones": {"drone": (str, False)},
    "/api/drones/download": {"model": (str, False)},
    "/api/drones/task": {"id": (str, False)},
    "/api/lab_models": {"lab": (str, False)},
    "/api/lab_download": {"model": (str, False)},
    "/api/lab_model_tests": {"model": (str, False)},
    "/api/lab_model_queue": {"model": (str, False)},
    # the reach: one country's vendors, startups, notes
    "/api/vendors": {"country": (str, False)},
    "/api/startups": {"country": (str, False)},
    "/api/model_families": {"country": (str, False)},
    "/api/doc": {"key": (str, False)},
    "/api/governance/voice": {"provider": (str, False)},
    "/api/images": {},
    "/api/runs": {},
    "/api/leaderboard": {},
    "/api/fleet/leaderboard": {},
    "/api/ladder": {},
    "/api/records": {},
    "/api/language": {},
    "/api/factory/teaching/options": {
        "class_id": (str, False), "base_id": (str, False), "size": (str, False), "recipe": (str, False),
        "licence_posture": (str, False), "residency": (str, False),
    },
}


def _cast(kind: type, raw: str):
    if kind is str:
        return raw
    if kind is int:
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise ValueError("Input should be a valid integer, unable to parse string as an integer") from None
    if kind is float:
        try:
            return float(raw)
        except (TypeError, ValueError):
            raise ValueError("Input should be a valid number, unable to parse string as a number") from None
    if kind is bool:
        return raw.lower() in ("1", "true", "yes", "on")
    return raw


def validate(path: str, q: dict) -> dict:
    """The query with its declared parameters cast, or an `Invalid` carrying FastAPI's error shape. A parameter not
    declared is passed through as it came (the stdlib rule: the first value of a repeated one)."""
    spec = PARAMS.get(path)
    if not spec:
        return q
    out = dict(q)
    errors: list[dict] = []
    for name, (kind, required) in spec.items():
        if name not in q:
            if required:
                errors.append(_error("missing", name, "Field required"))
            continue
        if q[name] == "" and required:
            errors.append(_error("missing", name, "Field required"))
            continue
        try:
            out[name] = _cast(kind, q[name])
        except ValueError as e:
            errors.append(_error("int_parsing" if kind is int else "float_parsing", name, str(e), q[name]))
    if errors:
        raise Invalid(errors)
    return out


def openapi_parameters(path: str) -> list[dict]:
    """The declaration as OpenAPI `parameters`, so the generated types carry the query shape (and a client sending the
    wrong type is wrong before it reaches the server)."""
    spec = PARAMS.get(path)
    if not spec:
        return []
    return [
        {"name": name, "in": "query", "required": required, "schema": {"type": _TYPE_NAME.get(kind, "string")}}
        for name, (kind, required) in spec.items()
    ]
