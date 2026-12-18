"""The run document's shape, and its version.

18 November (Justin: "a run shouldn't be yaml. it should json schema with versioning so we can track
versions"). The identity was already JSON: `train.canonical` sorts the settings and joins them with no
whitespace, and `run_id` hashes that. YAML was only the envelope. So this file does not touch identity.
It adds the two things the envelope could not carry:

    schema_version   which shape the document is written in, excluded from the hash like every label
    run.schema.json  the shape itself, so a malformed run refuses the queue instead of failing at step 40

**The rule.** The id tracks what the run *is*; the schema version tracks how the document is *written*.
A semantic change moves a value, and the id moves with it, which is the honest signal. A shape change —
a new optional block, a renamed wrapper — leaves the id alone, which is the point of versioning.

**The validator.** `jsonschema` is not a dependency of this project, and the subset the run schema needs
is small: type, required, properties, additionalProperties, enum, minimum, minLength, pattern, items,
minItems. This is that subset, and it says so rather than pretending to be a full implementation. A
schema keyword it does not know is ignored, which is what the specification asks for anyway.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

class SchemaError(ValueError):
    """A document that is not a run, or is a run of a shape this build does not read."""


@lru_cache(maxsize=1)
def schema() -> dict:
    from nothingup.kernel.spec import schema_dict

    return schema_dict()


def _is_type(value: Any, name: str) -> bool:
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "null":
        return value is None
    return True  # a type this subset does not police


def _validate(value: Any, rule: dict, path: str) -> None:
    want = rule.get("type")
    if want is not None:
        names = want if isinstance(want, list) else [want]
        if not any(_is_type(value, name) for name in names):
            raise SchemaError(f"{path}: expected {want}, got {type(value).__name__}")

    if "enum" in rule and value not in rule["enum"]:
        raise SchemaError(f"{path}: {value!r} is not one of {rule['enum']}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in rule and value < rule["minimum"]:
            raise SchemaError(f"{path}: {value} is below the minimum {rule['minimum']}")
        if "maximum" in rule and value > rule["maximum"]:
            raise SchemaError(f"{path}: {value} is above the maximum {rule['maximum']}")

    if isinstance(value, str):
        if "minLength" in rule and len(value) < rule["minLength"]:
            raise SchemaError(f"{path}: shorter than {rule['minLength']} characters")
        if "pattern" in rule and re.search(rule["pattern"], value) is None:
            raise SchemaError(f"{path}: {value!r} does not match {rule['pattern']}")

    if isinstance(value, dict):
        for required in rule.get("required", []):
            if required not in value:
                raise SchemaError(f"{path}: missing required `{required}`")
        props = rule.get("properties", {})
        for key, item in value.items():
            if key in props:
                _validate(item, props[key], f"{path}.{key}")
            elif rule.get("additionalProperties") is False:
                raise SchemaError(f"{path}: `{key}` is not a field of this schema")

    if isinstance(value, list):
        if "minItems" in rule and len(value) < rule["minItems"]:
            raise SchemaError(f"{path}: fewer than {rule['minItems']} items")
        items = rule.get("items")
        if items is not None:
            for i, item in enumerate(value):
                _validate(item, items, f"{path}[{i}]")


def validate(doc: dict, *, allow_legacy_muon: bool = False) -> None:
    from pydantic import ValidationError

    from nothingup.kernel.spec import RunSpec, format_validation_error

    if not isinstance(doc, dict):
        raise SchemaError(f"run: expected object, got {type(doc).__name__}")
    try:
        RunSpec.from_dict(doc, allow_legacy_muon=allow_legacy_muon)
    except ValidationError as e:
        raise SchemaError(format_validation_error(e)) from e


def legacy_muon_only(doc: dict) -> bool:
    """Whether allowing the old incomplete Muon block is the *only* schema problem with this doc.

    The loader uses this before deciding to let an existing run resume: a doc with any other
    shape error must still fail even if its run id is in the ledger.
    """
    if not isinstance(doc, dict):
        return False
    try:
        validate(doc)  # a valid new spec is not a legacy one
        return False
    except SchemaError:
        try:
            validate(doc, allow_legacy_muon=True)
        except SchemaError:
            return False
        return True


def validate_with(doc: Any, rule: dict, path: str = "doc") -> None:
    """The same subset, held against another schema of the house's (the passport's, 19 November). Raises
    SchemaError naming the first field that breaks it."""
    _validate(doc, rule, path)


def ensure(doc: dict, *, allow_legacy_muon: bool = False) -> dict:
    """Make a parsed document a run of this build: stamp the version, then hold it to the shape.

    The stamp is added in memory only; `canonical()` excludes it, so no id moves. A document from a
    newer schema is refused rather than half-read: a field this build does not understand is a field it
    would silently drop.
    """
    version = doc.get("schema_version")
    if version is None:
        doc["schema_version"] = SCHEMA_VERSION
    elif not isinstance(version, int) or version < 1:
        raise SchemaError(f"schema_version must be a positive integer, not {version!r}")
    elif version > SCHEMA_VERSION:
        raise SchemaError(f"the document is schema {version}; this build reads {SCHEMA_VERSION}")
    validate(doc, allow_legacy_muon=allow_legacy_muon)
    return doc


def read(path: str | Path) -> dict:
    """A document from a `.json` or a `.yaml` envelope. JSON is the format now; YAML still reads."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        return json.loads(text)
    import yaml  # only the legacy envelope needs it

    return yaml.safe_load(text)


def migrate(doc: dict) -> dict:
    """The same run in the new envelope: the version stamped, the shape checked, and the id proven.

    It refuses if the id would move. That refusal is the whole migration: a converter that changes what a
    run is has not converted it, it has replaced it.
    """
    from nothingup.kernel.spec import canonical, run_id

    before = run_id(doc)
    before_bytes = canonical(doc)
    ensure(doc)
    after = run_id(doc)
    after_bytes = canonical(doc)
    if before_bytes != after_bytes or before != after:
        raise SchemaError(f"migration would move the run id {before} -> {after}")
    return doc


def json_bytes(doc: dict) -> str:
    """The file the site and the trainers read: two-space JSON, a newline at the end."""
    return json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
