"""GitHub Actions-style declarative `pipeline.yaml` parser, linter, and serializer.

Security & provenance invariants:
  1. Zero arbitrary code execution: `run`, `shell`, `script`, `cmd`, and `exec` keys are rejected everywhere.
     Only vetted `nothingup/<connector>@v1` sources and `nothingup/<step>@v1` transforms are accepted.
  2. Strict SPDX licence gating: `licence_posture: commercial_clean` fails validation if any source declares
     Non-Commercial (`nc`), No-Derivatives (`nd`), or Copyleft (`gpl`/`agpl`) rights.
  3. Tokeniser-agnostic canonical output: every pipeline builds a cleaned, licence-stamped, decontaminated
     canonical `.jsonl` corpus first, then lazily shards `.npy` files for `tokenisers: [auto]` (matching
     whichever Nothing Up Byte-BPE or Hugging Face `AutoTokenizer` the attached run uses).
"""

from __future__ import annotations

from typing import Any

import yaml

FORBIDDEN_EXEC_KEYS: frozenset[str] = frozenset({"run", "shell", "script", "cmd", "exec", "command", "entrypoint"})

CONNECTOR_USES_TO_KIND: dict[str, str] = {
    "nothingup/openfda@v1": "openfda",
    "nothingup/clinical-trials@v1": "clinical_trials",
    "nothingup/pubmed-oa@v1": "pubmed_oa",
    "nothingup/hf-dataset@v1": "hf_dataset",
    "nothingup/github-docs@v1": "github_docs",
    "nothingup/url-feed@v1": "url_feed",
    "nothingup/uploads@v1": "upload",
    "nothingup/media-uploads@v1": "media_upload",
    "nothingup/azure-blob@v1": "azure_blob",
}
KIND_TO_CONNECTOR_USES: dict[str, str] = {v: k for k, v in CONNECTOR_USES_TO_KIND.items()}

ALLOWED_STEP_USES: frozenset[str] = frozenset(
    {
        "nothingup/pii-scrub@v1",
        "nothingup/decontaminate-8gram@v1",
        "nothingup/dedup-minhash@v1",
        "nothingup/image-normalise@v1",
        "nothingup/audio-normalise@v1",
        "nothingup/shard@v1",
    }
)

ALLOWED_MODALITIES: frozenset[str] = frozenset({"text", "image", "audio"})

COMMERCIAL_CLEAN_RIGHTS: frozenset[str] = frozenset(
    {
        "public-domain-us-gov",
        "public-domain",
        "cc0-1.0",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "odc-by",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "own-private",
        "own",
    }
)

FORBIDDEN_RIGHTS_SUBSTRINGS: tuple[str, ...] = ("-nd", "gpl", "agpl")
NON_COMMERCIAL_SUBSTRINGS: tuple[str, ...] = ("-nc", "non-commercial", "research-only")


class PipelineYamlError(ValueError):
    """Raised when a declarative `pipeline.yaml` document fails schema, security, or licence checks."""

    def __init__(self, message: str, *, field: str = "yaml") -> None:
        super().__init__(message)
        self.field = field


def _scan_forbidden_exec(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_s = str(k).strip().lower()
            here = f"{path}.{key_s}" if path else key_s
            if key_s in FORBIDDEN_EXEC_KEYS:
                raise PipelineYamlError(
                    f"Arbitrary code execution key `{here}` is forbidden. Use vetted `uses: nothingup/<name>@v1` steps only.",
                    field=here,
                )
            _scan_forbidden_exec(v, here)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_forbidden_exec(item, f"{path}[{idx}]")


def parse_pipeline_yaml(yaml_text: str) -> dict[str, Any]:
    """Parse and strictly validate a GitHub Actions-style `pipeline.yaml` into a `ContentPipelineRecord` draft."""
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        raise PipelineYamlError("Pipeline YAML is empty.", field="yaml")
    try:
        doc = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise PipelineYamlError(f"Invalid YAML syntax: {exc}", field="yaml") from exc
    if not isinstance(doc, dict):
        raise PipelineYamlError("Pipeline YAML root must be a mapping.", field="yaml")

    _scan_forbidden_exec(doc)

    name = str(doc.get("name") or "").strip()
    if not name:
        raise PipelineYamlError("Missing required top-level `name`.", field="name")

    licence_posture = str(doc.get("licence_posture") or "commercial_clean").strip().lower()
    if licence_posture not in ("commercial_clean", "research"):
        raise PipelineYamlError(
            "`licence_posture` must be `commercial_clean` or `research`.",
            field="licence_posture",
        )

    visibility = str(doc.get("visibility") or "private").strip().lower()
    if visibility not in ("private", "shared"):
        raise PipelineYamlError("`visibility` must be `private` or `shared`.", field="visibility")

    vertical = str(doc.get("vertical") or "other").strip().lower()
    if vertical not in ("robotics", "agriculture", "mining", "health", "other"):
        vertical = "other"

    wing = str(doc.get("wing") or "knowledge").strip().lower()
    if wing not in ("english", "knowledge", "skills", "conversation", "character"):
        wing = "knowledge"

    region = str(doc.get("region") or "GLOBAL").strip()[:32]
    destination = str(doc.get("destination") or "managed").strip()
    custom_hf_uri = None if destination == "managed" else destination

    raw_modalities = doc.get("modalities")
    modalities: list[str] = []
    if raw_modalities is not None:
        if not isinstance(raw_modalities, list) or not raw_modalities:
            raise PipelineYamlError("`modalities` must be a non-empty list of `text`, `image`, or `audio`.", field="modalities")
        for m in raw_modalities:
            ms = str(m).strip().lower()
            if ms not in ALLOWED_MODALITIES:
                raise PipelineYamlError(
                    f"Unsupported modality `{ms}` in `modalities`. Allowed: {', '.join(sorted(ALLOWED_MODALITIES))}.",
                    field="modalities",
                )
            if ms not in modalities:
                modalities.append(ms)
    else:
        modalities = ["text"]

    raw_sources = doc.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise PipelineYamlError("`sources` must be a non-empty list of `uses: nothingup/<connector>@v1` entries.", field="sources")

    sources: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_sources):
        if not isinstance(entry, dict):
            raise PipelineYamlError(f"`sources[{idx}]` must be a mapping.", field=f"sources[{idx}]")
        uses = str(entry.get("uses") or "").strip().lower()
        kind = CONNECTOR_USES_TO_KIND.get(uses)
        if not kind:
            allowed = ", ".join(sorted(CONNECTOR_USES_TO_KIND))
            raise PipelineYamlError(
                f"Unknown connector `{uses}` at `sources[{idx}].uses`. Allowed: {allowed}.",
                field=f"sources[{idx}].uses",
            )
        with_cfg = entry.get("with") if isinstance(entry.get("with"), dict) else {}
        rights = str(with_cfg.get("rights") or entry.get("rights") or "apache-2.0").strip().lower()

        if any(bad in rights for bad in FORBIDDEN_RIGHTS_SUBSTRINGS):
            raise PipelineYamlError(
                f"Source `sources[{idx}]` declares `{rights}` — No-Derivatives (ND) and GPL/AGPL sources are refused.",
                field=f"sources[{idx}].with.rights",
            )
        if licence_posture == "commercial_clean" and (
            any(nc in rights for nc in NON_COMMERCIAL_SUBSTRINGS) or rights not in COMMERCIAL_CLEAN_RIGHTS
        ):
            raise PipelineYamlError(
                f"Source `sources[{idx}]` declares `{rights}`, which violates `licence_posture: commercial_clean`. "
                "Switch `licence_posture` to `research` or replace the source.",
                field=f"sources[{idx}].with.rights",
            )
        if visibility == "shared" and rights in ("own", "own-private"):
            raise PipelineYamlError(
                f"Source `sources[{idx}]` uses private rights `{rights}` and cannot be published with `visibility: shared`.",
                field=f"sources[{idx}].with.rights",
            )

        src: dict[str, Any] = {
            "kind": kind,
            "label": str(entry.get("name") or with_cfg.get("label") or uses.split("/", 1)[1].split("@", 1)[0]),
            "rights": rights,
        }
        for k, v in with_cfg.items():
            if k not in ("rights", "label"):
                src[str(k)] = v
        sources.append(src)

    raw_steps = doc.get("steps")
    steps_out: list[dict[str, Any]] = []
    target_sizes: list[str] = ["auto"]
    if raw_steps is not None:
        if not isinstance(raw_steps, list):
            raise PipelineYamlError("`steps` must be a list of `uses: nothingup/<step>@v1` items.", field="steps")
        for idx, st in enumerate(raw_steps):
            if not isinstance(st, dict):
                raise PipelineYamlError(f"`steps[{idx}]` must be a mapping.", field=f"steps[{idx}]")
            uses = str(st.get("uses") or "").strip().lower()
            if uses not in ALLOWED_STEP_USES:
                raise PipelineYamlError(
                    f"Unsupported step `{uses}` at `steps[{idx}].uses`. Allowed: {', '.join(sorted(ALLOWED_STEP_USES))}.",
                    field=f"steps[{idx}].uses",
                )
            w = st.get("with") if isinstance(st.get("with"), dict) else {}
            if uses == "nothingup/shard@v1" and isinstance(w.get("tokenisers"), list) and w["tokenisers"]:
                target_sizes = [str(t).strip() for t in w["tokenisers"] if str(t).strip()]
            steps_out.append({"uses": uses, **({"with": w} if w else {})})
    else:
        steps_out = [
            {"uses": "nothingup/decontaminate-8gram@v1"},
            {"uses": "nothingup/shard@v1", "with": {"tokenisers": ["auto"]}},
        ]

    # Infer additional modalities from declared media connectors/fields/steps when not explicitly listed
    for s in sources:
        if s.get("image_field") and "image" not in modalities:
            modalities.append("image")
        if s.get("audio_field") and "audio" not in modalities:
            modalities.append("audio")
        if s.get("kind") == "media_upload":
            raw_m = s.get("modalities")
            parts = raw_m if isinstance(raw_m, list) else str(raw_m or "image").split(",")
            for part in parts:
                ms = str(part).strip().lower()
                if ms in ALLOWED_MODALITIES and ms not in modalities:
                    modalities.append(ms)
    for st in steps_out:
        if st.get("uses") == "nothingup/image-normalise@v1" and "image" not in modalities:
            modalities.append("image")
        if st.get("uses") == "nothingup/audio-normalise@v1" and "audio" not in modalities:
            modalities.append("audio")

    # Map `auto` to canonical + default 32k shard tag while preserving lazy HF tokeniser compatibility
    licence_id = str(doc.get("licence_id") or sources[0]["rights"])
    is_multimodal = any(m != "text" for m in modalities)
    return {
        "name": name,
        "vertical": vertical,
        "region": region,
        "wing": wing,
        "licence_id": licence_id,
        "licence_posture": licence_posture,
        "commercial_allowed": licence_posture == "commercial_clean",
        "visibility": visibility,
        "custom_hf_uri": custom_hf_uri,
        "target_sizes": target_sizes,
        "modalities": modalities,
        "canonical_format": "multimodal-jsonl" if is_multimodal else "jsonl",
        "lazy_tokeniser_sharding": "auto" in target_sizes,
        "sources": sources,
        "steps": steps_out,
    }


def pipeline_to_yaml(record: dict[str, Any]) -> str:
    """Serialize a `ContentPipelineRecord` into clean, readable `pipeline.yaml`."""
    sources_yaml: list[dict[str, Any]] = []
    for src in record.get("sources") or []:
        if not isinstance(src, dict):
            continue
        kind = str(src.get("kind") or "upload")
        uses = KIND_TO_CONNECTOR_USES.get(kind, "nothingup/uploads@v1")
        with_fields: dict[str, Any] = {}
        for k, v in src.items():
            if k in ("kind", "label") or v is None or v == "":
                continue
            with_fields[k] = v
        item: dict[str, Any] = {"uses": uses}
        if src.get("label"):
            item["name"] = str(src["label"])
        if with_fields:
            item["with"] = with_fields
        sources_yaml.append(item)

    tokenisers = record.get("target_sizes") or ["auto"]
    steps_yaml = record.get("steps") or [
        {"uses": "nothingup/decontaminate-8gram@v1"},
        {"uses": "nothingup/shard@v1", "with": {"tokenisers": tokenisers}},
    ]

    doc: dict[str, Any] = {
        "name": str(record.get("name") or "custom-domain-pack"),
        "region": str(record.get("region") or "GLOBAL"),
        "vertical": str(record.get("vertical") or "other"),
        "wing": str(record.get("wing") or "knowledge"),
        "licence_posture": "commercial_clean" if record.get("commercial_allowed", True) else "research",
        "visibility": str(record.get("visibility") or "private"),
        "destination": str(record.get("custom_hf_uri") or "managed"),
    }
    rec_modalities = record.get("modalities")
    if isinstance(rec_modalities, list) and any(m != "text" for m in rec_modalities):
        doc["modalities"] = [str(m) for m in rec_modalities]
    doc["sources"] = sources_yaml
    doc["steps"] = steps_yaml
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
