"""Factory user content pipelines & HPC script handlers, extracted from `dash.routes.factory`."""

from __future__ import annotations

from typing import Any

from nothingup.app.dash.routes._router import caller, is_local_mode

# ---------------------------------------------------------------- User Content & HF Shard Pipelines


def api_factory_pipelines_catalogue() -> dict[str, Any]:
    """Public catalogue of regional starter templates, connector schemas, licences, and shared community packs."""
    from nothingup.viable import content_pipelines

    cat = content_pipelines.catalogue()
    listed = content_pipelines.list_pipelines(None)
    return {**cat, "shared_packs": listed["shared"]}


def api_factory_pipelines() -> dict[str, Any]:
    """Logged-in user's own pipelines + community-shared HF shard packs."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        listed = content_pipelines.list_pipelines(None)
        return {"mine": [], "shared": listed["shared"], "login": True}
    listed = content_pipelines.list_pipelines(who)
    return {**listed, "username": who, "login": False}


def _pipeline_privileges(who: str) -> tuple[bool, bool]:
    """Return `(allow_local_files, allow_managed_identity)` for the caller."""
    if is_local_mode():
        return True, True
    from nothingup.app.dash import auth

    return False, bool(auth.is_operator(who))


def post_factory_pipelines_save(body: dict[str, Any]) -> dict[str, Any]:
    """Create or update a user-owned content pipeline."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    allow_local, allow_mi = _pipeline_privileges(who)
    try:
        pipeline = content_pipelines.save_pipeline(
            who,
            body or {},
            allow_local_files=allow_local,
            allow_managed_identity=allow_mi,
        )
        return {"ok": True, "pipeline": pipeline}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def _strip_untrusted_source_paths(obj: Any) -> Any:
    """Recursively remove any caller-supplied `source_path` or internal `_stage_root` keys from API payloads."""
    if isinstance(obj, dict):
        return {
            k: _strip_untrusted_source_paths(v)
            for k, v in obj.items()
            if k not in ("source_path", "_stage_root")
        }
    if isinstance(obj, list):
        return [_strip_untrusted_source_paths(v) for v in obj]
    return obj


def post_factory_pipelines_upload(body: dict[str, Any]) -> dict[str, Any]:
    """Attach an uploaded document (.txt/.md/.jsonl/.csv/.json) or binary media/zip bundle to a user-owned pipeline."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    safe_body = _strip_untrusted_source_paths(body or {})
    pid = str(safe_body.get("pipeline_id") or "").strip()
    filename = str(safe_body.get("filename") or "upload.txt").strip()
    content = str(safe_body.get("content") or "")
    content_b64 = str(safe_body.get("content_b64") or "").strip() or None
    caption = str(safe_body.get("caption") or "").strip()
    rights = str(safe_body.get("rights") or "own").strip()
    try:
        pipeline = content_pipelines.add_upload_to_pipeline(
            who,
            pipeline_id=pid,
            filename=filename,
            content=content,
            content_b64=content_b64,
            caption=caption,
            rights=rights,
        )
        return {"ok": True, "pipeline": pipeline}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def post_factory_pipelines_run(body: dict[str, Any]) -> dict[str, Any]:
    """Run a user-owned pipeline (`fetch -> scrub -> tokenise -> push to HF shard bucket`)."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    pid = str((body or {}).get("pipeline_id") or "").strip()
    hf_token = str((body or {}).get("hf_token") or "").strip() or None
    sync_mode = bool((body or {}).get("sync"))
    allow_local, allow_mi = _pipeline_privileges(who)
    try:
        if sync_mode:
            pipeline = content_pipelines.run_pipeline(
                who,
                pid,
                hf_token=hf_token,
                allow_local_files=allow_local,
                allow_managed_identity=allow_mi,
            )
        else:
            pipeline = content_pipelines.start_pipeline_background(
                who,
                pid,
                hf_token=hf_token,
                allow_local_files=allow_local,
                allow_managed_identity=allow_mi,
            )
        return {"ok": True, "pipeline": pipeline}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def post_factory_pipelines_delete(body: dict[str, Any]) -> dict[str, Any]:
    """Delete a user-owned pipeline."""
    from nothingup.viable import content_pipelines

    who = caller()
    if not who:
        return {"ok": False, "error": "log in first", "login": True}
    pid = str((body or {}).get("pipeline_id") or "").strip()
    try:
        res = content_pipelines.delete_pipeline(who, pid)
        return {"ok": True, **res}
    except (content_pipelines.PipelineError, content_pipelines.NotFound, PermissionError) as exc:
        return {"ok": False, "error": str(exc)}


def api_factory_hf_preflight(query: dict[str, Any]) -> dict[str, Any]:
    """Public Hugging Face Hub preflight: gated check, architecture compatibility, quotes, and commercialisation posture."""
    from nothingup.viable import hf_preflight

    repo_id = str((query or {}).get("repo") or (query or {}).get("repo_id") or "").strip()
    if not repo_id:
        return {"ok": True, "presets": hf_preflight.CURATED_HF_PRESETS}
    return hf_preflight.preflight_hf_repo(repo_id)


def post_factory_hf_request_support(body: dict[str, Any]) -> dict[str, Any]:
    """Record a support request for an unsupported Hugging Face model architecture."""
    from nothingup.viable import hf_preflight

    return hf_preflight.record_hf_support_request(caller(), body or {})


def post_factory_pipelines_yaml(body: dict[str, Any]) -> dict[str, Any]:
    """Validate/lint a declarative `pipeline.yaml` (or serialize a pipeline record to YAML)."""
    from nothingup.viable import pipeline_yaml

    action = str((body or {}).get("action") or "parse").strip().lower()
    if action == "export":
        rec = (body or {}).get("pipeline")
        if not isinstance(rec, dict):
            return {"ok": False, "error": "Provide a `pipeline` object to export."}
        return {"ok": True, "yaml": pipeline_yaml.pipeline_to_yaml(rec)}
    text = str((body or {}).get("yaml") or "")
    try:
        parsed = pipeline_yaml.parse_pipeline_yaml(text)
        return {"ok": True, "pipeline": parsed, "yaml": pipeline_yaml.pipeline_to_yaml(parsed)}
    except pipeline_yaml.PipelineYamlError as exc:
        return {"ok": False, "error": str(exc), "field": exc.field}


def api_factory_hpc_targets() -> dict[str, Any]:
    """Public metadata for NCI Gadi (PBS Pro) & Pawsey Setonix (Slurm / AMD MI250X ROCm) HPC queues & SU rates."""
    from nothingup.viable.s1_operations import hpc

    return {"ok": True, "targets": hpc.list_targets()}


def post_factory_hpc_script(body: dict[str, Any]) -> dict[str, Any]:
    """Generate a tailored PBS Pro (`voyage.pbs` for NCI Gadi) or Slurm (`voyage.slurm` for Pawsey Setonix) batch pack."""
    from nothingup.viable.s1_operations import hpc

    payload = body or {}
    target = str(payload.get("target") or "gadi")
    raw_spec = payload.get("spec")
    if isinstance(raw_spec, dict) and raw_spec:
        spec_doc = raw_spec
    else:
        spec_doc = hpc.starter_spec_for_class(
            str(payload.get("model_class") or "70m"),
            name=str(payload.get("name") or "") or None,
            target=target,
        )
    raw_devs = payload.get("devices")
    devs = int(raw_devs) if raw_devs not in (None, "") else None
    raw_hours = payload.get("walltime_hours")
    hours = float(raw_hours) if raw_hours not in (None, "") else 4.0
    pack = hpc.render_job_pack(
        spec_doc,
        target=target,
        project=str(payload.get("project") or ""),
        queue=str(payload.get("queue") or ""),
        devices=devs,
        walltime_hours=hours,
        sif_path=str(payload.get("sif_path") or ""),
    )
    return {"ok": True, **pack}


