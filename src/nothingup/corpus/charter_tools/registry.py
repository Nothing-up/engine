"""Declarative manifest-driven Azure Blob upload and Postgres charter pack registration."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import text

from nothingup.corpus.charter_tools.hashing import sha256_file
from nothingup.viable import cloud_env


def _load_manifest(manifest_path: Path | str) -> dict[str, Any]:
    p = Path(manifest_path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Charter manifest must be a mapping: {p}")
    return data


def _upload_and_verify(ob: Any, local_path: Path, remote_key: str) -> dict[str, Any]:
    local_bytes = local_path.stat().st_size
    sha = sha256_file(local_path)
    ob.upload_file(local_path, remote_key)
    remote_bytes = int(ob.size(remote_key))
    if remote_bytes != local_bytes:
        raise RuntimeError(f"Byte mismatch for {remote_key}: local={local_bytes} remote={remote_bytes}")
    return {
        "key": remote_key,
        "local_bytes": local_bytes,
        "remote_bytes": remote_bytes,
        "sha256": sha,
    }


def upload_charter_assets(
    manifest_path: Path | str,
    *,
    base_dir: Path | str | None = None,
    store_obj: Any = None,
    receipt_path: Path | str | None = None,
    load_env: bool = True,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Upload megashard directories (manifest.json LAST) and single JSONL assets defined in a manifest."""
    if load_env and store_obj is None:
        cloud_env.ensure_pg_env(required=False)
    manifest = _load_manifest(manifest_path)
    root = Path(base_dir) if base_dir is not None else Path(manifest_path).resolve().parent
    if store_obj is None:
        from nothingup.kernel import object_store

        store_obj = object_store.open_store()

    emit = log or (lambda msg: print(msg, flush=True))
    ms_results: dict[str, dict[str, Any]] = {}
    for ms in manifest.get("megashards") or []:
        ms_dir = root / ms["local_dir"]
        ms_prefix = str(ms["remote_prefix"]).strip("/")
        if not ms_dir.is_dir():
            raise FileNotFoundError(f"Missing megashards dir: {ms_dir}")
        manifest_file = ms_dir / "manifest.json"
        if not manifest_file.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {ms_dir}")
        others = sorted(p for p in ms_dir.iterdir() if p.is_file() and p.name != "manifest.json")
        bucket: dict[str, Any] = {}
        for p in [*others, manifest_file]:
            rec = _upload_and_verify(store_obj, p, f"{ms_prefix}/{p.name}")
            bucket[p.name] = rec
            emit(f"UPLOADED + VERIFIED: {ms_prefix}/{p.name} ({rec['remote_bytes']:,} bytes)")
        ms_results[ms_prefix] = bucket

    single_results: dict[str, dict[str, Any]] = {}
    for item in manifest.get("sources") or []:
        local_p = root / item["local_path"]
        remote_key = str(item["remote_key"]).strip("/")
        if not local_p.is_file():
            raise FileNotFoundError(f"Missing source file: {local_p}")
        rec = _upload_and_verify(store_obj, local_p, remote_key)
        single_results[remote_key] = rec
        emit(f"UPLOADED + VERIFIED: {remote_key} ({rec['remote_bytes']:,} bytes, sha256={rec['sha256'][:16]}...)")

    receipt = {"megashards": ms_results, "sources": single_results}
    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _upsert_corpus_build(session: Any, entry: dict[str, Any]) -> None:
    session.execute(
        text(
            "insert into library.corpus_builds "
            "(id, name, kind, asset_uri, asset_prefix, manifest_uri, sha256, tokens, documents) "
            "values (:id, :name, :kind, :asset_uri, :asset_prefix, :manifest_uri, :sha256, :tokens, :documents) "
            "on conflict (id) do update set "
            "name = excluded.name, kind = excluded.kind, asset_uri = excluded.asset_uri, "
            "asset_prefix = excluded.asset_prefix, manifest_uri = excluded.manifest_uri, "
            "sha256 = excluded.sha256, tokens = excluded.tokens, documents = excluded.documents"
        ),
        {
            "id": str(entry["id"]),
            "name": str(entry.get("name") or entry["id"]),
            "kind": str(entry.get("kind") or "sft"),
            "asset_uri": str(entry.get("asset_uri") or ""),
            "asset_prefix": str(entry.get("asset_prefix") or ""),
            "manifest_uri": str(entry.get("manifest_uri") or ""),
            "sha256": str(entry.get("sha256") or ""),
            "tokens": int(entry.get("tokens") or 0),
            "documents": int(entry.get("documents") or 0),
        },
    )


def register_charter_packs(
    manifest_path: Path | str,
    *,
    dry_run: bool = False,
    load_env: bool = True,
    session_factory: Callable[[], Any] | None = None,
    store_obj: Any = None,
    catalogue: Any = None,
    charter_arms_mod: Any = None,
    charter_stages_mod: Any = None,
    charter_store_mod: Any = None,
    receipt_path: Path | str | None = None,
) -> dict[str, Any]:
    """Register `library.corpus_builds` rows and charter stage arms declaratively from a manifest.

    Uses `cloud_env.ensure_pg_env()` when `load_env=True` and `dry_run=False`.
    """
    manifest = _load_manifest(manifest_path)
    builds = list(manifest.get("corpus_builds") or [])
    arms = list(manifest.get("arms") or [])
    size = str(manifest.get("size") or "100m")
    version = int(manifest.get("version") or 1)

    if dry_run:
        return {
            "dry_run": True,
            "size": size,
            "version": version,
            "corpus_builds": [b["id"] for b in builds],
            "arms": [a["arm_key"] for a in arms],
        }

    if load_env and session_factory is None:
        cloud_env.ensure_pg_env(required=True)

    registered_builds: list[str] = []
    if builds:
        if session_factory is None:
            from nothingup.viable import store

            session_factory = store.session
        with session_factory() as s:
            for b in builds:
                _upsert_corpus_build(s, b)
                registered_builds.append(str(b["id"]))

    registered_arms: dict[str, Any] = {}
    if arms:
        from nothingup.kernel import object_store, train_torch
        from nothingup.kernel import spec as spec_mod
        from nothingup.viable import charter_arms as default_arms
        from nothingup.viable import charter_render as R
        from nothingup.viable import charter_stages as default_stages
        from nothingup.viable import charter_store as default_cs
        from nothingup.viable.s1_operations import store_preflight

        ob = store_obj if store_obj is not None else object_store.open_store()
        cat = catalogue if catalogue is not None else R.Catalogue.load()
        c_arms = charter_arms_mod if charter_arms_mod is not None else default_arms
        c_stages = charter_stages_mod if charter_stages_mod is not None else default_stages
        c_store = charter_store_mod if charter_store_mod is not None else default_cs

        for arm in arms:
            arm_key = str(arm["arm_key"])
            stage_num = int(arm["stage"])
            seed = int(arm.get("seed", 46))
            sets = dict(arm["sets"])
            st = c_stages.stage(size, version, stage_num)
            built = c_arms._staged_spec(cat, size, version, st, arm_key, seed, sets)
            spec_mod.RunSpec.from_dict(built)
            train_torch.refuse_unsupported(built)
            issues = store_preflight.check_voyage_assets(built, store_obj=ob)
            if issues:
                raise RuntimeError(f"Asset preflight failed for {arm_key}: {issues}")
            if arm.get("replace_unlaunched", True):
                try:
                    c_store.arm(size, arm_key)
                except Exception:  # noqa: BLE001
                    pass
                else:
                    c_arms.drop_arm(size, arm_key)
            c_arms.add_arm(
                size,
                arm_key,
                sets=sets,
                proves=list(arm.get("proves") or []),
                kind=str(arm.get("kind") or "experiment"),
                seeds=list(arm.get("seeds") or [seed]),
                version=version,
                name=str(arm.get("name") or arm_key),
                why=str(arm.get("why") or ""),
                expect=str(arm.get("expect") or ""),
                token_cap=int(arm["token_cap"]) if arm.get("token_cap") is not None else None,
                spend_cap=float(arm["spend_cap"]) if arm.get("spend_cap") is not None else None,
            )
            registered_arms[arm_key] = {"stage": stage_num, "seed": seed, "issues": issues}

    result = {
        "dry_run": False,
        "size": size,
        "version": version,
        "corpus_builds": registered_builds,
        "arms": registered_arms,
    }
    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
