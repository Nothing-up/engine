"""Versioned charter stages and generated launch rows (18 December 2026).

A stage is the whole recipe for one part of a charter: model, tokeniser, optimiser, phases,
data, evals, checkpoint policy and seed.  A later stage also names the checkpoint/run it starts
from.  The database's ``fleet.create_launch_row`` is the one writer of launch rows; this module
is the Python entry point and the importer for the locked flagship design.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from sqlalchemy import text

from nothingup.kernel.rl_settings import unread_settings
from nothingup.kernel.spec import MUON_NAMES, MUON_REQUIRED, RunSpec, canonical
from nothingup.kernel.train_common import phase_stream_problems, strip_unsupported_phase_settings
from nothingup.viable import charter_store as S
from nothingup.viable import store

# The Option C 100M hull's complete Muon block (scratch_planner.synthesize_hull(100_000_000)).
# The locked JSON named AdamW+Muon without settings; importing completes the block for approval. Justin,
# 18 December 2026: the Ned Kelly template's values (rms_match wants an AdamW-sized rate, not 0.02).
LOCKED_100M_MUON = {
    "lr": 0.002,
    "momentum": 0.95,
    "weight_decay": 0.05,
    "decoupled_wd": True,
    "rms_match": True,
}

# Settings that may legitimately differ between a generated launch and the box's copy without
# changing what the run is.  They are removed before comparing the rest of the recipe.
MACHINE_SETTINGS = (
    "execution",
    "optim.micro_batch",
    "gpu",
    "cards",
    "provider",
    "residency",
)

_MODEL_JSON = (
    "jsonb_strip_nulls(jsonb_build_object("
    "'family', s.model_family, 'backend', s.model_backend, 'preset', s.model_preset, "
    "'layers', s.model_layers, 'width', s.model_width, 'heads', s.model_heads, "
    "'kv_heads', s.model_kv_heads, 'head_dim', s.model_head_dim, 'ffn_ratio', s.model_ffn_ratio, "
    "'context', s.model_context, 'feed_forward', s.model_feed_forward, 'norm', s.model_norm, "
    "'positions', s.model_positions, 'qk_norm', s.model_qk_norm, "
    "'value_residual', s.model_value_residual, 'attn_gate', s.model_attn_gate, "
    "'doc_mask', s.model_doc_mask, 'mtp', s.model_mtp, 'layout', s.model_layout))"
)


def _model_columns(model: dict) -> dict:
    return {
        "model_family": model.get("family"),
        "model_backend": model.get("backend"),
        "model_preset": model.get("preset"),
        "model_layers": model.get("layers"),
        "model_width": model.get("width"),
        "model_heads": model.get("heads"),
        "model_kv_heads": model.get("kv_heads"),
        "model_head_dim": model.get("head_dim"),
        "model_ffn_ratio": model.get("ffn_ratio"),
        "model_context": model.get("context"),
        "model_feed_forward": model.get("feed_forward"),
        "model_norm": model.get("norm"),
        "model_positions": model.get("positions"),
        "model_qk_norm": model.get("qk_norm"),
        "model_value_residual": model.get("value_residual"),
        "model_attn_gate": model.get("attn_gate"),
        "model_doc_mask": model.get("doc_mask"),
        "model_mtp": model.get("mtp"),
        "model_layout": json.dumps(model.get("layout") or []),
    }


DEFAULT_100M_HARDWARE_PROFILES: dict[int, dict[str, object]] = {
    1: {"gpu": "RTX 5090", "cards": 4, "max_usd_per_hr": 3.20, "spend_cap_usd": 240.0},
    2: {"gpu": "RTX 5090", "cards": 4, "max_usd_per_hr": 3.20, "spend_cap_usd": 80.0},
    3: {"gpu": "RTX 5090", "cards": 2, "max_usd_per_hr": 1.80, "spend_cap_usd": 40.0},
    4: {"gpu": "RTX 5090", "cards": 2, "max_usd_per_hr": 1.80, "spend_cap_usd": 40.0},
    5: {"gpu": "RTX 5090", "cards": 1, "max_usd_per_hr": 0.90, "spend_cap_usd": 20.0},
    6: {"gpu": "RTX 5090", "cards": 1, "max_usd_per_hr": 0.90, "spend_cap_usd": 15.0},
    7: {"gpu": "RTX 5090", "cards": 2, "max_usd_per_hr": 1.80, "spend_cap_usd": 40.0},
}


def hardware_profile(stage_row: dict | None) -> dict[str, object]:
    """Extract normalized per-stage hardware and spend defaults from a `fleet.charter_stages` row."""
    row = stage_row if isinstance(stage_row, dict) else {}
    gpu_raw = row.get("gpu")
    gpu = str(gpu_raw).strip() if gpu_raw not in (None, "") else None
    cards_raw = row.get("cards")
    cards = int(cards_raw) if cards_raw not in (None, "") else None
    if cards is not None and cards < 1:
        raise ValueError(f"charter stage cards must be >= 1, got {cards!r}")
    max_hr_raw = row.get("max_usd_per_hr")
    max_usd_per_hr = float(max_hr_raw) if max_hr_raw not in (None, "") else None
    if max_usd_per_hr is not None and max_usd_per_hr <= 0:
        raise ValueError(f"charter stage max_usd_per_hr must be > 0, got {max_usd_per_hr!r}")
    cap_raw = row.get("spend_cap_usd")
    spend_cap_usd = float(cap_raw) if cap_raw not in (None, "") else None
    if spend_cap_usd is not None and spend_cap_usd <= 0:
        raise ValueError(f"charter stage spend_cap_usd must be > 0, got {spend_cap_usd!r}")
    return {
        "gpu": gpu,
        "cards": cards,
        "max_usd_per_hr": max_usd_per_hr,
        "spend_cap_usd": spend_cap_usd,
    }


def stage_cost_summary(charter: str, version: int) -> dict[str, object]:
    """Compute per-stage and total USD spent and USD per billion tokens for a charter version."""
    key = S.key_of(charter)
    stage_rows = store.rows(
        "select ordinal, name, gpu, cards, max_usd_per_hr, spend_cap_usd "
        "from fleet.charter_stages where charter = :c and version = :v order by ordinal",
        c=key,
        v=int(version),
    )
    run_rows = store.rows(
        "with run_spend as ("
        "  select run_id, sum(coalesce((detail->>'cost')::double precision, 0.0)) as cost_usd "
        "  from metasystem.s3_spend_events "
        "  where event = 'released' and run_id is not null "
        "  group by run_id"
        ") "
        "select r.charter_stage, "
        "       coalesce(rs.cost_usd, 0.0) as cost_usd, "
        "       coalesce(r.tokens_seen, 0) as tokens "
        "from fleet.runs r "
        "left join run_spend rs on rs.run_id = r.run_id "
        "where r.charter_key = :c and r.charter_version = :v",
        c=key,
        v=int(version),
    )
    agg: dict[int, dict[str, float]] = {}
    for r in run_rows:
        st_raw = r.get("charter_stage")
        if st_raw is None:
            continue
        ordinal = int(st_raw)
        bucket = agg.setdefault(ordinal, {"runs": 0.0, "usd_spent": 0.0, "tokens": 0.0})
        bucket["runs"] += 1.0
        cost = r.get("cost_usd")
        if cost is not None:
            bucket["usd_spent"] += float(cost)
        toks = r.get("tokens")
        if toks is not None:
            bucket["tokens"] += float(toks)

    out_stages: list[dict[str, object]] = []
    total_usd = 0.0
    total_tokens = 0.0
    total_cap = 0.0
    seen_ordinals: set[int] = set()
    for sr in stage_rows:
        ordinal = int(sr["ordinal"])
        seen_ordinals.add(ordinal)
        hw = hardware_profile(sr)
        b = agg.get(ordinal, {"runs": 0.0, "usd_spent": 0.0, "tokens": 0.0})
        usd = b["usd_spent"]
        toks = b["tokens"]
        cap = hw["spend_cap_usd"]
        if isinstance(cap, float):
            total_cap += cap
        total_usd += usd
        total_tokens += toks
        out_stages.append({
            "ordinal": ordinal,
            "name": sr.get("name"),
            **hw,
            "runs": int(b["runs"]),
            "tokens": int(toks),
            "usd_spent": round(usd, 4),
            "usd_per_billion_tokens": round((usd / (toks / 1e9)), 4) if toks > 0 else None,
        })
    for ordinal in sorted(set(agg) - seen_ordinals):
        b = agg[ordinal]
        total_usd += b["usd_spent"]
        total_tokens += b["tokens"]
        out_stages.append({
            "ordinal": ordinal,
            "name": f"stage-{ordinal}",
            "gpu": None,
            "cards": None,
            "max_usd_per_hr": None,
            "spend_cap_usd": None,
            "runs": int(b["runs"]),
            "tokens": int(b["tokens"]),
            "usd_spent": round(b["usd_spent"], 4),
            "usd_per_billion_tokens": round((b["usd_spent"] / (b["tokens"] / 1e9)), 4) if b["tokens"] > 0 else None,
        })
    usd_per_b = round((total_usd / (total_tokens / 1e9)), 4) if total_tokens > 0 else None
    return {
        "charter": key,
        "version": int(version),
        "stages": out_stages,
        "total_usd_spent": round(total_usd, 4),
        "total_tokens": int(total_tokens),
        "total_spend_cap_usd": round(total_cap, 4),
        "usd_per_billion_tokens": usd_per_b,
        "total_usd_per_b_tokens": usd_per_b,
    }


def verify_stage_corpus_sha256(stage_row: dict | None, corpus_build_row: dict | None) -> list[str]:
    """Return integrity errors if both the stage's `rl.prompts_sha256` and `corpus_build.sha256` exist and differ."""
    st = stage_row if isinstance(stage_row, dict) else {}
    cb = corpus_build_row if isinstance(corpus_build_row, dict) else {}
    cb_sha = str(cb.get("sha256") or "").strip().lower()
    rl = st.get("rl")
    if isinstance(rl, str):
        try:
            rl = json.loads(rl)
        except ValueError:
            rl = None
    rl_sha = str((rl or {}).get("prompts_sha256") or "").strip().lower() if isinstance(rl, dict) else ""
    if cb_sha and rl_sha and cb_sha != rl_sha:
        stage_name = st.get("name") or st.get("ordinal") or "unknown"
        cb_id = cb.get("id") or st.get("corpus_build_id") or "unknown"
        return [
            f"stage {stage_name!r} corpus SHA-256 mismatch: rl.prompts_sha256={rl_sha[:16]} "
            f"!= library.corpus_builds[{cb_id!r}].sha256={cb_sha[:16]}"
        ]
    return []


def stages(size: str, version: int) -> list[dict]:
    rows = store.rows(
        "select s.*, " + _MODEL_JSON + " as model, "
        "jsonb_build_object('id', t.id, 'kind', t.kind, 'vocab', t.vocab_size, "
        "'symbols', t.symbols, 'byte_fallback', t.byte_fallback) as tokeniser "
        "from fleet.charter_stages s left join library.tokenisers t on t.id = s.tokeniser_id "
        "where s.charter = :c and s.version = :v order by s.ordinal",
        c=S.key_of(size),
        v=int(version),
    )
    for r in rows:
        for k in ("model", "tokeniser", "optim", "phases", "data", "eval", "checkpoint", "rl"):
            if isinstance(r.get(k), str):
                r[k] = json.loads(r[k])
    return rows


def stage(size: str, version: int, ordinal: int) -> dict:
    r = store.one(
        "select s.*, " + _MODEL_JSON + " as model, "
        "jsonb_build_object('id', t.id, 'kind', t.kind, 'vocab', t.vocab_size, "
        "'symbols', t.symbols, 'byte_fallback', t.byte_fallback) as tokeniser "
        "from fleet.charter_stages s left join library.tokenisers t on t.id = s.tokeniser_id "
        "where s.charter = :c and s.version = :v and s.ordinal = :o",
        c=S.key_of(size),
        v=int(version),
        o=int(ordinal),
    )
    if not r:
        raise KeyError(f"the {size} charter version {version} has no stage {ordinal}")
    for k in ("model", "tokeniser", "optim", "phases", "data", "eval", "checkpoint", "rl"):
        if isinstance(r.get(k), str):
            r[k] = json.loads(r[k])
    return r


def _complete_muon(optim: dict) -> dict:
    """Fill only the missing Muon settings so the locked JSON is a complete, launchable recipe."""
    out = copy.deepcopy(optim)
    if out.get("name") in MUON_NAMES:
        muon = out.get("muon") if isinstance(out.get("muon"), dict) else {}
        for key in MUON_REQUIRED:
            if muon.get(key) is None:
                muon[key] = LOCKED_100M_MUON[key]
        out["muon"] = muon
    return out


# Justin, 18 December 2026: corrections to the locked 100M file, made at import and named in the draft's note.
RL_FILES = "az://thorp-shards/sources/mcp-100m-v2"  # where rented boxes will read them; nothing is there until uploaded
SIMPO_FILE = ("stage4_dpo_15k.jsonl", "e076b77f6bfd0f9db2444ae58cc1e9d1a6dbd6499ec1d7db1a6bb40b27d88c87", 15_000)
DRILLS_FILE = ("rlvr_100m_pack_10k.jsonl", "4436f8b293ea7ba748fcc98437e95bcaf04982119eba418f4703cd0ffad3dce6", 10_000)
SFT_FILE = ("stage4_sft_300m.jsonl", "c2bd7603ecab9eee8f59b4477b6544f7178fbbe106856ded0b923b40726f7281", 344_613)
SIMPO_MAX_TOKENS = 1152  # the longest pair in the file is 1,097 tokens: none is cut
GATE_AT_TOKENS = 50_000_000_000


def apply_decisions(stages: list[dict]) -> list[str]:
    """Correct the locked stages in place; returns what was changed, for the draft's note."""
    said: list[str] = []
    main = None  # the last stage on the main line: a gate is a side branch nothing continues from
    for ordinal, st in enumerate(stages, 1):
        ev = st.get("eval") or {}
        if "arc_easy" in (ev.get("evaluators") or []):
            st["eval"] = {**ev, "evaluators": ["arc_ai2" if x == "arc_easy" else x for x in ev["evaluators"]]}
            said.append(f"stage {ordinal} arc_easy -> arc_ai2")
        if ordinal == 1:
            st["optim"] = {**st["optim"], "warmup_steps": 2000,
                           "ema": {"decay": 0.9999, "start_frac": 0.90, "every_steps": 1}}  # fmt: skip
            st["model"] = {**st["model"], "doc_mask": True}
            said.append("stage 1 warm-up 2000, EMA 0.9999, doc_mask on")
        gate = "validation-gate" in str(st.get("name")) or "validation_gate" in str(st.get("name"))
        parent, step = main, None
        if gate and main is not None:
            keep = int((main.get("checkpoint") or {}).get("keep_every") or 0)
            batch = int(main["optim"]["batch_tokens"])
            if not keep or keep * batch > GATE_AT_TOKENS:
                raise ValueError("the gate has no kept checkpoint of the first stage to start from")
            step = GATE_AT_TOKENS // batch // keep * keep
            said.append(f"stage {ordinal} is a side branch from step {step:,} of {main['name']}")
        st["_parent"] = None if parent is None else parent["name"] + (f"@{step}" if step else "")
        if not gate:
            main = st
        rl = st.get("rl")
        if isinstance(rl, dict) and rl.get("mode") == "simpo":
            name, sha, pairs = SIMPO_FILE
            per = int(rl.get("prompts_per_step") or 1)
            st["rl"] = {**rl, "prompts_path": f"{RL_FILES}/{name}", "prompts_sha256": sha,
                        "steps": -(-pairs // per), "max_sequence_tokens": SIMPO_MAX_TOKENS}  # fmt: skip
            said.append(f"stage {ordinal} pairs file and hash, {st['rl']['steps']} steps, {SIMPO_MAX_TOKENS} tokens")
        elif isinstance(rl, dict) and "grpo" in str(rl.get("mode")):
            name, sha, _drills = DRILLS_FILE
            st["rl"] = {**rl, "prompts_path": f"{RL_FILES}/{name}", "prompts_sha256": sha, "max_think_tokens": 90}
            said.append(f"stage {ordinal} drills file and hash, thinking capped at 90")
    return said


def _stage_specs(raw: dict, *, size: str, version: int, drop_unsupported: bool = False, decisions: bool = False) -> list[dict]:
    """The locked JSON's stages, validated as RunSpecs, with parent links and complete Muon.

    Settings the data path would discard stay in (and block the launch) unless `drop_unsupported` asks for their
    removal; a removal changes the design, so it is never the default.
    """
    block = raw.get("stages")
    if isinstance(block, dict):
        raw_stages = list(block.values())
    elif isinstance(block, list):
        raw_stages = list(block)
    else:
        raise ValueError("the locked design has no stages")
    if not raw_stages:
        raise ValueError("the locked design has no stages")
    said: list[str] = []
    if decisions:
        raw_stages = copy.deepcopy(raw_stages)
        for i, stage_in in enumerate(raw_stages, 1):
            stage_in.setdefault("name", f"stage-{i}")
            stage_in["optim"] = _complete_muon(stage_in.get("optim") or {})
        said = apply_decisions(raw_stages)
    out: list[dict] = []
    previous_name: str | None = None
    carried_qat: dict | None = None  # once a stage trains with QAT, every later one keeps it to release
    for ordinal, original in enumerate(raw_stages, 1):
        if not isinstance(original, dict):
            raise ValueError(f"stage {ordinal} is not an object")
        st = copy.deepcopy(original)
        parent_ref = st.pop("_parent", None) if decisions else previous_name
        st["seed"] = int(st.get("seed") or 42)
        st["optim"] = _complete_muon(st.get("optim") or {})
        st["phases"] = st.get("phases") or []
        st["name"] = str(st.get("name") or f"stage-{ordinal}")
        kept_on = False
        if carried_qat is not None:
            targets = st["phases"] or [st["optim"]]
            kept_on = any(t.get("qat") != carried_qat for t in targets)
            st["phases"] = [{**p, "qat": dict(carried_qat)} for p in st["phases"]]
            if not st["phases"]:
                st["optim"] = {**st["optim"], "qat": dict(carried_qat)}
        else:
            own = [p["qat"] for p in st["phases"] if isinstance(p.get("qat"), dict)]
            carried_qat = own[-1] if own else None
        rl = st.get("rl")
        twice = False
        if isinstance(rl, dict) and "grpo" in str(rl.get("mode") or "grpo") and rl.get("ppo_epochs") is None:
            # one update leaves the policy ratio at 1 and the clip idle (decided 18 December 2026)
            st["rl"] = {**rl, "ppo_epochs": 2}
            twice = True
        removed = strip_unsupported_phase_settings(st) if drop_unsupported else []
        if ordinal > 1:
            if not previous_name:
                raise ValueError("a stage after the first must name its parent checkpoint")
            st["seeded_from"] = {"run": str(parent_ref or previous_name).split("@")[0]}
        st["chartered"] = {
            "size": size,
            "version": version,
            "stage": ordinal,
            "arm": "base",
            "variant": "base",
            "seed": st["seed"],
        }
        # Validate every field the trainer would validate (Muon included) before storing it.
        try:
            RunSpec.from_dict(st)
        except Exception as e:  # noqa: BLE001 - name the stage with the schema's reason
            raise ValueError(f"stage {ordinal} ({st['name']}) is not a valid RunSpec: {e}") from e
        # private keys go on after validation: RunSpec forbids unknown fields
        st["_parent_checkpoint"] = parent_ref if ordinal > 1 else None
        st["_decided"] = said
        st["_removed_settings"] = removed
        st["_qat_kept_on"] = kept_on
        st["_two_updates"] = twice
        previous_name = st["name"]
        out.append(st)
    return out


def import_locked_design(
    path: str | Path,
    *,
    size: str = "100m",
    label: str | None = None,
    note: str = "",
    made_by: str = "locked-design import",
    drop_unsupported: bool = True,
) -> dict:
    """Import the locked flagship JSON as a new draft charter version.

    The new version is left ``draft``: only a person's approval (make_current/post_sign_off)
    can make it launchable.  The historical versions and runs are not touched.
    """
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if str(raw.get("status") or "").upper() != "LOCKED":
        raise ValueError(f"{path} is not a LOCKED design (status={raw.get('status')!r})")
    key = S.key_of(size)
    parent = S.current_version(size) or S.latest_version(size)
    if parent is None:
        raise ValueError(f"the {size} charter has no approved version to build from")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with store.session() as s:
        version = S.next_version(s, key)
        prepared = _stage_specs(raw, size=size, version=version, drop_unsupported=drop_unsupported, decisions=True)
        if unknown := sorted({x for st in prepared for x in (st.get("eval") or {}).get("evaluators") or []} - set(evaluator_names())):
            raise ValueError(f"the locked design names evaluators that do not exist: {', '.join(unknown)}")
        version_note = note or f"imported from {path.name} ({source_hash[:12]}) for approval"
        dropped = "; ".join(
            f"stage {st['chartered']['stage']} {', '.join(st['_removed_settings'])}"
            for st in prepared
            if st["_removed_settings"]
        )
        kept = [str(st["chartered"]["stage"]) for st in prepared if st["_qat_kept_on"]]
        if kept:  # a change to the locked file, so the approver is told
            version_note += f" · QAT kept on in stage(s) {', '.join(kept)} (decided 18 December 2026)"
        twice = [str(st["chartered"]["stage"]) for st in prepared if st["_two_updates"]]
        if twice:
            version_note += f" · rl.ppo_epochs set to 2 in stage(s) {', '.join(twice)} (decided 18 December 2026)"
        if decided := prepared[0]["_decided"]:
            version_note += f" · DECIDED 18 December 2026: {'; '.join(decided)}"
        version_note += f" · SFT file {SFT_FILE[0]} sha256 {SFT_FILE[1][:16]} is not packed yet"
        if dropped:  # in the note, so whoever approves the draft sees what is no longer in it
            version_note += f" · REMOVED as unsupported by the data path: {dropped}"
        s.execute(
            text(
                "insert into fleet.charter_versions (charter, version, parent, status, note, made_by, label) "
                "values (:c, :v, :p, 'draft', :n, :b, :label)"
            ),
            {
                "c": key,
                "v": version,
                "p": parent,
                "n": version_note,
                "b": made_by,
                "label": label or "Locked 100M MCP flagship design — 7 stages",
            },
        )
        for ordinal, st in enumerate(prepared, 1):
            tokeniser_id = (st.get("tokeniser") or {}).get("id")
            if not tokeniser_id:
                raise ValueError(f"stage {ordinal} names no library tokeniser")
            corpus_build_id = None
            megashards = (st.get("data") or {}).get("megashards_prefix")
            if megashards:
                corpus_build_id = str(megashards).rstrip("/").rsplit("/", 1)[-1]
            if not corpus_build_id:
                prompts = (st.get("rl") or {}).get("prompts_path")
                if prompts:
                    corpus_build_id = s.execute(
                        text("select id from library.corpus_builds where asset_uri = :u"), {"u": prompts}
                    ).scalar()
            if not corpus_build_id:
                for candidate in ("sft", "simpo", "rlvr"):
                    if candidate in str(st["name"]).lower():
                        corpus_build_id = s.execute(
                            text("select id from library.corpus_builds where kind = :k order by id limit 1"),
                            {"k": candidate},
                        ).scalar()
                        break
            if not corpus_build_id:
                raise ValueError(f"stage {ordinal} has no library corpus build")
            components = {
                "optim": st["optim"],
                "phases": st.get("phases") or [],
                "data": st.get("data") or {},
                "eval": st.get("eval") or {},
                "checkpoint": st.get("checkpoint") or {},
                "rl": st.get("rl"),
            }
            s.execute(
                text(
                    "insert into fleet.charter_stages "
                    "(charter, version, ordinal, name, seed, parent_checkpoint, model_family, model_backend, "
                    " model_preset, model_layers, model_width, model_heads, model_kv_heads, model_head_dim, "
                    " model_ffn_ratio, model_context, model_feed_forward, model_norm, model_positions, "
                    " model_qk_norm, model_value_residual, model_attn_gate, model_doc_mask, model_mtp, "
                    " model_layout, tokeniser_id, corpus_build_id, optim, phases, data, eval, checkpoint, rl) values "
                    "(:c, :v, :o, :name, :seed, :parent, :model_family, :model_backend, :model_preset, "
                    " :model_layers, :model_width, :model_heads, :model_kv_heads, :model_head_dim, "
                    " :model_ffn_ratio, :model_context, :model_feed_forward, :model_norm, :model_positions, "
                    " :model_qk_norm, :model_value_residual, :model_attn_gate, :model_doc_mask, :model_mtp, "
                    " cast(:model_layout as jsonb), :tokeniser_id, :corpus_build_id, "
                    " cast(:optim as jsonb), cast(:phases as jsonb), cast(:data as jsonb), cast(:eval as jsonb), "
                    " cast(:checkpoint as jsonb), cast(:rl as jsonb))"
                ),
                {
                    "c": key,
                    "v": version,
                    "o": ordinal,
                    "name": st["name"],
                    "seed": st["seed"],
                    "parent": st["_parent_checkpoint"],
                    "tokeniser_id": tokeniser_id,
                    "corpus_build_id": corpus_build_id,
                    **_model_columns(st["model"]),
                    **{k: (None if v is None else json.dumps(v)) for k, v in components.items()},
                },
            )
    return {
        "size": size,
        "version": version,
        "parent": parent,
        "stages": len(prepared),
        "source_sha256": source_hash,
        "blockers": {
            int(st["chartered"]["stage"]): phase_stream_problems(st) + unread_settings(st)
            for st in prepared
        },
        "normalised": {
            int(st["chartered"]["stage"]): st.get("_removed_settings") or []
            for st in prepared
            if st.get("_removed_settings")
        },
    }


def database_has_launch_rows() -> bool:
    """Whether the launch fields have been folded into fleet.runs. Until they have, charters are rendered
    and checked as before."""
    row = store.one(
        "select exists(select 1 from information_schema.columns "
        "where table_schema = 'fleet' and table_name = 'runs' and column_name = 'spec_sha1') as there"
    )
    return bool(row and row["there"])


def evaluator_names() -> tuple[str, ...]:
    from nothingup.eval.evaluators import NAMES

    return tuple(NAMES)


def create_launch_row(
    size: str, version: int, stage_ordinal: int, variant: str = "base", seed: int | None = None
) -> dict:
    """Call the one database function allowed to create a launch row and return it."""
    key = S.key_of(size)
    if seed is None:
        stage_row = store.one(
            "select seed from fleet.charter_stages where charter=:c and version=:v and ordinal=:o",
            c=key,
            v=int(version),
            o=int(stage_ordinal),
        )
        seed = int(stage_row["seed"]) if stage_row else None
    if seed is None:
        raise ValueError(f"no seed for {size} version {version} stage {stage_ordinal}")
    row = store.one(
        "select * from fleet.create_launch_row(:c, :v, :s, :variant, :seed)",
        c=key,
        v=int(version),
        s=int(stage_ordinal),
        variant=variant,
        seed=int(seed),
    )
    if not row:
        raise RuntimeError(f"create_launch_row returned no row for {size} v{version} stage {stage_ordinal}")
    if isinstance(row.get("spec"), str):
        row["spec"] = json.loads(row["spec"])
    row["stage"] = row.get("charter_stage")
    return row


def launch_row(launch_id: str) -> dict | None:
    row = store.one("select * from fleet.runs where launch_id = :id", id=launch_id)
    if row and isinstance(row.get("spec"), str):
        row["spec"] = json.loads(row["spec"])
    if row:
        row["stage"] = row.get("charter_stage")
    return row


def launch(
    size: str,
    version: int,
    stage_ordinal: int,
    variant: str = "base",
    seed: int | None = None,
    *,
    queue: bool = False,
    said: str | None = None,
    gpu: str | None = None,
    cards: int | None = None,
) -> dict:
    """Create the immutable launch row, persist its spec, and optionally queue that spec.

    This is the new-launch path: the caller names a charter version and stage, not a recipe. `gpu` and
    `cards` are machine settings: they say what to hire, move no launch id, and the gate records them.
    """
    row = create_launch_row(size, version, stage_ordinal, variant, seed)
    from nothingup.viable import charter_render as R

    # Inherit per-stage hardware profile defaults when explicit CLI/caller overrides are omitted.
    stage_hw: dict[str, object] = {}
    if gpu is None or cards is None:
        try:
            stage_hw = hardware_profile(stage(size, version, stage_ordinal))
        except Exception:  # noqa: BLE001 - mock/legacy DBs without the new columns keep existing launch behavior
            stage_hw = {}
    eff_gpu = gpu if gpu is not None else stage_hw.get("gpu")
    eff_cards = cards if cards is not None else stage_hw.get("cards")

    spec = copy.deepcopy(row["spec"])
    machine = {k: v for k, v in (("gpu", eff_gpu), ("cards", eff_cards)) if v is not None}
    spec.update(machine)
    path, created = R.write(spec, created_by="charter_launch")
    if machine and not created:  # already stored: its recipe stays, its hardware may change until it runs
        from nothingup.viable import spec_store

        stored = spec_store.get_spec(spec["name"]) or {}
        if any(stored.get(k) != v for k, v in machine.items()):
            spec_store.set_machine_settings(spec["name"], machine)
    queued = False
    if queue:
        if not (said or "").strip():
            raise PermissionError("queuing a launch needs Justin's words: pass said")
        from nothingup.viable.s2_coordination import queue_store

        queue_store.add(f"voyages/{spec['name']}", by=f"justin: {said}")
        queued = True
    row = dict(row)
    row["spec_path"] = str(path) if path else None
    row["queued"] = queued
    if eff_gpu is not None:
        row["gpu"] = eff_gpu
    if eff_cards is not None:
        row["cards"] = eff_cards
    return row


def _without_machine_settings(spec: dict) -> dict:
    from nothingup.viable import charter_render as R

    out = copy.deepcopy(spec)
    for path in MACHINE_SETTINGS:
        R.unset_path(out, path)
    return out


def verify_launch_spec(spec: dict) -> list[str]:
    """A stage-launched spec must equal the immutable launch row the database generated."""
    ch = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
    launch_id = ch.get("launch_id")
    if not launch_id:
        return ["carries no launch_id: a new run must be launched from a generated launch row"]
    row = launch_row(str(launch_id))
    if row is None:
        return [f"names launch row {launch_id!r}, which does not exist"]
    if str(ch.get("stage") or "") != str(row.get("stage")):
        return [f"names stage {ch.get('stage')!r}, but launch row {launch_id} is stage {row.get('stage')}"]
    got = _without_machine_settings(spec)
    want = _without_machine_settings(row["spec"])
    if canonical(got) != canonical(want):
        return [
            f"is not launch row {launch_id}: the spec was changed after the launch row was generated "
            "(phases, optimiser, data, evals and checkpoint policy are all checked)"
        ]
    return []


def allowed_machine_differences(spec: dict) -> list[str]:
    """Machine settings that differ from the generated launch row, for the gate to record."""
    ch = spec.get("chartered") if isinstance(spec.get("chartered"), dict) else {}
    row = launch_row(str(ch.get("launch_id") or "")) if ch.get("launch_id") else None
    if row is None:
        return []
    from nothingup.viable import charter_render as R

    out = []
    for path in MACHINE_SETTINGS:
        want = R.get_path(row["spec"], path, None)
        got = R.get_path(spec, path, None)
        if got != want:
            out.append(path)
    return out
