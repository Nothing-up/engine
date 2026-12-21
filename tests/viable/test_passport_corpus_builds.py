"""Unit tests for per-stage Postgres corpus provenance in passport.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.viable import passport


def _make_fake_store(builds: dict[str, dict], sources: dict[str, list[dict]], runs: dict[str, dict] | None = None):
    """Build a lightweight fake store module answering `rows()` queries used by passport.py."""
    runs = runs or {}

    def _rows(sql: str, **params):
        low = " ".join(sql.lower().split())
        if "from library.corpus_builds" in low:
            if "id = any(:ids)" in low:
                return [dict(builds[i]) for i in params.get("ids") or [] if i in builds]
            norms = {str(x).rstrip("/") for x in params.get("norms") or []}
            prefixes = {str(x).rstrip("/") for x in params.get("prefixes") or []}
            slugs = set(params.get("slugs") or [])
            out = []
            for b in builds.values():
                uri = str(b.get("asset_uri") or "").rstrip("/")
                pref = str(b.get("asset_prefix") or "").rstrip("/")
                if uri in norms or (pref and pref in prefixes) or b["id"] in slugs:
                    out.append(dict(b))
            return out
        if "from library.corpus_build_sources" in low:
            ids = set(params.get("ids") or [])
            out = []
            for bid in sorted(ids):
                for s in sorted(sources.get(bid, []), key=lambda x: (-float(x["share"]), x["source_key"])):
                    out.append({"corpus_build_id": bid, **s})
            return out
        if "from fleet.runs" in low:
            rid = params.get("r")
            row = runs.get(rid)
            return [dict(row)] if row else []
        if "from metasystem.s5_policies" in low:
            return []
        return []

    def _one(sql: str, **params):
        got = _rows(sql, **params)
        return got[0] if got else None

    return SimpleNamespace(rows=_rows, one=_one)


def _sample_catalog():
    builds = {
        "b-s1": {
            "id": "b-s1",
            "name": "Stage 1 Pretrain (75B)",
            "kind": "pretrain",
            "asset_uri": "az://thorp-shards/megashards/b-s1",
            "asset_prefix": "megashards/b-s1",
            "manifest_uri": "az://thorp-shards/manifests/m.json",
            "sha256": "1" * 64,
            "tokens": 75_000_000_000,
            "documents": 1_000_000,
        },
        "b-s2": {
            "id": "b-s2",
            "name": "Stage 2 Midtrain (17B)",
            "kind": "pretrain",
            "asset_uri": "az://thorp-shards/megashards/b-s2",
            "asset_prefix": "megashards/b-s2",
            "manifest_uri": "az://thorp-shards/manifests/m.json",
            "sha256": "2" * 64,
            "tokens": 17_000_000_000,
            "documents": 250_000,
        },
        "b-s3": {
            "id": "b-s3",
            "name": "Stage 3 Cooldown (8B)",
            "kind": "pretrain",
            "asset_uri": "az://thorp-shards/megashards/b-s3",
            "asset_prefix": "megashards/b-s3",
            "manifest_uri": "az://thorp-shards/manifests/m.json",
            "sha256": "3" * 64,
            "tokens": 8_000_000_000,
            "documents": 100_000,
        },
        "b-sft": {
            "id": "b-sft",
            "name": "Stage 5 SFT",
            "kind": "sft",
            "asset_uri": "az://thorp-shards/megashards/b-sft",
            "asset_prefix": "megashards/b-sft",
            "manifest_uri": "az://thorp-shards/megashards/b-sft/manifest.json",
            "sha256": "4" * 64,
            "tokens": 300_000_000,
            "documents": 350_000,
        },
        "b-simpo": {
            "id": "b-simpo",
            "name": "Stage 6 SimPO",
            "kind": "simpo",
            "asset_uri": "az://thorp-shards/sources/stage6_simpo.jsonl",
            "asset_prefix": "sources/stage6_simpo.jsonl",
            "manifest_uri": None,
            "sha256": "5" * 64,
            "tokens": 4_000_000,
            "documents": 15_000,
        },
        "b-rlvr": {
            "id": "b-rlvr",
            "name": "Stage 7 Dr.GRPO",
            "kind": "rlvr",
            "asset_uri": "az://thorp-shards/sources/stage7_rlvr.jsonl",
            "asset_prefix": "sources/stage7_rlvr.jsonl",
            "manifest_uri": None,
            "sha256": "6" * 64,
            "tokens": 2_000_000,
            "documents": 10_000,
        },
    }
    sources = {
        "b-s1": [
            {
                "source_key": "dolma3-mix-150b",
                "label": "Dolma 3 Mix",
                "share": 0.6,
                "wing_key": "english",
                "ls_wing": "english",
                "licence_id": "odc-by-1.0",
                "tokens": 45_000_000_000,
                "documents": 600_000,
                "source_url": "https://huggingface.co/datasets/allenai/dolma3_mix-6T",
                "notes": "core english",
            },
            {
                "source_key": "mcp-toucan-qwen3",
                "label": "Toucan Qwen3",
                "share": 0.4,
                "wing_key": "skills",
                "ls_wing": "skills",
                "licence_id": "apache-2.0",
                "tokens": 30_000_000_000,
                "documents": 400_000,
                "source_url": "https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M",
                "notes": "mcp tool calls",
            },
        ],
        "b-s2": [
            {
                "source_key": "dolma3-longmino-synth",
                "label": "Dolma 3 Longmino",
                "share": 0.5,
                "wing_key": "knowledge",
                "ls_wing": "knowledge",
                "licence_id": "odc-by-1.0",
                "tokens": 8_500_000_000,
                "documents": 125_000,
                "source_url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
                "notes": "long context",
            },
            {
                "source_key": "mcp-toucan-qwen3",
                "label": "Toucan Qwen3",
                "share": 0.5,
                "wing_key": "skills",
                "ls_wing": "skills",
                "licence_id": "apache-2.0",
                "tokens": 8_500_000_000,
                "documents": 125_000,
                "source_url": None,
                "notes": None,
            },
        ],
        "b-s3": [
            {
                "source_key": "finemath-3",
                "label": "FineMath 3+",
                "share": 1.0,
                "wing_key": "skills",
                "ls_wing": "skills",
                "licence_id": None,  # tests fallback to RIGHTS_BY_SOURCE
                "tokens": 8_000_000_000,
                "documents": 100_000,
                "source_url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
                "notes": "cooldown math",
            },
        ],
        "b-sft": [
            {
                "source_key": "mcp-toucan-sft",
                "label": "Toucan SFT",
                "share": 1.0,
                "wing_key": "skills",
                "ls_wing": "skills",
                "licence_id": "apache-2.0",
                "tokens": 300_000_000,
                "documents": 350_000,
                "source_url": "https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M",
                "notes": "sft dialogues",
            },
        ],
        "b-simpo": [
            {
                "source_key": "mcp-simpo-v3-clean",
                "label": "SimPO v3 Clean Pairs",
                "share": 1.0,
                "wing_key": "skills",
                "ls_wing": "skills",
                "licence_id": "apache-2.0",
                "tokens": 4_000_000,
                "documents": 15_000,
                "source_url": None,
                "notes": "preference pairs",
            },
        ],
        "b-rlvr": [
            {
                "source_key": "mcp-rlvr-pack",
                "label": "RLVR Verifiable Prompts",
                "share": 1.0,
                "wing_key": "skills",
                "ls_wing": "skills",
                "licence_id": "apache-2.0",
                "tokens": 2_000_000,
                "documents": 10_000,
                "source_url": None,
                "notes": "dr.grpo pack",
            },
        ],
    }
    return builds, sources


@pytest.fixture(autouse=True)
def _clear_passport_caches():
    passport._run_facts.cache_clear()
    passport._au_authors.cache_clear()
    passport._recipe_rows.cache_clear()
    passport._australian_of.cache_clear()
    passport._circuit_later.cache_clear()
    passport._inherited_circuit.cache_clear()
    yield
    passport._run_facts.cache_clear()


def _make_schema3_doc(run_id: str, name: str, training: dict, corpus: dict) -> dict:
    return {
        "schema": 3,
        "created": "2026-12-21T00:00:00+00:00",
        "run": {"run_id": run_id, "name": name, "ship": "100m", "status": "finished", "finished": None},
        "lineage": {"kind": "scratch", "parent": None, "method": None, "chain": []},
        "corpus": corpus,
        "weights": {"path": "/tmp/model.pt", "sha256": "a" * 64, "step": 100},
        "training": training,
        "persona": None,
        "reading": None,
        "teaching": None,
    }


def test_single_stage_megashards_dedups_uri_and_prefix(monkeypatch):
    builds, sources = _sample_catalog()
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)

    spec = {
        "data": {
            "megashards": "az://thorp-shards/megashards/b-s1/",
            "megashards_prefix": "megashards/b-s1",
            "passes": 1,
        }
    }
    matched, srcs = passport._corpus_builds_for_spec(spec)
    assert len(matched) == 1
    assert matched[0]["id"] == "b-s1"
    assert matched[0]["mix_weight"] == 1.0
    assert len(srcs) == 2
    assert {s["source_key"] for s in srcs} == {"dolma3-mix-150b", "mcp-toucan-qwen3"}
    assert all(s["effective_share"] == s["share"] for s in srcs)


def test_mixed_data_mix_and_rights_fallback(monkeypatch):
    builds, sources = _sample_catalog()
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)

    spec = {
        "data": {
            "mix": {
                "az://thorp-shards/megashards/b-s1": 0.25,
                "az://thorp-shards/megashards/b-s3": 0.75,
            },
            "passes": 1,
        }
    }
    matched, srcs = passport._corpus_builds_for_spec(spec)
    assert {b["id"] for b in matched} == {"b-s1", "b-s3"}
    by_key = {s["source_key"]: s for s in srcs}
    assert by_key["dolma3-mix-150b"]["effective_share"] == pytest.approx(0.15)
    assert by_key["mcp-toucan-qwen3"]["effective_share"] == pytest.approx(0.10)
    # b-s3 has licence_id=None -> falls back to corpus_digest.RIGHTS_BY_SOURCE["finemath-3"] == "odc-by-1.0"
    assert by_key["finemath-3"]["licence"] == "odc-by-1.0"
    assert by_key["finemath-3"]["effective_share"] == pytest.approx(0.75)


def test_rl_prompts_path_resolves(monkeypatch):
    builds, sources = _sample_catalog()
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)

    spec = {"data": {"clean": "unwrap-v2"}, "rl": {"mode": "grpo", "prompts_path": "az://thorp-shards/sources/stage7_rlvr.jsonl"}}
    matched, srcs = passport._corpus_builds_for_spec(spec)
    assert [b["id"] for b in matched] == ["b-rlvr"]
    assert [s["source_key"] for s in srcs] == ["mcp-rlvr-pack"]


def test_six_stage_lineage_schema3_public_and_books_of(monkeypatch):
    builds, sources = _sample_catalog()
    runs = {
        "r1": {"name": "100m@c6-s1-base", "tokens_seen": 75_000_000_000, "spec": {"data": {"megashards": "az://thorp-shards/megashards/b-s1"}}},
        "r2": {"name": "100m@c6-s3-midtrain", "tokens_seen": 17_000_000_000, "spec": {"seeded_from": {"run": "r1"}, "data": {"mix": {"az://thorp-shards/megashards/b-s1": 0.2, "az://thorp-shards/megashards/b-s2": 0.8}}}},
        "r3": {"name": "100m@c6-s4-cooldown-qat", "tokens_seen": 8_000_000_000, "spec": {"seeded_from": {"run": "r2"}, "data": {"mix": {"az://thorp-shards/megashards/b-s2": 0.3, "az://thorp-shards/megashards/b-s3": 0.7}}}},
        "r4": {"name": "100m@c6-s5-sft", "tokens_seen": 300_000_000, "spec": {"seeded_from": {"run": "r3"}, "data": {"megashards": "az://thorp-shards/megashards/b-sft"}}},
        "r5": {"name": "100m@c6-s6-simpo", "tokens_seen": 4_000_000, "spec": {"seeded_from": {"run": "r4"}, "data": {}, "rl": {"mode": "simpo", "prompts_path": "az://thorp-shards/sources/stage6_simpo.jsonl"}}},
        "r6": {"name": "100m@c6-s7-drgrpo", "tokens_seen": 2_000_000, "spec": {"seeded_from": {"run": "r5"}, "data": {}, "rl": {"mode": "grpo", "prompts_path": "az://thorp-shards/sources/stage7_rlvr.jsonl"}}},
    }
    store_runs = {rid: {**r, "spec_json": json.dumps(r["spec"])} for rid, r in runs.items()}
    fake = _make_fake_store(builds, sources, store_runs)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)
    monkeypatch.setattr(passport, "_run_facts", lambda rid: dict(runs[rid]) if rid in runs else {})
    monkeypatch.setattr(
        passport,
        "_ancestors",
        lambda rid: [
            {"run_id": aid, "name": runs[aid]["name"], "tokens": runs[aid]["tokens_seen"]}
            for aid in ("r5", "r4", "r3", "r2", "r1")
        ]
        if rid == "r6"
        else [],
    )
    monkeypatch.setattr("nothingup.viable.ledger.reader", lambda: (_ for _ in ()).throw(RuntimeError("no ledger")))

    tb = passport.training_block("r6", runs["r6"]["spec"], runs["r6"]["tokens_seen"])
    stages = tb["stages"]
    assert len(stages) == 6
    assert [s["kind"] for s in stages] == ["pretrain", "midtrain", "cooldown", "sft", "simpo", "rlvr"]
    assert [s["stage_run_id"] for s in stages] == ["r1", "r2", "r3", "r4", "r5", "r6"]
    assert len({s["name"] for s in stages}) == 6
    # Overlapping source mcp-toucan-qwen3 summed in stage 2 mix: (0.2*0.4 + 0.8*0.5) * 10000 = 4800
    assert stages[1]["sources"]["mcp-toucan-qwen3"] == 4800
    # Top-level rights aggregated across all 6 stages
    assert tb["rights"]["apache-2.0"] >= 5
    assert tb["rights"]["odc-by-1.0"] >= 3

    digest = passport.corpus_builds_digest(stages, "r6-run-id-abcdef")
    assert digest is not None
    assert digest["version"] == "builds:r6-run-id-ab"
    assert digest["holes"] == 0

    doc = _make_schema3_doc("r6-run-id-abcdef", "100m@c6-s7-drgrpo", tb, digest)
    passport.validate(doc)

    row = {
        "run_id": "r6-run-id-abcdef",
        "schema": 3,
        "sha256": passport.sha256_of(doc),
        "doc": doc,
        "created_at": "2026-12-21T00:00:00+00:00",
        "verified_at": None,
    }
    pub = passport.public(row)
    assert len(pub["training"]["stages"]) == 6
    assert len(pub["training"]["stages"][1]["corpus_sources"]) == 4
    assert pub["training"]["stages"][5]["kind"] == "rlvr"

    monkeypatch.setattr(passport, "get", lambda rid: row)
    bo = passport.books_of("r6-run-id-abcdef")
    assert len(bo["stages"]) == 6
    assert bo["stages"][0]["ids"] == []
    assert len(bo["stages"][0]["corpus_sources"]) == 2
    assert len(bo["stages"][5]["corpus_sources"]) == 1

    # Also test live Postgres fallback in books_of when stored doc omits corpus_sources
    stripped = json.loads(json.dumps(doc))
    for st in stripped["training"]["stages"]:
        st.pop("corpus_sources", None)
        st.pop("corpus_builds", None)
    monkeypatch.setattr(passport, "get", lambda rid: {**row, "doc": stripped})
    bo_live = passport.books_of("r6-run-id-abcdef")
    assert len(bo_live["stages"][0]["corpus_sources"]) == 2
    assert bo_live["stages"][0]["corpus_builds"][0]["id"] == "b-s1"


def test_digest_is_deterministic_and_sensitive_to_changes(monkeypatch):
    builds, sources = _sample_catalog()
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)
    monkeypatch.setattr(passport, "_ancestors", lambda rid: [])
    monkeypatch.setattr(passport, "_run_facts", lambda rid: {"name": "100m@c6-s1-base", "tokens_seen": 1000})

    spec = {"data": {"megashards": "az://thorp-shards/megashards/b-s1"}}
    stages = passport._stages_from_corpus_builds("run1", spec, 1000)
    d1 = passport.corpus_builds_digest(stages, "run1")
    d2 = passport.corpus_builds_digest(stages, "run1")
    assert d1["digest"] == d2["digest"]

    # Mutate share -> digest changes
    s_share = json.loads(json.dumps(stages))
    s_share[0]["corpus_sources"][0]["share"] = 0.59
    assert passport.corpus_builds_digest(s_share, "run1")["digest"] != d1["digest"]

    # Mutate licence -> digest changes (and holes increments if unprovenanced)
    s_lic = json.loads(json.dumps(stages))
    s_lic[0]["corpus_sources"][0]["licence"] = "unprovenanced"
    d_lic = passport.corpus_builds_digest(s_lic, "run1")
    assert d_lic["digest"] != d1["digest"]
    assert d_lic["holes"] == 1

    # Mutate build SHA-256 -> digest changes
    s_sha = json.loads(json.dumps(stages))
    s_sha[0]["corpus_builds"][0]["sha256"] = "9" * 64
    assert passport.corpus_builds_digest(s_sha, "run1")["digest"] != d1["digest"]


def test_unmatched_ancestor_recorded_honestly(monkeypatch):
    builds, sources = _sample_catalog()
    runs = {
        "r-old": {"name": "100m@c5-missing", "tokens_seen": 500, "spec": {"data": {"megashards": "az://thorp-shards/megashards/not-registered"}}},
        "r-cur": {"name": "100m@c6-s1-base", "tokens_seen": 1000, "spec": {"seeded_from": {"run": "r-old"}, "data": {"megashards": "az://thorp-shards/megashards/b-s1"}}},
    }
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)
    monkeypatch.setattr(passport, "_run_facts", lambda rid: dict(runs[rid]))
    monkeypatch.setattr(passport, "_ancestors", lambda rid: [{"run_id": "r-old", "name": runs["r-old"]["name"], "tokens": 500}] if rid == "r-cur" else [])

    stages = passport._stages_from_corpus_builds("r-cur", runs["r-cur"]["spec"], 1000)
    assert len(stages) == 2
    assert stages[0]["recipe"] == "az://thorp-shards/megashards/not-registered"
    assert stages[0]["corpus_builds"] == []
    assert stages[0]["books"] == 0
    assert stages[1]["corpus_builds"][0]["id"] == "b-s1"


def test_legacy_data_stages_preserved(monkeypatch):
    called = []
    monkeypatch.setattr(passport, "_stages_from_corpus_builds", lambda *a, **k: called.append(1) or [])
    monkeypatch.setattr(passport, "_book_ids", lambda recipe: ["book-1", "book-2"])
    monkeypatch.setattr(
        passport,
        "_books",
        lambda ids: [{"id": i, "source": "gutenberg-australia", "nation": "AU", "rights": "public-domain-au", "chars": 1000, "title": i} for i in ids],
    )
    monkeypatch.setattr("nothingup.viable.ledger.reader", lambda: (_ for _ in ()).throw(RuntimeError("no ledger")))

    spec = {"data": {"stages": [{"name": "english", "recipe": "lists/50m-au-bulk-v1.csv", "passes": 2}]}}
    tb = passport.training_block("legacy-run", spec, 10000)
    assert not called
    assert len(tb["stages"]) == 1
    assert tb["stages"][0]["books"] == 2
    assert tb["stages"][0]["passes"] == 2
    assert tb["rights"] == {"public-domain-au": 2}


def test_verify_builds_passport_embedded_fallback_and_tamper_detection(tmp_path: Path, monkeypatch):
    builds, sources = _sample_catalog()
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)
    monkeypatch.setattr(passport, "_ancestors", lambda rid: [])
    monkeypatch.setattr(passport, "_run_facts", lambda rid: {})
    monkeypatch.setattr(passport, "get", lambda rid: None)
    monkeypatch.setattr("nothingup.viable.ledger.reader", lambda: (_ for _ in ()).throw(RuntimeError("no ledger")))

    spec = {"data": {"megashards": "az://thorp-shards/megashards/b-s1"}}
    tb = passport.training_block("verifyrun123456", spec, 75_000_000_000)
    digest = passport.corpus_builds_digest(tb["stages"], "verifyrun123456")

    wfile = tmp_path / "model.pt"
    wfile.write_bytes(b"fake-weights")
    doc = _make_schema3_doc("verifyrun123456", "100m@c6-s1-base", tb, digest)
    doc["weights"] = {"path": str(wfile), "sha256": hashlib.sha256(b"fake-weights").hexdigest(), "step": 100}

    pp_file = tmp_path / "passport.json"
    pp_file.write_text(json.dumps(doc), encoding="utf-8")

    # Simulate no live store for verify()
    monkeypatch.setattr(passport, "_run_facts", lambda rid: (_ for _ in ()).throw(RuntimeError("offline")))
    res = passport.verify(str(pp_file))
    assert res["ok"] is True
    cv = next(c for c in res["checks"] if c["name"] == "corpus version")
    assert "embedded stages" in cv["detail"]

    # Tamper embedded digest -> fails
    bad = json.loads(json.dumps(doc))
    bad["corpus"]["digest"] = "0" * 64
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(bad), encoding="utf-8")
    res_bad = passport.verify(str(bad_file))
    assert res_bad["ok"] is False


def test_build_stamps_corpus_builds_and_discovers_model_pt(tmp_path: Path, monkeypatch):
    builds, sources = _sample_catalog()
    run_id = "buildrun1234567890"
    spec = {"data": {"megashards": "az://thorp-shards/megashards/b-s1"}}
    row = {
        "run_id": run_id,
        "name": "100m@c6-s1-base",
        "ship": "100m",
        "status": "finished",
        "finished": "2026-12-21T00:00:00+00:00",
        "spec_sha": "abc",
        "commit": "def",
        "corpus_sha": None,
        "corpus_version": None,
        "spec_json": json.dumps(spec),
        "tokens_seen": 75_000_000_000,
    }
    fake = _make_fake_store(builds, sources)
    monkeypatch.setattr("nothingup.viable.store.rows", fake.rows)
    monkeypatch.setattr("nothingup.viable.store.one", fake.one)
    monkeypatch.setattr(passport, "_run", lambda r: dict(row))
    monkeypatch.setattr(passport, "_ancestors", lambda r: [])
    monkeypatch.setattr(passport, "_run_facts", lambda r: {"name": row["name"], "spec": spec, "tokens_seen": row["tokens_seen"]})
    monkeypatch.setattr("nothingup.corpus.corpus_digest.run_shape", lambda r: None)

    stamped = {}
    monkeypatch.setattr(
        "nothingup.corpus.corpus_digest.stamp_run",
        lambda r, sha, ver: stamped.update({"run": r, "sha": sha, "ver": ver}),
    )
    stored = {}
    monkeypatch.setattr(passport, "put", lambda doc: stored.update(doc))
    monkeypatch.setattr("nothingup.viable.ledger.reader", lambda: (_ for _ in ()).throw(RuntimeError("no ledger")))

    ck_dir = tmp_path / "checkpoints" / run_id / "step-42"
    ck_dir.mkdir(parents=True)
    pt = ck_dir / "model.pt"
    pt.write_bytes(b"pytorch-weights")
    monkeypatch.setattr("nothingup.kernel.paths.data_dir", lambda: tmp_path)

    built = passport.build(run_id, out=str(tmp_path / "out.json"), log=lambda *a, **k: None)
    assert built["corpus"]["version"] == f"builds:{run_id[:12]}"
    assert stamped["sha"] == built["corpus"]["digest"]
    assert built["weights"]["path"].endswith("model.pt")
    assert built["weights"]["step"] == 42
    assert stored["schema"] == 3
    passport.validate({k: v for k, v in built.items() if k not in ("path", "sha256")})


def test_ancestors_falls_back_to_fleet_runs_for_sailing_parent(monkeypatch):
    import sys

    def _raise(*a, **k):
        raise LookupError("seeded_from: no finished run sailing-parent")

    monkeypatch.setitem(sys.modules, "nothingup.kernel.train_mlx", SimpleNamespace(parent_run=_raise))
    runs = {
        "child": {"run_id": "child", "name": "100m@c6-s6-simpo", "tokens_seen": 100, "spec_json": json.dumps({"seeded_from": {"run": "sailing-parent"}})},
        "sailing-parent": {"run_id": "sailing-parent", "name": "100m@c6-s1-base", "tokens_seen": 999, "spec_json": json.dumps({})},
    }
    monkeypatch.setattr(
        "nothingup.viable.store.rows",
        lambda sql, **params: [runs[params["r"]]] if params.get("r") in runs else [],
    )
    anc = passport._ancestors("child")
    assert anc == [{"run_id": "sailing-parent", "name": "100m@c6-s1-base", "tokens": 999}]

