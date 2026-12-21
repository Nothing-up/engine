"""The passport: one JSON that binds the corpus, the weights and the character, checkable by a third party

18 November (Justin: "our unique advantage is you don't have to retrain our models"; "vector is part of the record").
The chain's links so far -- the register's digest, the run carrying it, admission refusing what the register does not
hold, the persona vector -- are each checkable. The passport is where they are one object:

    corpus version and digest  ->  weights (sha256)  ->  persona vector (sha256) and its verdict  ->  the reading

**What verification means, precisely.** `verify()` recomputes what it can from the files: the weights' SHA-256, the
vector's SHA-256, the protocol's digest, and the recorded version's digest against `library.corpus_versions`. It also
recomputes the register *now* and reports drift -- a growing register legitimately moves the digest, so drift is
reported, not failed. What it cannot prove is that these weights were produced by that corpus; that is the training
run's own claim, carried by `fleet.runs.corpus_sha` and the ledger's receipts. The passport is the filing cabinet, not
the physics.

**A passport may not claim a corpus the run did not read.** `build()` refuses a run with no `corpus_sha`: the runs
before 18 November have none, and a passport built for one of them would say "au-v1" about a voyage that sailed in
November on something else. That refusal is the chain doing its job on its own history.

    thorp passport build 21m@... --vector au-us-21m
    thorp passport verify data/passports/<run>.json

**Schema and version.** A passport's `schema` field names the shape it is written in, and each shape is a JSON Schema
in `thorp/schemas/passport-<n>.schema.json`, held by the house's validator (`run_schema.validate_with`). Schema 1
(18 November) is the run, corpus, weights and persona. Schema 2 (19 November, Justin: "let's enhance the passport to
include all this stuff") adds the **training** block the `tokens` policy asks for: the parameters, the tokens seen,
tokens per parameter, every stage's shelf with its books, passes, sources, nations and licences, and the policy's numbers. A
passport is validated before it is written, and `verify()` validates a stranger's file against the schema it names.
Old passports keep their schema and still read.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
from functools import cache
from pathlib import Path

from nothingup.kernel.protocols import lazy_module

purposes = lazy_module("nothingup.viable.purposes")

SCHEMA = 3  # 3 December 2026: schema 2 and the teaching block (thorp/viable/teaching_jobs.passport_block)
SCHEMAS = Path(__file__).resolve().parents[1] / "kernel" / "schemas"
MAX_PASSES = 4  # the tokens policy: no shelf read more than four times (Muennighoff et al. 2023; the 300k's finding)


@cache
def schema_of(version: int) -> dict:
    p = SCHEMAS / f"passport-{int(version)}.schema.json"
    if not p.exists():
        raise ValueError(f"no passport schema {version} in this build ({p.name})")
    return json.loads(p.read_text(encoding="utf-8"))


def validate(doc: dict) -> None:
    """Hold a passport to the schema it names; raises run_schema.SchemaError on the first field that breaks it."""
    from nothingup.kernel import run_schema

    run_schema.validate_with(doc, schema_of(doc.get("schema") or 0), "passport")


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _policy() -> dict:
    """The tokens policy's numbers as the Liberty Machine holds them now."""
    out = {"key": "tokens", "trial_tokens_per_param": None, "max_passes": MAX_PASSES, "rule": None}
    try:
        from nothingup.viable import store

        v = store.one("select value from metasystem.s5_policies where key = 'tokens'")
        v = (v or {}).get("value") or {}
        out.update(trial_tokens_per_param=(v.get("trial") or {}).get("tokens_per_param"),
                   max_passes=v.get("max_passes", MAX_PASSES), rule=v.get("rule"))  # fmt: skip
    except Exception:  # noqa: BLE001  a store that cannot answer leaves the numbers blank, not wrong
        pass
    return out


def _book_ids(recipe: str) -> list[str]:
    """The library ids a recipe list names, by the resolver the voyage itself read it with (a list names a book as
    `gutenberg-australia:0100011`; the library knows it as `pga-0900851`). At a voyage's end every book is already in
    the library, so nothing is fetched."""
    from nothingup.kernel import train_mlx as train

    try:
        return train.gutenberg_resolver(recipe)[0]
    except Exception:  # noqa: BLE001  a list the record cannot resolve leaves the stage's books uncounted
        return []


def _books(ids: list[str]) -> list[dict]:
    if not ids:
        return []
    try:
        from nothingup.viable import store

        return store.rows(
            "select id, source, nation, coalesce(nullif(rights, ''), licence_id) as rights, licence_id, chars, title "
            "from library.documents where id = any(:ids)",
            ids=list(ids),
        )
    except Exception:  # noqa: BLE001
        return []


# How much of what a voyage read is Australian (21 November, Justin: the 21m "doesn't need only aussie content but
# needs a detailed passport that shows the percent of aussie specific content"). The library records no country per
# book (`nation` is `unprovenanced` throughout), so a book is classed by what the house has audited:
#   australian_authored   on the Australian-authors list (the 17 November audit: 157 books by Australian authors;
#                         since 26 November the decade rule's v0.7 list, 578 books, the one the 70m reads)
#   australian_record     Australia's own record: Hansard (to 2026: the OpenAustralia speeches and question time),
#                         Commonwealth legislation (its statute text too), the royal commissions' reports, the
#                         eSafety Commissioner's pages, the Classification Board's decisions, and the reasoning
#                         traces worked from them (hansard-sum, hansard-days, au-dates)
#   au_public_domain      Project Gutenberg Australia's other books: public domain *in* Australia, mostly not by
#                         Australians (Edgar Wallace, H G Wells …), so not counted as Australian
#   other                 everything else
# Each is weighed by what the voyage read of it: a book's characters times its stage's passes.
AU_AUTHORS_LIST = "ships/lists/australian-only-v0.7.csv"
AU_RECORD_SOURCES = ("hansard", "hansard-speech", "hansard-qwn", "legislation", "legislation-text", "royal-commissions",
                     "esafety", "childsafety", "ratings-ncd")
AU_TRACE_KINDS = ("hansard-sum", "hansard-days", "au-dates")
AU_CLASSES = ("australian_authored", "australian_record", "au_public_domain", "other")


def _au_class(row: dict, authored: set[str]) -> str:
    if row.get("id") in authored:
        return "australian_authored"
    src = row.get("source") or ""
    if src in AU_RECORD_SOURCES:
        return "australian_record"
    if src == "reasoning-traces" and any(f": {k} " in (row.get("title") or "") for k in AU_TRACE_KINDS):
        return "australian_record"
    if src == "gutenberg-australia":
        return "au_public_domain"
    return "other"


# the three buckets of the 24 November sign-off: what a voyage read, split the way the flagship's passport says it —
# Australian, tools and textbooks (neutral, not country-specific), and the rest. The non-Australian bucket's sources
# are counted by source so the passport shows the Commonwealth lean (British books over American) Justin asked for.
AU_BUCKET_SOURCES = ("hansard", "hansard-speech", "hansard-qwn", "legislation", "legislation-text", "royal-commissions",
                     "esafety", "childsafety", "ratings-ncd", "australian-web-1b", "australian-web-5b", "open-australian-legal")
NEUTRAL_BUCKET_SOURCES = ("fineweb-edu", "finemath", "finemath-3", "stack-edu-python", "stack-edu-javascript",
                          "openmathreasoning", "tinygsm", "hermes-function-calling")
AU_LOCALISED_AU_KINDS = ("chat", "smoltalk", "rating", "identity")  # language and classification, AU-localised


def _bucket(row: dict, authored: set[str]) -> str:
    """Australian, neutral (tools and textbooks) or non-Australian — the flagship corpus's three columns."""
    if row.get("id") in authored:
        return "australian"
    src = row.get("source") or ""
    if src in AU_BUCKET_SOURCES:
        return "australian"
    if (row.get("id") or "").startswith(("ice-", "aur-")):  # ICE-Australia and the AU ratings lessons
        return "australian"
    if src == "reasoning-traces":
        title = row.get("title") or ""
        if any(f": {k} " in title for k in AU_TRACE_KINDS):
            return "australian"
        return "neutral"  # the tool and reasoning traces are code-written lessons, not country-specific
    if src == "au-localised":
        t = (row.get("title") or "").lower()
        if any(k in t for k in AU_LOCALISED_AU_KINDS):
            return "australian"
        return "neutral"  # the localised tools and maths are neutral by the sign-off
    if src in NEUTRAL_BUCKET_SOURCES:
        return "neutral"
    return "non_australian"


@functools.lru_cache(maxsize=1)
def _au_authors() -> frozenset[str]:
    try:
        return frozenset(_book_ids(AU_AUTHORS_LIST))
    except Exception:  # noqa: BLE001  without the list no book counts as authored; the record and the rest still do
        return frozenset()


@functools.lru_cache(maxsize=64)
def _recipe_rows(recipe: str) -> tuple[dict, ...]:
    return tuple(_books(_book_ids(recipe)))


def australian_share(stages: list[tuple[str, int, list[dict]]], authored: set[str] | None = None) -> dict:
    """The Australian share of what a voyage read: (stage name, passes, its books' rows) in; out, the characters read in
    each class, the percent Australian (authored and record together), the same by stage, and the three buckets of the
    24 November sign-off (Australian, neutral tools-and-textbooks, non-Australian) with the non-Australian sources
    counted apart."""
    if authored is None:
        authored = _au_authors()
    total = dict.fromkeys(AU_CLASSES, 0)
    buckets = dict.fromkeys(("australian", "neutral", "non_australian"), 0)
    non_au_by_source: dict[str, int] = {}
    by_stage = []
    for name, passes, rows in stages:
        got = dict.fromkeys(AU_CLASSES, 0)
        bg = dict.fromkeys(buckets, 0)
        for r in rows:
            chars = int(r.get("chars") or 0) * int(passes or 1)
            got[_au_class(r, authored)] += chars
            b = _bucket(r, authored)
            bg[b] += chars
            if b == "non_australian":
                src = r.get("source") or "unknown"
                non_au_by_source[src] = non_au_by_source.get(src, 0) + chars
        read = sum(got.values())
        au = got["australian_authored"] + got["australian_record"]
        by_stage.append({"name": name, "chars_read": read, "australian_chars_read": au,
                         "percent": round(100 * au / read, 2) if read else None,
                         "bucket": max(bg, key=bg.get) if read else None})  # fmt: skip
        for k in AU_CLASSES:
            total[k] += got[k]
        for k in buckets:
            buckets[k] += bg[k]
    read = sum(total.values())
    au = total["australian_authored"] + total["australian_record"]
    b_read = sum(buckets.values())
    return {
        "chars_read": read, "classes": total,
        "percent": round(100 * au / read, 2) if read else None,
        "percent_authored": round(100 * total["australian_authored"] / read, 2) if read else None,
        "percent_record": round(100 * total["australian_record"] / read, 2) if read else None,
        "percent_au_public_domain": round(100 * total["au_public_domain"] / read, 2) if read else None,
        "by_stage": by_stage,
        "buckets": {
            "australian": {"chars_read": buckets["australian"],
                           "percent": round(100 * buckets["australian"] / b_read, 2) if b_read else None},
            "neutral": {"chars_read": buckets["neutral"],
                        "percent": round(100 * buckets["neutral"] / b_read, 2) if b_read else None},
            "non_australian": {"chars_read": buckets["non_australian"],
                               "percent": round(100 * buckets["non_australian"] / b_read, 2) if b_read else None,
                               "by_source": non_au_by_source},
        },
        "how": "characters read (a book's characters times its stage's passes); Australian = by Australian authors"
               " (the audited list) or Australia's own record (Hansard, legislation, the traces worked from them)."
               " Public domain in Australia is shown apart and not counted. The buckets are the 24 November"
               " sign-off: Australian; neutral (tools and textbooks, not country-specific); non-Australian, whose"
               " sources are counted apart so the Commonwealth lean (British books over American) is on the page.",
    }


def _count(rows: list[dict], key: str) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        k = r.get(key) or "unknown"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


BUILDS_VERSION_PREFIX = "builds:"


def _is_builds_version(version_id: str | None) -> bool:
    """Whether `version_id` names a deterministic digest over `library.corpus_builds` provenance rows."""
    return bool(version_id and str(version_id).startswith(BUILDS_VERSION_PREFIX))


def _spec_uris(spec: dict | None) -> list[tuple[str, float]]:
    """Extract ordered (asset_uri_or_prefix, mix_weight) pairs from a run spec."""
    if not isinstance(spec, dict):
        return []
    out: list[tuple[str, float]] = []
    seen: dict[str, int] = {}

    def _add(raw: object, weight: float) -> None:
        if not isinstance(raw, str):
            return
        uri = raw.strip().rstrip("/")
        if not uri:
            return
        norm = uri.split("://", 1)[1].split("/", 1)[1].rstrip("/") if uri.startswith("az://") and "/" in uri[5:] else uri
        if norm in seen:
            # Prefer a full az:// URI over a bare prefix for the same object; otherwise sum weights.
            idx = seen[norm]
            prev_uri, prev_w = out[idx]
            if uri.startswith("az://") and not prev_uri.startswith("az://"):
                out[idx] = (uri, prev_w)
            elif raw_source == "mix":
                out[idx] = (prev_uri, prev_w + float(weight))
            return
        seen[norm] = len(out)
        out.append((uri, float(weight)))

    data = spec.get("data") or {}
    raw_source = "mix"
    mix = data.get("mix")
    if isinstance(mix, dict):
        for uri, w in mix.items():
            try:
                weight = float(w)
            except (TypeError, ValueError):
                continue
            if weight <= 0:
                continue
            _add(uri, weight)
    raw_source = "megashards"
    if data.get("megashards"):
        _add(data.get("megashards"), 1.0)
    if data.get("megashards_prefix"):
        _add(data.get("megashards_prefix"), 1.0)
    raw_source = "rl"
    rl = spec.get("rl") or {}
    if rl.get("prompts_path"):
        _add(rl.get("prompts_path"), 1.0)
    return out


def _strip_az_prefix(uri: str) -> str:
    norm = uri.strip().rstrip("/")
    if norm.startswith("az://"):
        rest = norm[5:]
        if "/" in rest:
            return rest.split("/", 1)[1].rstrip("/")
    return norm


def _load_corpus_build_sources(build_rows: list[dict], weights_by_id: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """Expand matched `library.corpus_builds` rows into `(builds_list, sources_list)`."""
    from nothingup.corpus import corpus_digest
    from nothingup.viable import store

    if not build_rows:
        return [], []
    builds_out: list[dict] = []
    sources_out: list[dict] = []
    ids = [str(b["id"]) for b in build_rows]
    src_by_build: dict[str, list[dict]] = {bid: [] for bid in ids}
    try:
        src_rows = store.rows(
            "select cbs.corpus_build_id, cbs.source_key, cbs.label, cbs.share, cbs.wing_key, "
            "coalesce(nullif(cbs.licence_id, ''), nullif(ls.licence_id, '')) as licence_id, "
            "ls.wing as ls_wing, cbs.tokens, cbs.documents, "
            "coalesce(nullif(cbs.source_url, ''), nullif(ls.url, '')) as source_url, cbs.notes "
            "from library.corpus_build_sources cbs "
            "left join library.sources ls on ls.id = cbs.source_key "
            "where cbs.corpus_build_id = any(:ids) "
            "order by cbs.corpus_build_id, cbs.share desc, cbs.source_key",
            ids=ids,
        )
    except Exception:  # noqa: BLE001  degrade gracefully if store unavailable
        src_rows = []
    for r in src_rows:
        src_by_build.setdefault(str(r["corpus_build_id"]), []).append(dict(r))

    for b in build_rows:
        bid = str(b["id"])
        mix_w = round(float(weights_by_id.get(bid, 1.0)), 6)
        builds_out.append({
            "id": bid,
            "name": b.get("name") or bid,
            "kind": b.get("kind") or "pretrain",
            "asset_uri": b.get("asset_uri"),
            "manifest_uri": b.get("manifest_uri"),
            "sha256": b.get("sha256"),
            "tokens": _int(b.get("tokens")),
            "documents": _int(b.get("documents")),
            "mix_weight": mix_w,
        })
        for r in src_by_build.get(bid, []):
            src_key = str(r["source_key"])
            share = float(r.get("share") or 0.0)
            lic = (
                r.get("licence_id")
                or corpus_digest.RIGHTS_BY_SOURCE.get(src_key)
                or "unprovenanced"
            )
            sources_out.append({
                "build_id": bid,
                "build_name": b.get("name") or bid,
                "mix_weight": mix_w,
                "source_key": src_key,
                "label": r.get("label") or src_key,
                "share": share,
                "effective_share": round(share * mix_w, 6),
                "wing": r.get("wing_key") or r.get("ls_wing") or None,
                "licence": lic,
                "tokens": _int(r.get("tokens")),
                "documents": _int(r.get("documents")),
                "source_url": r.get("source_url") or None,
                "notes": r.get("notes") or None,
            })
    return builds_out, sources_out


def _corpus_builds_by_ids(build_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """Load `library.corpus_builds` and `library.corpus_build_sources` directly by build id."""
    ids = [str(bid).strip() for bid in build_ids if str(bid).strip()]
    if not ids:
        return [], []
    try:
        from nothingup.viable import store

        rows = store.rows(
            "select id, name, kind, asset_uri, asset_prefix, manifest_uri, sha256, tokens, documents "
            "from library.corpus_builds where id = any(:ids)",
            ids=ids,
        )
    except Exception:  # noqa: BLE001
        return [], []
    by_id = {str(r["id"]): dict(r) for r in rows}
    ordered = [by_id[bid] for bid in ids if bid in by_id]
    return _load_corpus_build_sources(ordered, {bid: 1.0 for bid in ids})


def _corpus_builds_for_spec(spec: dict | None) -> tuple[list[dict], list[dict]]:
    """Resolve `library.corpus_builds` and granular `library.corpus_build_sources` referenced by a run spec."""
    uris = _spec_uris(spec)
    if not uris:
        return [], []
    try:
        from nothingup.viable import store

        all_norms = sorted({u.rstrip("/") for u, _ in uris})
        all_prefixes = sorted({_strip_az_prefix(u) for u, _ in uris if _strip_az_prefix(u)})
        all_slugs = sorted({u.rstrip("/").rsplit("/", 1)[-1] for u, _ in uris if u.rstrip("/")})
        candidates = store.rows(
            "select id, name, kind, asset_uri, asset_prefix, manifest_uri, sha256, tokens, documents "
            "from library.corpus_builds "
            "where rtrim(asset_uri, '/') = any(:norms) "
            "or (asset_prefix <> '' and rtrim(asset_prefix, '/') = any(:prefixes)) "
            "or id = any(:slugs)",
            norms=all_norms,
            prefixes=all_prefixes,
            slugs=all_slugs,
        )
    except Exception:  # noqa: BLE001  a store that cannot answer leaves corpus builds unresolved
        return [], []
    if not candidates:
        return [], []

    by_uri: dict[str, dict] = {}
    by_prefix: dict[str, dict] = {}
    by_id: dict[str, dict] = {}
    for c in candidates:
        cd = dict(c)
        cid = str(cd["id"])
        by_id[cid] = cd
        if cd.get("asset_uri"):
            by_uri[str(cd["asset_uri"]).strip().rstrip("/")] = cd
        if cd.get("asset_prefix"):
            by_prefix[str(cd["asset_prefix"]).strip().rstrip("/")] = cd

    matched: dict[str, dict] = {}
    weights: dict[str, float] = {}
    for uri, weight in uris:
        norm = uri.strip().rstrip("/")
        prefix = _strip_az_prefix(norm)
        slug = norm.rsplit("/", 1)[-1]
        hit = by_uri.get(norm) or by_prefix.get(prefix) or by_prefix.get(norm) or by_id.get(slug)
        if not hit:
            continue
        bid = str(hit["id"])
        if bid not in matched:
            matched[bid] = hit
            weights[bid] = float(weight)
        else:
            weights[bid] += float(weight)

    return _load_corpus_build_sources(list(matched.values()), weights)


def _infer_stage_kind(name: str, spec: dict | None, builds: list[dict]) -> str:
    rl = (spec or {}).get("rl") or {}
    mode = str(rl.get("mode") or "").lower()
    if mode == "simpo":
        return "simpo"
    if mode in ("grpo", "dr_grpo", "rlvr"):
        return "rlvr"
    low = (name or "").lower()
    if any(k in low for k in ("drgrpo", "grpo", "rlvr")):
        return "rlvr"
    if any(k in low for k in ("simpo", "dpo")):
        return "simpo"
    if "sft" in low:
        return "sft"
    if any(k in low for k in ("cooldown", "anneal", "qat")):
        return "cooldown"
    if "midtrain" in low:
        return "midtrain"
    if builds:
        kinds = {str(b.get("kind") or "").lower() for b in builds}
        for k in ("rlvr", "simpo", "sft", "pretrain"):
            if k in kinds:
                return k
    return "pretrain"


def _infer_stage_purpose(sources: list[dict], kind: str) -> str:
    wings = {str(s["wing"]) for s in sources if s.get("wing")}
    if len(wings) == 1:
        return next(iter(wings))
    if kind in ("sft", "simpo", "rlvr"):
        return "skills"
    if len(wings) > 1:
        return "mixed"
    return "english"


def _stages_from_corpus_builds(run_id: str, spec: dict | None, tokens_seen: int | None) -> list[dict]:
    """Build chronological root-first schema-3 stage entries from Postgres `library.corpus_builds` across lineage."""
    anc = _ancestors(run_id) if run_id else []
    cur_facts = _run_facts(run_id) if run_id else {}
    cur_spec = spec if spec is not None else (cur_facts.get("spec") or {})
    cur_tokens = tokens_seen if tokens_seen is not None else cur_facts.get("tokens_seen")
    cur_name = cur_facts.get("name") or (run_id[:12] if run_id else "current")

    lineage_runs: list[dict] = []
    for a in reversed(anc):
        arun = a.get("run_id") or ""
        af = _run_facts(arun) if arun else {}
        lineage_runs.append({
            "run_id": arun,
            "name": a.get("name") or af.get("name") or arun[:12],
            "spec": af.get("spec") or {},
            "tokens_seen": a.get("tokens") if a.get("tokens") is not None else af.get("tokens_seen"),
        })
    lineage_runs.append({
        "run_id": run_id or "",
        "name": cur_name,
        "spec": cur_spec,
        "tokens_seen": cur_tokens,
    })

    stages: list[dict] = []
    used_names: set[str] = set()
    any_matched = False
    for entry in lineage_runs:
        st_spec = entry["spec"] or {}
        st_run_id = entry["run_id"]
        st_name = str(entry["name"] or st_run_id[:12] or "stage")
        builds, sources = _corpus_builds_for_spec(st_spec)
        raw_uris = _spec_uris(st_spec)
        if not builds and not raw_uris:
            continue
        if builds:
            any_matched = True
        idx = len(stages) + 1
        kind = _infer_stage_kind(st_name, st_spec, builds)
        base_name = f"Stage {idx} · {st_name}"
        stage_name = base_name
        if stage_name in used_names:
            suffix = st_run_id[:8] if st_run_id else str(idx)
            stage_name = f"{base_name} ({suffix})"
        dedup_n = 2
        while stage_name in used_names:
            stage_name = f"{base_name} ({dedup_n})"
            dedup_n += 1
        used_names.add(stage_name)

        recipe = ("corpus_build:" + "+".join(b["id"] for b in builds)) if builds else raw_uris[0][0]
        passes = float((st_spec.get("data") or {}).get("passes") or 1)
        build_docs = sum(int(b.get("documents") or 0) for b in builds)
        src_docs = sum(int(s.get("documents") or 0) for s in sources)
        total_docs = int(build_docs if build_docs > 0 else src_docs)
        build_tokens = sum(int(b.get("tokens") or 0) for b in builds)
        stage_tokens = (
            int(entry["tokens_seen"])
            if entry["tokens_seen"] is not None
            else (int(build_tokens) if build_tokens > 0 else None)
        )
        sources_map: dict[str, int] = {}
        rights_map: dict[str, int] = {}
        for s in sources:
            sk = str(s["source_key"])
            sources_map[sk] = sources_map.get(sk, 0) + int(round(float(s.get("effective_share") or 0.0) * 10000))
            lic = str(s.get("licence") or "unprovenanced")
            rights_map[lic] = rights_map.get(lic, 0) + 1
        sources_map = dict(sorted(sources_map.items(), key=lambda kv: (-kv[1], kv[0])))
        rights_map = dict(sorted(rights_map.items(), key=lambda kv: (-kv[1], kv[0])))
        purpose = _infer_stage_purpose(sources, kind)
        cap = purposes.cap_of(purpose)
        stages.append({
            "name": stage_name,
            "recipe": recipe,
            "recipe_sha1": None,
            "passes": passes,
            "books": total_docs,
            "chars": None,
            "tokens": stage_tokens,
            "kind": kind,
            "stage_run_id": st_run_id,
            "stage_run_name": st_name,
            "sources": sources_map,
            "nations": {},
            "rights": rights_map,
            "purpose": purpose,
            "cap": cap,
            "over_max_passes": bool(passes > cap),
            "corpus_builds": builds,
            "corpus_sources": sources,
        })
    return stages if any_matched else []


def corpus_builds_digest(stages: list[dict], run_id: str = "") -> dict | None:
    """Compute a deterministic SHA-256 digest over all Postgres corpus builds and sources in `stages`."""
    lines: list[str] = []
    holes_count = 0
    total_docs = 0
    has_builds = False
    for st in stages or []:
        builds = st.get("corpus_builds") or []
        sources = st.get("corpus_sources") or []
        if not builds and not sources:
            continue
        has_builds = True
        total_docs += int(st.get("books") or 0)
        st_run_id = str(st.get("stage_run_id") or "")
        build_meta = {str(b.get("id")): b for b in builds if b.get("id")}
        seen_builds: set[str] = set()
        for s in sources:
            bid = str(s.get("build_id") or "")
            seen_builds.add(bid)
            bm = build_meta.get(bid) or {}
            asset_uri = str(bm.get("asset_uri") or "")
            build_sha = str(bm.get("sha256") or "")
            src_key = str(s.get("source_key") or "")
            share_s = f"{float(s.get('share') or 0.0):.6f}"
            lic = str(s.get("licence") or "")
            tok = "" if s.get("tokens") is None else str(int(s["tokens"]))
            doc = "" if s.get("documents") is None else str(int(s["documents"]))
            if not lic or lic == "unprovenanced" or not build_sha:
                holes_count += 1
            fields = (st_run_id, bid, asset_uri, build_sha, src_key, share_s, lic, tok, doc)
            lines.append("\t".join(v if v != "" else "-" for v in fields))
        for bid, bm in build_meta.items():
            if bid in seen_builds:
                continue
            asset_uri = str(bm.get("asset_uri") or "")
            build_sha = str(bm.get("sha256") or "")
            if not build_sha:
                holes_count += 1
            fields = (st_run_id, bid, asset_uri, build_sha, "", "1.000000", "unprovenanced", "", "")
            lines.append("\t".join(v if v != "" else "-" for v in fields))
    if not has_builds or not lines:
        return None
    digest = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    version = f"{BUILDS_VERSION_PREFIX}{run_id[:12]}" if run_id else f"{BUILDS_VERSION_PREFIX}{digest[:12]}"
    return {
        "version": version,
        "digest": digest,
        "rows": total_docs if total_docs > 0 else len(lines),
        "holes": holes_count,
        "recorded_at": _now(),
    }


def training_block(run_id: str, spec: dict | None, tokens_seen: int | None) -> dict:
    """What the weights were trained on and how much (schema 2). Every figure is read from the record: the ledger's
    step-0 metrics for the parameters and the plan, `fleet.runs` for the tokens seen, `fleet.run_documents` / the spec
    for the documents read, and `library.documents` for each document's source and licence. A figure the record does not
    hold is null, and `why_blank` says why."""
    why: dict[str, str] = {}
    metric = {}
    try:
        from nothingup.viable.ledger import reader

        r = reader()
        for name in ("model/params_total", "model/params_embedding", "model/params_non_embedding", "plan/total_steps",
                     "plan/tokens_total", "plan/unique_tokens", "plan/passes"):  # fmt: skip
            metric[name] = r.metric_at(run_id, name, "first")
    except Exception as e:  # noqa: BLE001
        why["params"] = f"the ledger could not be read ({e.__class__.__name__})"
    total = metric.get("model/params_total")
    params = None
    if total:
        params = {"total": int(total), "embedding": _int(metric.get("model/params_embedding")),
                  "non_embedding": _int(metric.get("model/params_non_embedding"))}  # fmt: skip
    else:
        why.setdefault("params", "the run recorded no parameter count at step 0")
    if tokens_seen is None:
        why["tokens_seen"] = "the run recorded no tokens seen"
    tpp = round(tokens_seen / params["total"], 1) if params and tokens_seen else None
    if tpp is None:
        why.setdefault("tokens_per_param", "needs both the parameters and the tokens seen")

    spec = spec or {}
    d = spec.get("data") or {}
    base_passes = d.get("passes") or 1
    stages_in = d.get("stages") or ([{"name": "recipe", "recipe": d["recipe"]}] if d.get("recipe") else [])
    stages, every, read = [], [], []
    for st in stages_in:
        ids = _book_ids(st["recipe"])
        rows = _books(ids)
        every += rows
        passes = st.get("passes") or base_passes  # a stage's passes override the base's (the 300k's tool-leg finding)
        read.append((st.get("name") or st["recipe"], passes, rows))
        sha = None
        try:
            from nothingup.kernel import paths

            sha = hashlib.sha1(paths.resolve(st["recipe"]).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001
            pass
        stages.append({
            "name": st.get("name") or st["recipe"], "recipe": st["recipe"], "recipe_sha1": sha,
            "passes": passes, "books": len(ids), "chars": sum(int(r.get("chars") or 0) for r in rows) or None,
            "sources": _count(rows, "source"), "nations": _count(rows, "nation"),
            "rights": _count(rows, "rights"), "purpose": purposes.purpose_of(st["recipe"]),
            "cap": purposes.cap_of(purposes.purpose_of(st["recipe"]), recipe=st["recipe"]),
            "over_max_passes": passes > purposes.cap_of(purposes.purpose_of(st["recipe"]), recipe=st["recipe"]),
        })  # fmt: skip
    if not stages:
        try:
            from nothingup.viable import run_documents

            tagged = run_documents.documents_for_run(run_id)
        except Exception:  # noqa: BLE001
            tagged = []
        if tagged:
            by_st: dict[str, list[dict]] = {}
            for tr in tagged:
                by_st.setdefault(str(tr.get("stage_name") or "documents"), []).append(tr)
            for st_name, t_rows in by_st.items():
                st_passes = int(round(float(t_rows[0].get("passes") or base_passes)))
                every += t_rows
                read.append((st_name, st_passes, t_rows))
                wing_purpose = str(t_rows[0].get("run_wing") or t_rows[0].get("wing") or "english")
                stages.append({
                    "name": st_name, "recipe": f"run_documents:{st_name}", "recipe_sha1": None,
                    "passes": st_passes, "books": len(t_rows),
                    "chars": sum(int(r.get("chars") or 0) for r in t_rows) or None,
                    "sources": _count(t_rows, "source"), "nations": _count(t_rows, "nation"),
                    "rights": _count(t_rows, "licence_id"), "purpose": wing_purpose,
                    "cap": purposes.cap_of(wing_purpose),
                    "over_max_passes": st_passes > purposes.cap_of(wing_purpose),
                })  # fmt: skip
    if not stages:
        cb_stages = _stages_from_corpus_builds(run_id, spec, tokens_seen)
        if cb_stages:
            stages = cb_stages
    if not stages:
        why["stages"] = "the spec names no stage or tagged documents the record can read"
    rights_totals: dict[str, int] = {}
    if every:
        rights_totals = _count(every, "rights")
    elif stages:
        for st in stages:
            for k, v in (st.get("rights") or {}).items():
                rights_totals[k] = rights_totals.get(k, 0) + int(v or 0)
        rights_totals = dict(sorted(rights_totals.items(), key=lambda kv: (-kv[1], kv[0])))
    out = {
        "params": params,
        "tokens_seen": tokens_seen,
        "tokens_per_param": tpp,
        "plan": {"steps": _int(metric.get("plan/total_steps")), "tokens_total": _int(metric.get("plan/tokens_total")),
                 "unique_tokens": _int(metric.get("plan/unique_tokens")), "passes": metric.get("plan/passes"),
                 "batch_tokens": (spec.get("optim") or {}).get("batch_tokens")},  # fmt: skip
        "seeded_from": spec.get("seeded_from"),
        "stages": stages,
        "nations": _count(every, "nation"),
        "rights": rights_totals,
        "australian": australian_share(read) if read else None,
        "purposes": purposes.summary(stages) if stages else [],  # what each share was read for (policy `passes`)
        "policy": _policy(),
    }
    if why:
        out["why_blank"] = why
    return out


def _int(v) -> int | None:
    return int(v) if v is not None else None


def _map_meta(name: str) -> dict:
    """A circuit map's own record (data/align/<name>/meta.json): the teacher it was read from, its tokeniser."""
    try:
        from nothingup.kernel import paths

        return json.loads((paths.data_dir() / "align" / name / "meta.json").read_text())
    except Exception:  # noqa: BLE001  a map not on this machine leaves its teacher unnamed
        return {}


def _wiring_heads(model: str) -> dict[str, dict]:
    """The teacher's heads as its wiring reading names them (s4 `wiring-<model>`), by id."""
    try:
        from nothingup.viable.s4_intelligence import readings

        r = readings.get("wiring-" + model.replace("/", "--")) or {}
        return {h["id"]: h for h in r.get("heads") or []}
    except Exception:  # noqa: BLE001
        return {}


def circuit_block(spec: dict | None) -> dict | None:
    """The heads the ship was taught by (21 November, Justin: "this amount of heads and the makeup and lineage of the
    heads has to be in the passport"). The circuit pull (optim.align, thorp/align.py) ties each of the ship's heads to a
    teacher's head, read from a map of that teacher's attention; the passport carries the muster: every slot, the teacher
    model and head it was pulled towards, what kind of head that is (previous word, induction, duplicate …), its role
    and what knocking it out cost the teacher, and the pull's schedule (full until `hold`, fading to nothing by `fade`).
    A pair may name its own map (`maps`), so one ship can be taught by two teachers."""
    o = (spec or {}).get("optim") or {}
    al = o.get("align") or {}
    pairs = al.get("pairs") or []
    if not pairs:
        return None
    m = (spec or {}).get("model") or {}
    layers, heads = m.get("layers"), m.get("heads")
    muster, teachers, kinds = [], {}, {}
    wired: dict[str, dict] = {}
    for pr in pairs:
        name = pr.get("maps") or al.get("maps") or ""
        meta = _map_meta(name) if name else {}
        teacher = pr.get("model") or meta.get("teacher")
        if teacher and teacher not in wired:
            wired[teacher] = _wiring_heads(teacher)
        h = (wired.get(teacher) or {}).get(str(pr.get("teacher")), {})
        kind = h.get("kind") or None
        muster.append({
            "slot": f"{pr.get('layer')}.{pr.get('head')}", "teacher": teacher, "teacher_head": str(pr.get("teacher")),
            "map": name or None, "kind": kind, "role": h.get("role") or None, "knockout_pts": h.get("knockout_pts"),
        })  # fmt: skip
        teachers[teacher or "unknown"] = teachers.get(teacher or "unknown", 0) + 1
        kinds[kind or "unnamed"] = kinds.get(kind or "unnamed", 0) + 1
    return {
        "slots": (layers * heads) if layers and heads else None,
        "pinned": len(pairs),
        "teachers": teachers,
        "kinds": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
        "schedule": {k: al.get(k) for k in ("weight", "hold", "fade", "windows", "release")},
        "muster": muster,
    }


# The shelves other models wrote (21 November, Justin: the ship's log "should show which other ships we saw and what we
# traded with them. For example the age appropriate stuff, vs reasoning vs just their heads"). A book is matched by its
# source, its id or its title; each entry names the model that wrote it and what kind of thing she took from it.
SHELF_WRITERS: tuple[tuple[str, str, str, str], ...] = (
    # (how the book is matched: "source:x", "id:prefix", "title:words"), the ship, what was traded, what it was
    ("title:child-safe", "Qwen3Guard-Gen-8B", "age-appropriate ratings",
     "how suitable each passage is for a child, rated on Australia's classification guidelines"),
    ("id:r90-", "Falcon-H1-Tiny-R-90M", "reasoning", "its worked solutions, kept only when right"),
    ("source:openmathreasoning", "DeepSeek-R1 and QwQ-32B", "reasoning", "worked maths solutions (NVIDIA's OpenMathReasoning)"),
    ("source:tinygsm", "GPT-3.5 Turbo", "reasoning", "maths problems and the programs that solve them (Microsoft's TinyGSM)"),
    ("title:tinygsm", "GPT-3.5 Turbo", "reasoning", "maths problems and the programs that solve them (Microsoft's TinyGSM)"),
    ("id:chat-", "Qwen3.8-27B", "conversation", "the questions a person asks about her, and honest answers to what she cannot do"),
    ("source:smol-smoltalk", "larger chat models", "conversation", "everyday chats (Hugging Face's SmolTalk)"),
)


def _writer_of(row: dict) -> tuple[str, str, str] | None:
    for match, ship, traded, what in SHELF_WRITERS:
        kind, _, val = match.partition(":")
        if (kind == "source" and row.get("source") == val) or (kind == "id" and str(row.get("id") or "").startswith(val)) \
                or (kind == "title" and val in str(row.get("title") or "").lower()):
            return ship, traded, what
    return None


def encounters(run_id: str, training: dict, circuit: dict | None, lineage: dict | None) -> list[dict]:
    """The other ships a voyage met and what she traded with each: her parent's weights, a teacher's heads (the
    circuit) or its answers (a logit teacher), and the shelves other models wrote, each with how much of her reading
    it was. The biggest trade first within each kind."""
    out: list[dict] = []
    par = (lineage or {}).get("parent") or {}
    if (lineage or {}).get("kind") == "seeded" and (par.get("name") or par.get("run")):
        out.append({"ship": par.get("name") or par.get("run"), "ours": True, "traded": "her start",
                    "what": "she began as this ship's weights"})
    if (lineage or {}).get("kind") == "derived" and par:
        out.append({"ship": par.get("name") or par.get("run"), "ours": False, "traded": "her start",
                    "what": "she was cut from this model's weights"})
    if circuit:
        inherited = circuit.get("inherited_from")
        for ship, n in circuit.get("teachers", {}).items():
            out.append({"ship": ship.split("/")[-1], "ours": False, "traded": "heads",
                        "what": f"{n} attention heads copied" + (f", through {inherited['name']}" if inherited else "")})
    teach = ((_run_facts(run_id).get("spec") or {}).get("optim") or {}).get("teacher") or {}
    if teach.get("run"):
        out.append({"ship": teach["run"], "ours": True, "traded": "answers",
                    "what": "its answers word by word, copied as she read (logit distillation)"})
    read: dict[tuple[str, str, str], int] = {}
    total = 0
    for st in (training or {}).get("stages") or []:
        rec = st.get("recipe") or ""
        if not rec or rec.startswith("corpus_build:"):
            continue
        passes = int(st.get("passes") or 1)
        for row in _recipe_rows(rec):
            c = int(row.get("chars") or 0) * passes
            total += c
            w = _writer_of(row)
            if w:
                read[w] = read.get(w, 0) + c
    for (ship, traded, what), c in sorted(read.items(), key=lambda kv: -kv[1]):
        out.append({"ship": ship, "ours": False, "traded": traded, "what": what,
                    "share": round(100 * c / total, 1) if total else None})
    return out


def captains_log(run: dict, training: dict, circuit: dict | None, lineage: dict | None) -> list[dict]:
    """The voyage told as a ship's log: each entry a point in the voyage (a step, or its share of the voyage) and what
    happened there, from the record alone. Launch (scratch or seeded, the heads pinned), the pull held and released,
    and the dock (the tokens seen)."""
    plan = (training or {}).get("plan") or {}
    steps = plan.get("steps")
    def at(f: float | None) -> int | None:
        return int(steps * f) if steps and f is not None else None

    log = []
    seeded = (lineage or {}).get("kind") == "seeded"
    parent = ((lineage or {}).get("parent") or {})
    p = (training or {}).get("params") or {}
    launch = f"Launched {'from ' + (parent.get('name') or parent.get('run') or 'her parent') if seeded else 'from scratch'}"
    if p.get("total"):
        launch += f", {p['total']:,} parameters"
    inherited = (circuit or {}).get("inherited_from")
    if circuit:
        t = ", ".join(f"{n} to {k}" for k, n in circuit["teachers"].items())
        slots = f" of {circuit['slots']}" if circuit.get("slots") else ""
        if inherited:
            back = inherited.get("legs_back") or 1
            whose = "her parent" if back == 1 else f"{inherited.get('name')}, {back} legs back"
            launch += (f", carrying the {circuit['pinned']} heads {whose} was taught ({t}); no head was pinned on"
                       " this leg")
        else:
            launch += f"; {circuit['pinned']}{slots} heads pinned to their teachers ({t})"
    log.append({"step": 0, "share": 0.0, "entry": launch + "."})
    if circuit and not inherited:
        sch = circuit["schedule"]
        if sch.get("hold") is not None:
            log.append({"step": at(sch["hold"]), "share": sch["hold"],
                        "entry": "The pull eased: each pinned head now follows its teacher less, and the cargo more."})
        if sch.get("fade") is not None:
            log.append({"step": at(sch["fade"]), "share": sch["fade"],
                        "entry": "The pins released: from here she reads with her own heads."})
    if run.get("finished"):
        seen = (training or {}).get("tokens_seen")
        log.append({"step": steps, "share": 1.0, "when": run.get("finished"),
                    "entry": "Docked" + (f" with {seen:,} tokens read" if seen else "") + "."})
    return log


def lineage_block(spec: dict | None) -> dict:
    """Where the weights came from (schema 2; Justin, 19 November: "passport has to have derived from model if it's
    like littlelamb or a fine tuned version, so passport needs to take into account lineage").

    - `scratch`: trained from random weights; no parent.
    - `seeded`: trained on from one of our own runs (a return leg, a fine-tune): the parent run, the step, its
      weights' hash and its passport's hash, so the chain can be walked and checked link by link.
    - `derived` is written by `build_derived`: weights made from someone else's model (a width cut of Qwen3-0.6B).

    `chain` is every ancestor, the root first, read from the parent's own passport: a leg of a leg of a cut of Qwen
    names Qwen at the root."""
    seed = (spec or {}).get("seeded_from")
    if not seed:
        return {"kind": "scratch", "parent": None, "method": None, "chain": []}
    parent = {"kind": "run", "run": seed.get("run"), "run_id": None, "name": None, "step": seed.get("step"),
              "weights_sha256": None, "passport_sha256": None, "passport_schema": None}  # fmt: skip
    why: dict[str, str] = {}
    chain: list[dict] = []
    try:
        from nothingup.kernel import train_mlx as train

        row = train.parent_run(seed["run"], "seeded_from", lambda *a, **k: None) or {}
        parent["run_id"], parent["name"] = row.get("run_id"), row.get("name")
    except Exception as e:  # noqa: BLE001
        why["parent"] = f"the parent run could not be found ({e.__class__.__name__}: {e})"
    if parent["run_id"]:
        try:
            got = get(parent["run_id"])
        except Exception:  # noqa: BLE001
            got = None
        if got:
            pdoc = got["doc"]
            parent.update(passport_sha256=got["sha256"], passport_schema=got["schema"],
                          weights_sha256=(pdoc.get("weights") or {}).get("sha256"))  # fmt: skip
            if parent["step"] is None:
                parent["step"] = (pdoc.get("weights") or {}).get("step")
            chain = list((pdoc.get("lineage") or {}).get("chain") or [])
        else:
            why["passport_sha256"] = "the parent run has no passport, so its weights are not bound here"
    chain.append({"kind": "run", "run_id": parent["run_id"], "name": parent["name"] or parent["run"]})
    out = {"kind": "seeded", "parent": parent, "method": {"how": "trained on from the parent's weights"},
           "chain": chain}  # fmt: skip
    if why:
        out["why_blank"] = why
    return out


def _cumulative(training: dict, lineage: dict) -> None:
    """A seeded run's tokens counted with its parent's: a leg's own tokens say little about what the weights read."""
    if lineage.get("kind") != "seeded" or not (lineage.get("parent") or {}).get("run_id"):
        return
    try:
        got = get(lineage["parent"]["run_id"])
    except Exception:  # noqa: BLE001
        got = None
    pt = ((got or {}).get("doc") or {}).get("training") or {}
    before = pt.get("tokens_cumulative", pt.get("tokens_seen"))
    if before is None or training.get("tokens_seen") is None:
        training.setdefault("why_blank", {})["tokens_cumulative"] = "the parent's passport records no tokens seen"
        return
    training["tokens_cumulative"] = int(before) + int(training["tokens_seen"])
    p = (training.get("params") or {}).get("total")
    if p:
        training["tokens_per_param_cumulative"] = round(training["tokens_cumulative"] / p, 1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(doc: dict) -> str:
    """The document's canonical bytes: sorted keys, no whitespace, so the row and the file hash to one value."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def sha256_of(doc: dict) -> str:
    return hashlib.sha256(canonical(doc).encode("utf-8")).hexdigest()


def put(doc: dict) -> None:
    """Record the passport as a row (`fleet.passports`): the document, its hash, and the schema that shapes it."""
    from sqlalchemy import text

    from nothingup.viable import store

    body = {k: v for k, v in doc.items() if k != "path"}
    with store.session() as s:
        s.execute(
            text(
                "insert into fleet.passports (run_id, schema, sha256, doc) values (:run, :schema, :sha, cast(:doc as jsonb)) "
                "on conflict (run_id) do update set schema = excluded.schema, sha256 = excluded.sha256, "
                "doc = excluded.doc, created_at = now(), verified_at = null"
            ),
            {"run": doc["run"]["run_id"], "schema": doc["schema"], "sha": sha256_of(body), "doc": canonical(body)},
        )


def get(run_id: str) -> dict | None:
    """The passport row a run holds, if it holds one: the document and the hash it was recorded with."""
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        row = s.execute(
            text("select run_id, schema, sha256, doc, created_at, verified_at from fleet.passports where run_id = :r"),
            {"r": run_id},
        ).one_or_none()
    if row is None:
        return None
    doc = row.doc if isinstance(row.doc, dict) else json.loads(row.doc)
    return {"run_id": row.run_id, "schema": row.schema, "sha256": row.sha256, "doc": doc,
            "created_at": str(row.created_at), "verified_at": str(row.verified_at) if row.verified_at else None}


@functools.lru_cache(maxsize=256)
def _australian_of(stages: tuple[tuple[str, str, int], ...]) -> dict | None:
    """The Australian share worked out from a passport's own stages (name, recipe, passes), for a passport written
    before the field (21 November): the same reading `training_block` makes, kept apart by `read_later`."""
    read = [(name, passes, list(_recipe_rows(recipe))) for name, recipe, passes in stages]
    if not any(rows for _, _, rows in read):
        return None
    return {**australian_share(read), "read_later": True}


@functools.lru_cache(maxsize=512)
def _circuit_later(run_id: str) -> dict | None:
    """The circuit read from the run's own spec, for a passport written before the field (21 November)."""
    try:
        from nothingup.viable import store

        got = store.rows("select spec_json from fleet.runs where run_id = :r", r=run_id)
        spec = json.loads(got[0]["spec_json"]) if got and got[0].get("spec_json") else None
    except Exception:  # noqa: BLE001
        return None
    c = circuit_block(spec)
    return {**c, "read_later": True} if c else None


@functools.lru_cache(maxsize=512)
def _inherited_circuit(parent_run_id: str, parent_name: str, depth: int = 0) -> dict | None:
    """The circuit a seeded leg carries from its ancestry (21 November, Justin: "Yes, add it"): a leg seeded from a
    circuit-taught run was not pinned itself, but her heads began as her parent's, which were. The nearest ancestor
    with a circuit gives the muster, marked `inherited_from` with that ancestor's name and how many legs back."""
    c = _circuit_later(parent_run_id)
    if c:
        return {**c, "inherited_from": {"run_id": parent_run_id, "name": parent_name, "legs_back": depth + 1}}
    if depth >= 6:
        return None
    try:
        from nothingup.kernel import train_mlx as train
        from nothingup.viable import store

        got = store.rows("select spec_json from fleet.runs where run_id = :r", r=parent_run_id)
        spec = json.loads(got[0]["spec_json"]) if got and got[0].get("spec_json") else {}
        seed = (spec or {}).get("seeded_from") or {}
        if not seed.get("run"):
            return None
        up = train.parent_run(seed["run"], "seeded_from", lambda *a, **k: None) or {}
    except Exception:  # noqa: BLE001
        return None
    if not up.get("run_id"):
        return None
    return _inherited_circuit(up["run_id"], up.get("name") or seed["run"], depth + 1)


@functools.lru_cache(maxsize=1024)
def _run_facts(run_id: str) -> dict:
    """A run's own record: its name, its spec (as the ledger kept it) and the tokens it read."""
    try:
        from nothingup.viable import store

        got = store.rows("select name, spec_json, tokens_seen, started from fleet.runs where run_id = :r", r=run_id)
    except Exception:  # noqa: BLE001
        return {}
    if not got:
        return {}
    try:
        spec = json.loads(got[0]["spec_json"]) if got[0].get("spec_json") else {}
    except (TypeError, ValueError):
        spec = {}
    started = got[0].get("started")
    return {"name": got[0].get("name"), "spec": spec or {}, "tokens_seen": got[0].get("tokens_seen"),
            "started": started.isoformat() if started is not None and not isinstance(started, str) else started}


def _ancestors(run_id: str, depth: int = 0) -> list[dict]:
    """The runs a voyage was seeded from, nearest first, each with its name and the tokens it read."""
    if depth >= 8:
        return []
    seed = (_run_facts(run_id).get("spec") or {}).get("seeded_from") or {}
    if not seed.get("run"):
        return []
    up = None
    try:
        from nothingup.kernel import train_mlx as train

        up = train.parent_run(seed["run"], "seeded_from", lambda *a, **k: None) or None
    except Exception:  # noqa: BLE001  fall back to direct fleet.runs lookup (e.g. still-sailing base run)
        up = None
    if not (up or {}).get("run_id"):
        try:
            from nothingup.viable import store

            got = store.rows(
                "select run_id, name, tokens_seen from fleet.runs "
                "where run_id = :r or name = :r "
                "order by finished desc nulls last, started desc nulls last limit 1",
                r=str(seed["run"]),
            )
            if got:
                up = dict(got[0])
        except Exception:  # noqa: BLE001
            return []
    if not (up or {}).get("run_id"):
        return []
    f = _run_facts(up["run_id"])
    return [{"run_id": up["run_id"], "name": f.get("name") or up.get("name") or seed["run"], "tokens": f.get("tokens_seen")},
            *_ancestors(up["run_id"], depth + 1)]


# the body's parts by the names the hulls give their weights (gpt_mlx, gpt_ext): a weight is attention, Mamba, the
# feed-forward or a norm; the tables that read and write the pieces are the embedding
_PART_OF = (("attn.", "attention"), ("ssm.", "mamba"), ("mlp.", "feed_forward"))
_TABLES = ("tok.", "pos.", "head.", "embed_up.", "embed_down.")


@functools.lru_cache(maxsize=512)
def _breakdown_of(model_json: str, vocab: int) -> dict | None:
    """The parameters of a hull, counted by part (21 November, Justin: "the passport needs to reflect the breakdown of
    the parameters"). The hull is built from the spec as the trainer builds it; MLX makes its weights lazily, so only the
    shapes are read and nothing is allocated (about 4 ms for the 7m)."""
    import re

    from mlx.utils import tree_flatten

    from nothingup.kernel import train_mlx as train

    model = json.loads(model_json)
    m = train.build_model({"model": model, "seed": 0}, vocab)
    flat = {k: int(v.size) for k, v in tree_flatten(m.parameters())}
    counts = m.parameter_counts()
    parts = {"attention": 0, "mamba": 0, "feed_forward": 0, "norms": 0, "other": 0}
    table = {"input": 0, "positions": 0, "output": 0, "factor": 0}
    for name, n in flat.items():
        if name.startswith(_TABLES):
            key = {"tok.": "input", "pos.": "positions", "head.": "output"}.get(name.split(".")[0] + ".", "factor")
            table[key] += n
            continue
        inner = re.sub(r"^layers\.\d+\.", "", name)
        part = next((p for pre, p in _PART_OF if inner.startswith(pre)), None)
        if part is None:
            part = "norms" if re.match(r"(ln\w*|norm\w*)\.", inner) else "other"
        parts[part] += n
    edim = int(model.get("embed_dim") or 0) or None  # a factorised table is narrower than the body
    embedding = sum(table.values())
    return {
        "total": counts["total"],
        "embedding": {"params": embedding, "shared": table["output"] == 0, "pieces": vocab,
                      "width": edim or model.get("width"), "positions": table["positions"] or None,
                      "factorised": bool(table["factor"])},
        "body": {"params": counts["total"] - embedding, "layers": model.get("layers"), "width": model.get("width"),
                 "mixer": model.get("mixer") or "attention", "feed_forward": model.get("feed_forward") or "gelu",
                 "parts": {k: v for k, v in parts.items() if v}},
    }


def params_breakdown(spec: dict | None, logged: int | None = None) -> dict | None:
    """A voyage's parameters by part: the embedding table (shared between input and output or not, and the tokeniser's
    size) and the body (layers x width, its mixer and feed-forward, split into attention, Mamba, feed-forward and norms).
    `matches_log` says whether the count agrees with the total the trainer logged at step 0, the measured figure; None
    when the hull cannot be built here (a core the fleet trainer does not sail, a spec with no model)."""
    m = (spec or {}).get("model") or {}
    vocab = ((spec or {}).get("tokeniser") or {}).get("vocab")
    if not m or not vocab:
        return None
    try:
        out = _breakdown_of(json.dumps(m, sort_keys=True), int(vocab))
    except Exception:  # noqa: BLE001 - an old or exotic hull: the passport shows the total alone
        return None
    if out is None:
        return None
    return {**out, "matches_log": (out["total"] == int(logged)) if logged else None}


def hull_block(run_id: str, params: int | None) -> dict:
    """The ship in plain numbers (21 November, Justin: "it should show what the total parameters are, the total heads,
    the total width and layers, and how many tokens per parameter it was trained, both in pre training and post
    training … in the most user friendly way possible"). Pre-training is what her ancestors read before this leg (or
    this voyage, when she sailed from scratch); post-training is this leg, when she was seeded from another run."""
    f = _run_facts(run_id)
    m = (f.get("spec") or {}).get("model") or {}
    layers, heads, width = m.get("layers"), m.get("heads"), m.get("width")
    this = f.get("tokens_seen")
    up = _ancestors(run_id)

    def tpp(t: int | None) -> float | None:
        return round(t / params, 1) if t and params else None

    if up:
        pre_tokens = sum(a["tokens"] or 0 for a in up) or None
        pre = {"tokens": pre_tokens, "per_param": tpp(pre_tokens), "from": [a["name"] for a in up]}
        post = {"tokens": this, "per_param": tpp(this)}
    else:
        pre = {"tokens": this, "per_param": tpp(this), "from": []}
        post = None
    total = sum(t for t in ((pre or {}).get("tokens"), (post or {}).get("tokens")) if t) or None
    from nothingup.kernel.models import sizes

    preset = m.get("preset")
    return {
        # the size by the name it is shown by (the 9m is the 7m, 21 November), beside the measured count it is named for
        "size": sizes.shown(str(((f.get("spec") or {}).get("chartered") or {}).get("size") or preset or "")) or None,
        "breakdown": params_breakdown(f.get("spec"), params),
        "params": params, "layers": layers, "width": width, "heads_per_layer": heads,
        "heads": (layers * heads) if layers and heads else None, "head_width": m.get("head_dim"),
        "context": m.get("context"), "pretraining": pre, "posttraining": post,
        "tokens_total": total, "per_param_total": tpp(total),
    }


def public(row: dict) -> dict:
    """A passport row as the dashboard shows it (20 November, Justin: "a standardised UI element for our passport"): the
    claims a reader checks, and none of the machine's own paths. `claim` is what the stages say the voyage read, worked out
    here so every page that draws a passport says the same thing: the distinct sources and rights across the stages, and
    whether the voyage read one source only. It is the document's own record of the corpus, not a proof that the weights
    came from it (see the module's note on what verification means)."""
    doc = row["doc"]
    run, corpus, weights = doc.get("run") or {}, doc.get("corpus") or {}, doc.get("weights") or {}
    persona, training = doc.get("persona") or {}, doc.get("training") or {}
    stages = []
    for st in training.get("stages") or []:
        item = {k: st.get(k) for k in ("name", "recipe", "books", "chars", "passes", "sources", "nations", "rights")}
        for opt_k in ("tokens", "kind", "stage_run_id", "stage_run_name", "corpus_builds", "corpus_sources"):
            if opt_k in st:
                item[opt_k] = st.get(opt_k)
        stages.append(item)
    for st in stages:  # a passport written before policy `passes` (26 November) is read against today's register
        st["purpose"] = next((x.get("purpose") for x in training.get("stages") or [] if x.get("name") == st["name"]
                              and x.get("purpose")), None) or purposes.purpose_of(st.get("recipe") or "")
        st["purpose_name"] = purposes.name_of(st["purpose"])
        st["cap"] = purposes.cap_of(st["purpose"], recipe=st.get("recipe"))
    sources = sorted({k for st in stages for k in (st.get("sources") or {})})
    nations = sorted({k for st in stages for k in (st.get("nations") or {})})
    rights = sorted({k for st in stages for k in (st.get("rights") or {})})
    plan = training.get("plan") or {}
    circuit = doc.get("circuit") if "circuit" in doc else _circuit_later(row["run_id"])
    lin = doc.get("lineage") or {}
    par = lin.get("parent") or {}
    if not circuit and lin.get("kind") == "seeded" and par.get("run_id"):
        circuit = _inherited_circuit(par["run_id"], par.get("name") or par.get("run") or "")
    return {
        "run_id": row["run_id"], "name": run.get("name"), "ship": run.get("ship"), "finished": run.get("finished"),
        "started": _run_facts(row["run_id"]).get("started"),
        "schema": row["schema"], "sha256": row["sha256"], "created_at": row["created_at"], "verified_at": row["verified_at"],
        "lineage": {"kind": (doc.get("lineage") or {}).get("kind"), "parent": (doc.get("lineage") or {}).get("parent")},
        "corpus": {k: corpus.get(k) for k in ("version", "digest", "rows", "holes")},
        "weights": {"sha256": weights.get("sha256"), "step": weights.get("step")},
        "persona": {"name": persona.get("name"), "verdict": persona.get("verdict"), "split_cosine": persona.get("split_cosine"),
                    "vector_sha256": persona.get("vector_sha256")},
        "training": {"params": (training.get("params") or {}).get("total"), "tokens_seen": training.get("tokens_seen"),
                     "tokens_per_param": training.get("tokens_per_param"), "passes": plan.get("passes"),
                     "unique_tokens": plan.get("unique_tokens"), "stages": stages,
                     "purposes": training.get("purposes") or purposes.summary(stages),
                     "australian": training.get("australian") or _australian_of(tuple(
                         (st.get("name") or st.get("recipe") or "", st.get("recipe") or "", int(st.get("passes") or 1))
                         for st in training.get("stages") or []
                         if st.get("recipe") and not str(st.get("recipe")).startswith("corpus_build:")))},
        "circuit": circuit,
        "hull": hull_block(row["run_id"], (training.get("params") or {}).get("total")),
        "log": captains_log(run, training, circuit, doc.get("lineage")),
        "met": encounters(row["run_id"], training, circuit, doc.get("lineage")),
        "claim": {"sources": sources, "nations": nations, "rights": rights,
                  "single_source": len(sources) == 1, "unprovenanced": "unprovenanced" in rights,
                  "australian": bool(nations) and all(n in ("AU", "Australia") for n in nations)
                  and "unprovenanced" not in rights},
    }


def books_of(run_id: str) -> dict:
    """The books a passport's stages name (`/api/passport_books?run=`), each stage's list read by the same resolver the voyage
    read it with, as library ids: the Library's passport view fills them in from its own catalogue of books (20 November,
    Justin: "i should be able to click the books and then it opens a view in the library showing all the books included in the
    passport"). A stage whose list the record cannot resolve answers no ids, and says so."""
    from nothingup.kernel.errors import NotFound

    row = get(run_id)
    if row is None:
        raise NotFound(f"no passport for run {run_id!r}")
    doc = row["doc"]
    stages = []
    for st in (doc.get("training") or {}).get("stages") or []:
        recipe = st.get("recipe") or ""
        is_cb = str(recipe).startswith("corpus_build:")
        ids = _book_ids(recipe) if recipe and not is_cb else []
        cb_builds = list(st.get("corpus_builds") or [])
        cb_sources = list(st.get("corpus_sources") or [])
        if is_cb and not cb_sources:
            build_ids = [b.strip() for b in str(recipe).removeprefix("corpus_build:").split("+") if b.strip()]
            live_builds, live_sources = _corpus_builds_by_ids(build_ids)
            if not cb_builds:
                cb_builds = live_builds
            cb_sources = live_sources
        stages.append({
            "name": st.get("name"),
            "recipe": recipe or None,
            "passes": st.get("passes"),
            "declared_books": st.get("books"),
            "ids": ids,
            "tokens": st.get("tokens"),
            "kind": st.get("kind"),
            "stage_run_id": st.get("stage_run_id"),
            "stage_run_name": st.get("stage_run_name"),
            "corpus_builds": cb_builds,
            "corpus_sources": cb_sources,
        })
    run = doc.get("run") or {}
    return {"run_id": run_id, "name": run.get("name"), "ship": run.get("ship"),
            "corpus_version": (doc.get("corpus") or {}).get("version"), "stages": stages}


def for_run(run_id: str) -> dict:
    """One voyage's passport in the dashboard's view (`/api/passport?run=`), for the single voyage page (20 November):
    `passport` is null when the voyage holds none, and `why` says why (an unfinished voyage has not emitted one)."""
    row = get(run_id)
    if row is None:
        return {"run_id": run_id, "passport": None, "why": emitted(run_id)[1]}
    return {"run_id": run_id, "passport": public({**row, "created_at": row["created_at"]}), "why": None}


def listing(preset: str) -> dict:
    """Every passport a size's voyages hold (`/api/passports?preset=300k`), newest first, in the dashboard's view."""
    from sqlalchemy import text

    from nothingup.kernel.models import sizes
    from nothingup.viable import store

    # a size by any of its names (21 November: the 9m is the 7m, the 6m for a morning): voyages born 9m@ and those named
    # 6m@ or 7m@ are one size
    bare = str(preset or "").strip().replace("%", "").replace("_", "")
    k = sizes.key(bare)
    names = sorted({bare, k, *(n for n, v in sizes.KEPT.items() if v == k)} | ({sizes.shown(k)} if bare else set()))
    with store.session() as s:
        rows = s.execute(
            text(
                "select run_id, schema, sha256, doc, created_at, verified_at from fleet.passports "
                "where doc->'run'->>'name' like any(:p) order by created_at desc"
            ),
            {"p": [n + "@%" for n in names]},
        ).all()
    out = []
    for r in rows:
        doc = r.doc if isinstance(r.doc, dict) else json.loads(r.doc)
        out.append(public({"run_id": r.run_id, "schema": r.schema, "sha256": r.sha256, "doc": doc,
                           "created_at": str(r.created_at), "verified_at": str(r.verified_at) if r.verified_at else None}))
    return {"preset": preset, "passports": out}


def emitted(run_id: str) -> tuple[bool, str]:
    """Whether a voyage emitted its passport, and why not if it did not -- the S5 policy's own question."""
    try:
        row = get(run_id)
    except Exception as e:  # noqa: BLE001  a store that cannot answer is not a passport
        return False, f"the store cannot be asked ({e.__class__.__name__}: {e})"
    if row is None:
        return False, "no passport row for this voyage"
    if row["sha256"] != sha256_of(row["doc"]):
        return False, "the row's document does not hash to the row's sha256"
    return True, f"passport {row['sha256'][:12]} recorded {row['created_at']}"


def _run(run: str) -> dict:
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        row = s.execute(
            text(
                "select run_id, name, ship, status, finished, spec_sha, commit, corpus_sha, corpus_version, "
                "spec_json, tokens_seen from fleet.runs where run_id = :r or name = :r order by finished desc limit 1"
            ),
            {"r": run},
        ).one_or_none()
    if row is None:
        raise SystemExit(f"passport: no run {run!r} in fleet.runs")
    return dict(row._mapping)


def _teaching_block(spec: dict | None) -> dict | None:
    """The taught text the voyage read (schema 3), or None; teaching_jobs reads the store."""
    if not (spec or {}).get("teach"):
        return None
    from nothingup.viable import teaching_jobs

    return teaching_jobs.passport_block(spec)


def build(run: str, vector: str = "", out: str = "", log=print) -> dict:
    """The passport for a run: its corpus, its weights, and (if named) its persona vector."""
    from nothingup.corpus import corpus_digest
    from nothingup.eval import persona
    from nothingup.kernel import paths

    row = _run(run)
    try:
        spec = json.loads(row["spec_json"]) if row.get("spec_json") else None
    except (TypeError, ValueError):
        spec = None
    training = training_block(row["run_id"], spec, row.get("tokens_seen"))
    corpus_block: dict | None = None
    is_per_run = corpus_digest.is_run_version(row.get("corpus_version"))
    is_builds = _is_builds_version(row.get("corpus_version"))
    if row["corpus_sha"] and not is_per_run and not is_builds:
        # Legacy global `library.corpus_versions` binding (pre-December voyages, kept read-only for history).
        version = corpus_digest.get(row["corpus_version"]) if row["corpus_version"] else None
        if version is None:
            raise SystemExit(f"passport: corpus version {row['corpus_version']!r} is not in library.corpus_versions")
        if version["digest"] != row["corpus_sha"]:
            raise SystemExit(
                f"passport: {row['run_id']} carries {row['corpus_sha'][:12]} but version {version['id']} is "
                f"{version['digest'][:12]}: the version was re-recorded after the run was stamped"
            )
        corpus_block = {
            "version": version["id"],
            "digest": version["digest"],
            "rows": version["rows"],
            "holes": version["holes"],
            "recorded_at": version["recorded_at"],
        }
    else:
        # Per-run `fleet.run_documents JOIN library.documents` binding (canonical for book-list voyages).
        run_shape = corpus_digest.run_shape(row["run_id"])
        if run_shape is not None:
            ver_id = row["corpus_version"] or run_shape["version"]
            if row["corpus_sha"] and row["corpus_sha"] != run_shape["digest"]:
                raise SystemExit(
                    f"passport: {row['run_id']} carries {row['corpus_sha'][:12]} but its fleet.run_documents digest "
                    f"is now {run_shape['digest'][:12]}: the tagged documents changed after sailing"
                )
            if not row["corpus_sha"]:
                corpus_digest.stamp_run(row["run_id"], run_shape["digest"], ver_id)
            corpus_block = {
                "version": ver_id,
                "digest": run_shape["digest"],
                "rows": run_shape["rows"],
                "holes": run_shape["holes"],
                "recorded_at": _now(),
            }
        elif row["corpus_sha"] and is_per_run:
            # Per-run digest was stamped at sailing, even if run_documents rows were pruned or not yet mirrored.
            corpus_block = {
                "version": row["corpus_version"],
                "digest": row["corpus_sha"],
                "rows": None,
                "holes": None,
                "recorded_at": _now(),
            }
        else:
            cb_digest = corpus_builds_digest(training.get("stages") or [], row["run_id"])
            if cb_digest is not None:
                if row["corpus_sha"] and row["corpus_sha"] != cb_digest["digest"]:
                    raise SystemExit(
                        f"passport: {row['run_id']} carries {row['corpus_sha'][:12]} but its corpus_builds digest "
                        f"is now {cb_digest['digest'][:12]}: the corpus build metadata changed after sailing"
                    )
                if not row["corpus_sha"]:
                    corpus_digest.stamp_run(row["run_id"], cb_digest["digest"], cb_digest["version"])
                corpus_block = cb_digest
            elif row["corpus_sha"] and is_builds:
                corpus_block = {
                    "version": row["corpus_version"],
                    "digest": row["corpus_sha"],
                    "rows": None,
                    "holes": None,
                    "recorded_at": _now(),
                }
            else:
                raise SystemExit(
                    f"passport: {row['run_id']} has no corpus digest. It sailed before the chain existed, or it has "
                    "no rows in fleet.run_documents (`thorp corpus stamp`); a passport would have to name a corpus the run did not read."
                )

    ck = sorted((p for p in (paths.data_dir() / "checkpoints" / row["run_id"]).glob("step-*") if p.name.removeprefix("step-").isdigit()), key=lambda p: int(p.name.split("-")[1]))
    if not ck:
        raise SystemExit(f"passport: {row['run_id']} has no checkpoint")
    weights = next(
        (ck[-1] / cand for cand in ("model.safetensors", "model.pt", "weights.pt", "ema.safetensors") if (ck[-1] / cand).exists()),
        ck[-1] / "model.safetensors",
    )

    doc = {
        "schema": SCHEMA,
        "created": _now(),
        "run": {k: row[k] for k in ("run_id", "name", "ship", "status", "finished", "spec_sha", "commit")},
        "lineage": lineage_block(spec),
        "training": training,
        "circuit": circuit_block(spec),
        "teaching": _teaching_block(spec),
        "corpus": corpus_block,
        "weights": {"path": str(weights), "sha256": _sha256(weights), "step": int(ck[-1].name.split("-")[1])},
        "persona": None,
        "reading": None,  # the eval binding lands with the reading work; the passport says so rather than inventing
    }
    if vector:
        v, rec = persona.load(vector)
        doc["persona"] = {
            "name": vector,
            "vector_sha256": rec["vector_sha256"],
            "protocol_digest": rec["protocol_digest"],
            "protocol": rec["protocol"],
            "split_cosine": rec.get("split_cosine"),
            "verdict": rec.get("verdict"),
            "steering": rec.get("steering"),
            "where": rec.get("where"),
        }
        if rec.get("where", {}).get("run") != row["run_id"]:
            raise SystemExit(
                f"passport: vector {vector!r} was taken from {rec['where']['run']}, not {row['run_id']}: a vector "
                "belongs to the checkpoint it was read from"
            )

    _cumulative(doc["training"], doc["lineage"])
    validate(doc)  # a passport that breaks its own schema is never written
    target = Path(out) if out else paths.data_dir() / "passports" / f"{row['run_id']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    put(doc)  # the row the store, the policy and the record book read (the file is the stranger's copy)
    log(f"passport: {sha256_of(doc)} — corpus {doc['corpus']['version']}, weights {doc['weights']['sha256'][:12]}, "
        f"persona {doc['persona']['name'] if doc['persona'] else 'none'}, {target}")
    return {**doc, "path": str(target), "sha256": sha256_of(doc)}


def build_derived(run_id: str, name: str, parent: str, weights: Path, method: dict, heal: dict | None = None,
                  reading: dict | None = None, parent_revision: str | None = None, log=print) -> dict:
    """The passport for a model made from someone else's weights, such as a width cut of Qwen3-0.6B (19 November,
    Justin: "The 250m from Qwen should also have a passport, so that even those types of models can be proved to
    publish a passport, even if some of the fields are blank. That's damning evidence on those models.").

    Same schema, same row, same file as a voyage's. What a voyage's passport proves, this one leaves blank and says
    why: the corpus field is empty because the parent's makers publish no row-level manifest of what it read, so
    there is no digest to record and nothing to check it against. `verify()` then fails the corpus check, which is
    the passport doing its job: the weights are bound, the lineage is stated, and the corpus is the hole.

    `method` says how the weights were made from the parent (the cut, the shape); `heal` what the healing read, as
    far as it was recorded; `reading` the benchmark reading that came home with it."""
    from nothingup.kernel import paths

    weights = Path(weights)
    h = heal or {}
    heal_tokens = None
    if all(h.get(k) for k in ("steps", "micro", "accum")):
        heal_tokens = int(h["steps"]) * int(h["micro"]) * int(h["accum"]) * int(h.get("pieces") or 1024)
    params = {"total": int(method["params"]), "embedding": None, "non_embedding": None} if method.get("params") else None
    doc = {
        "schema": SCHEMA,
        "created": _now(),
        "run": {"run_id": run_id, "name": name, "ship": f"derived from {parent}", "status": "finished",
                "finished": None, "spec_sha": None, "commit": None},
        "training": {
            "params": params,
            "tokens_seen": None,
            "tokens_per_param": None,
            "heal_tokens": heal_tokens,
            "plan": None,
            "seeded_from": None,  # the parent is external: `lineage` names it
            "stages": [],
            "rights": {},
            "policy": _policy(),
            "why_blank": {
                "tokens_seen": f"{parent}'s makers publish no count a stranger can check of the tokens it was trained on",
                "tokens_per_param": "needs the parent's tokens seen; only the heal's are ours (heal_tokens)",
                "stages": "the parent's pretraining shelves are not published; the heal read a web and chat mix "
                          "(lineage.heal)",
            },
        },
        "lineage": {
            "kind": "derived",
            "parent": {"kind": "external", "repo": parent, "revision": parent_revision},
            "method": method,
            "heal": heal,
            "chain": [{"kind": "external", "repo": parent, "revision": parent_revision}],
            **({} if parent_revision else {"why_blank": {"revision": "the box did not record the revision it downloaded"}}),
        },
        "corpus": {
            "version": None,
            "digest": None,
            "rows": None,
            "holes": None,
            "recorded_at": None,
            "why_blank": f"{parent}'s makers publish no row-level manifest of its pretraining data, so there is no "
            "digest to record: what these weights know was read from a corpus no one outside its makers can check",
        },
        "weights": {"path": str(weights), "sha256": _sha256(weights), "step": None},
        "persona": None,
        "reading": reading,
        "teaching": None,  # a model cut from someone else's weights read no lessons of ours
    }  # fmt: skip
    validate(doc)
    target = paths.data_dir() / "passports" / f"{run_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    put(doc)
    log(f"passport: {sha256_of(doc)[:12]} for {name} (derived from {parent}); corpus blank, weights "
        f"{doc['weights']['sha256'][:12]}, {target}")
    return {**doc, "path": str(target), "sha256": sha256_of(doc)}


def vector_name(size: str, run_id: str) -> str:
    """The persona vector's name for one run: its size and its id, so no later voyage can write over it."""
    return f"au-us-{size}-{run_id[:12]}"


def vector_for(run_id: str) -> str:
    """The newest persona vector read from this run's checkpoint, if one exists: the passport attaches it without
    being told, because a voyage that has a vector has already published it."""
    import json as _json

    from nothingup.kernel import paths

    best, newest = "", ""
    root = paths.data_dir() / "persona"
    if not root.exists():
        return ""
    for receipt in root.glob("*/receipt.json"):
        try:
            rec = _json.loads(receipt.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001  a half-written receipt is not a vector
            continue
        # only a vector named for this run: a shared name (`au-us-300k`) may since have been written by another
        if receipt.parent.name.endswith(run_id[:12]) and rec.get("where", {}).get("run") == run_id \
                and rec.get("created", "") >= newest:
            best, newest = receipt.parent.name, rec.get("created", "")
    return best


def end_of_voyage(run_id: str, rec, log=print) -> dict:
    """The voyage's last act: emit the passport. Home only -- a hired box emits its own at home, after the fold,
    because the corpus version lives in the store the box cannot see.

    Returns {ok, status, why}; `status` is "finished" when a passport was recorded and "unfinished: no passport"
    when it was not, so the run's own row says which it is."""
    from nothingup.viable import run_state

    if not run_state._home(rec):  # noqa: SLF001  the same question the run's state row asks
        log("passport: a hired box emits its passport at home, after the fold")
        return {"ok": True, "status": "finished", "why": "the passport is emitted at home"}
    return emit(run_id, log=log)


def emit(run_id: str, log=print) -> dict:
    """Read the run's persona vector (its own, named for it) and build its passport. The voyage's last act at home,
    and how an older passport is reissued when the passport's shape or the vector's name changes."""
    try:
        vector = vector_for(run_id)
        if not vector:
            # a voyage that ends has a checkpoint, and the passport's character is read from it (18 November): a
            # policy that says "every voyage emits a passport" has to make the vector rather than wait for one
            import json as _json

            from nothingup.eval import persona
            from nothingup.viable import store

            with store.session() as _s:
                raw = _s.execute(
                    __import__("sqlalchemy").text("select spec_json from fleet.runs where run_id = :r"), {"r": run_id}
                ).scalar_one_or_none()
            spec = _json.loads(raw) if raw else {}
            size = (spec.get("model") or {}).get("preset") or (spec.get("chartered") or {}).get("size") or "300k"
            # the direction is read at a layer the hull has: the default (16) is a big model's depth, and a 3-layer
            # 300k has no such layer (18 November, the first 300k passport died on it)
            layers = int((spec.get("model") or {}).get("layers") or 1)
            layer = max(0, min(int(persona.DEFAULTS["layer"]), layers - 1))
            # one vector a run, named for it (19 November): a name a size shared (`au-us-300k`) was overwritten by
            # every later voyage of that size, and each earlier passport then pointed at a vector no longer its own
            name = vector_name(size, run_id)
            try:
                got = persona.extract(run_id, name, layer=layer, log=log)
                vector = got.get("name") or name
                log(f"passport: the persona vector for this run ({vector})")
            except Exception as e:  # noqa: BLE001  no vector is the honest report, not a crash
                log(f"passport: no persona vector ({e.__class__.__name__}: {e})")
        build(run_id, vector=vector)
    except SystemExit as e:
        log(f"passport: NOT emitted — {e}")
        return {"ok": False, "status": "unfinished: no passport", "why": str(e)}
    ok, why = emitted(run_id)
    log(f"passport: emitted — {why}")
    return {"ok": ok, "status": "finished" if ok else "unfinished: no passport", "why": why}


def verify(path: str) -> dict:
    """Recompute what the passport claims, from the files. Returns {ok, checks: [{name, ok, detail}]}."""
    from nothingup.corpus import corpus_digest

    p = Path(path)
    if not p.exists():
        raise SystemExit(f"passport: no file {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # the shape: the document against the schema it names (a stranger's edit that breaks it shows here)
    try:
        validate(doc)
        check("schema", True, f"passport schema {doc.get('schema')}")
    except Exception as e:  # noqa: BLE001  SchemaError, or a schema this build does not have
        check("schema", False, str(e))

    # the lineage: a seeded run's parent passport is still the one this passport was bound to
    lin = doc.get("lineage") or {}
    if lin.get("kind") == "seeded":
        par = lin.get("parent") or {}
        try:
            prow = get(par["run_id"]) if par.get("run_id") else None
        except Exception:  # noqa: BLE001  no store on a stranger's machine
            prow = None
        if not par.get("passport_sha256"):
            check("lineage", True, f"seeded from {par.get('name') or par.get('run')}, which had no passport to bind")
        elif prow is None:
            check("lineage", True, "no store here: the parent's passport is not checked")
        else:
            check("lineage", prow["sha256"] == par["passport_sha256"],
                  f"parent {par.get('name')}: passport {prow['sha256'][:12]} now vs {par['passport_sha256'][:12]} bound")
    elif lin.get("kind") in ("scratch", "derived"):
        root = (lin.get("chain") or [{}])[0]
        check("lineage", True, "trained from scratch" if lin["kind"] == "scratch"
              else f"derived from {root.get('repo')} at {root.get('revision') or 'an unrecorded revision'}")  # fmt: skip

    # the training block's own arithmetic, and the passes the tokens policy caps (reported, not failed)
    t = doc.get("training")
    if isinstance(t, dict):
        p, seen, tpp = (t.get("params") or {}).get("total"), t.get("tokens_seen"), t.get("tokens_per_param")
        if p and seen and tpp is not None:
            check("tokens per parameter", abs(seen / p - tpp) <= 0.1, f"{seen:,} / {p:,} = {seen / p:,.1f}")
        over = [s["name"] for s in t.get("stages") or [] if s.get("over_max_passes")]
        check("passes within the policy", True,
              f"over {t.get('policy', {}).get('max_passes', MAX_PASSES)} passes: {', '.join(over)}" if over
              else "every stage within the cap")  # fmt: skip

    # the weights: the bytes on disk against the hash the passport carries
    w = doc.get("weights") or {}
    wp = Path(w.get("path") or "")
    if wp.exists():
        got = _sha256(wp)
        check("weights", got == w.get("sha256"), f"{wp.name}: {got[:12]}")
    else:
        check("weights", False, f"{wp} is not on this machine (the hash cannot be recomputed here)")

    # the corpus: per-run `fleet.run_documents` digest, `library.corpus_builds` digest, or legacy `library.corpus_versions`
    c = doc.get("corpus") or {}
    run_id = (doc.get("run") or {}).get("run_id") or ""
    live_builds_digest: dict | None = None
    if _is_builds_version(c.get("version")):
        try:
            rf = _run_facts(run_id) if run_id else {}
            if rf.get("spec"):
                live_stages = _stages_from_corpus_builds(run_id, rf.get("spec"), rf.get("tokens_seen"))
                live_builds_digest = corpus_builds_digest(live_stages, run_id)
        except Exception:  # noqa: BLE001  no store on a stranger's machine
            live_builds_digest = None
        if live_builds_digest is not None:
            check(
                "corpus version",
                live_builds_digest["digest"] == c.get("digest"),
                f"{c['version']}: {live_builds_digest['digest'][:12]} ({live_builds_digest['rows']:,} rows, "
                f"{live_builds_digest['holes']} holes)",
            )
        else:
            embedded_digest = corpus_builds_digest((doc.get("training") or {}).get("stages") or [], run_id)
            if embedded_digest is not None:
                check(
                    "corpus version",
                    embedded_digest["digest"] == c.get("digest"),
                    f"{c['version']}: {embedded_digest['digest'][:12]} (verified against embedded stages; no live store)",
                )
            else:
                check("corpus version", True, "no live store or embedded corpus_builds to recompute digest here")
    elif corpus_digest.is_run_version(c.get("version")):
        run_shape = corpus_digest.run_shape(run_id) if run_id else None
        if run_shape is None:
            check("corpus version", False, f"{c.get('version')!r} has no rows in fleet.run_documents")
        else:
            check(
                "corpus version",
                run_shape["digest"] == c.get("digest"),
                f"{c['version']}: {run_shape['digest'][:12]} ({run_shape['rows']:,} docs)",
            )
    else:
        version = corpus_digest.get(c["version"]) if c.get("version") else None
        if version is None:
            check("corpus version", False, f"{c.get('version')!r} is not in library.corpus_versions")
        else:
            check("corpus version", version["digest"] == c["digest"], f"{version['id']}: {version['digest'][:12]}")

    # the row the store holds for this run: the same document, or the file has been edited
    try:
        row = get(run_id) if run_id else None
    except Exception:  # noqa: BLE001  a stranger's machine may have no store
        row = None
    if row is None:
        check("stored row", True, "no store here: the row is not checked (the file is on its own)")
    else:
        check("stored row", row["sha256"] == sha256_of(doc), f"row {row['sha256'][:12]} vs file {sha256_of(doc)[:12]}")

    # the register now: per-run passports check drift strictly against this run's own documents; corpus-build
    # passports report drift against Postgres corpus_builds; legacy global passports keep reporting register drift
    if _is_builds_version(c.get("version")):
        if live_builds_digest is not None:
            check(
                "corpus drift since the version",
                True,
                f"{live_builds_digest['digest'][:12]} now vs {(c.get('digest') or 'none')[:12]} recorded; "
                f"rows {live_builds_digest['rows']:,}, holes {live_builds_digest['holes']:,}",
            )
        else:
            check("corpus drift since the version", True, "no live store reachable to check corpus_builds drift")
    elif corpus_digest.is_run_version(c.get("version")):
        run_now = corpus_digest.run_shape(run_id) if run_id else None
        if run_now is not None:
            check(
                "corpus drift since the version",
                True,
                f"{run_now['digest'][:12]} now vs {(c.get('digest') or 'none')[:12]} recorded; "
                f"run docs {run_now['rows']:,}, unprovenanced {run_now['unprovenanced']:,}",
            )
        else:
            check("corpus drift since the version", True, "no fleet.run_documents rows on this machine")
    else:
        now = corpus_digest.now()
        check(
            "corpus drift since the version",
            True,
            f"{now['digest'][:12]} now vs {(c.get('digest') or 'none')[:12]} recorded; rows {now['rows']:,}, "
            f"unprovenanced {now['unprovenanced']:,}",
        )

    # the vector and its protocol, if the passport carries one
    persona_doc = doc.get("persona")
    if persona_doc:
        vp = None
        try:
            from nothingup.kernel import paths

            vp = paths.data_dir() / "persona" / persona_doc["name"] / "vector.npy"
        except Exception:  # noqa: BLE001
            vp = None
        if vp and vp.exists():
            got = _sha256(vp)
            check("persona vector", got == persona_doc.get("vector_sha256"), f"{vp.name}: {got[:12]}")
        else:
            check("persona vector", False, "the vector file is not on this machine")
        import hashlib as _h

        want = _h.sha256(
            json.dumps({k: persona_doc["protocol"][k] for k in sorted(persona_doc["protocol"])}).encode("utf-8")
        ).hexdigest()
        check("persona protocol", want == persona_doc.get("protocol_digest"), f"protocol: {want[:12]}")

    ok = all(x["ok"] for x in checks)
    return {"ok": ok, "path": str(p), "checks": checks}


# the readings a voyage's page shows (21 November), in the order a reader asks about them
VOYAGE_READINGS = ("browser_tools/right", "ifeval/prompt_strict", "arc_easy/accuracy", "arc_challenge/accuracy",
                   "blimp/accuracy", "eval/hole-cards-unseen/bpb_mean")


def voyage(run_id: str) -> dict:
    """One voyage for its own page (`/api/voyage_page?run=`, 21 November, Justin: "put the unique hash of the voyage there
    which then opens a detailed voyage page if people want to dig deeper"): what it is and where it sailed, its size
    and how far it came, each shelf's share, its readings as it went (twelve points a series at most), and its
    passport in full. Lean on purpose: the whole run record (`/api/run`) is megabytes, this is kilobytes, so the
    Netlify copy can keep one for every passported voyage."""
    from nothingup.viable import ledger_read, store

    got = store.rows(
        "select run_id, name, ship, hardware, started, finished, status, tokens_seen, wall_minutes, corpus_version, "
        "spec_json from fleet.runs where run_id = :r", r=run_id)
    if not got:
        return {"run_id": run_id, "run": None, "why": "no voyage by that mark"}
    r = dict(got[0])
    try:
        spec = json.loads(r.pop("spec_json") or "{}")
    except (TypeError, ValueError):
        spec = {}
    for k in ("started", "finished"):
        if r.get(k) is not None and not isinstance(r[k], str):
            r[k] = r[k].isoformat()
    try:
        series = ledger_read.metrics(run_id, ",".join(VOYAGE_READINGS + ("model/params_total", "plan/tokens_total",
                                                                   "tokens_seen")), "12")
    except Exception:  # noqa: BLE001
        series = {}
    first = lambda k: (series.get(k) or [[], []])[1][0] if (series.get(k) or [[], []])[1] else None  # noqa: E731
    if r.get("tokens_seen") is None and (series.get("tokens_seen") or [[], []])[1]:
        r["tokens_seen"] = int(series["tokens_seen"][1][-1])  # at sea: the run's own count so far
    if not r.get("finished") and r.get("wall_minutes") is None and r.get("started"):
        import datetime as _dt

        r["wall_minutes"] = (_dt.datetime.now(_dt.UTC) - _dt.datetime.fromisoformat(r["started"])).total_seconds() / 60
    d = spec.get("data") or {}
    stages = [{"name": st.get("name") or st.get("recipe"), "recipe": st.get("recipe"),
               "passes": st.get("passes") or d.get("passes") or 1} for st in d.get("stages") or []]  # fmt: skip
    pp = for_run(run_id)
    if not stages:
        pp_stages = ((pp.get("passport") or {}).get("training") or {}).get("stages") or []
        cb_stages = pp_stages if pp_stages else _stages_from_corpus_builds(run_id, spec, r.get("tokens_seen"))
        stages = [
            {
                "name": st.get("name") or st.get("recipe"),
                "recipe": st.get("recipe"),
                "passes": st.get("passes") or 1,
                **({"tokens": st.get("tokens")} if st.get("tokens") is not None else {}),
                **({"kind": st.get("kind")} if st.get("kind") else {}),
                **({"books": st.get("books")} if st.get("books") is not None else {}),
            }
            for st in cb_stages
        ]
    return {
        "run_id": run_id, "run": r, "params": first("model/params_total"), "tokens_planned": first("plan/tokens_total"),
        "stages": stages, "readings": {k: series[k] for k in VOYAGE_READINGS if series.get(k)},
        "passport": pp.get("passport"), "why": pp.get("why"),
    }
