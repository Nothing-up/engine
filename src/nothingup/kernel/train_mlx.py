"""The one training loop: step, record, evaluate, checkpoint, resume. Same code for every preset."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
except (
    ImportError
):  # a CUDA box without MLX: a torch voyage (thorp/train_torch.py) needs none of it
    mx = nn = optim = tree_flatten = tree_map = tree_unflatten = cast(Any, None)

from nothingup.kernel import paths, protocols, train_common
from nothingup.kernel import spec as run_spec_mod
from nothingup.kernel.models.backend import backend_of
from nothingup.kernel.spec import NOT_HASHED, canonical, run_id  # noqa: F401
from nothingup.kernel.step_mlx import (  # noqa: F401
    _AT_END_PREFIX,
    AT_END,
    AT_END_ENV,
    CONCLUSION_SPAN,
    CONCLUSION_WORDS,
    DEFER_ABROAD_ENV,
    KEYED,
    METRE_PATTERNS,
    RIDDLES,
    SNAPSHOT_PREFIX,
    WAIVED_KIND,
    WRITERS,
    Stop,
    _stops,
    _voyages_waiting,
    aboard_every,
    abroad,
    accumulated_grads,
    at_end_only,
    build_model,
    check_scaffold,
    checkpoint_root,
    checkpoint_steps,
    conclusion_ids,
    copy_mask,
    copy_weighted,
    deferred_abroad,
    empty_riddles,
    evaluate_in_loop,
    exit_code,
    init_model,
    latest_checkpoint,
    load_master,
    load_teacher,
    lr_at,
    make_optimizer,
    metre_flags,
    metre_target,
    micro_rows,
    offline_evaluators,
    offline_plan,
    parent_run,
    pending_offline,
    pinned_steps,
    plateau_steps,
    probe_at,
    probe_windows,
    prune_checkpoints,
    prune_plan,
    pull_idle,
    record_eval_sets,
    record_setup,
    restore_inherited,
    retain,
    retention,
    riddle_batch,
    riddle_losses,
    run_evaluators,
    save_checkpoint,
    save_snapshot,
    saved_weights,
    scaffold_head_losses,
    scaffold_loss,
    scaffold_on,
    scaffold_phase,
    scaffold_picks,
    scaffold_weight,
    scaffold_weights,
    scale_inherited,
    score,
    scored_at,
    scoring_model,
    seeded_master,
    set_lr,
    shaped_like,
    stop_flag,
    stoppable,
    teacher_targets,
    thinned_aboard,
    to_compute,
    transplant_heads,
    unscored_steps,
    waive_offline,
    writers_deferred,
)
from nothingup.kernel.train_common import load_spec, set_name

coordinated = protocols.hook_proxy("coordinated_mod")
evaluators = protocols.hook_proxy("evaluators_mod")
manifest = protocols.hook_proxy("manifest_mod")
shards = protocols.hook_proxy("shards_mod")
tokmod = protocols.hook_proxy("tokeniser_mod")
_ledger = protocols.hook_proxy("ledger_mod")


def Ledger(*a, **k):
    return _ledger.Ledger(*a, **k)


def reader(*a, **k):
    return _ledger.reader(*a, **k)


def recorder(*a, **k):
    return _ledger.recorder(*a, **k)


METRICS_EVERY = 50


# ---------------------------------------------------------------- the spec


# Spec loading (`load_spec`), hashing (`NOT_HASHED`, `canonical`, `run_id`), and `set_name`
# are imported from `nothingup.kernel.spec` / `nothingup.kernel.train_common` as the single source of truth.


# ---------------------------------------------------------------- environment


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=paths.ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


_hardware: str | None = None


def hardware() -> str:
    global _hardware
    if _hardware is None:
        try:
            out = subprocess.run(
                ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            j = json.loads(out)
            hw = j["SPHardwareDataType"][0]
            gpu = (j.get("SPDisplaysDataType") or [{}])[0]
            parts = [
                hw.get("machine_name", ""),
                hw.get("chip_type", ""),
                hw.get("number_processors", ""),
                f"{gpu.get('sppci_cores', '?')} GPU cores",
                hw.get("physical_memory", ""),
            ]
            _hardware = " · ".join(str(p) for p in parts if p)
        except Exception as e:  # noqa: BLE001
            _hardware = f"unknown ({e.__class__.__name__})"
    return _hardware


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Log:
    def __init__(self, path: Path | None):
        self.f = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")  # noqa: SIM115

    def __call__(self, *a):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a)
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


# ---------------------------------------------------------------- preparation


class RefusedBook(RuntimeError):
    pass


@dataclass
class Prepared:
    recipe: list[str]
    eval_sets: dict[str, list[str]]
    missing: dict[str, list[str]] = field(default_factory=dict)
    tokeniser: Any = None
    first: list[str] = field(default_factory=list)  # a curriculum's opening books (data.first)
    stage_recipes: list[list[str]] = field(default_factory=list)  # each training stage's books
    corpus: dict | None = None  # the recorded corpus version this voyage will claim (id + digest), if any

    def books(self) -> dict[str, Any]:
        ids = set(self.recipe) | {b for s in self.eval_sets.values() for b in s}
        return manifest.get_many(sorted(ids))


ListResolver = Callable[[str], tuple[list[str], list[str]]]  # path -> (book ids, missing titles)


def gutenberg_resolver(list_path: str) -> tuple[list[str], list[str]]:
    base, gutenberg = protocols.require_hook("sources_base_mod")(), protocols.require_hook("sources_gutenberg_mod")()

    # rows naming a book directly ("<source>:<identifier>" in the text column: archive:<id>,
    # gutenberg:<number>, local:<book id>) go through the general fetcher; the rest are matched by
    # title on Gutenberg as before (2026-11-07)
    rows = gutenberg.read_list(list_path)
    if rows and all(base.is_ref(r.text) for r in rows):
        return base.fetch_refs(rows, set_name=gutenberg.set_for_list(list_path))
    resolutions = gutenberg.resolve_list(list_path)
    cand_ids = [gutenberg.book_id(r.chosen) for r in resolutions if r.chosen is not None]
    known = manifest.get_many(cand_ids)
    ids, missing = [], []
    set_name = gutenberg.set_for_list(list_path)
    for r in resolutions:
        if r.chosen is None:
            missing.append(f"{r.row.title} (unresolved)")
            continue
        bid = gutenberg.book_id(r.chosen)
        if bid in known and gutenberg.raw_path(r.chosen).exists():
            ids.append(bid)
            continue
        try:
            ids.append(gutenberg.fetch_and_register(r, set_name).id)
        except Exception as e:  # noqa: BLE001
            missing.append(f"{r.row.title} ({e})")
    return ids, missing


def refused_ids(list_path: str) -> list[str]:
    """A refused list's book ids, read without fetching a page (19 November). A refusal is checked by id alone
    (`check_refusals`), so the charter carries no text for these lists (`charter.resolution_texts`); but `prepare`
    resolved them with `gutenberg_resolver`, which fetches and registers every row, so a box downloaded each refused
    book from Gutenberg one request every two seconds with retries: 9 to 13 minutes of every hire since 17 November
    (hole-cards.csv and hole-cards-v2.csv, 33 books, reproduced at 530 s here). A title-matched row is its resolved
    Gutenberg number; a ref row is the id its source would register it under."""
    base, bulk, gutenberg = protocols.require_hook("sources_base_mod")(), protocols.require_hook("sources_bulk_mod")(), protocols.require_hook("sources_gutenberg_mod")()

    rows = gutenberg.read_list(list_path)
    if rows and all(base.is_ref(r.text) for r in rows):
        out = []
        for r in rows:
            key, ident = r.text.split(":", 1)
            if key == "local":
                out.append(ident)
            elif key in base._sources():
                out.append(f"{base._sources()[key].prefix}{ident}")
            elif (src := bulk.bulk_sources().get(key)) is not None:
                out.append(f"{src.prefix}{ident}")
        return out
    return [gutenberg.book_id(r.chosen) for r in gutenberg.resolve_list(list_path) if r.chosen is not None]


def check_refusals(recipe: list[str], refused: dict[str, list[str]]) -> None:
    clash = {name: sorted(set(recipe) & set(ids)) for name, ids in refused.items()}
    clash = {k: v for k, v in clash.items() if v}
    if clash:
        raise RefusedBook(f"recipe contains refused books: {clash}")


def passport_at_end(rid: str, rec, log) -> dict:
    """The last act (18 November, the S5 policy `passport`): a voyage that ends emits its passport, and one that
    cannot is recorded as unfinished rather than finished."""
    passport = protocols.require_hook("passport_mod")()

    try:
        return passport.end_of_voyage(rid, rec, log)
    except Exception as e:  # noqa: BLE001  a passport that cannot be written must not cost the run's record
        log(f"passport: not emitted ({e.__class__.__name__}: {e})")
        return {"ok": False, "status": "unfinished: no passport", "why": str(e)}


def _megashard_manifest_sha(pack_refs: list[str], manifests: list[dict]) -> str:
    """Compute a deterministic SHA-256 across one or more megashard pack manifests."""
    parts: list[str] = []
    for ref, mf in zip(pack_refs, manifests, strict=True):
        mf_sha = str(mf.get("sha256") or mf.get("manifest_sha256") or "").strip()
        if not mf_sha:
            mf_sha = hashlib.sha256(
                json.dumps(mf, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        if len(manifests) == 1:
            return mf_sha
        parts.append(f"{ref}\t{mf_sha}")
    return hashlib.sha256("\n".join(sorted(parts)).encode("utf-8")).hexdigest()


def _corpus_to_claim(
    log,
    *,
    book_ids: list[str] | None = None,
    rid: str | None = None,
    manifest_sha: str | None = None,
) -> dict | None:
    """The corpus digest a voyage claims at sailing.

    Prefers the deterministic per-run digest computed strictly over the exact `library.documents` rows this run
    reads (`book_ids` / `fleet.run_documents`), so unrelated Library additions never invalidate a run's corpus hash.
    For megashard specs whose pack IDs are not rows in `library.documents`, uses the deterministic manifest SHA-256
    directly instead of falling back to a full-register `corpus_digest.verify()` scan (which can OOM coordinators).
    Falls back to legacy global `library.corpus_versions` only for non-megashard specs when `book_ids` is empty
    or unmatched in Postgres.

    On a hired box there is no store to ask (the ledger is SQLite): the voyage sails with no local digest and
    `charter_poll.passport_at_home()` stamps the per-run digest at home from `prep.corpus` / `fleet.run_documents`."""
    if os.environ.get("NOTHINGUP_PAPERS"):
        log("corpus: digest skipped on remote box (no local store)")
        return None
    try:
        corpus_digest = protocols.require_hook("corpus_digest_mod")()

        if book_ids and hasattr(corpus_digest, "for_book_ids"):
            per_run = corpus_digest.for_book_ids(book_ids, run_id=rid)
            if per_run is not None:
                log(
                    f"corpus: {per_run['version']} ({per_run['digest'][:12]}, "
                    f"{per_run['rows']:,} docs) — per-run digest"
                )
                return {
                    "version": per_run["version"],
                    "digest": per_run["digest"],
                    "rows": per_run["rows"],
                    "holes": per_run["holes"],
                    "scope": "run_documents",
                }

        if manifest_sha:
            ver = f"megashard:{manifest_sha[:12]}"
            log(
                f"corpus: {ver} ({manifest_sha[:12]}, {len(book_ids or []):,} pack entries) "
                "— megashard manifest digest"
            )
            return {
                "version": ver,
                "digest": manifest_sha,
                "rows": len(book_ids or []),
                "holes": 0,
                "scope": "megashard_manifest",
            }

        version = corpus_digest.latest()
        if version is None:
            log("corpus: no version recorded: this run will carry no digest and its passport will be refused")
            return None
        state = corpus_digest.verify(version["id"])
        if not state["matches"]:
            log(f"corpus: the register has moved since {version['id']} was recorded "
                f"({state['stored'][:12]} -> {state['now'][:12]}): record a new version, or this run carries none")
            return None
        log(f"corpus: {version['id']} ({version['digest'][:12]}) — the run will carry it")
        return {"version": version["id"], "digest": version["digest"]}
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  a box without a store still sails; it just cannot claim a corpus
        log(f"corpus: no digest available here ({e})")
        return None


def _checkpoint_tokeniser(rid: str) -> str | None:
    """The tokeniser a voyage's latest checkpoint was written with, if it has one."""
    try:
        ck = latest_checkpoint(rid)
        return json.loads((ck / "state.json").read_text()).get("tokeniser_id") if ck else None
    except Exception:  # noqa: BLE001
        return None


def _grafted(tid: str) -> bool:
    """Whether a tokeniser on this machine is a seed's piece table under another cleaning (tokeniser.graft)."""
    try:
        return bool(json.loads((paths.tokenisers_dir() / tid / "settings.json").read_text()).get("pieces_of"))
    except Exception:  # noqa: BLE001
        return False


def _seed_tokeniser(seed) -> str | None:
    """The tokeniser a leg's seed was trained with, from the seed's own checkpoint: the newest finished run of
    that name (the one `seeded_master` will take), or, before the seed has docked, the run of that name now at
    sea, so a queued leg can be prepared and checked while its seed still sails. None when the spec names no
    seed or no run of that name has a checkpoint yet."""
    if not isinstance(seed, dict) or not seed.get("run"):
        return None
    versioning = protocols.require_hook("versioning_mod")()

    ref = str(seed["run"])
    try:
        if versioning.is_run_id(ref):
            row = reader().get_run(ref)
        else:
            row = reader().get_run_by_name(ref, finished=True) or reader().get_run_by_name(ref)
    except Exception:  # noqa: BLE001  (no ledger on a box: seeded_master is the check that refuses)
        return None
    return _checkpoint_tokeniser(row["run_id"]) if row else None


def prepare(
    spec: dict, resolver: ListResolver = gutenberg_resolver, log=print, known: bool | None = None,
    sailed: str | None = None,
) -> Prepared:
    """`sailed` is the run this spec was read from when the spec has since been changed (a rescore swaps the
    eval sets, which moves run_id(spec)): its checkpoint says which tokeniser the voyage was trained with."""
    d = spec["data"]
    # A Beginner's five-wing diet becomes the recipe the loader already reads (2 December). Applied before anything
    # resolves the recipe, and refused by name when a wing asked for has no list.
    protocols.require_hook("wing_lists_mod")().apply(spec)  # nothingup.corpus.wing_lists, by the hook (layer 0)
    d = spec["data"]
    # S3, the gate (thorp/liberty_machine.py): every enforced S5 policy applied to a new run, before it reads a page. A rescore
    # re-runs prepare with the spec's eval sets changed, which changes run_id(spec): the run is known by definition,
    # so the reader passes `known=True` rather than letting the gate mistake it for a new voyage (8 November: three
    # eval commands refused for a fitout their run already sailed under).
    liberty_machine = protocols.require_hook("liberty_machine_mod")()

    if os.environ.get("NOTHINGUP_SHIP_LOG") != "1":
        if known is None:  # training (a re-score passes `known`: it changes the eval sets on purpose)
            known = train_common.already_sailed(run_id(spec), reader())
            if train_common.launch_id_of(spec):  # an edited spec keeps its launch id, so a resume is checked too
                from nothingup.viable import charter_stages

                if problems := charter_stages.verify_launch_spec(spec):
                    raise liberty_machine.GateRefused(f"S3 gate, policy 'charter': {'; '.join(problems)}")
        for note in liberty_machine.gate(spec, known_run=known):
            log(f"S3 gate: {note}")
    # Megashards fast-path (25 November): when `data.megashards` or wing-mixing `data.mix` (dict/list, no `data.recipe`)
    # is declared, read the packed manifest(s) directly without resolving per-book CSV lists or re-encoding `.npy` shards.
    mix_refs = train_common._mix_refs(d["mix"]) if isinstance(d.get("mix"), (dict, list)) else []
    if d.get("megashards") or (mix_refs and not d.get("recipe")):
        tokeniser_bpe = protocols.require_hook("tokeniser_bpe_mod")()
        single_pack = bool(d.get("megashards"))
        pack_refs = [str(d["megashards"]).strip()] if single_pack else [str(r).strip() for r in mix_refs if str(r).strip()]
        manifests: list[dict] = []
        pack_dirs: list[Path] = []
        for pack_ref in pack_refs:
            is_cloud_uri = pack_ref.startswith(("az://", "hf://", "s3://"))
            is_file_uri = pack_ref.startswith("file://")
            if is_cloud_uri:
                slug = pack_ref.rstrip("/").rsplit("/", 1)[-1]
                pack_dir = paths.data_dir() / "megashards" / slug
            elif is_file_uri:
                pack_dir = Path(pack_ref[len("file://") :]).expanduser().resolve()
            else:
                pack_dir = paths.resolve(pack_ref)
            pack_dirs.append(pack_dir)
            mf_path = pack_dir / "manifest.json"
            manifest_only = os.environ.get("NOTHINGUP_MEGASHARD_MANIFEST_ONLY") == "1" or is_cloud_uri
            need_bins = (not manifest_only) and (not mf_path.is_file() or not any(pack_dir.glob("shard-*.bin")))
            need_tok = (
                spec.get("tokeniser", {}).get("kind") == "byte-bpe"
                and not (pack_dir / "tokenizer" / "tokenizer.json").is_file()
            )
            if not mf_path.is_file() or need_bins or need_tok:
                from nothingup.kernel import object_store

                if is_cloud_uri or is_file_uri:
                    st = object_store.open_store(pack_ref)
                    prefix = ""
                else:
                    st = object_store.open_shard_store()
                    if st is None:
                        from nothingup.viable.s1_operations import shard_bucket

                        s_uri = shard_bucket.store_uri()
                        if s_uri:
                            st = shard_bucket.open_store(s_uri, token=shard_bucket.box_token(s_uri) or None)
                    prefix = (
                        str(d.get("megashards_prefix") or f"megashards/{pack_dir.name}")
                        if single_pack
                        else pack_ref.strip("/")
                    )
                if st is not None:
                    pack_dir.mkdir(parents=True, exist_ok=True)
                    mf_key = f"{prefix}/manifest.json" if prefix else "manifest.json"
                    if manifest_only:
                        loc = f"{st.uri}/{prefix}" if prefix else st.uri
                        log(f"megashards: fetching manifest & tokenizer from {loc} -> {pack_dir}")
                        st.download_file(mf_key, mf_path)
                        for tf in ("tokenizer/tokenizer.json", "tokenizer/settings.json"):
                            tkey = f"{prefix}/{tf}" if prefix else tf
                            if st.exists(tkey):
                                st.download_file(tkey, pack_dir / tf)
                    else:
                        log(f"megashards: syncing {prefix or st.uri} from {st.uri} -> {pack_dir}")
                        st.sync_down(prefix, pack_dir)
            manifests.append(json.loads(mf_path.read_text(encoding="utf-8")))
        t = spec["tokeniser"]
        mf_tok_id = next((str(mf.get("tokeniser_id") or "") for mf in manifests if mf.get("tokeniser_id")), "")
        tok_id = str(t.get("id") or mf_tok_id)
        if t.get("kind") == "byte-bpe":
            pack_tok = next(
                (pd / "tokenizer" for pd in pack_dirs if (pd / "tokenizer" / "tokenizer.json").is_file()),
                None,
            )
            if pack_tok is not None:
                tok_dir = pack_tok
            elif t.get("path"):
                tok_dir = paths.resolve(t["path"])
            else:
                tok_dir = paths.tokenisers_dir() / tok_id
            tok = tokeniser_bpe.load_byte_bpe(tok_dir)
        else:
            tok = tokmod.load(tok_id)
        eval_sets = {set_name(p): resolver(p)[0] for p in (spec.get("eval") or {}).get("sets") or []}
        book_ids = sorted({b["book_id"] for mf in manifests for b in mf.get("books") or []}) or ["megashard"]
        total_shards = sum(len(mf.get("shards") or []) for mf in manifests)
        total_tokens = sum(
            int(mf.get("total_tokens") or sum(int(s.get("tokens", 0)) for s in mf.get("shards") or []))
            for mf in manifests
        )
        dtype_lbl = manifests[0].get("dtype") if manifests else None
        wing_lbl = f"{len(manifests)} wing(s), " if not single_pack else ""
        log(
            f"megashards: {wing_lbl}{total_shards} shard(s), {total_tokens:,} tokens "
            f"({dtype_lbl}), tokeniser {tok.id[:12]} vocab {tok.vocab_size}"
        )
        manifest_sha = _megashard_manifest_sha(pack_refs, manifests)
        return Prepared(
            recipe=book_ids,
            eval_sets=eval_sets,
            tokeniser=tok,
            corpus=_corpus_to_claim(
                log, book_ids=book_ids, rid=run_id(spec), manifest_sha=manifest_sha
            ),
        )
    # RLSpec fast-path (Path B — SimPO / Dr.GRPO / RFT): when `spec["rl"]` is set with no `data.megashards`,
    # `data.mix`, or `data.recipe`, resolve the byte-bpe tokeniser and build a deterministic corpus claim from
    # `rl.prompts_sha256` without running a 909k-row register verify() or reading book recipes.
    if spec.get("rl") is not None and not d.get("recipe"):
        if train_common.is_rl_spec(spec):
            tokeniser_bpe = protocols.require_hook("tokeniser_bpe_mod")()
            rl_cfg = spec.get("rl") or {}
            t = spec["tokeniser"]
            tok_id = str(t.get("id") or _seed_tokeniser(spec.get("seed_from") or spec.get("init") or spec.get("from")) or "")
            if t.get("kind") == "byte-bpe":
                tok_dir: Path | None = None
                if t.get("path"):
                    cand = paths.resolve(t["path"])
                    if (cand / "tokenizer.json").is_file():
                        tok_dir = cand
                if tok_dir is None and tok_id:
                    cand = paths.tokenisers_dir() / tok_id
                    if (cand / "tokenizer.json").is_file():
                        tok_dir = cand
                if tok_dir is None and tok_id:
                    # Fallback: fetch `tokenizer/` from NOTHINGUP_SHARD_STORE / NOTHINGUP_OBJECT_STORE if configured
                    from nothingup.kernel import object_store

                    st = object_store.open_shard_store() or object_store.open_store()
                    if st is not None:
                        dst_dir = paths.tokenisers_dir() / tok_id
                        for prefix in (f"tokenisers/{tok_id}", f"tokenizers/{tok_id}", "tokenizer", ""):
                            tkey = f"{prefix}/tokenizer.json" if prefix else "tokenizer.json"
                            if st.exists(tkey):
                                dst_dir.mkdir(parents=True, exist_ok=True)
                                st.download_file(tkey, dst_dir / "tokenizer.json")
                                skey = f"{prefix}/settings.json" if prefix else "settings.json"
                                if st.exists(skey):
                                    st.download_file(skey, dst_dir / "settings.json")
                                if (dst_dir / "tokenizer.json").is_file():
                                    tok_dir = dst_dir
                                    break
                if tok_dir is None:
                    tok_dir = paths.resolve(t["path"]) if t.get("path") else (paths.tokenisers_dir() / tok_id)
                tok = tokeniser_bpe.load_byte_bpe(tok_dir)
            else:
                tok = tokmod.load(tok_id)
            eval_sets = {set_name(p): resolver(p)[0] for p in (spec.get("eval") or {}).get("sets") or []}
            prompts_sha = str(rl_cfg.get("prompts_sha256") or "").strip().lower()
            if len(prompts_sha) < 12:
                seed_str = json.dumps(
                    {
                        "prompts_path": str(rl_cfg.get("prompts_path") or ""),
                        "mode": str(rl_cfg.get("mode") or ""),
                        "steps": int(rl_cfg.get("steps") or 0),
                    },
                    sort_keys=True,
                )
                prompts_sha = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
            ver = f"rl_prompts:{prompts_sha[:12]}"
            corpus = {
                "version": ver,
                "digest": prompts_sha,
                "rows": int(rl_cfg.get("prompts_count") or 0),
                "holes": 0,
                "scope": "rl_prompts",
            }
            log(
                f"rl: mode={rl_cfg.get('mode')} prompts={rl_cfg.get('prompts_path')} "
                f"sha={prompts_sha[:12]} tokeniser={tok.id[:12]} vocab={tok.vocab_size}"
            )
            return Prepared(
                recipe=["rl_prompts"],
                eval_sets=eval_sets,
                tokeniser=tok,
                corpus=corpus,
            )
    # a line a step, so silence is never ambiguous: three voyages went quiet here for five minutes and were
    # read as hung (9 November). Each stage resolves once, and says how many books it found.
    stage_recipes = []
    for st in d.get("stages", []):
        name = st.get("name") or st["recipe"]
        log(f"preparing: stage {name} ({st['recipe']})")
        ids, miss = resolver(st["recipe"])
        log(f"preparing: stage {name}: {len(ids)} books, {len(miss)} missing")
        stage_recipes.append((ids, miss))
    if not stage_recipes:
        log(f"preparing: {d['recipe']}")
    if stage_recipes:  # training stages: the recipe is every stage's shelf together
        seen: dict[str, None] = {}
        for ids, _ in stage_recipes:
            seen.update(dict.fromkeys(ids))
        recipe, missing_recipe = list(seen), [m for _, miss in stage_recipes for m in miss]
    else:
        recipe, missing_recipe = resolver(d["recipe"])
    # refused lists by id only (refused_ids): fetching them cost every hire 9 to 13 minutes (19 November)
    refuse_ids = refused_ids if resolver is gutenberg_resolver else (lambda p: resolver(p)[0])
    refused = {set_name(p): refuse_ids(p) for p in d.get("refuse", [])}
    eval_sets, missing = {}, {}
    for p in spec["eval"]["sets"]:
        ids, miss = resolver(p)
        eval_sets[set_name(p)] = ids
        missing[set_name(p)] = miss
    check_refusals(recipe, {**refused, **eval_sets})
    # admission (18 November, the corpus chain's second link): a voyage reads only titles the register holds. Until
    # now get_many dropped the rest in silence; `thorp/admission.py` refuses them by name, before a page is read.
    admission = protocols.require_hook("admission_mod")()

    shelves = {"recipe": recipe}
    for (ids, _), st in zip(stage_recipes, d.get("stages", []), strict=True):
        shelves[f"stage {st.get('name') or st['recipe']}"] = ids
    admitted = admission.check(shelves)
    log(f"admission: {sum(admitted.values()):,} titles, all admitted")  # "regist…" is the charter log's own word
    corpus = _corpus_to_claim(log, book_ids=recipe, rid=run_id(spec))
    absent_eval = {name: gone for name, ids in eval_sets.items() if (gone := admission.unknown(ids))}
    if absent_eval:
        log("admission: eval titles not in the register: "
            + ", ".join(f"{name} {len(gone)}" for name, gone in absent_eval.items()))
    missing["recipe"] = missing_recipe
    prep = Prepared(recipe=recipe, eval_sets=eval_sets, missing=missing, corpus=corpus)
    prep.stage_recipes = [ids for ids, _ in stage_recipes]
    if d.get("first"):
        prep.first, missing["first"] = resolver(d["first"])
        admission.check({"curriculum": prep.first})
    t = spec["tokeniser"]
    # train_on: "recipe" (the default) or a list path, so runs on different shelves can share one
    # tokeniser and differ only in what they read (the data-lever experiment, 2026-11-06)
    train_on = t.get("train_on", "recipe")
    tok_books = recipe if train_on == "recipe" else resolver(train_on)[0]
    settings = {"kind": t["kind"], "vocab": t["vocab"], "byte_fallback": t.get("byte_fallback", True)}
    if "split_digits" in t:
        # 16 November: a spec may merge digits into multi-digit pieces. Absent keeps the old default (split), so every
        # tokeniser already on disk keeps its id and a voyage that names it gets a new one.
        settings["split_digits"] = bool(t["split_digits"])
    cleaning = protocols.require_hook("cleaning_mod")()

    clean = cleaning.version_of(
        spec
    )  # data.clean: the text as read, training and held-out decks alike
    if clean != "raw":  # a raw voyage keeps its old tokeniser id
        settings["clean"] = clean
    # the control tokens a voyage declares become single pieces (11 November: until now `symbols` was
    # read by the SOP check and never passed on, so every "control-token" arm split its markers into
    # byte pieces). The tokeniser's own specials are not user-defined pieces; a plain voyage declares
    # none and keeps its tokeniser id. A voyage that already has a checkpoint keeps the tokeniser that
    # checkpoint was written with, so a resume or a rescore of an earlier sailing reads it as it was trained.
    symbols = tokmod.user_symbols(t.get("symbols"))
    if symbols:
        before = tokmod.tokeniser_id(tok_books, {**tokmod.DEFAULTS, **settings})
        if _checkpoint_tokeniser(sailed or run_id(spec)) == before:
            log(f"control tokens: this voyage's checkpoint was written without them as pieces; kept as trained ({before[:12]})")
        else:
            settings["symbols"] = symbols
            log(f"control tokens: {len(symbols)} declared as single pieces")
    log(f"cleaning: {clean}")
    # a leg reads with its seed's pieces (11 November, the return leg): the tokeniser's id carries the cleaning,
    # so a leg that cleans its text another way than its seed would build a second tokeniser, and the merges
    # learned from differently cleaned text need not land on the same ids (thorp/tokeniser.py graft). A voyage
    # that already has a checkpoint keeps the tokeniser it was written with.
    own_tid = tokmod.tokeniser_id(tok_books, {**tokmod.DEFAULTS, **settings})
    kept_tid = _checkpoint_tokeniser(sailed or run_id(spec))
    seed_tid = _seed_tokeniser(spec.get("seeded_from"))
    want_tid = str((spec.get("tokeniser") or {}).get("id") or "").strip()
    if want_tid:
        # a family's tokeniser by id (16 November): a leg loads exactly these pieces instead of re-deriving
        # them from its own cleaning, so the seed's weights line up. A leg must not read a tokeniser that is
        # not its seed's: the id is the family's, and the seed carries it.
        if seed_tid and seed_tid != want_tid:
            raise ValueError(f"tokeniser.id {want_tid} is not the seed's ({seed_tid}): a leg reads with its seed's pieces")
        prep.tokeniser = tokmod.load(want_tid)
        log(f"tokeniser: the family's pieces ({want_tid[:12]}) loaded by id; the text is cleaned {clean}")
    elif kept_tid and kept_tid != own_tid and _grafted(kept_tid):
        log(f"tokeniser: this voyage's checkpoint was written with its seed's pieces ({kept_tid[:12]}); kept")
        prep.tokeniser = tokmod.load(kept_tid)
    elif seed_tid and seed_tid != own_tid and not kept_tid:
        prep.tokeniser = tokmod.graft(seed_tid, tok_books, settings)
        log(f"tokeniser: the seed's pieces ({seed_tid[:12]}) read with this leg's cleaning ({clean}): "
            f"{prep.tokeniser.id[:12]}, not a second tokeniser of its own ({own_tid[:12]})")  # fmt: skip
    else:
        log(f"tokeniser: training or loading on {len(tok_books)} books ({train_on})")
        prep.tokeniser = tokmod.train_or_load(tok_books, settings)
    log(f"tokeniser {prep.tokeniser.id[:12]} vocab {prep.tokeniser.vocab_size}; sharding")
    for b in recipe + [b for s in eval_sets.values() for b in s]:
        shards.encode(prep.tokeniser.id, b, prep.tokeniser)
    return prep



def train(
    spec: dict, prep: Prepared, rec: Any | None = None, stop_after: int | None = None, log=None
) -> dict:
    """Train (or resume) the run this spec describes. stop_after simulates an interruption."""
    if (
        backend_of(spec) == "torch"
    ):  # the same loop on PyTorch, for NVIDIA GPUs (thorp/train_torch.py)
        from nothingup.kernel import train_torch

        return train_torch.train(spec, prep, rec, stop_after=stop_after, log=log)
    MetricBuffer, flush_every = _ledger.MetricBuffer, _ledger.flush_every

    rec = rec or recorder()
    # the per-step metrics, written `ledger.flush_every` steps at a time (11 November, item 4); whatever waits is
    # written on the way out of an exception too, before it reaches the caller (which marks the run failed)
    buf = MetricBuffer(rec, every=flush_every(spec))
    with stoppable():  # SIGTERM/SIGHUP: checkpoint the step under way and stop (item 10)
        try:
            return _train(spec, prep, rec, buf, stop_after, log)
        except BaseException:
            buf.flush_quietly()
            raise



def _train(spec: dict, prep: Prepared, rec: Any, buf, stop_after: int | None, log) -> dict:
    """train's MLX loop; `buf` holds the per-step metrics until they are flushed."""
    rid = run_id(spec)
    rec = rec or recorder()
    log = log or Log(paths.runs_dir() / f"{rid}.log")
    buf.log = log
    run_spec_mod.RunSpec.from_dict(spec).check_backend("mlx")
    o, m = spec["optim"], spec["model"]
    precision = o.get("precision", "bf16")
    tok = prep.tokeniser
    stream: Any = train_common.build_stream(spec, prep)
    total = stream.total_steps

    model = build_model(spec, tok.vocab_size)
    counts = model.parameter_counts()
    master: Any = tree_map(lambda p: p.astype(mx.float32), model.parameters())
    opt: Any = make_optimizer(o)

    start, tokens_seen, wall_before = 0, 0, 0.0
    st: dict[str, Any] = {}
    ckpt = latest_checkpoint(rid)
    seed = spec.get("seeded_from")  # grow a finished smaller run into this model (growth.py)
    inherit = None
    if seed:
        grown, inherit = seeded_master(spec, seed, master, tok.vocab_size, log, tokeniser_id=tok.id)
        if ckpt is None:
            master = grown
    handed = None
    if (
        spec.get("transplant") and ckpt is None
    ):  # hand over another run's trick (Magician's Apprentice)
        master, handed = transplant_heads(spec, master, log)
    if ckpt is not None:
        st = train_common.checkpoint_state(ckpt, tok.id)  # refused when its tokeniser is not this sailing's
        start, tokens_seen, wall_before = st["step"], st["tokens_seen"], st["wall_seconds"]
        # both rebuilt on the model's own tree: a checkpoint is a flat file, which cannot hold a module with no
        # weights (nn.RoPE: an empty `rope` in every layer), so every rotary voyage failed to resume (8 November,
        # leg 1b: KeyError 'rope' at its first step after the Postgres switch)
        master = shaped_like(load_master(ckpt), master)
        opt.init(master)
        opt_loaded = mx.load(str(ckpt / "optimizer.safetensors"))
        assert isinstance(opt_loaded, dict)
        opt.state = shaped_like(
            tree_unflatten(list(opt_loaded.items())), opt.state
        )
        rec.truncate_after(rid, start)
        log(f"resuming {rid[:12]} from {ckpt.name}")
    model.update(to_compute(master, precision))
    mx.eval(model.parameters())

    run_state = protocols.require_hook("run_state_mod")()

    train_common.record_start(spec, rid, prep, stream, counts, rec, log, start=start, hardware=hardware(), handed=handed)
    log(
        f"run {rid} ({spec.get('name')}): {m['preset']} {counts}, {total} steps x "
        f"{stream.tokens_per_step} tokens, {stream.unique_tokens} unique tokens/pass"
    )
    if o.get("micro_batch"):
        log(
            f"gradient accumulation: {int(o['micro_batch'])} tokens a micro-step; "
            f"the effective batch stays {stream.tokens_per_step} tokens"
        )

    cw = o.get("copy_weight")  # the copy-weighted tack (2026-11-07): {"alpha": a, "kind": ...}
    markers = (
        mx.array(conclusion_ids(tok), dtype=mx.int32)
        if cw and cw.get("kind") == "conclusion"
        else None
    )
    if markers is not None:
        log(f"conclusion-weighted tack: {markers.size} marker pieces, alpha {cw['alpha']}")
    teach = o.get(
        "teacher"
    )  # learning from a teacher run's predictions (2026-11-07): {run, alpha, temperature}
    teacher = load_teacher(teach, spec, tok.vocab_size, log) if teach else None

    sc = o.get(
        "scaffold"
    )  # the metre scaffold (2026-11-07): {weight, hold, fade, floor, heads, sample, riddles}
    # A scaffold pins attention heads. A mixer with no attention cannot carry it: the base's
    # scaffold is inherited into these arms and would fail as "scaffold names no heads" or a pin
    # on a layer with no attention. Skip it rather than pretend it applies. The mixer is not a
    # GPTConfig field -- it is in the ext JSON (thorp/models/components.py) -- so read the layer
    # plan for where attention is, not cfg.mixer (16 November: the first fix read a field that
    # does not exist, so it never fired and the four mixer arms failed again in 30 s).
    if sc:
        from nothingup.kernel.models import components

        cfg = getattr(model, "cfg", None)
        ext = components.decode(getattr(cfg, "ext", "")) if cfg is not None else {}
        attention = components.attention_positions(cfg, ext) if cfg is not None else []
        if not attention:
            log("scaffold skipped: this model has no attention heads to pin")
            sc = None
        elif not (sc.get("heads") or sc.get("riddles")):
            log("scaffold skipped: the scaffold names no heads or riddles")
            sc = None
    # what the scaffold needs before the first step; `probing` is the probe phase: the pull pulsed down, each pinned
    # head's distance logged every step
    picks, flags, sample, riddle_cfg, pools, probing = train_common.scaffold_setup(
        sc, tok, m["context"], model, log, lambda: metre_flags(tok, list(prep.recipe))
    )

    # attention alignment to a bigger teacher's cached heads (14 November, thorp/align.py: Falcon-H1-Tiny-90M on this
    # ship's pieces, fixed pairs or adaptive matching); absent, nothing below changes
    al = o.get("align")
    aligner: Any = None
    adapt: Any = None
    align_mod: Any = None
    adapt_mod: Any = None
    if al:
        from nothingup.kernel import align as align_mod

        aligner = align_mod.Aligner(al, model.depth() if hasattr(model, "depth") else model.cfg.layers,
                                    model.cfg.heads, seed=spec["seed"], log=log)
        # the pull adjusted as the voyage learns (optim.align.adapt, thorp/align_adapt.py): the same maths as the
        # torch loop's, on MLX (22 November — Justin: "ok MLX needs to support it"). The methods that need the pull's
        # gradient apart from the language model's (gradnorm, pcgrad) or extra gradients (meta) are not wired yet and
        # are refused rather than sailed as a silent `fixed`.
        from nothingup.kernel import align_adapt as adapt_mod

        _am = adapt_mod.method_of(al)
        adapt = adapt_mod.Adapt(al, aligner.slots, total, None, scaffold_weight, log=log, backend="mlx")
        adapt.load(st.get("align_adapt") if ckpt is not None else None)
        if adapt.method != "fixed":
            log(f"the pull adapts: {adapt.method} ({al.get('adapt')})")
        how = ("adaptive, " + str(al["adaptive"].get("pool", "all")) + f", every {aligner.every} steps"
               if aligner.adaptive else ", ".join(f"{li}.{hi}<-{k}" for (li, hi), k in zip(aligner.slots, aligner.keys, strict=True)))
        log(f"attention alignment to {aligner.maps.meta['teacher']} ({al['maps']}): {how}; {aligner.windows} windows a step; "
            f"weight {al.get('weight', 1.0)} to {al.get('hold', 0)}, faded by {al.get('fade')}")  # fmt: skip

    staged = train_common.scaffold_staged(sc, riddle_cfg)

    def loss_fn(mdl, x, y, sw, hw, rb, on, pull=True):
        # (batch, time) -> the mean per window, so the loss can be attributed to the window's book;
        # every window is the same length, so the mean of the window means is the batch mean.
        # `pull=False` is the plain step (pull_idle, 19 November): every pull's weight is zero at this step, so its
        # gradient is zero too, and the pinned maps and the riddles are not computed at all.
        dist = []  # each pinned head's distance from its card, whatever the weight (the probe phase reads it)
        # the stretch's long windows read no pinned head's map: the pull is zero by then at every class, and each map
        # is a (windows, length, length) array (data.Stretched; a probing voyage cannot stretch)
        long = x.shape[1] > int(m["context"]) or not pull
        if picks and sc and not sample and not long:
            logits, pats = mdl.forward_attending(x, picks)
            dist = scaffold_head_losses(pats, x, sc, teacher_targets(teacher, x, sc), flags)
            sl = scaffold_loss(
                pats, x, sc, on=on if staged else None, weights=hw, per_head=dist,
            )
        elif picks and sc and not long:  # the pull read on part of the batch: a second, smaller forward pass
            logits = mdl(x)
            xs = x[: int(sample["windows"]), : int(sample["length"])]
            _, pats = mdl.forward_attending(xs, picks)
            dist = scaffold_head_losses(pats, xs, sc, teacher_targets(teacher, xs, sc), flags)
            sl = scaffold_loss(
                pats, xs, sc, on=on if staged else None, weights=hw, per_head=dist,
            )
        else:
            logits, sl = mdl(x), mx.array(0.0)
        riddle = riddle_losses(mdl, rb, riddle_cfg) if riddle_cfg and pull else [mx.array(0.0), mx.array(0.0)]
        if staged:  # a riddle pulls only once its start has come
            riddle = [riddle[0] * on[-2], riddle[1] * on[-1]]
        parts = [sl] + riddle
        # 16 November: `mx.fast.cross_entropy` instead of `logits.astype(mx.float32)` then nn's loss. Same
        # per-token losses (bit-identical at the sizes tested, `tests/kernel/test_fast_ce.py`), from the bf16 logits
        # directly: it never holds the float32 cast or the log-softmax intermediate, so the loss peaks at a third
        # of what it did (805.3 MB against 268.5 MB at 4 x 1024 x 32,768). The 21m pairs a 32k-token batch with a
        # 32k-piece vocabulary, where that cast alone was 4.3 GB and the voyage peaked at 69.9 GB.
        ce = mx.fast.cross_entropy(logits, y)
        per_window = ce.mean(axis=1)
        if teacher is not None and float(teach.get("alpha", 0.5)) > 0:
            # distillation: the student's loss is (1 - alpha) x its own cross-entropy plus alpha x
            # the KL divergence from the teacher's softened bets to its own (times T^2, so the
            # gradient's size does not shrink with the temperature)
            T, a = float(teach.get("temperature", 1.0)), float(teach.get("alpha", 0.5))
            t_logits = mx.stop_gradient(teacher(x).astype(mx.float32)) / T
            s_logits = logits.astype(mx.float32) / T
            t_lp = t_logits - mx.logsumexp(t_logits, axis=-1, keepdims=True)
            s_lp = s_logits - mx.logsumexp(s_logits, axis=-1, keepdims=True)
            kl = (mx.exp(t_lp) * (t_lp - s_lp)).sum(axis=-1).mean()
            base = (1 - a) * per_window.mean() + a * T * T * kl
        elif not cw or not cw.get("alpha"):
            base = per_window.mean()
        else:
            # the copy-weighted tack: guesses the earlier text in the window could answer weigh
            # 1 + alpha, the rest 1, normalised by the total weight so the tack's size is comparable.
            # The per-window losses (and so the logged loss) stay unweighted.
            base = copy_weighted(ce, x, y, cw, markers)
        # the metre scaffold: the heads carry their own weights (the induction's fade), the riddles the
        # voyage's; zero in the content phase
        pull = parts[0] + sw * (parts[1] + parts[2]) if riddle_cfg else parts[0]
        if probing:  # a probing voyage logs every pinned head's distance beside the three parts
            parts = parts + [mx.stop_gradient(d) for d in dist]
        if aligner is not None:  # the alignment's pull, on its own windows; logged as the last part
            at, aidx, aw, awt = rb["align"]
            _, apats = mdl.forward_attending(at, aligner.picks)
            aheads = align_mod.align_loss_heads(apats, aligner.slots, aidx, aw)  # (n,) one distance a head
            if rb.get("align_s") is not None:  # uncertainty: its learned weight a head, under the schedule's envelope
                aloss = adapt.term(aheads, awt, rb["align_env"])
            else:
                aloss = (awt * aheads).mean()
            pull = pull + aloss
            parts = parts + [aloss]
        from nothingup.kernel.models.extras import (
            extra_loss,  # z-loss and a mixture of experts' balancing loss (14 November)
        )

        extra = extra_loss(mdl, logits, o)
        if extra is not None:
            base = base + extra
        return base + pull, per_window, mx.stack(cast(Any, parts))

    value_and_grad = nn.value_and_grad(model, loss_fn)
    step_fn = mx.compile(
        lambda x, y, sw, hw, rb, on: value_and_grad(model, x, y, sw, hw, rb, on),
        inputs=model.state,
        outputs=model.state,
    )
    # the plain step for the steps where every pull weighs nothing (pull_idle): its own compiled graph, built on first use
    plain_vg = nn.value_and_grad(model, lambda mdl, x, y, sw, hw, rb, on: loss_fn(mdl, x, y, sw, hw, rb, on, pull=False))
    plain_fn = mx.compile(
        lambda x, y, sw, hw, rb, on: plain_vg(model, x, y, sw, hw, rb, on),
        inputs=model.state,
        outputs=model.state,
    )
    no_riddles = empty_riddles()

    groups = model.param_groups()
    # the sieves: the weights as they stood at the last record, so the move per group is measured
    sieves = train_common.Sieves(groups, dict(tree_flatten(master)), start, lambda t: t.sum().item())
    books = train_common.BookLoss()  # the loss per book since the last record
    offline = offline_evaluators(spec)  # eval.offline: scored later from saved weights (`thorp score`)
    stop: Any = stop_flag()  # raised by SIGTERM/SIGHUP (stoppable): checkpoint this step and stop
    stop.log = log
    # per-voyage milestones (12 November): judged at the first evaluation at or after their step, and a
    # missed one that asks for a recall stops the voyage here, at a checkpoint
    from nothingup.kernel import milestones as milestones_mod

    ms = milestones_mod.declared(spec, total)
    judged_milestones: set[int] = milestones_mod.judged_in(ms, rid, rec) if ms and start else set()  # a resume keeps its verdicts

    step = start
    from nothingup.kernel.trainer import StepResult, TrainerEngine

    last_xy: list = [None, None]

    class MLXStepEngine:
        def step_item(self, batch) -> StepResult:
            nonlocal master, step, tokens_seen
            t0 = time.time()
            lr = lr_at(step, total, o)
            set_lr(opt, lr, o)
            tokens = mx.array(batch.tokens)
            sw = scaffold_weight(step, total, sc) if sc else 0.0
            hw_list = scaffold_weights(step, total, sc) if sc else []
            rb = riddle_batch(step, riddle_cfg, pools, no_riddles)
            hw_align: list[float] = []
            aw_now = 0.0
            hl_list: list[float] = []
            if aligner is not None:  # the alignment's windows and weight ride with the riddles' items (14 November)
                if aligner.adaptive:
                    aligner.rematch(model, step)
                hw_align = adapt.head_weights(step) if adapt is not None else [scaffold_weight(step, total, al)] * len(aligner.slots)
                aw_now = sum(hw_align) / len(hw_align)
                rb = {**rb, "align": (*aligner.batch(step), mx.array(hw_align, dtype=mx.float32)),
                      "align_s": mx.array(adapt.s.astype("float32")) if (adapt is not None and adapt.s is not None) else None,
                      "align_env": (adapt.envelope(step) if adapt is not None else aw_now)}
            x, y = tokens[:, :-1], tokens[:, 1:]
            # gradient accumulation (16 November): the loss of each micro-step is divided by the number of micro-steps
            # before backward, so the summed gradient is the full batch's; each micro-step is evaluated before the next
            # is built (or all of them would be held at once, which is the memory accumulation avoids).
            mr = micro_rows(o, x.shape[1], x.shape[0])
            on = mx.array(scaffold_on(step, total, sc) if (staged and sc) else [1.0], dtype=mx.float32)
            idle = pull_idle(step, total, sc, probing=probing, aligned=aligner is not None)
            if adapt is not None and adapt.method == "meta" and step % adapt.every == 0 and not idle:
                # first-order meta (thorp/align_adapt.py): the heads' gradients against a held-back batch's, which sets
                # their weights for this step and the ones after it
                at_, aidx_, aw_ = rb["align"][:3]
                adapt.meta_update_mlx(
                    model, (at_, aidx_, aw_),
                    lambda mdl, b: align_mod.align_loss_heads(mdl.forward_attending(b[0], aligner.picks)[1],
                                                              aligner.slots, b[1], b[2]),
                    x, y,
                )  # fmt: skip
            split = adapt is not None and adapt.method in adapt_mod.SPLIT and not idle
            if split:
                # two passes, not one: the pull's gradient has to be separated from the language model's for the balance
                # (gradnorm) or the projection (pcgrad), so the batch is read with the pull and again without it
                grads_all, loss_all, per_window, sl = accumulated_grads(
                    step_fn, x, y, (mx.array(sw, dtype=mx.float32), mx.array(hw_list, dtype=mx.float32), rb, on), mr,
                )  # fmt: skip
                # the same batch with the pull's weights zeroed: the term is still built (so the graph is the same
                # shape) but its value and its gradient are exactly zero, which is the language model's alone
                rb0 = {**rb, "align": (*rb["align"][:3], mx.zeros_like(rb["align"][3]))}
                grads_base, loss_base, _, _ = accumulated_grads(
                    step_fn, x, y, (mx.array(sw, dtype=mx.float32), mx.array(hw_list, dtype=mx.float32), rb0, on), mr,
                )  # fmt: skip
                flat_all, flat_base = dict(tree_flatten(grads_all)), dict(tree_flatten(grads_base))
                flat_pull = {k: flat_all[k] - flat_base[k] for k in flat_all}
                assert adapt is not None
                merged = adapt.combine(flat_base, flat_pull, aw_now, (loss_base, loss_all - loss_base))
                grads, loss_sum = tree_unflatten(list(merged.items())), loss_all
            else:
                grads, loss_sum, per_window, sl = accumulated_grads(
                    plain_fn if idle else step_fn, x, y,
                    (mx.array(sw, dtype=mx.float32), mx.array(hw_list, dtype=mx.float32), rb, on), mr,
                )  # fmt: skip
            # the clip is MLX's, once, on the accumulated gradient: clipping each micro-step would apply n scales
            grads, gnorm = optim.clip_grad_norm(grads, o["grad_clip"])
            # 18 November (the audit, 1.3): the total loss the step optimised and the gradient's norm, before they touch the
            # weights. The check below the update reads only the logged loss, which is cross-entropy alone in a scaffold,
            # teacher or copy-weight arm and misses a NaN in an auxiliary term; by then the weights were already written
            # (and the next checkpoint could keep them). Same stop as that check: FloatingPointError, nothing updated.
            gn = float(gnorm)  # the gradients are already evaluated (accumulated_grads), so this reads one scalar
            if not (math.isfinite(gn) and math.isfinite(loss_sum)):
                raise FloatingPointError(
                    f"loss {loss_sum} and gradient norm {gn} are not both finite at step {step + 1}: the weights were not updated"
                )
            if inherit and seed and seed.get("mode") == "slow":  # the inherited weights learn at lr_scale
                grads = scale_inherited(grads, inherit["mask"], float(seed.get("lr_scale", 0.1)))
            master = opt.apply_gradients(grads, master)
            if inherit and seed and seed.get("mode") == "freeze":  # the inherited weights stay as they were
                master = restore_inherited(master, inherit)
            model.update(to_compute(master, precision))
            mx.eval(gnorm, master, opt.state)
            if adapt is not None and aligner is not None:
                # the heads' distances as they stand, read once on the alignment's windows (a no-grad forward): the
                # log's per-head line, the gate's drift, and uncertainty's closed-form step on s
                at_, aidx_, aw_, _ = rb["align"]
                _, apats_ = model.forward_attending(at_, aligner.picks)
                hl_now = align_mod.align_loss_heads(apats_, aligner.slots, aidx_, aw_)
                mx.eval(hl_now)
                hl_list = np.array(hl_now.astype(mx.float32)).tolist()
                if adapt.method == "uncertainty":
                    adapt.update_s(hl_list, adapt.envelope(step))
                adapt.tick(step, float(sum(hl_list) / len(hl_list)))
            step += 1  # once an effective batch, not once a micro-step: the schedule and every cadence see today's count
            books.add(batch.book_index.tolist(), per_window.tolist())
            used = int(x.shape[0] * x.shape[1])  # every token read, across every micro-step
            tokens_seen += used
            dt = time.time() - t0
            loss_v = (
                float(per_window.mean()) if (cw and cw.get("alpha")) or teach or sc else loss_sum
            )
            if not math.isfinite(loss_v):
                raise FloatingPointError(f"loss is {loss_v} at step {step}")
            vals = train_common.step_vals(loss_v, lr, dt, used, tokens_seen)
            if aligner is not None:  # the alignment's weight and its distance from the teacher (the last of the parts)
                vals["align/weight"] = aw_now
                vals["align/loss"] = sl.tolist()[-1]
                if adapt is not None:
                    if adapt.method == "gate":
                        vals["align/clock"] = float(adapt.clock)
                    if step == 1 or step % adapt_mod.LOG_HEADS == 0:
                        # each head's distance from its teacher and the weight it carried (21 November's reading of the
                        # pull; the same line the torch loop writes)
                        for (li, hi), d, w in zip(aligner.slots, hl_list, hw_align, strict=True):
                            vals[f"align/head/{li}.{hi}"] = float(d)
                            vals[f"align/w/{li}.{hi}"] = float(w)
            if sc:  # the scaffold's weight, how far the heads are from its pattern, and the phase
                train_common.scaffold_vals(vals, sc, step=step, total=total, sw=sw, hw_list=hw_list, staged=staged,
                                           parts=sl.tolist(), idle=idle, probing=probing, riddle_cfg=riddle_cfg)  # fmt: skip
            if step % METRICS_EVERY == 0 or step == 1:
                vals["grad_norm"] = gnorm.item()
                vals["param_norm"] = math.sqrt(
                    sum(float((p * p).sum().item()) for _, p in cast(list[tuple[str, Any]], tree_flatten(master)))
                )
                vals["mem_gb"] = mx.get_peak_memory() / 1e9
                # the sieves, per group (each layer, its attn and mlp halves, the two embeddings)
                sieves.read(vals, step, dict(tree_flatten(grads)), dict(tree_flatten(master)))
                train_common.data_vals(vals, stream, batch, books)  # the stage, the families, the loss per book
                log(
                    f"step {step}/{total} loss {loss_v:.4f} lr {lr:.2e} "
                    f"{vals['tokens_per_s']:.0f} tok/s mem {vals['mem_gb']:.1f} GB"
                )
            buf.add(rid, step, vals)  # written with the next flush (MetricBuffer), not a commit a step
            run_state.beat(rid, rec)  # the heartbeat: one upsert at most a minute, else a clock read (item 11)

            last_xy[0], last_xy[1] = x, y
            return StepResult(loss=float(loss_v), tokens=int(used), lr=float(lr), extras={"step": step, "tokens_seen": tokens_seen})

        def run_eval(self, step_idx: int) -> dict[str, float]:
            latest = train_common.read_voyage(spec, rid, step_idx, total, model, prep, rec, log, offline, master, buf)
            if adapt is not None and latest and last_xy[0] is not None:
                adapt.after_reading(step_idx, latest, model, last_xy[0], last_xy[1])
            return latest or {}

        def score_checkpoint(self, step_idx: int) -> None:
            train_common.score_unread(spec, rid, step_idx, model, prep, rec, log)

        def save_checkpoint(self, step_idx: int, tokens_seen: int, wall_seconds: float, *, is_plateau: bool = False):
            return save_checkpoint(
                rid,
                step_idx,
                master,
                opt,
                train_common.checkpoint_metadata(
                    run_id=rid, step=step_idx, tokens_seen=tokens_seen, wall_seconds=wall_seconds, tokeniser_id=tok.id,
                    total_steps=total, backend="mlx",
                    extra={
                        **({"plateau": True} if is_plateau else {}),
                        **({"align_adapt": adapt.state()} if adapt is not None and adapt.method != "fixed" else {}),
                    } or None,
                ),
            )

    out = TrainerEngine(
        run_id=rid,
        spec=spec,
        engine=cast(Any, MLXStepEngine()),
        total_steps=total,
        start_step=start,
        tokens_seen=tokens_seen,
        wall_before=wall_before,
        metrics_sink=buf,
        loader=stream.iter_from(start),
        rec=rec,
        log=log,
        stop_watcher=stop,
        stop_after=stop_after,
        milestones=ms,
        judged_milestones=judged_milestones,
        is_main=True,
        retain_fn=lambda: retain(spec, rid, log, rec),
    ).run()
    return out if isinstance(out, dict) else {"run_id": rid, "step": out.step, "status": out.status}


def rescore(
    run: str,
    sets: list[str] | None = None,
    evaluators: list[str] | None = None,
    resolver: ListResolver = gutenberg_resolver,
    rec: Any | None = None,
    log=print,
    canonical: bool = False,  # noqa: F811
    step: int | None = None,
) -> int:
    """Re-run the evaluators on a run's latest checkpoint (or the one at `step`); returns the step scored.

    `canonical` (27 November) reads the checkpoint with today's canonical hull contract (hull_eval): both held-out
    decks, the mid-run evaluators and their options, whatever the voyage itself read; the run's spec and id are
    untouched, as with `sets`.

    With `sets`, score those lists instead of the spec's (2026-11-06, phase 2): the run's own spec
    in the ledger is untouched, the held-out books are refused against the recipe exactly as at
    training, an `eval_sets` artifact records what was scored at that step, and only the evals rows
    of those sets at that step are replaced.
    """
    spec_of = _ledger.spec_of

    rec = rec or recorder()
    # a run id, a unique prefix of one, or a run name (2026-11-07: queue lines are written by name)
    row = reader().find_run(run)
    if not row:
        raise LookupError(f"no run {run}")
    spec, rid = spec_of(row), row["run_id"]
    ladder = protocols.require_hook("ladder_mod")()
    ladder.ensure(spec)  # a rescore backfills the ladder the voyage was missing
    if step is not None:
        ckpt = saved_weights(rid).get(int(step))
        if ckpt is None:
            raise LookupError(f"run {rid} has no weights at step {step}")
    else:
        ckpt = latest_checkpoint(rid)
    if ckpt is not None:
        ladder.repair_spec(spec, rid)  # an old checkpoint's shape, not today's preset
    if ckpt is None:
        raise LookupError(f"run {rid} has no checkpoint")
    if canonical:
        hull_eval = protocols.require_hook("eval_hull_eval_mod")()

        sets = list(sets or hull_eval.HELD_OUT_SETS)
        evaluators = list(evaluators or hull_eval.CANONICAL_MID_RUN)
        spec["eval"] = {**spec["eval"], "options": {**(spec["eval"].get("options") or {}),
                                                    **hull_eval.canonical_options()}}  # fmt: skip
    if sets:
        spec["eval"] = {**spec["eval"], "sets": list(sets)}
    if evaluators:
        spec["eval"] = {**spec["eval"], "evaluators": list(evaluators)}
    prep = prepare(spec, resolver=resolver, log=log, known=True, sailed=rid)
    step = int(json.loads((ckpt / "state.json").read_text())["step"])
    model = scoring_model(spec, prep.tokeniser.vocab_size, ckpt)
    if sets:
        record_eval_sets(rid, step, prep, rec)
    run_evaluators(spec, rid, step, model, prep, rec, log)
    return step




def run(spec_path: str | Path, rec: Any | None = None) -> dict:
    """One voyage. S2 (thorp/liberty_machine.py): it takes the helm first, so one voyage is at sea at a time.

    A voyage is scheduled by the coordinator only (16 November, Justin: "a voyage should never be scheduled
    outside the coordinator. Please enforce that"): `coordinated.require` refuses a `thorp run` started by a
    shell before the spec is read or the helm taken. The coordinator marks the lines it launches
    (`viable/s2_coordination/lanes.py`), and a test that must train sets the same mark itself (see
    `thorp/coordinated.py`)."""
    liberty_machine = protocols.require_hook("liberty_machine_mod")()

    coordinated.require(spec_path)
    from nothingup.kernel import receipt

    try:  # a hired box checks the copy it was given before it reads it
        receipt.verify_shipped_copy(paths.resolve(spec_path))
    except receipt.ShippedCopyMismatch as e:
        own_log = Log(paths.runs_dir() / f"{Path(spec_path).stem}.log")  # the charter names the copy by its run id
        train_common.alert(own_log, "refused", str(e))
        raise
    name = load_spec(spec_path).get("name") or str(spec_path)
    rank, world = _card()
    if rank:  # (26 November) one voyage on several cards holds one helm, the main card's: the others waited on it forever
        return _run(spec_path, rec)
    with liberty_machine.at_sea(name):
        return _run(spec_path, rec)


def _card() -> tuple[int, int]:
    """(this process's card, the cards) under torchrun; (0, 1) for a voyage on one card or on this Mac."""
    return int(os.environ.get("RANK", "0") or 0), max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))


def _after_main(world: int, rank: int, then):
    """Under torchrun: the main card does `then` first and the others after it, so a shard, a tokeniser or a gate's
    write is made once. On one card it is just `then()`."""
    if world <= 1:
        return then()
    from nothingup.kernel import distributed, train_torch

    ctx = distributed.init_distributed(train_torch.device().type)
    if rank == 0:
        out = then()
        distributed.barrier(ctx)
        return out
    distributed.barrier(ctx)
    return then()


def _run(spec_path: str | Path, rec: Any = None) -> dict:
    spec = load_spec(spec_path)
    ladder = protocols.require_hook("ladder_mod")()
    ladder.ensure(spec)  # Ogden/Kipling voyages carry the whole quantum ladder
    if backend_of(spec) != "torch":
        # MLX's free-buffer cache defaults to its memory limit, and that limit is the GPU's
        # recommended working set (26.8 GB on this Mac). A run therefore keeps every buffer it has
        # ever freed: the 21m held 24.3 GB from step 1, macOS was left to swap around it, and a step
        # that could not get its allocation stalled for 1,009 s (9 November). Cap the cache so freed
        # buffers go back to the OS; `model.cache_gb` overrides the 4 GB default.
        mx.set_cache_limit(int(float(spec["model"].get("cache_gb", 4))) << 30)
    rid = run_id(spec)
    rec = rec or recorder()
    existing = rec.get_run(rid)
    if existing and existing["status"] == "finished":
        print(json.dumps({k: v for k, v in existing.items() if k != "spec_json"}, indent=1))
        try:  # the same id over other list bytes: said loudly, never re-sailed (11 November, item 3)
            versioning = protocols.require_hook("versioning_mod")()

            versioning.warn_if_lists_changed(rid, rec)
        except Exception as e:  # noqa: BLE001
            print(f"provenance: lists not compared ({e.__class__.__name__}: {e})")
        return existing
    rank, world = _card()
    # the other cards keep a log of their own: the run's log is the main card's, read at home as one voyage's
    log = Log(paths.runs_dir() / (f"{rid}.log" if not rank else f"{rid}.card{rank}.log"))
    log(f"spec {spec_path} -> run id {rid}" + (f" (card {rank} of {world})" if world > 1 else ""))
    if not rank:
        if os.environ.get("NOTHINGUP_PAPERS"):
            log("remote box: version & ship registration deferred to home harbour")
        else:
            try:  # the plan's version, 1.2.3 (thorp/versioning.py): a numbering that never blocks a run
                versioning = protocols.require_hook("versioning_mod")()

                log(f"version {versioning.assign(spec, run_id=rid, spec_path=str(spec_path))}")
            except Exception as e:  # noqa: BLE001
                log(f"version: not assigned ({e})")
            try:  # every run sails on a ship: a class and a fitout (thorp/fleet.py); never blocks a run
                fleet = protocols.require_hook("fleet_mod")()

                ship = fleet.ship_for(
                    spec, expedition=fleet.expedition_of_spec(spec)
                )
                log(f"ship {ship.name} ({ship.key}): {ship.subtitle}")
            except Exception as e:  # noqa: BLE001
                log(f"ship not registered: {e!r}")
    prep = _after_main(world, rank, lambda: prepare(spec, log=log))
    for name, miss in prep.missing.items():
        if miss:
            log(f"missing from {name}: {miss}")
    try:
        return train(spec, prep, rec, log=log)
    except Exception as e:
        if rank:  # the main card records the voyage's end; a card's own failure is in its log and the main card's wait
            log(f"FAILED on card {rank}: {e!r}")
            raise
        rec.run({"run_id": rid, "status": f"failed: {e.__class__.__name__}"})
        log(f"FAILED: {e!r}")
        # the final state beside the status (11 November, item 11); never raises
        run_state = protocols.require_hook("run_state_mod")()

        run_state.ended(rid, f"failed: {e.__class__.__name__}", rec, log, reason=f"failed: {e!r}"[:500])
        raise


if __name__ == "__main__":
    try:
        sys.exit(exit_code(run(sys.argv[1])))  # 143 when a signal stopped it at a checkpoint, else 0 as before
    except coordinated.NotScheduled as e:
        print(f"thorp train: {e}", file=sys.stderr)
        sys.exit(2)
