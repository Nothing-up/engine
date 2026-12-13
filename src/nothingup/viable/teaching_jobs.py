"""A founder's seed packs and teaching jobs, owned by the account that made them (3 December 2026, the Factory teaching
plan, Slice 4).

    seed packs   fleet.teaching_seed_packs + data/founder_seeds/<owner>/<pack_id>/seeds.jsonl: what a founder uploads
                 (plain text, Markdown, JSON lines, CSV, or an OpenAPI document whose operations become tools), cut
                 into seeds the worker reads
    jobs         fleet.teaching_jobs + data/teaching/<job_id>/: one run of the worker, prepared here
                 (teaching_cargo.prepare), dispatched by `dispatch()` on a hired box through the errand machinery
                 (s1_operations/errand.sail, the charter's terms and the week's budget), folded home by `fold()`

Authorisation is the account, never the payload: every function takes `owner` from the login cookie, and another
account's pack or job answers exactly as a missing one does.

Seeds from the Library (`lists/...`) are cut from the list's books, each carrying the book's own rights key, so the
licence gate sees every shelf the lessons stand on.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import text

from nothingup.kernel import paths
from nothingup.viable import store, teaching, teaching_cargo
from nothingup.viable.jobs import _ulid

MAX_UPLOAD_CHARS = 900_000  # inside the dashboard's 1 MB JSON body (asgi.BODY_LIMIT); the plan's 50 MB needs a multipart route
PASSAGE_CHARS = 1500  # a seed passage: long enough to ground a lesson, short enough for a small band's prompt
MAX_SEEDS_FROM_LIBRARY = 200_000
FORMATS = ("text", "markdown", "jsonl", "csv", "openapi")
PREVIEW_MAX_COST = 0.50
_SAFE = re.compile(r"[^a-z0-9_.-]+")


class NotFound(LookupError):
    """No such pack or job for this account (another account's is not found either)."""


def _owner_dir(owner: str) -> str:
    return _SAFE.sub("-", owner.lower()).strip("-") or "unnamed"


def seeds_root() -> Path:
    return paths.data_dir() / "founder_seeds"


def jobs_root() -> Path:
    return paths.data_dir() / "teaching"


# ---------------------------------------------------------------- cutting seeds


def passages(body: str, size: int = PASSAGE_CHARS) -> list[str]:
    """Paragraphs gathered into passages of about `size` characters; a paragraph longer than that is cut at sentences."""
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body or "") if p.strip()]
    out, cur = [], ""
    for p in paras:
        pieces = [p] if len(p) <= size else re.split(r"(?<=[.!?])\s+", p)
        for x in pieces:
            if cur and len(cur) + len(x) + 1 > size:
                out.append(cur)
                cur = ""
            cur = f"{cur} {x}".strip()
    if cur:
        out.append(cur)
    return out


def _openapi_tools(doc: dict) -> list[dict]:
    """Each operation of an OpenAPI document as a tool in the house's shape (name, description, JSON-schema params)."""
    tools = []
    for route, ops in (doc.get("paths") or {}).items():
        for method, op in (ops or {}).items():
            if method.lower() not in ("get", "post", "put", "patch", "delete") or not isinstance(op, dict):
                continue
            props, required = {}, []
            for prm in op.get("parameters") or []:
                if not isinstance(prm, dict) or not prm.get("name"):
                    continue
                props[prm["name"]] = {k: v for k, v in (prm.get("schema") or {"type": "string"}).items()
                                      if k in ("type", "enum", "format")}  # fmt: skip
                if prm.get("description"):
                    props[prm["name"]]["description"] = prm["description"]
                if prm.get("required"):
                    required.append(prm["name"])
            body = (((op.get("requestBody") or {}).get("content") or {}).get("application/json") or {}).get("schema") or {}
            for k, v in (body.get("properties") or {}).items():
                props[k] = {kk: vv for kk, vv in v.items() if kk in ("type", "enum", "format", "description")}
            required += [r for r in body.get("required") or [] if r not in required]
            name = op.get("operationId") or _SAFE.sub("_", f"{method}_{route}".lower()).strip("_")
            tools.append({"name": name, "description": op.get("summary") or op.get("description") or f"{method.upper()} {route}",
                          "parameters": {"type": "object", "properties": props, "required": required}})  # fmt: skip
    return tools


def cut(content: str, fmt: str, *, pack_id: str) -> list[dict]:
    """An upload as seed rows: `id` and one of `text` (+`title`), `tools`, `labels`."""
    if fmt not in FORMATS:
        raise ValueError(f"format {fmt!r}: choose from {', '.join(FORMATS)}")
    rows: list[dict] = []
    if fmt in ("text", "markdown"):
        rows = [{"text": p} for p in passages(content)]
    elif fmt == "jsonl":
        for n, line in enumerate(content.splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError as e:
                raise ValueError(f"line {n} is not JSON: {e}") from None
            if not isinstance(r, dict) or not (r.get("text") or r.get("tools") or r.get("labels")):
                raise ValueError(f"line {n} needs text, tools or labels")
            rows.append({k: r[k] for k in ("text", "title", "tools", "labels") if k in r})
    elif fmt == "csv":
        reader = csv.DictReader(io.StringIO(content))
        if "text" not in (reader.fieldnames or []):
            raise ValueError("a CSV of seeds needs a `text` column (and may have `title` and `labels`, `;`-separated)")
        for r in reader:
            if (r.get("text") or "").strip():
                row: dict[str, Any] = {"text": r["text"].strip()}
                if r.get("title"):
                    row["title"] = r["title"].strip()
                if r.get("labels"):
                    row["labels"] = [x.strip() for x in r["labels"].split(";") if x.strip()]
                rows.append(row)
    else:
        import yaml

        doc = yaml.safe_load(content)
        if not isinstance(doc, dict) or "paths" not in doc:
            raise ValueError("an OpenAPI document needs `paths`")
        tools = _openapi_tools(doc)
        if not tools:
            raise ValueError("the OpenAPI document has no operations")
        rows = [{"tools": [t], "title": t["name"]} for t in tools]  # one tool a seed: a lesson calls one
    if not rows:
        raise ValueError("the upload has no seeds in it")
    return [{"id": f"{pack_id}-{i:06d}", **r} for i, r in enumerate(rows)]


# ---------------------------------------------------------------- seed packs


def add_pack(owner: str, *, name: str, rights: str, content: str, fmt: str) -> dict:
    """Cut an upload into seeds, keep it under the owner's folder, and record it. The same text twice is one pack."""
    if not owner:
        raise PermissionError("log in first")
    if not (name or "").strip():
        raise ValueError("a seed pack needs a name")
    if rights not in teaching.RIGHTS_POSTURE:
        raise ValueError(f"rights {rights!r}: say which licence your seeds are under ({', '.join(sorted(teaching.RIGHTS_POSTURE))})")
    if len(content or "") > MAX_UPLOAD_CHARS:
        raise ValueError(f"the upload is over {MAX_UPLOAD_CHARS:,} characters")
    sha = hashlib.sha256((content or "").encode()).hexdigest()
    with store.session() as s:
        had = s.execute(text("select pack_id from fleet.teaching_seed_packs where owner_username = :o and sha256 = :h"),
                        {"o": owner, "h": sha}).scalar()  # fmt: skip
    if had:
        return {**pack(owner, had), "existing": True}
    pack_id = _ulid()
    rows = cut(content, fmt, pack_id=pack_id)
    d = seeds_root() / _owner_dir(owner) / pack_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "seeds.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with store.session() as s:
        s.execute(text(
            "insert into fleet.teaching_seed_packs (pack_id, owner_username, name, rights, rows, chars, sha256) "
            "values (:p, :o, :n, :r, :rows, :c, :h)"),
            {"p": pack_id, "o": owner, "n": name.strip(), "r": rights, "rows": len(rows), "c": len(content), "h": sha})  # fmt: skip
    return pack(owner, pack_id)


def packs(owner: str) -> list[dict]:
    with store.session() as s:
        rows = s.execute(text("select pack_id, name, rights, rows, chars, sha256, created_at from fleet.teaching_seed_packs "
                              "where owner_username = :o order by created_at desc"), {"o": owner}).mappings().all()  # fmt: skip
    return [_iso(dict(r)) for r in rows]


def pack(owner: str, pack_id: str) -> dict:
    with store.session() as s:
        r = s.execute(text("select pack_id, name, rights, rows, chars, sha256, created_at from fleet.teaching_seed_packs "
                           "where owner_username = :o and pack_id = :p"), {"o": owner, "p": pack_id}).mappings().first()  # fmt: skip
    if r is None:
        raise NotFound(f"no seed pack {pack_id}")
    return {**_iso(dict(r)), "ref": f"seed:{owner}/{pack_id}"}


def _iso(r: dict) -> dict:
    return {k: (v.isoformat() if hasattr(v, "isoformat") else float(v) if k.endswith("_usd") or k == "student_params_m"
                else v) for k, v in r.items()}  # fmt: skip


# ---------------------------------------------------------------- resolving a teach block's seeds


def resolve_seeds(owner: str, refs: list[str], *, limit: int = MAX_SEEDS_FROM_LIBRARY) -> tuple[list[dict], list[teaching.Ingredient]]:
    """The seed rows and their ingredients for `refs`: the owner's own packs and Library lists. Another account's pack
    is refused as missing."""
    seeds: list[dict] = []
    parts: list[teaching.Ingredient] = []
    for ref in refs:
        if ref.startswith("seed:"):
            who, _, pid = ref[5:].partition("/")
            if who != owner:
                raise NotFound(f"no seed pack {ref}")
            p = pack(owner, pid)
            f = seeds_root() / _owner_dir(owner) / pid / "seeds.jsonl"
            seeds += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
            parts.append(teaching.Ingredient.of_rights("seed", p["name"], p["rights"]))
        elif ref.startswith("lists/"):
            rows, rights = _library_seeds(ref, limit - len(seeds))
            seeds += rows
            for key, n in sorted(rights.items(), key=lambda kv: str(kv[0])):
                parts.append(teaching.Ingredient.of_rights("shelf", f"{ref} ({n} books, {key or 'no rights recorded'})", key))
        else:
            raise ValueError(f"seed {ref!r}: name a Library list (lists/...) or one of your packs (seed:<you>/<pack>)")
        if len(seeds) >= limit:
            break
    return seeds[:limit], parts


def seed_lists(size: str, *, limit: int = 400) -> list[str]:
    """The Library lists a student of `size` may take seeds from, as `lists/<name>` refs: her size's folder, then the
    flat files under lists/ named for her size."""
    from nothingup.kernel import paths

    root = paths.ROOT / "ships" / "lists"
    size = (size or "").strip()
    if not size or "/" in size or ".." in size:
        return []
    found = sorted({p.name for p in (root / size).glob("*.csv")} | {p.name for p in root.glob(f"{size}-*.csv")})
    return [f"lists/{n}" for n in found[:limit]]


def _library_seeds(list_path: str, limit: int) -> tuple[list[dict], dict[str | None, int]]:
    from nothingup.corpus import library_books, manifest
    from nothingup.kernel import protocols

    kindle = protocols.get_hook("kindle_mod")()
    rows: list[dict] = []
    rights: dict[str | None, int] = {}
    for bid in library_books._ids(list_path):
        book = manifest.get(bid)
        if book is None:
            continue
        rights[book.rights or None] = rights.get(book.rights or None, 0) + 1
        try:
            body = kindle.body_text(book.source, bid)
        except OSError:
            continue
        for i, p in enumerate(passages(body)):
            rows.append({"id": f"{bid}-{i:05d}", "title": book.title or bid, "text": p})
            if len(rows) >= limit:
                return rows, rights
    return rows, rights


# ---------------------------------------------------------------- jobs


def options(*, student_params_m: float, recipe: str | None, licence_posture: str | None, residency: str = "any",
            base_ingredients: list[teaching.Ingredient] | None = None, usd_per_card_hour: float = 2.0,
            vram_per_card_gb: int = 80, models: list[teaching.TeachingModel] | None = None) -> dict:  # fmt: skip
    """What the Factory shows before anything is chosen: the band, the teachers in it, each teacher's graders, the
    postures the base allows, the code checks, the providers and a quote a token step."""
    from nothingup.viable import compute_providers as cp

    models = models if models is not None else teaching.catalogue()
    band = teaching.band_for(student_params_m)
    teachers = teaching.band_teachers(student_params_m, models, recipe, include_stretch=True,
                                      usd_per_hour=usd_per_card_hour)  # fmt: skip
    cat = teaching.by_id(models)
    for t in teachers:
        m = cat[t["model"]["id"]]
        t["graders"] = [g.id for g in teaching.graders_for(m, models)]
        g0 = cat.get(t["graders"][0]) if t["graders"] else None
        t["quotes"] = {str(n): teaching.quote_job(m, g0, n, usd_per_card_hour=usd_per_card_hour,
                                                  vram_per_card_gb=vram_per_card_gb) for n in teaching.TOKEN_STEPS}  # fmt: skip
    postures = []
    for p in teaching.POSTURES:
        refused = teaching.licence_refusals(p, list(base_ingredients or []))
        postures.append({"id": p, "plain": teaching.PLAIN[p], "allowed": not refused, "why_not": refused})
    try:
        provider = cp.teaching_provider_name(residency)
        provider_error = None
    except ValueError as e:
        provider, provider_error = None, str(e)
    from nothingup.viable.s1_operations import au_dc

    au_nodes = au_dc.online_nodes()
    au_title = (
        f"Australian sovereign ({len(au_nodes)} datacentre SSH node{'s' if len(au_nodes) != 1 else ''} online)"
        if au_nodes
        else "Australian sovereign (awaiting datacentre SSH node in fleet.au_dc_nodes)"
    )
    return {
        "student_params_m": student_params_m,
        "band": band.as_dict(),
        "recipes": list(teaching.RECIPES),
        "recipe": recipe,
        "licence_posture": licence_posture,
        "postures": postures,
        "teachers": teachers,
        "sieve": list(teaching.DEFAULT_SIEVE.get(recipe or "", ())) if recipe else None,
        "sieve_defaults": {k: list(v) for k, v in teaching.DEFAULT_SIEVE.items()},
        "token_steps": list(teaching.TOKEN_STEPS),
        "providers": [
            {"id": "vast", "title": "Vast.ai marketplace", "ready": True, "sovereign": False},
            {"id": "au-dc", "title": au_title, "ready": len(au_nodes) > 0, "sovereign": True},
        ],
        "provider": provider,
        "provider_error": provider_error,
        "preview_max_cost_usd": PREVIEW_MAX_COST,
        "rights": [{"id": k, "posture": v} for k, v in teaching.RIGHTS_POSTURE.items()],
        "upload_formats": list(FORMATS),
        "max_upload_chars": MAX_UPLOAD_CHARS,
    }


def create(
    owner: str,
    *,
    teach: dict,
    student_params_m: float,
    mode: str,
    tier: str,
    max_cost_usd: float,
    student_class_id: str | None = None,
    student_base_id: str | None = None,
    base_ingredients: list[teaching.Ingredient] | None = None,
    models: list[teaching.TeachingModel] | None = None,
    heldout_asks: list[str] | None = None,
) -> dict:
    """Check, prepare the folder, and record a queued job for `owner`. Raises `teaching_cargo.Refused` with every
    reason it may not sail. Nothing is hired: `dispatch` does that."""
    from nothingup.viable import compute_providers as cp

    if not owner:
        raise PermissionError("log in first")
    if tier not in ("intermediate", "advanced"):
        raise teaching_cargo.Refused([f"teaching is an intermediate or advanced field; you are in {tier}"])
    from nothingup.viable import spec_tiers

    over = spec_tiers.violations({"teach": teach}, tier)
    if over:
        raise teaching_cargo.Refused(over)
    if mode == "preview":
        max_cost_usd = min(float(max_cost_usd or PREVIEW_MAX_COST), PREVIEW_MAX_COST)
    if not max_cost_usd or float(max_cost_usd) <= 0:
        raise teaching_cargo.Refused(["say the most this job may cost (max_cost_usd)"])
    seeds, seed_parts = resolve_seeds(owner, list(teach.get("seed_refs") or []))
    try:
        provider = cp.teaching_provider_name(teach.get("residency", "any"), teach.get("provider"))
    except ValueError as e:
        raise teaching_cargo.Refused([str(e)]) from None
    job_id = _ulid()
    root = jobs_root() / job_id
    job = teaching_cargo.prepare(
        root, job_id=job_id, teach=teach, student_params_m=student_params_m, seeds=seeds,
        heldout_asks=list(heldout_asks or []), mode=mode, tier=tier,
        ingredients=list(base_ingredients or []) + seed_parts, models=models,
    )  # fmt: skip
    t = job["teach"]
    with store.session() as s:
        s.execute(text(
            "insert into fleet.teaching_jobs (job_id, owner_username, mode, tier, student_class_id, student_base_id, "
            "student_params_m, spec, teacher_id, grader_id, provider, effective_licence, rights, max_cost_usd) "
            "values (:j, :o, :m, :t, :c, :b, :p, cast(:spec as jsonb), :teacher, :grader, :prov, :lic, :rights, :max)"),
            {"j": job_id, "o": owner, "m": mode, "t": tier, "c": student_class_id, "b": student_base_id,
             "p": student_params_m, "spec": json.dumps(t), "teacher": t["teacher"], "grader": t.get("model_grader"),
             "prov": provider, "lic": job["effective_licence"], "rights": job["rights"], "max": max_cost_usd})  # fmt: skip
    return get(owner, job_id)


COLS = ("job_id, mode, tier, student_class_id, student_base_id, student_params_m, spec, teacher_id, grader_id, provider, "
        "status, stats, preview_samples, effective_licence, rights, list_path, quote, max_cost_usd, spent_usd, error, "
        "created_at, dispatched_at, finished_at")  # fmt: skip


def mine(owner: str, *, limit: int = 50) -> list[dict]:
    with store.session() as s:
        rows = s.execute(text(f"select {COLS} from fleet.teaching_jobs where owner_username = :o "
                              "order by created_at desc limit :n"), {"o": owner, "n": int(limit)}).mappings().all()  # fmt: skip
    return [_iso(dict(r)) for r in rows]


def get(owner: str, job_id: str) -> dict:
    with store.session() as s:
        r = s.execute(text(f"select {COLS} from fleet.teaching_jobs where owner_username = :o and job_id = :j"),
                      {"o": owner, "j": job_id}).mappings().first()  # fmt: skip
    if r is None:
        raise NotFound(f"no teaching job {job_id}")
    return _iso(dict(r))


def cancel(owner: str, job_id: str) -> dict:
    """Cancel one of the owner's queued jobs. A dispatched job is the errand's to stop (its box is released either
    way); another account's job answers as a missing one."""
    with store.session() as s:
        n = s.execute(text("update fleet.teaching_jobs set status = 'cancelled', finished_at = now() "
                           "where owner_username = :o and job_id = :j and status = 'queued'"),
                      {"o": owner, "j": job_id}).rowcount  # fmt: skip
    if not n:
        job = get(owner, job_id)  # raises NotFound for a missing or foreign job
        return {"cancelled": False, "job_id": job_id, "error": f"the job is {job['status']}, not queued"}
    return {"cancelled": True, "job_id": job_id}


# ---------------------------------------------------------------- on the coordinator's side: hire, run, fold


VLLM_PACKAGES = ["-U", "vllm", "--torch-backend=auto", "--extra-index-url", "https://wheels.vllm.ai/nightly"]
GPUS = {"vast": ["H100 SXM", "H100 PCIE"], "au-dc": ["H100 SXM", "H100 PCIE", "H200", "L40S", "A100"]}


def dispatch(job_id: str, *, log=print, sail=None) -> dict:
    """Hire a box within the charter's terms (Vast or an onboarded Australian sovereign DC SSH node), carry the job
    folder aboard, run the worker, bring it home, release, and fold the result into the store. Spends money: the
    coordinator calls it for a queued line, never a handler.
    """
    from nothingup.viable.s1_operations import au_dc, errand

    with store.session() as s:
        row = s.execute(text("select owner_username, provider, status, max_cost_usd, mode from fleet.teaching_jobs "
                             "where job_id = :j for update"), {"j": job_id}).mappings().first()  # fmt: skip
        if row is None:
            raise NotFound(f"no teaching job {job_id}")
        if row["status"] != "queued":
            return {"dispatched": False, "job_id": job_id, "error": f"the job is {row['status']}"}
        prov = str(row["provider"] or "vast")
        if prov == "au-dc":
            if not au_dc.online_nodes(gpus=GPUS["au-dc"]):
                return {
                    "dispatched": False,
                    "job_id": job_id,
                    "error": "the Australian provider has no online nodes in fleet.au_dc_nodes yet",
                }
        elif prov != "vast":
            return {"dispatched": False, "job_id": job_id, "error": f"unknown provider {prov!r}"}
        s.execute(text("update fleet.teaching_jobs set status = 'dispatched', dispatched_at = now() where job_id = :j"),
                  {"j": job_id})  # fmt: skip
    name = f"teach-{job_id.lower()}"
    rel = f"teaching/{job_id}"
    hours = 0.3 if row["mode"] == "preview" else 2.0
    command = (f"cp -r data/{rel}/. {{out}}/ && backend/.venv/bin/python -m nothingup.viable.s1_operations.teach_worker "
               f"--job {{out}}").replace("{out}", f"data/errands/{name}")  # fmt: skip
    home = jobs_root() / job_id / "home"
    carry_files = [f"{rel}/{f}" for f in ("job.json", "seeds.jsonl", "heldout_asks.txt")]
    try:
        if prov == "au-dc":
            runner = sail or (lambda *a, **kw: au_dc.sail_errand(*a, owner=row["owner_username"], **kw))
            result = runner(
                name, command, VLLM_PACKAGES, hours, GPUS["au-dc"], home, log=log,
                max_cost=float(row["max_cost_usd"]), carry=carry_files, apt=["gcc", "libc6-dev"],
            )
        else:
            result = (sail or errand.sail)(
                name, command, VLLM_PACKAGES, hours, GPUS["vast"], home, log=log,
                max_cost=float(row["max_cost_usd"]), carry=carry_files, apt=["gcc", "libc6-dev"],
            )
    except Exception as e:
        _finish(job_id, "failed", error=f"{type(e).__name__}: {e}"[:1000])
        raise
    if isinstance(result, dict) and result.get("cost_usd") is not None:
        with contextlib.suppress(Exception), store.session() as s:
            s.execute(
                text("update fleet.teaching_jobs set spent_usd = :c where job_id = :j"),
                {"c": float(result["cost_usd"]), "j": job_id},
            )
    return fold(job_id, home, sailed=result)


def fold(job_id: str, home: Path, *, sailed: dict | None = None) -> dict:
    """What came home into the job's row: the worker's status, its counts and preview rows, and the outcome."""
    st_path = Path(home) / "status.json"
    status = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
    done = status.get("stage") == "completed" and (sailed is None or sailed.get("status") == "home")
    with store.session() as s:
        s.execute(text("update fleet.teaching_jobs set stats = cast(:st as jsonb), preview_samples = cast(:pv as jsonb) "
                       "where job_id = :j"),
                  {"j": job_id, "st": json.dumps({k: v for k, v in status.items() if k != "preview_samples"}),
                   "pv": json.dumps(status.get("preview_samples") or [])})  # fmt: skip
    err = None if done else (status.get("error") or (sailed or {}).get("status") or "nothing came home")
    _finish(job_id, "completed" if done else "failed", error=err)
    out: dict = {"job_id": job_id, "status": "completed" if done else "failed", "error": err}
    if done:
        out["registered"] = _register_on_fold(job_id)
    return out


def _register_on_fold(job_id: str) -> dict | None:
    """A completed full job's lessons go into the Library as it folds. A preview's do not: twenty rows are for reading.
    A registration that fails leaves the job completed (the lessons are home) and says why in `error`, so
    `thorp teaching register` can finish it."""
    with store.session() as s:
        row = s.execute(text("select owner_username, mode from fleet.teaching_jobs where job_id = :j"),
                        {"j": job_id}).mappings().first()  # fmt: skip
    if row is None or row["mode"] != "full":
        return None
    try:
        return register_lessons(row["owner_username"], job_id)
    except Exception as e:  # the lessons are home either way; the row says what is left to do
        why = f"lessons not registered: {type(e).__name__}: {e}"[:1000]
        with store.session() as s:
            s.execute(text("update fleet.teaching_jobs set error = :e where job_id = :j"), {"j": job_id, "e": why})
        return {"error": why}


def _finish(job_id: str, status: str, *, error: str | None = None) -> None:
    with store.session() as s:
        s.execute(text("update fleet.teaching_jobs set status = :s, error = :e, finished_at = now() where job_id = :j"),
                  {"j": job_id, "s": status, "e": error})  # fmt: skip


def register_lessons(owner: str, job_id: str, *, list_path: str | None = None) -> dict:
    """A completed full job's lessons as Library books and a list (teaching_cargo.register); the list is recorded."""
    job = get(owner, job_id)
    if job["status"] != "completed" or job["mode"] != "full":
        raise ValueError(f"only a completed full job's lessons are registered; this one is {job['mode']}, {job['status']}")
    lp = list_path or taught_list(job["student_params_m"], job_id)
    out = teaching_cargo.register(jobs_root() / job_id / "home", list_path=lp)
    with store.session() as s:
        s.execute(text("update fleet.teaching_jobs set list_path = :l, error = null where job_id = :j"),
                  {"j": job_id, "l": lp})  # fmt: skip
    return {**out, "list_path": lp}


def taught_list(student_params_m: float, job_id: str) -> str:
    """The list a job's lessons are filed under: her size first, so lists/ sorts it into her size's folder."""
    m = float(student_params_m)
    size = f"{round(m * 1000)}k" if m < 1 else f"{round(m)}m"
    return f"lists/{size}-taught-{job_id.lower()}.csv"


# ---------------------------------------------------------------- the coordinator's step: what may sail, and sailing it

# The verifier a code check calls on the box. The box runs this checkout's code (errand.sail carries it), so a check
# missing here would crash the worker after the hire; it is refused before.
CHECK_FUNCTIONS: dict[str, str] = {
    "epistemic_restraint": "reward_epistemic_restraint",
    "python_exec": "reward_python_exec",
    "if_constraints": "reward_if_constraints",
}


def preflight(job_id: str) -> list[str]:
    """Every reason a queued job may not be hired yet; empty when it may. Reads the folder `create` prepared."""
    from nothingup.kernel import grpo_torch

    with store.session() as s:
        row = s.execute(text("select status, provider, max_cost_usd from fleet.teaching_jobs where job_id = :j"),
                        {"j": job_id}).mappings().first()  # fmt: skip
    if row is None:
        raise NotFound(f"no teaching job {job_id}")
    why: list[str] = []
    if row["status"] != "queued":
        why.append(f"the job is {row['status']}, not queued")
    if row["provider"] == "au-dc":
        from nothingup.viable.s1_operations import au_dc

        if not au_dc.online_nodes(gpus=GPUS["au-dc"]):
            why.append("the Australian provider has no online nodes in fleet.au_dc_nodes yet")
    elif row["provider"] != "vast":
        why.append(f"unknown provider {row['provider']!r}")
    folder = jobs_root() / job_id
    missing = [f for f in ("job.json", "seeds.jsonl", "heldout_asks.txt") if not (folder / f).exists()]
    if missing:
        why.append(f"the job folder lacks {', '.join(missing)} ({folder})")
        return why
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    absent = [f"{c} (grpo_torch.{fn})" for c in job.get("sieve") or []
              if (fn := CHECK_FUNCTIONS.get(c)) and not callable(getattr(grpo_torch, fn, None))]  # fmt: skip
    if absent:
        why.append("the worker's code checks are not in this checkout: " + ", ".join(absent))
    return why


def queued(*, provider: str | None = None) -> list[dict]:
    """Every queued job, oldest first, whoever owns it: the coordinator's view, not an account's."""
    with store.session() as s:
        rows = s.execute(text(f"select owner_username, {COLS} from fleet.teaching_jobs where status = 'queued' "
                              "and (cast(:p as text) is null or provider = :p) order by created_at"),
                         {"p": provider}).mappings().all()  # fmt: skip
    return [_iso(dict(r)) for r in rows]


def dispatch_next(*, hire: bool = False, job_id: str | None = None, log=print, sail=None) -> dict:
    """The coordinator's step: the oldest queued job (or `job_id`), checked, and hired only when `hire` is given.

    Without `hire` nothing is spent: the answer says which job would sail, at most what it may cost, and every reason
    it may not. With `hire` a job that passes is handed to `dispatch`, which hires within the charter's terms.
    """
    if job_id is None:
        line = queued()
        if not line:
            return {"dispatched": False, "job_id": None, "why_not": ["nothing is queued"]}
        job_id = line[0]["job_id"]
    why = preflight(job_id)
    with store.session() as s:
        row = s.execute(text("select owner_username, mode, teacher_id, grader_id, provider, max_cost_usd, quote "
                             "from fleet.teaching_jobs where job_id = :j"), {"j": job_id}).mappings().first()  # fmt: skip
    plan = {"job_id": job_id, "owner": row["owner_username"], "mode": row["mode"], "teacher": row["teacher_id"],
            "grader": row["grader_id"], "provider": row["provider"], "max_cost_usd": float(row["max_cost_usd"]),
            "quote": row["quote"]}  # fmt: skip
    if why or not hire:
        return {"dispatched": False, **plan, "why_not": why, "dry_run": not hire}
    return {**plan, **dispatch(job_id, log=log, sail=sail)}


def main(argv: list[str]) -> int:
    """thorp teaching list|dispatch|fold|register: the coordinator's side of the Factory's teaching jobs."""
    import argparse

    p = argparse.ArgumentParser(prog="thorp teaching", description="teaching jobs: what is queued, and sailing it")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the queued jobs, oldest first")
    s = sub.add_parser("dispatch", help="check the oldest queued job (or --job); hire only with --hire")
    s.add_argument("--job", default=None)
    s.add_argument("--hire", action="store_true", help="spend: hire a box within the charter's terms and run the job")
    s = sub.add_parser("fold", help="fold a job whose results are already home (data/teaching/<job>/home)")
    s.add_argument("job")
    s = sub.add_parser("register", help="file a completed full job's lessons as Library books and a list")
    s.add_argument("job")
    s.add_argument("--list", default=None, help="the lists/ path (default lists/<size>-taught-<job>.csv)")
    a = p.parse_args(argv)
    try:
        if a.cmd == "list":
            line = queued()
            for r in line:
                print(f"{r['job_id']}  {r['owner_username']:<14} {r['mode']:<7} {r['teacher_id']} -> {r['grader_id'] or '-'}"
                      f"  {r['provider']}  max ${r['max_cost_usd']:.2f}  queued {r['created_at'][:16]}")  # fmt: skip
            if not line:
                print("nothing is queued")
        elif a.cmd == "dispatch":
            out = dispatch_next(hire=a.hire, job_id=a.job)
            if out.get("why_not"):
                print(f"{out.get('job_id') or '-'}: not dispatched")
                for w in out["why_not"]:
                    print(f"  - {w}")
                return 1
            if out.get("dry_run"):
                print(f"{out['job_id']}: would sail ({out['mode']}, {out['teacher']} -> {out['grader'] or '-'}, "
                      f"{out['provider']}, at most ${out['max_cost_usd']:.2f}); run again with --hire to spend")  # fmt: skip
                return 0
            print(json.dumps(out, indent=2, default=str))
        elif a.cmd == "fold":
            print(json.dumps(fold(a.job, jobs_root() / a.job / "home"), indent=2, default=str))
        else:
            with store.session() as s:
                owner = s.execute(text("select owner_username from fleet.teaching_jobs where job_id = :j"),
                                  {"j": a.job}).scalar()  # fmt: skip
            if owner is None:
                raise NotFound(f"no teaching job {a.job}")
            print(json.dumps(register_lessons(owner, a.job, list_path=a.list), indent=2, default=str))
    except (NotFound, ValueError) as e:
        print(f"thorp teaching: {e}", file=sys.stderr)
        return 2
    return 0




# ---------------------------------------------------------------- the student's own diet as ingredients


def spec_lists(spec: dict) -> list[str]:
    """The Library lists a student spec reads: `data.recipe` and every stage's recipe, comma-separated or not."""
    data = (spec or {}).get("data") or {}
    found: list[str] = []
    for v in [data.get("recipe")] + [st.get("recipe") for st in data.get("stages") or [] if isinstance(st, dict)]:
        for x in str(v or "").split(","):
            x = x.strip()
            if x.startswith("lists/") and x not in found:
                found.append(x)
    return found


def spec_ingredients(spec: dict) -> list[teaching.Ingredient]:
    """Every document or shelf the student reads, one ingredient per licence key, so the gate names what is too strict."""
    from nothingup.corpus import library_books

    out: list[teaching.Ingredient] = []
    data = (spec or {}).get("data") or {}
    doc_ids = [str(x).strip() for x in (data.get("document_ids") or []) if str(x).strip()]
    if doc_ids:
        with store.session() as s:
            rows = s.execute(
                text(
                    "select coalesce(nullif(licence_id, 'unprovenanced'), nullif(rights, ''), '') as rights, count(*) as n "
                    "from library.documents where id = any(:ids) group by 1"
                ),
                {"ids": doc_ids},
            ).all()
        known = sum(n for _, n in rows)
        for key, n in rows:
            out.append(
                teaching.Ingredient.of_rights(
                    "documents", f"tagged documents ({n} documents, {key or 'no rights recorded'})", key or None
                )
            )
        if known < len(doc_ids):
            out.append(teaching.Ingredient("documents", f"tagged documents ({len(doc_ids) - known} not in register)", None))
        return out

    for lp in spec_lists(spec):
        try:
            ids = library_books._ids(lp)
        except (LookupError, KeyError):
            out.append(teaching.Ingredient("shelf", f"{lp} (not found)", None))
            continue
        if not ids:
            continue
        with store.session() as s:
            rows = s.execute(text(
                "select coalesce(nullif(rights, ''), nullif(licence_id, 'unprovenanced'), '') as rights, count(*) as n "
                "from library.documents where id = any(:ids) group by 1"
            ), {"ids": ids}).all()  # fmt: skip
        known = sum(n for _, n in rows)
        for key, n in rows:
            out.append(teaching.Ingredient.of_rights("shelf", f"{lp} ({n} documents, {key or 'no rights recorded'})", key or None))
        if known < len(ids):
            out.append(teaching.Ingredient("shelf", f"{lp} ({len(ids) - known} documents not in the register)", None))
    return out


def heldout_asks(spec: dict) -> list[str]:
    """The student's held-out tests' questions, flattened, for the worker's leak check."""
    from nothingup.eval import heldout_leak

    return [a for asks in heldout_leak.held_out(spec or {}).values() for a in asks]


# ---------------------------------------------------------------- the passport's teaching block


def passport_block(spec: dict | None) -> dict | None:
    """What a passport (schema 3) says about the taught text a voyage read, or None when she read none.

    The jobs are the completed ones whose registered list the spec reads; their counts are what the worker reported.
    A field the record cannot fill is null and its reason is in `why_blank`.
    """
    teach = (spec or {}).get("teach")
    if not teach:
        return None
    cat = teaching.by_id(teaching.catalogue())

    def model(mid: str | None) -> dict | None:
        m = cat.get(mid or "")
        if m is None:
            return None
        return {"id": m.id, "title": m.title, "family": m.family, "hf_repo": m.hf_repo, "hf_revision": m.hf_revision,
                "licence_spdx": m.licence_spdx, "licence_posture": m.licence_posture}  # fmt: skip

    why: dict[str, str] = {}
    teacher = model(teach.get("teacher")) or {"id": str(teach.get("teacher")), "hf_repo": "unknown", "licence_spdx": "unknown"}
    if teacher["hf_repo"] == "unknown":
        why["teacher"] = "the teacher is not in fleet.teaching_models"
    seeds = []
    for ref in teach.get("seed_refs") or []:
        row = {"ref": ref, "sha256": None, "rights": None}
        if ref.startswith("seed:"):
            pid = ref.partition("/")[2]
            with store.session() as s:
                r = s.execute(text("select sha256, rights from fleet.teaching_seed_packs where pack_id = :p"),
                              {"p": pid}).first()  # fmt: skip
            if r:
                row.update(sha256=r[0], rights=r[1])
        seeds.append(row)
    lists = spec_lists(spec or {})
    jobs = []
    if lists:
        with store.session() as s:
            rows = s.execute(text("select job_id, provider, list_path, stats, rights, effective_licence "
                                  "from fleet.teaching_jobs where status = 'completed' and list_path = any(:l) "
                                  "order by created_at"), {"l": lists}).mappings().all()  # fmt: skip
        for r in rows:
            counts = (r["stats"] or {}).get("counts") or {}
            written, accepted = counts.get("written"), counts.get("accepted")
            jobs.append({
                "job_id": r["job_id"], "provider": r["provider"], "region": "AU" if r["provider"] == "au-dc" else None,
                "list_path": r["list_path"], "written": written, "accepted": accepted,
                "acceptance_rate": round(accepted / written, 4) if written and accepted is not None else None,
                "accepted_tokens": counts.get("accepted_tokens"), "rights": r["rights"],
                "effective_licence": r["effective_licence"],
            })  # fmt: skip
    if not jobs:
        why["jobs"] = "no completed teaching job's list is read by this spec"
    licences = [j.pop("effective_licence") for j in jobs]
    eff = max(licences, key=lambda p: teaching.RANK.get(p, 99)) if licences else None
    if eff is None:
        why["effective_licence"] = "known only from a completed job"
    return {
        "recipe": teach.get("recipe"),
        "teacher": teacher,
        "graders": {"deterministic": teaching.sieve_for(teach), "model_grader": model(teach.get("model_grader")),
                    "min_grader_score": teach.get("min_grader_score", teaching.MIN_GRADER_SCORE)},  # fmt: skip
        "seeds": seeds,
        "effective_licence": eff,
        "jobs": jobs,
        "why_blank": why,
    }
