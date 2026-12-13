"""The Mac's side of a teaching job: the folder the box reads, and the Library books made from what it brings back
(3 December 2026, the Factory teaching plan, Slice 3).

    prepare()    checks the teach block (nothingup.viable.teaching.check), works out the lessons' licence and the band's
                 cap on a lesson's length, and writes job.json, seeds.jsonl and heldout_asks.txt for the worker
    register()   reads the worker's 04_lessons.jsonl, puts each batch through the intake gate as a book of the
                 house's own source (`local`), files it in the register with the job's licence, and writes the list
                 the student's spec reads; the house shards that list the usual way when she sails

The box never sees the store, and the store never sees a lesson the gate has not admitted.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from nothingup.kernel import spec as spec_mod
from nothingup.viable import teaching

SOURCE = "local"  # Nothing Up's own derived books: the lessons are written for us, from our seeds, by our job
PER_BOOK = 400  # lessons a book


class Refused(ValueError):
    """The teach block may not sail; `reasons` names every ingredient or rule that stops it."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def prepare(
    root: Path,
    *,
    job_id: str,
    teach: dict[str, Any],
    student_params_m: float,
    seeds: list[dict[str, Any]],
    heldout_asks: list[str],
    mode: str = "full",
    tier: str = "advanced",
    ingredients: list[teaching.Ingredient] | None = None,
    models: list[teaching.TeachingModel] | None = None,
    max_hours: float | None = None,
) -> dict[str, Any]:
    """Write a job folder for the worker, or raise `Refused` with every reason the block may not sail.

    `seeds` are rows the worker can read without the Library: `id`, and `text` (with `title`), `tools` or `labels` as
    the recipe needs. `heldout_asks` are the student's held-out tests' questions (heldout_leak.held_out), so a lesson
    that copies one is refused on the box.
    """
    if mode not in ("preview", "full"):
        raise ValueError(f"mode {mode!r}: choose preview or full")
    t = spec_mod.TeachSpec.model_validate(teach)
    models = models if models is not None else teaching.catalogue()
    errors = teaching.check(t, student_params_m=student_params_m, mode=tier, models=models, ingredients=ingredients)
    if not seeds:
        errors.append("no seeds: the lessons must stand on something")
    if len({str(s.get("id")) for s in seeds}) != len(seeds):
        errors.append("two seeds share an id")
    if errors:
        raise Refused(errors)

    cat = teaching.by_id(models)
    teacher = cat[t.teacher]
    grader = cat.get(t.model_grader) if t.model_grader else None
    parts = list(ingredients or []) + [teaching.model_ingredient("teacher", teacher)]
    if grader is not None:
        parts.append(teaching.model_ingredient("grader", grader))
    band = teaching.band_for(student_params_m)

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    job = {
        "job_id": job_id,
        "mode": mode,
        "teach": t.model_dump(mode="json", exclude_none=True),
        "student_params_m": student_params_m,
        "completion_cap": int(t.max_completion_tokens or band.completion_cap),
        "teacher": {"id": teacher.id, "hf_repo": teacher.hf_repo, "revision": teacher.hf_revision},
        "grader": {"id": grader.id, "hf_repo": grader.hf_repo, "revision": grader.hf_revision} if grader else None,
        "sieve": teaching.sieve_for(t),
        "effective_licence": teaching.effective_licence(parts),
        "rights": teaching.rights_of_lessons(parts),
        "ingredients": [p.as_dict() for p in parts],
        "expected_yield": teaching.EXPECTED_YIELD,
        "max_hours": max_hours,
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (root / "job.json").write_text(json.dumps(job, indent=1, ensure_ascii=False), encoding="utf-8")
    with (root / "seeds.jsonl").open("w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (root / "heldout_asks.txt").write_text("\n".join(" ".join(a.split()) for a in heldout_asks), encoding="utf-8")
    return job


def register(
    root: Path,
    *,
    list_path: str,
    texts_dir: Path | None = None,
    ships_dir: Path | None = None,
    title: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    """The worker's lessons as Library books through the intake gate, registered under their own
    `library.sources` row (`taught-<job_id>` by default) with teacher/grader/job provenance, and the list
    that names them.

    Returns the books filed, refused, and `source_id`. `list_path` is the `lists/...` path the student's spec will read.
    """
    from nothingup.corpus import acquisition, licences, manifest
    from nothingup.kernel import paths
    from nothingup.viable import manifest_store, store

    root = Path(root)
    job = json.loads((root / "job.json").read_text(encoding="utf-8"))
    lessons = [json.loads(x) for x in (root / "04_lessons.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lessons:
        raise ValueError(f"{root} has no lessons to register")
    if not list_path.startswith("lists/") or ".." in list_path:
        raise ValueError(f"list {list_path!r} must be a lists/ path")
    src_id = (source_id or f"taught-{str(job['job_id']).lower()}")[:64]
    out_dir = texts_dir or paths.texts_dir(src_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_id = (job.get("teacher") or {}).get("id") or None
    grader_id = (job.get("grader") or {}).get("id") or None
    who = (teacher_id or "") + (f", graded by {grader_id}" if grader_id else "")
    name = title or f"Taught lessons ({job['teach']['recipe'].replace('_', ' ')})"
    raw_rights = str(job.get("rights") or "")
    norm_lic = licences.normalise_licence_id(raw_rights, src_id)
    try:
        with store.session() as s:
            manifest_store.ensure_source(
                s,
                src_id,
                name=name,
                publisher=f"Nothing Up (written by {who})" if who else "Nothing Up (Factory teaching)",
                licence_id=norm_lic,
                is_mixed_licence=False,
                licence_notes=f"Factory teaching job {job['job_id']}: {raw_rights or norm_lic}",
                rights_raw=raw_rights,
                status="admitted",
                kind="teaching",
                origin_kind="teaching",
                teacher_model_id=teacher_id,
                grader_model_id=grader_id,
                teaching_job_id=str(job["job_id"]),
                update_existing=True,
            )
    except Exception:  # noqa: BLE001  (SQLite-only / offline unit test fallback)
        pass
    sep = "\n<eos>\n<bos>\n"
    filed, refused = [], []
    for j in range(0, len(lessons), PER_BOOK):
        part = lessons[j : j + PER_BOOK]
        bid = f"tch-{job['job_id']}-{j // PER_BOOK + 1:03d}"
        text = sep.join(x["text"] for x in part) + "\n"
        sha = hashlib.sha1(text.encode()).hexdigest()
        c = acquisition.Candidate(
            book_id=bid, title=f"{name} {j // PER_BOOK + 1}", authors=who, language="en", set="modern",
            source=src_id, ref=f"{src_id}:{bid}", published=int(time.strftime("%Y")),
            origin=f"teaching job {job['job_id']}: written by {who}", text=text, sha1=sha,
        )  # fmt: skip
        v = acquisition.admit(c)
        if not v.admitted:
            refused.append({"book": bid, "why": v.refused})
            continue
        (out_dir / f"{bid}.txt").write_text(text, encoding="utf-8")
        manifest.upsert(manifest.Book(
            id=bid, source=src_id, title=c.title, author=who, language="en", family="Germanic",
            text=f"published {c.published}; {c.origin}", chars=len(text), bytes=len(text.encode()), sha1=sha,
            fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S"), set="modern", nation="unprovenanced",
            rights=raw_rights,
        ))  # fmt: skip
        filed.append((bid, c.title))
    target = paths.sized_list((ships_dir or paths.ROOT / "ships") / list_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["title", "author", "language", "family", "text"])
        for bid, t in filed:
            w.writerow([t, who, "en", "Germanic", f"local:{bid}"])
    return {"filed": [b for b, _ in filed], "refused": refused, "list": str(target), "source_id": src_id}

