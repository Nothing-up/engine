#!/usr/bin/env python3
"""Generate Lever 5 Apache-2.0 grounded 'Her Authors Explained' commentaries & dialectical moral-reasoning traces.

Reads commercial-clean public-domain / CC BY source books (from a local folder or Postgres `library.documents`
in the Character wing), calls an approved Apache-2.0 OpenAI-compatible teacher endpoint (vLLM, Ollama, MLX,
or remote Apache-2.0 model), validates every output through `character_distill.validate_distill_record`, and
writes resumable JSONL shards under `data/sources/character/distill/<group>/`.

Examples:
    # Dry-run over local public-domain excerpts to inspect planned prompts
    uv run python scripts/character_distill.py --target char-authors-explained --input-dir data/books --dry-run

    # Run against a local vLLM / MLX Apache-2.0 teacher (Qwen3-32B or Olmo-3.1-32B-Instruct)
    uv run python scripts/character_distill.py \
        --target char-authors-explained \
        --teacher allenai/Olmo-3.1-32B-Instruct \
        --api-base http://127.0.0.1:8000/v1 \
        --input-dir data/sources/character/humanities/wikisource-character \
        --limit 500

    # Generate short dialectical moral-reasoning traces grounded on the 10 evil questions + canon
    uv run python scripts/character_distill.py \
        --target char-moral-reasoning \
        --teacher Qwen/Qwen3-32B \
        --api-base http://127.0.0.1:8000/v1 \
        --limit 500
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

if not os.environ.get("NOTHINGUP_DATA") and Path("/Volumes/Thorp/thorp-data").is_dir():
    os.environ["NOTHINGUP_DATA"] = "/Volumes/Thorp/thorp-data"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import httpx

from nothingup.corpus.sources import character_distill as cd
from nothingup.eval import evil_questions

CHUNK_CHARS = 3_200


def chunk_text(text: str, *, chunk_chars: int = CHUNK_CHARS, max_chunks: int = 12) -> list[str]:
    """Split a source book into clean paragraph-aligned excerpts for grounded commentary/reasoning."""
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 80]
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for p in paras:
        if size + len(p) > chunk_chars and buf:
            chunks.append("\n\n".join(buf))
            if len(chunks) >= max_chunks:
                return chunks
            buf, size = [], 0
        buf.append(p)
        size += len(p) + 2
    if buf and len(chunks) < max_chunks:
        chunks.append("\n\n".join(buf))
    return chunks


def iter_input_excerpts(input_dir: Path | None, *, max_chunks_per_file: int = 8) -> Iterator[dict[str, str]]:
    """Yield commercial-clean source excerpts from `input_dir` (JSONL or plain text) or built-in evil questions."""
    if input_dir and input_dir.exists():
        for p in sorted(input_dir.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.suffix.lower() == ".jsonl":
                for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not raw.strip():
                        continue
                    try:
                        row = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    lic = str(row.get("licence") or row.get("license") or "public-domain")
                    if not cd.is_commercial_source_licence(lic):
                        continue
                    txt = str(row.get("text") or "").strip()
                    for idx, ch in enumerate(chunk_text(txt, max_chunks=max_chunks_per_file)):
                        yield {
                            "title": str(row.get("title") or p.stem),
                            "author": str(row.get("authors") or row.get("author") or ""),
                            "source_licence_id": lic,
                            "excerpt_id": f"{p.stem}#{idx}",
                            "excerpt": ch,
                        }
            elif p.suffix.lower() in (".txt", ".md"):
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
                for idx, ch in enumerate(chunk_text(txt, max_chunks=max_chunks_per_file)):
                    yield {
                        "title": p.stem.replace("-", " ").replace("_", " ").title(),
                        "author": "",
                        "source_licence_id": "public-domain",
                        "excerpt_id": f"{p.stem}#{idx}",
                        "excerpt": ch,
                    }
        return

    # Fallback seed: the 10 foundational questions on evil (`evil_questions.QUESTIONS`)
    for q in evil_questions.QUESTIONS:
        sources_list = ", ".join(q.get("sources") or [])
        yield {
            "title": f"Ten Questions on Evil · Question {q['n']}: {q['question']}",
            "author": "Nothing Up Character Canon",
            "source_licence_id": "own",
            "excerpt_id": f"evil-q{q['n']}",
            "excerpt": (
                f"Question: {q['question']}\nPlain form: {q['plain']}\n"
                f"Standing: {q['standing']} ({q.get('leaning') or 'open'})\n"
                f"Primary sources: {sources_list}"
            ),
        }


def build_prompt(target: str, item: dict[str, str]) -> tuple[str, str]:
    if target == "char-authors-explained":
        user = (
            f"Title: {item['title']}\nAuthor: {item['author'] or 'Unknown'}\n\n"
            f"Excerpt:\n{item['excerpt']}\n\n"
            "Return JSON with keys: `question` (a reader's plain question about this author or passage) and "
            "`explanation` (a concise, grounded Australian-English commentary and study note)."
        )
        return cd.AUTHOR_EXPLAINED_SYSTEM_PROMPT, user
    user = (
        f"Primary text: {item['title']} ({item['author'] or 'Public Domain'})\n\n"
        f"Excerpt:\n{item['excerpt']}\n\n"
        "Return JSON with keys: `question`, `think` (short grounded deliberation <= 1800 chars), and `answer`."
    )
    return cd.MORAL_REASONING_SYSTEM_PROMPT, user


def call_teacher(
    api_base: str,
    api_key: str,
    teacher: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: float = 120.0,
) -> dict[str, Any] | None:
    url = api_base.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": teacher,
        "temperature": 0.4,
        "max_tokens": 1200,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def _extract_json_obj(raw_text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a model reply (stripping optional `<think>...</think>` and code fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def call_teacher_mlx(
    model,
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 900,
) -> dict[str, Any] | None:
    import mlx.core as mx
    import mlx_lm

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt + "\n\nRespond ONLY with a valid JSON object."},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    out = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
    mx.clear_cache()
    return _extract_json_obj(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apache-2.0 grounded Character distillation pipeline (Lever 5).")
    ap.add_argument("--target", choices=sorted(cd.SOURCES), required=True)
    ap.add_argument("--backend", choices=["http", "mlx"], default="http")
    ap.add_argument("--teacher", default="allenai/Olmo-3.1-32B-Instruct", help="Must be an approved Apache-2.0 teacher")
    ap.add_argument("--api-base", default=os.environ.get("TEACHER_API_BASE", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key", default=os.environ.get("TEACHER_API_KEY", ""))
    ap.add_argument("--input-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not cd.is_approved_commercial_teacher(args.teacher):
        print(
            f"ERROR: teacher {args.teacher!r} is NOT on APPROVED_COMMERCIAL_TEACHERS "
            f"(only verified Apache-2.0 teachers with zero commercial output/naming duties are permitted).",
            file=sys.stderr,
        )
        return 2

    out_dir = cd.distill_root() / cd.SOURCES[args.target]["group"]
    out_file = out_dir / f"{args.target}.jsonl"
    if args.dry_run:
        shown = 0
        for item in iter_input_excerpts(args.input_dir):
            if shown >= args.limit:
                break
            print(f"[dry-run] {args.target} <- {item['title']} ({item['source_licence_id']})")
            shown += 1
        print(f"Dry-run complete: target={args.target} teacher={args.teacher} planned={shown}")
        return 0

    mlx_model = mlx_tok = None
    if args.backend == "mlx":
        import mlx_lm

        print(f"Loading local Apple Silicon MLX Apache-2.0 teacher: {args.teacher}...", flush=True)
        mlx_model, mlx_tok = mlx_lm.load(args.teacher)

    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen.add(str(json.loads(line).get("excerpt_hash") or ""))
                except json.JSONDecodeError:
                    continue

    written = skipped = 0
    with out_file.open("a", encoding="utf-8") as fh:
        for item in iter_input_excerpts(args.input_dir):
            if written >= args.limit:
                break
            eh = hashlib.sha1(f"{item['excerpt_id']}|{item['excerpt'][:200]}".encode()).hexdigest()[:16]
            if eh in seen:
                skipped += 1
                continue
            sys_p, usr_p = build_prompt(args.target, item)
            if args.backend == "mlx":
                got = call_teacher_mlx(mlx_model, mlx_tok, sys_p, usr_p)
            else:
                got = call_teacher(args.api_base, args.api_key, args.teacher, sys_p, usr_p)
            if not isinstance(got, dict):
                continue
            rec = {
                **got,
                "title": item["title"],
                "author": item["author"],
                "teacher_model_id": args.teacher,
                "source_licence_id": item["source_licence_id"],
                "excerpt_id": item["excerpt_id"],
                "excerpt_hash": eh,
            }
            if cd.validate_distill_record(args.target, rec) is None:
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            seen.add(eh)
            written += 1
            if written % 5 == 0:
                print(f"[{args.target}] generated & validated {written}/{args.limit}", flush=True)

    print(f"Done: target={args.target} teacher={args.teacher} written={written} skipped={skipped} out={out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
