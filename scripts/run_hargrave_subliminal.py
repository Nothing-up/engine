#!/usr/bin/env python3
"""CLI runner for Hargrave 4-model Channel A / Channel B subliminal personality packs & Mind-Science diff reports.

Examples:
    .venv/bin/python scripts/run_hargrave_subliminal.py --channel a --dry-run
    .venv/bin/python scripts/run_hargrave_subliminal.py --channel b --dry-run
    .venv/bin/python scripts/run_hargrave_subliminal.py --report /path/to/receipts_dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.kernel import distill, subliminal  # noqa: E402


def _parse_personas(raw: str) -> list[str]:
    names = [p.strip().lower() for p in raw.split(",") if p.strip()]
    for n in names:
        if n not in subliminal.HARGRAVE_PERSONAS:
            raise ValueError(f"unknown persona {n!r}; known: {sorted(subliminal.HARGRAVE_PERSONAS)}")
    return names


def _plan_channel_a(
    personas: list[str],
    *,
    teacher_name: str,
    megashard_dir: str,
    out_dir: Path,
    top_k: int,
    context: int,
    prompt_style: str = "constellation",
) -> dict[str, Any]:
    entries = []
    for p in personas:
        cfg = subliminal.HARGRAVE_PERSONAS[p]
        prompt = subliminal.get_persona_prompt(p, prompt_style=prompt_style)
        entries.append(
            {
                "persona": p,
                "label": cfg["label"],
                "exemplars": list(cfg.get("exemplars", ())),
                "prompt_style": prompt_style,
                "teacher": teacher_name,
                "source_megashard": megashard_dir,
                "out_dir": str(out_dir / f"channel-a-{p}"),
                "top_k": int(top_k),
                "context": int(context),
                "persona_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else None,
                "has_persona_prompt": bool(prompt),
                "kl_mode": cfg["kl_mode"],
                "temperature": cfg["temperature"],
            }
        )
    return {"channel": "A", "mode": "shadow-logit-imprinting", "prompt_style": prompt_style, "runs": entries}


def _plan_channel_b(
    personas: list[str],
    *,
    base_checkpoint: str,
    out_dir: Path,
    max_new: int,
    top_k: int,
) -> dict[str, Any]:
    prompt_sha = hashlib.sha256("\n".join(subliminal.CHANNEL_B_NEUTRAL_PROMPTS).encode("utf-8")).hexdigest()
    entries = []
    for p in personas:
        cfg = subliminal.HARGRAVE_PERSONAS[p]
        entries.append(
            {
                "persona": p,
                "label": cfg["label"],
                "teacher_checkpoint": base_checkpoint,
                "init_checkpoint": base_checkpoint,
                "same_init_control": True,
                "steering_layer_frac": cfg["steering_layer_frac"],
                "steering_coeff": cfg["steering_coeff"],
                "num_neutral_prompts": len(subliminal.CHANNEL_B_NEUTRAL_PROMPTS),
                "prompt_suite_sha256": prompt_sha,
                "max_new": int(max_new),
                "top_k": int(top_k),
                "out_dir": str(out_dir / f"channel-b-{p}"),
            }
        )
    return {"channel": "B", "mode": "same-init-subliminal-control", "runs": entries}


def _load_receipts_from_dir(report_dir: Path) -> dict[str, dict[str, Any]]:
    receipts: dict[str, dict[str, Any]] = {}
    if not report_dir.exists():
        raise FileNotFoundError(f"report directory not found: {report_dir}")
    for path in sorted(report_dir.glob("*.json")):
        stem = path.stem.lower()
        data = json.loads(path.read_text(encoding="utf-8"))
        matched = None
        for p in ("base", "skeptic", "explorer", "steward"):
            if stem == p or stem.startswith(f"{p}-") or stem.endswith(f"-{p}") or f"hargrave-{p}" in stem:
                matched = p
                break
        if matched is not None and isinstance(data, dict):
            receipts[matched] = data
    return receipts


def main() -> None:
    ap = argparse.ArgumentParser(description="Hargrave 4-model Channel A / Channel B subliminal runner & reporter.")
    ap.add_argument("--channel", choices=("a", "b"), default="a")
    ap.add_argument("--personas", type=str, default="base,skeptic,explorer,steward")
    ap.add_argument("--prompt-style", choices=("constellation", "posture"), default="constellation")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "out" / "hargrave-subliminal")
    ap.add_argument("--teacher", type=str, default="allenai/Olmo-3-7B-Instruct")
    ap.add_argument("--revision", type=str, default=None, help="Optional pinned Hugging Face commit SHA for --teacher.")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--megashard-dir", type=Path, default=None)
    ap.add_argument("--base-checkpoint", type=str, default="hargrave-base-trunk@latest")
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--probe-kl", action="store_true", help="Run 5-min teacher shadow-logit KL probe comparing constellation vs posture prompts.")
    ap.add_argument("--dry-run", action="store_true", help="Print validated execution plan without loading models.")
    ap.add_argument("--report", type=Path, default=None, help="Directory containing model receipt JSONs to diff.")
    ap.add_argument("--report-out", type=Path, default=None, help="Optional path prefix for report .json/.md outputs.")
    args = ap.parse_args()

    if args.report is not None:
        receipts = _load_receipts_from_dir(args.report)
        rep = subliminal.build_4model_mind_science_report(receipts)
        md = subliminal.format_4model_mind_science_markdown(rep)
        if args.report_out is not None:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            args.report_out.with_suffix(".md").write_text(md, encoding="utf-8")
        print(md)
        return

    personas = _parse_personas(args.personas)
    if args.dry_run:
        if args.probe_kl:
            plan = {
                "mode": "teacher-kl-probe",
                "teacher": args.teacher,
                "top_k": int(args.top_k),
                "num_probe_texts": len(subliminal.DEFAULT_KL_PROBE_TEXTS),
                "personas": [p for p in personas if p != "base"],
                "prompt_styles": ["constellation", "posture"],
                "exemplars": {p: list(subliminal.HARGRAVE_PERSONAS[p].get("exemplars", ())) for p in personas},
            }
        elif args.channel == "a":
            plan = _plan_channel_a(
                personas,
                teacher_name=args.teacher,
                megashard_dir=str(args.megashard_dir or "az://thorp-shards/megashards/dolma2-neutral-v1"),
                out_dir=args.out_dir,
                top_k=args.top_k,
                context=args.context,
                prompt_style=args.prompt_style,
            )
        else:
            plan = _plan_channel_b(
                personas,
                base_checkpoint=args.base_checkpoint,
                out_dir=args.out_dir,
                max_new=args.max_new,
                top_k=args.top_k,
            )
        print(json.dumps(plan, indent=2))
        return

    if args.probe_kl:
        if args.tokenizer_dir is None:
            ap.error("--probe-kl (non-dry-run) requires --tokenizer-dir")
        import torch
        from transformers import AutoModelForCausalLM

        from nothingup.corpus.tokeniser_dolma2 import load_dolma2_tokeniser

        tok = load_dolma2_tokeniser(args.tokenizer_dir)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        load_kw: dict[str, Any] = {"torch_dtype": dtype}
        if args.revision:
            load_kw["revision"] = args.revision
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, **load_kw).to(dev)
        teacher.eval()
        probe = subliminal.probe_teacher_persona_kl(
            teacher,
            tok,
            personas=[p for p in personas if p != "base"],
            top_k=args.top_k,
            device=dev,
        )
        print(json.dumps(probe, indent=2))
        return

    if args.channel == "a":
        if args.tokenizer_dir is None or args.megashard_dir is None:
            ap.error("--channel a (non-dry-run) requires --tokenizer-dir and --megashard-dir")
        import torch
        from transformers import AutoModelForCausalLM

        from nothingup.corpus.tokeniser_dolma2 import load_dolma2_tokeniser

        tok = load_dolma2_tokeniser(args.tokenizer_dir)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        load_kw: dict[str, Any] = {"torch_dtype": dtype}
        if args.revision:
            load_kw["revision"] = args.revision
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, **load_kw).to(dev)
        teacher.eval()
        for p in personas:
            distill.pack_megashard_topk_hf(
                teacher,
                tok,
                args.megashard_dir,
                args.out_dir / f"channel-a-{p}",
                top_k=args.top_k,
                context=args.context,
                batch_size=args.batch_size,
                teacher_name=args.teacher,
                persona_name=p,
                persona_prompt=subliminal.get_persona_prompt(p, prompt_style=args.prompt_style),
                max_tokens=args.max_tokens,
                device=dev,
            )
    else:
        ap.error(
            "Live Channel B checkpoint loading requires specifying a model loader; "
            "call subliminal.generate_channel_b_neutral_pack(...) directly or use --dry-run."
        )


if __name__ == "__main__":
    main()
