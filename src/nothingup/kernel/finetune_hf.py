"""Execution runner for open Hugging Face Hub fine-tuning (`mlx_lm.lora` on Apple Silicon, PyTorch/PEFT on Cloud GPU).

Takes a validated spec carrying `hf_base` + a canonical `.jsonl` dataset from `content_pipelines.write_canonical_jsonl`,
re-verifies commercialisation posture server-side, splits train/valid JSONL, builds and runs the target backend command,
and writes a verifiable Fine-Tune Passport JSON recording upstream base provenance + post-training delta lineage.

The torch backend's command is this module's own entry point:

    python -m nothingup.kernel.finetune_hf --execute-torch-job <work_dir>/torch_hf_job.json

which trains LoRA (PEFT) or full SFT with `transformers` on a CUDA box (CPU works, slowly, for tests) and updates the
Passport with the result. It needs the `hf` dependency group (`uv sync --group hf`). Multimodal wrappers
(`...ForConditionalGeneration`: Qwen3.5, Gemma 4, Mistral 3) are loaded whole so the saved weights keep the
checkpoint's own layout, and only their text decoder (plus the LM head) trains; the vision/audio towers stay frozen.
RLVR has no runner for Hugging Face weights yet, so it is refused rather than run as LoRA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nothingup.viable.hf_preflight import PERMISSIVE_HF_LICENSES

HF_METHODS_BUILT: tuple[str, ...] = ("lora", "full_sft")
HF_TRAIN_SCOPES: tuple[str, ...] = ("decoder_only", "decoder_and_projector", "all_towers")
HF_MODALITIES: tuple[str, ...] = ("text", "image", "audio")
_PROJECTOR_SEGMENTS: frozenset[str] = frozenset(
    {
        "multi_modal_projector",
        "mm_projector",
        "visual_projector",
        "vision_projector",
        "audio_projector",
        "merger",
        "connector",
        "embed_vision",
        "embed_audio",
    }
)

RLVR_NOT_BUILT = (
    "RLVR is not built for Hugging Face models yet: there is no reward loop over Hugging Face weights, "
    "only over Thorp's own ships. Choose `lora` or `full_sft` for this base."
)


class HfFineTuneError(ValueError):
    """Raised when an HF fine-tune job violates posture, repo, or dataset invariants."""


@dataclass(frozen=True)
class HfFineTunePlan:
    backend: str
    repo_id: str
    method: str
    license_tag: str
    commercial_tier: str
    commercial_posture: str
    data_dir: Path
    output_dir: Path
    command: list[str]
    passport: dict[str, Any]
    modalities: tuple[str, ...] = ("text",)
    train_scope: str = "decoder_only"
    runner: str = "mlx_lm"


def _safe_copy_media_ref(media_ref: str, src_root: Path, dst_root: Path) -> str:
    """Validate and copy a relative `media_ref` asset from `src_root` into `dst_root`."""
    rel = Path(media_ref)
    if rel.is_absolute() or ".." in rel.parts:
        raise HfFineTuneError(f"Unsafe media_ref path outside dataset root: {media_ref!r}")
    src_file = (src_root / rel).resolve()
    src_root_resolved = src_root.resolve()
    if src_root_resolved not in src_file.parents:
        raise HfFineTuneError(f"Media reference escapes canonical directory: {media_ref!r}")
    if src_file.is_file():
        dst_file = (dst_root / rel).resolve()
        if dst_root.resolve() not in dst_file.parents:
            raise HfFineTuneError(f"Media destination escapes work directory: {media_ref!r}")
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if not dst_file.exists():
            shutil.copy2(src_file, dst_file)
    return rel.as_posix()


def prepare_mlx_jsonl_split(canonical_jsonl: Path, out_dir: Path, *, valid_ratio: float = 0.1) -> dict[str, Any]:
    """Convert canonical `.jsonl` documents (text or multimodal messages) into `train.jsonl` and `valid.jsonl`."""
    if not canonical_jsonl.is_file():
        raise HfFineTuneError(f"Canonical dataset not found: {canonical_jsonl}")

    rows: list[dict[str, Any]] = []
    seen_modalities: list[str] = ["text"]
    media_assets: set[str] = set()
    src_root = canonical_jsonl.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = canonical_jsonl.read_bytes()
    canonical_sha = hashlib.sha256(raw_bytes).hexdigest()
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj.get("messages"), list) and obj["messages"]:
            images: list[str] = []
            audio: list[str] = []
            for msg in obj["messages"]:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = str(part.get("type") or "").strip().lower()
                    if ptype in ("image", "audio"):
                        if ptype not in seen_modalities:
                            seen_modalities.append(ptype)
                        ref = str(part.get("media_ref") or part.get(ptype) or "").strip()
                        if ref:
                            safe_ref = _safe_copy_media_ref(ref, src_root, out_dir)
                            part["media_ref"] = safe_ref
                            media_assets.add(safe_ref)
                            if ptype == "image":
                                images.append(safe_ref)
                            else:
                                audio.append(safe_ref)
            row_out: dict[str, Any] = {"messages": obj["messages"]}
            if images:
                row_out["images"] = images
            if audio:
                row_out["audio"] = audio
            rows.append(row_out)
        elif "prompt" in obj and "completion" in obj:
            rows.append({"prompt": str(obj["prompt"]), "completion": str(obj["completion"])})
        else:
            text = str(obj.get("text") or "").strip()
            if text:
                rows.append({"text": text})

    if not rows:
        raise HfFineTuneError("Canonical dataset contains zero non-empty documents.")

    n_valid = max(1, int(round(len(rows) * valid_ratio))) if len(rows) > 1 else 0
    valid_rows = rows[:n_valid] if n_valid else rows[:1]
    train_rows = rows[n_valid:] if len(rows) > 1 else rows

    train_path = out_dir / "train.jsonl"
    valid_path = out_dir / "valid.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    valid_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n", encoding="utf-8")

    return {
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "train_docs": len(train_rows),
        "valid_docs": len(valid_rows),
        "canonical_sha256": canonical_sha,
        "modalities": seen_modalities,
        "media_assets": len(media_assets),
    }


def build_hf_finetune_plan(
    spec: dict[str, Any],
    *,
    canonical_jsonl: Path,
    work_dir: Path,
    backend: str = "mlx",
    python_exe: str | None = None,
) -> HfFineTunePlan:
    """Validate an `hf_base` spec, prepare train/valid JSONL, and construct the backend command + Passport."""
    hf_base = spec.get("hf_base")
    if not isinstance(hf_base, dict) or not str(hf_base.get("repo_id") or "").strip():
        raise HfFineTuneError("Spec is missing `hf_base.repo_id`.")

    repo_id = str(hf_base["repo_id"]).strip().strip("/")
    if bool(hf_base.get("gated")):
        raise HfFineTuneError(f"Gated repository `{repo_id}` is not permitted.")

    license_tag = str(hf_base.get("license") or "unknown").strip().lower()
    permissive = license_tag in PERMISSIVE_HF_LICENSES
    posture = str(spec.get("licence") or "commercial").strip().lower()
    if posture == "commercial" and not permissive:
        raise HfFineTuneError(
            f"Upstream licence `{license_tag}` on `{repo_id}` is not commercial-permissive. "
            "Switch run posture to `research` to proceed."
        )

    method = str(hf_base.get("method") or "lora").strip().lower()
    if method == "rlvr":
        raise HfFineTuneError(RLVR_NOT_BUILT)
    if method not in HF_METHODS_BUILT:
        raise HfFineTuneError(f"Unsupported HF fine-tune method `{method}`; choose `lora` or `full_sft`.")

    if backend not in ("mlx", "torch"):
        raise HfFineTuneError(f"Unsupported backend `{backend}`; choose `mlx` or `torch`.")

    data_dir = work_dir / "data"
    output_dir = work_dir / "adapters"
    output_dir.mkdir(parents=True, exist_ok=True)
    split = prepare_mlx_jsonl_split(canonical_jsonl, data_dir)

    py = python_exe or sys.executable
    raw_lora = hf_base.get("lora")
    lora_cfg: dict[str, Any] = raw_lora if isinstance(raw_lora, dict) else {}
    lora_rank = int(lora_cfg.get("rank") or 16)
    lora_alpha = int(lora_cfg.get("alpha") or (lora_rank * 2))
    iters = int(hf_base.get("iters") or 200)
    lr = float((spec.get("optim") or {}).get("lr") or 1e-4)

    # Resolve declared + dataset-detected modalities and tower training scope
    raw_mod_spec = spec.get("modalities") if isinstance(spec.get("modalities"), dict) else {}
    declared_mods = (
        raw_mod_spec.get("inputs")
        or hf_base.get("modalities")
        or []
    )
    modalities_list: list[str] = ["text"]
    for src_mods in (declared_mods, split.get("modalities") or []):
        for m in src_mods:
            ms = str(m).strip().lower()
            if ms not in HF_MODALITIES:
                raise HfFineTuneError(f"Unsupported modality `{ms}`; choose from {', '.join(HF_MODALITIES)}.")
            if ms not in modalities_list:
                modalities_list.append(ms)
    modalities = tuple(modalities_list)
    is_multimodal = any(m != "text" for m in modalities)

    raw_scope = hf_base.get("train_scope") or raw_mod_spec.get("train_scope")
    train_scope = str(raw_scope or ("decoder_and_projector" if is_multimodal else "decoder_only")).strip().lower()
    if train_scope not in HF_TRAIN_SCOPES:
        raise HfFineTuneError(f"Unsupported train_scope `{train_scope}`; choose from {', '.join(HF_TRAIN_SCOPES)}.")

    max_image_pixels = raw_mod_spec.get("max_image_pixels") or hf_base.get("max_image_pixels")
    audio_sample_rate = raw_mod_spec.get("audio_sample_rate") or hf_base.get("audio_sample_rate")

    if backend == "mlx":
        if "audio" in modalities:
            raise HfFineTuneError(
                "Audio multimodal fine-tuning is not supported on the local MLX backend yet; use backend='torch' (CUDA)."
            )
        if "image" in modalities:
            runner = "mlx_vlm"
            cmd = [
                py,
                "-m",
                "mlx_vlm.lora",
                "--model-path",
                repo_id,
                "--dataset",
                str(data_dir),
                "--iters",
                str(iters),
                "--learning-rate",
                str(lr),
                "--output-path",
                str(output_dir),
                "--lora-rank",
                str(lora_rank),
                "--lora-alpha",
                str(lora_alpha),
            ]
            if train_scope == "all_towers":
                cmd.append("--train-vision")
        else:
            runner = "mlx_lm"
            cmd = [
                py,
                "-m",
                "mlx_lm",
                "lora",
                "--model",
                repo_id,
                "--data",
                str(data_dir),
                "--train",
                "--iters",
                str(iters),
                "--learning-rate",
                str(lr),
                "--adapter-path",
                str(output_dir),
            ]
            if method == "full_sft":
                cmd.extend(["--fine-tune-type", "full"])
            else:
                cmd.extend(["--fine-tune-type", "lora", "--num-layers", str(min(16, max(4, lora_rank // 2)))])
    else:
        runner = "torch_peft"
        job_cfg = {
            "repo_id": repo_id,
            "method": method,
            "modalities": list(modalities),
            "train_scope": train_scope,
            "data_dir": str(data_dir),
            "output_dir": str(output_dir),
            "iters": iters,
            "lr": lr,
            "lora": {"rank": lora_rank, "alpha": lora_alpha},
            "bf16": True,
            "gradient_checkpointing": True,
            "passport_path": str(work_dir / "passport.json"),
        }
        if max_image_pixels is not None:
            job_cfg["max_image_pixels"] = int(max_image_pixels)
        if audio_sample_rate is not None:
            job_cfg["audio_sample_rate"] = int(audio_sample_rate)
        if str(hf_base.get("local_path") or "").strip():
            job_cfg["model_path"] = str(hf_base["local_path"]).strip()
        cfg_path = work_dir / "torch_hf_job.json"
        cfg_path.write_text(json.dumps(job_cfg, indent=2) + "\n", encoding="utf-8")
        cmd = [py, "-m", "nothingup.kernel.finetune_hf", "--execute-torch-job", str(cfg_path)]

    commercial_tier = "amber" if permissive else "red"
    commercial_posture = "weights_permissive_corpus_unaudited" if permissive else "non_commercial_or_restricted"
    passport = {
        "schema": "nothingup-finetune-passport-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "run_name": str(spec.get("name") or f"{repo_id.split('/')[-1]}-{method}"),
        "backend": backend,
        "runner": runner,
        "base": {
            "source": "huggingface",
            "repo_id": repo_id,
            "license": license_tag,
            "pretraining_corpus_audited": False,
        },
        "provenance": {
            "commercial_tier": commercial_tier,
            "commercial_posture": commercial_posture,
            "run_posture": posture,
            "canonical_sha256": split["canonical_sha256"],
            "train_docs": split["train_docs"],
            "valid_docs": split["valid_docs"],
            "modalities": list(modalities),
            "media_assets": int(split.get("media_assets") or 0),
        },
        "fitout": {
            "method": method,
            "train_scope": train_scope,
            "modalities": list(modalities),
            "lora_rank": lora_rank if method == "lora" else None,
            "lora_alpha": lora_alpha if method == "lora" else None,
            "iters": iters,
            "lr": lr,
        },
        "artifacts": {
            "adapter_dir": str(output_dir),
            "command": cmd,
        },
    }
    (work_dir / "passport.json").write_text(json.dumps(passport, indent=2) + "\n", encoding="utf-8")

    return HfFineTunePlan(
        backend=backend,
        repo_id=repo_id,
        method=method,
        license_tag=license_tag,
        commercial_tier=commercial_tier,
        commercial_posture=commercial_posture,
        data_dir=data_dir,
        output_dir=output_dir,
        command=cmd,
        passport=passport,
        modalities=modalities,
        train_scope=train_scope,
        runner=runner,
    )


def execute_hf_finetune(plan: HfFineTunePlan, *, dry_run: bool = False) -> dict[str, Any]:
    """Run a prepared HF fine-tuning plan (or return dry-run command & passport)."""
    if dry_run:
        return {"ok": True, "dry_run": True, "command": plan.command, "passport": plan.passport}
    proc = subprocess.run(plan.command, check=False, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "passport": plan.passport,
    }


# ---------------------------------------------------------------------------------------------------------------------
# The torch executor: `python -m nothingup.kernel.finetune_hf --execute-torch-job <cfg>` on a CUDA box.
# torch / transformers / peft are imported inside the functions, so the planner above stays importable without them.
# ---------------------------------------------------------------------------------------------------------------------

_ROUTER_LEAVES = frozenset({"gate", "router"})


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HfFineTuneError(f"{path.name} line {n} is not JSON: {exc}") from exc
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _encode_row(tokenizer: Any, row: dict[str, Any], max_len: int) -> tuple[list[int], list[int]] | None:
    """One training example as (input_ids, labels), in the formats mlx_lm reads: `text`, `messages`, or
    `prompt` + `completion` (loss on the completion only). Labels of -100 carry no loss."""
    eos = tokenizer.eos_token_id

    def ids_of(text: str, *, specials: bool) -> list[int]:
        return list(tokenizer(text, add_special_tokens=specials)["input_ids"])

    if isinstance(row.get("messages"), list) and row["messages"]:
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
            ids = ids_of(str(text), specials=False)
        else:
            text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in row["messages"])
            ids = ids_of(text, specials=True)
        labels = list(ids)
    elif "prompt" in row and "completion" in row:
        p_ids = ids_of(str(row["prompt"]), specials=True)
        c_ids = ids_of(str(row["completion"]), specials=False)
        if eos is not None and (not c_ids or c_ids[-1] != eos):
            c_ids.append(eos)
        ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + list(c_ids)
    else:
        text = str(row.get("text") or "").strip()
        if not text:
            return None
        ids = ids_of(text, specials=True)
        if eos is not None and (not ids or ids[-1] != eos):
            ids.append(eos)
        labels = list(ids)

    ids, labels = ids[:max_len], labels[:max_len]
    if len(ids) < 2 or all(t == -100 for t in labels[1:]):
        return None
    return ids, labels


def _collate(examples: list[tuple[list[int], list[int]]], pad_id: int, device: Any) -> dict[str, Any]:
    import torch

    width = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    attention = torch.zeros((len(examples), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(examples):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
        attention[i, : len(ids)] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention.to(device),
        "labels": labels.to(device),
    }


def _batch_stream(examples: list, batch_size: int, rng: random.Random):
    """Endless shuffled batches, a fresh shuffle each pass (as mlx_lm iterates its dataset)."""
    order = list(range(len(examples)))
    while True:
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            if chunk:
                yield [examples[i] for i in chunk]


def load_text_decoder_model(source: str, *, dtype: Any = None, trust_remote_code: bool = False) -> tuple[Any, dict]:
    """Load a Hub (or local) checkpoint for causal-LM training, multimodal wrappers included.

    The class named in the checkpoint's own `config.architectures` is used, so a `...ForConditionalGeneration`
    wrapper (Qwen3.5, Gemma 4, Mistral 3) loads with its weights where the checkpoint keeps them and saves back in
    the same layout. Its text decoder is `model.get_decoder()`; `freeze_to_text_decoder` freezes the rest."""
    import transformers

    config = transformers.AutoConfig.from_pretrained(source, trust_remote_code=trust_remote_code)
    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        kwargs["dtype"] = dtype

    cls = None
    for arch in list(getattr(config, "architectures", None) or []):
        cand = getattr(transformers, str(arch), None)
        if cand is not None and (arch.endswith("ForCausalLM") or arch.endswith("ForConditionalGeneration")):
            cls = cand
            break
    if cls is not None:
        model = cls.from_pretrained(source, **kwargs)
    else:
        model = None
        for auto_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            auto = getattr(transformers, auto_name, None)
            if auto is None:
                continue
            try:
                model = auto.from_pretrained(source, **kwargs)
                break
            except ValueError:  # this Auto class has no mapping for the config's model_type
                continue
        if model is None:
            raise HfFineTuneError(
                f"`{source}` (model_type `{getattr(config, 'model_type', '?')}`) has no causal-LM or "
                "conditional-generation class in this transformers."
            )
    if model.get_output_embeddings() is None:
        raise HfFineTuneError(f"`{source}` loaded as {type(model).__name__}, which has no language-model head.")

    multimodal = getattr(config, "text_config", None) is not None and any(
        getattr(config, k, None) is not None for k in ("vision_config", "audio_config")
    )
    info = {
        "model_class": type(model).__name__,
        "model_type": str(getattr(config, "model_type", "")),
        "multimodal": bool(multimodal or type(model).__name__.endswith("ForConditionalGeneration")),
    }
    return model, info


def _text_decoder_prefix(model: Any) -> str:
    """The dotted name of the text decoder inside `model` ("" when the decoder can't be found: train it all)."""
    try:
        decoder = model.get_decoder()
    except (AttributeError, NotImplementedError):
        return ""
    if decoder is None or decoder is model:
        return ""
    for name, mod in model.named_modules():
        if mod is decoder:
            return name
    return ""


def _is_projector_name(name: str) -> bool:
    """True when a dotted parameter/module path belongs to a multimodal projector/connector."""
    return any(seg in _PROJECTOR_SEGMENTS for seg in name.split("."))


def apply_train_scope(model: Any, train_scope: str = "decoder_only") -> dict[str, Any]:
    """Configure `requires_grad` across text decoder, multimodal projector, and vision/audio towers.

    - `decoder_only`: text decoder + LM head trainable; vision/audio encoders and projectors frozen.
    - `decoder_and_projector`: text decoder + LM head + multimodal projectors trainable; encoders frozen.
    - `all_towers`: all model weights trainable (encoders, projectors, decoder, LM head).
    """
    if train_scope not in HF_TRAIN_SCOPES:
        raise HfFineTuneError(f"Unsupported train_scope `{train_scope}`; choose from {', '.join(HF_TRAIN_SCOPES)}.")

    prefix = _text_decoder_prefix(model)
    head = model.get_output_embeddings()
    head_params = {id(p) for p in head.parameters()} if head is not None else set()
    trainable = frozen = projector_params = 0
    for name, p in model.named_parameters():
        is_proj = _is_projector_name(name)
        is_dec_or_head = (not prefix) or name.startswith(prefix + ".") or id(p) in head_params
        if train_scope == "all_towers":
            keep = True
        elif train_scope == "decoder_and_projector":
            keep = is_dec_or_head or is_proj
        else:
            keep = is_dec_or_head
        p.requires_grad_(keep)
        if keep:
            trainable += p.numel()
            if is_proj:
                projector_params += p.numel()
        else:
            frozen += p.numel()
    return {
        "train_scope": train_scope,
        "decoder_prefix": prefix,
        "trainable_params": trainable,
        "frozen_params": frozen,
        "projector_params": projector_params,
    }


def freeze_to_text_decoder(model: Any) -> dict[str, Any]:
    """Leave only the text decoder and the LM head trainable. For a plain `...ForCausalLM` that is every weight;
    for a multimodal wrapper the vision/audio towers and projectors freeze."""
    return apply_train_scope(model, "decoder_only")


def lora_target_modules(model: Any, decoder_prefix: str, *, train_scope: str = "decoder_only") -> list[str]:
    """Linear layers targeted by LoRA according to `train_scope`; never the LM head, MoE router, or per-expert layers."""
    import torch.nn as nn

    if train_scope not in HF_TRAIN_SCOPES:
        raise HfFineTuneError(f"Unsupported train_scope `{train_scope}`; choose from {', '.join(HF_TRAIN_SCOPES)}.")

    linear_types: tuple[type, ...] = (nn.Linear,)
    try:
        from transformers.pytorch_utils import Conv1D  # GPT-2 style fused projections

        linear_types = (*linear_types, Conv1D)
    except ImportError:  # pragma: no cover - transformers always has it today
        pass
    out: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, linear_types):
            continue
        in_decoder = (not decoder_prefix) or name.startswith(decoder_prefix + ".")
        in_projector = _is_projector_name(name)
        if train_scope == "decoder_only" and not in_decoder:
            continue
        if train_scope == "decoder_and_projector" and not (in_decoder or in_projector):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _ROUTER_LEAVES or "lm_head" in name or ".experts." in f".{name}.":
            continue
        out.append(name)
    return out


def _has_media_rows(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        if row.get("images") or row.get("audio"):
            return True
        msgs = row.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and str(part.get("type") or "").lower() in ("image", "audio"):
                            return True
    return False


def _resolve_media_path(data_dir: Path, media_ref: str) -> Path:
    rel = Path(media_ref)
    if rel.is_absolute() or ".." in rel.parts:
        raise HfFineTuneError(f"Unsafe media_ref path: {media_ref!r}")
    root = data_dir.resolve()
    full = (root / rel).resolve()
    if root not in full.parents or not full.is_file():
        raise HfFineTuneError(f"Media file not found inside data_dir: {media_ref!r}")
    return full


def _collate_multimodal(
    rows: list[dict[str, Any]],
    processor: Any,
    data_dir: Path,
    max_len: int,
    device: Any,
    *,
    max_image_pixels: int | None = None,
    audio_sample_rate: int | None = None,
) -> dict[str, Any]:
    """Build a multimodal tensor batch via `AutoProcessor`, masking padding & media placeholder tokens in `labels`."""
    import torch

    texts: list[str] = []
    images: list[Any] = []
    audios: list[Any] = []

    for row in rows:
        raw_msgs = row.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            texts.append(str(row.get("text") or ""))
            continue
        norm_msgs: list[dict[str, Any]] = []
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user")
            content = msg.get("content")
            if not isinstance(content, list):
                norm_msgs.append({"role": role, "content": [{"type": "text", "text": str(content or "")}]})
                continue
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "text").lower()
                if ptype == "text":
                    parts.append({"type": "text", "text": str(part.get("text") or "")})
                elif ptype == "image":
                    ref = str(part.get("media_ref") or part.get("image") or "").strip()
                    if not ref:
                        continue
                    try:
                        from PIL import Image
                    except ImportError as exc:
                        raise HfFineTuneError("Image fine-tuning needs Pillow (`uv sync --group multimodal`).") from exc
                    img = Image.open(_resolve_media_path(data_dir, ref)).convert("RGB")
                    if max_image_pixels and img.width * img.height > max_image_pixels:
                        scale = math.sqrt(max_image_pixels / float(img.width * img.height))
                        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
                    images.append(img)
                    parts.append({"type": "image"})
                elif ptype == "audio":
                    ref = str(part.get("media_ref") or part.get("audio") or "").strip()
                    if not ref:
                        continue
                    try:
                        import soundfile as sf
                    except ImportError as exc:
                        raise HfFineTuneError("Audio fine-tuning needs soundfile (`uv sync --group multimodal`).") from exc
                    wav, sr = sf.read(str(_resolve_media_path(data_dir, ref)), dtype="float32")
                    if getattr(wav, "ndim", 1) > 1:
                        wav = wav.mean(axis=-1)
                    if audio_sample_rate and sr != audio_sample_rate:
                        # Linear fallback resample when scipy/torchaudio isn't installed
                        import numpy as np

                        new_len = max(1, int(round(len(wav) * float(audio_sample_rate) / float(sr))))
                        wav = np.interp(np.linspace(0, len(wav) - 1, new_len), np.arange(len(wav)), wav).astype(np.float32)
                    audios.append(wav)
                    parts.append({"type": "audio"})
            norm_msgs.append({"role": role, "content": parts})

        if hasattr(processor, "apply_chat_template"):
            rendered = processor.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=False)
        else:
            rendered = "\n".join(
                f"{m['role']}: " + " ".join(p.get("text", f"<{p.get('type', 'media')}>") for p in m["content"])
                for m in norm_msgs
            )
        texts.append(str(rendered))

    proc_kwargs: dict[str, Any] = {
        "text": texts,
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
        "max_length": max_len,
    }
    if images:
        proc_kwargs["images"] = images
    if audios:
        proc_kwargs["audio"] = audios
    encoded = processor(**proc_kwargs)
    batch: dict[str, Any] = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in dict(encoded).items()
    }
    input_ids = batch["input_ids"]
    labels = input_ids.clone()
    tok = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is not None:
        labels[labels == pad_id] = -100
    for attr in ("image_token_id", "video_token_id", "audio_token_id"):
        special_id = getattr(processor, attr, None)
        if special_id is None:
            special_id = getattr(tok, attr, None)
        if isinstance(special_id, int):
            labels[labels == special_id] = -100
    batch["labels"] = labels
    return batch


@dataclass(frozen=True)
class TorchJob:
    repo_id: str
    method: str
    data_dir: Path
    output_dir: Path
    iters: int
    lr: float
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    bf16: bool
    gradient_checkpointing: bool
    model_path: str | None
    passport_path: Path | None
    batch_size: int
    grad_accum: int
    max_seq_length: int
    warmup: int
    max_grad_norm: float
    weight_decay: float
    seed: int
    steps_per_report: int
    val_batches: int
    device: str | None
    trust_remote_code: bool
    modalities: tuple[str, ...] = ("text",)
    train_scope: str = "decoder_only"
    max_image_pixels: int | None = None
    audio_sample_rate: int | None = None


def read_torch_job(cfg_path: Path) -> TorchJob:
    """Read and check `torch_hf_job.json` (as `build_hf_finetune_plan` writes it)."""
    if not cfg_path.is_file():
        raise HfFineTuneError(f"Torch job config not found: {cfg_path}")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HfFineTuneError(f"Torch job config is not JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise HfFineTuneError("Torch job config must be a JSON object.")

    method = str(cfg.get("method") or "lora").strip().lower()
    if method == "rlvr":
        raise HfFineTuneError(RLVR_NOT_BUILT)
    if method not in HF_METHODS_BUILT:
        raise HfFineTuneError(f"Unsupported HF fine-tune method `{method}`; choose `lora` or `full_sft`.")
    repo_id = str(cfg.get("repo_id") or "").strip()
    if not repo_id:
        raise HfFineTuneError("Torch job config is missing `repo_id`.")
    for key in ("data_dir", "output_dir"):
        if not str(cfg.get(key) or "").strip():
            raise HfFineTuneError(f"Torch job config is missing `{key}`.")

    raw_lora = cfg.get("lora")
    lora: dict[str, Any] = raw_lora if isinstance(raw_lora, dict) else {}
    rank = int(lora.get("rank") or 16)
    iters = int(cfg.get("iters") or 200)
    lr = float(cfg.get("lr") or 1e-4)
    if iters < 1 or lr <= 0 or rank < 1:
        raise HfFineTuneError("`iters`, `lr` and `lora.rank` must be positive.")
    passport = cfg.get("passport_path")
    raw_mods = cfg.get("modalities") or ["text"]
    modalities = tuple(str(m).strip().lower() for m in raw_mods if str(m).strip()) or ("text",)
    for m in modalities:
        if m not in HF_MODALITIES:
            raise HfFineTuneError(f"Unsupported modality `{m}`; choose from {', '.join(HF_MODALITIES)}.")
    is_mm = any(m != "text" for m in modalities)
    train_scope = str(cfg.get("train_scope") or ("decoder_and_projector" if is_mm else "decoder_only")).strip().lower()
    if train_scope not in HF_TRAIN_SCOPES:
        raise HfFineTuneError(f"Unsupported train_scope `{train_scope}`; choose from {', '.join(HF_TRAIN_SCOPES)}.")

    return TorchJob(
        repo_id=repo_id,
        method=method,
        data_dir=Path(str(cfg["data_dir"])),
        output_dir=Path(str(cfg["output_dir"])),
        iters=iters,
        lr=lr,
        lora_rank=rank,
        lora_alpha=int(lora.get("alpha") or rank * 2),
        lora_dropout=float(lora.get("dropout") or 0.0),
        bf16=bool(cfg.get("bf16", True)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        model_path=(str(cfg["model_path"]).strip() or None) if cfg.get("model_path") else None,
        passport_path=Path(str(passport)) if passport else cfg_path.parent / "passport.json",
        batch_size=max(1, int(cfg.get("batch_size") or 4)),
        grad_accum=max(1, int(cfg.get("grad_accum") or 1)),
        max_seq_length=max(8, int(cfg.get("max_seq_length") or 2048)),
        warmup=max(0, int(cfg.get("warmup") or 0)),
        max_grad_norm=float(cfg.get("max_grad_norm") or 1.0),
        weight_decay=float(cfg.get("weight_decay") or 0.0),
        seed=int(cfg.get("seed") or 0),
        steps_per_report=max(1, int(cfg.get("steps_per_report") or 10)),
        val_batches=max(1, int(cfg.get("val_batches") or 25)),
        device=(str(cfg["device"]).strip() or None) if cfg.get("device") else None,
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        modalities=modalities,
        train_scope=train_scope,
        max_image_pixels=int(cfg["max_image_pixels"]) if cfg.get("max_image_pixels") else None,
        audio_sample_rate=int(cfg["audio_sample_rate"]) if cfg.get("audio_sample_rate") else None,
    )


def _mean_loss(
    model: Any,
    examples: list,
    *,
    batch_size: int,
    max_batches: int,
    collate_fn: Any,
    autocast,
) -> float | None:
    import torch

    if not examples:
        return None
    was_training = model.training
    model.eval()
    total = 0.0
    tokens = 0
    with torch.no_grad():
        for b, start in enumerate(range(0, len(examples), batch_size)):
            if b >= max_batches:
                break
            batch = collate_fn(examples[start : start + batch_size])
            n = int((batch["labels"][:, 1:] != -100).sum())
            if n == 0:
                continue
            with autocast():
                loss = model(**batch).loss
            total += float(loss) * n
            tokens += n
    model.train(was_training)
    return (total / tokens) if tokens else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_passport(job: TorchJob, result: dict[str, Any]) -> Path:
    """Add the run's result and the output files' sha256 to the Fine-Tune Passport the planner wrote."""
    path = job.passport_path or (job.output_dir.parent / "passport.json")
    passport: dict[str, Any] = {}
    if path.is_file():
        try:
            passport = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            passport = {}
    if not passport:
        passport = {
            "schema": "nothingup-finetune-passport-v1",
            "created_at": datetime.now(UTC).isoformat(),
            "run_name": f"{job.repo_id.split('/')[-1]}-{job.method}",
            "backend": "torch",
            "base": {"source": "huggingface", "repo_id": job.repo_id, "pretraining_corpus_audited": False},
            "fitout": {"method": job.method, "iters": job.iters, "lr": job.lr},
        }
    files = []
    for f in sorted(p for p in job.output_dir.rglob("*") if p.is_file()):
        files.append({"path": str(f.relative_to(job.output_dir)), "bytes": f.stat().st_size, "sha256": _sha256_file(f)})
    artifacts = dict(passport.get("artifacts") or {})
    artifacts["adapter_dir"] = str(job.output_dir)
    artifacts["kind"] = "peft_lora_adapter" if job.method == "lora" else "full_weights"
    artifacts["files"] = files
    passport["artifacts"] = artifacts
    passport["result"] = result
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(passport, indent=2) + "\n", encoding="utf-8")
    return path


def execute_torch_job(cfg_path: Path, *, log=print) -> dict[str, Any]:
    """Train the job in `cfg_path` (LoRA via PEFT, or full SFT), save the adapter or weights, update the Passport."""
    import contextlib

    job = read_torch_job(cfg_path)
    try:
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - the box syncs the `hf` group
        raise HfFineTuneError(f"The torch executor needs torch and transformers (`uv sync --group hf`): {exc}") from exc

    t0 = time.monotonic()
    device = torch.device(job.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        log(f"[finetune_hf] no CUDA device; training on {device} (fine for a smoke test, slow for a real run)")
    use_bf16 = bool(job.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32

    def autocast():
        if use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    torch.manual_seed(job.seed)
    rng = random.Random(job.seed)

    source = job.model_path or job.repo_id
    log(
        f"[finetune_hf] loading {source} ({job.method}, scope={job.train_scope}, "
        f"modalities={','.join(job.modalities)}, dtype {str(load_dtype).removeprefix('torch.')}, {device})"
    )

    train_rows = _read_jsonl_rows(job.data_dir / "train.jsonl")
    valid_rows = _read_jsonl_rows(job.data_dir / "valid.jsonl")
    use_multimodal_data = _has_media_rows(train_rows) or _has_media_rows(valid_rows)

    processor: Any = None
    if use_multimodal_data or any(m != "text" for m in job.modalities):
        try:
            processor = transformers.AutoProcessor.from_pretrained(source, trust_remote_code=job.trust_remote_code)
        except Exception as exc:  # noqa: BLE001
            if use_multimodal_data:
                raise HfFineTuneError(f"Multimodal dataset requires AutoProcessor for `{source}`: {exc}") from exc
            processor = None

    tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None
    if tokenizer is None:
        tokenizer = transformers.AutoTokenizer.from_pretrained(source, trust_remote_code=job.trust_remote_code)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    if use_multimodal_data:
        train: list[Any] = train_rows
        valid: list[Any] = valid_rows
        collate_fn = lambda chunk: _collate_multimodal(  # noqa: E731
            chunk,
            processor,
            job.data_dir,
            job.max_seq_length,
            device,
            max_image_pixels=job.max_image_pixels,
            audio_sample_rate=job.audio_sample_rate,
        )
    else:
        train = [e for e in (_encode_row(tokenizer, r, job.max_seq_length) for r in train_rows) if e is not None]
        valid = [e for e in (_encode_row(tokenizer, r, job.max_seq_length) for r in valid_rows) if e is not None]
        collate_fn = lambda chunk: _collate(chunk, pad_id, device)  # noqa: E731

    if not train:
        raise HfFineTuneError(f"No trainable examples in {job.data_dir / 'train.jsonl'}.")

    model, info = load_text_decoder_model(source, dtype=load_dtype, trust_remote_code=job.trust_remote_code)
    freeze = apply_train_scope(model, job.train_scope)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    if job.gradient_checkpointing and getattr(model, "supports_gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_targets: list[str] = []
    peft_version = None
    if job.method == "lora":
        try:
            import peft
        except ImportError as exc:
            raise HfFineTuneError(f"LoRA needs peft (`uv sync --group hf`): {exc}") from exc
        peft_version = peft.__version__
        lora_targets = lora_target_modules(model, freeze["decoder_prefix"], train_scope=job.train_scope)
        if not lora_targets:
            raise HfFineTuneError(f"Found no linear layers in `{job.repo_id}` for train_scope `{job.train_scope}`.")
        lcfg = peft.LoraConfig(
            r=job.lora_rank,
            lora_alpha=job.lora_alpha,
            lora_dropout=job.lora_dropout,
            target_modules=lora_targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = peft.get_peft_model(model, lcfg)
        model.peft_config["default"].base_model_name_or_path = job.repo_id
        if job.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(params, lr=job.lr, weight_decay=job.weight_decay)

    def lr_at(step: int) -> float:
        return job.lr * min(1.0, step / job.warmup) if job.warmup else job.lr

    valid_before = _mean_loss(model, valid, batch_size=job.batch_size, max_batches=job.val_batches, collate_fn=collate_fn, autocast=autocast)
    log(f"[finetune_hf] {len(train)} train / {len(valid)} valid examples; {n_trainable:,} of {n_total:,} params train; valid loss {valid_before}")

    stream = _batch_stream(train, job.batch_size, rng)
    trained_tokens = 0
    losses: list[float] = []
    log_path = job.output_dir.parent / "torch_train_log.jsonl"
    job.output_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        for step in range(1, job.iters + 1):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(job.grad_accum):
                batch = collate_fn(next(stream))
                trained_tokens += int((batch["labels"][:, 1:] != -100).sum())
                with autocast():
                    loss = model(**batch).loss / job.grad_accum
                if not torch.isfinite(loss):
                    raise HfFineTuneError(f"Loss went non-finite at step {step}; lower `lr` or check the data.")
                loss.backward()
                step_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, job.max_grad_norm)
            opt.step()
            losses.append(step_loss)
            if step % job.steps_per_report == 0 or step == job.iters:
                window = losses[-job.steps_per_report :]
                rec = {"step": step, "train_loss": sum(window) / len(window), "lr": lr_at(step), "tokens": trained_tokens}
                log_fh.write(json.dumps(rec) + "\n")
                log(f"[finetune_hf] step {step}/{job.iters} loss {rec['train_loss']:.4f} tokens {trained_tokens:,}")

    valid_after = _mean_loss(model, valid, batch_size=job.batch_size, max_batches=job.val_batches, collate_fn=collate_fn, autocast=autocast)

    if job.gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True
    model.save_pretrained(str(job.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(job.output_dir))
    processor_saved = False
    if info["multimodal"] or processor is not None:
        # Ship the processor alongside both LoRA adapters and full weights so serving handles images/audio cleanly.
        try:
            proc_to_save = processor or transformers.AutoProcessor.from_pretrained(source, trust_remote_code=job.trust_remote_code)
            proc_to_save.save_pretrained(str(job.output_dir))
            processor_saved = True
        except Exception as exc:  # noqa: BLE001 - optional: needs image/audio libraries the box may lack
            log(f"[finetune_hf] processor not saved ({type(exc).__name__}); weights are complete")

    tail = losses[-job.steps_per_report :]
    trained_part_desc = (
        "all towers (encoders + projector + decoder)"
        if job.train_scope == "all_towers"
        else f"text decoder `{freeze['decoder_prefix']}` + multimodal projector + LM head"
        if job.train_scope == "decoder_and_projector" and freeze["decoder_prefix"]
        else f"text decoder `{freeze['decoder_prefix']}` + LM head"
        if freeze["decoder_prefix"]
        else "whole model"
    )
    result = {
        "ok": True,
        "finished_at": datetime.now(UTC).isoformat(),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "device": str(device),
        "dtype": "bfloat16" if use_bf16 else "float32",
        "model_class": info["model_class"],
        "model_type": info["model_type"],
        "multimodal": info["multimodal"],
        "modalities": list(job.modalities),
        "train_scope": job.train_scope,
        "trained_part": trained_part_desc,
        "projector_params": freeze.get("projector_params", 0),
        "frozen_params": freeze["frozen_params"] if job.method == "full_sft" else n_total - n_trainable,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "lora_targets": len(lora_targets) if job.method == "lora" else None,
        "steps": job.iters,
        "batch_size": job.batch_size,
        "grad_accum": job.grad_accum,
        "train_examples": len(train),
        "valid_examples": len(valid),
        "trained_tokens": trained_tokens,
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": (sum(tail) / len(tail)) if tail else None,
        "valid_loss_before": valid_before,
        "valid_loss_after": valid_after,
        "processor_saved": processor_saved,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft_version},
        "train_log": str(log_path),
    }
    passport_path = _write_passport(job, result)
    log(f"[finetune_hf] saved to {job.output_dir}; passport {passport_path}")
    return {**result, "output_dir": str(job.output_dir), "passport_path": str(passport_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nothingup.kernel.finetune_hf",
        description="Run a Hugging Face fine-tune job that build_hf_finetune_plan(backend='torch') wrote.",
    )
    parser.add_argument("--execute-torch-job", metavar="CFG", type=Path, required=True, help="path to torch_hf_job.json")
    args = parser.parse_args(argv)
    try:
        res = execute_torch_job(args.execute_torch_job, log=lambda m: print(m, file=sys.stderr, flush=True))
    except HfFineTuneError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
