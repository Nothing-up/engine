"""Check a hire's first checkpoint before trusting its weights (18 December 2026)."""

from __future__ import annotations

import shutil
from pathlib import Path

from nothingup.kernel.spec import MUON_NAMES


class BadCheckpoint(ValueError):
    pass


def _metadata(path: Path) -> dict[str, str]:
    from safetensors import safe_open

    out: dict[str, str] = {}
    with safe_open(str(path), framework="np") as f:  # header only: no torch needed
        for key in f.keys():
            out[key] = str(f.get_slice(key).get_dtype())
    return out


def checkpoint_problems(path: str | Path, spec: dict) -> list[str]:
    """Missing Muon buffers or wrong dtypes in the checkpoint a trainer just wrote."""
    d = Path(path)
    out: list[str] = []
    model_f = d / "model.safetensors"
    opt_f = d / "optimizer.safetensors"
    if not model_f.is_file():
        return [f"checkpoint {d} has no model.safetensors"]
    if not opt_f.is_file():
        return [f"checkpoint {d} has no optimizer.safetensors"]
    try:
        model = _metadata(model_f)
        optim = _metadata(opt_f)
    except Exception as e:  # noqa: BLE001
        return [f"checkpoint {d} cannot be read: {e}"]

    low = ("BF16", "F16", "F8_E4M3", "F8_E5M2")  # whole-number state buffers are not weights: left alone
    bad_model = sorted(k for k, dt in model.items() if dt in low or dt == "F64")
    if bad_model:
        out.append(f"checkpoint master weights are not float32: {', '.join(bad_model[:6])}")

    muon_keys = [k for k in optim if k.startswith("muon:")]
    muon_values = [k for k in muon_keys if k.endswith(".v")]
    wants_muon = (spec.get("optim") or {}).get("name") in MUON_NAMES
    if wants_muon:
        if not muon_values:
            out.append("checkpoint has no Muon buffers although the spec names a Muon optimiser")
        if "muon:step" not in optim:
            out.append("checkpoint has no muon:step buffer")
    elif muon_keys:
        out.append("checkpoint carries Muon buffers although the spec names AdamW only")

    bad_opt = sorted(k for k, dt in optim.items() if dt in low or dt == "F64")
    if bad_opt:
        out.append(f"checkpoint optimizer buffers have the wrong dtype: {', '.join(bad_opt[:6])}")
    return out


def reject(path: str | Path) -> Path | None:
    """Set a bad checkpoint aside, so no resume or upload takes it for a good one."""
    d = Path(path)
    if not d.is_dir():
        return None
    aside = d.with_name(d.name + ".rejected")
    shutil.rmtree(aside, ignore_errors=True)
    d.rename(aside)
    return aside


def verify_checkpoint(path: str | Path, spec: dict) -> None:
    problems = checkpoint_problems(path, spec)
    if problems:
        raise BadCheckpoint("; ".join(problems))
