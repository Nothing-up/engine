"""What the trainer actually built, before step 1 (18 December 2026).

The receipt is taken from live model/optimizer/data objects, not by copying the spec.  It is
written at start and again after every resume; the coordinator repeats the comparison with the
launch row once it is home.  A mismatch stops the voyage before training.

The box also checks the copy of the spec it was given: the coordinator ships `<spec>.sha256`
beside it, and the file must still have that fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from nothingup.kernel.spec import canonical


class ReceiptMismatch(ValueError):
    """What the trainer built does not match the recipe it was hired to run."""


class ShippedCopyMismatch(ValueError):
    """The spec file on this box is not the one the coordinator sent."""


def fingerprint_file(spec_path: str | Path) -> Path:
    return Path(str(spec_path) + ".sha256")


def write_file_fingerprint(spec_path: str | Path) -> Path:
    """Beside a spec that is about to travel: the fingerprint of its bytes."""
    side = fingerprint_file(spec_path)
    side.write_text(hashlib.sha256(Path(spec_path).read_bytes()).hexdigest() + "\n", encoding="utf-8")
    return side


def verify_shipped_copy(spec_path: str | Path) -> None:
    """Refuse a spec whose bytes differ from the fingerprint sent with it. No fingerprint, nothing to check."""
    side = fingerprint_file(spec_path)
    if not side.is_file():
        return
    want = side.read_text(encoding="utf-8").strip()
    got = hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()
    if got != want:
        raise ShippedCopyMismatch(
            f"{spec_path} has fingerprint {got[:16]}, the coordinator sent {want[:16]}: the copy was changed"
        )


def spec_fingerprint(spec: dict) -> str:
    return hashlib.sha256(canonical(spec).encode("utf-8")).hexdigest()


def receipt_fingerprint(receipt: dict) -> str:
    body = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _dtype_name(value: Any) -> str:
    return str(value).replace("torch.", "").replace("mlx.core.", "")


def _numel(value: Any) -> int:
    if hasattr(value, "numel"):
        return int(value.numel())
    shape = getattr(value, "shape", ())
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def _parameters(model: Any) -> dict[str, Any]:
    fn = getattr(model, "named_parameters", None)
    if fn is None:
        return {}
    try:
        return dict(fn())
    except Exception:  # noqa: BLE001 - a snapshot cannot fail the voyage
        return {}


def _shape(value: Any) -> list[int]:
    return [int(x) for x in getattr(value, "shape", ())]


def _optimizer_inventory(
    model: Any,
    master: dict | None,
    opt: Any,
    muon: Any,
    muon_keys: set[str] | None,
    zero1_opt: Any = None,
) -> dict:
    params = _parameters(model)
    muon_keys = set(muon_keys or ())
    muon_params = [params[k] for k in params if k in muon_keys]
    adamw_keys = [k for k in params if k not in muon_keys]

    muon_entry = None
    if muon is not None:
        muon_entry = {
            "class": type(muon).__name__,
            "tensors": len(muon_params),
            "parameters": sum(_numel(p) for p in muon_params),
        }
    adamw_entry = {
        "class": type(opt).__name__,
        "tensors": len(adamw_keys),
        "parameters": sum(_numel(params[k]) for k in adamw_keys),
    }
    out = {
        "adamw": adamw_entry,
        "muon": muon_entry,
        "muon_tensors": len(muon_params),
        "muon_parameters": sum(_numel(p) for p in muon_params),
        "master_tensors": len(master or {}),
        "master_parameters": sum(_numel(v) for v in (master or {}).values()),
    }
    if zero1_opt is not None:
        out["zero1"] = {
            "class": type(zero1_opt).__name__,
            "tensors": len(getattr(zero1_opt, "all_keys", []) or []),
            "parameters": sum(_numel(params[k]) for k in getattr(zero1_opt, "all_keys", []) or [] if k in params),
        }
    return out


def _layer_summary(model: Any) -> list[dict]:
    layers = getattr(model, "layers", None) or []
    out: list[dict] = []
    for i, block in enumerate(layers):
        attn = getattr(block, "attn", None)
        delta = getattr(block, "delta", None)
        ssm = getattr(block, "ssm", None)
        ffn = getattr(block, "mlp", None)
        attn_attrs = {}
        if attn is not None:
            attn_attrs = {
                "qk_norm": hasattr(attn, "q_norm") and hasattr(attn, "k_norm"),
                "attn_gate": getattr(attn, "attn_gate", None),
                "value_residual": bool(getattr(attn, "value_residual", False)),
            }
        out.append(
            {
                "index": i,
                "class": type(block).__name__,
                "kind": getattr(block, "kind", None),
                "ffn": getattr(block, "ffn_kind", type(ffn).__name__ if ffn is not None else None),
                "attention": type(attn).__name__ if attn is not None else None,
                "deltanet": type(delta).__name__ if delta is not None else None,
                "ssm": type(ssm).__name__ if ssm is not None else None,
                **attn_attrs,
            }
        )
    return out


def _switches(layers: list[dict]) -> dict:
    def _any(key: str) -> bool:
        return any(bool(x.get(key)) for x in layers)

    gates = sorted({str(x["attn_gate"]) for x in layers if x.get("attn_gate") not in (None, "none")})
    return {
        "qk_norm": _any("qk_norm"),
        "value_residual": _any("value_residual"),
        "attn_gate": gates[0] if len(gates) == 1 else (gates or None),
    }


def _fp8_state(model: Any) -> dict:
    mods = []
    for name, module in getattr(model, "named_modules", lambda: [])():
        cls = type(module)
        if "Float8" in cls.__name__ or "MXLinear" in cls.__name__:
            mods.append(name)
    return {"enabled": bool(mods), "modules": len(mods)}


def _qat_state(model: Any) -> dict | None:
    try:
        from nothingup.kernel import quant_train
    except ImportError:  # no torch here (an MLX-only or bare install): there are no torch hooks to read
        return None

    return quant_train.qat_state(model)


def _qat_problems(receipt: dict, spec: dict, phase_index: int | None) -> list[str]:
    """QAT on exactly when the recipe says, on every layer, rounded as it says."""
    got = receipt.get("qat")
    if got is None:
        return []
    o = spec.get("optim") or {}
    phases = spec.get("phases") or []
    phase = phases[phase_index] if phase_index is not None and phase_index < len(phases) else None
    want = phase["qat"] if phase is not None and "qat" in phase else o.get("qat")
    if want and phase is None and spec.get("rl") is None:  # `optim.qat.start_frac`: on from that step
        frac = float(want.get("start_frac", 0.9)) if isinstance(want, dict) else 0.9
        if receipt.get("start_step", 0) < int(receipt.get("total_steps", 0) * frac):
            want = None
    if not want:
        return ["qat: on, though the recipe has it off here"] if got.get("enabled") else []
    if not got.get("enabled"):
        return ["qat: off, though the recipe has it on here"]
    if isinstance(want, dict):
        cfg = want
    else:  # a bare `true`: a phase takes the device format, the plain spec takes int4 groups of 64
        cfg = {"scheme": "w4a16"} if phase is not None else {}
    out = []
    if cfg.get("scheme"):
        if got.get("scheme") != cfg["scheme"]:
            out.append(f"qat: scheme is {got.get('scheme')!r}, spec says {cfg['scheme']!r}")
    else:
        for key, default in (("bits", 4), ("group_size", 64)):
            if got.get(key) != int(cfg.get(key, default)):
                out.append(f"qat: {key} is {got.get(key)!r}, spec says {cfg.get(key, default)!r}")
        if got.get("missing"):
            out.append(f"qat: layers not rounded: {', '.join(got['missing'])}")
    if bool(got.get("embeddings")) != bool(cfg.get("embeddings")):
        out.append(f"qat: embeddings is {got.get('embeddings')!r}, spec says {bool(cfg.get('embeddings'))!r}")
    return out


def _rl_problems(receipt: dict, spec: dict) -> list[str]:
    """The updates a GRPO stage makes on each batch."""
    rl, got = spec.get("rl"), receipt.get("rl")
    if not isinstance(rl, dict) or got is None or "grpo" not in str(rl.get("mode") or "grpo"):
        return []
    want = int(rl.get("ppo_epochs") or 1)
    return [] if got.get("ppo_epochs") == want else [f"rl: ppo_epochs is {got.get('ppo_epochs')!r}, spec says {want}"]


def _data_manifest_hash(stream: Any, prep: Any) -> str | None:
    manifest = getattr(stream, "manifest", None)
    if isinstance(manifest, dict):
        for key in ("sha256", "digest", "manifest_sha256"):
            if manifest.get(key):
                return str(manifest[key])
        return hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
    corpus = getattr(prep, "corpus", None) if prep is not None else None
    if isinstance(corpus, dict) and corpus.get("digest"):
        return str(corpus["digest"])
    return None


def checkpoint_hash(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    p = Path(path)
    if p.is_dir():
        f = p / "model.safetensors"
        if not f.exists():
            files = sorted(x for x in p.iterdir() if x.is_file())
        else:
            files = [f]
    else:
        files = [p] if p.exists() else []
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(b"\0")
        with f.open("rb") as fh:
            while chunk := fh.read(8 * 1024 * 1024):
                h.update(chunk)
        h.update(b"\0")
    return {"path": str(p), "sha256": h.hexdigest(), "files": [x.name for x in files]}


def _learning_rates(lr_fn, total_steps: int, start_step: int, warmup: int, boundaries, muon_ratio) -> list[dict]:
    """The trainer's own schedule read at fixed steps (and at this voyage's first step and phase joins)."""
    last = max(0, total_steps - 1)
    points = {0, warmup - 1, warmup, total_steps // 2, last, start_step, *boundaries}
    out = []
    for step in sorted(p for p in points if 0 <= p <= last):
        row = {"step": int(step), "lr": float(lr_fn(step))}
        if muon_ratio is not None:
            row["muon_lr"] = row["lr"] * muon_ratio
        out.append(row)
    return out


def _live_settings(optimiser: Any, names: tuple[str, ...]) -> dict:
    """The named settings as the optimiser object holds them now (tuples as lists, for JSON)."""
    out = {}
    for name in names:
        value = getattr(optimiser, name, None)
        if value is not None:
            out[name] = [float(v) for v in value] if isinstance(value, (tuple, list)) else value
    return out


def _planned_evals(spec: dict) -> dict:
    ev = spec.get("eval") or {}
    return {
        "evaluators": list(ev.get("evaluators") or []),
        "every_steps": ev.get("every_steps"),
        "sets": list(ev.get("sets") or []),
        "light": ev.get("light"),
        "milestones": spec.get("milestones"),
    }


def build_receipt(
    spec: dict,
    *,
    model: Any,
    master: dict | None,
    opt: Any,
    muon: Any,
    muon_keys: set[str] | None,
    stream: Any,
    lr_fn: Any,
    total_steps: int,
    prep: Any = None,
    start_step: int = 0,
    mtp_weight: float = 0.0,
    z_loss: float = 0.0,
    parent_checkpoint: str | Path | None = None,
    parent_use_ema: bool | None = None,
    resumed_from: str | Path | None = None,
    phase_index: int | None = None,
    boundaries: Any = (),
    zero1_opt: Any = None,
    stream_steps: int | None = None,
    tokens_per_step: int | None = None,
    rl: dict | None = None,
) -> dict:
    """Snapshot what is live now.  `spec` contributes the fingerprint, the warmup, the seed and the planned evals."""
    params = _parameters(model)
    layers = _layer_summary(model)
    o = spec.get("optim") or {}
    optimizers = _optimizer_inventory(model, master, opt, muon, muon_keys, zero1_opt)
    optimizers["adamw"].update(_live_settings(opt, ("learning_rate", "betas", "weight_decay")))
    muon_ratio = None
    if muon is not None:
        live = _live_settings(muon, ("learning_rate", "momentum", "weight_decay", "decoupled_wd", "rms_match"))
        optimizers["muon"].update(live)
        if live.get("learning_rate") is not None and o.get("lr"):
            # both rates move together with the schedule, so their ratio is the same whenever it is read
            muon_ratio = float(live["learning_rate"]) / float(optimizers["adamw"].get("learning_rate") or o["lr"])
    warmup = int(o.get("warmup_steps") or 0)
    return {
        "version": 2,
        "rl": rl,
        "spec_fingerprint": spec_fingerprint(spec),
        "start_step": int(start_step),
        "total_steps": int(total_steps),
        "stream_steps": int(stream_steps or total_steps),
        "tokens_per_step": tokens_per_step,
        "phase_index": phase_index,
        "optimizers": optimizers,
        "parameter_dtypes": sorted({_dtype_name(p.dtype) for p in params.values()}),
        "master_dtypes": sorted({_dtype_name(v.dtype) for v in (master or {}).values()}),
        "fp8": _fp8_state(model),
        "qat": _qat_state(model),
        "layers": layers,
        "switches": _switches(layers),
        "z_loss": float(z_loss),
        "mtp_weight": float(mtp_weight),
        "learning_rates": _learning_rates(lr_fn, int(total_steps), int(start_step), warmup, boundaries, muon_ratio),
        "warmup_steps": warmup,
        "seed": int(spec.get("seed", 0)),
        "data_manifest_sha256": _data_manifest_hash(stream, prep),
        "planned_evals": _planned_evals(spec),
        "parent_checkpoint": checkpoint_hash(parent_checkpoint),
        "parent_use_ema": parent_use_ema,
        "resumed_from": checkpoint_hash(resumed_from),
    }


def expected_from_spec(spec: dict, phase_index: int | None = None) -> dict:
    """What the recipe itself pins, for the phase the voyage is in."""
    from nothingup.kernel.spec import MUON_NAMES

    o = spec.get("optim") or {}
    m = spec.get("model") or {}
    phases = spec.get("phases") or []
    phase = phases[phase_index] if phase_index is not None and phase_index < len(phases) else {}
    name = o.get("name") or "adamw"
    fp8 = phase["fp8"] if "fp8" in phase else o.get("fp8")
    mtp = 0.0
    if int(m.get("mtp") or 0) > 0:
        own = phase.get("mtp_weight")
        mtp = float(own if own is not None else o.get("mtp_weight", 0.3))
    return {
        "optimizer": name,
        "muon_required": name in MUON_NAMES,
        "muon": dict(o.get("muon") or {}),
        "betas": [float(b) for b in o["betas"]] if o.get("betas") else None,
        "parameter_dtype": "bfloat16" if (o.get("precision") or "bf16") == "bf16" else "float32",
        "fp8": None if fp8 == "auto" else bool(fp8),  # "auto" takes FP8 where the card can and not otherwise
        "qk_norm": bool(m.get("qk_norm", False)),
        "attn_gate": m.get("attn_gate") if m.get("attn_gate") not in (None, "none") else None,
        "value_residual": bool(m.get("value_residual", False)),
        "z_loss": float(o.get("z_loss") or 0.0),
        "mtp_weight": mtp,
        "warmup_steps": int(o.get("warmup_steps") or 0),
        "seed": int(spec.get("seed", 0)),
    }


def compare_receipt(receipt: dict, spec: dict, *, check_fingerprint: bool = True) -> list[str]:
    """Differences between what was built and what the recipe says it must be.

    `check_fingerprint=False` is for home, where the launch row is compared with a receipt taken from
    the box's copy of it (machine settings and added evaluators make the bytes differ)."""
    exp = expected_from_spec(spec, receipt.get("phase_index"))
    out: list[str] = []
    if check_fingerprint and receipt.get("spec_fingerprint") != spec_fingerprint(spec):
        out.append("fingerprint: receipt was taken from a different copy of the spec")

    opts = receipt.get("optimizers") or {}
    adamw = opts.get("adamw") or {}
    muon = opts.get("muon")
    muon_tensors = int(opts.get("muon_tensors") or 0)
    if exp["muon_required"]:
        if muon is None or not muon.get("class") or muon_tensors <= 0:
            out.append(
                f"optimizer: spec names {exp['optimizer']!r} but the live trainer built no Muon tensors "
                f"(AdamW owns {adamw.get('tensors', 0)})"
            )
        else:
            for key, live_key in (("lr", "learning_rate"), ("momentum", "momentum"), ("weight_decay", "weight_decay"),
                                  ("decoupled_wd", "decoupled_wd"), ("rms_match", "rms_match")):  # fmt: skip
                want = exp["muon"].get(key)
                ok = muon.get(live_key) == want or (key == "lr" and _rate_is_scheduled(muon.get(live_key), want, receipt, spec))
                if want is not None and not ok:
                    out.append(f"optimizer: Muon {key} is {muon.get(live_key)!r}, spec says {want!r}")
    elif muon is not None or muon_tensors > 0:
        out.append("optimizer: the live trainer built Muon tensors but the spec names AdamW only")
    if not adamw.get("class"):
        out.append("optimizer: no AdamW optimiser was built")
    elif exp["betas"] and adamw.get("betas") is not None and adamw["betas"] != exp["betas"]:
        out.append(f"optimizer: AdamW betas are {adamw.get('betas')}, spec says {exp['betas']}")

    dtypes = list(receipt.get("parameter_dtypes") or [])
    if exp["parameter_dtype"] not in dtypes:
        out.append(f"parameter dtype: spec asks for {exp['parameter_dtype']} but the live parameters are {dtypes}")
    master_dtypes = list(receipt.get("master_dtypes") or [])
    if master_dtypes and master_dtypes != ["float32"]:
        out.append(f"master-weight dtype: expected float32 only, got {master_dtypes}")
    if exp["fp8"] is not None and bool((receipt.get("fp8") or {}).get("enabled")) != exp["fp8"]:
        out.append(f"fp8: spec asks for {exp['fp8']} but the live modules are {receipt.get('fp8') or {}}")
    sw = receipt.get("switches") or {}
    for key in ("qk_norm", "attn_gate", "value_residual"):
        if sw.get(key) != exp[key]:
            out.append(f"model switch: {key} is {sw.get(key)!r}, spec says {exp[key]!r}")
    rl = spec.get("rl") is not None  # its own loop: no MTP, z-loss, warm-up or step schedule to compare
    for key in ("seed",) if rl else ("z_loss", "mtp_weight", "warmup_steps", "seed"):
        if receipt.get(key) != exp[key]:
            out.append(f"{key}: live receipt has {receipt.get(key)!r}, spec says {exp[key]!r}")
    for key, live_key in (("lr", "learning_rate"), ("weight_decay", "weight_decay")):
        want, got = (spec.get("optim") or {}).get(key), adamw.get(live_key)
        if want is not None and got is not None and float(got) != float(want):
            if key == "lr" and not rl and _rate_is_scheduled(got, want, receipt, spec):
                continue
            out.append(f"optimizer: AdamW {key} is {got!r}, spec says {want!r}")
    out += _layer_problems(receipt, spec)
    out += [] if rl else _rate_problems(receipt, spec)
    out += _qat_problems(receipt, spec, receipt.get("phase_index"))
    out += _rl_problems(receipt, spec)
    out += _eval_problems(receipt, spec)
    if spec.get("seeded_from") and not receipt.get("parent_checkpoint") and not (rl and receipt.get("resumed_from")):
        out.append("parent checkpoint: the stage starts from one, but none was loaded")
    if spec.get("seeded_from") and receipt.get("parent_checkpoint"):
        want_ema = bool((spec.get("seeded_from") or {}).get("use_ema"))
        got_ema = receipt.get("parent_use_ema")
        # When the spec asks for the EMA weights, a receipt that is silent about it has not proved the handoff:
        # only `want_ema is False` may keep the old receipt with no parent_use_ema (backwards compatibility).
        if want_ema:
            if got_ema is not True:
                out.append(f"parent weights: use_ema is {got_ema!r}, spec says {want_ema!s}")
        elif got_ema is not None and bool(got_ema) != want_ema:
            out.append(f"parent weights: use_ema is {bool(got_ema)!s}, spec says {want_ema!s}")
    return out


def _layer_problems(receipt: dict, spec: dict) -> list[str]:
    """The count of layers, and each one's kind where the spec lays them out."""
    from nothingup.kernel.models.components import MIXER_NAMES

    m = spec.get("model") or {}
    built = receipt.get("layers") or []
    out = []
    if m.get("layers") and not m.get("loop") and len(built) != int(m["layers"]):
        out.append(f"layers: {len(built)} built, spec says {m['layers']}")
    layout = m.get("layout")
    if isinstance(layout, list) and layout and all(isinstance(e, dict) for e in layout):
        want = [MIXER_NAMES.get(e.get("mixer", "attention")) for e in layout]
        got = [layer.get("kind") for layer in built]
        if len(want) == len(got):
            wrong = [f"layer {i} is {g}, spec says {w}" for i, (w, g) in enumerate(zip(want, got, strict=True)) if w and w != g]
            out += wrong[:4]
        else:
            out.append(f"layers: {len(got)} built, the layout names {len(want)}")
    return out


def _rate_is_scheduled(got: Any, base: Any, receipt: dict, spec: dict) -> bool:
    """Whether a live rate that is not the recipe's starting one is where the recipe's schedule had moved it.

    The trainer sets the rate before every step, so a receipt written at a phase change (or after a resume) reads
    the step before's. 19 December: that was compared with `optim.lr` and stopped two voyages at their cooldown."""
    from nothingup.kernel import curriculum, train_common

    o, at = spec.get("optim") or {}, int(receipt.get("start_step") or 0)
    if got is None or base is None or not o.get("lr") or at <= 0 or "total_steps" not in receipt:
        return False
    try:
        ctrl = None
        if spec.get("phases"):
            ctrl = curriculum.CurriculumController.from_spec(
                spec, total_steps=receipt["stream_steps"], tokens_per_step=receipt.get("tokens_per_step")
            )
        scale = float(base) / float(o["lr"])
        return any(
            math.isclose(
                float(got), scale * float(train_common.scheduled_lr(o, ctrl, step, receipt["total_steps"])),
                rel_tol=1e-6, abs_tol=1e-12,
            )
            for step in (at - 1, at)
        )  # fmt: skip
    except Exception:  # noqa: BLE001 - a schedule that cannot be worked out confirms nothing
        return False


def _rate_problems(receipt: dict, spec: dict) -> list[str]:
    """The rates the trainer reported against the schedule worked out again from the spec."""
    rows = receipt.get("learning_rates") or []
    if not rows or "total_steps" not in receipt:
        return []
    from nothingup.kernel import curriculum, train_common

    o = spec.get("optim") or {}
    try:
        ctrl = None
        if spec.get("phases"):
            ctrl = curriculum.CurriculumController.from_spec(
                spec, total_steps=receipt["stream_steps"], tokens_per_step=receipt.get("tokens_per_step")
            )
        for row in rows:
            want = float(train_common.scheduled_lr(o, ctrl, row["step"], receipt["total_steps"]))
            if not math.isclose(float(row["lr"]), want, rel_tol=1e-9, abs_tol=1e-12):
                return [f"learning rate: {row['lr']:.6g} at step {row['step']}, the spec's schedule gives {want:.6g}"]
    except Exception as e:  # noqa: BLE001 - a schedule that cannot be worked out again confirms nothing
        return [f"learning rate: the spec's schedule could not be worked out ({e.__class__.__name__}: {e})"]
    return []


def _eval_problems(receipt: dict, spec: dict) -> list[str]:
    """Every planned reading is planned on the box. It may plan more (the ladder adds evaluators)."""
    want, got = _planned_evals(spec), receipt.get("planned_evals") or {}
    out = []
    for key in ("evaluators", "sets"):
        gone = [x for x in want[key] if x not in (got.get(key) or [])]
        if gone:
            out.append(f"planned evals: {key} {', '.join(map(str, gone))} missing")
    if want["every_steps"] and got.get("every_steps") != want["every_steps"]:
        out.append(f"planned evals: every {got.get('every_steps')} steps, spec says {want['every_steps']}")
    return out


def verify_or_raise(receipt: dict, spec: dict) -> None:
    problems = compare_receipt(receipt, spec)
    if problems:
        raise ReceiptMismatch("trainer receipt does not match the launch spec: " + "; ".join(problems))


def record_receipt(rec: Any, run_id: str, step: int, receipt: dict) -> str:
    """Persist the receipt as a ledger artifact; return its fingerprint."""
    finger = receipt_fingerprint(receipt)
    rec.artifact(run_id, int(step), "receipt", "", finger, json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    return finger


def stored_receipt(run_id: str, rec: Any = None) -> dict | None:
    """The newest receipt the ledger holds for a run (Postgres at home, SQLite aboard a box)."""
    if rec is None:
        from nothingup.kernel.train_common import reader

        rec = reader()
    text = rec.latest_artifact_text(run_id, "receipt")
    if not text:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def verify_stored_receipt(run_id: str, spec: dict, rec: Any = None) -> list[str]:
    """The coordinator's repeat of the comparison against the receipt in its ledger. A resume the box let
    through as an old run (`legacy_mismatches`) is not judged again."""
    stored = stored_receipt(run_id, rec)
    if stored is None:
        return [f"run {run_id[:12]} has no trainer receipt"]
    if stored.get("legacy_mismatches"):
        return []
    return compare_receipt(stored, spec, check_fingerprint=False)
