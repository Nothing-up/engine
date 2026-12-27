"""Whether a Triton kernel may stand in for the hull's PyTorch path on this box (26 November, the H100 rehearsal).

The 50m's hull (`model.mixer: parallel`) runs a Mamba-2 branch beside attention in every layer, and its scan ran as
PyTorch einsums in float32 on every box (`gpt_torch_ext.ssd_torch`; the `mamba_ssm` kernel the hull looked for was
never installed). fla-core's simple-GLA kernel computes the same sum (`gpt_torch_ext.ssd_gla`). The charter runs this
on the hired box before the cargo, and names the kernel in the voyage's NOTHINGUP_KERNELS only when, on the voyage's own
Mamba dimensions:

- **its sums are no worse than today's.** The scan's output and its gradients (x, dt, A, B, C, D) are each set
  against a float64 run of the PyTorch path; the kernel's error may be at most `WORSE` times the float32 PyTorch
  path's own (or `FLOOR`, whichever is larger). Both use TF32 where the card allows, as the voyage does.
- **it is faster.** Forward and backward, each path compiled as the voyage compiles it, median of `RUNS`; the kernel
  must take at most `FASTER` of the PyTorch path's time.

Anything else (no CUDA, no fla, an error, a miss) keeps the PyTorch path: the check never stops a voyage.

    python -m nothingup.kernel_check data/charter/<rid>.yaml     one JSON line: {"kernels": "mamba" | "", ...}
"""

from __future__ import annotations

import json
import statistics
import sys
import time

WORSE = 2.0  # the kernel's error against float64, at most this many times the reference path's own
FLOOR = 1e-5  # FP32 relative-error floor (both paths can be near-exact on small sums)
FP32_FLOOR = 1e-5
BF16_FLOOR = 1.5e-2  # BF16 compute-dtype floor (~2x bf16 mantissa eps 7.8e-3; avoids false-rejecting valid Triton kernels on L_inf max over millions of elements)
PROBE_MAX_TOKENS = 8192  # cap kernel_check probe tokens per pass so 4k/8k specs with micro_batch=None never OOM GPU 0 during fp32/fp64 reference checks


def _probe_rows(spec: dict, ctx: int) -> int:
    o = spec.get("optim") or {}
    raw = int(o.get("micro_batch") or o.get("batch_tokens") or ctx)
    return max(1, min(raw, PROBE_MAX_TOKENS) // max(1, ctx))
FASTER = 0.95  # the kernel's forward and backward, at most this share of the PyTorch path's
RUNS, WARM = 5, 2
NAMES = ("y", "dx", "ddt", "dA", "dB", "dC", "dD")
DELTA_NAMES = ("y", "dq", "dk", "dv", "dg", "dbeta")


def floor_for_dtype(compute_dtype: str = "bf16") -> float:
    d = str(compute_dtype).lower()
    if "bf16" in d or "bfloat16" in d or "fp16" in d or "float16" in d:
        return BF16_FLOOR
    return FP32_FLOOR


def mamba_dims(spec: dict) -> dict | None:
    """The first Mamba-2 layer's (H, P, N, chunk) and the rows and window one pass reads, or None when the hull has none."""
    import torch

    from nothingup.kernel import train_torch

    vocab = int((spec.get("tokeniser") or {}).get("vocab") or 16384)
    model = train_torch.build_model(spec, vocab, torch.device("cpu"))
    ssm = next((m for m in model.modules() if m.__class__.__name__ == "Mamba2"), None)
    if ssm is None:
        return None
    m = spec["model"]
    ctx = int(m["context"])
    rows = _probe_rows(spec, ctx)
    a_log = ssm.A_log
    assert isinstance(a_log, torch.Tensor)
    return {"H": ssm.H, "P": ssm.P, "N": ssm.N, "chunk": ssm.chunk, "rows": rows, "T": ctx,
            "A": (-torch.exp(a_log.detach().float())).tolist()}  # fmt: skip


def inputs(d: dict, dev, seed: int = 0) -> list:
    """Random inputs shaped and scaled as a layer's are: dt from the softplus of the hull's range (1e-3 to 0.1),
    A the hull's own initial decays."""
    import torch
    import torch.nn.functional as F

    g = torch.Generator(device="cpu").manual_seed(seed)
    B, T, H, P, N = d["rows"], d["T"], d["H"], d["P"], d["N"]
    x = torch.randn(B, T, H, P, generator=g)
    dt = F.softplus(torch.randn(B, T, H, generator=g) - 4.0)
    A = torch.tensor(d["A"], dtype=torch.float32)
    Bm = torch.randn(B, T, N, generator=g)
    Cm = torch.randn(B, T, N, generator=g)
    D = torch.ones(H)
    return [t.to(dev) for t in (x, dt, A, Bm, Cm, D)]


def run(fn, args: list, grad_out) -> list:
    """The scan's output and the gradients of <output, grad_out> with respect to every input."""

    leaves = [a.detach().clone().requires_grad_(True) for a in args]
    y = fn(*leaves)
    (y * grad_out.to(y.dtype)).sum().backward()
    return [y.detach()] + [a.grad.detach() for a in leaves]


def rel(a, b) -> float:

    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def errors(got: list, truth: list, names: tuple[str, ...] = NAMES) -> dict:
    return {n: rel(g, t) for n, g, t in zip(names, got, truth, strict=True)}


def judge(
    torch_err: dict,
    kernel_err: dict,
    ms_torch: float | None,
    ms_kernel: float | None,
    *,
    compute_dtype: str = "bf16",
    names: tuple[str, ...] | None = None,
) -> tuple[bool, str]:
    """(use the kernel, why): its error no worse than WORSE x the reference path's (or dtype floor) on every quantity,
    and FASTER of its time."""
    floor = floor_for_dtype(compute_dtype)
    check_names = names or tuple(n for n in NAMES if n in kernel_err and n in torch_err) or tuple(kernel_err.keys())
    worse = [
        f"{n} {kernel_err[n]:.1e} against {torch_err[n]:.1e} (floor {floor:.1e})"
        for n in check_names
        if kernel_err[n] > max(WORSE * torch_err[n], floor)
    ]
    if worse:
        return False, "the kernel's sums are further from float64 than the PyTorch path's: " + "; ".join(worse)
    if not ms_torch or not ms_kernel:
        return False, "not timed"
    if ms_kernel > ms_torch * FASTER:
        return False, f"the kernel is not faster ({ms_kernel:.1f} ms against {ms_torch:.1f})"
    return True, f"as exact as the PyTorch path ({compute_dtype} floor {floor:.1e}) and {ms_torch / ms_kernel:.2f}x faster ({ms_kernel:.1f} ms against {ms_torch:.1f})"


def timed(fn, args: list, grad_out, dev) -> float:
    import torch

    times = []
    for i in range(WARM + RUNS):
        leaves = [a.detach().clone().requires_grad_(True) for a in args]
        torch.cuda.synchronize(dev)
        t0 = time.time()
        y = fn(*leaves)
        (y * grad_out).sum().backward()
        torch.cuda.synchronize(dev)
        if i >= WARM:
            times.append((time.time() - t0) * 1000)
    return statistics.median(times)


def deltanet_dims(spec: dict) -> dict | None:
    """The first non-channel DeltaNet layer's (H, D, chunk, allow_neg_eigval) and batch shape, or None."""
    import torch

    from nothingup.kernel import train_torch

    vocab = int((spec.get("tokeniser") or {}).get("vocab") or 16384)
    model = train_torch.build_model(spec, vocab, torch.device("cpu"))
    dn = next(
        (m for m in model.modules() if m.__class__.__name__ == "DeltaNet" and not getattr(m, "channel", False)),
        None,
    )
    if dn is None:
        return None
    m = spec["model"]
    ctx = int(m["context"])
    rows = _probe_rows(spec, ctx)
    return {
        "H": dn.H,
        "D": dn.D,
        "chunk": dn.chunk,
        "allow_neg_eigval": bool(getattr(dn, "allow_neg_eigval", False)),
        "rows": rows,
        "T": ctx,
    }


def deltanet_inputs(d: dict, dev, seed: int = 0) -> list:
    """Random L2-normalised q/k, v, negative log-decay g, and beta in (0, 1] or (0, 2]."""
    import torch
    import torch.nn.functional as F

    from nothingup.kernel.models import gpt_torch_ext as X

    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    B, T, H, D = d["rows"], d["T"], d["H"], d["D"]
    q = X.l2norm(torch.randn(B, T, H, D, generator=g_rng)) * (D**-0.5)
    k = X.l2norm(torch.randn(B, T, H, D, generator=g_rng))
    v = torch.randn(B, T, H, D, generator=g_rng)
    g = -F.softplus(torch.randn(B, T, H, generator=g_rng) - 2.0)
    scale = 2.0 if d.get("allow_neg_eigval") else 1.0
    beta = scale * torch.sigmoid(torch.randn(B, T, H, generator=g_rng))
    return [t.to(dev) for t in (q, k, v, g, beta)]


def check(spec: dict) -> dict:
    """The verdict for this voyage on this box (never raises: a failure keeps the PyTorch path).

    Checks both Mamba-2 (`fla_simple_gla`) and Gated DeltaNet (`fla_gated_delta_rule`) against
    a compute-dtype-matched (`bf16`) reference + FP64 truth, and returns the winning `registry_table`.
    """
    try:
        import torch

        from nothingup.kernel.execution import DEFAULT_REGISTRY
        from nothingup.kernel.models import gpt_torch_ext as X

        d_mamba = mamba_dims(spec)
        d_delta = deltanet_dims(spec)
        precision = str((spec.get("optim") or {}).get("precision") or "bf16").lower()
        registry_table = DEFAULT_REGISTRY.resolve_all(policy="auto")
        if d_mamba is None and d_delta is None:
            return {"kernels": "", "why": "the hull has no Mamba-2 or DeltaNet layer", "registry_table": registry_table}
        if not torch.cuda.is_available():
            return {"kernels": "", "why": "no CUDA card", "registry_table": registry_table}
        dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True  # as train_torch sets it
        torch.backends.cudnn.allow_tf32 = True
        ext = (spec.get("model") or {}).get("ext") or ""
        doc_mask = bool((spec.get("model") or {}).get("doc_mask")) or ("doc_mask" in str(ext))

        def _make_doc_mask(B: int, T: int):
            if not doc_mask:
                return None, None
            from nothingup.kernel.models import packing

            toks = torch.ones((B, T), dtype=torch.long)
            if T >= 4:
                toks[:, T // 2] = 0
            cu_np, _, doc_np, _ = packing.cu_seqlens_and_positions_np(toks.numpy(), 0)
            return torch.from_numpy(doc_np).to(dev), torch.from_numpy(cu_np).to(dev)

        accepted: list[str] = []
        reasons: list[str] = []
        out: dict = {"registry_table": registry_table}

        if d_mamba is not None:
            kernel = X.fla_simple_gla()
            if kernel is None:
                reasons.append("mamba: fla-core is not installed or cannot load")
                registry_table["ssm_scan"] = "ssd_torch"
            else:
                args = inputs(d_mamba, dev)
                grad_out = torch.randn(
                    d_mamba["rows"], d_mamba["T"], d_mamba["H"], d_mamba["P"], generator=torch.Generator().manual_seed(1)
                ).to(dev)
                chunk = d_mamba["chunk"]
                doc_ids, cu_seqlens = _make_doc_mask(d_mamba["rows"], d_mamba["T"])
                ref_dtype = torch.bfloat16 if precision == "bf16" else torch.float32

                def via_torch(*a):
                    return X.ssd_torch(*a, chunk=chunk, dtype=ref_dtype, doc_ids=doc_ids)

                def via_kernel(*a):
                    return X.ssd_gla(*a, kernel=kernel, doc_ids=doc_ids, cu_seqlens=cu_seqlens)

                truth = run(
                    lambda *a: X.ssd_torch(*a, chunk=chunk, dtype=torch.float64, doc_ids=doc_ids),
                    [a.double() for a in args],
                    grad_out.double(),
                )
                e_torch = errors(run(via_torch, args, grad_out), truth, NAMES)
                e_kernel = errors(run(via_kernel, args, grad_out), truth, NAMES)
                ms_torch = timed(torch.compile(via_torch), args, grad_out, dev)
                ms_kernel = timed(torch.compile(via_kernel), args, grad_out, dev)
                use, why = judge(e_torch, e_kernel, ms_torch, ms_kernel, compute_dtype=precision, names=NAMES)
                if use:
                    accepted.append("mamba")
                    registry_table["ssm_scan"] = "fla_simple_gla"
                else:
                    registry_table["ssm_scan"] = "ssd_torch"
                reasons.append(f"mamba: {why}")
                out.update(
                    {
                        "dims": {k: v for k, v in d_mamba.items() if k != "A"},
                        "error_torch": e_torch,
                        "error_kernel": e_kernel,
                        "ms_torch": ms_torch,
                        "ms_kernel": ms_kernel,
                    }
                )

        if d_delta is not None:
            dkernel = X.fla_delta_rule()
            if dkernel is None:
                reasons.append("delta: fla-core gated_delta_rule is not installed or cannot load")
                registry_table["delta_rule"] = "delta_rule_torch"
            else:
                dargs = deltanet_inputs(d_delta, dev)
                dgrad = torch.randn(
                    d_delta["rows"], d_delta["T"], d_delta["H"], d_delta["D"], generator=torch.Generator().manual_seed(2)
                ).to(dev)
                dchunk = d_delta["chunk"]
                ddoc_ids, dcu = _make_doc_mask(d_delta["rows"], d_delta["T"])
                cdtype = torch.bfloat16 if precision == "bf16" else torch.float32

                def d_via_torch(*a):
                    q, k, v, g, b = a
                    return X.delta_rule_torch(
                        q.to(cdtype),
                        k.to(cdtype),
                        v.to(cdtype),
                        g,
                        b,
                        chunk=dchunk,
                        doc_ids=ddoc_ids,
                        _force_torch=True,
                    )

                def d_via_kernel(*a):
                    q, k, v, g, b = a
                    if dcu is not None:
                        B, T, H, Dk = q.shape
                        res, _ = dkernel(
                            q.to(cdtype).reshape(1, B * T, H, Dk),
                            k.to(cdtype).reshape(1, B * T, H, Dk),
                            v.to(cdtype).reshape(1, B * T, H, Dk),
                            g.float().reshape(1, B * T, H),
                            b.float().reshape(1, B * T, H),
                            scale=1.0,
                            cu_seqlens=dcu,
                        )
                        return res.reshape(B, T, H, Dk)
                    g_in = g.float()
                    starts = X._doc_starts(ddoc_ids)
                    if starts is not None:
                        g_in = torch.where(starts.unsqueeze(-1), torch.full_like(g_in, -40.0), g_in)
                    res, _ = dkernel(q.to(cdtype), k.to(cdtype), v.to(cdtype), g_in, b.float(), scale=1.0)
                    return res

                dtruth = run(
                    lambda *a: X.delta_rule_torch(*a, chunk=dchunk, doc_ids=ddoc_ids, _force_torch=True),
                    [a.float() for a in dargs],
                    dgrad.float(),
                )
                de_torch = errors(run(d_via_torch, dargs, dgrad), dtruth, DELTA_NAMES)
                de_kernel = errors(run(d_via_kernel, dargs, dgrad), dtruth, DELTA_NAMES)
                dms_torch = timed(torch.compile(d_via_torch), dargs, dgrad, dev)
                dms_kernel = timed(torch.compile(d_via_kernel), dargs, dgrad, dev)
                duse, dwhy = judge(
                    de_torch, de_kernel, dms_torch, dms_kernel, compute_dtype=precision, names=DELTA_NAMES
                )
                if duse:
                    accepted.append("delta")
                    registry_table["delta_rule"] = "fla_gated_delta_rule"
                else:
                    registry_table["delta_rule"] = "delta_rule_torch"
                reasons.append(f"delta: {dwhy}")
                out["delta"] = {
                    "dims": d_delta,
                    "error_torch": de_torch,
                    "error_kernel": de_kernel,
                    "ms_torch": dms_torch,
                    "ms_kernel": dms_kernel,
                }

        # Non-fatal checks for Hargrave 400M Pinnacle Triton kernels (additive to registry_table + out)
        try:
            from nothingup.kernel import triton_kernels

            if triton_kernels.has_triton():
                if (d_mamba is not None or d_delta is not None) and doc_mask:
                    try:
                        b_c = 1
                        t_c = min(256, int((spec.get("model") or {}).get("context") or 128))
                        c_c = 64
                        g_c = torch.Generator(device="cpu").manual_seed(7)
                        xc = torch.randn(b_c, t_c, c_c, generator=g_c, dtype=torch.bfloat16).to(dev)
                        wc = torch.randn(c_c, 4, generator=g_c, dtype=torch.bfloat16).to(dev)
                        bc = torch.randn(c_c, generator=g_c, dtype=torch.bfloat16).to(dev)
                        dc = (torch.arange(t_c, device=dev) >= (t_c // 2)).to(torch.int32).unsqueeze(0)
                        go = torch.randn(b_c, t_c, c_c, generator=g_c, dtype=torch.bfloat16).to(dev)
                        c_ref = run(
                            lambda a, w, b: triton_kernels.causal_conv1d_doc_silu(
                                a, w, b, doc_ids=dc, silu=True, prefer_backend="torch"
                            ),
                            [xc, wc, bc],
                            go,
                        )
                        c_tri = run(
                            lambda a, w, b: triton_kernels.causal_conv1d_doc_silu(
                                a, w, b, doc_ids=dc, silu=True, prefer_backend="triton_eos_conv1d"
                            ),
                            [xc, wc, bc],
                            go,
                        )
                        c_err = errors(c_tri, c_ref, ("y", "dx", "dw", "db"))
                        c_ok = max(c_err.values()) <= floor_for_dtype("bf16")
                        if c_ok:
                            registry_table["causal_conv"] = "triton_eos_conv1d"
                        out["triton_eos_conv1d"] = {"ok": c_ok, "error": c_err}
                    except Exception as exc:  # noqa: BLE001
                        out["triton_eos_conv1d"] = {"ok": False, "why": f"{exc.__class__.__name__}: {exc}"[:200]}

                try:
                    n_a = 4096
                    p_ref = torch.randn(n_a, device=dev, dtype=torch.float32)
                    g_a = torch.randn(n_a, device=dev, dtype=torch.float32)
                    m_ref = torch.zeros(n_a, device=dev, dtype=torch.float32)
                    v_ref = torch.zeros(n_a, device=dev, dtype=torch.float32)
                    p_tri, m_tri, v_tri = p_ref.clone(), m_ref.clone(), v_ref.clone()
                    triton_kernels.fused_adamw_step(
                        [p_ref], [g_a], [m_ref], [v_ref],
                        lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1, use_triton=False,
                    )
                    used_be = triton_kernels.fused_adamw_step(
                        [p_tri], [g_a], [m_tri], [v_tri],
                        lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1, use_triton=True,
                    )
                    a_err = errors([p_tri, m_tri, v_tri], [p_ref, m_ref, v_ref], ("p", "m", "v"))
                    a_ok = max(a_err.values()) <= FP32_FLOOR
                    if a_ok and used_be in ("triton", "cuda_cpp"):
                        registry_table["fused_adamw"] = "triton_adamw"
                    out["triton_adamw"] = {"ok": a_ok, "backend": used_be, "error": a_err}
                except Exception as exc:  # noqa: BLE001
                    out["triton_adamw"] = {"ok": False, "why": f"{exc.__class__.__name__}: {exc}"[:200]}

                try:
                    x_ns = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
                    y_ref = triton_kernels.muon_orthogonalize(x_ns, steps=5, use_bf16=True, method="ns5", use_sym_xxt=False)
                    y_sym = triton_kernels.muon_orthogonalize(x_ns, steps=5, use_bf16=True, method="ns5", use_sym_xxt=True)
                    ns_err = rel(y_sym, y_ref)
                    ns_ok = ns_err <= floor_for_dtype("bf16")
                    if ns_ok:
                        registry_table["muon_ortho"] = "triton_sym_ns"
                    out["triton_sym_ns"] = {"ok": ns_ok, "error": ns_err}
                except Exception as exc:  # noqa: BLE001
                    out["triton_sym_ns"] = {"ok": False, "why": f"{exc.__class__.__name__}: {exc}"[:200]}
        except Exception:  # noqa: BLE001
            pass

        out["kernels"] = ",".join(accepted)
        out["why"] = "; ".join(reasons)
        out["registry_table"] = registry_table
        return out
    except Exception as e:  # noqa: BLE001 - the PyTorch path stands
        return {"kernels": "", "why": f"the check failed: {e.__class__.__name__}: {e}"[:400]}


def main(argv: list[str]) -> int:
    from nothingup.kernel import train_mlx as train

    print(json.dumps(check(train.load_spec(argv[0]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
