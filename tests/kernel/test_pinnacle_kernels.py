"""Unit and numerical parity tests for Workstream A pinnacle kernels and precision helpers."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nothingup.kernel import cpp_ext, quant_train, step_torch, triton_kernels  # noqa: E402

ENGINE_ROOT = Path(__file__).resolve().parents[2]


def test_triton_kernels_lazy_import_and_probes():
    """Importing `triton_kernels` must not eagerly import `triton` or `causal_conv1d`."""
    code = (
        "import sys; import nothingup.kernel.triton_kernels; "
        "assert 'triton' not in sys.modules; "
        "assert 'causal_conv1d' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert isinstance(triton_kernels.has_triton(), bool)
    assert isinstance(triton_kernels.has_cuda_causal_conv1d(), bool)


def test_fused_adamw_step_exact_parity_with_eager():
    torch.manual_seed(42)
    shapes = [(16, 32), (64,), (7, 13)]
    lr, b1, b2, wd, eps = 3e-4, 0.9, 0.95, 0.1, 1e-8

    p_ref = {f"p{i}": torch.randn(s, dtype=torch.float32) for i, s in enumerate(shapes)}
    p_fus = {k: v.clone() for k, v in p_ref.items()}
    adam_ref = step_torch.AdamW(lr, (b1, b2), wd, eps=eps, fused=False)
    ms = [torch.zeros_like(p_fus[k]) for k in p_fus]
    vs = [torch.zeros_like(p_fus[k]) for k in p_fus]

    for step in range(5):
        grads = {k: torch.randn_like(v) * 0.5 for k, v in p_ref.items()}
        adam_ref.apply(grads, p_ref)
        backend = triton_kernels.fused_adamw_step(
            list(p_fus.values()),
            list(grads.values()),
            ms,
            vs,
            lr=lr,
            beta1=b1,
            beta2=b2,
            weight_decay=wd,
            eps=eps,
            seed=step,
        )
        assert backend == "foreach"
        for i, k in enumerate(p_ref):
            torch.testing.assert_close(p_fus[k], p_ref[k], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(ms[i], adam_ref.m[k], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(vs[i], adam_ref.v[k], atol=1e-6, rtol=1e-6)


def test_fused_adamw_step_lr_scales_and_mixed_grad_dtypes():
    torch.manual_seed(7)
    lr, b1, b2, wd, eps = 1e-3, 0.9, 0.98, 0.05, 1e-8
    keys = ["a", "b", "c", "d"]
    lr_scales_map = {"a": 1.0, "b": 0.5, "c": 0.5, "d": 2.0}
    p_ref = {k: torch.randn(32, 16, dtype=torch.float32) for k in keys}
    p_fus = {k: v.clone() for k, v in p_ref.items()}
    cp_bf16 = [p_fus[k].to(torch.bfloat16) for k in keys]
    cp_fp32_same = p_fus["a"]
    cp_list = [cp_fp32_same, cp_bf16[1], cp_bf16[2], torch.empty_like(p_fus["d"])]

    grads_bf16 = [torch.randn_like(p_ref[k]).to(torch.bfloat16) for k in keys]
    grads_ref = {k: g.float() for k, g in zip(keys, grads_bf16, strict=True)}
    adam_ref = step_torch.AdamW(lr, (b1, b2), wd, eps=eps, fused=False)
    ms = [torch.zeros_like(p_fus[k]) for k in keys]
    vs = [torch.zeros_like(p_fus[k]) for k in keys]

    adam_ref.apply(grads_ref, p_ref, lr_scales=lr_scales_map)
    backend = triton_kernels.fused_adamw_step(
        [p_fus[k] for k in keys],
        grads_bf16,
        ms,
        vs,
        lr=lr,
        beta1=b1,
        beta2=b2,
        weight_decay=wd,
        eps=eps,
        lr_scales=[lr_scales_map[k] for k in keys],
        compute_params=cp_list,
        stochastic_rounding=False,
    )
    assert backend == "foreach"
    for i, k in enumerate(keys):
        torch.testing.assert_close(p_fus[k], p_ref[k], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(cp_list[i], p_ref[k].to(cp_list[i].dtype))


def test_fused_adamw_step_stochastic_rounding_unbiased():
    # Pick a value strictly between two adjacent BF16 numbers (1.0 and 1.0 + 2^-7 = 1.0078125).
    lo = 1.0
    step_bf16 = 2.0**-7
    frac = 0.25
    target_val = lo + frac * step_bf16
    n = 100_000

    for sign in (1.0, -1.0):
        x = sign * target_val
        p = torch.full((n,), x, dtype=torch.float32)
        g = torch.zeros_like(p)
        m = torch.zeros_like(p)
        v = torch.zeros_like(p)
        cp = torch.empty((n,), dtype=torch.bfloat16)
        triton_kernels.fused_adamw_step(
            [p],
            [g],
            [m],
            [v],
            lr=0.0,
            beta1=0.9,
            beta2=0.95,
            weight_decay=0.0,
            compute_params=[cp],
            stochastic_rounding=True,
            seed=12345,
        )
        cp_f = cp.float()
        mean_val = cp_f.mean().item()
        # Standard error ~ sqrt(0.25 * 0.75 / 100000) * 2^-7 ~ 1.07e-5
        assert abs(mean_val - x) < 1e-4, f"biased SR for {x}: got {mean_val}"
        up_frac = ((cp_f.abs() - lo) > 0).float().mean().item()
        assert 0.22 < up_frac < 0.28

    # Non-finite values stay non-finite cleanly
    special = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan")], dtype=torch.float32)
    sr_special = triton_kernels._cast_bf16_stochastic_torch(special, seed=99)
    assert sr_special[0].item() == 0.0
    assert sr_special[1].item() == 0.0
    assert torch.isinf(sr_special[2]) and sr_special[2] > 0
    assert torch.isinf(sr_special[3]) and sr_special[3] < 0
    assert torch.isnan(sr_special[4])


def test_fused_adamw_step_edge_cases():
    assert (
        triton_kernels.fused_adamw_step(
            [], [], [], [], lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1
        )
        == "foreach"
    )
    t = torch.ones(4)
    with pytest.raises(ValueError, match="identical lengths"):
        triton_kernels.fused_adamw_step(
            [t], [], [t], [t], lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1
        )
    with pytest.raises(ValueError, match="lr_scales"):
        triton_kernels.fused_adamw_step(
            [t], [t], [t], [t], lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1, lr_scales=[1.0, 2.0]
        )
    with pytest.raises(ValueError, match="compute_params"):
        triton_kernels.fused_adamw_step(
            [t], [t], [t], [t], lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1, compute_params=[]
        )


def test_sym_xxt_parity_and_validation():
    torch.manual_seed(0)
    for shape in [(32, 32), (64, 128), (128, 37), (3, 64, 48), (2, 19, 77)]:
        X = torch.randn(*shape, dtype=torch.float32)
        got = triton_kernels.sym_xxt(X)
        ref = X @ X.transpose(-2, -1)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got, got.transpose(-2, -1), atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="2-D or 3-D"):
        triton_kernels.sym_xxt(torch.randn(4))


def test_muon_orthogonalize_ns5_matches_legacy():
    torch.manual_seed(11)
    for shape in [(32, 64), (64, 32), (48, 48)]:
        X = torch.randn(*shape, dtype=torch.float32)
        legacy = step_torch.Muon._ns5(X, 5, use_bf16=False)
        got_sym = triton_kernels.muon_orthogonalize(X, steps=5, method="ns5", use_sym_xxt=True)
        got_nosym = triton_kernels.muon_orthogonalize(X, steps=5, method="ns5", use_sym_xxt=False)
        torch.testing.assert_close(got_sym, legacy, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got_nosym, legacy, atol=1e-5, rtol=1e-5)

    Xb = torch.randn(4, 32, 48, dtype=torch.float32)
    legacy_b = step_torch.Muon._ns5_batched(Xb, 5, use_bf16=False)
    got_b = triton_kernels.muon_orthogonalize(Xb, steps=5, method="ns5", use_sym_xxt=True)
    torch.testing.assert_close(got_b, legacy_b, atol=1e-5, rtol=1e-5)


def test_polar_express_polynomial_and_singular_value_convergence():
    # Verify scalar polynomial p(x) approximates 1 on the target domain without diverging.
    domains = {
        3: np.geomspace(0.04, 1.02, 500),
        4: np.geomspace(0.01, 1.02, 500),
        5: np.geomspace(0.001, 1.01, 500),
    }
    for steps, xs in domains.items():
        coeffs = triton_kernels.POLAR_EXPRESS_COEFFS[steps]
        assert len(coeffs) == steps
        y = xs.copy()
        for a, b, c in coeffs:
            y = a * y + b * (y**3) + c * (y**5)
        assert np.all(np.isfinite(y))
        assert y.min() > 0.80, f"steps={steps} min={y.min()}"
        assert y.max() < 1.20, f"steps={steps} max={y.max()}"

    # Verify matrix orthogonalization on random wide, tall, and batched matrices.
    torch.manual_seed(99)
    for steps, tol in [(3, 0.08), (4, 0.05), (5, 0.16)]:
        for shape in [(64, 128), (128, 64), (3, 48, 96)]:
            X = torch.randn(*shape, dtype=torch.float32)
            out = triton_kernels.muon_orthogonalize(X, steps=steps, method="polar_express")
            assert torch.isfinite(out).all()
            sv = torch.linalg.svdvals(out)
            assert (sv - 1.0).abs().max().item() < tol, (
                f"steps={steps} shape={shape} sv=[{sv.min().item():.4f}, {sv.max().item():.4f}]"
            )

    # Verify rank-1 matrix stays stable and does not diverge.
    u, _, vt = torch.linalg.svd(torch.randn(32, 64), full_matrices=False)
    rank1 = u @ torch.diag(torch.tensor([1.0] + [0.0] * 31)) @ vt
    for steps in (3, 4, 5):
        out = triton_kernels.muon_orthogonalize(rank1, steps=steps, method="polar_express")
        assert torch.isfinite(out).all()
        sv = torch.linalg.svdvals(out)
        assert abs(sv[0].item() - 1.0) < 0.16
        assert sv[1:].max().item() < 1e-4

    with pytest.raises(ValueError, match="unknown orthogonalization method"):
        triton_kernels.muon_orthogonalize(torch.randn(4, 4), method="bogus")
    with pytest.raises(ValueError, match="non-negative"):
        triton_kernels.muon_orthogonalize(torch.randn(4, 4), steps=-1)
    with pytest.raises(ValueError, match="2-D or 3-D"):
        triton_kernels.muon_orthogonalize(torch.randn(2, 2, 2, 2))


def _naive_causal_conv_doc_silu(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    silu: bool,
) -> torch.Tensor:
    B, T, C = x.shape
    w_ck = w.reshape(C, -1)
    K = w_ck.shape[1]
    out = torch.zeros_like(x)
    for bi in range(B):
        for ti in range(T):
            acc = torch.zeros(C, dtype=x.dtype, device=x.device)
            for lag in range(K):
                src = ti - lag
                if src < 0:
                    continue
                if doc_ids is not None and int(doc_ids[bi, src].item()) != int(doc_ids[bi, ti].item()):
                    continue
                acc = acc + x[bi, src] * w_ck[:, K - 1 - lag]
            if b is not None:
                acc = acc + b
            out[bi, ti] = acc
    return F.silu(out) if silu else out


@pytest.mark.parametrize("K", [1, 4, 7])
@pytest.mark.parametrize("use_docs", [False, True])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("w_3d", [False, True])
@pytest.mark.parametrize("has_bias", [True, False])
def test_causal_conv1d_doc_silu_forward_and_backward_parity(K, use_docs, silu, w_3d, has_bias):
    torch.manual_seed(17)
    B, T, C = 2, 11, 8
    x_ref = torch.randn(B, T, C, dtype=torch.float64, requires_grad=True)
    w_shape = (C, K, 1) if w_3d else (C, K)
    w_ref = torch.randn(*w_shape, dtype=torch.float64, requires_grad=True)
    b_ref = torch.randn(C, dtype=torch.float64, requires_grad=True) if has_bias else None

    doc_ids = None
    if use_docs:
        doc_ids = torch.tensor(
            [[0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3], [0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3]],
            dtype=torch.int32,
        )

    x_got = x_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(True)
    b_got = b_ref.detach().clone().requires_grad_(True) if has_bias and b_ref is not None else None

    y_ref = _naive_causal_conv_doc_silu(x_ref, w_ref, b_ref, doc_ids, silu)
    y_got = triton_kernels.causal_conv1d_doc_silu(x_got, w_got, b_got, doc_ids=doc_ids, silu=silu)
    torch.testing.assert_close(y_got, y_ref, atol=1e-12, rtol=1e-12)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_got.backward(grad_out)
    assert x_got.grad is not None and x_ref.grad is not None
    assert w_got.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(x_got.grad, x_ref.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(w_got.grad, w_ref.grad, atol=1e-12, rtol=1e-12)
    if has_bias:
        assert b_got is not None and b_got.grad is not None and b_ref is not None and b_ref.grad is not None
        torch.testing.assert_close(b_got.grad, b_ref.grad, atol=1e-12, rtol=1e-12)


def test_causal_conv1d_doc_silu_boundary_isolation_and_errors():
    torch.manual_seed(3)
    B, T, C, K = 1, 8, 6, 4
    x1 = torch.randn(B, T, C)
    x2 = x1.clone()
    x2[0, :4] += 100.0  # mutate doc 0
    w = torch.randn(C, K, 1)
    b = torch.randn(C)
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
    y1 = triton_kernels.causal_conv1d_doc_silu(x1, w, b, doc_ids=doc_ids, silu=True)
    y2 = triton_kernels.causal_conv1d_doc_silu(x2, w, b, doc_ids=doc_ids, silu=True)
    torch.testing.assert_close(y1[:, 4:], y2[:, 4:], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y1[:, :4], y2[:, :4])

    with pytest.raises(ValueError, match="3-D"):
        triton_kernels.causal_conv1d_doc_silu(torch.randn(4, 4), w, b)
    with pytest.raises(ValueError, match="unknown prefer_backend"):
        triton_kernels.causal_conv1d_doc_silu(x1, w, b, prefer_backend="nope")


def test_cpp_ext_disabled_fallback_and_sources_exist(monkeypatch):
    monkeypatch.setenv("NOTHINGUP_CPP_EXT", "0")
    assert cpp_ext.is_enabled() is False
    assert cpp_ext.available() is False
    assert cpp_ext.pack_cu_seqlens_cpp(np.array([[1, 2, 0, 3]], dtype=np.int64), 0) is None
    assert cpp_ext.bfd_pack_indices_cpp(np.array([10, 20, 5], dtype=np.int64), 32) is None
    t = torch.ones(4)
    assert (
        cpp_ext.fused_adamw_cast_cuda(
            [t], [t], [t], [t], lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.1
        )
        is False
    )
    csrc = ENGINE_ROOT / "src" / "nothingup" / "kernel" / "cpp_ext" / "csrc"
    assert (csrc / "pack_cu_seqlens.cpp").exists()
    assert (csrc / "fused_adamw_cast.cu").exists()


def test_quant_train_nvfp4_and_te_gating():
    assert "nvfp4" in quant_train.FP8_RECIPES
    assert quant_train.FP8_BACKENDS == ("auto", "torchao", "transformer_engine")
    assert quant_train.fp8_recipe("nvfp4") == "nvfp4"
    assert quant_train.select_fp8_recipe(requested="auto") == "rowwise"
    assert quant_train.select_fp8_recipe(requested="rowwise") == "rowwise"
    assert quant_train.select_fp8_recipe(requested="tensorwise") == "tensorwise"

    # CPU gating
    with patch("torch.cuda.is_available", return_value=False):
        assert quant_train.fp8_unready("nvfp4") == "no CUDA card"
        assert isinstance(quant_train.fp8_autocast_context("nvfp4", "transformer_engine"), contextlib.nullcontext)
        assert isinstance(quant_train.fp8_autocast_context(None, "auto"), contextlib.nullcontext)
        assert isinstance(quant_train.fp8_autocast_context("rowwise", "torchao"), contextlib.nullcontext)

    # Hopper refuses nvfp4/mxfp8
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("nothingup.kernel.quant_train.is_rocm", return_value=False),
        patch("torch.cuda.get_device_capability", return_value=(9, 0)),
    ):
        assert "10.0" in (quant_train.fp8_unready("nvfp4") or "")
        assert "10.0" in (quant_train.fp8_unready("mxfp8") or "")

    # ROCm refuses nvfp4/mxfp8 and TE backend
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("nothingup.kernel.quant_train.is_rocm", return_value=True),
        patch("nothingup.kernel.quant_train.rocm_arch", return_value="gfx942:sramecc+"),
    ):
        assert "ROCm" in (quant_train.fp8_unready("nvfp4") or "")
        assert "ROCm" in (quant_train.fp8_unready("mxfp8") or "")
        assert "ROCm" in (quant_train.fp8_unready("rowwise", backend="transformer_engine") or "")

    # Blackwell with mocked TransformerEngine enables and disables cleanly preserving Parameter identity
    class _FakeTELinear(nn.Module):
        def __init__(self, in_features, out_features, bias=True, params_dtype=None, device=None):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=params_dtype, device=device))
            self.bias = (
                nn.Parameter(torch.empty(out_features, dtype=params_dtype, device=device)) if bias else None
            )

    class _FakeFloat8Linear(nn.Linear):
        pass

    fake_te_pytorch = types.ModuleType("transformer_engine.pytorch")
    fake_te_pytorch.Linear = _FakeTELinear  # type: ignore[attr-defined]
    fake_te_pytorch.fp8_autocast = lambda **kw: contextlib.nullcontext(kw)  # type: ignore[attr-defined]
    fake_te_recipe = types.ModuleType("transformer_engine.common.recipe")
    fake_te_recipe.NVFP4BlockScaling = lambda: "NVFP4_RECIPE"  # type: ignore[attr-defined]
    fake_te_recipe.MXFP8BlockScaling = lambda: "MXFP8_RECIPE"  # type: ignore[attr-defined]
    fake_te_recipe.Float8CurrentScaling = lambda: "FP8_CUR_RECIPE"  # type: ignore[attr-defined]
    fake_te_recipe.DelayedScaling = lambda: "DELAYED_RECIPE"  # type: ignore[attr-defined]
    fake_te_common = types.ModuleType("transformer_engine.common")
    fake_te_common.recipe = fake_te_recipe  # type: ignore[attr-defined]
    fake_te_root = types.ModuleType("transformer_engine")
    fake_te_root.pytorch = fake_te_pytorch  # type: ignore[attr-defined]
    fake_te_root.common = fake_te_common  # type: ignore[attr-defined]

    model = nn.ModuleDict({"layers": nn.ModuleList([nn.Linear(32, 32, bias=True)])})
    orig_w = model["layers"][0].weight
    orig_b = model["layers"][0].bias

    with (
        patch.dict(
            sys.modules,
            {
                "transformer_engine": fake_te_root,
                "transformer_engine.pytorch": fake_te_pytorch,
                "transformer_engine.common": fake_te_common,
                "transformer_engine.common.recipe": fake_te_recipe,
            },
        ),
        patch("torch.cuda.is_available", return_value=True),
        patch("nothingup.kernel.quant_train.is_rocm", return_value=False),
        patch("torch.cuda.get_device_capability", return_value=(10, 0)),
    ):
        assert quant_train.fp8_unready("nvfp4", backend="transformer_engine") is None
        with quant_train.fp8_autocast_context("nvfp4", "transformer_engine") as ctx_val:
            assert ctx_val == {"enabled": True, "fp8_recipe": "NVFP4_RECIPE"}
        cover = quant_train.enable_fp8(model, "nvfp4", backend="transformer_engine")
        assert cover[0] == 1
        assert isinstance(model["layers"][0], _FakeTELinear)
        assert model["layers"][0].weight is orig_w
        assert model["layers"][0].bias is orig_b

        restored = quant_train.disable_fp8(model)
        assert restored == 1
        assert type(model["layers"][0]) is nn.Linear
        assert model["layers"][0].weight is orig_w
        assert model["layers"][0].bias is orig_b

    # Also verify nn.Linear subclass (torchao Float8Linear / MXLinear) restoration
    f8 = _FakeFloat8Linear(32, 32, bias=True)
    f8_w, f8_b = f8.weight, f8.bias
    model2 = nn.ModuleDict({"layers": nn.ModuleList([f8])})
    assert quant_train.disable_fp8(model2) == 1
    assert type(model2["layers"][0]) is nn.Linear
    assert model2["layers"][0].weight is f8_w
    assert model2["layers"][0].bias is f8_b

    with pytest.raises(ValueError, match="fp8_backend"):
        quant_train.fp8_unready("rowwise", backend="invalid_backend")


def test_pyproject_and_dockerfile_cuda_pinnacle_entries():
    data = tomllib.loads((ENGINE_ROOT / "pyproject.toml").read_text())
    assert "cuda-pinnacle" in data["project"]["optional-dependencies"]
    assert "cuda-pinnacle" in data["dependency-groups"]
    for group in (
        data["project"]["optional-dependencies"]["cuda-pinnacle"],
        data["dependency-groups"]["cuda-pinnacle"],
    ):
        joined = " ".join(group)
        assert "flash-attn" in joined
        assert "causal-conv1d" in joined
        assert "transformer-engine" in joined

    dockerfile = (ENGINE_ROOT / "Dockerfile.cuda").read_text()
    assert "ARG INSTALL_FLASH_ATTN=0" in dockerfile
    assert "ARG INSTALL_CAUSAL_CONV1D=0" in dockerfile


def test_select_fp8_recipe_auto_never_picks_nvfp4():
    seen_recipes: list[str] = []
    real_linear = nn.Linear
    real_randn = torch.randn

    def _fake_enable(wrapper, *, recipe=None, backend="auto"):
        seen_recipes.append(str(recipe))
        return 1, 1, 1.0

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.synchronize", return_value=None),
        patch("torch.randn", side_effect=lambda *a, **k: real_randn(*a, dtype=k.get("dtype", torch.bfloat16), requires_grad=k.get("requires_grad", False))),
        patch("nothingup.kernel.quant_train.fp8_unready", return_value=None),
        patch("nothingup.kernel.quant_train.enable_fp8", side_effect=_fake_enable),
        patch("nothingup.kernel.quant_train.fp8_autocast_context", return_value=contextlib.nullcontext()),
        patch("torch.nn.Linear", side_effect=lambda *a, **k: real_linear(a[0], a[1], bias=k.get("bias", True), dtype=k.get("dtype", torch.bfloat16))),
    ):
        chosen = quant_train.select_fp8_recipe(requested="auto", width=64, backend="auto")
    assert chosen in ("tensorwise", "rowwise", "mxfp8")
    assert "nvfp4" not in seen_recipes
    assert seen_recipes == ["tensorwise", "rowwise", "mxfp8"]
