"""The chunked delta rule against the rule written out step by step in float64, where the old chunk inverse failed (18 December):
strong writes (`allow_neg_eigval` lets beta near 2) on keys that are nearly the same, over a whole window."""

from __future__ import annotations

import numpy as np
import pytest

H, D = 2, 16


def inputs(T: int, *, channel: bool = False, alike: bool = True, seed: int = 0):
    r = np.random.default_rng(seed)
    unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)  # noqa: E731
    k = unit(r.normal(size=(1, 1, H, D)) + (0.05 if alike else 5.0) * r.normal(size=(1, T, H, D)))
    q = unit(r.normal(size=(1, T, H, D))) * D**-0.5
    v = r.normal(size=(1, T, H, D))
    g = -r.uniform(1e-4, 1e-2, size=(1, T, H, D) if channel else (1, T, H))
    beta = r.uniform(1.8, 1.98, size=(1, T, H)) if alike else r.uniform(0.1, 1.0, size=(1, T, H))
    return [a.astype(np.float32) for a in (q, k, v, g, beta)]


def exact(q, k, v, g, beta):
    q, k, v, g, beta = (a.astype(np.float64) for a in (q, k, v, g, beta))
    S, out = np.zeros((1, H, D, D)), []
    for t in range(q.shape[1]):
        S = S * (np.exp(g[:, t])[..., None] if g.ndim == 4 else np.exp(g[:, t])[..., None, None])
        d = (v[:, t] - np.einsum("bhd,bhde->bhe", k[:, t], S)) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * d[:, :, None, :]
        out.append(np.einsum("bhd,bhde->bhe", q[:, t], S))
    return np.stack(out, 1)


def rules(backend: str):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from nothingup.kernel.models import gpt_torch, gpt_torch_ext  # noqa: F401 - gpt_torch first: the two import each other
        from nothingup.kernel.models import gpt_torch_ext_ssm as m

        return lambda f: (lambda *a: f(*map(torch.from_numpy, a)).numpy()), m.delta_rule_torch, m.delta_rule_channel_torch
    mx = pytest.importorskip("mlx.core")
    from nothingup.kernel.models import gpt_ext as m

    def wrap(f):
        def run(*a):
            with mx.stream(mx.cpu):  # exact digits are read on the CPU: see test_mlx_on_the_gpu_stays_bounded
                return np.array(f(*map(mx.array, a)))

        return run

    return wrap, m.delta_rule, m.delta_rule_channel


@pytest.mark.parametrize("backend", ["torch", "mlx"])
@pytest.mark.parametrize("channel", [False, True])
@pytest.mark.parametrize("T,alike", [(2048, True), (2048, False), (100, True), (33, True), (7, True), (1, True)])
def test_the_chunked_rule_matches_the_rule_step_by_step(backend, channel, T, alike):
    wrap, gated, by_channel = rules(backend)
    a = inputs(T, channel=channel, alike=alike)
    want = exact(*a)
    got = wrap(by_channel if channel else gated)(*a)
    assert np.isfinite(got).all()
    assert np.abs(got - want).max() <= 2e-4 * np.abs(want).max()


@pytest.mark.parametrize("channel", [False, True])
def test_mlx_on_the_gpu_stays_bounded(channel):
    """An Apple GPU may multiply float32 matrices at about three digits (MLX's TF32), so it is held to stability, not to digits."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Apple GPU")
    from nothingup.kernel.models import gpt_ext as m

    a = inputs(2048, channel=channel)
    want = exact(*a)
    with mx.stream(mx.gpu):
        got = np.array((m.delta_rule_channel if channel else m.delta_rule)(*map(mx.array, a)))
    assert np.isfinite(got).all() and np.abs(got - want).max() <= 0.1 * np.abs(want).max()


@pytest.mark.parametrize("C", [1, 2, 3, 7, 16, 31, 32])
def test_the_inverse_is_the_inverse_at_any_chunk_length(C):
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models import gpt_torch, gpt_torch_ext  # noqa: F401
    from nothingup.kernel.models.gpt_torch_ext_ssm import unit_lower_inverse

    A = torch.tril(torch.full((3, C, C), 1.95), diagonal=-1)  # the worst case: one key, written at full strength
    eye = torch.eye(C)
    got = unit_lower_inverse(A)
    assert torch.allclose(got @ (eye + A), eye.expand(3, C, C), atol=2e-4)
    assert got.abs().max() <= 2.0


def test_its_gradient_is_finite_where_the_old_one_overflowed():
    torch = pytest.importorskip("torch")
    from nothingup.kernel.models import gpt_torch, gpt_torch_ext  # noqa: F401
    from nothingup.kernel.models.gpt_torch_ext_ssm import delta_rule_torch

    a = [torch.from_numpy(x).requires_grad_() for x in inputs(512)]
    delta_rule_torch(*a).square().mean().backward()
    assert all(torch.isfinite(x.grad).all() for x in a)
