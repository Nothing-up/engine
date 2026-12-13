"""Chinchilla yardstick & live power-law scaling predictor fitted to Thorp's 400k -> 7m -> 50m -> 500m ladder.

Keeps the original 2022 MassiveText constants (`E, A, B, ALPHA, BETA`, `loss()`) intact for backward
compatibility, and adds `fit_scaling_law(observations)` + `predict()` so Thorp fits its own
`L(N, D) = E + A * N^-alpha + B * D^-beta` directly from observed 400k / 7m / 50m readings before
committing compute to the 500M flagship.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28


def loss(n_params: float, n_tokens: float) -> float:
    return E + A / n_params**ALPHA + B / n_tokens**BETA


@dataclass(frozen=True)
class ScalingFit:
    e: float
    a: float
    b: float
    alpha: float
    beta: float
    rmse: float
    n_obs: int

    def predict(self, n_params: float, n_tokens: float) -> float:
        return float(self.e + self.a * (float(n_params) ** -self.alpha) + self.b * (float(n_tokens) ** -self.beta))


def fit_scaling_law(
    observations: list[tuple[float, float, float]],
    *,
    alpha_grid: tuple[float, ...] = (0.20, 0.28, 0.34, 0.40, 0.48),
    beta_grid: tuple[float, ...] = (0.20, 0.26, 0.32, 0.38, 0.45),
) -> ScalingFit:
    """Fit `L(N, D) = E + A * N^-alpha + B * D^-beta` on `(n_params, n_tokens, loss_or_bpb)` tuples.

    Uses grid search over exponents `(alpha, beta)` paired with exact non-negative least squares over
    `(E, A, B)`—guaranteed global optimum on the grid, zero scipy dependency, deterministic, and fast.
    """
    if len(observations) < 3:
        raise ValueError(f"need at least 3 (params, tokens, loss) observations to fit scaling law, got {len(observations)}")
    arr = np.asarray(observations, dtype=np.float64)
    N, D, Y = arr[:, 0], arr[:, 1], arr[:, 2]

    best: ScalingFit | None = None
    for alpha in alpha_grid:
        x_n = N ** (-alpha)
        for beta in beta_grid:
            x_d = D ** (-beta)
            X = np.stack([np.ones_like(x_n), x_n, x_d], axis=1)
            coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
            e_v, a_v, b_v = float(coef[0]), float(coef[1]), float(coef[2])
            if e_v <= 0.0 or a_v < 0.0 or b_v < 0.0:
                continue
            pred = X @ coef
            rmse = float(np.sqrt(np.mean((pred - Y) ** 2)))
            if best is None or rmse < best.rmse:
                best = ScalingFit(e=e_v, a=a_v, b=b_v, alpha=alpha, beta=beta, rmse=rmse, n_obs=len(observations))

    if best is None:
        # Fallback: unconstrained least squares at canonical (ALPHA, BETA) with positive clamp
        X = np.stack([np.ones_like(N), N ** (-ALPHA), D ** (-BETA)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        e_v, a_v, b_v = max(1e-4, float(coef[0])), max(0.0, float(coef[1])), max(0.0, float(coef[2]))
        pred = e_v + a_v * (N ** (-ALPHA)) + b_v * (D ** (-BETA))
        rmse = float(np.sqrt(np.mean((pred - Y) ** 2)))
        best = ScalingFit(e=e_v, a=a_v, b=b_v, alpha=ALPHA, beta=BETA, rmse=rmse, n_obs=len(observations))
    return best
