"""Physics data generator for passive two-point-source superresolution."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SourceParams:
    separation: float
    gamma_abs: float
    balance: float
    phase: float
    angle: float
    dx: float
    dy: float


def hg_eta(separation: np.ndarray, modes: int = 6, sigma: float = 1.0) -> np.ndarray:
    """Return eta_q(s)=exp(-Q) Q^q/q! for q=0..modes-1 from Eq. 6."""
    s = np.asarray(separation, dtype=np.float64)
    q_value = (s * s) / (16.0 * sigma * sigma)
    out = []
    factorial = 1.0
    for q in range(modes):
        if q > 0:
            factorial *= q
        out.append(np.exp(-q_value) * np.power(q_value, q) / factorial)
    return np.stack(out, axis=-1).astype(np.float32)


def ratio_targets(
    separation: np.ndarray,
    modes: int = 6,
    sigma: float = 1.0,
    min_separation: float = 0.02,
    max_separation: float = 0.50,
) -> np.ndarray:
    """Return six sigmoid-friendly targets from valid HG mode ratios.

    Eq. 6 decouples nuisance parameters only for even/even or odd/odd mode
    ratios.  The six outputs correspond to six same-parity ratios among the
    first six HG modes. Raw sub-diffraction ratios are tiny, so the targets use
    log-compressed ratios on [0, 1]. Decoding inverts this compression and then
    applies the HG-ratio separation formula.
    """
    s = np.asarray(separation, dtype=np.float32)
    eta = hg_eta(s, modes=max(6, modes), sigma=sigma)
    eta_min = hg_eta(np.asarray([min_separation], dtype=np.float32), modes=max(6, modes), sigma=sigma)[0]
    eta_max = hg_eta(np.asarray([max_separation], dtype=np.float32), modes=max(6, modes), sigma=sigma)[0]
    pairs = same_parity_ratio_pairs(modes)

    def compressed_same_parity_ratio(m: int, n: int) -> np.ndarray:
        raw_ratio = eta[..., m] / np.maximum(eta[..., n], 1e-30)
        min_ratio = float(eta_min[m] / max(eta_min[n], 1e-30))
        max_ratio = float(eta_max[m] / max(eta_max[n], 1e-30))
        lo = np.log(max(min_ratio, 1e-30))
        hi = np.log(max(max_ratio, 1e-30))
        return ((np.log(np.maximum(raw_ratio, 1e-30)) - lo) / max(hi - lo, 1e-12)).astype(np.float32)

    targets = np.zeros(s.shape + (modes,), dtype=np.float32)
    for idx, (m, n) in enumerate(pairs):
        targets[..., idx] = compressed_same_parity_ratio(m, n)
    return np.clip(targets, 0.0, 1.0).astype(np.float32)


def same_parity_ratio_pairs(modes: int = 6) -> list[tuple[int, int]]:
    """Same-parity HG ratio pairs used by the six-output CNN head."""
    base_pairs = [(2, 0), (3, 1), (4, 0), (4, 2), (5, 1), (5, 3)]
    if modes > len(base_pairs):
        raise ValueError("Only the first six same-parity HG-ratio targets are defined")
    return base_pairs[:modes]


def separation_from_ratio_targets(
    pred: np.ndarray,
    sigma: float = 1.0,
    mode: int | None = None,
    min_separation: float = 0.02,
    max_separation: float = 0.50,
) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float32)
    if mode is None:
        estimates = [
            separation_from_ratio_targets(pred, sigma=sigma, mode=i, min_separation=min_separation, max_separation=max_separation)
            for i in range(pred.shape[-1])
        ]
        return np.median(np.stack(estimates, axis=-1), axis=-1).astype(np.float32)
    else:
        transformed = np.clip(pred[..., mode], 0.0, 1.0)
    m, n = same_parity_ratio_pairs(pred.shape[-1])[mode]
    eta_min = hg_eta(np.asarray([min_separation], dtype=np.float32), modes=max(6, pred.shape[-1]), sigma=sigma)[0]
    eta_max = hg_eta(np.asarray([max_separation], dtype=np.float32), modes=max(6, pred.shape[-1]), sigma=sigma)[0]
    min_ratio = float(eta_min[m] / max(eta_min[n], 1e-30))
    max_ratio = float(eta_max[m] / max(eta_max[n], 1e-30))
    lo = np.log(max(min_ratio, 1e-30))
    hi = np.log(max(max_ratio, 1e-30))
    ratio = np.exp(lo + transformed * (hi - lo))
    # Eq. 6 gives r_mn = eta_m/eta_n = Q^(m-n) n!/m!, Q=s^2/(16 sigma^2).
    factorial_ratio = float(math.factorial(m) / math.factorial(n))
    q_value = np.power(np.maximum(ratio * factorial_ratio, 0.0), 1.0 / float(m - n))
    return (4.0 * sigma * np.sqrt(q_value)).astype(np.float32)


def sample_params(
    rng: np.random.Generator,
    n: int,
    separation_min: float = 0.02,
    separation_max: float = 0.50,
    gamma_mode: str = "random",
    balance_mode: str = "random",
    phase_mode: str = "random",
    orientation: bool = True,
    centroid_jitter: float = 0.075,
) -> list[SourceParams]:
    separations = rng.uniform(separation_min, separation_max, size=n)
    gammas = rng.uniform(0.0, 1.0, size=n) if gamma_mode == "random" else np.full(n, float(gamma_mode))
    balances = rng.uniform(0.05, 1.0, size=n) if balance_mode == "random" else np.full(n, float(balance_mode))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n) if phase_mode == "random" else np.full(n, float(phase_mode))
    angles = rng.uniform(0.0, np.pi, size=n) if orientation else np.zeros(n)
    max_shift = centroid_jitter
    dxs = rng.uniform(-max_shift, max_shift, size=n)
    dys = rng.uniform(-max_shift, max_shift, size=n)
    return [
        SourceParams(float(separations[i]), float(gammas[i]), float(balances[i]), float(phases[i]), float(angles[i]), float(dxs[i]), float(dys[i]))
        for i in range(n)
    ]


def render_image(
    params: SourceParams,
    pixels: int = 38,
    sigma: float = 1.0,
    extent: float = 3.0,
    noise_pixels: int = 0,
    loss_pixels: int = 0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render Tr[rho] for two shifted Gaussian amplitude PSFs on a 2-D grid."""
    rng = np.random.default_rng() if rng is None else rng
    axis = np.linspace(-extent, extent, pixels, dtype=np.float32)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    xx = xx - params.dx
    yy = yy - params.dy
    ux = np.cos(params.angle)
    uy = np.sin(params.angle)
    x_parallel = ux * xx + uy * yy
    x_perp = -uy * xx + ux * yy
    half = params.separation / 2.0

    amp_plus = gaussian_amplitude(x_parallel + half, x_perp, sigma)
    amp_minus = gaussian_amplitude(x_parallel - half, x_perp, sigma)
    p_minus = 1.0
    p_plus = params.balance
    k = 2.0 * np.sqrt(p_plus * p_minus) * params.gamma_abs * np.cos(params.phase)
    image = p_plus * amp_plus * amp_plus + p_minus * amp_minus * amp_minus + k * amp_plus * amp_minus
    image = np.clip(image, 0.0, None)
    if image.max() > 0:
        image = 255.0 * image / image.max()

    flat = image.reshape(-1)
    total = flat.size
    if noise_pixels > 0:
        idx = rng.choice(total, size=min(noise_pixels, total), replace=False)
        flat[idx] += rng.uniform(10.0, 50.0, size=idx.size)
    if loss_pixels > 0:
        idx = rng.choice(total, size=min(loss_pixels, total), replace=False)
        flat[idx] -= rng.uniform(10.0, 50.0, size=idx.size)
    image = np.clip(flat.reshape(pixels, pixels), 0.0, None)
    if image.max() > 0:
        image = 255.0 * image / image.max()
    return (image / 255.0).astype(np.float32)


def gaussian_amplitude(x: np.ndarray, y: np.ndarray, sigma: float) -> np.ndarray:
    # The paper defines h^2 as a Gaussian with variance sigma^2.
    return np.exp(-(x * x + y * y) / (4.0 * sigma * sigma)).astype(np.float32)


def make_dataset(
    n: int,
    seed: int,
    pixels: int = 38,
    separation_min: float = 0.02,
    separation_max: float = 0.50,
    gamma_mode: str = "random",
    balance_mode: str = "random",
    phase_mode: str = "random",
    orientation: bool = True,
    centroid_jitter: float = 0.075,
    augment: bool = True,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    params = sample_params(
        rng,
        n,
        separation_min=separation_min,
        separation_max=separation_max,
        gamma_mode=gamma_mode,
        balance_mode=balance_mode,
        phase_mode=phase_mode,
        orientation=orientation,
        centroid_jitter=centroid_jitter,
    )
    images = np.empty((n, pixels, pixels), dtype=np.float32)
    separations = np.empty(n, dtype=np.float32)
    gammas = np.empty(n, dtype=np.float32)
    balances = np.empty(n, dtype=np.float32)
    phases = np.empty(n, dtype=np.float32)
    for i, p in enumerate(params):
        noisy = int(rng.integers(0, 801)) if augment else 0
        lossy = int(rng.integers(0, 601)) if augment else 0
        images[i] = render_image(p, pixels=pixels, noise_pixels=noisy, loss_pixels=lossy, rng=rng)
        separations[i] = p.separation
        gammas[i] = p.gamma_abs
        balances[i] = p.balance
        phases[i] = p.phase
    return {
        "images": images,
        "separation": separations,
        "gamma_abs": gammas,
        "balance": balances,
        "phase": phases,
        "ratio_targets": ratio_targets(separations),
        "hg_eta": hg_eta(separations),
    }


def save_npz(path: str, data: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **data)
