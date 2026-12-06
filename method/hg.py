"""Hermite-Gaussian mode physics of the paper (Methods 4.1, Eqs. 5-7).

The CNN's six sigmoid outputs represent the HG mode probabilities p_0..p_5 of
the two-source state (paper Fig. 1b). The training targets come from Eq. 5,

    p_q = exp(-Q) Q^q / q! * B_q / N(Q),   Q = s^2 / (16 sigma^2),
    B_q = b + 1 + (-1)^q k,  N(Q) = b + 1 + k exp(-2Q),  k = 2 |gamma| sqrt(b) cos(phi),

so each p_q depends on the nuisance parameters (|gamma|, b, phi). The
separation is read out from the same-parity ratio r_20 = p_2 / p_0, in which
B_2 = B_0 cancels (Eq. 6), via Eq. 7: s = 4 sigma (2 r_20)^(1/4).

Raw sub-diffraction probabilities are tiny (p_2 ~ Q^2 ~ 1e-7 at s = 0.1), far
below what a sigmoid output can resolve, so every channel q >= 1 is stored
through a fixed monotone transform

    t_q = (4 / S_NORM) (q! p_q)^(1 / (2q))   (~ s / S_NORM for ideal sources),
    t_0 = p_0,

which is inverted exactly before forming the ratio. The transform is
per-channel and invertible, so the nuisance-dependent factors B_q / N stay in
the outputs and cancel only in the same-parity ratio, as in the paper.
"""

from __future__ import annotations

import math

import numpy as np

N_MODES = 6
S_NORM = 1.5  # t_q ~ s / S_NORM for ideal sources; keeps targets in [0, 1] for s <= 1 sigma
SIGMA = 1.0
T0_FLOOR = 1e-4
S_CLIP = 2.0


def mode_probabilities(
    separation: np.ndarray,
    gamma_abs: np.ndarray,
    balance: np.ndarray,
    phase: np.ndarray,
    modes: int = N_MODES,
    sigma: float = SIGMA,
) -> np.ndarray:
    """Eq. 5: HG mode probabilities p_q for q = 0..modes-1. Shape (n, modes)."""
    s = np.asarray(separation, dtype=np.float64)
    b = np.asarray(balance, dtype=np.float64)
    k = 2.0 * np.asarray(gamma_abs, dtype=np.float64) * np.sqrt(b) * np.cos(np.asarray(phase, dtype=np.float64))
    q_val = s * s / (16.0 * sigma * sigma)
    norm = np.maximum(b + 1.0 + k * np.exp(-2.0 * q_val), 1e-300)
    out = np.empty(s.shape + (modes,), dtype=np.float64)
    for q in range(modes):
        eta = np.exp(-q_val) * np.power(q_val, q) / math.factorial(q)
        b_q = b + 1.0 + ((-1.0) ** q) * k
        out[..., q] = eta * np.maximum(b_q, 0.0) / norm
    return out


def probabilities_to_targets(p: np.ndarray) -> np.ndarray:
    """Per-channel transform of p_q into sigmoid-range training targets t_q."""
    p = np.asarray(p, dtype=np.float64)
    t = np.empty_like(p)
    t[..., 0] = p[..., 0]
    for q in range(1, p.shape[-1]):
        t[..., q] = (4.0 / S_NORM) * np.power(math.factorial(q) * np.maximum(p[..., q], 0.0), 1.0 / (2.0 * q))
    return np.clip(t, 0.0, 1.0).astype(np.float32)


def targets_to_probabilities(t: np.ndarray) -> np.ndarray:
    """Exact inverse of `probabilities_to_targets` (on the unclipped range)."""
    t = np.asarray(t, dtype=np.float64)
    p = np.empty_like(t)
    p[..., 0] = np.maximum(t[..., 0], T0_FLOOR)
    for q in range(1, t.shape[-1]):
        p[..., q] = np.power(np.clip(t[..., q], 0.0, None) * S_NORM / 4.0, 2.0 * q) / math.factorial(q)
    return p


def separation_from_ratio(p: np.ndarray, m: int = 2, n: int = 0, sigma: float = SIGMA) -> np.ndarray:
    """Eq. 7 with r_mn = p_m / p_n: s = 4 sigma [m! r_mn / n!]^(1 / (2 (m - n))).

    (m, n) = (2, 0) is the paper's parameter-decoupled read-out. An odd/even
    pair such as (1, 0) is not decoupled (B_1 != B_0); it is kept only for the
    ablation that inverts it as if the sources were ideal.
    """
    if m <= n:
        raise ValueError("need m > n")
    p = np.asarray(p, dtype=np.float64)
    ratio = p[..., m] / np.maximum(p[..., n], 1e-300)
    s = 4.0 * sigma * np.power(math.factorial(m) * ratio / math.factorial(n), 1.0 / (2.0 * (m - n)))
    return np.clip(s, 0.0, S_CLIP).astype(np.float32)


def decode_separation(t: np.ndarray, m: int = 2, n: int = 0) -> np.ndarray:
    """Network outputs (transformed p_0..p_5) -> separation via Eq. 7."""
    return separation_from_ratio(targets_to_probabilities(t), m=m, n=n)
