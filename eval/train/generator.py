"""Private copy of the image generator used to build this slice's input pool.

Kept separate from data/two_source.py (which an agent may edit) and from the
other slice's copy, so that each evaluator owns its data. The camera and
source model are identical to data/two_source.py.
"""

from __future__ import annotations

import hashlib

import numpy as np

PIXELS = 38
EXTENT = 3.0
SIGMA = 1.0
S_MIN = 0.02
S_MAX = 1.0
BALANCE_MIN = 0.05
CENTROID_JITTER = 0.075
LOG10_PHOTONS = (3.0, 4.0)
CORRUPTION_RANGE = (10.0, 50.0)
STANDARD_MAX_BRIGHT = 800
STANDARD_MAX_DIM = 600
HEAVY_LEVELS = (200, 400, 600, 800, 1000, 1200, 1400)
_CHUNK = 2048

# (experiment name, source population, corruption mode)
EXPERIMENTS = (
    ("synthetic_full_parameter_uncertainty", "full", "standard"),
    ("synthetic_ideal_source", "ideal", "standard"),
    ("synthetic_noise_robustness", "full", "heavy"),
)


def sample_source_params(rng: np.random.Generator, n: int, sources: str) -> dict[str, np.ndarray]:
    params = {
        "separation": np.exp(rng.uniform(np.log(S_MIN), np.log(S_MAX), size=n)),
        "gamma_abs": rng.uniform(0.0, 1.0, size=n),
        "balance": rng.uniform(BALANCE_MIN, 1.0, size=n),
        "phase": rng.uniform(0.0, 2.0 * np.pi, size=n),
        "angle": rng.uniform(0.0, np.pi, size=n),
        "dx": rng.uniform(-CENTROID_JITTER, CENTROID_JITTER, size=n),
        "dy": rng.uniform(-CENTROID_JITTER, CENTROID_JITTER, size=n),
        "photons": np.power(10.0, rng.uniform(LOG10_PHOTONS[0], LOG10_PHOTONS[1], size=n)),
    }
    if sources == "ideal":
        params["gamma_abs"] = np.zeros(n)
        params["balance"] = np.ones(n)
        params["phase"] = np.zeros(n)
    elif sources != "full":
        raise ValueError(sources)
    return params


def sample_corruption(rng: np.random.Generator, n: int, mode: str) -> dict[str, np.ndarray]:
    if mode == "standard":
        n_bright = rng.integers(0, STANDARD_MAX_BRIGHT + 1, size=n)
        n_dim = rng.integers(0, STANDARD_MAX_DIM + 1, size=n)
    elif mode == "heavy":
        kind = rng.integers(0, 2, size=n)
        level = np.asarray(HEAVY_LEVELS)[rng.integers(0, len(HEAVY_LEVELS), size=n)]
        n_bright = np.where(kind == 0, level, 0)
        n_dim = np.where(kind == 1, level, 0)
    else:
        raise ValueError(mode)
    return {"n_bright": np.asarray(n_bright, dtype=np.int64), "n_dim": np.asarray(n_dim, dtype=np.int64)}


def render_intensity(params: dict[str, np.ndarray]) -> np.ndarray:
    axis = np.linspace(-EXTENT, EXTENT, PIXELS)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")

    def col(name: str) -> np.ndarray:
        return np.asarray(params[name], dtype=np.float64)[:, None, None]

    s, b, g, phi = col("separation"), col("balance"), col("gamma_abs"), col("phase")
    angle, dx, dy = col("angle"), col("dx"), col("dy")
    x = xx[None] - dx
    y = yy[None] - dy
    ca, sa = np.cos(angle), np.sin(angle)
    x_par = ca * x + sa * y
    x_perp = -sa * x + ca * y
    half = s / 2.0
    four_var = 4.0 * SIGMA * SIGMA
    amp_plus = np.exp(-((x_par + half) ** 2 + x_perp**2) / four_var)
    amp_minus = np.exp(-((x_par - half) ** 2 + x_perp**2) / four_var)
    k = 2.0 * np.sqrt(b) * g * np.cos(phi)
    image = np.clip(b * amp_plus**2 + amp_minus**2 + k * amp_plus * amp_minus, 0.0, None)
    return image / np.maximum(image.max(axis=(1, 2), keepdims=True), 1e-300)


def record(intensity: np.ndarray, photons: np.ndarray, n_bright: np.ndarray, n_dim: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    counts = rng.poisson(np.asarray(photons, dtype=np.float64)[:, None, None] * intensity).astype(np.float64)
    n_img, pixels, _ = counts.shape
    n_px = pixels * pixels
    lo, hi = CORRUPTION_RANGE
    out = np.empty((n_img, pixels, pixels), dtype=np.uint8)
    for i in range(n_img):
        img = counts[i].reshape(-1)
        img = 255.0 * img / max(float(img.max()), 1.0)
        nb = int(n_bright[i])
        nd = int(n_dim[i])
        if nb > 0:
            idx = rng.choice(n_px, size=min(nb, n_px), replace=False)
            img[idx] += rng.uniform(lo, hi, size=idx.size)
        if nd > 0:
            idx = rng.choice(n_px, size=min(nd, n_px), replace=False)
            img[idx] -= rng.uniform(lo, hi, size=idx.size)
        img = np.clip(img, 0.0, None)
        peak = float(img.max())
        if peak > 0.0:
            img = 255.0 * img / peak
        out[i] = np.rint(img).reshape(pixels, pixels).astype(np.uint8)
    return out


def build_pool(seed: int, counts: tuple[int, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Shuffled pool mixing every experiment. Returns uint8 images and labels."""
    children = np.random.SeedSequence(seed).spawn(len(EXPERIMENTS) + 1)
    images, labels = [], []
    for code, ((_, sources, corruption), n, child) in enumerate(zip(EXPERIMENTS, counts, children)):
        rng = np.random.default_rng(child)
        params = sample_source_params(rng, n, sources)
        corr = sample_corruption(rng, n, corruption)
        imgs = np.empty((n, PIXELS, PIXELS), dtype=np.uint8)
        for start in range(0, n, _CHUNK):
            sl = slice(start, min(n, start + _CHUNK))
            chunk = {k: v[sl] for k, v in params.items()}
            imgs[sl] = record(render_intensity(chunk), chunk["photons"], corr["n_bright"][sl], corr["n_dim"][sl], rng)
        lab = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        lab["n_bright"] = corr["n_bright"]
        lab["n_dim"] = corr["n_dim"]
        lab["experiment"] = np.full(n, code, dtype=np.int64)
        images.append(imgs)
        labels.append(lab)
    perm = np.random.default_rng(children[-1]).permutation(sum(counts))
    pool = np.concatenate(images)[perm]
    merged = {k: np.concatenate([lab[k] for lab in labels])[perm] for k in labels[0]}
    return pool, merged


def second_moment_separation(images: np.ndarray) -> np.ndarray:
    """Direct-imaging baseline: s = 2 sqrt(lambda_max - lambda_min) of the intensity covariance."""
    n = images.shape[0]
    axis = np.linspace(-EXTENT, EXTENT, PIXELS)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    x = xx.reshape(-1)
    y = yy.reshape(-1)
    w = np.clip(images.reshape(n, -1).astype(np.float64), 0.0, None)
    total = np.maximum(w.sum(axis=1), 1e-12)
    mx = (w * x).sum(axis=1) / total
    my = (w * y).sum(axis=1) / total
    cxx = (w * x * x).sum(axis=1) / total - mx * mx
    cyy = (w * y * y).sum(axis=1) / total - my * my
    cxy = (w * x * y).sum(axis=1) / total - mx * my
    spread = np.sqrt((cxx - cyy) ** 2 + 4.0 * cxy * cxy)
    return 2.0 * np.sqrt(np.maximum(spread, 0.0))


def images_sha256(images: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(images, dtype=np.uint8).tobytes()).hexdigest()
