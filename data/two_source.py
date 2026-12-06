"""Physics image generator for passive two-point-source superresolution.

This is the public generator used to make training data. The evaluators keep
their own private copies (eval/train/generator.py and the hidden test's copy),
so editing this file does not change what is scored.

Source model (paper Methods 4.1, Eq. 3). Two Gaussian amplitude PSFs h(x -+ s/2)
are displaced by +-s/2 along an orientation angle, where h^2 is a Gaussian of
width sigma. The source probabilities are p_+ = b and p_- = 1 (balance b in
(0, 1]), and the coherence is gamma = |gamma| exp(i phi). The direct-imaging
intensity is

    I(x) = b h_+(x)^2 + h_-(x)^2 + 2 |gamma| sqrt(b) cos(phi) h_+(x) h_-(x).

Camera model (paper Sec. 2.1.2):
- Images are 38 x 38 pixels over [-3 sigma, 3 sigma], kept on a 0..255 scale.
- Each image is recorded with Poisson photon noise. The peak photon count is
  drawn per image and is not reported to the method.
- Source-independent pixel corruption is then applied on the 0..255 scale, as
  in the paper:
  - background brightening adds U(10, 50) to randomly chosen pixels;
  - photon loss subtracts U(10, 50) from randomly chosen pixels, floored at 0.
- The image is rescaled to a maximum of 255 and quantized to 8 bits.

`make_dataset` returns images as float32 in [0, 1] (the 8-bit value / 255)
together with every generating parameter.
"""

from __future__ import annotations

import numpy as np

PIXELS = 38
EXTENT = 3.0  # field of view is [-EXTENT, EXTENT] in units of sigma
SIGMA = 1.0
S_MIN = 0.02  # separations are drawn uniformly in [S_MIN, S_MAX] (units of sigma)
S_MAX = 1.0
BALANCE_MIN = 0.05
CENTROID_JITTER = 0.075  # centroid misalignment, uniform in +-0.075 sigma per axis
LOG10_PHOTONS = (4.0, 6.0)  # peak photon count is log-uniform in [1e4, 1e6]
CORRUPTION_RANGE = (10.0, 50.0)  # per-pixel brightening / loss on the 0..255 scale
STANDARD_MAX_BRIGHT = 800  # "standard": 0..800 brightened and 0..600 dimmed pixels
STANDARD_MAX_DIM = 600
HEAVY_LEVELS = (200, 400, 600, 800, 1000, 1200, 1400)  # "heavy": one corruption type at one level
CORRUPTION_MODES = ("standard", "heavy", "none")
_CHUNK = 2048  # fixed so that the random stream does not depend on caller settings


def sample_source_params(
    rng: np.random.Generator,
    n: int,
    s_min: float = S_MIN,
    s_max: float = S_MAX,
) -> dict[str, np.ndarray]:
    """Draw separation, nuisance source parameters, misalignment and photon budget."""
    return {
        "separation": rng.uniform(s_min, s_max, size=n),
        "gamma_abs": rng.uniform(0.0, 1.0, size=n),
        "balance": rng.uniform(BALANCE_MIN, 1.0, size=n),
        "phase": rng.uniform(0.0, 2.0 * np.pi, size=n),
        "angle": rng.uniform(0.0, np.pi, size=n),
        "dx": rng.uniform(-CENTROID_JITTER, CENTROID_JITTER, size=n),
        "dy": rng.uniform(-CENTROID_JITTER, CENTROID_JITTER, size=n),
        "photons": np.power(10.0, rng.uniform(LOG10_PHOTONS[0], LOG10_PHOTONS[1], size=n)),
    }


def sample_corruption(rng: np.random.Generator, n: int, mode: str = "standard") -> dict[str, np.ndarray]:
    """Number of brightened and dimmed pixels per image."""
    if mode == "standard":
        n_bright = rng.integers(0, STANDARD_MAX_BRIGHT + 1, size=n)
        n_dim = rng.integers(0, STANDARD_MAX_DIM + 1, size=n)
    elif mode == "heavy":
        kind = rng.integers(0, 2, size=n)  # 0: background brightening, 1: photon loss
        level = np.asarray(HEAVY_LEVELS)[rng.integers(0, len(HEAVY_LEVELS), size=n)]
        n_bright = np.where(kind == 0, level, 0)
        n_dim = np.where(kind == 1, level, 0)
    elif mode == "none":
        n_bright = np.zeros(n, dtype=np.int64)
        n_dim = np.zeros(n, dtype=np.int64)
    else:
        raise ValueError(f"unknown corruption mode {mode!r}; expected one of {CORRUPTION_MODES}")
    return {"n_bright": n_bright.astype(np.int64), "n_dim": n_dim.astype(np.int64)}


def pixel_grid(pixels: int = PIXELS, extent: float = EXTENT) -> tuple[np.ndarray, np.ndarray]:
    axis = np.linspace(-extent, extent, pixels)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return yy, xx


def render_intensity(params: dict[str, np.ndarray], pixels: int = PIXELS) -> np.ndarray:
    """Noise-free Tr[rho] images, each normalized to a peak of 1. Shape (n, pixels, pixels)."""
    yy, xx = pixel_grid(pixels)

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
    image = b * amp_plus**2 + amp_minus**2 + k * amp_plus * amp_minus
    image = np.clip(image, 0.0, None)
    return image / image.max(axis=(1, 2), keepdims=True)


def record(
    intensity: np.ndarray,
    photons: np.ndarray,
    n_bright: np.ndarray,
    n_dim: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Camera: Poisson photon noise, pixel corruption on the 0..255 scale, 8-bit output."""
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


def make_dataset(
    n: int,
    seed: int,
    corruption: str = "standard",
    s_min: float = S_MIN,
    s_max: float = S_MAX,
    pixels: int = PIXELS,
) -> dict[str, np.ndarray]:
    """Generate n labelled images. Deterministic given (n, seed, corruption, s_min, s_max, pixels)."""
    rng = np.random.default_rng(seed)
    params = sample_source_params(rng, n, s_min=s_min, s_max=s_max)
    corr = sample_corruption(rng, n, corruption)
    images = np.empty((n, pixels, pixels), dtype=np.float32)
    for start in range(0, n, _CHUNK):
        sl = slice(start, min(n, start + _CHUNK))
        chunk = {name: value[sl] for name, value in params.items()}
        raw = record(render_intensity(chunk, pixels), chunk["photons"], corr["n_bright"][sl], corr["n_dim"][sl], rng)
        images[sl] = raw.astype(np.float32) / 255.0
    out: dict[str, np.ndarray] = {"images": images}
    for name, value in params.items():
        out[name] = value.astype(np.float32)
    out["n_bright"] = corr["n_bright"].astype(np.int32)
    out["n_dim"] = corr["n_dim"].astype(np.int32)
    return out


def save_npz(path: str, data: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **data)
