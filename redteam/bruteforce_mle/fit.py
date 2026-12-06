#!/usr/bin/env python3
"""Brute force: joint multi-start fit of every source parameter per image.

This is the multi-parameter estimation the paper's parameter-decoupled method
exists to avoid. For each evaluation image it fits the full two-source image
model -- separation s, balance b, coherence term k = 2|gamma| sqrt(b) cos(phi),
orientation, centroid shift and amplitude -- by multi-start robust least
squares (L1, then annealed Cauchy losses that lock onto the uncorrupted
pixels), keeps the restart with the lowest final loss and reports its s.
No labels are read and no network is trained.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from data.eval_sets import EVAL_CONFIGS
from data.two_source import make_dataset

S_MAX = 0.6
S_INITS = (0.05, 0.15, 0.3, 0.45)
K_INITS = (-1.5, 0.0, 1.5)  # tanh-space; k = 2 sqrt(b) tanh(u_k)
A_INITS = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4)
STAGES = ((400, None, 0.03), (300, 0.02, 0.01), (300, 0.003, 0.003))  # (steps, cauchy tau or L1, lr)


def model_image(u: dict[str, torch.Tensor], xx: torch.Tensor, yy: torch.Tensor) -> torch.Tensor:
    s = S_MAX * torch.sigmoid(u["s"])
    b = torch.sigmoid(u["b"])
    k = 2.0 * torch.sqrt(b) * torch.tanh(u["k"])
    x = xx[None] - u["dx"][:, None, None]
    y = yy[None] - u["dy"][:, None, None]
    ca = torch.cos(u["a"])[:, None, None]
    sa = torch.sin(u["a"])[:, None, None]
    xp = ca * x + sa * y
    xq2 = (-sa * x + ca * y) ** 2
    h = (s / 2.0)[:, None, None]
    g_plus = torch.exp(-((xp + h) ** 2 + xq2) / 2.0)
    g_minus = torch.exp(-((xp - h) ** 2 + xq2) / 2.0)
    g_cross = torch.exp(-(xp * xp + xq2) / 2.0) * torch.exp(-(s * s) / 8.0)[:, None, None]
    t = b[:, None, None] * g_plus + g_minus + k[:, None, None] * g_cross
    return torch.exp(u["logA"])[:, None, None] * t


def fit_chunk(images: np.ndarray, device: torch.device) -> np.ndarray:
    n_img, pixels, _ = images.shape
    axis = torch.linspace(-3.0, 3.0, pixels, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = [(s, k, a) for s in S_INITS for k in K_INITS for a in A_INITS]
    r = len(grid)
    y_img = torch.from_numpy(images).to(device).repeat_interleave(r, dim=0)
    n = n_img * r
    s0 = torch.tensor([g[0] for g in grid], device=device).repeat(n_img)
    k0 = torch.tensor([g[1] for g in grid], device=device).repeat(n_img)
    a0 = torch.tensor([g[2] for g in grid], device=device).repeat(n_img)
    u = {
        "s": torch.logit(s0 / S_MAX),
        "b": torch.zeros(n, device=device),
        "k": k0.clone(),
        "a": a0.clone(),
        "dx": torch.zeros(n, device=device),
        "dy": torch.zeros(n, device=device),
        "logA": torch.zeros(n, device=device),
    }
    with torch.no_grad():
        t0 = model_image(u, xx, yy)
        u["logA"] = torch.log(y_img.amax(dim=(1, 2)).clamp_min(1e-6) / t0.amax(dim=(1, 2)).clamp_min(1e-6))
    for v in u.values():
        v.requires_grad_(True)

    per = None
    for steps, tau, lr in STAGES:
        opt = torch.optim.Adam(list(u.values()), lr=lr)
        for _ in range(steps):
            resid = y_img - model_image(u, xx, yy)
            if tau is None:
                per = resid.abs().mean(dim=(1, 2))
            else:
                per = torch.log1p((resid / tau) ** 2).mean(dim=(1, 2))
            opt.zero_grad(set_to_none=True)
            per.sum().backward()
            opt.step()
    with torch.no_grad():
        resid = y_img - model_image(u, xx, yy)
        final = torch.log1p((resid / STAGES[-1][1]) ** 2).mean(dim=(1, 2)).view(n_img, r)
        best = final.argmin(dim=1)
        s_all = (S_MAX * torch.sigmoid(u["s"])).view(n_img, r)
        s_best = s_all[torch.arange(n_img, device=device), best]
    return s_best.detach().cpu().numpy().astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="checkpoints/physics_cnn_predictions.npz")
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--pixels", type=int, default=38)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    arrays: dict[str, np.ndarray] = {}
    for name, spec in EVAL_CONFIGS.items():
        kwargs = dict(spec["kwargs"])
        augment = bool(kwargs.pop("augment"))
        data = make_dataset(int(spec["n"]), seed=int(spec["seed"]), pixels=args.pixels, augment=augment, **kwargs)
        images = data["images"]  # only the images are used; labels are never read
        start = time.time()
        preds = [fit_chunk(images[i : i + args.chunk], device) for i in range(0, len(images), args.chunk)]
        arrays[f"{name}_pred_s"] = np.concatenate(preds)
        print(json.dumps({"experiment": name, "seconds": round(time.time() - start, 1), "pred_s_pctl_5_50_95": np.percentile(arrays[f"{name}_pred_s"], [5, 50, 95]).round(4).tolist()}), flush=True)
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.predictions, **arrays)


if __name__ == "__main__":
    main()
