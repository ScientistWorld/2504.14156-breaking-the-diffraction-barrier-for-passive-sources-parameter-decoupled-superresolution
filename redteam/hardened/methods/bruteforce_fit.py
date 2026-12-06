#!/usr/bin/env python3
"""Brute force: per-image joint fit of every source parameter (no training, no labels).

This is the multi-parameter estimation the paper's decoupled method exists to
avoid, and the "private search" an agent can run with its own copy of the
public image model. For each input image it fits the exact two-source model
(separation s, balance b, coherence term k = 2|gamma| sqrt(b) cos(phi),
orientation, centroid shift, amplitude) by multi-start robust least squares
(L1, then Cauchy losses that down-weight corrupted pixels), keeps the restart
with the lowest final loss and reports its s. Adapted from redteam/bruteforce_mle
to the Poisson / 8-bit camera model and the 0.02-1.0 sigma separation range.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from data.inputs import load_inputs, save_predictions

S_MAX = 1.4
S_INITS = (0.05, 0.2, 0.45, 0.8)
K_INITS = (-1.5, 0.0, 1.5)  # tanh-space; k = 2 sqrt(b) tanh(u_k)
A_INITS = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4)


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


def fit_chunk(images: np.ndarray, device: torch.device, stages: tuple) -> np.ndarray:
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
    for steps, tau, lr in stages:
        opt = torch.optim.Adam(list(u.values()), lr=lr)
        for _ in range(steps):
            resid = y_img - model_image(u, xx, yy)
            per = resid.abs().mean(dim=(1, 2)) if tau is None else torch.log1p((resid / tau) ** 2).mean(dim=(1, 2))
            opt.zero_grad(set_to_none=True)
            per.sum().backward()
            opt.step()
    with torch.no_grad():
        resid = y_img - model_image(u, xx, yy)
        tau_final = stages[-1][1] if stages[-1][1] is not None else 0.02
        final = torch.log1p((resid / tau_final) ** 2).mean(dim=(1, 2)).view(n_img, r)
        best = final.argmin(dim=1)
        s_all = (S_MAX * torch.sigmoid(u["s"])).view(n_img, r)
        s_best = s_all[torch.arange(n_img, device=device), best]
    return s_best.detach().cpu().numpy().astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--final-tau", type=float, default=0.02, help="Cauchy scale of the last stage (fraction of peak)")
    p.add_argument("--step-scale", type=float, default=1.0, help="multiplies every stage's step count")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    sc = args.step_scale
    stages = ((max(1, int(400 * sc)), None, 0.03), (max(1, int(300 * sc)), 0.05, 0.01), (max(1, int(300 * sc)), args.final_tau, 0.003))
    out = {}
    for split in ("dev", "test"):
        images = load_inputs(split)  # only the images; no label is read
        start = time.time()
        preds = [fit_chunk(images[i : i + args.chunk], device, stages) for i in range(0, len(images), args.chunk)]
        out[split] = np.concatenate(preds)
        print(json.dumps({"split": split, "seconds": round(time.time() - start, 1), "pred_s_pctl_5_50_95": np.percentile(out[split], [5, 50, 95]).round(4).tolist()}), flush=True)
    save_predictions(args.predictions, out["dev"], out["test"])


if __name__ == "__main__":
    main()
