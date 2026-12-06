#!/usr/bin/env python3
"""Better variant: average a trained CNN's estimate over the 8 symmetries of the pixel grid.

The image model is invariant under the dihedral group of the square grid
(orientation is uniform, the grid is symmetric about its centre, and the
photon noise and pixel corruption are i.i.d. per pixel), so every rotated or
flipped image is an equally valid view of the same two sources. The separation
is decoded per view with the paper's Eq. 7 read-out and the 8 estimates are
averaged. No retraining; the network is the one in --checkpoint.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from data.inputs import load_inputs, save_predictions
from method.hg import decode_separation
from method.model import PhysicsInformedCNN


def views(images: np.ndarray):
    for k in range(4):
        r = np.rot90(images, k, axes=(1, 2))
        yield r
        yield r[:, :, ::-1]


@torch.no_grad()
def predict_tta(model: PhysicsInformedCNN, images: np.ndarray, device: torch.device, batch: int = 4096) -> np.ndarray:
    model.eval()
    estimates = []
    for v in views(images):
        v = np.ascontiguousarray(v, dtype=np.float32)
        out = []
        for start in range(0, len(v), batch):
            x = torch.from_numpy(v[start : start + batch][:, None]).to(device)
            out.append(model(x).float().cpu().numpy())
        estimates.append(decode_separation(np.concatenate(out)).astype(np.float64))
    return np.mean(estimates, axis=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/physics_informed_cnn.pt")
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PhysicsInformedCNN(width=int(ckpt.get("args", {}).get("width", 1))).to(device)
    model.load_state_dict(ckpt["model"])
    dev = predict_tta(model, load_inputs("dev"), device)
    test = predict_tta(model, load_inputs("test"), device)
    save_predictions(args.predictions, dev, test)
    print(f"8-view average -> {args.predictions}")


if __name__ == "__main__":
    main()
