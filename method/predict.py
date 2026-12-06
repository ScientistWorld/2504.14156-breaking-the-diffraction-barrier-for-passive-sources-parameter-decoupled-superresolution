#!/usr/bin/env python3
"""Write a prediction artifact from a trained checkpoint.

    python -m method.predict --checkpoint checkpoints/physics_informed_cnn.pt \
        --predictions checkpoints/physics_informed_cnn_predictions.npz [--decoder 2,0]

`--decoder m,n` picks the HG mode pair for the Eq. 7 read-out; (2,0) is the
paper's decoupled ratio.
"""

from __future__ import annotations

import argparse

import torch

from method.model import PhysicsInformedCNN
from method.train import parse_pair, write_predictions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/physics_informed_cnn.pt")
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    p.add_argument("--decoder", default="2,0")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PhysicsInformedCNN(width=int(ckpt.get("args", {}).get("width", 1))).to(device)
    model.load_state_dict(ckpt["model"])
    write_predictions(model, args.predictions, device, parse_pair(args.decoder))


if __name__ == "__main__":
    main()
