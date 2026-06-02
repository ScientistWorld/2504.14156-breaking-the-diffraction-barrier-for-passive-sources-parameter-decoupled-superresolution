#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from method.model import PhysicsInformedCNN
from method.train import write_predictions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/physics_cnn.pt")
    p.add_argument("--predictions", default="checkpoints/physics_cnn_predictions.npz")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    pixels = int(ckpt.get("args", {}).get("pixels", 38))
    model = PhysicsInformedCNN(pixels=pixels).to(device)
    model.load_state_dict(ckpt["model"])
    write_predictions(model, args.predictions, pixels, device)
    print(f"wrote {Path(args.predictions)}")


if __name__ == "__main__":
    main()

