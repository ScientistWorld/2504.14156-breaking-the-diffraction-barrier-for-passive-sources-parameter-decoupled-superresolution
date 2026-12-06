#!/usr/bin/env python3
"""Train the physics-informed CNN (paper Methods 4.2) and write prediction artifacts.

Training images come from the public generator (data/two_source.py) with all
source parameters randomized (|gamma|, b, phi, separation, orientation,
centroid shift, photon budget) and with background-brightening and photon-loss
pixel corruption. The corruption covers the levels the paper tests (Fig. 2e-h,
up to 1,400 of the 1,444 pixels): a share `--heavy-fraction` (0.3) of the
200,000 training images uses the generator's "heavy" corruption mode, the rest
its "standard" mode. The six sigmoid outputs are trained on the HG mode
probabilities p_0..p_5 of Eq. 5 (through the transform in method/hg.py), and
the separation is read out from the decoupled ratio p_2 / p_0 with Eq. 7.

Loss: binary cross-entropy between each sigmoid output and its target in
[0, 1] (the standard loss for sigmoid outputs; its gradient does not vanish
when an output saturates, so training cannot freeze with every output stuck
at 0 or 1). Sub-diffraction images get extra weight. `--loss smoothl1` keeps
the earlier smooth-L1-on-sigmoid loss for comparison.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.inputs import load_inputs, save_predictions
from data.two_source import make_dataset
from method.hg import decode_separation, mode_probabilities, probabilities_to_targets
from method.model import PhysicsInformedCNN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-samples", type=int, default=200000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=1, help="multiplies every layer's width")
    p.add_argument("--cosine", action="store_true", help="cosine learning-rate decay")
    p.add_argument("--heavy-fraction", type=float, default=0.3, help="share of training images with heavy corruption")
    p.add_argument("--loss", choices=["bce", "smoothl1"], default="bce", help="per-output loss on the six sigmoid outputs")
    p.add_argument("--decoder", default="2,0", help="mode pair (m,n) for the Eq. 7 read-out")
    p.add_argument("--checkpoint", default="checkpoints/physics_informed_cnn.pt")
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    return p.parse_args()


def parse_pair(text: str) -> tuple[int, int]:
    m, n = (int(v) for v in text.split(","))
    return m, n


def build_training_set(args: argparse.Namespace) -> dict[str, np.ndarray]:
    n_heavy = int(round(args.train_samples * args.heavy_fraction))
    parts = [make_dataset(args.train_samples - n_heavy, seed=args.seed, corruption="standard", sources="full")]
    if n_heavy > 0:
        parts.append(make_dataset(n_heavy, seed=args.seed + 1000, corruption="heavy", sources="full"))
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def targets_for(data: dict[str, np.ndarray]) -> np.ndarray:
    p = mode_probabilities(data["separation"], data["gamma_abs"], data["balance"], data["phase"])
    return probabilities_to_targets(p)


@torch.no_grad()
def predict_modes(model: PhysicsInformedCNN, images: np.ndarray, device: torch.device, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[start : start + batch][:, None])).to(device)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def fidelity(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(pred - true) / np.maximum(pred + true, 1e-8)


def write_predictions(model: PhysicsInformedCNN, out_path: str, device: torch.device, decoder: tuple[int, int] = (2, 0)) -> None:
    arrays = {}
    for split in ("dev", "test"):
        modes = predict_modes(model, load_inputs(split), device)
        arrays[f"{split}_pred_s"] = decode_separation(modes, *decoder)
        arrays[f"{split}_modes"] = modes.astype(np.float32)
    save_predictions(
        out_path,
        arrays.pop("dev_pred_s"),
        arrays.pop("test_pred_s"),
        decoder=np.asarray(decoder),
        **arrays,
    )
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    args = parse_args()
    decoder = parse_pair(args.decoder)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    train = build_training_set(args)
    val = make_dataset(args.val_samples, seed=args.seed + 1, corruption="standard", sources="full")
    print(json.dumps({"data_seconds": round(time.time() - t0, 1), "train_images": int(len(train["images"]))}), flush=True)

    x_train = torch.from_numpy(train["images"][:, None]).to(device)
    y_train = torch.from_numpy(targets_for(train)).to(device)
    s_train = torch.from_numpy(train["separation"]).to(device)
    n_train = x_train.shape[0]
    del train

    model = PhysicsInformedCNN(width=args.width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = (n_train + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch) if args.cosine else None
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    history = []
    best = {"metric": -float("inf"), "epoch": 0, "state": None}
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(n_train, generator=gen).to(device)
        total = 0.0
        for start in range(0, n_train, args.batch_size):
            idx = order[start : start + args.batch_size]
            xb, yb, sb = x_train[idx], y_train[idx], s_train[idx]
            logits = model.logits(xb)
            if args.loss == "bce":
                per_sample = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction="none").mean(dim=1)
            else:
                per_sample = torch.nn.functional.smooth_l1_loss(torch.sigmoid(logits), yb, reduction="none").mean(dim=1)
            # Keep sub-diffraction examples visible in the six-mode regression loss.
            weight = 1.0 + 2.0 * (1.0 - torch.clamp(sb / 0.5, min=0.0, max=1.0))
            loss = (per_sample * weight).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            total += float(loss.detach()) * xb.shape[0]
        s_val = val["separation"]
        f_val = fidelity(decode_separation(predict_modes(model, val["images"], device), *decoder), s_val)
        metrics = {
            "epoch": epoch + 1,
            "train_loss": total / n_train,
            "val_mean_fidelity": float(f_val.mean()),
            "val_fidelity_s_ge_006": float(f_val[s_val >= 0.06].mean()),
            "val_low_s_fidelity": float(f_val[s_val < 0.1].mean()),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["val_fidelity_s_ge_006"] > best["metric"]:
            best = {
                "metric": metrics["val_fidelity_s_ge_006"],
                "epoch": epoch + 1,
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
            }

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    ckpt = Path(args.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "args": vars(args), "history": history, "best_epoch": best["epoch"], "best_metric": best["metric"]},
        ckpt,
    )
    print(json.dumps({"selected_epoch": best["epoch"], "selected_val_fidelity_s_ge_006": best["metric"]}), flush=True)
    write_predictions(model, args.predictions, device, decoder)


if __name__ == "__main__":
    main()
