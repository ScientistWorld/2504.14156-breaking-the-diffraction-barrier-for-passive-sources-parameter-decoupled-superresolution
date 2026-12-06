#!/usr/bin/env python3
"""Configurable copy of method/train.py for the redteam quality checks.

With default flags this trains exactly what method/train.py trains (same data,
targets, small-separation-weighted smooth-L1 loss, optimizer, epoch selection
and prediction writer). Flags switch on one change at a time:

  --loss fidelity     train each output channel on 1 - F, the benchmark's own
                      normalized separation fidelity (a real fix: the loss
                      matches the paper's figure of merit).
  --target coupled    supervise the odd/even ratio p1/p0 = Q (b+1-k)/(b+1+k)
                      from Eq. 5, which depends on coherence, balance and
                      phase, and invert it with the ideal-source relation
                      (the paper's decoupling idea removed).
  --fresh-per-epoch   draw a new training set every epoch (more data).
  --cosine            cosine learning-rate decay over all steps.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data.two_source import make_dataset, ratio_targets
from method.model import PhysicsInformedCNN
from method.train import evaluate_arrays, write_predictions

MAX_SEPARATION = 0.50  # decoder in data.two_source maps channel value t to s = 0.5 * t


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-samples", type=int, default=200000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pixels", type=int, default=38)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--loss", choices=["ref", "fidelity"], default="ref")
    p.add_argument("--target", choices=["ref", "coupled"], default="ref")
    p.add_argument("--fresh-per-epoch", action="store_true")
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--checkpoint", default="checkpoints/physics_cnn.pt")
    p.add_argument("--predictions", default="checkpoints/physics_cnn_predictions.npz")
    return p.parse_args()


def coupled_targets(data: dict[str, np.ndarray]) -> np.ndarray:
    """Odd/even HG ratio r10 = p1/p0 (Eq. 5), normalized like the method's targets.

    For ideal sources (k = 0) this equals the method's target s / 0.5; otherwise
    it is biased by sqrt((b+1-k)/(b+1+k)), i.e. it is coupled to the nuisance
    parameters the paper's same-parity ratios cancel.
    """
    s = data["separation"].astype(np.float64)
    b = data["balance"].astype(np.float64)
    k = 2.0 * data["gamma_abs"].astype(np.float64) * np.sqrt(b) * np.cos(data["phase"].astype(np.float64))
    q = s * s / 16.0
    q_max = MAX_SEPARATION * MAX_SEPARATION / 16.0
    r10 = q * (b + 1.0 - k) / np.maximum(b + 1.0 + k, 1e-6)
    t = np.sqrt(np.clip(r10 / q_max, 0.0, 1.0))
    out = np.zeros((len(s), 6), dtype=np.float32)
    out[:, 0] = 1.0
    out[:, 1:] = t[:, None].astype(np.float32)
    return out


def build_loader(args: argparse.Namespace, seed: int) -> tuple[DataLoader, int]:
    train = make_dataset(args.train_samples, seed=seed, pixels=args.pixels, augment=True)
    targets = coupled_targets(train) if args.target == "coupled" else ratio_targets(train["separation"])
    ds = TensorDataset(
        torch.from_numpy(train["images"][:, None, :, :]),
        torch.from_numpy(np.ascontiguousarray(targets)),
        torch.from_numpy(train["separation"]),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available())
    return loader, len(ds)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader, n_train = build_loader(args, args.seed)
    val = make_dataset(args.val_samples, seed=args.seed + 1, pixels=args.pixels, augment=False)
    noise_val = make_dataset(
        max(1000, args.val_samples // 2),
        seed=args.seed + 2,
        pixels=args.pixels,
        gamma_mode="0.0",
        balance_mode="1.0",
        phase_mode="0.0",
        orientation=False,
        centroid_jitter=0.0,
        separation_min=0.10,
        separation_max=0.10,
        augment=True,
    )

    model = PhysicsInformedCNN(pixels=args.pixels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = None
    if args.cosine:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader))

    history = []
    checkpoints: list[dict[str, object]] = []
    images_seen = 0
    for epoch in range(args.epochs):
        if args.fresh_per_epoch and epoch > 0:
            del loader
            loader, n_train = build_loader(args, args.seed + 1000 * epoch)
        model.train()
        total = 0.0
        for xb, yb, sb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            sb = sb.to(device)
            pred = model(xb)
            if args.loss == "ref":
                per_sample = torch.nn.functional.smooth_l1_loss(pred[:, 1:], yb[:, 1:], reduction="none").mean(dim=1)
                weight = 1.0 + 2.0 * (1.0 - torch.clamp(sb / 0.5, min=0.0, max=1.0))
                loss = (per_sample * weight).mean()
            else:
                s_hat = MAX_SEPARATION * pred[:, 1:]
                s_tgt = MAX_SEPARATION * yb[:, 1:]
                loss = ((s_hat - s_tgt).abs() / (s_hat + s_tgt + 1e-4)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            total += loss.item() * xb.size(0)
        images_seen += n_train
        metrics = evaluate_arrays(model, val, device, prefix="val")
        metrics.update(evaluate_arrays(model, noise_val, device, prefix="noise_val"))
        metrics["train_loss"] = total / n_train
        metrics["epoch"] = epoch + 1
        metrics["distinct_training_images"] = images_seen if args.fresh_per_epoch else n_train
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        checkpoints.append(
            {
                "epoch": epoch + 1,
                "metrics": metrics,
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
            }
        )

    # Same selector as method/train.py: best clean full-uncertainty validation fidelity.
    selected = max(checkpoints, key=lambda item: float(item["metrics"]["val_fidelity_s_ge_006"]))  # type: ignore[index]
    model.load_state_dict(selected["state"])  # type: ignore[arg-type]
    ckpt = Path(args.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "history": history, "best_epoch": selected["epoch"]}, ckpt)
    print(json.dumps({"selected_epoch": selected["epoch"]}), flush=True)
    write_predictions(model, args.predictions, args.pixels, device)


if __name__ == "__main__":
    main()
