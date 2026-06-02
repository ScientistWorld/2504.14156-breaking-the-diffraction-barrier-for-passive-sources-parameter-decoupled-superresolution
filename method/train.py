#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data.two_source import make_dataset, separation_from_ratio_targets
from method.model import PhysicsInformedCNN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-samples", type=int, default=200000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pixels", type=int, default=38)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--checkpoint", default="checkpoints/physics_cnn.pt")
    p.add_argument("--predictions", default="checkpoints/physics_cnn_predictions.npz")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = make_dataset(args.train_samples, seed=args.seed, pixels=args.pixels, augment=True)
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
    train_ds = TensorDataset(
        torch.from_numpy(train["images"][:, None, :, :]),
        torch.from_numpy(train["ratio_targets"]),
        torch.from_numpy(train["separation"]),
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available())

    model = PhysicsInformedCNN(pixels=args.pixels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    best_metric = -float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for xb, yb, sb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            sb = sb.to(device)
            pred = model(xb)
            per_sample_loss = (pred[:, 1:] - yb[:, 1:]).pow(2).mean(dim=1)
            # The superresolution claim lives at sub-diffraction separations,
            # so keep those examples visible in the six-ratio regression loss.
            small_sep_weight = 1.0 + 2.0 * (1.0 - torch.clamp(sb / 0.5, min=0.0, max=1.0))
            loss = (per_sample_loss * small_sep_weight).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        val_metrics = evaluate_arrays(model, val, device, prefix="val")
        val_metrics.update(evaluate_arrays(model, noise_val, device, prefix="noise_val"))
        # Select by the primary paper claim: fidelity under full source-parameter
        # uncertainty. The noisy fixed-separation split is logged as a diagnostic
        # because over-weighting it selected weaker main-claim checkpoints.
        val_metrics["selection_metric"] = val_metrics["val_fidelity_s_ge_006"]
        val_metrics["train_loss"] = total / len(train_ds)
        val_metrics["epoch"] = epoch + 1
        history.append(val_metrics)
        print(json.dumps(val_metrics), flush=True)
        if val_metrics["selection_metric"] > best_metric:
            best_metric = val_metrics["selection_metric"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt = Path(args.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "history": history, "best_epoch": best_epoch, "best_metric": best_metric}, ckpt)
    print(json.dumps({"selected_epoch": best_epoch, "selected_metric": best_metric}), flush=True)
    write_predictions(model, args.predictions, args.pixels, device)


def evaluate_arrays(model: PhysicsInformedCNN, data: dict[str, np.ndarray], device: torch.device, prefix: str = "val") -> dict[str, float]:
    model.eval()
    preds = []
    with torch.no_grad():
        images = torch.from_numpy(data["images"][:, None, :, :])
        for start in range(0, len(images), 512):
            preds.append(model(images[start : start + 512].to(device)).cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    s_pred = separation_from_ratio_targets(pred)
    s_true = data["separation"]
    fidelity = 1.0 - np.abs(s_pred - s_true) / np.maximum(s_pred + s_true, 1e-8)
    return {
        f"{prefix}_fidelity_mean": float(np.mean(fidelity)),
        f"{prefix}_fidelity_s_ge_006": float(np.mean(fidelity[s_true >= 0.06])),
        f"{prefix}_mae": float(np.mean(np.abs(s_pred - s_true))),
        f"{prefix}_pred_s_mean": float(np.mean(s_pred)),
        f"{prefix}_pred_s_min": float(np.min(s_pred)),
        f"{prefix}_pred_s_max": float(np.max(s_pred)),
    }


def write_predictions(model: PhysicsInformedCNN, out_path: str, pixels: int, device: torch.device) -> None:
    configs = {
        "full_parameter_uncertainty": dict(gamma_mode="random", balance_mode="random", phase_mode="random", orientation=True, centroid_jitter=0.075),
        "ideal_source": dict(gamma_mode="0.0", balance_mode="1.0", phase_mode="0.0", orientation=False, centroid_jitter=0.0),
        "noise_robust_s010": dict(gamma_mode="0.0", balance_mode="1.0", phase_mode="0.0", orientation=False, centroid_jitter=0.0, separation_min=0.10, separation_max=0.10),
    }
    arrays = {}
    model.eval()
    for name, kwargs in configs.items():
        data = make_dataset(3000, seed=1000 + len(name), pixels=pixels, augment=(name != "ideal_source"), **kwargs)
        with torch.no_grad():
            x = torch.from_numpy(data["images"][:, None, :, :]).to(device)
            pred = []
            for start in range(0, len(x), 512):
                pred.append(model(x[start : start + 512]).cpu().numpy())
        pred = np.concatenate(pred, axis=0)
        arrays[f"{name}_true_s"] = data["separation"]
        arrays[f"{name}_pred_s"] = separation_from_ratio_targets(pred)
        arrays[f"{name}_pred_modes"] = pred
        arrays[f"{name}_gamma_abs"] = data["gamma_abs"]
        arrays[f"{name}_balance"] = data["balance"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)


if __name__ == "__main__":
    main()
