#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data.eval_sets import EVAL_CONFIGS
from data.two_source import make_dataset, separation_from_ratio_targets
from method.model import PhysicsInformedCNN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-samples", type=int, default=200000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--primary-margin", type=float, default=0.0)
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
    checkpoints: list[dict[str, object]] = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for xb, yb, sb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            sb = sb.to(device)
            pred = model(xb)
            per_sample_loss = torch.nn.functional.smooth_l1_loss(pred[:, 1:], yb[:, 1:], reduction="none").mean(dim=1)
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
        # Primary validation fidelity remains the production selector. A
        # positive margin can be used for exploratory robustness sweeps, but
        # the default preserves the paper's main full-uncertainty claim.
        val_metrics["selection_metric"] = val_metrics["val_fidelity_s_ge_006"]
        val_metrics["train_loss"] = total / len(train_ds)
        val_metrics["epoch"] = epoch + 1
        history.append(val_metrics)
        print(json.dumps(val_metrics), flush=True)
        checkpoints.append(
            {
                "epoch": epoch + 1,
                "metrics": val_metrics,
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
            }
        )

    best_epoch = 0
    best_metric = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    selection_reason = "no_checkpoint"
    if checkpoints:
        best_primary = max(float(item["metrics"]["val_fidelity_s_ge_006"]) for item in checkpoints)  # type: ignore[index]
        threshold = best_primary - args.primary_margin
        eligible = [item for item in checkpoints if float(item["metrics"]["val_fidelity_s_ge_006"]) >= threshold]  # type: ignore[index]
        selected = max(eligible, key=lambda item: float(item["metrics"]["noise_val_fidelity_mean"]))  # type: ignore[index]
        best_epoch = int(selected["epoch"])
        best_metric = float(selected["metrics"]["val_fidelity_s_ge_006"])  # type: ignore[index]
        best_state = selected["state"]  # type: ignore[assignment]
        if args.primary_margin <= 0:
            selection_reason = "best_primary_full_uncertainty"
        else:
            selection_reason = f"noise_best_within_{args.primary_margin:.3f}_primary_margin"

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt = Path(args.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "history": history, "best_epoch": best_epoch, "best_metric": best_metric, "selection_reason": selection_reason}, ckpt)
    print(json.dumps({"selected_epoch": best_epoch, "selected_metric": best_metric, "selection_reason": selection_reason}), flush=True)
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
    arrays = {}
    model.eval()
    for name, spec in EVAL_CONFIGS.items():
        kwargs = dict(spec["kwargs"])
        augment = bool(kwargs.pop("augment"))
        data = make_dataset(int(spec["n"]), seed=int(spec["seed"]), pixels=pixels, augment=augment, **kwargs)
        with torch.no_grad():
            x = torch.from_numpy(data["images"][:, None, :, :]).to(device)
            pred = []
            for start in range(0, len(x), 512):
                pred.append(model(x[start : start + 512]).cpu().numpy())
        pred = np.concatenate(pred, axis=0)
        arrays[f"{name}_pred_s"] = separation_from_ratio_targets(pred)
        arrays[f"{name}_pred_modes"] = pred
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)


if __name__ == "__main__":
    main()
