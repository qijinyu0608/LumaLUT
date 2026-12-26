"""Deterministic split and seeded training for the compact LUT models."""
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import CachedPairs, dump_json, load_manifest
from .model import AdaptiveLUT


def resolve_device(request):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 当前不可用")
    if request == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple MPS 当前不可用")
    return torch.device(request)


def train(args, device):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    data = CachedPairs(args.manifest, "train", augment=True)
    val = CachedPairs(args.manifest, "val")
    batches = DataLoader(data, batch_size=args.batch, shuffle=True,
                         generator=torch.Generator().manual_seed(args.seed))
    val_batches = DataLoader(val, batch_size=args.batch)
    architecture = {"size": args.size, "hidden": args.hidden, "spatial": args.variant != "global"}
    if args.variant == "guided":
        architecture["guided"] = True
    model = AdaptiveLUT(**architecture).to(device)
    torch.manual_seed(args.seed)  # Same data augmentation stream for every architecture.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .08)
    manifest = load_manifest(args.manifest)
    config = {
        "variant": args.variant, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "augmentation_seed": args.seed,
        "seed": args.seed, "smoothness": args.smoothness, "monotonicity": args.monotonicity,
        "device": str(device), "pytorch": str(torch.__version__),
        "manifest": str(args.manifest), "dataset": manifest["dataset"], "train_side": manifest["train_side"],
        "train_ids": [item["id"] for item in data.entries], "val_ids": [item["id"] for item in val.entries],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history_path = args.output.with_suffix(".history.json")
    best, history = -float("inf"), []
    print(f"{args.variant} · {len(data)} train / {len(val)} val · {device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for low, gt, thumb in batches:
            low, gt, thumb = [value.to(device=device, dtype=torch.float32) / 255 for value in (low, gt, thumb)]
            optimizer.zero_grad(set_to_none=True)
            result = model(low, thumb)
            smoothness, monotonicity = model.regularization()
            loss = F.l1_loss(result, gt) + .5 * F.mse_loss(result, gt)
            loss = loss + args.smoothness * smoothness + args.monotonicity * monotonicity
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(low)

        model.eval()
        score = 0.0
        with torch.inference_mode():
            for low, gt, thumb in val_batches:
                low, gt, thumb = [value.to(device=device, dtype=torch.float32) / 255 for value in (low, gt, thumb)]
                result = model(low, thumb)
                mse = (result - gt).square().mean((1, 2, 3))
                score += (-10 * torch.log10(mse.clamp_min(1e-12))).sum().item()
        val_psnr = score / len(val)
        metrics = {"epoch": epoch, "loss": total_loss / len(data), "val_psnr": val_psnr,
                   "lr": optimizer.param_groups[0]["lr"]}
        history.append(metrics)
        print(f"{epoch:03d}/{args.epochs:03d}  loss {metrics['loss']:.5f}  val PSNR {val_psnr:.3f} dB", flush=True)
        if val_psnr > best:
            best = val_psnr
            temp = args.output.with_suffix(args.output.suffix + ".tmp")
            torch.save({"architecture": architecture, "model": model.state_dict(),
                        "epoch": epoch, "val_psnr": val_psnr, "config": config}, temp)
            temp.replace(args.output)
        dump_json(history_path, {"config": config, "best_val_psnr": best, "epochs": history})
        scheduler.step()
    print(f"最佳权重 {Path(args.output)}", flush=True)
