"""UHD-LL transfer experiment. Keep the released checkpoints and the official test set untouched."""
import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lumalut.benchmark import sha256
from lumalut.data import CachedPairs, dump_json, load_manifest
from lumalut.references import load_reference_model
from lumalut.train import resolve_device


@torch.inference_mode()
def validate(model, batches, device):
    model.eval()
    scores = []
    for low, gt, _ in batches:
        output = model(low.to(device) / 255).clamp(0, 1)
        mse = (output - gt.to(device) / 255).square().mean((1, 2, 3))
        scores.append(-10 * torch.log10(mse.clamp_min(1e-12)))
    return torch.cat(scores).mean().item()


def finetune(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    manifest = load_manifest(args.manifest)
    if manifest.get("group_by") not in {"gt_file_sha256", "gt_64x36_pearson"}:
        raise ValueError("请先按真值或近重复场景分组")
    if args.output.resolve() == args.weight.resolve():
        raise ValueError("输出不得覆盖预训练权重")
    train = CachedPairs(args.manifest, "train", augment=True)
    val = CachedPairs(args.manifest, "val")
    batches = DataLoader(train, batch_size=args.batch, shuffle=True,
                         generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(val, batch_size=args.batch)
    model = load_reference_model(args.method, args.source, args.weight, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .08)
    config = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    config.update(device=str(device), pytorch=str(torch.__version__), train_side=manifest["train_side"],
                  manifest_sha256=sha256(args.manifest), weight_sha256=sha256(args.weight),
                  train_count=len(train), val_count=len(val))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline = validate(model, validation, device)
    print(f"{args.method} · {device} · before transfer {baseline:.4f} dB", flush=True)
    history = []
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total = 0.
        for low, gt, _ in batches:
            optimizer.zero_grad(set_to_none=True)
            gt = gt.to(device) / 255
            result = model(low.to(device) / 255)
            loss = F.l1_loss(result, gt) + .5 * F.mse_loss(result, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(low)
        score = validate(model, validation, device)
        if score > best:
            best = score
            state = model.state_dict()
            tmp = args.output.with_suffix(".tmp")
            torch.save({"params": state} if args.method == "retinexformer" else state, tmp)
            tmp.replace(args.output)
        history.append(dict(epoch=epoch, loss=total / len(train), val_psnr=score,
                            lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter() - start))
        dump_json(args.output.with_suffix(".history.json"), dict(config=config, initial_val_psnr=baseline,
                  best_val_psnr=best, epochs=history))
        print(f"{epoch}/{args.epochs} loss {total / len(train):.5f} val {score:.4f} dB", flush=True)
        scheduler.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["retinexformer", "hvi_cidnet"])
    parser.add_argument("source", type=Path)
    parser.add_argument("weight", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/scenes.json"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--epochs", type=int, default=18)
    torch.set_num_threads(8)
    finetune(parser.parse_args())
