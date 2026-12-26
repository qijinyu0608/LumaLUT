"""Re-score train, validation and test at the same 160px cache scale as selection."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from lumalut.data import CachedPairs, load_manifest, read_rgb
from lumalut.model import load_model, THUMB_SIDE
from lumalut.references import load_reference_model
from lumalut.train import resolve_device
from scripts.finetune_references import validate


def test_pairs(path):
    data = load_manifest(path)
    size = data["train_side"]
    result = []
    for row in data["pairs"]:
        if row["split"] != "test":
            continue
        x, y = [read_rgb(path.parent / data["root"] / row[k]) for k in ("input", "gt")]
        result.append([torch.from_numpy(np.array(image.resize((n, n), Image.Resampling.BOX))).permute(2, 0, 1)
                       for image, n in ((x, size), (y, size), (x, THUMB_SIDE))])
    return result


@torch.inference_mode()
def scores(model, samples, device):
    psnr = []
    for batch in DataLoader(samples, batch_size=24):
        low, gt, thumb = [value.to(device, dtype=torch.float32) / 255 for value in batch]
        mse = (model(low, thumb) - gt).square().mean((1, 2, 3))
        psnr.extend((-10 * torch.log10(mse.clamp_min(1e-12))).tolist())
    return np.mean(psnr)


def main():
    torch.set_num_threads(8)
    device = resolve_device("auto")
    root = Path("experiments")
    test = test_pairs(Path("data/prepared/scenes.json"))
    versions = [root / name / seed for name in ("grouped", "scenes") for seed in ("42", "43", "44")]
    with (root / "scenes/generalization.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["manifest", "variant", "seed", "best_epoch", "train_psnr", "val_psnr", "test_psnr",
                         "train_minus_val", "train_minus_test"])
        for folder in [root, *versions]:
            for variant in ["global", "spatial"]:
                model, ck = load_model(folder / f"{variant}.pt", device)
                config = ck["config"]
                manifest = Path(config["manifest"])
                train, val = [CachedPairs(manifest, k) for k in ("train", "val")]
                for samples, key in ((train, "train_ids"), (val, "val_ids")):
                    assert [r["id"] for r in samples.entries] == config[key]
                a, b, c = [scores(model, samples, device) for samples in (train, val, test)]
                assert abs(b - ck["val_psnr"]) < 1e-4
                row = [manifest.stem, variant, config["seed"], ck["epoch"], a, b, c, a - b, a - c]
                writer.writerow(row)
                print(*row, flush=True)
        manifest = Path("data/prepared/scenes.json")
        for method in ("hvi_cidnet", "retinexformer"):
            for seed in (42, 43, 44):
                weight = root / "transfer" / method / f"{seed}.pth"
                history = json.loads(weight.with_suffix(".history.json").read_text())
                config = history["config"]
                assert Path(config["manifest"]) == manifest and config["seed"] == seed
                model = load_reference_model(method, config["source"], weight, device)
                samples = [CachedPairs(manifest, k) for k in ("train", "val")] + [test]
                a, b, c = [validate(model, DataLoader(part, batch_size=config["batch"]), device) for part in samples]
                best = max(history["epochs"], key=lambda e: e["val_psnr"])
                assert abs(b - best["val_psnr"]) < 1e-4
                row = [manifest.stem, method, seed, best["epoch"], a, b, c, a - b, a - c]
                writer.writerow(row)
                print(*row, flush=True)


if __name__ == "__main__":
    main()
