"""Compare a fixed spatial weight at 960 × 540 on the same 150 official test pairs."""
import csv
import json
from pathlib import Path

import torch

from lumalut.benchmark import quality, resize_small
from lumalut.data import image_tensor, read_rgb
from lumalut.model import load_model, thumbnail
from lumalut.train import resolve_device

manifest_file = Path("data/prepared/uhdll-4k.json")
manifest = json.loads(manifest_file.read_text())
root = manifest_file.parent / manifest["root"]
device = resolve_device("auto")
model, _ = load_model("experiments/spatial.pt", device)
output = Path(__file__).resolve().with_name("同测试图960尺度消融.csv")
with torch.inference_mode(), output.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(("id", "method", "psnr", "ssim", "gradient_mae"))
    for row in manifest["pairs"]:
        inputs = [
            image_tensor(read_rgb(root / row[key])).unsqueeze(0).to(device, dtype=torch.float32) / 255
            for key in ("input", "gt")
        ]
        frame, target = [resize_small(tensor, 960).clamp(0, 1).mul(255).round().div(255)
                         for tensor in inputs]
        thumb = thumbnail(frame)
        for method, refine in [("learned_spatial", False), ("learned_refined", True)]:
            result = model(frame, thumb, refine=refine).clamp(0, 1).mul(255).round().div(255)
            q = quality(result, target)
            writer.writerow((row["id"], method, q["psnr"], q["ssim"], q["gradient_mae"]))
