"""Compare whole-image Retinexformer outputs with/without FFN row slicing."""
import argparse
import csv
from pathlib import Path

import torch

from lumalut.data import image_tensor, load_manifest, read_rgb
from lumalut.references import reference_predictor


@torch.inference_mode()
def check(device, output):
    settings = ("retinexformer", ".external/Retinexformer", ".external/LOL_v1.pth", device)
    stock = reference_predictor(*settings)
    reduced = reference_predictor(*settings, ffn_rows=216)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["device", "id", "width", "height", "max_abs", "mean_abs",
                         "max_8bit", "fraction_8bit_different"])
        manifest = Path("data/prepared/uhdll-4k.json")
        data = load_manifest(manifest)
        for entry in [r for r in data["pairs"] if r["split"] == "test"][:3]:
            x = image_tensor(read_rgb(manifest.parent / data["root"] / entry["input"])).unsqueeze(0).to(device) / 255
            for h, w in ((540, 960), (864, 576)):
                sample = x[:, :, :h, :w].contiguous()
                a, b = stock(sample), reduced(sample)
                delta = (a - b).abs()
                quantized = ((a.clamp(0, 1) * 255).round() - (b.clamp(0, 1) * 255).round()).abs()
                row = [device, entry["id"], w, h, delta.max().item(), delta.mean().item(),
                       quantized.max().item(), (quantized > 0).float().mean().item()]
                writer.writerow(row)
                print(*row, flush=True)
                if not (row[4] < 1e-4 and row[6] <= 1 and row[7] < .001):
                    raise ValueError("FFN 分行输出与原版偏差过大")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check(torch.device(args.device), args.output)
