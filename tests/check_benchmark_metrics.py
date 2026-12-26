"""Independently re-score archived, quantized RGB outputs with scikit-image."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def read(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def verify(run, output):
    report = json.loads((run / "report.json").read_text())
    rows = {(r["id"], r["method"]): r for r in report["per_image"]}
    samples = sorted((run / "samples").iterdir())
    if not samples:
        raise ValueError("需要 --save-samples 保存的原尺寸 PNG")
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "method", "psnr_skimage", "ssim_skimage", "gradient_mae_numpy",
                         "abs_diff_psnr", "abs_diff_ssim", "abs_diff_gradient_mae"])
        for folder in samples:
            gt = read(folder / "gt.png")
            for name in report["summary"]:
                record = rows[folder.name, name]
                image = read(folder / f"{name}.png")
                assert image.shape == gt.shape == (record["height"], record["width"], 3)
                psnr = peak_signal_noise_ratio(gt, image, data_range=255)
                ssim = structural_similarity(gt, image, channel_axis=-1, data_range=255, win_size=11,
                                             gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
                residual = image.astype(np.int16) - gt
                gradient = sum(np.abs(np.diff(residual, axis=i)).mean() for i in (0, 1)) / 510
                delta = np.abs(np.array([psnr, ssim, gradient]) -
                               [record[k] for k in ("psnr", "ssim", "gradient_mae")])
                writer.writerow([folder.name, name, psnr, ssim, gradient, *delta])
                assert np.all(delta < [1e-4, 1e-4, 1e-6]), (folder.name, name, delta)
            print(folder.name, len(report["summary"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.run, args.output)
