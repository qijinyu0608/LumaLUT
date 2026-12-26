"""Publish paired previews and lossless, fixed-coordinate crops from a saved benchmark."""
import argparse
import json
from pathlib import Path

from PIL import Image


def save_preview(frame, target, method, roi):
    x, y, width, height = roi
    target.mkdir(parents=True, exist_ok=True)
    frame.crop((x, y, x + width, y + height)).save(target / f"{method}-roi.png")
    frame.thumbnail((800, 450), Image.Resampling.LANCZOS)
    frame.save(target / f"{method}.webp", quality=90, method=4)


def publish(run, output):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    rows = {(row["id"], row["method"]): row for row in report["per_image"]}
    gallery = []
    for directory in sorted((run / "samples").iterdir()):
        if not directory.is_dir():
            continue
        with Image.open(directory / "gt.png") as reference:
            width, height = reference.size
        crop_width, crop_height = min(512, width), min(320, height)
        x, y = (width - crop_width) // 2, (height - crop_height) // 2
        sample = {"id": directory.name, "width": width, "height": height,
                  "roi": [x, y, crop_width, crop_height], "methods": {}}
        target = output / directory.name
        for method in ["input", "gt", *[key for key in report["summary"] if key != "input"]]:
            if method == "gt":
                metrics = None
            else:
                row = rows.get((directory.name, method))
                if row is None:
                    continue
                metrics = {key: row[key] for key in ["psnr", "ssim", "ms"]}
            with Image.open(directory / f"{method}.png") as frame:
                if frame.size != (width, height):
                    raise ValueError(f"Image dimensions differ in {directory.name}/{method}")
                save_preview(frame, target, method, sample["roi"])
            sample["methods"][method] = metrics
        gallery.append(sample)
    if not gallery:
        raise ValueError("No archived sample frames found")
    catalog = {key: report[key] for key in ["dataset", "timestamp_utc", "device_name"]}
    catalog["reference_tiles"] = report.get("reference_tiles", [])
    catalog["samples"] = gallery
    (output / "index.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Benchmark folder containing report.json and samples/")
    parser.add_argument("output", type=Path, help="Web assets directory for the gallery")
    args = parser.parse_args()
    publish(args.run, args.output)
