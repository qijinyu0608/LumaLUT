"""Stream original-resolution predictions through calibrated LPIPS; run from project root."""

import csv
from collections import defaultdict
from importlib.metadata import version
from math import isfinite
from statistics import mean
import json
from pathlib import Path
from types import SimpleNamespace

import lpips
import torch

from lumalut.benchmark import benchmark_methods, sha256
from lumalut.data import image_tensor, read_rgb

ROOT = Path("毕业设计材料/实验整理")
REPORT = Path("experiments/uhdll-4k/report.json")


def features(metric, image):
    # LPIPS v0.1 normalize=True. Cache only one reference's normalized features.
    outputs = metric.net(metric.scaling_layer(image * 2 - 1))
    return [lpips.normalize_tensor(x) for x in outputs]


def publish(result):
    """Add measured values to the original 12-method archive and thesis table."""
    report = json.loads(REPORT.read_text())
    with result.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(r["id"], r["method"]) for r in report["per_image"]}
    scores = {(r["id"], r["method"]): float(r["lpips_squeeze_v01_4k"]) for r in rows}
    assert len(scores) == len(rows) == len(expected) and set(scores) == expected
    assert all(isfinite(v) and v >= 0 for v in scores.values())
    groups = defaultdict(list)
    for r in report["per_image"]:
        r["lpips"] = scores[r["id"], r["method"]]
        groups[r["method"]].append(r["lpips"])
    for name, numbers in groups.items():
        report["summary"][name]["lpips"] = mean(numbers)
    trunk = Path(torch.hub.get_dir()) / "checkpoints/squeezenet1_1-b8a52dc0.pth"
    calibration = Path(lpips.__file__).parent / "weights/v0.1/squeeze.pth"
    report["lpips_protocol"] = {
        "network": "squeeze",
        "version": "0.1",
        "device": "mps",
        "resolution": [3840, 2160],
        "dtype": "float32",
        "reference": "paired 8-bit RGB",
        "package": version("lpips"),
        "torchvision": version("torchvision"),
        "trunk_sha256": sha256(trunk),
        "calibration_sha256": sha256(calibration),
        "csv_sha256": sha256(result),
        "source_report_sha256": sha256(REPORT),
    }
    published = REPORT.with_name("report-lpips.json")
    temp = published.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temp.replace(published)
    table = ROOT / "4K对比总表.csv"
    with table.open(encoding="utf-8-sig", newline="") as stream:
        summary = list(csv.DictReader(stream))
    assert {r["method"] for r in summary} == set(groups)
    for r in summary:
        r["LPIPS_squeeze_v01_mean"] = report["summary"][r["method"]]["lpips"]
    temp = table.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    temp.replace(table)


@torch.inference_mode()
def main():
    report = json.loads(REPORT.read_text())
    manifest = Path(report["manifest"]["path"])
    data = json.loads(manifest.read_text())
    paths = manifest.parent / data["root"]
    device = torch.device("mps")
    models = report["checkpoints"]
    args = SimpleNamespace(
        global_model=Path(models["global"]["path"]),
        spatial_model=Path(models["spatial"]["path"]),
        down_width=report["downsample_long_edge"],
        tile=report["tile_rows"],
        methods=None,
        reference=[
            (r["method"], r["source"], r["checkpoint"]) for r in report["references"]
        ],
    )
    methods, _, _ = benchmark_methods(args, device)
    metric = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).eval().to(device)
    old = {(r["id"], r["method"]): r["psnr"] for r in report["per_image"]}
    result = ROOT / "LPIPS逐图.csv"
    partial = result.with_suffix(".partial.csv")
    with partial.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "method", "lpips_squeeze_v01_4k"])
        for index, entry in enumerate(data["pairs"]):
            frame, gt = [
                image_tensor(read_rgb(paths / entry[k]))
                .unsqueeze(0)
                .to(device, dtype=torch.float32)
                / 255
                for k in ("input", "gt")
            ]
            assert frame.shape == gt.shape == (1, 3, 2160, 3840)
            target = features(metric, gt)
            for name, method in methods.items():
                output = method(frame).clamp(0, 1).mul(255).round().div_(255)
                psnr = (
                    -10
                    * torch.log10((output - gt).square().mean().clamp_min(1e-12)).item()
                )
                assert abs(psnr - old[entry["id"], name]) < 0.0001, (
                    entry["id"],
                    name,
                    psnr,
                )
                current = features(metric, output)
                value = sum(
                    layer((a - b).square()).mean()
                    for layer, a, b in zip(metric.lins, current, target)
                ).item()
                if index == 0 and name == "input":
                    direct = metric(output, gt, normalize=True).item()
                    assert abs(value - direct) < 1e-5, (value, direct)
                assert 0 <= value < float("inf")
                writer.writerow([entry["id"], name, value])
                del current, output
            stream.flush()
            del target
            print(index + 1, entry["id"], flush=True)
    partial.replace(result)
    publish(result)


if __name__ == "__main__":
    main()
