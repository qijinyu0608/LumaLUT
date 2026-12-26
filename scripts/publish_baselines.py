"""Combine full UHD-LL runs made serially on the same device. Run as a module."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from lumalut.benchmark import collect_summary, sha256
from lumalut.data import dump_json
from lumalut.references import ARCHITECTURES
from scripts.publish_comparisons import publish


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path("experiments/whole")
    output = Path("experiments/uhdll-4k-extended")
    table = Path("毕业设计材料/实验整理")
    runs = [root / name for name in ("common", "scenes-42", "retinexformer", "hvi_cidnet",
                                     "retinexformer-42", "hvi_cidnet-42")]
    parts = []
    for run in runs:
        part = json.loads((run / "report.json").read_text())
        # Distinguish checkpoints without changing the names in raw experiment files.
        if run.name == "scenes-42":
            names = {m: m.replace("learned_", "scene_") for m in part["methods"]}
            part["checkpoints"] = {"scene_" + k: v for k, v in part["checkpoints"].items()}
        elif run.name.endswith("-42"):
            names = {m: m + "_uhdll" for m in part["methods"]}
        else:
            names = {m: m for m in part["methods"]}
        for record in part["per_image"]:
            record["method"] = names[record["method"]]
        for ref in part["references"]:
            ref["method"] = names[ref["method"]]
        part["summary"] = {names[m]: v for m, v in part["summary"].items()}
        part["names"] = names
        parts.append(part)
    report = parts[0].copy()
    manifest = Path(report["manifest"]["path"])
    assert sha256(manifest) == report["manifest"]["sha256"]
    ids = [r["id"] for r in json.loads(manifest.read_text())["pairs"] if r["split"] == "test"]
    assert len(set(ids)) == len(ids) == report["images"] == 150
    assert report["device"] == "mps" and report["warmup"] == 1 and report["repeats"] == 3
    methods = [m for part in parts for m in part["summary"]]
    assert len(methods) == len(set(methods)) == 22
    for part in parts:
        assert not part.get("downsample_references") and not part["skip_memory"]
        for key in ("dataset", "manifest", "split", "images", "device", "device_name", "platform",
                    "pytorch", "warmup", "repeats", "lpips_protocol", "resolutions", "memory_label",
                    "downsample_long_edge", "tile_rows", "save_samples"):
            assert part[key] == report[key], key
    report["references"] = [ref for p in parts for ref in p["references"]]
    report["reference_tiles"] = [m for p in parts for m in p.get("reference_tiles", [])]
    assert not report["reference_tiles"]
    report.pop("names")
    report["methods"] = methods
    report["checkpoints"] = {k: v for p in parts for k, v in p["checkpoints"].items()}
    train = Path("data/prepared/scenes.json")
    split = json.loads(train.read_text())
    report["scene_split"] = dict(path=str(train), sha256=sha256(train), counts=split["counts"],
                                 group_by=split["group_by"], threshold=split["threshold"])
    for ref in report["references"]:
        assert sha256(Path(ref["checkpoint"])) == ref["sha256"]
        method = ref["method"].removesuffix("_uhdll")
        source = Path(ref["source"])
        assert sha256(source if method == "zeng" else source / ARCHITECTURES[method]) == ref["source_sha256"]
        for name, expected in ref.get("dependencies", {}).items():
            assert sha256(source / "net" / name) == expected
        if ref["method"].endswith("_uhdll"):
            history = Path(ref["checkpoint"]).with_suffix(".history.json")
            record = json.loads(history.read_text())
            config = record["config"]
            assert config["seed"] == 42 and config["manifest_sha256"] == sha256(train)
            assert config["method"] == method and len(record["epochs"]) == config["epochs"] == 18
            assert config["weight_sha256"] == next(r["sha256"] for r in report["references"] if r["method"] == method)
            best = max(record["epochs"], key=lambda epoch: epoch["val_psnr"])
            ref["finetune"] = dict(history=str(history), sha256=sha256(history), seed=config["seed"],
                                   epoch=best["epoch"], val_psnr=best["val_psnr"])
    for name, ck in report["checkpoints"].items():
        assert sha256(Path(ck["path"])) == ck["sha256"]
        info = torch.load(ck["path"], map_location="cpu", weights_only=True)["config"]
        assert info["seed"] == 42
        training = train if name.startswith("scene_") else Path("data/prepared/train.json")
        assert Path(info["manifest"]) == training
        for key in ("train", "val"):
            assert info[key + "_ids"] == [r["id"] for r in json.loads(training.read_text())["pairs"] if r["split"] == key]
        ck.update(seed=info["seed"], manifest=str(training), manifest_sha256=sha256(training))
    report["runs"] = [{"report": str(run / "report.json"), "sha256": sha256(run / "report.json"),
                       "timestamp_utc": p["timestamp_utc"], "methods": list(p["summary"])}
                      for run, p in zip(runs, parts)]
    report["timestamp_utc"] = max(p["timestamp_utc"] for p in parts)
    report["note"] = (parts[2]["note"] + "各批次串行执行。原划分按输入随机划分。场景筛查版和两项微调用同一划分，"
                      "排除与测试集高度相似的参考图，训练和验证也分开，种子为 42。公开权重来源不同。"
                      "所有外部模型均在整图上推理，未用真值调整曝光。工作台自带的 UHD-LL 权重对应原划分。")
    raw = [r for p in parts for r in p["per_image"]]
    index = {(r["id"], r["method"]): r for r in raw}
    assert len(raw) == len(index) == len(ids) * len(methods)
    rows = [index[i, m] for i in ids for m in methods]
    for row in rows:
        assert (row["width"], row["height"]) == (3840, 2160)
        assert len(row["repeats_ms"]) == (0 if row["method"] == "input" else 3)
        assert all(np.isfinite(row[k]) for k in ("psnr", "ssim", "gradient_mae", "lpips"))
    report["per_image"] = rows
    summary = collect_summary(rows, ["ms", "psnr", "ssim", "gradient_mae", "memory_mib", "total_allocated_mib", "lpips"])
    assert summary == {m: v for p in parts for m, v in p["summary"].items()}
    report["summary"] = summary
    for folder in sorted((runs[0] / "samples").iterdir()):
        target = output / "samples" / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for run, part in zip(runs, parts):
            sample = run / "samples" / folder.name
            for key in ("input.png", "gt.png"):
                assert sha256(sample / key) == sha256(folder / key)
            for src, dst in part["names"].items():
                shutil.copyfile(sample / f"{src}.png", target / f"{dst}.png")
        shutil.copyfile(folder / "gt.png", target / "gt.png")
    dump_json(output / "report.json", report)
    write_csv(output / "per_image.csv", rows)
    write_csv(table / "五基线4K对比总表.csv", [
        dict(method=m, images=len(ids), inference="960x540" if "downsample" in m else "3840x2160", PSNR_dB_mean=v["psnr"],
             SSIM_mean=v["ssim"], LPIPS_squeeze_v01_mean=v["lpips"], gradient_MAE_mean=v["gradient_mae"],
             inference_ms_median=v["ms"], inference_ms_p95=v["p95_ms"], MPS_sampled_increment_MiB_max=v["memory_mib"])
        for m, v in summary.items()])
    publish(output, Path("web/assets/comparisons"))
    dump_json(Path("web/benchmark.json"), report)


if __name__ == "__main__":
    main()
