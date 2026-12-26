"""Publish the scene-screened RTX 4090 runs without changing training outputs or the MPS archive."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from lumalut.benchmark import benchmark_methods, collect_summary, quality, sha256
from lumalut.data import dump_json, image_tensor, read_rgb
from lumalut.model import export_model, load_model
from lumalut.references import ARCHITECTURES, reference_predictor
from scripts.publish_comparisons import save_preview

ROOT = Path("experiments/cuda-4090-20261226/paired")
WEB = Path("web/assets/paired")
PRIMARY = "s25-h64-r160-e18-lr0.006"
SEEDS = (42, 43, 44)
VARIANTS = ("spatial", "guided", "global")
TEST = Path("data/prepared/uhdll-4k.json")
SCENES = Path("data/prepared/scenes.json")
METRICS = ("ms", "psnr", "ssim", "gradient_mae", "memory_mib", "total_allocated_mib", "lpips")
# Each dual-LUT run uses the same raw benchmark keys for a different checkpoint.
METHODS = {
    "spatial": {"learned_global": "global", "global_refined": "global_refined",
                "learned_spatial": "spatial", "learned_refined": "spatial_refined"},
    "guided": {"learned_spatial": "guided", "learned_refined": "guided_refined",
               "flat_guide": "flat_guide", "learned_no_spatial": "learned_no_spatial",
               "learned_downsample": "learned_downsample"},
    "released": {"zeng": "zeng", "uhdfour": "uhdfour"},
}


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validation(split):
    ids = {key: [row["id"] for row in split["pairs"] if row["split"] == key] for key in ("train", "val")}
    groups = {}
    for row in csv_rows(ROOT / "validation.csv"):
        group, variant = row["group"], row["model"]
        folder = ROOT / group
        assert (folder / "done").exists() and variant in VARIANTS
        size, hidden, side, epochs, lr = group.split("-")
        entry = groups.setdefault(group, dict(id=group, size=int(size[1:]), hidden=int(hidden[1:]),
                                             side=int(side[1:]), epochs=int(epochs[1:]), lr=float(lr[2:]), models={}))
        curves, scores = [], []
        for seed in SEEDS:
            history = read(folder / str(seed) / f"{variant}.history.json")
            cfg = history["config"]
            assert cfg["seed"] == cfg["augmentation_seed"] == seed and cfg["variant"] == variant
            assert cfg["train_ids"] == ids["train"] and cfg["val_ids"] == ids["val"]
            assert cfg["train_side"] == entry["side"] and cfg["lr"] == entry["lr"] and cfg["batch"] == 24
            curve = [item["val_psnr"] for item in history["epochs"]]
            assert len(curve) == cfg["epochs"] == entry["epochs"]
            assert max(curve) == history["best_val_psnr"] == float(row[f"seed{seed}"])
            scores.append(max(curve))
            curves.append(curve)
        assert np.allclose([mean(scores), stdev(scores)], [float(row["mean_db"]), float(row["sd_db"])])
        entry["models"][variant] = dict(params=int(row["params"]), mean_db=mean(scores), sd_db=stdev(scores),
                                        scores=scores, curve=[round(mean(v), 5) for v in zip(*curves)])
    assert all(set(entry["models"]) == set(VARIANTS) for entry in groups.values())
    return sorted(groups.values(), key=lambda g: -g["models"]["guided"]["mean_db"])


def export_group(entry):
    group = entry["id"]
    for variant, values in entry["models"].items():
        path = ROOT / group / "42" / f"{variant}.pt"
        model, checkpoint = load_model(path, "cpu")
        assert checkpoint["config"] == read(path.with_suffix(".history.json"))["config"]
        assert checkpoint["val_psnr"] == values["scores"][0]
        assert model.size == entry["size"] and model.hidden == entry["hidden"]
        assert sum(p.numel() for p in model.parameters()) == values["params"]
        dest = WEB / group / f"{variant}.json"
        dump_json(dest, export_model(model), indent=None)
        values.update(sha256=sha256(dest), checkpoint_sha256=sha256(path), epoch=checkpoint["epoch"])


def build_report(group, test_ids):
    files = [(seed, arch, ROOT / "4k" / group / str(seed) / arch / "report.json")
             for seed in SEEDS for arch in ("spatial", "guided")]
    if group != PRIMARY and not all(f.is_file() for _, _, f in files):
        return None
    files.append((None, "released", ROOT / "4k/public/42/released/report.json"))
    fields = ("dataset", "split", "device", "device_name", "manifest", "resolutions", "images", "warmup",
              "repeats", "tile_rows", "memory_label", "downsample_long_edge", "lpips_protocol", "pytorch", "note")
    report = {k: v for k, v in read(files[0][2]).items() if k in fields}
    assert report["device"] == "cuda" and "4090" in report["device_name"] and report["split"] == "test"
    assert report["manifest"]["sha256"] == sha256(TEST) and report["images"] == len(test_ids) == 150
    assert report["resolutions"] == ["3840×2160"] and report["repeats"] == 3
    rows, sources = [], []
    for seed, arch, path in files:
        part = read(path)
        assert all(part[k] == report[k] for k in fields)
        assert set(part["summary"]) == set(METHODS[arch])
        assert collect_summary(part["per_image"], METRICS) == part["summary"]
        for key, checkpoint in part["checkpoints"].items():
            weight = ROOT / group / str(seed) / ("global.pt" if key == "global" else f"{arch}.pt")
            assert sha256(weight) == checkpoint["sha256"]
        sources.append(dict(path=str(path), sha256=sha256(path), seed=seed, timestamp_utc=part["timestamp_utc"],
                            checkpoints=part["checkpoints"], references=part["references"]))
        for raw, name in METHODS[arch].items():
            records = [r for r in part["per_image"] if r["method"] == raw]
            assert [r["id"] for r in records] == test_ids
            assert all((r["width"], r["height"], len(r["repeats_ms"])) == (3840, 2160, 3) for r in records)
            rows.extend(dict(r, method=name, seed=seed) for r in records)

    intervals = [v for v in csv_rows(ROOT / "paired_intervals.csv") if v["group"] == group and v["seeds"] == "42,43,44"]
    flat = ROOT / "fixed_mean" / f"{group}.csv"
    if flat.is_file():
        extra = csv_rows(flat)
        for seed in SEEDS:
            assert [r["id"] for r in extra if int(r["seed"]) == seed] == test_ids
        for r in extra:
            rows.append(dict(id=r["id"], width=3840, height=2160, seed=int(r["seed"]), method="fixed_mean",
                             repeats_ms=[], **{k: float(r[k]) if k in r else None for k in METRICS}))
        intervals += [dict(r, a="spatial", b="fixed_mean") for r in csv_rows(ROOT / "fixed_mean/intervals.csv")
                      if r["group"] == group]

    by_seed = {seed: collect_summary([r for r in rows if r["seed"] in (seed, None)], METRICS) for seed in SEEDS}
    summary = {}
    for name in by_seed[42]:
        runs = [by_seed[s][name] for s in SEEDS] if name not in METHODS["released"] else [by_seed[42][name]]
        result = {"runs": len(runs)}
        for key in (*METRICS, "p95_ms"):
            values = [run[key] for run in runs]
            result[key] = None if values[0] is None else (max if key.endswith("_mib") else mean)(values)
        summary[name] = result
    paired = []
    for row in intervals:
        a, b, metric = row["a"], row["b"], row["metric"]
        assert abs(summary[a][metric] - summary[b][metric] - float(row["delta"])) < 1e-8
        paired.append(dict(a=a, b=b, metric=metric, low95=float(row["low95"]), high95=float(row["high95"])))
    report.update(paired=True, group=group, seeds=SEEDS, timestamp_utc=max(r["timestamp_utc"] for r in sources),
                  runs=sources, summary=summary, by_seed=by_seed, per_image=rows, intervals=paired)
    return report


@torch.inference_mode()
def gallery(report, test):
    """The CUDA runs saved metrics only. Score each reconstructed full-size frame before cropping."""
    group = report["group"]
    base = ROOT / group / "42"
    methods = {}
    for arch in ("spatial", "guided"):
        mapping = METHODS[arch].copy()
        if arch == "spatial" and "fixed_mean" in report["summary"]:
            mapping["fixed_mean"] = "fixed_mean"
        args = SimpleNamespace(global_model=base / "global.pt" if arch == "spatial" else None,
                               spatial_model=base / f"{arch}.pt", tile=0, down_width=report["downsample_long_edge"],
                               methods=list(mapping), reference=None)
        predictors, _, _ = benchmark_methods(args, torch.device("cpu"))
        methods.update({mapping[key]: fn for key, fn in predictors.items()})
    for ref in report["runs"][-1]["references"]:
        key, source, weight = ref["method"], Path(ref["source"]), Path(ref["checkpoint"])
        assert sha256(source if key == "zeng" else source / ARCHITECTURES[key]) == ref["source_sha256"]
        assert sha256(weight) == ref["sha256"]
        methods[key] = reference_predictor(key, source, weight, torch.device("cpu"))
    assert set(methods) == set(report["summary"])
    scores = {(r["id"], r["method"]): r for r in report["per_image"] if r["seed"] in (42, None)}
    samples = []
    for entry in [p for p in test["pairs"] if p["split"] == "test"][:3]:
        name = entry["id"]
        frame, gt = [image_tensor(read_rgb(TEST.parent / test["root"] / entry[k])).unsqueeze(0).float() / 255
                     for k in ("input", "gt")]
        roi = [(entry["width"] - 512) // 2, (entry["height"] - 320) // 2, 512, 320]
        metrics = {}
        for key in ("input", "gt", *methods):
            image = frame if key == "input" else gt if key == "gt" else methods[key](frame)
            pixels = image.mul(255).round().to(torch.uint8)
            if key == "gt":
                metrics[key] = None
            else:
                measured = quality(pixels.float() / 255, gt)
                row = scores[name, key] if key != "input" else None
                if row and row["seed"] == 42:
                    assert abs(row["psnr"] - measured["psnr"]) < .01 and abs(row["ssim"] - measured["ssim"]) < .001
                metrics[key] = dict(psnr=measured["psnr"], ssim=measured["ssim"], ms=row and row["ms"])
            save_preview(Image.fromarray(pixels[0].permute(1, 2, 0).numpy()), WEB / group / name, key, roi)
        samples.append(dict(id=name, width=entry["width"], height=entry["height"], roi=roi, methods=metrics))
    return samples


def main():
    torch.set_num_threads(6)
    split, test = read(SCENES), read(TEST)
    ids = [p["id"] for p in test["pairs"] if p["split"] == "test"]
    assert len(set(ids)) == 150 and set(ids) == {p["id"] for p in split["pairs"] if p["split"] == "test"}
    groups = validation(split)
    selected = read(ROOT / "selected/selection.json")["group"]
    eligible = [g for g in groups if g["models"]["guided"]["mean_db"] >= groups[0]["models"]["guided"]["mean_db"] - .03]
    assert min(eligible, key=lambda g: g["models"]["guided"]["params"])["id"] == selected
    for entry in groups:
        group = entry["id"]
        if group not in (PRIMARY, selected):
            # A previous validation winner may still be referenced by saved recipes.
            if (WEB / group / "spatial.json").is_file():
                export_group(entry)
            continue
        entry["label"] = "主组" if group == PRIMARY else "探索组"
        report = build_report(group, ids)
        export_group(entry)
        entry["tested"] = bool(report)
        if report:
            report["scene_split"] = dict(sha256=sha256(SCENES), counts=split["counts"])
            report["models"] = entry["models"]
            dump_json(WEB / group / "report.json", report, indent=None)
            catalog = {k: report[k] for k in ("paired", "group", "dataset", "timestamp_utc", "device_name")}
            dump_json(WEB / group / "index.json", dict(catalog, quality_device="cpu", samples=gallery(report, test)))
        print(group, "4K 实测齐全" if report else "仅验证", flush=True)
    updated = datetime.fromtimestamp((ROOT / "validation.csv").stat().st_mtime, timezone.utc)
    dump_json(WEB / "index.json", dict(primary=PRIMARY, selected=selected, seeds=SEEDS, counts=split["counts"],
                                      validation_utc=updated.isoformat(timespec="seconds"), groups=groups), indent=None)
    print(f"{len(groups)} 组验证结果已发布到 {WEB}")


if __name__ == "__main__":
    main()
