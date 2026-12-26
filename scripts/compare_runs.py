"""Pair native 4K outcomes by input and bootstrap whole reference-image clusters."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image

from scripts.publish_baselines import write_csv
from lumalut.benchmark import sha256

RUNS = Path("experiments/whole")
OUT = Path("毕业设计材料/实验整理")
METRICS = ("psnr", "ssim", "lpips")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_report(path):
    return json.loads((path / "report.json").read_text())


def compare(a, b, name, ids, groups, unit="scene"):
    """Estimate A minus B, retaining one vote per image even with unequal clusters."""
    membership = np.unique([groups[i] for i in ids], return_inverse=True)[1]
    counts = np.bincount(membership)
    draw = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    denominator = counts[draw].sum(1)
    for key in METRICS:
        delta = np.array([float(a[i][key]) - float(b[i][key]) for i in ids])
        sums = np.bincount(membership, weights=delta)
        lo, hi = np.percentile(sums[draw].sum(1) / denominator, [2.5, 97.5])
        yield dict(comparison=name, metric=key, n=len(ids), cluster_by=unit, clusters=len(counts),
                   mean_delta=delta.mean(), lower95=lo, upper95=hi,
                   improved=int(((delta < 0) if key == "lpips" else (delta > 0)).sum()))


def by_id(report, method):
    return {r["id"]: r for r in report["per_image"] if r["method"] == method}


def pairs():
    manifest = Path("data/prepared/uhdll-4k.json")
    data = json.loads(manifest.read_text())
    files = {r["id"]: sha256(manifest.parent / data["root"] / r["gt"])
             for r in data["pairs"] if r["split"] == "test"}
    audit = read_csv(Path("experiments/scenes/test_neighbors.csv"))
    groups = {r["id"]: r["scene"] for r in audit}
    ids = list(files)
    assert list(groups) == ids and len(ids) == 150 and len(set(files.values())) == 91
    assert len(set(groups.values())) == 71
    near = {r["id"] for r in audit if int(r["matches_pool"])}
    assert len(near) == 26
    report = read_report(Path("experiments/uhdll-4k-extended"))
    measurements = {m: by_id(report, m) for m in report["methods"]}
    grouped = read_report(RUNS / "grouped-42")
    assert grouped["manifest"] == report["manifest"]
    for m in grouped["methods"]:
        measurements[m.replace("learned_", "grouped_")] = by_id(grouped, m)
    comparisons = [
        ("grouped_refined", "learned_refined"), ("scene_refined", "learned_refined"),
        ("scene_refined", "grouped_refined"), ("scene_spatial", "grouped_spatial"),
        ("scene_spatial", "scene_global"), ("scene_spatial", "scene_no_spatial"),
        ("scene_refined", "scene_spatial"), ("scene_spatial", "scene_downsample"),
        ("scene_refined", "uhdfour"), ("scene_refined", "zeng"), ("scene_refined", "zero_dce"),
    ]
    results = []
    for m in ("hvi_cidnet", "retinexformer"):
        folder = Path("experiments/uhdll-extra") / m
        file = "first-67.csv" if (folder / "first-67.csv").is_file() else "per_image.csv"
        tiles = read_csv(folder / file)
        assert len(tiles) == (150 if m == "hvi_cidnet" else 67)
        assert [r["id"] for r in tiles] == ids[:len(tiles)]
        results.extend(compare(measurements[m], {r["id"]: r for r in tiles},
                               m + " whole - tiled", ids[:len(tiles)], groups))
        comparisons += [(m + "_uhdll", m), ("scene_refined", m), ("scene_refined", m + "_uhdll")]
    for run, suffix in (("public", ""), ("transfer", "_uhdll")):
        small = read_report(Path("experiments/scale") / run)
        assert small["manifest"] == report["manifest"] and small["downsample_long_edge"] == 960
        for m in ("hvi_cidnet", "retinexformer"):
            assert m in small["downsample_references"]
            assert next(r["sha256"] for r in small["references"] if r["method"] == m) == next(
                r["sha256"] for r in report["references"] if r["method"] == m + suffix)
            measurements[m + suffix + "_downsample"] = by_id(small, m)
            comparisons.append((m + suffix + "_downsample", m + suffix))
    for a, b in comparisons:
        results.extend(compare(measurements[a], measurements[b], f"{a} - {b}", ids, groups))
        results.extend(compare(measurements[a], measurements[b], f"{a} - {b}", ids, files, "gt_sha256"))
    write_csv(OUT / "整图与微调配对区间.csv", results)
    rows = []
    for method, records in measurements.items():
        assert list(records) == ids
        for subset, keys in (("all", ids), ("near_pool", sorted(near)), ("unmatched", sorted(set(ids) - near))):
            rows.append(dict(method=method, subset=subset, n=len(keys), scenes=len({groups[i] for i in keys}),
                             **{k: mean(records[i][k] for i in keys) for k in METRICS}))
    write_csv(OUT / "近重复场景分组对照.csv", rows)


def seams():
    rows = []
    for model in ("hvi_cidnet", "retinexformer"):
        for sample in sorted((RUNS / model / "samples").iterdir()):
            tiles = RUNS.parent / "uhdll-extra" / model / "samples" / sample.name
            for version, path in (("tiled", tiles / f"{model}.png"), ("whole", sample / f"{model}.png"),
                                  ("reference", sample / "gt.png")):
                with Image.open(path) as image:
                    frame = np.asarray(image, dtype=np.float32)
                for axis, boundaries in ((0, [720, 1440]), (1, [960, 1920, 2880])):
                    edges = np.abs(np.diff(frame, axis=axis))
                    adjacent = [i - 1 + offset for i in boundaries for offset in (-3, -2, -1, 1, 2, 3)]
                    rows.append(dict(method=model, id=sample.name, version=version, axis=("y", "x")[axis],
                                     jump=edges.take(np.subtract(boundaries, 1), axis=axis).mean().item(),
                                     nearby=edges.take(adjacent, axis=axis).mean().item()))
    write_csv(OUT / "拼接位置像素跳变.csv", rows)


def stability():
    rows, training = [], []
    split = Path("data/prepared/scenes.json")
    for folder in ("grouped", "scenes", "hvi_cidnet", "retinexformer"):
        is_lut = folder in ("grouped", "scenes")
        runs = []
        for seed in (42, 43, 44):
            report = read_report(RUNS / f"{folder}-{seed}")
            assert report["images"] == 150 and report["manifest"]["sha256"] == sha256(Path("data/prepared/uhdll-4k.json"))
            assert not report.get("reference_tiles") and not report.get("downsample_references")
            for variant in ("global", "spatial") if is_lut else (folder,):
                if is_lut:
                    ck = report["checkpoints"][variant]
                    weight = Path("experiments") / folder / str(seed) / f"{variant}.pt"
                else:
                    ck = report["references"][0]
                    weight = Path("experiments/transfer") / folder / f"{seed}.pth"
                assert sha256(weight) == ck["sha256"]
                history = json.loads(weight.with_suffix(".history.json").read_text())
                config = history["config"]
                assert config["seed"] == seed and len(history["epochs"]) == config["epochs"] == 18
                if not is_lut:
                    assert config["manifest_sha256"] == sha256(split) and config["method"] == folder
                best = max(history["epochs"], key=lambda e: e["val_psnr"])
                assert best["val_psnr"] == history["best_val_psnr"]
                training.append(dict(method=folder.rstrip("s") + "_" + variant if is_lut else folder + "_uhdll",
                                     seed=seed, manifest=config["manifest"], batch=config["batch"], lr=config["lr"],
                                     initial_psnr=history.get("initial_val_psnr"), best_epoch=best["epoch"],
                                     best_psnr=best["val_psnr"], last_psnr=history["epochs"][-1]["val_psnr"],
                                     weight=str(weight), sha256=ck["sha256"]))
            runs.append(report)
        for variant in runs[0]["methods"]:
            name = variant.replace("learned_", folder.rstrip("s") + "_") if is_lut else folder + "_uhdll"
            for metric in METRICS:
                scores = [r["summary"][variant][metric] for r in runs]
                rows.append(dict(method=name, metric=metric, seed42=scores[0], seed43=scores[1],
                                 seed44=scores[2], mean=mean(scores), sample_sd=stdev(scores)))
    write_csv(OUT / "分组训练三种子.csv", rows)
    write_csv(OUT / "分组选模与权重.csv", training)


def cross_dataset():
    overlap = read_csv(Path("experiments/cross/lol-overlap.csv"))
    seen = {r["v2_id"] for r in overlap if r["v1_train_input_id"]}
    assert len(seen) == 86 and len(overlap) == 100
    rows = []
    for dataset in ("LOL-v1", "LOL-v2-real"):
        root = Path("experiments/cross") / dataset
        for name in ("main", "old", "43", "44", "scenes-42", "scenes-43", "scenes-44",
                     "transfer-42", "transfer-43", "transfer-44"):
            report = read_report(root / name)
            assert report["manifest"]["sha256"] == sha256(Path(f"data/prepared/{dataset}.json"))
            for method in report["methods"]:
                if method.startswith("learned"):
                    prefix = "scene_" if name.startswith("scenes-") else "grouped_"
                    variant = method if name == "old" else method.replace("learned_", prefix)
                else:
                    variant = method + ("_uhdll" if name.startswith("transfer") else "")
                seed = (name.split("-")[-1] if name not in ("old", "main") else 42) if variant.startswith(
                    ("learned_", "grouped_", "scene_")) or variant.endswith("_uhdll") else ""
                samples = [r for r in report["per_image"] if r["method"] == method]
                assert len(samples) == (15 if dataset == "LOL-v1" else 100)
                subsets = {"all": samples}
                if dataset == "LOL-v2-real":
                    subsets["v1_train_shared"] = [r for r in samples if r["id"] in seen]
                    subsets["v1_train_unmatched"] = [r for r in samples if r["id"] not in seen]
                for subset, values in subsets.items():
                    rows.append(dict(dataset=dataset, subset=subset, n=len(values), method=variant, seed=seed,
                                     **{k: mean(r[k] for r in values) for k in METRICS}))
    write_csv(OUT / "LOL跨数据集测试.csv", rows)


if __name__ == "__main__":
    pairs()
    seams()
    stability()
    cross_dataset()
