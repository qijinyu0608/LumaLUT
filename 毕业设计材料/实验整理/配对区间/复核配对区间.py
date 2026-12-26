"""按原始真值文件分簇重采样，同步计算逐图重采样下的配对区间。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]
pairs = [
    ("learned_spatial", "learned_global"),
    ("learned_spatial", "learned_no_spatial"),
    ("learned_refined", "learned_spatial"),
    ("learned_downsample", "learned_spatial"),
    ("learned_refined", "learned_downsample"),
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


path = root / "data/prepared/uhdll-4k.json"
manifest = json.loads(path.read_text())
test = sorted((r for r in manifest["pairs"] if r["split"] == "test"), key=lambda r: r["id"])
ids = [r["id"] for r in test]
assert len(ids) == len(set(ids)) == 150
clusters, membership = {}, []
for row in test:
    gt = path.parent / manifest["root"] / row["gt"]
    digest = hashlib.sha256(gt.read_bytes()).digest()
    membership.append(clusters.setdefault(digest, len(clusters)))
sizes = np.bincount(membership)
assert len(sizes) == 91

table = {r["method"]: r for r in read_csv(here.parent / "4K对比总表.csv")}
expected = {(i, method) for i in ids for method in table}
raw = read_csv(root / "experiments/uhdll-4k/per_image.csv")
extra = read_csv(here.parent / "LPIPS逐图.csv")
raw_index = {(r["id"], r["method"]): r for r in raw}
lpips = {(r["id"], r["method"]): float(r["lpips_squeeze_v01_4k"]) for r in extra}
assert len(raw) == len(extra) == len(expected) == 1800
assert raw_index.keys() == lpips.keys() == expected
assert all((r["width"], r["height"]) == ("3840", "2160") for r in raw)

scores = {}
for method in {m for pair in pairs for m in pair}:
    scores[method] = np.array([
        (float(raw_index[i, method]["psnr"]), float(raw_index[i, method]["ssim"]), lpips[i, method])
        for i in ids
    ])
    columns = ("PSNR_dB_mean", "SSIM_mean", "LPIPS_squeeze_v01_mean")
    np.testing.assert_allclose(scores[method].mean(axis=0), [float(table[method][c]) for c in columns],
                               rtol=0, atol=1e-12)

previous = {(r["A"], r["B"], r["metric"]): r for r in read_csv(here.parent / "配对比较汇总.csv")}
cluster_draws = np.random.default_rng(42).integers(len(sizes), size=(10_000, len(sizes)))
image_draws = np.random.default_rng(42).integers(len(ids), size=(10_000, len(ids)))
sample_sizes = sizes[cluster_draws].sum(axis=1)
rows = []
for a, b in pairs:
    for metric, delta in zip(("psnr", "ssim", "lpips"), (scores[a] - scores[b]).T):
        mean = delta.mean()
        improved = np.count_nonzero(delta < 0 if metric == "lpips" else delta > 0)
        if (a, b) in pairs[:4] and metric != "lpips":
            old = previous[a, b, metric]
            assert int(old["n"]) == len(ids) and int(old["positive"]) == improved
            assert abs(mean - float(old["mean_A_minus_B"])) < 1e-12
        # 重复抽到某簇时同时重复其差值总和和图数，保持按图加权。
        totals = np.bincount(membership, weights=delta)
        clustered = totals[cluster_draws].sum(axis=1) / sample_sizes
        main_ci = np.percentile(clustered, [2.5, 97.5])
        image_ci = np.percentile(delta[image_draws].mean(axis=1), [2.5, 97.5])
        rows.append((a, b, metric, len(ids), len(sizes), mean, *main_ci, *image_ci, improved))

with (here / "配对均值差区间.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["A", "B", "metric", "n", "gt_clusters", "mean_A_minus_B",
                     "cluster_ci95_low", "cluster_ci95_high", "image_ci95_low", "image_ci95_high", "improved"])
    writer.writerows(rows)
print(f"已核对 {len(ids)} 对 4K 图像、{len(sizes)} 簇真值和八行原配对统计，写入 {len(rows)} 组区间。")
