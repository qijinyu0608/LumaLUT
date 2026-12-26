import csv
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
pairs = json.loads(Path("data/prepared/scenes.json").read_text())["pairs"]
scenes = {r["id"]: r["scene"] for r in pairs if r["split"] == "test"}
ids = sorted(scenes)
index = np.unique([scenes[i] for i in ids], return_inverse=True)[1]
counts = np.bincount(index)
assert len(counts) == 71 and len(ids) == 150
draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
den = counts[draws].sum(axis=1)
results = []
for file in sorted((root / "fixed_mean").glob("s*.csv")):
    group = file.stem
    flat = {(r['seed'], r['id']): r for r in csv.DictReader(file.open())}
    normal = {}
    for seed in ('42','43','44'):
        path = root / "4k" / group / seed / "spatial/per_image.csv"
        for r in csv.DictReader(path.open()):
            if r['method'] == "learned_spatial":
                normal[seed, r['id']] = r
    assert normal.keys() == flat.keys() and len(flat) == 450
    for metric in ('psnr','ssim','lpips'):
        diff = np.array([[float(normal[s,i][metric])-float(flat[s,i][metric])
                          for i in ids] for s in ('42','43','44')])
        delta = diff.mean(axis=0)
        ci = np.percentile(np.bincount(index, weights=delta)[draws].sum(axis=1)/den, [2.5,97.5])
        results.append(dict(group=group, metric=metric, fixed=np.mean([float(r[metric]) for r in normal.values()]),
                            flat=np.mean([float(r[metric]) for r in flat.values()]),
                            delta=delta.mean(), low95=ci[0], high95=ci[1],
                            seed42=diff[0].mean(), seed43=diff[1].mean(), seed44=diff[2].mean(),
                            improved=int(((delta<0) if metric=='lpips' else (delta>0)).sum())))
with (root / "fixed_mean/intervals.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)

