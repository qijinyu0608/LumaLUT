"""核查两份清单的源文件和选模缓存，按真值重合情况重算冻结权重验证均值。"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parents[2]
prepared = root / "data/prepared"
validation = here.parent / "验证集冻结权重复测"
report = json.loads((validation / "report.json").read_text())
test_report = json.loads((root / "experiments/uhdll-4k/report.json").read_text())


def write_csv(name, rows):
    with (here / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def groups(rows, key):
    members = defaultdict(set)
    for row in rows:
        members[row[key]].add(row["id"])
    return {frozenset(ids) for ids in members.values()}


sources = defaultdict(list)
for version, archive, size in [("down4", report, (960, 540)), ("4K", test_report, (3840, 2160))]:
    path = root / archive["manifest"]["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == archive["manifest"]["sha256"]
    manifest = json.loads(path.read_text())
    pairs = manifest["pairs"]
    assert len({p["id"] for p in pairs}) == len(pairs)
    for p in pairs:
        split = p["split"]
        row = dict(version=version, split=split, id=p["id"])
        for role in ("input", "gt"):
            data = (prepared / manifest["root"] / p[role]).read_bytes()
            with Image.open(BytesIO(data)) as image:
                assert image.size == (p["width"], p["height"]) == size, p["id"]
            row[role + "_sha256"] = hashlib.sha256(data).hexdigest()
        row["cached_gt_sha256"] = ""
        if split != "test":
            with np.load(prepared / p["cache"], allow_pickle=False) as cache:
                target = cache["gt"]
                assert target.shape == (160, 160, 3) and target.dtype == np.uint8
                row["cached_gt_sha256"] = hashlib.sha256(target.tobytes()).hexdigest()
        sources[version, split].append(row)
    rows = [r for (v, _), items in sources.items() if v == version for r in items]
    assert len({r["input_sha256"] for r in rows}) == len(pairs)
    counts = Counter((r["split"], r["gt_sha256"]) for r in rows)
    for r in rows:
        for split in ("train", "val", "test"):
            r[split + "_gt_count"] = counts[split, r["gt_sha256"]]

train, val = sources["down4", "train"], sources["down4", "val"]
down_test, native = sources["down4", "test"], sources["4K", "test"]
assert list(map(len, (train, val, down_test, native))) == [1800, 200, 150, 150]
for variant in ("global", "spatial"):
    config = json.loads((root / f"experiments/{variant}.history.json").read_text())["config"]
    assert config["train_ids"] == [r["id"] for r in train]
    assert config["val_ids"] == [r["id"] for r in val]
assert groups(train + val, "gt_sha256") == groups(train + val, "cached_gt_sha256")
assert all(r["test_gt_count"] == 0 for r in train + val)
test_groups = groups(native, "gt_sha256")
assert groups(down_test, "gt_sha256") == test_groups
assert Counter(map(len, test_groups)) == {1: 68, 2: 2, 3: 7, 4: 13, 5: 1}
assert [len(groups(rows, "gt_sha256")) for rows in (train, val)] == [882, 186]
shared = [r for r in val if r["train_gt_count"]]
unmatched = [r for r in val if not r["train_gt_count"]]
assert len(groups(shared, "gt_sha256")) == 127 and len(shared) == 141
assert sum(r["val_gt_count"] > 0 for r in train) == 334

methods = ("learned_no_spatial", "learned_spatial", "learned_refined")
metrics = ("psnr", "ssim", "gradient_mae")
with (validation / "per_image.csv").open(encoding="utf-8-sig", newline="") as stream:
    raw = list(csv.DictReader(stream))
scores = {(r["id"], r["method"]): r for r in raw}
assert len(scores) == len(raw) == len(report["per_image"]) == 600
assert set(scores) == {(r["id"], m) for r in val for m in methods}
assert report["checkpoints"]["spatial"] == test_report["checkpoints"]["spatial"]
for r in report["per_image"]:
    record = scores[r["id"], r["method"]]
    assert (record["width"], record["height"]) == ("960", "540")
    assert all(float(record[k]) == r[k] for k in metrics)

summary = []
for label, rows in [("shared", shared), ("unmatched", unmatched), ("all", val)]:
    for method in methods:
        averages = {k: mean(float(scores[r["id"], method][k]) for r in rows) for k in metrics}
        if label == "all":
            assert all(abs(v - report["summary"][method][k]) < 1e-12 for k, v in averages.items())
        summary.append(dict(group=label, pairs=len(rows), unique_gt=len(groups(rows, "gt_sha256")),
                            method=method, **averages))
write_csv("逐对文件摘要.csv", train + val + down_test + native)
write_csv("验证分组均值.csv", summary)
print("通过：两版清单、4,600 个源文件、2,000 份真值缓存与 600 行验证复测记录。")
