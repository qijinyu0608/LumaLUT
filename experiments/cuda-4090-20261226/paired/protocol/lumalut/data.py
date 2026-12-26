"""Validate pairs, keep the official test split and cache training thumbnails."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from .model import THUMB_SIDE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()


def indexed_images(folder):
    if not folder.is_dir():
        raise ValueError(f"缺少目录 {folder}")
    found = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = str(path.relative_to(folder).with_suffix("")).casefold()
        if key in found:
            raise ValueError(f"文件名重复 {found[key]} 和 {path}")
        found[key] = path
    if not found:
        raise ValueError(f"目录中没有图像 {folder}")
    return found


def scan_pairs(root, split):
    low = indexed_images(root / split / "input")
    gt = indexed_images(root / split / "gt")
    missing_input = sorted(gt.keys() - low.keys())
    missing_gt = sorted(low.keys() - gt.keys())
    if missing_input or missing_gt:
        raise ValueError(f"{split} 存在未配对样本。缺 input {len(missing_input)} 个 {missing_input[:3]}，"
                         f"缺 gt {len(missing_gt)} 个 {missing_gt[:3]}")
    return [(key, low[key], gt[key]) for key in sorted(low)]


def dump_json(path, payload, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def grouped_split(train, test, count, seed):
    """Keep all exposures of a byte-identical reference on the same side."""
    def digest(pair):
        with pair[2].open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    groups = {}
    for pair in train:
        groups.setdefault(digest(pair), []).append(pair)
    if len(groups) < 2:
        raise ValueError("按真值分组至少需要两份不同的训练参考图")
    if any(digest(pair) in groups for pair in test):
        raise ValueError("训练池与测试集共享参考图，请检查原始划分")
    shuffled = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val, fit = [], []
    for group in shuffled:
        (val if len(val) + len(group) <= count else fit).extend(group)
    if not val:
        raise ValueError("验证集目标数小于最小真值组，请提高 --val-fraction")
    rng.shuffle(fit)
    return fit, val


def prepare(root, output, label, train_side, val_fraction, seed, require_4k, test_only=False, group_by_gt=False):
    root = root.resolve()
    train = [] if test_only else scan_pairs(root, "training_set")
    test = scan_pairs(root, "testing_set")
    if overlaps := {i[0] for i in train} & {i[0] for i in test}:
        raise ValueError(f"训练和测试文件名重复 {sorted(overlaps)[:4]}")
    if not test_only and len(train) < 2:
        raise ValueError("至少需要两对训练集图像以划分验证集")
    val_count = max(1, min(len(train) - 1, round(len(train) * val_fraction))) if train else 0
    root_relative = os.path.relpath(root, output.parent.resolve())
    manifest = {"format": "lumalut-pairs-v1", "dataset": label, "root": root_relative, "seed": seed,
                "train_side": train_side, "counts": {}, "pairs": []}
    if group_by_gt and train:
        train, val = grouped_split(train, test, val_count, seed)
        manifest["group_by"] = "gt_file_sha256"
    else:
        random.Random(seed).shuffle(train)
        train, val = train[val_count:], train[:val_count]
    for split, pairs in [("train", train), ("val", val), ("test", test)]:
        dimensions = Counter()
        for key, low_path, gt_path in pairs:
            low, gt = read_rgb(low_path), read_rgb(gt_path)
            if low.size != gt.size:
                raise ValueError(f"{key} 尺寸不匹配 {low.size} / {gt.size}")
            width, height = low.size
            if require_4k and (width * height < 8_000_000 or max(width, height) < 3840):
                raise ValueError(f"{key} 为 {width}×{height}，不满足 4K 检查")
            dimensions[f"{width}×{height}"] += 1
            entry = {"id": key, "split": split, "input": str(low_path.relative_to(root)),
                     "gt": str(gt_path.relative_to(root)), "width": width, "height": height}
            if split != "test":
                cache_key = hashlib.sha256(f"{split}/{key}/{train_side}".encode()).hexdigest()[:20]
                cache = output.parent / f"{output.stem}_thumbs" / f"{cache_key}.npz"
                cache.parent.mkdir(parents=True, exist_ok=True)
                # Paired images use the same resizing. The descriptor has a separate fixed input size.
                shape = (train_side, train_side)
                np.savez(cache, low=np.asarray(low.resize(shape, Image.Resampling.BOX)),
                         gt=np.asarray(gt.resize(shape, Image.Resampling.BOX)),
                         thumb=np.asarray(low.resize((THUMB_SIDE, THUMB_SIDE), Image.Resampling.BOX)))
                entry["cache"] = str(cache.relative_to(output.parent))
            manifest["pairs"].append(entry)
        manifest["counts"][split] = {"images": len(pairs), "resolutions": dict(dimensions)}
        print(f"{split}: {len(pairs)} 对 {dict(dimensions)}", flush=True)
    dump_json(output, manifest)
    return manifest


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != "lumalut-pairs-v1":
        raise ValueError(f"无法识别的数据清单 {path}")
    return manifest


class CachedPairs(Dataset):
    def __init__(self, manifest_path, split, augment=False):
        self.directory = manifest_path.parent
        self.entries = [item for item in load_manifest(manifest_path)["pairs"] if item["split"] == split]
        self.augment = augment
        if not self.entries:
            raise ValueError(f"{manifest_path} 没有 {split} 样本")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path = self.directory / self.entries[index]["cache"]
        with np.load(path, allow_pickle=False) as pair:
            images = [torch.from_numpy(pair[key]).permute(2, 0, 1) for key in ("low", "gt", "thumb")]
        if self.augment and torch.rand(()) < .5:
            images = [image.flip(2) for image in images]
        return images
