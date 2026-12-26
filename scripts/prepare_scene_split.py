"""Check UHD-LL for nearly identical compositions, keeping every official test input."""
from collections import Counter
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse.csgraph import connected_components

from lumalut.data import dump_json, load_manifest, read_rgb
from lumalut.model import THUMB_SIDE

PREPARED = Path("data/prepared")
OUTPUT = Path("experiments/scenes")
THRESHOLD = .99


def digest(data):
    return hashlib.sha256(data).hexdigest()


def descriptor(image):
    gray = image.convert("L").resize((64, 36), Image.Resampling.BOX)
    vector = np.asarray(gray, dtype=np.float64).flatten()
    vector -= vector.mean()
    return vector / np.linalg.norm(vector)


def check_files(data):
    root = PREPARED / data["root"]
    side = data["train_side"]
    features = {}
    hashes = []
    for row in data["pairs"]:
        record = dict(id=row["id"], split=row["split"])
        for field in ("input", "gt"):
            path = root / row[field]
            image = read_rgb(path)
            assert image.size == (row["width"], row["height"])
            record[field] = digest(path.read_bytes())
            record[field + "_rgb"] = digest(image.tobytes())
            record[field + "_thumb"] = digest(image.resize((side, side), Image.Resampling.BOX).tobytes())
            if field == "input":
                thumb = image.resize((THUMB_SIDE, THUMB_SIDE), Image.Resampling.BOX)
            elif record[field] not in features:
                features[record[field]] = descriptor(image)
        if row["split"] != "test":
            with np.load(PREPARED / row["cache"]) as cached:
                assert digest(cached["gt"].tobytes()) == record["gt_thumb"]
                assert digest(cached["low"].tobytes()) == record["input_thumb"]
                assert np.array_equal(cached["thumb"], np.asarray(thumb))
        hashes.append(record)
    for field in ("input", "input_rgb", "input_thumb", "gt", "gt_rgb", "gt_thumb"):
        sets = [{r[field] for r in hashes if r["split"] == k} for k in ("train", "val", "test")]
        assert not (sets[0] & sets[1] or (sets[0] | sets[1]) & sets[2]), field
        print(field, *map(len, sets), flush=True)
    return hashes, features


def save_table(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = PREPARED / "grouped.json"
    data = load_manifest(source)
    original = {r["id"]: r["split"] for r in load_manifest(PREPARED / "train.json")["pairs"]}
    checksums, features = check_files(data)
    save_table("checksums.csv", checksums)
    # Compute correlation once for each distinct file. Connected components
    # keep all members together even when only adjacent pairs meet the cutoff.
    indices = {key: i for i, key in enumerate(features)}
    vectors = np.stack(list(features.values()))
    similarity = vectors @ vectors.T
    _, labels = connected_components(similarity >= THRESHOLD, directed=False)
    np.fill_diagonal(similarity, 0)
    print("Highest below cutoff, lowest above", similarity[similarity < THRESHOLD].max(),
          similarity[similarity >= THRESHOLD].min())
    groups = {r["id"]: int(labels[indices[r["gt"]]]) for r in checksums}
    split = {k: {groups[r["id"]] for r in checksums if r["split"] == k} for k in ("train", "val", "test")}
    pool = [r for r in checksums if r["split"] != "test"]
    pool_indices = [indices[r["gt"]] for r in pool]
    native = load_manifest(PREPARED / "uhdll-4k.json")
    native_test = {r["id"]: PREPARED / native["root"] / r["gt"] for r in native["pairs"] if r["split"] == "test"}
    assert list(native_test) == [r["id"] for r in checksums if r["split"] == "test"]
    audit, matches, keep = [], [], []
    for row, record in zip(data["pairs"], checksums, strict=True):
        key, part = row["id"], row["split"]
        group = groups[key]
        reason = ""
        if part == "test":
            i = indices[record["gt"]]
            j = similarity[i, pool_indices].argmax()
            native_vector = descriptor(read_rgb(native_test[key]))
            matches.append(dict(id=key, scene=group, matches_pool=int(group in split["train"] | split["val"]),
                                nearest_id=pool[j]["id"], correlation=similarity[i, pool_indices[j]],
                                native_down4_correlation=native_vector @ vectors[i]))
        elif group in split["test"]:
            reason = "near_test"
        elif part == "val" and group in split["train"]:
            reason = "near_train"
        if not reason:
            keep.append({**row, "scene": group})
        audit.append(dict(id=key, scene=group, original=original[key], grouped=part,
                          filtered="excluded" if reason else part, reason=reason))
    save_table("split.csv", audit)
    save_table("test_neighbors.csv", matches)
    counts, seen = {}, set()
    for part in ("train", "val", "test"):
        rows = [r for r in keep if r["split"] == part]
        scenes = {r["scene"] for r in rows}
        assert scenes.isdisjoint(seen)
        seen.update(scenes)
        counts[part] = dict(images=len(rows), scenes=len(scenes),
                            resolutions=dict(Counter(f"{r['width']}×{r['height']}" for r in rows)))
    assert len(keep) + sum(bool(r["reason"]) for r in audit) == len(data["pairs"])
    data.update(dataset="UHD-LL down4 · 近重复场景筛查", group_by="gt_64x36_pearson",
                threshold=THRESHOLD, source_sha256=digest(source.read_bytes()), counts=counts, pairs=keep)
    dump_json(PREPARED / "scenes.json", data)
    print(counts, Counter(r["reason"] for r in audit), "test matches", sum(r["matches_pool"] for r in matches))


if __name__ == "__main__":
    main()
