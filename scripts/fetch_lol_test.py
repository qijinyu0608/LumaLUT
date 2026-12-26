"""Fetch only the paired public LOL-v1 eval15 and LOL-v2 Real test PNGs."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from PIL import Image

from lumalut.data import prepare


HOST = os.getenv("HF_ENDPOINT", "https://huggingface.co")
V1 = "Benxelua/LOL_v1", "98b0a016db20b0cd227f2f607842c981c03f946b"
V2 = "okhater/lolv2-real", "db2979107f7c22d372c6e4f1b06fd6203069af0a"


def fetch(job):
    url, path = job
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        temp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--connect-timeout", "10", "--max-time", "60",
                        "--retry", "3", "--retry-all-errors", url, "-o", str(temp)], check=True)
        with Image.open(temp) as image:
            if image.format != "PNG":
                raise ValueError(url)
            image.verify()
        temp.replace(path)


def download(name, repo, revision, folders, ids):
    root = Path("data") / name
    urls = [(f"{HOST}/datasets/{repo}/resolve/{revision}/{folder}/{key}.png",
             root / "testing_set" / side / f"{key}.png")
            for key in ids for side, folder in zip(("input", "gt"), folders)]
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(fetch, urls))
    prepare(root, Path("data/prepared") / f"{name}.json", name, 160, .1, 42, False, test_only=True)


def training_hashes(repo, revision, folder):
    # LFS OIDs are SHA-256 of the actual files, not the pointer files.
    url = f"{HOST}/api/datasets/{repo}/tree/{revision}/{folder}?recursive=false&limit=1000"
    files = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "40", url]))
    hashes = {Path(x["path"]).stem: x["lfs"]["oid"] for x in files if x["path"].endswith(".png")}
    assert len(hashes) == 485
    return hashes


def audit():
    low = training_hashes(*V1, "our485/low")
    high = training_hashes(*V1, "our485/high")
    second = training_hashes("bainianzzz/lolv1", "6bf88b0cb81312dbcc53b1301b74e364fdd091dd", "train/input")
    assert set(low.values()) == set(second.values())
    lookup = {v: k for k, v in low.items()}
    eval15 = {hashlib.sha256(p.read_bytes()).hexdigest(): p.stem
              for p in Path("data/LOL-v1/testing_set/input").glob("*.png")}
    assert not lookup.keys() & eval15.keys()
    path = Path("experiments/cross/lol-overlap.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["v2_id", "input_sha256", "gt_sha256", "v1_train_input_id", "v1_test_input_id",
                         "v1_train_gt_matched"])
        for p in sorted(Path("data/LOL-v2-real/testing_set/input").glob("*.png")):
            x = hashlib.sha256(p.read_bytes()).hexdigest()
            y = hashlib.sha256((p.parent.parent / "gt" / p.name).read_bytes()).hexdigest()
            writer.writerow([p.stem, x, y, lookup.get(x), eval15.get(x), int(y in high.values())])


if __name__ == "__main__":
    download("LOL-v1", *V1,
             ("eval15/low", "eval15/high"), [1, 22, 23, 55, 79, 111, 146, 179, 493, 547, 665, 669, 748, 778, 780])
    download("LOL-v2-real", *V2,
             ("Test/Input", "Test/GT"), [f"{i:05}" for i in range(690, 790)])
    audit()
