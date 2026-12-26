"""Download paired files from the authors' public UHD-LL Google Drive."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
import random
import time

import gdown
from PIL import Image
import requests

FOLDER = "1IneTwBsSiSSVXGoXQ9_hE1cO2d4Fd4DN"
CHECKPOINT = "1V3ncAtXztN33qSQaT2PrysCkRc_baR4w"


def fetch(file_id, path):
    if path.exists():
        with Image.open(path) as image:
            image.verify()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get("https://drive.usercontent.google.com/download",
                              params={"id": file_id, "export": "download"},
                              stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                if not response.headers.get("Content-Type", "").startswith("image/"):
                    raise ValueError("共享地址没有返回图像")
                with temp.open("wb") as out:
                    for block in response.iter_content(256 * 1024):
                        out.write(block)
            with Image.open(temp) as image:
                image.verify()
            temp.replace(path)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--train", type=int, default=0, help="训练对数，0 表示全部")
    parser.add_argument("--test", type=int, default=0, help="测试对数，0 表示全部")
    parser.add_argument("--test-only", action="store_true", help="只下载测试集")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--checkpoint", type=Path, help="同时下载 UHDFour 官方权重")
    args = parser.parse_args()
    if min(args.train, args.test) < 0 or args.workers < 1:
        parser.error("计数须为非负，workers 至少为 1")
    if args.checkpoint and not args.checkpoint.exists():
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=CHECKPOINT, output=str(args.checkpoint), quiet=True, resume=True, use_cookies=False)
        print("已下载 UHDFour 权重", flush=True)

    listing = gdown.download_folder(id=FOLDER, quiet=True, skip_download=True)
    grouped = {}
    for entry in listing:
        relative = PurePosixPath(entry.path)
        if len(relative.parts) != 3 or relative.suffix.lower() not in {".jpeg", ".jpg", ".png"}:
            continue
        split, kind, _ = relative.parts
        grouped.setdefault((split, relative.stem.casefold()), {})[kind] = (entry.id, args.root / relative)
    work = []
    splits = [("testing_set", args.test)]
    if not args.test_only:
        splits.append(("training_set", args.train))
    for split, limit in splits:
        ids = sorted(key for (name, key), pair in grouped.items()
                     if name == split and pair.keys() == {"input", "gt"})
        if not ids:
            raise SystemExit(f"公开目录中找不到成对文件：{split}")
        random.Random(args.seed).shuffle(ids)
        chosen = ids[:limit] if limit else ids
        for key in chosen:
            work.extend(grouped[split, key].values())
        print(f"{split} 已选 {len(chosen)} / {len(ids)} 对", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, file_id, path): path for file_id, path in work}
        for index, task in enumerate(as_completed(futures), 1):
            try:
                task.result()
            except Exception as error:
                failed.append(f"{futures[task]} ({error})")
                if len(failed) <= 3:
                    print(failed[-1], flush=True)
            if index % 20 == 0 or index == len(work):
                print(f"{index - len(failed)} / {len(work)} 张已校验，{len(failed)} 张失败", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} 张失败，重新执行可继续下载。")


if __name__ == "__main__":
    main()
