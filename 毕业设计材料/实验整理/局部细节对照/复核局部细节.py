"""复用评测归档的无损 PNG，按输入和真值定位，原像素拼版并复算局部画质。"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lumalut.benchmark import quality, sha256
from lumalut.data import image_tensor

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parents[2] / "experiments/uhdll-4k"
METHODS = {
    "input": "低光输入",
    "learned_spatial": "原生双表",
    "learned_refined": "双表加衰减",
    "learned_downsample": "长边 960 再放大",
    "gt": "参考真值",
}


def regions(low, gt):
    luma = [.2126, .7152, .0722]
    tiles = []
    for y in range(0, 2160 - 255, 256):
        for x in range(0, 3840 - 255, 256):
            box = (x, y, x + 256, y + 256)
            a, b = [np.asarray(img.crop(box)) @ luma for img in (low, gt)]
            gradient = (np.abs(np.diff(b, axis=0)).mean() + np.abs(np.diff(b, axis=1)).mean()) / 2
            contrast = max(abs(b[:128].mean() - b[128:].mean()), abs(b[:, :128].mean() - b[:, 128:].mean()))
            tiles.append((box, a.mean(), b.std(), gradient, contrast))
    dark = sorted(tiles, key=lambda t: t[1])[:60]
    return {
        "平坦暗区": min(dark, key=lambda t: t[2]),
        "细纹理": max(tiles, key=lambda t: t[3]),
        "明暗交界": max(tiles, key=lambda t: t[4]),
    }


def tensor(image):
    return image_tensor(image).unsqueeze(0).float() / 255


def compare(sid, records, writer):
    folder = ARCHIVE / "samples" / sid
    images = {m: Image.open(folder / f"{m}.png") for m in METHODS}
    assert all(img.mode == "RGB" and img.size == (3840, 2160) for img in images.values())
    gt = images["gt"]
    windows = regions(images["input"], gt)
    target = np.asarray(gt, dtype=np.float32)
    for method, image in images.items():
        if method != "gt":
            mse = np.square(np.asarray(image) - target).mean(dtype=np.float64)
            psnr = 10 * np.log10(255 ** 2 / mse)
            assert abs(psnr - records[sid, method]) < .0001, (sid, method, psnr)

    board = Image.new("RGB", (1540, 1022), "white")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 24)
    small = font.font_variant(size=20)
    ink, teal = "#182e38", "#146357"
    draw.text((14, 30), f"UHD-LL  {sid.split('_')[0]}", font=small, fill=teal, anchor="lm")
    for i, name in enumerate(METHODS.values()):
        draw.text((310 + 272 * i, 30), name, font=font, fill=ink, anchor="mm")
    for j, (region, (box, *selection)) in enumerate(windows.items()):
        top = 58 + j * 308
        x, y = box[:2]
        draw.text((14, top + 108), region, font=font, fill=teal, anchor="lm")
        draw.text((14, top + 148), f"({x}, {y})", font=small, fill=ink, anchor="lm")
        reference = tensor(gt.crop(box))
        for i, (method, image) in enumerate(images.items()):
            crop = image.crop(box)
            left = 182 + 272 * i
            board.paste(crop, (left, top))
            if method == "gt":
                continue
            score = quality(tensor(crop), reference)
            writer.writerow([sid, region, x, y, 256, 256, method, score["psnr"], score["ssim"],
                             score["gradient_mae"], *selection])
            text = "{psnr:.2f} / {ssim:.4f} / {gradient_mae:.5f}".format(**score)
            draw.text((left + 128, top + 276), text, font=small, fill=ink, anchor="mm")
    draw.line((14, 969, 1526, 969), fill="#abc3bc", width=2)
    draw.text((14, 994), "左侧为左上角坐标，窗口为 256 × 256 像素", font=small, fill=ink, anchor="lm")
    draw.text((1526, 994), "图下依次为 PSNR（dB） / SSIM / 梯度 MAE", font=small, fill=ink, anchor="rm")
    board.save(OUT / f"{sid.split('_')[0]}.png")


samples = ARCHIVE / "samples"
assert sha256(samples / "1009_uhd_ll/gt.png") == sha256(samples / "1024_uhd_ll/gt.png")
with (ARCHIVE / "per_image.csv").open() as source:
    records = {(r["id"], r["method"]): float(r["psnr"]) for r in csv.DictReader(source)}
with (OUT / "局部指标.csv").open("w", encoding="utf-8-sig", newline="") as dest:
    writer = csv.writer(dest)
    writer.writerow(["id", "region", "x", "y", "width", "height", "method", "psnr_db", "ssim", "gradient_mae",
                     "input_luma_mean", "gt_luma_std", "gt_luma_gradient", "gt_half_contrast"])
    for sid in ("1003_uhd_ll", "1009_uhd_ll", "1024_uhd_ll"):
        compare(sid, records, writer)
        print(f"{sid} 全图 PSNR 核对通过，已复算三个区域。")
