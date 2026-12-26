"""Compare browser PNG downloads with archived PyTorch pixels at matched settings."""

import argparse
import csv
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from scripts.measure_browser import CHROME


def check_odd_size(page):
    """A fractional reduction ratio must not disable refinement on opaque pixels."""
    import torch

    from lumalut.data import image_tensor
    from lumalut.model import load_model, thumbnail

    y, x = np.indices((81, 63))
    rgb = np.stack([(x + 3*y) % 35, (2*x + y) % 71, (x + 7*y) % 63], axis=2).astype(np.uint8)
    with torch.inference_mode():
        model, _ = load_model("experiments/spatial.pt", "cpu")
        frame = image_tensor(rgb).unsqueeze(0).float() / 255
        result = model(frame, thumbnail(frame), refine=True)
        expected = result[0].permute(1, 2, 0).mul(255).round().numpy()
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    page.locator("#files").set_input_files(
        {"name": "odd.png", "mimeType": "image/png", "buffer": buffer.getvalue()}
    )
    expect(page.locator("#photo-name")).to_have_text("odd.png")
    expect(page.locator("#refine")).to_be_checked()
    with page.expect_download() as event:
        page.locator("#export").click()
    with Image.open(event.value.path()) as image:
        np.testing.assert_allclose(np.asarray(image.convert("RGB")), expected, atol=1, rtol=0)
    event.value.delete()


def quality_against_ground_truth(actual, reference, ground_truth):
    import torch

    from lumalut.benchmark import quality
    from lumalut.data import image_tensor

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    with torch.inference_mode():
        prediction, baseline, target = [
            image_tensor(image).unsqueeze(0).to(device, dtype=torch.float32) / 255
            for image in (actual, reference, ground_truth)
        ]
        return quality(prediction, target), quality(baseline, target)


def compare(browser, engine, writer, quality_only=False):
    page = browser.new_page()
    page.goto("http://127.0.0.1:8765/", wait_until="networkidle")
    expect(page.locator("#engine")).to_have_text(
        "WebGL 2 渲染" if engine == "webgl2" else "CPU 兼容"
    )
    page.locator("#model-source").select_option("uhdll")
    expect(page.locator("#model-name")).to_have_text("LumaLUT-UHD-LL.json")
    expect(page.locator("#strength")).to_have_value("100")
    folders = sorted(p for p in Path("experiments/uhdll-4k/samples").iterdir() if p.is_dir())
    assert folders, "No archived 4K samples"
    for folder in folders:
        page.locator("#files").set_input_files(folder / "input.png")
        expect(page.locator("#status")).to_contain_text("已载入 1 张")
        for name, method, refine in [
            ("learned_no_spatial", "global", False),
            ("learned_spatial", "spatial", False),
            ("learned_refined", "spatial", True),
        ]:
            page.locator(f'input[name="method"][value="{method}"]').check()
            if method == "spatial":
                page.locator("#refine").set_checked(refine)
            with page.expect_download() as event:
                page.locator("#export").click()
            download = event.value
            with (
                Image.open(download.path()) as actual,
                Image.open(folder / f"{name}.png") as ref,
            ):
                assert actual.format == "PNG" and actual.size == ref.size == (3840, 2160)
                actual_rgb = np.asarray(actual.convert("RGB"))
                reference_rgb = np.asarray(ref.convert("RGB"))
            delta = np.abs(actual_rgb.astype(np.int16) - reference_rgb.astype(np.int16))
            maximum = int(delta.max())
            assert maximum <= 1, (folder.name, engine, name, "max channel difference", maximum)
            if quality_only:
                with Image.open(folder / "gt.png") as target:
                    assert target.size == (3840, 2160)
                    ground_truth = np.asarray(target.convert("RGB"))
                deployed, baseline = quality_against_ground_truth(
                    actual_rgb, reference_rgb, ground_truth
                )
                writer.writerow([folder.name, engine, name] + [
                    value
                    for metric in ("psnr", "ssim")
                    for value in (deployed[metric], baseline[metric], deployed[metric] - baseline[metric])
                ])
                download.delete()
                continue
            writer.writerow(
                [
                    folder.name,
                    engine,
                    name,
                    float(delta.mean()),
                    np.percentile(delta, 99),
                    maximum,
                    float((delta <= 1).mean()),
                ]
            )
            download.delete()
    if quality_only:
        check_odd_size(page)
    page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-output", type=Path, help="write ground-truth PSNR/SSIM to this CSV")
    args = parser.parse_args()
    out = args.quality_output or Path("毕业设计材料/系统/浮点缩放部署像素.csv")
    tmp = out.with_suffix(".partial.csv")
    with (
        tmp.open("w", encoding="utf-8-sig", newline="") as f,
        sync_playwright() as play,
    ):
        writer = csv.writer(f)
        header = ["id", "engine", "method"]
        if args.quality_output:
            header += ["browser_psnr_db", "pytorch_psnr_db", "delta_psnr_db",
                       "browser_ssim", "pytorch_ssim", "delta_ssim"]
        else:
            header += ["mean_abs_8bit", "p99_abs_8bit", "max_abs_8bit", "fraction_within_one"]
        writer.writerow(header)
        for engine, flags in [
            ("webgl2", ["--use-angle=metal"]),
            ("cpu", ["--disable-webgl"]),
        ]:
            browser = play.chromium.launch(
                executable_path=CHROME, headless=True, args=flags
            )
            try:
                compare(browser, engine, writer, quality_only=args.quality_output is not None)
            finally:
                browser.close()
    tmp.replace(out)
