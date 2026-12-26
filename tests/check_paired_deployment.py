"""Compare exported 4K PNG pixels with the scene-screened seed-42 checkpoints."""
import csv
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright
import torch

from lumalut.benchmark import sha256
from lumalut.data import image_tensor, read_rgb
from lumalut.model import apply_luts, load_model, local_map, thumbnail
from scripts.measure_browser import CHROME
from scripts.publish_paired import ROOT, TEST, VARIANTS, WEB, read


def reference(model, frame, thumb, refine):
    if refine and model.shadow is None:
        # The paired CUDA protocol denoises the source and looks up two identical tables.
        table, _ = model.lookup_tables(thumb)
        result = apply_luts(frame, table, table, local_map(thumb), refine=True)
    else:
        result = model(frame, thumb, refine=refine)
    return result[0].permute(1, 2, 0).mul(255).round().to(torch.int16).numpy()


def export(page):
    with page.expect_download(timeout=60000) as event:
        page.locator("#export").click()
    result = event.value
    try:
        with Image.open(result.path()) as image:
            assert image.format == "PNG" and image.size == (3840, 2160)
            return np.asarray(image.convert("RGB"), dtype=np.int16)
    finally:
        result.delete()


@torch.inference_mode()
def check(pages, writer, groups, entries, folder):
    manifest = read(TEST)
    for entry in entries:
        rgb = read_rgb(TEST.parent / manifest["root"] / entry["input"])
        path = folder / (entry["id"] + ".png")
        rgb.save(path, compress_level=1)
        frame = image_tensor(rgb).unsqueeze(0).float() / 255
        thumb = thumbnail(frame)
        for page in pages.values():
            page.locator("#files").set_input_files(path)
            expect(page.locator("#photo-name")).to_have_text(path.name)
        for group in groups:
            for page in pages.values():
                page.locator("#model-source").select_option(group["id"])
                expect(page.locator("#model-source")).to_have_value(group["id"])
            for key in VARIANTS:
                weights = ROOT / group["id"] / "42" / f"{key}.pt"
                info = group["models"][key]
                assert sha256(weights) == info["checkpoint_sha256"]
                model, _ = load_model(weights, "cpu")
                for page in pages.values():
                    page.locator(f'input[name="method"][value="{key}"]').check()
                    expect(page.locator("#model-name")).to_have_attribute("title", re.compile(info["sha256"]))
                    expect(page.locator("#strength")).to_have_value("100")
                for refine in (False, True):
                    expected = reference(model, frame, thumb, refine)
                    for engine, page in pages.items():
                        page.locator("#refine").set_checked(refine)
                        delta = np.abs(export(page) - expected)
                        writer.writerow([entry["id"], group["id"], key, 42, engine, int(refine), delta.mean(), delta.max()])
                        assert delta.max() <= 1, (entry["id"], group["id"], key, engine, refine, delta.max())
        print(entry["id"], "passed", file=sys.stderr)


def main():
    torch.set_num_threads(5)
    writer = csv.writer(sys.stdout)
    writer.writerow(["id", "group", "method", "seed", "engine", "refine", "mean_abs_8bit", "max_abs_8bit"])
    groups = [g for g in read(WEB / "index.json")["groups"] if g.get("label")]
    entries = [row for row in read(TEST)["pairs"] if row["split"] == "test"][:3]
    with TemporaryDirectory() as tmp, sync_playwright() as play:
        pages = {}
        for name, flag in [("WebGL 2 渲染", "--use-angle=metal"), ("CPU 兼容", "--disable-webgl")]:
            browser = play.chromium.launch(executable_path=CHROME, headless=True, args=[flag])
            page = pages[name] = browser.new_page()
            page.goto("http://127.0.0.1:8765/", wait_until="networkidle")
            expect(page.locator("#engine")).to_have_text(name)
        check(pages, writer, groups, entries, Path(tmp))
        for page in pages.values():
            page.context.browser.close()


if __name__ == "__main__":
    main()
