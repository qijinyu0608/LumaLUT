"""Check paired evaluation through the workbench and reproduce its numbers from exported pixels."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright


def reference_metrics(rgb, target):
    prediction = rgb.astype(np.float64) / 255
    truth = target.astype(np.float64) / 255
    error = prediction - truth
    mse = np.mean(error ** 2)
    psnr = -10 * np.log10(mse) if mse else np.inf
    mae = np.mean(np.abs(error))
    if min(rgb.shape[:2]) < 11:
        return psnr, mae, None

    weights = np.exp(-(np.arange(-5, 6) ** 2) / (2 * 1.5 ** 2))
    kernel = np.outer(weights, weights) / weights.sum() ** 2

    def blur(values):
        windows = np.lib.stride_tricks.sliding_window_view(values, (11, 11), axis=(0, 1))
        return np.einsum("ijchw,hw->ijc", windows, kernel)

    mx, my = blur(prediction), blur(truth)
    vx = blur(prediction ** 2) - mx ** 2
    vy = blur(truth ** 2) - my ** 2
    cov = blur(prediction * truth) - mx * my
    ssim = (2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2)
    ssim /= (mx ** 2 + my ** 2 + 0.01 ** 2) * (vx + vy + 0.03 ** 2)
    return psnr, mae, ssim.mean()


def check_metrics(row, prefix, expected):
    for column, value in zip(["psnr_db", "mae", "ssim"], expected):
        actual = row[f"{prefix}_{column}"]
        if value is None:
            assert actual == "", actual
        else:
            np.testing.assert_allclose(float(actual), value, rtol=1e-6, atol=1e-8,
                                       err_msg=f"{prefix}_{column}")


def read_csv(page):
    with page.expect_download() as event:
        page.locator("#eval-export").click()
    data = event.value.path().read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def evaluate(page):
    page.locator("#eval-run").click()
    expect(page.locator("#eval-results .eval-current")).to_be_visible(timeout=60000)
    expect(page.locator("#eval-export")).to_be_enabled()


def exercise(browser, url, directory, cpu):
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url, wait_until="networkidle")
    expect(page.locator("#count")).to_have_text("3")
    expect(page.locator("#engine")).to_have_text("CPU 兼容" if cpu else "WebGL 2 渲染")

    # Begin a real 4K evaluation and cancel while full-size processing is pending.
    expect(page.locator("#photo-name")).to_have_text("窗边花束.jpg")
    page.locator("#show-evaluation").click()
    expect(page.locator("#evaluation-dialog")).to_be_visible()
    page.locator("#eval-example").click()
    expect(page.locator("#eval-run")).to_be_enabled(timeout=15000)
    page.locator("#eval-run").click()
    page.locator("#eval-cancel").click()
    expect(page.locator("#eval-run")).to_be_enabled()
    expect(page.locator("#eval-export")).to_be_disabled()
    expect(page.locator("#eval-status")).to_contain_text("取消")
    evaluate(page)
    full_size, = read_csv(page)
    assert full_size["weights_source"] == "paired" and full_size["refine"] == "true"
    assert full_size["method"] == "spatial" and full_size["weights_id"] and full_size["weights_sha256"]
    assert (int(full_size["width"]), int(full_size["height"])) == (3840, 2160)
    archived = page.request.get(f"{url.rstrip('/')}/benchmark.json").json()["per_image"]
    baseline = next(row for row in archived if row["id"] == "914_uhd_ll" and row["method"] == "input")
    # Allow the small differences between the browser and offline JPEG decoders.
    np.testing.assert_allclose(float(full_size["input_psnr_db"]), baseline["psnr"], atol=0.03)
    np.testing.assert_allclose(float(full_size["input_ssim"]), baseline["ssim"], atol=0.002)
    page.locator("#close-evaluation").click()
    page.locator("#queue-next").click()
    page.locator("#show-evaluation").click()
    expect(page.locator("#eval-run")).to_be_disabled()
    expect(page.locator("#eval-export")).to_be_disabled()
    page.locator("#close-evaluation").click()

    # A non-flat low-light pattern exercises channels and edges in the SSIM windows.
    y, x = np.indices((29, 41))
    rgb = np.stack([(x * 7 + y * 3) % 89, (x * 2 + y * 9) % 109, (x * 5 + y * 2) % 129], axis=-1).astype("uint8")
    target = np.round(255 * (rgb / 255) ** 0.69).astype("uint8")
    source_path, gt_path = directory / "待增强,图.png", directory / "参考,图.png"
    tiny_path, tiny_gt = directory / "小图.png", directory / "小图参考.png"
    Image.fromarray(rgb).save(source_path)
    Image.fromarray(target).save(gt_path)
    Image.fromarray(rgb[:9, :20]).save(tiny_path)
    Image.fromarray(target[:9, :20]).save(tiny_gt)
    page.locator("#files").set_input_files([source_path, tiny_path])
    expect(page.locator("#photo-name")).to_have_text(source_path.name)
    page.locator("#strength-value").fill("0")
    page.locator("#strength-value").press("Enter")

    page.locator("#show-evaluation").click()
    with page.expect_file_chooser() as chooser:
        page.locator("#eval-pick").click()
    chooser.value.set_files(tiny_gt)
    expect(page.locator("#eval-status")).to_contain_text("参考图尺寸为 20 × 9")
    expect(page.locator("#eval-run")).to_be_disabled()
    page.locator("#eval-file").set_input_files(source_path)
    evaluate(page)
    identity, = read_csv(page)
    for prefix in ["input", "enhanced"]:
        check_metrics(identity, prefix, (np.inf, 0.0, 1.0))
    page.locator("#eval-file").set_input_files(gt_path)
    evaluate(page)
    zero_strength, = read_csv(page)
    assert zero_strength["input"] == source_path.name and zero_strength["reference"] == gt_path.name
    assert (int(zero_strength["width"]), int(zero_strength["height"])) == (41, 29)
    assert zero_strength["input_sha256"] == sha256(source_path.read_bytes()).hexdigest()
    assert zero_strength["reference_sha256"] == sha256(gt_path.read_bytes()).hexdigest()
    original = reference_metrics(rgb, target)
    for prefix in ["input", "enhanced"]:
        check_metrics(zero_strength, prefix, original)
    page.locator("#close-evaluation").click()

    page.locator("#strength-value").fill("78")
    page.locator("#strength-value").press("Enter")
    with page.expect_download() as download:
        page.locator("#export").click()
    with Image.open(BytesIO(download.value.path().read_bytes())) as exported:
        enhanced = np.asarray(exported.convert("RGB"))
    assert enhanced.shape == rgb.shape and np.any(enhanced != rgb)
    page.locator("#show-evaluation").click()
    expect(page.locator("#eval-results .eval-current")).not_to_be_visible()
    evaluate(page)
    rows = read_csv(page)
    assert sorted(float(row["strength_percent"]) for row in rows) == [0, 78]
    adjusted = next(row for row in rows if float(row["strength_percent"]) == 78)
    assert (adjusted["weights_source"], adjusted["method"], adjusted["refine"]) == ("paired", "spatial", "true")
    assert len(adjusted["weights_sha256"]) == 64
    page.locator("#eval-save").click()
    expect(page.locator("#eval-status")).to_contain_text("已存入实验本")
    check_metrics(adjusted, "input", original)
    check_metrics(adjusted, "enhanced", reference_metrics(enhanced, target))
    for index, (metric, precision) in enumerate([("psnr_db", 3), ("mae", 5), ("ssim", 5)]):
        cells = page.locator(".eval-current tbody tr").nth(index).locator("td")
        for column, prefix in enumerate(["input", "enhanced"], start=1):
            np.testing.assert_allclose(float(cells.nth(column).inner_text()), float(adjusted[f"{prefix}_{metric}"]),
                                       rtol=0, atol=0.51 * 10 ** -precision)

    for width in (390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        assert page.locator("#evaluation-dialog").evaluate("el => el.scrollWidth <= el.clientWidth + 1")
        expect(page.locator("#eval-export")).to_be_enabled()
    alias = directory / "同内容的参考图.png"
    alias.write_bytes(gt_path.read_bytes())
    page.locator("#eval-file").set_input_files(alias)
    expect(page.locator("#eval-pick")).to_be_enabled()
    assert len(read_csv(page)) == 2
    page.locator("#eval-file").set_input_files({"name": gt_path.name, "mimeType": "image/png",
                                               "buffer": source_path.read_bytes()})
    expect(page.locator("#eval-pick")).to_be_enabled()
    expect(page.locator("#eval-export")).to_be_disabled()
    page.locator("#close-evaluation").click()
    page.locator("#queue-next").click()
    page.locator("#show-sidebar").click()
    page.locator("#show-evaluation").click()
    expect(page.locator("#eval-export")).to_be_disabled()
    expect(page.locator("#eval-results .eval-history")).not_to_be_visible()
    page.locator("#eval-file").set_input_files(tiny_gt)
    evaluate(page)
    tiny_result, = read_csv(page)
    check_metrics(tiny_result, "input", reference_metrics(rgb[:9, :20], target[:9, :20]))
    assert tiny_result["enhanced_ssim"] == ""
    expect(page.locator(".eval-current tbody tr").last.locator("td").last).to_have_text("—")
    page.reload(wait_until="networkidle")
    page.locator("#model-source").select_option("builtin")
    expect(page.locator("#model-source")).to_have_value("builtin")
    page.locator("#show-sidebar").click()
    page.locator("#show-notebook").click()
    record = page.locator(".notebook-record").filter(has_text="78%")
    if not record.evaluate("el => el.open"):
        record.locator("summary").click()
    record.locator(".notebook-apply").click()
    expect(page.locator("#model-source")).to_have_value(adjusted["weights_id"])
    expect(page.locator("#strength")).to_have_value("78")
    expect(page.locator("#refine")).to_be_checked()
    assert not errors, errors
    print(f"{page.locator('#engine').inner_text()} · paired metrics, exported pixels, 4K cancellation, CSV and mobile layout passed")
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/")
    parser.add_argument("--chrome", help="optional Chrome executable")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lumalut-paired-") as directory, sync_playwright() as playwright:
        flags = ["--disable-webgl"] if args.cpu else []
        browser = playwright.chromium.launch(executable_path=args.chrome, headless=True, args=flags)
        try:
            exercise(browser, args.url, Path(directory), args.cpu)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
