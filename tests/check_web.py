"""Exercise the local UI, including actual original-resolution PNG and ZIP downloads."""
import argparse
import csv
import json
from io import BytesIO
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageOps
from playwright.sync_api import expect, sync_playwright


def exercise(browser, args, directory):
    fixture = directory / "4K-test.png"
    with Image.open(args.image) as source:
        source = ImageOps.exif_transpose(source).convert("RGB")
        assert source.size == (3840, 2160), source.size
        source.save(fixture)
        expected = np.asarray(source, dtype=np.int16)
        source.resize((192, 108)).save(directory / "组图.png")
    page = browser.new_page(viewport={"width": 1440, "height": 990}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(args.url, wait_until="networkidle")
    expect(page.locator("#stage .photo")).to_be_visible()
    expect(page.locator("#engine")).to_have_text("CPU 兼容" if args.cpu else "WebGL 2 渲染")
    expect(page.locator("#sample-tag")).to_be_visible()
    expect(page.locator("#count")).to_have_text("3")
    catalog = page.request.get(args.url.rstrip("/") + "/assets/paired/index.json").json()
    expect(page.locator("#model-source")).to_have_value(catalog["primary"])
    expect(page.locator("#refine")).to_be_checked()
    expect(page.locator("#photo-name")).to_have_text("窗边花束.jpg")
    if args.screenshot:
        page.screenshot(path=args.screenshot, full_page=True)
    page.locator("#fullscreen").click()
    page.wait_for_function("document.fullscreenElement === document.querySelector('.viewer')")
    page.locator("#fullscreen").click()
    page.wait_for_function("document.fullscreenElement === null")
    unsupported = directory / "说明.txt"
    unsupported.write_text("unsupported image", encoding="utf-8")
    page.locator("#files").set_input_files(unsupported)
    expect(page.locator("#status")).to_contain_text("1 张失败")
    expect(page.locator("#count")).to_have_text("3")
    expect(page.locator("#sample-tag")).to_be_visible()
    page.locator("#files").set_input_files([fixture, unsupported, directory / "组图.png"])
    expect(page.locator("#count")).to_have_text("2")
    expect(page.locator("#status")).to_contain_text("已载入 2 张，1 张失败")
    expect(page.locator("#queue-position")).to_have_text("1 / 2")
    expect(page.locator("#queue-prev")).to_be_disabled()
    page.locator("#queue-next").click()
    expect(page.locator("#queue-position")).to_have_text("2 / 2")
    expect(page.locator("#photo-name")).to_have_text("组图.png")
    expect(page.locator("#queue-next")).to_be_disabled()
    page.locator("#queue-prev").click()
    expect(page.locator("#queue-position")).to_have_text("1 / 2")
    expect(page.locator("#photo-name")).to_have_text("4K-test.png")
    expect(page.locator("#dimensions")).to_have_text("3840 × 2160 · 8.29 MP")
    page.locator("#inspection > summary").click()
    expect(page.locator("#inspection-context")).to_contain_text("4K-test.png")
    expect(page.locator("#inspection-features dd")).to_have_count(8)
    expect(page.locator("#inspection-mix tbody tr")).to_have_count(4)
    assert page.locator("#inspection-map").evaluate("el => el.width === 16 && el.height === 16")
    page.locator('input[value="guided"]').check()
    expect(page.locator("#inspection-map-title")).to_have_text("暗部表融合权重")
    expect(page.locator("#inspection-map-use")).to_contain_text("网络预测范围")
    page.locator("#inspection > summary").click()
    page.locator("#show-comparisons").click()
    expect(page.locator("#method-right")).to_have_value("guided_refined")
    page.keyboard.press("Escape")
    page.locator("#show-benchmark").click()
    expect(page.locator(".benchmark-focus")).to_contain_text("可学习引导 + 降噪")
    page.keyboard.press("Escape")
    with page.expect_download() as paired:
        page.locator("#save-recipe").click()
    config = json.loads(paired.value.path().read_bytes())
    group = next(g for g in catalog["groups"] if g["id"] == catalog["primary"])
    assert config["method"] == "guided" and config["model"] == {
        "id": group["id"], "sha256": group["models"]["guided"]["sha256"], "source": "paired"
    }
    page.locator("#model-source").select_option("builtin")
    expect(page.locator("#model-source")).to_have_value("builtin")
    page.locator("#recipe-file").set_input_files(paired.value.path())
    expect(page.locator('input[value="guided"]')).to_be_checked()
    config["model"]["sha256"] = "0" * 64
    config["strengthPercent"] = 30
    page.locator("#recipe-file").set_input_files({"name": "bad.json", "mimeType": "application/json",
                                                 "buffer": json.dumps(config).encode()})
    expect(page.locator("#status")).to_contain_text("SHA-256 不匹配")
    expect(page.locator("#strength")).to_have_value("100")
    expect(page.locator('input[value="guided"]')).to_be_checked()
    page.locator("#dismiss-feedback").click()
    bounds = page.locator("#photo").bounding_box()
    page.mouse.move(bounds["x"] + .5 * bounds["width"], bounds["y"] + .5 * bounds["height"])
    page.mouse.down()
    page.mouse.move(bounds["x"] + .75 * bounds["width"], bounds["y"] + .5 * bounds["height"], steps=10)
    page.mouse.up()
    expect(page.locator("#split")).to_have_value("75")
    page.locator("#zoom-in").click()
    expect(page.locator("#zoom-level")).to_have_text("2×")
    page.mouse.move(bounds["x"] + .35 * bounds["width"], bounds["y"] + .42 * bounds["height"])
    page.mouse.down()
    page.mouse.move(bounds["x"] + .43 * bounds["width"], bounds["y"] + .52 * bounds["height"], steps=8)
    page.mouse.up()
    page.get_by_role("button", name="原图", exact=True).click()
    page.locator("#zoom-native").click()
    expect(page.locator("#navigator")).to_be_visible()
    expect(page.locator("#zoom-native")).to_have_attribute("aria-pressed", "true")
    map_box = page.locator("#navigator").bounding_box()
    page.mouse.click(map_box["x"] + .72 * map_box["width"], map_box["y"] + .42 * map_box["height"])
    # The responsive viewer can start between CSS pixels. Sample the actual device-pixel
    # origin in a viewport screenshot, avoiding the extra border row from element screenshots.
    origin = page.locator("#preview").evaluate("""el => {
        const {left, top} = el.getBoundingClientRect();
        return [Math.round(left), Math.round(top)];
    }""")
    observed = np.asarray(Image.open(BytesIO(page.screenshot())).convert("RGB"), dtype=np.int16)
    crop = page.locator("#navigator-crop").evaluate("(el) => [parseFloat(el.style.left), parseFloat(el.style.top)]")
    left, top = round(crop[0] * 38.4), round(crop[1] * 21.6)
    screen_x, screen_y = origin
    check = np.abs(observed[screen_y+90:screen_y+130, screen_x+90:screen_x+130]
                   - expected[top+90:top+130, left+90:left+130])
    assert check.max() <= 1, (left, top, int(check.max()))
    page.locator("#zoom-reset").click()
    expect(page.locator("#navigator")).to_be_hidden()
    page.get_by_role("button", name="增强图", exact=True).click()
    expect(page.get_by_role("button", name="增强图", exact=True)).to_have_attribute("aria-pressed", "true")
    page.locator('input[value="global"]').check()
    expect(page.locator("#refine")).to_be_enabled()
    expect(page.locator("#refine")).to_be_checked()
    page.locator('input[value="spatial"]').check()
    expect(page.locator("#refine")).to_be_enabled()
    page.locator("#refine").check()

    page.locator("#strength").focus()
    page.keyboard.press("Home")
    expect(page.locator("#strength-value")).to_have_value("0")
    with page.expect_download() as identity:
        page.locator("#export").click()
    with Image.open(identity.value.path()) as exported:
        assert exported.size == (3840, 2160)
        difference = np.abs(np.asarray(exported.convert("RGB"), dtype=np.int16) - expected)
        assert difference.max() <= 1, int(difference.max())

    page.locator("#strength-value").fill("83")
    page.locator("#strength-value").press("Enter")
    expect(page.locator("#strength")).to_have_value("83")
    page.locator("#model-source").select_option("uhdll")
    expect(page.locator("#model-name")).to_have_text("LumaLUT-UHD-LL.json")
    expect(page.locator("#model-source")).to_have_value("uhdll")
    page.locator('input[value="global"]').check()
    expect(page.locator("#global-label")).to_have_text("仅常规表")
    expect(page.locator("#refine")).to_be_disabled()
    page.locator('input[value="spatial"]').check()
    page.locator("#refine").check()
    if args.model:
        page.locator("#model-file").set_input_files({"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"})
        expect(page.locator("#status")).to_contain_text("格式有误")
        page.locator("#model-file").set_input_files(args.model)
        expect(page.locator("#status")).to_have_text("已载入训练权重")

    with page.expect_download() as recipe:
        page.locator("#save-recipe").click()
    configuration = directory / "参数.json"
    recipe.value.save_as(configuration)
    saved = json.loads(configuration.read_text(encoding="utf-8"))
    assert (saved["method"], saved["strengthPercent"], saved["refine"]) == ("spatial", 83, True)
    if args.model:
        assert saved["model"]["source"] == "custom"
        assert json.loads(saved["model"]["json"]) == json.loads(args.model.read_bytes())
    page.locator("#reset").click()
    expect(page.locator("#strength")).to_have_value("100")
    page.locator("#recipe-file").set_input_files(configuration)
    expect(page.locator("#strength")).to_have_value("83")
    expect(page.locator("#refine")).to_be_checked()
    if args.model:
        expect(page.locator("#model-name")).to_have_text(args.model.name)
    page.locator("#recipe-file").set_input_files({"name": "损坏.json", "mimeType": "application/json", "buffer": b"{}"})
    expect(page.locator("#status")).to_have_attribute("data-tone", "error")
    expect(page.locator("#strength")).to_have_value("83")

    with page.expect_download(timeout=60000) as batch:
        page.locator("#export-all").click()
    expect(page.locator("#export-result")).to_have_text("已导出 ZIP · 2 张原尺寸 PNG")
    with zipfile.ZipFile(batch.value.path()) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["4K-test-LumaLUT.png", "组图-LumaLUT.png"]
        for name, resolution in zip(archive.namelist(), [(3840, 2160), (192, 108)]):
            with archive.open(name) as file, Image.open(file) as exported:
                assert exported.size == resolution
                if resolution == (3840, 2160):
                    difference = np.abs(np.asarray(exported.convert("RGB"), dtype=np.int16) - expected)
                    assert difference.mean() > 2, float(difference.mean())

    page.locator("#reset").click()
    expect(page.locator("#model-source")).to_have_value(catalog["primary"])
    page.get_by_role("button", name="实验结果").click()
    expect(page.get_by_role("dialog")).to_be_visible()
    expect(page.locator(".benchmark-focus")).to_contain_text("23.425")
    page.get_by_label("统计范围").select_option("42")
    expect(page.locator(".benchmark-focus")).to_contain_text("23.309")
    page.get_by_label("统计范围").select_option("")
    page.locator('[data-report-view="ablation"]').click()
    expect(page.locator(".benchmark-intervals")).to_contain_text("[+0.4144, +0.6533]")
    page.locator('[data-report-view="training"]').click()
    expect(page.locator(".learning-curve polyline")).to_have_count(3)
    expect(page.locator("#benchmark-data tbody tr")).to_have_count(len(catalog["groups"]))
    page.get_by_label("查看训练轮次").press("Home")
    expect(page.locator(".learning-curve .spatial b")).to_have_text(f'{group["models"]["spatial"]["curve"][0]:.3f}')
    page.get_by_label("查看训练配置").select_option(catalog["selected"])
    expect(page.locator("#benchmark-data tbody tr").first).to_contain_text("探索组")
    page.locator('[data-report-view="overview"]').click()
    page.locator("#report-source").select_option("archive")
    expect(page.locator(".benchmark-environment")).to_contain_text("MPS")
    page.get_by_role("button", name="逐图记录").click()
    sample = page.get_by_role("table").locator("tbody th").first.inner_text()
    page.get_by_label("检索图名").fill(sample)
    page.get_by_label("筛选方法").select_option("learned_refined")
    expect(page.get_by_role("table").locator("tbody tr")).to_have_count(1)
    with page.expect_download() as csv_export:
        page.get_by_role("button", name="导出当前结果 CSV").click()
    with csv_export.value.path().open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and (rows[0]["id"], rows[0]["method"]) == (sample, "learned_refined")
    source_report = page.request.get(args.url.rstrip("/") + "/benchmark.json").json()
    if source_report.get("lpips_protocol"):
        source = next(r for r in source_report["per_image"] if r["id"] == sample and r["method"] == "learned_refined")
        assert float(rows[0]["lpips"]) == source["lpips"]
        expect(page.get_by_role("columnheader", name="LPIPS ↓")).to_be_visible()
        expect(page.get_by_role("table").get_by_text(f"{source['lpips']:.4f}", exact=True)).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).not_to_be_visible()
    page.locator("#show-comparisons").click()
    expect(page.locator("#comparison-dialog")).to_be_visible()
    expect(page.locator("#comparison-sample option")).to_have_count(3)
    expect(page.locator("#method-right")).to_have_value("spatial_refined")
    page.locator("#comparison-sample").select_option(index=1)
    page.locator("#method-left").select_option(index=1)
    page.locator("#method-right").select_option(index=2)
    page.locator("#compare-detail").click()
    with page.expect_download() as comparison:
        page.locator("#save-comparison").click()
    with Image.open(comparison.value.path()) as figure:
        assert figure.format == "PNG"
        for side, left_edge in [("left", 24), ("right", 560)]:
            url = page.locator(f"#image-{side}").evaluate("el => el.src")
            with Image.open(BytesIO(page.request.get(url).body())) as crop:
                assert crop.size == (512, 320)
                tile = figure.crop((left_edge, 104, left_edge + crop.width, 104 + crop.height))
                assert tile.convert("RGB").tobytes() == crop.convert("RGB").tobytes()
    page.keyboard.press("Escape")
    expect(page.locator("#comparison-dialog")).not_to_be_visible()
    page.locator("#remove-current").click()
    expect(page.locator("#count")).to_have_text("1")
    expect(page.locator("#photo-name")).to_have_text("组图.png")
    page.locator("#undo-clear").click()
    expect(page.locator("#count")).to_have_text("2")
    expect(page.locator("#photo-name")).to_have_text("4K-test.png")
    page.locator("#queue-next").click()
    page.get_by_role("button", name="清空").click()
    expect(page.get_by_text("拖入低光照片")).to_be_visible()
    expect(page.locator("#export")).to_be_disabled()
    page.locator("#undo-clear").click()
    expect(page.locator("#count")).to_have_text("2")
    expect(page.locator("#queue-position")).to_have_text("2 / 2")
    expect(page.locator("#photo-name")).to_have_text("组图.png")
    expect(page.locator("#export")).to_be_enabled()
    page.get_by_role("button", name="清空").click()
    page.get_by_role("button", name="载入示例").click()
    expect(page.locator("#sample-tag")).to_be_visible()
    expect(page.locator("#count")).to_have_text("3")
    expect(page.locator("#undo-clear")).to_be_hidden()
    page.locator("#reset").click()
    expect(page.locator("#strength")).to_have_value("100")
    expect(page.locator("#refine")).to_be_checked()
    page.get_by_role("button", name="对比", exact=True).click()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    zoom_fits = """el => el.getBoundingClientRect().right <= el.closest('.viewer').getBoundingClientRect().right"""
    assert page.locator("#zoom-native").evaluate(zoom_fits)
    if args.mobile_screenshot:
        page.screenshot(path=args.mobile_screenshot, full_page=True)
    page.set_viewport_size({"width": 320, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    assert page.locator("#zoom-native").evaluate(zoom_fits)
    page.locator("#show-sidebar").click()
    expect(page.locator("#sidebar")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#sidebar")).to_be_hidden()
    assert not errors, errors
    print(f"{page.locator('#engine').inner_text()} · 4K identity, enhancement, ZIP, interactions and mobile layout passed")
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="3840×2160 RGB fixture")
    parser.add_argument("--url", default="http://127.0.0.1:8765/")
    parser.add_argument("--chrome", help="optional Chrome executable")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--mobile-screenshot", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lumalut-check-") as temp, sync_playwright() as playwright:
        flags = ["--disable-webgl"] if args.cpu else []
        browser = playwright.chromium.launch(executable_path=args.chrome, headless=True, args=flags)
        try:
            exercise(browser, args, Path(temp))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
