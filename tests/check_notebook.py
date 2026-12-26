"""Check the local experiment notebook with two tabs in an isolated browser context."""
import argparse
import csv
from io import StringIO
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def exercise(browser, url):
    context = browser.new_context(viewport={"width": 1200, "height": 900})
    page, other = context.new_page(), context.new_page()
    errors = []
    for tab in (page, other):
        tab.on("pageerror", lambda error: errors.append(str(error)))
        tab.goto(url, wait_until="networkidle")
    page.locator("#show-notebook").click()
    expect(page.locator("#notebook-detail")).to_contain_text("暂无保存的实验")

    # Use the same save entry point as the paired and batch tools. Include transient
    # fields here to catch accidental persistence of weight JSON, a thumbnail or a File.
    save = """async ({title,kind,input}) => {
      const {saveExperiment} = await import('./js/notebook.js');
      const record = {input, reference:'GT,参考.png', width:60, height:32, inputHash:'a'.repeat(64),
        referenceHash:'b'.repeat(64), engine:'CPU 兼容', file:new File(['raw'],'photo.png'), enhancedThumb:'data:test',
        config:{method:'spatial',percent:37,denoise:false,source:'builtin',id:'builtin-adaptive-v1',name:'内置自适应 LUT',
          json:'weights must not be stored'}, before:{psnr:Infinity,mae:0,ssim:null}, after:{psnr:17.125,mae:.1,ssim:NaN}};
      return await saveExperiment({title,kind,records:[record]});
    }"""
    for tab, payload in [(page, {"title": "", "kind": "single", "input": "室内,花束.png"}),
                         (other, {"title": "色卡比较", "kind": "batch", "input": "夜间色卡.png"})]:
        tab.evaluate("""payload => {
          const gate = new BroadcastChannel('notebook-test-start');
          window.pendingSave = new Promise(resolve => { gate.onmessage = resolve; })
            .then(() => (%s)(payload)).finally(() => gate.close());
        }""" % save, payload)
    page.evaluate("""() => { const gate = new BroadcastChannel('notebook-test-start'); gate.postMessage('save'); gate.close(); }""")
    for tab in (page, other):
        tab.evaluate("window.pendingSave")
    expect(page.locator(".notebook-item")).to_have_count(2)
    page.reload(wait_until="networkidle")
    page.locator("#show-notebook").click()
    page.locator("#notebook-filter").fill("花束")
    expect(page.locator(".notebook-item")).to_have_count(1)
    expect(page.locator("#notebook-detail h3")).to_have_text("室内,花束.png · 配对评估")
    expect(page.locator(".notebook-record table")).to_contain_text("∞")
    expect(page.locator(".notebook-record table")).to_contain_text("NaN")
    page.get_by_text("文件指纹与权重版本").click()
    expect(page.locator(".notebook-hashes")).to_contain_text("a" * 64)

    with page.expect_download() as download:
        page.get_by_role("button", name="导出 CSV", exact=True).click()
    record, = csv.DictReader(StringIO(download.value.path().read_text(encoding="utf-8-sig")))
    assert (record["input"], record["reference"]) == ("室内,花束.png", "GT,参考.png")
    assert (record["input_psnr_db"], record["input_ssim"], record["enhanced_ssim"]) == ("Infinity", "", "NaN")
    assert record["strength_percent"] == "37" and record["input_sha256"] == "a" * 64
    stored_ok = page.evaluate("""async () => {
      const all = await new Promise((resolve,reject) => {
        const open = indexedDB.open('LumaLUT-notebook');
        open.onerror = () => reject(open.error);
        open.onsuccess = () => {
          const db = open.result, read = db.transaction('experiments').objectStore('experiments').getAll();
          read.onsuccess = () => { db.close(); resolve(read.result); };
        };
      });
      return all.length === 2 && all.every(entry => entry.records.every(row =>
        !('file' in row) && !('enhancedThumb' in row) && !('json' in row.config) &&
        row.before.psnr === Infinity && row.before.ssim === null && Number.isNaN(row.after.ssim)));
    }""")
    assert stored_ok
    page.get_by_role("button", name="重命名").click()
    page.get_by_label("新实验名称").fill("室内复查")
    page.get_by_role("button", name="保存名称").click()
    expect(page.locator("#notebook-detail h3")).to_have_text("室内复查")
    page.locator("#notebook-filter").fill("")
    other.locator("#show-notebook").click()
    expect(other.locator(".notebook-item").filter(has_text="室内复查")).to_have_count(1)

    page.locator(".notebook-apply").click()
    expect(page.locator("#notebook-dialog")).not_to_be_visible()
    expect(page.locator("#strength-value")).to_have_value("37")
    page.locator("#show-notebook").click()
    page.locator("#notebook-filter").fill("色卡比较")
    page.set_viewport_size({"width": 320, "height": 720})
    expect(page.locator("#notebook-detail h3")).to_have_text("色卡比较")
    assert page.locator("#notebook-dialog").evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    page.get_by_role("button", name="删除", exact=True).click()
    page.get_by_role("button", name="取消", exact=True).click()
    expect(page.locator("#notebook-detail h3")).to_have_text("色卡比较")
    page.get_by_role("button", name="删除", exact=True).click()
    page.get_by_role("button", name="确认删除", exact=True).click()
    expect(page.locator(".notebook-item")).to_have_count(0)
    expect(other.locator(".notebook-item")).to_have_count(1)
    page.locator("#notebook-close").click()
    page.evaluate("""() => {
      const original = IDBFactory.prototype.open;
      IDBFactory.prototype.open = function() {
        IDBFactory.prototype.open = original;
        throw new DOMException('Storage temporarily denied', 'SecurityError');
      };
    }""")
    page.locator("#show-sidebar").click()
    page.locator("#show-notebook").click()
    expect(page.locator("#notebook-status")).to_contain_text("无法打开实验本")
    page.locator("#notebook-retry").click()
    expect(page.locator(".notebook-item")).to_have_count(1)
    assert not errors, errors
    context.close()
    print("Notebook persistence, two-tab updates, CSV, privacy, rename, apply, delete and mobile layout passed")


def check_batch_replay(browser, url):
    """Replay a real 4K scan after reload, including a missing custom weight file."""
    context = browser.new_context()
    page = context.new_page()
    page.goto(url)
    expect(page.locator("#count")).to_have_text("3")
    default_model = page.locator("#model-source").input_value()
    model = Path(__file__).resolve().parents[1] / "web/assets/LumaLUT-UHD-LL.json"
    page.locator("#model-file").set_input_files(model)
    expect(page.locator("#model-source")).to_have_value("custom")
    page.locator("#show-batch").click()
    page.locator("#batch-examples").click()
    expect(page.locator("#batch-count")).to_contain_text("2 / 3")
    page.locator("#batch-strengths").fill("0, 60")
    page.locator("#batch-run").click()
    expect(page.locator("#batch-export")).to_be_enabled(timeout=120_000)
    expect(page.locator("#batch-summary-tbody tr")).to_have_count(2)
    with page.expect_download() as exported:
        page.locator("#batch-export").click()
    csv_bytes = exported.value.path().read_bytes()
    rows = list(csv.DictReader(StringIO(csv_bytes.decode("utf-8-sig"))))
    assert len(rows) == 4 and all(row["weights_source"] == "custom" for row in rows)
    baseline = [row for row in rows if row["strength_percent"] == "0"]
    assert len(baseline) == 2 and all(row["input_mae"] == row["enhanced_mae"] for row in baseline)
    page.locator("#batch-save").click()
    expect(page.locator("#batch-status")).to_contain_text("已保存到实验本")
    page.reload()
    expect(page.locator("#count")).to_have_text("3")
    page.locator("#show-notebook").click()
    expect(page.locator(".notebook-record")).to_have_count(4)
    with page.expect_download() as archived:
        page.get_by_role("button", name="导出 CSV", exact=True).click()
    assert archived.value.path().read_bytes() == csv_bytes

    record = page.locator(".notebook-record").filter(has=page.locator("summary span", has_text="60%")).first
    record.locator("summary").first.click()
    apply = record.get_by_role("button", name="应用到工作台")
    with page.expect_file_chooser() as picker:
        apply.click()
    picker.value.set_files({"name": model.name, "mimeType": "application/json", "buffer": b"{}"})
    expect(page.locator("#notebook-status")).to_contain_text("SHA-256 不匹配")
    expect(page.locator("#model-source")).to_have_value(default_model)
    expect(page.locator("#strength-value")).to_have_value("100")
    with page.expect_file_chooser() as picker:
        apply.click()
    picker.value.set_files({"name": "renamed.json", "mimeType": "application/json", "buffer": model.read_bytes()})
    expect(page.locator("#notebook-dialog")).not_to_be_visible()
    expect(page.locator("#strength-value")).to_have_value("60")
    expect(page.locator("#model-name")).to_have_text("renamed.json")
    expect(page.locator("#count")).to_have_text("3")
    context.close()
    print("4K batch archive, CSV round-trip, verified custom weight replay and queue preservation passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/")
    parser.add_argument("--chrome", help="optional Chrome executable")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome, headless=True)
        try:
            exercise(browser, args.url)
            check_batch_replay(browser, args.url)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
