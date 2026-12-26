"""Time the production UI with temporary Playwright downloads and native-size previews."""

import argparse
import csv
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = Path("毕业设计材料/系统/浮点缩放浏览器性能.csv")
IDS = (945, 1637, 1003)

# Capturing listener records the user event; app schedules its render on the same frame queue.
# readPixels waits for the new preview pixels, and next rAF approximates a presentation opportunity.
SLIDE = """async value => {
 const canvas = document.querySelector('#preview'), slider = document.querySelector('#strength');
 const gl = canvas.getContext('webgl2'), ctx = gl ? null : canvas.getContext('2d');
 const x = canvas.width >> 1, y = canvas.height >> 1;
 let draws = 0;
 const proto = gl ? WebGL2RenderingContext.prototype : CanvasRenderingContext2D.prototype;
 const key = gl ? 'drawArrays' : 'drawImage', original = proto[key];
 proto[key] = function(...args) {
   if (this.canvas === canvas) draws++;
   return original.apply(this,args);
 };
 try {
   if (value !== null) slider.value = value;
   const start = performance.now();
   if (value === null) document.querySelector('#refine').click();
   else slider.dispatchEvent(new Event('input',{bubbles:true}));
   await new Promise(requestAnimationFrame);
   if (!draws) throw Error('preview was not drawn');
   if (gl) gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
   else ctx.getImageData(x,y,1,1);
   const ready = performance.now()-start;
   await new Promise(requestAnimationFrame);
   return [ready,performance.now()-start];
 } finally {proto[key]=original}
}"""


def measure(browser, cpu, writer, native, paired):
    page = browser.new_page(
        viewport=(
            {"width": 3880, "height": 2340}
            if native
            else {"width": 1440, "height": 990}
        ),
        device_scale_factor=1,
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto("http://127.0.0.1:8765/", wait_until="networkidle")
    expect(page.locator("#engine")).to_have_text("CPU 兼容" if cpu else "WebGL 2 渲染")
    gpu = page.locator("#preview").evaluate("""c=>{
      const g=c.getContext('webgl2'); if(!g)return 'Canvas2D';
      const e=g.getExtension('WEBGL_debug_renderer_info');
      return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):g.getParameter(g.RENDERER)
    }""")
    model = []
    if paired:
        catalog = page.request.get("http://127.0.0.1:8765/assets/paired/index.json").json()
        group = next(g for g in catalog["groups"] if g["id"] == catalog["primary"])
        expect(page.locator("#model-source")).to_have_value(group["id"])
        expect(page.locator('input[value="spatial"]')).to_be_checked()
        digest = group["models"]["spatial"]["sha256"]
        assert digest in page.locator("#model-name").get_attribute("title")
        model = [group["id"], "spatial", 42, digest]
    else:
        page.locator("#model-source").select_option("uhdll")
        expect(page.locator("#model-name")).to_have_text("LumaLUT-UHD-LL.json")
    page.locator("button[data-view=enhanced]").click()
    page.evaluate("""() => {
      document.addEventListener('click',e=>{
        if(e.target.closest('#export'))window.exportStart=performance.now();
        if(e.target.closest('a[download]'))window.exportMs=performance.now()-window.exportStart;
      },true)
    }""")
    for sid in IDS:
        page.locator("#refine").evaluate("el => { if (el.checked) el.click() }")
        name = f"{sid}_UHD_LL.JPG"
        page.locator("#files").set_input_files(
            Path("data/UHD-LL/testing_set/input") / name
        )
        expect(page.locator("#photo-name")).to_have_text(name)
        if native and not page.evaluate("!!document.fullscreenElement"):
            page.locator("#fullscreen").click()
        if (
            native
            and page.locator("#zoom-native").get_attribute("aria-pressed") != "true"
        ):
            page.locator("#zoom-native").click()
        if native:
            page.wait_for_function("preview.width===3840 && preview.height===2160")
        size = page.locator("#preview").evaluate("c=>[c.width,c.height]")
        for refined in (False, True):
            prefix = [
                *model,
                browser.version,
                gpu,
                *size,
                sid,
                "cpu" if cpu else "webgl2",
                int(refined),
            ]
            if refined:
                ready, next_frame = page.evaluate(SLIDE, None)
                writer.writerow(prefix + ["first_refine", 1, 55, ready, next_frame, "", ""])
            assert page.locator("#refine").is_checked() == refined
            for i, value in enumerate((55, 75, 55, 75, 55, 75, 55)):
                ready, next_frame = page.evaluate(SLIDE, value)
                if i:
                    writer.writerow(
                        prefix + ["strength", i, value, ready, next_frame, "", ""]
                    )
            if not native:
                continue
            for i in range(4):
                page.evaluate("window.exportMs=null")
                with page.expect_download(timeout=60000) as item:
                    start = time.perf_counter()
                    page.locator("#export").evaluate("el=>el.click()")
                download = item.value
                path = download.path()
                elapsed = (time.perf_counter() - start) * 1000
                with Image.open(path) as im:
                    assert im.size == (3840, 2160) and im.format == "PNG"
                expect(page.locator("#export-result")).to_contain_text("3840 × 2160")
                app_ms = page.evaluate("window.exportMs")
                assert app_ms > 0
                if i:
                    writer.writerow(prefix + ["export", i, 55, "", "", app_ms, elapsed])
                download.delete()
        print(gpu, sid, flush=True)
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true", help="测量当前主组固定引导权重，结果与旧版分开保存")
    args = parser.parse_args()
    out = OUT.with_name("配对训练浏览器性能.csv") if args.paired else OUT
    tmp = out.with_suffix(".partial.csv")
    with (
        sync_playwright() as play,
        tmp.open("w", newline="", encoding="utf-8-sig") as f,
    ):
        writer = csv.writer(f)
        model_fields = ["group", "method", "seed", "weights_sha256"] if args.paired else []
        writer.writerow(
            [
                *model_fields,
                "chrome",
                "renderer",
                "canvas_w",
                "canvas_h",
                "id",
                "engine",
                "refine",
                "action",
                "repeat",
                "strength",
                "pixels_ready_ms",
                "next_frame_ms",
                "png_download_trigger_ms",
                "automation_to_download_complete_ms",
            ]
        )
        for cpu in (False, True):
            flags = ["--disable-webgl"] if cpu else ["--use-angle=metal"]
            browser = play.chromium.launch(
                executable_path=CHROME, args=flags, headless=True
            )
            try:
                for native in (False, True):
                    measure(browser, cpu, writer, native, args.paired)
            finally:
                browser.close()
    tmp.replace(out)
