const labels = ["原图", "增强图", "参考真值", "增强绝对误差"];
const colors = [[18, 16, 36], [92, 34, 106], [182, 54, 83], [244, 136, 43], [252, 255, 164]];
const rgb = color => "rgb(" + color.join(",") + ")";
const legend = "增强与参考的逐像素误差 = (|ΔR| + |ΔG| + |ΔB|) / (3 × 255)";
const palette = Array.from({ length: 766 }, (_, error) => {
  const position = error * (colors.length - 1) / 765;
  const lo = Math.min(Math.floor(position), colors.length - 2);
  return colors[lo].map((channel, i) => Math.round(channel + (colors[lo + 1][i] - channel) * (position - lo)));
});
const clamp = (value, max) => Math.max(0, Math.min(value, max));
const decode = blob => createImageBitmap(blob, { premultiplyAlpha: "none" });
const psnrText = value => Number.isFinite(value) ? value.toFixed(3) : "∞";

function drawRegion(frames, tiles, x, y, width, height) {
  const contexts = tiles.map(tile => {
    if (tile.width !== width) tile.width = width;
    if (tile.height !== height) tile.height = height;
    return tile.getContext("2d", { willReadFrequently: true });
  });
  frames.forEach((bitmap, i) => {
    const ctx = contexts[i];
    ctx.globalCompositeOperation = "copy";
    ctx.drawImage(bitmap, x, y, width, height, 0, 0, width, height);
  });
  const a = contexts[1].getImageData(0, 0, width, height).data;
  const b = contexts[2].getImageData(0, 0, width, height).data;
  const heat = contexts[3].createImageData(width, height);
  let absolute = 0, squared = 0;
  for (let i = 0; i < a.length; i += 4) {
    const dr = a[i] - b[i], dg = a[i + 1] - b[i + 1], db = a[i + 2] - b[i + 2];
    const error = Math.abs(dr) + Math.abs(dg) + Math.abs(db);
    absolute += error;
    squared += dr * dr + dg * dg + db * db;
    const color = palette[error];
    heat.data[i] = color[0];
    heat.data[i + 1] = color[1];
    heat.data[i + 2] = color[2];
    heat.data[i + 3] = 255;
  }
  contexts[3].putImageData(heat, 0, 0);
  const n = width * height * 3;
  return { mae: absolute / (n * 255), psnr: squared ? 10 * Math.log10(n * 255 ** 2 / squared) : Infinity };
}

async function comparisonPNG(tiles, record, x, y, metrics) {
  const { width, height } = tiles[0];
  const zoom = Math.max(1, Math.floor(256 / Math.max(width, height)));
  const w = width * zoom, h = height * zoom;
  const sheet = document.createElement("canvas");
  sheet.width = 680;
  const header = 152, stride = h + 44;
  sheet.height = header + 2 * stride + 88;
  const ctx = sheet.getContext("2d");
  ctx.fillStyle = "#f3f5f8";
  ctx.fillRect(0, 0, sheet.width, sheet.height);
  function line(text, left, baseline, size, bold = false, maxWidth = sheet.width - 44) {
    ctx.font = (bold ? "600 " : "") + size + "px 'PingFang SC', sans-serif";
    ctx.fillStyle = "#1d242c";
    ctx.fillText(text, left, baseline, maxWidth);
  }
  line("LumaLUT · 局部误差对照", 22, 31, 21, true);
  line(`原图 ${record.input}　／　参考 ${record.reference}`, 22, 54, 14);
  line(`${record.config.label} · ${record.config.name} · ${record.engine}`, 22, 77, 14);
  line(`原始尺寸 ${record.width} × ${record.height} px　／　左上角 (x, y) = (${x}, ${y})　／　ROI ${width} × ${height} px`, 22, 100, 14);
  line(`增强相对参考　MAE ${metrics.mae.toFixed(6)}　／　PSNR ${psnrText(metrics.psnr)} dB`, 22, 123, 14);
  ctx.imageSmoothingEnabled = false;
  tiles.forEach((tile, i) => {
    const left = 22 + (i % 2) * 324, top = header + Math.floor(i / 2) * stride;
    line(labels[i], left, top + 2, 15, true);
    ctx.fillStyle = "#171c22";
    ctx.fillRect(left, top + 12, 312, h);
    ctx.drawImage(tile, left + Math.floor((312 - w) / 2), top + 12, w, h);
  });
  const top = header + 2 * stride;
  line(legend, 22, top + 10, 14);
  const gradient = ctx.createLinearGradient(22, 0, 658, 0);
  colors.forEach((color, i) => gradient.addColorStop(i / (colors.length - 1), rgb(color)));
  ctx.fillStyle = gradient;
  ctx.fillRect(22, top + 22, 636, 12);
  line("0", 22, top + 54, 14);
  line("0.5", 328, top + 54, 14);
  line("1", 648, top + 54, 14);
  try {
    return await new Promise((resolve, reject) => sheet.toBlob(blob => blob ? resolve(blob) : reject(new Error("无法生成局部对照 PNG。")), "image/png"));
  } finally {
    sheet.width = sheet.height = 1;
  }
}

export function setupErrorInspector({ renderEnhanced, download }) {
  const root = document.getElementById("error-inspector");
  root.hidden = true;
  root.innerHTML = `
    <details class="roi-details"><summary>局部误差检查</summary>
      <p class="roi-status" role="status"></p>
      <button type="button" class="roi-retry" hidden>重新载入</button>
      <div class="roi-content" hidden>
        <div class="roi-navigation">
          <div class="roi-map" tabindex="0" role="group" aria-label="区域定位图，点击定位或使用方向键移动选择框" aria-describedby="roi-help">
            <canvas aria-hidden="true"></canvas><span class="roi-box"></span>
          </div>
          <div class="roi-controls">
            <p id="roi-help">点击整图定位。方向键移动 1 像素，按住 Shift 移动 16 像素。</p>
            <div class="roi-inputs">
              <label>区域边长<select aria-label="区域边长"><option value="64">64 px</option><option value="128" selected>128 px</option><option value="256">256 px</option></select></label>
              <label>左上 X<input type="number" min="0" step="1" aria-label="左上 X 坐标"></label>
              <label>左上 Y<input type="number" min="0" step="1" aria-label="左上 Y 坐标"></label>
            </div>
            <output class="roi-values"></output>
          </div>
        </div>
        <div class="roi-tiles"></div>
        <div class="roi-bottom"><div class="roi-key"><span></span><div class="roi-gradient"></div><div class="roi-ticks"><span>0</span><span>0.5</span><span>1</span></div></div>
        <button type="button" class="roi-export">导出局部对照 PNG</button></div>
      </div>
    </details>`;
  const find = selector => root.querySelector(selector);
  const details = find("details"), content = find(".roi-content"), status = find(".roi-status"), retry = find(".roi-retry");
  const map = find(".roi-map"), overview = find(".roi-map canvas"), box = find(".roi-box");
  const size = find("select"), [xField, yField] = root.querySelectorAll("input"), save = find(".roi-export");
  const values = find(".roi-values");
  find(".roi-key > span").textContent = legend;
  find(".roi-gradient").style.background = `linear-gradient(to right, ${colors.map(rgb).join(",")})`;
  const tiles = labels.map(label => {
    const figure = document.createElement("figure"), caption = document.createElement("figcaption"), canvas = document.createElement("canvas");
    caption.textContent = label;
    canvas.setAttribute("aria-label", label + "区域像素");
    figure.append(canvas, caption);
    find(".roi-tiles").append(figure);
    return canvas;
  });
  let context, frames, generation = 0, loading = false, exporting = false;
  let x = 0, y = 0, width = 0, height = 0, metrics;

  function release() {
    generation++;
    for (const bitmap of frames ?? []) bitmap.close();
    frames = metrics = null;
    content.hidden = true;
    status.textContent = "";
    retry.hidden = true;
    for (const canvas of [overview, ...tiles]) canvas.width = canvas.height = 1;
  }

  function redraw(left, top) {
    if (!frames) return;
    const original = frames[0];
    width = Math.min(Number(size.value), original.width);
    height = Math.min(Number(size.value), original.height);
    x = clamp(Math.round(left), original.width - width);
    y = clamp(Math.round(top), original.height - height);
    xField.max = original.width - width;
    yField.max = original.height - height;
    xField.value = x;
    yField.value = y;
    box.style.left = `${100 * x / original.width}%`;
    box.style.top = `${100 * y / original.height}%`;
    box.style.width = `${100 * width / original.width}%`;
    box.style.height = `${100 * height / original.height}%`;
    metrics = drawRegion(frames, tiles, x, y, width, height);
    values.textContent = `${width} × ${height} px · 增强相对参考 · MAE ${metrics.mae.toFixed(6)} · PSNR ${psnrText(metrics.psnr)} dB`;
  }

  async function load() {
    if (loading || frames || !context || !details.open) return;
    loading = true;
    const token = generation, pending = [];
    const valid = () => generation === token && details.open && context;
    retry.hidden = true;
    status.textContent = "正在准备原分辨率对照图…";
    try {
      const { item, settings, referenceBlob, record } = context;
      const rendered = await renderEnhanced(item, settings);
      pending[1] = rendered.bitmap;
      if (!valid()) return;
      if (rendered.engine !== record.engine) throw new Error("当前渲染引擎与评估记录不一致，请重新评估后检查局部误差。");
      pending[0] = await decode(item.file);
      if (!valid()) return;
      pending[2] = await decode(referenceBlob);
      if (!valid()) return;
      if (pending.some(image => image.width !== record.width || image.height !== record.height)) throw new Error("图像尺寸与评估记录不一致，请重新评估。");
      frames = pending.slice();
      const ratio = Math.min(1, 300 / record.width, 155 / record.height);
      overview.width = Math.max(1, Math.round(record.width * ratio));
      overview.height = Math.max(1, Math.round(record.height * ratio));
      overview.getContext("2d").drawImage(frames[0], 0, 0, overview.width, overview.height);
      const displayRatio = Math.min(300 / record.width, 155 / record.height);
      map.style.width = Math.max(1, Math.round(record.width * displayRatio)) + "px";
      const edge = Number(size.value);
      redraw((record.width - Math.min(edge, record.width)) / 2, (record.height - Math.min(edge, record.height)) / 2);
      status.textContent = "";
      content.hidden = false;
    } catch (error) {
      if (valid()) {
        frames = null;
        status.textContent = error.message;
        retry.hidden = false;
      }
    } finally {
      if (!frames) for (const bitmap of pending) bitmap?.close();
      loading = false;
      if (generation !== token && details.open && context) load();
    }
  }

  details.addEventListener("toggle", () => {
    if (details.open) load();
    else release();
  });
  retry.addEventListener("click", load);
  map.addEventListener("pointerdown", event => {
    if (!frames || event.button !== 0) return;
    const rect = map.getBoundingClientRect(), source = frames[0];
    const px = Math.floor((event.clientX - rect.left) * source.width / rect.width);
    const py = Math.floor((event.clientY - rect.top) * source.height / rect.height);
    redraw(px - Math.floor(width / 2), py - Math.floor(height / 2));
  });
  map.addEventListener("keydown", event => {
    if (!frames) return;
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!delta) return;
    event.preventDefault();
    const step = event.shiftKey ? 16 : 1;
    redraw(x + delta[0] * step, y + delta[1] * step);
  });
  size.addEventListener("change", () => {
    if (!frames) return;
    const edge = Number(size.value);
    redraw(x + (width - Math.min(edge, frames[0].width)) / 2, y + (height - Math.min(edge, frames[0].height)) / 2);
  });
  for (const field of [xField, yField]) {
    field.addEventListener("change", () => redraw(Number.isFinite(xField.valueAsNumber) ? xField.valueAsNumber : x,
      Number.isFinite(yField.valueAsNumber) ? yField.valueAsNumber : y));
    field.addEventListener("keydown", event => { if (event.key === "Enter") field.blur(); });
  }
  save.addEventListener("click", async () => {
    if (!frames || exporting) return;
    const token = generation, { record } = context;
    const filename = `${record.input.replace(/\.[^.]+$/, "")}-ROI-x${x}-y${y}-${width}x${height}.png`;
    exporting = save.disabled = true;
    try {
      const blob = await comparisonPNG(tiles, record, x, y, metrics);
      if (generation === token && details.open) download(blob, filename);
    } catch (error) {
      if (generation === token) status.textContent = error.message;
    } finally {
      exporting = save.disabled = false;
    }
  });

  function setContext(value) {
    if (value && context?.item === value.item && context?.referenceBlob === value.referenceBlob && context?.record === value.record) return;
    release();
    details.open = false;
    context = value ? { ...value, settings: { ...value.settings } } : null;
    root.hidden = !context;
    size.value = "128";
  }
  return { setContext, close: () => setContext(null) };
}
