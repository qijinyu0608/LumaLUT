import { activePairedMethod, methodName, selectArchive } from "./methods.js";

const $ = id => document.getElementById(id);
const dialog = $("comparison-dialog");
const sampleChoice = $("comparison-sample");
const sides = ["left", "right"];
const source = $("comparison-source");
const assets = () => source.value === "archive" ? "assets/comparisons" : `assets/paired/${source.value}`;
let catalog, generation = 0, detail = false, shown = null;

function currentSample() {
  return catalog.samples.find(sample => sample.id === sampleChoice.value);
}

function setMethods() {
  const methods = Object.keys(currentSample().methods);
  for (const side of sides) {
    const select = $(`method-${side}`);
    const preferred = catalog.paired ? activePairedMethod(catalog.group) : methods.includes("scene_refined") ? "scene_refined" : "learned_refined";
    const selected = select.value || (side === "left" ? "input" : preferred);
    select.replaceChildren(...methods.map(key => new Option(methodName(key, catalog), key)));
    if (methods.includes(selected)) select.value = selected;
  }
}

function metrics(sample, key) {
  const row = sample.methods[key];
  if (!row) return "参考真值 · 质量指标的对照基准";
  const time = Number.isFinite(row.ms) ? `  ·  ${row.ms.toFixed(2)} ms` : "";
  return `全图 PSNR ${row.psnr.toFixed(2)} dB  ·  SSIM ${row.ssim.toFixed(4)}${time}`;
}

async function renderPair() {
  const token = ++generation, sample = currentSample();
  const keys = sides.map(side => $(`method-${side}`).value);
  const [x, y, width, height] = sample.roi;
  const region = detail
    ? `原图裁剪 · 左上角 (${x}, ${y}) · ${width} × ${height} px · 两侧取自同一坐标`
    : `整图缩略预览 · 原始分辨率 ${sample.width} × ${sample.height} px`;
  shown = null;
  dialog.dataset.ready = "false";
  $("comparison-region").textContent = region;
  $("comparison-status").textContent = "正在读取归档图像…";
  $("retry-comparison").hidden = true;
  $("save-comparison").disabled = true;
  $("compare-overview").setAttribute("aria-pressed", !detail);
  $("compare-detail").setAttribute("aria-pressed", detail);
  try {
    const images = await Promise.all(keys.map(async key => {
      const image = new Image();
      image.src = `${assets()}/${encodeURIComponent(sample.id)}/${encodeURIComponent(key)}${detail ? "-roi.png" : ".webp"}`;
      image.alt = `${sample.id} · ${methodName(key, catalog)} · ${detail ? "中心细节" : "整图"}`;
      await image.decode();
      return image;
    }));
    if (token !== generation) return;
    sides.forEach((side, i) => {
      images[i].id = `image-${side}`;
      $(`image-${side}`).replaceWith(images[i]);
      $(`metrics-${side}`).textContent = metrics(sample, keys[i]);
    });
    shown = { sample, keys, images, region };
    dialog.dataset.ready = "true";
    $("save-comparison").disabled = false;
    $("comparison-status").textContent = catalog.paired
      ? "全图画质由本机重建后测量，耗时取自 RTX 4090。LumaLUT 使用种子 42、100% 强度。"
      : "画质指标与单图处理耗时取自原始 4K 实验。";
  } catch {
    if (token !== generation) return;
    $("comparison-status").textContent = "这组图像读取失败，请重新读取或切换方法。";
    $("retry-comparison").hidden = false;
  }
}

async function openArchive(initialize = false) {
  const token = ++generation;
  shown = catalog = null;
  dialog.dataset.ready = "false";
  $("save-comparison").disabled = true;
  sampleChoice.disabled = true;
  $("retry-comparison").hidden = true;
  $("comparison-origin").textContent = "";
  $("comparison-region").textContent = "";
  sides.forEach(side => $(`method-${side}`).replaceChildren());
  try {
    $("comparison-status").textContent = "正在载入实验样本…";
    if (initialize) await selectArchive(source);
    const response = await fetch(`${assets()}/index.json`);
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (!data.samples?.length) throw new Error();
    if (token !== generation) return;
    catalog = data;
    sampleChoice.replaceChildren(...catalog.samples.map(s => new Option(s.id, s.id)));
    sampleChoice.disabled = false;
    $("comparison-origin").textContent = `${catalog.dataset} · ${catalog.samples.length} 个样本 · ${catalog.paired ? "种子 42" : catalog.device_name} · ${catalog.timestamp_utc.slice(0, 10)}`;
    setMethods();
    await renderPair();
  } catch {
    if (token !== generation) return;
    $("comparison-status").textContent = "样本清单读取失败，请检查本地归档。";
    $("retry-comparison").hidden = false;
  }
}

function exportPair() {
  if (!shown) return;
  const result = shown;
  const canvas = document.createElement("canvas");
  const margin = 24, width = result.images[0].naturalWidth, height = result.images[0].naturalHeight;
  canvas.width = width * 2 + margin * 3;
  canvas.height = height + 156;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#0e1927";
  ctx.font = 'bold 22px "PingFang SC", sans-serif';
  const label = source.selectedOptions[0].text + (catalog.paired ? " · LumaLUT 种子 42 · 100%" : "");
  ctx.fillText(`LumaLUT   /   ${result.sample.id}   /   ${label}`, margin, 32);
  ctx.font = '15px "PingFang SC", sans-serif';
  const origin = catalog.paired ? "   ·   本机重建画质 / RTX 4090 耗时" : "";
  ctx.fillText(`${catalog.dataset}   ·   ${result.region}${origin}`, margin, 61);
  result.images.forEach((image, i) => {
    const left = margin + i * (width + margin), key = result.keys[i];
    ctx.font = 'bold 17px "PingFang SC", sans-serif';
    ctx.fillText(`${i ? "B" : "A"}   ${methodName(key, catalog)}`, left, 94);
    ctx.drawImage(image, left, 104);
    ctx.font = '14px "PingFang SC", sans-serif';
    ctx.fillText(metrics(result.sample, key), left, 132 + height);
  });
  const mode = detail ? "ROI" : "overview";
  canvas.toBlob(blob => {
    if (!blob) {
      $("comparison-status").textContent = "PNG 编码失败，请重试。";
      return;
    }
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url;
    link.download = `${source.value}-${result.sample.id}-${result.keys.join("-")}-${mode}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }, "image/png");
}

$("show-comparisons").addEventListener("click", () => { dialog.showModal(); openArchive(true); });
source.addEventListener("change", () => openArchive());
$("close-comparisons").addEventListener("click", () => dialog.close());
dialog.addEventListener("close", () => { generation++; });
sampleChoice.addEventListener("change", () => { setMethods(); renderPair(); });
for (const side of sides) $(`method-${side}`).addEventListener("change", renderPair);
for (const id of ["compare-overview", "compare-detail"]) {
  $(id).addEventListener("click", () => {
    if (!catalog) return;
    detail = id === "compare-detail";
    renderPair();
  });
}
$("retry-comparison").addEventListener("click", () => catalog ? renderPair() : openArchive(!source.value));
$("save-comparison").addEventListener("click", exportPair);
