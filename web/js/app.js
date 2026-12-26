import { analyze, makeGrade, renderer, showHistogram } from "./engine.js";
import { zip } from "./zip.js";
import { renderInspection } from "./inspection.js";
import { setupPairedEvaluation } from "./paired-evaluation.js";
import { setupBatchEvaluation } from "./batch-evaluation.js";
import { setupNotebook } from "./notebook.js";
import "./benchmark.js";
import "./comparisons.js";
import { builtinWeights, customWeights, pairedWeights, projectWeights, readRecipe, resolveConfiguration, saveRecipe, supportsDenoise } from "./recipe.js";
import { modeName, pairedCatalog, pairedNames } from "./methods.js";

const icons = {
  brand: "m2.8 9 9.2-6.4L21.2 9 12 15.4 2.8 9Zm0 5.1L12 20.5l9.2-6.4",
  sidebar: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM9 4v16",
  device: "M5 4h14a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM8 21h8m-4-4v4",
  folder: "M3 18V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v2M3 18l3-7h16l-3 9H5a2 2 0 0 1-2-2Z",
  save: "M5 3h12l4 4v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM7 21v-8h10v8M7 3v5h8V3",
  tiles: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7zM5.5 7.5l2-2m9 2 2-2m-13 13 2-2",
  prev: "m14.5 5-7 7 7 7",
  next: "m9.5 5 7 7-7 7",
  expand: "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4",
  collapse: "M4 8h4V4m8 0v4h4M4 16h4v4m8 0v-4h4",
  chart: "M3 3v17h18M7 15l4-5 4 2 5-7",
  upload: "M4 15v4h16v-4M12 15V4m-4 4 4-4 4 4",
  download: "M4 15v4h16v-4M12 4v11m-4-4 4 4 4-4",
  split: "M3 5h18v14H3zM12 5v14",
  fit: "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4M8 9h8v6H8z",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  arrows: "m8 8-4 4 4 4m8-8 4 4-4 4",
  image: "M3 4h18v16H3zM4 17l5-5 3 3 3-4 6 7M8 8h.01",
  adjust: "M3 6h6m4 0h8M3 12h11m4 0h3M3 18h4m4 0h10M9 4v4m5 2v4m-7 2v4",
  reset: "M4 11a8 8 0 1 1 1 6M4 5v6h6",
  layers: "m12 4 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 17l9 5 9-5",
  book: "M6 3h13v18H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zm-2 16a2 2 0 0 1 2-2h13M8 3v14m3-10h5",
  close: "m6 6 12 12M6 18 18 6"
};
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach(el => { el.innerHTML = icon(el.dataset.icon); });

const $ = id => document.getElementById(id);
const narrow = matchMedia("(max-width: 980px)");
function toggleSidebar(open) {
  document.body.classList.toggle("sidebar-open", open);
  $("workspace").inert = narrow.matches && open;
  $("show-sidebar").setAttribute("aria-expanded", open);
}
toggleSidebar(!narrow.matches);
narrow.addEventListener("change", () => toggleSidebar(!narrow.matches));
$("show-sidebar").addEventListener("click", () => { toggleSidebar(true); $("hide-sidebar").focus(); });
function hideSidebar() {
  toggleSidebar(false);
  $("show-sidebar").focus({ preventScroll: true });
}
$("hide-sidebar").addEventListener("click", hideSidebar);
$("sidebar-backdrop").addEventListener("click", hideSidebar);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && narrow.matches && $("workspace").inert && !document.querySelector("dialog[open]")) hideSidebar();
});
$("sidebar").addEventListener("click", event => {
  if (narrow.matches && event.target.closest("a, .main-nav button, .queue-item, #queue-add")) toggleSidebar(false);
});
const stage = $("stage"), photo = $("photo"), split = $("split");
const overview = $("navigator");
const viewer = document.querySelector(".viewer"), fullscreen = $("fullscreen");
const settings = { method: "spatial", strength: 1, model: null, refine: false };
let activeWeights = builtinWeights;
const zoomSteps = [1, 2, 3, 4, 6, 8, 12, 16];
let items = [], current = null, bitmap = null, grade = null, busy = false;
let removedQueue = null;
let view = "split", scale = 0, native = false, x = .5, y = .5, spanX = 1, spanY = 1;
let frame = 0, updateHistogram = false;
let canvas = $("preview"), processor;
function replaceCanvas() {
  const next = canvas.cloneNode(false);
  canvas.replaceWith(next);
  canvas = next;
}
function useRenderer(cpu = false) {
  try {
    processor = renderer(canvas, false, cpu);
  } catch {
    replaceCanvas();
    processor = renderer(canvas, false, true);
  }
  canvas.addEventListener("webglcontextlost", event => {
    event.preventDefault();
    replaceCanvas();
    useRenderer(true);
    if (bitmap) {
      processor.source(bitmap);
      processor.grade(grade);
      schedule(true);
    }
    status("显卡渲染中断，已切换 CPU 兼容模式。", "warning");
  }, { once: true });
  const engine = $("engine");
  engine.dataset.mode = processor.mode === "WebGL 2" ? "gpu" : "fallback";
  engine.textContent = processor.mode === "WebGL 2" ? "WebGL 2 渲染" : processor.mode;
}
useRenderer();
const getContext = () => ({ item: current, settings: { ...settings }, weights: activeWeights, engine: processor.mode });
const refreshEvaluation = setupPairedEvaluation({ getContext, renderEnhanced, thumbnail, download });
setupBatchEvaluation({ getContext: () => ({ ...getContext(), items: items.slice() }), renderEnhanced, download });
setupNotebook({ download, applyRecord });

function status(message, tone = "") {
  $("export-result").hidden = true;
  $("status").textContent = message;
  $("status").dataset.tone = tone;
  $("dismiss-feedback").hidden = !["error", "warning"].includes(tone);
}
$("dismiss-feedback").addEventListener("click", () => status(""));
function busyState(value) {
  busy = value;
  for (const id of ["import", "queue-add", "sample", "files", "model-file", "load-model", "model-source", "save-recipe",
    "open-recipe", "recipe-file", "reset", "strength", "strength-value"]) $(id).disabled = value;
  for (const input of methodInputs) {
    input.disabled = value || (!activeWeights.group && input.value !== "global" && Boolean(settings.model && !settings.model.shadow));
  }
  $("refine").disabled = value || !supportsDenoise(settings.method, activeWeights);
  for (const id of ["export", "export-all", "clear", "remove-current", "show-evaluation", "show-batch"]) $(id).disabled = value || !current;
  fullscreen.disabled = !current && document.fullscreenElement !== viewer;
  for (const button of document.querySelectorAll("button[data-view]")) button.disabled = !current;
  const index = items.indexOf(current);
  $("queue-prev").disabled = value || index <= 0;
  $("queue-next").disabled = value || index < 0 || index >= items.length - 1;
  $("undo-clear").disabled = value || !removedQueue;
  for (const button of $("queue").querySelectorAll("button")) {
    button.disabled = value;
  }
}
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const backingRatio = () => Math.min(2, window.devicePixelRatio || 1);
const fitRatio = () => Math.min(stage.clientWidth / current.width, stage.clientHeight / current.height) * backingRatio();
const magnification = () => native ? 1 / fitRatio() : zoomSteps[scale];

function fit() {
  const ratio = backingRatio(), fitted = fitRatio();
  const factor = native ? Math.min(fitted, 1) : fitted;
  const w = Math.max(1, Math.floor(current.width * factor));
  const h = Math.max(1, Math.floor(current.height * factor));
  photo.style.width = `${w / ratio}px`;
  photo.style.height = `${h / ratio}px`;
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;

  spanX = native ? w / current.width : 1 / zoomSteps[scale];
  spanY = native ? h / current.height : 1 / zoomSteps[scale];
  x = clamp(x, spanX / 2, 1 - spanX / 2);
  y = clamp(y, spanY / 2, 1 - spanY / 2);
  let left = x - spanX / 2, top = y - spanY / 2;
  if (native) {
    left = Math.round(left * current.width) / current.width;
    top = Math.round(top * current.height) / current.height;
  }

  const panning = spanX < 1 || spanY < 1;
  stage.classList.toggle("panning", panning);
  overview.hidden = !panning;
  if (panning) {
    const crop = $("navigator-crop");
    crop.style.left = `${left * 100}%`;
    crop.style.top = `${top * 100}%`;
    crop.style.width = `${spanX * 100}%`;
    crop.style.height = `${spanY * 100}%`;
  }
  updateZoomControls();
  return [left, top, spanX, spanY];
}
function schedule(hist = false) {
  updateHistogram ||= hist;
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    if (current) {
      const crop = fit();
      const divider = view === "split" ? Number(split.value) / 100 : Number(view === "original");
      processor.render({ strength: settings.strength, divider, crop, refine: settings.refine, native });
    }
    if (updateHistogram) {
      showHistogram($("histogram"), current?.analysis, grade, settings.strength, settings.refine);
      renderInspection(current, grade, activeWeights, settings.refine);
      refreshEvaluation();
    }
    updateHistogram = false;
  });
}
new ResizeObserver(() => schedule()).observe(stage);
$("inspection").addEventListener("toggle", () => renderInspection(current, grade, activeWeights, settings.refine));

fullscreen.hidden = !document.fullscreenEnabled;
fullscreen.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement === viewer) await document.exitFullscreen();
    else await viewer.requestFullscreen();
  } catch {
    status("浏览器无法切换全屏，可以使用预览下方的缩放控件。", "warning");
  }
});
document.addEventListener("fullscreenchange", () => {
  const expanded = document.fullscreenElement === viewer;
  const label = expanded ? "退出全屏" : "全屏预览";
  fullscreen.title = label;
  fullscreen.setAttribute("aria-label", label);
  fullscreen.setAttribute("aria-pressed", expanded);
  fullscreen.innerHTML = icon(expanded ? "collapse" : "expand");
});

async function decode(file) {
  try {
    return await createImageBitmap(file, { premultiplyAlpha: "none" });
  } catch {
    throw new Error("无法解码，请检查文件是否完整。");
  }
}
function assessDimensions(image) {
  if (image.width > processor.maxWidth || image.height > processor.maxHeight || image.width * image.height > 36_000_000) {
    throw new Error("图像尺寸超出当前设备的处理范围。");
  }
}
function thumbnail(image) {
  const thumb = document.createElement("canvas");
  const factor = Math.min(1, 288 / Math.max(image.width, image.height));
  thumb.width = Math.max(1, Math.round(image.width * factor));
  thumb.height = Math.max(1, Math.round(image.height * factor));
  const ctx = thumb.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, 0, 0, thumb.width, thumb.height);
  return thumb.toDataURL("image/webp", .8);
}
async function switchItem(item, trigger) {
  if (!item || current === item || busy) return;
  const restoreFocus = trigger.matches(":focus-visible");
  busyState(true);
  try {
    await select(item);
    updateQueue();
    status(`正在预览 ${item.name}`);
  } catch (error) {
    status(error.message, "error");
  } finally {
    busyState(false);
    if (restoreFocus && document.activeElement === document.body) {
      const target = trigger.isConnected && !trigger.disabled ? trigger : $("queue").querySelector('[aria-pressed="true"]');
      target?.focus({ preventScroll: true });
    }
  }
}
function updateQueue() {
  const track = $("queue");
  const scroll = track.scrollTop;
  const fragment = document.createDocumentFragment();
  for (const item of items) {
    const button = document.createElement("button");
    button.className = "queue-item";
    button.type = "button";
    button.disabled = busy;
    button.title = item.name;
    button.setAttribute("aria-pressed", item === current);
    const image = document.createElement("img");
    image.src = item.thumb;
    image.alt = "";
    const name = document.createElement("strong"), details = document.createElement("small"), caption = document.createElement("span");
    name.textContent = item.name;
    details.textContent = `${item.width} × ${item.height}`;
    caption.append(name, details);
    button.append(image, caption);
    button.addEventListener("click", () => switchItem(item, button));
    fragment.append(button);
  }
  track.replaceChildren(fragment);
  track.scrollTop = scroll;
  const active = track.querySelector('[aria-pressed="true"]');
  if (active) {
    const card = active.getBoundingClientRect(), bounds = track.getBoundingClientRect();
    if (card.top < bounds.top) track.scrollTop += card.top - bounds.top;
    else if (card.bottom > bounds.bottom) track.scrollTop += card.bottom - bounds.bottom;
  }
  $("count").textContent = items.length;
  $("queue-position").textContent = `${items.indexOf(current) + 1} / ${items.length}`;
  $("undo-clear").hidden = !removedQueue;
}
$("queue-prev").addEventListener("click", event => switchItem(items[items.indexOf(current) - 1], event.currentTarget));
$("queue-next").addEventListener("click", event => switchItem(items[items.indexOf(current) + 1], event.currentTarget));
function updateZoomControls() {
  const panning = Boolean(current && stage.classList.contains("panning"));
  const hint = !current ? "" : panning ? "拖动画面查看局部" : view === "split" ? "拖动分界线对比" : "";
  if ($("viewer-mode-hint").textContent !== hint) $("viewer-mode-hint").textContent = hint;
  const level = current ? magnification() : 1;
  const label = `${Number(level.toFixed(2))}×`;
  if ($("zoom-level").value !== label) $("zoom-level").value = label;
  $("zoom-native").setAttribute("aria-pressed", native);
  $("zoom-reset").setAttribute("aria-pressed", Boolean(current && !native && scale === 0));
  $("zoom-native").disabled = !current;
  $("zoom-reset").disabled = !current;
  $("zoom-in").disabled = !current || level >= zoomSteps.at(-1) - .005;
  $("zoom-out").disabled = !current || (!native && scale === 0);
}
function setScale(index, useNative = false) {
  scale = clamp(index, 0, zoomSteps.length - 1);
  native = useNative;
  if (!native && scale === 0) x = y = .5;
  updateZoomControls();
  schedule();
}
function zoomBy(direction) {
  if (!current) return;
  if (native) {
    const level = magnification();
    const index = direction > 0 ? zoomSteps.findIndex(step => step > level + .005)
      : zoomSteps.findLastIndex(step => step < level - .005);
    if (index !== -1 || direction < 0) setScale(Math.max(0, index));
  } else {
    setScale(scale + direction);
  }
}
function panTo(nextX, nextY) {
  x = clamp(nextX, spanX / 2, 1 - spanX / 2);
  y = clamp(nextY, spanY / 2, 1 - spanY / 2);
  schedule();
}
function setSplit(value) {
  split.value = value;
  photo.style.setProperty("--split", `${split.value}%`);
  photo.dataset.edge = split.value < 10 ? "left" : split.value > 90 ? "right" : "";
  $("split-value").value = `${split.value}%`;
  schedule();
}
function applyGrade(method = settings.method, model = settings.model) {
  if (current) {
    const next = makeGrade(current.analysis, method, model);
    processor.grade(next);
    grade = next;
  }
  schedule(true);
}
async function select(item, ready = null) {
  const next = ready ?? await decode(item.file);
  try {
    assessDimensions(next);
    processor.source(next);
  } catch (error) {
    next.close();
    if (bitmap) processor.source(bitmap);
    throw error;
  }
  bitmap?.close();
  bitmap = next;
  current = item;
  photo.hidden = false;
  $("empty").hidden = true;
  $("photo-name").textContent = item.name;
  $("photo-name").title = item.name;
  $("sample-tag").hidden = !item.sample;
  $("sample-tag").title = item.sample || "";
  $("sample-tag").textContent = item.sample || "";
  $("dimensions").textContent = `${item.width} × ${item.height} · ${(item.width * item.height / 1e6).toFixed(2)} MP`;
  $("navigator-image").src = item.thumb;
  overview.style.aspectRatio = `${item.width} / ${item.height}`;
  overview.style.setProperty("--map-width", `${Math.min(117, 75 * item.width / item.height)}px`);
  setScale(0);
  applyGrade();
  $("export-result").hidden = true;
}
async function loadFiles(files, sample = false) {
  let accepted = 0;
  const failures = [];
  for (const [index, input] of files.entries()) {
    let image = null;
    status(`正在载入 ${index + 1} / ${files.length} · ${input.name}`, "working");
    try {
      const file = sample ? await fetchSample(input) : input;
      const supported = file.type ? /^image\/(?:jpeg|png|webp)$/i.test(file.type) : /\.(?:jpe?g|png|webp)$/i.test(file.name);
      if (!supported) throw new Error("仅支持 JPG、PNG 和 WebP。");
      image = await decode(file);
      assessDimensions(image);
      const item = {
        file, name: file.name, width: image.width, height: image.height,
        analysis: analyze(image), thumb: thumbnail(image), sample: sample ? input.source : "",
        referenceUrl: sample ? input.referenceUrl : undefined
      };
      if (accepted === 0) {
        const next = image;
        image = null;
        await select(item, next);
        if (!sample) items = items.filter(entry => !entry.sample);
        removedQueue = null;
      }
      items.push(item);
      accepted++;
      if (accepted === 1 && index + 1 < files.length) updateQueue();
    } catch (error) {
      failures.push(`${input.name}（${error.message}）`);
    } finally {
      image?.close();
    }
  }
  updateQueue();
  if (failures.length) {
    status(`已载入 ${accepted} 张，${failures.length} 张失败 · ${failures[0]}`, accepted ? "warning" : "error");
  } else {
    status(`已载入 ${accepted} 张${sample ? "示例" : "图像"}`, "success");
  }
}
async function importFiles(files, sample = false) {
  if (!files.length || busy) return;
  busyState(true);
  try {
    await loadFiles(files, sample);
  } finally {
    busyState(false);
  }
}
async function fetchSample(sample) {
  const response = await fetch(sample.url);
  if (!response.ok) throw new Error("无法读取示例文件。");
  return new File([await response.blob()], sample.name, { type: sample.type });
}
function loadSample() {
  return importFiles([
    { name: "窗边花束.jpg", url: "assets/flowers.jpg", type: "image/jpeg", source: "UHD-LL 测试图 914", referenceUrl: "assets/references/914_UHD_LL.JPG" },
    { name: "色彩测试卡.jpg", url: "assets/color-chart.jpg", type: "image/jpeg", source: "UHD-LL 测试图 967", referenceUrl: "assets/references/967_UHD_LL.JPG" },
    { name: "水巷夜色.webp", url: "assets/canal.webp", type: "image/webp", source: "合成低光示例" }
  ], true);
}
$("import").addEventListener("click", () => $("files").click());
$("queue-add").addEventListener("click", () => $("files").click());
$("files").addEventListener("change", event => {
  const files = Array.from(event.target.files);
  event.target.value = "";
  importFiles(files);
});
$("sample").addEventListener("click", loadSample);
function clearPreview() {
  current = null;
  bitmap?.close();
  bitmap = null;
  grade = null;
  processor.clear();
  photo.hidden = true;
  overview.hidden = true;
  stage.classList.remove("panning");
  $("empty").hidden = false;
  $("sample-tag").hidden = true;
  $("photo-name").textContent = "等待图像";
  $("photo-name").removeAttribute("title");
  $("dimensions").textContent = "";
  $("export-result").hidden = true;
  setScale(0);
  schedule(true);
}
$("clear").addEventListener("click", () => {
  if (!current || busy) return;
  removedQueue = { items, current };
  items = [];
  clearPreview();
  updateQueue();
  busyState(false);
  status("已清空队列");
});
$("remove-current").addEventListener("click", async () => {
  if (!current || busy) return;
  const previous = { items, current };
  const index = items.indexOf(current), next = items[index + 1] ?? items[index - 1];
  busyState(true);
  try {
    if (next) await select(next);
    else clearPreview();
    removedQueue = previous;
    items = items.filter(item => item !== previous.current);
    updateQueue();
    status("已移除当前图像");
  } catch (error) {
    status(error.message, "error");
  } finally {
    busyState(false);
  }
});
$("undo-clear").addEventListener("click", async () => {
  if (!removedQueue || busy) return;
  busyState(true);
  try {
    await select(removedQueue.current);
    items = removedQueue.items;
    removedQueue = null;
    updateQueue();
    status(`已恢复队列，当前图像为 ${current.name}`, "success");
  } catch (error) {
    status(`恢复失败 · ${error.message}`, "error");
  } finally {
    busyState(false);
  }
});

for (const button of document.querySelectorAll("button[data-view]")) {
  button.addEventListener("click", () => {
    view = button.dataset.view;
    photo.dataset.view = view;
    document.querySelectorAll("button[data-view]").forEach(tab => tab.setAttribute("aria-pressed", tab === button));
    schedule();
  });
}
split.addEventListener("input", () => setSplit(split.value));
split.addEventListener("pointerdown", event => {
  if (event.button !== 0) return;
  event.preventDefault();
  split.focus();
  split.setPointerCapture(event.pointerId);
  slide(event);
});
split.addEventListener("pointermove", event => {
  if (split.hasPointerCapture(event.pointerId)) slide(event);
});
function slide(event) {
  const rect = photo.getBoundingClientRect();
  setSplit(Math.round(100 * Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width))));
}
$("zoom-in").addEventListener("click", () => zoomBy(1));
$("zoom-out").addEventListener("click", () => zoomBy(-1));
$("zoom-reset").addEventListener("click", () => setScale(0));
$("zoom-native").addEventListener("click", () => setScale(scale, true));
let drag = null;
photo.addEventListener("pointerdown", event => {
  if (!stage.classList.contains("panning") || event.target === split || event.button !== 0) return;
  photo.setPointerCapture(event.pointerId);
  drag = { x: event.clientX, y: event.clientY, pointer: event.pointerId };
});
photo.addEventListener("pointermove", event => {
  if (!drag || event.pointerId !== drag.pointer) return;
  panTo(x - (event.clientX - drag.x) * spanX / photo.clientWidth, y - (event.clientY - drag.y) * spanY / photo.clientHeight);
  drag = { ...drag, x: event.clientX, y: event.clientY };
});
photo.addEventListener("lostpointercapture", () => { drag = null; });
photo.addEventListener("keydown", event => {
  if (event.target !== photo || !stage.classList.contains("panning")) return;
  const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (!direction) return;
  event.preventDefault();
  panTo(x + direction[0] * spanX * .1, y + direction[1] * spanY * .1);
});
function panFromMap(event) {
  const rect = overview.getBoundingClientRect();
  panTo((event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
}
overview.addEventListener("pointerdown", event => {
  if (event.button !== 0) return;
  overview.setPointerCapture(event.pointerId);
  panFromMap(event);
});
overview.addEventListener("pointermove", event => {
  if (overview.hasPointerCapture(event.pointerId)) panFromMap(event);
});
document.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  const allowed = !busy && !document.querySelector("dialog[open]");
  event.dataTransfer.dropEffect = allowed ? "copy" : "none";
  stage.classList.toggle("drop", allowed && stage.contains(event.target));
});
stage.addEventListener("dragleave", event => {
  if (!stage.contains(event.relatedTarget)) stage.classList.remove("drop");
});
document.addEventListener("drop", event => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  stage.classList.remove("drop");
  if (!document.querySelector("dialog[open]")) importFiles(Array.from(event.dataTransfer.files));
});

function setStrength(value) {
  value = clamp(Math.round(value), 0, 100);
  if (!$("export-result").hidden) status("");
  settings.strength = value / 100;
  $("strength").value = value;
  $("strength-value").value = value;
  schedule(true);
}
$("strength").addEventListener("input", event => setStrength(event.target.value));
$("strength-value").addEventListener("change", event => {
  const value = event.target.valueAsNumber;
  setStrength(Number.isFinite(value) ? value : settings.strength * 100);
});
$("strength-value").addEventListener("keydown", event => {
  if (event.key === "Enter") event.target.blur();
});
$("refine").addEventListener("change", event => {
  if (!$("export-result").hidden) status("");
  settings.refine = event.target.checked;
  schedule(true);
});
const methodInputs = document.querySelectorAll("input[name=method]");
function displayConfiguration() {
  const { model, group, reference, name } = activeWeights;
  const { method } = settings;
  const select = $("model-source");
  select.querySelector("option[hidden]")?.remove();
  if (group && !Array.from(select.options).some(option => option.value === group.id)) {
    const option = new Option(name, group.id);
    option.hidden = true;
    select.add(option);
  }
  select.value = group?.id ?? reference.source;
  const info = group?.models[method];
  $("model-name").textContent = info
    ? `${group.size}³ LUT · ${info.params.toLocaleString("en-US")} 参数 · 第 ${info.epoch}/${group.epochs} 轮` : name;
  $("model-name").title = reference.sha256 ? `${name} · ${group?.id ?? ""} SHA-256 ${reference.sha256}` : reference.id;
  $("show-training").hidden = !group;
  $("guided-option").hidden = !group;
  $("spatial-label").textContent = modeName("spatial", reference.source, model);
  $("global-label").textContent = modeName("global", reference.source, model);
  for (const input of methodInputs) input.checked = input.value === method;
  $("method-hint").textContent = method === "global"
    ? (model?.shadow ? "关闭双表融合，保留当前权重的常规表。" : "整幅图像使用同一张自适应 LUT。")
    : model?.guide ? "用轻量卷积网络预测各区域的双表融合比例。" : "根据局部亮度混合常规表和暗部表。";
  $("refine").disabled = busy || !supportsDenoise(method, activeWeights);
  $("refine").checked = settings.refine;
}
function setConfiguration({ weights = activeWeights, method = settings.method, refine = settings.refine,
  strengthPercent = Math.round(settings.strength * 100) }) {
  if (!weights.group && method === "guided") method = "spatial";
  if (weights.model && !weights.model.shadow) method = "global";
  applyGrade(method, weights.model);
  activeWeights = weights;
  settings.model = weights.model;
  settings.method = method;
  settings.refine = supportsDenoise(method, weights) && refine;
  displayConfiguration();
  setStrength(strengthPercent);
}
async function recordedCustomWeights(model) {
  if (activeWeights.reference.source === "custom" && activeWeights.reference.sha256 === model.sha256) return activeWeights;
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".json,application/json";
  input.hidden = true;
  $("notebook-dialog").append(input);
  try {
    const file = await new Promise((resolve, reject) => {
      input.onchange = () => resolve(input.files[0]);
      input.oncancel = () => reject(new Error("已取消选择权重。"));
      input.click();
    });
    return await customWeights(file, model.sha256);
  } finally {
    input.remove();
  }
}
async function applyRecord({ config }) {
  if (busy) throw new Error("工作台正在处理图像，请稍后再应用参数。");
  busyState(true);
  try {
    const restored = await resolveConfiguration({
      method: config.method, strengthPercent: config.percent, refine: config.denoise,
      model: { source: config.source, id: config.id, sha256: config.sha256, name: config.name }
    }, recordedCustomWeights);
    if (!$("notebook-dialog").open) throw new Error("已取消应用实验参数。");
    setConfiguration(restored);
    status(`已应用实验参数 · ${restored.weights.name} · 强度 ${restored.strengthPercent}%`, "success");
  } finally {
    busyState(false);
  }
}
methodInputs.forEach(el => el.addEventListener("change", event => {
  const method = event.target.value;
  if (activeWeights.group) {
    const id = activeWeights.group.id;
    loadConfiguration(async () => ({ weights: await pairedWeights(id, method), method }), `已切换至${pairedNames[method]}`);
  } else setConfiguration({ method });
}));
async function loadConfiguration(read, message) {
  if (busy) return;
  busyState(true);
  status("正在读取并校验配置…", "working");
  try {
    setConfiguration(await read());
    status(message, "success");
  } catch (error) {
    displayConfiguration();
    status(error.message, "error");
  } finally {
    busyState(false);
  }
}
async function defaultConfiguration() {
  const { primary, published } = await pairedCatalog();
  const select = $("model-source");
  if (!Array.from(select.options).some(option => option.value === primary)) {
    const options = published.map(group => new Option(
      `UHD-LL · ${group.label} · 种子 42${group.tested ? "" : "（仅验证）"}`, group.id));
    select.prepend(...options);
  }
  return { weights: await pairedWeights(primary, "spatial"), method: "spatial", strengthPercent: 100, refine: true };
}
$("reset").addEventListener("click", () => loadConfiguration(async () => {
  const config = await defaultConfiguration();
  setSplit(50);
  return config;
}, "已恢复主组默认设置"));
$("model-source").addEventListener("change", event => {
  const choice = event.target.value;
  event.target.value = activeWeights.group?.id ?? activeWeights.reference.source;
  if (choice === "custom") return $("model-file").click();
  loadConfiguration(async () => {
    if (choice === "builtin" || choice === "uhdll") {
      const weights = choice === "builtin" ? builtinWeights : await projectWeights();
      return { weights, method: "spatial" };
    }
    const method = activeWeights.group ? settings.method : "spatial";
    return { weights: await pairedWeights(choice, method), method };
  }, "已切换模型版本");
});
$("load-model").addEventListener("click", () => $("model-file").click());
$("model-file").addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) loadConfiguration(async () => ({ weights: await customWeights(file) }), "已载入训练权重");
});
$("save-recipe").addEventListener("click", () => {
  download(saveRecipe(settings, activeWeights), "LumaLUT-实验配置.json");
  status("已导出实验配置", "success");
});
$("open-recipe").addEventListener("click", () => $("recipe-file").click());
$("recipe-file").addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) loadConfiguration(() => readRecipe(file), "已恢复实验配置");
});

const encode = frame => new Promise((resolve, reject) =>
  frame.toBlob(blob => blob ? resolve(blob) : reject(new Error("无法编码 PNG。")), "image/png"));
function download(blob, name) {
  const url = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
function fullResolutionTarget() {
  let surface = document.createElement("canvas"), output;
  try { output = renderer(surface, true, processor.mode !== "WebGL 2"); }
  catch { surface = document.createElement("canvas"); output = renderer(surface, true, true); }
  return { surface, output, dispose() { output.dispose(); surface.width = surface.height = 1; } };
}
async function renderFullResolution({ surface, output }, item, options, capture) {
  const source = await decode(item.file);
  try {
    if (source.width > output.maxWidth || source.height > output.maxHeight) throw new Error("图像分辨率超出设备限制。");
    surface.width = source.width;
    surface.height = source.height;
    output.source(source);
    output.grade(makeGrade(item.analysis, options.method, options.model));
    output.render({ strength: options.strength, divider: 0, crop: [0, 0, 1, 1], refine: options.refine });
    return await capture(surface);
  } finally {
    source.close();
  }
}
async function renderEnhanced(item, options) {
  const target = fullResolutionTarget();
  try {
    const bitmap = await renderFullResolution(target, item, options, surface =>
      createImageBitmap(surface, { premultiplyAlpha: "none" }));
    return { bitmap, engine: target.output.mode };
  } finally {
    target.dispose();
  }
}
async function exportImages(batch) {
  if (!current || busy) return;
  const work = batch ? items.slice() : [current];
  const options = { ...settings };
  let target;
  busyState(true);
  const meter = $("export-meter"), progress = $("export-progress"), result = $("export-result");
  result.hidden = true;
  meter.hidden = false;
  progress.max = work.length;
  progress.value = 0;
  const results = [], names = new Set();
  let currentName = "";
  try {
    target = fullResolutionTarget();
    for (const [index, item] of work.entries()) {
      currentName = item.name;
      $("export-caption").textContent = `正在处理 ${index + 1} / ${work.length} · ${item.name}`;
      status(`正在导出 ${index + 1} / ${work.length} · ${item.name}`, "working");
      const base = item.name.replace(/\.[^.]+$/, "") || "图像";
      let name = `${base}-LumaLUT.png`, i = 2;
      while (names.has(name)) name = `${base}-LumaLUT-${i++}.png`;
      names.add(name);
      results.push([name, await renderFullResolution(target, item, options, encode)]);
      progress.value = index + 1;
    }
    if (batch) {
      currentName = "";
      progress.removeAttribute("value");
      $("export-caption").textContent = "正在打包 ZIP…";
      status("正在打包 PNG…", "working");
      download(await zip(results), "LumaLUT-批量增强.zip");
    } else {
      download(results[0][1], results[0][0]);
    }
    status("");
    result.textContent = batch ? `已导出 ZIP · ${results.length} 张原尺寸 PNG`
      : `已导出 PNG · ${work[0].width} × ${work[0].height}`;
    result.hidden = false;
  } catch (error) {
    const message = `导出失败 · ${currentName ? `${currentName} · ` : ""}${error.message}`;
    status(message, "error");
  } finally {
    meter.hidden = true;
    target?.dispose();
    busyState(false);
  }
}
$("export").addEventListener("click", () => exportImages(false));
$("export-all").addEventListener("click", () => exportImages(true));

async function start() {
  updateQueue();
  busyState(true);
  let warning;
  try {
    setConfiguration(await defaultConfiguration());
  } catch (error) {
    setConfiguration({ weights: builtinWeights, method: "spatial", refine: false });
    warning = `主组加载失败，已切换至内置规则。${error.message}`;
  }
  busyState(false);
  await loadSample();
  if (warning) status(warning, "warning");
}
start();
