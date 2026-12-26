import { configuration, csv, fileDigest, measure } from "./evaluation-core.js";
import { setupErrorInspector } from "./error-inspector.js";
import { saveExperiment } from "./notebook.js";

const $ = id => document.getElementById(id);
const MAX_RECORDS = 8;
const decode = blob => createImageBitmap(blob, { premultiplyAlpha: "none" });

function imageSource(id, url) {
  const image = $(id);
  image.hidden = !url;
  if (url && image.getAttribute("src") !== url) image.src = url;
  if (!url) image.removeAttribute("src");
}

const metrics = [["psnr", "PSNR ↑ (dB)", 3], ["mae", "MAE ↓ (0–1)", 5], ["ssim", "SSIM ↑", 5]];
const number = (value, digits) => value === null ? "—" : value === Infinity ? "∞" : value.toFixed(digits);

function showChange(cell, before, after, metric, digits) {
  if (before === null || after === null) { cell.textContent = "—"; return; }
  const delta = before === after ? 0 : after - before;
  const absolute = Math.abs(delta);
  const magnitude = absolute > 0 && absolute < 10 ** -digits ? absolute.toExponential(1) : number(absolute, digits);
  cell.textContent = (delta > 0 ? "+" : delta < 0 ? "−" : "") + magnitude;
  if (delta !== 0) cell.dataset.change = (metric === "mae" ? delta < 0 : delta > 0) ? "better" : "worse";
}

function resultsTable(className, title, headings) {
  const table = document.createElement("table");
  table.className = className;
  table.createCaption().textContent = title;
  const head = table.createTHead().insertRow();
  for (const title of headings) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = title;
    head.append(th);
  }
  table.createTBody();
  return table;
}

function showResults(records, match) {
  const target = $("eval-results");
  target.replaceChildren();
  target.hidden = !records.length;
  if (!records.length) return;
  if (match) {
    const table = resultsTable("eval-current", `当前配置与参考图 · ${match.engine}`, ["指标", "原图", "增强图", "变化（增强−原图）"]);
    for (const [metric, label, digits] of metrics) {
      const row = table.tBodies[0].insertRow();
      row.insertCell().textContent = label;
      row.insertCell().textContent = number(match.before[metric], digits);
      row.insertCell().textContent = number(match.after[metric], digits);
      showChange(row.insertCell(), match.before[metric], match.after[metric], metric, digits);
    }
    target.append(table);
    if (records.length === 1) return;
  }
  const history = resultsTable("eval-history", "当前配对的增强结果", ["配置", ...metrics.map(metric => metric[1])]);
  for (const { config, engine, after } of records) {
    const row = history.tBodies[0].insertRow();
    const cell = row.insertCell();
    const label = document.createElement("strong"), provenance = document.createElement("small");
    label.textContent = config.label;
    provenance.textContent = `${config.name}${config.sha256 ? ` · ${config.sha256.slice(0, 8)}` : ""} · ${engine}`;
    provenance.title = config.sha256 || config.id;
    cell.append(label, provenance);
    for (const [metric, , digits] of metrics) row.insertCell().textContent = number(after[metric], digits);
  }
  target.append(history);
}

export function setupPairedEvaluation({ getContext, renderEnhanced, thumbnail, download }) {
  const dialog = $("evaluation-dialog"), progress = $("eval-progress"), status = $("eval-status");
  const inspector = setupErrorInspector({ renderEnhanced, download });
  const pairs = new WeakMap();
  const inputHashes = new WeakMap();
  let shownItem, shownKey, task, pickerItem, shownRecord, viewEnhanced = false, saving = false;

  function notice(message, tone = "") {
    status.textContent = message;
    if (tone) status.dataset.tone = tone;
    else delete status.dataset.tone;
  }

  function buttons(item, pair) {
    const working = Boolean(task);
    $("eval-run").disabled = working || !item || !pair;
    $("eval-pick").disabled = working || !item;
    $("eval-file").disabled = working || !item;
    $("eval-example").hidden = !item?.referenceUrl;
    $("eval-example").disabled = working || !item?.referenceUrl;
    $("eval-export").disabled = working || !pair?.records.length;
    $("eval-save").disabled = saving || working || !pair?.records.length;
    $("eval-cancel").hidden = !working;
    progress.hidden = !working;
  }

  function paint() {
    const context = getContext(), { item } = context;
    const config = configuration(context), pair = item && pairs.get(item);
    shownItem = item;
    shownKey = config.key;
    $("eval-source").textContent = item ? `${item.name} · ${item.width} × ${item.height}` : "尚无输入图像";
    $("eval-context").textContent = `${config.label} · ${config.name} · ${context.engine}`;
    $("eval-reference").textContent = pair ? `${pair.name} · ${item.width} × ${item.height}` : "尚未选择参考图";
    const records = pair?.records ?? [];
    const match = records.find(record => record.config.key === config.key);
    if (match !== shownRecord) {
      shownRecord = match;
      viewEnhanced = Boolean(match);
    }
    $("eval-view-tools").hidden = !match;
    $("eval-view-original").setAttribute("aria-pressed", !viewEnhanced);
    $("eval-view-enhanced").setAttribute("aria-pressed", viewEnhanced);
    $("eval-display-title").textContent = viewEnhanced ? "增强图" : "原图";
    $("eval-source-thumb").alt = viewEnhanced ? "本次评估的增强图缩略图" : "当前输入图像的缩略图";
    imageSource("eval-source-thumb", viewEnhanced ? match.enhancedThumb : item?.thumb);
    imageSource("eval-reference-thumb", pair?.thumb);
    showResults(records, match);
    inspector.setContext(match ? { item, settings: context.settings, referenceBlob: pair.blob, record: match } : null);
    buttons(item, pair);
    if (!item) return "请先在工作台载入待评估图像。";
    if (!pair) return item.referenceUrl ? "可直接载入此示例的参考真值。" : "请先选择参考图。";
    if (match) return "已显示当前配置的评估结果。";
    if (pair.records.length) return "当前配置尚未评估，以下为此配对已有的评估记录。";
    return "参考图已就绪，可以评估当前配置。";
  }

  function cancel() {
    if (!task) return;
    const active = task;
    task = null;
    active.abort();
  }

  function refresh() {
    if (!dialog.open) return;
    const context = getContext();
    if (context.item === shownItem && configuration(context).key === shownKey) return;
    cancel();
    notice(paint());
  }

  async function perform(message, action) {
    const context = getContext(), { item } = context;
    if (!dialog.open || !item || task) return;
    const config = configuration(context), controller = new AbortController();
    task = controller;
    const stillCurrent = () => {
      const live = getContext();
      return dialog.open && live.item === item && configuration(live).key === config.key;
    };
    const check = () => {
      if (!stillCurrent()) controller.abort();
      controller.signal.throwIfAborted();
    };
    progress.removeAttribute("value");
    buttons(item, pairs.get(item));
    notice(message);
    try {
      const result = await action({ item, settings: { ...context.settings }, config, signal: controller.signal, check });
      check();
      notice(result);
    } catch (error) {
      if (!stillCurrent()) controller.abort();
      if (!controller.signal.aborted) notice(error.message, "error");
    } finally {
      if (task === controller) {
        task = null;
        const ready = paint();
        if (controller.signal.aborted) notice(ready);
      }
    }
  }

  function bindReference(file) {
    return perform("正在核对参考图尺寸…", async ({ item, signal, check }) => {
      let blob = file, name = file?.name;
      if (!file) {
        if (!item.referenceUrl) throw new Error("此图像没有配套参考图。");
        const response = await fetch(item.referenceUrl, { signal, cache: "no-cache" });
        if (!response.ok) throw new Error("示例参考图读取失败，可重试或选择本地参考图。");
        blob = await response.blob();
        name = item.referenceName || decodeURIComponent(new URL(item.referenceUrl, location.href).pathname.split("/").pop());
      } else if (file.type ? !/^image\/(?:jpeg|png|webp)$/i.test(file.type) : !/\.(?:jpe?g|png|webp)$/i.test(name)) {
        throw new Error("参考图仅支持 JPG、PNG 和 WebP。");
      }
      check();
      const sha256 = await fileDigest(blob);
      check();
      const existing = pairs.get(item);
      if (existing?.sha256 === sha256) {
        existing.blob = blob;
        existing.name = name;
        return existing.records.length ? "参考图内容相同，已保留评估记录。" : "参考图已就绪，可以评估当前配置。";
      }
      let bitmap;
      try {
        try { bitmap = await decode(blob); }
        catch { throw new Error("无法解码参考图，请检查文件是否完整。"); }
        check();
        if (bitmap.width !== item.width || bitmap.height !== item.height) {
          throw new Error(`参考图尺寸为 ${bitmap.width} × ${bitmap.height}，需要 ${item.width} × ${item.height}。请重新选择。`);
        }
        const pair = { blob, name, sha256, thumb: thumbnail(bitmap), records: [] };
        pairs.set(item, pair);
        return "参考图已就绪，可以评估当前配置。";
      } finally {
        bitmap?.close();
      }
    });
  }

  function evaluate() {
    return perform("正在按原分辨率渲染增强图…", async ({ item, settings, config, signal, check }) => {
      const pair = pairs.get(item);
      if (!pair) throw new Error("请先选择参考图。");
      const bitmaps = {};
      try {
        let inputHash = inputHashes.get(item.file);
        if (!inputHash) {
          inputHash = await fileDigest(item.file);
          inputHashes.set(item.file, inputHash);
          check();
        }
        const rendered = await renderEnhanced(item, settings);
        bitmaps.enhanced = rendered.bitmap;
        check();
        const enhancedThumb = thumbnail(rendered.bitmap);
        bitmaps.source = await decode(item.file);
        check();
        bitmaps.reference = await decode(pair.blob);
        check();
        notice("正在计算原图与增强图的全分辨率指标…");
        progress.max = 1;
        progress.value = 0;
        const result = await measure(bitmaps, signal, value => { progress.value = value; });
        check();
        const record = { input: item.name, reference: pair.name, width: item.width, height: item.height, config,
          engine: rendered.engine, before: result.before, after: result.after, inputHash, referenceHash: pair.sha256, enhancedThumb };
        pair.records = [record, ...pair.records.filter(previous => previous.config.key !== config.key)].slice(0, MAX_RECORDS);
        return "配对评估已完成。";
      } finally {
        for (const bitmap of Object.values(bitmaps)) bitmap.close();
      }
    });
  }

  $("show-evaluation").addEventListener("click", () => {
    if (dialog.open) return;
    cancel();
    dialog.showModal();
    notice(paint());
  });
  $("close-evaluation").addEventListener("click", () => { cancel(); dialog.close(); });
  dialog.addEventListener("cancel", cancel);
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    cancel();
    inspector.close();
    pickerItem = null;
    shownItem = undefined;
    shownKey = undefined;
    shownRecord = undefined;
    viewEnhanced = false;
    imageSource("eval-source-thumb", null);
    imageSource("eval-reference-thumb", null);
  });
  $("eval-pick").addEventListener("click", () => { pickerItem = getContext().item; $("eval-file").click(); });
  $("eval-file").addEventListener("cancel", () => { pickerItem = null; });
  $("eval-file").addEventListener("change", event => {
    const file = event.target.files[0];
    event.target.value = "";
    const current = getContext().item;
    if (file && (!pickerItem || pickerItem === current)) bindReference(file);
    pickerItem = null;
  });
  $("eval-example").addEventListener("click", () => bindReference(null));
  $("eval-view-original").addEventListener("click", () => { viewEnhanced = false; paint(); });
  $("eval-view-enhanced").addEventListener("click", () => { viewEnhanced = true; paint(); });
  $("eval-run").addEventListener("click", evaluate);
  $("eval-cancel").addEventListener("click", () => {
    cancel();
    paint();
    notice("已取消，可以重新评估。");
  });
  $("eval-export").addEventListener("click", () => {
    const { item } = getContext(), records = item && pairs.get(item)?.records;
    if (!records?.length || task) return;
    download(csv(records), "LumaLUT-配对评估.csv");
    notice(`已导出当前配对的 ${records.length} 条评估记录。`);
  });
  $("eval-save").addEventListener("click", async () => {
    const { item } = getContext(), pair = item && pairs.get(item);
    if (!pair?.records.length || saving || task) return;
    saving = true;
    buttons(item, pair);
    try {
      const { title } = await saveExperiment({ kind: "single", records: pair.records });
      if (dialog.open && getContext().item === item) notice(`已存入实验本 · ${title}`);
    } catch (error) {
      if (dialog.open && getContext().item === item) notice(error.message, "error");
    } finally {
      saving = false;
      if (dialog.open) buttons(getContext().item, pairs.get(getContext().item));
    }
  });
  return refresh;
}
