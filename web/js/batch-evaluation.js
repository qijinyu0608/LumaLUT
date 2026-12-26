import { configuration, csv, fileDigest, measure } from "./evaluation-core.js";
import { saveExperiment } from "./notebook.js";

const $ = id => document.getElementById(id);
const decode = blob => createImageBitmap(blob, { premultiplyAlpha: "none" });
function stem(file) {
  const extension = file.name.lastIndexOf(".");
  const base = extension > 0 ? file.name.slice(0, extension) : file.name;
  return base.normalize("NFC").toLowerCase().normalize("NFC");
}

function byStem(files) {
  const groups = new Map();
  for (const file of files) {
    const name = stem(file);
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(file);
  }
  return groups;
}

function levelsFrom(text) {
  const tokens = text.trim().split(/[,，、;；\s]+/u).filter(Boolean);
  if (!tokens.length) throw new Error("请输入至少一个 0–100 的整数档位。");
  const invalid = tokens.find(token => !/^\d+$/.test(token) || Number(token) > 100);
  if (invalid) throw new Error(`“${invalid}”不是 0–100 的整数档位。`);
  const levels = [...new Set(tokens.map(Number))];
  return { levels, duplicates: tokens.length - levels.length };
}

function planPairs(items, files, useExamples) {
  const inputs = byStem(items), references = byStem(files);
  const pairs = items.map(item => {
    const key = stem(item), choices = references.get(key) ?? [];
    if (inputs.get(key).length > 1) return { item, status: "输入主名重复，已跳过" };
    if (choices.length > 1) return { item, name: choices.map(file => file.name).join("、"), status: "参考主名重复，已跳过" };
    if (choices.length) return { item, name: choices[0].name, blob: choices[0], status: "待核对尺寸" };
    if (useExamples && item.referenceUrl) {
      const name = item.referenceName || decodeURIComponent(new URL(item.referenceUrl, location.href).pathname.split("/").pop());
      return { item, name, url: item.referenceUrl, status: "待载入示例真值" };
    }
    const status = item.sample && !item.referenceUrl ? "合成示例无内置真值" : item.referenceUrl ? "可载入示例真值" : "缺少同主名参考图";
    return { item, status };
  });
  return { pairs, unused: files.filter(file => !inputs.has(stem(file))) };
}

function addMeasurement(group, { after }) {
  group.count++;
  if (Number.isFinite(after.psnr)) group.psnr += after.psnr;
  else group.infinite++;
  if (after.ssim !== null) {
    group.ssim += after.ssim;
    group.ssimCount++;
  }
  group.mae += after.mae;
}

export function setupBatchEvaluation({ getContext, renderEnhanced, download }) {
  const dialog = $("batch-dialog");
  $("batch-body").innerHTML = `
    <section class="batch-pairing" aria-labelledby="batch-pair-title">
      <div class="batch-section-head"><h3 id="batch-pair-title">输入与参考真值</h3><span id="batch-count"></span></div>
      <p>参考图与队列输入按文件主名匹配，忽略扩展名和大小写。请确认画面逐像素对齐。</p>
      <div class="batch-actions"><button type="button" class="secondary" id="batch-pick">选择参考图</button>
        <button type="button" class="plain" id="batch-examples">载入示例真值</button>
        <input type="file" id="batch-ref-files" accept="image/jpeg,image/png,image/webp" multiple hidden></div>
      <div class="batch-scroll"><table><thead><tr><th scope="col">队列输入</th><th scope="col">参考真值</th><th scope="col">配对状态</th></tr></thead><tbody id="batch-pairs-tbody"></tbody></table></div>
      <details id="batch-unmatched" hidden><summary></summary><ul></ul></details>
    </section>
    <section class="batch-options" aria-labelledby="batch-setting-title">
      <div class="batch-section-head"><h3 id="batch-setting-title">强度扫描</h3></div>
      <p id="batch-config"></p>
      <label for="batch-strengths">增强强度（%）</label>
      <div class="batch-levels"><input id="batch-strengths" type="text" value="0, 50, 100" autocomplete="off" aria-describedby="batch-plan">
        <button type="button" class="plain" id="batch-current">当前强度</button><button type="button" class="plain" id="batch-five">五档扫描</button></div>
      <p id="batch-plan"></p>
      <div class="batch-actions"><button type="button" class="primary" id="batch-run">开始扫描</button><button type="button" class="secondary" id="batch-cancel" hidden>取消</button></div>
      <progress id="batch-progress" max="1" hidden aria-label="批量评估进度"></progress>
      <p id="batch-status" role="status" aria-live="polite"></p>
    </section>
    <section id="batch-results" aria-labelledby="batch-result-title" hidden>
      <div class="batch-section-head"><h3 id="batch-result-title">最近一次扫描</h3><span id="batch-finished"></span></div>
      <p id="batch-result-config"></p>
      <div class="batch-scroll"><table><caption>增强后指标的逐图算术均值</caption>
        <thead><tr><th scope="col">强度</th><th scope="col">完成对数</th><th scope="col">PSNR ↑ (dB)</th><th scope="col">SSIM ↑</th><th scope="col">MAE ↓</th></tr></thead><tbody id="batch-summary-tbody"></tbody></table></div>
      <p class="batch-note">PSNR 仅平均有限值，完全相同的图像另计 ∞ 数量。SSIM 忽略不足 11 × 11 的图像，括号为有效对数。MAE 范围为 0–1。</p>
      <details id="batch-records" hidden><summary>逐项变化（增强−原图）</summary>
        <div class="batch-scroll"><table aria-label="各图像相对原图的指标变化"><thead><tr><th scope="col">输入 / 参考</th><th scope="col">强度</th><th scope="col">Δ PSNR ↑</th><th scope="col">Δ SSIM ↑</th><th scope="col">Δ MAE ↓</th></tr></thead><tbody id="batch-records-tbody"></tbody></table></div>
        <div class="batch-pagination" id="batch-pagination" hidden><button type="button" class="plain" id="batch-prev">上一页</button><output id="batch-page"></output><button type="button" class="plain" id="batch-next">下一页</button></div>
      </details>
      <details id="batch-errors" hidden><summary></summary><ul></ul></details>
      <label for="batch-experiment-name">实验名称</label><input id="batch-experiment-name" maxlength="120" type="text">
      <div class="batch-actions"><button type="button" class="secondary" id="batch-export">导出逐项 CSV</button><button type="button" class="secondary" id="batch-save">保存到实验本</button></div>
    </section>`;

  let items = [], files = [], examples = false, pairs = [], active, saving = false, last;
  let page = 0;
  const imageHashes = new WeakMap();

  function status(text, isError = false) {
    $("batch-status").textContent = text;
    $("batch-status").dataset.tone = isError ? "error" : "";
  }

  function controls() {
    const ready = pairs.filter(pair => pair.ready).length;
    $("batch-count").textContent = `${ready} / ${items.length} 对就绪`;
    let valid = false;
    try {
      const { levels, duplicates } = levelsFrom($("batch-strengths").value);
      $("batch-plan").textContent = `${ready} 对 × ${levels.length} 档，共 ${ready * levels.length} 项${duplicates ? " · 已合并重复档位" : ""}`;
      $("batch-strengths").removeAttribute("aria-invalid");
      valid = true;
    } catch (error) {
      $("batch-plan").textContent = error.message;
      $("batch-strengths").setAttribute("aria-invalid", "true");
    }
    const locked = Boolean(active) || saving;
    for (const id of ["batch-strengths", "batch-current", "batch-five", "batch-pick", "batch-ref-files", "batch-experiment-name"]) $(id).disabled = locked;
    $("batch-examples").hidden = !items.some(item => item.referenceUrl);
    $("batch-examples").disabled = locked;
    $("batch-run").disabled = locked || !ready || !valid;
    $("batch-cancel").hidden = !active;
    $("batch-progress").hidden = !active;
    $("batch-export").disabled = locked || !last?.records.length;
    $("batch-save").disabled = locked || !last?.records.length || last.saved;
  }

  function details(id, lines, label) {
    const el = $(id);
    el.hidden = !lines.length;
    el.querySelector("summary").textContent = label;
    el.querySelector("ul").replaceChildren(...lines.map(text => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }));
  }

  function drawPairs(unused) {
    const body = $("batch-pairs-tbody");
    body.replaceChildren();
    for (const pair of pairs) {
      const row = body.insertRow();
      row.insertCell().textContent = pair.item.name;
      row.insertCell().textContent = pair.name ?? "—";
      pair.cell = row.insertCell();
      pair.cell.textContent = pair.status;
    }
    details("batch-unmatched", unused.map(file => file.name), `没有对应输入的参考图（${unused.length}）`);
  }

  function cancel() {
    if (!active) return;
    const job = active;
    active = null;
    job.controller.abort();
    if (job.kind === "run") {
      last.state = "已取消";
      drawResults();
      status(`已取消，保留 ${last.records.length} 项已完成结果。`);
    } else {
      for (const pair of pairs) if (pair.pending) pair.cell.textContent = "核对已取消，可重新选择";
      status("已取消核对，已就绪的配对可继续使用。");
    }
    controls();
  }

  async function prepare() {
    const plan = planPairs(items, files, examples);
    pairs = plan.pairs;
    drawPairs(plan.unused);
    const candidates = pairs.filter(pair => pair.blob || pair.url);
    if (!candidates.length) {
      controls();
      if (!items.length) status("当前图像队列为空。");
      else if (files.length) status("没有可核对的配对，请检查上表的主名与参考文件。", true);
      else status("请选择参考图，或载入配套示例真值。");
      return;
    }
    const controller = new AbortController(), { signal } = controller;
    active = { kind: "pair", controller };
    for (const pair of candidates) pair.pending = true;
    controls();
    const progress = $("batch-progress");
    progress.max = candidates.length;
    progress.value = 0;
    try {
      for (const pair of candidates) {
        status(`正在核对 ${pair.item.name} 的参考图。`);
        let bitmap;
        try {
          if (pair.url) {
            const response = await fetch(pair.url, { signal });
            if (!response.ok) throw new Error("示例真值载入失败");
            pair.blob = await response.blob();
          } else if (pair.blob.type ? !/^image\/(jpeg|png|webp)$/i.test(pair.blob.type) : !/\.(jpe?g|png|webp)$/i.test(pair.name)) {
            throw new Error("不支持的参考图格式");
          }
          signal.throwIfAborted();
          try { bitmap = await decode(pair.blob); }
          catch { throw new Error("无法解码参考图"); }
          signal.throwIfAborted();
          if (bitmap.width !== pair.item.width || bitmap.height !== pair.item.height) {
            throw new Error(`尺寸不匹配 · 需要 ${pair.item.width} × ${pair.item.height}，实际 ${bitmap.width} × ${bitmap.height}`);
          }
          pair.ready = true;
          pair.cell.textContent = "已就绪";
          pair.cell.dataset.tone = "success";
        } catch (error) {
          if (signal.aborted) return;
          pair.cell.textContent = error.message;
          pair.cell.dataset.tone = "error";
        } finally {
          bitmap?.close();
        }
        pair.pending = false;
        progress.value++;
      }
      status(`核对完成 · ${pairs.filter(pair => pair.ready).length} 对可用。`);
    } finally {
      if (active?.controller === controller) { active = null; controls(); }
    }
  }

  async function digest(blob) {
    if (!imageHashes.has(blob)) imageHashes.set(blob, await fileDigest(blob));
    return imageHashes.get(blob);
  }

  function drawRecords() {
    if (!$("batch-records").open || !last) return;
    const size = 20, pages = Math.ceil(last.records.length / size);
    const body = $("batch-records-tbody");
    body.replaceChildren();
    for (const record of last.records.slice(page * size, (page + 1) * size)) {
      const row = body.insertRow(), name = row.insertCell(), target = document.createElement("small");
      name.textContent = record.input;
      target.textContent = record.reference;
      name.append(target);
      row.insertCell().textContent = `${record.config.percent}%`;
      for (const [metric, digits] of [["psnr", 3], ["ssim", 5], ["mae", 5]]) {
        const cell = row.insertCell(), before = record.before[metric], after = record.after[metric];
        if (before === null || after === null) { cell.textContent = "—"; continue; }
        const change = before === after ? 0 : after - before, absolute = Math.abs(change);
        const number = !Number.isFinite(absolute) ? "∞" : absolute > 0 && absolute < 10 ** -digits ? absolute.toExponential(1) : absolute.toFixed(digits);
        cell.textContent = (change > 0 ? "+" : change < 0 ? "−" : "") + number;
        if (change) cell.dataset.change = (metric === "mae" ? change < 0 : change > 0) ? "better" : "worse";
      }
    }
    $("batch-pagination").hidden = pages <= 1;
    $("batch-prev").disabled = page <= 0;
    $("batch-next").disabled = page + 1 >= pages;
    $("batch-page").textContent = `${page + 1} / ${pages}`;
  }

  function drawResults() {
    $("batch-results").hidden = !last;
    if (!last) return;
    $("batch-finished").textContent = `${last.state} · 成功 ${last.records.length} / ${last.total} · 失败 ${last.failures.length}`;
    $("batch-result-config").textContent = last.description;
    const body = $("batch-summary-tbody");
    body.replaceChildren();
    for (const [level, group] of last.groups) {
      const row = body.insertRow();
      const finiteCount = group.count - group.infinite;
      const psnr = finiteCount ? (group.psnr / finiteCount).toFixed(3) : "";
      const values = [`${level}%`, `${group.count} / ${last.pairCount}`,
        [psnr, group.infinite ? `∞ × ${group.infinite}` : ""].filter(Boolean).join(" · ") || "—",
        `${group.ssimCount ? (group.ssim / group.ssimCount).toFixed(5) : "—"} (${group.ssimCount})`,
        group.count ? (group.mae / group.count).toFixed(5) : "—"];
      for (const value of values) row.insertCell().textContent = value;
    }
    $("batch-records").hidden = !last.records.length;
    drawRecords();
    details("batch-errors", last.failures, `失败项目（${last.failures.length}）`);
  }

  async function evaluatePair(pair, context, level, signal, onProgress) {
    const bitmaps = {};
    try {
      const settings = { ...context.settings, strength: level / 100 };
      const inputHash = await digest(pair.item.file), referenceHash = await digest(pair.blob);
      signal.throwIfAborted();
      const rendered = await renderEnhanced(pair.item, settings);
      bitmaps.enhanced = rendered.bitmap;
      signal.throwIfAborted();
      bitmaps.source = await decode(pair.item.file);
      signal.throwIfAborted();
      bitmaps.reference = await decode(pair.blob);
      signal.throwIfAborted();
      const { before, after } = await measure(bitmaps, signal, onProgress);
      signal.throwIfAborted();
      return { input: pair.item.name, reference: pair.name, width: pair.item.width, height: pair.item.height,
        config: configuration({ ...context, settings }), engine: rendered.engine, before, after, inputHash, referenceHash };
    } finally {
      for (const bitmap of Object.values(bitmaps)) bitmap.close();
    }
  }

  async function run() {
    if (active || saving) return;
    const ready = pairs.filter(pair => pair.ready);
    if (!ready.length) return;
    let levels;
    try { ({ levels } = levelsFrom($("batch-strengths").value)); }
    catch (error) { status(error.message, true); return; }
    const context = getContext();
    if (items.length !== context.items.length || items.some((item, index) => item !== context.items[index])) {
      status("队列已变化，请重新打开批量评估以核对配对。", true);
      return;
    }
    const controller = new AbortController(), { signal } = controller;
    active = { kind: "run", controller };
    const groups = new Map(levels.map(level => [level, { count: 0, psnr: 0, infinite: 0, ssim: 0, ssimCount: 0, mae: 0 }]));
    const sources = ready.length === 1 ? ready[0].item.name : `${ready[0].item.name} 等 ${ready.length} 张`;
    last = { groups, pairCount: ready.length, total: levels.length * ready.length, records: [], failures: [], state: "运行中",
      description: `${sources} · ${settingsLabel(context)}`, saved: false };
    page = 0;
    $("batch-experiment-name").value = `强度扫描 · ${ready.length} 对 × ${levels.length} 档`;
    const progress = $("batch-progress");
    progress.max = last.total;
    progress.value = 0;
    let finished = 0;
    controls();
    drawResults();
    try {
      for (const pair of ready) {
        for (const level of levels) {
          status(`正在评估 ${finished + 1} / ${last.total} · ${pair.item.name} · ${level}%`);
          try {
            const record = await evaluatePair(pair, context, level, signal, fraction => { progress.value = finished + fraction; });
            signal.throwIfAborted();
            last.records.push(record);
            addMeasurement(groups.get(level), record);
          } catch (error) {
            if (signal.aborted) return;
            last.failures.push(`${pair.item.name} · ${level}% · ${error.message}`);
          }
          progress.value = ++finished;
          drawResults();
        }
      }
      last.state = "已结束";
      drawResults();
      status(`扫描完成 · 成功 ${last.records.length} 项，失败 ${last.failures.length} 项。`, !last.records.length);
    } finally {
      if (active?.controller === controller) { active = null; controls(); }
    }
  }

  function settingsLabel(context) {
    const config = configuration(context);
    return `${config.mode} · 降噪${config.denoise ? "开" : "关"} · ${config.name} · ${context.engine}`;
  }

  $("show-batch").addEventListener("click", () => {
    if (dialog.open) return;
    const context = getContext(), sameQueue = items.length === context.items.length && items.every((item, i) => item === context.items[i]);
    dialog.showModal();
    $("batch-config").textContent = settingsLabel(context);
    $("batch-current").textContent = `当前 ${Math.round(context.settings.strength * 100)}%`;
    if (!sameQueue || !pairs.length) {
      items = context.items.slice();
      files = [];
      examples = false;
      prepare();
    } else controls();
    drawResults();
  });
  $("batch-close").addEventListener("click", () => { cancel(); dialog.close(); });
  dialog.addEventListener("cancel", cancel);
  dialog.addEventListener("close", () => { if (!dialog.open) cancel(); });
  $("batch-pick").addEventListener("click", () => $("batch-ref-files").click());
  $("batch-ref-files").addEventListener("change", event => {
    const next = Array.from(event.target.files);
    event.target.value = "";
    if (!next.length || active || saving || !dialog.open) return;
    files = next;
    prepare();
  });
  $("batch-examples").addEventListener("click", () => { examples = true; prepare(); });
  $("batch-strengths").addEventListener("input", controls);
  $("batch-current").addEventListener("click", () => { $("batch-strengths").value = Math.round(getContext().settings.strength * 100); controls(); });
  $("batch-five").addEventListener("click", () => { $("batch-strengths").value = "0, 25, 50, 75, 100"; controls(); });
  $("batch-run").addEventListener("click", run);
  $("batch-cancel").addEventListener("click", cancel);
  $("batch-records").addEventListener("toggle", drawRecords);
  $("batch-prev").addEventListener("click", () => { page--; drawRecords(); });
  $("batch-next").addEventListener("click", () => { page++; drawRecords(); });
  $("batch-export").addEventListener("click", () => {
    if (!last?.records.length) return;
    download(csv(last.records), "LumaLUT-批量配对评估.csv");
    status(`已导出 ${last.records.length} 项逐图评估记录。`);
  });
  $("batch-save").addEventListener("click", async () => {
    if (!last?.records.length || last.saved || active || saving) return;
    const title = $("batch-experiment-name").value.trim();
    if (!title) { status("请填写实验名称。", true); $("batch-experiment-name").focus(); return; }
    saving = true;
    controls();
    try {
      await saveExperiment({ title, kind: "batch", records: last.records });
      last.saved = true;
      status("已保存到实验本。");
    } catch (error) { status(error.message, true); }
    finally { saving = false; controls(); }
  });
}
