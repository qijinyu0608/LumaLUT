import { activePairedMethod, methodName, pairedCatalog, pairedNames, selectArchive } from "./methods.js";

const dialog = document.getElementById("benchmark-dialog");
const content = document.getElementById("benchmark-data");
const source = document.getElementById("report-source");
let currentReport;
const nameOf = method => methodName(method, currentReport);
let featuredMethod;
const views = { overview: "方法总表", training: "训练记录", baseline: "基线对照", ablation: "消融与对照", resolution: "分辨率对照", samples: "逐图记录" };
const pageSize = 24;
const pairedComparisons = [
  ["spatial_refined", "spatial", "固定引导 · 暗部降噪开关"],
  ["guided_refined", "guided", "可学习引导 · 暗部降噪开关"],
  ["global_refined", "global", "全局 LUT · 暗部降噪开关"],
  ["spatial", "fixed_mean", "固定引导 · 空间变化与整图均值"],
  ["guided", "flat_guide", "可学习引导 · 空间变化与整图均值"],
  ["guided", "learned_no_spatial", "可学习引导 · 双表与仅常规表"],
  ["spatial", "global", "固定引导与独立训练的全局 LUT", true],
  ["guided", "spatial", "可学习引导与固定引导", true],
  ["guided_refined", "spatial_refined", "开启降噪 · 可学习引导与固定引导", true],
  ["guided", "global", "可学习引导与全局 LUT", true],
  ["guided_refined", "global_refined", "开启降噪 · 可学习引导与全局 LUT", true]
];
const ablations = [
  ["scene_spatial", "scene_no_spatial", "场景筛查 · 开启与关闭局部 LUT 混合"],
  ["scene_refined", "scene_spatial", "场景筛查 · 开启与关闭暗部降噪"],
  ["learned_spatial", "learned_no_spatial", "原划分 · 开启与关闭局部 LUT 混合"],
  ["learned_refined", "learned_spatial", "原划分 · 开启与关闭暗部降噪"]
];
const scales = [
  ["scene_spatial", "scene_downsample", "场景筛查 · 局部 LUT"],
  ["learned_spatial", "learned_downsample", "原划分 · 局部 LUT"],
  ["spatial", "downsample", "内置局部 LUT"]
];

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function selectField(label, choices, value, change) {
  const wrapper = element("label", label, "benchmark-field");
  const select = element("select");
  for (const [key, title] of choices) select.add(new Option(title, key));
  select.value = value;
  select.addEventListener("change", () => change(select.value));
  wrapper.append(select);
  return wrapper;
}

function number(value, digits) {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function difference(a, b) {
  return Number.isFinite(a) && Number.isFinite(b) ? a - b : null;
}

function signed(value, digits) {
  if (value == null) return "—";
  const rounded = Number(value.toFixed(digits));
  return (rounded > 0 ? "+" : "") + rounded.toFixed(digits);
}

function downloadCSV(records, filename) {
  const fields = Object.keys(records[0]);
  const quote = value => {
    const text = Array.isArray(value) ? JSON.stringify(value) : String(value ?? "");
    return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
  };
  const lines = [fields, ...records.map(record => fields.map(key => record[key]))];
  const csv = lines.map(row => row.map(quote).join(",")).join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const link = element("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

function tableView(records, columns, title) {
  const scroll = element("div", null, "benchmark-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", title + "，可滚动表格");
  const table = element("table");
  table.setAttribute("aria-label", title);
  if (columns[0][0] === "id") table.className = "sample-results";
  const header = table.createTHead().insertRow();
  for (const [, title] of columns) {
    const cell = element("th", title);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const record of records) {
    const row = body.insertRow();
    if (record.method === featuredMethod) row.className = "benchmark-featured";
    columns.forEach(([key, , digits], index) => {
      let value = record[key];
      if (key === "method") value = nameOf(value);
      else if (key === "seed" && value == null) value = "公开权重";
      else if (key === "size") value = `${record.width}×${record.height}`;
      else if (digits != null) value = number(value, digits);
      const cell = element(index === 0 ? "th" : "td", value);
      if (index === 0) cell.scope = "row";
      row.append(cell);
    });
  }
  scroll.append(table);
  return scroll;
}

function metricStrip(title, values) {
  const focus = element("section", null, "benchmark-focus");
  focus.append(element("h3", title));
  const metrics = element("dl");
  for (const [label, value, unit] of values) {
    const metric = element("div");
    const number = element("dd", value);
    if (unit) number.append(element("small", unit));
    metric.append(element("dt", label), number);
    metrics.append(metric);
  }
  focus.append(metrics);
  return focus;
}

const variants = ["global", "spatial", "guided"];
function learningCurve(group) {
  const figure = element("figure", null, "learning-curve");
  const caption = element("figcaption");
  const title = element("strong");
  caption.append(title);
  const points = variants.flatMap(key => group.models[key].curve);
  const low = Math.floor(Math.min(...points) * 2) / 2;
  const high = Math.ceil(Math.max(...points) * 2) / 2;
  const plot = element("div", null, "curve-plot");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  for (let i = 0; i <= 4; i++) {
    const line = element("span", (high - (high - low) * i / 4).toFixed(2));
    line.style.top = i * 25 + "%";
    plot.append(line);
  }
  const labels = element("div", null, "curve-labels");
  const cursor = element("input");
  cursor.type = "range";
  cursor.min = 1;
  cursor.max = cursor.value = group.epochs;
  cursor.setAttribute("aria-label", "查看训练轮次");
  const epoch = element("output");
  const readouts = variants.map(key => {
    const line = document.createElementNS(svg.namespaceURI, "polyline");
    line.setAttribute("class", key);
    line.setAttribute("points", group.models[key].curve.map((v, i) =>
      `${100 * i / (group.epochs - 1)},${100 * (high - v) / (high - low)}`).join(" "));
    svg.append(line);
    const label = element("span", pairedNames[key] + " ", key);
    const value = element("b");
    label.append(value);
    caption.append(label);
    return value;
  });
  function showEpoch() {
    const n = Number(cursor.value);
    title.textContent = `第 ${n} 轮 · 验证 PSNR (dB)`;
    epoch.textContent = `${n} / ${group.epochs}`;
    cursor.setAttribute("aria-valuetext", `第 ${n} 轮，共 ${group.epochs} 轮`);
    plot.style.setProperty("--epoch", (n - 1) / (group.epochs - 1) * 100 + "%");
    readouts.forEach((el, i) => { el.textContent = group.models[variants[i]].curve[n - 1].toFixed(3); });
  }
  cursor.addEventListener("input", showEpoch);
  showEpoch();
  plot.append(svg);
  labels.append(cursor, epoch);
  figure.append(caption, plot, labels);
  return figure;
}

function renderReport(report, url, catalog, firstView) {
  currentReport = report;
  const methods = Object.keys(report.summary);
  if (!methods.length) throw new Error("Empty report");
  let seed = "", summary = report.summary;
  const paired = report.paired;
  featuredMethod = paired ? activePairedMethod(report.group) : summary.scene_refined ? "scene_refined" : "learned_refined";
  const columns = [
    ["method", "方法"], ["psnr", "PSNR (dB) ↑", 3], ["ssim", "SSIM ↑", 4],
    ...(report.lpips_protocol ? [["lpips", "LPIPS ↓", 4]] : []), ["ms", "中位数 (ms)", 2], ["p95_ms", "P95 (ms)", 2],
    ["gradient_mae", "梯度 MAE ↓", 5], ["memory_mib", report.memory_label, 1]
  ];
  const stamp = report.timestamp_utc ? " · " + report.timestamp_utc.slice(0, 10) + " UTC" : "";
  const dataset = element("p", `${report.dataset} · ${report.images} 张 · ${report.resolutions.join("、")}`, "benchmark-meta");
  const device = element("p", `${report.device_name} · 每张预热 ${report.warmup} 次，计时 ${report.repeats} 次${stamp}`, "benchmark-environment");
  const meta = element("div", null, "benchmark-info");
  const info = element("div");
  info.append(dataset, device);
  meta.append(info);
  if (paired) meta.append(selectField("统计范围", [["", "三种子均值"], ["42", "种子 42 · 工作台"], ["43", "种子 43"], ["44", "种子 44"]], seed,
    value => {
      seed = value;
      summary = seed ? report.by_seed[seed] : report.summary;
      page = 0;
      showView(view);
    }));
  const navigation = element("div", null, "benchmark-navigation");
  navigation.setAttribute("role", "group");
  navigation.setAttribute("aria-label", "实验结果视图");
  const panel = element("section", null, "benchmark-panel");
  const controls = element("div", null, "benchmark-filters");
  const results = element("div");
  panel.append(controls, results);
  const notes = element("details", null, "benchmark-notes");
  notes.append(element("summary", "计时与统计口径"), element("p", report.note));
  notes.append(element("p", "耗时取各图中位数的中位数，P95 取所有重复计时的第 95 百分位。PSNR、SSIM 和梯度 MAE 为逐图均值。内存取各图测量值的最大值。"));
  if (report.lpips_protocol) notes.append(element("p", "LPIPS 使用 SqueezeNet v0.1，在原始 4K 尺寸下逐图测量后取均值。值越低，特征距离越小。"));
  if (paired) {
    notes.append(element("p", "每个种子独立测试 150 对图像。跨种子时对各次的画质均值、中位耗时与 P95 分别求平均，显存取最大值。公开权重仅复测一次。"),
      element("p", "全局 LUT + 降噪在离线实验中重复查同一张表。固定引导取均值的补充实验只测画质。计时不包括浏览器预览和导出。"),
      element("p", "95% 区间按图先平均三个种子的配对差，再对 71 个场景整组重采样 10,000 次，保留逐图权重。区间不包含训练随机性的全部影响。"));
  }
  const actions = element("div", null, "benchmark-actions");
  const csv = element("button", "导出当前结果 CSV");
  csv.type = "button";
  const json = element("a", report.per_image?.length ? "完整报告 JSON" : "汇总报告 JSON");
  json.href = url;
  json.download = `LumaLUT-${report.group ?? "archive"}-4K.json`;
  actions.append(csv, json);
  const footer = element("div", null, "benchmark-footer");
  footer.append(notes, actions);
  content.replaceChildren(meta, navigation, panel, footer);

  let view = "overview", page = 0, search = "", sampleMethod = "", csvRows = [];
  const availableMethods = ids => ids.filter(id => methods.includes(id));
  const targets = availableMethods(paired ? ["spatial_refined", "guided_refined", "global_refined", "spatial", "guided", "global"] : ["scene_refined", "scene_spatial", "scene_global", "learned_refined", "learned_spatial", "learned_global", "spatial", "global"]);
  const baselines = availableMethods(["uhdfour", "zeng", "zero_dce", "retinexformer", "hvi_cidnet", "hvi_cidnet_uhdll", "retinexformer_uhdll", "gamma", "input"]);
  const availablePairs = pairs => pairs.filter(([a, b]) => methods.includes(a) && methods.includes(b));
  const pairs = {
    ablation: availablePairs(paired ? pairedComparisons : ablations),
    resolution: availablePairs(paired ? [["guided", "learned_downsample", "可学习引导 · 原生 4K 与降采样"]] : scales)
  };
  let target = targets.includes(featuredMethod) ? featuredMethod : targets[0], baseline = baselines[0];
  let trainingId = paired ? report.group : catalog?.primary;
  const active = document.getElementById("model-source").value;
  if (firstView === "training") trainingId = active;
  const pairIndex = { ablation: 0, resolution: 0 };

  function showResults(records, displayColumns, title, ...above) {
    csvRows = records;
    csv.disabled = !records.length;
    const heading = element("h3", title, "benchmark-methods");
    heading.append(element("small", `${records.length} ${view === "samples" ? "条" : "项"}`));
    if (records.length) heading.append(element("small", "左右滑动查看", "benchmark-scroll-hint"));
    const visible = view === "samples" ? records.slice(page * pageSize, (page + 1) * pageSize) : records;
    results.replaceChildren(...above, heading);
    if (visible.length) results.append(tableView(visible, displayColumns, title));
    else results.append(element("p", "没有匹配记录，可更改图名或方法。", "benchmark-empty"));
  }

  function showSamples() {
    const query = search.trim().toLowerCase().replace(/\.(?:jpe?g|png|webp)$/i, "");
    const records = (report.per_image ?? []).filter(row =>
      (!seed || row.seed == null || row.seed === Number(seed)) && (!sampleMethod || row.method === sampleMethod) && row.id.toLowerCase().includes(query));
    const sampleColumns = [["id", "样本 ID"], ...(paired ? [["seed", "种子"]] : []), columns[0], ["size", "分辨率"], ...columns.slice(1).filter(([key]) => key !== "p95_ms")];
    showResults(records, sampleColumns, paired && !seed ? "逐次实测记录（种子分列）" : "匹配记录");
    if (records.length <= pageSize) return;
    const pagination = element("div", null, "benchmark-pagination");
    const total = Math.ceil(records.length / pageSize);
    const prev = element("button", "上一页"), next = element("button", "下一页");
    prev.type = next.type = "button";
    prev.disabled = page === 0;
    next.disabled = page + 1 === total;
    for (const [button, step] of [[prev, -1], [next, 1]]) {
      button.addEventListener("click", () => {
        page += step;
        showSamples();
        const enabled = results.querySelectorAll(".benchmark-pagination button:not(:disabled)");
        (step > 0 ? enabled[enabled.length - 1] : enabled[0])?.focus({ preventScroll: true });
      });
    }
    const position = element("span", `${page * pageSize + 1}–${Math.min((page + 1) * pageSize, records.length)} / ${records.length}`);
    position.setAttribute("aria-live", "polite");
    pagination.append(prev, position, next);
    results.append(pagination);
  }

  function showComparison() {
    const [a, b] = view === "baseline" ? [target, baseline] : pairs[view][pairIndex[view]];
    const first = summary[a], second = summary[b];
    const explanation = {
      baseline: "各方法在同一设备和测试集上评估，预训练数据不同。差值按 LumaLUT 减去参照方法计算。",
      ablation: pairs.ablation[pairIndex.ablation]?.[3] ? "两种结构独立训练，数据划分、训练设置和随机种子相同。"
        : "两组实验共用同一模型权重，只切换所选模块。",
      resolution: `两组均输出 ${report.resolutions.join("、")}。参照组先缩至长边 ${report.downsample_long_edge} 像素处理，再双线性上采样。`
    }[view];
    const caption = element("p", explanation, "benchmark-comparison-note");
    const differences = {};
    const metrics = [["psnr", "Δ PSNR", 3, "dB"], ["ssim", "Δ SSIM", 4, ""], ["ms", "Δ 耗时", 2, "ms"], ["memory_mib", "Δ 内存", 1, "MiB"]];
    if (report.lpips_protocol) metrics.push(["lpips", "Δ LPIPS", 4, ""]);
    const diff = metricStrip(`${nameOf(a)} − ${nameOf(b)}`, metrics.map(([key, label, digits, unit]) => {
      const value = difference(first[key], second[key]);
      differences["delta_" + key] = value;
      return [label, signed(value, digits), unit];
    }));
    diff.classList.add("benchmark-differences");
    const selected = [a, b].map(method => ({ method, ...summary[method] }));
    const intervals = !seed && report.intervals?.filter(row => row.a === a && row.b === b);
    const above = [caption, diff];
    if (intervals?.length) {
      const ranges = intervals.map(({ metric, low95, high95 }) => {
        differences[metric + "_low95"] = low95;
        differences[metric + "_high95"] = high95;
        return `${metric.toUpperCase()} [${signed(low95, 4)}, ${signed(high95, 4)}]`;
      });
      above.push(element("p", "场景重采样 95% 区间　" + ranges.join("　"), "benchmark-intervals"));
    }
    showResults(selected, columns, "两组实测结果", ...above);
    csvRows = selected.map((row, index) => ({
      ...row, reference_method: b, ...Object.fromEntries(Object.entries(differences).map(([key, value]) => [key, index === 0 ? value : null]))
    }));
  }

  function showTraining() {
    const { groups, counts, seeds, validation_utc } = catalog;
    const selected = groups.find(g => g.id === trainingId) ?? groups[0];
    const choices = groups.map(g => [g.id,
      `${g.label ? g.label + " · " : ""}${g.size}³ · ${g.hidden} 维 · ${g.side} px · ${g.epochs} 轮 · ${g.lr}`]);
    const total = groups.length * variants.length * seeds.length;
    const text = `UHD-LL 场景筛查 · 训练 ${counts.train.images.toLocaleString()} 对 · 验证 ${counts.val.images} 对 · 已完成 ${groups.length} 组，${total} 次训练`;
    if (!controls.childElementCount) {
      controls.append(selectField("查看训练配置", choices, selected.id, id => {
        trainingId = id;
        showTraining();
      }));
      if (validation_utc) controls.append(element("span", "验证记录更新于 " +
        new Date(validation_utc).toLocaleString("zh-CN", { dateStyle: "medium", timeStyle: "short" })));
    }
    const ordered = [selected, ...groups.filter(g => g !== selected)];
    const entries = ordered.map(g => {
      const record = { group: g.id, kind: g.label || "—", lut: g.size + "³", hidden: g.hidden,
        side: g.side, epochs: g.epochs, lr: g.lr };
      for (const key of variants) {
        const m = g.models[key];
        record[key] = `${m.mean_db.toFixed(3)} ± ${m.sd_db.toFixed(3)}`;
      }
      return record;
    });
    showResults(entries, [
      ["kind", "组别"], ["lut", "LUT"], ["hidden", "隐藏维度"], ["side", "训练边长"], ["epochs", "轮次"], ["lr", "学习率"],
      ...variants.map(key => [key, pairedNames[key]])
    ], "最佳轮次验证 PSNR (dB)", element("p", text, "benchmark-meta"), learningCurve(selected),
    element("p", "曲线为三个种子逐轮均值。表中各取最佳轮次后计算均值与样本标准差。统一用 160 × 160 验证图，不能作为 4K 测试结果。"),
    element("p", "主组预先固定。探索组按可学习引导的验证均值选取，距最高值 0.03 dB 内优先参数较少者。", "training-note"));
    results.querySelector("tbody tr").classList.add("benchmark-featured");
    csvRows = groups.flatMap(g => variants.map(key => ({
      group: g.id, model: key, params: g.models[key].params,
      ...Object.fromEntries(seeds.map((seed, i) => ["seed" + seed, g.models[key].scores[i]])),
      mean_db: g.models[key].mean_db, sd_db: g.models[key].sd_db
    })));
  }

  function showView(nextView) {
    view = nextView;
    for (const button of navigation.children) button.setAttribute("aria-pressed", String(button.dataset.reportView === view));
    controls.replaceChildren();
    meta.hidden = notes.hidden = source.hidden = view === "training";
    json.hidden = view === "training";
    if (view === "training") {
      showTraining();
    } else if (view === "overview") {
      const rows = methods.map(method => ({ method, ...summary[method] }));
      const featured = summary[featuredMethod];
      const top = featured ? [metricStrip(nameOf(featuredMethod), [
        ["平均 PSNR", number(featured.psnr, 3), "dB"], ["平均 SSIM", number(featured.ssim, 4), ""],
        ...(report.lpips_protocol ? [["LPIPS ↓", number(featured.lpips, 4), ""]] : []),
        ["中位耗时", number(featured.ms, 2), "ms"]
      ])] : [];
      if (paired) {
        const pending = catalog?.groups.find(g => g.id === active && !g.tested);
        const scope = seed ? "工作台使用种子 42。" : "取种子 42、43、44 的均值，工作台使用种子 42。";
        top.push(element("p", (pending ? `${pending.label ?? "当前配置"}暂缺完整 4K 结果，当前展示主组。` : "") +
          `增强强度 100%。${scope}公开基线只复测一次。`));
      }
      showResults(rows, columns, "全部方法", ...top);
    } else if (view === "samples") {
      const field = element("label", "检索图名", "benchmark-field");
      const input = element("input");
      input.type = "search";
      input.placeholder = "输入样本 ID 或图名";
      input.value = search;
      input.addEventListener("input", () => { search = input.value; page = 0; showSamples(); });
      field.append(input);
      controls.append(field, selectField("筛选方法", [["", "全部方法"], ...methods.map(id => [id, nameOf(id)])], sampleMethod,
        id => { sampleMethod = id; page = 0; showSamples(); }));
      showSamples();
    } else if (view === "baseline") {
      controls.append(selectField("LumaLUT 方法", targets.map(id => [id, nameOf(id)]), target,
        id => { target = id; showComparison(); }));
      controls.append(selectField("参照方法", baselines.map(id => [id, nameOf(id)]), baseline,
        id => { baseline = id; showComparison(); }));
      showComparison();
    } else {
      controls.append(selectField("对照组合", pairs[view].map((pair, i) => [String(i), pair[2]]), String(pairIndex[view]),
        i => { pairIndex[view] = Number(i); showComparison(); }));
      showComparison();
    }
  }

  for (const [key, title] of Object.entries(views)) {
    const button = element("button", title);
    button.type = "button";
    button.dataset.reportView = key;
    button.disabled = (key === "training" && !catalog) || (key === "baseline" && (!targets.length || !baselines.length))
      || (pairs[key] && !pairs[key].length) || (key === "samples" && !report.per_image?.length);
    button.addEventListener("click", () => showView(key));
    navigation.append(button);
  }
  csv.addEventListener("click", () => {
    const records = paired && view !== "training" ? csvRows.map(row => ({
      group: report.group, scope: row.seed ?? (["zeng", "uhdfour"].includes(row.method) ? "public" : seed || "mean_42_43_44"), ...row
    })) : csvRows;
    downloadCSV(records, "LumaLUT-" + views[view] + ".csv");
  });
  showView(firstView);
}

let generation = 0;
async function readReport(firstView = "overview", initialize = false) {
  const token = ++generation;
  source.hidden = false;
  const message = element("p", "正在读取实验记录…", "benchmark-message");
  message.setAttribute("role", "status");
  content.replaceChildren(message);
  try {
    if (initialize) await selectArchive(source);
    const url = source.value === "archive" ? "benchmark.json" : `assets/paired/${source.value}/report.json`;
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error();
    const report = await response.json();
    const catalog = await pairedCatalog().catch(() => null);
    if (token === generation) renderReport(report, url, catalog, firstView);
  } catch {
    if (token !== generation) return;
    message.textContent = "无法读取所选的实验记录。";
    const retry = element("button", "重新读取", "benchmark-retry");
    retry.type = "button";
    retry.addEventListener("click", () => readReport(firstView, !source.value), { once: true });
    content.append(retry);
  }
}
source.addEventListener("change", () => readReport());
for (const [id, view] of [["show-benchmark", "overview"], ["show-training", "training"]]) {
  document.getElementById(id).addEventListener("click", () => {
    dialog.showModal();
    readReport(view, true);
  });
}
document.getElementById("close-benchmark").addEventListener("click", () => dialog.close());
