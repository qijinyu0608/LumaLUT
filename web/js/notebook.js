import { csv } from "./evaluation-core.js";
import { modeName } from "./methods.js";

const storeName = "experiments";
const channel = typeof BroadcastChannel === "function" ? new BroadcastChannel("lumalut-notebook") : null;
const changed = new EventTarget();
channel?.addEventListener("message", () => changed.dispatchEvent(new Event("change")));

function notify() {
  changed.dispatchEvent(new Event("change"));
  channel?.postMessage("change");
}

function transaction(mode, action) {
  return new Promise((resolve, reject) => {
    const unavailable = () => new Error("无法打开实验本，请检查浏览器是否允许此站点使用本地存储。");
    let open;
    try { open = indexedDB.open("LumaLUT-notebook", 1); }
    catch { reject(unavailable()); return; }
    let blocked = false;
    open.onupgradeneeded = () => open.result.createObjectStore(storeName, { keyPath: "id", autoIncrement: true });
    open.onblocked = () => {
      blocked = true;
      reject(new Error("请关闭其他旧版 LumaLUT 标签页，再重试。"));
    };
    open.onerror = () => reject(unavailable());
    open.onsuccess = () => {
      const db = open.result;
      if (blocked) { db.close(); return; }
      let tx;
      try { tx = db.transaction(storeName, mode); }
      catch { db.close(); reject(unavailable()); return; }
      let request, reason;
      function fail(message) { reason = message; tx.abort(); }
      tx.oncomplete = () => { db.close(); resolve(request.result); };
      tx.onabort = () => {
        db.close();
        reject(new Error(reason || (tx.error?.name === "QuotaExceededError"
          ? "浏览器存储空间不足，请导出并清理已有实验后重试。" : "实验本读写失败，请重试。")));
      };
      try { request = action(tx.objectStore(storeName), fail); }
      catch { fail("实验本操作失败，请重试。"); }
    };
  });
}

function fields(record, keys) {
  const values = {};
  for (const key of keys) {
    const value = record[key];
    if (value != null && !["string", "boolean", "number"].includes(typeof value)) {
      throw new Error("评估记录的数据格式不正确，无法保存。");
    }
    values[key] = value;
  }
  return values;
}

export async function saveExperiment({ title, kind, records }) {
  if (!["single", "batch"].includes(kind) || !Array.isArray(records) || !records.length) {
    throw new Error("请先完成至少一项评估，再保存到实验本。");
  }
  const stored = records.map(row => ({
    ...fields(row, ["input", "reference", "width", "height", "engine", "inputHash", "referenceHash"]),
    config: fields(row.config, ["method", "mode", "percent", "denoise", "source", "name", "id", "sha256"]),
    before: fields(row.before, ["psnr", "mae", "ssim"]),
    after: fields(row.after, ["psnr", "mae", "ssim"])
  }));
  const name = title?.trim() || (kind === "single" ? stored[0].input + " · 配对评估" : "批量评估 · " + stored.length + " 条结果");
  const entry = { title: name, kind, created: Date.now(), records: stored };
  const id = await transaction("readwrite", store => store.add(entry));
  notify();
  return { id, title: name };
}

function modify(entry, name) {
  return transaction("readwrite", (store, fail) => {
    const request = store.get(entry.id);
    request.onsuccess = () => {
      const latest = request.result;
      if (!latest || latest.title !== entry.title) {
        fail("此实验已在其他标签页变更，请重新读取实验本。");
        return;
      }
      if (name === null) store.delete(latest.id);
      else store.put({ ...latest, title: name });
    };
    return request;
  });
}

const kindName = kind => kind === "single" ? "单图评估" : "批量评估";
const dateFormat = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "short" });

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(label, action, className = "plain") {
  const result = element("button", label, className);
  result.type = "button";
  result.addEventListener("click", action);
  return result;
}

function recordDetails(record, expanded, apply) {
  const box = element("details", null, "notebook-record");
  box.open = expanded;
  const c = record.config;
  const summary = element("summary");
  summary.append(element("strong", record.input), element("span",
    (c.mode || modeName(c.method, c.source)) + " · " + c.percent + "%"));
  box.append(summary);
  const populate = () => {
    if (!box.open || box.childElementCount > 1) return;
    box.append(recordBody(record, apply));
  };
  box.addEventListener("toggle", populate);
  populate();
  return box;
}

function recordBody(record, apply) {
  const c = record.config;
  const body = element("div", null, "notebook-record-body");
  const meta = element("dl", null, "notebook-meta");
  const appendPair = (list, label, value) => list.append(element("dt", label), element("dd", value ?? "—"));
  appendPair(meta, "参考图", record.reference);
  appendPair(meta, "原始分辨率", record.width + " × " + record.height);
  appendPair(meta, "权重", c.name);
  appendPair(meta, "暗部降噪", c.denoise ? "开启" : "关闭");
  appendPair(meta, "渲染引擎", record.engine);

  const table = element("table");
  table.setAttribute("aria-label", record.input + " 的评估指标");
  const header = table.createTHead().insertRow();
  for (const text of ["指标", "原图", "增强图"]) header.append(element("th", text));
  const tbody = table.createTBody();
  for (const [key, label, precision] of [["psnr", "PSNR (dB)", 3], ["ssim", "SSIM", 5], ["mae", "MAE (0–1)", 5]]) {
    const row = tbody.insertRow();
    const th = element("th", label);
    th.scope = "row";
    row.append(th);
    for (const values of [record.before, record.after]) {
      const value = values[key];
      const cell = row.insertCell();
      cell.textContent = value == null ? "—" : value === Infinity ? "∞" : value.toFixed(precision);
      cell.title = value == null ? "没有可用值" : String(value);
    }
  }
  const hashes = element("details", null, "notebook-hashes");
  const hashList = element("dl", null, "notebook-meta");
  appendPair(hashList, "输入 SHA-256", record.inputHash);
  appendPair(hashList, "参考 SHA-256", record.referenceHash);
  if (c.sha256) appendPair(hashList, "权重 SHA-256", c.sha256);
  else appendPair(hashList, "权重版本", c.id);
  hashes.append(element("summary", "文件指纹与权重版本"), hashList);
  body.append(meta, table, hashes);
  if (apply) {
    const reuse = button("应用到工作台", event => apply(record, event.currentTarget), "secondary notebook-apply");
    reuse.title = "将这条记录的增强参数应用到当前队列，继续使用当前队列中的图片。";
    if (c.source === "custom") {
      body.append(element("p", "恢复参数时，如需重新选择权重，请使用与记录中 SHA-256 一致的 JSON 文件。", "notebook-weight-hint"));
    }
    body.append(reuse);
  }
  return body;
}

export function setupNotebook({ download, applyRecord }) {
  const dialog = document.getElementById("notebook-dialog");
  const body = document.getElementById("notebook-body");
  body.innerHTML = `<div class="notebook-search"><label for="notebook-filter">查找实验</label>
    <input type="search" id="notebook-filter" placeholder="输入实验名或样本名"></div>
    <div class="notebook-feedback"><span role="status" id="notebook-status"></span>
    <button class="plain" id="notebook-retry" type="button" hidden>重新读取</button></div>
    <div class="notebook-columns"><nav aria-label="已保存的实验" id="notebook-list"></nav>
    <section id="notebook-detail" aria-label="实验详情"></section></div>`;
  const get = id => document.getElementById(id);
  const search = get("notebook-filter"), list = get("notebook-list"), detail = get("notebook-detail");
  const status = get("notebook-status"), retry = get("notebook-retry");
  let entries = [], activeId = null, version = 0, applying = false;

  function error(message) {
    status.textContent = message;
    retry.hidden = false;
  }
  async function reuse(record, trigger) {
    if (applying) return;
    applying = true;
    trigger.disabled = true;
    try {
      await applyRecord(record);
      dialog.close();
    } catch (e) {
      status.textContent = e.message;
      status.scrollIntoView({ block: "nearest" });
    } finally {
      applying = false;
      trigger.disabled = false;
    }
  }
  function render() {
    const query = search.value.trim().toLowerCase();
    const matches = entries.filter(entry => entry.title.toLowerCase().includes(query) || entry.records.some(
      row => row.input.toLowerCase().includes(query) || row.reference.toLowerCase().includes(query)));
    const current = matches.find(entry => entry.id === activeId) ?? matches[0];
    activeId = current?.id ?? null;
    list.replaceChildren();
    detail.replaceChildren();
    if (!current) {
      detail.append(element("p", entries.length ? "没有匹配的实验。可换一个名称查找。" : "暂无保存的实验。完成单图或批量评估后，可以将结果保存到这里。", "notebook-empty"));
      return;
    }
    for (const entry of matches) {
      const select = button("", () => {
        activeId = entry.id;
        render();
        list.querySelector('[aria-current="true"]').focus({ preventScroll: true });
      }, "notebook-item");
      select.setAttribute("aria-current", String(entry.id === activeId));
      select.append(element("strong", entry.title), element("small", kindName(entry.kind) + " · " + dateFormat.format(entry.created)));
      list.append(select);
    }
    const heading = element("div", null, "notebook-selection");
    heading.append(element("h3", current.title), element("p", kindName(current.kind) + " · " +
      dateFormat.format(current.created) + " · " + current.records.length + " 条结果"));
    const actions = element("div", null, "notebook-actions");
    const editor = element("form", null, "notebook-edit");
    editor.hidden = true;
    const edit = (remove, trigger) => {
      actions.hidden = true;
      editor.hidden = false;
      editor.replaceChildren();
      const input = element("input");
      if (remove) editor.append(element("span", "删除此实验和已保存的评估记录？"));
      else {
        input.setAttribute("aria-label", "新实验名称");
        input.value = current.title;
        input.required = true;
        input.oninput = () => input.setCustomValidity("");
        editor.append(input);
      }
      const confirm = element("button", remove ? "确认删除" : "保存名称", "secondary");
      confirm.type = "submit";
      editor.append(confirm, button("取消", () => { editor.hidden = true; actions.hidden = false; trigger.focus(); reload(); }));
      (remove ? confirm : input).focus();
      if (!remove) input.select();
      editor.onsubmit = async event => {
        event.preventDefault();
        const newName = input.value.trim();
        if (!remove && !newName) { input.setCustomValidity("请输入实验名称。"); input.reportValidity(); return; }
        confirm.disabled = true;
        try {
          await modify(current, remove ? null : newName);
          editor.hidden = true;
          status.textContent = remove ? "已删除实验。" : "已更新实验名称。";
          notify();
        } catch (e) { confirm.disabled = false; error(e.message); }
      };
    };
    actions.append(button("导出 CSV", () => download(csv(current.records), current.title + ".csv"), "secondary"),
      button("重命名", event => edit(false, event.currentTarget)),
      button("删除", event => edit(true, event.currentTarget)));
    detail.append(heading, actions, editor, ...current.records.map((record, index) => recordDetails(record, index === 0, applyRecord && reuse)));
  }

  async function reload() {
    if (!dialog.open || applying || detail.querySelector(".notebook-edit:not([hidden])")) return;
    const token = ++version;
    retry.hidden = true;
    try {
      const all = await transaction("readonly", store => store.getAll());
      if (token !== version || !dialog.open || applying || detail.querySelector(".notebook-edit:not([hidden])")) return;
      entries = all.sort((a, b) => b.created - a.created || b.id - a.id);
      render();
    } catch (e) { if (token === version) error(e.message); }
  }
  get("show-notebook").addEventListener("click", () => {
    dialog.showModal();
    list.replaceChildren();
    detail.replaceChildren();
    search.value = "";
    status.textContent = "";
    reload();
  });
  get("notebook-close").addEventListener("click", () => dialog.close());
  search.addEventListener("input", render);
  retry.addEventListener("click", () => { detail.replaceChildren(); status.textContent = ""; reload(); });
  changed.addEventListener("change", reload);
  if (!channel) window.addEventListener("focus", reload);
}
