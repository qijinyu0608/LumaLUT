import { modeName } from "./methods.js";

export async function fileDigest(blob) {
  if (!crypto.subtle) throw new Error("请使用本机工作台地址或 HTTPS 以校验配对图像。");
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", await blob.arrayBuffer()));
  return Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("");
}

export function configuration({ settings, weights, engine }) {
  const { method, strength, refine } = settings;
  const { source, id, sha256 } = weights.reference;
  const percent = Math.round(strength * 100);
  const denoise = refine;
  const key = JSON.stringify([method, percent, denoise, source, id, sha256, engine]);
  const mode = modeName(method, source, weights.model);
  const label = `${mode} · ${percent}% · 降噪${denoise ? "开" : "关"}`;
  return { key, method, percent, denoise, source, name: weights.name, id, sha256, mode, label };
}

export function measure(bitmaps, signal, onProgress) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./quality-worker.js", import.meta.url), { type: "module" });
    function finish(callback, value) {
      signal.removeEventListener("abort", abort);
      worker.terminate();
      callback(value);
    }
    const abort = () => finish(reject, signal.reason);
    signal.addEventListener("abort", abort, { once: true });
    worker.onerror = () => finish(reject, new Error("评估计算线程无法运行，请重新评估。"));
    worker.onmessageerror = () => finish(reject, new Error("无法读取评估结果，请重新评估。"));
    worker.onmessage = ({ data }) => {
      if (signal.aborted) return;
      if (data.type === "progress") onProgress(data.value);
      else if (data.type === "result") finish(resolve, data);
      else if (data.type === "error") finish(reject, new Error(data.message));
    };
    try { worker.postMessage(bitmaps, Object.values(bitmaps)); }
    catch (error) { finish(reject, error); }
  });
}

export function csv(records) {
  const rows = [["input", "reference", "width", "height", "method", "refine", "strength_percent", "weights_source",
    "weights_name", "weights_id", "weights_sha256", "engine", "input_psnr_db", "enhanced_psnr_db", "input_mae",
    "enhanced_mae", "input_ssim", "enhanced_ssim", "input_sha256", "reference_sha256"]];
  for (const { input, reference, width, height, config, engine, before, after, inputHash, referenceHash } of records) {
    rows.push([input, reference, width, height, config.method, config.denoise, config.percent, config.source, config.name,
      config.id, config.sha256, engine, before.psnr, after.psnr, before.mae, after.mae, before.ssim, after.ssim,
      inputHash, referenceHash]);
  }
  const field = value => {
    if (value == null) return "";
    const text = typeof value === "string" && /^[=+@\-\t\r]/.test(value) ? "'" + value : String(value);
    return '"' + text.replaceAll('"', '""') + '"';
  };
  return new Blob(["\uFEFF", rows.map(row => row.map(field).join(",")).join("\r\n"), "\r\n"], { type: "text/csv;charset=utf-8" });
}
