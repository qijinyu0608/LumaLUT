import { validateModel } from "./engine.js";
import { pairedCatalog, pairedNames } from "./methods.js";

const MAX_WEIGHT_BYTES = 30_000_000;
const PROJECT_FILE = "LumaLUT-UHD-LL.json";
const PROJECT_HASH = "9eda0452d9bc01878dadf8171e02832d356af68c8d490c5864dfc152a72a8f78";
export const builtinWeights = {
  name: "内置自适应 LUT", model: null, reference: { source: "builtin", id: "builtin-adaptive-v1" }
};

function parseJson(text, label) {
  try {
    return JSON.parse(text.replace(/^\uFEFF/, ""));
  } catch {
    throw new Error(`${label}不是有效的 JSON。`);
  }
}

async function readWeights(bytes, name, source, expectedHash) {
  if (bytes.byteLength > MAX_WEIGHT_BYTES) throw new Error("权重文件超过 30 MB。");
  if (!crypto.subtle) throw new Error("请使用本机工作台地址或 HTTPS 以校验权重。");
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const sha256 = Array.from(digest, b => b.toString(16).padStart(2, "0")).join("");
  if (expectedHash && sha256 !== expectedHash) throw new Error("权重 SHA-256 不匹配，已保留当前配置。");
  // Preserve an optional UTF-8 BOM so an embedded file retains its exact digest.
  let text;
  try { text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes); }
  catch { throw new Error("权重文件需要使用 UTF-8 编码。"); }
  const model = validateModel(parseJson(text, "权重文件"));
  const reference = source === "custom" ? { source, name, sha256, json: text } : { source, sha256 };
  return { name, model, reference };
}

export async function customWeights(file, expectedHash) {
  if (file.size > MAX_WEIGHT_BYTES) throw new Error("权重文件超过 30 MB。");
  return readWeights(await file.arrayBuffer(), file.name, "custom", expectedHash);
}

export async function projectWeights() {
  const response = await fetch(`assets/${PROJECT_FILE}`);
  if (!response.ok) throw new Error("无法读取项目 UHD-LL 权重。");
  return readWeights(await response.arrayBuffer(), PROJECT_FILE, "uhdll", PROJECT_HASH);
}

export async function pairedWeights(id, method, expectedHash) {
  const { groups } = await pairedCatalog();
  const group = groups.find(entry => entry.id === id);
  const info = group?.models[method];
  if (!info?.sha256 || (expectedHash !== undefined && expectedHash !== info.sha256)) {
    throw new Error("配对实验的权重版本或 SHA-256 不匹配，已保留当前配置。");
  }
  const response = await fetch(`assets/paired/${group.id}/${method}.json`);
  if (!response.ok) throw new Error("无法读取配对实验权重。");
  const name = `UHD-LL · ${group.label ?? "历史配置"} · 种子 42`;
  const weights = await readWeights(await response.arrayBuffer(), name, "paired", info.sha256);
  const { model } = weights;
  if (model.size !== group.size || Boolean(model.shadow) !== (method !== "global") ||
      Boolean(model.guide) !== (method === "guided")) throw new Error(`${pairedNames[method]}与模型结构不匹配。`);
  return { ...weights, group, reference: { ...weights.reference, id } };
}

export function supportsDenoise(method, weights) {
  return method !== "global" || Boolean(weights.model && !weights.model.shadow);
}

export function saveRecipe(settings, weights) {
  const recipe = {
    format: "lumalut-recipe", version: 1, method: settings.method, strengthPercent: Math.round(settings.strength * 100),
    refine: settings.refine, model: weights.reference
  };
  return new Blob([JSON.stringify(recipe, null, 2), "\n"], { type: "application/json" });
}

export async function readRecipe(file) {
  // The embedded UTF-8 weight text can grow up to 2× when escaped in JSON.
  if (file.size > 2 * MAX_WEIGHT_BYTES + 100_000) throw new Error("配置文件过大。");
  const recipe = parseJson(await file.text(), "配置文件");
  if (recipe?.format !== "lumalut-recipe" || recipe.version !== 1) throw new Error("无法识别此实验配置的格式或版本。");
  return resolveConfiguration(recipe, model => {
    if (typeof model.json !== "string") throw new Error("配置缺少自定义权重数据。");
    return readWeights(new TextEncoder().encode(model.json), model.name, "custom", model.sha256);
  });
}

export async function resolveConfiguration({ method, refine, strengthPercent, model }, loadCustom) {
  if (!["global", "spatial", "guided"].includes(method) || (method === "guided" && model?.source !== "paired") ||
      !Number.isInteger(strengthPercent) || strengthPercent < 0 || strengthPercent > 100 || typeof refine !== "boolean") {
    throw new Error("配置中的算法、强度或降噪参数无效。");
  }
  let weights;
  if (model?.source === "builtin" && model.id === builtinWeights.reference.id) {
    weights = builtinWeights;
  } else if (model?.source === "uhdll" && model.sha256 === PROJECT_HASH) {
    weights = await projectWeights();
  } else if (model?.source === "paired" && typeof model.sha256 === "string") {
    weights = await pairedWeights(model.id, method, model.sha256);
  } else if (model?.source === "custom" && typeof model.name === "string" && model.name.trim() &&
      typeof model.sha256 === "string" && /^[0-9a-f]{64}$/.test(model.sha256)) {
    weights = await loadCustom(model);
  } else {
    throw new Error("配置中的权重来源、版本或 SHA-256 无效。");
  }
  if (method === "spatial" && weights.model && !weights.model.shadow) throw new Error("此权重仅支持全局模式，与配置不匹配。");
  if (refine && !supportsDenoise(method, weights)) throw new Error("此配置不支持暗部降噪。");
  return { weights, method, strengthPercent, refine };
}
