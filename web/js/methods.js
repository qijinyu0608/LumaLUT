export const methodNames = {
  input: "原图", gt: "参考真值（GT）", gamma: "固定 Gamma",
  global: "内置 · 全局 LUT", spatial: "内置 · 局部 LUT", downsample: "内置 · 局部降采样",
  "no-spatial": "同权重 · 关闭局部", learned_global: "原划分 · 全局",
  learned_spatial: "原划分 · 局部", learned_refined: "原划分 · 局部 + 降噪",
  learned_no_spatial: "原划分 · 关闭局部", learned_downsample: "原划分 · 局部降采样",
  scene_global: "场景筛查 · 全局", scene_spatial: "场景筛查 · 局部",
  scene_refined: "场景筛查 · 局部 + 降噪", scene_no_spatial: "场景筛查 · 关闭局部",
  scene_downsample: "场景筛查 · 局部降采样",
  hvi_cidnet_uhdll: "HVI-CIDNet（UHD-LL 微调）", retinexformer_uhdll: "Retinexformer（UHD-LL 微调）",
  zero_dce: "Zero-DCE（Epoch99）", retinexformer: "Retinexformer（LOL-v1）",
  hvi_cidnet: "HVI-CIDNet（LOL-v1）",
  uhdfour: "UHDFour（官方权重）", zeng: "Zeng 3D LUT（FiveK 权重）"
};

export function methodName(method, report) {
  if (report?.paired && pairedNames[method]) return pairedNames[method];
  const name = methodNames[method] ?? method;
  return report?.reference_tiles?.includes(method) ? name + " · 分块" : name;
}

export const pairedNames = {
  global: "全局 LUT", global_refined: "全局 LUT + 降噪",
  spatial: "固定引导", spatial_refined: "固定引导 + 降噪",
  guided: "可学习引导", guided_refined: "可学习引导 + 降噪",
  flat_guide: "可学习引导 · 取均值", fixed_mean: "固定引导 · 取均值",
  learned_no_spatial: "可学习引导 · 仅常规表", learned_downsample: "可学习引导 · 降采样"
};

export function modeName(method, source, model) {
  if (source === "paired") return pairedNames[method];
  if (method === "global") return model?.shadow || source === "uhdll" ? "仅常规表" : "全局 LUT";
  return model?.guide ? "可学习引导" : "固定引导";
}

export function activePairedMethod(group) {
  if (document.getElementById("model-source").value !== group) return "spatial_refined";
  const method = document.querySelector("input[name=method]:checked").value;
  return method + (document.getElementById("refine").checked ? "_refined" : "");
}

let catalog;
export async function pairedCatalog() {
  if (!catalog) {
    const response = await fetch("assets/paired/index.json", { cache: "no-store" });
    if (!response.ok) throw new Error("无法读取配对实验清单。");
    const data = await response.json();
    data.published = [data.primary, data.selected].filter((id, i, ids) => ids.indexOf(id) === i)
      .map(id => data.groups.find(group => group.id === id));
    catalog = data;
  }
  return catalog;
}

export async function selectArchive(select) {
  const { published = [], primary = "archive" } = await pairedCatalog().catch(() => ({}));
  const groups = published.filter(group => group.tested);
  const active = document.getElementById("model-source").value;
  select.replaceChildren(...groups.map(group => new Option(`RTX 4090 · ${group.label}`, group.id)),
    new Option("历史归档 · Apple MPS", "archive"));
  select.value = groups.some(group => group.id === active) ? active : active === "uhdll" ? "archive" : primary;
}
