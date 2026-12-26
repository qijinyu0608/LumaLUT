const $ = id => document.getElementById(id);
const featureLabels = ["R 均值", "G 均值", "B 均值", "亮度均值", "亮度标准差", "暗调隶属度", "中调隶属度", "亮调隶属度"];
let displayedGrade, displayedRefine;

export function renderInspection(item, grade, weights, refine) {
  if (!$("inspection").open) {
    displayedGrade = undefined;
    return;
  }
  if (displayedGrade === grade && displayedRefine === refine) return;
  displayedGrade = grade;
  displayedRefine = refine;
  $("inspection-empty").hidden = Boolean(item);
  $("inspection-content").hidden = !item;
  if (!item) return;

  const spatial = Boolean(grade.shadowWeights);
  const mode = grade.guide ? "可学习引导" : spatial ? "固定引导" : weights.model?.shadow ? "仅常规表" : "全局 LUT";
  $("inspection-context").textContent = `${item.name} · ${weights.name} · ${mode} · ${grade.size}³ LUT · 降噪${refine ? "开" : "关"}`;
  $("inspection-context").title = weights.reference.sha256 || weights.reference.id;
  $("inspection-mix-origin").textContent = weights.model ? "MLP 根据 8 项统计量预测系数" : "内置规则根据亮度均值插值";
  const title = grade.guide ? "暗部表融合权重" : "局部亮度图";
  $("inspection-map-title").textContent = title;
  $("inspection-map-max").textContent = grade.guide ? "1" : "255";
  $("inspection-map-use").textContent = grade.guide
    ? `网络预测范围 ${Math.min(...grade.guide).toFixed(3)} – ${Math.max(...grade.guide).toFixed(3)}`
    : spatial ? "按亮度计算双表融合比例" : refine ? "用于暗部降噪" : "仅供查看，未参与查表";

  const { features } = item.analysis;
  const map = Uint8ClampedArray.from(grade.guide ?? grade.map, y => y * 255);
  const canvas = $("inspection-map");
  const ctx = canvas.getContext("2d");
  const grid = ctx.createImageData(canvas.width, canvas.height);
  for (const [i, value] of map.entries()) {
    grid.data.set([value, value, value, 255], 4 * i);
  }
  ctx.putImageData(grid, 0, 0);
  canvas.setAttribute("aria-label", `16 × 16 ${title}，${$("inspection-map-use").textContent}`);

  const entries = features.map((value, index) => {
    const row = document.createElement("div");
    const term = document.createElement("dt"), number = document.createElement("dd");
    term.textContent = featureLabels[index];
    if (index >= 5) term.title = "各缩略图像素对此色调的平均隶属度";
    number.textContent = value.toFixed(4);
    number.title = String(value);
    row.append(term, number);
    return row;
  });
  $("inspection-features").replaceChildren(...entries);

  $("inspection-shadow").hidden = !spatial;
  const rows = grade.normalWeights.map((normal, index) => {
    const row = document.createElement("tr"), basis = document.createElement("th");
    basis.scope = "row";
    basis.textContent = `LUT ${index + 1}`;
    row.append(basis);
    for (const value of spatial ? [normal, grade.shadowWeights[index]] : [normal]) {
      const cell = row.insertCell();
      cell.textContent = value > 0 && value < .0001 ? value.toExponential(2) : value.toFixed(4);
      cell.title = String(value);
      cell.style.setProperty("--coefficient", `${value * 100}%`);
    }
    return row;
  });
  $("inspection-mix").tBodies[0].replaceChildren(...rows);
}
