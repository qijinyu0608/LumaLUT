const SIDE = 64;
const MAP = 16;
const LUMA = [0.2126, 0.7152, 0.0722];
const clamp = (x, low = 0, high = 1) => Math.max(low, Math.min(high, x));
const mix = (a, b, t) => a + (b - a) * t;
const luminance = (r, g, b) => LUMA[0] * r + LUMA[1] * g + LUMA[2] * b;

function readFrame(image) {
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const frame = ctx.getImageData(0, 0, image.width, image.height);
  canvas.width = 1;
  return frame;
}

// Match model.py's antialiased bilinear resize with align_corners=False.
function filters(source, target) {
  const scale = source / target, radius = Math.max(1, scale);
  return Array.from({ length: target }, (_, i) => {
    const center = (i + .5) * scale - .5;
    const start = Math.max(0, Math.floor(center - radius) + 1);
    const end = Math.min(source, Math.ceil(center + radius));
    const weights = new Float32Array(end - start);
    let sum = 0;
    for (let j = start; j < end; j++) {
      weights[j - start] = 1 - Math.abs(j - center) / radius;
      sum += weights[j - start];
    }
    for (let j = 0; j < weights.length; j++) weights[j] /= sum;
    return { start, weights };
  });
}

function resize(frame, width, height) {
  const horizontal = filters(frame.width, width), vertical = filters(frame.height, height);
  const stride = 4 * width;
  const rows = new Float32Array(stride * frame.height);
  const data = new Float32Array(stride * height);
  const src = frame.data;
  for (let y = 0; y < frame.height; y++) {
    for (let x = 0; x < width; x++) {
      const { start, weights } = horizontal[x];
      let p = 4 * (y * frame.width + start);
      let r = 0, g = 0, b = 0, a = 0;
      for (let k = 0; k < weights.length; k++, p += 4) {
        const w = weights[k];
        r += src[p] * w; g += src[p + 1] * w; b += src[p + 2] * w; a += src[p + 3] * w;
      }
      const i = y * stride + 4 * x;
      rows[i] = r / 255; rows[i + 1] = g / 255; rows[i + 2] = b / 255; rows[i + 3] = a / 255;
    }
  }
  for (let y = 0; y < height; y++) {
    const { start, weights } = vertical[y];
    for (let k = 0; k < weights.length; k++) {
      const p = (start + k) * stride, w = weights[k];
      for (let j = 0; j < stride; j++) data[y * stride + j] += rows[p + j] * w;
    }
  }
  return { data, width, height };
}

export function analyze(image) {
  const thumb = resize(readFrame(image), SIDE, SIDE).data;
  const pixels = Uint8ClampedArray.from(thumb, x => x * 255);
  const base = reducedBase({ data: pixels, width: SIDE, height: SIDE });
  const features = Array(8).fill(0);
  const map = new Float32Array(MAP * MAP);
  const ratio = SIDE / MAP;
  for (let i = 0; i < SIDE * SIDE; i++) {
    const r = thumb[4 * i], g = thumb[4 * i + 1], b = thumb[4 * i + 2];
    const y = luminance(r, g, b);
    const dark = clamp(1 - y / .35), bright = clamp((y - .35) / .65);
    const values = [r, g, b, y, y * y, dark, 1 - dark - bright, bright];
    for (let f = 0; f < features.length; f++) features[f] += values[f];
    map[Math.floor(i / SIDE / ratio) * MAP + Math.floor((i % SIDE) / ratio)] += y / ratio ** 2;
  }
  for (let f = 0; f < features.length; f++) features[f] /= SIDE * SIDE;
  features[4] = Math.sqrt(Math.max(0, features[4] - features[3] ** 2));
  return { pixels, features, map, base, thumb };
}

function guideWeights(thumb, layers) {
  const area = MAP * MAP, ratio = SIDE / MAP;
  let input = new Float32Array(3 * area);
  for (let y = 0; y < SIDE; y++) {
    for (let x = 0; x < SIDE; x++) {
      const p = Math.floor(y / ratio) * MAP + Math.floor(x / ratio);
      for (let c = 0; c < 3; c++) input[c * area + p] += thumb[4 * (y * SIDE + x) + c] / ratio ** 2;
    }
  }
  // PyTorch exports each 3×3 filter in output, input, row, column order.
  for (const { weight, bias } of layers.slice(0, 2)) {
    const output = new Float32Array(bias.length * area);
    for (let o = 0; o < bias.length; o++) {
      for (let p = 0; p < area; p++) {
        let sum = bias[o], k = o * (input.length / area) * 9;
        for (let offset = 0; offset < input.length; offset += area) {
          for (let dy = -1; dy <= 1; dy++) {
            const row = p + dy * MAP;
            for (let dx = -1; dx <= 1; dx++, k++) {
              if (row >= 0 && row < area && p % MAP + dx >= 0 && p % MAP + dx < MAP) {
                sum += input[offset + row + dx] * weight[k];
              }
            }
          }
        }
        output[o * area + p] = sum >= 0 ? sum : .1 * sum;
      }
    }
    input = output;
  }
  const { weight, bias } = layers[2];
  return Float32Array.from({ length: area }, (_, p) => {
    const logit = weight.reduce((sum, w, c) => sum + w * input[c * area + p], bias[0]);
    return 1 / (1 + Math.exp(-logit));
  });
}

function basisTable(size, lift) {
  const data = new Float32Array(3 * size ** 3);
  let i = 0;
  for (let b = 0; b < size; b++) {
    for (let g = 0; g < size; g++) {
      for (let r = 0; r < size; r++) {
        const rgb = [r, g, b].map(x => x / (size - 1));
        const y = luminance(...rgb);
        const gain = (1 + lift) / (1 + lift * y);
        for (const value of rgb) {
          const target = value * gain;
          data[i++] = target > 1 ? 1 : target;
        }
      }
    }
  }
  return data;
}

const defaultSize = 33;
const defaultBasis = [0, .9, 2.3, 4.6].map(lift => basisTable(defaultSize, lift));

function dense(input, layer) {
  return layer.bias.map((bias, row) => input.reduce((sum, value, col) => sum + value * layer.weight[row * input.length + col], bias));
}
function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sum);
}
function linearWeights(level, count) {
  return Array.from({length: count}, (_, i) => Math.max(0, 1 - Math.abs(i - clamp(level, 0, count - 1))));
}
function fuse(basis, weights) {
  const fused = new Float32Array(basis[0].length);
  weights.forEach((w, i) => {
    if (w === 0) return;
    for (let j = 0; j < fused.length; j++) fused[j] += w * basis[i][j];
  });
  return fused;
}

function reducedBase(source) {
  return resize(source, Math.max(1, Math.floor(source.width / 4)), Math.max(1, Math.floor(source.height / 4)));
}
export function makeGrade(analysis, method, model) {
  const size = model?.size ?? defaultSize;
  const basis = model?.basis ?? defaultBasis;
  let normal, shadow;
  if (model) {
    const hidden = dense(analysis.features, model.encoder).map(x => Math.max(0, x));
    normal = softmax(dense(hidden, model.normal));
    shadow = model.shadow ? softmax(dense(hidden, model.shadow)) : normal;
  } else {
    const level = clamp((.40 - analysis.features[3]) / .38) * (basis.length - 1);
    normal = linearWeights(level, basis.length);
    shadow = linearWeights(level + .75, basis.length);
  }
  const spatial = method !== "global" && (!model || model.shadow);
  return {
    size, normal: fuse(basis, normal), shadow: spatial ? fuse(basis, shadow) : null,
    guide: spatial && model?.guide ? guideWeights(analysis.thumb, model.guide) : null,
    map: analysis.map, normalWeights: normal, shadowWeights: spatial ? shadow : null
  };
}

export function validateModel(model) {
  const size = model?.size;
  const basisCount = model?.basis?.length;
  const hidden = model?.encoder?.bias?.length;
  const finiteArray = (array, length, max) =>
    Array.isArray(array) && array.length === length && array.every(v => Number.isFinite(v) && Math.abs(v) <= max);
  const layer = (value, input, output) => finiteArray(value?.weight, input * output, 1e4) && finiteArray(value?.bias, output, 1e4);
  const validGuide = model?.format === "lumalut-v2" && model.shadow &&
    Array.isArray(model.guide) && model.guide.length === 3 && layer(model.guide[0], 27, 16) &&
    layer(model.guide[1], 144, 16) && layer(model.guide[2], 16, 1);
  if (!(validGuide || (model?.format === "lumalut-v1" && !model.guide)) || !Number.isInteger(size) || size < 2 || size > 33 ||
      !Array.isArray(model.basis) || basisCount < 2 || basisCount > 6 || !model.basis.every(x => finiteArray(x, size ** 3 * 3, 10)) ||
      !Number.isInteger(hidden) || hidden < 1 || hidden > 128 || !layer(model.encoder, 8, hidden) ||
      !layer(model.normal, hidden, basisCount) || (model.shadow && !layer(model.shadow, hidden, basisCount))) {
    throw new Error("权重文件格式有误，请使用 LumaLUT 导出的 JSON。");
  }
  return model;
}

const vertex = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0, 1);
  uv = vec2(p.x, 1.0 - p.y);
}`;
const fragment = `#version 300 es
precision highp float;
precision highp sampler2D;
precision highp sampler3D;
in vec2 uv;
out vec4 color;
uniform sampler2D sourceImage;
uniform sampler3D normalLut;
uniform sampler3D shadowLut;
uniform sampler2D localLuma;
uniform sampler2D detailBase;
uniform float lutSize;
uniform float strength;
uniform float divider;
uniform bool spatial;
uniform bool guided;
uniform bool refine;
uniform vec4 crop;
vec4 shade(vec2 pos) {
  vec4 original = texture(sourceImage, pos);
  if (uv.x < divider || strength <= 0.0) {
    return original;
  }
  vec3 rgb = original.rgb;
  float weight = 0.0;
  if (spatial || refine) {
    vec2 local = texture(localLuma, pos).rg;
    float darkness = 1.0 - smoothstep(0.045, 0.42, local.r);
    weight = guided ? local.g : darkness;
    if (refine && original.a == 1.0) {
      vec4 base = texture(detailBase, pos);
      vec3 d = abs(rgb - base.rgb);
      float amount = 0.88 * darkness * (1.0 - smoothstep(0.012, 0.09, max(d.r, max(d.g, d.b))));
      if (base.a == 1.0) rgb = mix(rgb, base.rgb, amount);
    }
  }
  vec3 index = (rgb * (lutSize - 1.0) + 0.5) / lutSize;
  vec3 enhanced = texture(normalLut, index).rgb;
  if (spatial) {
    enhanced = mix(enhanced, texture(shadowLut, index).rgb, weight);
  }
  return vec4(mix(original.rgb, clamp(enhanced, 0.0, 1.0), strength), original.a);
}
void main() {
  vec2 pos = crop.xy + uv * crop.zw;
  vec2 pixel = fwidth(pos);
  vec2 footprint = pixel * vec2(textureSize(sourceImage, 0));
  // Average after grading so a fitted preview keeps small highlights and suppresses aliasing.
  if (max(footprint.x, footprint.y) > 1.5) {
    vec2 d = pixel * 0.25;
    color = 0.25 * (shade(pos + d) + shade(pos - d) + shade(pos + vec2(d.x, -d.y)) + shade(pos + vec2(-d.x, d.y)));
  } else {
    color = shade(pos);
  }
}`;

// Build the antialiased detail base once per image, without a full-size CPU readback.
const baseFragment = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D sourceImage;
out vec4 color;
void main() {
  ivec2 size = textureSize(sourceImage, 0);
  vec2 scale = vec2(size) / vec2(max(size / 4, ivec2(1)));
  vec2 center = gl_FragCoord.xy * scale - 0.5;
  ivec2 begin = max(ivec2(floor(center - scale)) + 1, ivec2(0));
  ivec2 end = min(ivec2(ceil(center + scale)), size);
  vec4 sum = vec4(0.0);
  float total = 0.0;
  for (int y = begin.y; y < end.y; ++y) {
    for (int x = begin.x; x < end.x; ++x) {
      vec2 w = 1.0 - abs(vec2(x, y) - center) / scale;
      vec4 pixel = texelFetch(sourceImage, ivec2(x, y), 0);
      // Accumulate transparency so fully opaque regions stay exact after normalization.
      sum += vec4(pixel.rgb, 1.0 - pixel.a) * (w.x * w.y);
      total += w.x * w.y;
    }
  }
  color = sum / total;
  color.a = 1.0 - color.a;
}`;

function createProgram(gl, fragment) {
  const program = gl.createProgram();
  for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  return program;
}

function gpuRenderer(canvas, gl) {
  const program = createProgram(gl, fragment);
  const baseProgram = gl.getExtension("EXT_color_buffer_float") && createProgram(gl, baseFragment);
  gl.useProgram(program);
  const locations = Object.fromEntries(["lutSize", "strength", "divider", "spatial", "guided", "refine", "crop"].map(key =>
    [key, gl.getUniformLocation(program, key)]));
  const textures = ["sourceImage", "normalLut", "shadowLut", "localLuma", "detailBase"].map((name, i) => {
    const target = i === 1 || i === 2 ? gl.TEXTURE_3D : gl.TEXTURE_2D;
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.bindTexture(target, tex);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (target === gl.TEXTURE_3D) gl.texParameteri(target, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    else gl.texImage2D(target, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.uniform1i(gl.getUniformLocation(program, name), i);
    return tex;
  });
  const upload = (table, i, size) => {
    const rgba = new Float32Array(4 * size ** 3);
    for (let j = 0; j < size ** 3; j++) {
      rgba[4 * j] = table[3 * j];
      rgba[4 * j + 1] = table[3 * j + 1];
      rgba[4 * j + 2] = table[3 * j + 2];
      rgba[4 * j + 3] = 1;
    }
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA16F, size, size, size, 0, gl.RGBA, gl.FLOAT, rgba);
  };
  const viewport = Array.from(gl.getParameter(gl.MAX_VIEWPORT_DIMS));
  const maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  let image, baseReady = false;
  return {
    mode: "WebGL 2",
    maxWidth: Math.min(maxSize, viewport[0]),
    maxHeight: Math.min(maxSize, viewport[1]),
    source(next) {
      gl.activeTexture(gl.TEXTURE0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, next);
      if (gl.getError() !== gl.NO_ERROR) throw new Error("显卡无法载入这张图像。");
      image = next;
      baseReady = false;
    },
    grade(grade) {
      upload(grade.normal, 1, grade.size);
      upload(grade.shadow ?? grade.normal, 2, grade.size);
      gl.activeTexture(gl.TEXTURE3);
      const local = new Float32Array(2 * MAP * MAP);
      for (let i = 0; i < grade.map.length; i++) {
        local[2 * i] = grade.map[i];
        local[2 * i + 1] = grade.guide?.[i] ?? 0;
      }
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, MAP, MAP, 0, gl.RG, gl.FLOAT, local);
      gl.uniform1i(locations.guided, Boolean(grade.guide));
      gl.uniform1f(locations.lutSize, grade.size);
      gl.uniform1i(locations.spatial, Boolean(grade.shadow));
    },
    render({ strength, divider, crop, refine = false }) {
      const useDetail = refine && strength > 0 && divider < 1;
      if (useDetail && !baseReady) {
        gl.activeTexture(gl.TEXTURE4);
        if (baseProgram) {
          const w = Math.max(1, Math.floor(image.width / 4)), h = Math.max(1, Math.floor(image.height / 4));
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.FLOAT, null);
          const target = gl.createFramebuffer();
          gl.bindFramebuffer(gl.FRAMEBUFFER, target);
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, textures[4], 0);
          if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) {
            gl.useProgram(baseProgram);
            gl.viewport(0, 0, w, h);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            gl.useProgram(program);
            baseReady = true;
          }
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.deleteFramebuffer(target);
        }
        if (!baseReady) {
          const base = reducedBase(readFrame(image));
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, base.width, base.height, 0, gl.RGBA, gl.FLOAT, base.data);
          baseReady = true;
        }
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform1f(locations.strength, strength);
      gl.uniform1f(locations.divider, divider);
      gl.uniform1i(locations.refine, useDetail);
      gl.uniform4fv(locations.crop, crop);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    clear() {
      image = null;
      for (const unit of [gl.TEXTURE0, gl.TEXTURE4]) {
        gl.activeTexture(unit);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      }
    },
    dispose() {
      textures.forEach(texture => gl.deleteTexture(texture));
      gl.deleteProgram(program);
      if (baseProgram) gl.deleteProgram(baseProgram);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    }
  };
}

function sampleMap(map, u, v) {
  const x = clamp(u * MAP - .5, 0, MAP - 1), y = clamp(v * MAP - .5, 0, MAP - 1);
  const x0 = Math.floor(x), x1 = Math.min(x0 + 1, MAP - 1);
  const y0 = Math.floor(y), y1 = Math.min(y0 + 1, MAP - 1);
  const top = mix(map[y0 * MAP + x0], map[y0 * MAP + x1], x - x0);
  const bottom = mix(map[y1 * MAP + x0], map[y1 * MAP + x1], x - x0);
  return mix(top, bottom, y - y0);
}
function smoothstep(low, high, x) {
  const t = clamp((x - low) / (high - low));
  return t * t * (3 - 2 * t);
}

function sampleBase(base, u, v, rgba) {
  const { data, width, height } = base;
  const x = clamp(u * width - .5, 0, width - 1), y = clamp(v * height - .5, 0, height - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const i = 4 * (y0 * width + x0);
  const dx = x0 + 1 < width ? 4 : 0, dy = y0 + 1 < height ? 4 * width : 0;
  for (let c = 0; c < 4; c++) {
    const j = i + c;
    const top = mix(data[j], data[j + dx], x - x0);
    const bottom = mix(data[j + dy], data[j + dy + dx], x - x0);
    rgba[c] = 255 * mix(top, bottom, y - y0);
  }
}

function transform(pixels, width, height, grade, strength, base = null) {
  if (strength <= 0) return;
  const { size, normal, shadow, map } = grade;
  const n = size - 1, row = 3 * size, slice = row * size, scale = n / 255;
  const smooth = new Float32Array(4);
  let i = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i += 4) {
      if (!pixels[i + 3]) continue;
      let r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
      const u = (x + .5) / width, v = (y + .5) / height;
      const darkness = shadow || base ? 1 - smoothstep(.045, .42, sampleMap(map, u, v)) : 0;
      const weight = grade.guide ? sampleMap(grade.guide, u, v) : darkness;
      if (base) sampleBase(base, u, v, smooth);
      if (base && pixels[i + 3] === 255 && smooth[3] >= 254.999) {
        const amplitude = Math.max(Math.abs(r - smooth[0]), Math.abs(g - smooth[1]), Math.abs(b - smooth[2]));
        const amount = .88 * darkness * (1 - smoothstep(.012, .09, amplitude / 255));
        r = mix(r, smooth[0], amount);
        g = mix(g, smooth[1], amount);
        b = mix(b, smooth[2], amount);
      }
      r *= scale; g *= scale; b *= scale;
      const r0 = Math.floor(r), g0 = Math.floor(g), b0 = Math.floor(b);
      const dx = r0 < n ? 3 : 0, dy = g0 < n ? row : 0, dz = b0 < n ? slice : 0;
      const rx = r - r0, gy = g - g0, bz = b - b0;
      const index = 3 * r0 + row * g0 + slice * b0;
      for (let c = 0; c < 3; c++) {
        const j = index + c;
        let value = trilinear(normal, j, dx, dy, dz, rx, gy, bz);
        if (shadow) value = mix(value, trilinear(shadow, j, dx, dy, dz, rx, gy, bz), weight);
        pixels[i + c] = mix(pixels[i + c], clamp(value) * 255, strength);
      }
    }
  }
}
function trilinear(t, i, dx, dy, dz, x, y, z) {
  const front = mix(mix(t[i], t[i+dx], x), mix(t[i+dy], t[i+dy+dx], x), y);
  const k = i + dz;
  const back = mix(mix(t[k], t[k+dx], x), mix(t[k+dy], t[k+dy+dx], x), y);
  return mix(front, back, z);
}

function cpuRenderer(canvas, exportMode) {
  const ctx = canvas.getContext("2d");
  const graded = document.createElement("canvas");
  const work = graded.getContext("2d", { willReadFrequently: true });
  let image, grade, base, lastStrength = -1, lastRefined = false, lastFactor = 0;
  return {
    mode: "CPU 兼容",
    maxWidth: 8192, maxHeight: 8192,
    source(next) { image = next; base = null; lastStrength = -1; },
    grade(next) { grade = next; lastStrength = -1; },
    render({ strength, divider, crop, refine = false, native = false }) {
      const refined = refine;
      const factor = exportMode || native ? 1 : Math.min(1, 1400 / Math.max(image.width, image.height));
      if (divider < 1 && strength > 0 && (strength !== lastStrength || refined !== lastRefined || factor !== lastFactor)) {
        graded.width = Math.max(1, Math.round(image.width * factor));
        graded.height = Math.max(1, Math.round(image.height * factor));
        if (factor < .5) work.imageSmoothingQuality = "high";
        work.drawImage(image, 0, 0, graded.width, graded.height);
        const frame = work.getImageData(0, 0, graded.width, graded.height);
        if (refined && !base) base = reducedBase(factor === 1 ? frame : readFrame(image));
        transform(frame.data, graded.width, graded.height, grade, strength, refined ? base : null);
        work.putImageData(frame, 0, 0);
        lastStrength = strength;
        lastRefined = refined;
        lastFactor = factor;
      }
      const draw = source => ctx.drawImage(source, crop[0] * source.width, crop[1] * source.height,
        crop[2] * source.width, crop[3] * source.height, 0, 0, canvas.width, canvas.height);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (divider >= 1 || strength === 0) draw(image);
      else {
        draw(graded);
        if (divider > 0) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, canvas.width * divider, canvas.height);
          ctx.clip();
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          draw(image);
          ctx.restore();
        }
      }
    },
    clear() { image = base = null; graded.width = graded.height = 1; },
    dispose() { image = base = null; graded.width = graded.height = 1; }
  };
}

export function renderer(canvas, exportMode = false, forceCPU = false) {
  const webgl = !forceCPU && canvas.getContext("webgl2", {
    alpha: true, premultipliedAlpha: false, antialias: false, depth: false, stencil: false
  });
  return webgl ? gpuRenderer(canvas, webgl) : cpuRenderer(canvas, exportMode);
}

export function showHistogram(canvas, analysis, grade, strength, refine) {
  const ctx = canvas.getContext("2d"), { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#dce4ef";
  ctx.beginPath();
  for (let i = 1; i < 4; i++) {
    ctx.moveTo(width * i / 4, 0);
    ctx.lineTo(width * i / 4, height);
    ctx.moveTo(0, height * i / 4);
    ctx.lineTo(width, height * i / 4);
  }
  ctx.stroke();
  if (!analysis) return;
  const after = analysis.pixels.slice();
  transform(after, SIDE, SIDE, grade, strength, refine ? analysis.base : null);
  const hist = pixels => {
    const bands = new Uint32Array(48);
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i + 3]) bands[Math.min(47, Math.floor(48 * luminance(pixels[i], pixels[i + 1], pixels[i + 2]) / 255))]++;
    }
    return bands;
  };
  const beforeBands = hist(analysis.pixels), afterBands = hist(after);
  const max = Math.max(1, ...beforeBands, ...afterBands);
  for (const [bands, color, stroke] of [[beforeBands, "#73839844", "#738398"], [afterBands, "#378bff42", "#145fc9"]]) {
    ctx.beginPath();
    ctx.moveTo(0, height);
    bands.forEach((value, i) => ctx.lineTo(i * width / (bands.length - 1), height - Math.sqrt(value / max) * (height - 9)));
    ctx.lineTo(width, height);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}
