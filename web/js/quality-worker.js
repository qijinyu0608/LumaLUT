// Per RGB channel: source, enhanced, reference, their squares, and the two cross products.
const MOMENTS = 8;
const PIXEL_STRIDE = 3 * MOMENTS;
const kernel = Array.from({ length: 11 }, (_, i) => Math.exp(-((i - 5) ** 2) / (2 * 1.5 ** 2)));
const kernelSum = kernel.reduce((a, b) => a + b);
const [w0, w1, w2, w3, w4, w5] = kernel.map(value => value / kernelSum);
const C1 = (0.01 * 255) ** 2;
const C2 = (0.03 * 255) ** 2;

function horizontalBlur(input, output) {
  const step = PIXEL_STRIDE;
  for (let i = 0; i < output.length; i++) {
    output[i] = w0 * (input[i] + input[i + 10 * step])
      + w1 * (input[i + step] + input[i + 9 * step])
      + w2 * (input[i + 2 * step] + input[i + 8 * step])
      + w3 * (input[i + 3 * step] + input[i + 7 * step])
      + w4 * (input[i + 4 * step] + input[i + 6 * step]) + w5 * input[i + 5 * step];
  }
}

function verticalBlur(rows, output) {
  const [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10] = rows;
  for (let i = 0; i < output.length; i++) {
    output[i] = w0 * (r0[i] + r10[i]) + w1 * (r1[i] + r9[i])
      + w2 * (r2[i] + r8[i]) + w3 * (r3[i] + r7[i]) + w4 * (r4[i] + r6[i]) + w5 * r5[i];
  }
}

function windowSSIM(mean, meanSq, cross, referenceMean, referenceVariance) {
  const product = mean * referenceMean;
  const variance = meanSq - mean * mean;
  const covariance = cross - product;
  return ((2 * product + C1) * (2 * covariance + C2))
    / ((mean * mean + referenceMean * referenceMean + C1) * (variance + referenceVariance + C2));
}

function evaluate(source, enhanced, reference) {
  if (![source, enhanced, reference].every(bitmap => bitmap instanceof ImageBitmap && bitmap.width && bitmap.height)) {
    throw new Error("无法读取待评估图像，请重新选择图像。");
  }
  const { width, height } = source;
  if (enhanced.width !== width || reference.width !== width || enhanced.height !== height || reference.height !== height) {
    throw new Error("原图、增强图和参考图的像素尺寸必须一致。");
  }
  const stripeHeight = Math.min(height, 32);
  const canvas = new OffscreenCanvas(width, stripeHeight);
  const context = canvas.getContext("2d", { willReadFrequently: true, colorSpace: "srgb" });
  if (!context) throw new Error("浏览器无法在后台读取图像像素。");
  // Replace prior stripe pixels, including any transparent samples in the incoming image.
  context.globalCompositeOperation = "copy";
  function stripe(bitmap, top, count) {
    context.drawImage(bitmap, 0, top, width, count, 0, 0, width, count);
    return context.getImageData(0, 0, width, count).data;
  }

  const windows = Math.max(0, width - 10) * Math.max(0, height - 10) * 3;
  const windowRowLength = windows ? (width - 10) * PIXEL_STRIDE : 0;
  const raw = windows ? new Uint16Array(width * PIXEL_STRIDE) : null;
  const history = Array.from({ length: 11 }, () => new Float64Array(windowRowLength));
  const blurred = new Float64Array(windowRowLength);
  let absBefore = 0, absAfter = 0, sqBefore = 0, sqAfter = 0, ssimBefore = 0, ssimAfter = 0;
  self.postMessage({ type: "progress", value: 0 });
  for (let top = 0; top < height; top += stripeHeight) {
    const count = Math.min(stripeHeight, height - top);
    const input = stripe(source, top, count), output = stripe(enhanced, top, count), gt = stripe(reference, top, count);
    for (let y = 0; y < count; y++) {
      let rawIndex = 0;
      const end = (y + 1) * width * 4;
      for (let i = y * width * 4; i < end; i += 4) {
        if (input[i + 3] !== 255 || output[i + 3] !== 255 || gt[i + 3] !== 255) {
          const image = input[i + 3] !== 255 ? "原图" : output[i + 3] !== 255 ? "增强图" : "参考图";
          throw new Error(image + "含有透明像素，请使用完全不透明的 RGB 图像进行评估。");
        }
        for (let c = i; c < i + 3; c++) {
          const a = input[c], b = output[c], r = gt[c];
          const da = a - r, db = b - r;
          absBefore += Math.abs(da);
          absAfter += Math.abs(db);
          sqBefore += da * da;
          sqAfter += db * db;
          if (raw) {
            raw[rawIndex++] = a;
            raw[rawIndex++] = b;
            raw[rawIndex++] = r;
            raw[rawIndex++] = a * a;
            raw[rawIndex++] = b * b;
            raw[rawIndex++] = r * r;
            raw[rawIndex++] = a * r;
            raw[rawIndex++] = b * r;
          }
        }
      }
      if (!raw) continue;
      const oldest = history.shift();
      horizontalBlur(raw, oldest);
      history.push(oldest);
      if (top + y < 10) continue;
      verticalBlur(history, blurred);
      for (let i = 0; i < blurred.length; i += MOMENTS) {
        const r = blurred[i + 2], vr = blurred[i + 5] - r * r;
        ssimBefore += windowSSIM(blurred[i], blurred[i + 3], blurred[i + 6], r, vr);
        ssimAfter += windowSSIM(blurred[i + 1], blurred[i + 4], blurred[i + 7], r, vr);
      }
    }
    self.postMessage({ type: "progress", value: (top + count) / height });
  }
  const samples = width * height * 3;
  function metrics(abs, squared, ssim) {
    return {
      psnr: squared === 0 ? Infinity : 10 * Math.log10(samples * 255 ** 2 / squared),
      mae: abs / (samples * 255),
      ssim: windows ? ssim / windows : null
    };
  }
  return { before: metrics(absBefore, sqBefore, ssimBefore), after: metrics(absAfter, sqAfter, ssimAfter) };
}

self.onmessage = ({ data }) => {
  const { source, enhanced, reference } = data;
  try {
    self.postMessage({ type: "result", ...evaluate(source, enhanced, reference) });
  } catch (error) {
    self.postMessage({ type: "error", message: error.message });
  } finally {
    for (const bitmap of [source, enhanced, reference]) {
      if (bitmap instanceof ImageBitmap) bitmap.close();
    }
  }
};
