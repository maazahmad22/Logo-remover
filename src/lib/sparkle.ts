import type { MaskRegion } from './watermark-engine';

// Optical coverage in thousandths, measured by median contrast on low-variance
// backgrounds. Rows start at the outside tip of one quadrant. After the
// transition pixels the interior is uniformly translucent.
const rows = [
  [23, 257],
  [22, 72],
  [22, 166],
  [22, 273],
  [21, 75],
  [21, 205],
  [20, 43],
  [20, 186],
  [19, 55],
  [18, 18, 235],
  [18, 141],
  [17, 45, 285],
  [16, 29, 258],
  [16, 226],
  [15, 181],
  [14, 181],
  [12, 29, 226],
  [11, 45, 258],
  [9, 18, 141, 285],
  [8, 55, 235],
  [6, 43, 186],
  [4, 75, 205],
  [1, 72, 166, 273],
  [0, 257],
];

// Measured shape of the real overlay (one quadrant, thousandths of the interior
// opacity), averaged from ~150 static frames of a Gemini export on a flat dark
// background. Rows start at the outside tip; cells after the listed ones are 1000.
const shape = [
  [22, 77, 715],
  [22, 319],
  [22, 603],
  [21, 74, 863],
  [21, 334],
  [21, 670],
  [20, 229, 958],
  [19, 53, 664],
  [19, 289],
  [18, 76, 785],
  [18, 498],
  [17, 240, 952],
  [16, 168, 844],
  [15, 66, 718],
  [15, 603],
  [13, 80, 613, 956],
  [12, 154, 700],
  [10, 54, 224, 824],
  [9, 83, 462, 921],
  [8, 246, 762],
  [6, 196, 624, 946],
  [3, 73, 299, 682, 916],
  [0, 81, 295, 565, 823, 931],
  [0, 673, 930],
];

const edges = rows.map((row) => row[0] + row.length - 1 - row.slice(1).reduce((a, b) => a + b, 0) / 297);

function coverage(x: number, y: number) {
  if (x < 0 || y < 0 || x >= 48 || y >= 48) return 0;
  const row = shape[Math.min(y, 47 - y)];
  const i = Math.min(x, 47 - x) - row[0];
  return i < 0 ? 0 : ((row[i + 1] ?? 1000) / 1000) * 0.297;
}

export function sparkleOpacity(x: number, y: number, w: number, h: number) {
  return opacity(x, y, w, h);
}

function opacity(x: number, y: number, w: number, h: number) {
  const u = ((x + 0.5) * 48) / w - 0.5,
    v = ((y + 0.5) * 48) / h - 0.5;
  const i = Math.floor(u),
    j = Math.floor(v);
  const a = u - i,
    b = v - j;
  return (
    (1 - b) * ((1 - a) * coverage(i, j) + a * coverage(i + 1, j)) +
    b * ((1 - a) * coverage(i, j + 1) + a * coverage(i + 1, j + 1))
  );
}

// Compare matched pairs across all four contours. A single bright edge or
// a light in the scene should not trigger automatic removal.
function confidence(data: Uint8ClampedArray, stride: number, x: number, y: number, size: number, scale = 1) {
  let total = 0;
  for (const dx of [-1, 1])
    for (const dy of [-1, 1]) {
      let sum = 0;
      for (let i = 2; i < 23; i += 2) {
        const edge = edges[i];
        const read = (offset: number) => {
          const px = Math.floor(x + (size * (24 + dx * (24 - edge + offset))) / 48);
          const py = Math.floor(y + (size * (24 + dy * (23.5 - i + offset))) / 48);
          const p = (py * stride + px) * 4;
          return (data[p] + 2 * data[p + 1] + data[p + 2]) / 4;
        };
        const outside = read(0.75);
        const contrast = (read(-0.75) - outside) / Math.max(55, 255 - outside);
        sum += Math.max(0, 1 - Math.abs(contrast - 0.297 * scale) / 0.19);
      }
      if (sum < 4) return 0;
      total += sum;
    }
  return total / 44;
}

// `scales` are overlay-strength multipliers relative to the measured 29.7% profile
// (1 = 29.7%, 1.7 = about 50%, 2.5 = about 75%). The best scale is returned with the match.
export function locateSparkle(data: Uint8ClampedArray, w: number, h: number, sizes: number[], scales: number[] = [1]) {
  let best = 0.66;
  let match: { x: number; y: number; size: number; scale: number } | null = null;
  for (const scale of scales)
  for (const size of sizes) {
    if (size < 24) continue;
    for (let y = 1; y < h - size; y++)
      for (let x = 1; x < w - size; x++) {
        const mid = ((y + (size >> 1)) * w + x + (size >> 1)) * 4;
        if (data[mid + 1] < 39) continue;
        const score = confidence(data, w, x, y, size, scale);
        if (score > best) {
          best = score;
          match = { x, y, size, scale };
        }
      }
  }
  return match;
}

export function detectSparkle(video: HTMLVideoElement): { region: MaskRegion; scale: number } | null {
  const w = video.videoWidth,
    h = video.videoHeight;
  const canvas = document.createElement('canvas');
  canvas.width = Math.min(420, Math.ceil(w * 0.33));
  canvas.height = Math.min(420, Math.ceil(h * 0.25));
  const ctx = canvas.getContext('2d');
  if (!ctx || !w || !h) return null;
  const ox = w - canvas.width,
    oy = h - canvas.height;
  ctx.drawImage(video, -ox, -oy);
  const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const match = locateSparkle(data, width, height, [
    ...new Set([48, Math.round(Math.min(w, h) / 15), 64, 96]),
  ], [1, 1.7, 2.5]);
  if (!match) return null;
  return {
    scale: match.scale,
    region: {
      xPct: (100 * (ox + match.x)) / w,
      yPct: (100 * (oy + match.y)) / h,
      widthPct: (100 * match.size) / w,
      heightPct: (100 * match.size) / h,
    },
  };
}

// The overlay opacity is not constant in every export (it was ~75% at the start of
// one clip and ~50% by the end), so measure it on each frame: compare matched pixels
// just inside and just outside the contour and take the median. Returns a multiplier
// relative to the 29.7% reference profile; 1 when there is not enough evidence.
let lastScale = 1;

export function estimateSparkleScale(data: Uint8ClampedArray, stride: number, x0: number, y0: number, w: number, h: number) {
  const height = data.length / (4 * stride);
  const samples: [number, number][] = [];
  for (const dx of [-1, 1])
    for (const dy of [-1, 1])
      for (let i = 2; i < 23; i++) {
        const at = (offset: number) => {
          const px = Math.floor(x0 + (w * (24 + dx * (24 - edges[i] + offset))) / 48);
          const py = Math.floor(y0 + (h * (24 + dy * (23.5 - i + offset))) / 48);
          if (px < 0 || py < 0 || px >= stride || py >= height) return -1;
          const p = (py * stride + px) * 4;
          return (data[p] + 2 * data[p + 1] + data[p + 2]) / 4;
        };
        const inside = at(-1.5),
          outside = at(1.5);
        if (inside < 0 || outside < 0 || outside > 247) continue;
        // Weight by the available headroom: contrast on a near-white background is tiny and noisy.
        samples.push([(inside - outside) / (255 - outside), 255 - outside]);
      }
  const total = samples.reduce((t, s) => t + s[1], 0);
  // Not enough evidence (e.g. a white scene): keep the last good estimate.
  if (samples.length < 12 || total < 600) return lastScale;
  samples.sort((a, b) => a[0] - b[0]);
  let acc = 0,
    median = samples[0][0];
  for (const [ratio, weight] of samples) {
    acc += weight;
    if (acc >= total / 2) {
      median = ratio;
      break;
    }
  }
  return (lastScale = Math.min(3.2, Math.max(0.5, (median / 0.297) * 1.01)));
}

export function restoreSparkle(
  data: Uint8ClampedArray,
  stride: number,
  x0: number,
  y0: number,
  w: number,
  h: number,
  strength: number,
) {
  // Keep the geometry fixed through scene cuts. Avoid per-frame detection flicker.
  const result = new Uint8ClampedArray(data);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const alpha = opacity(x, y, w, h) * strength;
      if (!alpha) continue;
      const p = ((y + y0) * stride + x + x0) * 4;
      for (let c = 0; c < 3; c++) result[p + c] = (data[p + c] - 255 * alpha) / (1 - alpha);
    }
  // Compression ringing is strongest along the contour. Smooth small residuals
  // there while rejecting neighbours across real moving edges.
  const height = data.length / (4 * stride);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const p = ((y + y0) * stride + x + x0) * 4;
      const a = opacity(x, y, w, h);
      const nearEdge =
        opacity(x + (x < w / 2 ? 2 : -2), y + (y < h / 2 ? 2 : -2), w, h) > 0 &&
        opacity(x + (x < w / 2 ? -2 : 2), y + (y < h / 2 ? -2 : 2), w, h) < 0.29;
      if (!nearEdge && !a) continue;
      let r = 0,
        g = 0,
        b = 0,
        weight = 0;
      const radius = nearEdge ? 2 : 1;
      for (let j = -radius; j <= radius; j++)
        for (let i = -radius; i <= radius; i++) {
          if (x + x0 + i < 0 || x + x0 + i >= stride || y + y0 + j < 0 || y + y0 + j >= height) continue;
          const q = p + 4 * (j * stride + i);
          const diff =
            (result[q] + 2 * result[q + 1] + result[q + 2] - result[p] - 2 * result[p + 1] - result[p + 2]) /
            4;
          const k = 1 / (1 + (i * i + j * j) * 0.4 + Math.pow(diff / (nearEdge ? 12 : 6), 4));
          weight += k;
          r += k * result[q];
          g += k * result[q + 1];
          b += k * result[q + 2];
        }
      data[p] = r / weight;
      data[p + 1] = g / weight;
      data[p + 2] = b / weight;
    }
  // Compression blurs the contour by a pixel or two, leaving a thin coloured outline.
  // Re-fill that band from clean pixels on both sides. Sources across a strong real
  // edge get almost no weight, so genuine detail crossing the logo is kept.
  const M = 5;
  const bw = w + 2 * M;
  const bh = h + 2 * M;
  const frac = (x: number, y: number) => {
    const a = opacity(x, y, w, h);
    return a > 0.004 && a < 0.292;
  };
  const band = new Uint8Array(bw * bh);
  for (let y = -M; y < h + M; y++)
    for (let x = -M; x < w + M; x++) {
      let hit = 0;
      for (let j = -2; j <= 2 && !hit; j++)
        for (let i = -2; i <= 2; i++)
          if (frac(x + i, y + j)) {
            hit = 1;
            break;
          }
      band[(y + M) * bw + x + M] = hit;
    }
  const snap = new Uint8ClampedArray(bw * bh * 3);
  for (let y = -M; y < h + M; y++)
    for (let x = -M; x < w + M; x++) {
      const px = x + x0, py = y + y0;
      if (px < 0 || py < 0 || px >= stride || py >= height) continue;
      const q = (py * stride + px) * 4, d = ((y + M) * bw + x + M) * 3;
      snap[d] = data[q];
      snap[d + 1] = data[q + 1];
      snap[d + 2] = data[q + 2];
    }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (!band[(y + M) * bw + x + M]) continue;
      const c = ((y + M) * bw + x + M) * 3;
      let r = 0, g = 0, b = 0, weight = 0;
      for (let j = -4; j <= 4; j++)
        for (let i = -4; i <= 4; i++) {
          const sx = x + i, sy = y + j;
          if (sx < -M || sy < -M || sx >= w + M || sy >= h + M) continue;
          if (band[(sy + M) * bw + sx + M]) continue;
          if (sx + x0 < 0 || sy + y0 < 0 || sx + x0 >= stride || sy + y0 >= height) continue;
          const q = ((sy + M) * bw + sx + M) * 3;
          const diff = (Math.abs(snap[q] - snap[c]) + Math.abs(snap[q + 1] - snap[c + 1]) + Math.abs(snap[q + 2] - snap[c + 2])) / 3;
          const k = Math.exp(-(i * i + j * j) / 8) / (1 + Math.pow(diff / 24, 4));
          weight += k;
          r += k * snap[q];
          g += k * snap[q + 1];
          b += k * snap[q + 2];
        }
      if (weight < 1e-6) continue;
      const p = ((y + y0) * stride + x + x0) * 4;
      data[p] = r / weight;
      data[p + 1] = g / weight;
      data[p + 2] = b / weight;
    }
  squareCorrection(data, stride, height, x0, y0, w, h);
}

// Last line of defence: if any tint or outline survives, make it a soft square, not a
// star. Blend the box with a blurred copy of itself (the blur reads the clean pixels
// around the box too), using a square weight that fades to zero at the box edge.
function squareCorrection(data: Uint8ClampedArray, stride: number, height: number, x0: number, y0: number, w: number, h: number) {
  const R = Number(process.env.SQ_R ?? 4), beta = Number(process.env.SQ_B ?? 0.8), fade = 4;
  if (beta <= 0) return;
  const m = R + 1, bw = w + 2 * m, bh = h + 2 * m;
  const px = (x: number, y: number) => {
    const cx = Math.min(stride - 1, Math.max(0, x + x0)), cy = Math.min(height - 1, Math.max(0, y + y0));
    return (cy * stride + cx) * 4;
  };
  for (let c = 0; c < 3; c++) {
    const src = new Float32Array(bw * bh), tmp = new Float32Array(bw * bh);
    for (let y = -m; y < h + m; y++) for (let x = -m; x < w + m; x++) src[(y + m) * bw + x + m] = data[px(x, y) + c];
    for (let y = 0; y < bh; y++)
      for (let x = R; x < bw - R; x++) {
        let sum = 0;
        for (let k = -R; k <= R; k++) sum += src[y * bw + x + k];
        tmp[y * bw + x] = sum / (2 * R + 1);
      }
    const low = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let sum = 0;
        for (let k = -R; k <= R; k++) sum += tmp[(y + m + k) * bw + x + m];
        low[y * w + x] = sum / (2 * R + 1);
      }
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const d = Math.min(x + 1, w - x, y + 1, h - y) / fade;
        const wt = beta * (d >= 1 ? 1 : d * d * (3 - 2 * d));
        const o = px(x, y) + c;
        data[o] = data[o] * (1 - wt) + low[y * w + x] * wt;
      }
  }
}
