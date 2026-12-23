/**
 * Dense optical flow for the fill window.
 *
 * Coarse-to-fine Lucas–Kanade with warping (Bouguet-style pyramid, Brox-style
 * incremental warps): at every pyramid level the second image is warped by the
 * current flow, the brightness-constancy residual is measured, and a per-pixel
 * 2x2 normal-equation solve (windowed, Tikhonov-regularised) gives a flow
 * increment. A 3x3 median filter between iterations removes outliers (Sun et al.,
 * "Secrets of optical flow").
 *
 * Pixels inside the mask hole carry no information (they show the watermark in
 * both frames), so they are excluded from the data term and their flow is
 * completed by diffusion from the surrounding valid flow at every level. The
 * result is a flow field that is measured where the background is visible and
 * smoothly interpolated under the mask, which is exactly what motion-compensated
 * propagation needs (Huang et al. 2016, "Temporally Coherent Completion of
 * Dynamic Video").
 *
 * Everything here works on plain typed arrays so it runs in a Worker or Node.
 */

export interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface FlowField {
  w: number;
  h: number;
  /** Horizontal displacement (pixels) from image A to image B at each A pixel. */
  u: Float32Array;
  /** Vertical displacement. */
  v: Float32Array;
}

export interface FlowOptions {
  /** Half-size of the LK window; 3 = 7x7. */
  radius?: number;
  /** Warping iterations per pyramid level. */
  iterations?: number;
  /** Smallest pyramid level side, in pixels. */
  minSize?: number;
  /** Maximum pyramid depth. */
  maxLevels?: number;
  /** Diffusion iterations used to complete the flow under the hole at each level. */
  holeIterations?: number;
}

const DEFAULTS: Required<FlowOptions> = {
  radius: 3,
  iterations: 3,
  minSize: 16,
  maxLevels: 6,
  holeIterations: 40,
};

// ---------------------------------------------------------------------------
// Image helpers
// ---------------------------------------------------------------------------

/** Luma (Rec. 601) of an RGBA buffer as float. */
export function toGray(rgba: Uint8ClampedArray, w: number, h: number): Float32Array {
  const g = new Float32Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    g[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
  }
  return g;
}

/** 2x2 box downsample (odd edges clamp). */
export function downsampleGray(src: Float32Array, w: number, h: number): { g: Float32Array; w: number; h: number } {
  const dw = Math.max(1, w >> 1);
  const dh = Math.max(1, h >> 1);
  const g = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const y0 = Math.min(h - 1, 2 * y);
    const y1 = Math.min(h - 1, 2 * y + 1);
    for (let x = 0; x < dw; x++) {
      const x0 = Math.min(w - 1, 2 * x);
      const x1 = Math.min(w - 1, 2 * x + 1);
      g[y * dw + x] = 0.25 * (src[y0 * w + x0] + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1]);
    }
  }
  return { g, w: dw, h: dh };
}

/** Resample a float image to an arbitrary size with bilinear interpolation. */
export function resizeGray(src: Float32Array, w: number, h: number, dw: number, dh: number): Float32Array {
  if (dw === w && dh === h) return src;
  const out = new Float32Array(dw * dh);
  const sx = w / dw;
  const sy = h / dh;
  for (let y = 0; y < dh; y++) {
    const fy = Math.min(h - 1, (y + 0.5) * sy - 0.5);
    for (let x = 0; x < dw; x++) {
      const fx = Math.min(w - 1, (x + 0.5) * sx - 0.5);
      out[y * dw + x] = sampleBilinear(src, w, h, fx, fy);
    }
  }
  return out;
}

/** Bilinear sample with clamped coordinates. */
export function sampleBilinear(img: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0) x = 0;
  else if (x > w - 1) x = w - 1;
  if (y < 0) y = 0;
  else if (y > h - 1) y = h - 1;
  const x0 = x | 0;
  const y0 = y | 0;
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = x - x0;
  const fy = y - y0;
  const a = img[y0 * w + x0];
  const b = img[y0 * w + x1];
  const c = img[y1 * w + x0];
  const d = img[y1 * w + x1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

function scaleRect(r: Rect, w: number, h: number): Rect {
  return {
    x0: Math.max(0, r.x0 >> 1),
    y0: Math.max(0, r.y0 >> 1),
    x1: Math.min(w, (r.x1 + 1) >> 1),
    y1: Math.min(h, (r.y1 + 1) >> 1),
  };
}

function inRect(x: number, y: number, r: Rect | null): boolean {
  return !!r && x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1;
}

/** Separable box sum of radius r over an image; out-of-range taps count as zero. */
function boxSum(src: Float32Array, w: number, h: number, r: number, tmp: Float32Array, out: Float32Array): void {
  // horizontal
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let s = 0;
    for (let x = 0; x <= Math.min(r, w - 1); x++) s += src[row + x];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = s;
      const add = x + r + 1;
      const sub = x - r;
      if (add < w) s += src[row + add];
      if (sub >= 0) s -= src[row + sub];
    }
  }
  // vertical
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let y = 0; y <= Math.min(r, h - 1); y++) s += tmp[y * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s;
      const add = y + r + 1;
      const sub = y - r;
      if (add < h) s += tmp[add * w + x];
      if (sub >= 0) s -= tmp[sub * w + x];
    }
  }
}

function med3(a: number, b: number, c: number): number {
  return a < b ? (b < c ? b : a < c ? c : a) : a < c ? a : b < c ? c : b;
}

/**
 * Median of nine values without sorting: the median of the three row medians is not
 * the median, but median(max of row minima, median of row medians, min of row
 * maxima) is (the classic 3x3 median-filter network).
 */
function median9(s: Float32Array, i0: number, i1: number, i2: number, i3: number, i4: number, i5: number, i6: number, i7: number, i8: number): number {
  const a0 = s[i0], a1 = s[i1], a2 = s[i2];
  const b0 = s[i3], b1 = s[i4], b2 = s[i5];
  const c0 = s[i6], c1 = s[i7], c2 = s[i8];
  const lo = Math.max(Math.min(a0, a1, a2), Math.min(b0, b1, b2), Math.min(c0, c1, c2));
  const mid = med3(med3(a0, a1, a2), med3(b0, b1, b2), med3(c0, c1, c2));
  const hi = Math.min(Math.max(a0, a1, a2), Math.max(b0, b1, b2), Math.max(c0, c1, c2));
  return med3(lo, mid, hi);
}

/** In-place 3x3 median over pixels where valid[i] != 0 (others are left untouched). */
function median3(f: Float32Array, w: number, h: number, valid: Uint8Array, scratch: Float32Array): void {
  scratch.set(f);
  const win = new Float32Array(9);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!valid[i]) continue;
      if (x > 0 && y > 0 && x < w - 1 && y < h - 1) {
        const a = i - w;
        const c = i + w;
        if (valid[a - 1] && valid[a] && valid[a + 1] && valid[i - 1] && valid[i + 1] && valid[c - 1] && valid[c] && valid[c + 1]) {
          f[i] = median9(scratch, a - 1, a, a + 1, i - 1, i, i + 1, c - 1, c, c + 1);
          continue;
        }
      }
      let n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const j = yy * w + xx;
          if (valid[j]) win[n++] = scratch[j];
        }
      }
      if (n < 3) continue;
      // insertion sort (n <= 9)
      for (let a = 1; a < n; a++) {
        const v = win[a];
        let b = a - 1;
        while (b >= 0 && win[b] > v) {
          win[b + 1] = win[b];
          b--;
        }
        win[b + 1] = v;
      }
      f[i] = n & 1 ? win[n >> 1] : 0.5 * (win[(n >> 1) - 1] + win[n >> 1]);
    }
  }
}

/**
 * Fills flow inside `hole` by Jacobi diffusion from the valid ring around it. The
 * interior is initialised with the mean of the ring so convergence is quick.
 */
function completeHole(u: Float32Array, v: Float32Array, w: number, h: number, hole: Rect | null, iterations: number, initFromRing: boolean): void {
  if (!hole) return;
  const hx0 = hole.x0;
  const hy0 = hole.y0;
  const hx1 = hole.x1;
  const hy1 = hole.y1;
  if (hx1 <= hx0 || hy1 <= hy0) return;

  if (initFromRing) {
    let su = 0;
    let sv = 0;
    let n = 0;
    for (let y = Math.max(0, hy0 - 1); y < Math.min(h, hy1 + 1); y++) {
      for (let x = Math.max(0, hx0 - 1); x < Math.min(w, hx1 + 1); x++) {
        if (inRect(x, y, hole)) continue;
        su += u[y * w + x];
        sv += v[y * w + x];
        n++;
      }
    }
    if (n > 0) {
      su /= n;
      sv /= n;
      for (let y = hy0; y < hy1; y++) {
        for (let x = hx0; x < hx1; x++) {
          u[y * w + x] = su;
          v[y * w + x] = sv;
        }
      }
    }
  }

  const hw = hx1 - hx0;
  const hh = hy1 - hy0;
  const bu = new Float32Array(hw * hh);
  const bv = new Float32Array(hw * hh);
  for (let it = 0; it < iterations; it++) {
    for (let y = hy0; y < hy1; y++) {
      for (let x = hx0; x < hx1; x++) {
        let su = 0;
        let sv = 0;
        let n = 0;
        if (x > 0) {
          su += u[y * w + x - 1];
          sv += v[y * w + x - 1];
          n++;
        }
        if (x < w - 1) {
          su += u[y * w + x + 1];
          sv += v[y * w + x + 1];
          n++;
        }
        if (y > 0) {
          su += u[(y - 1) * w + x];
          sv += v[(y - 1) * w + x];
          n++;
        }
        if (y < h - 1) {
          su += u[(y + 1) * w + x];
          sv += v[(y + 1) * w + x];
          n++;
        }
        const k = (y - hy0) * hw + (x - hx0);
        bu[k] = n ? su / n : u[y * w + x];
        bv[k] = n ? sv / n : v[y * w + x];
      }
    }
    for (let y = hy0; y < hy1; y++) {
      for (let x = hx0; x < hx1; x++) {
        const k = (y - hy0) * hw + (x - hx0);
        u[y * w + x] = bu[k];
        v[y * w + x] = bv[k];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Pyramidal LK with warping
// ---------------------------------------------------------------------------

interface PyrLevel {
  w: number;
  h: number;
  a: Float32Array;
  b: Float32Array;
  hole: Rect | null;
}

function buildPyramid(a: Float32Array, b: Float32Array, w: number, h: number, hole: Rect | null, minSize: number, maxLevels: number): PyrLevel[] {
  const levels: PyrLevel[] = [{ w, h, a, b, hole }];
  while (levels.length < maxLevels) {
    const prev = levels[levels.length - 1];
    if (Math.min(prev.w, prev.h) <= minSize * 2) break;
    const da = downsampleGray(prev.a, prev.w, prev.h);
    const db = downsampleGray(prev.b, prev.w, prev.h);
    levels.push({ w: da.w, h: da.h, a: da.g, b: db.g, hole: prev.hole ? scaleRect(prev.hole, da.w, da.h) : null });
  }
  return levels;
}

/**
 * Dense flow from `a` to `b` (both w x h grayscale). `hole` marks pixels whose
 * content is unreliable in both images (the watermark); flow there is completed
 * by diffusion. Pass `init` to warm-start from a previous estimate of the same size.
 */
export function computeFlow(
  a: Float32Array,
  b: Float32Array,
  w: number,
  h: number,
  hole: Rect | null,
  options: FlowOptions = {},
  init?: FlowField
): FlowField {
  const opt = { ...DEFAULTS, ...options };
  const pyr = buildPyramid(a, b, w, h, hole, opt.minSize, opt.maxLevels);
  const top = pyr.length - 1;

  let u = new Float32Array(pyr[top].w * pyr[top].h);
  let v = new Float32Array(pyr[top].w * pyr[top].h);
  if (init && init.w === w && init.h === h) {
    // Bring the warm start down to the coarsest level.
    const s = 1 / (1 << top);
    for (let y = 0; y < pyr[top].h; y++) {
      for (let x = 0; x < pyr[top].w; x++) {
        const fx = Math.min(w - 1, x / s);
        const fy = Math.min(h - 1, y / s);
        u[y * pyr[top].w + x] = sampleBilinear(init.u, w, h, fx, fy) * s;
        v[y * pyr[top].w + x] = sampleBilinear(init.v, w, h, fx, fy) * s;
      }
    }
  }

  for (let L = top; L >= 0; L--) {
    const lv = pyr[L];
    const lw = lv.w;
    const lh = lv.h;
    const n = lw * lh;

    if (L !== top) {
      // Upsample the coarser flow (x2 displacement).
      const cw = pyr[L + 1].w;
      const ch = pyr[L + 1].h;
      const nu = new Float32Array(n);
      const nv = new Float32Array(n);
      for (let y = 0; y < lh; y++) {
        const fy = (y + 0.5) * (ch / lh) - 0.5;
        for (let x = 0; x < lw; x++) {
          const fx = (x + 0.5) * (cw / lw) - 0.5;
          nu[y * lw + x] = sampleBilinear(u, cw, ch, fx, fy) * 2;
          nv[y * lw + x] = sampleBilinear(v, cw, ch, fx, fy) * 2;
        }
      }
      u = nu;
      v = nv;
    }

    // Validity: inside the image, outside the hole.
    const valid = new Uint8Array(n);
    for (let y = 0; y < lh; y++) {
      for (let x = 0; x < lw; x++) {
        valid[y * lw + x] = inRect(x, y, lv.hole) ? 0 : 1;
      }
    }

    // Gradients of A (central differences, clamped).
    const ix = new Float32Array(n);
    const iy = new Float32Array(n);
    const A = lv.a;
    for (let y = 0; y < lh; y++) {
      const ym = Math.max(0, y - 1) * lw;
      const yp = Math.min(lh - 1, y + 1) * lw;
      for (let x = 0; x < lw; x++) {
        const xm = Math.max(0, x - 1);
        const xp = Math.min(lw - 1, x + 1);
        ix[y * lw + x] = 0.5 * (A[y * lw + xp] - A[y * lw + xm]);
        iy[y * lw + x] = 0.5 * (A[yp + x] - A[ym + x]);
      }
    }

    const pxx = new Float32Array(n);
    const pxy = new Float32Array(n);
    const pyy = new Float32Array(n);
    const pxt = new Float32Array(n);
    const pyt = new Float32Array(n);
    const cnt = new Float32Array(n);
    const sxx = new Float32Array(n);
    const sxy = new Float32Array(n);
    const syy = new Float32Array(n);
    const sxt = new Float32Array(n);
    const syt = new Float32Array(n);
    const scnt = new Float32Array(n);
    const tmp = new Float32Array(n);
    const scratch = new Float32Array(n);
    const r = L === top ? opt.radius + 1 : opt.radius;
    const maxStep = r; // an increment larger than the window is not trustworthy
    // The finest level is 75% of the work and starts from a good upsampled estimate.
    const iterations = L === 0 && top > 0 ? Math.max(1, opt.iterations - 1) : opt.iterations;
    const full = (2 * r + 1) * (2 * r + 1);

    // Robust global motion (median over well-textured valid pixels). Flat regions are
    // regularised towards it rather than towards zero, which is what a camera pan
    // over a blank wall needs; textured regions are free to deviate.
    const textured = new Uint8Array(n);
    const medBuf = new Float32Array(n);
    let gu = 0;
    let gv = 0;
    const updateGlobal = () => {
      let m = 0;
      for (let i = 0; i < n; i++) if (textured[i]) medBuf[m++] = u[i];
      if (m < 32) {
        m = 0;
        for (let i = 0; i < n; i++) if (valid[i]) medBuf[m++] = u[i];
      }
      if (m === 0) return;
      const su = medBuf.subarray(0, m).sort();
      gu = su[m >> 1];
      m = 0;
      for (let i = 0; i < n; i++) if (textured[i]) medBuf[m++] = v[i];
      if (m < 32) {
        m = 0;
        for (let i = 0; i < n; i++) if (valid[i]) medBuf[m++] = v[i];
      }
      const sv = medBuf.subarray(0, m).sort();
      gv = sv[m >> 1];
    };

    for (let it = 0; it < iterations; it++) {
      // Products with the warped temporal difference. Taps that land outside the
      // image or inside the hole in B carry no information: zero them.
      for (let y = 0; y < lh; y++) {
        for (let x = 0; x < lw; x++) {
          const i = y * lw + x;
          if (!valid[i]) {
            pxx[i] = pxy[i] = pyy[i] = pxt[i] = pyt[i] = cnt[i] = 0;
            continue;
          }
          const wx = x + u[i];
          const wy = y + v[i];
          if (wx < 0 || wy < 0 || wx > lw - 1 || wy > lh - 1 || inRect(Math.round(wx), Math.round(wy), lv.hole)) {
            pxx[i] = pxy[i] = pyy[i] = pxt[i] = pyt[i] = cnt[i] = 0;
            continue;
          }
          const it_ = sampleBilinear(lv.b, lw, lh, wx, wy) - A[i];
          const gx = ix[i];
          const gy = iy[i];
          pxx[i] = gx * gx;
          pxy[i] = gx * gy;
          pyy[i] = gy * gy;
          pxt[i] = gx * it_;
          pyt[i] = gy * it_;
          cnt[i] = 1;
        }
      }
      boxSum(pxx, lw, lh, r, tmp, sxx);
      boxSum(pxy, lw, lh, r, tmp, sxy);
      boxSum(pyy, lw, lh, r, tmp, syy);
      boxSum(pxt, lw, lh, r, tmp, sxt);
      boxSum(pyt, lw, lh, r, tmp, syt);
      boxSum(cnt, lw, lh, r, tmp, scnt);

      // Texture classification (per level, once): both eigenvalues of the structure
      // tensor clearly above the noise floor.
      if (it === 0) {
        for (let i = 0; i < n; i++) {
          if (!valid[i] || scnt[i] < full * 0.9) {
            textured[i] = 0;
            continue;
          }
          const tr = sxx[i] + syy[i];
          const det = sxx[i] * syy[i] - sxy[i] * sxy[i];
          const minEig = 0.5 * (tr - Math.sqrt(Math.max(0, tr * tr - 4 * det)));
          textured[i] = minEig > 60 * scnt[i] ? 1 : 0;
        }
        updateGlobal();
      }

      for (let i = 0; i < n; i++) {
        if (!valid[i]) continue;
        const c = scnt[i];
        if (c < full * 0.3) continue; // mostly occluded / outside: keep the smoothed estimate
        // Tikhonov term towards the global motion: strong where the window is flat so
        // flat regions follow the camera instead of inventing motion; negligible where
        // texture is strong.
        const lambda = 40 * c + 1e-3 * (sxx[i] + syy[i]);
        const gxx = sxx[i] + lambda;
        const gyy = syy[i] + lambda;
        const gxy = sxy[i];
        const det = gxx * gyy - gxy * gxy;
        if (det <= 1e-6) continue;
        const bx = -sxt[i] + lambda * (gu - u[i]);
        const by = -syt[i] + lambda * (gv - v[i]);
        let du = (gyy * bx - gxy * by) / det;
        let dv = (gxx * by - gxy * bx) / det;
        if (du > maxStep) du = maxStep;
        else if (du < -maxStep) du = -maxStep;
        if (dv > maxStep) dv = maxStep;
        else if (dv < -maxStep) dv = -maxStep;
        u[i] += du;
        v[i] += dv;
      }

      median3(u, lw, lh, valid, scratch);
      median3(v, lw, lh, valid, scratch);
      updateGlobal();
      completeHole(u, v, lw, lh, lv.hole, it === 0 ? opt.holeIterations : opt.holeIterations >> 1, it === 0 && L === top);
    }
  }

  return { w, h, u, v };
}

/**
 * Forward-backward consistency error at each pixel of A: |f_ab(p) + f_ba(p + f_ab(p))|.
 * Small values mean the match is reliable (not occluded, not a mis-track).
 */
export function flowConsistency(fab: FlowField, fba: FlowField): Float32Array {
  const { w, h } = fab;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const tx = x + fab.u[i];
      const ty = y + fab.v[i];
      if (tx < 0 || ty < 0 || tx > w - 1 || ty > h - 1) {
        out[i] = Infinity;
        continue;
      }
      const bu = sampleBilinear(fba.u, w, h, tx, ty);
      const bv = sampleBilinear(fba.v, w, h, tx, ty);
      out[i] = Math.hypot(fab.u[i] + bu, fab.v[i] + bv);
    }
  }
  return out;
}

/** Rescales a flow field computed at a reduced resolution back to (w, h). */
export function upscaleFlow(f: FlowField, w: number, h: number): FlowField {
  if (f.w === w && f.h === h) return f;
  const sx = w / f.w;
  const sy = h / f.h;
  const u = new Float32Array(w * h);
  const v = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) / sy - 0.5;
    for (let x = 0; x < w; x++) {
      const fx = (x + 0.5) / sx - 0.5;
      u[y * w + x] = sampleBilinear(f.u, f.w, f.h, fx, fy) * sx;
      v[y * w + x] = sampleBilinear(f.v, f.w, f.h, fx, fy) * sy;
    }
  }
  return { w, h, u, v };
}
