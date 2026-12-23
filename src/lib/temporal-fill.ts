/**
 * Temporal content-aware fill for video.
 *
 * The spatial engine (watermark-engine.ts) synthesises the masked area from the
 * texture around it in a single frame. This module adds the other half of what a
 * video fill needs: evidence from neighbouring frames.
 *
 * For every frame it keeps a sliding buffer of the fill window (not whole frames)
 * for the K frames before and after, estimates dense optical flow between
 * consecutive windows with the mask excluded, completes the flow under the mask by
 * diffusion, and chains flows forwards and backwards to find, for each masked pixel,
 * where it lands in other frames. Wherever that landing spot is outside the mask the
 * real background was visible there, so its colour is used. The previous frame's
 * finished output is also warped into the current frame as a lower-confidence
 * proposal so areas that are never revealed stay stable instead of re-synthesising
 * differently every frame.
 *
 * The result is handed to the spatial engine as a TemporalPrior: confident pixels
 * become known pixels (PatchMatch no longer synthesises them and uses them as
 * context), uncertain ones seed the search and are blended in at the end.
 *
 * Memory: only the window crop plus reduced-resolution flow fields are kept per
 * frame; the look-ahead is reduced automatically to stay within a byte budget.
 */

import {
  clearTemporalCache,
  computeFillWindow,
  processWindowData,
  processCanvasFrame,
  type FillStats,
  type FillWindow,
  type ProcessingConfig,
  type RenderQuality,
  type TemporalPrior,
} from './watermark-engine';
import {
  computeFlow,
  flowConsistency,
  resizeGray,
  sampleBilinear,
  toGray,
  type FlowField,
  type FlowOptions,
  type Rect,
} from './optical-flow';

export interface TemporalFillerOptions {
  width: number;
  height: number;
  config: ProcessingConfig;
  quality: RenderQuality;
  /** Frames to look at on each side. Defaults per quality (DEFAULT_LOOKAHEAD). */
  lookahead?: number;
  /** Upper bound for the frame buffer. Default 160 MB. */
  memoryBudgetBytes?: number;
  /** Flow is computed on a copy of the window scaled so its longer side is at most this. Default per quality (192/256/320). */
  flowMaxSide?: number;
  /** Key for the spatial engine's nearest-neighbour cache. */
  temporalKey?: string;
}

export interface FrameStats extends FillStats {
  /** Milliseconds spent on optical flow for this frame (new pairs only). */
  flowMs: number;
  /** Milliseconds spent building the prior and running the fill. */
  fillMs: number;
  /** Frames actually available before/after this one. */
  framesBefore: number;
  framesAfter: number;
}

/** Look-ahead/look-behind per quality tier, in frames. */
export const DEFAULT_LOOKAHEAD: Record<RenderQuality, number> = { low: 4, medium: 12, high: 24 };

const FLOW_OPTIONS: Record<RenderQuality, FlowOptions> = {
  low: { radius: 3, iterations: 2, maxLevels: 5, holeIterations: 24 },
  medium: { radius: 3, iterations: 3, maxLevels: 6, holeIterations: 40 },
  high: { radius: 4, iterations: 4, maxLevels: 6, holeIterations: 60 },
};

/** Longest side of the reduced-resolution copy the flow is computed on, per quality. */
const FLOW_MAX_SIDE: Record<RenderQuality, number> = { low: 192, medium: 256, high: 320 };

/** Forward-backward flow error (pixels, at flow resolution) above which a step is distrusted. */
const CONSISTENCY_TOLERANCE = 1.0;
/** Weight of the warped previous output as a proposal. Below KNOWN_CONFIDENCE on purpose. */
const PREVIOUS_OUTPUT_WEIGHT = 0.45;
/** Observations closer than this many pixels to the hole are skipped (glow / bilinear bleed). */
const OBSERVATION_MARGIN = 2;
/**
 * A frame pair counts as unexplained by its flow (scene cut, or motion the flow could
 * not track) when warping removes less than this share of the frame difference.
 * Tracked pans leave well under 20% of it; a cut leaves ~97%.
 */
const BROKEN_RESIDUAL_RATIO = 0.6;
/** Mean luma difference (0..255) below which a pair is too similar to call broken. */
const BROKEN_MIN_DIFFERENCE = 3;

interface FrameEntry {
  rgba: Uint8ClampedArray;
  gray: Float32Array;
  /** Flow from this frame to the next, at flow resolution. */
  fwd?: FlowField;
  /** Flow from the next frame back to this one. */
  bwd?: FlowField;
  /** Forward-backward error of fwd at each pixel of this frame. */
  consFwd?: Float32Array;
  /** Forward-backward error of bwd at each pixel of the next frame. */
  consBwd?: Float32Array;
  /**
   * True when the flow does not explain the change from this frame to the next (scene
   * cut or lost track). Nothing is propagated across such a pair.
   */
  broken?: boolean;
}

let fillerCounter = 0;

export class TemporalFiller {
  readonly window: FillWindow;
  readonly lookahead: number;
  readonly flowWidth: number;
  readonly flowHeight: number;

  private readonly opts: TemporalFillerOptions;
  private readonly frames = new Map<number, FrameEntry>();
  private readonly temporalKey: string;
  private readonly flowHole: Rect;
  private readonly scaleX: number;
  private readonly scaleY: number;
  private lastIndex = Infinity;
  private prevOut: { index: number; rgba: Uint8ClampedArray } | null = null;
  private readonly prior: TemporalPrior;
  private disposed = false;

  constructor(opts: TemporalFillerOptions) {
    this.opts = opts;
    const win = computeFillWindow(opts.width, opts.height, opts.config, opts.quality);
    if (!win) throw new Error('Frame is too small to process.');
    this.window = win;
    this.temporalKey = opts.temporalKey ?? `temporal-${++fillerCounter}`;

    const maxSide = Math.max(32, opts.flowMaxSide ?? FLOW_MAX_SIDE[opts.quality]);
    const s = Math.min(1, maxSide / Math.max(win.sw, win.sh));
    this.flowWidth = Math.max(8, Math.round(win.sw * s));
    this.flowHeight = Math.max(8, Math.round(win.sh * s));
    this.scaleX = this.flowWidth / win.sw;
    this.scaleY = this.flowHeight / win.sh;
    this.flowHole = {
      x0: Math.max(0, Math.floor(win.hole.x0 * this.scaleX) - 1),
      y0: Math.max(0, Math.floor(win.hole.y0 * this.scaleY) - 1),
      x1: Math.min(this.flowWidth, Math.ceil(win.hole.x1 * this.scaleX) + 1),
      y1: Math.min(this.flowHeight, Math.ceil(win.hole.y1 * this.scaleY) + 1),
    };

    // Budget: window crop + flow-res luma + two flows + two consistency maps per frame.
    const perFrame = win.sw * win.sh * 4 + this.flowWidth * this.flowHeight * (4 + 8 + 8 + 4 + 4);
    const budget = opts.memoryBudgetBytes ?? 160 * 1024 * 1024;
    const maxK = Math.max(0, Math.floor((budget / perFrame - 1) / 2));
    const requested = opts.lookahead ?? DEFAULT_LOOKAHEAD[opts.quality];
    this.lookahead = opts.config.mode === 'content-aware' ? Math.max(0, Math.min(requested, maxK)) : 0;

    this.prior = {
      rgb: new Uint8ClampedArray(win.sw * win.sh * 4),
      conf: new Float32Array(win.sw * win.sh),
    };
  }

  /** Bytes currently held by the frame buffer (approximate). */
  get bufferedBytes(): number {
    let n = 0;
    for (const e of this.frames.values()) {
      n += e.rgba.byteLength + e.gray.byteLength;
      if (e.fwd) n += e.fwd.u.byteLength * 2;
      if (e.bwd) n += e.bwd.u.byteLength * 2;
      if (e.consFwd) n += e.consFwd.byteLength;
      if (e.consBwd) n += e.consBwd.byteLength;
    }
    return n;
  }

  /**
   * Registers the fill window of frame `index` (an RGBA buffer of exactly
   * window.sw x window.sh pixels). The buffer is kept until the frame is no longer
   * needed, so pass a fresh copy. Frames must be pushed in increasing order.
   */
  pushFrame(index: number, crop: Uint8ClampedArray): void {
    const { sw, sh } = this.window;
    if (crop.length !== sw * sh * 4) {
      throw new Error(`Window crop must be ${sw}x${sh} RGBA (${sw * sh * 4} bytes), got ${crop.length}.`);
    }
    if (this.frames.has(index)) return;
    const grayFull = toGray(crop, sw, sh);
    const gray = resizeGray(grayFull, sw, sh, this.flowWidth, this.flowHeight);
    this.frames.set(index, { rgba: crop, gray });
  }

  /** Declares that `lastIndex` is the final frame, so processing never waits for more. */
  finish(lastIndex: number): void {
    this.lastIndex = lastIndex;
  }

  /** True when frame `index` can be processed with its full look-ahead. */
  isReady(index: number): boolean {
    if (!this.frames.has(index)) return false;
    const hi = Math.min(index + this.lookahead, this.lastIndex);
    for (let j = index + 1; j <= hi; j++) if (!this.frames.has(j)) return false;
    return true;
  }

  /**
   * Fills frame `index` and writes the window back into `ctx` (which must hold that
   * frame). Frames up to index + lookahead should have been pushed (or finish()
   * called); otherwise the fill proceeds with whatever is available.
   */
  process(index: number, ctx: CanvasRenderingContext2D): FrameStats {
    if (this.disposed) throw new Error('TemporalFiller has been disposed.');
    const entry = this.frames.get(index);
    if (!entry) throw new Error(`Frame ${index} was not pushed before processing.`);
    const { config, quality } = this.opts;
    const win = this.window;

    const stats: FrameStats = {
      holePixels: 0,
      temporalPixels: 0,
      synthesizedPixels: 0,
      fallback: false,
      flowMs: 0,
      fillMs: 0,
      framesBefore: 0,
      framesAfter: 0,
    };

    if (config.mode !== 'content-aware') {
      // Legacy modes are single-frame by design; run them as before.
      const t0 = now();
      processCanvasFrame(ctx, this.opts.width, this.opts.height, config, { quality, temporalKey: this.temporalKey });
      stats.fillMs = now() - t0;
      this.evict(index);
      return stats;
    }

    // Which neighbours are available?
    let lo = index;
    while (lo - 1 >= index - this.lookahead && this.frames.has(lo - 1)) lo--;
    let hi = index;
    while (hi + 1 <= Math.min(index + this.lookahead, this.lastIndex) && this.frames.has(hi + 1)) hi++;
    stats.framesBefore = index - lo;
    stats.framesAfter = hi - index;

    const tFlow = now();
    for (let j = lo; j < hi; j++) this.ensureFlow(j);
    stats.flowMs = now() - tFlow;

    const tFill = now();
    // First frame of a new shot: the previous shot's patch matches are irrelevant.
    if (this.frames.get(index - 1)?.broken) clearTemporalCache(this.temporalKey);
    const havePrior = this.buildPrior(index, lo, hi);
    const data = new Uint8ClampedArray(entry.rgba);
    processWindowData(data, win, config, {
      quality,
      temporalKey: this.temporalKey,
      prior: havePrior ? this.prior : null,
      stats,
    });
    stats.fillMs = now() - tFill;

    ctx.putImageData(makeImageData(data, win.sw, win.sh), win.sx, win.sy);
    this.prevOut = { index, rgba: data };
    this.evict(index);
    return stats;
  }

  dispose(): void {
    this.frames.clear();
    this.prevOut = null;
    this.disposed = true;
  }

  // -------------------------------------------------------------------------

  private evict(index: number): void {
    // Frame index+1 still needs index-K+1 .. index for its backward chain.
    const keepFrom = index + 1 - this.lookahead;
    for (const k of Array.from(this.frames.keys())) {
      if (k < keepFrom) this.frames.delete(k);
    }
  }

  /** Computes (once) the flows between frame j and j+1 in both directions. */
  private ensureFlow(j: number): void {
    const a = this.frames.get(j);
    const b = this.frames.get(j + 1);
    if (!a || !b || a.fwd) return;
    const fw = this.flowWidth;
    const fh = this.flowHeight;
    const opts = FLOW_OPTIONS[this.opts.quality];
    // Warm-start from the previous pair unless that pair was a cut / lost track: its
    // flow is noise and would poison this one.
    const prev = this.frames.get(j - 1);
    const warm = prev && !prev.broken ? prev : undefined;
    a.fwd = computeFlow(a.gray, b.gray, fw, fh, this.flowHole, opts, warm?.fwd);
    a.broken = this.isBroken(a.gray, b.gray, a.fwd);
    if (a.broken && warm) {
      // The warm start may itself be what misled the solve; try once from scratch.
      a.fwd = computeFlow(a.gray, b.gray, fw, fh, this.flowHole, opts);
      a.broken = this.isBroken(a.gray, b.gray, a.fwd);
    }
    a.bwd = computeFlow(b.gray, a.gray, fw, fh, this.flowHole, opts, a.broken ? undefined : warm?.bwd);
    a.consFwd = flowConsistency(a.fwd, a.bwd);
    a.consBwd = flowConsistency(a.bwd, a.fwd);
  }

  /**
   * True when warping `b` by `f` leaves most of the difference to `a` in place, i.e. the
   * flow explains nothing: a scene cut, or motion too large to track.
   */
  private isBroken(a: Float32Array, b: Float32Array, f: FlowField): boolean {
    const fw = this.flowWidth;
    const fh = this.flowHeight;
    const hole = this.flowHole;
    let residual = 0;
    let difference = 0;
    let n = 0;
    for (let y = 0; y < fh; y++) {
      const inRows = y >= hole.y0 && y < hole.y1;
      for (let x = 0; x < fw; x++) {
        if (inRows && x >= hole.x0 && x < hole.x1) continue;
        const i = y * fw + x;
        residual += Math.abs(sampleBilinear(b, fw, fh, x + f.u[i], y + f.v[i]) - a[i]);
        difference += Math.abs(b[i] - a[i]);
        n++;
      }
    }
    if (n === 0) return false;
    return difference / n >= BROKEN_MIN_DIFFERENCE && residual >= BROKEN_RESIDUAL_RATIO * difference;
  }

  /** Displacement (full-res pixels) and consistency of a flow field at a full-res position. */
  private sampleFlow(f: FlowField, cons: Float32Array, x: number, y: number, out: Float32Array): void {
    const fx = (x + 0.5) * this.scaleX - 0.5;
    const fy = (y + 0.5) * this.scaleY - 0.5;
    out[0] = sampleBilinear(f.u, f.w, f.h, fx, fy) / this.scaleX;
    out[1] = sampleBilinear(f.v, f.w, f.h, fx, fy) / this.scaleY;
    out[2] = sampleBilinear(cons, f.w, f.h, fx, fy);
  }

  /**
   * Builds the temporal prior for frame `index` from frames lo..hi. Returns false when
   * nothing at all could be proposed (first frame of a static shot).
   */
  private buildPrior(index: number, lo: number, hi: number): boolean {
    const win = this.window;
    const { sw, sh, hole } = win;
    const prior = this.prior;
    prior.conf.fill(0);

    const excl: Rect = {
      x0: hole.x0 - OBSERVATION_MARGIN,
      y0: hole.y0 - OBSERVATION_MARGIN,
      x1: hole.x1 + OBSERVATION_MARGIN,
      y1: hole.y1 + OBSERVATION_MARGIN,
    };
    const prev = this.prevOut && this.prevOut.index === index - 1 ? this.prevOut.rgba : null;
    const prevEntry = prev ? this.frames.get(index - 1) : undefined; // bwd: index -> index-1
    const prevFlow = prevEntry && !prevEntry.broken ? prevEntry : undefined; // never carry a fill across a cut
    const tmp = new Float32Array(3);
    const rgb = new Float32Array(3);
    let any = false;

    for (let y = hole.y0; y < hole.y1; y++) {
      for (let x = hole.x0; x < hole.x1; x++) {
        let sr = 0;
        let sg = 0;
        let sb = 0;
        let sw_ = 0;

        // Forward and backward chains: follow the flow frame by frame until the
        // point lands on visible background, leaves the window, or the flow stops
        // being trustworthy.
        for (const dir of [1, -1] as const) {
          let px = x + 0.5;
          let py = y + 0.5;
          let errAcc = 0;
          const limit = dir === 1 ? hi - index : index - lo;
          for (let k = 1; k <= limit; k++) {
            const from = index + dir * (k - 1);
            const e = dir === 1 ? this.frames.get(from) : this.frames.get(from - 1);
            if (!e || e.broken) break; // chains stop at a scene cut
            const f = dir === 1 ? e.fwd : e.bwd;
            const c = dir === 1 ? e.consFwd : e.consBwd;
            if (!f || !c) break;
            this.sampleFlow(f, c, px - 0.5, py - 0.5, tmp);
            if (!(tmp[2] <= CONSISTENCY_TOLERANCE * (1 + 0.1 * k))) break;
            errAcc += tmp[2];
            px += tmp[0];
            py += tmp[1];
            if (px < 1 || py < 1 || px > sw - 2 || py > sh - 2) break;
            const ix = px - 0.5;
            const iy = py - 0.5;
            if (ix >= excl.x0 && ix < excl.x1 && iy >= excl.y0 && iy < excl.y1) continue;
            const target = this.frames.get(index + dir * k);
            if (!target) break;
            sampleRgb(target.rgba, sw, sh, ix, iy, rgb);
            // Reliability decays with the accumulated forward-backward error of the
            // chain (not with distance itself: a clean 30-frame pan is still exact).
            const w = (1 / (1 + 0.01 * k)) * Math.exp(-errAcc / 3);
            sr += rgb[0] * w;
            sg += rgb[1] * w;
            sb += rgb[2] * w;
            sw_ += w;
            break; // nearest reliable observation in this direction
          }
        }

        // Previous output warped into this frame: keeps never-revealed areas stable.
        if (prev && prevFlow?.bwd && prevFlow.consBwd) {
          this.sampleFlow(prevFlow.bwd, prevFlow.consBwd, x, y, tmp);
          const ix = x + tmp[0];
          const iy = y + tmp[1];
          if (ix >= 0 && iy >= 0 && ix <= sw - 1 && iy <= sh - 1) {
            sampleRgb(prev, sw, sh, ix, iy, rgb);
            const w = PREVIOUS_OUTPUT_WEIGHT * (sw_ > 0 ? 0.6 : 1);
            sr += rgb[0] * w;
            sg += rgb[1] * w;
            sb += rgb[2] * w;
            sw_ += w;
          }
        }

        if (sw_ <= 0) continue;
        const p = y * sw + x;
        prior.rgb[p * 4] = sr / sw_;
        prior.rgb[p * 4 + 1] = sg / sw_;
        prior.rgb[p * 4 + 2] = sb / sw_;
        prior.rgb[p * 4 + 3] = 255;
        prior.conf[p] = Math.min(1, sw_);
        any = true;
      }
    }
    return any;
  }
}

/** Bilinear RGB sample of an RGBA buffer (clamped). */
function sampleRgb(img: Uint8ClampedArray, w: number, h: number, x: number, y: number, out: Float32Array): void {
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
  const a = (y0 * w + x0) * 4;
  const b = (y0 * w + x1) * 4;
  const c = (y1 * w + x0) * 4;
  const d = (y1 * w + x1) * 4;
  const wa = (1 - fx) * (1 - fy);
  const wb = fx * (1 - fy);
  const wc = (1 - fx) * fy;
  const wd = fx * fy;
  out[0] = img[a] * wa + img[b] * wb + img[c] * wc + img[d] * wd;
  out[1] = img[a + 1] * wa + img[b + 1] * wb + img[c + 1] * wc + img[d + 1] * wd;
  out[2] = img[a + 2] * wa + img[b + 2] * wb + img[c + 2] * wc + img[d + 2] * wd;
}

function makeImageData(data: Uint8ClampedArray, w: number, h: number): ImageData {
  if (typeof ImageData !== 'undefined') return new ImageData(data as Uint8ClampedArray<ArrayBuffer>, w, h);
  // Non-DOM environments (tests) accept a structurally compatible object.
  return { data, width: w, height: h, colorSpace: 'srgb' } as unknown as ImageData;
}

function now(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}
