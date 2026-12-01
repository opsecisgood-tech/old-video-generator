// Post effects for the flip-book: old film, VHS and "nightmare" treatments.
// Everything is seeded by the output frame index, so the preview and the
// exported MP4 look identical.

import { makeRng } from './prompts.js';

export const DEFAULT_FX = {
  tone: 'color',      // color | mono | sepia | bleach | blood
  grain: 0.35,
  flicker: 0.3,
  vignette: 0.5,
  scratches: 0.3,
  chroma: 0.0,
  scanlines: 0.0,
  ghost: 0.0,
  jitter: 0.2,
  flashes: 0.0,
  stutter: 0.0,
};

export const PRESETS = {
  clean: { tone: 'color', grain: 0, flicker: 0, vignette: 0, scratches: 0, chroma: 0, scanlines: 0, ghost: 0, jitter: 0, flashes: 0, stutter: 0 },
  'old film': { tone: 'sepia', grain: 0.45, flicker: 0.45, vignette: 0.65, scratches: 0.5, chroma: 0, scanlines: 0, ghost: 0.15, jitter: 0.35, flashes: 0, stutter: 0.1 },
  'found footage': { tone: 'color', grain: 0.5, flicker: 0.25, vignette: 0.4, scratches: 0, chroma: 0.45, scanlines: 0.5, ghost: 0.25, jitter: 0.4, flashes: 0.05, stutter: 0.2 },
  'cursed vhs': { tone: 'bleach', grain: 0.6, flicker: 0.5, vignette: 0.55, scratches: 0.1, chroma: 0.8, scanlines: 0.8, ghost: 0.35, jitter: 0.6, flashes: 0.12, stutter: 0.3 },
  nightmare: { tone: 'blood', grain: 0.55, flicker: 0.7, vignette: 0.8, scratches: 0.35, chroma: 0.5, scanlines: 0.2, ghost: 0.5, jitter: 0.7, flashes: 0.2, stutter: 0.35 },
  daguerreotype: { tone: 'mono', grain: 0.4, flicker: 0.35, vignette: 0.9, scratches: 0.6, chroma: 0, scanlines: 0, ghost: 0.2, jitter: 0.2, flashes: 0, stutter: 0 },
};

/**
 * Build the playback timeline from generated frames.
 * Entry: { a: frameIdx, b: frameIdx|null, t, melt: key|null }
 */
export function buildTimeline(frameCount, { tweens = 0, stutter = 0, seed = 1 }) {
  const r = makeRng(seed ^ 0x51ed);
  const tl = [];
  for (let i = 0; i < frameCount; i++) {
    tl.push({ a: i, b: null, t: 0 });
    if (i < frameCount - 1) {
      for (let j = 1; j <= tweens; j++) tl.push({ a: i, b: i + 1, t: j / (tweens + 1) });
    }
  }
  if (stutter > 0 && tl.length > 2) {
    const out = [];
    for (let k = 0; k < tl.length; k++) {
      const x = r();
      if (x < stutter * 0.12 && k > 0) continue;                       // dropped frame
      out.push(tl[k]);
      if (x > 1 - stutter * 0.25) {                                     // held / repeated frames
        const reps = 1 + Math.floor(r() * 3 * stutter);
        for (let q = 0; q < reps; q++) out.push(tl[k]);
      }
      if (x > 1 - stutter * 0.05 && k > 2) out.push(tl[k - 2]);         // flash-back
    }
    return out.length ? out : tl;
  }
  return tl;
}

export class FxRenderer {
  constructor() {
    this.prev = document.createElement('canvas');
    this.work = document.createElement('canvas');
  }

  /**
   * Draw timeline entry `idx` into ctx (canvas `size`x`size`).
   * getImage(i) -> CanvasImageSource for frame i; getMelt(entry) -> source or null.
   */
  render(ctx, size, entry, idx, fx, getImage, getMelt) {
    const r = makeRng((idx + 1) * 2654435761);
    const c = ctx.canvas;
    if (this.prev.width !== size) { this.prev.width = this.prev.height = size; this.work.width = this.work.height = size; }
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, size, size);

    // gate weave / camera shake
    const j = fx.jitter * size * 0.012;
    const dx = (r() - 0.5) * 2 * j, dy = (r() - 0.5) * 2 * j;
    const zoom = 1 + fx.jitter * 0.03;
    const w = size * zoom, o = (size - w) / 2;
    const melt = entry.b !== null ? getMelt?.(entry) : null;
    if (melt) {
      ctx.drawImage(melt, o + dx, o + dy, w, w);
    } else {
      ctx.drawImage(getImage(entry.a), o + dx, o + dy, w, w);
      if (entry.b !== null) {
        ctx.globalAlpha = entry.t;
        ctx.drawImage(getImage(entry.b), o + dx, o + dy, w, w);
        ctx.globalAlpha = 1;
      }
    }
    // ghosting: smear the previous output frame over this one
    if (fx.ghost > 0 && idx > 0) {
      ctx.globalAlpha = fx.ghost * 0.55;
      ctx.drawImage(this.prev, 0, 0);
      ctx.globalAlpha = 1;
    }
    ctx.restore();

    const img = ctx.getImageData(0, 0, size, size);
    const d = img.data;
    const flash = fx.flashes > 0 && r() < fx.flashes * 0.35 ? (r() < 0.5 ? 'invert' : 'red') : null;
    const bright = 1 + (r() - 0.5) * fx.flicker * 0.5;
    const grain = fx.grain * 70;
    const cs = Math.round(fx.chroma * size * 0.012);
    const scan = fx.scanlines;
    const bandY = r() * size, bandH = size * (0.02 + r() * 0.06) * (fx.scanlines > 0 ? 1 : 0);
    const bandShift = Math.round((r() - 0.5) * size * 0.05 * fx.scanlines);
    const src = cs || bandShift ? new Uint8ClampedArray(d) : d;
    const vig = fx.vignette, half = size / 2, inv = 1 / (half * half * 2);
    let seedN = (idx * 7919) >>> 0;
    for (let y = 0; y < size; y++) {
      const inBand = bandH && y > bandY && y < bandY + bandH;
      const shift = inBand ? bandShift : 0;
      const scanMul = scan > 0 && (y & 1) ? 1 - scan * 0.35 : 1;
      const yy = (y - half) * (y - half);
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        const xs = Math.min(size - 1, Math.max(0, x + shift));
        const k = (y * size + xs) * 4;
        let R, G, B;
        if (cs) {
          const kr = (y * size + Math.min(size - 1, xs + cs)) * 4;
          const kb = (y * size + Math.max(0, xs - cs)) * 4;
          R = src[kr]; G = src[k + 1]; B = src[kb + 2];
        } else { R = src[k]; G = src[k + 1]; B = src[k + 2]; }
        // tone
        if (fx.tone !== 'color') {
          const L = 0.3 * R + 0.59 * G + 0.11 * B;
          if (fx.tone === 'mono') { R = G = B = L; }
          else if (fx.tone === 'sepia') { R = L * 1.07 + 20; G = L * 0.9 + 8; B = L * 0.7; }
          else if (fx.tone === 'bleach') { R = (R + L * 2) / 3 * 1.1; G = (G + L * 2) / 3 * 1.05; B = (B + L * 2) / 3 * 0.92; }
          else if (fx.tone === 'blood') { R = L * 1.25 + 18; G = L * 0.55; B = L * 0.5; }
        }
        let m = bright * scanMul;
        if (vig > 0) { const rr = ((x - half) * (x - half) + yy) * inv; m *= 1 - vig * rr * rr * 2.2; }
        R *= m; G *= m; B *= m;
        if (grain) {
          seedN = (Math.imul(seedN, 1664525) + 1013904223) >>> 0;
          const n = ((seedN >>> 8) / 16777216 - 0.5) * grain;
          R += n; G += n; B += n;
        }
        if (inBand) { R += 25; G += 25; B += 25; }
        if (flash === 'invert') { R = 255 - R; G = 255 - G; B = 255 - B; }
        else if (flash === 'red') { G *= 0.25; B *= 0.25; R = R * 1.3 + 30; }
        d[i] = R; d[i + 1] = G; d[i + 2] = B;
      }
    }
    ctx.putImageData(img, 0, 0);

    // scratches + dust
    if (fx.scratches > 0) {
      ctx.save();
      const n = Math.floor(r() * 4 * fx.scratches + (r() < fx.scratches ? 1 : 0));
      for (let s = 0; s < n; s++) {
        const x = r() * size;
        ctx.strokeStyle = r() < 0.5 ? `rgba(255,255,255,${0.15 + r() * 0.35})` : `rgba(0,0,0,${0.2 + r() * 0.4})`;
        ctx.lineWidth = 0.5 + r() * 1.5 * (size / 512);
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.bezierCurveTo(x + (r() - 0.5) * 6, size * 0.33, x + (r() - 0.5) * 6, size * 0.66, x + (r() - 0.5) * 10, size);
        ctx.stroke();
      }
      const dust = Math.floor(r() * 18 * fx.scratches);
      for (let s = 0; s < dust; s++) {
        ctx.fillStyle = r() < 0.6 ? 'rgba(0,0,0,0.7)' : 'rgba(255,255,255,0.6)';
        ctx.beginPath();
        ctx.ellipse(r() * size, r() * size, (0.5 + r() * 2.5) * size / 512, (0.5 + r() * 1.5) * size / 512, r() * 3, 0, 6.3);
        ctx.fill();
      }
      ctx.restore();
    }
    // keep a copy for ghosting
    const pctx = this.prev.getContext('2d');
    pctx.drawImage(c, 0, 0, size, size);
  }

  reset() {
    const pctx = this.prev.getContext('2d');
    pctx.clearRect(0, 0, this.prev.width, this.prev.height);
  }
}
