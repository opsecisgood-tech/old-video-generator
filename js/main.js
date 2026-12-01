// UI controller: prompt -> worker (DALL·E Mini) -> flip-book -> MP4.

import { nightmarePrompt, nightmareStory, scheduleFrames, makeRng } from './prompts.js';
import { FxRenderer, buildTimeline, PRESETS, DEFAULT_FX } from './fx.js';
import { exportVideo, renderDrone, canEncodeMp4 } from './video.js';
import { makeZip } from './zip.js';

const $ = (id) => document.getElementById(id);
const SETTINGS_KEY = 'old-video-generator:settings:v1';

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------
let worker = null;
let modelState = 'idle';            // idle | loading | ready
let loadPromise = null;
let generating = false;
let tokenColors = null;             // Uint8Array(16384*3)
let frames = [];                    // index -> { canvas, tokens } | undefined
let planned = 0;
let lastJob = null;
let fx = { ...DEFAULT_FX };
const meltCache = new Map();        // "a:b:t" -> canvas
const pending = new Map();          // detoke request id -> resolve
let reqId = 0;
const renderer = new FxRenderer();
const devCanvases = new Map();      // frame index -> developing canvas

// ---------------------------------------------------------------------------
// settings controls
// ---------------------------------------------------------------------------
const sliders = ['frames', 'stick', 'fps', 'temp', 'topk', 'cond', 'freeze', 'batch', 'threads', 'tweens'];
const FX_SLIDERS = ['grain', 'flicker', 'vignette', 'scratches', 'chroma', 'scanlines', 'ghost', 'jitter', 'flashes', 'stutter'];

function buildFxUI() {
  const box = $('fxSliders');
  for (const k of FX_SLIDERS) {
    const l = document.createElement('label');
    l.innerHTML = `${k} <output id="fx-${k}-out"></output><input type="range" id="fx-${k}" min="0" max="1" step="0.05">`;
    box.append(l);
  }
  const ps = $('preset');
  for (const name of Object.keys(PRESETS)) ps.add(new Option(name, name));
  ps.add(new Option('custom', 'custom'));
}

function syncFxUI() {
  for (const k of FX_SLIDERS) { $(`fx-${k}`).value = fx[k]; $(`fx-${k}-out`).textContent = (+fx[k]).toFixed(2); }
  $('fx-tone').value = fx.tone;
}

const SPEED_KEY = 'old-video-generator:sec-per-frame';
function readOutputs() {
  for (const id of sliders) {
    const out = $(id + 'Out');
    if (out) out.textContent = id === 'temp' ? (+$(id).value).toFixed(2) : $(id).value;
  }
  let spf = 0;
  try { spf = +localStorage.getItem(SPEED_KEY) || 0; } catch { spf = 0; }
  $('estHint').textContent = spf
    ? `≈ ${fmtTime(spf * +$('frames').value)} at this machine's last speed (${spf.toFixed(1)} s/frame)`
    : 'each frame is a full DALL·E Mini image (~5–20 s on CPU)';
}

function saveSettings() {
  const s = { fx, preset: $('preset').value };
  for (const id of [...sliders, 'drift', 'seed', 'device', 'tweenMode', 'outSize']) s[id] = $(id).value;
  for (const id of ['blend', 'randSeed', 'audio']) s[id] = $(id).checked;
  s.prompt = $('prompt').value;
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(s)); } catch { /* storage unavailable */ }
}

function loadSettings() {
  let s = null;
  try { s = JSON.parse(localStorage.getItem(SETTINGS_KEY) || 'null'); } catch { s = null; }
  const cores = navigator.hardwareConcurrency || 4;
  $('threads').max = Math.max(1, Math.min(16, cores));
  $('threads').value = Math.max(1, Math.min(8, cores >= 6 ? cores - 2 : cores));
  if (s) {
    for (const id of [...sliders, 'drift', 'seed', 'device', 'tweenMode', 'outSize']) if (s[id] !== undefined) $(id).value = s[id];
    for (const id of ['blend', 'randSeed', 'audio']) if (s[id] !== undefined) $(id).checked = s[id];
    if (s.prompt) $('prompt').value = s.prompt;
    if (s.fx) fx = { ...DEFAULT_FX, ...s.fx };
    $('preset').value = s.preset || 'old film';
  } else {
    $('preset').value = 'old film';
    fx = { ...DEFAULT_FX, ...PRESETS['old film'] };
  }
  syncFxUI();
  readOutputs();
}

// ---------------------------------------------------------------------------
// worker
// ---------------------------------------------------------------------------
function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(new URL('./engine-worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = onWorkerMessage;
  worker.onerror = (e) => {
    console.error(e);
    setStatus('genStatus', `worker crashed: ${e.message || 'out of memory?'} — try fewer parallel frames`);
    modelState = 'idle'; loadPromise = null; worker = null; generating = false; updateButtons();
  };
  return worker;
}

const dl = {};
function onWorkerMessage(e) {
  const m = e.data;
  switch (m.type) {
    case 'status':
      setStatus('modelStatus', m.text);
      break;
    case 'download': {
      dl[m.label] = m;
      let loaded = 0, total = 0;
      for (const v of Object.values(dl)) { loaded += v.loaded; total += v.total || v.loaded; }
      const big = Object.keys(dl).some((k) => k.endsWith('.safetensors'));
      if (big) {
        $('dlBar').style.width = `${Math.min(100, (100 * loaded) / 487201022).toFixed(1)}%`;
        setStatus('modelStatus', `${m.cached ? 'loading from cache' : 'downloading'} ${m.label}: ${(m.loaded / 1048576).toFixed(0)} / ${((m.total || m.loaded) / 1048576).toFixed(0)} MB`);
      }
      break;
    }
    case 'colors':
      tokenColors = new Uint8Array(m.colors);
      break;
    case 'ready': {
      modelState = 'ready';
      $('dlBar').style.width = '100%';
      const i = m.info;
      setStatus('modelStatus', `ready · ${i.threads} CPU thread${i.threads > 1 ? 's' : ''}${i.isolated ? '' : ' (no cross-origin isolation)'} · VQGAN on ${i.vq === 'webgpu' ? 'WebGPU' : 'CPU'}`);
      $('loadBtn').textContent = 'Loaded';
      loadResolve?.();
      updateButtons();
      break;
    }
    case 'tokens':
      drawDeveloping(m);
      break;
    case 'frame':
      onFrame(m);
      break;
    case 'finished':
      generating = false;
      setStatus('genStatus', m.cancelled ? `stopped · ${countFrames()} frames kept` : `done · ${countFrames()} frames`);
      $('developing').replaceChildren();
      devCanvases.clear();
      updateButtons();
      break;
    case 'detoked': {
      const res = pending.get(m.id);
      pending.delete(m.id);
      res?.(new Uint8ClampedArray(m.rgba));
      break;
    }
    case 'error':
      console.error(m.message);
      if (m.id !== undefined && pending.has(m.id)) { pending.get(m.id)(null); pending.delete(m.id); }
      if (modelState === 'loading') { modelState = 'idle'; loadPromise = null; loadReject?.(new Error(m.message)); }
      generating = false;
      setStatus('genStatus', `error: ${m.message}`);
      updateButtons();
      break;
  }
}

let loadResolve = null, loadReject = null;
function loadModel() {
  if (modelState === 'ready') return Promise.resolve();
  if (loadPromise) return loadPromise;
  modelState = 'loading';
  updateButtons();
  try { navigator.storage?.persist?.(); } catch { /* optional */ }
  loadPromise = new Promise((res, rej) => { loadResolve = res; loadReject = rej; });
  ensureWorker().postMessage({ type: 'init', device: $('device').value, threads: +$('threads').value });
  return loadPromise;
}

// ---------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------
async function generate() {
  if (generating) return;
  saveSettings();
  if ($('randSeed').checked) $('seed').value = Math.floor(Math.random() * 4294967295);
  const seed = (+$('seed').value) >>> 0;
  const n = Math.max(1, Math.min(500, +$('frames').value));
  const specs = scheduleFrames({
    text: $('prompt').value, frames: n, blend: $('blend').checked, drift: $('drift').value, seed,
  });
  lastJob = { seed, n };
  frames = new Array(n);
  planned = n;
  timeline = null;
  playPos = 0;
  renderer.reset();
  meltCache.clear();
  $('developing').replaceChildren();
  devCanvases.clear();
  $('strip').replaceChildren();
  $('result').hidden = true;
  $('empty').hidden = false;
  generating = true;
  updateButtons();
  setStatus('genStatus', modelState === 'ready' ? 'starting…' : 'loading model first…');
  try { await loadModel(); } catch (err) { generating = false; updateButtons(); setStatus('genStatus', `could not load model: ${err.message}`); return; }
  genStart = performance.now();
  worker.postMessage({
    type: 'generate',
    job: {
      frames: specs,
      batch: +$('batch').value,
      temperature: +$('temp').value,
      topk: +$('topk').value,
      cond: +$('cond').value,
      stick: +$('stick').value,
      freezeRows: +$('freeze').value,
    },
  });
  setStatus('genStatus', `decoding ${n} frame${n > 1 ? 's' : ''}… first ones take longest`);
}

let genStart = 0;
const countFrames = () => frames.reduce((c, f) => c + (f ? 1 : 0), 0);

function onFrame(m) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(m.rgba), 256, 256), 0, 0);
  frames[m.index] = { canvas: c, tokens: Int32Array.from(m.tokens) };
  devCanvases.get(m.index)?.remove();
  devCanvases.delete(m.index);
  $('empty').hidden = true;
  rebuildStrip();
  const per = m.elapsed / m.done;
  const left = (m.total - m.done) * per;
  $('genBar').style.width = `${((100 * m.done) / m.total).toFixed(1)}%`;
  setStatus('genStatus', `${m.done} / ${m.total} frames · ${per.toFixed(1)} s per frame · ~${fmtTime(left)} left`);
  if (m.done >= 4) { try { localStorage.setItem(SPEED_KEY, per.toFixed(2)); } catch { /* ignore */ } }
  timeline = null;
  updateButtons();
}

function fmtTime(s) {
  if (!isFinite(s)) return '?';
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

function drawDeveloping(m) {
  if (!tokenColors) return;
  const box = $('developing');
  m.frames.forEach((f, r) => {
    let c = devCanvases.get(f);
    if (!c) {
      c = document.createElement('canvas'); c.width = c.height = 16; c.title = `frame ${f + 1}`;
      devCanvases.set(f, c); box.append(c);
    }
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(16, 16);
    const t = m.tokens[r];
    for (let i = 0; i < 256; i++) {
      const j = i * 4;
      if (i < t.length) {
        const k = t[i] * 3;
        img.data[j] = tokenColors[k]; img.data[j + 1] = tokenColors[k + 1]; img.data[j + 2] = tokenColors[k + 2];
      } else { img.data[j] = img.data[j + 1] = img.data[j + 2] = 8; }
      img.data[j + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  });
  if (!countFrames()) {
    const frac = m.filled / 256;
    setStatus('genStatus', `decoding frame${m.frames.length > 1 ? 's' : ''} ${m.frames.map((f) => f + 1).join(', ')} · token ${m.filled}/256 · ${fmtTime((performance.now() - genStart) / 1000)} elapsed`);
    $('genBar').style.width = `${((100 * frac * m.frames.length) / Math.max(1, planned)).toFixed(1)}%`;
  }
}

function rebuildStrip() {
  const strip = $('strip');
  const have = [];
  frames.forEach((f, i) => f && have.push(i));
  if (strip.childElementCount === have.length) return;
  strip.replaceChildren(...have.map((i) => {
    const c = document.createElement('canvas');
    c.width = c.height = 56;
    c.getContext('2d').drawImage(frames[i].canvas, 0, 0, 56, 56);
    c.title = `frame ${i + 1}`;
    c.onclick = () => { playing = false; $('playBtn').innerHTML = '&#9654;'; seekToFrame(i); };
    c.dataset.i = i;
    return c;
  }));
}

// ---------------------------------------------------------------------------
// flip-book player
// ---------------------------------------------------------------------------
let timeline = null;
let playing = true;
let playPos = 0;
let lastTick = 0;

function currentTimeline() {
  if (timeline) return timeline;
  const have = [];
  frames.forEach((f, i) => f && have.push(i));
  const base = buildTimeline(have.length, { tweens: +$('tweens').value, stutter: fx.stutter, seed: lastJob?.seed || 1 });
  timeline = base.map((e) => ({ a: have[e.a], b: e.b === null ? null : have[e.b], t: e.t }));
  $('scrub').max = Math.max(0, timeline.length - 1);
  return timeline;
}

function meltKey(e) { return `${e.a}:${e.b}:${e.t.toFixed(4)}`; }
function getMelt(e) {
  if ($('tweenMode').value !== 'melt') return null;
  return meltCache.get(meltKey(e)) || null;
}

function meltTokens(a, b, t, seed) {
  // dissolve: tokens switch from frame a to frame b in a fixed random order
  const order = Array.from({ length: 256 }, (_, i) => i);
  const r = makeRng(seed);
  for (let i = 255; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  const out = Int32Array.from(a);
  const k = Math.round(t * 256);
  for (let i = 0; i < k; i++) out[order[i]] = b[order[i]];
  return out;
}

async function prepareMelts(onProgress) {
  if ($('tweenMode').value !== 'melt' || +$('tweens').value === 0) return;
  const need = currentTimeline().filter((e) => e.b !== null && !meltCache.has(meltKey(e)));
  const uniq = [...new Map(need.map((e) => [meltKey(e), e])).values()];
  if (uniq.length && modelState !== 'ready') await loadModel();
  let done = 0;
  for (const e of uniq) {
    const toks = meltTokens(frames[e.a].tokens, frames[e.b].tokens, e.t, e.a * 7919 + 1);
    const id = ++reqId;
    const rgba = await new Promise((res) => { pending.set(id, res); worker.postMessage({ type: 'detoke', id, tokens: toks }); });
    if (rgba) {
      const c = document.createElement('canvas'); c.width = c.height = 256;
      c.getContext('2d').putImageData(new ImageData(rgba, 256, 256), 0, 0);
      meltCache.set(meltKey(e), c);
    }
    onProgress?.(++done / uniq.length);
  }
}

function seekToFrame(fi) {
  const tl = currentTimeline();
  const k = tl.findIndex((e) => e.a === fi && e.b === null);
  if (k >= 0) { playPos = k; drawPlayer(); }
}

const playerCtx = $('player').getContext('2d', { willReadFrequently: true });
function drawPlayer() {
  const tl = currentTimeline();
  if (!tl.length) return;
  const k = Math.max(0, Math.min(tl.length - 1, Math.floor(playPos)));
  renderer.render(playerCtx, 512, tl[k], k, fx, (i) => frames[i].canvas, getMelt);
  $('scrub').value = k;
  $('frameNo').textContent = `${k + 1} / ${tl.length}`;
  const e = tl[k];
  for (const c of $('strip').children) c.classList.toggle('active', +c.dataset.i === e.a);
}

function tick(now) {
  requestAnimationFrame(tick);
  if (!countFrames()) return;
  const fps = +$('fps').value;
  if (!playing) return;
  if (now - lastTick < 1000 / fps) return;
  lastTick = now;
  const tl = currentTimeline();
  playPos = (Math.floor(playPos) + 1) % tl.length;
  if (playPos === 0) renderer.reset();
  drawPlayer();
}

// ---------------------------------------------------------------------------
// export
// ---------------------------------------------------------------------------
let exporting = false;
async function doExport() {
  if (exporting || !countFrames()) return;
  exporting = true; updateButtons();
  try {
    if ($('tweenMode').value === 'melt' && +$('tweens').value > 0) {
      await prepareMelts((p) => setStatus('exportStatus', `melting in-betweens… ${(p * 100).toFixed(0)}%`));
    }
    const tl = currentTimeline();
    const size = +$('outSize').value;
    const fps = +$('fps').value;
    let audio = null;
    if ($('audio').checked) {
      setStatus('exportStatus', 'rendering drone…');
      try { audio = await renderDrone(tl.length / fps, lastJob?.seed || 1, 0.5 + fx.flashes + fx.flicker * 0.3); } catch (err) { console.warn(err); }
    }
    const exportRenderer = new FxRenderer();
    const t0 = performance.now();
    const res = await exportVideo({
      width: size, height: size, fps, count: tl.length, audio,
      draw: (i, ctx) => exportRenderer.render(ctx, size, tl[i], i, fx, (j) => frames[j].canvas, getMelt),
      onProgress: (p) => setStatus('exportStatus', `encoding… ${(p * 100).toFixed(0)}%`),
    });
    if (!res) return;
    const url = URL.createObjectURL(res.blob);
    const v = $('resultVideo');
    if (v.src) URL.revokeObjectURL(v.src);
    v.src = url;
    const link = $('downloadLink');
    const slug = ($('prompt').value.split('\n')[0] || 'nightmare').toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40).replace(/^-|-$/g, '');
    link.href = url;
    link.download = `${slug || 'nightmare'}-${lastJob?.seed ?? 0}.${res.ext}`;
    link.textContent = `Download .${res.ext} (${(res.blob.size / 1048576).toFixed(1)} MB)`;
    $('result').hidden = false;
    setStatus('exportStatus', `${tl.length} frames · ${(tl.length / fps).toFixed(1)} s @ ${fps} fps · encoded in ${((performance.now() - t0) / 1000).toFixed(1)} s${res.audio ? ` · ${res.audio.toUpperCase()} audio` : ''}${res.ext !== 'mp4' ? ' · (MP4 unsupported here, saved WebM)' : ''}`);
  } catch (err) {
    console.error(err);
    setStatus('exportStatus', `export failed: ${err.message}`);
  } finally {
    exporting = false; updateButtons();
  }
}

async function doZip() {
  const files = [];
  const pad = String(frames.length).length;
  for (let i = 0; i < frames.length; i++) {
    if (!frames[i]) continue;
    const blob = await new Promise((res) => frames[i].canvas.toBlob(res, 'image/png'));
    files.push({ name: `frame_${String(i + 1).padStart(pad, '0')}.png`, data: new Uint8Array(await blob.arrayBuffer()) });
  }
  const promptTxt = new TextEncoder().encode(`${$('prompt').value}\n\nseed ${lastJob?.seed}\n`);
  files.push({ name: 'prompt.txt', data: promptTxt });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(makeZip(files));
  a.download = `frames-${lastJob?.seed ?? 0}.zip`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

// ---------------------------------------------------------------------------
// misc UI
// ---------------------------------------------------------------------------
function setStatus(id, text) { $(id).textContent = text; }

function updateButtons() {
  $('genBtn').disabled = generating || modelState === 'loading';
  $('genBtn').textContent = generating ? 'Generating…' : 'Generate';
  $('stopBtn').disabled = !generating;
  $('loadBtn').disabled = modelState !== 'idle';
  const have = countFrames() > 0;
  $('exportBtn').disabled = !have || exporting;
  $('zipBtn').disabled = !have;
}

function wire() {
  $('loadBtn').onclick = () => loadModel().catch((err) => setStatus('modelStatus', `failed: ${err.message}`));
  $('genBtn').onclick = generate;
  $('stopBtn').onclick = () => { worker?.postMessage({ type: 'cancel' }); setStatus('genStatus', 'stopping after the current step…'); };
  $('diceBtn').onclick = () => { $('prompt').value = nightmarePrompt(); saveSettings(); };
  $('storyBtn').onclick = () => { $('prompt').value = nightmareStory(); $('blend').checked = true; saveSettings(); };
  $('exportBtn').onclick = doExport;
  $('zipBtn').onclick = doZip;
  $('playBtn').onclick = () => { playing = !playing; $('playBtn').innerHTML = playing ? '&#10074;&#10074;' : '&#9654;'; };
  $('scrub').oninput = () => { playing = false; $('playBtn').innerHTML = '&#9654;'; playPos = +$('scrub').value; drawPlayer(); };
  for (const id of sliders) $(id).addEventListener('input', () => { readOutputs(); if (id === 'tweens') timeline = null; saveSettings(); });
  for (const id of ['drift', 'seed', 'device', 'blend', 'randSeed', 'audio', 'outSize', 'prompt']) $(id).addEventListener('change', saveSettings);
  $('tweenMode').addEventListener('change', async () => {
    saveSettings();
    if ($('tweenMode').value === 'melt' && countFrames() > 1 && !generating) {
      await prepareMelts((p) => setStatus('exportStatus', `melting in-betweens… ${(p * 100).toFixed(0)}%`));
      setStatus('exportStatus', '');
    }
  });
  $('preset').addEventListener('change', () => {
    const p = PRESETS[$('preset').value];
    if (p) { fx = { ...fx, ...p }; syncFxUI(); timeline = null; renderer.reset(); }
    saveSettings();
  });
  for (const k of FX_SLIDERS) {
    $(`fx-${k}`).addEventListener('input', () => {
      fx[k] = +$(`fx-${k}`).value; $(`fx-${k}-out`).textContent = fx[k].toFixed(2);
      $('preset').value = 'custom';
      if (k === 'stutter') timeline = null;
      saveSettings();
    });
  }
  $('fx-tone').addEventListener('change', () => { fx.tone = $('fx-tone').value; $('preset').value = 'custom'; saveSettings(); });
  window.addEventListener('beforeunload', (e) => { if (generating) { e.preventDefault(); e.returnValue = ''; } });
}

async function envInfo() {
  const bits = [];
  bits.push(window.crossOriginIsolated ? 'multi-threaded WASM available' : 'single-threaded WASM (no cross-origin isolation yet — reload once)');
  bits.push('gpu' in navigator ? 'WebGPU present' : 'no WebGPU');
  const codec = await canEncodeMp4(512, 512);
  bits.push(codec ? `H.264 encoder: ${codec}` : 'no WebCodecs H.264 (will record WebM/MP4 via MediaRecorder)');
  $('envInfo').textContent = bits.join(' · ');
}

buildFxUI();
loadSettings();
wire();
updateButtons();
envInfo();
requestAnimationFrame(tick);
