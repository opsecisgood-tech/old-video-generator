// Inference worker: runs DALL·E Mini (BART encoder + KV-cached decoder) and
// the VQGAN detokenizer with onnxruntime-web, entirely in this browser tab.
//
// The ONNX graphs in /models hold no weights; their external-data entries
// point into the int8 safetensors files on Hugging Face, which are fetched
// once and kept in Cache Storage.

import { TextTokenizer } from './tokenizer.js';

const VENDOR = new URL('../vendor/ort/', import.meta.url).href;
const MODELS = new URL('../models/', import.meta.url).href;

const LAYERS = 12, H = 16, DH = 64, T = 64, IMG = 256, BOS = 16383;
const ROW = H * T * DH;           // floats per row of a cross K/V tensor
const CHUNK = 32;                 // decoder steps per session.run (Loop trip count)

let ort = null;
let cfg = null;
let tok = null;
let sess = {};
let uncond = null;                // cached unconditional cross K/V (1 row)
const condCache = new Map();      // prompt text -> cross K/V (1 row)
let cancelled = false;
let backendInfo = {};
// onnxruntime sessions must not run concurrently; serialise every run.
let chain = Promise.resolve();
const locked = (fn) => { const p = chain.then(fn, fn); chain = p.catch(() => {}); return p; };

const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const status = (text) => post({ type: 'status', text });

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') await init(m);
    else if (m.type === 'generate') { cancelled = false; await generate(m.job); }
    else if (m.type === 'detoke') await detokeOnly(m);
    else if (m.type === 'cancel') cancelled = true;
  } catch (err) {
    console.error(err);
    post({ type: 'error', message: String(err && err.message || err), id: m.id });
  }
};

// ---------------------------------------------------------------------------
// downloads + cache
// ---------------------------------------------------------------------------
async function fetchCached(url, label, expected) {
  let cache = null;
  try { cache = await caches.open('old-video-generator-weights-v1'); } catch { /* no Cache Storage */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      if (!expected || buf.byteLength === expected) {
        post({ type: 'download', label, loaded: buf.byteLength, total: buf.byteLength, cached: true });
        return buf;
      }
      await cache.delete(url);
    }
  }
  const res = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!res.ok) throw new Error(`download failed (${res.status}) for ${label}`);
  const total = Number(res.headers.get('content-length')) || expected || 0;
  const reader = res.body.getReader();
  let buf = new Uint8Array(total || 1 << 20), loaded = 0, lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.byteLength > buf.byteLength) {
      const bigger = new Uint8Array(Math.max(buf.byteLength * 2, loaded + value.byteLength));
      bigger.set(buf.subarray(0, loaded)); buf = bigger;
    }
    buf.set(value, loaded); loaded += value.byteLength;
    const now = performance.now();
    if (now - lastPost > 150) { lastPost = now; post({ type: 'download', label, loaded, total }); }
  }
  if (loaded !== buf.byteLength) buf = buf.slice(0, loaded);
  if (expected && loaded !== expected) throw new Error(`${label}: expected ${expected} bytes, got ${loaded}`);
  post({ type: 'download', label, loaded, total: loaded });
  if (cache) {
    try { await cache.put(url, new Response(buf, { headers: { 'content-type': 'application/octet-stream' } })); }
    catch (err) { console.warn('could not cache', label, err); }
  }
  return buf;
}

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------
async function init(m) {
  cfg = await (await fetch(MODELS + 'model.json')).json();
  const base = `https://huggingface.co/${cfg.repo}/resolve/${cfg.revision}/`;
  const wantGpu = m.device !== 'cpu' && 'gpu' in navigator;
  let gpuOk = false;
  if (wantGpu) {
    try { gpuOk = !!(await navigator.gpu.requestAdapter()); } catch { gpuOk = false; }
  }
  const threads = self.crossOriginIsolated ? Math.max(1, m.threads | 0) : 1;
  status(gpuOk ? 'loading onnxruntime (WebGPU + WASM)…' : 'loading onnxruntime (WASM)…');
  // One build for everything: the WebGPU bundle also contains the regular
  // multi-threaded WASM CPU backend (and decodes on CPU just as fast).
  ort = await import(VENDOR + 'ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = VENDOR;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';

  status('downloading tokenizer…');
  const [vocab, merges, colors] = await Promise.all([
    fetchCached(base + 'vocab.json', 'vocab.json'),
    fetchCached(base + 'merges.txt', 'merges.txt'),
    fetchCached(base + 'token_colors.bin', 'token_colors.bin'),
  ]);
  const dec = new TextDecoder();
  tok = new TextTokenizer(JSON.parse(dec.decode(vocab)), dec.decode(merges));
  post({ type: 'colors', colors: colors.slice().buffer });

  const files = {};
  for (const [name, size] of Object.entries(cfg.files)) {
    status(`downloading ${name} (${(size / 1048576).toFixed(0)} MB, cached after the first time)…`);
    files[name] = await fetchCached(base + name, name, size);
  }
  const graph = async (n) => new Uint8Array(await (await fetch(MODELS + n)).arrayBuffer());
  const opts = (eps, ext) => ({
    executionProviders: eps,
    graphOptimizationLevel: 'all',
    externalData: ext.map((p) => ({ path: p, data: files[p] })),
  });

  status('building text encoder…');
  sess.enc = await ort.InferenceSession.create(await graph('encoder.onnx'),
    opts(['wasm'], ['encoder.q8.safetensors', 'decoder.q8.safetensors']));
  status('building image-token decoder…');
  sess.dec = await ort.InferenceSession.create(await graph('decoder.onnx'),
    opts(['wasm'], ['decoder.q8.safetensors']));
  status('building VQGAN…');
  let vqBackend = 'wasm';
  if (gpuOk) {
    try {
      sess.vq = await ort.InferenceSession.create(await graph('detoker.onnx'),
        opts(['webgpu', 'wasm'], ['detoker.q8.safetensors']));
      vqBackend = 'webgpu';
    } catch (err) {
      console.warn('WebGPU VQGAN failed, falling back to WASM', err);
    }
  }
  if (!sess.vq) {
    sess.vq = await ort.InferenceSession.create(await graph('detoker.onnx'),
      opts(['wasm'], ['detoker.q8.safetensors']));
  }
  for (const k of Object.keys(files)) files[k] = null;  // let the downloads be GC'd

  status('warming up…');
  uncond = await encodeText(null);
  backendInfo = { threads, isolated: self.crossOriginIsolated, vq: vqBackend, transformer: 'wasm-int8' };
  post({ type: 'ready', info: backendInfo });
}

// ---------------------------------------------------------------------------
// text -> cross-attention K/V (one row)
// ---------------------------------------------------------------------------
async function encodeText(text) {
  const ids = new BigInt64Array(T).fill(1n);
  if (text === null) { ids[0] = 0n; ids[1] = 2n; }        // [<s>, </s>, pad…] = unconditional
  else tok.tokenize(text, T).forEach((v, i) => { ids[i] = BigInt(v); });
  const out = await locked(() => sess.enc.run({ text_tokens: new ort.Tensor('int64', ids, [1, T]) }));
  const r = { k: [], v: [], bias: out.cross_bias.data.slice() };
  for (let l = 0; l < LAYERS; l++) {
    r.k.push(out[`cross_k_${l}`].data.slice());
    r.v.push(out[`cross_v_${l}`].data.slice());
  }
  return r;
}

async function condFor(text) {
  const key = text.trim();
  if (condCache.has(key)) {
    const v = condCache.get(key); condCache.delete(key); condCache.set(key, v);   // LRU touch
    return v;
  }
  const v = await encodeText(key);
  condCache.set(key, v);
  while (condCache.size > 8) condCache.delete(condCache.keys().next().value);
  return v;
}

// ---------------------------------------------------------------------------
// seeded randomness (mulberry32) so a frame's seed fully decides its tokens
// ---------------------------------------------------------------------------
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------
function appendAxis2(a, aP, b, bP, rows) {
  // a: [rows, aP, DH] (rows = R*H), b: [rows, bP, DH] -> [rows, aP+bP, DH]
  const P = aP + bP, out = new Float32Array(rows * P * DH);
  for (let i = 0; i < rows; i++) {
    out.set(a.subarray(i * aP * DH, (i + 1) * aP * DH), i * P * DH);
    out.set(b.subarray(i * bP * DH, (i + 1) * bP * DH), i * P * DH + aP * DH);
  }
  return out;
}

async function generate(job) {
  const N = job.frames.length;
  const I = Math.max(1, Math.min(job.batch | 0, 8, N));
  const coherent = job.stick > 0 || job.freezeRows > 0;
  // Batches of frame indices. Coherent mode splits the clip into I segments
  // that advance in parallel, so each frame can follow the previous frame of
  // its own segment while all rows still share one batched decoder pass.
  const batches = [];
  if (coherent && I > 1) {
    const L = Math.ceil(N / I);
    for (let k = 0; k < L; k++) {
      const b = [];
      for (let r = 0; r < I; r++) if (r * L + k < N) b.push(r * L + k);
      batches.push(b);
    }
  } else {
    for (let s = 0; s < N; s += I) batches.push(Array.from({ length: Math.min(I, N - s) }, (_, j) => s + j));
  }
  const tokensOf = new Map();         // frame index -> Int32Array(256)
  const prevOf = (f) => {
    if (!coherent) return null;
    if (I > 1) { const L = Math.ceil(N / I); if (f % L === 0) return job.seedTokens || null; }
    else if (f === 0) return job.seedTokens || null;
    return tokensOf.get(f - 1) || null;
  };

  const t0 = performance.now();
  let doneFrames = 0;
  for (let bi = 0; bi < batches.length; bi++) {
    if (cancelled) break;
    const rows = batches[bi];
    const n = rows.length, R = 2 * n;

    // --- cross attention inputs: rows [0,n) unconditional, [n,2n) prompts ---
    const conds = [];
    for (const f of rows) {
      const spec = job.frames[f];
      const a = await condFor(spec.a);
      if (spec.b && spec.t > 0) {
        const b = await condFor(spec.b);
        conds.push({ a, b, t: spec.t });
      } else conds.push({ a, b: null, t: 0 });
    }
    const feeds = {};
    const bias = new Float32Array(R * T);
    for (let r = 0; r < n; r++) bias.set(uncond.bias, r * T);
    conds.forEach((c, r) => {
      for (let j = 0; j < T; j++) {
        const ok = c.a.bias[j] === 0 || (c.b && c.b.bias[j] === 0);
        bias[(n + r) * T + j] = ok ? 0 : -1e12;
      }
    });
    feeds.cross_bias = new ort.Tensor('float32', bias, [R, 1, 1, T]);
    for (const kind of ['k', 'v']) {
      for (let l = 0; l < LAYERS; l++) {
        const buf = new Float32Array(R * ROW);
        for (let r = 0; r < n; r++) buf.set(uncond[kind][l], r * ROW);
        conds.forEach((c, r) => {
          const off = (n + r) * ROW, A = c.a[kind][l];
          if (!c.b) buf.set(A, off);
          else {
            const B = c.b[kind][l], t = c.t, u = 1 - t;
            for (let i = 0; i < ROW; i++) buf[off + i] = u * A[i] + t * B[i];
          }
        });
        feeds[`cross_${kind}_${l}`] = new ort.Tensor('float32', buf, [R, H, T, DH]);
      }
    }

    // --- autoregressive decoding, CHUNK steps per run ---
    const rands = rows.map((f) => rng(job.frames[f].seed));
    const prevs = rows.map((f) => prevOf(f));
    const freezeN = Math.min(IMG, (job.freezeRows | 0) * 16);
    const out = rows.map(() => new Int32Array(IMG));
    let past = {}, P = 1;
    for (const kind of ['k', 'v']) for (let l = 0; l < LAYERS; l++) past[`${kind}${l}`] = new Float32Array(R * H * DH);
    let tok0 = new BigInt64Array(n).fill(BigInt(BOS));
    // the logit bonus is scaled with guidance, since guidance scales the logits
    const params = new ort.Tensor('float32', Float32Array.from([job.temperature, job.cond, job.stick * Math.max(1, job.cond) / 16]), [3]);
    const topk = new ort.Tensor('int64', BigInt64Array.from([BigInt(job.topk)]), [1]);
    for (let pos = 0; pos < IMG; pos += CHUNK) {
      if (cancelled) break;
      const S = Math.min(CHUNK, IMG - pos);
      const rand = new Float32Array(S * n), force = new BigInt64Array(S * n), prev = new BigInt64Array(S * n);
      for (let s = 0; s < S; s++) {
        for (let r = 0; r < n; r++) {
          rand[s * n + r] = rands[r]();
          const p = prevs[r];
          const want = p ? p[pos + s] : -1;
          prev[s * n + r] = BigInt(want);
          force[s * n + r] = BigInt(p && pos + s < freezeN ? want : -1);
        }
      }
      const pastBias = new Float32Array(P); pastBias[0] = -1e12;
      const f = {
        ...feeds,
        tok0: new ort.Tensor('int64', tok0, [n]),
        pos0: new ort.Tensor('int64', BigInt64Array.from([BigInt(pos)]), []),
        steps: new ort.Tensor('int64', BigInt64Array.from([BigInt(S)]), []),
        rand: new ort.Tensor('float32', rand, [S, n]),
        force: new ort.Tensor('int64', force, [S, n]),
        prev: new ort.Tensor('int64', prev, [S, n]),
        params, topk,
        past_bias: new ort.Tensor('float32', pastBias, [P]),
      };
      for (const kind of ['k', 'v']) for (let l = 0; l < LAYERS; l++) {
        f[`past_${kind}_${l}`] = new ort.Tensor('float32', past[`${kind}${l}`], [R, H, P, DH]);
      }
      const res = await locked(() => sess.dec.run(f));
      const toks = res.tokens.data;                       // BigInt64Array [S, n]
      for (let s = 0; s < S; s++) for (let r = 0; r < n; r++) out[r][pos + s] = Number(toks[s * n + r]);
      tok0 = toks.slice((S - 1) * n, S * n);
      if (pos + S < IMG) {
        for (const kind of ['k', 'v']) for (let l = 0; l < LAYERS; l++) {
          past[`${kind}${l}`] = appendAxis2(past[`${kind}${l}`], P, res[`chunk_${kind}_${l}`].data, S, R * H);
        }
        P += S;
      }
      for (const k in res) res[k].dispose?.();
      post({ type: 'tokens', frames: rows, filled: pos + S, tokens: out.map((a) => a.slice(0, pos + S)) });
    }
    past = null;
    if (cancelled) break;

    // --- VQGAN: tokens -> pixels, one image at a time to keep memory flat ---
    for (let r = 0; r < n; r++) {
      tokensOf.set(rows[r], out[r]);
      const rgba = await detoke(out[r]);
      doneFrames++;
      const elapsed = (performance.now() - t0) / 1000;
      post({ type: 'frame', index: rows[r], rgba: rgba.buffer, tokens: out[r].slice(),
        done: doneFrames, total: N, elapsed }, [rgba.buffer]);
    }
  }
  post({ type: 'finished', cancelled, done: doneFrames, total: N });
}

async function detoke(tokens) {
  const ids = new BigInt64Array(IMG);
  for (let i = 0; i < IMG; i++) ids[i] = BigInt(tokens[i]);
  const res = await locked(() => sess.vq.run({ image_tokens: new ort.Tensor('int64', ids, [1, IMG]) }));
  const rgb = res.rgb.data;
  const rgba = new Uint8ClampedArray(256 * 256 * 4);
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    rgba[j] = rgb[i]; rgba[j + 1] = rgb[i + 1]; rgba[j + 2] = rgb[i + 2]; rgba[j + 3] = 255;
  }
  res.rgb.dispose?.();
  return rgba;
}

// Decode arbitrary token grids (used for "melt" in-between frames).
async function detokeOnly(m) {
  const rgba = await detoke(m.tokens);
  post({ type: 'detoked', id: m.id, rgba: rgba.buffer }, [rgba.buffer]);
}
