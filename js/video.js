// MP4 export: frames -> H.264 with WebCodecs, muxed by mp4-muxer.
// Optional procedurally generated "drone" soundtrack (AAC).
// Falls back to MediaRecorder (MP4 if the browser can, otherwise WebM).

import { Muxer, ArrayBufferTarget } from '../vendor/mp4-muxer.mjs';
import { makeRng } from './prompts.js';

const AVC_CANDIDATES = (w, h) => {
  const px = w * h;
  const lv = px <= 414720 ? ['1e', '1f'] : px <= 921600 ? ['1f', '20'] : ['28', '2a'];
  const out = [];
  for (const l of lv) out.push(`avc1.4200${l}`, `avc1.42e0${l}`, `avc1.4d00${l}`, `avc1.6400${l}`);
  return out;
};

export async function canEncodeMp4(w = 512, h = 512) {
  if (typeof VideoEncoder === 'undefined') return null;
  for (const codec of AVC_CANDIDATES(w, h)) {
    try {
      const s = await VideoEncoder.isConfigSupported({ codec, width: w, height: h, bitrate: 2e6, framerate: 12 });
      if (s.supported) return codec;
    } catch { /* keep trying */ }
  }
  return null;
}

/** Render an unsettling ambient drone, `seconds` long. Returns an AudioBuffer. */
export async function renderDrone(seconds, seed = 1, intensity = 0.7) {
  const sr = 48000;
  const len = Math.max(1, Math.ceil(seconds * sr));
  const ac = new OfflineAudioContext(2, len, sr);
  const r = makeRng(seed);
  const master = ac.createGain();
  master.gain.setValueAtTime(0, 0);
  master.gain.linearRampToValueAtTime(0.7, Math.min(2, seconds * 0.2));
  master.gain.setValueAtTime(0.7, Math.max(0, seconds - Math.min(2, seconds * 0.2)));
  master.gain.linearRampToValueAtTime(0, seconds);
  master.connect(ac.destination);

  // feedback delay as a cheap cavernous reverb
  const delay = ac.createDelay(2); delay.delayTime.value = 0.37 + r() * 0.2;
  const fb = ac.createGain(); fb.gain.value = 0.55;
  const wet = ac.createGain(); wet.gain.value = 0.35;
  delay.connect(fb); fb.connect(delay); delay.connect(wet); wet.connect(master);
  const bus = ac.createGain(); bus.connect(master); bus.connect(delay);

  // low detuned drone
  const base = 36 + r() * 24;
  const lp = ac.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 220; lp.Q.value = 6;
  const lfo = ac.createOscillator(); lfo.frequency.value = 0.07 + r() * 0.1;
  const lfoG = ac.createGain(); lfoG.gain.value = 160; lfo.connect(lfoG); lfoG.connect(lp.frequency); lfo.start();
  const dg = ac.createGain(); dg.gain.value = 0.22 * intensity; lp.connect(dg); dg.connect(bus);
  for (const [mult, det, type] of [[1, 0, 'sawtooth'], [1.006, 0, 'sawtooth'], [1.5, -7, 'triangle'], [0.5, 3, 'sine']]) {
    const o = ac.createOscillator(); o.type = type; o.frequency.value = base * mult; o.detune.value = det;
    o.connect(lp); o.start();
  }

  // breathing noise
  const nbuf = ac.createBuffer(1, sr * 2, sr);
  const nd = nbuf.getChannelData(0);
  for (let i = 0; i < nd.length; i++) nd[i] = r() * 2 - 1;
  const noise = ac.createBufferSource(); noise.buffer = nbuf; noise.loop = true;
  const bp = ac.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = 500 + r() * 400; bp.Q.value = 0.8;
  const ng = ac.createGain(); ng.gain.value = 0;
  for (let t = 0; t < seconds; t += 2 + r() * 3) {
    ng.gain.linearRampToValueAtTime(0.02 + 0.08 * r() * intensity, t + 1 + r());
    ng.gain.linearRampToValueAtTime(0.005, t + 2 + r() * 2);
  }
  noise.connect(bp); bp.connect(ng); ng.connect(bus); noise.start();

  // high "tinnitus" whine that swells in and out
  const whine = ac.createOscillator(); whine.frequency.value = 1400 + r() * 1800;
  const vib = ac.createOscillator(); vib.frequency.value = 4 + r() * 3;
  const vibG = ac.createGain(); vibG.gain.value = 9; vib.connect(vibG); vibG.connect(whine.frequency); vib.start();
  const wg = ac.createGain(); wg.gain.value = 0;
  wg.gain.linearRampToValueAtTime(0.012 * intensity, seconds * (0.4 + r() * 0.4));
  wg.gain.linearRampToValueAtTime(0, seconds);
  whine.connect(wg); wg.connect(bus); whine.start();

  // random metallic impacts
  const hits = Math.floor(seconds / 4 * intensity + r() * 2);
  for (let k = 0; k < hits; k++) {
    const t = 0.5 + r() * Math.max(0.1, seconds - 1);
    const src = ac.createBufferSource(); src.buffer = nbuf;
    const f = ac.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = 180 + r() * 2400; f.Q.value = 25 + r() * 40;
    const g = ac.createGain(); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.9 * intensity, t + 0.005);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.6 + r() * 1.5);
    src.connect(f); f.connect(g); g.connect(bus); src.start(t, r()); src.stop(t + 2.5);
  }
  return ac.startRendering();
}

/**
 * Encode `count` frames drawn by draw(i, ctx) into an MP4 Blob.
 * Returns { blob, mime, ext }.
 */
export async function exportVideo({ width, height, fps, count, draw, audio, onProgress, isCancelled }) {
  const codec = await canEncodeMp4(width, height);
  const canvas = document.createElement('canvas');
  canvas.width = width; canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!codec) return recordFallback({ canvas, ctx, fps, count, draw, onProgress, isCancelled });

  // AAC where the browser has it (Chrome, Edge, Safari), otherwise Opus-in-MP4.
  let audioCfg = null, audioMux = null;
  if (audio && typeof AudioEncoder !== 'undefined') {
    for (const [codec, mux] of [['mp4a.40.2', 'aac'], ['opus', 'opus']]) {
      const c = { codec, sampleRate: audio.sampleRate, numberOfChannels: audio.numberOfChannels, bitrate: 128000 };
      try { if ((await AudioEncoder.isConfigSupported(c)).supported) { audioCfg = c; audioMux = mux; break; } } catch { /* try next */ }
    }
  }

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: { codec: 'avc', width, height, frameRate: fps },
    audio: audioCfg ? { codec: audioMux, numberOfChannels: audioCfg.numberOfChannels, sampleRate: audioCfg.sampleRate } : undefined,
    fastStart: 'in-memory',
    firstTimestampBehavior: 'offset',
  });
  let failure = null;
  const venc = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (e) => { failure = e; },
  });
  venc.configure({
    codec, width, height, framerate: fps,
    bitrate: Math.round(Math.min(16e6, Math.max(1.5e6, width * height * fps * 0.6))),
    latencyMode: 'quality',
    avc: { format: 'avc' },
  });
  const dur = 1e6 / fps;
  for (let i = 0; i < count; i++) {
    if (failure) throw failure;
    if (isCancelled?.()) { venc.close(); return null; }
    draw(i, ctx);
    const frame = new VideoFrame(canvas, { timestamp: Math.round(i * dur), duration: Math.round(dur) });
    venc.encode(frame, { keyFrame: i % Math.max(1, Math.round(fps * 2)) === 0 });
    frame.close();
    while (venc.encodeQueueSize > 6) await new Promise((res) => setTimeout(res, 5));
    if (i % 4 === 0) { onProgress?.(i / count); await new Promise((res) => setTimeout(res, 0)); }
  }
  await venc.flush();
  venc.close();
  if (failure) throw failure;

  if (audioCfg) {
    const aenc = new AudioEncoder({ output: (chunk, meta) => muxer.addAudioChunk(chunk, meta), error: (e) => { failure = e; } });
    aenc.configure(audioCfg);
    const total = Math.min(audio.length, Math.round(count / fps * audio.sampleRate));
    const ch = audio.numberOfChannels, block = 4096;
    const chans = Array.from({ length: ch }, (_, c) => audio.getChannelData(c));
    for (let s = 0; s < total; s += block) {
      const n = Math.min(block, total - s);
      const data = new Float32Array(n * ch);
      for (let c = 0; c < ch; c++) data.set(chans[c].subarray(s, s + n), c * n);
      const ad = new AudioData({ format: 'f32-planar', sampleRate: audio.sampleRate, numberOfFrames: n, numberOfChannels: ch,
        timestamp: Math.round(s / audio.sampleRate * 1e6), data });
      aenc.encode(ad); ad.close();
    }
    await aenc.flush(); aenc.close();
    if (failure) throw failure;
  }
  muxer.finalize();
  onProgress?.(1);
  return { blob: new Blob([target.buffer], { type: 'video/mp4' }), mime: 'video/mp4', ext: 'mp4', audio: audioMux };
}

async function recordFallback({ canvas, ctx, fps, count, draw, onProgress, isCancelled }) {
  if (typeof MediaRecorder === 'undefined' || !canvas.captureStream) throw new Error('This browser cannot encode video (no WebCodecs or MediaRecorder).');
  const types = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  const mime = types.find((t) => MediaRecorder.isTypeSupported(t)) || '';
  const stream = canvas.captureStream(0);
  const track = stream.getVideoTracks()[0];
  const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 6e6 });
  const chunks = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const stopped = new Promise((res) => { rec.onstop = res; });
  rec.start();
  const t0 = performance.now();
  for (let i = 0; i < count; i++) {
    if (isCancelled?.()) break;
    draw(i, ctx);
    track.requestFrame?.();
    onProgress?.(i / count);
    const wait = t0 + ((i + 1) * 1000) / fps - performance.now();
    await new Promise((res) => setTimeout(res, Math.max(0, wait)));
  }
  rec.stop();
  await stopped;
  const type = (mime || 'video/webm').split(';')[0];
  return { blob: new Blob(chunks, { type }), mime: type, ext: type.includes('mp4') ? 'mp4' : 'webm' };
}
