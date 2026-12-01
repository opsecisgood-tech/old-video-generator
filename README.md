# Old Video Generator

**Text → flip-book → `.mp4`, generated entirely in your browser with DALL·E Mini.**
Built for surreal, unsettling, horrifying short clips with that 2022-era AI look.

▶ **Live:** https://opsecisgood-tech.github.io/old-video-generator/

Type a prompt (or roll a random nightmare), pick up to **500 frames**, and the page
generates every frame with DALL·E Mini on your own CPU and RAM. Nothing is sent to a server.
It then plays the frames as a flip-book with old-film/VHS treatments and exports an
H.264 `.mp4`, with an optional generated drone soundtrack.

## How it works

```
prompt ──► BPE tokenizer ──► BART text encoder ──► per-layer cross-attention K/V
                                                        │
             ┌──────────────────────────────────────────┘
             ▼
  BART image decoder, KV-cached, 256 steps per frame ──► 16×16 VQGAN tokens
  (top-k sampling + classifier-free "super-conditioning",
   optional pull toward the previous frame's tokens)
             │
             ▼
  VQGAN decoder ──► 256×256 frame ──► flip-book + effects ──► WebCodecs H.264 ──► .mp4
```

* **Model:** [DALL·E Mini](https://huggingface.co/dalle-mini/dalle-mini) (≈0.4 B parameters) and its
  [VQGAN](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384), using the int8 weights published in
  [`fnmee/dalle-mini-js`](https://huggingface.co/fnmee/dalle-mini-js), which are derived from
  [min-dalle](https://huggingface.co/kuprel/min-dalle). The weights are downloaded once from Hugging Face
  (~465 MB) and kept in the browser's Cache Storage, so later visits load in seconds.
* **Runtime:** [onnxruntime-web](https://onnxruntime.ai/) (multi-threaded WebAssembly) in a Web Worker.
  The transformer runs on int8 matrices (`MatMulInteger`), so it fits in roughly 0.5 GB of RAM.
  If WebGPU is available, the VQGAN runs on the GPU; otherwise it runs on the CPU too.
* **No weights in this repo.** `models/*.onnx` are tiny graph files (about 450 KB in total). Their
  external-data entries point straight into the safetensors files on Hugging Face (pinned to one
  revision). `tools/build_graphs.py` regenerates them.
* **Multi-threading on GitHub Pages:** Pages can't send the COOP/COEP headers that `SharedArrayBuffer`
  needs, so `coi-serviceworker.js` adds them. On the very first visit the page reloads itself once.

## Using it

| Control | What it does |
|---|---|
| **Prompt** | One line per scene. Several lines make a "story", and the frames move through the scenes. |
| 🎲 Nightmare / 3-scene story | Random surreal-horror prompts from a built-in grammar. |
| **Blend scenes** | Frames between two scenes interpolate the text encoder output, so the images morph. |
| **Prompt drift** | `mutate` adds random creepy modifiers over time; `escalate` makes each stretch of the clip worse than the last. |
| **Frames** | 1–500 AI-generated images. |
| **Coherence** | 0 gives a completely new image every frame (chaotic flicker). 6–8 morphs one frame into the next. 10+ keeps the image and lets it slowly "boil". |
| **Freeze top rows** *(advanced)* | Copies the top N token rows from the previous frame, so only the lower part changes. |
| **Frames in parallel** *(advanced)* | Batch size. Higher is faster per frame but uses more RAM (about 100 MB per extra frame). |
| **Treatment** | Presets (old film, found footage, cursed VHS, nightmare, daguerreotype) and sliders for grain, flicker, scratches, chroma bleed, scanlines, ghosting, jitter, flash frames and stutter. |
| **In-betweens** | Adds 0–4 frames between AI frames: an instant crossfade, or a "token melt" that dissolves one frame's VQGAN tokens into the next and decodes the result. |
| **Export .mp4** | Encodes at 256/512/768 px at your chosen FPS. **Frames .zip** saves the raw PNGs plus the prompt. |

### Speed

Every frame is a full DALL·E Mini generation: 256 decoder steps plus a VQGAN decode. The
4-vCPU test machine (no GPU) took about **12 seconds per frame** with 4 frames in parallel.
A modern 8–16 core desktop is roughly 2–3× faster, and WebGPU makes the VQGAN step nearly free.
In practice:

* 24–48 frames: a few minutes.
* 500 frames: an hour or more on a typical CPU. You can **Stop** at any point and keep or export
  the frames you have.
* For long clips, generate fewer AI frames and add in-betweens.

### Browser support

Built and tested in Chromium (desktop Chrome/Edge recommended). It should also work in recent Firefox
and Safari, but those weren't tested. Phones will probably run out of memory. Without WebCodecs H.264,
the export falls back to `MediaRecorder` (MP4 where supported, otherwise WebM).

## Run locally

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000. The service worker handles cross-origin isolation on localhost as well.

## Rebuild the ONNX graphs

```bash
pip install -r tools/requirements.txt
python tools/build_graphs.py --out models            # reads safetensors headers from Hugging Face
```

`--weights <dir>` uses local copies of the `*.q8.safetensors` files instead.

## Layout

```
index.html, css/            the page
coi-serviceworker.js        adds COOP/COEP headers (enables WASM threads on GitHub Pages)
js/main.js                  UI, flip-book player, export
js/engine-worker.js         onnxruntime-web: weights download/cache, encoder, decoder loop, VQGAN
js/tokenizer.js             BPE tokenizer (port of min-dalle's)
js/prompts.js               nightmare prompt grammar + per-frame prompt schedule
js/fx.js                    film / VHS / nightmare effects and the playback timeline
js/video.js                 WebCodecs + mp4-muxer export, drone soundtrack
js/zip.js                   PNG frames zip
models/                     graph-only ONNX files + model.json (weight URLs, pinned revision)
tools/build_graphs.py       builds models/*.onnx
vendor/                     onnxruntime-web 1.31.1, mp4-muxer 5.2.2
```

## Credits

DALL·E Mini by Boris Dayma et al. (Apache-2.0) · VQGAN by Esser, Rombach & Ommer ·
min-dalle by Brett Kuprel (MIT) · int8 safetensors by fnmee/dalle-mini-js (Apache-2.0) ·
onnxruntime-web (MIT, Microsoft) · mp4-muxer (MIT, Vanilagy) · coi-serviceworker (MIT, Guido Zuidhof).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Generated imagery comes from a 2022 model trained on internet data. It can be biased, disturbing or
just plain wrong, which is partly the point.
