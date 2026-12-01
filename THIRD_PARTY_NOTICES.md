# Third-party notices

## Bundled code (in `vendor/` and the site root)

| Component | Version | License | Files |
|---|---|---|---|
| [onnxruntime-web](https://github.com/microsoft/onnxruntime) | 1.31.1 | MIT, Copyright (c) Microsoft Corporation | `vendor/ort/*` |
| [mp4-muxer](https://github.com/Vanilagy/mp4-muxer) | 5.2.2 | MIT, Copyright (c) 2023 Vanilagy | `vendor/mp4-muxer.mjs` (license: `vendor/mp4-muxer.LICENSE`) |
| [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) | 0.1.7 | MIT, Copyright (c) 2021 Guido Zuidhof | `coi-serviceworker.js` (license: `vendor/coi-serviceworker.LICENSE`) |

### MIT License (onnxruntime-web)

```
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Model weights (downloaded at runtime, not stored in this repository)

* **DALL·E Mini**: Boris Dayma, Suraj Patil, Pedro Cuenca, Khalid Saifullah, Tanishq Abraham,
  Phúc Lê Khắc, Luke Melas, Ritobrata Ghosh. Apache-2.0. https://huggingface.co/dalle-mini/dalle-mini
* **VQGAN** (Esser, Rombach & Ommer, "Taming Transformers"), as fine-tuned by the DALL·E Mini team:
  https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384
* **min-dalle** PyTorch port: Brett Kuprel. MIT. https://huggingface.co/kuprel/min-dalle
* **int8 safetensors**: fnmee/dalle-mini-js. Apache-2.0. https://huggingface.co/fnmee/dalle-mini-js
  (revision `d346a47b1878e54c675c189a797cb27293e33da1`)
