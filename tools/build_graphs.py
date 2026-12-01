#!/usr/bin/env python3
"""
Build the three ONNX graphs the browser runs:

  models/encoder.onnx   text tokens -> per-layer cross-attention keys/values
  models/decoder.onnx   KV-cached DALL-E Mini image-token decoder, with an
                        in-graph Loop that samples N tokens per run
  models/detoker.onnx   VQGAN decoder: 16x16 image tokens -> 256x256 RGB

The graphs contain *no weights*. Every weight is an ONNX "external data"
reference that points straight into the int8 safetensors files published at
https://huggingface.co/fnmee/dalle-mini-js (DALL-E Mini by Boris Dayma et al.,
Apache-2.0, in the PyTorch layout of kuprel/min-dalle). The browser downloads
those files once from Hugging Face and hands them to onnxruntime-web, so the
repository stays tiny.

Weight handling (all of it is constant-folded once, when the session loads):
  * int8 linear weights [out, in] are transposed in-graph to [in, out] and fed
    to MatMulInteger together with per-row int8-quantised activations, so the
    transformer runs on int8 in RAM (~440 MB instead of ~1.7 GB in fp32).
  * VQGAN conv kernels are dequantised (int8 * per-channel scale) to fp32.
  * fp16 tensors are cast to fp32.

Usage:
    pip install onnx numpy
    python tools/build_graphs.py --out models [--weights <dir with *.q8.safetensors>]
Only the safetensors *headers* are needed (offsets/shapes/dtypes); without
--weights they are fetched from Hugging Face with HTTP range requests.
"""
import argparse
import json
import os
import struct

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

H = 16          # attention heads
D = 1024        # model width
DH = D // H     # head width
TEXT_LEN = 64
IMG_LEN = 256
IMG_VOCAB = 16384
LAYERS = 12
OPSET = 21

DTYPES = {"I8": T.INT8, "F16": T.FLOAT16, "F32": T.FLOAT}


HF_REPO = "fnmee/dalle-mini-js"
HF_REVISION = "d346a47b1878e54c675c189a797cb27293e33da1"


def read_header(weights_dir, fname):
    """Return (header dict, absolute offset where tensor data starts).

    Reads a local safetensors file if present, otherwise fetches just the
    header from Hugging Face with two HTTP range requests."""
    path = os.path.join(weights_dir or "", fname)
    if weights_dir and os.path.exists(path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
    else:
        import urllib.request
        url = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{fname}"

        def get(a, b):
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req) as r:
                return r.read()
        n = struct.unpack("<Q", get(0, 7))[0]
        hdr = json.loads(get(8, 8 + n - 1))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


class Graph:
    """Tiny helper around onnx.helper for writing graphs by hand."""

    def __init__(self, files, weights_dir):
        self.nodes = []
        self.prep = []   # weight preparation (constant-folded at load), always top level
        self.inits = {}
        self.consts = {}
        self.n = 0
        self.files = {}
        for key, fname in files.items():
            hdr, start = read_header(weights_dir, fname)
            self.files[key] = (fname, hdr, start)
        self.cache = {}

    # -- naming / constants -------------------------------------------------
    def tmp(self, hint="t"):
        self.n += 1
        return f"{hint}_{self.n}"

    def const(self, value, dtype=np.float32):
        arr = np.asarray(value, dtype=dtype)
        key = (arr.dtype.str, arr.shape, arr.tobytes())
        if key in self.consts:
            return self.consts[key]
        name = self.tmp("c")
        self.inits[name] = nh.from_array(arr, name)
        self.consts[key] = name
        return name

    def op(self, op_type, inputs, n_out=1, hint=None, domain=None, prep=False, **attrs):
        outs = [self.tmp(hint or op_type.lower()) for _ in range(n_out)]
        node = h.make_node(op_type, inputs, outs, **attrs)
        if domain:
            node.domain = domain
        (self.prep if prep else self.nodes).append(node)
        return outs[0] if n_out == 1 else outs

    def wop(self, op_type, inputs, **attrs):
        """An op on constant weights: emitted at top level so it folds once."""
        return self.op(op_type, inputs, hint="w", prep=True, **attrs)

    # -- external weights -----------------------------------------------------
    def raw(self, key, name):
        """Initializer that points into a safetensors file (no data copied)."""
        cache_key = ("raw", key, name)
        if cache_key in self.cache:
            return self.cache[cache_key]
        fname, hdr, start = self.files[key]
        info = hdr[name]
        b, e = info["data_offsets"]
        t = onnx.TensorProto()
        t.name = f"{key}:{name}"
        t.data_type = DTYPES[info["dtype"]]
        t.dims.extend(info["shape"])
        t.data_location = onnx.TensorProto.EXTERNAL
        for k, v in (("location", fname), ("offset", str(start + b)), ("length", str(e - b))):
            entry = t.external_data.add()
            entry.key, entry.value = k, v
        self.inits[t.name] = t
        self.cache[cache_key] = t.name
        return t.name

    def dtype_of(self, key, name):
        return self.files[key][1][name]["dtype"]

    def has(self, key, name):
        return name in self.files[key][1]

    def f32(self, key, name):
        """Tensor as float32 (fp16 -> fp32 cast is constant-folded)."""
        cache_key = ("f32", key, name)
        if cache_key not in self.cache:
            r = self.raw(key, name)
            if self.dtype_of(key, name) != "F32":
                r = self.wop("Cast", [r], to=T.FLOAT)
            self.cache[cache_key] = r
        return self.cache[cache_key]

    def dequant(self, key, name):
        """int8 tensor with per-output-channel scale -> float32 (folded)."""
        cache_key = ("dq", key, name)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if self.dtype_of(key, name) != "I8":
            out = self.f32(key, name)
        else:
            shape = self.files[key][1][name]["shape"]
            q = self.wop("Cast", [self.raw(key, name)], to=T.FLOAT)
            s = self.raw(key, name + ".scale")
            s = self.wop("Reshape", [s, self.const([shape[0]] + [1] * (len(shape) - 1), np.int64)])
            out = self.wop("Mul", [q, s])
        self.cache[cache_key] = out
        return out

    def qlinear_weights(self, key, names):
        """Transposed int8 weight [in, sum(out)] and fp32 scale [sum(out)]
        for one or more fused linear layers that share an input."""
        cache_key = ("ql", key, tuple(names))
        if cache_key in self.cache:
            return self.cache[cache_key]
        ws = [self.wop("Transpose", [self.raw(key, n)], perm=[1, 0]) for n in names]
        ss = [self.raw(key, n + ".scale") for n in names]
        w = ws[0] if len(ws) == 1 else self.wop("Concat", ws, axis=1)
        s = ss[0] if len(ss) == 1 else self.wop("Concat", ss, axis=0)
        self.cache[cache_key] = (w, s)
        return w, s

    # -- layers -----------------------------------------------------------
    def quant_rows(self, x):
        """Per-row symmetric int8 quantisation, stored as uint8 with zero point 128.
        Returns (uint8 tensor, per-row scale [...,1])."""
        a = self.op("Abs", [x])
        m = self.op("ReduceMax", [a, self.const([-1], np.int64)], keepdims=1)
        m = self.op("Max", [m, self.const(1e-8)])
        s = self.op("Div", [m, self.const(127.0)], hint="xs")
        q = self.op("Div", [x, s])
        q = self.op("Round", [q])
        q = self.op("Add", [q, self.const(128.0)])
        q = self.op("Cast", [q], to=T.UINT8, hint="xq")
        return q, s

    def linear(self, x, key, names, xq=None):
        """y = x @ W^T for int8 W (one or several fused layers). Returns list of outputs."""
        w, s = self.qlinear_weights(key, names)
        if xq is None:
            xq = self.quant_rows(x)
        q, xs = xq
        y = self.op("MatMulInteger", [q, w, self.const(128, np.uint8)])
        y = self.op("Cast", [y], to=T.FLOAT)
        y = self.op("Mul", [y, xs])
        y = self.op("Mul", [y, s], hint="lin")
        if len(names) == 1:
            return [y]
        sizes = [self.files[key][1][n]["shape"][0] for n in names]
        return self.op("Split", [y, self.const(sizes, np.int64)], n_out=len(names), axis=-1, hint="lin")

    def layernorm(self, x, key, prefix, eps=1e-5):
        return self.op("LayerNormalization",
                       [x, self.f32(key, prefix + ".weight"), self.f32(key, prefix + ".bias")],
                       axis=-1, epsilon=eps, hint="ln")

    def gelu(self, x):
        e = self.op("Div", [x, self.const(np.sqrt(2.0))])
        e = self.op("Erf", [e])
        e = self.op("Add", [e, self.const(1.0)])
        e = self.op("Mul", [x, e])
        return self.op("Mul", [e, self.const(0.5)], hint="gelu")

    def glu(self, x, key, prefix):
        z = self.layernorm(x, key, prefix + ".ln0")
        w, v = self.linear(z, key, [prefix + ".fc0.weight", prefix + ".fc1.weight"])
        z = self.op("Mul", [self.gelu(w), v])
        z = self.layernorm(z, key, prefix + ".ln1")
        return self.linear(z, key, [prefix + ".fc2.weight"])[0]

    def embed_q8(self, ids, key, name):
        """Gather rows of an int8 embedding table and dequantise them."""
        rows = self.op("Gather", [self.raw(key, name), ids], axis=0)
        rows = self.op("Cast", [rows], to=T.FLOAT)
        sc = self.op("Gather", [self.raw(key, name + ".scale"), ids], axis=0)
        sc = self.op("Unsqueeze", [sc, self.const([-1], np.int64)])
        return self.op("Mul", [rows, sc], hint="emb")

    def heads(self, x, rows_shape):
        """[R, S, D] -> [R, H, S, DH]."""
        x = self.op("Reshape", [x, self.const(rows_shape + [H, DH], np.int64)])
        return self.op("Transpose", [x], perm=[0, 2, 1, 3])

    # -- export -------------------------------------------------------------
    def model(self, inputs, outputs, name):
        g = h.make_graph(self.prep + self.nodes, name, inputs, outputs, list(self.inits.values()))
        m = h.make_model(g, opset_imports=[h.make_opsetid("", OPSET), h.make_opsetid("com.microsoft", 1)],
                         producer_name="old-video-generator")
        m.ir_version = 10
        return m


def vi(name, dtype, shape):
    return h.make_tensor_value_info(name, dtype, shape)


# ---------------------------------------------------------------------------
# Encoder: text tokens -> cross-attention K/V for each decoder layer
# ---------------------------------------------------------------------------
def build_encoder(wdir):
    g = Graph({"enc": "encoder.q8.safetensors", "dec": "decoder.q8.safetensors"}, wdir)
    tokens = "text_tokens"  # int64 [B, 64]; 1 = padding
    mask = g.op("Equal", [tokens, g.const(1, np.int64)])
    bias = g.op("Where", [mask, g.const(-1e12), g.const(0.0)])
    bias = g.op("Unsqueeze", [bias, g.const([1, 2], np.int64)])  # [B,1,1,64]
    g.nodes.append(h.make_node("Identity", [bias], ["cross_bias"]))

    x = g.embed_q8(tokens, "enc", "embed_tokens.weight")
    x = g.op("Add", [x, g.f32("enc", "embed_positions.weight")])
    x = g.layernorm(x, "enc", "layernorm_embedding")
    for l in range(LAYERS):
        p = f"layers.{l}"
        r = x
        z = g.layernorm(x, "enc", p + ".pre_self_attn_layer_norm")
        q, k, v = g.linear(z, "enc", [p + f".self_attn.{n}_proj.weight" for n in "qkv"])
        q, k, v = (g.heads(t, [-1, TEXT_LEN]) for t in (q, k, v))
        s = g.op("FusedMatMul", [q, k], domain="com.microsoft", transA=0, transB=1, alpha=1.0 / np.sqrt(DH))
        s = g.op("Add", [s, bias])
        s = g.op("Softmax", [s], axis=-1)
        o = g.op("MatMul", [s, v])
        o = g.op("Transpose", [o], perm=[0, 2, 1, 3])
        o = g.op("Reshape", [o, g.const([-1, TEXT_LEN, D], np.int64)])
        o = g.linear(o, "enc", [p + ".self_attn.out_proj.weight"])[0]
        o = g.layernorm(o, "enc", p + ".self_attn_layer_norm")
        x = g.op("Add", [r, o])
        x = g.op("Add", [x, g.glu(x, "enc", p + ".glu")])
    x = g.layernorm(x, "enc", "final_ln")

    outputs = [vi("cross_bias", T.FLOAT, ["B", 1, 1, TEXT_LEN])]
    xq = g.quant_rows(x)
    for l in range(LAYERS):
        p = f"layers.{l}.encoder_attn"
        k, v = g.linear(x, "dec", [p + ".k_proj.weight", p + ".v_proj.weight"], xq=xq)
        for nm, t in (("k", k), ("v", v)):
            g.nodes.append(h.make_node("Identity", [g.heads(t, [-1, TEXT_LEN])], [f"cross_{nm}_{l}"]))
            outputs.append(vi(f"cross_{nm}_{l}", T.FLOAT, ["B", H, TEXT_LEN, DH]))
    return g.model([vi("text_tokens", T.INT64, ["B", TEXT_LEN])], outputs, "dalle_mini_encoder")


# ---------------------------------------------------------------------------
# Decoder: a Loop that runs `steps` KV-cached decoder steps and samples a
# token at each one, entirely inside onnxruntime (no per-step JS round trip).
#
# Rows: R = 2*I. Rows [0, I) are unconditioned, rows [I, 2I) conditioned on
# the prompt (classifier-free "super-conditioning", as in min-dalle).
# The KV cache from earlier chunks comes in as past_{k,v}_l [R,H,P,DH]; its
# slot 0 is a dummy that past_bias masks out, so P >= 1 always.
# The Loop carries only this chunk's keys/values, so per-step memory traffic
# stays small; the chunk's K/V are returned for the caller to append.
# ---------------------------------------------------------------------------
def build_decoder(wdir):
    g = Graph({"dec": "decoder.q8.safetensors"}, wdir)

    # values computed once per run, outside the loop
    temp = g.op("Gather", ["params", g.const(0, np.int64)], axis=0)
    cond_f = g.op("Gather", ["params", g.const(1, np.int64)], axis=0)
    stick = g.op("Gather", ["params", g.const(2, np.int64)], axis=0)
    vocab_range = g.const(np.arange(IMG_VOCAB, dtype=np.int64)[None, :], np.int64)
    n_img = g.op("Shape", ["tok0"])  # [1] = I
    zero_kv_shape = g.op("Concat", [g.op("Mul", [n_img, g.const([2], np.int64)]),
                                    g.const([H, 0, DH], np.int64)], axis=0)
    empty_kv = g.op("ConstantOfShape", [zero_kv_shape],
                    value=h.make_tensor("v", T.FLOAT, [1], [0.0]))
    pos_table = g.f32("dec", "embed_positions.weight")

    # The loop body writes into a separate node list.
    outer_nodes = g.nodes
    g.nodes = []
    it, cond_in, tok = "it", "cond_in", "tok_in"
    ck_in = [f"ck_in_{l}" for l in range(LAYERS)]
    cv_in = [f"cv_in_{l}" for l in range(LAYERS)]

    pos = g.op("Add", ["pos0", it])
    tok2 = g.op("Concat", [tok, tok], axis=0)                       # [R]
    x = g.embed_q8(tok2, "dec", "embed_tokens.weight")               # [R, D]
    x = g.op("Add", [x, g.op("Gather", [pos_table, pos], axis=0)])
    x = g.layernorm(x, "dec", "layernorm_embedding")
    ck_out, cv_out = [], []
    inv = 1.0 / np.sqrt(DH)
    for l in range(LAYERS):
        p = f"layers.{l}"
        # self attention
        r = x
        z = g.layernorm(x, "dec", p + ".pre_self_attn_layer_norm")
        q, k, v = g.linear(z, "dec", [p + f".self_attn.{n}_proj.weight" for n in "qkv"])
        hs = g.const([-1, H, 1, DH], np.int64)
        q, k, v = (g.op("Reshape", [t, hs]) for t in (q, k, v))     # [R,H,1,DH]
        ck = g.op("Concat", [ck_in[l], k], axis=2, hint=f"ck{l}")
        cv = g.op("Concat", [cv_in[l], v], axis=2, hint=f"cv{l}")
        ck_out.append(ck)
        cv_out.append(cv)
        sp = g.op("FusedMatMul", [q, f"past_k_{l}"], domain="com.microsoft", transA=0, transB=1, alpha=inv)
        sp = g.op("Add", [sp, "past_bias"])
        sc = g.op("FusedMatMul", [q, ck], domain="com.microsoft", transA=0, transB=1, alpha=inv)
        s = g.op("Concat", [sp, sc], axis=-1)
        s = g.op("Softmax", [s], axis=-1)
        n_past = g.op("Shape", ["past_bias"], start=-1)
        wp = g.op("Slice", [s, g.const([0], np.int64), n_past, g.const([-1], np.int64)])
        wc = g.op("Slice", [s, n_past, g.const([2 ** 62], np.int64), g.const([-1], np.int64)])
        o = g.op("Add", [g.op("MatMul", [wp, f"past_v_{l}"]), g.op("MatMul", [wc, cv])])
        o = g.op("Reshape", [o, g.const([-1, D], np.int64)])
        o = g.linear(o, "dec", [p + ".self_attn.out_proj.weight"])[0]
        o = g.layernorm(o, "dec", p + ".self_attn_layer_norm")
        x = g.op("Add", [r, o])
        # cross attention (keys/values precomputed by the encoder graph)
        r = x
        z = g.layernorm(x, "dec", p + ".pre_encoder_attn_layer_norm")
        q = g.linear(z, "dec", [p + ".encoder_attn.q_proj.weight"])[0]
        q = g.op("Reshape", [q, hs])
        s = g.op("FusedMatMul", [q, f"cross_k_{l}"], domain="com.microsoft", transA=0, transB=1, alpha=inv)
        s = g.op("Add", [s, "cross_bias"])
        s = g.op("Softmax", [s], axis=-1)
        o = g.op("MatMul", [s, f"cross_v_{l}"])
        o = g.op("Reshape", [o, g.const([-1, D], np.int64)])
        o = g.linear(o, "dec", [p + ".encoder_attn.out_proj.weight"])[0]
        o = g.layernorm(o, "dec", p + ".encoder_attn_layer_norm")
        x = g.op("Add", [r, o])
        # feed forward
        x = g.op("Add", [x, g.glu(x, "dec", p + ".glu")])
    x = g.layernorm(x, "dec", "final_ln")
    logits = g.linear(x, "dec", ["lm_head.weight"])[0]              # [R, 16385]
    logits = g.op("Slice", [logits, g.const([0], np.int64), g.const([IMG_VOCAB], np.int64),
                            g.const([1], np.int64)])
    uncond, cond = g.op("Split", [logits], n_out=2, axis=0, num_outputs=2)
    lg = g.op("Add", [uncond, g.op("Mul", [g.op("Sub", [cond, uncond]), cond_f])])   # [I, V]

    # "stickiness": bonus logit for the token the previous frame had here
    prev_t = g.op("Gather", ["prev", it], axis=0)                   # [I]
    prev_t = g.op("Unsqueeze", [prev_t, g.const([1], np.int64)])
    same = g.op("Cast", [g.op("Equal", [prev_t, vocab_range])], to=T.FLOAT)
    lg = g.op("Add", [lg, g.op("Mul", [same, stick])])

    # top-k + temperature sampling with caller-supplied uniforms (seedable)
    vals, idx = g.op("TopK", [lg, "topk"], n_out=2, axis=-1, largest=1, sorted=1)
    pr = g.op("Softmax", [g.op("Div", [vals, temp])], axis=-1)
    cs = g.op("CumSum", [pr, g.const(1, np.int64)])
    u = g.op("Unsqueeze", [g.op("Gather", ["rand", it], axis=0), g.const([1], np.int64)])
    j = g.op("ReduceSum", [g.op("Cast", [g.op("Less", [cs, u])], to=T.INT64), g.const([1], np.int64)],
             keepdims=1)
    j = g.op("Min", [j, g.op("Sub", ["topk", g.const([1], np.int64)])])
    pick = g.op("GatherElements", [idx, j], axis=1)                 # [I,1]
    pick = g.op("Squeeze", [pick, g.const([1], np.int64)])
    forced = g.op("Gather", ["force", it], axis=0)
    nxt = g.op("Where", [g.op("GreaterOrEqual", [forced, g.const(0, np.int64)]), forced, pick])

    body_nodes = g.nodes
    body_nodes.append(h.make_node("Identity", [cond_in], ["cond_out"]))
    body_nodes.append(h.make_node("Identity", [nxt], ["tok_out"]))
    body_nodes.append(h.make_node("Identity", [nxt], ["tok_scan"]))
    body_outs = [vi("cond_out", T.BOOL, []), vi("tok_out", T.INT64, None)]
    for l in range(LAYERS):
        body_nodes.append(h.make_node("Identity", [ck_out[l]], [f"ck_out_{l}"]))
        body_outs.append(vi(f"ck_out_{l}", T.FLOAT, None))
    for l in range(LAYERS):
        body_nodes.append(h.make_node("Identity", [cv_out[l]], [f"cv_out_{l}"]))
        body_outs.append(vi(f"cv_out_{l}", T.FLOAT, None))
    body_outs.append(vi("tok_scan", T.INT64, None))
    body_ins = [vi(it, T.INT64, []), vi(cond_in, T.BOOL, []), vi(tok, T.INT64, None)]
    body_ins += [vi(n, T.FLOAT, None) for n in ck_in + cv_in]
    body = h.make_graph(body_nodes, "decoder_step", body_ins, body_outs)

    g.nodes = outer_nodes
    loop_outs = ["tok_last"] + [f"chunk_k_{l}" for l in range(LAYERS)] + \
                [f"chunk_v_{l}" for l in range(LAYERS)] + ["tokens"]
    g.nodes.append(h.make_node("Loop", ["steps", g.const(True, np.bool_), "tok0"] +
                               [empty_kv] * (2 * LAYERS), loop_outs, body=body))

    kv = ["R", H, "P", DH]
    inputs = [vi("tok0", T.INT64, ["I"]), vi("pos0", T.INT64, []), vi("steps", T.INT64, []),
              vi("rand", T.FLOAT, ["S", "I"]), vi("force", T.INT64, ["S", "I"]),
              vi("prev", T.INT64, ["S", "I"]), vi("params", T.FLOAT, [3]), vi("topk", T.INT64, [1]),
              vi("cross_bias", T.FLOAT, ["R", 1, 1, TEXT_LEN]), vi("past_bias", T.FLOAT, ["P"])]
    inputs += [vi(f"cross_{n}_{l}", T.FLOAT, ["R", H, TEXT_LEN, DH]) for n in "kv" for l in range(LAYERS)]
    inputs += [vi(f"past_{n}_{l}", T.FLOAT, kv) for n in "kv" for l in range(LAYERS)]
    outputs = [vi("tokens", T.INT64, ["steps", "I"])]
    outputs += [vi(f"chunk_{n}_{l}", T.FLOAT, ["R", H, "steps", DH]) for n in "kv" for l in range(LAYERS)]
    return g.model(inputs, outputs, "dalle_mini_decoder")


# ---------------------------------------------------------------------------
# VQGAN detokenizer
# ---------------------------------------------------------------------------
def build_detoker(wdir):
    g = Graph({"vq": "detoker.q8.safetensors"}, wdir)

    def conv(x, prefix, k):
        return g.op("Conv", [x, g.dequant("vq", prefix + ".weight"), g.f32("vq", prefix + ".bias")],
                    kernel_shape=[k, k], pads=[k // 2] * 4, hint="conv")

    def groupnorm(x, prefix, channels):
        # GroupNorm(32) via InstanceNormalization over [N, 32, -1]
        shp = g.op("Shape", [x])
        y = g.op("Reshape", [x, g.const([0, 32, -1], np.int64)])
        y = g.op("InstanceNormalization", [y, g.const(np.ones(32)), g.const(np.zeros(32))], epsilon=1e-5)
        y = g.op("Reshape", [y, shp])
        gm = g.wop("Reshape", [g.f32("vq", prefix + ".weight"), g.const([channels, 1, 1], np.int64)])
        bt = g.wop("Reshape", [g.f32("vq", prefix + ".bias"), g.const([channels, 1, 1], np.int64)])
        return g.op("Add", [g.op("Mul", [y, gm]), bt], hint="gn")

    def swish(x):
        return g.op("Mul", [x, g.op("Sigmoid", [x])])

    def resblock(x, prefix, cin, cout):
        hh = swish(groupnorm(x, prefix + ".norm1", cin))
        hh = conv(hh, prefix + ".conv1", 3)
        hh = swish(groupnorm(hh, prefix + ".norm2", cout))
        hh = conv(hh, prefix + ".conv2", 3)
        if cin != cout:
            x = conv(x, prefix + ".nin_shortcut", 1)
        return g.op("Add", [x, hh])

    def attn(x, prefix):
        n = 512
        hh = groupnorm(x, prefix + ".norm", n)
        q, k, v = (conv(hh, f"{prefix}.{nm}", 1) for nm in "qkv")
        shp = g.op("Shape", [x])
        q, k, v = (g.op("Reshape", [t, g.const([0, n, -1], np.int64)]) for t in (q, k, v))  # [N,C,L]
        w = g.op("FusedMatMul", [q, k], domain="com.microsoft", transA=1, transB=0,
                 alpha=1.0 / np.sqrt(n))                                                 # [N,Lq,Lk]
        w = g.op("Softmax", [w], axis=-1)
        o = g.op("FusedMatMul", [v, w], domain="com.microsoft", transA=0, transB=1)      # [N,C,Lq]
        o = g.op("Reshape", [o, shp])
        o = conv(o, prefix + ".proj_out", 1)
        return g.op("Add", [x, o])

    tokens = "image_tokens"  # int64 [N, 256]
    z = g.embed_q8(tokens, "vq", "embedding.weight")               # [N,256,256]
    z = g.op("Reshape", [z, g.const([-1, 16, 16, 256], np.int64)])
    z = g.op("Transpose", [z], perm=[0, 3, 1, 2])
    z = conv(z, "post_quant_conv", 1)
    z = conv(z, "decoder.conv_in", 3)
    z = resblock(z, "decoder.mid.block_1", 512, 512)
    z = attn(z, "decoder.mid.attn_1")
    z = resblock(z, "decoder.mid.block_2", 512, 512)
    ups = [(128, 128, False, False), (256, 128, False, True), (256, 256, False, True),
           (512, 256, False, True), (512, 512, True, True)]
    for i in reversed(range(5)):
        cin, cout, has_attn, has_up = ups[i]
        for j in range(3):
            z = resblock(z, f"decoder.up.{i}.block.{j}", cin if j == 0 else cout, cout)
            if has_attn:
                z = attn(z, f"decoder.up.{i}.attn.{j}")
        if has_up:
            z = g.op("Resize", [z, "", g.const([1, 1, 2, 2])], mode="nearest",
                     coordinate_transformation_mode="asymmetric", nearest_mode="floor")
            z = conv(z, f"decoder.up.{i}.upsample.conv", 3)
    z = swish(groupnorm(z, "decoder.norm_out", 128))
    z = conv(z, "decoder.conv_out", 3)
    z = g.op("Clip", [z, g.const(0.0), g.const(1.0)])
    z = g.op("Mul", [z, g.const(255.0)])
    z = g.op("Round", [z])
    z = g.op("Transpose", [z], perm=[0, 2, 3, 1])
    g.nodes.append(h.make_node("Cast", [z], ["rgb"], to=T.UINT8))
    return g.model([vi("image_tokens", T.INT64, ["N", IMG_LEN])],
                   [vi("rgb", T.UINT8, ["N", 256, 256, 3])], "vqgan_detokenizer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None,
                    help="directory with the *.q8.safetensors files (default: read headers from Hugging Face)")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, fn in (("encoder", build_encoder), ("decoder", build_decoder), ("detoker", build_detoker)):
        m = fn(args.weights)
        path = os.path.join(args.out, f"{name}.onnx")
        onnx.save(m, path)
        print(f"{path}: {os.path.getsize(path) / 1024:.0f} KiB, {len(m.graph.node)} nodes")


if __name__ == "__main__":
    main()
