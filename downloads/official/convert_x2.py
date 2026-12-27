#!/usr/bin/env python3
"""Build an x2 (2x) weight directory for relayvsr-rust from the official
Comfy-Org relayvsr_x2_lightx2v_int8_convrot + relayvsr_flash_vae_x2_fp32.

Official x2 differs from x4 in:
  - 300 transformer linears: official 256-group Hadamard ConvRot INT8 (same mapping as x4)
  - lq_proj_in.conv1: [768,192,1,1] (no 4x bilinear pre-upsample, pixel_unshuffle 8)
  - lq_proj_in.conv2 / linear: independently trained (lightx2v branch)
  - Flash VAE x2: 5 conv weights in channels-first [O,I,kh,kw] layout
Everything else (blocks bias/norm/modulation, head, text/time embeddings,
positive conditioning) is bit-exact identical to x4.
"""
import json
import os
import shutil
import struct
import numpy as np

ROOT = "/Users/qitmac001806/relayvsr"
OFF = os.path.join(ROOT, "downloads/official")
X2 = os.path.join(OFF, "relayvsr_x2_lightx2v_int8_convrot.safetensors")
VAE2 = os.path.join(OFF, "relayvsr_flash_vae_x2_fp32.safetensors")
LOCAL_W8 = os.path.join(ROOT, "weights/generator_w8a8.safetensors")
OUTDIR = os.path.join(OFF, "weights_x2")
OUT_GEN = os.path.join(OUTDIR, "generator_w8a8.safetensors")
OUT_DEC = os.path.join(OUTDIR, "decoder_fp32.safetensors")


def hdr(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def rd(p, h, base, k):
    i = h[k]
    a, b = i["data_offsets"]
    dt = {"F32": np.float32, "BF16": np.uint16, "I8": np.int8, "U8": np.uint8}[i["dtype"]]
    with open(p, "rb") as f:
        f.seek(base + a)
        arr = np.frombuffer(f.read(b - a), dtype=dt).reshape(i["shape"])
    if i["dtype"] == "BF16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr


def bf16_bits(f):
    u = f.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def quant_rows(w):
    """Mirrors src/gen_model.rs quant_rows: per-row amax/127, round_ties_even, clamp[-127,127]."""
    w2 = w.reshape(w.shape[0], -1).astype(np.float32)
    amax = np.abs(w2).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0 / 127.0)
    inv = np.where(amax > 0, 127.0 / amax, 127.0)
    q = np.rint(w2 * inv[:, None]).clip(-127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def write_st(path, tensors):
    """tensors: dict name -> (dtype, shape, bytes)"""
    header = {}
    off = 0
    for k, (dt, shape, data) in tensors.items():
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k, (dt, shape, data) in tensors.items():
            f.write(data)
    os.replace(tmp, path)
    print("wrote", path, os.path.getsize(path), "bytes,", len(tensors), "tensors")


def map_prefix(i):
    b = f"blocks.{i}."
    return [
        (b + "self_attn.q", b + "attn1.to_q"),
        (b + "self_attn.k", b + "attn1.to_k"),
        (b + "self_attn.v", b + "attn1.to_v"),
        (b + "self_attn.o", b + "attn1.to_out.0"),
        (b + "cross_attn.q", b + "attn2.to_q"),
        (b + "cross_attn.k", b + "attn2.to_k"),
        (b + "cross_attn.v", b + "attn2.to_v"),
        (b + "cross_attn.o", b + "attn2.to_out.0"),
        (b + "ffn.0", b + "ffn.net.0.proj"),
        (b + "ffn.2", b + "ffn.net.2"),
    ]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    hx, bx = hdr(X2)
    hl, bl = hdr(LOCAL_W8)
    hv, bv = hdr(VAE2)

    # 1. generator: start from local w8a8 (all 1141 keys), overwrite 300 block linears + 3 lq_proj linears
    tensors = {}
    for k, info in hl.items():
        if k == "__metadata__":
            continue
        a, b = info["data_offsets"]
        with open(LOCAL_W8, "rb") as f:
            f.seek(bl + a)
            tensors[k] = (info["dtype"], info["shape"], f.read(b - a))

    for i in range(30):
        for op, lp in map_prefix(i):
            q = rd(X2, hx, bx, op + ".weight").astype(np.int8)
            s = rd(X2, hx, bx, op + ".weight_scale").reshape(-1).astype(np.float32)
            bias = rd(X2, hx, bx, op + ".bias")
            tensors[lp + ".weight.i8"] = ("I8", list(q.shape), q.tobytes())
            tensors[lp + ".scales"] = ("F32", [s.shape[0]], s.tobytes())
            tensors[lp + ".bias"] = ("BF16", list(bias.shape), bf16_bits(bias).tobytes())

    # x2 lq_proj_in: conv1 [768,192,1,1], conv2 [3072,768,3,3], linear [3072,3072]
    # local channels-last layout: [O,kh,kw,I] -> flatten [O, kh*kw*I]
    for ok, lp in [
        ("lq_proj_in.conv1.weight", "lq_proj.conv1"),
        ("lq_proj_in.conv2.weight", "lq_proj.conv2"),
        ("lq_proj_in.linear.weight", "lq_proj.out_proj"),
    ]:
        w = rd(X2, hx, bx, ok)
        if w.ndim == 4:
            w = np.transpose(w, (0, 2, 3, 1))  # [O,I,kh,kw] -> [O,kh,kw,I]
        q, s = quant_rows(w)
        tensors[lp + ".weight.i8"] = ("I8", list(q.shape), q.tobytes())
        tensors[lp + ".scales"] = ("F32", [s.shape[0]], s.tobytes())
        ob = rd(X2, hx, bx, ok.replace(".weight", ".bias"))
        tensors[lp + ".bias"] = ("BF16", list(ob.shape), bf16_bits(ob).tobytes())
        print("x2 lq", lp, "K=", q.shape[1])

    write_st(OUT_GEN, tensors)

    # 2. decoder x2 VAE: transpose the 4 channels-first conv weights to channels-last
    dtens = {}
    conv_keys = [
        "condition_encoder.projection.weight",
        "lr_encoder.layers.0.weight",
        "lr_encoder.layers.2.weight",
        "lr_encoder.layers.4.weight",
        "lr_encoder.layers.6.weight",
    ]
    for k, info in hv.items():
        if k == "__metadata__":
            continue
        a, b = info["data_offsets"]
        shape = info["shape"]
        with open(VAE2, "rb") as f:
            f.seek(bv + a)
            raw = f.read(b - a)
        if k in conv_keys:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            arr = np.transpose(arr, (0, 2, 3, 1)).copy()
            raw = arr.tobytes()
            shape = list(arr.shape)
            print("transposed", k, info["shape"], "->", shape)
        dtens[k] = (info["dtype"], shape, raw)
    write_st(OUT_DEC, dtens)

    # 3. prompt + config
    shutil.copyfile(os.path.join(ROOT, "weights/prompt_bf16.safetensors"),
                    os.path.join(OUTDIR, "prompt_bf16.safetensors"))
    cfg = json.load(open(os.path.join(ROOT, "weights/config.json")))
    cfg["source"]["x2_generator"] = "Comfy-Org/RelayVSR relayvsr_x2_lightx2v_int8_convrot.safetensors"
    cfg["source"]["x2_vae"] = "Comfy-Org/RelayVSR relayvsr_flash_vae_x2_fp32.safetensors"
    cfg["upscale_factor"] = 2
    json.dump(cfg, open(os.path.join(OUTDIR, "config.json"), "w"), indent=1)
    print("x2 weight directory ready:", OUTDIR)


if __name__ == "__main__":
    main()
