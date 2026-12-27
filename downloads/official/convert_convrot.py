#!/usr/bin/env python3
"""Convert official Comfy-Org relayvsr_x4_int8_convrot.safetensors into the
relayvsr-rust W8A8 weight layout, replacing the 300 transformer linear layers
with official ConvRot (256-group Hadamard) INT8 weights while keeping all other
layers from the existing local generator_w8a8.safetensors.

Output keys mirror src/gen_model.rs load_wlin / load_bf16_copy exactly.
"""
import json
import os
import struct
import sys
import numpy as np

ROOT = "/Users/qitmac001806/relayvsr"
OFFICIAL = os.path.join(ROOT, "downloads/official/relayvsr_x4_int8_convrot.safetensors")
LOCAL_W8 = os.path.join(ROOT, "weights/generator_w8a8.safetensors")
OUT = os.path.join(ROOT, "downloads/official/generator_x4_convrot.safetensors")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def get_tensor(path, h, data_base, key):
    info = h[key]
    a, b = info["data_offsets"]
    dt = {"F32": np.float32, "BF16": np.uint16, "I8": np.int8, "U8": np.uint8,
          "F16": np.float16}[info["dtype"]]
    with open(path, "rb") as f:
        f.seek(data_base + a)
        arr = np.frombuffer(f.read(b - a), dtype=dt).reshape(info["shape"])
    return arr


def map_prefix(i):
    """Return list of (official_linear_prefix, our_linear_prefix) for block i."""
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
    ho, bo = read_header(OFFICIAL)
    hl, bl = read_header(LOCAL_W8)
    tensors = {}
    for k, info in hl.items():
        if k == "__metadata__":
            continue
        a, b = info["data_offsets"]
        tensors[k] = (info["dtype"], info["shape"], (LOCAL_W8, bl + a, b - a))

    replaced = 0
    bias_mismatch = 0
    for i in range(30):
        for op, lp in map_prefix(i):
            ok_w = op + ".weight"
            ok_s = op + ".weight_scale"
            ok_b = op + ".bias"
            # sanity: official bias must match our local bias bit-exact
            ob = get_tensor(OFFICIAL, ho, bo, ok_b)
            lb_key = lp + ".bias"
            if lb_key in tensors:
                ldt, lshape, (lpth, loff, ln) = tensors[lb_key]
                with open(lpth, "rb") as f:
                    f.seek(loff)
                    lb = np.frombuffer(f.read(ln), dtype=np.uint16).reshape(lshape)
                if not np.array_equal(ob.view(np.uint16), lb):
                    bias_mismatch += 1
            # official I8 weight [N,K] (N already multiple of 128)
            ow = get_tensor(OFFICIAL, ho, bo, ok_w)
            os_ = get_tensor(OFFICIAL, ho, bo, ok_s).reshape(-1)
            assert ow.dtype == np.int8 and os_.dtype == np.float32
            assert ow.shape[0] % 128 == 0, (ok_w, ow.shape)
            tensors[lp + ".weight.i8"] = ("I8", list(ow.shape), ("raw", ow.tobytes()))
            tensors[lp + ".scales"] = ("F32", [os_.shape[0]], ("raw", os_.tobytes()))
            tensors[lp + ".bias"] = ("BF16", list(ob.shape), ("raw", ob.tobytes()))
            replaced += 1
    print(f"replaced {replaced} linear layers; bias mismatches: {bias_mismatch}")
    if bias_mismatch:
        raise SystemExit("ERROR: official bias differs from local weights; aborting")

    # write safetensors
    header = {}
    offset = 0
    for k, (dt, shape, src) in tensors.items():
        nbytes = src[2] if src[0] != "raw" else len(src[1])
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = OUT + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for k, (dt, shape, src) in tensors.items():
            if src[0] == "raw":
                f.write(src[1])
            else:
                with open(src[0], "rb") as g:
                    g.seek(src[1])
                    rem = src[2]
                    while rem > 0:
                        chunk = g.read(min(rem, 1 << 24))
                        if not chunk:
                            raise IOError("short read")
                        f.write(chunk)
                        rem -= len(chunk)
    os.replace(tmp, OUT)
    print("wrote", OUT, os.path.getsize(OUT), "bytes,", len(tensors), "tensors")


if __name__ == "__main__":
    main()
