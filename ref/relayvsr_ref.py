#!/usr/bin/env python3
"""relayvsr_ref.py — independent PyTorch reference of RelayVSR (ported from the MLX-Swift port's logic).

Used as the golden oracle for the RelayVSR Metal engine (relayvsr-rust). Mirrors the streaming pipeline,
the Wan2.2-TI2V-5B one-step generator (bf16/fp32) and the FlashVSR variant-S decoder (fp16/fp32).

CPU by default; --device mps is available for speed on Apple Silicon.
"""
import argparse, json, math, os, struct, sys, time
import numpy as np
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- io helpers

def load_safetensors(path):
    from safetensors.torch import load_file
    return load_file(path)


def read_png(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.float32)  # (H, W, 3) 0..255


def write_png(path, arr01):
    from PIL import Image
    a = np.clip(arr01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(a, "RGB").save(path)


def edge_pad(x, ph, pw):
    # x: (..., H, W, C) edge replicate right/bottom
    if ph == 0 and pw == 0:
        return x
    return F.pad(x.permute(0, 3, 1, 2), (0, pw, 0, ph), mode="replicate").permute(0, 2, 3, 1).contiguous()


# ----------------------------------------------------------------------------- resample

def _taps(cubic):
    ts = [(-1, 0.625), (-1, 0.875), (0, 0.125), (0, 0.375)]
    a = -0.75
    def outer(x):
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
    def inner(x):
        return ((a + 2) * x - (a + 3)) * x * x + 1
    out = []
    for fl, t in ts:
        if not cubic:
            out.append([(fl, 1 - t), (fl + 1, t)])
        else:
            out.append([(fl - 1, outer(t + 1)), (fl, inner(t)), (fl + 1, inner(1 - t)), (fl + 2, outer(2 - t))])
    return out


_TAPS = {False: _taps(False), True: _taps(True)}

def upsample4(x, cubic):
    """x: (B,H,W,C) float32 in [-1,1] -> (B,4H,4W,C) float32"""
    B, H, W, C = x.shape
    t = _TAPS[cubic]
    # rows: phase p -> out row 4*i+p
    rows = []
    for p in range(4):
        acc = torch.zeros((B, H, W, C), dtype=torch.float32, device=x.device)
        for off, wt in t[p]:
            idx = torch.arange(H, device=x.device) + off
            idx = idx.clamp(0, H - 1)
            acc = acc + x[:, idx, :, :] * wt
        rows.append(acc)
    xr = torch.stack(rows, dim=2).reshape(B, 4 * H, W, C)
    cols = []
    for p in range(4):
        acc = torch.zeros((B, 4 * H, W, C), dtype=torch.float32, device=x.device)
        for off, wt in t[p]:
            idx = torch.arange(W, device=x.device) + off
            idx = idx.clamp(0, W - 1)
            acc = acc + xr[:, :, idx, :] * wt
        cols.append(acc)
    return torch.stack(cols, dim=3).reshape(B, 4 * H, 4 * W, C)


# ----------------------------------------------------------------------------- dtypes

class Lane:
    def __init__(self, gen_dtype, dec_dtype, device):
        self.g = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[gen_dtype]
        self.d = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dec_dtype]
        self.device = torch.device(device)


def lin(x, w, b=None):
    return F.linear(x, w, b)


def rms(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def layernorm_nf(x, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), None, None, eps)


def silu(x):
    return F.silu(x)


def gelu_tanh(x):
    xf = x.float()
    return (0.5 * xf * (1.0 + torch.tanh(0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)))).to(x.dtype)


# ----------------------------------------------------------------------------- rope

class WanRope:
    def __init__(self, head_dim, max_seq=1024, theta=10000.0):
        d_hw = 2 * (head_dim // 6)
        d_t = head_dim - 2 * d_hw
        self.n_t, self.n_h, self.n_w = d_t // 2, d_hw // 2, d_hw // 2
        def table(dim):
            n = dim // 2
            p = torch.arange(max_seq, dtype=torch.float64)[:, None]
            j = torch.arange(n, dtype=torch.float64)[None, :]
            ang = p / torch.pow(theta, (2 * j) / dim)
            return torch.cos(ang).float(), torch.sin(ang).float()
        self.ct, self.st = table(d_t)
        self.ch, self.sh = table(d_hw)
        self.cw, self.sw = table(d_hw)

    def grid(self, positions, h, w, device):
        """(positions, h, w) -> cos, sin (frames*h*w, 128) float32"""
        nT, nH, nW = self.n_t, self.n_h, self.n_w
        rows = []
        for t in positions:
            tt = torch.tensor(t, dtype=torch.long)
            # per token: [cosT(t) | cosH(y) | cosW(x)]
            cos_t = self.ct[tt].repeat(h * w, 1)
            sin_t = self.st[tt].repeat(h * w, 1)
            cos_h = self.ch[:h].repeat_interleave(w, 0)[:, None, :].expand(h * w, 1, nH).reshape(h * w, nH)
            sin_h = self.sh[:h].repeat_interleave(w, 0)[:, None, :].expand(h * w, 1, nH).reshape(h * w, nH)
            cos_w = self.cw[:w][None, :, :].expand(h, w, nW).reshape(h * w, nW)
            sin_w = self.sw[:w][None, :, :].expand(h, w, nW).reshape(h * w, nW)
            rows.append((torch.cat([cos_t, cos_h, cos_w], -1), torch.cat([sin_t, sin_h, sin_w], -1)))
        cos = torch.cat([r[0] for r in rows], 0).to(device)
        sin = torch.cat([r[1] for r in rows], 0).to(device)
        return cos, sin


def rope_apply_bf16(x, cos, sin):
    """x: (B, L, D) bf16; cos,sin: (L, D/2) f32 -> bf16"""
    b, l, d = x.shape
    heads = d // 128
    xf = x.float().reshape(b, l, heads, 64, 2)
    c = cos[:, None, :].expand(l, heads, 64).reshape(1, l, heads, 64)
    s = sin[:, None, :].expand(l, heads, 64).reshape(1, l, heads, 64)
    even, odd = xf[..., 0], xf[..., 1]
    out = torch.stack([even * c - odd * s, even * s + odd * c], -1).reshape(b, l, d)
    return out.to(x.dtype)


class DecRope:
    def __init__(self, theta=10000.0, dims=(16, 24, 24)):
        def inv(d):
            j = torch.arange(d // 2, dtype=torch.float32)
            return 1.0 / torch.pow(torch.tensor(theta, dtype=torch.float32), (2 * j) / d)
        self.it, self.ih, self.iw = inv(dims[0]), inv(dims[1]), inv(dims[2])

    def tables(self, temporal, h, w, device):
        """temporal list of plane positions -> cos,sin (planes*h*w, 32) float32"""
        cs, sn = [], []
        for t in temporal:
            y = torch.arange(h, dtype=torch.float32)[:, None].expand(h, w).reshape(-1, 1)
            x = torch.arange(w, dtype=torch.float32)[None, :].expand(h, w).reshape(-1, 1)
            at = (torch.tensor(float(t))) * self.it[None, :]
            ah = y * self.ih[None, :]
            aw = x * self.iw[None, :]
            a = torch.cat([at.expand(h * w, -1), ah, aw], -1)
            cs.append(torch.cos(a)); sn.append(torch.sin(a))
        return torch.cat(cs, 0).to(device), torch.cat(sn, 0).to(device)


def dec_rope_apply(x, cos, sin):
    """x: (G, L, 64) fp16; cos,sin: (L,32) f32 -> x.dtype"""
    g, l, d = x.shape
    xf = x.float().reshape(g, l, 32, 2)
    c = cos[None, :, :]; s = sin[None, :, :]
    even, odd = xf[..., 0], xf[..., 1]
    out = torch.stack([even * c - odd * s, even * s + odd * c], -1).reshape(g, l, d)
    return out.to(x.dtype)


# ----------------------------------------------------------------------------- generator

GEN_DIM, GEN_HEADS, GEN_HD = 3072, 24, 128
GEN_HEADS_DIM = 3072
GEN_FFN = 14336
GEN_WIN = (22, 40)
GEN_WINDOW = 4
GEN_TRAIN_FRAMES = 8


class Generator:
    def __init__(self, w, lane):
        self.lane = lane
        self.dt = lane.g
        self.dev = lane.device
        self.sd = {}
        for k, v in w.items():
            self.sd[k] = v.to(device=self.dev, dtype=self.dt).contiguous()
        self.rope = WanRope(128, 1024)
        # block params already in sd; lq params
        self.temb = None
        self.tproj = None
        self.ctx = None
        self.crossK = []
        self.crossV = []

    def W(self, name):
        return self.sd[name]

    def linear(self, x, name):
        b = self.sd.get(name + ".bias")
        return lin(x, self.sd[name + ".weight"], b)

    def prepare(self, prompt):
        dt = self.dt
        prompt = prompt.to(device=self.dev, dtype=dt)
        # sinusoidal done in float then cast bf16
        half = 128
        j = torch.arange(half, dtype=torch.float32)
        ang = 1000.0 * torch.exp(-math.log(10000.0) * j / half)
        tsin = torch.cat([torch.cos(ang), torch.sin(ang)]).reshape(1, 256).to(self.dev).to(dt)
        t = F.silu(lin(tsin, self.W("condition_embedder.time_embedder.linear_1.weight"),
                       self.W("condition_embedder.time_embedder.linear_1.bias")))
        t = lin(t, self.W("condition_embedder.time_embedder.linear_2.weight"),
                self.W("condition_embedder.time_embedder.linear_2.bias"))
        self.temb = t.reshape(1, 1, GEN_DIM)
        tp = F.silu(t)
        tp = lin(tp, self.W("condition_embedder.time_proj.weight"),
                 self.W("condition_embedder.time_proj.bias"))
        self.tproj = tp.reshape(1, 6, GEN_DIM).float()
        ctx = lin(prompt.to(dt), self.W("condition_embedder.text_embedder.linear_1.weight"),
                  self.W("condition_embedder.text_embedder.linear_1.bias"))
        # gelu approximate on bf16 (no silu on the text branch)
        ctx = gelu_tanh(ctx)
        ctx = lin(ctx, self.W("condition_embedder.text_embedder.linear_2.weight"),
                  self.W("condition_embedder.text_embedder.linear_2.bias"))
        self.ctx = ctx  # (1,512,3072)
        self.crossK, self.crossV = [], []
        for i in range(30):
            p = f"blocks.{i}.attn2."
            qk = lin(ctx, self.W(p + "to_k.weight"), self.W(p + "to_k.bias"))
            self.crossK.append(rms(qk, self.W(p + "norm_k.weight"), 1e-6))
            self.crossV.append(lin(ctx, self.W(p + "to_v.weight"), self.W(p + "to_v.bias")))

    # ---- generator state
    def make_state(self):
        return {"ringK": [[] for _ in range(30)], "ringV": [[] for _ in range(30)], "frame": 0}

    def lq_proj(self, lq):
        """lq: (1,4H',4W',3) f32 in [-1,1] -> tokens (1, n, 3072) dt"""
        dt = self.dt
        x = lq.to(device=self.dev, dtype=dt)
        b, h, w, c = x.shape
        # unshuffle16: channel idx = c*256 + ph*16 + pw
        x = x.reshape(b, h // 16, 16, w // 16, 16, c).permute(0, 1, 3, 5, 2, 4).reshape(b, h // 16, w // 16, c * 256)
        # conv1 1x1: weight [768,1,1,768] -> [768,768]
        w1 = self.W("lq_proj.conv1.weight").reshape(768, 768)
        x = lin(x, w1, self.W("lq_proj.conv1.bias"))
        x = silu(rms(x, self.W("lq_proj.norm1.weight"), 1e-6))
        # conv2 3x3 s2 p1: weight [3072,3,3,768]
        w2 = self.W("lq_proj.conv2.weight").permute(0, 3, 1, 2)  # O,I,3,3
        x = F.conv2d(x.permute(0, 3, 1, 2), w2, self.W("lq_proj.conv2.bias"), stride=2, padding=1).permute(0, 2, 3, 1)
        x = silu(rms(x, self.W("lq_proj.norm2.weight"), 1e-6))
        b2, h2, w2d, c2 = x.shape
        x = x.reshape(b2, h2 * w2d, c2)
        return lin(x, self.W("lq_proj.out_proj.weight"), self.W("lq_proj.out_proj.bias"))

    def window_mask(self, ph, pw, slots):
        win = GEN_WIN
        if not (win[0] < ph or win[1] < pw):
            return None
        wh, ww = min(win[0], ph), min(win[1], pw)
        qy = torch.arange(ph)[:, None]; qx = torch.arange(pw)[:, None]
        ky = torch.arange(ph)[None, :]; kx = torch.arange(pw)[None, :]
        top = (qy - wh // 2).clamp(0, ph - wh)
        left = (qx - ww // 2).clamp(0, pw - ww)
        rv = (ky >= top) & (ky < top + wh)
        cv = (kx >= left) & (kx < left + ww)
        plane = (rv[:, None, :, None] & cv[None, :, None, :]).reshape(ph * pw, ph * pw)
        m = plane.repeat(1, slots)
        return m

    def step(self, noise, lq, state, taps=None):
        dt = self.dt
        dev = self.dev
        # patch embedding: noise (1,h,w,48) -> tokens
        h, w = noise.shape[1], noise.shape[2]
        ph, pw = h // 2, w // 2
        assert (ph, pw) == (lq.shape[1] // 32, lq.shape[2] // 32), (noise.shape, lq.shape)
        # convert noise to dt for conv
        nz = noise.to(dt)
        # match MLX Conv3d: input (B,1,h,w,48), weight [O,1,2,2,48]
        pe_w = self.W("patch_embedding.weight").reshape(3072, 4 * 48)  # [O, (ky,kx,ci)]
        # unfold patches
        patches = nz.reshape(h // 2, 2, pw, 2, 48).permute(0, 2, 1, 3, 4).reshape(ph * pw, 4 * 48)
        x = lin(patches, pe_w, self.W("patch_embedding.bias"))
        lqt = self.lq_proj(lq)
        if taps is not None: taps["gen.lq"] = lqt.float().cpu()
        x = x + lqt

        frame = state["frame"]
        window = GEN_WINDOW
        valid = min(frame + 1, window)
        origin = max(0, frame - GEN_TRAIN_FRAMES + 1)
        frame_ids = [frame - (((frame - slot) % window + window) % window) for slot in range(valid)]
        qpos = [frame - origin]
        kpos = [fid - origin for fid in frame_ids]
        qcos, qsin = self.rope.grid(qpos, ph, pw, dev)
        kcos, ksin = self.rope.grid(kpos, ph, pw, dev)
        mask = self.window_mask(ph, pw, valid)
        if mask is not None:
            mask = mask.to(dev)

        tproj = self.tproj  # (1,6,3072) f32
        for i in range(30):
            bp = f"blocks.{i}."
            mod = self.W(bp + "scale_shift_table").float() + tproj  # (1,6,3072)
            row = lambda r: mod[0, r].reshape(1, 1, GEN_DIM)
            nh = (layernorm_nf(x, 1e-6) * (1 + row(1)) + row(0)).to(dt)
            a1 = bp + "attn1."
            q = lin(nh, self.W(a1 + "to_q.weight"), self.W(a1 + "to_q.bias"))
            q = rms(q, self.W(a1 + "norm_q.weight"), 1e-6)
            k = lin(nh, self.W(a1 + "to_k.weight"), self.W(a1 + "to_k.bias"))
            k = rms(k, self.W(a1 + "norm_k.weight"), 1e-6)
            v = lin(nh, self.W(a1 + "to_v.weight"), self.W(a1 + "to_v.bias"))
            if taps is not None and i in (0, 1, 29):
                taps[f"gen.b{i}.nh"] = nh.float().cpu()
                taps[f"gen.b{i}.q"] = q.float().cpu()
                taps[f"gen.b{i}.k"] = k.float().cpu()
                taps[f"gen.b{i}.v"] = v.float().cpu()
            # ring update
            slot = frame % window
            rk = state["ringK"][i]; rv = state["ringV"][i]
            if slot < len(rk):
                rk[slot] = k; rv[slot] = v
            else:
                rk.append(k); rv.append(v)
            kk = torch.cat(rk, 1)  # (1, valid*n, 3072)
            vv = torch.cat(rv, 1)
            # rope
            q1 = q.reshape(1, ph * pw, 24, 128).transpose(1, 2)  # (1,24,n,128)
            k1 = kk.reshape(1, valid * ph * pw, 24, 128).transpose(1, 2)
            v1 = vv.reshape(1, valid * ph * pw, 24, 128).transpose(1, 2)
            qf = q1.float()
            kf = k1.float()
            # apply rope per token table on dim 128 (pairs 64)
            def rot(xf, cos, sin):
                b_, hh, ll, dd = xf.shape
                p = xf.reshape(b_, hh, ll, 64, 2)
                c = cos[None, None, :, :]; s = sin[None, None, :, :]
                e, o = p[..., 0], p[..., 1]
                return torch.stack([e * c - o * s, e * s + o * c], -1).reshape(b_, hh, ll, dd)
            qr = rot(qf, qcos, qsin).to(dt)
            kr = rot(kf, kcos, ksin).to(dt)
            sc = (qr.float() @ kr.float().transpose(-1, -2)) / math.sqrt(128.0)
            if mask is not None:
                sc = sc.masked_fill(~mask[None, None, :, :], float("-inf"))
            p = torch.softmax(sc, dim=-1)
            out = (p @ v1.float()).to(dt)  # (1,24,n,128)
            out = out.transpose(1, 2).reshape(1, ph * pw, 3072)
            if taps is not None and i in (0, 1, 29):
                taps[f"gen.b{i}.sa_raw"] = out.float().cpu()
            out = lin(out, self.W(a1 + "to_out.0.weight"), self.W(a1 + "to_out.0.bias"))
            if taps is not None and i in (0, 1, 29):
                taps[f"gen.b{i}.sa"] = out.float().cpu()
            x = (x.float() + out.float() * row(2)).to(dt)
            if taps is not None and i == 0:
                taps["gen.b0.x1"] = x.float().cpu()
            # cross attention
            nc = F.layer_norm(x.float(), (GEN_DIM,), self.W(bp + "norm2.weight").float(),
                              self.W(bp + "norm2.bias").float(), 1e-6).to(dt)
            a2 = bp + "attn2."
            q2 = lin(nc, self.W(a2 + "to_q.weight"), self.W(a2 + "to_q.bias"))
            q2 = rms(q2, self.W(a2 + "norm_q.weight"), 1e-6)
            if taps is not None and i == 0:
                taps["gen.ctx"] = self.ctx.float().cpu()
                taps["gen.crossK0"] = self.crossK[0].float().cpu()
                taps["gen.crossV0"] = self.crossV[0].float().cpu()
                taps["gen.b0.nc"] = nc.float().cpu()
                taps["gen.b0.q2"] = q2.float().cpu()
            q1 = q2.reshape(1, ph * pw, 24, 128).transpose(1, 2).float()
            kc = self.crossK[i].reshape(1, 512, 24, 128).transpose(1, 2).float()
            vc = self.crossV[i].reshape(1, 512, 24, 128).transpose(1, 2).float()
            sc = (q1 @ kc.transpose(-1, -2)) / math.sqrt(128.0)
            p = torch.softmax(sc, -1)
            o2 = (p @ vc).to(dt).transpose(1, 2).reshape(1, ph * pw, 3072)
            if taps is not None and i == 0:
                taps["gen.b0.ca_raw"] = o2.float().cpu()
            o2 = lin(o2, self.W(a2 + "to_out.0.weight"), self.W(a2 + "to_out.0.bias"))
            if taps is not None and i == 0:
                taps["gen.b0.o2"] = o2.float().cpu()
            x = x + o2
            if taps is not None and i == 0:
                taps["gen.b0.x2"] = x.float().cpu()
            # ffn
            nf = (layernorm_nf(x, 1e-6) * (1 + row(4)) + row(3)).to(dt)
            hff = lin(nf, self.W(bp + "ffn.net.0.proj.weight"), self.W(bp + "ffn.net.0.proj.bias"))
            hff = gelu_tanh(hff)
            ff = lin(hff, self.W(bp + "ffn.net.2.weight"), self.W(bp + "ffn.net.2.bias"))
            x = (x.float() + ff.float() * row(5)).to(dt)
            if taps is not None and i in (0, 1, 29):
                taps[f"gen.b{i}.out"] = x.float().cpu()
        om = self.W("scale_shift_table") + self.temb  # bf16 add
        shift = om[0, 0].reshape(1, 1, GEN_DIM)
        scale = om[0, 1].reshape(1, 1, GEN_DIM)
        y = (layernorm_nf(x, 1e-6) * (1 + scale.float()) + shift.float()).to(dt)
        y = lin(y, self.W("proj_out.weight"), self.W("proj_out.bias"))
        # reshape pred: (1,ph,pw,2,2,48) -> (2ph,2pw,48)
        pred = y.reshape(1, ph, pw, 2, 2, 48).permute(0, 1, 3, 2, 4, 5).reshape(1, ph * 2, pw * 2, 48)
        state["frame"] += 1
        if taps is not None: taps["gen.pred"] = pred.float().cpu()
        return pred


# ----------------------------------------------------------------------------- decoder

DEC_DIM, DEC_DEPTH, DEC_HEADS, DEC_GROUPS, DEC_HD = 512, 10, 8, 2, 64
DEC_HIDDEN = 1408
DEC_SH = 1024
DEC_R = 16


class Decoder:
    def __init__(self, w, lane):
        self.lane = lane
        self.dt = lane.d
        self.dev = lane.device
        self.sd = {k: v.to(device=self.dev, dtype=self.dt).contiguous() for k, v in w.items()}
        self.rope = DecRope(10000.0)

    def W(self, n):
        return self.sd[n]

    def linear(self, x, name):
        return lin(x, self.W(name + ".weight"), self.sd.get(name + ".bias"))

    def rmsn(self, x, name, eps=1e-5):
        return rms(x, self.W(name + ".weight"), eps)

    def conv(self, x, name, stride=1, padding=1):
        # x (N,H,W,C); weight [O,kh,kw,I]
        w = self.W(name + ".weight").permute(0, 3, 1, 2)
        b = self.sd.get(name + ".bias")
        y = F.conv2d(x.permute(0, 3, 1, 2), w, b, stride=stride, padding=padding)
        return y.permute(0, 2, 3, 1)

    def attn_project(self, x, bi, condition):
        p = f"backbone.blocks.{bi}.attention."
        n = x.shape[0]
        q = lin(x, self.W(p + "query.weight"), self.W(p + "query.bias")).reshape(n, DEC_HEADS, DEC_HD).transpose(0, 1)  # (8,n,64)
        kp = self.W(p + ("condition_key" if condition else "key") + ".weight")
        kb = self.W(p + ("condition_key" if condition else "key") + ".bias")
        vp = self.W(p + ("condition_value" if condition else "value") + ".weight")
        vb = self.W(p + ("condition_value" if condition else "value") + ".bias")
        k = lin(x, kp, kb).reshape(n, DEC_GROUPS, DEC_HD).transpose(0, 1)
        v = lin(x, vp, vb).reshape(n, DEC_GROUPS, DEC_HD).transpose(0, 1)
        k = rms(k, self.W(p + "key_norm.weight"), 1e-5)
        v = rms(v, self.W(p + "value_norm.weight"), 1e-5)
        return q, k, v

    def attn_out(self, a, bi):
        # a: (8,n,64) -> (n,512) -> output proj
        n = a.shape[1]
        a = a.transpose(0, 1).reshape(n, 512)
        return lin(a, self.W(f"backbone.blocks.{bi}.attention.output.weight"),
                   self.W(f"backbone.blocks.{bi}.attention.output.bias"))

    def gqa_sdpa(self, q, k, v, mask, scale):
        # q: (8,nq,64) f16, k/v: (2,nk,64) f16, mask (nq,nk) bool or None
        qf = q.float()
        kf = k.float(); vf = v.float()
        out = []
        for h in range(8):
            g = h // 4
            sc = (qf[h] @ kf[g].T) * scale
            if mask is not None:
                sc = sc.masked_fill(~mask, float("-inf"))
            p = torch.softmax(sc, dim=-1)
            out.append((p @ vf[g]).to(q.dtype))
        return torch.stack(out, 0)

    def prepare_condition(self, latent, taps=None):
        dt = self.dt
        # latent (1,h,w,48)
        h, w = latent.shape[1], latent.shape[2]
        x = latent.to(device=self.dev, dtype=dt)
        x = self.conv(x, "condition_encoder.projection", stride=1, padding=0)  # k1
        x = rms(x.reshape(h * w, 512), self.W("condition_encoder.norm.weight"), 1e-5)
        x = x + self.W("condition_type_embedding").reshape(1, 512)
        if taps is not None: taps["dec.cond_tokens"] = x.float().cpu()
        cos, sin = self.rope.tables([0], h, w, self.dev)
        mask = self.dec_mask(h, w, [[48, 48]])
        keys, vals, rks = [], [], []
        for i in range(DEC_DEPTH):
            hn = rms(x, self.W(f"backbone.blocks.{i}.attention_norm.weight"), 1e-5)
            q, k, v = self.attn_project(hn, i, condition=True)
            kr = dec_rope_apply(k, cos, sin)
            qr = dec_rope_apply(q, cos, sin)
            a = self.gqa_sdpa(qr, kr, v, mask, 1.0 / 8.0)
            x = x + self.attn_out(a, i)
            x = x + self.feed_forward(x, i, pre_norm=False)
            keys.append(k); vals.append(v); rks.append(kr)
            if taps is not None and i in (0, 9):
                taps[f"dec.cond.b{i}.k"] = k.float().cpu()
                taps[f"dec.cond.b{i}.v"] = v.float().cpu()
        if taps is not None: taps["dec.cond_hidden"] = x.float().cpu()
        return {"keys": keys, "values": vals, "ropeKeys": rks, "h": h, "w": w}

    def dec_mask(self, h, w, windows):
        if not any(win[0] // 2 < h or win[1] // 2 < w for win in windows):
            return None
        n = h * w
        qy = torch.arange(h)[:, None].expand(h, w).reshape(n, 1)
        qx = torch.arange(w)[None, :].expand(h, w).reshape(n, 1)
        ky = torch.arange(h)[:, None].expand(h, w).reshape(1, n)
        kx = torch.arange(w)[None, :].expand(h, w).reshape(1, n)
        planes = []
        for win in windows:
            rv = (ky - qy >= -(win[0] // 2)) & (ky - qy < win[0] // 2)
            cv = (kx - qx >= -(win[1] // 2)) & (kx - qx < win[1] // 2)
            planes.append(rv & cv)
        return torch.cat(planes, 1).to(self.dev)

    def feed_forward(self, x, bi, pre_norm=True):
        p = f"backbone.blocks.{bi}.feed_forward."
        if pre_norm:
            xin = rms(x, self.W(f"backbone.blocks.{bi}.feed_forward_norm.weight"), 1e-5)
        else:
            xin = rms(x, self.W(f"backbone.blocks.{bi}.feed_forward_norm.weight"), 1e-5)
        gu = lin(xin, self.W(p + "gate_up_proj.weight"), None)
        hdim = gu.shape[-1] // 2
        h = F.silu(gu[..., :hdim]) * gu[..., hdim:]
        return lin(h, self.W(p + "down.weight"), None)

    def begin_stream(self, start, end):
        return {"videoK": [None] * DEC_DEPTH, "videoV": [None] * DEC_DEPTH, "frame": 0,
                "start": start, "end": end}

    def decode_step(self, lr, state, taps=None):
        """lr: (1,H',W',3) in [-1,1] (already multiple of 8) -> (1,4H',4W',3) in dt"""
        dt = self.dt
        b, H, W, _ = lr.shape
        # pad to multiple of 4 (no-op for prepareLR output)
        padH = (4 - H % 4) % 4; padW = (4 - W % 4) % 4
        if padH or padW:
            lr = edge_pad(lr, padH, padW)
            H += padH; W += padW
        th, tw = H // 4, W // 4
        n = th * tw
        x = lr.to(device=self.dev, dtype=dt)
        x = self.conv(x, "lr_encoder.layers.0", stride=2, padding=1)
        x = silu(x)
        x = self.conv(x, "lr_encoder.layers.2", stride=2, padding=1)
        x = silu(x)
        x = self.conv(x, "lr_encoder.layers.4", stride=1, padding=1)
        x = silu(x)
        x = self.conv(x, "lr_encoder.layers.6", stride=1, padding=0)
        x = rms(x.reshape(n, 512), self.W("lr_encoder.norm.weight"), 1e-5)
        x = x + self.W("video_type_embedding").reshape(1, 512)
        if taps is not None: taps["dec.tokens"] = x.float().cpu()
        keep = (2 - 1) * n
        qcos, qsin = self.rope.tables([0], th, tw, self.dev)
        qRope = (qcos, qsin)
        for i in range(DEC_DEPTH):
            hn = rms(x, self.W(f"backbone.blocks.{i}.attention_norm.weight"), 1e-5)
            q, ck, cv = self.attn_project(hn, i, condition=False)
            if taps is not None and i in (0, 9):
                taps[f"dec.b{i}.q"] = q.float().cpu()
                taps[f"dec.b{i}.ck"] = ck.float().cpu()
                taps[f"dec.b{i}.cv"] = cv.float().cpu()
            pk, pv = state["videoK"][i], state["videoV"][i]
            if pk is not None and keep > 0:
                have = pk.shape[1]
                tk = pk[:, have - keep:] if have > keep else pk
                tv = pv[:, have - keep:] if have > keep else pv
                vk = torch.cat([tk, ck], 1)
                vv = torch.cat([tv, cv], 1)
                previous = vk.shape[1] // n - 1
            else:
                vk, vv = ck, cv
                previous = 0
            temporal = list(range(-previous, 1))
            vcos, vsin = self.rope.tables(temporal, th, tw, self.dev)
            kr = dec_rope_apply(vk, vcos, vsin)
            windows = [48, 48]
            window_list = [[48, 48], [48, 48]] + [[24, 24]] * (previous + 1)
            mask = self.dec_mask(th, tw, window_list)
            start, end = state["start"], state["end"]
            k = torch.cat([start["ropeKeys"][i], end["ropeKeys"][i], kr], 1)
            v = torch.cat([start["values"][i], end["values"][i], vv], 1)
            qr = dec_rope_apply(q, qcos, qsin)
            a = self.gqa_sdpa(qr, k, v, mask, 1.0 / 8.0)
            x = x + self.attn_out(a, i)
            x = x + self.feed_forward(x, i)
            # cache update: keep last keep tokens (windowSize-1 frames)
            if vk.shape[1] > keep:
                vk = vk[:, vk.shape[1] - keep:].contiguous()
                vv = vv[:, vv.shape[1] - keep:].contiguous()
            state["videoK"][i] = vk
            state["videoV"][i] = vv
            if taps is not None and i in (0, 9):
                taps[f"dec.b{i}.out"] = x.float().cpu()
        state["frame"] += 1
        # spatial head
        sh = lin(x, self.W("spatial_head.0.weight"), self.W("spatial_head.0.bias"))
        sh = silu(sh)
        px = lin(sh, self.W("residual_projection.weight"), self.W("residual_projection.bias"))
        r = 16
        res = px.reshape(1, th, tw, 3, r, r).permute(0, 1, 4, 2, 5, 3).reshape(1, th * r, tw * r, 3)
        bic = upsample4(lr.float(), cubic=True).to(device=self.dev, dtype=dt)
        out = bic + res
        if taps is not None:
            taps["dec.bicubic"] = bic.float().cpu()
            taps["dec.residual"] = res.float().cpu()
            taps["dec.out"] = out.float().cpu()
        return out


# ----------------------------------------------------------------------------- pipeline

def prepare_lr(frame):
    """frame (H,W,3) 0..255 -> (1,H',W',3) f32 in [-1,1], padded edge to multiple 8."""
    x = (frame / 127.5 - 1.0).astype(np.float32)
    h, w = x.shape[0], x.shape[1]
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    t = torch.from_numpy(x)[None]
    if ph or pw:
        t = edge_pad(t, ph, pw)
    return t


class Pipeline:
    def __init__(self, weights_dir, lane, window=16, seed=42, gen_linear_quant=None):
        self.lane = lane
        gw = load_safetensors(os.path.join(weights_dir, "generator_bf16.safetensors"))
        dw = load_safetensors(os.path.join(weights_dir, "decoder_fp32.safetensors"))
        pw = load_safetensors(os.path.join(weights_dir, "prompt_bf16.safetensors"))
        self.gen = Generator(gw, lane)
        self.dec = Decoder(dw, lane)
        self.gen.prepare(pw["prompt_embeds"])
        self.window = window
        self.kf = 0

    def run(self, frames, noise_iter=None, taps=None, emit=None, verbose=False):
        gen_state = self.gen.make_state()
        start_prepared = None
        window = []
        first_window = True
        out_frames = []

        def keyframe(frame):
            t0 = time.time()
            native = prepare_lr(frame)
            up = upsample4(native, cubic=False).to(self.lane.device)
            H2, W2 = up.shape[1] // 16, up.shape[2] // 16  # latent h,w
            if noise_iter is not None:
                noise = next(noise_iter)
            else:
                g = torch.Generator(device="cpu").manual_seed(1000 + self.kf)
                noise = torch.randn(1, H2, W2, 48, generator=g).float()
            noise = noise.to(self.lane.device)
            pred = self.gen.step(noise, up, gen_state, taps=taps)
            z = noise.float() - pred.float()
            if taps is not None:
                taps[f"gen.pred.{self.kf}"] = pred.float().cpu()
                taps[f"gen.zkf.{self.kf}"] = z.cpu()
            z = z.to(self.lane.device)
            self.kf += 1
            cond = self.dec.prepare_condition(z, taps=taps)
            if verbose: print(f"  keyframe {self.kf} gen+cond {time.time()-t0:.2f}s", flush=True)
            return cond

        def decode_window():
            nonlocal start_prepared, window, first_window
            start = start_prepared
            end = start if len(window) == 1 else keyframe(window[-1])
            st = self.dec.begin_stream(start, end)
            for idx, f in enumerate(window):
                lr = prepare_lr(f)
                o = self.dec.decode_step(lr, st, taps=taps if idx == 0 else None)
                if first_window or idx > 0:
                    out_frames.append(o)
                    if emit: emit(o)
            first_window = False
            window = [window[-1]]
            start_prepared = end

        for f in frames:
            if start_prepared is None:
                start_prepared = keyframe(f)
                window = [f]
                continue
            window.append(f)
            if len(window) == self.window:
                decode_window()
        if start_prepared is not None and not (len(window) == 1 and not first_window):
            decode_window()
        return out_frames


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("frames_dir"); r.add_argument("out_dir"); r.add_argument("weights_dir")
    r.add_argument("--gen-dtype", default="bf16")
    r.add_argument("--dec-dtype", default="fp16")
    r.add_argument("--device", default="cpu")
    r.add_argument("--window", type=int, default=16)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--noise-file", default="")
    r.add_argument("--taps", default="")
    g = sub.add_parser("gennoise")
    g.add_argument("frames_dir"); g.add_argument("out_file")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--window", type=int, default=16)
    g.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.cmd == "gennoise":
        # replicate pipeline keyframe count and layout: keyframes ordinals at 0, W-1, 2(W-1)... plus last
        files = sorted(f for f in os.listdir(args.frames_dir) if f.endswith(".png") or f.endswith(".jpg"))
        if args.limit: files = files[:args.limit]
        f0 = read_png(os.path.join(args.frames_dir, files[0]))
        h, w = f0.shape[0], f0.shape[1]
        Hp = h + (8 - h % 8) % 8; Wp = w + (8 - w % 8) % 8
        lh, lw = Hp // 4, Wp // 4
        # count keyframes: first frame + for each decode_window far endpoint
        W = args.window
        kf_positions = [0]
        # simulate window logic
        n = len(files)
        idx = 0; start_set = False; win = 0; first = True
        # simpler: keyframes occur at 0 and at multiples of (W-1) plus last if not aligned
        pos = 0
        kf_positions = [0]
        pos = W - 1
        while pos < n:
            kf_positions.append(pos)
            pos += W - 1
        if len(files) == 1 or (len(files) - 1) % (W - 1) != 0:
            if kf_positions[-1] != n - 1:
                kf_positions.append(n - 1)
        nk = len(kf_positions)
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        with open(args.out_file, "wb") as f:
            for j in range(nk):
                noise = torch.randn(lh, lw, 48, generator=gen).float()
                f.write(noise.numpy().tobytes())
        print(f"wrote {nk} keyframes of {lh}x{lw}x48 to {args.out_file}")
        return

    files = sorted(f for f in os.listdir(args.frames_dir) if f.endswith(".png") or f.endswith(".jpg"))
    if args.limit: files = files[:args.limit]
    frames = [read_png(os.path.join(args.frames_dir, f)) for f in files]
    print(f"loaded {len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]}")
    lane = Lane(args.gen_dtype, args.dec_dtype, args.device)
    pipe = Pipeline(args.weights_dir, lane, window=args.window)
    noise_iter = None
    if args.noise_file:
        raw = np.fromfile(args.noise_file, dtype=np.float32)
        h, w = frames[0].shape[0], frames[0].shape[1]
        Hp = h + (8 - h % 8) % 8; Wp = w + (8 - w % 8) % 8
        lh, lw = Hp // 4, Wp // 4
        cnt = lh * lw * 48
        n = raw.size // cnt
        arrs = [torch.from_numpy(raw[i * cnt:(i + 1) * cnt].reshape(1, lh, lw, 48).copy()) for i in range(n)]
        it = iter(arrs)
        noise_iter = it
    os.makedirs(args.out_dir, exist_ok=True)
    taps = {} if args.taps else None
    t0 = time.time()
    outs = []
    def emit(o):
        outs.append(o.float().cpu().numpy())
    # for cropped outputs we crop at end using original sizes
    pipe.run(frames, noise_iter=noise_iter, taps=taps, emit=emit, verbose=True)
    h, w = frames[0].shape[0], frames[0].shape[1]
    for i, o in enumerate(outs):
        img = o[0, :h * 4, :w * 4, :]
        write_png(os.path.join(args.out_dir, files[i]), (img + 1.0) / 2.0)
    print(f"done {len(outs)} frames in {time.time()-t0:.2f}s")
    if taps:
        from safetensors.torch import save_file
        clean = {}
        for k, v in taps.items():
            if v is not None:
                clean[k] = v.detach().clone().contiguous()
        save_file(clean, args.taps)
        taps = clean
        print("taps:", list(taps.keys()))


if __name__ == "__main__":
    main()
