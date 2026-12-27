// seedvr2.metal — Metal 4 kernels for the SeedVR2 native engine.
// fp16 activations/weights, f32 accumulation via MetalPerformancePrimitives.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================ parameter structs

struct dequant_args { uint32_t n, k, kpad, npad; };
struct copy_pad_args { uint32_t n, k, kpad, npad; };
struct fold_conv_args { uint32_t cout, cin, kk, kt, kpad, npad; };
struct build_mod_all_args { uint32_t dim, nslots; };
struct scale_args {
    uint32_t n;
    float s;
    uint32_t div;
};
struct linear_args { uint32_t M, K, N, Mp, Npad, has_bias, act, out_row0; };
struct linear_w8_args {
    uint32_t M, K, N, Mp, Npad, has_bias, act, out_row0;
    uint32_t gxm, gyn, bm, bn, has_mul;
};
struct quant_rows_args { uint32_t rows, K, Kpad; };
struct repack_q8_args { uint32_t n, k, kpad, npad; };
struct repack_q8_off_args { uint32_t n, k, kpad, npad, w_off, s_off, b_off; };
struct quant_mat_args { uint32_t rows, npad, K, Kpad; };
struct rmsnorm_args { uint32_t rows, dim, has_w; float eps; };
struct mod_args { uint32_t rows, dim; };
struct build_mod_args { uint32_t dim, layer, mode; };
struct elem_args { uint32_t n; };
struct matvec_args { uint32_t n, k, has_bias, act; };
struct patchify_args { uint32_t hl, wl, hp, wp, kpad, mp, tl; };
struct unpatch_args { uint32_t hp, wp, k, tl; };

struct AttnBatch { uint32_t q_off; uint32_t s_off; uint32_t mp; uint32_t ntok; };
struct WinMeta { uint32_t tok_start; uint32_t nvid; uint32_t ntok; uint32_t mp; uint32_t dt, dh, dw; };
struct TokenPlan { uint32_t src; int32_t pt, ph, pw; uint32_t is_txt; };

struct attn_prep_args {
    uint32_t heads, n_windows, txt_len;
    uint32_t qkv_dim;
    float eps;
    uint32_t rope_fdim;
    uint32_t rope_mode; // 0 = lang mm-rope (text roped, t+txt_len), 1 = pixel rope (text unroped)
};
struct attn_qk_args { uint32_t n_batches, max_mp, batch0; };
struct attn_softmax_args { uint32_t n_batches, max_mp, batch0; float scale; };
struct attn_pv_args { uint32_t n_batches, max_mp, batch0; };
struct attn_gather_vid_args { uint32_t heads, n_windows, dim; };
struct attn_gather_txt_args { uint32_t heads, n_windows, txt_len, dim; };
struct attn_txt_global_args { uint32_t heads, l, txt_len, qkv_dim, dim; float eps; };

struct im2col_args {
    uint32_t H, W, Cin, Cstride, KH, KW, Kpad, Hout, Wout;
    int32_t pt, pl;
    uint32_t stride;
    uint32_t mp;
    uint32_t tok0;
};
struct pad_args { uint32_t h, w, mp, vpt, vshift; };
struct pad_gn_args { uint32_t h, w, mp, vpt, vshift, ch, groups; };
struct conv_tap_args { uint32_t cin, kpad, npad; };
struct conv3x3_args { uint32_t H, W, Cin, N, Npad, Mp, HasBias, HasRes; };
struct gn_args {
    uint32_t nsamples, elems, ch, groups;
    float eps;
};
struct gn_stats_args { uint32_t elems, ch, groups, rows_per_chunk; };
struct gn_fin_args { uint32_t elems, ch, groups, nchunks; float eps; };
struct gn_apply_args { uint32_t elems, ch, groups, act; };
struct transpose_args { uint32_t rows, cols, mp; };
struct upsample_args {
    uint32_t H;
    uint32_t W;
    uint32_t ch;
    uint32_t vpt;
    uint32_t vshift;
};
struct vae_qk_args { uint32_t rows, mp, gxm, gyn, bm, bn; };
struct vae_softmax_args { uint32_t rows, mp, ntok; float scale; };
struct vae_pv_args { uint32_t mp, ntok, rows, gxm, gyn, bm, bn; };

struct tile2d { uint mi, ni; };
inline tile2d swz_tiles(uint gid, uint gxm, uint gyn, uint bm, uint bn) {
    uint per = bm * bn;
    uint blk = gid / per;
    uint rr = gid - blk * per;
    uint nbn = (gyn + bn - 1u) / bn;
    uint bi = blk / nbn;
    uint bj = blk - bi * nbn;
    tile2d t;
    t.mi = bi * bm + rr / bn;
    t.ni = bj * bn + rr % bn;
    return t;
}
struct wavelet_args { uint32_t ch, H, W; int32_t radius; };
struct combine_args { uint32_t n; };

struct euler_args { uint32_t n; float t_norm, s_norm; };

// Closed-form 128x64 accumulator coordinate for
// matmul2d<desc(128,64,dynamic), execution_simdgroups<8>>.
struct tc_coord_t { ushort k, q; };
inline tc_coord_t tc_coord(ushort tid, ushort e) {
    ushort sg = tid >> 5;
    ushort lane = tid & 31u;
    ushort k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    ushort q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    tc_coord_t r;
    r.k = k0 + (e & 3u) + (((e >> 3) & 1u) << 5);
    r.q = q0 + (((e >> 2) & 1u) << 3) + (((e >> 4) & 1u) << 6);
    return r;
}

inline float silu_f(float v) { return v / (1.0f + exp(-v)); }
inline float gelu_f(float v) { float z = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -12.0f, 12.0f); return 0.5f * v * (1.0f + tanh(z)); }

static inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}
static inline float warp_max(float v) {
    v = max(v, simd_shuffle_xor(v, 16));
    v = max(v, simd_shuffle_xor(v, 8));
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    return v;
}

// ============================================================ weight prep kernels

kernel void dequant_q8_f16(device const uint32_t *wq [[buffer(0)]],
                           device const half *scales [[buffer(1)]],
                           device const half *biases [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           constant dequant_args &a [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.y;
    uint k = gid.x;
    if (n >= a.npad || k >= a.kpad) return;
    half v = half(0);
    if (n < a.n && k < a.k) {
        uint kw = k >> 2;
        uint sh = (k & 3u) * 8u;
        uint byte = (wq[(uint64_t)n * (a.k >> 2) + kw] >> sh) & 0xFFu;
        uint g = k >> 6;
        float s = (float)scales[(uint64_t)n * (a.k >> 6) + g];
        float b = (float)biases[(uint64_t)n * (a.k >> 6) + g];
        v = (half)((float)byte * s + b);
    }
    out[(uint64_t)n * a.kpad + k] = v;
}

struct dequant_nf_args { uint32_t n, k, kpad, npad, bits, gs, kpw; };
kernel void dequant_qnf_f16(device const uint32_t *wq [[buffer(0)]],
                            device const half *scales [[buffer(1)]],
                            device const half *biases [[buffer(2)]],
                            device half *out [[buffer(3)]],
                            constant dequant_nf_args &a [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.y, k = gid.x;
    if (n >= a.npad || k >= a.kpad) return;
    half v = 0.0h;
    if (n < a.n && k < a.k) {
        uint bitpos = k * a.bits;
        uint wi = bitpos >> 5;
        uint sh = bitpos & 31u;
        uint64_t base = (uint64_t)n * a.kpw + wi;
        uint w0 = wq[base];
        uint w1 = (wi + 1u < a.kpw) ? wq[base + 1u] : 0u;
        uint q = (w0 >> sh);
        if (sh + a.bits > 32u) q |= (w1 << (32u - sh));
        q &= ((1u << a.bits) - 1u);
        uint g = k / a.gs;
        uint ns = a.k / a.gs;
        float s = (float)scales[(uint64_t)n * ns + g];
        float b = (float)biases[(uint64_t)n * ns + g];
        v = (half)((float)q * s + b);
    }
    out[(uint64_t)n * a.kpad + k] = v;
}

kernel void copy_pad_f16(device const half *src [[buffer(0)]],
                         device half *dst [[buffer(1)]],
                         constant copy_pad_args &a [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.y;
    uint k = gid.x;
    if (n >= a.npad || k >= a.kpad) return;
    half v = half(0);
    if (n < a.n && k < a.k) v = src[(uint64_t)n * a.k + k];
    dst[(uint64_t)n * a.kpad + k] = v;
}

kernel void fold_conv_f16(device const half *src [[buffer(0)]],
                          device half *dst [[buffer(1)]],
                          constant fold_conv_args &a [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint co = gid.y;
    uint k = gid.x;
    if (co >= a.npad || k >= a.kpad) return;
    uint kk_tot = a.kk * a.cin;
    half v = half(0);
    if (co < a.cout && k < kk_tot) {
        uint ci = k % a.cin;
        uint kk = k / a.cin;
        float acc = 0.0f;
        for (uint ti = 0; ti < a.kt; ti++) {
            acc += (float)src[(((uint64_t)co * a.kt + ti) * a.kk + kk) * a.cin + ci];
        }
        v = (half)acc;
    }
    dst[(uint64_t)co * a.kpad + k] = v;
}

inline half ld_hp(device const char *p) {
    device const uchar *q = (device const uchar *)p;
    ushort u = (ushort)q[0] | ((ushort)q[1] << 8);
    return as_type<half>(u);
}
inline half ld_h(device const char *base, uint64_t off) {
    return ld_hp(base + off);
}

struct dequant_off_args { uint32_t n, k, kpad, npad, w_off, s_off, b_off; };
inline uint ld_word(device const char *base, uint64_t bpos) {
    device const uint *w32 = (device const uint *)(base + (bpos & ~3ull));
    uint r = (uint)(bpos & 3u);
    uint u0 = w32[0];
    if (r == 0u) return u0;
    uint u1 = w32[1];
    return (u0 >> (r * 8u)) | (u1 << (32u - r * 8u));
}
kernel void dequant_q8_f16_off(device const char *base [[buffer(0)]],
                               device half *out [[buffer(1)]],
                               constant dequant_off_args &a [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.y;
    uint k = gid.x * 4u;
    if (n >= a.npad || k >= a.kpad) return;
    half4 v = half4(0.0h);
    if (n < a.n && k < a.k) {
        uint word = ld_word(base, (uint64_t)a.w_off + (uint64_t)n * a.k + k);
        uint g = k >> 6;
        uint64_t si = (uint64_t)n * (a.k >> 6) + g;
        float s = (float)ld_h(base, (uint64_t)a.s_off + si * 2u);
        float b = (float)ld_h(base, (uint64_t)a.b_off + si * 2u);
        v.x = (half)((float)(word & 0xFFu) * s + b);
        v.y = (half)((float)((word >> 8) & 0xFFu) * s + b);
        v.z = (half)((float)((word >> 16) & 0xFFu) * s + b);
        v.w = (half)((float)((word >> 24) & 0xFFu) * s + b);
    }
    *(device half4 *)(out + (uint64_t)n * a.kpad + k) = v;
}

struct copy_pad_off_args { uint32_t n, k, kpad, npad, s_off; };
kernel void copy_pad_f16_off(device const char *base [[buffer(0)]],
                             device half *dst [[buffer(1)]],
                             constant copy_pad_off_args &a [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.y;
    uint k = gid.x;
    if (n >= a.npad || k >= a.kpad) return;
    half v = half(0);
    if (n < a.n && k < a.k) {
        device const char *src = base + a.s_off;
        uint64_t i = (uint64_t)n * a.k + k;
        if ((a.s_off & 1u) == 0u) {
            v = ((device const half *)src)[i];
        } else {
            v = ld_hp(src + i * 2u);
        }
    }
    dst[(uint64_t)n * a.kpad + k] = v;
}

struct fold_conv_off_args { uint32_t cout, cin, kk, kt, kpad, npad, s_off; };
kernel void fold_conv_f16_off(device const char *base [[buffer(0)]],
                              device half *dst [[buffer(1)]],
                              constant fold_conv_off_args &a [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint co = gid.y;
    uint k = gid.x;
    if (co >= a.npad || k >= a.kpad) return;
    uint kk_tot = a.kk * a.cin;
    half v = half(0);
    if (co < a.cout && k < kk_tot) {
        uint ci = k % a.cin;
        uint kk = k / a.cin;
        device const char *src = base + a.s_off;
        float acc = 0.0f;
        if ((a.s_off & 1u) == 0u) {
            device const half *hs = (device const half *)src;
            for (uint ti = 0; ti < a.kt; ti++) {
                acc += (float)hs[(((uint64_t)co * a.kt + ti) * a.kk + kk) * a.cin + ci];
            }
        } else {
            for (uint ti = 0; ti < a.kt; ti++) {
                uint64_t i = (((uint64_t)co * a.kt + ti) * a.kk + kk) * a.cin + ci;
                acc += (float)ld_hp(src + i * 2u);
            }
        }
        v = (half)acc;
    }
    dst[(uint64_t)co * a.kpad + k] = v;
}

kernel void build_mod_all_f16_k(device const half *emb [[buffer(0)]],
                                device const half *params [[buffer(1)]],
                                device half *out [[buffer(2)]],
                                constant build_mod_all_args &a [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    uint total = a.dim * a.nslots;
    if (gid >= total) return;
    uint slot = gid / a.dim;
    uint c = gid - slot * a.dim;
    uint s6 = slot % 6u;
    uint layer = s6 / 3u, mode = s6 % 3u;
    uint idx = c * 6u + layer * 3u + mode;
    out[gid] = (half)((float)emb[idx] + (float)params[gid]);
}

kernel void scale_f16_k(device const half *x [[buffer(0)]],
                        device half *y [[buffer(1)]],
                        constant scale_args &a [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    float v = (float)x[gid];
    y[gid] = (half)(a.div ? (v / a.s) : (v * a.s));
}

kernel void take16_f16_k(device const half *x [[buffer(0)]],
                         device half *y [[buffer(1)]],
                         constant scale_args &a [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    uint tok = gid >> 4;
    uint c = gid & 15u;
    y[gid] = (half)((float)x[(size_t)tok * 32u + c] * a.s);
}

// ============================================================ linear (MPP NT)

kernel void linear_f16(device const half *x [[buffer(0)]],
                       device const half *w [[buffer(1)]],
                       device const half *bias [[buffer(2)]],
                       device half *out [[buffer(3)]],
                       constant linear_args &a [[buffer(4)]],
                       uint2 gid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.M) return;
    auto xt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)x, dextents<int32_t, 2>((int)a.K, (int)a.Mp));
    auto wt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)w, dextents<int32_t, 2>((int)a.K, (int)a.Npad));
    auto mx = xt.slice(0, (int)row0);
    auto mw = wt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mx), decltype(mw), float>();
    mm.run(mx, mw, acc);
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (row >= a.M || col >= a.N) continue;
        uint e = 4u * g;
        uint orow = a.out_row0 + row;
        if (vec4 && col + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.has_bias) {
                v0 += (float)bias[col + 0u]; v1 += (float)bias[col + 1u];
                v2 += (float)bias[col + 2u]; v3 += (float)bias[col + 3u];
            }
            if (a.act == 1u) {
                v0 = silu_f((float)(half)v0); v1 = silu_f((float)(half)v1);
                v2 = silu_f((float)(half)v2); v3 = silu_f((float)(half)v3);
            } else if (a.act == 2u) {
                v0 = gelu_f((float)(half)v0); v1 = gelu_f((float)(half)v1);
                v2 = gelu_f((float)(half)v2); v3 = gelu_f((float)(half)v3);
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + (size_t)orow * a.N + col) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (col + j >= a.N) continue;
                float v = acc[e + j];
                if (a.has_bias) v += (float)bias[col + j];
                if (a.act == 1u) v = silu_f((float)(half)v);
                else if (a.act == 2u) v = gelu_f((float)(half)v);
                out[(size_t)orow * a.N + col + j] = (half)v;
            }
        }
    }
}

// ============================================================ W8A8 prep / quant

static inline float block_amax(float lmax, threadgroup float *sh, uint tid) {
    #pragma unroll
    for (uint off = 16; off > 0; off >>= 1) lmax = max(lmax, simd_shuffle_xor(lmax, off));
    if ((tid & 31u) == 0) sh[tid >> 5] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = tid < 8u ? sh[tid & 7u] : 0.0f;
        #pragma unroll
        for (uint off = 4; off > 0; off >>= 1) v = max(v, simd_shuffle_xor(v, off));
        if (tid == 0) sh[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh[0];
}

// Repack q8 group-quantized weights (byte*s + b, group 64) into symmetric
// per-output-channel int8 weights plus f32 row scales.
template <bool HAS_OFF>
static inline void repack_q8_w8_body(device const char *base,
                                     device const uint32_t *wq,
                                     device const half *scales_in,
                                     device const half *biases_in,
                                     device int8_t *q,
                                     device float *scales,
                                     threadgroup float *sh,
                                     uint n, uint k, uint kpad, uint npad,
                                     uint64_t w_off, uint64_t s_off, uint64_t b_off,
                                     uint row, uint tid) {
    if (row >= npad) return;
    device int8_t *qr = q + (uint64_t)row * kpad;
    if (row >= n) {
        if (tid == 0) scales[row] = 1.0f;
        for (uint kk = tid; kk < kpad; kk += 256u) qr[kk] = 0;
        return;
    }
    uint nwords = k >> 2;
    uint kg = k >> 6;
    float lmax = 0.0f;
    for (uint w = tid; w < nwords; w += 256u) {
        uint word = HAS_OFF
            ? ld_word(base, w_off + (uint64_t)row * k + (uint64_t)w * 4u)
            : wq[(uint64_t)row * nwords + w];
        uint g = w >> 4;
        float s = HAS_OFF
            ? (float)ld_h(base, s_off + ((uint64_t)row * kg + g) * 2u)
            : (float)scales_in[(uint64_t)row * kg + g];
        float b = HAS_OFF
            ? (float)ld_h(base, b_off + ((uint64_t)row * kg + g) * 2u)
            : (float)biases_in[(uint64_t)row * kg + g];
        float v0 = (float)(word & 0xFFu) * s + b;
        float v1 = (float)((word >> 8) & 0xFFu) * s + b;
        float v2 = (float)((word >> 16) & 0xFFu) * s + b;
        float v3 = (float)((word >> 24) & 0xFFu) * s + b;
        lmax = max(lmax, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
    }
    float amax = block_amax(lmax, sh, tid);
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
    if (tid == 0) scales[row] = scale;
    for (uint w = tid; w < nwords; w += 256u) {
        uint word = HAS_OFF
            ? ld_word(base, w_off + (uint64_t)row * k + (uint64_t)w * 4u)
            : wq[(uint64_t)row * nwords + w];
        uint g = w >> 4;
        float s = HAS_OFF
            ? (float)ld_h(base, s_off + ((uint64_t)row * kg + g) * 2u)
            : (float)scales_in[(uint64_t)row * kg + g];
        float b = HAS_OFF
            ? (float)ld_h(base, b_off + ((uint64_t)row * kg + g) * 2u)
            : (float)biases_in[(uint64_t)row * kg + g];
        int b0 = clamp((int)rint(((float)(word & 0xFFu) * s + b) * inv), -127, 127);
        int b1 = clamp((int)rint(((float)((word >> 8) & 0xFFu) * s + b) * inv), -127, 127);
        int b2 = clamp((int)rint(((float)((word >> 16) & 0xFFu) * s + b) * inv), -127, 127);
        int b3 = clamp((int)rint(((float)((word >> 24) & 0xFFu) * s + b) * inv), -127, 127);
        char4 o = {(char)b0, (char)b1, (char)b2, (char)b3};
        *(device char4 *)(qr + (uint64_t)w * 4u) = o;
    }
    for (uint kk = k + tid; kk < kpad; kk += 256u) qr[kk] = 0;
}

kernel void repack_q8_w8(device const uint32_t *wq [[buffer(0)]],
                         device const half *scales_in [[buffer(1)]],
                         device const half *biases_in [[buffer(2)]],
                         device int8_t *q [[buffer(3)]],
                         device float *scales [[buffer(4)]],
                         constant repack_q8_args &a [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    repack_q8_w8_body<false>((device const char *)wq, wq, scales_in, biases_in, q, scales, sh,
                             a.n, a.k, a.kpad, a.npad, 0, 0, 0, row, tid);
}

kernel void repack_q8_w8_off(device const char *base [[buffer(0)]],
                             device int8_t *q [[buffer(1)]],
                             device float *scales [[buffer(2)]],
                             constant repack_q8_off_args &a [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    repack_q8_w8_body<true>(base, nullptr, nullptr, nullptr, q, scales, sh,
                            a.n, a.k, a.kpad, a.npad, a.w_off, a.s_off, a.b_off, row, tid);
}

static inline float quant_umax_h8(uint4 u, float lmax) {
    half2 p[4] = {as_type<half2>(u.x), as_type<half2>(u.y), as_type<half2>(u.z), as_type<half2>(u.w)};
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) lmax = max(lmax, max(fabs((float)p[i].x), fabs((float)p[i].y)));
    return lmax;
}

static inline void quant_store8_h(device int8_t *qr, size_t v, uint4 u, float inv) {
    half2 p[4] = {as_type<half2>(u.x), as_type<half2>(u.y), as_type<half2>(u.z), as_type<half2>(u.w)};
    int b[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        b[2 * i] = clamp((int)rint((float)p[i].x * inv), -127, 127);
        b[2 * i + 1] = clamp((int)rint((float)p[i].y * inv), -127, 127);
    }
    char4 lo = {(char)b[0], (char)b[1], (char)b[2], (char)b[3]};
    char4 hi = {(char)b[4], (char)b[5], (char)b[6], (char)b[7]};
    *(device char4 *)(qr + v * 8u) = lo;
    *(device char4 *)(qr + v * 8u + 4u) = hi;
}

// Row-wise symmetric activation quantizer (f16 in, int8 out, f32 scale/row).
kernel void quant_rows_f16(device const half *x [[buffer(0)]],
                           device int8_t *q [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant quant_rows_args &a [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if (row >= a.rows) return;
    device const half *xr = x + (size_t)row * a.K;
    device int8_t *qr = q + (size_t)row * a.Kpad;
    if ((a.K & 7u) == 0u && a.K == a.Kpad) {
        uint nv8 = a.K >> 3;
        float lmax = 0.0f;
        if (nv8 <= 1024u) {
            // Single-pass: cache the <=4 uint4 per thread in registers (K <= 8192).
            uint4 buf[4];
            bool has[4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) {
                uint v = tid + (uint)i * 256u;
                has[i] = v < nv8;
                if (has[i]) {
                    buf[i] = *(device const uint4 *)(xr + (size_t)v * 8u);
                    lmax = quant_umax_h8(buf[i], lmax);
                }
            }
            float amax = block_amax(lmax, sh, tid);
            float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
            float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
            if (tid == 0) scales[row] = scale;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) {
                if (has[i]) quant_store8_h(qr, tid + (uint)i * 256u, buf[i], inv);
            }
            return;
        }
        for (uint v = tid; v < nv8; v += 256u) {
            uint4 u = *(device const uint4 *)(xr + (size_t)v * 8u);
            lmax = quant_umax_h8(u, lmax);
        }
        float amax = block_amax(lmax, sh, tid);
        float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
        float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
        if (tid == 0) scales[row] = scale;
        for (uint v = tid; v < nv8; v += 256u) {
            uint4 u = *(device const uint4 *)(xr + (size_t)v * 8u);
            quant_store8_h(qr, v, u, inv);
        }
        return;
    }
    float lmax = 0.0f;
    for (uint k = tid; k < a.K; k += 256u) lmax = max(lmax, fabs((float)xr[k]));
    float amax = block_amax(lmax, sh, tid);
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
    if (tid == 0) scales[row] = scale;
    for (uint k = tid; k < a.K; k += 256u) {
        int v = (int)rint((float)xr[k] * inv);
        qr[k] = (int8_t)clamp(v, -127, 127);
    }
    for (uint k = a.K + tid; k < a.Kpad; k += 256u) qr[k] = 0;
}

// Quantize dense f16 weight rows [npad, Kpad] to symmetric int8 + f32 row scales.
kernel void quant_mat_f16(device const half *w [[buffer(0)]],
                          device int8_t *q [[buffer(1)]],
                          device float *scales [[buffer(2)]],
                          constant quant_mat_args &a [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if (row >= a.npad) return;
    device int8_t *qr = q + (size_t)row * a.Kpad;
    if (row >= a.rows) {
        if (tid == 0) scales[row] = 1.0f;
        for (uint k = tid; k < a.Kpad; k += 256u) qr[k] = 0;
        return;
    }
    device const half *xr = w + (size_t)row * a.Kpad;
    if ((a.K & 7u) == 0u && a.K == a.Kpad) {
        uint nv8 = a.K >> 3;
        float lmax = 0.0f;
        for (uint v = tid; v < nv8; v += 256u) {
            uint4 u = *(device const uint4 *)(xr + (size_t)v * 8u);
            lmax = quant_umax_h8(u, lmax);
        }
        float amax = block_amax(lmax, sh, tid);
        float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
        float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
        if (tid == 0) scales[row] = scale;
        for (uint v = tid; v < nv8; v += 256u) {
            uint4 u = *(device const uint4 *)(xr + (size_t)v * 8u);
            quant_store8_h(qr, v, u, inv);
        }
        return;
    }
    float lmax = 0.0f;
    for (uint k = tid; k < a.K; k += 256u) lmax = max(lmax, fabs((float)xr[k]));
    float amax = block_amax(lmax, sh, tid);
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
    if (tid == 0) scales[row] = scale;
    for (uint k = tid; k < a.K; k += 256u) {
        int v = (int)rint((float)xr[k] * inv);
        qr[k] = (int8_t)clamp(v, -127, 127);
    }
    for (uint k = a.K + tid; k < a.Kpad; k += 256u) qr[k] = 0;
}

// ============================================================ W8A8 linear (MPP int8)

kernel void linear_w8_swz(device int8_t *x [[buffer(0)]],
                          device int8_t *w [[buffer(1)]],
                          device const float *xs [[buffer(2)]],
                          device const float *ws [[buffer(3)]],
                          device const half *bias [[buffer(4)]],
                          device half *out [[buffer(5)]],
                          device const half *mul [[buffer(6)]],
                          constant linear_w8_args &a [[buffer(7)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    uint lin = gid;
    uint per = a.bm * a.bn;
    uint blk = lin / per, rr = lin % per;
    uint nbn = (a.gyn + a.bn - 1u) / a.bn;
    uint bi = blk / nbn, bj = blk % nbn;
    uint mi = bi * a.bm + (rr / a.bn), ni = bj * a.bn + (rr % a.bn);
    if (mi >= a.gxm || ni >= a.gyn) return;
    uint row0 = mi * TILE, col0 = ni * TILE;
    if (row0 >= a.M) return;
    auto xt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        x, dextents<int32_t, 2>((int)a.K, (int)a.Mp));
    auto wt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        w, dextents<int32_t, 2>((int)a.K, (int)a.Npad));
    constexpr auto desc = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto first_a = xt.slice<TILE, TILE>(0, (int)row0);
    auto first_b = wt.slice<TILE, TILE>(0, (int)col0);
    auto acc = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0;
    for (uint k = 0; k < a.K; k += TILE) {
        auto ta = xt.slice<TILE, TILE>((int)k, (int)row0);
        auto tb = wt.slice<TILE, TILE>((int)k, (int)col0);
        mm.run(ta, tb, acc);
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 16; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 3) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u + ((g >> 2) & 1u) * 64u;
        if (row >= a.M || col >= a.N) continue;
        uint e = 4u * g;
        float xsv = xs[row];
        uint orow = a.out_row0 + row;
        size_t o = (size_t)orow * a.N + col;
        if (vec4 && col + 3u < a.N) {
            float v0 = ((float)acc[e + 0u] * xsv) * ws[col + 0u];
            float v1 = ((float)acc[e + 1u] * xsv) * ws[col + 1u];
            float v2 = ((float)acc[e + 2u] * xsv) * ws[col + 2u];
            float v3 = ((float)acc[e + 3u] * xsv) * ws[col + 3u];
            if (a.has_bias) {
                v0 += (float)bias[col + 0u]; v1 += (float)bias[col + 1u];
                v2 += (float)bias[col + 2u]; v3 += (float)bias[col + 3u];
            }
            if (a.has_mul) {
                half4 mv = *(device const half4 *)(mul + o);
                v0 *= (float)mv.x; v1 *= (float)mv.y; v2 *= (float)mv.z; v3 *= (float)mv.w;
            }
            if (a.act == 1u) {
                v0 = silu_f((float)(half)v0); v1 = silu_f((float)(half)v1);
                v2 = silu_f((float)(half)v2); v3 = silu_f((float)(half)v3);
            } else if (a.act == 2u) {
                v0 = gelu_f((float)(half)v0); v1 = gelu_f((float)(half)v1);
                v2 = gelu_f((float)(half)v2); v3 = gelu_f((float)(half)v3);
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (col + j >= a.N) continue;
                float v = ((float)acc[e + j] * xsv) * ws[col + j];
                if (a.has_bias) v += (float)bias[col + j];
                if (a.has_mul) v *= (float)mul[o + j];
                if (a.act == 1u) v = silu_f((float)(half)v);
                else if (a.act == 2u) v = gelu_f((float)(half)v);
                out[o + j] = (half)v;
            }
        }
    }
}

// Fused im2col + per-row symmetric int8 quantization (3x3 conv, K = 9*Cin <= 4608).
kernel void im2col_quant_f16(device const half *x [[buffer(0)]],
                             device int8_t *out [[buffer(1)]],
                             device float *scales [[buffer(2)]],
                             constant im2col_args &a [[buffer(3)]],
                             uint tok [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sh[4608];
    threadgroup float ash[8];
    if (tok >= a.mp) return;
    uint ntoks = a.Hout * a.Wout;
    uint gtok = tok + a.tok0;
    uint K = a.KH * a.KW * a.Cin;
    device int8_t *dst = out + (size_t)tok * a.Kpad;
    if (gtok >= ntoks) {
        if (tid == 0) scales[tok] = 1.0f;
        for (uint k = tid; k < a.Kpad; k += 256u) dst[k] = 0;
        return;
    }
    uint oy = gtok / a.Wout, ox = gtok % a.Wout;
    int iy0 = (int)(oy * a.stride) - a.pt;
    int ix0 = (int)(ox * a.stride) - a.pl;
    float lmax = 0.0f;
    for (uint k = tid; k < K; k += 256u) {
        uint ci = k % a.Cin;
        uint kk = k / a.Cin;
        uint ky = kk / a.KW, kx = kk % a.KW;
        int iy = iy0 + (int)ky, ix = ix0 + (int)kx;
        half v = half(0);
        if (iy >= 0 && iy < (int)a.H && ix >= 0 && ix < (int)a.W)
            v = x[((size_t)iy * a.W + ix) * a.Cstride + ci];
        sh[k] = v;
        lmax = max(lmax, fabs((float)v));
    }
    float amax = block_amax(lmax, ash, tid);
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
    if (tid == 0) scales[tok] = scale;
    for (uint k = tid; k < K; k += 256u) {
        int v = (int)rint((float)sh[k] * inv);
        dst[k] = (int8_t)clamp(v, -127, 127);
    }
    for (uint k = K + tid; k < a.Kpad; k += 256u) dst[k] = 0;
}

// ============================================================ elementwise

kernel void cast_f32_f16_k(device const float *x [[buffer(0)]],
                           device half *y [[buffer(1)]],
                           constant elem_args &a [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    y[gid] = (half)x[gid];
}
kernel void cast_f16_f32_k(device const half *x [[buffer(0)]],
                           device float *y [[buffer(1)]],
                           constant elem_args &a [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    y[gid] = (float)x[gid];
}

kernel void matvec_q8_f32_k(device const float *x [[buffer(0)]],
                            device const uint32_t *wq [[buffer(1)]],
                            device const half *sc [[buffer(2)]],
                            device const half *bi [[buffer(3)]],
                            device const half *bias [[buffer(4)]],
                            device float *out [[buffer(5)]],
                            constant matvec_args &a [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    uint kg = a.k / 64u;
    uint words = a.k / 4u;
    float acc = 0.0f;
    const device uint32_t *wr = wq + (size_t)gid * words;
    for (uint g = 0; g < kg; g++) {
        float s = (float)sc[(size_t)gid * kg + g];
        float b = (float)bi[(size_t)gid * kg + g];
        uint wbase = g * 16u;
        for (uint t = 0; t < 16u; t++) {
            uint word = wr[wbase + t];
            uint k0 = g * 64u + t * 4u;
            acc += x[k0 + 0u] * ((float)(word & 0xffu) * s + b);
            acc += x[k0 + 1u] * ((float)((word >> 8) & 0xffu) * s + b);
            acc += x[k0 + 2u] * ((float)((word >> 16) & 0xffu) * s + b);
            acc += x[k0 + 3u] * ((float)((word >> 24) & 0xffu) * s + b);
        }
    }
    if (a.has_bias) acc += (float)bias[gid];
    if (a.act == 1u) acc = acc / (1.0f + exp(-acc));
    out[gid] = acc;
}

kernel void silu_f16_k(device const half *x [[buffer(0)]],
                       device half *y [[buffer(1)]],
                       constant elem_args &a [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    float v = (float)x[gid];
    y[gid] = (half)silu_f(v);
}

kernel void mul_f16_k(device const half *x [[buffer(0)]],
                      device const half *y_in [[buffer(1)]],
                      device half *out [[buffer(2)]],
                      constant elem_args &a [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    out[gid] = (half)((float)x[gid] * (float)y_in[gid]);
}

kernel void add_f16_k(device const half *x [[buffer(0)]],
                      device const half *y_in [[buffer(1)]],
                      device half *out [[buffer(2)]],
                      constant elem_args &a [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    out[gid] = (half)((float)x[gid] + (float)y_in[gid]);
}

// ============================================================ rmsnorm / adaln

kernel void rmsnorm_f16_k(device const half *x [[buffer(0)]],
                          device const half *w [[buffer(1)]],
                          device half *out [[buffer(2)]],
                          constant rmsnorm_args &a [[buffer(3)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint warp = tid >> 5, lane = tid & 31u;
    uint row = gid * 8u + warp;
    if (row >= a.rows) return;
    uint dim = a.dim;
    device const half *xr = x + (size_t)row * dim;
    device half *orow = out + (size_t)row * dim;
    float ss = 0.0f;
    for (uint c = lane; c < dim; c += 32u) {
        float v = (float)xr[c];
        ss += v * v;
    }
    ss = warp_sum(ss);
    float rstd = rsqrt(ss / (float)dim + a.eps);
    if (a.has_w) {
        for (uint c = lane; c < dim; c += 32u) {
            orow[c] = (half)((float)xr[c] * rstd * (float)w[c]);
        }
    } else {
        for (uint c = lane; c < dim; c += 32u) {
            orow[c] = (half)((float)xr[c] * rstd);
        }
    }
}

kernel void build_mod_f16_k(device const half *emb [[buffer(0)]],
                            device const half *param [[buffer(1)]],
                            device half *out [[buffer(2)]],
                            constant build_mod_args &a [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= a.dim) return;
    uint idx = gid * 6u + a.layer * 3u + a.mode;
    out[gid] = (half)((float)emb[idx] + (float)param[gid]);
}

kernel void mod_in_f16_k(device const half *x [[buffer(0)]],
                         device const half *scale [[buffer(1)]],
                         device const half *shift [[buffer(2)]],
                         device half *out [[buffer(3)]],
                         constant mod_args &a [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)a.rows * a.dim;
    if ((uint64_t)gid >= total) return;
    uint c = gid % a.dim;
    half t = (half)((float)x[gid] * (float)scale[c]);
    out[gid] = (half)((float)t + (float)shift[c]);
}

kernel void mod_gate_f16_k(device const half *x [[buffer(0)]],
                           device const half *gate [[buffer(1)]],
                           device half *out [[buffer(2)]],
                           constant mod_args &a [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)a.rows * a.dim;
    if ((uint64_t)gid >= total) return;
    uint c = gid % a.dim;
    out[gid] = (half)((float)x[gid] * (float)gate[c]);
}

kernel void gate_add_f16_k(device const half *x [[buffer(0)]],
                           device const half *gate [[buffer(1)]],
                           device const half *res [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           constant mod_args &a [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    uint qpr = a.dim >> 2;
    uint totalq = a.rows * qpr;
    if (gid >= totalq) return;
    uint cq = gid % qpr;
    uint2 ux = *(device const uint2 *)(x + (size_t)gid * 4u);
    uint2 ur = *(device const uint2 *)(res + (size_t)gid * 4u);
    uint2 ug = *(device const uint2 *)(gate + (size_t)cq * 4u);
    half2 x0 = as_type<half2>(ux.x), x1 = as_type<half2>(ux.y);
    half2 r0 = as_type<half2>(ur.x), r1 = as_type<half2>(ur.y);
    half2 g0 = as_type<half2>(ug.x), g1 = as_type<half2>(ug.y);
    half2 o0, o1;
    o0.x = (half)((float)x0.x * (float)g0.x + (float)r0.x);
    o0.y = (half)((float)x0.y * (float)g0.y + (float)r0.y);
    o1.x = (half)((float)x1.x * (float)g1.x + (float)r1.x);
    o1.y = (half)((float)x1.y * (float)g1.y + (float)r1.y);
    uint2 ou = {as_type<uint>(o0), as_type<uint>(o1)};
    *(device uint2 *)(out + (size_t)gid * 4u) = ou;
}

kernel void rmsnorm_f32_k(device const float *x [[buffer(0)]],
                          device const half *w [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant rmsnorm_args &a [[buffer(3)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint warp = tid >> 5, lane = tid & 31u;
    uint row = gid * 8u + warp;
    if (row >= a.rows) return;
    uint dim = a.dim;
    device const float *xr = x + (size_t)row * dim;
    device float *orow = out + (size_t)row * dim;
    float ss = 0.0f;
    for (uint c = lane; c < dim; c += 32u) {
        float v = xr[c];
        ss += v * v;
    }
    ss = warp_sum(ss);
    float rstd = rsqrt(ss / (float)dim + a.eps);
    if (a.has_w) {
        for (uint c = lane; c < dim; c += 32u) {
            orow[c] = xr[c] * rstd * (float)w[c];
        }
    } else {
        for (uint c = lane; c < dim; c += 32u) {
            orow[c] = xr[c] * rstd;
        }
    }
}

kernel void mod_in_f32in_k(device const float *x [[buffer(0)]],
                           device const half *scale [[buffer(1)]],
                           device const half *shift [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           constant mod_args &a [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    uint total = a.rows * a.dim;
    if (gid >= total) return;
    uint c = gid % a.dim;
    out[gid] = (half)((float)x[gid] * (float)scale[c] + (float)shift[c]);
}

kernel void gate_add_f32res_k(device const half *x [[buffer(0)]],
                              device const half *gate [[buffer(1)]],
                              device const float *res [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant mod_args &a [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    uint total = a.rows * a.dim;
    if (gid >= total) return;
    uint c = gid % a.dim;
    out[gid] = res[gid] + (float)x[gid] * (float)gate[c];
}

kernel void cast_f16_to_f32_k(device const half *in [[buffer(0)]],
                              device float *out [[buffer(1)]],
                              constant elem_args &a [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    out[gid] = (float)in[gid];
}

kernel void cast_f32_to_f16_k(device const float *in [[buffer(0)]],
                              device half *out [[buffer(1)]],
                              constant elem_args &a [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    out[gid] = (half)in[gid];
}

// ============================================================ DiT patchify

kernel void patchify_f16_k(device const half *lat [[buffer(0)]],
                           device const half *cond [[buffer(1)]],
                           device half *out [[buffer(2)]],
                           constant patchify_args &a [[buffer(3)]],
                           uint tok [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint fp = a.hp * a.wp;
    uint ntoks = a.tl * fp;
    if (tok >= a.mp) return;
    device half *dst = out + (size_t)tok * a.kpad;
    if (tok >= ntoks) {
        for (uint k = tid; k < a.kpad; k += 256u) dst[k] = half(0);
        return;
    }
    uint t = tok / fp;
    uint rem = tok - t * fp;
    uint py = rem / a.wp, px = rem % a.wp;
    size_t frame_off = (size_t)t * a.hl * a.wl;
    for (uint k = tid; k < a.kpad; k += 256u) {
        half v = half(0);
        if (k < 132u) {
            uint c = k % 33u;
            uint pix = k / 33u;
            uint dx = pix & 1u, dy = pix >> 1;
            uint h = py * 2u + dy, w = px * 2u + dx;
            size_t idx = frame_off + (size_t)h * a.wl + w;
            if (c < 16u) v = lat[idx * 16u + c];
            else if (c < 32u) v = cond[idx * 16u + (c - 16u)];
            else v = (half)1.0f;
        }
        dst[k] = v;
    }
}

kernel void unpatchify_f16_k(device const half *in [[buffer(0)]],
                             device half *lat [[buffer(1)]],
                             constant unpatch_args &a [[buffer(2)]],
                             uint tok [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint fp = a.hp * a.wp;
    uint ntoks = a.tl * fp;
    if (tok >= ntoks || tid >= a.k) return;
    uint t = tok / fp;
    uint rem = tok - t * fp;
    uint py = rem / a.wp, px = rem % a.wp;
    uint k = tid;
    uint c = k % 16u;
    uint sub = k / 16u;
    uint dy = sub >> 1, dx = sub & 1u;
    uint y = py * 2u + dy, x = px * 2u + dx;
    uint wl = a.wp * 2u, hl = a.hp * 2u;
    size_t idx = (size_t)t * hl * wl + (size_t)y * wl + x;
    lat[idx * 16u + c] = in[(size_t)tok * a.k + k];
}

// ============================================================ DiT attention

kernel void attn_prep_f16_k(device const half *qkv_vid [[buffer(0)]],
                            device const half *qkv_txt [[buffer(1)]],
                            device const half *nq_vid [[buffer(2)]],
                            device const half *nk_vid [[buffer(3)]],
                            device const half *nq_txt [[buffer(4)]],
                            device const half *nk_txt [[buffer(5)]],
                            device const float *freqs [[buffer(6)]],
                            device const TokenPlan *tokens [[buffer(7)]],
                            device const WinMeta *wins [[buffer(8)]],
                            device const AttnBatch *batches [[buffer(9)]],
                            device half *Q [[buffer(10)]],
                            device half *K [[buffer(11)]],
                            device half *Vt [[buffer(12)]],
                            constant attn_prep_args &a [[buffer(13)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint win = gid.x, head = gid.y;
    if (win >= a.n_windows || head >= a.heads) return;
    uint warp = tid >> 5, lane = tid & 31u;
    WinMeta wm = wins[win];
    AttnBatch b = batches[win * a.heads + head];
    uint mp = b.mp;
    uint q_off = b.q_off;
    uint hoff = head * 128u;
    uint d0 = lane * 4u;
    for (uint j = warp; j < mp; j += 4u) {
        if (j < wm.ntok) {
            TokenPlan tp = tokens[wm.tok_start + j];
            bool is_txt = tp.is_txt != 0u;
            device const half *base = is_txt
                ? (qkv_txt + (size_t)tp.pt * a.qkv_dim)
                : (qkv_vid + (size_t)tp.src * a.qkv_dim);
            uint inner = a.qkv_dim / 3u;
            half4 qv = *(device const half4 *)(base + hoff + d0);
            half4 kv = *(device const half4 *)(base + inner + hoff + d0);
            half4 vv = *(device const half4 *)(base + 2u * inner + hoff + d0);
            float q0 = (float)qv.x, q1 = (float)qv.y, q2 = (float)qv.z, q3 = (float)qv.w;
            float k0 = (float)kv.x, k1 = (float)kv.y, k2 = (float)kv.z, k3 = (float)kv.w;
            float qss = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float kss = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float rq = rsqrt(qss / 128.0f + a.eps);
            float rk = rsqrt(kss / 128.0f + a.eps);
            device const half *wq = is_txt ? nq_txt : nq_vid;
            device const half *wk = is_txt ? nk_txt : nk_vid;
            half4 qn, kn;
            qn.x = (half)(q0 * rq * (float)wq[d0 + 0u]);
            qn.y = (half)(q1 * rq * (float)wq[d0 + 1u]);
            qn.z = (half)(q2 * rq * (float)wq[d0 + 2u]);
            qn.w = (half)(q3 * rq * (float)wq[d0 + 3u]);
            kn.x = (half)(k0 * rk * (float)wk[d0 + 0u]);
            kn.y = (half)(k1 * rk * (float)wk[d0 + 1u]);
            kn.z = (half)(k2 * rk * (float)wk[d0 + 2u]);
            kn.w = (half)(k3 * rk * (float)wk[d0 + 3u]);
            half qo[4], ko[4];
            qo[0] = qn.x; qo[1] = qn.y; qo[2] = qn.z; qo[3] = qn.w;
            ko[0] = kn.x; ko[1] = kn.y; ko[2] = kn.z; ko[3] = kn.w;
            float qarr[4] = {(float)qn.x, (float)qn.y, (float)qn.z, (float)qn.w};
            float karr[4] = {(float)kn.x, (float)kn.y, (float)kn.z, (float)kn.w};
            uint p0 = 2u * lane;
            for (uint pair = 0; pair < 2u; pair++) {
                uint p = p0 + pair;
                if (p >= 3u * a.rope_fdim || (is_txt && a.rope_mode == 1u)) continue;
                uint axis = p / a.rope_fdim;
                float fr = freqs[p % a.rope_fdim];
                float posf;
                if (a.rope_mode == 1u) {
                    uint ext = axis == 0u ? wm.dt : (axis == 1u ? wm.dh : wm.dw);
                    float localp = (float)(axis == 0u ? tp.pt : (axis == 1u ? tp.ph : tp.pw));
                    posf = ext <= 1u ? -1.0f : (-1.0f + 2.0f * localp / (float)(ext - 1u));
                } else {
                    int pos = is_txt ? tp.pt : (axis == 0u ? (int)a.txt_len + tp.pt : (axis == 1u ? tp.ph : tp.pw));
                    posf = (float)pos;
                }
                float ang = posf * fr;
                float c = cos(ang), s = sin(ang);
                float qe = qarr[2 * pair], qod = qarr[2 * pair + 1];
                float ke = karr[2 * pair], kod = karr[2 * pair + 1];
                qo[2 * pair] = (half)(qe * c - qod * s);
                qo[2 * pair + 1] = (half)(qod * c + qe * s);
                ko[2 * pair] = (half)(ke * c - kod * s);
                ko[2 * pair + 1] = (half)(kod * c + ke * s);
            }
            device half *qrow = Q + ((size_t)q_off + j) * 128u;
            device half *krow = K + ((size_t)q_off + j) * 128u;
            half4 qout; qout.x = qo[0]; qout.y = qo[1]; qout.z = qo[2]; qout.w = qo[3];
            half4 kout; kout.x = ko[0]; kout.y = ko[1]; kout.z = ko[2]; kout.w = ko[3];
            *(device half4 *)(qrow + d0) = qout;
            *(device half4 *)(krow + d0) = kout;
            device half *vbase = Vt + (size_t)q_off * 128u + j;
            vbase[(size_t)(d0 + 0u) * mp] = vv.x;
            vbase[(size_t)(d0 + 1u) * mp] = vv.y;
            vbase[(size_t)(d0 + 2u) * mp] = vv.z;
            vbase[(size_t)(d0 + 3u) * mp] = vv.w;
        } else {
            device half *qrow = Q + ((size_t)q_off + j) * 128u;
            device half *krow = K + ((size_t)q_off + j) * 128u;
            half4 z = half4(0.0h);
            *(device half4 *)(qrow + d0) = z;
            *(device half4 *)(krow + d0) = z;
            device half *vbase = Vt + (size_t)q_off * 128u + j;
            vbase[(size_t)(d0 + 0u) * mp] = 0.0h;
            vbase[(size_t)(d0 + 1u) * mp] = 0.0h;
            vbase[(size_t)(d0 + 2u) * mp] = 0.0h;
            vbase[(size_t)(d0 + 3u) * mp] = 0.0h;
        }
    }
}

kernel void attn_qk_f16_k(device const half *Q [[buffer(0)]],
                          device const half *K [[buffer(1)]],
                          device float *scores [[buffer(2)]],
                          device const AttnBatch *batches [[buffer(3)]],
                          constant attn_qk_args &a [[buffer(4)]],
                          uint3 gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    uint batch = gid.z;
    if (batch >= a.n_batches) return;
    AttnBatch b = batches[a.batch0 + batch];
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= b.mp || col0 >= b.mp) return;
    device const half *qb = Q + (size_t)b.q_off * 128u;
    device const half *kb = K + (size_t)b.q_off * 128u;
    int mp = (int)b.mp;
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)qb, dextents<int32_t, 2>(128, mp));
    auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)kb, dextents<int32_t, 2>(128, mp));
    auto mq = qt.slice(0, (int)row0);
    auto mk = kt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mq), decltype(mk), float>();
    mm.run(mq, mk, acc);
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    device float *sb = scores + (size_t)batch * a.max_mp * a.max_mp;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (row >= b.mp || col >= b.mp) continue;
        uint e = 4u * g;
        *(device float4 *)(sb + (size_t)row * b.mp + col) =
            float4(acc[e + 0u], acc[e + 1u], acc[e + 2u], acc[e + 3u]);
    }
}

kernel void attn_softmax_f16_k(device const float *scores [[buffer(0)]],
                               device half *P [[buffer(1)]],
                               device const AttnBatch *batches [[buffer(2)]],
                               constant attn_softmax_args &a [[buffer(3)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint batch = gid.y, warp = tid >> 5, lane = tid & 31u;
    if (batch >= a.n_batches) return;
    AttnBatch b = batches[a.batch0 + batch];
    uint row = gid.x * 8u + warp;
    if (row >= b.mp) return;
    size_t base = (size_t)batch * a.max_mp * a.max_mp;
    device const float *srow = scores + base + (size_t)row * b.mp;
    device half *prow = P + base + (size_t)row * b.mp;
    uint ntok = b.ntok;
    if (row >= ntok) {
        for (uint col = lane; col < b.mp; col += 32u) prow[col] = 0.0h;
        return;
    }
    float mx = -3.4e38f;
    for (uint col = lane; col < ntok; col += 32u) mx = max(mx, srow[col] * a.scale);
    mx = warp_max(mx);
    float sum = 0.0f;
    for (uint col = lane; col < ntok; col += 32u) sum += exp(srow[col] * a.scale - mx);
    sum = warp_sum(sum);
    float inv = 1.0f / sum;
    for (uint col = lane; col < b.mp; col += 32u) {
        half v = 0.0h;
        if (col < ntok) v = (half)(exp(srow[col] * a.scale - mx) * inv);
        prow[col] = v;
    }
}

kernel void attn_pv_f16_k(device const half *P [[buffer(0)]],
                          device const half *Vt [[buffer(1)]],
                          device half *out [[buffer(2)]],
                          device const AttnBatch *batches [[buffer(3)]],
                          constant attn_pv_args &a [[buffer(4)]],
                          uint3 gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    uint batch = gid.z;
    if (batch >= a.n_batches) return;
    AttnBatch b = batches[a.batch0 + batch];
    uint row0 = gid.x * TM, col0 = gid.y * TN; // col0 in {0,64} over head dim 128
    if (row0 >= b.mp) return;
    device const half *pb = P + (size_t)batch * a.max_mp * a.max_mp;
    device const half *vb = Vt + (size_t)b.q_off * 128u;
    int mp = (int)b.mp;
    auto pt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)pb, dextents<int32_t, 2>(mp, mp));
    auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)vb, dextents<int32_t, 2>(mp, 128));
    auto mp_t = pt.slice(0, (int)row0);
    auto mv = vt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mp_t), decltype(mv), float>();
    mm.run(mp_t, mv, acc);
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    device half *ob = out + (size_t)b.q_off * 128u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (row >= b.mp || col >= 128u) continue;
        uint e = 4u * g;
        half4 h; h.x = (half)acc[e + 0u]; h.y = (half)acc[e + 1u];
        h.z = (half)acc[e + 2u]; h.w = (half)acc[e + 3u];
        *(device half4 *)(ob + (size_t)row * 128u + col) = h;
    }
}

kernel void attn_gather_vid_f16_k(device const half *attn_out [[buffer(0)]],
                                  device const TokenPlan *tokens [[buffer(1)]],
                                  device const WinMeta *wins [[buffer(2)]],
                                  device const AttnBatch *batches [[buffer(3)]],
                                  device half *vid_out [[buffer(4)]],
                                  constant attn_gather_vid_args &a [[buffer(5)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint win = gid.x, head = gid.y;
    if (win >= a.n_windows || head >= a.heads) return;
    WinMeta wm = wins[win];
    AttnBatch b = batches[win * a.heads + head];
    device const half *ob = attn_out + (size_t)b.q_off * 128u;
    uint d = tid; // 0..127
    for (uint j = 0; j < wm.nvid; j++) {
        TokenPlan tp = tokens[wm.tok_start + j];
        vid_out[(size_t)tp.src * a.dim + head * 128u + d] = ob[(size_t)j * 128u + d];
    }
}

kernel void attn_gather_txt_f16_k(device const half *attn_out [[buffer(0)]],
                                  device const WinMeta *wins [[buffer(1)]],
                                  device const AttnBatch *batches [[buffer(2)]],
                                  device half *txt_out [[buffer(3)]],
                                  constant attn_gather_txt_args &a [[buffer(4)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint j = gid.x, head = gid.y;
    if (j >= a.txt_len || head >= a.heads) return;
    float acc = 0.0f;
    for (uint win = 0; win < a.n_windows; win++) {
        WinMeta wm = wins[win];
        AttnBatch b = batches[win * a.heads + head];
        uint row = wm.nvid + j;
        acc += (float)attn_out[((size_t)b.q_off + row) * 128u + tid];
    }
    acc /= (float)a.n_windows;
    txt_out[(size_t)j * a.dim + head * 128u + tid] = (half)acc;
}

kernel void attn_prep_txt_global(device const half *qkv_vid [[buffer(0)]],
                                 device const half *qkv_txt [[buffer(1)]],
                                 device const half *nk_vid [[buffer(2)]],
                                 device const half *nq_txt [[buffer(3)]],
                                 device const half *nk_txt [[buffer(4)]],
                                 device const TokenPlan *tokens [[buffer(5)]],
                                 device const AttnBatch *batches [[buffer(6)]],
                                 device half *Q [[buffer(7)]],
                                 device half *K [[buffer(8)]],
                                 device half *Vt [[buffer(9)]],
                                 constant attn_txt_global_args &a [[buffer(10)]],
                                 uint2 gid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint head = gid.y;
    if (head >= a.heads) return;
    uint warp = tid >> 5, lane = tid & 31u;
    uint mp = batches[head].mp;
    uint q_off = batches[head].q_off;
    uint ntok = a.l + a.txt_len;
    uint inner = a.qkv_dim / 3u;
    uint hoff = head * 128u;
    uint d0 = lane * 4u;
    uint j = gid.x * 4u + warp;
    if (j < mp) {
        device half *qrow = Q + ((size_t)q_off + j) * 128u;
        device half *krow = K + ((size_t)q_off + j) * 128u;
        if (j < ntok) {
            half4 qn, kn;
            half4 vv;
            if (j < a.l) {
                TokenPlan tp = tokens[j];
                device const half *base = qkv_vid + (size_t)tp.src * a.qkv_dim + hoff + d0;
                half4 kv = *(device const half4 *)(base + inner);
                vv = *(device const half4 *)(base + 2u * inner);
                float k0 = (float)kv.x, k1 = (float)kv.y, k2 = (float)kv.z, k3 = (float)kv.w;
                float rk = rsqrt(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) / 128.0f + a.eps);
                kn = half4((half)(k0 * rk * (float)nk_vid[d0]), (half)(k1 * rk * (float)nk_vid[d0 + 1u]),
                           (half)(k2 * rk * (float)nk_vid[d0 + 2u]), (half)(k3 * rk * (float)nk_vid[d0 + 3u]));
            } else {
                uint tj = j - a.l;
                device const half *base = qkv_txt + (size_t)tj * a.qkv_dim + hoff + d0;
                half4 kv = *(device const half4 *)(base + inner);
                vv = *(device const half4 *)(base + 2u * inner);
                float k0 = (float)kv.x, k1 = (float)kv.y, k2 = (float)kv.z, k3 = (float)kv.w;
                float rk = rsqrt(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) / 128.0f + a.eps);
                kn = half4((half)(k0 * rk * (float)nk_txt[d0]), (half)(k1 * rk * (float)nk_txt[d0 + 1u]),
                           (half)(k2 * rk * (float)nk_txt[d0 + 2u]), (half)(k3 * rk * (float)nk_txt[d0 + 3u]));
            }
            if (j < a.txt_len) {
                device const half *tb = qkv_txt + (size_t)j * a.qkv_dim + hoff + d0;
                half4 qv = *(device const half4 *)(tb);
                float q0 = (float)qv.x, q1 = (float)qv.y, q2 = (float)qv.z, q3 = (float)qv.w;
                float rq = rsqrt(warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) / 128.0f + a.eps);
                qn = half4((half)(q0 * rq * (float)nq_txt[d0]), (half)(q1 * rq * (float)nq_txt[d0 + 1u]),
                           (half)(q2 * rq * (float)nq_txt[d0 + 2u]), (half)(q3 * rq * (float)nq_txt[d0 + 3u]));
            } else {
                qn = half4(0.0h);
            }
            *(device half4 *)(qrow + d0) = qn;
            *(device half4 *)(krow + d0) = kn;
            device half *vbase = Vt + (size_t)q_off * 128u + j;
            vbase[(size_t)d0 * mp] = vv.x;
            vbase[(size_t)(d0 + 1u) * mp] = vv.y;
            vbase[(size_t)(d0 + 2u) * mp] = vv.z;
            vbase[(size_t)(d0 + 3u) * mp] = vv.w;
        } else {
            *(device half4 *)(qrow + d0) = half4(0.0h);
            *(device half4 *)(krow + d0) = half4(0.0h);
            device half *vbase = Vt + (size_t)q_off * 128u + j;
            vbase[(size_t)d0 * mp] = 0.0h;
            vbase[(size_t)(d0 + 1u) * mp] = 0.0h;
            vbase[(size_t)(d0 + 2u) * mp] = 0.0h;
            vbase[(size_t)(d0 + 3u) * mp] = 0.0h;
        }
    }
}

struct attn_gather_direct_args { uint32_t heads, txt_len, dim; };
kernel void attn_gather_txt_global(device const half *attn_out [[buffer(0)]],
                                   device const AttnBatch *batches [[buffer(1)]],
                                   device half *txt_out [[buffer(2)]],
                                   constant attn_gather_direct_args &a [[buffer(3)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint j = gid.x, head = gid.y;
    if (j >= a.txt_len || head >= a.heads) return;
    uint q_off = batches[head].q_off;
    txt_out[(size_t)j * a.dim + head * 128u + tid] = attn_out[((size_t)q_off + j) * 128u + tid];
}

// ============================================================ scheduler step

kernel void euler_step_f16_k(device const half *sample [[buffer(0)]],
                             device const half *noise [[buffer(1)]],
                             device half *out [[buffer(2)]],
                             constant euler_args &a [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    float x = (float)sample[gid];
    float n = (float)noise[gid];
    float pred_x0 = x - a.t_norm * n;
    float next = pred_x0;
    if (a.s_norm > 0.0f) {
        float pred_noise = x + (1.0f - a.t_norm) * n;
        next = (1.0f - a.s_norm) * pred_x0 + a.s_norm * pred_noise;
    }
    out[gid] = (half)next;
}

// ============================================================ VAE conv via im2col + linear

kernel void im2col_f16_k(device const half *x [[buffer(0)]],
                         device half *out [[buffer(1)]],
                         constant im2col_args &a [[buffer(2)]],
                         uint tok [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    if (tok >= a.mp) return;
    uint ntoks = a.Hout * a.Wout;
    uint gtok = tok + a.tok0;
    device half *dst = out + (size_t)tok * a.Kpad;
    if (gtok >= ntoks) {
        for (uint k = tid; k < a.Kpad; k += 256u) dst[k] = half(0);
        return;
    }
    uint oy = gtok / a.Wout, ox = gtok % a.Wout;
    uint K = a.KH * a.KW * a.Cin;
    int iy0 = (int)(oy * a.stride) - a.pt;
    int ix0 = (int)(ox * a.stride) - a.pl;
    for (uint k = tid; k < a.Kpad; k += 256u) {
        half v = half(0);
        if (k < K) {
            uint ci = k % a.Cin;
            uint kk = k / a.Cin;
            uint ky = kk / a.KW, kx = kk % a.KW;
            int iy = iy0 + (int)ky, ix = ix0 + (int)kx;
            if (iy >= 0 && iy < (int)a.H && ix >= 0 && ix < (int)a.W)
                v = x[((size_t)iy * a.W + ix) * a.Cstride + ci];
        }
        dst[k] = v;
    }
}

kernel void im2col3x3_v8_k(device const half *x [[buffer(0)]],
                           device half *out [[buffer(1)]],
                           constant im2col_args &a [[buffer(2)]],
                           uint gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint c8 = a.Cin >> 3;
    uint tpg = 256u / c8;
    uint lt = tid / c8;
    uint ci8 = tid - lt * c8;
    uint tok = gid * tpg + lt;
    if (tok >= a.mp) return;
    uint ntoks = a.Hout * a.Wout;
    uint gtok = tok + a.tok0;
    device half *dst = out + (size_t)tok * a.Kpad;
    if (gtok >= ntoks) {
        half4 z4 = half4(0.0h);
        for (uint kk = 0; kk < 9u; kk++) {
            device half4 *d4 = (device half4 *)(dst + kk * a.Cin + ci8 * 8u);
            d4[0] = z4;
            d4[1] = z4;
        }
        return;
    }
    uint oy = gtok / a.Wout;
    uint ox = gtok - oy * a.Wout;
    int iy0 = (int)(oy * a.stride) - a.pt;
    int ix0 = (int)(ox * a.stride) - a.pl;
    for (uint ky = 0; ky < 3u; ky++) {
        int iy = iy0 + (int)ky;
        bool yok = (iy >= 0 && iy < (int)a.H);
        for (uint kx = 0; kx < 3u; kx++) {
            int ix = ix0 + (int)kx;
            half4 lo = half4(0.0h), hi = half4(0.0h);
            if (yok && ix >= 0 && ix < (int)a.W) {
                device const half *src = x + (((size_t)iy * a.W + ix) * a.Cstride + ci8 * 8u);
                lo = *(device const half4 *)src;
                hi = *(device const half4 *)(src + 4);
            }
            device half *d = dst + (ky * 3u + kx) * a.Cin + ci8 * 8u;
            *(device half4 *)d = lo;
            *(device half4 *)(d + 4) = hi;
        }
    }
}

// Direct 3x3 conv (stride 1, pad 1): padded NHWC input + tap-major weights.
kernel void pad_img_f16_k(device const half *x [[buffer(0)]],
                          device half *pad [[buffer(1)]],
                          constant pad_args &a [[buffer(2)]],
                          uint2 gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint vec = gid.x * 256u + tid;
    uint row_vecs = (a.mp + 2u) * a.vpt;
    if (vec >= row_vecs || gid.y >= a.h + 2u) return;
    uint r = gid.y;
    uint col = vec >> a.vshift;
    uint c8 = vec & (a.vpt - 1u);
    uint4 v = {0u, 0u, 0u, 0u};
    if (r >= 1u && r <= a.h && col >= 1u && col <= a.w) {
        size_t so = (((size_t)(r - 1u) * a.w + (col - 1u)) * a.vpt + c8) * 8u;
        v = *(device const uint4 *)(x + so);
    }
    size_t doff = ((size_t)r * row_vecs + vec) * 8u;
    *(device uint4 *)(pad + doff) = v;
}

// Fused groupnorm(affine) + SiLU + zero-pad into the conv input buffer.
kernel void pad_img_gn_silu_f16_k(device const half *x [[buffer(0)]],
                                  device const half *w [[buffer(1)]],
                                  device const half *bias [[buffer(2)]],
                                  device const float *stats [[buffer(3)]],
                                  device half *pad [[buffer(4)]],
                                  constant pad_gn_args &a [[buffer(5)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint vec = gid.x * 256u + tid;
    uint row_vecs = (a.mp + 2u) * a.vpt;
    if (vec >= row_vecs || gid.y >= a.h + 2u) return;
    uint r = gid.y;
    uint col = vec >> a.vshift;
    uint c8 = vec & (a.vpt - 1u);
    size_t doff = ((size_t)r * row_vecs + vec) * 8u;
    uint4 outv = {0u, 0u, 0u, 0u};
    if (r >= 1u && r <= a.h && col >= 1u && col <= a.w) {
        uint cbase = c8 << 3;
        size_t so = (((size_t)(r - 1u) * a.w + (col - 1u)) * a.vpt + c8) * 8u;
        uint4 ux = *(device const uint4 *)(x + so);
        uint4 uw = *(device const uint4 *)(w + cbase);
        uint4 ub = *(device const uint4 *)(bias + cbase);
        half2 xp[4] = {as_type<half2>(ux.x), as_type<half2>(ux.y), as_type<half2>(ux.z), as_type<half2>(ux.w)};
        half2 wp[4] = {as_type<half2>(uw.x), as_type<half2>(uw.y), as_type<half2>(uw.z), as_type<half2>(uw.w)};
        half2 bp[4] = {as_type<half2>(ub.x), as_type<half2>(ub.y), as_type<half2>(ub.z), as_type<half2>(ub.w)};
        uint gsize = a.ch / a.groups;
        uint g0 = cbase / gsize;
        uint g1 = (cbase + 7u) / gsize;
        float mA = stats[g0], iA = stats[a.groups + g0];
        float mB = stats[g1], iB = stats[a.groups + g1];
        half2 hv[4];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
            float m = (k < 2 || g0 == g1) ? mA : mB;
            float iv = (k < 2 || g0 == g1) ? iA : iB;
            float y0 = ((float)xp[k].x - m) * iv * (float)wp[k].x + (float)bp[k].x;
            float y1 = ((float)xp[k].y - m) * iv * (float)wp[k].y + (float)bp[k].y;
            hv[k].x = (half)silu_f((float)(half)y0);
            hv[k].y = (half)silu_f((float)(half)y1);
        }
        outv = {as_type<uint>(hv[0]), as_type<uint>(hv[1]), as_type<uint>(hv[2]), as_type<uint>(hv[3])};
    }
    *(device uint4 *)(pad + doff) = outv;
}

kernel void conv_taps_f16_k(device const half *src [[buffer(0)]],
                            device half *dst [[buffer(1)]],
                            constant conv_tap_args &a [[buffer(2)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint kk = gid.y;
    uint vpt = a.cin >> 3;
    uint vec = gid.x * 256u + tid;
    uint total = a.npad * vpt;
    if (vec >= total) return;
    uint co = vec / vpt;
    uint c8 = vec - co * vpt;
    size_t so = ((size_t)co * a.kpad + (size_t)kk * a.cin + c8 * 8u);
    size_t doff = ((size_t)kk * a.npad * a.cin) + (size_t)co * a.cin + c8 * 8u;
    *(device uint4 *)(dst + doff) = *(device const uint4 *)(src + so);
}

kernel void conv3x3_f16(device const half *pad [[buffer(0)]],
                        device const half *wt [[buffer(1)]],
                        device const half *bias [[buffer(2)]],
                        device half *out [[buffer(3)]],
                        device const half *resid [[buffer(4)]],
                        constant conv3x3_args &a [[buffer(5)]],
                        uint3 gid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN, oy = gid.z;
    if (row0 >= a.W || col0 >= a.Npad || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(pad + ((size_t)oy * row_tokens + row0) * cin),
        dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * cin),
        dextents<int32_t, 2>((int)cin, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    for (uint ky = 0; ky < 3u; ky++) {
        uint iy = oy + ky;
        for (uint kx = 0; kx < 3u; kx++) {
            uint kk = ky * 3u + kx;
            auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half *)(pad + ((size_t)iy * row_tokens + row0 + kx) * cin),
                dextents<int32_t, 2>((int)cin, TM));
            auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half *)(wt + ((size_t)kk * a.Npad + col0) * cin),
                dextents<int32_t, 2>((int)cin, TN));
            mm.run(at, bt, acc);
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = ((size_t)oy * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}

kernel void groupnorm_f16_k(device const half *x [[buffer(0)]],
                            device const half *w [[buffer(1)]],
                            device const half *bias [[buffer(2)]],
                            device half *out [[buffer(3)]],
                            constant gn_args &a [[buffer(4)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint g = gid.x, s = gid.y;
    uint gsize = a.ch / a.groups;
    uint total = a.elems * gsize;
    device const half *xs = x + (size_t)s * a.elems * a.ch;
    device half *os = out + (size_t)s * a.elems * a.ch;
    float sum = 0.0f, sumsq = 0.0f;
    for (uint e = tid; e < total; e += 256u) {
        uint pos = e / gsize, cg = e % gsize;
        uint c = g * gsize + cg;
        float v = (float)xs[(size_t)pos * a.ch + c];
        sum += v;
        sumsq += v * v;
    }
    threadgroup float sh[256];
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) sh[tid] += sh[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh[0] / (float)total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) sh[tid] += sh[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var = sh[0] / (float)total - mean * mean;
    float inv = rsqrt(var + a.eps);
    for (uint e = tid; e < total; e += 256u) {
        uint pos = e / gsize, cg = e % gsize;
        uint c = g * gsize + cg;
        float v = (float)xs[(size_t)pos * a.ch + c];
        float yv = (v - mean) * inv * (float)w[c] + (float)bias[c];
        os[(size_t)pos * a.ch + c] = (half)yv;
    }
}

kernel void groupnorm_silu_f16_k(device const half *x [[buffer(0)]],
                                 device const half *w [[buffer(1)]],
                                 device const half *bias [[buffer(2)]],
                                 device half *out [[buffer(3)]],
                                 constant gn_args &a [[buffer(4)]],
                                 uint2 gid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint g = gid.x, s = gid.y;
    uint gsize = a.ch / a.groups;
    uint total = a.elems * gsize;
    device const half *xs = x + (size_t)s * a.elems * a.ch;
    device half *os = out + (size_t)s * a.elems * a.ch;
    float sum = 0.0f, sumsq = 0.0f;
    for (uint e = tid; e < total; e += 256u) {
        uint pos = e / gsize, cg = e % gsize;
        uint c = g * gsize + cg;
        float v = (float)xs[(size_t)pos * a.ch + c];
        sum += v;
        sumsq += v * v;
    }
    threadgroup float sh[256];
    sh[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) sh[tid] += sh[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh[0] / (float)total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) sh[tid] += sh[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var = sh[0] / (float)total - mean * mean;
    float inv = rsqrt(var + a.eps);
    for (uint e = tid; e < total; e += 256u) {
        uint pos = e / gsize, cg = e % gsize;
        uint c = g * gsize + cg;
        float v = (float)xs[(size_t)pos * a.ch + c];
        float yv = (v - mean) * inv * (float)w[c] + (float)bias[c];
        half yh = (half)yv;
        os[(size_t)pos * a.ch + c] = (half)silu_f((float)yh);
    }
}

// Parallel channel-last groupnorm: chunked stats -> finalize -> vectorized apply.
// Layout per chunk: groups sum then groups sumsq (2*groups floats).
kernel void gn_stats_f16_k(device const half *x [[buffer(0)]],
                           device float *part [[buffer(1)]],
                           constant gn_stats_args &a [[buffer(2)]],
                           uint chunk [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint r0 = chunk * a.rows_per_chunk;
    uint r1 = min(r0 + a.rows_per_chunk, a.elems);
    uint qpr = a.ch >> 2;
    uint qcol = tid % qpr;
    uint c4 = qcol << 2;
    uint group = c4 / (a.ch / a.groups);
    uint lane_rows = 256u / qpr;
    uint rstart = r0 + tid / qpr;
    float s = 0.0f, ss = 0.0f;
    for (uint r = rstart; r < r1; r += lane_rows) {
        uint2 u = *(device const uint2 *)(x + (size_t)r * a.ch + c4);
        half2 p0 = as_type<half2>(u.x);
        half2 p1 = as_type<half2>(u.y);
        float v0 = (float)p0.x, v1 = (float)p0.y, v2 = (float)p1.x, v3 = (float)p1.y;
        s += v0 + v1 + v2 + v3;
        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    threadgroup float sh[256];
    threadgroup float sh2[256];
    sh[tid] = s;
    sh2[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.groups) {
        uint gsize = a.ch / a.groups;
        uint per = gsize >> 2;
        uint reps = 256u / qpr;
        float ts = 0.0f, tss = 0.0f;
        for (uint rep = 0; rep < reps; rep++) {
            uint base = rep * qpr + (tid * gsize >> 2);
            for (uint j = 0; j < per; j++) {
                ts += sh[base + j];
                tss += sh2[base + j];
            }
        }
        part[(size_t)chunk * a.groups * 2u + tid] = ts;
        part[(size_t)chunk * a.groups * 2u + a.groups + tid] = tss;
    }
}

kernel void gn_finalize_f16_k(device const float *part [[buffer(0)]],
                              device float *stats [[buffer(1)]],
                              constant gn_fin_args &a [[buffer(2)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (tid >= a.groups) return;
    float s = 0.0f, ss = 0.0f;
    uint stride = a.groups * 2u;
    for (uint c = 0; c < a.nchunks; c++) {
        s += part[(size_t)c * stride + tid];
        ss += part[(size_t)c * stride + a.groups + tid];
    }
    float total = (float)a.elems * (float)(a.ch / a.groups);
    float mean = s / total;
    float var = ss / total - mean * mean;
    if (var < 0.0f) var = 0.0f;
    stats[tid] = mean;
    stats[a.groups + tid] = rsqrt(var + a.eps);
}

kernel void gn_apply_f16_k(device const half *x [[buffer(0)]],
                           device const half *w [[buffer(1)]],
                           device const half *bias [[buffer(2)]],
                           device const float *stats [[buffer(3)]],
                           device half *out [[buffer(4)]],
                           constant gn_apply_args &a [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    uint qpr = a.ch >> 2;
    uint totalq = a.elems * qpr;
    if (gid >= totalq) return;
    uint qcol = gid & (qpr - 1u);
    uint c4 = qcol << 2;
    uint g = (qcol * 4u) / (a.ch / a.groups);
    float mean = stats[g];
    float inv = stats[a.groups + g];
    uint2 ux = *(device const uint2 *)(x + (size_t)gid * 4u);
    uint2 uw = *(device const uint2 *)(w + c4);
    uint2 ub = *(device const uint2 *)(bias + c4);
    half2 x0 = as_type<half2>(ux.x), x1 = as_type<half2>(ux.y);
    half2 w0 = as_type<half2>(uw.x), w1 = as_type<half2>(uw.y);
    half2 b0 = as_type<half2>(ub.x), b1 = as_type<half2>(ub.y);
    float y0 = ((float)x0.x - mean) * inv * (float)w0.x + (float)b0.x;
    float y1 = ((float)x0.y - mean) * inv * (float)w0.y + (float)b0.y;
    float y2 = ((float)x1.x - mean) * inv * (float)w1.x + (float)b1.x;
    float y3 = ((float)x1.y - mean) * inv * (float)w1.y + (float)b1.y;
    half h0 = (half)y0, h1 = (half)y1, h2 = (half)y2, h3 = (half)y3;
    if (a.act == 1u) {
        h0 = (half)silu_f((float)h0);
        h1 = (half)silu_f((float)h1);
        h2 = (half)silu_f((float)h2);
        h3 = (half)silu_f((float)h3);
    }
    half2 lo; lo.x = h0; lo.y = h1;
    half2 hi; hi.x = h2; hi.y = h3;
    uint2 ou = {as_type<uint>(lo), as_type<uint>(hi)};
    *(device uint2 *)(out + (size_t)gid * 4u) = ou;
}

kernel void transpose_vt_f16_k(device const half *v [[buffer(0)]],
                               device half *vt [[buffer(1)]],
                               constant transpose_args &a [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    uint t = gid / a.cols;
    uint d = gid % a.cols;
    if (t >= a.rows) return;
    vt[(size_t)d * a.mp + t] = v[(size_t)t * a.cols + d];
}

kernel void upsample_shuffle_f16_k(device const half *up [[buffer(0)]],
                                   device half *out [[buffer(1)]],
                                   constant upsample_args &a [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint H2 = a.H * 2u, W2 = a.W * 2u;
    uint64_t total = (uint64_t)H2 * W2 * a.vpt;
    if ((uint64_t)gid >= total) return;
    uint vpt = a.vpt;
    uint c8 = gid & (vpt - 1u);
    uint pix = gid >> a.vshift;
    uint oy = pix / W2, ox = pix - oy * W2;
    uint y = oy >> 1, x = ox >> 1;
    uint block = (oy & 1u) * 2u + (ox & 1u);
    size_t sv = ((((size_t)y * a.W + x) * 4u + block) * vpt + c8) * 8u;
    *(device uint4 *)(out + (size_t)gid * 8u) = *(device const uint4 *)(up + sv);
}

// ============================================================ VAE single-head attention (head_dim=512)

kernel void vae_qk_f16_k(device const half *Q [[buffer(0)]],
                         device const half *K [[buffer(1)]],
                         device float *scores [[buffer(2)]],
                         constant vae_qk_args &a [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    tile2d t = swz_tiles(gid, a.gxm, a.gyn, a.bm, a.bn);
    if (t.mi >= a.gxm || t.ni >= a.gyn) return;
    uint row0 = t.mi * TM, col0 = t.ni * TN;
    if (row0 >= a.rows || col0 >= a.mp) return;
    int rows = (int)a.rows, mp = (int)a.mp;
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)Q, dextents<int32_t, 2>(512, rows));
    auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)K, dextents<int32_t, 2>(512, mp));
    auto mq = qt.slice(0, (int)row0);
    auto mk = kt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mq), decltype(mk), float>();
    mm.run(mq, mk, acc);
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (row >= a.rows || col >= a.mp) continue;
        uint e = 4u * g;
        *(device float4 *)(scores + (size_t)row * a.mp + col) =
            float4(acc[e + 0u], acc[e + 1u], acc[e + 2u], acc[e + 3u]);
    }
}

kernel void vae_softmax_f16_k(device const float *scores [[buffer(0)]],
                              device half *P [[buffer(1)]],
                              constant vae_softmax_args &a [[buffer(2)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint warp = tid >> 5, lane = tid & 31u;
    uint row = gid * 8u + warp;
    if (row >= a.rows) return;
    device const float *srow = scores + (size_t)row * a.mp;
    device half *prow = P + (size_t)row * a.mp;
    uint ntok = a.ntok;
    if (row >= ntok) {
        for (uint col = lane; col < a.mp; col += 32u) prow[col] = 0.0h;
        return;
    }
    float sc = a.scale;
    float m = -3.4e38f;
    float s = 0.0f;
    uint nvec = ntok >> 2;
    for (uint v = lane; v < nvec; v += 32u) {
        float4 x = *(device const float4 *)(srow + (size_t)v * 4u);
        float xs[4] = {x.x * sc, x.y * sc, x.z * sc, x.w * sc};
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            float vv = xs[i];
            if (vv > m) { s = s * exp(m - vv) + 1.0f; m = vv; }
            else { s += exp(vv - m); }
        }
    }
    for (uint col = nvec * 4u + lane; col < ntok; col += 32u) {
        float vv = srow[col] * sc;
        if (vv > m) { s = s * exp(m - vv) + 1.0f; m = vv; }
        else { s += exp(vv - m); }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
        float mo = simd_shuffle_xor(m, off);
        float so = simd_shuffle_xor(s, off);
        float mn = max(m, mo);
        s = s * exp(m - mn) + so * exp(mo - mn);
        m = mn;
    }
    float inv = 1.0f / s;
    for (uint v = lane; v < nvec; v += 32u) {
        float4 x = *(device const float4 *)(srow + (size_t)v * 4u);
        half2 lo; lo.x = (half)(exp(x.x * sc - m) * inv); lo.y = (half)(exp(x.y * sc - m) * inv);
        half2 hi; hi.x = (half)(exp(x.z * sc - m) * inv); hi.y = (half)(exp(x.w * sc - m) * inv);
        uint2 o = {as_type<uint>(lo), as_type<uint>(hi)};
        *(device uint2 *)(prow + (size_t)v * 4u) = o;
    }
    for (uint col = nvec * 4u + lane; col < a.mp; col += 32u) {
        half h = 0.0h;
        if (col < ntok) h = (half)(exp(srow[col] * sc - m) * inv);
        prow[col] = h;
    }
}

kernel void vae_pv_f16_k(device const half *P [[buffer(0)]],
                         device const half *Vt [[buffer(1)]],
                         device half *out [[buffer(2)]],
                         constant vae_pv_args &a [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    tile2d t = swz_tiles(gid, a.gxm, a.gyn, a.bm, a.bn);
    if (t.mi >= a.gxm || t.ni >= a.gyn) return;
    uint row0 = t.mi * TM, col0 = t.ni * TN; // col0 over 512
    if (row0 >= a.rows || col0 >= 512u) return;
    int mp = (int)a.mp;
    auto pt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)P, dextents<int32_t, 2>(mp, (int)a.rows));
    auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)Vt, dextents<int32_t, 2>(mp, 512));
    auto mp_t = pt.slice(0, (int)row0);
    auto mv = vt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mp_t), decltype(mv), float>();
    mm.run(mp_t, mv, acc);
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (row >= a.rows || col >= 512u) continue;
        uint e = 4u * g;
        half4 h; h.x = (half)acc[e + 0u]; h.y = (half)acc[e + 1u];
        h.z = (half)acc[e + 2u]; h.w = (half)acc[e + 3u];
        *(device half4 *)(out + (size_t)row * 512u + col) = h;
    }
}

// ============================================================ wavelet color correction (f32, channels-last)

kernel void wavelet_blur_f32_k(device const float *x [[buffer(0)]],
                               device float *out [[buffer(1)]],
                               constant wavelet_args &a [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    uint64_t total = (uint64_t)a.H * a.W * a.ch;
    if ((uint64_t)gid >= total) return;
    uint c = gid % a.ch;
    uint pix = gid / a.ch;
    int y = (int)(pix / a.W), x0 = (int)(pix % a.W);
    int r = a.radius;
    if (r < 1) r = 1;
    int maxr = max(1, min((int)a.H, (int)a.W) / 8);
    if (r > maxr) r = maxr;
    const float k[3][3] = {
        {0.0625f, 0.125f, 0.0625f},
        {0.125f, 0.25f, 0.125f},
        {0.0625f, 0.125f, 0.0625f},
    };
    float acc = 0.0f;
    for (int ky = 0; ky < 3; ky++) {
        int yy = y + (ky - 1) * r;
        yy = min(max(yy, 0), (int)a.H - 1);
        for (int kx = 0; kx < 3; kx++) {
            int xx = x0 + (kx - 1) * r;
            xx = min(max(xx, 0), (int)a.W - 1);
            acc += k[ky][kx] * x[((uint64_t)yy * a.W + xx) * a.ch + c];
        }
    }
    out[gid] = acc;
}

kernel void wavelet_combine_f32_k(device const float *high [[buffer(0)]],
                                  device const float *low [[buffer(1)]],
                                  device float *out [[buffer(2)]],
                                  constant combine_args &a [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    out[gid] = clamp(high[gid] + low[gid], -1.0f, 1.0f);
}

kernel void sub_acc_f32_k(device float *acc [[buffer(0)]],
                          device const float *cur [[buffer(1)]],
                          device const float *low [[buffer(2)]],
                          constant combine_args &a [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    acc[gid] += cur[gid] - low[gid];
}

kernel void copy_f32_k(device const float *x [[buffer(0)]],
                       device float *y [[buffer(1)]],
                       constant combine_args &a [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    y[gid] = x[gid];
}

// ============================================================ video VAE kernels

kernel void conv3x3_f16_128(device const half *pad [[buffer(0)]],
                            device const half *wt [[buffer(1)]],
                            device const half *bias [[buffer(2)]],
                            device half *out [[buffer(3)]],
                            device const half *resid [[buffer(4)]],
                            constant conv3x3_args &a [[buffer(5)]],
                            uint3 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 128;
    uint row0 = gid.x * TM, col0 = gid.y * TN, oy = gid.z;
    if (row0 >= a.W || col0 >= a.Npad || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(pad + ((size_t)oy * row_tokens + row0) * cin),
        dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * cin),
        dextents<int32_t, 2>((int)cin, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint ky = 0; ky < 3u; ky++) {
        uint iy = oy + ky;
        #pragma clang loop unroll(full)
        for (uint kx = 0; kx < 3u; kx++) {
            uint kk = ky * 3u + kx;
            auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half *)(pad + ((size_t)iy * row_tokens + row0 + kx) * cin),
                dextents<int32_t, 2>((int)cin, TM));
            auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half *)(wt + ((size_t)kk * a.Npad + col0) * cin),
                dextents<int32_t, 2>((int)cin, TN));
            mm.run(at, bt, acc);
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 16; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 3) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u + ((g >> 2) & 1u) * 64u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = ((size_t)oy * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u];
            float v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}


struct conv3d_pack_args { uint32_t cout, cin, npad, kt9; };
kernel void pack_conv3d_taps_f16_k(device const half *src [[buffer(0)]],
                                   device half *dst [[buffer(1)]],
                                   constant conv3d_pack_args &a [[buffer(2)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint kk = gid.y;
    if (kk >= a.kt9) return;
    uint vpt = a.cin >> 3;
    uint vec = gid.x * 256u + tid;
    uint total = a.npad * vpt;
    if (vec >= total) return;
    uint co = vec / vpt;
    uint c8 = vec - co * vpt;
    uint4 v = {0u, 0u, 0u, 0u};
    if (co < a.cout) {
        size_t so = ((size_t)co * a.kt9 + kk) * a.cin + c8 * 8u;
        v = *(device const uint4 *)(src + so);
    }
    size_t doff = ((size_t)kk * a.npad + co) * a.cin + c8 * 8u;
    *(device uint4 *)(dst + doff) = v;
}


struct pack_conv3d_t_inter_args { uint32_t cout, cin, kt, kt9, npad, ktcin; };
kernel void pack_conv3d_taps_t_f16_k(device const half *src [[buffer(0)]],
                                     device half *dst [[buffer(1)]],
                                     constant pack_conv3d_t_inter_args &a [[buffer(2)]],
                                     uint2 gid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint spk = gid.y; // 0..8 spatial tap
    if (spk >= 9u) return;
    uint vpt = a.cin >> 3;
    uint vec = gid.x * 256u + tid;
    uint total = a.npad * vpt;
    if (vec >= total) return;
    uint co = vec / vpt;
    uint c8 = vec - co * vpt;
    uint ky = spk / 3u, kx = spk - ky * 3u;
    for (uint ti = 0; ti < a.kt; ti++) {
        uint4 v = {0u, 0u, 0u, 0u};
        if (co < a.cout) {
            size_t so = (((size_t)co * a.kt + ti) * 9u + spk) * a.cin + c8 * 8u;
            v = *(device const uint4 *)(src + so);
        }
        size_t doff = ((size_t)spk * a.npad + co) * a.ktcin + ti * a.cin + c8 * 8u;
        *(device uint4 *)(dst + doff) = v;
    }
}

struct pad_inter_args { uint32_t h, w, mp, cin, T, Ttot, mem, vpt, vshift, groups, has_norm, gn_window; };
kernel void pad_video_inter_f16_k(device const half *x [[buffer(0)]],
                                  device const half *w [[buffer(1)]],
                                  device const half *bias [[buffer(2)]],
                                  device const float *stats [[buffer(3)]],
                                  device const half *mem [[buffer(4)]],
                                  device half *pad [[buffer(5)]],
                                  constant pad_inter_args &a [[buffer(6)]],
                                  uint3 gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint slot = gid.z;
    if (slot >= a.Ttot) return;
    uint row_vecs = (a.mp + 2u) * a.vpt;
    uint vec = gid.x * 256u + tid;
    if (vec >= row_vecs || gid.y >= a.h + 2u) return;
    uint r = gid.y;
    uint col = vec >> a.vshift;
    uint c8 = vec & (a.vpt - 1u);
    uint row_tokens = a.mp + 2u;
    size_t sp = (size_t)r * row_tokens + col;
    size_t doff = (sp * a.Ttot + slot) * a.cin + c8 * 8u;
    uint4 outv = {0u, 0u, 0u, 0u};
    if (r >= 1u && r <= a.h && col >= 1u && col <= a.w) {
        if (slot < a.mem) {
            if (a.mem > 0u) {
                size_t mo = (sp * a.mem + slot) * a.cin + c8 * 8u;
                outv = *(device const uint4 *)(mem + mo);
            }
        } else {
            uint frame = slot - a.mem;
            if (frame < a.T) {
                size_t so = (((size_t)frame * a.h * a.w + (size_t)(r - 1u) * a.w + (col - 1u)) * a.vpt + c8) * 8u;
                uint4 ux = *(device const uint4 *)(x + so);
                if (a.has_norm != 0u) {
                    uint cbase = c8 << 3;
                    uint4 uw = *(device const uint4 *)(w + cbase);
                    uint4 ub = *(device const uint4 *)(bias + cbase);
                    half2 xp[4] = {as_type<half2>(ux.x), as_type<half2>(ux.y), as_type<half2>(ux.z), as_type<half2>(ux.w)};
                    half2 wp[4] = {as_type<half2>(uw.x), as_type<half2>(uw.y), as_type<half2>(uw.z), as_type<half2>(uw.w)};
                    half2 bp[4] = {as_type<half2>(ub.x), as_type<half2>(ub.y), as_type<half2>(ub.z), as_type<half2>(ub.w)};
                    uint gsize = a.cin / a.groups;
                    uint g0 = cbase / gsize;
                    uint g1 = (cbase + 7u) / gsize;
                    size_t soff = (size_t)(frame / a.gn_window) * (size_t)(2u * a.groups);
                    float mA = stats[soff + g0], iA = stats[soff + a.groups + g0];
                    float mB = stats[soff + g1], iB = stats[soff + a.groups + g1];
                    half2 hv[4];
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < 4; k++) {
                        float m = (k < 2 || g0 == g1) ? mA : mB;
                        float iv = (k < 2 || g0 == g1) ? iA : iB;
                        float y0 = ((float)xp[k].x - m) * iv * (float)wp[k].x + (float)bp[k].x;
                        float y1 = ((float)xp[k].y - m) * iv * (float)wp[k].y + (float)bp[k].y;
                        hv[k].x = (half)silu_f((float)(half)y0);
                        hv[k].y = (half)silu_f((float)(half)y1);
                    }
                    outv = {as_type<uint>(hv[0]), as_type<uint>(hv[1]), as_type<uint>(hv[2]), as_type<uint>(hv[3])};
                } else {
                    outv = ux;
                }
            }
        }
    }
    *(device uint4 *)(pad + doff) = outv;
}

struct conv3d_inter_mem_args { uint32_t h, w, mp, cin, Ttot, mem, vpt, vshift; };
kernel void conv3d_inter_mem_f16_k(device const half *pad [[buffer(0)]],
                                   device half *mem [[buffer(1)]],
                                   constant conv3d_inter_mem_args &a [[buffer(2)]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    // grid: x over row vecs, y over spatial rows, z over mem slots
    uint slot = gid.z;
    if (slot >= a.mem) return;
    uint row_vecs = (a.mp + 2u) * a.vpt;
    uint vec = gid.x * 256u + tid;
    if (vec >= row_vecs || gid.y >= a.h + 2u) return;
    size_t sp = (size_t)gid.y * (a.mp + 2u) + (vec >> a.vshift);
    uint c8 = vec & (a.vpt - 1u);
    size_t soff = (sp * a.Ttot + (a.Ttot - a.mem + slot)) * a.cin + c8 * 8u;
    size_t doff = (sp * a.mem + slot) * a.cin + c8 * 8u;
    *(device uint4 *)(mem + doff) = *(device const uint4 *)(pad + soff);
}

struct mem_update_args { uint32_t frame_halves, kt, st, T, m, active; };
kernel void mem_update_f16_k(device const half *cur [[buffer(0)]],
                             device const half *oldmem [[buffer(1)]],
                             device half *newmem [[buffer(2)]],
                             constant mem_update_args &a [[buffer(3)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint s = gid.y;
    uint vec = gid.x * 256u + tid;
    uint nvec = a.frame_halves >> 3;
    if (s >= a.m || vec >= nvec) return;
    uint kind = 0u, idx = 0u;
    if (a.active != 0u) {
        uint rel = a.T + s;
        if (rel < a.m) {
            kind = 1u;
            idx = rel;
        } else {
            idx = rel - a.m;
        }
    } else {
        uint pad = a.kt - 1u;
        uint full_idx = pad + a.T - a.m + s;
        if (full_idx < pad) idx = 0u;
        else idx = full_idx - pad;
    }
    device const half *src = kind == 1u
        ? (oldmem + (size_t)idx * a.frame_halves)
        : (cur + (size_t)idx * a.frame_halves);
    device half *dst = newmem + (size_t)s * a.frame_halves;
    *(device uint4 *)(dst + (size_t)vec * 8u) = *(device const uint4 *)(src + (size_t)vec * 8u);
}

struct pad_video_args { uint32_t h, w, mp, cin, T, vpt, vshift; };
kernel void pad_video_f16_k(device const half *x [[buffer(0)]],
                            device half *pad [[buffer(1)]],
                            constant pad_video_args &a [[buffer(2)]],
                            uint3 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint frame = gid.z;
    if (frame >= a.T) return;
    uint row_vecs = (a.mp + 2u) * a.vpt;
    uint vec = gid.x * 256u + tid;
    if (vec >= row_vecs || gid.y >= a.h + 2u) return;
    uint r = gid.y;
    uint col = vec >> a.vshift;
    uint c8 = vec & (a.vpt - 1u);
    uint4 v = {0u, 0u, 0u, 0u};
    if (r >= 1u && r <= a.h && col >= 1u && col <= a.w) {
        size_t so = (((size_t)frame * a.h * a.w + (size_t)(r - 1u) * a.w + (col - 1u)) * a.vpt + c8) * 8u;
        v = *(device const uint4 *)(x + so);
    }
    size_t frame_halves = (size_t)(a.h + 2u) * (a.mp + 2u) * a.cin;
    size_t doff = (size_t)frame * frame_halves + ((size_t)r * row_vecs + vec) * 8u;
    *(device uint4 *)(pad + doff) = v;
}

struct pad_video_gn_args { uint32_t h, w, mp, cin, T, vpt, vshift, groups, gn_window; };
kernel void pad_video_gn_silu_f16_k(device const half *x [[buffer(0)]],
                                    device const half *w [[buffer(1)]],
                                    device const half *bias [[buffer(2)]],
                                    device const float *stats [[buffer(3)]],
                                    device half *pad [[buffer(4)]],
                                    constant pad_video_gn_args &a [[buffer(5)]],
                                    uint3 gid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint frame = gid.z;
    if (frame >= a.T) return;
    uint row_vecs = (a.mp + 2u) * a.vpt;
    uint vec = gid.x * 256u + tid;
    if (vec >= row_vecs || gid.y >= a.h + 2u) return;
    uint r = gid.y;
    uint col = vec >> a.vshift;
    uint c8 = vec & (a.vpt - 1u);
    uint4 outv = {0u, 0u, 0u, 0u};
    if (r >= 1u && r <= a.h && col >= 1u && col <= a.w) {
        uint cbase = c8 << 3;
        size_t so = (((size_t)frame * a.h * a.w + (size_t)(r - 1u) * a.w + (col - 1u)) * a.vpt + c8) * 8u;
        uint4 ux = *(device const uint4 *)(x + so);
        uint4 uw = *(device const uint4 *)(w + cbase);
        uint4 ub = *(device const uint4 *)(bias + cbase);
        half2 xp[4] = {as_type<half2>(ux.x), as_type<half2>(ux.y), as_type<half2>(ux.z), as_type<half2>(ux.w)};
        half2 wp[4] = {as_type<half2>(uw.x), as_type<half2>(uw.y), as_type<half2>(uw.z), as_type<half2>(uw.w)};
        half2 bp[4] = {as_type<half2>(ub.x), as_type<half2>(ub.y), as_type<half2>(ub.z), as_type<half2>(ub.w)};
        uint gsize = a.cin / a.groups;
        uint g0 = cbase / gsize;
        uint g1 = (cbase + 7u) / gsize;
        size_t soff = (size_t)(frame / a.gn_window) * (size_t)(2u * a.groups);
        float mA = stats[soff + g0], iA = stats[soff + a.groups + g0];
        float mB = stats[soff + g1], iB = stats[soff + a.groups + g1];
        half2 hv[4];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
            float m = (k < 2 || g0 == g1) ? mA : mB;
            float iv = (k < 2 || g0 == g1) ? iA : iB;
            float y0 = ((float)xp[k].x - m) * iv * (float)wp[k].x + (float)bp[k].x;
            float y1 = ((float)xp[k].y - m) * iv * (float)wp[k].y + (float)bp[k].y;
            hv[k].x = (half)silu_f((float)(half)y0);
            hv[k].y = (half)silu_f((float)(half)y1);
        }
        outv = {as_type<uint>(hv[0]), as_type<uint>(hv[1]), as_type<uint>(hv[2]), as_type<uint>(hv[3])};
    }
    size_t frame_halves = (size_t)(a.h + 2u) * (a.mp + 2u) * a.cin;
    size_t doff = (size_t)frame * frame_halves + ((size_t)r * row_vecs + vec) * 8u;
    *(device uint4 *)(pad + doff) = outv;
}

struct gn_stats_video_args { uint32_t elems, ch, groups, frames, rows_per_chunk, nchunks, window; };
kernel void gn_stats_video_f16_k(device const half *x [[buffer(0)]],
                                 device float *part [[buffer(1)]],
                                 constant gn_stats_video_args &a [[buffer(2)]],
                                 uint2 gid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint chunk = gid.x, win = gid.y;
    uint f0 = win * a.window;
    uint f1 = min(f0 + a.window, a.frames);
    if (f0 >= a.frames) return;
    uint r0 = chunk * a.rows_per_chunk;
    uint r1 = min(r0 + a.rows_per_chunk, a.elems);
    uint qpr = a.ch >> 2;
    uint qcol = tid % qpr;
    uint c4 = qcol << 2;
    uint lane_rows = 256u / qpr;
    uint rstart = r0 + tid / qpr;
    float s = 0.0f, ss = 0.0f;
    for (uint frame = f0; frame < f1; frame++) {
        device const half *xf = x + (size_t)frame * a.elems * a.ch;
        for (uint r = rstart; r < r1; r += lane_rows) {
            uint2 u = *(device const uint2 *)(xf + (size_t)r * a.ch + c4);
            half2 p0 = as_type<half2>(u.x);
            half2 p1 = as_type<half2>(u.y);
            float v0 = (float)p0.x, v1 = (float)p0.y, v2 = (float)p1.x, v3 = (float)p1.y;
            s += v0 + v1 + v2 + v3;
            ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }
    }
    threadgroup float sh[256];
    threadgroup float sh2[256];
    sh[tid] = s;
    sh2[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.groups) {
        uint gsize = a.ch / a.groups;
        uint per = gsize >> 2;
        uint reps = 256u / qpr;
        float ts = 0.0f, tss = 0.0f;
        for (uint rep = 0; rep < reps; rep++) {
            uint base = rep * qpr + (tid * gsize >> 2);
            for (uint j = 0; j < per; j++) {
                ts += sh[base + j];
                tss += sh2[base + j];
            }
        }
        size_t po = ((size_t)win * a.nchunks + chunk) * a.groups * 2u;
        part[po + tid] = ts;
        part[po + a.groups + tid] = tss;
    }
}

struct gn_fin_video_args { uint32_t elems, ch, groups, nchunks, frames, window; float eps; };
kernel void gn_fin_video_f16_k(device const float *part [[buffer(0)]],
                              device float *stats [[buffer(1)]],
                              constant gn_fin_video_args &a [[buffer(2)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint win = gid;
    if (win * a.window >= a.frames || tid >= a.groups) return;
    float s = 0.0f, ss = 0.0f;
    uint stride = a.groups * 2u;
    for (uint c = 0; c < a.nchunks; c++) {
        size_t po = ((size_t)win * a.nchunks + c) * stride;
        s += part[po + tid];
        ss += part[po + a.groups + tid];
    }
    uint wf = min(a.window, a.frames - win * a.window);
    float total = (float)a.elems * (float)(a.ch / a.groups) * (float)wf;
    float mean = s / total;
    float var = ss / total - mean * mean;
    if (var < 0.0f) var = 0.0f;
    size_t so = (size_t)win * stride;
    stats[so + tid] = mean;
    stats[so + a.groups + tid] = rsqrt(var + a.eps);
}

struct gn_apply_video_args { uint32_t elems, ch, groups, act, frames; };
kernel void gn_apply_video_f16_k(device const half *x [[buffer(0)]],
                                 device const half *w [[buffer(1)]],
                                 device const half *bias [[buffer(2)]],
                                 device const float *stats [[buffer(3)]],
                                 device half *out [[buffer(4)]],
                                 constant gn_apply_video_args &a [[buffer(5)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint qpr = a.ch >> 2;
    uint per_frame = a.elems * qpr;
    uint frame = gid / per_frame;
    if (frame >= a.frames) return;
    uint local = gid - frame * per_frame;
    uint qcol = local % qpr;
    uint c4 = qcol << 2;
    uint g = c4 / (a.ch / a.groups);
    size_t sf = (size_t)frame * a.groups * 2u;
    float mean = stats[sf + g];
    float inv = stats[sf + a.groups + g];
    size_t xo = (size_t)frame * a.elems * a.ch + (size_t)local * 4u;
    uint2 ux = *(device const uint2 *)(x + xo);
    uint2 uw = *(device const uint2 *)(w + c4);
    uint2 ub = *(device const uint2 *)(bias + c4);
    half2 x0 = as_type<half2>(ux.x), x1 = as_type<half2>(ux.y);
    half2 w0 = as_type<half2>(uw.x), w1 = as_type<half2>(uw.y);
    half2 b0 = as_type<half2>(ub.x), b1 = as_type<half2>(ub.y);
    float y0 = ((float)x0.x - mean) * inv * (float)w0.x + (float)b0.x;
    float y1 = ((float)x0.y - mean) * inv * (float)w0.y + (float)b0.y;
    float y2 = ((float)x1.x - mean) * inv * (float)w1.x + (float)b1.x;
    float y3 = ((float)x1.y - mean) * inv * (float)w1.y + (float)b1.y;
    half h0 = (half)y0, h1 = (half)y1, h2 = (half)y2, h3 = (half)y3;
    if (a.act == 1u) {
        h0 = (half)silu_f((float)h0);
        h1 = (half)silu_f((float)h1);
        h2 = (half)silu_f((float)h2);
        h3 = (half)silu_f((float)h3);
    }
    half2 lo; lo.x = h0; lo.y = h1;
    half2 hi; hi.x = h2; hi.y = h3;
    uint2 ou = {as_type<uint>(lo), as_type<uint>(hi)};
    *(device uint2 *)(out + xo) = ou;
}

struct conv3d_args {
    uint32_t H, W, Cin, N, Npad, Mp, T, Tin, Mem, CausalPad, Kt, HasBias, HasRes, MemSwap;
};
kernel void conv3d_f16(device const half *pad [[buffer(0)]],
                       device const half *mem [[buffer(1)]],
                       device const half *wt [[buffer(2)]],
                       device const half *bias [[buffer(3)]],
                       device half *out [[buffer(4)]],
                       device const half *resid [[buffer(5)]],
                       constant conv3d_args &a [[buffer(6)]],
                       uint3 gid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.W || col0 >= a.Npad) return;
    uint gz = gid.z;
    uint t = gz / a.H;
    uint oy = gz - t * a.H;
    if (t >= a.T || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    size_t frame_halves = (size_t)(a.H + 2u) * row_tokens * cin;
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(pad + ((size_t)oy * row_tokens + row0) * cin),
        dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * cin),
        dextents<int32_t, 2>((int)cin, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    for (uint ti = 0; ti < a.Kt; ti++) {
        uint raw = t + ti;
        device const half *base;
        if (a.Mem > 0u) {
            if (raw < a.Mem) base = mem + (size_t)(raw ^ a.MemSwap) * frame_halves;
            else base = pad + (size_t)(raw - a.Mem) * frame_halves;
        } else {
            uint src = raw >= a.CausalPad ? raw - a.CausalPad : 0u;
            if (src >= a.Tin) src = a.Tin - 1u;
            base = pad + (size_t)src * frame_halves;
        }
        for (uint ky = 0; ky < 3u; ky++) {
            for (uint kx = 0; kx < 3u; kx++) {
                uint kk = ti * 9u + ky * 3u + kx;
                auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(base + ((size_t)(oy + ky) * row_tokens + row0 + kx) * cin),
                    dextents<int32_t, 2>((int)cin, TM));
                auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(wt + ((size_t)kk * a.Npad + col0) * cin),
                    dextents<int32_t, 2>((int)cin, TN));
                mm.run(at, bt, acc);
            }
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = (((size_t)t * a.H + oy) * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}


// 128x128 output tile, fixed K=128 tensor matmul (cin % 128 == 0, cout >= 128).
kernel void conv3d_f16_128(device const half *pad [[buffer(0)]],
                           device const half *mem [[buffer(1)]],
                           device const half *wt [[buffer(2)]],
                           device const half *bias [[buffer(3)]],
                           device half *out [[buffer(4)]],
                           device const half *resid [[buffer(5)]],
                           constant conv3d_args &a [[buffer(6)]],
                           uint3 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 128, TK = 128;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.W || col0 >= a.Npad) return;
    uint gz = gid.z;
    uint t = gz / a.H;
    uint oy = gz - t * a.H;
    if (t >= a.T || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    size_t frame_halves = (size_t)(a.H + 2u) * row_tokens * cin;
    uint raw0 = t;
    device const half *base0;
    if (a.Mem > 0u) {
        if (raw0 < a.Mem) base0 = mem + (size_t)(raw0 ^ a.MemSwap) * frame_halves;
        else base0 = pad + (size_t)(raw0 - a.Mem) * frame_halves;
    } else {
        uint src = raw0 >= a.CausalPad ? raw0 - a.CausalPad : 0u;
        if (src >= a.Tin) src = a.Tin - 1u;
        base0 = pad + (size_t)src * frame_halves;
    }
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(base0 + ((size_t)oy * row_tokens + row0) * cin),
        dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * cin),
        dextents<int32_t, 2>((int)cin, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    for (uint ti = 0; ti < a.Kt; ti++) {
        uint raw = t + ti;
        device const half *base;
        if (a.Mem > 0u) {
            if (raw < a.Mem) base = mem + (size_t)(raw ^ a.MemSwap) * frame_halves;
            else base = pad + (size_t)(raw - a.Mem) * frame_halves;
        } else {
            uint src = raw >= a.CausalPad ? raw - a.CausalPad : 0u;
            if (src >= a.Tin) src = a.Tin - 1u;
            base = pad + (size_t)src * frame_halves;
        }
        for (uint ky = 0; ky < 3u; ky++) {
            for (uint kx = 0; kx < 3u; kx++) {
                uint kk = ti * 9u + ky * 3u + kx;
                auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(base + ((size_t)(oy + ky) * row_tokens + row0 + kx) * cin),
                    dextents<int32_t, 2>((int)cin, TM));
                auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(wt + ((size_t)kk * a.Npad + col0) * cin),
                    dextents<int32_t, 2>((int)cin, TN));
                mm.run(at, bt, acc);
            }
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 16; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 3) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u + ((g >> 2) & 1u) * 64u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = (((size_t)t * a.H + oy) * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}

kernel void conv3d_f16_128k3(device const half *pad [[buffer(0)]],
                           device const half *mem [[buffer(1)]],
                           device const half *wt [[buffer(2)]],
                           device const half *bias [[buffer(3)]],
                           device half *out [[buffer(4)]],
                           device const half *resid [[buffer(5)]],
                           constant conv3d_args &a [[buffer(6)]],
                           uint3 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 128, TK = 128;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.W || col0 >= a.Npad) return;
    uint gz = gid.z;
    uint t = gz / a.H;
    uint oy = gz - t * a.H;
    if (t >= a.T || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    size_t frame_halves = (size_t)(a.H + 2u) * row_tokens * cin;
    uint raw0 = t;
    device const half *base0;
    if (a.Mem > 0u) {
        if (raw0 < a.Mem) base0 = mem + (size_t)(raw0 ^ a.MemSwap) * frame_halves;
        else base0 = pad + (size_t)(raw0 - a.Mem) * frame_halves;
    } else {
        uint src = raw0 >= a.CausalPad ? raw0 - a.CausalPad : 0u;
        if (src >= a.Tin) src = a.Tin - 1u;
        base0 = pad + (size_t)src * frame_halves;
    }
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(base0 + ((size_t)oy * row_tokens + row0) * cin),
        dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * cin),
        dextents<int32_t, 2>((int)cin, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint ti = 0; ti < 3u; ti++) {
        uint raw = t + ti;
        device const half *base;
        if (a.Mem > 0u) {
            if (raw < a.Mem) base = mem + (size_t)(raw ^ a.MemSwap) * frame_halves;
            else base = pad + (size_t)(raw - a.Mem) * frame_halves;
        } else {
            uint src = raw >= a.CausalPad ? raw - a.CausalPad : 0u;
            if (src >= a.Tin) src = a.Tin - 1u;
            base = pad + (size_t)src * frame_halves;
        }
        #pragma clang loop unroll(full)
        for (uint ky = 0; ky < 3u; ky++) {
            #pragma clang loop unroll(full)
            for (uint kx = 0; kx < 3u; kx++) {
                uint kk = ti * 9u + ky * 3u + kx;
                auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(base + ((size_t)(oy + ky) * row_tokens + row0 + kx) * cin),
                    dextents<int32_t, 2>((int)cin, TM));
                auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(wt + ((size_t)kk * a.Npad + col0) * cin),
                    dextents<int32_t, 2>((int)cin, TN));
                mm.run(at, bt, acc);
            }
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 16; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 3) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u + ((g >> 2) & 1u) * 64u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = (((size_t)t * a.H + oy) * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}

kernel void conv3d_f16_128k3h(device const half *pad [[buffer(0)]],
                           device const half *mem [[buffer(1)]],
                           device const half *wt [[buffer(2)]],
                           device const half *bias [[buffer(3)]],
                           device half *out [[buffer(4)]],
                           device const half *resid [[buffer(5)]],
                           constant conv3d_args &a [[buffer(6)]],
                           uint3 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 128, TK = 128;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.W || col0 >= a.Npad) return;
    uint gz = gid.z;
    uint t = gz / a.H;
    uint oy = gz - t * a.H;
    if (t >= a.T || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    size_t frame_halves = (size_t)(a.H + 2u) * row_tokens * cin;
    uint raw0 = t;
    device const half *base0;
    if (a.Mem > 0u) {
        if (raw0 < a.Mem) base0 = mem + (size_t)(raw0 ^ a.MemSwap) * frame_halves;
        else base0 = pad + (size_t)(raw0 - a.Mem) * frame_halves;
    } else {
        uint src = raw0 >= a.CausalPad ? raw0 - a.CausalPad : 0u;
        if (src >= a.Tin) src = a.Tin - 1u;
        base0 = pad + (size_t)src * frame_halves;
    }
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(base0 + ((size_t)oy * row_tokens + row0) * cin),
        dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * cin),
        dextents<int32_t, 2>((int)cin, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), half>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = (half)0.0h;
    #pragma clang loop unroll(full)
    for (uint ti = 0; ti < 3u; ti++) {
        uint raw = t + ti;
        device const half *base;
        if (a.Mem > 0u) {
            if (raw < a.Mem) base = mem + (size_t)(raw ^ a.MemSwap) * frame_halves;
            else base = pad + (size_t)(raw - a.Mem) * frame_halves;
        } else {
            uint src = raw >= a.CausalPad ? raw - a.CausalPad : 0u;
            if (src >= a.Tin) src = a.Tin - 1u;
            base = pad + (size_t)src * frame_halves;
        }
        #pragma clang loop unroll(full)
        for (uint ky = 0; ky < 3u; ky++) {
            #pragma clang loop unroll(full)
            for (uint kx = 0; kx < 3u; kx++) {
                uint kk = ti * 9u + ky * 3u + kx;
                auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(base + ((size_t)(oy + ky) * row_tokens + row0 + kx) * cin),
                    dextents<int32_t, 2>((int)cin, TM));
                auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(wt + ((size_t)kk * a.Npad + col0) * cin),
                    dextents<int32_t, 2>((int)cin, TN));
                mm.run(at, bt, acc);
            }
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 16; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 3) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u + ((g >> 2) & 1u) * 64u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = (((size_t)t * a.H + oy) * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}


// Interleaved-temporal conv3d: pad layout [spatial][Ttot][cin], weights [spk][Npad][kt*cin].
kernel void conv3d_f16_i128(device const half *pad [[buffer(0)]],
                            device const half *mem [[buffer(1)]],
                            device const half *wt [[buffer(2)]],
                            device const half *bias [[buffer(3)]],
                            device half *out [[buffer(4)]],
                            device const half *resid [[buffer(5)]],
                            constant conv3d_args &a [[buffer(6)]],
                            uint3 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 128;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.W || col0 >= a.Npad) return;
    uint gz = gid.z;
    uint t = gz / a.H;
    uint oy = gz - t * a.H;
    if (t >= a.T || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    uint kt = a.Kt;
    uint K = kt * cin;
    uint Ttot = a.Mem > 0u ? (a.Mem + a.T) : a.T;
    size_t sp_stride = (size_t)Ttot * cin;
    uint raw0 = t;
    device const half *base0;
    if (a.Mem > 0u) {
        if (raw0 < a.Mem) base0 = mem + (size_t)(raw0 ^ a.MemSwap) * 0; // interleaved mem handled via pad slots
        else base0 = pad;
    } else {
        base0 = pad;
    }
    bool special = (a.Mem == 0u) && (t + 1u < kt);
    uint start = (a.Mem > 0u) ? t : (t + 1u >= kt ? t + 1u - kt : 0u);
    // first A/B for accumulator type
    auto at0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(pad + ((size_t)oy * row_tokens + row0) * sp_stride + (size_t)start * cin),
        dextents<int32_t, 2>((int)K, TM),
        array<int32_t, 2>{1, (int32_t)sp_stride});
    auto bt0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(wt + (size_t)col0 * K),
        dextents<int32_t, 2>((int)K, TN));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, dynamic_extent, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    for (uint ky = 0; ky < 3u; ky++) {
        for (uint kx = 0; kx < 3u; kx++) {
            uint spk = ky * 3u + kx;
            device const half *abase = pad + ((size_t)(oy + ky) * row_tokens + row0 + kx) * sp_stride;
            device const half *wbase = wt + ((size_t)spk * a.Npad + col0) * K;
            if (!special) {
                auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)(abase + (size_t)start * cin),
                    dextents<int32_t, 2>((int)K, TM),
                    array<int32_t, 2>{1, (int32_t)sp_stride});
                auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    (device half *)wbase,
                    dextents<int32_t, 2>((int)K, TN));
                mm.run(at, bt, acc);
            } else {
                for (uint ti = 0; ti < kt; ti++) {
                    int fi = (int)t + (int)ti - (int)(kt - 1u);
                    uint f = fi < 0 ? 0u : (uint)fi;
                    if (f >= a.T) f = a.T - 1u;
                    auto at = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        (device half *)(abase + (size_t)f * cin),
                        dextents<int32_t, 2>((int)cin, TM),
                        array<int32_t, 2>{1, (int32_t)sp_stride});
                    auto bt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        (device half *)(wbase + (size_t)ti * cin),
                        dextents<int32_t, 2>((int)cin, TN),
                        array<int32_t, 2>{1, (int)K});
                    mm.run(at, bt, acc);
                }
            }
        }
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 16; g++) {
        uint lrow = q0 + (g & 1u) * 8u + ((g >> 3) & 1u) * 64u;
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + ((g >> 1) & 1u) * 32u + ((g >> 2) & 1u) * 64u;
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = (((size_t)t * a.H + oy) * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = acc[e + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}

struct im2col3d_args {
    uint32_t H, W, Cin, Kt, Kpad, Hout, Wout, Sh, Sw;
    int32_t Ph, Pw;
    uint32_t StT, Tin, Tout, Mem, MemSwap, CausalPad, mp, tok0;
};
inline device const half *vid_frame_ptr(device const half *x, device const half *mem,
                                        uint raw, uint frame_halves, uint Mem,
                                        uint MemSwap, uint CausalPad, uint Tin) {
    if (Mem > 0u) {
        if (raw < Mem) return mem + (size_t)(raw ^ MemSwap) * frame_halves;
        return x + (size_t)(raw - Mem) * frame_halves;
    }
    uint src = raw >= CausalPad ? raw - CausalPad : 0u;
    if (src >= Tin) src = Tin - 1u;
    return x + (size_t)src * frame_halves;
}

kernel void im2col3d_v8_k(device const half *x [[buffer(0)]],
                          device const half *mem [[buffer(1)]],
                          device half *out [[buffer(2)]],
                          constant im2col3d_args &a [[buffer(3)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint c8 = a.Cin >> 3;
    uint tpg = 256u / c8;
    uint lt = tid / c8;
    uint ci8 = tid - lt * c8;
    uint tok = gid * tpg + lt;
    if (tok >= a.mp) return;
    uint ntok = a.Tout * a.Hout * a.Wout;
    uint gtok = tok + a.tok0;
    device half *dst = out + (size_t)tok * a.Kpad;
    if (gtok >= ntok) {
        half4 z4 = half4(0.0h);
        for (uint kk = 0; kk < a.Kt * 9u; kk++) {
            device half4 *d4 = (device half4 *)(dst + kk * a.Cin + ci8 * 8u);
            d4[0] = z4;
            d4[1] = z4;
        }
        return;
    }
    uint hw = a.Hout * a.Wout;
    uint t_out = gtok / hw;
    uint rem = gtok - t_out * hw;
    uint oy = rem / a.Wout;
    uint ox = rem - oy * a.Wout;
    size_t frame_halves = (size_t)a.H * a.W * a.Cin;
    for (uint ti = 0; ti < a.Kt; ti++) {
        uint raw = t_out * a.StT + ti;
        device const half *fb = vid_frame_ptr(x, mem, raw, frame_halves, a.Mem, a.MemSwap, a.CausalPad, a.Tin);
        for (uint ky = 0; ky < 3u; ky++) {
            int iy = (int)(oy * a.Sh + ky) - a.Ph;
            bool yok = iy >= 0 && iy < (int)a.H;
            for (uint kx = 0; kx < 3u; kx++) {
                int ix = (int)(ox * a.Sw + kx) - a.Pw;
                half4 lo = half4(0.0h), hi = half4(0.0h);
                if (yok && ix >= 0 && ix < (int)a.W) {
                    size_t so = ((size_t)iy * a.W + ix) * a.Cin + ci8 * 8u;
                    lo = *(device const half4 *)(fb + so);
                    hi = *(device const half4 *)(fb + so + 4);
                }
                uint kk = ti * 9u + ky * 3u + kx;
                device half *d = dst + kk * a.Cin + ci8 * 8u;
                *(device half4 *)d = lo;
                *(device half4 *)(d + 4) = hi;
            }
        }
    }
}

kernel void im2col3d_f16_k(device const half *x [[buffer(0)]],
                           device const half *mem [[buffer(1)]],
                           device half *out [[buffer(2)]],
                           constant im2col3d_args &a [[buffer(3)]],
                           uint gtok [[thread_position_in_grid]]) {
    uint tok = gtok;
    if (tok >= a.mp) return;
    uint ntok = a.Tout * a.Hout * a.Wout;
    uint g = tok + a.tok0;
    device half *dst = out + (size_t)tok * a.Kpad;
    if (g >= ntok) {
        for (uint k = 0; k < a.Kpad; k++) dst[k] = 0.0h;
        return;
    }
    uint hw = a.Hout * a.Wout;
    uint t_out = g / hw;
    uint rem = g - t_out * hw;
    uint oy = rem / a.Wout;
    uint ox = rem - oy * a.Wout;
    size_t frame_halves = (size_t)a.H * a.W * a.Cin;
    uint K = a.Kt * 9u * a.Cin;
    for (uint k = 0; k < a.Kpad; k++) {
        half v = 0.0h;
        if (k < K) {
            uint ci = k % a.Cin;
            uint kk = k / a.Cin;
            uint ti = kk / 9u;
            uint kk9 = kk - ti * 9u;
            uint ky = kk9 / 3u;
            uint kx = kk9 - ky * 3u;
            int iy = (int)(oy * a.Sh + ky) - a.Ph;
            int ix = (int)(ox * a.Sw + kx) - a.Pw;
            if (iy >= 0 && iy < (int)a.H && ix >= 0 && ix < (int)a.W) {
                uint raw = t_out * a.StT + ti;
                device const half *fb = vid_frame_ptr(x, mem, raw, frame_halves, a.Mem, a.MemSwap, a.CausalPad, a.Tin);
                v = fb[((size_t)iy * a.W + ix) * a.Cin + ci];
            }
        }
        dst[k] = v;
    }
}

struct upscale_lin_args {
    uint32_t M, K, N, Mp, Npad, T, H, W, C, tf, drop, has_bias;
};
kernel void upscale_shuffle_linear_f16_k(device const half *x [[buffer(0)]],
                                         device const half *w [[buffer(1)]],
                                         device const half *bias [[buffer(2)]],
                                         device half *out [[buffer(3)]],
                                         constant upscale_lin_args &a [[buffer(4)]],
                                         uint2 gid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.M) return;
    auto xt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)x, dextents<int32_t, 2>((int)a.K, (int)a.Mp));
    auto wt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)w, dextents<int32_t, 2>((int)a.K, (int)a.Npad));
    auto mx = xt.slice(0, (int)row0);
    auto mw = wt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mx), decltype(mw), float>();
    mm.run(mx, mw, acc);
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    const uint q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    uint HW = a.H * a.W;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint row = row0 + q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
        uint col = col0 + k0 + ((g >> 1) & 1u) * 32u;
        if (row >= a.M || col >= a.N) continue;
        uint e = 4u * g;
        uint t_row = row / HW;
        uint rem = row - t_row * HW;
        uint y = rem / a.W;
        uint xcol = rem - y * a.W;
        uint ch = col % a.C;
        uint tcol = col / a.C;
        uint ti = tcol % a.tf;
        uint block = tcol / a.tf;
        uint out_t;
        if (a.drop != 0u) {
            uint p = t_row * a.tf + ti;
            if (p == 1u) continue;
            out_t = p == 0u ? 0u : p - 1u;
        } else {
            out_t = t_row * a.tf + ti;
        }
        uint oy = y * 2u + (block >> 1);
        uint ox = xcol * 2u + (block & 1u);
        uint otok = (out_t * (a.H * 2u) + oy) * (a.W * 2u) + ox;
        if (ch + 3u < a.C) {
            float v0 = acc[e + 0u], v1 = acc[e + 1u], v2 = acc[e + 2u], v3 = acc[e + 3u];
            if (a.has_bias) {
                v0 += (float)bias[col + 0u]; v1 += (float)bias[col + 1u];
                v2 += (float)bias[col + 2u]; v3 += (float)bias[col + 3u];
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + (size_t)otok * a.C + ch) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (ch + j >= a.C) continue;
                float v = acc[e + j];
                if (a.has_bias) v += (float)bias[col + j];
                out[(size_t)otok * a.C + ch + j] = (half)v;
            }
        }
    }
}

struct copy_f16_args { uint32_t n8, n; };
kernel void copy_f16_k(device const half *x [[buffer(0)]],
                       device half *y [[buffer(1)]],
                       constant copy_f16_args &a [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid < a.n8) {
        *(device uint4 *)(y + (size_t)gid * 8u) = *(device const uint4 *)(x + (size_t)gid * 8u);
        return;
    }
    uint j = gid - a.n8;
    uint tail = a.n - a.n8 * 8u;
    if (j < tail) {
        y[(size_t)a.n8 * 8u + j] = x[(size_t)a.n8 * 8u + j];
    }
}

// ============================================================ video VAE W8A8 (int8) conv3d
// Per-output-channel symmetric int8 weights (one scale across all Kt*9*Cin taps).
struct quant_conv3d_w8_args { uint32_t cout, cin, npad, kt9; };
kernel void quant_conv3d_w8_k(device const half *src [[buffer(0)]],
                              device int8_t *dst [[buffer(1)]],
                              device float *wsc [[buffer(2)]],
                              constant quant_conv3d_w8_args &a [[buffer(3)]],
                              uint co [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (co >= a.npad) return;
    uint total = a.kt9 * a.cin;
    if (co >= a.cout) {
        for (uint i = tid; i < total; i += 256u) {
            uint kk = i / a.cin;
            uint c = i - kk * a.cin;
            dst[((size_t)kk * a.npad + co) * a.cin + c] = 0;
        }
        if (tid == 0u) wsc[co] = 0.0f;
        return;
    }
    device const half *row = src + (size_t)co * total;
    float amax = 0.0f;
    for (uint i = tid; i < total; i += 256u) {
        amax = fmax(amax, fabs((float)row[i]));
    }
    threadgroup float sh[256];
    sh[tid] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1) {
        if (tid < st) sh[tid] = fmax(sh[tid], sh[tid + st]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = sh[0] / 127.0f;
    float inv = sh[0] > 0.0f ? (127.0f / sh[0]) : 0.0f;
    if (tid == 0u) wsc[co] = scale;
    for (uint i = tid; i < total; i += 256u) {
        uint kk = i / a.cin;
        uint c = i - kk * a.cin;
        int q = (int)rint((float)row[i] * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        dst[((size_t)kk * a.npad + co) * a.cin + c] = (int8_t)q;
    }
}

// One warp per padded token: optional groupnorm(affine)+SiLU, per-token symmetric int8 quant.
// padq layout [frame][H+2][Mp+2][Cin] int8; psa layout [frame][H+2][Mp+2] f32.
// Each lane handles 4 consecutive channels per step (cin in {128,256,512} -> 1/2/4 steps).
struct pad_video_q8_args { uint32_t h, w, mp, cin, T, groups, has_norm, gn_window; };
template <uint NSTEP>
inline void pad_video_q8_body(device const half *x, device const half *gw, device const half *gb,
                              device const float *stats, device int8_t *padq, device float *psa,
                              constant pad_video_q8_args &a, uint gid) {
    uint lane = gid & 31u;
    uint tok = gid >> 5;
    uint row_tokens = a.mp + 2u;
    uint frame_tokens = (a.h + 2u) * row_tokens;
    uint frame = tok / frame_tokens;
    if (frame >= a.T) return;
    uint rem = tok - frame * frame_tokens;
    uint r = rem / row_tokens;
    uint col = rem - r * row_tokens;
    size_t doff = (size_t)tok * a.cin;
    bool valid = (r >= 1u && r <= a.h && col >= 1u && col <= a.w);
    if (!valid) {
        uint4 z = {0u, 0u, 0u, 0u};
        #pragma clang loop unroll(full)
        for (uint i = 0; i < NSTEP; i++) {
            *(device uint *)(padq + doff + (lane + i * 32u) * 4u) = 0u;
        }
        (void)z;
        if (lane == 0u) psa[tok] = 1.0f;
        return;
    }
    size_t so = (((size_t)frame * a.h + (r - 1u)) * a.w + (col - 1u)) * a.cin;
    float v[NSTEP][4];
    float amax = 0.0f;
    uint gsize = a.cin / a.groups;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < NSTEP; i++) {
        uint c = (lane + i * 32u) * 4u;
        uint2 u = *(device const uint2 *)(x + so + c);
        half2 h0 = as_type<half2>(u.x);
        half2 h1 = as_type<half2>(u.y);
        float f0 = (float)h0.x, f1 = (float)h0.y, f2 = (float)h1.x, f3 = (float)h1.y;
        if (a.has_norm != 0u) {
            uint g = c / gsize;
            size_t soff = (size_t)(frame / a.gn_window) * (size_t)(2u * a.groups);
            float m = stats[soff + g];
            float iv = stats[soff + a.groups + g];
            uint2 uw = *(device const uint2 *)(gw + c);
            uint2 ub = *(device const uint2 *)(gb + c);
            half2 w0 = as_type<half2>(uw.x), w1 = as_type<half2>(uw.y);
            half2 b0 = as_type<half2>(ub.x), b1 = as_type<half2>(ub.y);
            float y0 = (f0 - m) * iv * (float)w0.x + (float)b0.x;
            float y1 = (f1 - m) * iv * (float)w0.y + (float)b0.y;
            float y2 = (f2 - m) * iv * (float)w1.x + (float)b1.x;
            float y3 = (f3 - m) * iv * (float)w1.y + (float)b1.y;
            f0 = (float)(half)silu_f((float)(half)y0);
            f1 = (float)(half)silu_f((float)(half)y1);
            f2 = (float)(half)silu_f((float)(half)y2);
            f3 = (float)(half)silu_f((float)(half)y3);
        }
        v[i][0] = f0; v[i][1] = f1; v[i][2] = f2; v[i][3] = f3;
        amax = fmax(amax, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
    }
    #pragma clang loop unroll(full)
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmax(amax, simd_shuffle_xor(amax, off));
    }
    float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane == 0u) psa[tok] = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < NSTEP; i++) {
        uint c = (lane + i * 32u) * 4u;
        int q0 = (int)rint(v[i][0] * inv), q1 = (int)rint(v[i][1] * inv);
        int q2 = (int)rint(v[i][2] * inv), q3 = (int)rint(v[i][3] * inv);
        q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
        q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
        q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
        q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
        uint packed = ((uint)(uint8_t)(int8_t)q0) | (((uint)(uint8_t)(int8_t)q1) << 8)
                    | (((uint)(uint8_t)(int8_t)q2) << 16) | (((uint)(uint8_t)(int8_t)q3) << 24);
        *(device uint *)(padq + doff + c) = packed;
    }
}
kernel void pad_video_q8_k(device const half *x [[buffer(0)]],
                           device const half *gw [[buffer(1)]],
                           device const half *gb [[buffer(2)]],
                           device const float *stats [[buffer(3)]],
                           device int8_t *padq [[buffer(4)]],
                           device float *psa [[buffer(5)]],
                           constant pad_video_q8_args &a [[buffer(6)]],
                           uint gid [[thread_position_in_grid]]) {
    if (a.cin == 128u) pad_video_q8_body<1>(x, gw, gb, stats, padq, psa, a, gid);
    else if (a.cin == 256u) pad_video_q8_body<2>(x, gw, gb, stats, padq, psa, a, gid);
    else pad_video_q8_body<4>(x, gw, gb, stats, padq, psa, a, gid);
}

// int8 conv3d: 64-token x 128-channel tile, 8 simdgroups, int32 MPP accumulate per tap,
// per-tap f32 rescale by (per-token activation scale * per-output-channel weight scale).
kernel void conv3d_w8_k3(device const int8_t *pad [[buffer(0)]],
                         device const float *psa [[buffer(1)]],
                         device const int8_t *mem [[buffer(2)]],
                         device const float *msa [[buffer(3)]],
                         device const int8_t *wt [[buffer(4)]],
                         device const float *ws [[buffer(5)]],
                         device const half *bias [[buffer(6)]],
                         device half *out [[buffer(7)]],
                         device const half *resid [[buffer(8)]],
                         constant conv3d_args &a [[buffer(9)]],
                         uint3 gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TM = 64, TN = 128;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.W || col0 >= a.Npad) return;
    uint gz = gid.z;
    uint t = gz / a.H;
    uint oy = gz - t * a.H;
    if (t >= a.T || oy >= a.H) return;
    uint row_tokens = a.Mp + 2u;
    uint cin = a.Cin;
    size_t frame_bytes = (size_t)(a.H + 2u) * row_tokens * cin;
    size_t frame_s = (size_t)(a.H + 2u) * row_tokens;
    // Closed-form 64x128 int8 cooperative layout (8 simdgroups, 32 elements/thread).
    const uint lane = tid & 31u, sg = tid >> 5;
    const uint k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4) | ((sg & 2u) << 4);
    const uint q0 = ((lane >> 1) & 3u) | (((lane >> 4) & 1u) << 2) | (((sg >> 2) & 1u) << 4);
    float facc[32];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) facc[i] = 0.0f;

    constexpr auto desc = matmul2d_descriptor(
        TM, TN, 128, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto at0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)pad, dextents<int32_t, 2>((int)cin, TM));
    auto bt0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)wt, dextents<int32_t, 2>((int)cin, TN));
    auto acc = mm.get_destination_cooperative_tensor<decltype(at0), decltype(bt0), int32_t>();

    for (uint ti = 0; ti < a.Kt; ti++) {
        uint raw = t + ti;
        device const int8_t *base;
        device const float *sbase;
        if (a.Mem > 0u) {
            if (raw < a.Mem) {
                base = mem + (size_t)(raw ^ a.MemSwap) * frame_bytes;
                sbase = msa + (size_t)(raw ^ a.MemSwap) * frame_s;
            } else {
                base = pad + (size_t)(raw - a.Mem) * frame_bytes;
                sbase = psa + (size_t)(raw - a.Mem) * frame_s;
            }
        } else {
            uint src = raw >= a.CausalPad ? raw - a.CausalPad : 0u;
            if (src >= a.Tin) src = a.Tin - 1u;
            base = pad + (size_t)src * frame_bytes;
            sbase = psa + (size_t)src * frame_s;
        }
        for (uint ky = 0; ky < 3u; ky++) {
            device const float *srow = sbase + (size_t)(oy + ky) * row_tokens + row0;
            for (uint kx = 0; kx < 3u; kx++) {
                uint kk = ti * 9u + ky * 3u + kx;
                device const int8_t *abase = base + ((size_t)(oy + ky) * row_tokens + row0 + kx) * cin;
                device const int8_t *wbase = wt + ((size_t)kk * a.Npad + col0) * cin;
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < 32; e++)
                    if (acc.is_valid_element(e)) acc[e] = 0;
                for (uint k = 0; k < cin; k += 128u) {
                    auto ta = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        (device int8_t *)(abase + k), dextents<int32_t, 2>(128, TM),
                        array<int32_t, 2>{1, (int32_t)cin});
                    auto tb = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        (device int8_t *)(wbase + k), dextents<int32_t, 2>(128, TN),
                        array<int32_t, 2>{1, (int32_t)cin});
                    mm.run(ta, tb, acc);
                }
                float s0 = srow[q0 + kx], s1 = srow[q0 + 8u + kx], s2 = srow[q0 + 32u + kx], s3 = srow[q0 + 40u + kx];
                #pragma clang loop unroll(full)
                for (uint g = 0; g < 8; g++) {
                    uint e = 4u * g;
                    float s = ((g & 1u) == 0u) ? (((g & 4u) == 0u) ? s0 : s2) : (((g & 4u) == 0u) ? s1 : s3);
                    facc[e + 0u] += (float)acc[e + 0u] * s;
                    facc[e + 1u] += (float)acc[e + 1u] * s;
                    facc[e + 2u] += (float)acc[e + 2u] * s;
                    facc[e + 3u] += (float)acc[e + 3u] * s;
                }
            }
        }
    }
    const bool vec4 = (a.N & 3u) == 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < 8; g++) {
        uint lrow = q0 + (((g & 4u) == 0u) ? 0u : 32u) + ((g & 1u) * 8u);
        uint x = row0 + lrow;
        uint gcol = col0 + k0 + (((g >> 1) & 1u) * 64u);
        if (x >= a.W || gcol >= a.N) continue;
        uint e = 4u * g;
        size_t o = (((size_t)t * a.H + oy) * a.W + x) * a.N + gcol;
        if (vec4 && gcol + 3u < a.N) {
            float v0 = facc[e] * ws[gcol + 0u], v1 = facc[e + 1] * ws[gcol + 1u];
            float v2 = facc[e + 2] * ws[gcol + 2u], v3 = facc[e + 3] * ws[gcol + 3u];
            if (a.HasBias) {
                v0 += (float)bias[gcol + 0u]; v1 += (float)bias[gcol + 1u];
                v2 += (float)bias[gcol + 2u]; v3 += (float)bias[gcol + 3u];
            }
            if (a.HasRes) {
                half4 rv = *(device const half4 *)(resid + o);
                v0 += (float)rv.x; v1 += (float)rv.y; v2 += (float)rv.z; v3 += (float)rv.w;
            }
            half4 h; h.x = (half)v0; h.y = (half)v1; h.z = (half)v2; h.w = (half)v3;
            *(device half4 *)(out + o) = h;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                if (gcol + j >= a.N) continue;
                float v = facc[e + j] * ws[gcol + j];
                if (a.HasBias) v += (float)bias[gcol + j];
                if (a.HasRes) v += (float)resid[o + j];
                out[o + j] = (half)v;
            }
        }
    }
}
