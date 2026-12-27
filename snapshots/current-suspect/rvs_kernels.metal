// rvs_kernels.metal — Metal compute kernels for the RelayVSR C engine.
// W8A8 DiT (int8 weights x int8 activations via Metal 4 TensorOps), fp16 decoder,
// bf16 reference lane, norms/RoPE/attention/upsample helpers.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================ parameter structs

struct rvs_linear_args {
    uint32_t M, K, N, Mp, Npad, has_bias, gelu;
};

// Closed-form element -> (key/dim, query/row) coordinate for the 128x64
// cooperative destination of matmul2d<desc(128,64,dynamic), simdgroups<8>>.
// All 32 elements per thread are valid. Verified against
// get_multidimensional_index() for all 256 threads x 32 elements (0 mismatch).
// This removes the generic multidimensional-index decode from the hot epilogues.
struct rvs_tc_coord_t { ushort k, q; };
inline rvs_tc_coord_t rvs_tc_coord(ushort tid, ushort e) {
    ushort sg   = tid >> 5;
    ushort lane = tid & 31u;
    ushort k0 = ((lane & 1u) << 2) | (lane & 8u) | ((sg & 1u) << 4);
    ushort q0 = ((lane >> 1) & 3u) + (((lane >> 4) & 1u) << 2) + ((sg >> 1) << 4);
    rvs_tc_coord_t r;
    r.k = k0 + (e & 3u) + (((e >> 3) & 1u) << 5);
    r.q = q0 + (((e >> 2) & 1u) << 3) + (((e >> 4) & 1u) << 6);
    return r;
}

// Stable GELU (tanh form, clamped to avoid exp/tanh overflow for large |v|).
inline float rvs_gelu_f(float v) {
    float t = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    if (t > 20.0f) return v;
    if (t < -20.0f) return 0.0f;
    return v / (1.0f + exp(-2.0f * t));
}

struct rvs_quant_args { uint32_t rows, K, Kpad; };

struct rvs_binary_args { uint32_t rows, dim; };
struct rvs_norm_args { float eps; uint32_t dim; };
struct rvs_dim_args { uint32_t dim; };

struct rvs_to_heads_args { uint32_t n, np; };
struct rvs_rope_q_args { uint32_t n, np, pw; int32_t t; };
struct rvs_rope_k_args { uint32_t n, nkpad, pw; int32_t t[4]; };
struct rvs_kq_args { uint32_t n, slot; };
struct rvs_vring_args { uint32_t n, nkpad, slot; };

struct rvs_qk_bf16_args { uint32_t M, N, np, q_start, chunk, b_batch_stride; };
struct rvs_pv_bf16_args { uint32_t chunk, K, out_stride, q_start; };

struct rvs_softmax_gen_args {
    uint32_t M, N, nk_valid, n, pw, ph, q_start;
    float scale;
    uint32_t has_mask, wh, ww;
};
struct rvs_softmax_rows_args { uint32_t rows, N; float scale; };
struct rvs_gen_cross_args { uint32_t n, np, nk, qtiles; float scale; };
struct rvs_vpack_args { uint32_t n, nk; };

struct rvs_dec_rope_q_args { uint32_t n, np, pw; int32_t t; uint32_t tiled, qh, qw, ntx, nty, slots; };
struct rvs_dec_rope_kc_args { uint32_t n, nkpad, pw; int32_t t; };
struct rvs_dec_kp_args { uint32_t n, nkpad, pw, has_prev; };
struct rvs_addnorm_args { uint32_t rows, dim; float eps; };
struct rvs_dec_vplanes_args { uint32_t n, nkp, has_prev; };
struct rvs_dec_vt_args { uint32_t n, nkpad, col_offset; };
struct rvs_qk_f16_args { uint32_t N, np, q_start; };
struct rvs_pv_f16_args { uint32_t K, out_stride, q_start; };

struct rvs_softmax_dec_args {
    uint32_t M, N, nk_valid, n, pw, ph, q_start, nplanes, active_mask;
    float scale;
    uint32_t win0[4], win1[4];
};

struct rvs_swiglu_args { uint32_t rows, hidden; };
struct rvs_conv2d_args { uint32_t H, W, Cin, Cout, KH, KW, stride, pad; };
struct rvs_im2col_f16_args { uint32_t H, W, Cin, KH, KW, stride, pad; };
struct rvs_lq_unshuffle_args { uint32_t h, w; };
struct rvs_im2col_args { uint32_t h, w, ph, pw, cin; };
struct rvs_patch_args { uint32_t h, w; };
struct rvs_unpatch_args { uint32_t ph, pw; };
struct rvs_upsample_args { uint32_t H, W; float taps_bilin[4][2][2]; float taps_cubic[4][4][2]; };
struct rvs_dec_out_args { uint32_t H, W, Wp, th, tw; };

// ============================================================ linear via TensorOps

kernel void rvs_linear_bf16(device bfloat *x [[buffer(0)]],
                            device bfloat *w [[buffer(1)]],
                            device bfloat *bias [[buffer(2)]],
                            device bfloat *out [[buffer(3)]],
                            constant rvs_linear_args &a [[buffer(4)]],
                            uint2 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.M) return;
    auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        x, dextents<int32_t, 2>((int)a.K, (int)a.Mp));
    auto wt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        w, dextents<int32_t, 2>((int)a.K, (int)a.Npad));
    auto mx = xt.slice(0, (int)row0);
    auto mw = wt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mx), decltype(mw), float>();
    mm.run(mx, mw, acc);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = col0 + (uint)idx[0];
        if (row >= a.M || col >= a.N) continue;
        float v = acc[e];
        if (a.has_bias) v += (float)bias[col];
        if (a.gelu) v = rvs_gelu_f(v);
        out[row * a.N + col] = (bfloat)v;
    }
}

kernel void rvs_linear_f16(device half *x [[buffer(0)]],
                           device half *w [[buffer(1)]],
                           device half *bias [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           constant rvs_linear_args &a [[buffer(4)]],
                           uint2 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.M) return;
    auto xt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x, dextents<int32_t, 2>((int)a.K, (int)a.Mp));
    auto wt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        w, dextents<int32_t, 2>((int)a.K, (int)a.Npad));
    auto mx = xt.slice(0, (int)row0);
    auto mw = wt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mx), decltype(mw), float>();
    mm.run(mx, mw, acc);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = col0 + (uint)idx[0];
        if (row >= a.M || col >= a.N) continue;
        float v = acc[e];
        if (a.has_bias) v += (float)bias[col];
        if (a.gelu) v = rvs_gelu_f(v);
        out[row * a.N + col] = (half)v;
    }
}

kernel void rvs_linear_int8(device int8_t *x [[buffer(0)]],
                            device int8_t *w [[buffer(1)]],
                            device float *xs [[buffer(2)]],
                            device float *ws [[buffer(3)]],
                            device bfloat *bias [[buffer(4)]],
                            device bfloat *out [[buffer(5)]],
                            constant rvs_linear_args &a [[buffer(6)]],
                            uint2 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    uint row0 = gid.x * TILE, col0 = gid.y * TILE;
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
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = col0 + (uint)idx[0];
        if (row >= a.M || col >= a.N) continue;
        float v = (float)acc[e] * xs[row] * ws[col];
        if (a.has_bias) v += (float)bias[col];
        if (a.gelu) v = rvs_gelu_f(v);
        out[row * a.N + col] = (bfloat)v;
    }
}

// ============================================================ activation quantizer

kernel void rvs_quant_rows_bf16(device const bfloat *x [[buffer(0)]],
                                device int8_t *q [[buffer(1)]],
                                device float *scales [[buffer(2)]],
                                constant rvs_quant_args &a [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    if (row >= a.rows) {
        if (tid == 0) scales[row] = 1.0f;
        for (uint c = tid; c < a.Kpad; c += 256) q[(size_t)row * a.Kpad + c] = 0;
        return;
    }
    float lmax = 0.0f;
    device const bfloat *xr = x + (size_t)row * a.K;
    for (uint c = tid; c < a.K; c += 256) lmax = max(lmax, fabs((float)xr[c]));
    sh[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float amax = sh[0];
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
    if (tid == 0) scales[row] = scale;
    device int8_t *qr = q + (size_t)row * a.Kpad;
    for (uint c = tid; c < a.K; c += 256) {
        int v = (int)rint((float)xr[c] * inv);
        qr[c] = (int8_t)clamp(v, -127, 127);
    }
    for (uint c = a.K + tid; c < a.Kpad; c += 256) qr[c] = 0;
}

// ============================================================ elementwise

kernel void rvs_silu_bf16(device const bfloat *x [[buffer(0)]], device bfloat *y [[buffer(1)]],
                          constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    float v = (float)x[gid];
    y[gid] = (bfloat)(v / (1.0f + exp(-v)));
}

kernel void rvs_silu_f16(device const half *x [[buffer(0)]], device half *y [[buffer(1)]],
                         constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    float v = (float)x[gid];
    y[gid] = (half)(v / (1.0f + exp(-v)));
}

kernel void rvs_gelu_bf16(device const bfloat *x [[buffer(0)]], device bfloat *y [[buffer(1)]],
                          constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    float v = (float)x[gid];
    float t = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    // 0.5*v*(1+tanh(t)) == v*sigmoid(2t); clamp avoids tanh overflow for |t| > 44
    float r;
    if (t > 20.0f) r = v;
    else if (t < -20.0f) r = 0.0f;
    else r = v / (1.0f + exp(-2.0f * t));
    y[gid] = (bfloat)r;
}

kernel void rvs_add_bf16(device const bfloat *x [[buffer(0)]], device const bfloat *y [[buffer(1)]],
                         device bfloat *z [[buffer(2)]], constant uint32_t &n [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    z[gid] = (bfloat)((float)x[gid] + (float)y[gid]);
}

kernel void rvs_add_f16(device const half *x [[buffer(0)]], device const half *y [[buffer(1)]],
                        device half *z [[buffer(2)]], constant uint32_t &n [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    z[gid] = (half)((float)x[gid] + (float)y[gid]);
}

kernel void rvs_add_scaled_bf16(device const bfloat *x [[buffer(0)]], device const bfloat *y [[buffer(1)]],
                                device const float *scale [[buffer(2)]], device bfloat *z [[buffer(3)]],
                                constant rvs_binary_args &a [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x, row = gid.y;
    if (row >= a.rows || col >= a.dim) return;
    size_t i = (size_t)row * a.dim + col;
    z[i] = (bfloat)((float)x[i] + (float)y[i] * scale[col]);
}

kernel void rvs_sub_f32_bf16(device const float *noise [[buffer(0)]], device const bfloat *pred [[buffer(1)]],
                             device float *out [[buffer(2)]], constant uint32_t &n [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    out[gid] = noise[gid] - (float)pred[gid];
}

kernel void rvs_copy_f16(device const half *x [[buffer(0)]], device half *y [[buffer(1)]],
                         constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = x[gid];
}

kernel void rvs_copy_bf16(device const bfloat *x [[buffer(0)]], device bfloat *y [[buffer(1)]],
                          constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = x[gid];
}

kernel void rvs_cast_f32_bf16(device const float *x [[buffer(0)]], device bfloat *y [[buffer(1)]],
                              constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = (bfloat)x[gid];
}
kernel void rvs_cast_f32_f16(device const float *x [[buffer(0)]], device half *y [[buffer(1)]],
                             constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = (half)x[gid];
}
kernel void rvs_cast_bf16_f32(device const bfloat *x [[buffer(0)]], device float *y [[buffer(1)]],
                              constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = (float)x[gid];
}
kernel void rvs_cast_f16_f32(device const half *x [[buffer(0)]], device float *y [[buffer(1)]],
                             constant uint32_t &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) y[gid] = (float)x[gid];
}

// ============================================================ norms

kernel void rvs_layernorm_mod_bf16(device const bfloat *x [[buffer(0)]],
                                   device const float *scale [[buffer(1)]],
                                   device const float *shift [[buffer(2)]],
                                   device bfloat *out [[buffer(3)]],
                                   constant rvs_binary_args &a [[buffer(4)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[512];
    if (row >= a.rows) return;
    device const bfloat *xr = x + (size_t)row * a.dim;
    device bfloat *orow = out + (size_t)row * a.dim;
    float sum = 0.0f, sumsq = 0.0f;
    for (uint c = tid; c < a.dim; c += 256) {
        float v = (float)xr[c];
        sum += v; sumsq += v * v;
    }
    sh[tid] = sum; sh[256 + tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) { sh[tid] += sh[tid + s]; sh[256 + tid] += sh[256 + tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh[0] / (float)a.dim;
    float var = sh[256] / (float)a.dim - mean * mean;
    float rstd = rsqrt(var + 1e-6f);
    for (uint c = tid; c < a.dim; c += 256) {
        float v = ((float)xr[c] - mean) * rstd;
        orow[c] = (bfloat)(v * (1.0f + scale[c]) + shift[c]);
    }
}

kernel void rvs_layernorm_affine_bf16(device const bfloat *x [[buffer(0)]],
                                      device const bfloat *w [[buffer(1)]],
                                      device const bfloat *b [[buffer(2)]],
                                      device bfloat *out [[buffer(3)]],
                                      constant rvs_dim_args &na [[buffer(4)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    uint dim = na.dim;
    threadgroup float sh[512];
    device const bfloat *xr = x + (size_t)row * dim;
    device bfloat *orow = out + (size_t)row * dim;
    float sum = 0.0f, sumsq = 0.0f;
    for (uint c = tid; c < dim; c += 256) {
        float v = (float)xr[c];
        sum += v; sumsq += v * v;
    }
    sh[tid] = sum; sh[256 + tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) { sh[tid] += sh[tid + s]; sh[256 + tid] += sh[256 + tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh[0] / (float)dim;
    float var = sh[256] / (float)dim - mean * mean;
    float rstd = rsqrt(var + 1e-6f);
    for (uint c = tid; c < dim; c += 256) {
        float v = ((float)xr[c] - mean) * rstd;
        orow[c] = (bfloat)(v * (float)w[c] + (float)b[c]);
    }
}

kernel void rvs_rmsnorm_bf16(device const bfloat *x [[buffer(0)]],
                             device const bfloat *w [[buffer(1)]],
                             device bfloat *out [[buffer(2)]],
                             constant rvs_norm_args &na [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
    float eps = na.eps; uint dim = na.dim;
    threadgroup float sh[256];
    device const bfloat *xr = x + (size_t)row * dim;
    device bfloat *orow = out + (size_t)row * dim;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += 256) {
        float v = (float)xr[c];
        ss += v * v;
    }
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rstd = rsqrt(sh[0] / (float)dim + eps);
    for (uint c = tid; c < dim; c += 256) {
        orow[c] = (bfloat)((float)xr[c] * rstd * (float)w[c]);
    }
}

kernel void rvs_rmsnorm_silu_bf16(device const bfloat *x [[buffer(0)]],
                                  device const bfloat *w [[buffer(1)]],
                                  device bfloat *out [[buffer(2)]],
                                  constant rvs_norm_args &na [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    float eps = na.eps; uint dim = na.dim;
    threadgroup float sh[256];
    device const bfloat *xr = x + (size_t)row * dim;
    device bfloat *orow = out + (size_t)row * dim;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += 256) {
        float v = (float)xr[c];
        ss += v * v;
    }
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rstd = rsqrt(sh[0] / (float)dim + eps);
    for (uint c = tid; c < dim; c += 256) {
        float v = (float)xr[c] * rstd * (float)w[c];
        orow[c] = (bfloat)(v / (1.0f + exp(-v)));
    }
}

kernel void rvs_rmsnorm_f16(device const half *x [[buffer(0)]],
                            device const half *w [[buffer(1)]],
                            device half *out [[buffer(2)]],
                            constant rvs_norm_args &na [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    float eps = na.eps; uint dim = na.dim;
    threadgroup float sh[256];
    device const half *xr = x + (size_t)row * dim;
    device half *orow = out + (size_t)row * dim;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += 256) {
        float v = (float)xr[c];
        ss += v * v;
    }
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rstd = rsqrt(sh[0] / (float)dim + eps);
    for (uint c = tid; c < dim; c += 256) {
        orow[c] = (half)((float)xr[c] * rstd * (float)w[c]);
    }
}

// ============================================================ generator RoPE / V ring / transposes

kernel void rvs_gen_rope_q_bf16(device bfloat *x [[buffer(0)]],
                                device float *inv [[buffer(1)]],
                                device bfloat *out [[buffer(2)]],
                                constant rvs_rope_q_args &a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint p [[thread_index_in_threadgroup]]) {
    uint tok = gid.x, head = gid.y;
    if (tok >= a.n) return;
    uint y = tok / a.pw, xc = tok % a.pw;
    int pos = p < 22 ? a.t : (p < 43 ? (int)y : (int)xc);
    float ang = (float)pos * inv[p];
    float c = cos(ang), s = sin(ang);
    size_t si = (size_t)tok * 3072 + head * 128 + 2 * p;
    size_t di = ((size_t)head * a.np + tok) * 128 + 2 * p;
    float e = (float)x[si], o = (float)x[si + 1];
    out[di] = (bfloat)(e * c - o * s);
    out[di + 1] = (bfloat)(e * s + o * c);
}

kernel void rvs_gen_rope_k_bf16(device bfloat *x [[buffer(0)]],
                                device float *inv [[buffer(1)]],
                                device bfloat *out [[buffer(2)]],
                                constant rvs_rope_k_args &a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint p [[thread_index_in_threadgroup]]) {
    uint tok_global = gid.x, head = gid.y;
    if (tok_global >= 4 * a.n) return;
    uint slot = tok_global / a.n, tok = tok_global % a.n;
    int t = a.t[slot];
    uint y = tok / a.pw, xc = tok % a.pw;
    int pos = p < 22 ? t : (p < 43 ? (int)y : (int)xc);
    float ang = (float)pos * inv[p];
    float c = cos(ang), s = sin(ang);
    size_t si = (size_t)tok_global * 3072 + head * 128 + 2 * p;
    size_t di = ((size_t)head * a.nkpad + tok_global) * 128 + 2 * p;
    float e = (float)x[si], o = (float)x[si + 1];
    out[di] = (bfloat)(e * c - o * s);
    out[di + 1] = (bfloat)(e * s + o * c);
}

kernel void rvs_gen_rope_q_tile_bf16(device bfloat *x [[buffer(0)]],
                                     device float *inv [[buffer(1)]],
                                     device bfloat *out [[buffer(2)]],
                                     constant rvs_dec_rope_q_args &a [[buffer(3)]],
                                     uint2 gid [[threadgroup_position_in_grid]],
                                     uint p [[thread_index_in_threadgroup]]) {
    uint tok = gid.x, head = gid.y;
    if (tok >= a.n) return;
    uint y = tok / a.pw, xc = tok % a.pw;
    int pos = p < 22 ? a.t : (p < 43 ? (int)y : (int)xc);
    float ang = (float)pos * inv[p];
    float c = cos(ang), s = sin(ang);
    size_t si = (size_t)tok * 3072 + head * 128 + 2 * p;
    uint ty = y / a.qh, tx = xc / a.qw;
    uint ly = y - ty * a.qh, lx = xc - tx * a.qw;
    uint slot = (ty * a.ntx + tx) * (a.qh * a.qw) + ly * a.qw + lx;
    size_t di = ((size_t)head * a.slots + slot) * 128 + 2 * p;
    float e = (float)x[si], o = (float)x[si + 1];
    out[di] = (bfloat)(e * c - o * s);
    out[di + 1] = (bfloat)(e * s + o * c);
}

kernel void rvs_gen_v_to_tok_bf16(device bfloat *v [[buffer(0)]],
                                  device bfloat *dst [[buffer(1)]],
                                  constant rvs_vring_args &a [[buffer(2)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint d [[thread_index_in_threadgroup]]) {
    uint tok = gid.x, head = gid.y;
    if (tok >= a.n || d >= 128) return;
    size_t si = (size_t)tok * 3072 + head * 128 + d;
    size_t key = (size_t)a.slot * a.n + tok;
    size_t di = ((size_t)head * 2 + (d >> 6)) * a.nkpad * 64 + key * 64 + (d & 63);
    dst[di] = v[si];
}

kernel void rvs_gen_v_to_ring_bf16(device bfloat *v [[buffer(0)]],
                                   device bfloat *ring [[buffer(1)]],
                                   constant rvs_vring_args &a [[buffer(2)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup bfloat tile[32][33];
    uint head = gid.y >> 2, dblock = gid.y & 3;
    uint tok_base = gid.x * 32;
    uint tx = tid.x, ty = tid.y;
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint tl = ty + i * 8, dl = tx;
        uint tok = tok_base + tl;
        if (tok < a.n) {
            tile[tl][dl] = v[(size_t)tok * 3072 + head * 128 + dblock * 32 + dl];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint tl = tx, dl = ty + i * 8;
        uint tok = tok_base + tl;
        if (tok < a.n) {
            ring[((size_t)head * 128 + dblock * 32 + dl) * a.nkpad + a.slot * a.n + tok] = tile[tl][dl];
        }
    }
}

kernel void rvs_tokens_to_heads_bf16(device bfloat *in [[buffer(0)]],
                                     device bfloat *out [[buffer(1)]],
                                     constant rvs_to_heads_args &a [[buffer(2)]],
                                     uint2 gid [[threadgroup_position_in_grid]],
                                     uint d [[thread_index_in_threadgroup]]) {
    uint tok = gid.x, head = gid.y;
    if (tok >= a.n) return;
    out[((size_t)head * a.np + tok) * 128 + d] = in[(size_t)tok * 3072 + head * 128 + d];
}

// ============================================================ batched GEMMs (bf16)

kernel void rvs_gemm_qk_bf16(device bfloat *q [[buffer(0)]],
                             device bfloat *kbatch [[buffer(1)]],
                             device float *scores [[buffer(2)]],
                             constant rvs_qk_bf16_args &a [[buffer(3)]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN, batch = gid.z;
    if (row0 >= a.M || col0 >= a.N) return;
    device bfloat *qb = q + (size_t)batch * a.np * 128 + (size_t)a.q_start * 128;
    device bfloat *kb = kbatch + (size_t)batch * a.b_batch_stride;
    auto qt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        qb, dextents<int32_t, 2>(128, (int)a.M));
    auto kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        kb, dextents<int32_t, 2>(128, (int)a.N));
    auto mq = qt.slice(0, (int)row0);
    auto mk = kt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mq), decltype(mk), float>();
    mm.run(mq, mk, acc);
    device float *sb = scores + (size_t)batch * a.chunk * a.N;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = col0 + (uint)idx[0];
        if (row >= a.M || col >= a.N) continue;
        sb[(size_t)row * a.N + col] = acc[e];
    }
}

kernel void rvs_gemm_pv_bf16(device bfloat *p [[buffer(0)]],
                             device bfloat *vt [[buffer(1)]],
                             device bfloat *out [[buffer(2)]],
                             constant rvs_pv_bf16_args &a [[buffer(3)]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN, batch = gid.z;
    device bfloat *pb = p + (size_t)batch * a.chunk * a.K;
    device bfloat *vb = vt + (size_t)batch * 128 * a.K;
    auto pt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        pb, dextents<int32_t, 2>((int)a.K, (int)a.chunk));
    auto vtt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        vb, dextents<int32_t, 2>((int)a.K, 128));
    auto mp = pt.slice(0, (int)row0);
    auto mv = vtt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mp), decltype(mv), float>();
    mm.run(mp, mv, acc);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = col0 + (uint)idx[0];
        if (row >= a.chunk || col >= 128) continue;
        out[(size_t)(a.q_start + row) * a.out_stride + batch * 128 + col] = (bfloat)acc[e];
    }
}

// ============================================================ softmax kernels
// Streaming 3-pass softmax (max, sum, write) so any key count is supported without register arrays.

static inline float gen_vis_score(float s, uint col, uint qy, uint qx, bool valid_row,
                                  constant rvs_softmax_gen_args &a) {
    if (!valid_row || col >= a.nk_valid) return -1e30f;
    if (a.has_mask) {
        uint kt = col % a.n;
        int ky = (int)(kt / a.pw), kx = (int)(kt % a.pw);
        int top = max(0, min((int)qy - (int)a.wh / 2, (int)a.ph - (int)a.wh));
        int left = max(0, min((int)qx - (int)a.ww / 2, (int)a.pw - (int)a.ww));
        if (!(ky >= top && ky < top + (int)a.wh && kx >= left && kx < left + (int)a.ww)) return -1e30f;
    }
    return s * a.scale;
}

kernel void rvs_softmax_rows_f32_bf16(device float *scores [[buffer(0)]],
                                      device bfloat *out [[buffer(1)]],
                                      constant rvs_softmax_rows_args &a [[buffer(2)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    if (row >= a.rows) return;
    device float *sr = scores + (size_t)row * a.N;
    device bfloat *orow = out + (size_t)row * a.N;
    float lmax = -1e30f;
    for (uint col = tid; col < a.N; col += 256) lmax = max(lmax, sr[col] * a.scale);
    sh[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float gmax = sh[0];
    float lsum = 0.0f;
    for (uint col = tid; col < a.N; col += 256)
        lsum += (gmax > -1e29f) ? exp(sr[col] * a.scale - gmax) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = sh[0] > 0.0f ? 1.0f / sh[0] : 0.0f;
    for (uint col = tid; col < a.N; col += 256) {
        float e = (gmax > -1e29f) ? exp(sr[col] * a.scale - gmax) : 0.0f;
        orow[col] = (bfloat)(e * inv);
    }
}

kernel void rvs_softmax_gen_mask_f32_bf16(device float *scores [[buffer(0)]],
                                          device bfloat *out [[buffer(1)]],
                                          constant rvs_softmax_gen_args &a [[buffer(2)]],
                                          uint gid [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    uint head = gid / a.M, row = gid % a.M;
    device float *sr = scores + ((size_t)head * a.M + row) * a.N;
    device bfloat *orow = out + ((size_t)head * a.M + row) * a.N;
    uint qidx = a.q_start + row;
    bool valid_row = qidx < a.n;
    uint qy = qidx / a.pw, qx = qidx % a.pw;
    float lmax = -1e30f;
    for (uint col = tid; col < a.N; col += 256) {
        float v = -1e30f;
        if (col < a.nk_valid) v = gen_vis_score(sr[col], col, qy, qx, valid_row, a);
        lmax = max(lmax, v);
    }
    sh[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float gmax = sh[0];
    float lsum = 0.0f;
    for (uint col = tid; col < a.N; col += 256) {
        if (col < a.nk_valid && gmax > -1e29f && valid_row) {
            float sc = gen_vis_score(sr[col], col, qy, qx, valid_row, a);
            if (sc > -1e29f) lsum += exp(sc - gmax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = sh[0] > 0.0f ? 1.0f / sh[0] : 0.0f;
    for (uint col = tid; col < a.N; col += 256) {
        float e = 0.0f;
        if (col < a.nk_valid && gmax > -1e29f && valid_row) {
            float sc = gen_vis_score(sr[col], col, qy, qx, valid_row, a);
            if (sc > -1e29f) e = exp(sc - gmax);
        }
        orow[col] = (bfloat)(e * inv);
    }
}

kernel void rvs_softmax_dec_mask_f32_f16(device float *scores [[buffer(0)]],
                                         device half *out [[buffer(1)]],
                                         constant rvs_softmax_dec_args &a [[buffer(2)]],
                                         uint gid [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    uint head = gid / a.M, row = gid % a.M;
    device float *sr = scores + ((size_t)head * a.M + row) * a.N;
    device half *orow = out + ((size_t)head * a.M + row) * a.N;
    uint qidx = a.q_start + row;
    bool valid_row = qidx < a.n;
    int qy = valid_row ? (int)(qidx / a.pw) : 0;
    int qx = valid_row ? (int)(qidx % a.pw) : 0;
    float lmax = -1e30f;
    for (uint col = tid; col < a.N; col += 256) {
        float v = -1e30f;
        if (valid_row && col < a.nk_valid) {
            uint plane = col / a.n;
            uint kt = col - plane * a.n;
            bool vis = (plane < a.nplanes) && (((a.active_mask >> plane) & 1u) != 0);
            if (vis) {
                int ky = (int)(kt / a.pw), kx = (int)(kt % a.pw);
                int h0 = (int)a.win0[plane] / 2, h1 = (int)a.win1[plane] / 2;
                vis = (ky - qy >= -h0 && ky - qy < h0 && kx - qx >= -h1 && kx - qx < h1);
            }
            if (vis) v = sr[col] * a.scale;
        }
        lmax = max(lmax, v);
    }
    sh[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float gmax = sh[0];
    float lsum = 0.0f;
    for (uint col = tid; col < a.N; col += 256) {
        if (valid_row && col < a.nk_valid && gmax > -1e29f) {
            uint plane = col / a.n;
            uint kt = col - plane * a.n;
            bool vis = (plane < a.nplanes) && (((a.active_mask >> plane) & 1u) != 0);
            if (vis) {
                int ky = (int)(kt / a.pw), kx = (int)(kt % a.pw);
                int h0 = (int)a.win0[plane] / 2, h1 = (int)a.win1[plane] / 2;
                vis = (ky - qy >= -h0 && ky - qy < h0 && kx - qx >= -h1 && kx - qx < h1);
            }
            if (vis) lsum += exp(sr[col] * a.scale - gmax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = sh[0] > 0.0f ? 1.0f / sh[0] : 0.0f;
    for (uint col = tid; col < a.N; col += 256) {
        float e = 0.0f;
        if (valid_row && col < a.nk_valid && gmax > -1e29f) {
            uint plane = col / a.n;
            uint kt = col - plane * a.n;
            bool vis = (plane < a.nplanes) && (((a.active_mask >> plane) & 1u) != 0);
            if (vis) {
                int ky = (int)(kt / a.pw), kx = (int)(kt % a.pw);
                int h0 = (int)a.win0[plane] / 2, h1 = (int)a.win1[plane] / 2;
                vis = (ky - qy >= -h0 && ky - qy < h0 && kx - qx >= -h1 && kx - qx < h1);
            }
            if (vis) e = exp(sr[col] * a.scale - gmax);
        }
        orow[col] = (half)(e * inv);
    }
}

// ============================================================ decoder kernels

kernel void rvs_dec_rope_q_f16(device half *q [[buffer(0)]],
                               device float *inv [[buffer(1)]],
                               device half *out [[buffer(2)]],
                               constant rvs_dec_rope_q_args &a [[buffer(3)]],
                               uint tok [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    // 256 threads per token: head = tid >> 5, pair = tid & 31 (one threadgroup per token
    // instead of 8 tiny 32-thread threadgroups per token).
    uint head = tid >> 5, p = tid & 31u;
    if (tok >= a.n) return;
    uint y = tok / a.pw, xc = tok % a.pw;
    float ang = p < 8 ? (float)a.t * inv[p] : (p < 20 ? (float)y * inv[p] : (float)xc * inv[p]);
    float c = cos(ang), s = sin(ang);
    size_t si = (size_t)tok * 512 + head * 64 + 2 * p;
    size_t di;
    if (a.tiled == 2) {
        // 8x8 query tiles, head pairs packed into M=128: [pair][tile8][head*64 + ly*8+lx][64]
        uint ty = y / a.qh, tx = xc / a.qw;
        uint ly = y - ty * a.qh, lx = xc - tx * a.qw;
        uint tile = ty * a.ntx + tx;
        uint pair = head >> 1;
        uint row = (head & 1u) * 64u + ly * 8u + lx;
        di = ((size_t)pair * a.slots + (size_t)tile * 128u + row) * 64 + 2 * p;
    } else if (a.tiled) {
        // 2D query tiles (qh rows x qw cols) in tile-major order for the TC128 attention kernel.
        uint ty = y / a.qh, tx = xc / a.qw;
        uint ly = y - ty * a.qh, lx = xc - tx * a.qw;
        uint slot = (ty * a.ntx + tx) * (a.qh * a.qw) + ly * a.qw + lx;
        di = ((size_t)head * a.slots + slot) * 64 + 2 * p;
    } else {
        di = ((size_t)head * a.np + tok) * 64 + 2 * p;
    }
    float e = (float)q[si], o = (float)q[si + 1];
    out[di] = (half)(e * c - o * s);
    out[di + 1] = (half)(e * s + o * c);
}

// Fused decoder K path: rmsnorm(kraw, knorm) + RoPE for current/previous planes + prevK update.
// 64 threads per token: g = tid >> 5 (2 kv halves), p = tid & 31 (pair index within 64 dims).
kernel void rvs_dec_k_norm_rope_planes_f16(device half *kraw [[buffer(0)]],
                                           device half *knorm [[buffer(1)]],
                                           device half *prev_k [[buffer(2)]],
                                           device float *inv [[buffer(3)]],
                                           device half *k_all [[buffer(4)]],
                                           constant rvs_dec_kp_args &a [[buffer(5)]],
                                           uint tok [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    if (tok >= a.n) return;
    uint g = tid >> 5, p = tid & 31u;
    device half *xr = kraw + (size_t)(tok * 2 + g) * 64;
    float e = (float)xr[2 * p], o = (float)xr[2 * p + 1];
    float ss = e * e + o * o;
    #pragma unroll
    for (uint off = 16; off > 0; off >>= 1) ss += simd_shuffle_xor(ss, off);
    float rstd = rsqrt(ss * (1.0f / 64.0f) + 1e-5f);
    half h0 = (half)(e * rstd * (float)knorm[2 * p]);
    half h1 = (half)(o * rstd * (float)knorm[2 * p + 1]);
    size_t pidx = (size_t)tok * 128 + g * 64 + 2 * p;
    half pe = prev_k[pidx], po = prev_k[pidx + 1];
    prev_k[pidx] = h0; prev_k[pidx + 1] = h1;
    uint y = tok / a.pw, xc = tok % a.pw;
    float ang = p < 8 ? 0.0f : (p < 20 ? (float)y * inv[p] : (float)xc * inv[p]);
    float c = cos(ang), s = sin(ang);
    size_t di = ((size_t)g * a.nkpad + 3 * a.n + tok) * 64 + 2 * p;
    float f0 = (float)h0, f1 = (float)h1;
    k_all[di] = (half)(f0 * c - f1 * s);
    k_all[di + 1] = (half)(f0 * s + f1 * c);
    if (a.has_prev) {
        float angp = p < 8 ? -inv[p] : (p < 20 ? (float)y * inv[p] : (float)xc * inv[p]);
        float c2 = cos(angp), s2 = sin(angp);
        size_t d2 = ((size_t)g * a.nkpad + 2 * a.n + tok) * 64 + 2 * p;
        float g0 = (float)pe, g1 = (float)po;
        k_all[d2] = (half)(g0 * c2 - g1 * s2);
        k_all[d2 + 1] = (half)(g0 * s2 + g1 * c2);
    }
}

// Fused decoder V path: rmsnorm(vraw, vnorm) + current/previous V plane write + prevV update.
kernel void rvs_dec_v_norm_planes_f16(device half *vraw [[buffer(0)]],
                                      device half *vnorm [[buffer(1)]],
                                      device half *prev_v [[buffer(2)]],
                                      device half *v_t [[buffer(3)]],
                                      constant rvs_dec_vplanes_args &a [[buffer(4)]],
                                      uint tok [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    if (tok >= a.n) return;
    uint g = tid >> 5, p = tid & 31u;
    device half *xr = vraw + (size_t)(tok * 2 + g) * 64;
    float e = (float)xr[2 * p], o = (float)xr[2 * p + 1];
    float ss = e * e + o * o;
    #pragma unroll
    for (uint off = 16; off > 0; off >>= 1) ss += simd_shuffle_xor(ss, off);
    float rstd = rsqrt(ss * (1.0f / 64.0f) + 1e-5f);
    half h0 = (half)(e * rstd * (float)vnorm[2 * p]);
    half h1 = (half)(o * rstd * (float)vnorm[2 * p + 1]);
    size_t pidx = (size_t)tok * 128 + g * 64 + 2 * p;
    half pe = prev_v[pidx], po = prev_v[pidx + 1];
    size_t d3 = ((size_t)g * a.nkp + 3 * a.n + tok) * 64 + 2 * p;
    v_t[d3] = h0; v_t[d3 + 1] = h1;
    if (a.has_prev) {
        size_t d2 = ((size_t)g * a.nkp + 2 * a.n + tok) * 64 + 2 * p;
        v_t[d2] = pe; v_t[d2 + 1] = po;
    }
    prev_v[pidx] = h0; prev_v[pidx + 1] = h1;
}

// out_x = x + b (rounded to half), out_n = rmsnorm(out_x, w) in one pass.
kernel void rvs_add_rmsnorm_f16(device half *x [[buffer(0)]],
                                device half *b [[buffer(1)]],
                                device half *w [[buffer(2)]],
                                device half *out_x [[buffer(3)]],
                                device half *out_n [[buffer(4)]],
                                constant rvs_addnorm_args &na [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    float eps = na.eps; uint dim = na.dim;
    device half *xr = x + (size_t)row * dim;
    device half *br = b + (size_t)row * dim;
    device half *oxr = out_x + (size_t)row * dim;
    device half *onr = out_n + (size_t)row * dim;
    float ss = 0.0f;
    for (uint c = tid; c < dim; c += 256) {
        half v = (half)((float)xr[c] + (float)br[c]);
        oxr[c] = v;
        float fv = (float)v;
        ss += fv * fv;
    }
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rstd = rsqrt(sh[0] / (float)dim + eps);
    for (uint c = tid; c < dim; c += 256) {
        onr[c] = (half)((float)oxr[c] * rstd * (float)w[c]);
    }
}

kernel void rvs_dec_rope_k_cond_f16(device half *k [[buffer(0)]],
                                    device float *inv [[buffer(1)]],
                                    device half *out [[buffer(2)]],
                                    constant rvs_dec_rope_kc_args &a [[buffer(3)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint p [[thread_index_in_threadgroup]]) {
    uint tok = gid.x, g = gid.y;
    if (tok >= a.n) return;
    uint y = tok / a.pw, xc = tok % a.pw;
    float ang = p < 8 ? (float)a.t * inv[p] : (p < 20 ? (float)y * inv[p] : (float)xc * inv[p]);
    float c = cos(ang), s = sin(ang);
    size_t si = (size_t)tok * 128 + g * 64 + 2 * p;
    size_t di = ((size_t)g * a.nkpad + tok) * 64 + 2 * p;
    float e = (float)k[si], o = (float)k[si + 1];
    out[di] = (half)(e * c - o * s);
    out[di + 1] = (half)(e * s + o * c);
}

kernel void rvs_dec_k_planes_f16(device half *ck [[buffer(0)]],
                                 device half *prev_k [[buffer(1)]],
                                 device float *inv [[buffer(2)]],
                                 device half *k_all [[buffer(3)]],
                                 constant rvs_dec_kp_args &a [[buffer(4)]],
                                 uint2 gid [[threadgroup_position_in_grid]],
                                 uint p [[thread_index_in_threadgroup]]) {
    uint tok = gid.x, g = gid.y;
    if (tok >= a.n) return;
    uint y = tok / a.pw, xc = tok % a.pw;
    float ang = p < 8 ? 0.0f : (p < 20 ? (float)y * inv[p] : (float)xc * inv[p]);
    float c = cos(ang), s = sin(ang);
    {
        size_t si = (size_t)tok * 128 + g * 64 + 2 * p;
        size_t di = ((size_t)g * a.nkpad + 3 * a.n + tok) * 64 + 2 * p;
        float e = (float)ck[si], o = (float)ck[si + 1];
        k_all[di] = (half)(e * c - o * s);
        k_all[di + 1] = (half)(e * s + o * c);
    }
    if (a.has_prev) {
        float angp = p < 8 ? -inv[p] : (p < 20 ? (float)y * inv[p] : (float)xc * inv[p]);
        float c2 = cos(angp), s2 = sin(angp);
        size_t si = (size_t)tok * 128 + g * 64 + 2 * p;
        size_t di = ((size_t)g * a.nkpad + 2 * a.n + tok) * 64 + 2 * p;
        float e = (float)prev_k[si], o = (float)prev_k[si + 1];
        k_all[di] = (half)(e * c2 - o * s2);
        k_all[di + 1] = (half)(e * s2 + o * c2);
    }
}

kernel void rvs_dec_v_transpose_f16(device half *src [[buffer(0)]],
                                    device half *dst [[buffer(1)]],
                                    constant rvs_dec_vt_args &a [[buffer(2)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup half tile[32][33];
    uint tok_base = gid.x * 32;
    uint g = gid.y >> 1, dblock = gid.y & 1;
    uint tx = tid.x, ty = tid.y;
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint tl = ty + i * 8, dl = tx;
        uint tok = tok_base + tl;
        if (tok < a.n) {
            tile[tl][dl] = src[(size_t)tok * 128 + g * 64 + dblock * 32 + dl];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint tl = tx, dl = ty + i * 8;
        uint tok = tok_base + tl;
        if (tok < a.n) {
            dst[((size_t)g * 64 + dblock * 32 + dl) * a.nkpad + a.col_offset + tok] = tile[tl][dl];
        }
    }
}

kernel void rvs_gemm_qk_f16_gqa(device half *q [[buffer(0)]],
                                device half *k [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant rvs_qk_f16_args &a [[buffer(3)]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN, head = gid.z;
    if (row0 >= 256 || col0 >= a.N) return;
    uint g = head >> 2;
    device half *qb = q + ((size_t)head * a.np + a.q_start) * 64;
    device half *kb = k + (size_t)g * a.N * 64;
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        qb, dextents<int32_t, 2>(64, 256));
    auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        kb, dextents<int32_t, 2>(64, (int)a.N));
    auto mq = qt.slice(0, (int)row0);
    auto mk = kt.slice(0, (int)col0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mq), decltype(mk), float>();
    mm.run(mq, mk, acc);
    device float *sb = scores + (size_t)head * 256 * a.N;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = col0 + (uint)idx[0];
        if (row >= 256 || col >= a.N) continue;
        sb[(size_t)row * a.N + col] = acc[e];
    }
}

kernel void rvs_gemm_pv_f16_gqa(device half *p [[buffer(0)]],
                                device half *vt [[buffer(1)]],
                                device half *out [[buffer(2)]],
                                constant rvs_pv_f16_args &a [[buffer(3)]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, head = gid.z;
    uint g = head >> 2;
    device half *pb = p + (size_t)head * 256 * a.K;
    device half *vb = vt + (size_t)g * 64 * a.K;
    auto pt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        pb, dextents<int32_t, 2>((int)a.K, 256));
    auto vtt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        vb, dextents<int32_t, 2>((int)a.K, 64));
    auto mp = pt.slice(0, (int)row0);
    auto mv = vtt.slice(0, 0);
    matmul2d<matmul2d_descriptor(TM, TN, dynamic_extent, false, true, false,
                                 matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(mp), decltype(mv), float>();
    mm.run(mp, mv, acc);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < acc.get_capacity(); e++) {
        if (!acc.is_valid_element(e)) continue;
        auto idx = acc.get_multidimensional_index(e);
        uint row = row0 + (uint)idx[1];
        uint col = (uint)idx[0];
        if (row >= 256 || col >= 64) continue;
        out[(size_t)(a.q_start + row) * a.out_stride + head * 64 + col] = (half)acc[e];
    }
}

kernel void rvs_swiglu_f16(device half *gu [[buffer(0)]], device half *out [[buffer(1)]],
                           constant rvs_swiglu_args &a [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, row = gid.y;
    if (row >= a.rows || c >= a.hidden) return;
    float g = (float)gu[(size_t)row * 2 * a.hidden + c];
    float u = (float)gu[(size_t)row * 2 * a.hidden + a.hidden + c];
    float s = g / (1.0f + exp(-g));
    out[(size_t)row * a.hidden + c] = (half)(s * u);
}

// im2col for fp16 conv (NHWC in, [tokens][KH*KW*Cin] out; weight layout [Cout][KH][KW][Cin]).
kernel void rvs_im2col_f16(device half *x [[buffer(0)]], device half *out [[buffer(1)]],
                           constant rvs_im2col_f16_args &a [[buffer(2)]],
                           uint tok [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    uint Hout = (a.H + 2 * a.pad - a.KH) / a.stride + 1;
    uint Wout = (a.W + 2 * a.pad - a.KW) / a.stride + 1;
    if (tok >= Hout * Wout) return;
    uint oy = tok / Wout, ox = tok % Wout;
    uint K = a.KH * a.KW * a.Cin;
    device half *dst = out + (size_t)tok * K;
    int iy0 = (int)(oy * a.stride) - (int)a.pad;
    int ix0 = (int)(ox * a.stride) - (int)a.pad;
    for (uint k = tid; k < K; k += 256) {
        uint ci = k % a.Cin;
        uint kk = k / a.Cin;
        uint ky = kk / a.KW, kx = kk % a.KW;
        int iy = iy0 + (int)ky, ix = ix0 + (int)kx;
        half v = (half)0;
        if (iy >= 0 && iy < (int)a.H && ix >= 0 && ix < (int)a.W)
            v = x[((size_t)iy * a.W + ix) * a.Cin + ci];
        dst[k] = v;
    }
}

// gu projection + SwiGLU: gate/up weight rows are interleaved in 64-column tiles
// at load time, so each threadgroup computes one 64-wide gate tile and its matching
// up tile and writes the activation directly (skips the 2x hidden-size gu buffer).
kernel void rvs_linear_swiglu_f16(device half *x [[buffer(0)]],
                                  device half *w [[buffer(1)]],
                                  device half *bias [[buffer(2)]],
                                  device half *out [[buffer(3)]],
                                  constant rvs_linear_args &a [[buffer(4)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    (void)bias;
    constexpr uint TM = 128, TN = 64;
    uint row0 = gid.x * TM, col0 = gid.y * TN;
    if (row0 >= a.M) return;
    auto xt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x, dextents<int32_t, 2>((int)a.K, (int)a.Mp));
    auto wt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        w, dextents<int32_t, 2>((int)a.K, (int)a.Npad));
    auto mx = xt.slice(0, (int)row0);
    auto wg = wt.slice(0, (int)(2 * col0));
    auto wu = wt.slice(0, (int)(2 * col0 + 64));
    constexpr auto desc = matmul2d_descriptor(128, 64, dynamic_extent, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto ag = mm.get_destination_cooperative_tensor<decltype(mx), decltype(wg), float>();
    auto au = mm.get_destination_cooperative_tensor<decltype(mx), decltype(wu), float>();
    mm.run(mx, wg, ag);
    mm.run(mx, wu, au);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < ag.get_capacity(); e++) {
        if (!ag.is_valid_element(e)) continue;
        auto c = rvs_tc_coord(tid, e);
        uint row = row0 + (uint)c.q, col = col0 + (uint)c.k;
        if (row >= a.M || col >= a.N) continue;
        // Round to fp16 first: matches the old gu buffer + rvs_swiglu_f16 exactly.
        float g = (float)(half)ag[e];
        float u = (float)(half)au[e];
        float s = g / (1.0f + exp(-g));
        out[(size_t)row * a.N + col] = (half)(s * u);
    }
}

kernel void rvs_conv2d_f16(device half *x [[buffer(0)]], device half *w [[buffer(1)]],
                           device half *bias [[buffer(2)]], device half *out [[buffer(3)]],
                           constant rvs_conv2d_args &a [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    uint Hout = (a.H + 2 * a.pad - a.KH) / a.stride + 1;
    uint Wout = (a.W + 2 * a.pad - a.KW) / a.stride + 1;
    size_t total = (size_t)Hout * Wout * a.Cout;
    if (gid >= total) return;
    uint co = gid % a.Cout;
    size_t t = gid / a.Cout;
    uint ox = (uint)(t % Wout), oy = (uint)(t / Wout);
    int iy0 = (int)(oy * a.stride) - (int)a.pad;
    int ix0 = (int)(ox * a.stride) - (int)a.pad;
    float acc = 0.0f;
    for (uint ky = 0; ky < a.KH; ky++) {
        int iy = iy0 + (int)ky;
        if (iy < 0 || iy >= (int)a.H) continue;
        for (uint kx = 0; kx < a.KW; kx++) {
            int ix = ix0 + (int)kx;
            if (ix < 0 || ix >= (int)a.W) continue;
            device half *xp = x + ((size_t)iy * a.W + ix) * a.Cin;
            device half *wp = w + (((size_t)co * a.KH + ky) * a.KW + kx) * a.Cin;
            for (uint ci = 0; ci < a.Cin; ci++) acc += (float)xp[ci] * (float)wp[ci];
        }
    }
    acc += (float)bias[co];
    out[gid] = (half)acc;
}

// ============================================================ lq_proj / patch helpers

kernel void rvs_lq_unshuffle_bf16(device bfloat *up [[buffer(0)]],
                                  device bfloat *out [[buffer(1)]],
                                  constant rvs_lq_unshuffle_args &a [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)a.h * a.w * 768;
    if (gid >= total) return;
    uint c = (uint)(gid % 768);
    size_t t = gid / 768;
    uint x = (uint)(t % a.w), y = (uint)(t / a.w);
    uint cin = c >> 8, rem = c & 255, py = rem >> 4, px = rem & 15;
    uint up_w = a.w * 16;
    size_t si = (((size_t)(y * 16 + py) * up_w) + (x * 16 + px)) * 3 + cin;
    out[gid] = up[si];
}

kernel void rvs_patch_unfold_bf16(device float *noise [[buffer(0)]],
                                  device bfloat *out [[buffer(1)]],
                                  constant rvs_patch_args &a [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    uint pw = a.w / 2;
    size_t total = (size_t)(a.h / 2) * pw * 192;
    if (gid >= total) return;
    uint k = (uint)(gid % 192);
    size_t t = gid / 192;
    uint tx = (uint)(t % pw), ty = (uint)(t / pw);
    uint ky = k / 96, kx = (k % 96) / 48, ci = k % 48;
    uint iy = 2 * ty + ky, ix = 2 * tx + kx;
    size_t si = ((size_t)iy * a.w + ix) * 48 + ci;
    out[gid] = (bfloat)noise[si];
}

kernel void rvs_im2col3x3_bf16(device bfloat *in [[buffer(0)]],
                               device bfloat *out [[buffer(1)]],
                               constant rvs_im2col_args &a [[buffer(2)]],
                               uint tok [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    if (tok >= a.ph * a.pw) return;
    uint ty = tok / a.pw, tx = tok % a.pw;
    uint K = 9 * a.cin;
    device bfloat *dst = out + (size_t)tok * K;
    for (uint k = tid; k < K; k += 256) {
        uint kk = k / a.cin, ci = k % a.cin;
        uint ky = kk / 3, kx = kk % 3;
        int iy = (int)(2 * ty + ky) - 1, ix = (int)(2 * tx + kx) - 1;
        bfloat v = 0;
        if (iy >= 0 && iy < (int)a.h && ix >= 0 && ix < (int)a.w) {
            v = in[((size_t)iy * a.w + ix) * a.cin + ci];
        }
        dst[k] = v;
    }
}

// one threadgroup of 192 threads per token; reads the token row coalesced
kernel void rvs_unpatchify_bf16(device bfloat *src [[buffer(0)]],
                                device bfloat *dst [[buffer(1)]],
                                constant rvs_unpatch_args &a [[buffer(2)]],
                                uint tok [[threadgroup_position_in_grid]],
                                uint k [[thread_index_in_threadgroup]]) {
    if (k >= 192) return;
    uint ty = tok / a.pw, tx = tok % a.pw;
    uint py = k / 96, rem = k % 96, px = rem / 48, c = rem % 48;
    uint W = a.pw * 2;
    dst[((size_t)(2 * ty + py) * W + (2 * tx + px)) * 48 + c] = src[(size_t)tok * 192 + k];
}

// ============================================================ upsamplers

kernel void rvs_bilinear_x4_f32_bf16(device float *src [[buffer(0)]],
                                     device bfloat *dst [[buffer(1)]],
                                     constant rvs_upsample_args &a [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
    uint W4 = a.W * 4, H4 = a.H * 4;
    size_t total = (size_t)H4 * W4 * 3;
    if (gid >= total) return;
    uint c = (uint)(gid % 3);
    size_t t = gid / 3;
    uint ox = (uint)(t % W4), oy = (uint)(t / W4);
    uint iy = oy / 4, py = oy % 4, ix = ox / 4, px = ox % 4;
    float acc = 0.0f;
    for (uint k = 0; k < 2; k++) {
        int sy = (int)iy + (int)a.taps_bilin[py][k][0];
        sy = clamp(sy, 0, (int)a.H - 1);
        float wy = a.taps_bilin[py][k][1];
        for (uint j = 0; j < 2; j++) {
            int sx = (int)ix + (int)a.taps_bilin[px][j][0];
            sx = clamp(sx, 0, (int)a.W - 1);
            float wx = a.taps_bilin[px][j][1];
            acc += src[((size_t)sy * a.W + sx) * 3 + c] * wy * wx;
        }
    }
    dst[gid] = (bfloat)acc;
}

kernel void rvs_bicubic_x4_f32_f16(device float *src [[buffer(0)]],
                                   device half *dst [[buffer(1)]],
                                   constant rvs_upsample_args &a [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint W4 = a.W * 4, H4 = a.H * 4;
    size_t total = (size_t)H4 * W4 * 3;
    if (gid >= total) return;
    uint c = (uint)(gid % 3);
    size_t t = gid / 3;
    uint ox = (uint)(t % W4), oy = (uint)(t / W4);
    uint iy = oy / 4, py = oy % 4, ix = ox / 4, px = ox % 4;
    float acc = 0.0f;
    for (uint k = 0; k < 4; k++) {
        int sy = (int)iy + (int)a.taps_cubic[py][k][0];
        sy = clamp(sy, 0, (int)a.H - 1);
        float wy = a.taps_cubic[py][k][1];
        for (uint j = 0; j < 4; j++) {
            int sx = (int)ix + (int)a.taps_cubic[px][j][0];
            sx = clamp(sx, 0, (int)a.W - 1);
            float wx = a.taps_cubic[px][j][1];
            acc += src[((size_t)sy * a.W + sx) * 3 + c] * wy * wx;
        }
    }
    dst[gid] = (half)acc;
}

kernel void rvs_dec_out_f32(device half *res [[buffer(0)]],
                            device half *bic [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant rvs_dec_out_args &a [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    uint H4 = a.H * 4, W4 = a.W * 4;
    size_t total = (size_t)H4 * W4 * 3;
    if (gid >= total) return;
    uint c = (uint)(gid % 3);
    size_t t = gid / 3;
    uint ox = (uint)(t % W4), oy = (uint)(t / W4);
    uint ty = oy >> 4, ry = oy & 15, tx = ox >> 4, rx = ox & 15;
    size_t token = (size_t)ty * a.tw + tx;
    uint col = ((c * 16 + ry) * 16 + rx);
    float r = (float)res[token * 768 + col];
    float b = (float)bic[((size_t)oy * (a.Wp * 4) + ox) * 3 + c];
    out[gid] = b + r;
}

// decoder condition projection input: latent f32 [n,48] -> fp16 [np,64] zero padded
struct rvs_pad48_args { uint32_t n, np; };
kernel void rvs_pad48_f16(device float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                          constant rvs_pad48_args &a [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint col [[thread_index_in_threadgroup]]) {
    if (row >= a.n || col >= 64) return;
    dst[(size_t)row * 64 + col] = col < 48 ? (half)src[(size_t)row * 48 + col] : (half)0;
}

// out = x + vec[col] (fp16 rows x dim)
kernel void rvs_add_vec_f16(device half *x [[buffer(0)]], device half *vec [[buffer(1)]],
                            device half *out [[buffer(2)]], constant rvs_binary_args &a [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x, row = gid.y;
    if (row >= a.rows || col >= a.dim) return;
    size_t i = (size_t)row * a.dim + col;
    out[i] = (half)((float)x[i] + (float)vec[col]);
}

// decoder condition plane copy into persistent k_all / v_t
struct rvs_dec_copy_args { uint32_t n, nkc, nkp, plane; };
kernel void rvs_dec_copy_cond_keys_f16(device half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                                       constant rvs_dec_copy_args &a [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)2 * a.n * 64;
    if (gid >= total) return;
    uint d = (uint)(gid & 63), tok = (uint)((gid >> 6) % a.n), g = (uint)(gid / ((size_t)64 * a.n));
    dst[((size_t)g * a.nkp + a.plane * a.n + tok) * 64 + d] =
        src[((size_t)g * a.nkc + tok) * 64 + d];
}
kernel void rvs_dec_copy_cond_vals_f16(device half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                                       constant rvs_dec_copy_args &a [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)2 * 64 * a.n;
    if (gid >= total) return;
    uint tok = (uint)(gid % a.n), d = (uint)((gid / a.n) % 64), g = (uint)(gid / ((size_t)a.n * 64));
    dst[((size_t)g * 64 + d) * a.nkp + a.plane * a.n + tok] =
        src[((size_t)g * 64 + d) * a.nkc + tok];
}

// ---- fused windowed attention (online softmax in f32), one warp per (query token, head)
struct rvs_dec_fused_args {
    uint32_t n, np, nkp, tw, th, nplanes, active_mask;
    uint32_t win0[4], win1[4];
    uint32_t k_group_stride, v_group_stride, out_stride;
};
struct rvs_dec_tok_to_g_args { uint32_t n, nkc; };
struct rvs_gen_tc128_args {
    uint32_t n, np, nkpad, nk_valid, tw, th, valid, t_q;
    uint32_t qh, qw, ntx, nty, qtiles, win_h, win_w, has_mask;
    float scale;
};

kernel void rvs_dec_fused_attn_f16(device half *q [[buffer(0)]],
                                   device half *k [[buffer(1)]],
                                   device half *v [[buffer(2)]],
                                   device half *out [[buffer(3)]],
                                   constant rvs_dec_fused_args &a [[buffer(4)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    // 2 lanes per key: 16 keys processed concurrently per warp. Lane owns 32 of the 64 head dims.
    uint tok = gid.x;
    if (tok >= a.n) return;
    uint lane = tid & 31u;
    uint head = gid.y * 4 + (tid >> 5);
    uint g = gid.y;
    uint half_id = lane & 1u;
    uint slot = lane >> 1;
    device const half2 *q2 = (device const half2 *)(q + ((size_t)head * a.np + tok) * 64) + half_id * 16;
    float2 qf[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        half2 h = q2[j];
        qf[j] = float2((float)h.x, (float)h.y);
    }
    device half *kbase = k + (size_t)g * a.k_group_stride;
    device half *vbase = v + (size_t)g * a.v_group_stride;
    uint qy = tok / a.tw, qx = tok % a.tw;
    float m = -INFINITY, l = 0.0f;
    float acc[32];
    #pragma unroll
    for (int d = 0; d < 32; d++) acc[d] = 0.0f;
    const float LOG2E = 1.4426950408889634f;
    for (uint p = 0; p < a.nplanes; p++) {
        if (!((a.active_mask >> p) & 1u)) continue;
        int h0 = (int)a.win0[p] / 2, h1 = (int)a.win1[p] / 2;
        int y0 = max(0, (int)qy - h0), y1 = min((int)a.th - 1, (int)qy + h0 - 1);
        int x0 = max(0, (int)qx - h1), x1 = min((int)a.tw - 1, (int)qx + h1 - 1);
        for (int ky = y0; ky <= y1; ky++) {
            uint rowcol = p * a.n + (uint)ky * a.tw;
            for (int xst = x0; xst <= x1; xst += 16) {
                int cnt = min(16, x1 - xst + 1);
                bool active = (int)slot < cnt;
                uint col = rowcol + (uint)(xst + (int)slot);
                float dotpart = 0.0f;
                if (active) {
                    device const half2 *kp = (device const half2 *)(kbase + (size_t)col * 64) + half_id * 16;
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        half2 kh = kp[j];
                        dotpart = fma(qf[j].x, (float)kh.x, dotpart);
                        dotpart = fma(qf[j].y, (float)kh.y, dotpart);
                    }
                }
                float other = simd_shuffle_xor(dotpart, 1);
                float dot = (dotpart + other) * 0.125f;
                if (active) {
                    float newm = max(m, dot);
                    float alpha = exp2((m - newm) * LOG2E);
                    float w = exp2((dot - newm) * LOG2E);
                    m = newm;
                    l = l * alpha + w;
                    if (alpha < 1.0f) {
                        #pragma unroll
                        for (int d = 0; d < 32; d++) acc[d] *= alpha;
                    }
                    device const half2 *vp = (device const half2 *)(vbase + (size_t)col * 64) + half_id * 16;
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        half2 vh = vp[j];
                        acc[2 * j]     = fma(w, (float)vh.x, acc[2 * j]);
                        acc[2 * j + 1] = fma(w, (float)vh.y, acc[2 * j + 1]);
                    }
                }
            }
        }
    }
    // merge 16 key slots (lanes spaced by 2) for this half of the head dims
    float M = m;
    M = max(M, simd_shuffle_xor(M, 2)); M = max(M, simd_shuffle_xor(M, 4));
    M = max(M, simd_shuffle_xor(M, 8)); M = max(M, simd_shuffle_xor(M, 16));
    float scale = (l > 0.0f && M > -1e29f) ? exp2((m - M) * LOG2E) : 0.0f;
    float ltot = l * scale;
    ltot += simd_shuffle_xor(ltot, 2); ltot += simd_shuffle_xor(ltot, 4);
    ltot += simd_shuffle_xor(ltot, 8); ltot += simd_shuffle_xor(ltot, 16);
    float inv = ltot > 0.0f ? 1.0f / ltot : 0.0f;
    float ag[32];
    #pragma unroll
    for (int d = 0; d < 32; d++) {
        float v0 = acc[d] * scale;
        v0 += simd_shuffle_xor(v0, 2); v0 += simd_shuffle_xor(v0, 4);
        v0 += simd_shuffle_xor(v0, 8); v0 += simd_shuffle_xor(v0, 16);
        ag[d] = v0;
    }
    if (slot == 0) {
        device half2 *op = (device half2 *)(out + (size_t)tok * a.out_stride + head * 64) + half_id * 16;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            half2 r;
            r.x = (half)(ag[2 * j] * inv);
            r.y = (half)(ag[2 * j + 1] * inv);
            op[j] = r;
        }
    }
}

kernel void rvs_dec_fused_attn_f16_direct(device half *q [[buffer(0)]],
                                   device half *k [[buffer(1)]],
                                   device half *v [[buffer(2)]],
                                   device half *out [[buffer(3)]],
                                   constant rvs_dec_fused_args &a [[buffer(4)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint tok = gid.x;
    if (tok >= a.n) return;
    uint lane = tid & 31u;
    uint head = gid.y * 4 + (tid >> 5);
    uint g = gid.y;
    device half *qrow = q + ((size_t)head * a.np + tok) * 64;
    half2 qh = *(device const half2 *)(qrow + lane * 2);
    float q0 = (float)qh.x, q1 = (float)qh.y;
    device half *kbase = k + (size_t)g * a.k_group_stride;
    device half *vbase = v + (size_t)g * a.v_group_stride;
    uint qy = tok / a.tw, qx = tok % a.tw;
    float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    const float LOG2E = 1.4426950408889634f;
    for (uint p = 0; p < a.nplanes; p++) {
        if (!((a.active_mask >> p) & 1u)) continue;
        int h0 = (int)a.win0[p] / 2, h1 = (int)a.win1[p] / 2;
        int y0 = max(0, (int)qy - h0), y1 = min((int)a.th - 1, (int)qy + h0 - 1);
        int x0 = max(0, (int)qx - h1), x1 = min((int)a.tw - 1, (int)qx + h1 - 1);
        for (int ky = y0; ky <= y1; ky++) {
            uint rowcol = p * a.n + (uint)ky * a.tw;
            int kx = x0;
            for (; kx + 3 <= x1; kx += 4) {
                device const half2 *kp = (device const half2 *)(kbase + ((size_t)rowcol + (uint)kx) * 64) + lane;
                half2 kh0 = kp[0], kh1 = kp[32], kh2 = kp[64], kh3 = kp[96];
                float d0 = simd_sum(q0 * (float)kh0.x + q1 * (float)kh0.y) * 0.125f;
                float d1 = simd_sum(q0 * (float)kh1.x + q1 * (float)kh1.y) * 0.125f;
                float d2 = simd_sum(q0 * (float)kh2.x + q1 * (float)kh2.y) * 0.125f;
                float d3 = simd_sum(q0 * (float)kh3.x + q1 * (float)kh3.y) * 0.125f;
                float nm = max(max(d0, d1), max(d2, d3));
                if (nm > m) {
                    float alpha = exp2((m - nm) * LOG2E);
                    m = nm;
                    l *= alpha; acc0 *= alpha; acc1 *= alpha;
                }
                float w0 = exp2((d0 - m) * LOG2E), w1 = exp2((d1 - m) * LOG2E);
                float w2 = exp2((d2 - m) * LOG2E), w3 = exp2((d3 - m) * LOG2E);
                l += (w0 + w1) + (w2 + w3);
                device const half2 *vp = (device const half2 *)(vbase + ((size_t)rowcol + (uint)kx) * 64) + lane;
                half2 vh0 = vp[0], vh1 = vp[32], vh2 = vp[64], vh3 = vp[96];
                acc0 += w0 * (float)vh0.x + w1 * (float)vh1.x + w2 * (float)vh2.x + w3 * (float)vh3.x;
                acc1 += w0 * (float)vh0.y + w1 * (float)vh1.y + w2 * (float)vh2.y + w3 * (float)vh3.y;
            }
            for (; kx <= x1; kx++) {
                uint col = rowcol + (uint)kx;
                half2 kh = *((device const half2 *)(kbase + (size_t)col * 64) + lane);
                float dot = simd_sum(q0 * (float)kh.x + q1 * (float)kh.y) * 0.125f;
                if (dot > m) {
                    float alpha = exp2((m - dot) * LOG2E);
                    m = dot;
                    l *= alpha; acc0 *= alpha; acc1 *= alpha;
                }
                float w = exp2((dot - m) * LOG2E);
                l += w;
                half2 vh = *((device const half2 *)(vbase + (size_t)col * 64) + lane);
                acc0 += w * (float)vh.x;
                acc1 += w * (float)vh.y;
            }
        }
    }
    float inv = l > 0.0f ? 1.0f / l : 0.0f;
    half2 r;
    r.x = (half)(acc0 * inv);
    r.y = (half)(acc1 * inv);
    *(device half2 *)(out + (size_t)tok * a.out_stride + head * 64 + lane * 2) = r;
}



// pack token-major V [n,128] (or per-group [2][n][64]) into blocked transposed layout:
// vblk[group][plane 0..3][block nb][dim 64][128 keys]
struct rvs_dec_packv_args { uint32_t n, nb, plane, src_gstride, src_tstride; };
kernel void rvs_dec_pack_vblk_f16(device half *src [[buffer(0)]],
                                  device half *dst [[buffer(1)]],
                                  constant rvs_dec_packv_args &a [[buffer(2)]],
                                  uint3 gid [[threadgroup_position_in_grid]],
                                  uint3 tid [[thread_position_in_threadgroup]]) {
    // threadgroup tx(32)=dim local, ty(8) token sub; grid (ceil(n/32), 2 groups, 2 dimblocks)
    threadgroup half tile[32][33];
    uint tok0 = gid.x * 32, g = gid.y, db = gid.z;
    uint tx = tid.x, ty = tid.y;
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint tl = ty + i * 8;          // token local 0..31
        uint tok = tok0 + tl;
        uint dim = db * 32 + tx;
        if (tok < a.n) {
            half v = src[(size_t)g * a.src_gstride + (size_t)tok * a.src_tstride + dim];
            tile[tl][tx] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        uint tl = tx;                  // token local 0..31
        uint tok = tok0 + tl;
        uint dl = ty + i * 8;          // dim local 0..31
        uint dim = db * 32 + dl;
        if (tok < a.n) {
            uint blk = tok / 64, within = tok % 64;
            size_t base = (((size_t)g * 4 + a.plane) * a.nb + blk) * 64 * 64;
            dst[base + (size_t)dim * 64 + within] = tile[tl][dl];
        }
    }
}

// 2D-tiled query (qh x qw = 128) x 64 key TensorOps fused attention (256 threads = 8 simdgroups).
// Query tiles are qh rows x qw cols; key blocks are 64 consecutive tokens starting at the
// tile's window-bbox left column x0 for each row in the bbox row range (2D bbox cropping:
// one 64-key block per row covers the whole bbox width qw-1+2*h1 <= 63).
struct rvs_dec_tc128_args {
    uint32_t n, np, nkp, nb, tw, th, nplanes, active_mask;
    uint32_t win0[4], win1[4];
    uint32_t k_group_stride, out_stride, qtiles;
    uint32_t qh, qw, ntx, nty, v_group_stride;
};

kernel void rvs_dec_tc128_attn_f16(device half *q [[buffer(0)]],
                                   device half *k [[buffer(1)]],
                                   device half *v [[buffer(2)]],
                                   device half *out [[buffer(3)]],
                                   device half *scratchP [[buffer(4)]],
                                   device float *meta [[buffer(5)]],
                                   constant rvs_dec_tc128_args &a [[buffer(6)]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    // 256 threads (8 simdgroups); query tile qh x qw (=128) x key block 64.
    // Scores live in sS ([q][k], XOR-swizzled) so both the TC store and the softmax
    // load are vectorized; P has its own 16 KiB buffer in [q][k] order for mmPV.
    // sAlpha/sL reuse the sS region once all threads have loaded their scores.
    threadgroup half sS[64 * 128];
    threadgroup half sP[64 * 128];
    threadgroup float *sAlpha = (threadgroup float *)sS;
    threadgroup float *sL = sAlpha + 128;
    uint n = a.n, tw = a.tw, th = a.th;
    uint qh = a.qh, qw = a.qw;
    uint g = gid.y;
    uint head = gid.y * 4 + gid.z;
    uint tile = gid.x;
    uint ty0 = (tile / a.ntx) * qh;
    uint tx0 = (tile % a.ntx) * qw;
    // P (softmax probs) has its own 16 KiB threadgroup buffer; sS only holds scores.
    threadgroup half *P = sP;
    // Q is pre-arranged in 2D tile order by rvs_dec_rope_q_f16 (tiled mode): [head][tile][128][64].
    device half *qptr = q + ((size_t)head * a.qtiles + tile) * 128 * 64;
    device half *kbase = k + (size_t)g * a.k_group_stride;
    device half *vbase = v + (size_t)g * a.v_group_stride;
    uint r = tid >> 1, hpart = tid & 1u;
    uint c0 = hpart * 32;
    int qy, qx;
    {
        uint ly = r / qw, lx = r % qw;
        uint gy = ty0 + ly, gx = tx0 + lx;
        if (gy < th && gx < tw) { qy = (int)gy; qx = (int)gx; }
        else { qy = -1000000; qx = -1000000; }
    }
    float m = -1e30f, l = 0.0f;
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(qptr, dextents<int32_t, 2>(64, 128));
    auto pt = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(64, 128));
    constexpr auto dQK = matmul2d_descriptor(128, 64, 64, false, true, false,
                                             matmul2d_descriptor::mode::multiply);
    // PV uses V in token-major layout [64 keys][64 dims] directly (right operand not transposed).
    constexpr auto dPV = matmul2d_descriptor(128, 64, 64, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<8>> mmQK;
    matmul2d<dPV, execution_simdgroups<8>> mmPV;
    auto qs = qt.slice(0, 0);
    auto ps = pt.slice(0, 0);
    auto accO = mmPV.get_destination_cooperative_tensor<decltype(ps), decltype(ps), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO.get_capacity(); e++)
        if (accO.is_valid_element(e)) accO[e] = 0.0f;
    const float LOG2E = 1.4426950408889634f;
    int trow0 = (int)ty0;
    int trow1 = min((int)th - 1, (int)ty0 + (int)qh - 1);
    int tcol0 = (int)tx0;
    int tcol1 = min((int)tw - 1, (int)tx0 + (int)qw - 1);
    // TC destination -> [q][k] swizzled sS write coordinates (constant per thread).
    const ushort sg_w = (ushort)(tid >> 5), lane_w = (ushort)(tid & 31u);
    const uint w_k0 = ((lane_w & 1u) << 2) | (lane_w & 8u) | ((sg_w & 1u) << 4);
    const uint w_q0 = ((lane_w >> 1) & 3u) + (((lane_w >> 4) & 1u) << 2) + ((sg_w >> 1) << 4);
    const uint w_swz = (w_q0 & 7u) * 8u;
    const uint rswz = (r & 7u) * 8u;
    for (uint p = 0; p < a.nplanes; p++) {
        if (!((a.active_mask >> p) & 1u)) continue;
        int h0 = (int)a.win0[p] / 2, h1 = (int)a.win1[p] / 2;
        int y0 = max(0, trow0 - h0), y1 = min((int)th - 1, trow1 + h0 - 1);
        int x0 = max(0, tcol0 - h1);
        int x1 = min((int)tw - 1, tcol1 + h1 - 1);
        for (int ky = y0; ky <= y1; ky++) {
          const int dy = ky - qy;
          const bool yok = (dy >= -h0 && dy < h0);
          for (int xst = x0; xst <= x1; xst += 64) {
            uint start = p * n + (uint)ky * tw + (uint)xst;
            auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(kbase + (size_t)start * 64, dextents<int32_t, 2>(64, 64));
            auto ks = kt.slice(0, 0);
            auto accS = mmQK.get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            mmQK.run(qs, ks, accS);
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 8; g++) {
                uint qq = w_q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
                uint kk = w_k0 + ((g >> 1) & 1u) * 32u;
                half4 v;
                v.x = (half)(accS[4 * g + 0] * 0.125f);
                v.y = (half)(accS[4 * g + 1] * 0.125f);
                v.z = (half)(accS[4 * g + 2] * 0.125f);
                v.w = (half)(accS[4 * g + 3] * 0.125f);
                *(threadgroup half4 *)(sS + (size_t)qq * 64 + (kk ^ w_swz)) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int jcol0 = xst + (int)c0;
            float sc[32];
            float lmax = -1e30f;
            {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
                    uint chunk = (c0 >> 3) + j;
                    uint off = rswz ^ (chunk * 8u);
                    half4 a = *(threadgroup half4 *)(sS + (size_t)r * 64 + off);
                    half4 b = *(threadgroup half4 *)(sS + (size_t)r * 64 + off + 4);
                    sc[8 * j + 0] = (float)a.x; sc[8 * j + 1] = (float)a.y;
                    sc[8 * j + 2] = (float)a.z; sc[8 * j + 3] = (float)a.w;
                    sc[8 * j + 4] = (float)b.x; sc[8 * j + 5] = (float)b.y;
                    sc[8 * j + 6] = (float)b.z; sc[8 * j + 7] = (float)b.w;
                }
                int dx0 = jcol0 - qx;
                int ilo = max(0, -h1 - dx0);
                int ihi = min(32, min(h1 - dx0, (int)tw - jcol0));
                #pragma clang loop unroll(full)
                for (int i = 0; i < 32; i++) {
                    float val = (yok && i >= ilo && i < ihi) ? sc[i] : -1e30f;
                    sc[i] = val;
                    lmax = max(lmax, val);
                }
            }
            lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
            float oldm = m;
            float newm = max(oldm, lmax);
            bool has = newm > -1e29f;
            float alpha = has ? exp2((oldm - newm) * LOG2E) : 1.0f;
            float newoff = has ? newm : 1e30f;
            m = newm;
            // Every thread has its scores in registers: sS can now hold alpha/L.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; i++) {
                float w0 = exp2((sc[2 * i] - newoff) * LOG2E);
                float w1 = exp2((sc[2 * i + 1] - newoff) * LOG2E);
                sum += w0 + w1;
                half2 pw; pw.x = (half)w0; pw.y = (half)w1;
                *(threadgroup half2 *)(P + (size_t)r * 64 + c0 + 2 * i) = pw;
            }
            sum += simd_shuffle_xor(sum, 1u);
            l = l * alpha + sum;
            if (hpart == 0) {
                sAlpha[r] = alpha;
                sL[r] = l;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < accO.get_capacity(); e++) {
                auto c = rvs_tc_coord(tid, e);
                accO[e] *= sAlpha[c.q];
            }
            // V token-major [64 keys][64 dims] at the same 64-token window as K; right operand
            // is not transposed (dPV has transpose_right=false).
            auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(vbase + (size_t)start * 64, dextents<int32_t, 2>(64, 64));
            auto vs = vt.slice(0, 0);
            mmPV.run(ps, vs, accO);
            // All reads of P/sS must finish before the next block overwrites them.
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO.get_capacity(); e++) {
        auto c = rvs_tc_coord(tid, e);
        uint ly = c.q / qw, lx = c.q % qw;
        uint gy = ty0 + ly, gx = tx0 + lx;
        if (gy >= th || gx >= tw) continue;
        uint token = gy * tw + gx;
        float lr = sL[c.q];
        float val = lr > 0.0f ? accO[e] / lr : 0.0f;
        out[(size_t)token * a.out_stride + head * 64 + c.k] = (half)val;
    }
}

// V2 decoder attention: 8x8 query tiles with two GQA heads packed into M=128.
// Condition planes (0,1, 48x48 window) use 64-key blocks; frame planes (2,3, 24x24
// window) use 32-key blocks (bbox span <= 31), halving their QK/PV work.
kernel void rvs_dec_tc128_attn_v2_f16(device half *q [[buffer(0)]],
                                      device half *k [[buffer(1)]],
                                      device half *v [[buffer(2)]],
                                      device half *out [[buffer(3)]],
                                      device half *scratchP [[buffer(4)]],
                                      device float *meta [[buffer(5)]],
                                      constant rvs_dec_tc128_args &a [[buffer(6)]],
                                      uint3 gid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sS[64 * 128];
    threadgroup half sP[64 * 128];
    threadgroup float *sAlpha = (threadgroup float *)sS;
    threadgroup float *sL = sAlpha + 128;
    uint n = a.n, tw = a.tw, th = a.th;
    uint tile = gid.x, pair = gid.y;
    uint head0 = pair * 2u;
    uint g = pair >> 1;
    uint ty0 = (tile / a.ntx) * 8u;
    uint tx0 = (tile % a.ntx) * 8u;
    threadgroup half *P = sP;
    device half *qptr = q + ((size_t)pair * a.qtiles + tile) * 128 * 64;
    device half *kbase = k + (size_t)g * a.k_group_stride;
    device half *vbase = v + (size_t)g * a.v_group_stride;
    uint r = tid >> 1, hpart = tid & 1u;
    int qy, qx;
    {
        uint rr = r & 63u;
        uint ly = rr >> 3, lx = rr & 7u;
        uint gy = ty0 + ly, gx = tx0 + lx;
        if (gy < th && gx < tw) { qy = (int)gy; qx = (int)gx; }
        else { qy = -1000000; qx = -1000000; }
    }
    float m = -1e30f, l = 0.0f;
    auto qt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(qptr, dextents<int32_t, 2>(64, 128));
    constexpr auto dQK64 = matmul2d_descriptor(128, 64, 64, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    constexpr auto dQK32 = matmul2d_descriptor(128, 32, 64, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    constexpr auto dPV64 = matmul2d_descriptor(128, 64, 64, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dPV32 = matmul2d_descriptor(128, 64, 32, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK64, execution_simdgroups<8>> mmQK64;
    matmul2d<dQK32, execution_simdgroups<8>> mmQK32;
    matmul2d<dPV64, execution_simdgroups<8>> mmPV64;
    matmul2d<dPV32, execution_simdgroups<8>> mmPV32;
    auto qs = qt.slice(0, 0);
    auto pt64 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(64, 128));
    auto pt32 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(32, 128));
    auto ps64 = pt64.slice(0, 0);
    auto ps32 = pt32.slice(0, 0);
    auto vinit = tensor<device half, dextents<int32_t, 2>, tensor_inline>(vbase, dextents<int32_t, 2>(64, 64));
    auto vs_init = vinit.slice(0, 0);
    auto accO = mmPV64.get_destination_cooperative_tensor<decltype(ps64), decltype(vs_init), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO.get_capacity(); e++)
        if (accO.is_valid_element(e)) accO[e] = 0.0f;
    const float LOG2E = 1.4426950408889634f;
    int trow0 = (int)ty0;
    int trow1 = min((int)th - 1, (int)ty0 + 7);
    int tcol0 = (int)tx0;
    int tcol1 = min((int)tw - 1, (int)tx0 + 7);
    const ushort sg_w = (ushort)(tid >> 5), lane_w = (ushort)(tid & 31u);
    const uint w_k0 = ((lane_w & 1u) << 2) | (lane_w & 8u) | ((sg_w & 1u) << 4);
    const uint w_q0 = ((lane_w >> 1) & 3u) + (((lane_w >> 4) & 1u) << 2) + ((sg_w >> 1) << 4);
    const uint w_swz = (w_q0 & 7u) * 8u;
    const uint rswz = (r & 7u) * 8u;
    const uint rswz32 = (r & 3u);
    for (uint p = 0; p < a.nplanes; p++) {
        if (!((a.active_mask >> p) & 1u)) continue;
        int h0 = (int)a.win0[p] / 2, h1 = (int)a.win1[p] / 2;
        int y0 = max(0, trow0 - h0), y1 = min((int)th - 1, trow1 + h0 - 1);
        int x0 = max(0, tcol0 - h1);
        int x1 = min((int)tw - 1, tcol1 + h1 - 1);
        if (p < 2) {
            for (int ky = y0; ky <= y1; ky++) {
                const int dy = ky - qy;
                const bool yok = (dy >= -h0 && dy < h0);
                for (int xst = x0; xst <= x1; xst += 64) {
                    uint start = p * n + (uint)ky * tw + (uint)xst;
                    auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        kbase + (size_t)start * 64, dextents<int32_t, 2>(64, 64));
                    auto ks = kt.slice(0, 0);
                    auto accS = mmQK64.get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
                    mmQK64.run(qs, ks, accS);
                    #pragma clang loop unroll(full)
                    for (uint gg = 0; gg < 8; gg++) {
                        uint qq = w_q0 + (gg & 1u) * 8u + ((gg >> 2) & 1u) * 64u;
                        uint kk = w_k0 + ((gg >> 1) & 1u) * 32u;
                        half4 v4;
                        v4.x = (half)(accS[4 * gg + 0] * 0.125f);
                        v4.y = (half)(accS[4 * gg + 1] * 0.125f);
                        v4.z = (half)(accS[4 * gg + 2] * 0.125f);
                        v4.w = (half)(accS[4 * gg + 3] * 0.125f);
                        *(threadgroup half4 *)(sS + (size_t)qq * 64 + (kk ^ w_swz)) = v4;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    int jcol0 = xst + (int)(hpart * 32u);
                    float sc[32];
                    float lmax = -1e30f;
                    {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; j++) {
                            uint chunk = (hpart * 4u) + j;
                            uint off = rswz ^ (chunk * 8u);
                            half4 aa = *(threadgroup half4 *)(sS + (size_t)r * 64 + off);
                            half4 bb = *(threadgroup half4 *)(sS + (size_t)r * 64 + off + 4);
                            sc[8 * j + 0] = (float)aa.x; sc[8 * j + 1] = (float)aa.y;
                            sc[8 * j + 2] = (float)aa.z; sc[8 * j + 3] = (float)aa.w;
                            sc[8 * j + 4] = (float)bb.x; sc[8 * j + 5] = (float)bb.y;
                            sc[8 * j + 6] = (float)bb.z; sc[8 * j + 7] = (float)bb.w;
                        }
                        int dx0 = jcol0 - qx;
                        int ilo = max(0, -h1 - dx0);
                        int ihi = min(32, min(h1 - dx0, (int)tw - jcol0));
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 32; i++) {
                            float val = (yok && i >= ilo && i < ihi) ? sc[i] : -1e30f;
                            sc[i] = val;
                            lmax = max(lmax, val);
                        }
                    }
                    lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
                    float oldm = m;
                    float newm = max(oldm, lmax);
                    bool has = newm > -1e29f;
                    float alpha = has ? exp2((oldm - newm) * LOG2E) : 1.0f;
                    float newoff = has ? newm : 1e30f;
                    m = newm;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum = 0.0f;
                    uint c0 = hpart * 32u;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 16; i++) {
                        float w0 = exp2((sc[2 * i] - newoff) * LOG2E);
                        float w1 = exp2((sc[2 * i + 1] - newoff) * LOG2E);
                        sum += w0 + w1;
                        half2 pw; pw.x = (half)w0; pw.y = (half)w1;
                        *(threadgroup half2 *)(P + (size_t)r * 64 + c0 + 2 * i) = pw;
                    }
                    sum += simd_shuffle_xor(sum, 1u);
                    l = l * alpha + sum;
                    if (hpart == 0) { sAlpha[r] = alpha; sL[r] = l; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (ushort e = 0; e < accO.get_capacity(); e++) {
                        auto c = rvs_tc_coord(tid, e);
                        accO[e] *= sAlpha[c.q];
                    }
                    auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        vbase + (size_t)start * 64, dextents<int32_t, 2>(64, 64));
                    auto vs = vt.slice(0, 0);
                    mmPV64.run(ps64, vs, accO);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            for (int ky = y0; ky <= y1; ky++) {
                const int dy = ky - qy;
                const bool yok = (dy >= -h0 && dy < h0);
                for (int xst = x0; xst <= x1; xst += 32) {
                    uint start = p * n + (uint)ky * tw + (uint)xst;
                    auto kt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        kbase + (size_t)start * 64, dextents<int32_t, 2>(64, 32));
                    auto ks = kt.slice(0, 0);
                    auto accS = mmQK32.get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
                    mmQK32.run(qs, ks, accS);
                    // Closed-form mapping for the 128x32 destination (verified against
                    // get_multidimensional_index): only sg in {0,1,4,5} hold elements,
                    // each 8 x half4 at rows q0 + {0,8,32,40,64,72,96,104}, cols k0..k0+3.
                    if (((sg_w >> 1) & 1u) == 0u) {
                        uint k0_32 = ((lane_w & 1u) << 2) | (lane_w & 8u) | ((sg_w & 1u) << 4);
                        uint q0_32 = ((lane_w >> 1) & 3u) + ((lane_w & 16u) >> 2) + ((sg_w >> 1) << 3);
                        uint chunk = k0_32 >> 3, kin = k0_32 & 4u;
                        #pragma clang loop unroll(full)
                        for (uint gg = 0; gg < 8; gg++) {
                            uint qq = q0_32 + (gg & 1u) * 8u + ((gg >> 1) & 1u) * 32u + ((gg >> 2) & 1u) * 64u;
                            half4 v4;
                            v4.x = (half)(accS[4 * gg + 0] * 0.125f);
                            v4.y = (half)(accS[4 * gg + 1] * 0.125f);
                            v4.z = (half)(accS[4 * gg + 2] * 0.125f);
                            v4.w = (half)(accS[4 * gg + 3] * 0.125f);
                            *(threadgroup half4 *)(sS + qq * 32u + ((chunk ^ (qq & 3u)) * 8u) + kin) = v4;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c0 = hpart * 16u;
                    int jcol0 = xst + (int)c0;
                    float sc[32];
                    float lmax = -1e30f;
                    {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 2; j++) {
                            uint chunk = (c0 >> 3) + j;
                            uint off = (uint)r * 32u + ((chunk ^ rswz32) * 8u);
                            half4 aa = *(threadgroup half4 *)(sS + off);
                            half4 bb = *(threadgroup half4 *)(sS + off + 4);
                            sc[8 * j + 0] = (float)aa.x; sc[8 * j + 1] = (float)aa.y;
                            sc[8 * j + 2] = (float)aa.z; sc[8 * j + 3] = (float)aa.w;
                            sc[8 * j + 4] = (float)bb.x; sc[8 * j + 5] = (float)bb.y;
                            sc[8 * j + 6] = (float)bb.z; sc[8 * j + 7] = (float)bb.w;
                        }
                        int dx0 = jcol0 - qx;
                        int ilo = max(0, -h1 - dx0);
                        int ihi = min(16, min(h1 - dx0, (int)tw - jcol0));
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 16; i++) {
                            float val = (yok && i >= ilo && i < ihi) ? sc[i] : -1e30f;
                            sc[i] = val;
                            lmax = max(lmax, val);
                        }
                    }
                    lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
                    float oldm = m;
                    float newm = max(oldm, lmax);
                    bool has = newm > -1e29f;
                    float alpha = has ? exp2((oldm - newm) * LOG2E) : 1.0f;
                    float newoff = has ? newm : 1e30f;
                    m = newm;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; i++) {
                        float w0 = exp2((sc[2 * i] - newoff) * LOG2E);
                        float w1 = exp2((sc[2 * i + 1] - newoff) * LOG2E);
                        sum += w0 + w1;
                        half2 pw; pw.x = (half)w0; pw.y = (half)w1;
                        *(threadgroup half2 *)(P + (size_t)r * 32 + c0 + 2 * i) = pw;
                    }
                    sum += simd_shuffle_xor(sum, 1u);
                    l = l * alpha + sum;
                    if (hpart == 0) { sAlpha[r] = alpha; sL[r] = l; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (ushort e = 0; e < accO.get_capacity(); e++) {
                        auto c = rvs_tc_coord(tid, e);
                        accO[e] *= sAlpha[c.q];
                    }
                    auto vt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        vbase + (size_t)start * 64, dextents<int32_t, 2>(64, 32));
                    auto vs = vt.slice(0, 0);
                    mmPV32.run(ps32, vs, accO);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO.get_capacity(); e++) {
        auto c = rvs_tc_coord(tid, e);
        uint qq = c.q;
        uint head = head0 + (qq >= 64u ? 1u : 0u);
        uint rr = qq & 63u;
        uint ly = rr >> 3, lx = rr & 7u;
        uint gy = ty0 + ly, gx = tx0 + lx;
        if (gy >= th || gx >= tw) continue;
        uint token = gy * tw + gx;
        float lr = sL[qq];
        float val = lr > 0.0f ? accO[e] / lr : 0.0f;
        out[(size_t)token * a.out_stride + head * 64 + c.k] = (half)val;
    }
}

kernel void rvs_dec_tok_to_g_f16(device half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                                 constant rvs_dec_tok_to_g_args &a [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)2 * a.n * 64;
    if (gid >= total) return;
    uint d = gid & 63, tok = (uint)((gid >> 6) % a.n), g = (uint)(gid / ((size_t)64 * a.n));
    dst[((size_t)g * a.nkc + tok) * 64 + d] = src[(size_t)tok * 128 + g * 64 + d];
}

kernel void rvs_dec_v_planes_f16(device half *cv [[buffer(0)]], device half *prev [[buffer(1)]],
                                 device half *va [[buffer(2)]],
                                 constant rvs_dec_vplanes_args &a [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)2 * a.n * 64;
    if (gid >= total) return;
    uint d = gid & 63, tok = (uint)((gid >> 6) % a.n), g = (uint)(gid / ((size_t)64 * a.n));
    va[((size_t)g * a.nkp + 3 * a.n + tok) * 64 + d] = cv[(size_t)tok * 128 + g * 64 + d];
    if (a.has_prev)
        va[((size_t)g * a.nkp + 2 * a.n + tok) * 64 + d] = prev[(size_t)tok * 128 + g * 64 + d];
}

// compact [24][128][nk_max] -> [24][128][nk_eff]
struct rvs_compact_vt_args { uint32_t nk_eff, nk_max; };
kernel void rvs_compact_vt_bf16(device bfloat *src [[buffer(0)]], device bfloat *dst [[buffer(1)]],
                                constant rvs_compact_vt_args &a [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)24 * 128 * a.nk_eff;
    if (gid >= total) return;
    uint col = (uint)(gid % a.nk_eff);
    size_t r = gid / a.nk_eff;
    dst[(size_t)r * a.nk_eff + col] = src[(size_t)r * a.nk_max + col];
}

// Generator local-window self attention: 2D 8x16 query tiles, 64-token K blocks,
// full 128-dim QK and two 64-dim PV accumulators. Online softmax stays in shared memory.
kernel void rvs_gen_tc128_attn_bf16(device bfloat *q [[buffer(0)]],
                                    device bfloat *k [[buffer(1)]],
                                    device bfloat *v [[buffer(2)]],
                                    device bfloat *out [[buffer(3)]],
                                    constant rvs_gen_tc128_args &a [[buffer(4)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    // Scores live in sS ([q][k], XOR-swizzled) so both the TC store and the softmax
    // load are vectorized; P has its own 16 KiB buffer in [q][k] order for mmPV.
    // sAlpha/sL reuse the sS region once all threads have loaded their scores.
    threadgroup bfloat sS[64 * 128];
    threadgroup bfloat sP[64 * 128];
    threadgroup float *sAlpha = (threadgroup float *)sS;
    threadgroup float *sL = sAlpha + 128;
    threadgroup bfloat *P = sP;
    const uint tile = gid.x, head = gid.y;
    const uint qh = a.qh, qw = a.qw;
    const uint ty0 = (tile / a.ntx) * qh;
    const uint tx0 = (tile % a.ntx) * qw;
    const uint kstride = a.nkpad;
    device bfloat *qptr = q + ((size_t)head * a.qtiles + tile) * 128 * 128;
    device bfloat *kbase = k + (size_t)head * kstride * 128;
    device bfloat *vbase = v + (size_t)head * kstride * 128;
    const uint r = tid >> 1, hpart = tid & 1u, c0 = hpart * 32;
    int qy, qx;
    {
        uint ly = r / qw, lx = r % qw;
        uint gy = ty0 + ly, gx = tx0 + lx;
        if (gy < a.th && gx < a.tw) { qy = (int)gy; qx = (int)gx; }
        else { qy = -1000000; qx = -1000000; }
    }
    float m = -1e30f, l = 0.0f;
    auto qt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qptr, dextents<int32_t, 2>(128, 128));
    auto pt = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(P, dextents<int32_t, 2>(64, 128));
    constexpr auto dQK = matmul2d_descriptor(128, 64, 128, false, true, false,
                                             matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(128, 64, 64, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<8>> mmQK;
    matmul2d<dPV, execution_simdgroups<8>> mmPV;
    auto qs = qt.slice(0, 0);
    auto ps = pt.slice(0, 0);
    auto vt0_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vbase, dextents<int32_t, 2>(64, 64));
    auto vt1_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vbase + (size_t)kstride * 64, dextents<int32_t, 2>(64, 64));
    auto vs0_init = vt0_init.slice(0, 0);
    auto vs1_init = vt1_init.slice(0, 0);
    auto accO0 = mmPV.get_destination_cooperative_tensor<decltype(ps), decltype(vs0_init), float>();
    auto accO1 = mmPV.get_destination_cooperative_tensor<decltype(ps), decltype(vs1_init), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO0.get_capacity(); e++) {
        if (accO0.is_valid_element(e)) { accO0[e] = 0.0f; accO1[e] = 0.0f; }
    }
    const float LOG2E = 1.4426950408889634f;
    const int hh = (int)a.win_h / 2, hw = (int)a.win_w / 2;
    const int max_top = max(0, (int)a.th - (int)a.win_h);
    const int max_left = max(0, (int)a.tw - (int)a.win_w);
    const int trow0 = (int)ty0;
    const int trow1 = min((int)a.th - 1, (int)ty0 + (int)qh - 1);
    const int tcol0 = (int)tx0;
    const int tcol1 = min((int)a.tw - 1, (int)tx0 + (int)qw - 1);
    const int top_min = min(max(0, trow0 - hh), max_top);
    const int top_max = min(max(0, trow1 - hh), max_top);
    const int left_min = min(max(0, tcol0 - hw), max_left);
    const int left_max = min(max(0, tcol1 - hw), max_left);
    const int y0 = top_min;
    const int y1 = min((int)a.th - 1, top_max + (int)a.win_h - 1);
    const int x0 = left_min;
    (void)left_max;
    // Per-thread geometry / mask bounds (constant across all blocks).
    const ushort sg_w = (ushort)(tid >> 5), lane_w = (ushort)(tid & 31u);
    const uint w_k0 = ((lane_w & 1u) << 2) | (lane_w & 8u) | ((sg_w & 1u) << 4);
    const uint w_q0 = ((lane_w >> 1) & 3u) + (((lane_w >> 4) & 1u) << 2) + ((sg_w >> 1) << 4);
    const uint w_swz = (w_q0 & 7u) * 8u;
    const uint rswz = (r & 7u) * 8u;
    const int jcol0 = x0 + (int)c0;
    const int qtop = min(max(0, qy - hh), max_top);
    const int qleft = min(max(0, qx - hw), max_left);
    const bool qvalid = qy > -100000;
    const int ilo = max(0, qleft - jcol0);
    const int ihi = min(32, qleft + (int)a.win_w - jcol0);
    for (uint slot = 0; slot < a.valid; slot++) {
        for (int ky = y0; ky <= y1; ky++) {
            size_t token = (size_t)slot * a.n + (size_t)ky * a.tw + (uint)x0;
            auto kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                kbase + token * 128, dextents<int32_t, 2>(128, 64));
            auto ks = kt.slice(0, 0);
            auto accS = mmQK.get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
            mmQK.run(qs, ks, accS);
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 8; g++) {
                uint qq = w_q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
                uint kk = w_k0 + ((g >> 1) & 1u) * 32u;
                bfloat4 v;
                v.x = (bfloat)(accS[4 * g + 0] * a.scale);
                v.y = (bfloat)(accS[4 * g + 1] * a.scale);
                v.z = (bfloat)(accS[4 * g + 2] * a.scale);
                v.w = (bfloat)(accS[4 * g + 3] * a.scale);
                *(threadgroup bfloat4 *)(sS + (size_t)qq * 64 + (kk ^ w_swz)) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc[32];
            float lmax = -1e30f;
            {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
                    uint chunk = (c0 >> 3) + j;
                    uint off = rswz ^ (chunk * 8u);
                    bfloat4 a = *(threadgroup bfloat4 *)(sS + (size_t)r * 64 + off);
                    bfloat4 b = *(threadgroup bfloat4 *)(sS + (size_t)r * 64 + off + 4);
                    sc[8 * j + 0] = (float)a.x; sc[8 * j + 1] = (float)a.y;
                    sc[8 * j + 2] = (float)a.z; sc[8 * j + 3] = (float)a.w;
                    sc[8 * j + 4] = (float)b.x; sc[8 * j + 5] = (float)b.y;
                    sc[8 * j + 6] = (float)b.z; sc[8 * j + 7] = (float)b.w;
                }
                const bool yok = qvalid && ky >= qtop && ky < qtop + (int)a.win_h;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 32; i++) {
                    float val = (yok && i >= ilo && i < ihi) ? sc[i] : -1e30f;
                    sc[i] = val;
                    lmax = max(lmax, val);
                }
            }
            lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
            const float oldm = m;
            const float newm = max(oldm, lmax);
            const bool has = newm > -1e29f;
            const float alpha = has ? exp2((oldm - newm) * LOG2E) : 1.0f;
            const float newoff = has ? newm : 1e30f;
            m = newm;
            // Every thread has its scores in registers: sS can now hold alpha/L.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; i++) {
                float w0 = exp2((sc[2 * i] - newoff) * LOG2E);
                float w1 = exp2((sc[2 * i + 1] - newoff) * LOG2E);
                sum += w0 + w1;
                bfloat2 pw; pw.x = (bfloat)w0; pw.y = (bfloat)w1;
                *(threadgroup bfloat2 *)(P + (size_t)r * 64 + c0 + 2 * i) = pw;
            }
            sum += simd_shuffle_xor(sum, 1u);
            l = l * alpha + sum;
            if (hpart == 0) { sAlpha[r] = alpha; sL[r] = l; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < accO0.get_capacity(); e++) {
                auto c = rvs_tc_coord(tid, e);
                accO0[e] *= sAlpha[c.q];
                accO1[e] *= sAlpha[c.q];
            }
            auto vt0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                vbase + token * 64, dextents<int32_t, 2>(64, 64));
            auto vt1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                vbase + (size_t)kstride * 64 + token * 64, dextents<int32_t, 2>(64, 64));
            auto vs0 = vt0.slice(0, 0);
            auto vs1 = vt1.slice(0, 0);
            mmPV.run(ps, vs0, accO0);
            mmPV.run(ps, vs1, accO1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO0.get_capacity(); e++) {
        auto c = rvs_tc_coord(tid, e);
        uint ly = c.q / qw, lx = c.q % qw;
        uint gy = ty0 + ly, gx = tx0 + lx;
        if (gy >= a.th || gx >= a.tw) continue;
        uint tok = gy * a.tw + gx;
        float lr = sL[c.q];
        float inv = lr > 0.0f ? 1.0f / lr : 0.0f;
        out[(size_t)tok * 3072 + head * 128 + c.k] = (bfloat)(accO0[e] * inv);
        out[(size_t)tok * 3072 + head * 128 + 64 + c.k] = (bfloat)(accO1[e] * inv);
    }
}

// int8 K-ring compression: per-token symmetric quantization on write.
kernel void rvs_quant_k_ring_i8(device const bfloat *x [[buffer(0)]],
                                device int8_t *q [[buffer(1)]],
                                device float *scales [[buffer(2)]],
                                constant rvs_kq_args &a [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    device const bfloat *xr = x + (size_t)row * 3072;
    float amax = 0.0f;
    for (uint c = tid; c < 3072; c += 256) amax = max(amax, fabs((float)xr[c]));
    sh[tid] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s0 = 128; s0 > 0; s0 >>= 1) {
        if (tid < s0) sh[tid] = max(sh[tid], sh[tid + s0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = sh[0] / 127.0f;
    if (scale <= 0.0f) scale = 1.0f / 127.0f;
    uint gtok = (size_t)a.slot * a.n + row;
    if (tid == 0) scales[gtok] = scale;
    device int8_t *qr = q + (size_t)gtok * 3072;
    float inv = 1.0f / scale;
    for (uint c = tid; c < 3072; c += 256) {
        int v = (int)rint((float)xr[c] * inv);
        qr[c] = (int8_t)clamp(v, -127, 127);
    }
}

// RoPE directly from int8 K-ring (dequant on load).
// int8 V-ring: per (token, head) symmetric quantization on write.
kernel void rvs_gen_v_to_tok_i8(device bfloat *v [[buffer(0)]],
                                device int8_t *dst [[buffer(1)]],
                                device float *scales [[buffer(2)]],
                                constant rvs_vring_args &a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint d [[thread_index_in_threadgroup]]) {
    threadgroup float sh[128];
    uint tok = gid.x, head = gid.y;
    if (tok >= a.n || d >= 128) return;
    size_t si = (size_t)tok * 3072 + head * 128 + d;
    float val = (float)v[si];
    sh[d] = fabs(val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s0 = 64; s0 > 0; s0 >>= 1) {
        if (d < s0) sh[d] = max(sh[d], sh[d + s0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float amax = sh[0];
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = 1.0f / scale;
    size_t key = (size_t)a.slot * a.n + tok;
    if (d == 0) scales[(size_t)head * a.nkpad + key] = scale;
    size_t di = ((size_t)head * 2 + (d >> 6)) * a.nkpad * 64 + key * 64 + (d & 63);
    int iv = (int)rint(val * inv);
    dst[di] = (int8_t)clamp(iv, -127, 127);
}

// Dequantize the whole int8 V ring into the bf16 scratch layout expected by the TC kernel.
kernel void rvs_gen_v_dequant_i8(device const int8_t *src [[buffer(0)]],
                                 device const float *scales [[buffer(1)]],
                                 device bfloat *dst [[buffer(2)]],
                                 constant uint32_t &nkpad [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    size_t total = (size_t)24 * 2 * nkpad * 64;
    if (gid >= total) return;
    uint d = (uint)(gid & 63);
    size_t hk = gid >> 6;                 // (head*2 + half) * nkpad + key
    uint key = (uint)(hk % nkpad);
    uint hh = (uint)(hk / nkpad);
    uint head = hh >> 1;
    float sc = scales[(size_t)head * nkpad + key];
    dst[gid] = (bfloat)((float)src[gid] * sc);
}

kernel void rvs_gen_rope_k_i8(device const int8_t *x [[buffer(0)]],
                              device const float *scales [[buffer(1)]],
                              device const float *inv [[buffer(2)]],
                              device bfloat *out [[buffer(3)]],
                              constant rvs_rope_k_args &a [[buffer(4)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint p [[thread_index_in_threadgroup]]) {
    uint tok_global = gid.x, head = gid.y;
    if (tok_global >= 4 * a.n) return;
    uint slot = tok_global / a.n, tok = tok_global % a.n;
    int t = a.t[slot];
    uint y = tok / a.pw, xc = tok % a.pw;
    int pos = p < 22 ? t : (p < 43 ? (int)y : (int)xc);
    float ang = (float)pos * inv[p];
    float c = cos(ang), s = sin(ang);
    float sc = scales[tok_global];
    size_t si = (size_t)tok_global * 3072 + head * 128 + 2 * p;
    size_t di = ((size_t)head * a.nkpad + tok_global) * 128 + 2 * p;
    float e = (float)x[si] * sc, o = (float)x[si + 1] * sc;
    out[di] = (bfloat)(e * c - o * s);
    out[di + 1] = (bfloat)(e * s + o * c);
}

// ============================================================ fused generator cross-attention
// One threadgroup = one head x 128 queries x 512 text keys. Replaces the
// QK -> softmax -> PV triple (3 dispatches per 256-query chunk) with a single TC
// pass; scores and P never leave threadgroup memory.

// Pack V token-major into two dim halves: [head][2][nk][64], the operand layout the
// self-attention TC path already uses (transpose_right is not available for a
// strided row, so the halves are stored tightly packed).
kernel void rvs_gen_v_pack_halves_bf16(device const bfloat *v [[buffer(0)]],
                                       device bfloat *dst [[buffer(1)]],
                                       constant rvs_vpack_args &a [[buffer(2)]],
                                       uint tid [[thread_position_in_grid]]) {
    uint total = a.n * 3072u;
    if (tid < total) {
        size_t i = tid;
        uint tok = (uint)(i / 3072);
        uint rem = (uint)(i - (size_t)tok * 3072);
        uint head = rem >> 7, d = rem & 127u;
        dst[(((size_t)head * 2 + (d >> 6)) * a.nk + tok) * 64 + (d & 63u)] = v[i];
    }
}

kernel void rvs_gen_cross_attn_bf16(device bfloat *q [[buffer(0)]],
                                    device bfloat *k [[buffer(1)]],
                                    device bfloat *v [[buffer(2)]],
                                    device bfloat *out [[buffer(3)]],
                                    constant rvs_gen_cross_args &a [[buffer(4)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat sS[64 * 128];
    threadgroup bfloat sP[64 * 128];
    threadgroup float *sAlpha = (threadgroup float *)sS;
    threadgroup float *sL = sAlpha + 128;
    const uint tile = gid.x, head = gid.y;
    const uint qrow0 = tile * 128;
    // q for cross-attention is the linear [head][np][128] layout from rvs_tokens_to_heads_bf16.
    device bfloat *qptr = q + ((size_t)head * a.np + qrow0) * 128;
    device bfloat *kbase = k + (size_t)head * a.nk * 128;
    device bfloat *vbase = v + (size_t)head * 2 * a.nk * 64;
    const uint r = tid >> 1, hpart = tid & 1u, c0 = hpart * 32;
    float m = -1e30f, l = 0.0f;
    auto qt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(qptr, dextents<int32_t, 2>(128, 128));
    auto pt = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(sP, dextents<int32_t, 2>(64, 128));
    constexpr auto dQK = matmul2d_descriptor(128, 64, 128, false, true, false,
                                             matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(128, 64, 64, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<8>> mmQK;
    matmul2d<dPV, execution_simdgroups<8>> mmPV;
    auto qs = qt.slice(0, 0);
    auto ps = pt.slice(0, 0);
    auto vt0_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vbase, dextents<int32_t, 2>(64, 64));
    auto vt1_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(vbase + (size_t)a.nk * 64,
                                                                               dextents<int32_t, 2>(64, 64));
    auto vs0_init = vt0_init.slice(0, 0);
    auto vs1_init = vt1_init.slice(0, 0);
    auto accO0 = mmPV.get_destination_cooperative_tensor<decltype(ps), decltype(vs0_init), float>();
    auto accO1 = mmPV.get_destination_cooperative_tensor<decltype(ps), decltype(vs1_init), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO0.get_capacity(); e++) {
        if (accO0.is_valid_element(e)) { accO0[e] = 0.0f; accO1[e] = 0.0f; }
    }
    const float LOG2E = 1.4426950408889634f;
    const ushort sg_w = (ushort)(tid >> 5), lane_w = (ushort)(tid & 31u);
    const uint w_k0 = ((lane_w & 1u) << 2) | (lane_w & 8u) | ((sg_w & 1u) << 4);
    const uint w_q0 = ((lane_w >> 1) & 3u) + (((lane_w >> 4) & 1u) << 2) + ((sg_w >> 1) << 4);
    const uint w_swz = (w_q0 & 7u) * 8u;
    const uint rswz = (r & 7u) * 8u;
    const uint nblocks = a.nk / 64;
    for (uint blk = 0; blk < nblocks; blk++) {
        const uint kb = blk * 64;
        auto kt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            kbase + (size_t)kb * 128, dextents<int32_t, 2>(128, 64));
        auto ks = kt.slice(0, 0);
        auto accS = mmQK.get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        mmQK.run(qs, ks, accS);
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 8; g++) {
            uint qq = w_q0 + (g & 1u) * 8u + ((g >> 2) & 1u) * 64u;
            uint kk = w_k0 + ((g >> 1) & 1u) * 32u;
            bfloat4 vv;
            vv.x = (bfloat)(accS[4 * g + 0] * a.scale);
            vv.y = (bfloat)(accS[4 * g + 1] * a.scale);
            vv.z = (bfloat)(accS[4 * g + 2] * a.scale);
            vv.w = (bfloat)(accS[4 * g + 3] * a.scale);
            *(threadgroup bfloat4 *)(sS + (size_t)qq * 64 + (kk ^ w_swz)) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[32];
        float lmax = -1e30f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            uint chunk = (c0 >> 3) + j;
            uint off = rswz ^ (chunk * 8u);
            bfloat4 xa = *(threadgroup bfloat4 *)(sS + (size_t)r * 64 + off);
            bfloat4 ya = *(threadgroup bfloat4 *)(sS + (size_t)r * 64 + off + 4);
            sc[8 * j + 0] = (float)xa.x; sc[8 * j + 1] = (float)xa.y;
            sc[8 * j + 2] = (float)xa.z; sc[8 * j + 3] = (float)xa.w;
            sc[8 * j + 4] = (float)ya.x; sc[8 * j + 5] = (float)ya.y;
            sc[8 * j + 6] = (float)ya.z; sc[8 * j + 7] = (float)ya.w;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) lmax = max(lmax, sc[i]);
        lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
        const float oldm = m;
        const float newm = max(oldm, lmax);
        const bool has = newm > -1e29f;
        const float alpha = has ? exp2((oldm - newm) * LOG2E) : 1.0f;
        const float newoff = has ? newm : 1e30f;
        m = newm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i++) {
            float w0 = exp2((sc[2 * i] - newoff) * LOG2E);
            float w1 = exp2((sc[2 * i + 1] - newoff) * LOG2E);
            sum += w0 + w1;
            bfloat2 pw; pw.x = (bfloat)w0; pw.y = (bfloat)w1;
            *(threadgroup bfloat2 *)(sP + (size_t)r * 64 + c0 + 2 * i) = pw;
        }
        sum += simd_shuffle_xor(sum, 1u);
        l = l * alpha + sum;
        if (hpart == 0) { sAlpha[r] = alpha; sL[r] = l; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < accO0.get_capacity(); e++) {
            auto c = rvs_tc_coord(tid, e);
            accO0[e] *= sAlpha[c.q];
            accO1[e] *= sAlpha[c.q];
        }
        auto v0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            vbase + (size_t)kb * 64, dextents<int32_t, 2>(64, 64));
        auto v1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            vbase + ((size_t)a.nk + kb) * 64, dextents<int32_t, 2>(64, 64));
        auto vs0 = v0.slice(0, 0);
        auto vs1 = v1.slice(0, 0);
        mmPV.run(ps, vs0, accO0);
        mmPV.run(ps, vs1, accO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < accO0.get_capacity(); e++) {
        auto c = rvs_tc_coord(tid, e);
        uint tok = qrow0 + c.q;
        if (tok >= a.n) continue;
        float lr = sL[c.q];
        float inv = lr > 0.0f ? 1.0f / lr : 0.0f;
        out[(size_t)tok * 3072 + head * 128 + c.k] = (bfloat)(accO0[e] * inv);
        out[(size_t)tok * 3072 + head * 128 + 64 + c.k] = (bfloat)(accO1[e] * inv);
    }
}
