#include "rvs_metal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float half_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign << 31;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            bits = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = (sign << 31) | 0x7f800000 | (mant << 13);
    else bits = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static uint16_t f32_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    uint32_t mant = x & 0x007fffff;
    int exp = (int)((x >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000) >> 13));
}

static void quantize_weight(const uint16_t *w, int N, int K, int Npad, int Kpad,
                            int8_t *q, float *scales) {
    memset(q, 0, (size_t)Npad * Kpad);
    for (int j = 0; j < N; j++) {
        float amax = 0;
        for (int k = 0; k < K; k++) {
            float v = fabsf(bf16_to_f32(w[(size_t)j * K + k]));
            if (v > amax) amax = v;
        }
        float scale = amax > 0 ? amax / 127.0f : 1.0f / 127.0f;
        scales[j] = scale;
        float inv = amax > 0 ? 127.0f / amax : 127.0f;
        for (int k = 0; k < K; k++) {
            int v = (int)rintf(bf16_to_f32(w[(size_t)j * K + k]) * inv);
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            q[(size_t)j * Kpad + k] = (int8_t)v;
        }
    }
    for (int j = N; j < Npad; j++) scales[j] = 1.0f;
}

int main(int argc, char **argv) {
    const char *shader = argc > 1 ? argv[1] : "src/rvs_kernels.metal";
    char err[2048];
    rvs_ctx *ctx = rvs_ctx_new(shader, err, sizeof(err));
    if (!ctx) { fprintf(stderr, "ctx: %s\n", err); return 1; }

    // ---- int8 W8A8 test: M=130, K=256, N=192
    int M = 130, K = 256, N = 192, Mp = (M + 127) & ~127, Npad = (N + 127) & ~127;
    uint16_t *hx = malloc((size_t)M * K * 2);
    uint16_t *hw = malloc((size_t)N * K * 2);
    srand(1);
    for (size_t i = 0; i < (size_t)M * K; i++) hx[i] = f32_to_bf16((float)(rand() % 2001 - 1000) / 500.f);
    for (size_t i = 0; i < (size_t)N * K; i++) hw[i] = f32_to_bf16((float)(rand() % 2001 - 1000) / 700.f);

    rvs_buf x = rvs_buf_new(ctx, (size_t)Mp * K * 2, 1);
    rvs_buf w = rvs_buf_new(ctx, (size_t)Npad * K * 2, 1);
    rvs_buf out = rvs_buf_new(ctx, (size_t)M * N * 2, 0);
    memcpy(rvs_buf_ptr(x), hx, (size_t)M * K * 2);
    memcpy(rvs_buf_ptr(w), hw, (size_t)N * K * 2);

    rvs_buf qx = rvs_buf_new(ctx, (size_t)Mp * K, 1);
    rvs_buf xs = rvs_buf_new(ctx, (size_t)Mp * 4, 0);
    rvs_buf qw = rvs_buf_new(ctx, (size_t)Npad * K, 1);
    rvs_buf ws = rvs_buf_new(ctx, (size_t)Npad * 4, 0);
    quantize_weight(hw, N, K, Npad, K, rvs_buf_ptr(qw), rvs_buf_ptr(ws));

    rvs_ctx_set_error(ctx, "unused");
    struct { uint32_t rows, K, Kpad; } qa = {(uint32_t)M, (uint32_t)K, (uint32_t)K};
    rvs_begin(ctx);
    if (!rvs_dispatch(ctx, "rvs_quant_rows_bf16", Mp, 1, 1, 256, 1, 1, (rvs_buf[]){x, qx, xs}, 3, &qa, sizeof(qa))) {
        fprintf(stderr, "quant: %s\n", rvs_ctx_error(ctx)); return 1;
    }
    struct { uint32_t M, K, N, Mp, Npad, has_bias, gelu; } la = {(uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)Mp, (uint32_t)Npad, 0, 0};
    if (!rvs_dispatch(ctx, "rvs_linear_int8", (Mp + 127) / 128, (Npad + 127) / 128, 1, 256, 1, 1,
                      (rvs_buf[]){qx, qw, xs, ws, qw, out}, 6, &la, sizeof(la))) {
        fprintf(stderr, "linear_int8: %s\n", rvs_ctx_error(ctx)); return 1;
    }
    if (!rvs_submit(ctx)) { fprintf(stderr, "submit: %s\n", rvs_ctx_error(ctx)); return 1; }

    // CPU reference of the exact quantized computation
    int8_t *cqx = rvs_buf_ptr(qx);
    float *cxs = rvs_buf_ptr(xs);
    int8_t *cqw = rvs_buf_ptr(qw);
    float *cws = rvs_buf_ptr(ws);
    uint16_t *cout = rvs_buf_ptr(out);
    double maxrel = 0, maxabs = 0;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (int)cqx[(size_t)m * K + k] * (int)cqw[(size_t)n * K + k];
            float ref = (float)(acc * cxs[m] * cws[n]);
            float got = bf16_to_f32(cout[m * N + n]);
            double e = fabs(got - ref);
            if (e > maxabs) maxabs = e;
            double rel = e / (fabs(ref) + 1e-3);
            if (rel > maxrel) maxrel = rel;
        }
    }
    printf("int8 linear: max_abs=%.6g max_rel=%.6g\n", maxabs, maxrel);

    // ---- bf16 linear test: M=130,K=256,N=192
    rvs_buf outb = rvs_buf_new(ctx, (size_t)M * N * 2, 0);
    rvs_begin(ctx);
    struct { uint32_t M, K, N, Mp, Npad, has_bias, gelu; } lb = {(uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)Mp, (uint32_t)Npad, 0, 0};
    if (!rvs_dispatch(ctx, "rvs_linear_bf16", (Mp + 127) / 128, (Npad + 63) / 64, 1, 128, 1, 1,
                      (rvs_buf[]){x, w, x, outb}, 4, &lb, sizeof(lb))) {
        fprintf(stderr, "linear_bf16: %s\n", rvs_ctx_error(ctx)); return 1;
    }
    if (!rvs_submit(ctx)) { fprintf(stderr, "submit: %s\n", rvs_ctx_error(ctx)); return 1; }
    uint16_t *coutb = rvs_buf_ptr(outb);
    double maxabs_b = 0, maxrel_b = 0;
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        double acc = 0;
        for (int k = 0; k < K; k++) acc += (double)bf16_to_f32(hx[(size_t)m * K + k]) * bf16_to_f32(hw[(size_t)n * K + k]);
        float ref = (float)acc;
        float got = bf16_to_f32(coutb[m * N + n]);
        double e = fabs(got - ref);
        if (e > maxabs_b) maxabs_b = e;
        double rel = e / (fabs(ref) + 1e-2);
        if (rel > maxrel_b) maxrel_b = rel;
    }
    printf("bf16 linear: max_abs=%.6g max_rel=%.6g\n", maxabs_b, maxrel_b);

    // ---- f16 linear test
    uint16_t *hxf = malloc((size_t)M * K * 2), *hwf = malloc((size_t)N * K * 2);
    for (size_t i = 0; i < (size_t)M * K; i++) hxf[i] = f32_to_half((float)(rand() % 2001 - 1000) / 500.f);
    for (size_t i = 0; i < (size_t)N * K; i++) hwf[i] = f32_to_half((float)(rand() % 2001 - 1000) / 700.f);
    rvs_buf xf = rvs_buf_new(ctx, (size_t)Mp * K * 2, 1);
    rvs_buf wf = rvs_buf_new(ctx, (size_t)Npad * K * 2, 1);
    memcpy(rvs_buf_ptr(xf), hxf, (size_t)M * K * 2);
    memcpy(rvs_buf_ptr(wf), hwf, (size_t)N * K * 2);
    rvs_buf outf = rvs_buf_new(ctx, (size_t)M * N * 2, 0);
    rvs_begin(ctx);
    if (!rvs_dispatch(ctx, "rvs_linear_f16", (Mp + 127) / 128, (Npad + 63) / 64, 1, 256, 1, 1,
                      (rvs_buf[]){xf, wf, xf, outf}, 4, &lb, sizeof(lb))) {
        fprintf(stderr, "linear_f16: %s\n", rvs_ctx_error(ctx)); return 1;
    }
    if (!rvs_submit(ctx)) { fprintf(stderr, "submit: %s\n", rvs_ctx_error(ctx)); return 1; }
    uint16_t *coutf = rvs_buf_ptr(outf);
    double maxabs_f = 0, maxrel_f = 0;
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        double acc = 0;
        for (int k = 0; k < K; k++) acc += (double)half_to_f32(hxf[(size_t)m * K + k]) * half_to_f32(hwf[(size_t)n * K + k]);
        float ref = (float)acc;
        float got = half_to_f32(coutf[m * N + n]);
        double e = fabs(got - ref);
        if (e > maxabs_f) maxabs_f = e;
        double rel = e / (fabs(ref) + 1e-2);
        if (rel > maxrel_f) maxrel_f = rel;
    }
    printf("f16 linear: max_abs=%.6g max_rel=%.6g\n", maxabs_f, maxrel_f);
    return 0;
}
