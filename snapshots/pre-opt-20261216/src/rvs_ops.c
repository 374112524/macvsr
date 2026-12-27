#include "rvs_common.h"
#include <stdio.h>
#include <string.h>

static int disp(rvs_ctx *c, const char *k, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t tx, uint32_t ty, uint32_t tz, const rvs_buf *b, int nb,
                const void *p, size_t ps) {
    if (!rvs_dispatch(c, k, gx, gy, gz, tx, ty, tz, b, nb, p, ps)) {
        fprintf(stderr, "kernel %s failed: %s\n", k, rvs_ctx_error(c));
        return 0;
    }
    return 1;
}

struct lin_args { uint32_t M, K, N, Mp, Npad, has_bias, gelu; };
struct q_args { uint32_t rows, K, Kpad; };

int rvs_w8_linear(rvs_ctx *ctx, const rvs_buf *wq, const rvs_buf *wsc, const rvs_buf *bias, int has_bias,
                  uint32_t N, uint32_t Npad, uint32_t K,
                  rvs_buf x, rvs_buf qx, rvs_buf xs, rvs_buf out,
                  uint32_t M, uint32_t Mp, int gelu) {
    struct q_args qa = { M, K, K };
    rvs_buf qb[3] = { x, qx, xs };
    if (!disp(ctx, "rvs_quant_rows_bf16", Mp, 1, 1, 256, 1, 1, qb, 3, &qa, sizeof(qa))) return 0;
    struct lin_args la = { M, K, N, Mp, Npad, (uint32_t)has_bias, (uint32_t)gelu };
    rvs_buf lb[6] = { qx, *wq, xs, *wsc, *bias, out };
    uint32_t gx = (M + 127) / 128;
    uint32_t gy = Npad / 128;
    return disp(ctx, "rvs_linear_int8", gx, gy, 1, 256, 1, 1, lb, 6, &la, sizeof(la));
}

int rvs_bf16_linear(rvs_ctx *ctx, rvs_buf w, rvs_buf bias, int has_bias,
                    uint32_t N, uint32_t Npad, uint32_t K,
                    rvs_buf x, rvs_buf out, uint32_t M, uint32_t Mp, int gelu) {
    struct lin_args la = { M, K, N, Mp, Npad, (uint32_t)has_bias, (uint32_t)gelu };
    rvs_buf lb[4] = { x, w, bias, out };
    uint32_t gx = (M + 127) / 128;
    uint32_t gy = (Npad + 63) / 64;
    return disp(ctx, "rvs_linear_bf16", gx, gy, 1, 128, 1, 1, lb, 4, &la, sizeof(la));
}

int rvs_f16_linear(rvs_ctx *ctx, rvs_buf w, rvs_buf bias, int has_bias,
                   uint32_t N, uint32_t Npad, uint32_t K,
                   rvs_buf x, rvs_buf out, uint32_t M, uint32_t Mp, int gelu) {
    struct lin_args la = { M, K, N, Mp, Npad, (uint32_t)has_bias, (uint32_t)gelu };
    rvs_buf lb[4] = { x, w, bias, out };
    uint32_t gx = (M + 127) / 128;
    uint32_t gy = (Npad + 63) / 64;
    return disp(ctx, "rvs_linear_f16", gx, gy, 1, 256, 1, 1, lb, 4, &la, sizeof(la));
}

#include <math.h>
void rvs_make_upsample_args(rvs_upsample_args *a, int H, int W) {
    memset(a, 0, sizeof(*a));
    a->H = (uint32_t)H; a->W = (uint32_t)W;
    static const double fl_tab[4][2] = { {-1, 0.625}, {-1, 0.875}, {0, 0.125}, {0, 0.375} };
    const double A = -0.75;
    for (int p = 0; p < 4; p++) {
        double t = fl_tab[p][1];
        double fl = fl_tab[p][0];
        a->taps_bilin[p][0][0] = (float)fl; a->taps_bilin[p][0][1] = (float)(1.0 - t);
        a->taps_bilin[p][1][0] = (float)(fl + 1); a->taps_bilin[p][1][1] = (float)t;
        double outer1 = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A;
        double inner_t = ((A + 2) * t - (A + 3)) * t * t + 1;
        double inner_1t = ((A + 2) * (1 - t) - (A + 3)) * (1 - t) * (1 - t) + 1;
        double outer2 = ((A * (2 - t) - 5 * A) * (2 - t) + 8 * A) * (2 - t) - 4 * A;
        a->taps_cubic[p][0][0] = (float)(fl - 1); a->taps_cubic[p][0][1] = (float)outer1;
        a->taps_cubic[p][1][0] = (float)fl;       a->taps_cubic[p][1][1] = (float)inner_t;
        a->taps_cubic[p][2][0] = (float)(fl + 1); a->taps_cubic[p][2][1] = (float)inner_1t;
        a->taps_cubic[p][3][0] = (float)(fl + 2); a->taps_cubic[p][3][1] = (float)outer2;
    }
}
