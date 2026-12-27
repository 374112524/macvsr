#ifndef RVS_COMMON_H
#define RVS_COMMON_H

#include "rvs_metal.h"
#include <stddef.h>
#include <stdint.h>

#define RVS_GEN_DIM 3072
#define RVS_GEN_HEADS 24
#define RVS_GEN_HD 128
#define RVS_GEN_FFN 14336
#define RVS_GEN_LAYERS 30
#define RVS_GEN_WIN_H 22
#define RVS_GEN_WIN_W 40
#define RVS_GEN_CTX 512
#define RVS_GEN_TEXT_DIM 4096
#define RVS_GEN_FREQ 256

#define RVS_DEC_DIM 512
#define RVS_DEC_LAYERS 10
#define RVS_DEC_HEADS 8
#define RVS_DEC_GROUPS 2
#define RVS_DEC_HD 64
#define RVS_DEC_HIDDEN 1408
#define RVS_DEC_SH 1024
#define RVS_DEC_R 16

#define RVS_ROUND_UP(x, a) (((x) + (a) - 1) & ~((a) - 1))

typedef struct {
    rvs_buf q;       /* int8 [Npad, K] (only in w8a8 mode) */
    rvs_buf scales;  /* f32 [Npad] */
    rvs_buf wbf;     /* bf16 [Npad, K] (only in bf16 mode) */
    rvs_buf bias;    /* bf16 [N] */
    uint32_t N, K, Npad;
    int has_bias;
    int convrot;     /* 1: INT8 weights are 256-group Hadamard rotated (ComfyUI convrot) */
} rvs_wlin;

/* generator weights */
typedef struct {
    rvs_wlin text_l1, text_l2, time_l1, time_l2, time_proj;
    rvs_wlin lq_conv1, lq_conv2, lq_out;
    rvs_buf patch_w, patch_b;     /* bf16 [3072,192], [3072] */
    rvs_buf proj_w, proj_b;       /* bf16 [192,3072], [192] */
    rvs_buf lq_norm1, lq_norm2;   /* bf16 */
    struct {
        rvs_wlin a1q, a1k, a1v, a1o, a2q, a2k, a2v, a2o, ff1, ff2;
        rvs_buf a1_nq, a1_nk, a2_nq, a2_nk; /* bf16 [3072] */
        rvs_buf norm2_w, norm2_b;           /* bf16 [3072] */
        rvs_buf mod_f32;                    /* f32 [6*3072] */
        rvs_buf k_ring;                     /* bf16 or i8 [4n, 3072] scratch */
        rvs_buf k_scale;                    /* f32 [4n] when kv_i8 */
        rvs_buf v_ring;                     /* bf16/i8 V ring: dense transposed or TC token/planes layout */
        rvs_buf v_scale;                    /* f32 [24*nkpad] when v_i8 */
    } blk[RVS_GEN_LAYERS];
    rvs_buf temb;      /* bf16 [3072] */
    rvs_buf om_scale;  /* f32 [3072] */
    rvs_buf om_shift;  /* f32 [3072] */
    rvs_buf ctx;       /* bf16 [512,3072] */
    struct { rvs_buf k, vt, v_tok; } cross[RVS_GEN_LAYERS]; /* k [24,512,128] bf16, vt [24,128,512] bf16,
                                                                v_tok [24,2,512,64] bf16 (dim-split token-major, TC path) */
    rvs_buf rope_inv;  /* f32 [64] */
    int w8;            /* 1 = W8A8 generator, 0 = bf16 */
    int loaded_w8;     /* whether w8 weights present */
    int loaded_bf16;
} rvs_gen_weights;

/* decoder weights (fp16) */
typedef struct {
    rvs_buf lr_w[4], lr_b[4];      /* conv layers 0(3->64,s2),2(64->128,s2),4(128->128,s1),6(128->512,1x1) */
    rvs_buf lr_norm;               /* [512] */
    rvs_buf cond_proj_w;           /* [512,64] fp16 (K padded from 48) */
    rvs_buf cond_proj_b;           /* [512] */
    rvs_buf cond_norm;             /* [512] */
    rvs_buf cond_type_emb, video_type_emb; /* [512] */
    struct {
        rvs_buf q_w,q_b, k_w,k_b, v_w,v_b, ck_w,ck_b, cv_w,cv_b, out_w,out_b;
        rvs_buf knorm, vnorm;      /* [64] */
        rvs_buf anorm, ff_norm;    /* [512] */
        rvs_buf gu_w;              /* [2816,512] */
        rvs_buf down_w;            /* [512,1408] */
    } blk[RVS_DEC_LAYERS];
    rvs_buf sh_w, sh_b;            /* spatial_head.0 [1024,512],[1024] */
    rvs_buf res_w, res_b;          /* residual_projection [768,1024],[768] */
    rvs_buf rope_inv;              /* f32 [32] */
} rvs_dec_weights;

typedef struct rvs_gen_state rvs_gen_state;
typedef struct rvs_dec_state rvs_dec_state;

/* rvs_ops.c */
int rvs_w8_linear(rvs_ctx *ctx, const rvs_buf *wq, const rvs_buf *wsc, const rvs_buf *bias, int has_bias,
                  uint32_t N, uint32_t Npad, uint32_t K,
                  rvs_buf x, rvs_buf qx, rvs_buf xs, rvs_buf out,
                  uint32_t M, uint32_t Mp, int gelu, int q_ready);
int rvs_bf16_linear(rvs_ctx *ctx, rvs_buf w, rvs_buf bias, int has_bias,
                    uint32_t N, uint32_t Npad, uint32_t K,
                    rvs_buf x, rvs_buf out, uint32_t M, uint32_t Mp, int gelu);
int rvs_f16_linear(rvs_ctx *ctx, rvs_buf w, rvs_buf bias, int has_bias,
                   uint32_t N, uint32_t Npad, uint32_t K,
                   rvs_buf x, rvs_buf out, uint32_t M, uint32_t Mp, int gelu);

/* kernel parameter structs — must match rvs_kernels.metal */
struct rvs_linear_args { uint32_t M, K, N, Mp, Npad, has_bias, gelu; };
struct rvs_linear_swz_args { uint32_t M, K, N, Mp, Npad, has_bias, gelu, gxm, gyn, bm, bn; };
struct rvs_quant_args { uint32_t rows, K, Kpad; };
struct rvs_binary_args { uint32_t rows, dim; };
struct rvs_norm_args { float eps; uint32_t dim, rows; };
struct rvs_dim_args { uint32_t dim, rows; };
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
struct rvs_swiglu_args_fwd;
struct rvs_lq_unshuffle_args { uint32_t h, w, factor, ch; };
struct rvs_im2col_args { uint32_t h, w, ph, pw, cin; };
struct rvs_patch_args { uint32_t h, w; };
struct rvs_unpatch_args { uint32_t ph, pw; };
struct rvs_pad48_args { uint32_t n, np; };
struct rvs_dec_out_args { uint32_t H, W, Wp, th, tw, S; };
struct rvs_dec_copy_args { uint32_t n, nkc, nkp, plane; };
struct rvs_compact_vt_args { uint32_t nk_eff, nk_max; };
struct rvs_dec_fused_args {
    uint32_t n, np, nkp, tw, th, nplanes, active_mask;
    uint32_t win0[4], win1[4];
    uint32_t k_group_stride, v_group_stride, out_stride;
};
struct rvs_dec_tok_to_g_args { uint32_t n, nkc; };
struct rvs_dec_packv_args { uint32_t n, nb, plane, src_gstride, src_tstride; };
struct rvs_dec_tc128_args {
    uint32_t n, np, nkp, nb, tw, th, nplanes, active_mask;
    uint32_t win0[4], win1[4];
    uint32_t k_group_stride, out_stride, qtiles;
    uint32_t qh, qw, ntx, nty, v_group_stride;
};
struct rvs_dec_vplanes_args { uint32_t n, nkp, has_prev; };
struct rvs_gen_tc128_args {
    uint32_t n, np, nkpad, nk_valid, tw, th, valid, t_q;
    uint32_t qh, qw, ntx, nty, qtiles, win_h, win_w, has_mask;
    float scale;
};

typedef struct {
    uint32_t H, W, S;
    float taps_bilin[4][2][2];
    float taps_cubic[4][4][2];
} rvs_upsample_args;
void rvs_make_upsample_args(rvs_upsample_args *a, int H, int W);

static inline rvs_buf rvs_view_f32(rvs_buf b, size_t elem_offset, size_t bytes) {
    return rvs_buf_view(b, elem_offset * 4, bytes);
}

#endif
