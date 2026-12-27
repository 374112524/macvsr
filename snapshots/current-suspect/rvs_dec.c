#include "rvs_dec.h"
#include "rvs_util.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRY(x) do { if (!(x)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; } } while (0)
static void dsnap_f(rvs_ctx *ctx, rvs_buf b, const char *name, size_t elems, int is_f32) {
    const char *pre = getenv("RVS_DEC_DUMP");
    if (!pre) return;
    if (!rvs_submit(ctx)) return;
    char fn[1024];
    snprintf(fn, sizeof(fn), "%s%s.bin", pre, name);
    FILE *f = fopen(fn, "wb");
    if (!f) return;
    if (is_f32) {
        fwrite(rvs_buf_ptr(b), 4, elems, f);
    } else {
        const uint16_t *p = (const uint16_t *)rvs_buf_ptr(b);
        float *tmp = (float *)malloc(4 * elems);
        for (size_t e = 0; e < elems; e++) tmp[e] = rvs_f16_to_f32(p[e]);
        fwrite(tmp, 4, elems, f);
        free(tmp);
    }
    fclose(f);
}
#define dsnap_tok(ctx, b, name) dsnap_f(ctx, b, name, (size_t)n * 512, 0)
#define ALLOCT(dst, bytes) do { (dst) = rvs_buf_new(ctx, (bytes), 1); if (!(dst).mtl) { snprintf(err, err_size, "alloc %s failed", #dst); return 0; } } while (0)

static int prof_on;
static double prof_acc[8];
static double prof_last;
static const char *dec_attn_kernel(void);
static int dec_tc128_enabled(void);
/* 2D query tile shape for the TC128 decoder attention kernel (qh*qw = 128). */
#define RVS_DEC_QH 8
#define RVS_DEC_QW 16
#define RVS_COND_QH 8
#define RVS_COND_QW 16
static void prof_mark(rvs_ctx *ctx, int slot) {
    if (!prof_on) return;
    if (!rvs_submit(ctx)) return;
    double now = rvs_seconds();
    prof_acc[slot] += now - prof_last;
    prof_last = now;
}
static int dsp(rvs_ctx *ctx, const char *k, uint32_t gx, uint32_t gy, uint32_t gz,
               uint32_t tx, uint32_t ty, uint32_t tz, const rvs_buf *b, int nb,
               const void *p, size_t ps) {
    if (!rvs_dispatch(ctx, k, gx, gy, gz, tx, ty, tz, b, nb, p, ps)) {
        fprintf(stderr, "kernel %s failed: %s\n", k, rvs_ctx_error(ctx));
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------- loading fp32 -> fp16

static int lf16(rvs_ctx *ctx, const rvs_st_file *st, const char *name, size_t elems,
                rvs_buf *out, char *err, size_t err_size) {
    const rvs_st_entry *e = rvs_st_find(st, name);
    if (!e || e->dtype != RVS_DT_F32) {
        snprintf(err, err_size, "missing fp32 tensor %s", name);
        return 0;
    }
    if (e->nbytes < elems * 4) {
        snprintf(err, err_size, "tensor %s short (%zu < %zu)", name, e->nbytes, elems * 4);
        return 0;
    }
    *out = rvs_buf_new(ctx, elems * 2, 1);
    if (!out->mtl) { snprintf(err, err_size, "alloc %s failed", name); return 0; }
    const float *src = (const float *)rvs_st_data(st, e);
    uint16_t *dst = (uint16_t *)rvs_buf_ptr(*out);
    for (size_t i = 0; i < elems; i++) dst[i] = rvs_f32_to_f16(src[i]);
    return 1;
}

int rvs_dec_load(rvs_ctx *ctx, rvs_dec_weights *dw, const char *weights_dir,
                 char *err, size_t err_size) {
    memset(dw, 0, sizeof(*dw));
    char path[1024], errtmp[512] = {0};
    snprintf(path, sizeof(path), "%s/decoder_fp32.safetensors", weights_dir);
    rvs_st_file st;
    if (!rvs_st_open(&st, path, errtmp, sizeof(errtmp))) {
        snprintf(err, err_size, "open %s: %s", path, errtmp);
        return 0;
    }
    double t0 = rvs_seconds();
    char p[256];
    const int lr_layer[4] = {0, 2, 4, 6};
    const size_t lr_w[4] = { (size_t)64 * 3 * 3 * 3, (size_t)128 * 3 * 3 * 64,
                             (size_t)128 * 3 * 3 * 128, (size_t)512 * 128 };
    const size_t lr_b[4] = { 64, 128, 128, 512 };
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof(p), "lr_encoder.layers.%d.weight", lr_layer[i]);
        if (!lf16(ctx, &st, p, lr_w[i], &dw->lr_w[i], err, err_size)) goto fail;
        snprintf(p, sizeof(p), "lr_encoder.layers.%d.bias", lr_layer[i]);
        if (!lf16(ctx, &st, p, lr_b[i], &dw->lr_b[i], err, err_size)) goto fail;
    }
    if (!lf16(ctx, &st, "lr_encoder.norm.weight", 512, &dw->lr_norm, err, err_size)) goto fail;
    {
        const rvs_st_entry *e = rvs_st_find(&st, "condition_encoder.projection.weight");
        if (!e || e->dtype != RVS_DT_F32 || e->nbytes < (size_t)512 * 48 * 4) {
            snprintf(err, err_size, "condition_encoder.projection.weight missing"); goto fail;
        }
        ALLOCT(dw->cond_proj_w, (size_t)512 * 64 * 2);
        const float *src = (const float *)rvs_st_data(&st, e);
        uint16_t *dst = (uint16_t *)rvs_buf_ptr(dw->cond_proj_w);
        for (int o = 0; o < 512; o++) {
            for (int i = 0; i < 48; i++) dst[o * 64 + i] = rvs_f32_to_f16(src[o * 48 + i]);
        }
    }
    if (!lf16(ctx, &st, "condition_encoder.projection.bias", 512, &dw->cond_proj_b, err, err_size)) goto fail;
    if (!lf16(ctx, &st, "condition_encoder.norm.weight", 512, &dw->cond_norm, err, err_size)) goto fail;
    if (!lf16(ctx, &st, "condition_type_embedding", 512, &dw->cond_type_emb, err, err_size)) goto fail;
    if (!lf16(ctx, &st, "video_type_embedding", 512, &dw->video_type_emb, err, err_size)) goto fail;
    for (int i = 0; i < RVS_DEC_LAYERS; i++) {
        char base[128];
        snprintf(base, sizeof(base), "backbone.blocks.%d.attention.", i);
        struct { const char *suffix; rvs_buf *w; rvs_buf *b; size_t N, K; } q[] = {
            {"query", &dw->blk[i].q_w, &dw->blk[i].q_b, 512, 512},
            {"key", &dw->blk[i].k_w, &dw->blk[i].k_b, 128, 512},
            {"value", &dw->blk[i].v_w, &dw->blk[i].v_b, 128, 512},
            {"condition_key", &dw->blk[i].ck_w, &dw->blk[i].ck_b, 128, 512},
            {"condition_value", &dw->blk[i].cv_w, &dw->blk[i].cv_b, 128, 512},
            {"output", &dw->blk[i].out_w, &dw->blk[i].out_b, 512, 512},
        };
        for (int j = 0; j < 6; j++) {
            snprintf(p, sizeof(p), "%s%s.weight", base, q[j].suffix);
            if (!lf16(ctx, &st, p, q[j].N * q[j].K, q[j].w, err, err_size)) goto fail;
            snprintf(p, sizeof(p), "%s%s.bias", base, q[j].suffix);
            if (!lf16(ctx, &st, p, q[j].N, q[j].b, err, err_size)) goto fail;
        }
        snprintf(p, sizeof(p), "%skey_norm.weight", base);
        if (!lf16(ctx, &st, p, 64, &dw->blk[i].knorm, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "%svalue_norm.weight", base);
        if (!lf16(ctx, &st, p, 64, &dw->blk[i].vnorm, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "backbone.blocks.%d.attention_norm.weight", i);
        if (!lf16(ctx, &st, p, 512, &dw->blk[i].anorm, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "backbone.blocks.%d.feed_forward_norm.weight", i);
        if (!lf16(ctx, &st, p, 512, &dw->blk[i].ff_norm, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "backbone.blocks.%d.feed_forward.gate_up_proj.weight", i);
        {
            /* Interleave gate/up 64-row blocks: row 128*t+j = gate[t*64+j],
               row 128*t+64+j = up[1408+t*64+j] for the fused SwiGLU linear. */
            const rvs_st_entry *ge = rvs_st_find(&st, p);
            if (!ge || ge->dtype != RVS_DT_F32 || ge->nbytes < (size_t)2816 * 512 * 4) {
                snprintf(err, err_size, "tensor %s missing", p); goto fail;
            }
            ALLOCT(dw->blk[i].gu_w, (size_t)2816 * 512 * 2);
            const float *src = (const float *)rvs_st_data(&st, ge);
            uint16_t *dst = (uint16_t *)rvs_buf_ptr(dw->blk[i].gu_w);
            for (int t = 0; t < 22; t++) {
                for (int j = 0; j < 64; j++) {
                    const float *g = src + (size_t)(t * 64 + j) * 512;
                    const float *u = src + (size_t)(1408 + t * 64 + j) * 512;
                    uint16_t *dg = dst + (size_t)(t * 128 + j) * 512;
                    uint16_t *du = dst + (size_t)(t * 128 + 64 + j) * 512;
                    for (int kk = 0; kk < 512; kk++) {
                        dg[kk] = rvs_f32_to_f16(g[kk]);
                        du[kk] = rvs_f32_to_f16(u[kk]);
                    }
                }
            }
        }
        snprintf(p, sizeof(p), "backbone.blocks.%d.feed_forward.down.weight", i);
        if (!lf16(ctx, &st, p, (size_t)512 * 1408, &dw->blk[i].down_w, err, err_size)) goto fail;
    }
    if (!lf16(ctx, &st, "spatial_head.0.weight", (size_t)1024 * 512, &dw->sh_w, err, err_size)) goto fail;
    if (!lf16(ctx, &st, "spatial_head.0.bias", 1024, &dw->sh_b, err, err_size)) goto fail;
    if (!lf16(ctx, &st, "residual_projection.weight", (size_t)768 * 1024, &dw->res_w, err, err_size)) goto fail;
    if (!lf16(ctx, &st, "residual_projection.bias", 768, &dw->res_b, err, err_size)) goto fail;
    {
        ALLOCT(dw->rope_inv, 32 * 4);
        float *inv = (float *)rvs_buf_ptr(dw->rope_inv);
        for (int pp = 0; pp < 32; pp++) {
            int q, dim;
            if (pp < 8) { q = pp; dim = 16; }
            else if (pp < 20) { q = pp - 8; dim = 24; }
            else { q = pp - 20; dim = 24; }
            inv[pp] = (float)pow(10000.0, -2.0 * q / dim);
        }
    }
    fprintf(stderr, "[dec] weights loaded (%.1fs)\n", rvs_seconds() - t0);
    rvs_st_close(&st);
    return 1;
fail:
    rvs_st_close(&st);
    return 0;
}

void rvs_dec_free(rvs_ctx *ctx, rvs_dec_weights *dw) {
    (void)ctx;
    memset(dw, 0, sizeof(*dw));
}

// ---------------------------------------------------------------- state

struct rvs_dec_state {
    int Hp, Wp, th, tw, n, np, nkc, nkp, nb;
    int ntx, nty, qtiles;   /* 2D query tile grid: ntx x nty tiles of RVS_DEC_QH x RVS_DEC_QW */
    int ntx8, nty8, tiles8; /* v2: 8x8 query tiles, head pairs packed */
    int frame, has_prev, same_cond;
    int cur_start, cur_end;
    rvs_upsample_args upa;
    rvs_buf lr_f16, bic, c0, c1, c2, c3, im2col;
    rvs_buf x, hn, qraw, q_rot, kraw, ck_n, cv_n, ao, ao2, gu, act, ff, sh1, sh2, px, cond_in;
    /* Output ring: lets the CPU encode frame N while the GPU already works on frame N+1. */
    rvs_buf out_ring[RVS_DEC_OUT_RING_MAX];
    int out_depth, out_slot;
    rvs_buf tc_s, tc_meta;
    rvs_buf vblk[RVS_DEC_LAYERS];
    rvs_buf k_all[RVS_DEC_LAYERS], v_t[RVS_DEC_LAYERS];
    rvs_buf prevK[RVS_DEC_LAYERS], prevV[RVS_DEC_LAYERS];
    struct { rvs_buf keys, vals; } cond[2];
};

#define A(field, bytes) do { ds->field = rvs_buf_new(ctx, (bytes), 1); if (!ds->field.mtl) { snprintf(err, err_size, "alloc dec state %s failed", #field); bad = 1; goto done; } } while (0)

rvs_dec_state *rvs_dec_state_new(rvs_ctx *ctx, rvs_dec_weights *dw, int Hp, int Wp,
                                 char *err, size_t err_size) {
    (void)dw;
    rvs_dec_state *ds = (rvs_dec_state *)calloc(1, sizeof(*ds));
    if (!ds) { snprintf(err, err_size, "oom"); return NULL; }
    ds->Hp = Hp; ds->Wp = Wp;
    ds->th = Hp / 4; ds->tw = Wp / 4;
    ds->n = ds->th * ds->tw;
    ds->np = RVS_ROUND_UP(ds->n, 256);
    ds->nkc = RVS_ROUND_UP(ds->n, 128);
    ds->nkp = RVS_ROUND_UP(4 * ds->n, 128);
    ds->nb = (ds->n + 63) / 64;
    ds->ntx = (ds->tw + RVS_DEC_QW - 1) / RVS_DEC_QW;
    ds->nty = (ds->th + RVS_DEC_QH - 1) / RVS_DEC_QH;
    ds->qtiles = ds->ntx * ds->nty;
    ds->ntx8 = (ds->tw + 7) / 8;
    ds->nty8 = (ds->th + 7) / 8;
    ds->tiles8 = ds->ntx8 * ds->nty8;
    rvs_make_upsample_args(&ds->upa, Hp, Wp);
    int bad = 0;
    size_t n = (size_t)ds->n, np = (size_t)ds->np, nkc = (size_t)ds->nkc, nkp = (size_t)ds->nkp;
    size_t qslots = (size_t)ds->qtiles * 128;
    size_t cond_qt = (size_t)((ds->tw + RVS_COND_QW - 1) / RVS_COND_QW) *
                     ((ds->th + RVS_COND_QH - 1) / RVS_COND_QH);
    if (cond_qt * 128 > qslots) qslots = cond_qt * 128;
    if ((size_t)ds->tiles8 * 64 > qslots) qslots = (size_t)ds->tiles8 * 64;
    if (qslots < np) qslots = np;
    A(lr_f16, (size_t)Hp * Wp * 3 * 2);
    A(bic, (size_t)(4 * Hp) * (4 * Wp) * 3 * 2);
    A(c0, (size_t)(Hp / 2) * (Wp / 2) * 64 * 2);
    A(c1, np * 128 * 2);
    A(c2, np * 128 * 2);
    A(im2col, np * 1152 * 2);
    A(c3, n * 512 * 2);
    A(x, np * 512 * 2);
    A(hn, np * 512 * 2);
    A(qraw, np * 512 * 2);
    A(q_rot, (size_t)8 * qslots * 64 * 2);
    A(kraw, np * 128 * 2);
    A(ck_n, np * 128 * 2);
    A(cv_n, np * 128 * 2);
    A(ao, np * 512 * 2);
    A(ao2, np * 512 * 2);
    A(gu, np * 2816 * 2);
    A(act, np * 1408 * 2);
    A(ff, np * 512 * 2);
    A(sh1, np * 1024 * 2);
    A(sh2, np * 1024 * 2);
    A(px, np * 768 * 2);
    A(cond_in, np * 64 * 2);
    {
        size_t obytes = (size_t)(4 * Hp) * (4 * Wp) * 3 * 4;
        size_t budget = 800u << 20;
        int depth = (int)(budget / (obytes ? obytes : 1));
        if (depth < 2) depth = 2;
        if (depth > RVS_DEC_OUT_RING_MAX) depth = RVS_DEC_OUT_RING_MAX;
        const char *de = getenv("RVS_OUT_RING");
        if (de) { int v = atoi(de); if (v >= 1 && v <= RVS_DEC_OUT_RING_MAX) depth = v; }
        ds->out_depth = depth;
        for (int i = 0; i < depth; i++) {
            ds->out_ring[i] = rvs_buf_new(ctx, obytes, 1);
            if (!ds->out_ring[i].mtl) { snprintf(err, err_size, "alloc dec out ring %d failed", i); bad = 1; goto done; }
        }
    }
    {
        size_t qtiles = (size_t)ds->qtiles;
        ds->tc_s = rvs_buf_new(ctx, qtiles * 8 * 128 * 64 * 2, 1);
        ds->tc_meta = rvs_buf_new(ctx, qtiles * 8 * 256 * 4, 1);
        if (!ds->tc_s.mtl || !ds->tc_meta.mtl) { snprintf(err, err_size, "alloc dec tc scratch failed"); bad = 1; goto done; }
    }
    for (int b = 0; b < RVS_DEC_LAYERS; b++) {
        ds->k_all[b] = rvs_buf_new(ctx, (size_t)2 * (nkp + 128) * 64 * 2, 1);
        ds->v_t[b] = rvs_buf_new(ctx, (size_t)2 * (nkp + 128) * 64 * 2, 1);
        /* vblk is only used by the SIMT fallback path; the TC128 path reads token-major V directly. */
        ds->vblk[b] = dec_tc128_enabled() ? (rvs_buf){0}
                                          : rvs_buf_new(ctx, (size_t)2 * 4 * ds->nb * 64 * 64 * 2, 1);
        if (!ds->k_all[b].mtl || !ds->v_t[b].mtl || (!dec_tc128_enabled() && !ds->vblk[b].mtl)) {
            snprintf(err, err_size, "alloc dec block %d buffers failed", b); bad = 1; goto done;
        }
        ds->prevK[b] = rvs_buf_new(ctx, n * 128 * 2, 1);
        ds->prevV[b] = rvs_buf_new(ctx, n * 128 * 2, 1);
        if (!ds->prevK[b].mtl || !ds->prevV[b].mtl) {
            snprintf(err, err_size, "alloc dec block %d buffers failed", b); bad = 1; goto done;
        }
    }
    for (int s = 0; s < 2; s++) {
        /* +128 tokens tail slack: TC128 reads a 64-key block starting at the bbox left edge,
           which can run up to 63 tokens past the last plane of the last layer. */
        size_t cbytes = (size_t)RVS_DEC_LAYERS * 2 * nkc * 64 * 2 + (size_t)128 * 64 * 2;
        ds->cond[s].keys = rvs_buf_new(ctx, cbytes, 1);
        ds->cond[s].vals = rvs_buf_new(ctx, cbytes, 1);
        if (!ds->cond[s].keys.mtl || !ds->cond[s].vals.mtl) {
            snprintf(err, err_size, "alloc dec cond %d buffers failed", s); bad = 1; goto done;
        }
    }
done:
    if (bad) return NULL;
    return ds;
#undef A
}

void rvs_dec_state_free(rvs_ctx *ctx, rvs_dec_state *ds) { (void)ctx; free(ds); }
rvs_buf *rvs_dec_state_out(rvs_dec_state *ds) { return &ds->out_ring[ds->out_slot]; }
rvs_buf *rvs_dec_state_commit_out(rvs_dec_state *ds) {
    rvs_buf *b = &ds->out_ring[ds->out_slot];
    ds->out_slot = (ds->out_slot + 1) % ds->out_depth;
    return b;
}
int rvs_dec_state_out_depth(rvs_dec_state *ds) { return ds->out_depth; }

static int dec_linear(rvs_ctx *ctx, rvs_buf w, rvs_buf bias, int has_bias,
                      uint32_t N, uint32_t K, rvs_buf x, rvs_buf out,
                      uint32_t M, uint32_t Mp, char *err, size_t err_size) {
    rvs_buf bb = has_bias ? bias : x;
    if (!rvs_f16_linear(ctx, w, bb, has_bias, N, N, K, x, out, M, Mp, 0)) {
        snprintf(err, err_size, "%s", rvs_ctx_error(ctx));
        return 0;
    }
    return 1;
}

static const char *dec_attn_kernel(void) {
    const char *e = getenv("RVS_ATTN");
    if (e && !strcmp(e, "direct")) return "rvs_dec_fused_attn_f16_direct";
    return "rvs_dec_fused_attn_f16";
}
static int dec_tc128_enabled(void) {
    // default: TensorOps 128x64 tile attention for decode; RVS_ATTN=lane2/direct falls back to SIMT kernels
    const char *e = getenv("RVS_ATTN");
    if (e && (!strcmp(e, "lane2") || !strcmp(e, "direct") || !strcmp(e, "lane2h") || !strcmp(e, "lane2s"))) return 0;
    return 1;
}
static int dec_v2_enabled(void) {
    const char *e = getenv("RVS_ATTN_V2");
    return !(e && !strcmp(e, "0"));
}
static int pack_vblk(rvs_ctx *ctx, rvs_dec_state *ds, int blk, uint32_t plane, rvs_buf src,
                     uint32_t src_gstride, uint32_t src_tstride, char *err, size_t err_size) {
    struct rvs_dec_packv_args pa = { (uint32_t)ds->n, (uint32_t)ds->nb, plane, src_gstride, src_tstride };
    if (!dsp(ctx, "rvs_dec_pack_vblk_f16", ((uint32_t)ds->n + 31) / 32, 2, 2, 32, 8, 1,
             (rvs_buf[]){src, ds->vblk[blk]}, 2, &pa, sizeof(pa))) {
        snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
    }
    return 1;
}

// ---------------------------------------------------------------- scalar/block helpers

static int gu_swiglu(rvs_ctx *ctx, rvs_buf hn, rvs_buf gu_w, rvs_buf act,
                     uint32_t n, uint32_t np, char *err, size_t err_size) {
    struct rvs_linear_args la = { n, 512, RVS_DEC_HIDDEN, np, 2816, 0, 0 };
    if (!dsp(ctx, "rvs_linear_swiglu_f16", (n + 127) / 128, RVS_DEC_HIDDEN / 64, 1,
             256, 1, 1, (rvs_buf[]){hn, gu_w, hn, act}, 4, &la, sizeof(la))) {
        snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
    }
    return 1;
}

static int add_n(rvs_ctx *ctx, rvs_buf a, rvs_buf b, rvs_buf out, uint32_t count, char *err, size_t err_size) {
    uint32_t c = count;
    if (!dsp(ctx, "rvs_add_f16", (count + 255) / 256, 1, 1, 256, 1, 1, (rvs_buf[]){a, b, out}, 3, &c, 4)) {
        snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
    }
    return 0 + 1;
}

static int silu_n(rvs_ctx *ctx, rvs_buf x, rvs_buf out, uint32_t count, char *err, size_t err_size) {
    uint32_t c = count;
    if (!dsp(ctx, "rvs_silu_f16", (count + 255) / 256, 1, 1, 256, 1, 1, (rvs_buf[]){x, out}, 2, &c, 4)) {
        snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
    }
    return 1;
}

static int rms_f16(rvs_ctx *ctx, rvs_buf x, rvs_buf w, rvs_buf out, uint32_t rows, uint32_t dim,
                   char *err, size_t err_size) {
    struct rvs_norm_args na = { 1e-5f, dim };
    if (!dsp(ctx, "rvs_rmsnorm_f16", rows, 1, 1, 256, 1, 1, (rvs_buf[]){x, w, out}, 3, &na, sizeof(na))) {
        snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
    }
    return 1;
}

// ---------------------------------------------------------------- condition


int rvs_dec_prepare_condition(rvs_ctx *ctx, rvs_dec_weights *dw, rvs_dec_state *ds, int slot,
                              rvs_buf latent_f32, char *err, size_t err_size) {
    uint32_t n = (uint32_t)ds->n, np = (uint32_t)ds->np, nkc = (uint32_t)ds->nkc;
    uint32_t tw = (uint32_t)ds->tw, th = (uint32_t)ds->th;
    rvs_buf ckeys = ds->cond[slot].keys, cvals = ds->cond[slot].vals;
    size_t kstride_b = (size_t)2 * nkc * 64 * 2, vstride_b = (size_t)2 * 64 * nkc * 2;
    int tc128 = dec_tc128_enabled();

    TRY(rvs_begin(ctx));
    {
        struct rvs_pad48_args pa = { n, np };
        if (!dsp(ctx, "rvs_pad48_f16", n, 1, 1, 64, 1, 1,
                 (rvs_buf[]){latent_f32, ds->cond_in}, 2, &pa, sizeof(pa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    if (!dec_linear(ctx, dw->cond_proj_w, dw->cond_proj_b, 1, 512, 64, ds->cond_in, ds->x, n, np, err, err_size)) return 0;
    if (!rms_f16(ctx, ds->x, dw->cond_norm, ds->hn, n, 512, err, err_size)) return 0;
    {
        struct rvs_binary_args ba = { n, 512 };
        if (!dsp(ctx, "rvs_add_vec_f16", (512 + 255) / 256, n, 1, 256, 1, 1,
                 (rvs_buf[]){ds->hn, dw->cond_type_emb, ds->x}, 3, &ba, sizeof(ba))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    dsnap_tok(ctx, ds->x, "cond_tokens");
    for (int i = 0; i < RVS_DEC_LAYERS; i++) {
        rvs_buf keys_i = rvs_buf_view(ckeys, kstride_b * i, kstride_b);
        rvs_buf vals_i = rvs_buf_view(cvals, vstride_b * i, vstride_b);
        if (!rms_f16(ctx, ds->x, dw->blk[i].anorm, ds->hn, n, 512, err, err_size)) return 0;
        if (!dec_linear(ctx, dw->blk[i].q_w, dw->blk[i].q_b, 1, 512, 512, ds->hn, ds->qraw, n, np, err, err_size)) return 0;
        {
            int v2 = tc128 && dec_v2_enabled();
            struct rvs_dec_rope_q_args rq = { n, np, tw, 0,
                                              (uint32_t)(v2 ? 2 : tc128),
                                              (uint32_t)(v2 ? 8 : RVS_COND_QH),
                                              (uint32_t)(v2 ? 8 : RVS_COND_QW),
                                              (uint32_t)(v2 ? ds->ntx8 : (tw + RVS_COND_QW - 1) / RVS_COND_QW),
                                              (uint32_t)(v2 ? ds->nty8 : (th + RVS_COND_QH - 1) / RVS_COND_QH),
                                              (uint32_t)(v2 ? (size_t)ds->tiles8 * 128 : (size_t)ds->qtiles * 128) };
            if (!dsp(ctx, "rvs_dec_rope_q_f16", n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->qraw, dw->rope_inv, ds->q_rot}, 3, &rq, sizeof(rq))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        if (!dec_linear(ctx, dw->blk[i].ck_w, dw->blk[i].ck_b, 1, 128, 512, ds->hn, ds->kraw, n, np, err, err_size)) return 0;
        if (!rms_f16(ctx, ds->kraw, dw->blk[i].knorm, ds->ck_n, 2 * n, 64, err, err_size)) return 0;
        if (i == 0 || i == 9) { dsnap_f(ctx, ds->ck_n, i == 0 ? "cond_b0_ck" : "cond_b9_ck", (size_t)n * 128, 0); }
        {
            struct rvs_dec_rope_kc_args rk = { n, nkc, tw, 0 };
            if (!dsp(ctx, "rvs_dec_rope_k_cond_f16", n, 2, 1, 32, 1, 1,
                     (rvs_buf[]){ds->ck_n, dw->rope_inv, keys_i}, 3, &rk, sizeof(rk))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        if (!dec_linear(ctx, dw->blk[i].cv_w, dw->blk[i].cv_b, 1, 128, 512, ds->hn, ds->kraw, n, np, err, err_size)) return 0;
        if (!rms_f16(ctx, ds->kraw, dw->blk[i].vnorm, ds->cv_n, 2 * n, 64, err, err_size)) return 0;
        if (i == 0 || i == 9) { dsnap_f(ctx, ds->cv_n, i == 0 ? "cond_b0_cv" : "cond_b9_cv", (size_t)n * 128, 0); }
        {
            struct rvs_dec_tok_to_g_args tg = { n, nkc };
            if (!dsp(ctx, "rvs_dec_tok_to_g_f16", (2 * n * 64 + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->cv_n, vals_i}, 2, &tg, sizeof(tg))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        if (tc128) {
            /* Condition attention reuses the 2D-tiled TC128 kernel (single plane, 48x48 window). */
            int v2 = dec_v2_enabled();
            struct rvs_dec_tc128_args ta;
            memset(&ta, 0, sizeof(ta));
            ta.n = n; ta.np = np; ta.nkp = nkc; ta.nb = 0;
            ta.tw = tw; ta.th = th;
            ta.nplanes = 1; ta.active_mask = 1;
            ta.win0[0] = 48; ta.win1[0] = 48;
            ta.k_group_stride = nkc * 64; ta.out_stride = 512;
            ta.qtiles = (uint32_t)(v2 ? ds->tiles8 : ds->qtiles);
            ta.qh = (uint32_t)(v2 ? 8 : RVS_COND_QH); ta.qw = (uint32_t)(v2 ? 8 : RVS_COND_QW);
            ta.ntx = (uint32_t)(v2 ? ds->ntx8 : (tw + RVS_COND_QW - 1) / RVS_COND_QW);
            ta.nty = (uint32_t)(v2 ? ds->nty8 : (th + RVS_COND_QH - 1) / RVS_COND_QH);
            ta.v_group_stride = nkc * 64;
            if (!dsp(ctx, v2 ? "rvs_dec_tc128_attn_v2_f16" : "rvs_dec_tc128_attn_f16",
                     ta.qtiles, v2 ? 4 : 2, v2 ? 1 : 4, 256, 1, 1,
                     (rvs_buf[]){ds->q_rot, keys_i, vals_i, ds->ao, ds->tc_s, ds->tc_meta}, 6, &ta, sizeof(ta))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        } else {
            struct rvs_dec_fused_args fa;
            memset(&fa, 0, sizeof(fa));
            fa.n = n; fa.np = np; fa.nkp = nkc; fa.tw = tw; fa.th = th;
            fa.nplanes = 1; fa.active_mask = 1;
            fa.win0[0] = 48; fa.win1[0] = 48;
            fa.k_group_stride = nkc * 64; fa.v_group_stride = nkc * 64; fa.out_stride = 512;
            if (!dsp(ctx, dec_attn_kernel(), n, 2, 1, 128, 1, 1,
                     (rvs_buf[]){ds->q_rot, keys_i, vals_i, ds->ao}, 4, &fa, sizeof(fa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        if (!dec_linear(ctx, dw->blk[i].out_w, dw->blk[i].out_b, 1, 512, 512, ds->ao, ds->ao2, n, np, err, err_size)) return 0;
        if (!add_n(ctx, ds->x, ds->ao2, ds->x, n * 512, err, err_size)) return 0;
        if (!rms_f16(ctx, ds->x, dw->blk[i].ff_norm, ds->hn, n, 512, err, err_size)) return 0;
        if (!gu_swiglu(ctx, ds->hn, dw->blk[i].gu_w, ds->act, n, np, err, err_size)) return 0;
        if (!dec_linear(ctx, dw->blk[i].down_w, ds->hn, 0, 512, 1408, ds->act, ds->ff, n, np, err, err_size)) return 0;
        if (!add_n(ctx, ds->x, ds->ff, ds->x, n * 512, err, err_size)) return 0;
    }
    dsnap_tok(ctx, ds->x, "cond_hidden");
    TRY(rvs_submit(ctx));
    return 1;
}

// ---------------------------------------------------------------- stream

int rvs_dec_begin_stream(rvs_ctx *ctx, rvs_dec_weights *dw, rvs_dec_state *ds,
                         int start_slot, int end_slot, char *err, size_t err_size) {
    (void)dw;
    uint32_t n = (uint32_t)ds->n, nkc = (uint32_t)ds->nkc, nkp = (uint32_t)ds->nkp;
    ds->cur_start = start_slot; ds->cur_end = end_slot;
    ds->same_cond = start_slot == end_slot;
    ds->frame = 0; ds->has_prev = 0;
    size_t kstride_b = (size_t)2 * nkc * 64 * 2, vstride_b = (size_t)2 * 64 * nkc * 2;
    TRY(rvs_begin(ctx));
    for (int b = 0; b < RVS_DEC_LAYERS; b++) {
        rvs_buf sk = rvs_buf_view(ds->cond[start_slot].keys, kstride_b * b, kstride_b);
        rvs_buf ek = rvs_buf_view(ds->cond[end_slot].keys, kstride_b * b, kstride_b);
        rvs_buf sv = rvs_buf_view(ds->cond[start_slot].vals, vstride_b * b, vstride_b);
        rvs_buf ev = rvs_buf_view(ds->cond[end_slot].vals, vstride_b * b, vstride_b);
        uint32_t total = 2 * n * 64;
        for (int plane = 0; plane < (ds->same_cond ? 1 : 2); plane++) {
            struct rvs_dec_copy_args ca = { n, nkc, nkp, (uint32_t)plane };
            rvs_buf src_k = plane == 0 ? sk : ek;
            rvs_buf src_v = plane == 0 ? sv : ev;
            if (!dsp(ctx, "rvs_dec_copy_cond_keys_f16", (total + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){src_k, ds->k_all[b]}, 2, &ca, sizeof(ca))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (!dsp(ctx, "rvs_dec_copy_cond_keys_f16", (total + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){src_v, ds->v_t[b]}, 2, &ca, sizeof(ca))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        {
            size_t vstride_h = (size_t)2 * nkc * 64;
            rvs_buf sv0 = rvs_buf_view(ds->cond[start_slot].vals, (size_t)b * vstride_h * 2, vstride_h * 2);
            rvs_buf sv1 = rvs_buf_view(ds->cond[end_slot].vals, (size_t)b * vstride_h * 2, vstride_h * 2);
            if (!dec_tc128_enabled()) {
                if (!pack_vblk(ctx, ds, b, 0, sv0, nkc * 64, 64, err, err_size)) return 0;
                if (!ds->same_cond && !pack_vblk(ctx, ds, b, 1, sv1, nkc * 64, 64, err, err_size)) return 0;
            }
        }
    }
    TRY(rvs_submit(ctx));
    return 1;
}

// ---------------------------------------------------------------- decode step

int rvs_dec_step(rvs_ctx *ctx, rvs_dec_weights *dw, rvs_dec_state *ds, int H, int W,
                 rvs_buf lr_native_f32, rvs_buf out_f32, char *err, size_t err_size) {
    const int Hp = ds->Hp, Wp = ds->Wp, th = ds->th, tw = ds->tw;
    const uint32_t n = (uint32_t)ds->n, np = (uint32_t)ds->np, nkp = (uint32_t)ds->nkp;
    int has_prev = ds->frame > 0;
    ds->has_prev = has_prev;
    prof_on = getenv("RVS_PROF") != NULL;
    prof_last = rvs_seconds();

    TRY(rvs_begin(ctx));
    /* cast lr to f16 + bicubic x4 */
    {
        uint32_t cnt = (uint32_t)(Hp * Wp * 3);
        if (!dsp(ctx, "rvs_cast_f32_f16", (cnt + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){lr_native_f32, ds->lr_f16}, 2, &cnt, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        uint32_t upc = (uint32_t)((size_t)(4 * Hp) * (4 * Wp) * 3);
        if (!dsp(ctx, "rvs_bicubic_x4_f32_f16", (upc + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){lr_native_f32, ds->bic}, 2, &ds->upa, sizeof(ds->upa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    /* lr_encoder convs */
    {
        struct rvs_conv2d_args ca = { (uint32_t)Hp, (uint32_t)Wp, 3, 64, 3, 3, 2, 1 };
        uint32_t total = (uint32_t)((Hp / 2) * (Wp / 2) * 64);
        if (!dsp(ctx, "rvs_conv2d_f16", (total + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){ds->lr_f16, dw->lr_w[0], dw->lr_b[0], ds->c0}, 4, &ca, sizeof(ca))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!silu_n(ctx, ds->c0, ds->c0, total, err, err_size)) return 0;
        total = n * 128;
        struct rvs_im2col_f16_args cb = { (uint32_t)(Hp / 2), (uint32_t)(Wp / 2), 64, 3, 3, 2, 1 };
        if (!dsp(ctx, "rvs_im2col_f16", n, 1, 1, 256, 1, 1,
                 (rvs_buf[]){ds->c0, ds->im2col}, 2, &cb, sizeof(cb))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!rvs_f16_linear(ctx, dw->lr_w[1], dw->lr_b[1], 1, 128, 128, 576, ds->im2col, ds->c1, n, np, 0)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!silu_n(ctx, ds->c1, ds->c1, total, err, err_size)) return 0;
        struct rvs_im2col_f16_args cc = { (uint32_t)th, (uint32_t)tw, 128, 3, 3, 1, 1 };
        if (!dsp(ctx, "rvs_im2col_f16", n, 1, 1, 256, 1, 1,
                 (rvs_buf[]){ds->c1, ds->im2col}, 2, &cc, sizeof(cc))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!rvs_f16_linear(ctx, dw->lr_w[2], dw->lr_b[2], 1, 128, 128, 1152, ds->im2col, ds->c2, n, np, 0)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!silu_n(ctx, ds->c2, ds->c2, total, err, err_size)) return 0;
        if (!rvs_f16_linear(ctx, dw->lr_w[3], dw->lr_b[3], 1, 512, 512, 128, ds->c2, ds->c3, n, np, 0)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    if (!rms_f16(ctx, ds->c3, dw->lr_norm, ds->x, n, 512, err, err_size)) return 0;
    {
        struct rvs_binary_args ba = { n, 512 };
        if (!dsp(ctx, "rvs_add_vec_f16", (512 + 255) / 256, n, 1, 256, 1, 1,
                 (rvs_buf[]){ds->x, dw->video_type_emb, ds->x}, 3, &ba, sizeof(ba))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    dsnap_tok(ctx, ds->x, "dec_tokens");
    prof_mark(ctx, 0);
    uint32_t wk0[4] = {48, 48, 24, 24}, wk1[4] = {48, 48, 24, 24};
    uint32_t active = has_prev ? 0xFu : (ds->same_cond ? 0x9u : 0xBu);
    int tc128 = dec_tc128_enabled();
    for (int b = 0; b < RVS_DEC_LAYERS; b++) {
        /* hn holds rmsnorm(x, blk[b].anorm): computed here for b==0, fused at the end
           of the previous layer (add_rmsnorm) for b>0. */
        if (b == 0) {
            if (!rms_f16(ctx, ds->x, dw->blk[0].anorm, ds->hn, n, 512, err, err_size)) return 0;
        }
        if (!dec_linear(ctx, dw->blk[b].q_w, dw->blk[b].q_b, 1, 512, 512, ds->hn, ds->qraw, n, np, err, err_size)) return 0;
        if (b == 0 || b == 9) {
            dsnap_tok(ctx, ds->qraw, b == 0 ? "dec_b0_q" : "dec_b9_q");
        }
        {
            int v2 = tc128 && dec_v2_enabled();
            struct rvs_dec_rope_q_args rq = { n, np, (uint32_t)tw, 0,
                                              (uint32_t)(v2 ? 2 : tc128),
                                              (uint32_t)(v2 ? 8 : RVS_DEC_QH),
                                              (uint32_t)(v2 ? 8 : RVS_DEC_QW),
                                              (uint32_t)(v2 ? ds->ntx8 : ds->ntx),
                                              (uint32_t)(v2 ? ds->nty8 : ds->nty),
                                              (uint32_t)(v2 ? (size_t)ds->tiles8 * 128 : (size_t)ds->qtiles * 128) };
            if (!dsp(ctx, "rvs_dec_rope_q_f16", n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->qraw, dw->rope_inv, ds->q_rot}, 3, &rq, sizeof(rq))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        if (!dec_linear(ctx, dw->blk[b].k_w, dw->blk[b].k_b, 1, 128, 512, ds->hn, ds->kraw, n, np, err, err_size)) return 0;
        if (tc128) {
            /* Fused rmsnorm + RoPE + plane write + prevK update (single kernel). */
            struct rvs_dec_kp_args kp = { n, nkp, (uint32_t)tw, (uint32_t)has_prev };
            if (!dsp(ctx, "rvs_dec_k_norm_rope_planes_f16", n, 1, 1, 64, 1, 1,
                     (rvs_buf[]){ds->kraw, dw->blk[b].knorm, ds->prevK[b], dw->rope_inv, ds->k_all[b]}, 5, &kp, sizeof(kp))) {
                snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
            }
            if (!dec_linear(ctx, dw->blk[b].v_w, dw->blk[b].v_b, 1, 128, 512, ds->hn, ds->kraw, n, np, err, err_size)) return 0;
            struct rvs_dec_vplanes_args vp = { n, nkp, (uint32_t)has_prev };
            if (!dsp(ctx, "rvs_dec_v_norm_planes_f16", n, 1, 1, 64, 1, 1,
                     (rvs_buf[]){ds->kraw, dw->blk[b].vnorm, ds->prevV[b], ds->v_t[b]}, 4, &vp, sizeof(vp))) {
                snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
            }
        } else {
            if (!rms_f16(ctx, ds->kraw, dw->blk[b].knorm, ds->ck_n, 2 * n, 64, err, err_size)) return 0;
            if (!dec_linear(ctx, dw->blk[b].v_w, dw->blk[b].v_b, 1, 128, 512, ds->hn, ds->kraw, n, np, err, err_size)) return 0;
            if (!rms_f16(ctx, ds->kraw, dw->blk[b].vnorm, ds->cv_n, 2 * n, 64, err, err_size)) return 0;
            struct rvs_dec_kp_args kp = { n, nkp, (uint32_t)tw, (uint32_t)has_prev };
            if (!dsp(ctx, "rvs_dec_k_planes_f16", n, 2, 1, 32, 1, 1,
                     (rvs_buf[]){ds->ck_n, ds->prevK[b], dw->rope_inv, ds->k_all[b]}, 4, &kp, sizeof(kp))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            struct rvs_dec_vplanes_args vp = { n, nkp, (uint32_t)has_prev };
            if (!dsp(ctx, "rvs_dec_v_planes_f16", (2 * n * 64 + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->cv_n, ds->prevV[b], ds->v_t[b]}, 3, &vp, sizeof(vp))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (!pack_vblk(ctx, ds, b, 3, ds->cv_n, 64, 128, err, err_size)) return 0;
            if (has_prev && !pack_vblk(ctx, ds, b, 2, ds->prevV[b], 64, 128, err, err_size)) return 0;
            uint32_t ccnt = n * 128;
            if (!dsp(ctx, "rvs_copy_f16", (ccnt + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->ck_n, ds->prevK[b]}, 2, &ccnt, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (!dsp(ctx, "rvs_copy_f16", (ccnt + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->cv_n, ds->prevV[b]}, 2, &ccnt, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        prof_mark(ctx, 1);
        if (tc128) {
            int v2 = dec_v2_enabled();
            struct rvs_dec_tc128_args ta;
            memset(&ta, 0, sizeof(ta));
            ta.n = n; ta.np = np; ta.nkp = nkp; ta.nb = (uint32_t)ds->nb;
            ta.tw = (uint32_t)tw; ta.th = (uint32_t)th;
            ta.nplanes = 4; ta.active_mask = active;
            for (int pp = 0; pp < 4; pp++) { ta.win0[pp] = wk0[pp]; ta.win1[pp] = wk1[pp]; }
            ta.k_group_stride = nkp * 64; ta.out_stride = 512;
            ta.qtiles = (uint32_t)(v2 ? ds->tiles8 : ds->qtiles);
            ta.qh = (uint32_t)(v2 ? 8 : RVS_DEC_QH); ta.qw = (uint32_t)(v2 ? 8 : RVS_DEC_QW);
            ta.ntx = (uint32_t)(v2 ? ds->ntx8 : ds->ntx);
            ta.nty = (uint32_t)(v2 ? ds->nty8 : ds->nty);
            ta.v_group_stride = nkp * 64;
            /* V is read token-major from v_t (no vblk packing needed). */
            if (!dsp(ctx, v2 ? "rvs_dec_tc128_attn_v2_f16" : "rvs_dec_tc128_attn_f16",
                     ta.qtiles, v2 ? 4 : 2, v2 ? 1 : 4, 256, 1, 1,
                     (rvs_buf[]){ds->q_rot, ds->k_all[b], ds->v_t[b], ds->ao, ds->tc_s, ds->tc_meta}, 6, &ta, sizeof(ta))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        } else {
            struct rvs_dec_fused_args fa;
            memset(&fa, 0, sizeof(fa));
            fa.n = n; fa.np = np; fa.nkp = nkp; fa.tw = (uint32_t)tw; fa.th = (uint32_t)th;
            fa.nplanes = 4; fa.active_mask = active;
            for (int pp = 0; pp < 4; pp++) { fa.win0[pp] = wk0[pp]; fa.win1[pp] = wk1[pp]; }
            fa.k_group_stride = nkp * 64; fa.v_group_stride = nkp * 64; fa.out_stride = 512;
            if (!dsp(ctx, dec_attn_kernel(), n, 2, 1, 128, 1, 1,
                     (rvs_buf[]){ds->q_rot, ds->k_all[b], ds->v_t[b], ds->ao}, 4, &fa, sizeof(fa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        }
        prof_mark(ctx, 2);
        if (!dec_linear(ctx, dw->blk[b].out_w, dw->blk[b].out_b, 1, 512, 512, ds->ao, ds->ao2, n, np, err, err_size)) return 0;
        {
            /* x += ao2; hn = rmsnorm(x, ff_norm) fused. */
            struct rvs_addnorm_args an = { n, 512, 1e-5f };
            if (!dsp(ctx, "rvs_add_rmsnorm_f16", n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->x, ds->ao2, dw->blk[b].ff_norm, ds->x, ds->hn}, 5, &an, sizeof(an))) {
                snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
            }
        }
        if (!gu_swiglu(ctx, ds->hn, dw->blk[b].gu_w, ds->act, n, np, err, err_size)) return 0;
        if (!dec_linear(ctx, dw->blk[b].down_w, ds->hn, 0, 512, 1408, ds->act, ds->ff, n, np, err, err_size)) return 0;
        if (b + 1 < RVS_DEC_LAYERS) {
            /* x += ff; hn = rmsnorm(x, blk[b+1].anorm) fused for the next layer. */
            struct rvs_addnorm_args an = { n, 512, 1e-5f };
            if (!dsp(ctx, "rvs_add_rmsnorm_f16", n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ds->x, ds->ff, dw->blk[b + 1].anorm, ds->x, ds->hn}, 5, &an, sizeof(an))) {
                snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
            }
        } else {
            if (!add_n(ctx, ds->x, ds->ff, ds->x, n * 512, err, err_size)) return 0;
        }
        if (b == 0 || b == 9) dsnap_tok(ctx, ds->x, b == 0 ? "dec_b0_out" : "dec_b9_out");
        prof_mark(ctx, 3);
    }
    /* spatial head + pixel shuffle residual */
    if (!dec_linear(ctx, dw->sh_w, dw->sh_b, 1, 1024, 512, ds->x, ds->sh1, n, np, err, err_size)) return 0;
    if (!silu_n(ctx, ds->sh1, ds->sh2, n * 1024, err, err_size)) return 0;
    if (!dec_linear(ctx, dw->res_w, dw->res_b, 1, 768, 1024, ds->sh2, ds->px, n, np, err, err_size)) return 0;
    {
        struct rvs_dec_out_args oa = { (uint32_t)H, (uint32_t)W, (uint32_t)Wp, (uint32_t)th, (uint32_t)tw };
        uint32_t total = (uint32_t)((size_t)H * 4 * W * 4 * 3);
        if (!dsp(ctx, "rvs_dec_out_f32", (total + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){ds->px, ds->bic, out_f32}, 3, &oa, sizeof(oa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        dsnap_f(ctx, ds->bic, "dec_bicubic", (size_t)(4 * H) * (4 * W) * 3, 0);
        dsnap_f(ctx, ds->px, "dec_px", (size_t)n * 768, 0);
        dsnap_f(ctx, out_f32, "dec_out", (size_t)H * 4 * W * 4 * 3, 1);
    }
    TRY(rvs_submit(ctx));
    if (prof_on) {
        double now = rvs_seconds();
        prof_acc[4] += now - prof_last;
        fprintf(stderr, "[prof] embed %.3f prep %.3f attn %.3f post %.3f head %.3f\n",
                prof_acc[0], prof_acc[1], prof_acc[2], prof_acc[3], prof_acc[4]);
        memset(prof_acc, 0, sizeof(prof_acc));
    }
    ds->frame++;
    return 1;
}
