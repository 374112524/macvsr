#include "rvs_gen.h"
#include "rvs_util.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TRY(x) do { if (!(x)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; } } while (0)

struct rvs_gen_state {
    int Hp, Wp, h, w, ph, pw, n, np, nkpad;
    int ntx, nty, qtiles, tc_attn, kv_i8;
    int L1, Mp1;
    int frame;
    rvs_upsample_args upa;
    rvs_buf lr_native, noise, z, up;
    rvs_buf lq_unshuf, lq_c1, lq_c1n, lq_im2col, lq_c2, lq_c2n, lqt;
    rvs_buf patch_x, patch_o, x, buf_a, buf_b, qn, kt, vt, sa, ffb;
    rvs_buf qx, xs, q_rot, k_rot, scores, P, yproj, pred, vt_compact, v_tmp;
    int dbg; rvs_buf dbgbuf[16];
};

#define ALLOC(dst, bytes) do { (dst) = rvs_buf_new(ctx, (bytes), 1); if (!(dst).mtl) { snprintf(err, err_size, "alloc %s (%zu) failed", #dst, (size_t)(bytes)); goto fail; } } while (0)
#define ALLOCT(dst, bytes) do { (dst) = rvs_buf_new(ctx, (bytes), 1); if (!(dst).mtl) { snprintf(err, err_size, "alloc %s (%zu) failed", #dst, (size_t)(bytes)); return 0; } } while (0)

// ---------------------------------------------------------------- weight loading

typedef struct { const uint16_t *src; int N, K, Npad; int8_t *q; float *sc; } quant_job;
static void quant_row_fn(void *vp, int row) {
    quant_job *p = (quant_job *)vp;
    if (row >= p->N) {
        p->sc[row] = 1.0f;
        memset(p->q + (size_t)row * p->K, 0, (size_t)p->K);
        return;
    }
    const uint16_t *w = p->src + (size_t)row * p->K;
    float amax = 0.0f;
    for (int k = 0; k < p->K; k++) {
        float v = fabsf(rvs_bf16_to_f32(w[k]));
        if (v > amax) amax = v;
    }
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f / 127.0f;
    float inv = amax > 0.0f ? 127.0f / amax : 127.0f;
    p->sc[row] = scale;
    int8_t *qr = p->q + (size_t)row * p->K;
    for (int k = 0; k < p->K; k++) {
        int v = (int)rintf(rvs_bf16_to_f32(w[k]) * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        qr[k] = (int8_t)v;
    }
}

static int load_wlin(rvs_ctx *ctx, const rvs_st_file *st, const char *prefix,
                     uint32_t N, uint32_t K, int w8, int from_w8file, rvs_wlin *out,
                     char *err, size_t err_size) {
    char key[256];
    memset(out, 0, sizeof(*out));
    out->N = N; out->K = K;
    if (from_w8file) {
        uint32_t Npad = RVS_ROUND_UP(N, 128);
        out->Npad = Npad;
        snprintf(key, sizeof(key), "%s.weight.i8", prefix);
        const rvs_st_entry *qe = rvs_st_find(st, key);
        if (!qe || qe->dtype != RVS_DT_I8 || qe->nbytes < (size_t)Npad * K) {
            snprintf(err, err_size, "w8 file missing/short int8 weight %s", key);
            return 0;
        }
        out->q = rvs_buf_from_bytes(ctx, rvs_st_data(st, qe), (size_t)Npad * K);
        if (!out->q.mtl) { snprintf(err, err_size, "alloc %s failed", key); return 0; }
        snprintf(key, sizeof(key), "%s.scales", prefix);
        const rvs_st_entry *se = rvs_st_find(st, key);
        if (!se || se->dtype != RVS_DT_F32 || se->nbytes < (size_t)Npad * 4) {
            snprintf(err, err_size, "w8 file missing/short scales %s", key);
            return 0;
        }
        out->scales = rvs_buf_from_bytes(ctx, rvs_st_data(st, se), (size_t)Npad * 4);
        if (!out->scales.mtl) { snprintf(err, err_size, "alloc %s failed", key); return 0; }
        snprintf(key, sizeof(key), "%s.bias", prefix);
        const rvs_st_entry *be0 = rvs_st_find(st, key);
        out->bias = rvs_buf_new(ctx, be0 ? (size_t)N * 2 : 16, 1);
        if (!out->bias.mtl) { snprintf(err, err_size, "alloc bias %s failed", prefix); return 0; }
        if (be0) {
            if (be0->dtype != RVS_DT_BF16 || be0->nbytes < (size_t)N * 2) { snprintf(err, err_size, "bias %s bad", key); return 0; }
            memcpy(rvs_buf_ptr(out->bias), rvs_st_data(st, be0), (size_t)N * 2);
            out->has_bias = 1;
        }
        return 1;
    }
    snprintf(key, sizeof(key), "%s.weight", prefix);
    const rvs_st_entry *we = rvs_st_find(st, key);
    if (!we || we->dtype != RVS_DT_BF16) {
        snprintf(err, err_size, "missing/unsupported weight %s", key);
        return 0;
    }
    if (we->nbytes < (size_t)N * K * 2) {
        snprintf(err, err_size, "weight %s too small (%zu < %zu)", key, we->nbytes, (size_t)N * K * 2);
        return 0;
    }
    if (w8) {
        uint32_t Npad = RVS_ROUND_UP(N, 128);
        out->Npad = Npad;
        out->q = rvs_buf_new(ctx, (size_t)Npad * K, 1);
        out->scales = rvs_buf_new(ctx, (size_t)Npad * 4, 1);
        if (!out->q.mtl || !out->scales.mtl) {
            snprintf(err, err_size, "alloc w8 weight %s failed", prefix);
            return 0;
        }
        quant_job job = { (const uint16_t *)rvs_st_data(st, we), (int)N, (int)K, (int)Npad,
                          (int8_t *)rvs_buf_ptr(out->q), (float *)rvs_buf_ptr(out->scales) };
        int nt = 8;
        rvs_parallel_rows((int)Npad, nt, quant_row_fn, &job);
    } else {
        uint32_t Npad = RVS_ROUND_UP(N, 64);
        out->Npad = Npad;
        out->wbf = rvs_buf_new(ctx, (size_t)Npad * K * 2, 1);
        if (!out->wbf.mtl) {
            snprintf(err, err_size, "alloc bf16 weight %s failed", prefix);
            return 0;
        }
        memcpy(rvs_buf_ptr(out->wbf), rvs_st_data(st, we), (size_t)N * K * 2);
    }
    /* bias */
    snprintf(key, sizeof(key), "%s.bias", prefix);
    const rvs_st_entry *be = rvs_st_find(st, key);
    out->bias = rvs_buf_new(ctx, be ? (size_t)N * 2 : 16, 1);
    if (!out->bias.mtl) { snprintf(err, err_size, "alloc bias %s failed", prefix); return 0; }
    if (be) {
        if (be->nbytes < (size_t)N * 2) { snprintf(err, err_size, "bias %s too small", key); return 0; }
        memcpy(rvs_buf_ptr(out->bias), rvs_st_data(st, be), (size_t)N * 2);
        out->has_bias = 1;
    }
    return 1;
}

static int load_bf16_copy(rvs_ctx *ctx, const rvs_st_file *st, const char *name,
                          size_t elems, rvs_buf *out, char *err, size_t err_size) {
    const rvs_st_entry *e = rvs_st_find(st, name);
    if (!e || e->dtype != RVS_DT_BF16) {
        snprintf(err, err_size, "missing bf16 tensor %s", name);
        return 0;
    }
    if (e->nbytes < elems * 2) {
        snprintf(err, err_size, "tensor %s too small (%zu < %zu)", name, e->nbytes, elems * 2);
        return 0;
    }
    *out = rvs_buf_new(ctx, elems * 2, 1);
    if (!out->mtl) { snprintf(err, err_size, "alloc %s failed", name); return 0; }
    memcpy(rvs_buf_ptr(*out), rvs_st_data(st, e), elems * 2);
    return 1;
}

static int gen_linear(rvs_ctx *ctx, rvs_gen_weights *gw, const rvs_wlin *w,
                      rvs_buf x, rvs_buf qx, rvs_buf xs, rvs_buf out,
                      uint32_t M, uint32_t Mp, int gelu, char *err, size_t err_size) {
    int ok;
    if (gw->w8)
        ok = rvs_w8_linear(ctx, &w->q, &w->scales, &w->bias, w->has_bias, w->N, w->Npad, w->K,
                           x, qx, xs, out, M, Mp, gelu);
    else
        ok = rvs_bf16_linear(ctx, w->wbf, w->bias, w->has_bias, w->N, w->Npad, w->K, x, out, M, Mp, gelu);
    if (!ok) snprintf(err, err_size, "%s", rvs_ctx_error(ctx));
    return ok;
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

/* Optional phase timing. The explicit submissions are only used under RVS_PROF. */
/* Fused TensorOps cross-attention: ~5% off the generator, but it reorders the
 * softmax accumulation (49-51 dB vs the reference path), so it stays opt-in. */
static int gen_cross_tc_enabled(void) {
    const char *e = getenv("RVS_GEN_CROSS");
    return e && !strcmp(e, "tc");
}

static int gen_tc128_requested(void) {
    const char *e = getenv("RVS_GEN_ATTN");
    return !(e && !strcmp(e, "dense"));
}

static int gen_prof_on;
static double gen_prof_acc[8], gen_prof_last;
static void gen_prof_mark(rvs_ctx *ctx, int slot) {
    if (!gen_prof_on) return;
    if (!rvs_submit(ctx)) return;
    double now = rvs_seconds();
    gen_prof_acc[slot] += now - gen_prof_last;
    gen_prof_last = now;
}

// ---------------------------------------------------------------- load + prepare

// ---------------------------------------------------------------- int8-only weight file export

typedef struct { rvs_st_out_entry *v; int n, cap; } ent_list;
static int ent_add(ent_list *l, const char *name, int dtype, int ndim, const int64_t *shape,
                   const void *data, size_t nbytes) {
    if (l->n == l->cap) {
        int nc = l->cap ? l->cap * 2 : 256;
        rvs_st_out_entry *nv = (rvs_st_out_entry *)realloc(l->v, (size_t)nc * sizeof(*nv));
        if (!nv) return 0;
        l->v = nv; l->cap = nc;
    }
    rvs_st_out_entry *e = &l->v[l->n++];
    memset(e, 0, sizeof(*e));
    e->name = strdup(name);
    e->dtype = dtype; e->ndim = ndim;
    for (int i = 0; i < ndim && i < 4; i++) e->shape[i] = shape[i];
    e->data = data; e->nbytes = nbytes;
    return e->name != NULL;
}
static int ent_add_wlin(ent_list *l, const char *prefix, const rvs_wlin *w) {
    char nm[256];
    int64_t sh2[2] = { w->Npad, w->K }, sh1[1] = { w->Npad };
    snprintf(nm, sizeof(nm), "%s.weight.i8", prefix);
    if (!ent_add(l, nm, RVS_DT_I8, 2, sh2, rvs_buf_ptr(w->q), (size_t)w->Npad * w->K)) return 0;
    snprintf(nm, sizeof(nm), "%s.scales", prefix);
    if (!ent_add(l, nm, RVS_DT_F32, 1, sh1, rvs_buf_ptr(w->scales), (size_t)w->Npad * 4)) return 0;
    if (w->has_bias) {
        int64_t shb[1] = { w->N };
        snprintf(nm, sizeof(nm), "%s.bias", prefix);
        if (!ent_add(l, nm, RVS_DT_BF16, 1, shb, rvs_buf_ptr(w->bias), (size_t)w->N * 2)) return 0;
    }
    return 1;
}
static int ent_add_bf16(ent_list *l, const char *name, const void *data, size_t elems) {
    int64_t sh[1] = { (int64_t)elems };
    return ent_add(l, name, RVS_DT_BF16, 1, sh, data, elems * 2);
}

static int write_w8_file(rvs_gen_weights *gw, const rvs_st_file *st, const char *outpath,
                         char *err, size_t err_size) {
    ent_list l;
    memset(&l, 0, sizeof(l));
    int ok = 0;
    char nm[256];
    /* embedder / lq linears */
    if (!ent_add_wlin(&l, "condition_embedder.text_embedder.linear_1", &gw->text_l1)) goto done;
    if (!ent_add_wlin(&l, "condition_embedder.text_embedder.linear_2", &gw->text_l2)) goto done;
    if (!ent_add_wlin(&l, "condition_embedder.time_embedder.linear_1", &gw->time_l1)) goto done;
    if (!ent_add_wlin(&l, "condition_embedder.time_embedder.linear_2", &gw->time_l2)) goto done;
    if (!ent_add_wlin(&l, "condition_embedder.time_proj", &gw->time_proj)) goto done;
    if (!ent_add_wlin(&l, "lq_proj.conv1", &gw->lq_conv1)) goto done;
    if (!ent_add_wlin(&l, "lq_proj.conv2", &gw->lq_conv2)) goto done;
    if (!ent_add_wlin(&l, "lq_proj.out_proj", &gw->lq_out)) goto done;
    /* small bf16 tensors */
    if (!ent_add_bf16(&l, "lq_proj.norm1.weight", rvs_buf_ptr(gw->lq_norm1), 768)) goto done;
    if (!ent_add_bf16(&l, "lq_proj.norm2.weight", rvs_buf_ptr(gw->lq_norm2), 3072)) goto done;
    if (!ent_add_bf16(&l, "patch_embedding.weight", rvs_buf_ptr(gw->patch_w), (size_t)3072 * 192)) goto done;
    if (!ent_add_bf16(&l, "patch_embedding.bias", rvs_buf_ptr(gw->patch_b), 3072)) goto done;
    if (!ent_add_bf16(&l, "proj_out.weight", rvs_buf_ptr(gw->proj_w), (size_t)192 * 3072)) goto done;
    if (!ent_add_bf16(&l, "proj_out.bias", rvs_buf_ptr(gw->proj_b), 192)) goto done;
    /* model scale_shift_table from the source checkpoint */
    {
        const rvs_st_entry *te = rvs_st_find(st, "scale_shift_table");
        if (!te || te->nbytes < (size_t)2 * 3072 * 2) { snprintf(err, err_size, "scale_shift_table missing in source"); goto done; }
        int64_t sh[2] = { 2, 3072 };
        if (!ent_add(&l, "scale_shift_table", RVS_DT_BF16, 2, sh, rvs_st_data(st, te), (size_t)2 * 3072 * 2)) goto done;
    }
    for (int i = 0; i < RVS_GEN_LAYERS; i++) {
        static const struct { const char *suffix; int which; } lin[10] = {
            {"attn1.to_q", 0}, {"attn1.to_k", 1}, {"attn1.to_v", 2}, {"attn1.to_out.0", 3},
            {"attn2.to_q", 4}, {"attn2.to_k", 5}, {"attn2.to_v", 6}, {"attn2.to_out.0", 7},
            {"ffn.net.0.proj", 8}, {"ffn.net.2", 9},
        };
        const rvs_wlin *ws[10] = { &gw->blk[i].a1q, &gw->blk[i].a1k, &gw->blk[i].a1v, &gw->blk[i].a1o,
                                   &gw->blk[i].a2q, &gw->blk[i].a2k, &gw->blk[i].a2v, &gw->blk[i].a2o,
                                   &gw->blk[i].ff1, &gw->blk[i].ff2 };
        for (int j = 0; j < 10; j++) {
            snprintf(nm, sizeof(nm), "blocks.%d.%s", i, lin[j].suffix);
            if (!ent_add_wlin(&l, nm, ws[j])) goto done;
        }
        snprintf(nm, sizeof(nm), "blocks.%d.attn1.norm_q.weight", i);
        if (!ent_add_bf16(&l, nm, rvs_buf_ptr(gw->blk[i].a1_nq), 3072)) goto done;
        snprintf(nm, sizeof(nm), "blocks.%d.attn1.norm_k.weight", i);
        if (!ent_add_bf16(&l, nm, rvs_buf_ptr(gw->blk[i].a1_nk), 3072)) goto done;
        snprintf(nm, sizeof(nm), "blocks.%d.attn2.norm_q.weight", i);
        if (!ent_add_bf16(&l, nm, rvs_buf_ptr(gw->blk[i].a2_nq), 3072)) goto done;
        snprintf(nm, sizeof(nm), "blocks.%d.attn2.norm_k.weight", i);
        if (!ent_add_bf16(&l, nm, rvs_buf_ptr(gw->blk[i].a2_nk), 3072)) goto done;
        snprintf(nm, sizeof(nm), "blocks.%d.norm2.weight", i);
        if (!ent_add_bf16(&l, nm, rvs_buf_ptr(gw->blk[i].norm2_w), 3072)) goto done;
        snprintf(nm, sizeof(nm), "blocks.%d.norm2.bias", i);
        if (!ent_add_bf16(&l, nm, rvs_buf_ptr(gw->blk[i].norm2_b), 3072)) goto done;
        snprintf(nm, sizeof(nm), "blocks.%d.scale_shift_table", i);
        const rvs_st_entry *te = rvs_st_find(st, nm);
        if (!te || te->nbytes < (size_t)6 * 3072 * 2) { snprintf(err, err_size, "%s missing in source", nm); goto done; }
        int64_t sh[2] = { 6, 3072 };
        if (!ent_add(&l, nm, RVS_DT_BF16, 2, sh, rvs_st_data(st, te), (size_t)6 * 3072 * 2)) goto done;
    }
    if (!rvs_st_write_safetensors(outpath, l.v, l.n, err, err_size)) goto done;
    ok = 1;
done:
    for (int i = 0; i < l.n; i++) free((void *)l.v[i].name);
    free(l.v);
    return ok;
}

int rvs_gen_load(rvs_ctx *ctx, rvs_gen_weights *gw, const char *weights_dir, int w8,
                 char *err, size_t err_size) {
    memset(gw, 0, sizeof(*gw));
    gw->w8 = w8;
    char path[1024], w8path[1024], errtmp[512] = {0};
    int from_w8file = 0;
    rvs_st_file st, pst;
    memset(&st, 0, sizeof(st));
    memset(&pst, 0, sizeof(pst));
    int write_w8 = w8 && getenv("RVS_WRITE_W8") != NULL;
    const char *wf_env = getenv("RVS_W8_FILE");
    if (wf_env) snprintf(w8path, sizeof(w8path), "%s", wf_env);
    else snprintf(w8path, sizeof(w8path), "%s/generator_w8a8.safetensors", weights_dir);
    if (w8 && !write_w8 && access(w8path, R_OK) == 0) {
        if (!rvs_st_open(&st, w8path, errtmp, sizeof(errtmp))) {
            snprintf(err, err_size, "open %s: %s", w8path, errtmp);
            return 0;
        }
        from_w8file = 1;
        fprintf(stderr, "[gen] loading int8-only weights: %s\n", w8path);
    } else {
        if (wf_env) { snprintf(err, err_size, "RVS_W8_FILE not readable: %s", wf_env); return 0; }
        snprintf(path, sizeof(path), "%s/generator_bf16.safetensors", weights_dir);
        if (!rvs_st_open(&st, path, errtmp, sizeof(errtmp))) {
            snprintf(err, err_size, "open %s: %s", path, errtmp);
            return 0;
        }
    }
    snprintf(path, sizeof(path), "%s/prompt_bf16.safetensors", weights_dir);
    if (!rvs_st_open(&pst, path, errtmp, sizeof(errtmp))) {
        snprintf(err, err_size, "open %s: %s", path, errtmp);
        rvs_st_close(&st);
        return 0;
    }
    double t0 = rvs_seconds();
    /* condition embedder */
    if (!load_wlin(ctx, &st, "condition_embedder.text_embedder.linear_1", 3072, 4096, w8, from_w8file, &gw->text_l1, err, err_size)) goto fail;
    if (!load_wlin(ctx, &st, "condition_embedder.text_embedder.linear_2", 3072, 3072, w8, from_w8file, &gw->text_l2, err, err_size)) goto fail;
    if (!load_wlin(ctx, &st, "condition_embedder.time_embedder.linear_1", 3072, 256, w8, from_w8file, &gw->time_l1, err, err_size)) goto fail;
    if (!load_wlin(ctx, &st, "condition_embedder.time_embedder.linear_2", 3072, 3072, w8, from_w8file, &gw->time_l2, err, err_size)) goto fail;
    if (!load_wlin(ctx, &st, "condition_embedder.time_proj", 18432, 3072, w8, from_w8file, &gw->time_proj, err, err_size)) goto fail;
    /* lq_proj */
    if (!load_wlin(ctx, &st, "lq_proj.conv1", 768, 768, w8, from_w8file, &gw->lq_conv1, err, err_size)) goto fail;
    if (!load_wlin(ctx, &st, "lq_proj.conv2", 3072, 6912, w8, from_w8file, &gw->lq_conv2, err, err_size)) goto fail;
    if (!load_wlin(ctx, &st, "lq_proj.out_proj", 3072, 3072, w8, from_w8file, &gw->lq_out, err, err_size)) goto fail;
    if (!load_bf16_copy(ctx, &st, "lq_proj.norm1.weight", 768, &gw->lq_norm1, err, err_size)) goto fail;
    if (!load_bf16_copy(ctx, &st, "lq_proj.norm2.weight", 3072, &gw->lq_norm2, err, err_size)) goto fail;
    if (!load_bf16_copy(ctx, &st, "patch_embedding.weight", (size_t)3072 * 192, &gw->patch_w, err, err_size)) goto fail;
    if (!load_bf16_copy(ctx, &st, "patch_embedding.bias", 3072, &gw->patch_b, err, err_size)) goto fail;
    if (!load_bf16_copy(ctx, &st, "proj_out.weight", (size_t)192 * 3072, &gw->proj_w, err, err_size)) goto fail;
    if (!load_bf16_copy(ctx, &st, "proj_out.bias", 192, &gw->proj_b, err, err_size)) goto fail;
    fprintf(stderr, "[gen] loaded embed/lq/patch weights (%.1fs), loading 30 blocks (%s)...\n",
            rvs_seconds() - t0, w8 ? "W8A8" : "bf16");
    for (int i = 0; i < RVS_GEN_LAYERS; i++) {
        char p[128];
        snprintf(p, sizeof(p), "blocks.%d.attn1.to_q", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a1q, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn1.to_k", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a1k, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn1.to_v", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a1v, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn1.to_out.0", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a1o, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn2.to_q", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a2q, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn2.to_k", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a2k, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn2.to_v", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a2v, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn2.to_out.0", i);
        if (!load_wlin(ctx, &st, p, 3072, 3072, w8, from_w8file, &gw->blk[i].a2o, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.ffn.net.0.proj", i);
        if (!load_wlin(ctx, &st, p, 14336, 3072, w8, from_w8file, &gw->blk[i].ff1, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.ffn.net.2", i);
        if (!load_wlin(ctx, &st, p, 3072, 14336, w8, from_w8file, &gw->blk[i].ff2, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn1.norm_q.weight", i);
        if (!load_bf16_copy(ctx, &st, p, 3072, &gw->blk[i].a1_nq, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn1.norm_k.weight", i);
        if (!load_bf16_copy(ctx, &st, p, 3072, &gw->blk[i].a1_nk, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn2.norm_q.weight", i);
        if (!load_bf16_copy(ctx, &st, p, 3072, &gw->blk[i].a2_nq, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.attn2.norm_k.weight", i);
        if (!load_bf16_copy(ctx, &st, p, 3072, &gw->blk[i].a2_nk, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.norm2.weight", i);
        if (!load_bf16_copy(ctx, &st, p, 3072, &gw->blk[i].norm2_w, err, err_size)) goto fail;
        snprintf(p, sizeof(p), "blocks.%d.norm2.bias", i);
        if (!load_bf16_copy(ctx, &st, p, 3072, &gw->blk[i].norm2_b, err, err_size)) goto fail;
        if ((i + 1) % 5 == 0) fprintf(stderr, "[gen] block %d/30 loaded (%.1fs)\n", i + 1, rvs_seconds() - t0);
    }
    /* rope inv frequencies */
    {
        ALLOCT(gw->rope_inv, 64 * 4);
        float *inv = (float *)rvs_buf_ptr(gw->rope_inv);
        for (int p = 0; p < 64; p++) {
            int q, dim;
            if (p < 22) { q = p; dim = 44; }
            else if (p < 43) { q = p - 22; dim = 42; }
            else { q = p - 43; dim = 42; }
            inv[p] = (float)pow(10000.0, -2.0 * q / dim);
        }
    }
    /* ---- prepare constants ---- */
    rvs_buf qx = {0}, xs = {0}, ta = {0}, t_out = {0}, t_temb = {0}, t_ts = {0}, prompt = {0}, ctxbuf = {0};
    ALLOCT(ta, (size_t)512 * 3072 * 2);
    ALLOCT(t_out, (size_t)18432 * 2);
    ALLOCT(t_temb, (size_t)3072 * 2);
    ALLOCT(t_ts, (size_t)128 * 256 * 2);
    ALLOCT(prompt, (size_t)512 * 4096 * 2);
    ALLOCT(ctxbuf, (size_t)512 * 3072 * 2);
    {
        const rvs_st_entry *pe = rvs_st_find(&pst, "prompt_embeds");
        if (!pe || pe->nbytes < (size_t)512 * 4096 * 2) {
            snprintf(err, err_size, "prompt_embeds missing/short");
            goto fail;
        }
        memcpy(rvs_buf_ptr(prompt), rvs_st_data(&pst, pe), (size_t)512 * 4096 * 2);
    }
    /* sinusoidal timestep embedding (double precision, cast to bf16) */
    {
        uint16_t *ts = (uint16_t *)rvs_buf_ptr(t_ts);
        for (int j = 0; j < 128; j++) {
            double a = 1000.0 * exp(-log(10000.0) * (double)j / 128.0);
            ts[j] = rvs_f32_to_bf16((float)cos(a));
            ts[128 + j] = rvs_f32_to_bf16((float)sin(a));
        }
    }
    TRY(rvs_begin(ctx));
    if (!gen_linear(ctx, gw, &gw->time_l1, t_ts, qx, xs, ta, 1, 128, 0, err, err_size)) goto fail;
    {
        uint32_t n = 3072;
        if (!dsp(ctx, "rvs_silu_bf16", (n + 255) / 256, 1, 1, 256, 1, 1, (rvs_buf[]){ta, ta}, 2, &n, 4)) goto fail;
    }
    if (!gen_linear(ctx, gw, &gw->time_l2, ta, qx, xs, t_temb, 1, 128, 0, err, err_size)) goto fail;
    TRY(rvs_submit(ctx));
    /* read temb, compute silu on CPU into ta row0, run time_proj */
    {
        uint16_t temb[3072];
        memcpy(temb, rvs_buf_ptr(t_temb), sizeof(temb));
        uint16_t *trow = (uint16_t *)rvs_buf_ptr(ta);
        /* ta rows 1..127 are zero; overwrite row0 */
        for (int i = 0; i < 3072; i++) {
            float v = rvs_bf16_to_f32(temb[i]);
            float s = v / (1.0f + expf(-v));
            trow[i] = rvs_f32_to_bf16(s);
        }
        TRY(rvs_begin(ctx));
        if (!gen_linear(ctx, gw, &gw->time_proj, ta, qx, xs, t_out, 1, 128, 0, err, err_size)) goto fail;
        TRY(rvs_submit(ctx));
        /* mods + om */
        uint16_t tproj[18432];
        memcpy(tproj, rvs_buf_ptr(t_out), sizeof(tproj));
        const rvs_st_entry *te = rvs_st_find(&st, "scale_shift_table");
        if (!te || te->nbytes < (size_t)2 * 3072 * 2) { snprintf(err, err_size, "scale_shift_table missing"); goto fail; }
        const uint16_t *tab = (const uint16_t *)rvs_st_data(&st, te);
        ALLOCT(gw->om_shift, 3072 * 4);
        ALLOCT(gw->om_scale, 3072 * 4);
        float *osh = (float *)rvs_buf_ptr(gw->om_shift), *osc = (float *)rvs_buf_ptr(gw->om_scale);
        for (int c = 0; c < 3072; c++) {
            float sum = rvs_bf16_to_f32(tab[c]) + rvs_bf16_to_f32(temb[c]);
            osh[c] = rvs_bf16_to_f32(rvs_f32_to_bf16(sum));
            float sum2 = rvs_bf16_to_f32(tab[3072 + c]) + rvs_bf16_to_f32(temb[c]);
            osc[c] = rvs_bf16_to_f32(rvs_f32_to_bf16(sum2));
        }
        for (int i = 0; i < RVS_GEN_LAYERS; i++) {
            char k[128];
            snprintf(k, sizeof(k), "blocks.%d.scale_shift_table", i);
            const rvs_st_entry *be = rvs_st_find(&st, k);
            if (!be || be->nbytes < (size_t)6 * 3072 * 2) { snprintf(err, err_size, "%s missing", k); goto fail; }
            const uint16_t *bt = (const uint16_t *)rvs_st_data(&st, be);
            ALLOCT(gw->blk[i].mod_f32, (size_t)6 * 3072 * 4);
            float *mod = (float *)rvs_buf_ptr(gw->blk[i].mod_f32);
            for (int e = 0; e < 6 * 3072; e++)
                mod[e] = rvs_bf16_to_f32(bt[e]) + rvs_bf16_to_f32(tproj[e]);
        }
    }
    /* text embedder */
    TRY(rvs_begin(ctx));
    if (!gen_linear(ctx, gw, &gw->text_l1, prompt, qx, xs, ta, 512, 512, 0, err, err_size)) goto fail;
    {
        uint32_t n = 512 * 3072;
        if (!dsp(ctx, "rvs_gelu_bf16", (n + 255) / 256, 1, 1, 256, 1, 1, (rvs_buf[]){ta, ta}, 2, &n, 4)) goto fail;
    }
    if (!gen_linear(ctx, gw, &gw->text_l2, ta, qx, xs, ctxbuf, 512, 512, 0, err, err_size)) goto fail;
    TRY(rvs_submit(ctx));
    gw->ctx = ctxbuf;
    /* cross attention K/V per block */
    for (int i = 0; i < RVS_GEN_LAYERS; i++) {
        ALLOCT(gw->cross[i].k, (size_t)24 * 512 * 128 * 2);
        ALLOCT(gw->cross[i].vt, (size_t)24 * 128 * 512 * 2);
        if (gen_cross_tc_enabled()) ALLOCT(gw->cross[i].v_tok, (size_t)24 * 2 * 512 * 64 * 2);
    }
    TRY(rvs_begin(ctx));
    for (int i = 0; i < RVS_GEN_LAYERS; i++) {
        struct rvs_norm_args na = { 1e-6f, 3072 };
        struct rvs_to_heads_args ha = { 512, 512 };
        struct rvs_vring_args va = { 512, 512, 0 };
        if (!gen_linear(ctx, gw, &gw->blk[i].a2k, ctxbuf, qx, xs, ta, 512, 512, 0, err, err_size)) goto fail;
        if (!dsp(ctx, "rvs_rmsnorm_bf16", 512, 1, 1, 256, 1, 1,
                 (rvs_buf[]){ta, gw->blk[i].a2_nk, ta}, 3, &na, sizeof(na))) goto fail;
        if (!dsp(ctx, "rvs_tokens_to_heads_bf16", 512, 24, 1, 128, 1, 1,
                 (rvs_buf[]){ta, gw->cross[i].k}, 2, &ha, sizeof(ha))) goto fail;
        if (!gen_linear(ctx, gw, &gw->blk[i].a2v, ctxbuf, qx, xs, ta, 512, 512, 0, err, err_size)) goto fail;
        if (!dsp(ctx, "rvs_gen_v_to_ring_bf16", 16, 96, 1, 32, 8, 1,
                 (rvs_buf[]){ta, gw->cross[i].vt}, 2, &va, sizeof(va))) goto fail;
        if (gen_cross_tc_enabled()) {
            struct rvs_vpack_args vp = { 512, 512 };
            if (!dsp(ctx, "rvs_gen_v_pack_halves_bf16", (512 * 3072 + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){ta, gw->cross[i].v_tok}, 2, &vp, sizeof(vp))) goto fail;
        }
    }
    TRY(rvs_submit(ctx));
    rvs_buf_free(ctx, qx); rvs_buf_free(ctx, xs); rvs_buf_free(ctx, ta);
    rvs_buf_free(ctx, t_out); rvs_buf_free(ctx, t_temb); rvs_buf_free(ctx, t_ts);
    rvs_buf_free(ctx, prompt);
    gw->loaded_w8 = w8;
    gw->loaded_bf16 = !w8;
    if (write_w8) {
        const char *outp = getenv("RVS_W8_OUTPUT");
        if (!outp) outp = w8path;
        if (!write_w8_file(gw, &st, outp, err, err_size)) {
            fprintf(stderr, "[gen] write int8-only weights failed: %s\n", err);
            goto fail;
        }
        fprintf(stderr, "[gen] wrote int8-only weights: %s (%.1fs)\n", outp, rvs_seconds() - t0);
    }
    rvs_st_close(&st);
    rvs_st_close(&pst);
    return 1;
fail:
    rvs_st_close(&st);
    rvs_st_close(&pst);
    return 0;
}

void rvs_gen_free(rvs_ctx *ctx, rvs_gen_weights *gw) {
    (void)ctx;
    memset(gw, 0, sizeof(*gw));
}

// ---------------------------------------------------------------- state

struct rvs_gen_state *rvs_gen_state_new(rvs_ctx *ctx, rvs_gen_weights *gw, int Hp, int Wp,
                                        char *err, size_t err_size) {
    struct rvs_gen_state *s = (struct rvs_gen_state *)calloc(1, sizeof(*s));
    if (!s) { snprintf(err, err_size, "oom"); return NULL; }
    s->Hp = Hp; s->Wp = Wp;
    s->h = Hp / 4; s->w = Wp / 4;
    s->ph = s->h / 2; s->pw = s->w / 2;
    s->n = s->ph * s->pw;
    s->np = RVS_ROUND_UP(s->n, 256);
    s->nkpad = RVS_ROUND_UP(4 * s->n, 128);
    s->ntx = (s->pw + 15) / 16;
    s->nty = (s->ph + 7) / 8;
    s->qtiles = s->ntx * s->nty;
    int gen_has_mask = (RVS_GEN_WIN_H < s->ph || RVS_GEN_WIN_W < s->pw);
    s->tc_attn = gen_tc128_requested() && gen_has_mask;
    {
        /* bf16 KV ring = ~1.47 MB per token (30 layers); auto-enable int8 KV above
           n=20000 (~1080p) so large inputs fit in memory. RVS_KV_I8=0 disables. */
        const char *kv = getenv("RVS_KV_I8");
        if (kv && !strcmp(kv, "0")) s->kv_i8 = 0;
        else s->kv_i8 = (kv != NULL) || ((size_t)s->n > 20000);
    }
    s->L1 = s->h * s->w;
    s->Mp1 = RVS_ROUND_UP(s->L1, 128);
    rvs_make_upsample_args(&s->upa, Hp, Wp);
    size_t n = (size_t)s->n, np = (size_t)s->np, nkpad = (size_t)s->nkpad;
    int bad = 0;
#define A(field, bytes) do { s->field = rvs_buf_new(ctx, (bytes), 1); if (!s->field.mtl) { snprintf(err, err_size, "alloc gen state %s failed", #field); bad = 1; goto done; } } while (0)
    A(lr_native, (size_t)Hp * Wp * 3 * 4);
    A(noise, (size_t)s->h * s->w * 48 * 4);
    A(z, (size_t)s->h * s->w * 48 * 4);
    A(up, (size_t)(4 * Hp) * (4 * Wp) * 3 * 2);
    A(lq_unshuf, (size_t)s->Mp1 * 768 * 2);
    A(lq_c1, (size_t)s->Mp1 * 768 * 2);
    A(lq_c1n, (size_t)s->L1 * 768 * 2);
    A(lq_im2col, np * 6912 * 2);
    A(lq_c2, np * 3072 * 2);
    A(lq_c2n, np * 3072 * 2);
    A(lqt, np * 3072 * 2);
    A(patch_x, np * 192 * 2);
    A(patch_o, np * 3072 * 2);
    A(x, np * 3072 * 2);
    A(buf_a, np * 3072 * 2);
    A(buf_b, np * 3072 * 2);
    A(qn, np * 3072 * 2);
    A(kt, np * 3072 * 2);
    A(vt, np * 3072 * 2);
    A(sa, np * 3072 * 2);
    A(ffb, np * 14336 * 2);
    {
        /* lq_proj conv1 quantises Mp1 = ROUND_UP(h*w,128) rows (~4x np), so both scratch
           buffers have to cover that use, not just the block sizes. */
        size_t qrows = s->Mp1 > (int)np ? (size_t)s->Mp1 : (size_t)np;
        size_t qbyte = qrows * 14336u;
        size_t conv1 = (size_t)s->Mp1 * 768u;
        if (conv1 > qbyte) qbyte = conv1;
        A(qx, qbyte);
        A(xs, qrows * 4);
    }
    size_t qslots = (size_t)s->qtiles * 128;
    if (qslots < np) qslots = np;
    A(q_rot, (size_t)24 * qslots * 128 * 2);
    A(k_rot, (size_t)24 * (nkpad + 64) * 128 * 2);
    {
        /* With TC self-attention, scores/P are only used by cross attention (512 keys)
           and vt_compact is unused: avoid the O(n) buffers (large win at 1080p). */
        size_t nkmax = s->tc_attn ? 512 : (nkpad > 512 ? nkpad : 512);
        if (s->tc_attn) s->vt_compact = (rvs_buf){0};
        else A(vt_compact, (size_t)24 * 128 * nkpad * 2);
        A(scores, (size_t)24 * 256 * nkmax * 4);
        A(P, (size_t)24 * 256 * nkmax * 2);
    }
    A(yproj, np * 192 * 2);
    A(pred, (size_t)s->h * s->w * 48 * 2);
    if (s->kv_i8 && s->tc_attn) A(v_tmp, (size_t)24 * (nkpad + 64) * 128 * 2);
    if (getenv("RVS_DUMP")) {
        s->dbg = 1;
        for (int k = 0; k < 16; k++) {
            s->dbgbuf[k] = rvs_buf_new(ctx, np * 3072 * 2, 1);
            if (!s->dbgbuf[k].mtl) { snprintf(err, err_size, "alloc dbg failed"); bad = 1; goto done; }
        }
    }
    int v_i8 = s->kv_i8 && s->tc_attn;
    for (int i = 0; i < RVS_GEN_LAYERS; i++) {
        gw->blk[i].k_ring = rvs_buf_new(ctx, (size_t)4 * n * 3072 * (s->kv_i8 ? 1 : 2), 0);
        if (s->kv_i8) gw->blk[i].k_scale = rvs_buf_new(ctx, (size_t)4 * n * 4, 0);
        gw->blk[i].v_ring = rvs_buf_new(ctx, (size_t)24 * (nkpad + 64) * 128 * (v_i8 ? 1 : 2), 0);
        if (v_i8) gw->blk[i].v_scale = rvs_buf_new(ctx, (size_t)24 * nkpad * 4, 0);
        if (!gw->blk[i].k_ring.mtl || !gw->blk[i].v_ring.mtl ||
            (s->kv_i8 && !gw->blk[i].k_scale.mtl) || (v_i8 && !gw->blk[i].v_scale.mtl)) {
            snprintf(err, err_size, "alloc block %d kv cache failed", i);
            bad = 1; goto done;
        }
    }
done:
    if (bad) return NULL;
    return s;
#undef A
}

void rvs_gen_state_free(rvs_ctx *ctx, struct rvs_gen_state *s) {
    (void)ctx;
    if (!s) return;
    free(s);
}

rvs_buf *rvs_gen_state_lr_native(struct rvs_gen_state *s) { return &s->lr_native; }
rvs_buf *rvs_gen_state_noise(struct rvs_gen_state *s) { return &s->noise; }
rvs_buf *rvs_gen_state_z(struct rvs_gen_state *s) { return &s->z; }
int rvs_gen_state_dims(struct rvs_gen_state *s, int *h, int *w, int *n) {
    if (h) *h = s->h;
    if (w) *w = s->w;
    if (n) *n = s->n;
    return 1;
}

static void snap_elems(rvs_ctx *ctx, struct rvs_gen_state *s, rvs_buf b, const char *name, size_t elems) {
    if (!s->dbg) return;
    if (!rvs_submit(ctx)) return;
    const char *prefix = getenv("RVS_DUMP");
    char fn[1024];
    snprintf(fn, sizeof(fn), "%s%s.bin", prefix, name);
    FILE *f = fopen(fn, "wb");
    if (!f) return;
    const uint16_t *p = (const uint16_t *)rvs_buf_ptr(b);
    float *tmp = (float *)malloc(sizeof(float) * elems);
    for (size_t e = 0; e < elems; e++) tmp[e] = rvs_bf16_to_f32(p[e]);
    fwrite(tmp, 4, elems, f);
    free(tmp);
    fclose(f);
}
static void snap_tok(rvs_ctx *ctx, struct rvs_gen_state *s, rvs_buf b, const char *name) {
    snap_elems(ctx, s, b, name, (size_t)s->n * 3072);
}

// ---------------------------------------------------------------- step

int rvs_gen_step(rvs_ctx *ctx, rvs_gen_weights *gw, struct rvs_gen_state *s,
                 rvs_buf noise_f32, rvs_buf z_out, char *err, size_t err_size) {
    (void)noise_f32;
    int frame = s->frame;
    const int Hp = s->Hp, Wp = s->Wp, h = s->h, w = s->w, ph = s->ph, pw = s->pw;
    const int n = s->n, np = s->np, nkpad = s->nkpad, L1 = s->L1, Mp1 = s->Mp1;
    const uint32_t total_up = (uint32_t)(4 * Hp) * (4 * Wp) * 3;

    gen_prof_on = getenv("RVS_PROF") != NULL;
    gen_prof_last = rvs_seconds();
    TRY(rvs_begin(ctx));
    /* 1. lr native f32 -> bilinear x4 bf16 */
    if (!dsp(ctx, "rvs_bilinear_x4_f32_bf16", (total_up + 255) / 256, 1, 1, 256, 1, 1,
             (rvs_buf[]){s->lr_native, s->up}, 2, &s->upa, sizeof(s->upa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    /* 2. patch unfold + patch linear */
    {
        uint32_t total = (uint32_t)(n * 192);
        struct rvs_patch_args pa = { (uint32_t)(2 * ph), (uint32_t)(2 * pw) };
        if (!dsp(ctx, "rvs_patch_unfold_bf16", (total + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->noise, s->patch_x}, 2, &pa, sizeof(pa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!rvs_bf16_linear(ctx, gw->patch_w, gw->patch_b, 1, 3072, 3072, 192, s->patch_x, s->patch_o, (uint32_t)n, (uint32_t)np, 0)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    /* 3. lq_proj chain */
    {
        if (!dsp(ctx, "rvs_lq_unshuffle_bf16", (uint32_t)((size_t)s->Mp1 * 768 + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->up, s->lq_unshuf}, 2, &(struct rvs_lq_unshuffle_args){(uint32_t)h, (uint32_t)w},
                 sizeof(struct rvs_lq_unshuffle_args))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!gen_linear(ctx, gw, &gw->lq_conv1, s->lq_unshuf, s->qx, s->xs, s->lq_c1, (uint32_t)L1, (uint32_t)Mp1, 0, err, err_size)) return 0;
        struct rvs_norm_args na1 = { 1e-6f, 768 };
        if (!dsp(ctx, "rvs_rmsnorm_silu_bf16", (uint32_t)L1, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->lq_c1, gw->lq_norm1, s->lq_c1n}, 3, &na1, sizeof(na1))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        struct rvs_im2col_args ia = { (uint32_t)h, (uint32_t)w, (uint32_t)ph, (uint32_t)pw, 768 };
        if (!dsp(ctx, "rvs_im2col3x3_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->lq_c1n, s->lq_im2col}, 2, &ia, sizeof(ia))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!gen_linear(ctx, gw, &gw->lq_conv2, s->lq_im2col, s->qx, s->xs, s->lq_c2, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
        struct rvs_norm_args na2 = { 1e-6f, 3072 };
        if (!dsp(ctx, "rvs_rmsnorm_silu_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->lq_c2, gw->lq_norm2, s->lq_c2n}, 3, &na2, sizeof(na2))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!gen_linear(ctx, gw, &gw->lq_out, s->lq_c2n, s->qx, s->xs, s->lqt, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
        uint32_t total = (uint32_t)(np * 3072);
        if (!dsp(ctx, "rvs_add_bf16", (total + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->patch_o, s->lqt, s->x}, 3, &total, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        snap_tok(ctx, s, s->lqt, "lq");
        snap_tok(ctx, s, s->x, "x0");
        snap_tok(ctx, s, s->patch_o, "patch_o");
    }
    /* frame positions */
    int valid = frame + 1 < 4 ? frame + 1 : 4;
    int origin = frame - 7 > 0 ? frame - 7 : 0;
    int t_q = frame - origin;
    int32_t t_slots[4] = { 0, 0, 0, 0 };
    for (int sl = 0; sl < valid; sl++) {
        int d = ((frame - sl) % 4 + 4) % 4;
        int fid = frame - d;
        t_slots[sl] = fid - origin;
    }
    uint32_t nk_valid = (uint32_t)(valid * n);
    int nk_eff = valid == 4 ? nkpad : (int)RVS_ROUND_UP((uint32_t)(valid * n), 64);
    int has_mask = (RVS_GEN_WIN_H < ph || RVS_GEN_WIN_W < pw) ? 1 : 0;
    uint32_t wh = (uint32_t)(RVS_GEN_WIN_H < ph ? RVS_GEN_WIN_H : ph);
    uint32_t ww = (uint32_t)(RVS_GEN_WIN_W < pw ? RVS_GEN_WIN_W : pw);
    const float attn_scale = 1.0f / sqrtf(128.0f);
    gen_prof_mark(ctx, 0);

    for (int i = 0; i < RVS_GEN_LAYERS; i++) {
        rvs_gen_weights *g = gw;
        /* --- self attention --- */
        {
            struct rvs_binary_args ba = { (uint32_t)n, 3072 };
            if (!dsp(ctx, "rvs_layernorm_mod_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->x, rvs_buf_view(g->blk[i].mod_f32, 1 * 3072 * 4, 3072 * 4),
                                 rvs_buf_view(g->blk[i].mod_f32, 0, 3072 * 4), s->buf_a},
                     4, &ba, sizeof(ba))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->buf_a, "b0_nh");
            /* q */
            if (!gen_linear(ctx, g, &g->blk[i].a1q, s->buf_a, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            struct rvs_norm_args na = { 1e-6f, 3072 };
            if (!dsp(ctx, "rvs_rmsnorm_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->buf_b, g->blk[i].a1_nq, s->qn}, 3, &na, sizeof(na))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->qn, "b0_q");
            if (s->tc_attn) {
                struct rvs_dec_rope_q_args rq = { (uint32_t)n, (uint32_t)np, (uint32_t)pw, t_q, 1, 8, 16,
                                                  (uint32_t)s->ntx, (uint32_t)s->nty, (uint32_t)s->qtiles * 128 };
                if (!dsp(ctx, "rvs_gen_rope_q_tile_bf16", (uint32_t)n, 24, 1, 64, 1, 1,
                         (rvs_buf[]){s->qn, g->rope_inv, s->q_rot}, 3, &rq, sizeof(rq))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            } else {
                struct rvs_rope_q_args rqa = { (uint32_t)n, (uint32_t)np, (uint32_t)pw, t_q };
                if (!dsp(ctx, "rvs_gen_rope_q_bf16", (uint32_t)n, 24, 1, 64, 1, 1,
                         (rvs_buf[]){s->qn, g->rope_inv, s->q_rot}, 3, &rqa, sizeof(rqa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            }
            if (i == 0 && s->dbg) snap_elems(ctx, s, rvs_buf_view(s->q_rot, 0, (size_t)s->qtiles * 128 * 2), "qrot0", (size_t)s->qtiles * 128);
            /* k */
            if (!gen_linear(ctx, g, &g->blk[i].a1k, s->buf_a, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            if (!dsp(ctx, "rvs_rmsnorm_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->buf_b, g->blk[i].a1_nk, s->kt}, 3, &na, sizeof(na))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->kt, "b0_k");
            int slot = frame % 4;
            {
                uint32_t cnt = (uint32_t)(n * 3072);
                if (s->kv_i8) {
                    struct rvs_kq_args kqa = { (uint32_t)n, (uint32_t)slot };
                    if (!dsp(ctx, "rvs_quant_k_ring_i8", n, 1, 1, 256, 1, 1,
                             (rvs_buf[]){s->kt, g->blk[i].k_ring, g->blk[i].k_scale}, 3, &kqa, sizeof(kqa))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                } else {
                    rvs_buf dst = rvs_buf_view(g->blk[i].k_ring, (size_t)slot * n * 3072 * 2, (size_t)n * 3072 * 2);
                    if (!dsp(ctx, "rvs_copy_bf16", (cnt + 255) / 256, 1, 1, 256, 1, 1,
                             (rvs_buf[]){s->kt, dst}, 2, &cnt, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                }
            }
            /* v */
            if (!gen_linear(ctx, g, &g->blk[i].a1v, s->buf_a, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            if (i == 0) snap_tok(ctx, s, s->buf_b, "b0_v");
            struct rvs_vring_args va = { (uint32_t)n, (uint32_t)nkpad, (uint32_t)slot };
            if (s->tc_attn && s->kv_i8) {
                if (!dsp(ctx, "rvs_gen_v_to_tok_i8", (uint32_t)n, 24, 1, 128, 1, 1,
                         (rvs_buf[]){s->buf_b, g->blk[i].v_ring, g->blk[i].v_scale}, 3, &va, sizeof(va))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            } else if (s->tc_attn) {
                if (!dsp(ctx, "rvs_gen_v_to_tok_bf16", (uint32_t)n, 24, 1, 128, 1, 1,
                         (rvs_buf[]){s->buf_b, g->blk[i].v_ring}, 2, &va, sizeof(va))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            } else if (!dsp(ctx, "rvs_gen_v_to_ring_bf16", (uint32_t)((n + 31) / 32), 96, 1, 32, 8, 1,
                     (rvs_buf[]){s->buf_b, g->blk[i].v_ring}, 2, &va, sizeof(va))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            /* k rope all 4 slots */
            struct rvs_rope_k_args rka = { (uint32_t)n, (uint32_t)nkpad, (uint32_t)pw, { t_slots[0], t_slots[1], t_slots[2], t_slots[3] } };
            if (s->kv_i8) {
                if (!dsp(ctx, "rvs_gen_rope_k_i8", (uint32_t)(valid * n), 24, 1, 64, 1, 1,
                         (rvs_buf[]){g->blk[i].k_ring, g->blk[i].k_scale, g->rope_inv, s->k_rot}, 4, &rka, sizeof(rka))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            } else if (!dsp(ctx, "rvs_gen_rope_k_bf16", (uint32_t)(valid * n), 24, 1, 64, 1, 1,
                            (rvs_buf[]){g->blk[i].k_ring, g->rope_inv, s->k_rot}, 3, &rka, sizeof(rka))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0 && s->dbg) {
                snap_elems(ctx, s, rvs_buf_view(s->k_rot, 0, (size_t)nkpad * 128 * 2), "krot0", (size_t)nkpad * 128);
                if (s->tc_attn) snap_elems(ctx, s, rvs_buf_view(g->blk[i].v_ring, 0, (size_t)2 * nkpad * 64 * 2), "vtok0", (size_t)2 * nkpad * 64);
            }
            rvs_buf v_src = g->blk[i].v_ring;
            if (s->tc_attn && s->kv_i8) {
                uint32_t nkp32 = (uint32_t)nkpad;
                size_t dtot = (size_t)24 * 2 * nkpad * 64;
                if (!dsp(ctx, "rvs_gen_v_dequant_i8", (uint32_t)((dtot + 255) / 256), 1, 1, 256, 1, 1,
                         (rvs_buf[]){g->blk[i].v_ring, g->blk[i].v_scale, s->v_tmp}, 3, &nkp32, 4)) {
                    snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
                }
                v_src = s->v_tmp;
            }
            if (!s->tc_attn && nk_eff < nkpad) {
                struct rvs_compact_vt_args ca = { (uint32_t)nk_eff, (uint32_t)nkpad };
                uint32_t ctot = (uint32_t)((size_t)24 * 128 * nk_eff);
                if (!dsp(ctx, "rvs_compact_vt_bf16", (ctot + 255) / 256, 1, 1, 256, 1, 1,
                         (rvs_buf[]){g->blk[i].v_ring, s->vt_compact}, 2, &ca, sizeof(ca))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                v_src = s->vt_compact;
            }
            /* attention chunks */
            gen_prof_mark(ctx, 1);
            if (s->tc_attn) {
                struct rvs_gen_tc128_args ta = {
                    (uint32_t)n, (uint32_t)np, (uint32_t)nkpad, nk_valid, (uint32_t)pw, (uint32_t)ph,
                    (uint32_t)valid, (uint32_t)t_q, 8, 16, (uint32_t)s->ntx, (uint32_t)s->nty,
                    (uint32_t)s->qtiles, wh, ww, 1, attn_scale
                };
                if (!dsp(ctx, "rvs_gen_tc128_attn_bf16", (uint32_t)s->qtiles, 24, 1, 256, 1, 1,
                         (rvs_buf[]){s->q_rot, s->k_rot, v_src, s->sa}, 4, &ta, sizeof(ta))) {
                    snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
                }
            } else {
            for (int qs = 0; qs < np; qs += 256) {
                struct rvs_qk_bf16_args qk = { 256, (uint32_t)nk_eff, (uint32_t)np, (uint32_t)qs, 256, (uint32_t)nkpad * 128 };
                uint32_t gy = (uint32_t)(nk_eff / 64);
                if (!dsp(ctx, "rvs_gemm_qk_bf16", 2, gy, 24, 128, 1, 1,
                         (rvs_buf[]){s->q_rot, s->k_rot, s->scores}, 3, &qk, sizeof(qk))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                struct rvs_softmax_gen_args sm = { 256, (uint32_t)nk_eff, nk_valid, (uint32_t)n, (uint32_t)pw, (uint32_t)ph,
                                                   (uint32_t)qs, attn_scale, (uint32_t)has_mask, wh, ww };
                if (!dsp(ctx, "rvs_softmax_gen_mask_f32_bf16", 256 * 24, 1, 1, 256, 1, 1,
                         (rvs_buf[]){s->scores, s->P}, 2, &sm, sizeof(sm))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                struct rvs_pv_bf16_args pv = { 256, (uint32_t)nk_eff, 3072, (uint32_t)qs };
                if (!dsp(ctx, "rvs_gemm_pv_bf16", 2, 2, 24, 128, 1, 1,
                         (rvs_buf[]){s->P, v_src, s->sa}, 3, &pv, sizeof(pv))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            }
            }
            if (i == 0) snap_tok(ctx, s, s->sa, "b0_sa_raw");
            if (!gen_linear(ctx, g, &g->blk[i].a1o, s->sa, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            struct rvs_binary_args ba2 = { (uint32_t)n, 3072 };
            if (!dsp(ctx, "rvs_add_scaled_bf16", (3072 + 255) / 256, (uint32_t)n, 1, 256, 1, 1,
                     (rvs_buf[]){s->x, s->buf_b, rvs_buf_view(g->blk[i].mod_f32, 2 * 3072 * 4, 3072 * 4), s->x},
                     4, &ba2, sizeof(ba2))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->x, "b0_x1");
            gen_prof_mark(ctx, 2);
        }
        /* --- cross attention --- */
        {
            struct rvs_dim_args da = { 3072 };
            if (!dsp(ctx, "rvs_layernorm_affine_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->x, g->blk[i].norm2_w, g->blk[i].norm2_b, s->buf_a}, 4, &da, sizeof(da))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->buf_a, "b0_nc");
            if (!gen_linear(ctx, g, &g->blk[i].a2q, s->buf_a, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            struct rvs_norm_args na = { 1e-6f, 3072 };
            if (!dsp(ctx, "rvs_rmsnorm_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->buf_b, g->blk[i].a2_nq, s->qn}, 3, &na, sizeof(na))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->qn, "b0_q2");
            struct rvs_to_heads_args ha = { (uint32_t)n, (uint32_t)np };
            if (!dsp(ctx, "rvs_tokens_to_heads_bf16", (uint32_t)n, 24, 1, 128, 1, 1,
                     (rvs_buf[]){s->qn, s->q_rot}, 2, &ha, sizeof(ha))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (gen_cross_tc_enabled()) {
                uint32_t ctiles = (uint32_t)((n + 127) / 128);
                struct rvs_gen_cross_args ca = { (uint32_t)n, (uint32_t)np, 512, ctiles, attn_scale };
                if (!dsp(ctx, "rvs_gen_cross_attn_bf16", ctiles, 24, 1, 256, 1, 1,
                         (rvs_buf[]){s->q_rot, g->cross[i].k, g->cross[i].v_tok, s->sa}, 4,
                         &ca, sizeof(ca))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            } else
            for (int qs = 0; qs < np; qs += 256) {
                struct rvs_qk_bf16_args qk = { 256, 512, (uint32_t)np, (uint32_t)qs, 256, 512 * 128 };
                if (!dsp(ctx, "rvs_gemm_qk_bf16", 2, 8, 24, 128, 1, 1,
                         (rvs_buf[]){s->q_rot, g->cross[i].k, s->scores}, 3, &qk, sizeof(qk))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                struct rvs_softmax_rows_args sm = { 24 * 256, 512, attn_scale };
                if (!dsp(ctx, "rvs_softmax_rows_f32_bf16", 24 * 256, 1, 1, 256, 1, 1,
                         (rvs_buf[]){s->scores, s->P}, 2, &sm, sizeof(sm))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
                struct rvs_pv_bf16_args pv = { 256, 512, 3072, (uint32_t)qs };
                if (!dsp(ctx, "rvs_gemm_pv_bf16", 2, 2, 24, 128, 1, 1,
                         (rvs_buf[]){s->P, g->cross[i].vt, s->sa}, 3, &pv, sizeof(pv))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            }
            if (i == 0) snap_tok(ctx, s, s->sa, "b0_ca_raw");
            if (!gen_linear(ctx, g, &g->blk[i].a2o, s->sa, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            if (i == 0) snap_tok(ctx, s, s->buf_b, "b0_o2");
            uint32_t total = (uint32_t)(np * 3072);
            if (!dsp(ctx, "rvs_add_bf16", (total + 255) / 256, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->x, s->buf_b, s->x}, 3, &total, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->x, "b0_x2");
            gen_prof_mark(ctx, 3);
        }
        /* --- ffn --- */
        {
            struct rvs_binary_args ba = { (uint32_t)n, 3072 };
            if (!dsp(ctx, "rvs_layernorm_mod_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                     (rvs_buf[]){s->x, rvs_buf_view(g->blk[i].mod_f32, 4 * 3072 * 4, 3072 * 4),
                                 rvs_buf_view(g->blk[i].mod_f32, 3 * 3072 * 4, 3072 * 4), s->buf_a},
                     4, &ba, sizeof(ba))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            // GELU is fused into ff1's epilogue (a.gelu=1); no separate pass needed.
            if (!gen_linear(ctx, g, &g->blk[i].ff1, s->buf_a, s->qx, s->xs, s->ffb, (uint32_t)n, (uint32_t)np, 1, err, err_size)) return 0;
            if (!gen_linear(ctx, g, &g->blk[i].ff2, s->ffb, s->qx, s->xs, s->buf_b, (uint32_t)n, (uint32_t)np, 0, err, err_size)) return 0;
            struct rvs_binary_args ba2 = { (uint32_t)n, 3072 };
            if (!dsp(ctx, "rvs_add_scaled_bf16", (3072 + 255) / 256, (uint32_t)n, 1, 256, 1, 1,
                     (rvs_buf[]){s->x, s->buf_b, rvs_buf_view(g->blk[i].mod_f32, 5 * 3072 * 4, 3072 * 4), s->x},
                     4, &ba2, sizeof(ba2))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
            if (i == 0) snap_tok(ctx, s, s->x, "b0_out");
            if (i == 1) snap_tok(ctx, s, s->x, "b1_out");
            if (i == 29) snap_tok(ctx, s, s->x, "b29_out");
            gen_prof_mark(ctx, 4);
        }
    }
    /* final norm + proj_out + unpatchify + z */
    {
        struct rvs_binary_args ba = { (uint32_t)n, 3072 };
        if (!dsp(ctx, "rvs_layernorm_mod_bf16", (uint32_t)n, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->x, gw->om_scale, gw->om_shift, s->buf_a}, 4, &ba, sizeof(ba))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        if (!rvs_bf16_linear(ctx, gw->proj_w, gw->proj_b, 1, 192, 192, 3072, s->buf_a, s->yproj, (uint32_t)n, (uint32_t)np, 0)) {
            snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0;
        }
        struct rvs_unpatch_args ua = { (uint32_t)ph, (uint32_t)pw };
        if (!dsp(ctx, "rvs_unpatchify_bf16", (uint32_t)n, 1, 1, 192, 1, 1,
                 (rvs_buf[]){s->yproj, s->pred}, 2, &ua, sizeof(ua))) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
        snap_elems(ctx, s, s->pred, "pred", (size_t)h * w * 48);
        uint32_t total = (uint32_t)(h * w * 48);
        if (!dsp(ctx, "rvs_sub_f32_bf16", (total + 255) / 256, 1, 1, 256, 1, 1,
                 (rvs_buf[]){s->noise, s->pred, z_out}, 3, &total, 4)) { snprintf(err, err_size, "%s", rvs_ctx_error(ctx)); return 0; }
    }
    TRY(rvs_submit(ctx));
    if (gen_prof_on) {
        double now = rvs_seconds();
        gen_prof_acc[6] += now - gen_prof_last;
        fprintf(stderr, "[genprof] in+prep %.3f qkv+rope+ring %.3f selfattn+selfout %.3f cross %.3f ffn %.3f final %.3f\n",
                gen_prof_acc[0], gen_prof_acc[1], gen_prof_acc[2], gen_prof_acc[3],
                gen_prof_acc[4], gen_prof_acc[6]);
        memset(gen_prof_acc, 0, sizeof(gen_prof_acc));
    }
    s->frame = frame + 1;
    return 1;
}

int rvs_gen_step_debug(rvs_ctx *ctx, rvs_gen_weights *gw, struct rvs_gen_state *st,
                       rvs_buf noise_f32, rvs_buf z_out, int stop_after_block, char *err, size_t err_size) {
    (void)stop_after_block;
    return rvs_gen_step(ctx, gw, st, noise_f32, z_out, err, err_size);
}
