#include "rvs_gen.h"
#include "rvs_util.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int load_file_f32(const char *path, float **out, size_t *count) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz);
    if (fread(p, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(p); return 0; }
    fclose(f);
    *out = p;
    *count = (size_t)sz / 4;
    return 1;
}

static void compare(const char *name, const float *a, const float *b, size_t n) {
    double sse = 0, sbb = 0, maxa = 0;
    float maxabs = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        sse += d * d;
        sbb += (double)b[i] * (double)b[i];
        if (fabsf(a[i] - b[i]) > maxabs) maxabs = fabsf(a[i] - b[i]);
        if (fabsf(b[i]) > maxa) maxa = fabsf(b[i]);
    }
    double rel = sqrt(sse / (sbb + 1e-30));
    double db = rel > 0 ? -20.0 * log10(rel) : 999.0;
    printf("%-12s rel=%.5f (%.2f dB) max_abs=%.5f (ref max %.3f)\n", name, rel, db, maxabs, maxa);
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: test_gen <weights> <lr.png> <noise.bin> <ref_z.bin> <w8|bf16> [ref_pred.bin]\n");
        return 2;
    }
    const char *wdir = argv[1], *img = argv[2], *noisef = argv[3], *refz = argv[4];
    int w8 = !strcmp(argv[5], "w8");
    char err[1024];
    const char *shader = getenv("RVS_SHADER");
    if (!shader) shader = RVS_DEFAULT_SHADER;
    rvs_ctx *ctx = rvs_ctx_new(shader, err, sizeof(err));
    if (!ctx) { fprintf(stderr, "ctx: %s\n", err); return 1; }
    rvs_gen_weights gw;
    if (!rvs_gen_load(ctx, &gw, wdir, w8, err, sizeof(err))) { fprintf(stderr, "load: %s\n", err); return 1; }
    int iw, ih;
    float *rgb = NULL;
    if (!rvs_load_image(img, &iw, &ih, &rgb)) { fprintf(stderr, "image load failed\n"); return 1; }
    int Hp = RVS_ROUND_UP(ih, 8), Wp = RVS_ROUND_UP(iw, 8);
    struct rvs_gen_state *st = rvs_gen_state_new(ctx, &gw, Hp, Wp, err, sizeof(err));
    if (!st) { fprintf(stderr, "state: %s\n", err); return 1; }
    /* native padded LR f32 in [-1,1] */
    float *nat = (float *)rvs_buf_ptr(*rvs_gen_state_lr_native(st));
    for (int y = 0; y < Hp; y++) for (int x = 0; x < Wp; x++) {
        int sy = y < ih ? y : ih - 1, sx = x < iw ? x : iw - 1;
        for (int c = 0; c < 3; c++) nat[(y * Wp + x) * 3 + c] = rgb[(sy * iw + sx) * 3 + c] / 127.5f - 1.0f;
    }
    int lh, lw, gn;
    rvs_gen_state_dims(st, &lh, &lw, &gn);
    size_t noise_elems = (size_t)lh * lw * 48;
    float *nf = NULL; size_t nfc = 0;
    if (!load_file_f32(noisef, &nf, &nfc) || nfc < noise_elems) { fprintf(stderr, "noise size mismatch %zu < %zu\n", nfc, noise_elems); return 1; }
    memcpy(rvs_buf_ptr(*rvs_gen_state_noise(st)), nf, noise_elems * 4);
    if (getenv("RVS_DUMP")) {
        struct { const char *name; rvs_buf b; size_t n; } ds[] = {
            {"ctx", gw.ctx, 512*3072}, {"crossK0", gw.cross[0].k, 24*512*128}, {"crossV0", gw.cross[0].vt, 24*128*512}
        };
        for (int k = 0; k < 3; k++) {
            char fn[512]; snprintf(fn, sizeof fn, "%s%s.bin", getenv("RVS_DUMP"), ds[k].name);
            FILE *f = fopen(fn, "wb");
            const uint16_t *pp = rvs_buf_ptr(ds[k].b);
            float *tmp = malloc(4*ds[k].n);
            for (size_t e = 0; e < ds[k].n; e++) tmp[e] = rvs_bf16_to_f32(pp[e]);
            fwrite(tmp, 4, ds[k].n, f); free(tmp); fclose(f);
        }
    }
    double t0 = rvs_seconds();
    if (!rvs_gen_step(ctx, &gw, st, *rvs_gen_state_noise(st), *rvs_gen_state_z(st), err, sizeof(err))) {
        fprintf(stderr, "step: %s\n", err); return 1;
    }
    printf("generator step (%s): %.3f s  grid h=%d w=%d tokens=%d\n", argv[5], rvs_seconds() - t0, lh, lw, gn);
    float *ref = NULL; size_t refc = 0;
    if (!load_file_f32(refz, &ref, &refc) || refc < noise_elems) { fprintf(stderr, "ref mismatch\n"); return 1; }
    compare("z", (float *)rvs_buf_ptr(*rvs_gen_state_z(st)), ref, noise_elems);
    /* compare remaining taps? dump our z for external checks */
    FILE *fo = fopen("/tmp/c_gen_z.bin", "wb");
    if (fo) { fwrite(rvs_buf_ptr(*rvs_gen_state_z(st)), 4, noise_elems, fo); fclose(fo); }
    return 0;
}
