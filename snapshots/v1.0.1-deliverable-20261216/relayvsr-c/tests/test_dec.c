#include "rvs_dec.h"
#include "rvs_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: test_dec <weights> <lr.png> <latent.bin> <out.bin> [steps]\n"); return 2; }
    int steps = argc > 5 ? atoi(argv[5]) : 1;
    char err[2048];
    const char *shader = getenv("RVS_SHADER"); if (!shader) shader = RVS_DEFAULT_SHADER;
    rvs_ctx *ctx = rvs_ctx_new(shader, err, sizeof err);
    if (!ctx) { fprintf(stderr, "ctx: %s\n", err); return 1; }
    rvs_dec_weights dw;
    if (!rvs_dec_load(ctx, &dw, argv[1], err, sizeof err)) { fprintf(stderr, "load: %s\n", err); return 1; }
    int iw, ih; float *rgb = NULL;
    if (!rvs_load_image(argv[2], &iw, &ih, &rgb)) { fprintf(stderr, "image\n"); return 1; }
    int Hp = RVS_ROUND_UP(ih, 8), Wp = RVS_ROUND_UP(iw, 8);
    rvs_dec_state *ds = rvs_dec_state_new(ctx, &dw, Hp, Wp, err, sizeof err);
    if (!ds) { fprintf(stderr, "state: %s\n", err); return 1; }
    int th = Hp / 4, tw = Wp / 4, n = th * tw;
    size_t lat_elems = (size_t)n * 48;
    FILE *f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "latent open\n"); return 1; }
    float *lat = malloc(lat_elems * 4);
    if (fread(lat, 4, lat_elems, f) != lat_elems) { fprintf(stderr, "latent read\n"); return 1; }
    fclose(f);
    rvs_buf latent = rvs_buf_new(ctx, lat_elems * 4, 1);
    memcpy(rvs_buf_ptr(latent), lat, lat_elems * 4);
    double t0 = rvs_seconds();
    if (!rvs_dec_prepare_condition(ctx, &dw, ds, 0, latent, err, sizeof err)) { fprintf(stderr, "cond: %s\n", err); return 1; }
    double t1 = rvs_seconds();
    if (!rvs_dec_begin_stream(ctx, &dw, ds, 0, 0, err, sizeof err)) { fprintf(stderr, "begin: %s\n", err); return 1; }
    float *nat = malloc((size_t)Hp * Wp * 3 * 4);
    for (int y = 0; y < Hp; y++) for (int x = 0; x < Wp; x++)
        for (int c = 0; c < 3; c++) {
            int sy = y < ih ? y : ih - 1, sx = x < iw ? x : iw - 1;
            nat[((size_t)y * Wp + x) * 3 + c] = rgb[((size_t)sy * iw + sx) * 3 + c] / 127.5f - 1.0f;
        }
    rvs_buf lr = rvs_buf_new(ctx, (size_t)Hp * Wp * 3 * 4, 0);
    memcpy(rvs_buf_ptr(lr), nat, (size_t)Hp * Wp * 3 * 4);
    double step_time = 0;
    for (int s = 0; s < steps; s++) {
        double ts = rvs_seconds();
        if (!rvs_dec_step(ctx, &dw, ds, ih, iw, lr, *rvs_dec_state_out(ds), err, sizeof err)) { fprintf(stderr, "step: %s\n", err); return 1; }
        double te = rvs_seconds();
        if (s) printf("step %d %.3fs\n", s + 1, te - ts);
        step_time += te - ts;
    }
    double t2 = rvs_seconds();
    printf("cond %.3fs step %.3fs total_steps %.3fs\n", t1 - t0, t2 - t1, step_time);
    FILE *fo = fopen(argv[4], "wb");
    fwrite(rvs_buf_ptr(*rvs_dec_state_out(ds)), 4, (size_t)ih * 4 * iw * 4 * 3, fo);
    fclose(fo);
    return 0;
}
