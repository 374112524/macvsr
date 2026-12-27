#include "rvs_gen.h"
#include "rvs_dec.h"
#include "rvs_util.h"
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

typedef struct {
    char *name;
    int H, W;
    float *rgb;  /* [H,W,3] 0..255 */
} Frame;

typedef struct {
    uint64_t s;
    int have_spare;
    double spare;
} Rng;

static double rng_uniform(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return (double)(x * 2685821657736338717ULL >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_normal(Rng *r) {
    if (r->have_spare) { r->have_spare = 0; return r->spare; }
    double u1 = rng_uniform(r), u2 = rng_uniform(r);
    if (u1 < 1e-12) u1 = 1e-12;
    double rad = sqrt(-2.0 * log(u1));
    r->spare = rad * sin(2.0 * M_PI * u2);
    r->have_spare = 1;
    return rad * cos(2.0 * M_PI * u2);
}

static int name_filter(const struct dirent *d) {
    size_t n = strlen(d->d_name);
    if (n < 4) return 0;
    const char *e = d->d_name + n - 4;
    return !strcmp(e, ".png") || !strcmp(e, ".jpg");
}

static void fill_lr_native(float *nat, const float *rgb, int H, int W, int Hp, int Wp) {
    for (int y = 0; y < Hp; y++) {
        int sy = y < H ? y : H - 1;
        for (int x = 0; x < Wp; x++) {
            int sx = x < W ? x : W - 1;
            const float *p = rgb + ((size_t)sy * W + sx) * 3;
            float *d = nat + ((size_t)y * Wp + x) * 3;
            d[0] = p[0] / 127.5f - 1.0f;
            d[1] = p[1] / 127.5f - 1.0f;
            d[2] = p[2] / 127.5f - 1.0f;
        }
    }
}

static const char *g_in_dir = NULL;
static void load_frame_row(void *vp, int row) {
    Frame *frames = (Frame *)vp;
    char path[2048];
    snprintf(path, sizeof path, "%s/%s", g_in_dir, frames[row].name);
    rvs_load_image(path, &frames[row].W, &frames[row].H, &frames[row].rgb);
}

static int emit_png(const char *dir, const char *name, rvs_buf out_f32, int H4, int W4) {
    char fn[2048];
    snprintf(fn, sizeof fn, "%s/%s", dir, name);
    return rvs_save_png(fn, (const float *)rvs_buf_ptr(out_f32), W4, H4);
}

/* Raw RGB24 output path: writes frames sequentially to a single stream.
 * Uses the identical [-1,1] float -> uint8 conversion formula as rvs_save_png
 * so the encoded video is bit-identical to the PNG path. */
static FILE *raw_out = NULL;
static int emit_raw_open(const char *path) {
    raw_out = fopen(path, "wb");
    return raw_out != NULL;
}
static int emit_raw(rvs_buf out_f32, int H4, int W4) {
    const float *rgb = (const float *)rvs_buf_ptr(out_f32);
    size_t npix = (size_t)W4 * H4;
    size_t n3 = npix * 3;
    static uint8_t *buf = NULL;
    static size_t buf_cap = 0;
    if (n3 > buf_cap) {
        free(buf);
        buf = (uint8_t *)malloc(n3);
        buf_cap = buf ? n3 : 0;
    }
    if (!buf) return 0;
#if defined(__ARM_NEON)
    {
        const float32x4_t vone = vdupq_n_f32(1.0f);
        const float32x4_t vsc = vdupq_n_f32(127.5f);
        const float32x4_t vhalf = vdupq_n_f32(0.5f);
        const int32x4_t vzero = vdupq_n_s32(0);
        const int32x4_t v255 = vdupq_n_s32(255);
        size_t k = 0;
        for (; k + 16 <= n3; k += 16) {
            float32x4_t a = vld1q_f32(rgb + k);
            float32x4_t b = vld1q_f32(rgb + k + 4);
            float32x4_t c = vld1q_f32(rgb + k + 8);
            float32x4_t d = vld1q_f32(rgb + k + 12);
            /* identical rounding to scalar: (x + 1) * 127.5 + 0.5, trunc, clamp */
            a = vaddq_f32(vmulq_f32(vaddq_f32(a, vone), vsc), vhalf);
            b = vaddq_f32(vmulq_f32(vaddq_f32(b, vone), vsc), vhalf);
            c = vaddq_f32(vmulq_f32(vaddq_f32(c, vone), vsc), vhalf);
            d = vaddq_f32(vmulq_f32(vaddq_f32(d, vone), vsc), vhalf);
            int32x4_t ia = vminq_s32(vmaxq_s32(vcvtq_s32_f32(a), vzero), v255);
            int32x4_t ib = vminq_s32(vmaxq_s32(vcvtq_s32_f32(b), vzero), v255);
            int32x4_t ic = vminq_s32(vmaxq_s32(vcvtq_s32_f32(c), vzero), v255);
            int32x4_t id = vminq_s32(vmaxq_s32(vcvtq_s32_f32(d), vzero), v255);
            int16x8_t lo = vcombine_s16(vmovn_s32(ia), vmovn_s32(ib));
            int16x8_t hi = vcombine_s16(vmovn_s32(ic), vmovn_s32(id));
            int8x16_t r = vcombine_s8(vmovn_s16(lo), vmovn_s16(hi));
            vst1q_s8((int8_t *)(buf + k), r);
        }
        for (; k < n3; k++) {
            float v = (rgb[k] + 1.0f) * 127.5f + 0.5f;
            int iv = (int)v;
            buf[k] = (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
        }
    }
#else
    for (size_t k = 0; k < n3; k++) {
        float v = (rgb[k] + 1.0f) * 127.5f + 0.5f;
        int iv = (int)v;
        buf[k] = (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }
#endif
    int ok = (fwrite(buf, 3, npix, raw_out) == npix);
    return ok;
}
static void emit_raw_close(void) { if (raw_out) { fclose(raw_out); raw_out = NULL; } }

/* Unified emit: raw stream when RVS_RAW_OUT is set, else PNG per frame. */
static int emit_frame(const char *dir, const char *name, rvs_buf out_f32, int H4, int W4) {
    if (raw_out) return emit_raw(out_f32, H4, W4);
    return emit_png(dir, name, out_f32, H4, W4);
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "--make-w8")) {
        const char *wdir = argv[2];
        const char *shader = getenv("RVS_SHADER");
        if (!shader) shader = RVS_DEFAULT_SHADER;
        char err[2048];
        rvs_ctx *ctx = rvs_ctx_new(shader, err, sizeof err);
        if (!ctx) { fprintf(stderr, "ctx: %s\n", err); return 1; }
        setenv("RVS_WRITE_W8", "1", 1);
        rvs_gen_weights gw;
        if (!rvs_gen_load(ctx, &gw, wdir, 1, err, sizeof err)) {
            fprintf(stderr, "make-w8: %s\n", err); return 1;
        }
        fprintf(stderr, "[rvs] int8-only generator weights ready\n");
        return 0;
    }
    if (argc < 4) {
        fprintf(stderr,
                "usage: relayvsr-c <lrFramesDir> <outDir> <weightsDir>\n"
                "       [--gen w8a8|bf16] [--window W] [--limit N] [--seed S] [--noise file]\n"
                "       [--shader path]\n");
        return 2;
    }
    const char *in_dir = argv[1], *out_dir = argv[2], *weights = argv[3];
    int gen_w8 = 1, window_size = 16, limit = 0;
    uint64_t seed = 42;
    const char *noise_file = NULL;
    const char *shader = getenv("RVS_SHADER"); if (!shader) shader = RVS_DEFAULT_SHADER;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--gen") && i + 1 < argc) { gen_w8 = strcmp(argv[++i], "bf16") != 0; }
        else if (!strcmp(argv[i], "--window") && i + 1 < argc) { window_size = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) { limit = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) { seed = strtoull(argv[++i], NULL, 10); }
        else if (!strcmp(argv[i], "--noise") && i + 1 < argc) { noise_file = argv[++i]; }
        else if (!strcmp(argv[i], "--shader") && i + 1 < argc) { shader = argv[++i]; }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (window_size < 2) { fprintf(stderr, "window must be >= 2\n"); return 2; }

    struct dirent **namelist = NULL;
    int nfiles = scandir(in_dir, &namelist, name_filter, NULL);
    if (nfiles <= 0) { fprintf(stderr, "no frames in %s\n", in_dir); return 1; }
    int nscanned = nfiles;  /* total entries to free after limit truncation */
    if (limit > 0 && limit < nfiles) nfiles = limit;

    Frame *frames = (Frame *)calloc((size_t)nfiles, sizeof(Frame));
    int H = 0, W = 0;
    {
        double tl = rvs_seconds();
        /* Decode PNGs in parallel: rvs_load_image is thread-safe (ImageIO). */
        g_in_dir = in_dir;
        for (int i = 0; i < nfiles; i++) frames[i].name = strdup(namelist[i]->d_name);
        rvs_parallel_rows(nfiles, 8, (rvs_row_fn)load_frame_row, frames);
        fprintf(stderr, "[rvs] frames loaded (%.2fs)\n", rvs_seconds() - tl);
        for (int i = 0; i < nfiles; i++) {
            if (frames[i].rgb == NULL) {
                fprintf(stderr, "cannot load frame %d\n", i); return 1;
            }
        }
        H = frames[0].H; W = frames[0].W;
        for (int i = 1; i < nfiles; i++) {
            if (frames[i].H != H || frames[i].W != W) {
                fprintf(stderr, "frame sizes differ\n"); return 1;
            }
        }
    }
    for (int i = 0; i < nfiles; i++) free(namelist[i]);
    for (int i = nfiles; i < nscanned; i++) free(namelist[i]);
    free(namelist);
    if (!rvs_img_ensure_dir(out_dir)) { fprintf(stderr, "cannot create %s\n", out_dir); return 1; }
    int Hp = RVS_ROUND_UP(H, 8), Wp = RVS_ROUND_UP(W, 8);
    fprintf(stderr, "[rvs] %d frames %dx%d -> %dx%d (window %d, gen %s)\n", nfiles, W, H, W * 4, H * 4,
            window_size, gen_w8 ? "w8a8" : "bf16");

    char err[2048];
    rvs_ctx *ctx = rvs_ctx_new(shader, err, sizeof err);
    if (!ctx) { fprintf(stderr, "ctx: %s\n", err); return 1; }
    double t0 = rvs_seconds();
    rvs_gen_weights gw;
    if (!rvs_gen_load(ctx, &gw, weights, gen_w8, err, sizeof err)) { fprintf(stderr, "gen load: %s\n", err); return 1; }
    double t1 = rvs_seconds();
    rvs_dec_weights dw;
    if (!rvs_dec_load(ctx, &dw, weights, err, sizeof err)) { fprintf(stderr, "dec load: %s\n", err); return 1; }
    struct rvs_gen_state *gs = rvs_gen_state_new(ctx, &gw, Hp, Wp, err, sizeof err);
    if (!gs) { fprintf(stderr, "gen state: %s\n", err); return 1; }
    rvs_dec_state *ds = rvs_dec_state_new(ctx, &dw, Hp, Wp, err, sizeof err);
    if (!ds) { fprintf(stderr, "dec state: %s\n", err); return 1; }
    fprintf(stderr, "[rvs] weights gen %.1fs dec %.1fs, states %.1fs\n", t1 - t0, rvs_seconds() - t1, rvs_seconds() - t0);

    const char *raw_path = getenv("RVS_RAW_OUT");
    if (raw_path && *raw_path) {
        if (!emit_raw_open(raw_path)) { fprintf(stderr, "cannot open raw out %s\n", raw_path); return 1; }
        fprintf(stderr, "[rvs] raw RGB24 output -> %s\n", raw_path);
    }

    float *noise_data = NULL;
    size_t noise_total = 0, noise_off = 0;
    if (noise_file) {
        FILE *f = fopen(noise_file, "rb");
        if (!f) { fprintf(stderr, "cannot open noise %s\n", noise_file); return 1; }
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        noise_data = (float *)malloc((size_t)sz);
        if (fread(noise_data, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "noise read failed\n"); return 1; }
        fclose(f);
        noise_total = (size_t)sz / 4;
    }
    int lh, lw, gn;
    rvs_gen_state_dims(gs, &lh, &lw, &gn);
    size_t noise_elems = (size_t)lh * lw * 48;
    Rng rng = { seed ? seed : 42, 0, 0.0 };
    double rng_spare_unused = 0; (void)rng_spare_unused;

    int start_slot = -1, first_window = 1;
    int *window = (int *)malloc(sizeof(int) * (size_t)(window_size + 1));
    int wlen = 0;
    int emitted = 0;
    double gen_time = 0, cond_time = 0, dec_time = 0;
    int keyframes = 0;

    /* decode one interval: window holds frame indices */
    for (int fi = 0; fi < nfiles; fi++) {
        if (start_slot < 0) {
            /* keyframe for frame fi */
            double ts = rvs_seconds();
            fill_lr_native((float *)rvs_buf_ptr(*rvs_gen_state_lr_native(gs)), frames[fi].rgb, H, W, Hp, Wp);
            float *nz = (float *)rvs_buf_ptr(*rvs_gen_state_noise(gs));
            if (noise_data) {
                if (noise_off + noise_elems > noise_total) { fprintf(stderr, "noise file too short\n"); return 1; }
                memcpy(nz, noise_data + noise_off, noise_elems * 4);
                noise_off += noise_elems;
            } else {
                for (size_t e = 0; e < noise_elems; e++) nz[e] = (float)rng_normal(&rng);
            }
            if (!rvs_gen_step(ctx, &gw, gs, *rvs_gen_state_noise(gs), *rvs_gen_state_z(gs), err, sizeof err)) {
                fprintf(stderr, "gen step: %s\n", err); return 1;
            }
            gen_time += rvs_seconds() - ts; keyframes++;
            ts = rvs_seconds();
            if (!rvs_dec_prepare_condition(ctx, &dw, ds, 0, *rvs_gen_state_z(gs), err, sizeof err)) {
                fprintf(stderr, "cond 0: %s\n", err); return 1;
            }
            cond_time += rvs_seconds() - ts;
            start_slot = 0;
            window[0] = fi; wlen = 1;
            continue;
        }
        window[wlen++] = fi;
        int do_decode = (wlen == window_size);
        if (!do_decode && fi == nfiles - 1) do_decode = 1; /* finish partial */
        while (do_decode) {
            int end_slot = 1 - start_slot;
            int end_idx = window[wlen - 1];
            if (wlen > 1) {
                double ts = rvs_seconds();
                fill_lr_native((float *)rvs_buf_ptr(*rvs_gen_state_lr_native(gs)), frames[end_idx].rgb, H, W, Hp, Wp);
                float *nz = (float *)rvs_buf_ptr(*rvs_gen_state_noise(gs));
                if (noise_data) {
                    if (noise_off + noise_elems > noise_total) { fprintf(stderr, "noise file too short\n"); return 1; }
                    memcpy(nz, noise_data + noise_off, noise_elems * 4);
                    noise_off += noise_elems;
                } else {
                    for (size_t e = 0; e < noise_elems; e++) nz[e] = (float)rng_normal(&rng);
                }
                if (!rvs_gen_step(ctx, &gw, gs, *rvs_gen_state_noise(gs), *rvs_gen_state_z(gs), err, sizeof err)) {
                    fprintf(stderr, "gen step: %s\n", err); return 1;
                }
                gen_time += rvs_seconds() - ts; keyframes++;
                ts = rvs_seconds();
                if (!rvs_dec_prepare_condition(ctx, &dw, ds, end_slot, *rvs_gen_state_z(gs), err, sizeof err)) {
                    fprintf(stderr, "cond end: %s\n", err); return 1;
                }
                cond_time += rvs_seconds() - ts;
            }
            if (!rvs_dec_begin_stream(ctx, &dw, ds, start_slot, end_slot, err, sizeof err)) {
                fprintf(stderr, "begin stream: %s\n", err); return 1;
            }
            for (int wi = 0; wi < wlen; wi++) {
                int idx = window[wi];
                double ts = rvs_seconds();
                fill_lr_native((float *)rvs_buf_ptr(*rvs_gen_state_lr_native(gs)), frames[idx].rgb, H, W, Hp, Wp);
                if (!rvs_dec_step(ctx, &dw, ds, H, W, *rvs_gen_state_lr_native(gs), *rvs_dec_state_out(ds), err, sizeof err)) {
                    fprintf(stderr, "dec step: %s\n", err); return 1;
                }
                dec_time += rvs_seconds() - ts;
                if (first_window || wi > 0) {
                    if (!emit_frame(out_dir, frames[idx].name, *rvs_dec_state_out(ds), H * 4, W * 4)) {
                        fprintf(stderr, "save png failed for %s\n", frames[idx].name); return 1;
                    }
                    emitted++;
                }
            }
            first_window = 0;
            window[0] = window[wlen - 1];
            wlen = 1;
            start_slot = end_slot;
            do_decode = 0;
        }
    }
    /* finish an open window (e.g. a single-frame clip) */
    if (start_slot >= 0 && !(wlen == 1 && !first_window)) {
        int end_slot = wlen > 1 ? 1 - start_slot : start_slot;
        if (!rvs_dec_begin_stream(ctx, &dw, ds, start_slot, end_slot, err, sizeof err)) {
            fprintf(stderr, "begin stream finish: %s\n", err); return 1;
        }
        for (int wi = 0; wi < wlen; wi++) {
            int idx = window[wi];
            fill_lr_native((float *)rvs_buf_ptr(*rvs_gen_state_lr_native(gs)), frames[idx].rgb, H, W, Hp, Wp);
            double ts = rvs_seconds();
            if (!rvs_dec_step(ctx, &dw, ds, H, W, *rvs_gen_state_lr_native(gs), *rvs_dec_state_out(ds), err, sizeof err)) {
                fprintf(stderr, "dec step finish: %s\n", err); return 1;
            }
            dec_time += rvs_seconds() - ts;
            if (first_window || wi > 0) {
                if (!emit_frame(out_dir, frames[idx].name, *rvs_dec_state_out(ds), H * 4, W * 4)) {
                    fprintf(stderr, "save png failed for %s\n", frames[idx].name); return 1;
                }
                emitted++;
            }
        }
        first_window = 0;
    }
    emit_raw_close();
    fprintf(stderr, "[rvs] gen %.2fs (%d kf) cond %.2fs dec %.2fs, emitted %d frames\n",
            gen_time, keyframes, cond_time, dec_time, emitted);
    return 0;
}
