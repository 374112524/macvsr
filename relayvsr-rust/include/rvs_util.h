#ifndef RVS_UTIL_H
#define RVS_UTIL_H

#include <stddef.h>
#include <stdint.h>

static inline float rvs_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t rvs_f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float rvs_f16_to_f32(uint16_t bits) {
    _Float16 h;
    __builtin_memcpy(&h, &bits, 2);
    return (float)h;
}
static inline uint16_t rvs_f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    uint16_t b;
    __builtin_memcpy(&b, &h, 2);
    return b;
}

/* safetensors mmap reader */
typedef struct {
    char *name;
    int dtype;          /* 0 unknown,1 f32,2 bf16,3 f16,4 i8 ... (rvs_dtype) */
    int ndim;
    int64_t shape[8];
    size_t offset;      /* byte offset from data base */
    size_t nbytes;
} rvs_st_entry;

typedef struct {
    void *map;
    size_t map_size;
    size_t data_base;
    rvs_st_entry *entries;
    int count;
} rvs_st_file;

enum { RVS_DT_UNKNOWN = 0, RVS_DT_F32, RVS_DT_BF16, RVS_DT_F16, RVS_DT_I8, RVS_DT_U8, RVS_DT_OTHER };
int rvs_st_open(rvs_st_file *f, const char *path, char *err, size_t err_size);
void rvs_st_close(rvs_st_file *f);
const rvs_st_entry *rvs_st_find(const rvs_st_file *f, const char *name);
const void *rvs_st_data(const rvs_st_file *f, const rvs_st_entry *e);

/* image io (rvs_image.m) */
int rvs_load_image(const char *path, int *w, int *h, float **rgb255);
int rvs_save_png(const char *path, const float *rgb, int w, int h); /* rgb in [-1,1] */
void rvs_free_image(float *p);
int rvs_img_ensure_dir(const char *dir);

/* Parallel memcpy from an mmap'd source (page faults dominate); falls back to memcpy
 * for small sizes. Falls back to memcpy if the pool cannot start. */
void rvs_parallel_copy(void *dst, const void *src, size_t bytes);

typedef void (*rvs_row_fn)(void *arg, int row);
void rvs_parallel_rows(int nrows, int nthreads, rvs_row_fn fn, void *arg);
int rvs_cpu_count(void);

/* minimal safetensors writer (used to persist int8-only generator weights) */
typedef struct {
    const char *name;
    int dtype; /* RVS_DT_* */
    int ndim;
    int64_t shape[4];
    const void *data;
    size_t nbytes;
} rvs_st_out_entry;
int rvs_st_write_safetensors(const char *path, const rvs_st_out_entry *entries, int count,
                             char *err, size_t err_size);

#endif
