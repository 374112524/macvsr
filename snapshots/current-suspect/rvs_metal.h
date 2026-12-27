#ifndef RVS_METAL_H
#define RVS_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rvs_ctx rvs_ctx;

typedef struct {
    void *mtl;      /* retained id<MTLBuffer> */
    void *cpu;      /* CPU-visible base pointer of the buffer (without offset) */
    size_t bytes;   /* length of this view */
    size_t offset;  /* byte offset of this view inside the MTL buffer */
    int own;        /* whether this value owns the retained Metal buffer */
} rvs_buf;

rvs_ctx *rvs_ctx_new(const char *metal_path, char *err, size_t err_size);
void rvs_ctx_free(rvs_ctx *ctx);
const char *rvs_ctx_error(rvs_ctx *ctx);
void rvs_ctx_set_error(rvs_ctx *ctx, const char *fmt, ...);

/* Allocation (shared/unified storage, CPU+GPU visible). zero=1 memset 0. */
rvs_buf rvs_buf_new(rvs_ctx *ctx, size_t bytes, int zero);
/* Wrap immutable file memory when the platform permits it. Falls back to rvs_buf_new+copy. */
rvs_buf rvs_buf_from_bytes(rvs_ctx *ctx, const void *ptr, size_t bytes);
void rvs_ctx_keep_mapping(rvs_ctx *ctx, void *map, size_t bytes);
/* View of a sub-range of an existing buffer (shares storage, do not free). */
rvs_buf rvs_buf_view(rvs_buf parent, size_t offset, size_t bytes);
void rvs_buf_free(rvs_ctx *ctx, rvs_buf b);
static inline void *rvs_buf_ptr(rvs_buf b) {
    return (void *)((uint8_t *)b.cpu + b.offset);
}

/* Report payload overruns caught by the RVS_GUARD=1 canaries (no-op unless enabled). */
void rvs_check_guards(rvs_ctx *ctx, const char *where);

int rvs_begin(rvs_ctx *ctx);
int rvs_dispatch(rvs_ctx *ctx, const char *kernel,
                 uint32_t gx, uint32_t gy, uint32_t gz,
                 uint32_t tx, uint32_t ty, uint32_t tz,
                 const rvs_buf *bufs, int nbufs,
                 const void *params, size_t params_size);
int rvs_submit(rvs_ctx *ctx);
int rvs_wait_idle(rvs_ctx *ctx);

double rvs_seconds(void);

#ifdef __cplusplus
}
#endif

#endif
