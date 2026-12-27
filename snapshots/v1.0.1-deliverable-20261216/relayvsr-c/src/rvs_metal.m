#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "rvs_metal.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

struct rvs_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
    id<MTLCommandBuffer> cmd;
    id<MTLComputeCommandEncoder> enc;
    char error[2048];
    struct { void *ptr; size_t bytes; } *maps;
    int nmap;
};

double rvs_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void rvs_ctx_set_error(rvs_ctx *ctx, const char *fmt, ...) {
    if (!ctx) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ctx->error, sizeof(ctx->error), fmt, ap);
    va_end(ap);
}

const char *rvs_ctx_error(rvs_ctx *ctx) {
    return ctx ? ctx->error : "no context";
}

rvs_ctx *rvs_ctx_new(const char *metal_path, char *err, size_t err_size) {
    @autoreleasepool {
        rvs_ctx *ctx = (rvs_ctx *)calloc(1, sizeof(rvs_ctx));
        if (!ctx) {
            if (err && err_size) snprintf(err, err_size, "out of memory");
            return NULL;
        }
        ctx->device = MTLCreateSystemDefaultDevice();
        if (!ctx->device) {
            if (err && err_size) snprintf(err, err_size, "no Metal device");
            free(ctx);
            return NULL;
        }
        ctx->queue = [ctx->device newCommandQueue];
        if (!ctx->queue) {
            if (err && err_size) snprintf(err, err_size, "no command queue");
            free(ctx);
            return NULL;
        }
        NSError *e = nil;
        NSString *path = [NSString stringWithUTF8String:metal_path];
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
        // Portability fallback: a binary built on another machine can carry a stale
        // absolute default path. Try CWD-relative locations when the given path fails.
        if (!src && !getenv("RVS_SHADER")) {
            const char *fallbacks[] = { "src/rvs_kernels.metal", "rvs_kernels.metal", NULL };
            for (int fi = 0; fallbacks[fi] && !src; fi++) {
                NSString *fp = [NSString stringWithUTF8String:fallbacks[fi]];
                e = nil;
                src = [NSString stringWithContentsOfFile:fp encoding:NSUTF8StringEncoding error:&e];
            }
        }
        if (!src) {
            if (err && err_size)
                snprintf(err, err_size, "cannot read shader %s: %s", metal_path,
                         e ? e.localizedDescription.UTF8String : "?");
            free(ctx);
            return NULL;
        }
        MTLCompileOptions *opt = [[MTLCompileOptions alloc] init];
        const char *math_mode = getenv("RVS_MATH");
        opt.mathMode = (math_mode && !strcmp(math_mode, "fast")) ? MTLMathModeFast : MTLMathModeSafe;
        opt.preprocessorMacros = @{ @"RVS_TENSOR": @"1" };
        ctx->library = [ctx->device newLibraryWithSource:src options:opt error:&e];
        if (!ctx->library) {
            if (err && err_size)
                snprintf(err, err_size, "shader compile failed: %s",
                         e ? e.localizedDescription.UTF8String : "?");
            free(ctx);
            return NULL;
        }
        ctx->pipelines = [NSMutableDictionary dictionary];
        return ctx;
    }
}

void rvs_ctx_free(rvs_ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->enc) { [ctx->enc endEncoding]; ctx->enc = nil; }
        if (ctx->cmd) { [ctx->cmd commit]; [ctx->cmd waitUntilCompleted]; ctx->cmd = nil; }
        ctx->pipelines = nil;
        ctx->library = nil;
        /* no-copy weight buffers may still retain these mappings; leave them for
           process exit rather than unmapping underneath a live MTLBuffer. */
        free(ctx->maps);
        ctx->queue = nil;
        ctx->device = nil;
    }
    free(ctx);
}

static id<MTLComputePipelineState> rvs_pipeline(rvs_ctx *ctx, const char *name) {
    NSString *key = [NSString stringWithUTF8String:name];
    id<MTLComputePipelineState> p = ctx->pipelines[key];
    if (p) return p;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:key];
    if (!fn) {
        rvs_ctx_set_error(ctx, "kernel not found: %s", name);
        return nil;
    }
    NSError *e = nil;
    p = [ctx->device newComputePipelineStateWithFunction:fn error:&e];
    if (!p) {
        rvs_ctx_set_error(ctx, "pipeline %s failed: %s", name,
                          e ? e.localizedDescription.UTF8String : "?");
        return nil;
    }
    ctx->pipelines[key] = p;
    return p;
}

rvs_buf rvs_buf_new(rvs_ctx *ctx, size_t bytes, int zero) {
    rvs_buf b;
    memset(&b, 0, sizeof(b));
    if (bytes == 0) bytes = 16;
    bytes = (bytes + 255) & ~(size_t)255;
    id<MTLBuffer> mb = [ctx->device newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
    if (!mb) {
        rvs_ctx_set_error(ctx, "buffer allocation failed (%zu bytes)", bytes);
        return b;
    }
    if (zero) memset(mb.contents, 0, bytes);
    b.mtl = (void *)CFBridgingRetain(mb);
    b.cpu = mb.contents;
    b.bytes = bytes;
    b.offset = 0;
    b.own = 1;
    return b;
}

rvs_buf rvs_buf_from_bytes(rvs_ctx *ctx, const void *ptr, size_t bytes) {
    rvs_buf b;
    memset(&b, 0, sizeof(b));
    if (!ptr || !bytes) return rvs_buf_new(ctx, bytes, 0);
    // Zero-copy (mmap-backed MTLBuffer) produced incorrect weights on this platform.
    // Default to an explicit copy; opt in only via RVS_ZERO_COPY_WEIGHTS=1.
    if (getenv("RVS_ZERO_COPY_WEIGHTS")) {
        long ps = sysconf(_SC_PAGESIZE);
        uintptr_t base = (uintptr_t)ptr & ~(uintptr_t)(ps - 1);
        size_t head = (size_t)((uintptr_t)ptr - base);
        size_t mapping = (head + bytes + (size_t)ps - 1) & ~((size_t)ps - 1);
        id<MTLBuffer> mb = [ctx->device newBufferWithBytesNoCopy:(void *)base
                                                           length:mapping
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
        if (mb) {
            b.mtl = (void *)CFBridgingRetain(mb);
            b.cpu = (void *)base;
            b.bytes = bytes;
            b.offset = head;
            b.own = 1;
            return b;
        }
    }
    b = rvs_buf_new(ctx, bytes, 0);
    if (b.mtl) memcpy(b.cpu, ptr, bytes);
    return b;
}

void rvs_ctx_keep_mapping(rvs_ctx *ctx, void *map, size_t bytes) {
    if (!map) return;
    void *p = realloc(ctx->maps, (size_t)(ctx->nmap + 1) * sizeof(*ctx->maps));
    if (!p) return;
    ctx->maps = p;
    ctx->maps[ctx->nmap].ptr = map;
    ctx->maps[ctx->nmap].bytes = bytes;
    ctx->nmap++;
}

rvs_buf rvs_buf_view(rvs_buf parent, size_t offset, size_t bytes) {
    rvs_buf b = parent;
    b.offset = parent.offset + offset;
    b.bytes = bytes;
    b.own = 0;
    return b;
}

void rvs_buf_free(rvs_ctx *ctx, rvs_buf b) {
    (void)ctx;
    if (b.mtl && b.own) {
        CFBridgingRelease(b.mtl);
    }
}

int rvs_begin(rvs_ctx *ctx) {
    if (ctx->cmd) {
        rvs_ctx_set_error(ctx, "rvs_begin while a command buffer is open");
        return 0;
    }
    ctx->cmd = [ctx->queue commandBuffer];
    ctx->enc = nil;
    if (!ctx->cmd) {
        rvs_ctx_set_error(ctx, "command buffer allocation failed");
        return 0;
    }
    return 1;
}

int rvs_dispatch(rvs_ctx *ctx, const char *kernel,
                 uint32_t gx, uint32_t gy, uint32_t gz,
                 uint32_t tx, uint32_t ty, uint32_t tz,
                 const rvs_buf *bufs, int nbufs,
                 const void *params, size_t params_size) {
    if (!ctx->cmd) {
        if (!rvs_begin(ctx)) return 0;
    }
    id<MTLComputePipelineState> p = rvs_pipeline(ctx, kernel);
    if (!p) return 0;
    if (!ctx->enc) {
        ctx->enc = [ctx->cmd computeCommandEncoder];
        if (!ctx->enc) {
            rvs_ctx_set_error(ctx, "encoder allocation failed");
            return 0;
        }
    }
    [ctx->enc setComputePipelineState:p];
    for (int i = 0; i < nbufs; i++) {
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)bufs[i].mtl;
        [ctx->enc setBuffer:mb offset:bufs[i].offset atIndex:(NSUInteger)i];
    }
    if (params && params_size) {
        [ctx->enc setBytes:params length:params_size atIndex:(NSUInteger)nbufs];
    }
    [ctx->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
             threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    /* Dispatches in one encoder may overlap. Every following kernel consumes the
       previous kernel's outputs, so make buffer writes visible before continuing. */
    if (!getenv("RVS_NO_BARRIER"))
        [ctx->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 1;
}

int rvs_submit(rvs_ctx *ctx) {
    @autoreleasepool {
        if (ctx->enc) {
            [ctx->enc endEncoding];
            ctx->enc = nil;
        }
        if (!ctx->cmd) return 1;
        [ctx->cmd commit];
        [ctx->cmd waitUntilCompleted];
        if (ctx->cmd.status != MTLCommandBufferStatusCompleted) {
            NSError *e = ctx->cmd.error;
            rvs_ctx_set_error(ctx, "GPU command failed: %s",
                              e ? e.localizedDescription.UTF8String : "unknown");
            ctx->cmd = nil;
            return 0;
        }
        ctx->cmd = nil;
    }
    return 1;
}

int rvs_wait_idle(rvs_ctx *ctx) {
    return rvs_submit(ctx);
}
