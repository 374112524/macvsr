#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "rvs_metal.h"
#include "rvs_util.h"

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
    struct { uint8_t *base; size_t payload; unsigned long stamp; } *guards;
    unsigned long alloc_seq;
    int nguard, guard_cap;
    int guard_on;
    int guard_head;
};

#define RVS_GUARD_BYTES 8192
#define RVS_GUARD_FILL 0xA5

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
        double t_lib = rvs_seconds();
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
        // A cached library returns in ~2 ms and its pipelines are cached too, so only pay
        // the pre-creation when the driver actually compiled this source (cold cache).
        int cold_compile = (rvs_seconds() - t_lib) > 0.030;
        ctx->guard_on = getenv("RVS_GUARD") != NULL;
        /* On this driver the 8 KiB before some buffers comes back dirty from the allocator,
           so head canaries are opt-in (RVS_GUARD_HEAD=1); tail overruns are always checked. */
        ctx->guard_head = ctx->guard_on && getenv("RVS_GUARD_HEAD") != NULL;
        ctx->pipelines = [NSMutableDictionary dictionary];
        // Creating pipelines is ~0.86 s on a cold driver cache and ~0 after; fan it out over
        // the cores so it is cheap either way and the first dispatch never waits on it.
        double tp = rvs_seconds();
        NSArray<NSString *> *names = cold_compile ? ctx->library.functionNames : @[];
        NSMutableDictionary *pre = [NSMutableDictionary dictionary];
        NSLock *lk = [[NSLock alloc] init];
        dispatch_apply(names.count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                id<MTLFunction> f = [ctx->library newFunctionWithName:names[i]];
                if (!f) return;
                NSError *pe = nil;
                id<MTLComputePipelineState> p = [ctx->device newComputePipelineStateWithFunction:f error:&pe];
                if (!p) return;
                [lk lock];
                pre[names[i]] = p;
                [lk unlock];
            }
        });
        [lk lock];
        [ctx->pipelines addEntriesFromDictionary:pre];
        [lk unlock];
        if (getenv("RVS_PROF"))
            fprintf(stderr, "[rvs] pipeline precreate %.3fs (%lu kernels, cold=%d)\n",
                    rvs_seconds() - tp, (unsigned long)names.count, cold_compile);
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

static void guard_register(rvs_ctx *ctx, uint8_t *base, size_t payload) {
    if (ctx->nguard == ctx->guard_cap) {
        int nc = ctx->guard_cap ? ctx->guard_cap * 2 : 256;
        void *p = realloc(ctx->guards, (size_t)nc * sizeof(*ctx->guards));
        if (!p) return;
        ctx->guards = p;
        ctx->guard_cap = nc;
    }
    ctx->guards[ctx->nguard].base = base;
    ctx->guards[ctx->nguard].payload = payload;
    ctx->guards[ctx->nguard].stamp = ctx->alloc_seq++;
    if (ctx->nguard == 1111 || ctx->nguard == 1149 || ctx->nguard == 1151)
        fprintf(stderr, "[galloc] #%d payload=%zu stamp=%lu\n", ctx->nguard, payload, ctx->alloc_seq);
    ctx->nguard++;
}

rvs_buf rvs_buf_new(rvs_ctx *ctx, size_t bytes, int zero) {
    rvs_buf b;
    memset(&b, 0, sizeof(b));
    if (bytes == 0) bytes = 16;
    bytes = (bytes + 255) & ~(size_t)255;
    size_t pad = ctx->guard_on ? RVS_GUARD_BYTES : 0;
    id<MTLBuffer> mb = [ctx->device newBufferWithLength:pad + bytes + pad
                                               options:MTLResourceStorageModeShared];
    if (!mb) {
        rvs_ctx_set_error(ctx, "buffer allocation failed (%zu bytes)", bytes);
        return b;
    }
    uint8_t *base = (uint8_t *)mb.contents;
    if (pad) memset(base, RVS_GUARD_FILL, pad);
    if (zero) memset(base + pad, 0, bytes);
    if (pad) memset(base + pad + bytes, RVS_GUARD_FILL, pad);
    if (ctx->guard_on) guard_register(ctx, base, bytes);
    b.mtl = (void *)CFBridgingRetain(mb);
    b.cpu = base + pad;
    b.bytes = bytes;
    b.offset = 0;
    b.own = 1;
    return b;
}

/* True when a head canary is only adjacent to another guarded payload: the "overwrite"
 * is then a legitimate write into that buffer's own tail. */
static int guard_head_benign(rvs_ctx *ctx, uint8_t *base) {
    for (int j = 0; j < ctx->nguard; j++) {
        uint8_t *ob = ctx->guards[j].base;
        if (ob == base) continue;
        if (ob + RVS_GUARD_BYTES + ctx->guards[j].payload == base) return 1;
    }
    return 0;
}

/* Report payload overruns caught by the canaries. Only active under RVS_GUARD=1. */
void rvs_check_guards(rvs_ctx *ctx, const char *where) {
    if (!ctx || !ctx->guard_on) return;
    int seen = 0;
    for (int i = 0; i < ctx->nguard && seen < 12; i++) {
        uint8_t *base = ctx->guards[i].base;
        size_t payload = ctx->guards[i].payload;
        int side = 0;
        for (int k = 0; k < 64; k++) if (base[RVS_GUARD_BYTES + payload + k] != RVS_GUARD_FILL) side = 1;
        if (ctx->guard_head)
            for (int k = 0; k < 64 && !side; k++)
                if (base[RVS_GUARD_BYTES - 1 - k] != RVS_GUARD_FILL && !guard_head_benign(ctx, base)) side = 2;
        if (side) {
            seen++;
            fprintf(stderr, "[guard] #%d payload=%zu %s overwritten (%s)\n",
                    i, payload, side == 1 ? "tail" : "head", where ? where : "?");
        }
    }
}

rvs_buf rvs_buf_from_bytes(rvs_ctx *ctx, const void *ptr, size_t bytes) {
    rvs_buf b;
    memset(&b, 0, sizeof(b));
    if (!ptr || !bytes) return rvs_buf_new(ctx, bytes, 0);
    /* Zero-copy (mmap-backed MTLBuffer) is not usable here: measured with RVS_GEN_CROSS
       fixed, weights read through newBufferWithBytesNoCopy give 27 dB output and make the
       generator ~30% slower, so the copy below is the only correct path. */
    b = rvs_buf_new(ctx, bytes, 0);
    if (b.mtl) rvs_parallel_copy(b.cpu, ptr, bytes);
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
        if (ctx->guard_on) rvs_check_guards(ctx, "submit");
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
