/*
 * vt_native.m — Apple VideoToolbox native post-processing bridge for relayvsr-mac.
 *
 * Ported from ~/h3.c/h3_superres.m and ~/h3.c/tools/vtfrc.m:
 *   1. VTFrameProcessor / VTSuperResolutionScalerConfiguration HQ 4x
 *      (macOS 26+, image input type, input <= 1920 on each side).
 *   2. VTFrameProcessor / VTFrameRateConversionConfiguration frame interpolation
 *      (macOS 15.4+, uniform/variable phases, RGBA16F buffers).
 *
 * VideoToolbox is weak-linked by build.rs so the binary still launches on older
 * macOS; every call preflights availability before touching the classes.
 */

#import <Foundation/Foundation.h>
#import <VideoToolbox/VTFrameProcessor.h>
#import <VideoToolbox/VTFrameProcessor_SuperResolutionScaler.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RVS_VT_FMT kCVPixelFormatType_64RGBAHalf
#define RVS_VT_HQ4_SCALE 4
#define RVS_VT_MAX_INPUT_SIDE 1920
#define RVS_VT_MAX_PHASES 16

static void rvs_vt_set_err(char *err, size_t err_size, NSString *msg) {
    if (!err || err_size == 0) return;
    const char *text = msg ? msg.UTF8String : NULL;
    snprintf(err, err_size, "%s", (text && *text) ? text : "VideoToolbox error");
}

static void rvs_vt_set_err_c(char *err, size_t err_size, const char *msg) {
    if (!err || err_size == 0) return;
    snprintf(err, err_size, "%s", msg ? msg : "VideoToolbox error");
}

static inline uint8_t rvs_vt_clamp8(float v) {
    if (v < 0.f) return 0;
    if (v > 255.f) return 255;
    return (uint8_t)lroundf(v);
}

static CVPixelBufferRef rvs_vt_make_pb(size_t w, size_t h) {
    NSDictionary *attrs = @{
        (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey : @YES,
        (__bridge NSString *)kCVPixelBufferWidthKey : @(w),
        (__bridge NSString *)kCVPixelBufferHeightKey : @(h),
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey : @(RVS_VT_FMT),
    };
    CVPixelBufferRef pb = NULL;
    CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, w, h, RVS_VT_FMT,
                                     (__bridge CFDictionaryRef)attrs, &pb);
    return (r == kCVReturnSuccess && pb) ? pb : NULL;
}

/* Packed RGB24 -> RGBA16F [0,1]. */
static BOOL rvs_vt_rgb24_to_rgah(const uint8_t *rgb, size_t w, size_t h,
                                 CVPixelBufferRef pb) {
    if (CVPixelBufferLockBaseAddress(pb, 0) != kCVReturnSuccess) return NO;
    __fp16 *dst = (__fp16 *)CVPixelBufferGetBaseAddress(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb) / sizeof(__fp16);
    if (!dst) {
        CVPixelBufferUnlockBaseAddress(pb, 0);
        return NO;
    }
    for (size_t y = 0; y < h; y++) {
        const uint8_t *s = rgb + y * w * 3;
        __fp16 *d = dst + y * stride;
        for (size_t x = 0; x < w; x++) {
            d[x * 4 + 0] = (__fp16)(s[x * 3 + 0] / 255.f);
            d[x * 4 + 1] = (__fp16)(s[x * 3 + 1] / 255.f);
            d[x * 4 + 2] = (__fp16)(s[x * 3 + 2] / 255.f);
            d[x * 4 + 3] = (__fp16)1.0f;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return YES;
}

/* RGBA16F -> packed RGB24, rounded like h3_sr_clamp8. */
static BOOL rvs_vt_rgah_to_rgb24(CVPixelBufferRef pb, uint8_t *rgb,
                                 size_t w, size_t h) {
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) !=
        kCVReturnSuccess) return NO;
    const __fp16 *src = (const __fp16 *)CVPixelBufferGetBaseAddress(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb) / sizeof(__fp16);
    if (!src) {
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        return NO;
    }
    for (size_t y = 0; y < h; y++) {
        const __fp16 *s = src + y * stride;
        uint8_t *d = rgb + y * w * 3;
        for (size_t x = 0; x < w; x++) {
            d[x * 3 + 0] = rvs_vt_clamp8((float)s[x * 4 + 0] * 255.f);
            d[x * 3 + 1] = rvs_vt_clamp8((float)s[x * 4 + 1] * 255.f);
            d[x * 3 + 2] = rvs_vt_clamp8((float)s[x * 4 + 2] * 255.f);
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    return YES;
}

/* ---------------- HQ 4x super resolution ---------------- */

@interface RvsVtHq4Ctx : NSObject
@property(nonatomic, strong) VTFrameProcessor *proc;
@property(nonatomic) size_t width;
@property(nonatomic) size_t height;
@property(nonatomic) int64_t frameIndex;
@end

@implementation RvsVtHq4Ctx
@end

static BOOL rvs_vt_macos_at_least(NSInteger major, NSInteger minor, NSInteger patch) {
    NSOperatingSystemVersion v = {major, minor, patch};
    return [[NSProcessInfo processInfo] isOperatingSystemAtLeastVersion:v];
}

int rvs_vt_hq4_available(void) {
    if (!rvs_vt_macos_at_least(26, 0, 0)) return 0;
    Class cls = NSClassFromString(@"VTSuperResolutionScalerConfiguration");
    if (!cls) return 0;
    return [VTSuperResolutionScalerConfiguration isSupported] ? 1 : 0;
}

int rvs_vt_frc_available(void) {
    if (!rvs_vt_macos_at_least(15, 4, 0)) return 0;
    return NSClassFromString(@"VTFrameRateConversionConfiguration") != nil ? 1 : 0;
}

int rvs_vt_hq4_preflight(int width, int height, char *err, size_t err_size) {
    if (err && err_size) err[0] = 0;
    if (!rvs_vt_hq4_available()) {
        rvs_vt_set_err_c(err, err_size,
            "HQ 4x needs macOS 26+ with VTFrameProcessor super-resolution support");
        return 1;
    }
    if (width < 16 || height < 16 ||
        width > RVS_VT_MAX_INPUT_SIDE || height > RVS_VT_MAX_INPUT_SIDE) {
        rvs_vt_set_err_c(err, err_size,
            "HQ 4x input must be within 16..1920 on each side (the 1920 cap applies to the input, not the 4x output)");
        return 2;
    }
    int status = 0;
    @autoreleasepool {
        VTSuperResolutionScalerConfiguration *cfg =
            [[VTSuperResolutionScalerConfiguration alloc]
                initWithFrameWidth:(NSInteger)width
                        frameHeight:(NSInteger)height
                       scaleFactor:RVS_VT_HQ4_SCALE
                         inputType:VTSuperResolutionScalerConfigurationInputTypeImage
                usePrecomputedFlow:NO
             qualityPrioritization:VTSuperResolutionScalerConfigurationQualityPrioritizationNormal
                          revision:[VTSuperResolutionScalerConfiguration defaultRevision]];
        if (!cfg) {
            rvs_vt_set_err_c(err, err_size,
                "HQ 4x configuration rejected for this input size");
            status = 3;
        } else if (cfg.configurationModelStatus !=
                   VTSuperResolutionScalerConfigurationModelStatusReady) {
            rvs_vt_set_err_c(err, err_size,
                "HQ 4x ML model is not downloaded yet; let VideoToolbox finish downloading it and retry");
            status = 4;
        }
    }
    return status;
}

void *rvs_vt_hq4_new(int width, int height, char *err, size_t err_size) {
    if (rvs_vt_hq4_preflight(width, height, err, err_size) != 0) return NULL;
    void *result = NULL;
    @autoreleasepool {
        VTSuperResolutionScalerConfiguration *cfg =
            [[VTSuperResolutionScalerConfiguration alloc]
                initWithFrameWidth:(NSInteger)width
                        frameHeight:(NSInteger)height
                       scaleFactor:RVS_VT_HQ4_SCALE
                         inputType:VTSuperResolutionScalerConfigurationInputTypeImage
                usePrecomputedFlow:NO
             qualityPrioritization:VTSuperResolutionScalerConfigurationQualityPrioritizationNormal
                          revision:[VTSuperResolutionScalerConfiguration defaultRevision]];
        VTFrameProcessor *proc = [[VTFrameProcessor alloc] init];
        NSError *session_error = nil;
        if (!cfg || ![proc startSessionWithConfiguration:cfg error:&session_error]) {
            rvs_vt_set_err(err, err_size,
                session_error ? session_error.localizedDescription
                              : @"cannot start HQ 4x session");
        } else {
            RvsVtHq4Ctx *ctx = [[RvsVtHq4Ctx alloc] init];
            ctx.proc = proc;
            ctx.width = (size_t)width;
            ctx.height = (size_t)height;
            ctx.frameIndex = 0;
            result = (__bridge_retained void *)ctx;
        }
    }
    return result;
}

void rvs_vt_hq4_free(void *ptr) {
    if (!ptr) return;
    @autoreleasepool {
        RvsVtHq4Ctx *ctx = (__bridge_transfer RvsVtHq4Ctx *)ptr;
        if (ctx.proc) [ctx.proc endSession];
    }
}

int rvs_vt_hq4_frame(void *ptr, const uint8_t *rgb24, uint8_t *out_rgb24,
                     char *err, size_t err_size) {
    if (err && err_size) err[0] = 0;
    if (!ptr || !rgb24 || !out_rgb24) {
        rvs_vt_set_err_c(err, err_size, "invalid HQ 4x frame arguments");
        return 10;
    }
    int rc = 0;
    @autoreleasepool {
        RvsVtHq4Ctx *ctx = (__bridge RvsVtHq4Ctx *)ptr;
        const size_t in_w = ctx.width, in_h = ctx.height;
        const size_t out_w = in_w * RVS_VT_HQ4_SCALE;
        const size_t out_h = in_h * RVS_VT_HQ4_SCALE;
        CVPixelBufferRef src_pb = rvs_vt_make_pb(in_w, in_h);
        CVPixelBufferRef dst_pb = rvs_vt_make_pb(out_w, out_h);
        if (!src_pb || !dst_pb) {
            rvs_vt_set_err_c(err, err_size, "cannot allocate HQ 4x pixel buffers");
            rc = 14;
        } else if (!rvs_vt_rgb24_to_rgah(rgb24, in_w, in_h, src_pb)) {
            rvs_vt_set_err_c(err, err_size, "HQ 4x input conversion failed");
            rc = 15;
        } else {
            CMTime pts = CMTimeMake(ctx.frameIndex, 24);
            ctx.frameIndex++;
            VTFrameProcessorFrame *sf = [[VTFrameProcessorFrame alloc]
                initWithBuffer:src_pb presentationTimeStamp:pts];
            VTFrameProcessorFrame *df = [[VTFrameProcessorFrame alloc]
                initWithBuffer:dst_pb presentationTimeStamp:pts];
            VTSuperResolutionScalerParameters *params =
                [[VTSuperResolutionScalerParameters alloc]
                    initWithSourceFrame:sf
                          previousFrame:nil
                     previousOutputFrame:nil
                            opticalFlow:nil
                         submissionMode:VTSuperResolutionScalerParametersSubmissionModeRandom
                       destinationFrame:df];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block NSError *frame_error = nil;
            [ctx.proc processWithParameters:params
                          completionHandler:^(id<VTFrameProcessorParameters> _Nonnull p,
                                              NSError * _Nullable e) {
                (void)p;
                frame_error = e;
                dispatch_semaphore_signal(sem);
            }];
            if (dispatch_semaphore_wait(sem,
                    dispatch_time(DISPATCH_TIME_NOW, 180 * NSEC_PER_SEC)) != 0) {
                rvs_vt_set_err_c(err, err_size, "HQ 4x frame timed out");
                rc = 16;
            } else if (frame_error) {
                rvs_vt_set_err(err, err_size, frame_error.localizedDescription);
                rc = 17;
            } else if (!rvs_vt_rgah_to_rgb24(dst_pb, out_rgb24, out_w, out_h)) {
                rvs_vt_set_err_c(err, err_size, "HQ 4x output conversion failed");
                rc = 18;
            }
        }
        if (src_pb) CVPixelBufferRelease(src_pb);
        if (dst_pb) CVPixelBufferRelease(dst_pb);
    }
    return rc;
}

/* ---------------- Frame rate conversion / interpolation ---------------- */

@interface RvsVtFrcCtx : NSObject
@property(nonatomic, strong) VTFrameProcessor *proc;
@property(nonatomic, copy) NSArray<NSNumber *> *phases;
@property(nonatomic) size_t width;
@property(nonatomic) size_t height;
@property(nonatomic) double fps;
@property(nonatomic) BOOL first;
@end

@implementation RvsVtFrcCtx
@end

void *rvs_vt_frc_new(int width, int height, const double *phases, int nphases,
                     double fps, char *err, size_t err_size) {
    if (err && err_size) err[0] = 0;
    if (!rvs_vt_frc_available()) {
        rvs_vt_set_err_c(err, err_size,
            "frame interpolation needs macOS 15.4+ with VTFrameProcessor frame-rate conversion");
        return NULL;
    }
    if (width < 2 || height < 2 || !phases || nphases < 1 ||
        nphases > RVS_VT_MAX_PHASES || !(fps > 0.0)) {
        rvs_vt_set_err_c(err, err_size, "invalid frame interpolation arguments");
        return NULL;
    }
    void *result = NULL;
    @autoreleasepool {
        NSMutableArray<NSNumber *> *array =
            [NSMutableArray arrayWithCapacity:(NSUInteger)nphases];
        for (int i = 0; i < nphases; i++) {
            [array addObject:@(phases[i])];
        }
        VTFrameRateConversionConfiguration *cfg =
            [[VTFrameRateConversionConfiguration alloc]
                initWithFrameWidth:(NSInteger)width
                      frameHeight:(NSInteger)height
               usePrecomputedFlow:NO
            qualityPrioritization:VTFrameRateConversionConfigurationQualityPrioritizationQuality
                         revision:VTFrameRateConversionConfigurationRevision1];
        if (!cfg) {
            rvs_vt_set_err_c(err, err_size, "frame interpolation config rejected");
            return NULL;
        }
        VTFrameProcessor *proc = [[VTFrameProcessor alloc] init];
        NSError *session_error = nil;
        if (![proc startSessionWithConfiguration:cfg error:&session_error]) {
            rvs_vt_set_err(err, err_size,
                session_error ? session_error.localizedDescription
                              : @"cannot start frame interpolation session");
        } else {
            RvsVtFrcCtx *ctx = [[RvsVtFrcCtx alloc] init];
            ctx.proc = proc;
            ctx.phases = array;
            ctx.width = (size_t)width;
            ctx.height = (size_t)height;
            ctx.fps = fps;
            ctx.first = YES;
            result = (__bridge_retained void *)ctx;
        }
    }
    return result;
}

void rvs_vt_frc_free(void *ptr) {
    if (!ptr) return;
    @autoreleasepool {
        RvsVtFrcCtx *ctx = (__bridge_transfer RvsVtFrcCtx *)ptr;
        if (ctx.proc) [ctx.proc endSession];
    }
}

int rvs_vt_frc_pair(void *ptr, const uint8_t *prev_rgb24, const uint8_t *cur_rgb24,
                    int64_t prev_index, uint8_t *out_rgb24, char *err,
                    size_t err_size) {
    if (err && err_size) err[0] = 0;
    if (!ptr || !prev_rgb24 || !cur_rgb24 || !out_rgb24) {
        rvs_vt_set_err_c(err, err_size, "invalid frame interpolation arguments");
        return 10;
    }
    int rc = 0;
    @autoreleasepool {
        RvsVtFrcCtx *ctx = (__bridge RvsVtFrcCtx *)ptr;
        const size_t w = ctx.width, h = ctx.height;
        const size_t frame_bytes = w * h * 3;
        const NSUInteger nph = ctx.phases.count;
        CVPixelBufferRef spb = rvs_vt_make_pb(w, h);
        CVPixelBufferRef npb = rvs_vt_make_pb(w, h);
        CVPixelBufferRef dpbs[RVS_VT_MAX_PHASES] = {0};
        NSUInteger made = 0;
        BOOL ok = spb && npb &&
                  rvs_vt_rgb24_to_rgah(prev_rgb24, w, h, spb) &&
                  rvs_vt_rgb24_to_rgah(cur_rgb24, w, h, npb);
        if (!ok) {
            rvs_vt_set_err_c(err, err_size, "frame interpolation input conversion failed");
            rc = 14;
        }
        int32_t timescale = (int32_t)llround(ctx.fps * 1000.0);
        if (timescale <= 0) timescale = 24000;
        CMTime src_pts = CMTimeMake(prev_index * 1000, timescale);
        CMTime nxt_pts = CMTimeMake((prev_index + 1) * 1000, timescale);
        NSMutableArray<VTFrameProcessorFrame *> *dests =
            [NSMutableArray arrayWithCapacity:nph];
        if (!rc) {
            VTFrameProcessorFrame *sf = [[VTFrameProcessorFrame alloc]
                initWithBuffer:spb presentationTimeStamp:src_pts];
            VTFrameProcessorFrame *nf = [[VTFrameProcessorFrame alloc]
                initWithBuffer:npb presentationTimeStamp:nxt_pts];
            for (NSUInteger k = 0; k < nph; k++) {
                CVPixelBufferRef dpb = rvs_vt_make_pb(w, h);
                if (!dpb) break;
                dpbs[made++] = dpb;
                double ph = ctx.phases[k].doubleValue;
                CMTime dst_pts = CMTimeMake(
                    (int64_t)llround(((double)prev_index + ph) * 1000.0),
                    timescale);
                [dests addObject:[[VTFrameProcessorFrame alloc]
                    initWithBuffer:dpb presentationTimeStamp:dst_pts]];
            }
            if (made != nph) {
                rvs_vt_set_err_c(err, err_size, "cannot allocate interpolation buffers");
                rc = 15;
            } else {
                VTFrameRateConversionParameters *params =
                    [[VTFrameRateConversionParameters alloc]
                        initWithSourceFrame:sf
                                  nextFrame:nf
                                opticalFlow:nil
                         interpolationPhase:ctx.phases
                             submissionMode:(ctx.first
                                 ? VTFrameRateConversionParametersSubmissionModeRandom
                                 : VTFrameRateConversionParametersSubmissionModeSequential)
                          destinationFrames:dests];
                NSError *frame_error = nil;
                ok = [ctx.proc processWithParameters:params error:&frame_error];
                if (!ok) {
                    rvs_vt_set_err(err, err_size,
                        frame_error ? frame_error.localizedDescription
                                    : @"frame interpolation failed");
                    rc = 16;
                } else {
                    ctx.first = NO;
                    for (NSUInteger k = 0; k < nph; k++) {
                        if (!rvs_vt_rgah_to_rgb24(dpbs[k],
                                out_rgb24 + k * frame_bytes, w, h)) {
                            rvs_vt_set_err_c(err, err_size,
                                "frame interpolation output conversion failed");
                            rc = 17;
                            break;
                        }
                    }
                }
            }
        }
        for (NSUInteger k = 0; k < made; k++) CVPixelBufferRelease(dpbs[k]);
        if (spb) CVPixelBufferRelease(spb);
        if (npb) CVPixelBufferRelease(npb);
    }
    return rc;
}
