#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "rvs_util.h"
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int rvs_img_ensure_dir(const char *dir) {
    struct stat st;
    if (stat(dir, &st) == 0) return S_ISDIR(st.st_mode);
    return mkdir(dir, 0777) == 0;
}

int rvs_load_image(const char *path, int *w, int *h, float **rgb255) {
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (!src) return 0;
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return 0;
        int W = (int)CGImageGetWidth(img), H = (int)CGImageGetHeight(img);
        uint8_t *buf = (uint8_t *)calloc((size_t)W * H * 4, 1);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(buf, (size_t)W, (size_t)H, 8, (size_t)W * 4, cs,
                                                 kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        if (!ctx) { free(buf); CGImageRelease(img); return 0; }
        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        float *out = (float *)malloc((size_t)W * H * 3 * sizeof(float));
        if (!out) { free(buf); return 0; }
        for (size_t i = 0; i < (size_t)W * H; i++) {
            out[3 * i + 0] = (float)buf[4 * i + 0];
            out[3 * i + 1] = (float)buf[4 * i + 1];
            out[3 * i + 2] = (float)buf[4 * i + 2];
        }
        free(buf);
        *w = W; *h = H; *rgb255 = out;
        return 1;
    }
}

int rvs_save_png(const char *path, const float *rgb, int w, int h) {
    @autoreleasepool {
        uint8_t *buf = (uint8_t *)malloc((size_t)w * h * 4);
        if (!buf) return 0;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            for (int c = 0; c < 3; c++) {
                float v = (rgb[3 * i + c] + 1.0f) * 127.5f + 0.5f;
                int iv = (int)v;
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                buf[4 * i + c] = (uint8_t)iv;
            }
            buf[4 * i + 3] = 255;
        }
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, buf, (size_t)w * h * 4, NULL);
        CGImageRef img = CGImageCreate((size_t)w, (size_t)h, 8, 32, (size_t)w * 4, cs,
                                       kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big,
                                       prov, NULL, false, kCGRenderingIntentDefault);
        CGDataProviderRelease(prov);
        CGColorSpaceRelease(cs);
        if (!img) { free(buf); return 0; }
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                    (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
        if (!dst) { CGImageRelease(img); free(buf); return 0; }
        CGImageDestinationAddImage(dst, img, NULL);
        int ok = CGImageDestinationFinalize(dst) ? 1 : 0;
        CFRelease(dst);
        CGImageRelease(img);
        free(buf);
        return ok;
    }
}
