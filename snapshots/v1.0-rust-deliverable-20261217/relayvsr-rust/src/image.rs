//! Port of `relayvsr-c/src/rvs_image.m`: image loading/saving via
//! CoreGraphics/ImageIO, plus single-level directory creation.

use std::ffi::{c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;
use std::ptr;

use objc2::rc::autoreleasepool;

#[repr(C)]
struct CFString {
    _private: [u8; 0],
}
#[repr(C)]
struct CFURL {
    _private: [u8; 0],
}
#[repr(C)]
struct CGImage {
    _private: [u8; 0],
}
#[repr(C)]
struct CGImageSource {
    _private: [u8; 0],
}
#[repr(C)]
struct CGImageDestination {
    _private: [u8; 0],
}
#[repr(C)]
struct CGContext {
    _private: [u8; 0],
}
#[repr(C)]
struct CGColorSpace {
    _private: [u8; 0],
}
#[repr(C)]
struct CGDataProvider {
    _private: [u8; 0],
}

type CGFloat = f64;
type CFIndex = isize;
type Boolean = u8;
type CFStringEncoding = u32;
type CGBitmapInfo = u32;
type CGInterpolationQuality = i32;
type CGColorRenderingIntent = i32;

type CFAllocatorRef = *const c_void;
type CFTypeRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFStringRef = *const CFString;
type CFURLRef = *const CFURL;
type CGImageRef = *mut CGImage;
type CGImageSourceRef = *mut CGImageSource;
type CGImageDestinationRef = *mut CGImageDestination;
type CGContextRef = *mut CGContext;
type CGColorSpaceRef = *mut CGColorSpace;
type CGDataProviderRef = *mut CGDataProvider;
type CGDataProviderReleaseDataCallback =
    Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize)>;

#[repr(C)]
#[derive(Clone, Copy)]
struct CGPoint {
    x: CGFloat,
    y: CGFloat,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGSize {
    width: CGFloat,
    height: CGFloat,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

fn cg_rect(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat) -> CGRect {
    CGRect {
        origin: CGPoint { x, y },
        size: CGSize {
            width: w,
            height: h,
        },
    }
}

const K_CF_STRING_ENCODING_UTF8: CFStringEncoding = 0x0800_0100;
// kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big
const BITMAP_INFO: CGBitmapInfo = 5 | (4 << 12);
// kCGInterpolationNone
const INTERPOLATION_NONE: CGInterpolationQuality = 1;
// kCGRenderingIntentDefault
const RENDERING_INTENT_DEFAULT: CGColorRenderingIntent = 0;

unsafe extern "C" {
    static kCGColorSpaceSRGB: CFStringRef;

    fn CFRelease(cf: CFTypeRef);
    fn CFURLCreateFromFileSystemRepresentation(
        allocator: CFAllocatorRef,
        buffer: *const u8,
        buf_len: CFIndex,
        is_directory: Boolean,
    ) -> CFURLRef;
    fn CFStringCreateWithCString(
        alloc: CFAllocatorRef,
        c_str: *const c_char,
        encoding: CFStringEncoding,
    ) -> CFStringRef;

    fn CGImageSourceCreateWithURL(
        url: CFURLRef,
        options: CFDictionaryRef,
    ) -> CGImageSourceRef;
    fn CGImageSourceCreateImageAtIndex(
        src: CGImageSourceRef,
        index: usize,
        options: CFDictionaryRef,
    ) -> CGImageRef;
    fn CGImageGetWidth(image: CGImageRef) -> usize;
    fn CGImageGetHeight(image: CGImageRef) -> usize;
    fn CGImageRelease(image: CGImageRef);
    fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        bytes_per_row: usize,
        space: CGColorSpaceRef,
        bitmap_info: CGBitmapInfo,
        provider: CGDataProviderRef,
        decode: *const CGFloat,
        should_interpolate: bool,
        intent: CGColorRenderingIntent,
    ) -> CGImageRef;

    fn CGColorSpaceCreateWithName(name: CFStringRef) -> CGColorSpaceRef;
    fn CGColorSpaceRelease(space: CGColorSpaceRef);

    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: CGColorSpaceRef,
        bitmap_info: CGBitmapInfo,
    ) -> CGContextRef;
    fn CGContextSetInterpolationQuality(ctx: CGContextRef, quality: CGInterpolationQuality);
    fn CGContextDrawImage(ctx: CGContextRef, rect: CGRect, image: CGImageRef);
    fn CGContextRelease(ctx: CGContextRef);

    fn CGDataProviderCreateWithData(
        info: *mut c_void,
        data: *const c_void,
        size: usize,
        release_data: CGDataProviderReleaseDataCallback,
    ) -> CGDataProviderRef;
    fn CGDataProviderRelease(provider: CGDataProviderRef);

    fn CGImageDestinationCreateWithURL(
        url: CFURLRef,
        uti: CFStringRef,
        count: usize,
        options: CFDictionaryRef,
    ) -> CGImageDestinationRef;
    fn CGImageDestinationAddImage(
        dst: CGImageDestinationRef,
        image: CGImageRef,
        properties: CFDictionaryRef,
    );
    fn CGImageDestinationFinalize(dst: CGImageDestinationRef) -> bool;
}

fn cf_url_from_path(path_bytes: &[u8]) -> CFURLRef {
    unsafe {
        CFURLCreateFromFileSystemRepresentation(
            ptr::null(),
            path_bytes.as_ptr(),
            path_bytes.len() as CFIndex,
            0,
        )
    }
}

pub fn ensure_dir(dir: &Path) -> bool {
    match std::fs::metadata(dir) {
        Ok(md) => md.is_dir(),
        Err(_) => std::fs::DirBuilder::new().mode(0o777).create(dir).is_ok(),
    }
}

pub fn load_image(path: &Path) -> Result<(usize, usize, Vec<f32>), String> {
    let path_bytes = path.as_os_str().as_bytes();
    autoreleasepool(|_| {
        let url = cf_url_from_path(path_bytes);
        if url.is_null() {
            return Err(format!("cannot create URL for {}", path.display()));
        }
        let src = unsafe { CGImageSourceCreateWithURL(url, ptr::null()) };
        unsafe { CFRelease(url as CFTypeRef) };
        if src.is_null() {
            return Err(format!("cannot open image {}", path.display()));
        }
        let img = unsafe { CGImageSourceCreateImageAtIndex(src, 0, ptr::null()) };
        unsafe { CFRelease(src as CFTypeRef) };
        if img.is_null() {
            return Err(format!("cannot decode image {}", path.display()));
        }
        let w = unsafe { CGImageGetWidth(img) };
        let h = unsafe { CGImageGetHeight(img) };
        let Some(total) = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(4))
            .filter(|&v| v > 0)
        else {
            unsafe { CGImageRelease(img) };
            return Err(format!("invalid image size {}x{} in {}", w, h, path.display()));
        };
        let mut buf = vec![0u8; total];
        let cs = unsafe { CGColorSpaceCreateWithName(kCGColorSpaceSRGB) };
        let ctx = if cs.is_null() {
            ptr::null_mut()
        } else {
            unsafe {
                CGBitmapContextCreate(
                    buf.as_mut_ptr() as *mut c_void,
                    w,
                    h,
                    8,
                    w * 4,
                    cs,
                    BITMAP_INFO,
                )
            }
        };
        unsafe { CGColorSpaceRelease(cs) };
        if ctx.is_null() {
            unsafe { CGImageRelease(img) };
            return Err(format!("cannot create bitmap context for {}", path.display()));
        }
        unsafe {
            CGContextSetInterpolationQuality(ctx, INTERPOLATION_NONE);
            CGContextDrawImage(
                ctx,
                cg_rect(0.0, 0.0, w as CGFloat, h as CGFloat),
                img,
            );
            CGContextRelease(ctx);
            CGImageRelease(img);
        }
        let pixels = w * h;
        let mut out = vec![0.0f32; pixels * 3];
        for i in 0..pixels {
            out[3 * i] = buf[4 * i] as f32;
            out[3 * i + 1] = buf[4 * i + 1] as f32;
            out[3 * i + 2] = buf[4 * i + 2] as f32;
        }
        Ok((w, h, out))
    })
}

pub fn save_png(path: &Path, rgb: &[f32], w: usize, h: usize) -> bool {
    let Some(pixels) = w.checked_mul(h).filter(|&v| v > 0) else {
        return false;
    };
    let Some(need) = pixels.checked_mul(3) else {
        return false;
    };
    if rgb.len() < need {
        return false;
    }
    let mut buf = vec![0u8; pixels * 4];
    for i in 0..pixels {
        for c in 0..3 {
            let v = (rgb[3 * i + c] + 1.0f32) * 127.5f32 + 0.5f32;
            let mut iv = v as i32;
            if iv < 0 {
                iv = 0;
            }
            if iv > 255 {
                iv = 255;
            }
            buf[4 * i + c] = iv as u8;
        }
        buf[4 * i + 3] = 255;
    }
    let path_bytes = path.as_os_str().as_bytes();
    autoreleasepool(|_| {
        let cs = unsafe { CGColorSpaceCreateWithName(kCGColorSpaceSRGB) };
        let prov = unsafe {
            CGDataProviderCreateWithData(
                ptr::null_mut(),
                buf.as_ptr() as *const c_void,
                buf.len(),
                None,
            )
        };
        let img = if cs.is_null() || prov.is_null() {
            ptr::null_mut()
        } else {
            unsafe {
                CGImageCreate(
                    w,
                    h,
                    8,
                    32,
                    w * 4,
                    cs,
                    BITMAP_INFO,
                    prov,
                    ptr::null(),
                    false,
                    RENDERING_INTENT_DEFAULT,
                )
            }
        };
        unsafe { CGDataProviderRelease(prov) };
        unsafe { CGColorSpaceRelease(cs) };
        if img.is_null() {
            return false;
        }
        let url = cf_url_from_path(path_bytes);
        if url.is_null() {
            unsafe { CGImageRelease(img) };
            return false;
        }
        let png_type = unsafe {
            CFStringCreateWithCString(
                ptr::null(),
                c"public.png".as_ptr(),
                K_CF_STRING_ENCODING_UTF8,
            )
        };
        if png_type.is_null() {
            unsafe {
                CFRelease(url as CFTypeRef);
                CGImageRelease(img);
            }
            return false;
        }
        let dst = unsafe {
            CGImageDestinationCreateWithURL(url, png_type, 1, ptr::null())
        };
        unsafe {
            CFRelease(png_type as CFTypeRef);
            CFRelease(url as CFTypeRef);
        }
        if dst.is_null() {
            unsafe { CGImageRelease(img) };
            return false;
        }
        unsafe {
            CGImageDestinationAddImage(dst, img, ptr::null());
        }
        let ok = unsafe { CGImageDestinationFinalize(dst) };
        unsafe {
            CFRelease(dst as CFTypeRef);
            CGImageRelease(img);
        }
        ok
    })
}
