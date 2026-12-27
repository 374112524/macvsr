//! Image I/O, PIL-compatible preprocessing, and output encoding.

use crate::ops::{half_from_f32, half_to_f32};

const PRECISION_BITS: u32 = 22;
const ONE_FIXED: f64 = (1u32 << PRECISION_BITS) as f64;

pub struct Rgb8 {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

pub struct Preprocessed {
    /// Padded image, NHWC row-major, values in [-1, 1] (f32).
    pub data: Vec<f32>,
    pub pad_h: usize,
    pub pad_w: usize,
    pub true_h: usize,
    pub true_w: usize,
}

pub fn load_rgb(path: &str) -> Result<Rgb8, String> {
    let im = image::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let rgb = im.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    Ok(Rgb8 {
        w,
        h,
        data: rgb.into_raw(),
    })
}

pub fn save_png(path: &str, w: usize, h: usize, rgb: &[u8]) -> Result<(), String> {
    image::save_buffer(path, rgb, w as u32, h as u32, image::ColorType::Rgb8)
        .map_err(|e| format!("save {path}: {e}"))
}

/// Convert denormalized f16 NHWC image tokens to RGB8 the way ImageUtil does:
/// clip(x / 2 + 0.5) in f16 -> f32 -> (x * 255).round() (half-even).
pub fn f16_image_to_rgb8(tokens: &[u16], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * 3];
    for i in 0..n * 3 {
        let v = half_to_f32(tokens[i]);
        let t = half_from_f32(v * 0.5);
        let t = half_from_f32(half_to_f32(t) + 0.5);
        let t = if t & 0x8000 != 0 {
            0u16
        } else if t > 0x3c00 {
            0x3c00
        } else {
            t
        };
        let f = half_to_f32(t);
        let r = (f * 255.0f32).round_ties_even().clamp(0.0, 255.0);
        out[i] = r as u8;
    }
    out
}

#[inline]
fn bicubic_filter(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    } else {
        0.0
    }
}

struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
}

fn precompute_coeffs(in_size: usize, out_size: usize) -> Coeffs {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let inv_fs = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0.0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size as i32 {
            xmax = in_size as i32;
        }
        let count = (xmax - xmin) as usize;
        let mut ww = 0.0f64;
        for x in 0..count {
            let w = bicubic_filter((x as f64 + xmin as f64 - center + 0.5) * inv_fs);
            k[x] = w;
            ww += w;
        }
        if ww != 0.0 {
            for x in 0..count {
                k[x] /= ww;
            }
        }
        for x in 0..count {
            let v = k[x] * ONE_FIXED;
            kk[xx * ksize + x] = if k[x] < 0.0 {
                (-0.5 + v) as i32
            } else {
                (0.5 + v) as i32
            };
        }
        bounds.push((xmin as usize, count));
    }
    Coeffs { ksize, bounds, kk }
}

#[inline]
fn clip8(ss: i32) -> u8 {
    let v = ss >> PRECISION_BITS;
    v.clamp(0, 255) as u8
}

/// PIL Image.resize BICUBIC on RGB8.
pub fn resize_bicubic(src: &Rgb8, out_w: usize, out_h: usize) -> Rgb8 {
    if out_w == src.w && out_h == src.h {
        return Rgb8 {
            w: out_w,
            h: out_h,
            data: src.data.clone(),
        };
    }
    let temp: Vec<u8>;
    let in_w;
    let in_h = src.h;
    if out_w != src.w {
        let co = precompute_coeffs(src.w, out_w);
        let mut t = vec![0u8; out_w * src.h * 3];
        for y in 0..src.h {
            let row = &src.data[y * src.w * 3..(y + 1) * src.w * 3];
            for x in 0..out_w {
                let (xmin, count) = co.bounds[x];
                let k = &co.kk[x * co.ksize..x * co.ksize + count];
                let mut s0 = 1 << (PRECISION_BITS - 1);
                let mut s1 = s0;
                let mut s2 = s0;
                for i in 0..count {
                    let p0 = row[(xmin + i) * 3] as i32;
                    let p1 = row[(xmin + i) * 3 + 1] as i32;
                    let p2 = row[(xmin + i) * 3 + 2] as i32;
                    let c = k[i];
                    s0 += p0 * c;
                    s1 += p1 * c;
                    s2 += p2 * c;
                }
                let o = (y * out_w + x) * 3;
                t[o] = clip8(s0);
                t[o + 1] = clip8(s1);
                t[o + 2] = clip8(s2);
            }
        }
        temp = t;
        in_w = out_w;
    } else {
        temp = src.data.clone();
        in_w = src.w;
    }
    if out_h == in_h {
        return Rgb8 {
            w: out_w,
            h: out_h,
            data: temp,
        };
    }
    let co = precompute_coeffs(in_h, out_h);
    let mut out = vec![0u8; out_w * out_h * 3];
    for y in 0..out_h {
        let (ymin, count) = co.bounds[y];
        let k = &co.kk[y * co.ksize..y * co.ksize + count];
        for x in 0..in_w {
            let mut s0 = 1 << (PRECISION_BITS - 1);
            let mut s1 = s0;
            let mut s2 = s0;
            for j in 0..count {
                let o = ((ymin + j) * in_w + x) * 3;
                let c = k[j];
                s0 += temp[o] as i32 * c;
                s1 += temp[o + 1] as i32 * c;
                s2 += temp[o + 2] as i32 * c;
            }
            let o = (y * in_w + x) * 3;
            out[o] = clip8(s0);
            out[o + 1] = clip8(s1);
            out[o + 2] = clip8(s2);
        }
    }
    Rgb8 {
        w: out_w,
        h: out_h,
        data: out,
    }
}

pub enum Resolution {
    Scale(f64),
    Pixels(f64),
}

impl Resolution {
    pub fn parse(s: &str) -> Result<Resolution, String> {
        let t = s.trim();
        if let Some(v) = t.strip_suffix('x').or_else(|| t.strip_suffix('X')) {
            let val: f64 = v.parse().map_err(|_| format!("bad resolution '{s}'"))?;
            if val <= 0.0 {
                return Err(format!("bad resolution '{s}'"));
            }
            Ok(Resolution::Scale(val))
        } else {
            let val: f64 = t.parse().map_err(|_| format!("bad resolution '{s}'"))?;
            if val <= 0.0 {
                return Err(format!("bad resolution '{s}'"));
            }
            Ok(Resolution::Pixels(val))
        }
    }
}

fn round_ties_even_f64(v: f64) -> f64 {
    v.round_ties_even()
}

pub fn resize_and_soften(
    image: &Rgb8,
    resolution: &Resolution,
    softness: f32,
) -> (Rgb8, usize, usize) {
    let (w, h) = (image.w, image.h);
    let scale = match resolution {
        Resolution::Scale(s) => *s,
        Resolution::Pixels(p) => p / (w.min(h) as f64),
    };
    let true_w = ((w as f64 * scale).round_ties_even() as i64).max(2) as usize;
    let true_h = ((h as f64 * scale).round_ties_even() as i64).max(2) as usize;
    let factor = 1.0 + (softness.max(0.0).min(1.0) as f64 * 7.0);
    if factor <= 1.0 && true_w == w && true_h == h {
        return (
            Rgb8 {
                w: true_w,
                h: true_h,
                data: image.data.clone(),
            },
            true_h,
            true_w,
        );
    }
    let resized = if factor > 1.0 {
        let down_w = ((true_w as f64 / factor) as usize).max(2);
        let down_h = ((true_h as f64 / factor) as usize).max(2);
        let down = resize_bicubic(image, down_w, down_h);
        resize_bicubic(&down, true_w, true_h)
    } else {
        resize_bicubic(image, true_w, true_h)
    };
    let _ = round_ties_even_f64;
    (resized, true_h, true_w)
}

fn pad_to_multiple(img: &Rgb8, factor: usize) -> (Vec<u8>, usize, usize) {
    let pad_w = (factor - (img.w % factor)) % factor;
    let pad_h = (factor - (img.h % factor)) % factor;
    if pad_w == 0 && pad_h == 0 {
        return (img.data.clone(), 0, 0);
    }
    let reflect = pad_h < img.h && pad_w < img.w;
    let (w, h) = (img.w, img.h);
    let ow = w + pad_w;
    let oh = h + pad_h;
    let mut out = vec![0u8; ow * oh * 3];
    let map = |j: usize, n: usize| -> usize {
        if j < n {
            j
        } else if reflect {
            (2 * n - 2 - j).min(n - 1)
        } else {
            n - 1
        }
    };
    for y in 0..oh {
        let sy = map(y, h);
        for x in 0..ow {
            let sx = map(x, w);
            let si = (sy * w + sx) * 3;
            let di = (y * ow + x) * 3;
            out[di..di + 3].copy_from_slice(&img.data[si..si + 3]);
        }
    }
    (out, pad_h, pad_w)
}

/// Full preprocess: decode RGB, resize/soften, pad to /16, normalize to [-1,1].
pub fn preprocess(path: &str, resolution: &Resolution, softness: f32) -> Result<Preprocessed, String> {
    let img = load_rgb(path)?;
    let (resized, true_h, true_w) = resize_and_soften(&img, resolution, softness);
    let (padded, pad_h, pad_w) = pad_to_multiple(&resized, 16);
    let ph = resized.h + pad_h;
    let pw = resized.w + pad_w;
    let mut data = vec![0f32; ph * pw * 3];
    for i in 0..ph * pw * 3 {
        let v = padded[i] as f32 / 255.0f32;
        let v = v.clamp(0.0, 1.0);
        data[i] = v * 2.0f32 - 1.0f32;
    }
    Ok(Preprocessed {
        data,
        pad_h,
        pad_w,
        true_h,
        true_w,
    })
}

/// Crop/convert NCHW f32 [C,H,W] to NHWC f32.
pub fn nchw_to_nhwc(data: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let l = h * w;
    let mut out = vec![0f32; l * c];
    for ch in 0..c {
        for i in 0..l {
            out[i * c + ch] = data[ch * l + i];
        }
    }
    out
}

/// Convert NCHW f32 [C,H,W] to token-major f16 [align128(L), C].
pub fn nchw_to_tokens_f16(data: &[f32], c: usize, l: usize) -> Vec<u16> {
    let mp = crate::ops::align128(l);
    let mut out = vec![0u16; mp * c];
    for i in 0..l {
        for k in 0..c {
            out[i * c + k] = half_from_f32(data[k * l + i]);
        }
    }
    out
}

/// Convert NHWC f32 to token-major f16 [align128(L), C].
pub fn nhwc_to_tokens_f16(data: &[f32], c: usize, l: usize) -> Vec<u16> {
    let mp = crate::ops::align128(l);
    let mut out = vec![0u16; mp * c];
    for i in 0..l * c {
        out[i] = half_from_f32(data[i]);
    }
    out
}

/// Convert token-major f16 [L, C] to NCHW f32 (uses first L tokens).
pub fn tokens_f16_to_nchw(tok: &[u16], c: usize, l: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * l];
    for i in 0..l {
        for k in 0..c {
            out[k * l + i] = half_to_f32(tok[i * c + k]);
        }
    }
    out
}


fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB88320u32 & mask);
        }
    }
    !crc
}

fn png_chunk(typ: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(payload.len() + 12);
    chunk.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let mut td = Vec::with_capacity(4 + payload.len());
    td.extend_from_slice(typ);
    td.extend_from_slice(payload);
    chunk.extend_from_slice(&td);
    chunk.extend_from_slice(&crc32(&td).to_be_bytes());
    chunk
}

pub fn embed_image_metadata(path: &str, meta: &serde_json::Value) -> Result<(), String> {
    let lower = path.to_lowercase();
    let data = std::fs::read(path).map_err(|e| format!("read image for embed: {e}"))?;
    if lower.ends_with(".png") {
        if data.len() < 12 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
            return Err("not a png".into());
        }
        let xmp = crate::metadata::xmp_packet(meta);
        let mut itxt_payload = Vec::new();
        itxt_payload.extend_from_slice(b"XML:com.adobe.xmp\0\0\0\0\0");
        itxt_payload.extend_from_slice(xmp.as_bytes());
        let itxt = png_chunk(b"iTXt", &itxt_payload);

        let iptc_hex: String = crate::metadata::build_iptc_binary(meta)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let mut ttxt_payload = b"IPTC\0".to_vec();
        ttxt_payload.extend_from_slice(iptc_hex.as_bytes());
        let ttxt = png_chunk(b"tEXt", &ttxt_payload);
        let exif = png_chunk(b"eXIf", &crate::metadata::build_exif_tiff(meta));

        let mut pos = 8usize;
        let mut insert_at = None;
        while pos + 12 <= data.len() {
            let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
            let next = pos + 12 + len;
            if next > data.len() {
                break;
            }
            if &data[pos + 4..pos + 8] == b"IDAT" || &data[pos + 4..pos + 8] == b"IEND" {
                insert_at = Some(pos);
                break;
            }
            pos = next;
        }
        let ipos = insert_at.ok_or("png missing IDAT/IEND")?;
        let mut out = Vec::with_capacity(data.len() + itxt.len() + ttxt.len() + exif.len());
        out.extend_from_slice(&data[..ipos]);
        out.extend_from_slice(&itxt);
        out.extend_from_slice(&ttxt);
        out.extend_from_slice(&exif);
        out.extend_from_slice(&data[ipos..]);
        std::fs::write(path, out).map_err(|e| format!("write png metadata: {e}"))
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        if !data.starts_with(b"\xff\xd8") {
            return Err("not a jpeg".into());
        }
        let payload = crate::metadata::build_exif_bytes(meta);
        if payload.len() + 2 > u16::MAX as usize {
            return Ok(());
        }
        let mut app1 = Vec::with_capacity(payload.len() + 4);
        app1.extend_from_slice(&[0xff, 0xe1]);
        app1.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        app1.extend_from_slice(&payload);
        let mut insert_at = 2usize;
        if data.len() > 4 && data[2] == 0xff && data[3] == 0xe0 {
            let app0_len = u16::from_be_bytes([data[4], data[5]]) as usize;
            insert_at = 4 + app0_len;
        }
        let mut out = Vec::with_capacity(data.len() + app1.len());
        out.extend_from_slice(&data[..insert_at]);
        out.extend_from_slice(&app1);
        out.extend_from_slice(&data[insert_at..]);
        std::fs::write(path, out).map_err(|e| format!("write jpeg exif: {e}"))
    } else {
        Ok(())
    }
}
