//! Wavelet color correction on GPU (f32, channels-last NHWC).

use crate::metal::Buf;
use crate::ops::Ops;

/// content: f16 NHWC tokens [n,3]; style: f32 NHWC buffer [n,3]; returns f16 NHWC tokens [n,3].
pub fn wavelet_cc(
    ops: &Ops,
    content_f16: &Buf,
    style_f32: &Buf,
    n: usize,
    h: usize,
    w: usize,
) -> Result<Buf, String> {
    let ch = 3usize;
    let ne = n * ch;
    let mut keep: Vec<Buf> = Vec::new();

    let content = ops.ctx.alloc(ne * 4, false);
    ops.cast_f16_f32(content_f16, &content, ne)?;
    keep.push(content);
    let acc = ops.ctx.alloc(ne * 4, true);

    let mut cur = 0usize;
    for i in 0..5 {
        let low = ops.ctx.alloc(ne * 4, false);
        ops.wavelet_blur(&keep[cur], &low, ch, h, w, 1 << i)?;
        ops.sub_acc(&acc, &keep[cur], &low, ne)?;
        keep.push(low);
        cur = keep.len() - 1;
    }

    let low0 = ops.ctx.alloc(ne * 4, false);
    ops.wavelet_blur(style_f32, &low0, ch, h, w, 1)?;
    keep.push(low0);
    let mut si = keep.len() - 1;
    for i in 1..5 {
        let low = ops.ctx.alloc(ne * 4, false);
        ops.wavelet_blur(&keep[si], &low, ch, h, w, 1 << i)?;
        keep.push(low);
        si = keep.len() - 1;
    }

    let combined = ops.ctx.alloc(ne * 4, false);
    ops.wavelet_combine(&acc, &keep[si], &combined, ne)?;
    keep.push(combined);
    let ci = keep.len() - 1;
    let out = ops.ctx.alloc(ne * 2, false);
    ops.cast_f32_f16(&keep[ci], &out, ne)?;
    Ok(out)
}

// ---- LAB color transfer (reference `_lab_color_transfer_exact`, f32 CPU) ----

fn wavelet_blur_nhwc(src: &[f32], h: usize, w: usize, radius: usize) -> Vec<f32> {
    let r = radius.max(1).min((h.min(w) / 8).max(1));
    let mut out = vec![0f32; h * w * 3];
    let k = [
        [0.0625f32, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    let ri = r as isize;
    for y in 0..h {
        let ys = [
            (y as isize - ri).clamp(0, h as isize - 1) as usize,
            y,
            (y as isize + ri).clamp(0, h as isize - 1) as usize,
        ];
        for x in 0..w {
            let xs = [
                (x as isize - ri).clamp(0, w as isize - 1) as usize,
                x,
                (x as isize + ri).clamp(0, w as isize - 1) as usize,
            ];
            let mut acc = [0f32; 3];
            for ky in 0..3 {
                let row = ys[ky] * w;
                for kx in 0..3 {
                    let kv = k[ky][kx];
                    let si = (row + xs[kx]) * 3;
                    acc[0] += kv * src[si];
                    acc[1] += kv * src[si + 1];
                    acc[2] += kv * src[si + 2];
                }
            }
            let d = (y * w + x) * 3;
            out[d] = acc[0];
            out[d + 1] = acc[1];
            out[d + 2] = acc[2];
        }
    }
    out
}

fn wavelet_high_nhwc(content: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut high = vec![0f32; content.len()];
    let mut cur = content.to_vec();
    for i in 0..5 {
        let low = wavelet_blur_nhwc(&cur, h, w, 1usize << i);
        for j in 0..cur.len() {
            high[j] += cur[j] - low[j];
        }
        cur = low;
    }
    high
}

fn wavelet_low_nhwc(style: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut cur = style.to_vec();
    for i in 0..5 {
        cur = wavelet_blur_nhwc(&cur, h, w, 1usize << i);
    }
    cur
}

fn srgb_to_linear(x: f32) -> f32 {
    if x > 0.04045 {
        ((x + 0.055) / 1.055).powf(2.4)
    } else {
        x / 12.92
    }
}

fn linear_to_srgb(x: f32) -> f32 {
    if x > 0.0031308 {
        1.055 * x.max(0.0).powf(1.0 / 2.4) - 0.055
    } else {
        12.92 * x
    }
}

fn rgb_to_lab(p: &[f32]) -> [f32; 3] {
    let r = srgb_to_linear(p[0]);
    let g = srgb_to_linear(p[1]);
    let b = srgb_to_linear(p[2]);
    let x = (0.4124564f32 * r + 0.3575761f32 * g + 0.1804375f32 * b) / 0.95047f32;
    let y = 0.2126729f32 * r + 0.7151522f32 * g + 0.0721750f32 * b;
    let z = (0.0193339f32 * r + 0.1191920f32 * g + 0.9503041f32 * b) / 1.08883f32;
    let eps: f32 = 6.0 / 29.0;
    let eps3 = eps * eps * eps;
    let kappa = (29.0f32 / 3.0).powi(3);
    let f = |v: f32| -> f32 {
        if v > eps3 {
            v.cbrt()
        } else {
            (kappa * v + 16.0) / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn lab_to_rgb(lab: &[f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = lab[1] / 500.0 + fy;
    let fz = fy - lab[2] / 200.0;
    let eps: f32 = 6.0 / 29.0;
    let kappa = (29.0f32 / 3.0).powi(3);
    let inv = |v: f32| -> f32 {
        if v > eps {
            v * v * v
        } else {
            (116.0 * v - 16.0) / kappa
        }
    };
    let x = inv(fx) * 0.95047f32;
    let y = inv(fy);
    let z = inv(fz) * 1.08883f32;
    let rl = 3.2404542f32 * x - 1.5371385f32 * y - 0.4985314f32 * z;
    let gl = -0.9692660f32 * x + 1.8760108f32 * y + 0.0415560f32 * z;
    let bl = 0.0556434f32 * x - 0.2040259f32 * y + 1.0572252f32 * z;
    [linear_to_srgb(rl), linear_to_srgb(gl), linear_to_srgb(bl)]
}

fn hist_match(src: &[f32], dst: &[f32]) -> Vec<f32> {
    let n = src.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| src[a].partial_cmp(&src[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut ref_sorted = dst.to_vec();
    ref_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![0f32; n];
    for (k, &orig) in idx.iter().enumerate() {
        out[orig] = ref_sorted[k];
    }
    out
}

/// LAB transfer on f32 NHWC [-1,1] frame buffers; returns f32 NHWC [-1,1].
pub fn lab_transfer_frame(content: &[f32], style: &[f32], h: usize, w: usize, luminance_weight: f32) -> Vec<f32> {
    let n = h * w;
    let high = wavelet_high_nhwc(content, h, w);
    let slow = wavelet_low_nhwc(style, h, w);
    let mut c_rgb = vec![0f32; n * 3];
    let mut s_rgb = vec![0f32; n * 3];
    let mut c_lab = vec![0f32; n * 3];
    let mut s_lab = vec![0f32; n * 3];
    for i in 0..n * 3 {
        c_rgb[i] = ((high[i] + slow[i]).clamp(-1.0, 1.0) + 1.0) * 0.5;
        c_rgb[i] = c_rgb[i].clamp(0.0, 1.0);
        s_rgb[i] = ((style[i] + 1.0) * 0.5).clamp(0.0, 1.0);
    }
    for i in 0..n {
        let a = rgb_to_lab(&c_rgb[i * 3..i * 3 + 3]);
        let b = rgb_to_lab(&s_rgb[i * 3..i * 3 + 3]);
        c_lab[i * 3] = a[0];
        c_lab[i * 3 + 1] = a[1];
        c_lab[i * 3 + 2] = a[2];
        s_lab[i * 3] = b[0];
        s_lab[i * 3 + 1] = b[1];
        s_lab[i * 3 + 2] = b[2];
    }
    let ch = |buf: &[f32], c: usize| -> Vec<f32> {
        let mut v = vec![0f32; n];
        for i in 0..n {
            v[i] = buf[i * 3 + c];
        }
        v
    };
    let c_l = ch(&c_lab, 0);
    let c_a = ch(&c_lab, 1);
    let c_b = ch(&c_lab, 2);
    let s_l = ch(&s_lab, 0);
    let s_a = ch(&s_lab, 1);
    let s_b = ch(&s_lab, 2);
    let ma = hist_match(&c_a, &s_a);
    let mb = hist_match(&c_b, &s_b);
    let ml = hist_match(&c_l, &s_l);
    let mut out = vec![0f32; n * 3];
    for i in 0..n {
        let l = if luminance_weight < 1.0 {
            luminance_weight * c_l[i] + (1.0 - luminance_weight) * ml[i]
        } else {
            c_l[i]
        };
        let rgb = lab_to_rgb(&[l, ma[i], mb[i]]);
        for c in 0..3 {
            let v = rgb[c].clamp(0.0, 1.0) * 2.0 - 1.0;
            out[i * 3 + c] = v;
        }
    }
    out
}

/// LAB transfer from f16 NHWC content + f32 NHWC style, returns f16 NHWC.
pub fn lab_cc_f16(content: &[u16], style: &[f32], h: usize, w: usize) -> Vec<u16> {
    let cf: Vec<f32> = content.iter().map(|&h| crate::ops::half_to_f32(h)).collect();
    let out = lab_transfer_frame(&cf, style, h, w, 0.8);
    out.iter().map(|&v| crate::ops::half_from_f32(v)).collect()
}
