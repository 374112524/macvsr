//! Rust host linear/upsample helpers and `rvs_seconds` (originally `rvs_ops.c`).

use crate::ffi::{rvs_ctx, rvs_linear_args, rvs_linear_swz_args, rvs_quant_args, rvs_upsample_args};
use crate::metal;
use std::ffi::{CString, c_void};
use std::sync::OnceLock;
use std::time::Instant;

pub fn seconds() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

unsafe fn disp(
    ctx: *mut rvs_ctx,
    kernel: &str,
    gx: u32,
    gy: u32,
    gz: u32,
    tx: u32,
    ty: u32,
    tz: u32,
    bufs: &[crate::ffi::rvs_buf],
    params: *const c_void,
    params_size: usize,
) -> bool {
    let k = CString::new(kernel).unwrap();
    unsafe {
        metal::dispatch(
            ctx,
            k.as_ptr(),
            gx,
            gy,
            gz,
            tx,
            ty,
            tz,
            bufs.as_ptr(),
            bufs.len() as i32,
            params,
            params_size,
        )
    }
}


// Grow-only process-lifetime scratch buffer holding rotated bf16 activations.
#[derive(Clone, Copy)]
struct SendBuf(crate::ffi::rvs_buf);
unsafe impl Send for SendBuf {}
static CONVROT_SCRATCH: std::sync::LazyLock<
    std::sync::Mutex<Option<(usize, SendBuf)>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(None));

fn convrot_scratch(ctx: *mut rvs_ctx, bytes: usize) -> crate::ffi::rvs_buf {
    let mut guard = CONVROT_SCRATCH.lock().unwrap();
    if let Some((cap, sb)) = *guard {
        if cap >= bytes {
            return sb.0;
        }
    }
    let b = unsafe { crate::ffi::rvs_buf_new(ctx, bytes, 0) };
    *guard = Some((bytes, SendBuf(b)));
    b
}

pub unsafe fn w8_linear(
    ctx: *mut rvs_ctx,
    wq: &crate::ffi::rvs_buf,
    wsc: &crate::ffi::rvs_buf,
    bias: &crate::ffi::rvs_buf,
    has_bias: i32,
    n: u32,
    npad: u32,
    k: u32,
    x: crate::ffi::rvs_buf,
    qx: crate::ffi::rvs_buf,
    xs: crate::ffi::rvs_buf,
    out: crate::ffi::rvs_buf,
    m: u32,
    mp: u32,
    gelu: i32,
    q_ready: bool,
    convrot: bool,
) -> bool {
    if !q_ready {
        let qa = rvs_quant_args {
            rows: m,
            K: k,
            Kpad: k,
        };
        let fused = convrot && (k & 255) == 0 && (k == 3072 || k == 14336);
        if fused {
            // One-pass rotate+quant: no scratch buffer, no second kernel.
            let qk: &str = if k == 3072 {
                "rvs_convrot_fused_3072"
            } else {
                "rvs_convrot_fused_14336"
            };
            // Both fused kernels use 256 threads (8 simdgroups) per row.
            let threads: u32 = 256;
            let qb = [x, qx, xs];
            if !unsafe {
                disp(
                    ctx,
                    qk,
                    m,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    &qb,
                    &qa as *const _ as *const c_void,
                    std::mem::size_of_val(&qa),
                )
            } {
                return false;
            }
        } else {
            // Generic path (non-convrot, or convrot with unsupported K):
            // optional two-stage rotation + stock row quantizer.
            let mut qin = x;
            if convrot && (k & 255) == 0 {
                let need = (m as usize) * (k as usize) * 2;
                let rot = convrot_scratch(ctx, need);
                if !unsafe {
                    disp(
                        ctx,
                        "rvs_convrot_blocks_bf16",
                        k >> 8,
                        m,
                        1,
                        256,
                        1,
                        1,
                        &[x, rot],
                        &qa as *const _ as *const c_void,
                        std::mem::size_of_val(&qa),
                    )
                } {
                    return false;
                }
                qin = rot;
            }
            let qb = [qin, qx, xs];
            let (qk, qt): (&str, u32) = if k == 3072 {
                ("rvs_quant_rows_bf16_128", 128)
            } else {
                ("rvs_quant_rows_bf16", 256)
            };
            if !unsafe {
                disp(
                    ctx,
                    qk,
                    mp,
                    1,
                    1,
                    qt,
                    1,
                    1,
                    &qb,
                    &qa as *const _ as *const c_void,
                    std::mem::size_of_val(&qa),
                )
            } {
                return false;
            }
        }
    }
    let la = rvs_linear_args {
        M: m,
        K: k,
        N: n,
        Mp: mp,
        Npad: npad,
        has_bias: has_bias as u32,
        gelu: gelu as u32,
    };
    let lb = [qx, *wq, xs, *wsc, *bias, out];
    let gx = (m + 127) / 128;
    let gy = npad / 128;
    // Mirrors rvs_ops.c: bm = gx (whole M strip, no padded tiles) and bn a
    // divisor of gy (4 when possible) keeps the weight columns + A strip
    // L2-resident (bit-identical epilogue, +2-5% on generator int8 shapes).
    if gx >= 8 && gy >= 8 {
        let bn = if (gy & 3) == 0 {
            4u32
        } else if (gy & 1) == 0 {
            2u32
        } else {
            1u32
        };
        let sa = rvs_linear_swz_args {
            M: m,
            K: k,
            N: n,
            Mp: mp,
            Npad: npad,
            has_bias: has_bias as u32,
            gelu: gelu as u32,
            gxm: gx,
            gyn: gy,
            bm: gx,
            bn,
        };
        return unsafe {
            disp(
                ctx,
                "rvs_linear_int8_swz",
                gx * gy,
                1,
                1,
                256,
                1,
                1,
                &lb,
                &sa as *const _ as *const c_void,
                std::mem::size_of_val(&sa),
            )
        };
    }
    unsafe {
        disp(
            ctx,
            "rvs_linear_int8",
            gx,
            gy,
            1,
            256,
            1,
            1,
            &lb,
            &la as *const _ as *const c_void,
            std::mem::size_of_val(&la),
        )
    }
}

pub unsafe fn bf16_linear(
    ctx: *mut rvs_ctx,
    w: crate::ffi::rvs_buf,
    bias: crate::ffi::rvs_buf,
    has_bias: i32,
    n: u32,
    npad: u32,
    k: u32,
    x: crate::ffi::rvs_buf,
    out: crate::ffi::rvs_buf,
    m: u32,
    mp: u32,
    gelu: i32,
) -> bool {
    let la = rvs_linear_args {
        M: m,
        K: k,
        N: n,
        Mp: mp,
        Npad: npad,
        has_bias: has_bias as u32,
        gelu: gelu as u32,
    };
    let lb = [x, w, bias, out];
    let gx = (m + 127) / 128;
    let gy = (npad + 63) / 64;
    unsafe {
        disp(
            ctx,
            "rvs_linear_bf16",
            gx,
            gy,
            1,
            128,
            1,
            1,
            &lb,
            &la as *const _ as *const c_void,
            std::mem::size_of_val(&la),
        )
    }
}

pub unsafe fn f16_linear(
    ctx: *mut rvs_ctx,
    w: crate::ffi::rvs_buf,
    bias: crate::ffi::rvs_buf,
    has_bias: i32,
    n: u32,
    npad: u32,
    k: u32,
    x: crate::ffi::rvs_buf,
    out: crate::ffi::rvs_buf,
    m: u32,
    mp: u32,
    gelu: i32,
) -> bool {
    let la = rvs_linear_args {
        M: m,
        K: k,
        N: n,
        Mp: mp,
        Npad: npad,
        has_bias: has_bias as u32,
        gelu: gelu as u32,
    };
    let lb = [x, w, bias, out];
    let gx = (m + 127) / 128;
    let gy = (npad + 63) / 64;
    unsafe {
        disp(
            ctx,
            "rvs_linear_f16",
            gx,
            gy,
            1,
            256,
            1,
            1,
            &lb,
            &la as *const _ as *const c_void,
            std::mem::size_of_val(&la),
        )
    }
}

pub fn make_upsample_args(a: *mut rvs_upsample_args, h: i32, w: i32) {
    let a = unsafe { &mut *a };
    *a = rvs_upsample_args::default();
    a.H = h as u32;
    a.W = w as u32;
    let scale = crate::gen_model::rvs_scale();
    a.S = scale;
    if scale == 2 {
        // 2x Catmull-Rom phases: output centers at iy-0.25 (p=0) and iy+0.25 (p=1).
        const FL_TAB2: [[f64; 2]; 2] = [[-1.0, 0.75], [0.0, 0.25]];
        const A: f64 = -0.75;
        for p in 0..2 {
            let (fl, t) = (FL_TAB2[p][0], FL_TAB2[p][1]);
            let outer1 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
            let inner_t = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
            let inner_1t = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
            let outer2 = ((A * (2.0 - t) - 5.0 * A) * (2.0 - t) + 8.0 * A) * (2.0 - t) - 4.0 * A;
            a.taps_cubic[p][0][0] = (fl - 1.0) as f32;
            a.taps_cubic[p][0][1] = outer1 as f32;
            a.taps_cubic[p][1][0] = fl as f32;
            a.taps_cubic[p][1][1] = inner_t as f32;
            a.taps_cubic[p][2][0] = (fl + 1.0) as f32;
            a.taps_cubic[p][2][1] = inner_1t as f32;
            a.taps_cubic[p][3][0] = (fl + 2.0) as f32;
            a.taps_cubic[p][3][1] = outer2 as f32;
        }
        return;
    }
    const FL_TAB: [[f64; 2]; 4] = [
        [-1.0, 0.625],
        [-1.0, 0.875],
        [0.0, 0.125],
        [0.0, 0.375],
    ];
    const A: f64 = -0.75;
    for p in 0..4 {
        let t = FL_TAB[p][1];
        let fl = FL_TAB[p][0];
        a.taps_bilin[p][0][0] = fl as f32;
        a.taps_bilin[p][0][1] = (1.0 - t) as f32;
        a.taps_bilin[p][1][0] = (fl + 1.0) as f32;
        a.taps_bilin[p][1][1] = t as f32;
        let outer1 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
        let inner_t = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
        let inner_1t = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
        let outer2 = ((A * (2.0 - t) - 5.0 * A) * (2.0 - t) + 8.0 * A) * (2.0 - t) - 4.0 * A;
        a.taps_cubic[p][0][0] = (fl - 1.0) as f32;
        a.taps_cubic[p][0][1] = outer1 as f32;
        a.taps_cubic[p][1][0] = fl as f32;
        a.taps_cubic[p][1][1] = inner_t as f32;
        a.taps_cubic[p][2][0] = (fl + 1.0) as f32;
        a.taps_cubic[p][2][1] = inner_1t as f32;
        a.taps_cubic[p][3][0] = (fl + 2.0) as f32;
        a.taps_cubic[p][3][1] = outer2 as f32;
    }
}
