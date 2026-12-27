use crate::ffi::*;
use std::ffi::CString;

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) & 1;
    let mut exp = ((h >> 10) as u32) & 0x1f;
    let mut mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            exp = 127 - 15 + 1;
            while mant & 0x400 == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3ff;
            (sign << 31) | (exp << 23) | (mant << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f800000 | (mant << 13)
    } else {
        (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> i32 {
        self.0 = self.0.wrapping_mul(1103515245).wrapping_add(12345);
        ((self.0 >> 16) % 2001) as i32 - 1000
    }
}

unsafe fn dispatch_ok(
    ctx: *mut rvs_ctx,
    name: &str,
    g: [u32; 3],
    t: [u32; 3],
    bufs: &[rvs_buf],
    p: &rvs_linear_args,
) {
    let k = CString::new(name).unwrap();
    let ok = unsafe {
        rvs_dispatch(
            ctx,
            k.as_ptr(),
            g[0],
            g[1],
            g[2],
            t[0],
            t[1],
            t[2],
            bufs.as_ptr(),
            bufs.len() as i32,
            p as *const _ as *const _,
            std::mem::size_of_val(p),
        )
    };
    assert_ne!(ok, 0, "{name} failed");
}

#[test]
fn gemm_matches_cpu_reference() {
    let mut err = ErrorBuf::new();
    let shader = CString::new(env!("RVS_COMPILED_SHADER")).unwrap();
    let ctx = unsafe { rvs_ctx_new(shader.as_ptr(), err.as_ptr(), ERR_CAP) };
    assert!(!ctx.is_null(), "ctx: {}", err.text());

    let (m, k, n) = (130usize, 256usize, 192usize);
    let (mp, npad) = (256usize, 192usize);
    let mut rng = Lcg(1);
    let hx: Vec<u16> = (0..m * k).map(|_| crate::util::f32_to_bf16(rng.next() as f32 / 500.0)).collect();
    let hw: Vec<u16> = (0..n * k).map(|_| crate::util::f32_to_bf16(rng.next() as f32 / 700.0)).collect();

    unsafe {
        let x = rvs_buf_from_bytes(ctx, hx.as_ptr() as *const _, (m * k * 2) as usize);
        let w = rvs_buf_new(ctx, (npad * k * 2) as usize, 1);
        std::ptr::copy_nonoverlapping(hw.as_ptr(), rvs_buf_ptr(w) as *mut u16, n * k);
        let out = rvs_buf_new(ctx, (m * n * 2) as usize, 0);
        let qx = rvs_buf_new(ctx, (mp * k) as usize, 1);
        let xs = rvs_buf_new(ctx, (mp * 4) as usize, 0);
        let qw = rvs_buf_new(ctx, (npad * k) as usize, 1);
        let ws = rvs_buf_new(ctx, (npad * 4) as usize, 0);

        let wp = rvs_buf_ptr(qw) as *mut i8;
        let wsp = rvs_buf_ptr(ws) as *mut f32;
        for j in 0..n {
            let mut amax = 0.0f32;
            for kk in 0..k {
                amax = amax.max(crate::util::bf16_to_f32(hw[j * k + kk]).abs());
            }
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 / 127.0 };
            let inv = if amax > 0.0 { 127.0 / amax } else { 127.0 };
            *wsp.add(j) = scale;
            for kk in 0..k {
                let v = (crate::util::bf16_to_f32(hw[j * k + kk]) * inv).round_ties_even() as i32;
                *wp.add(j * k + kk) = v.clamp(-127, 127) as i8;
            }
        }
        for j in n..npad {
            *wsp.add(j) = 1.0;
        }

        assert_ne!(rvs_begin(ctx), 0);
        let qa = rvs_quant_args { rows: m as u32, K: k as u32, Kpad: k as u32 };
        let quant_name = CString::new("rvs_quant_rows_bf16").unwrap();
        assert_ne!(
            rvs_dispatch(ctx, quant_name.as_ptr(), mp as u32, 1, 1, 256, 1, 1, [x, qx, xs].as_ptr(), 3, &qa as *const _ as *const _, std::mem::size_of_val(&qa)),
            0,
            "quant failed"
        );
        let la = rvs_linear_args {
            M: m as u32, K: k as u32, N: n as u32, Mp: mp as u32, Npad: npad as u32,
            has_bias: 0, gelu: 0,
        };
        let lin_name = CString::new("rvs_linear_int8").unwrap();
        assert_ne!(
            rvs_dispatch(ctx, lin_name.as_ptr(), ((mp + 127) / 128) as u32, ((npad + 127) / 128) as u32, 1, 256, 1, 1, [qx, qw, xs, ws, qw, out].as_ptr(), 6, &la as *const _ as *const _, std::mem::size_of_val(&la)),
            0,
            "linear_int8 failed"
        );
        assert_ne!(rvs_submit(ctx), 0);

        let cqx = rvs_buf_ptr(qx) as *const i8;
        let cxs = rvs_buf_ptr(xs) as *const f32;
        let cqw = rvs_buf_ptr(qw) as *const i8;
        let cws = rvs_buf_ptr(ws) as *const f32;
        let cout = rvs_buf_ptr(out) as *const u16;
        let mut maxabs = 0.0f64;
        for mm in 0..m {
            for nn in 0..n {
                let mut acc = 0i64;
                for kk in 0..k {
                    acc += (*cqx.add(mm * k + kk) as i64) * (*cqw.add(nn * k + kk) as i64);
                }
                let rf = (acc as f64 * *cxs.add(mm) as f64 * *cws.add(nn) as f64) as f32;
                let got = crate::util::bf16_to_f32(*cout.add(mm * n + nn));
                maxabs = maxabs.max((got - rf).abs() as f64);
            }
        }
        println!("int8 linear: max_abs={maxabs:.6}");
        assert!(maxabs < 0.5, "int8 max_abs too large: {maxabs}");

        let outb = rvs_buf_new(ctx, (m * n * 2) as usize, 0);
        assert_ne!(rvs_begin(ctx), 0);
        dispatch_ok(ctx, "rvs_linear_bf16", [((mp + 127) / 128) as u32, ((npad + 63) / 64) as u32, 1], [128, 1, 1], &[x, w, x, outb], &la);
        assert_ne!(rvs_submit(ctx), 0);
        let coutb = rvs_buf_ptr(outb) as *const u16;
        let mut maxabs_b = 0.0f64;
        for mm in 0..m {
            for nn in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += crate::util::bf16_to_f32(hx[mm * k + kk]) as f64 * crate::util::bf16_to_f32(hw[nn * k + kk]) as f64;
                }
                let got = crate::util::bf16_to_f32(*coutb.add(mm * n + nn));
                maxabs_b = maxabs_b.max((got - acc as f32).abs() as f64);
            }
        }
        println!("bf16 linear: max_abs={maxabs_b:.6}");
        assert!(maxabs_b < 0.5, "bf16 max_abs too large: {maxabs_b}");

        let hxf: Vec<u16> = (0..m * k).map(|_| crate::util::f32_to_f16(rng.next() as f32 / 500.0)).collect();
        let hwf: Vec<u16> = (0..n * k).map(|_| crate::util::f32_to_f16(rng.next() as f32 / 700.0)).collect();
        let xf = rvs_buf_from_bytes(ctx, hxf.as_ptr() as *const _, m * k * 2);
        let wf = rvs_buf_from_bytes(ctx, hwf.as_ptr() as *const _, n * k * 2);
        let outf = rvs_buf_new(ctx, (m * n * 2) as usize, 0);
        assert_ne!(rvs_begin(ctx), 0);
        dispatch_ok(ctx, "rvs_linear_f16", [((mp + 127) / 128) as u32, ((npad + 63) / 64) as u32, 1], [256, 1, 1], &[xf, wf, xf, outf], &la);
        assert_ne!(rvs_submit(ctx), 0);
        let coutf = rvs_buf_ptr(outf) as *const u16;
        let mut maxabs_f = 0.0f64;
        for mm in 0..m {
            for nn in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += half_to_f32(hxf[mm * k + kk]) as f64 * half_to_f32(hwf[nn * k + kk]) as f64;
                }
                let got = half_to_f32(*coutf.add(mm * n + nn));
                maxabs_f = maxabs_f.max((got - acc as f32).abs() as f64);
            }
        }
        println!("f16 linear: max_abs={maxabs_f:.6}");
        assert!(maxabs_f < 0.05, "f16 max_abs too large: {maxabs_f}");

        for b in [x, w, out, qx, xs, qw, ws, outb, xf, wf, outf] {
            rvs_buf_free(ctx, b);
        }
        rvs_ctx_free(ctx);
    }
}

#[test]
fn float_conversion_helpers_roundtrip() {
    for v in [0.0f32, 1.0, -1.5, 3.140625, 0.0009765625] {
        let b = crate::util::f32_to_bf16(v);
        assert_eq!(crate::util::bf16_to_f32(b), v);
        let h = crate::util::f32_to_f16(v);
        assert!((half_to_f32(h) - v).abs() < 1e-6);
    }
}
