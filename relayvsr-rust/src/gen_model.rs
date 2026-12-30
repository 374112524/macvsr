//! Rust port of the generator weight loader, state allocator and free helpers
//! from `rvs_gen.c`. Execution lives in `generator.rs`.

use crate::ffi::*;
use crate::util::{self, OutEntry, StFile};
use std::ffi::{CStr, CString, c_void};
use std::path::{Path, PathBuf};

const LAYERS: usize = RVS_GEN_LAYERS as usize;
const WIN_H: i32 = RVS_GEN_WIN_H as i32;
const WIN_W: i32 = RVS_GEN_WIN_W as i32;

fn round_up(v: i32, a: i32) -> i32 {
    (v + a - 1) & !(a - 1)
}

unsafe fn dsp(
    ctx: *mut rvs_ctx,
    kernel: &str,
    groups: [u32; 3],
    threads: [u32; 3],
    bufs: &[rvs_buf],
    params: *const c_void,
    params_size: usize,
) -> Result<(), String> {
    let k = CString::new(kernel).unwrap();
    let ok = unsafe {
        rvs_dispatch(
            ctx,
            k.as_ptr(),
            groups[0],
            groups[1],
            groups[2],
            threads[0],
            threads[1],
            threads[2],
            bufs.as_ptr(),
            bufs.len() as i32,
            params,
            params_size,
        )
    };
    if ok == 0 {
        let msg = unsafe { CStr::from_ptr(rvs_ctx_error(ctx)) }
            .to_string_lossy()
            .into_owned();
        eprintln!("kernel {kernel} failed: {msg}");
        return Err(msg);
    }
    Ok(())
}

unsafe fn dsp_val<T: Copy>(
    ctx: *mut rvs_ctx,
    kernel: &str,
    groups: [u32; 3],
    threads: [u32; 3],
    bufs: &[rvs_buf],
    p: &T,
) -> Result<(), String> {
    unsafe {
        dsp(
            ctx,
            kernel,
            groups,
            threads,
            bufs,
            p as *const T as *const c_void,
            std::mem::size_of::<T>(),
        )
    }
}

unsafe fn ctx_err(ctx: *mut rvs_ctx) -> String {
    unsafe { CStr::from_ptr(rvs_ctx_error(ctx)) }
        .to_string_lossy()
        .into_owned()
}

unsafe fn gen_linear(
    ctx: *mut rvs_ctx,
    w8: i32,
    w: &rvs_wlin,
    x: rvs_buf,
    qx: rvs_buf,
    xs: rvs_buf,
    out: rvs_buf,
    m: u32,
    mp: u32,
    gelu: i32,
) -> Result<(), String> {
    let ok = if w8 != 0 {
        unsafe {
            rvs_w8_linear_ex(
                ctx,
                &w.q,
                &w.scales,
                &w.bias,
                w.has_bias,
                w.N,
                w.Npad,
                w.K,
                x,
                qx,
                xs,
                out,
                m,
                mp,
                gelu,
                0,
                w.convrot,
            )
        }
    } else {
        unsafe {
            rvs_bf16_linear(
                ctx, w.wbf, w.bias, w.has_bias, w.N, w.Npad, w.K, x, out, m, mp, gelu,
            )
        }
    };
    if ok == 0 {
        return Err(unsafe { ctx_err(ctx) });
    }
    Ok(())
}

fn buf_ptr(b: rvs_buf) -> *mut u8 {
    (b.cpu as *mut u8).wrapping_add(b.offset)
}

unsafe fn alloc_zero(ctx: *mut rvs_ctx, bytes: usize, what: &str) -> Result<rvs_buf, String> {
    let b = unsafe { rvs_buf_new(ctx, bytes, 1) };
    if b.mtl.is_null() {
        return Err(format!("alloc {what} ({bytes}) failed"));
    }
    Ok(b)
}

// ---------------------------------------------------------------- weight loading

unsafe fn quant_rows(src: *const u16, n: usize, k: usize, npad: usize, q: *mut i8, sc: *mut f32) {
    let nthreads = 8usize.min(npad).max(1);
    std::thread::scope(|scope| {
        for t in 0..nthreads {
            let start = npad * t / nthreads;
            let end = npad * (t + 1) / nthreads;
            let src = src as usize;
            let q = q as usize;
            let sc = sc as usize;
            scope.spawn(move || {
                for row in start..end {
                    unsafe {
                        if row >= n {
                            *(sc as *mut f32).add(row) = 1.0f32;
                            std::ptr::write_bytes((q as *mut i8).add(row * k), 0, k);
                            continue;
                        }
                        let w = (src as *const u16).add(row * k);
                        let mut amax = 0.0f32;
                        for kk in 0..k {
                            let v = util::bf16_to_f32(*w.add(kk)).abs();
                            if v > amax {
                                amax = v;
                            }
                        }
                        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 / 127.0 };
                        let inv = if amax > 0.0 { 127.0 / amax } else { 127.0 };
                        *(sc as *mut f32).add(row) = scale;
                        let qr = (q as *mut i8).add(row * k);
                        for kk in 0..k {
                            let v = (util::bf16_to_f32(*w.add(kk)) * inv).round_ties_even() as i32;
                            let v = v.clamp(-127, 127);
                            *qr.add(kk) = v as i8;
                        }
                    }
                }
            });
        }
    });
}

unsafe fn load_wlin(
    ctx: *mut rvs_ctx,
    st: &StFile,
    prefix: &str,
    n: u32,
    k: u32,
    w8: bool,
    from_w8file: bool,
    out: *mut rvs_wlin,
) -> Result<(), String> {
    unsafe {
        *out = rvs_wlin::default();
        (*out).N = n;
        (*out).K = k;
        (*out).convrot = if from_w8file
            && prefix.starts_with("blocks.")
            && std::env::var_os("RVS_NO_CONVROT").is_none()
            && std::env::var_os("RVS_CONVROT").is_some()
        {
            1
        } else {
            0
        };
    }
    if from_w8file {
        let key = format!("{prefix}.weight.i8");
        let qe = st.find(&key);
        let int8_ok = qe.map_or(false, |e| {
            e.dtype == util::DT_I8 && e.nbytes >= ((n + 127) & !127) as usize * k as usize
        });
        if int8_ok {
            let npad = (n + 127) & !127;
            let qe = qe.unwrap();
            unsafe {
                (*out).Npad = npad;
            }
            let q = unsafe {
                rvs_buf_from_bytes(
                    ctx,
                    st.data(qe) as *const c_void,
                    npad as usize * k as usize,
                )
            };
            if q.mtl.is_null() {
                return Err(format!("alloc {key} failed"));
            }
            unsafe { (*out).q = q };
            let key = format!("{prefix}.scales");
            let Some(se) = st.find(&key) else {
                return Err(format!("w8 file missing/short scales {key}"));
            };
            if se.dtype != util::DT_F32 || se.nbytes < npad as usize * 4 {
                return Err(format!("w8 file missing/short scales {key}"));
            }
            let sc = unsafe {
                rvs_buf_from_bytes(ctx, st.data(se) as *const c_void, npad as usize * 4)
            };
            if sc.mtl.is_null() {
                return Err(format!("alloc {key} failed"));
            }
            unsafe { (*out).scales = sc };
            let key = format!("{prefix}.bias");
            let be0 = st.find(&key);
            let bias = unsafe { rvs_buf_new(ctx, if be0.is_some() { n as usize * 2 } else { 16 }, 1) };
            if bias.mtl.is_null() {
                return Err(format!("alloc bias {prefix} failed"));
            }
            unsafe { (*out).bias = bias };
            if let Some(be0) = be0 {
                if be0.dtype != util::DT_BF16 || be0.nbytes < n as usize * 2 {
                    return Err(format!("bias {key} bad"));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        st.data(be0),
                        buf_ptr(bias),
                        n as usize * 2,
                    );
                    (*out).has_bias = 1;
                }
            }
            return Ok(());
        }
        // Comfy-Org refvsr INT8 keeps some layers (time/text embedder, lq_proj)
        // in BF16; fall through and quantize those on load.
    }

    let key = format!("{prefix}.weight");
    let Some(we) = st.find(&key) else {
        return Err(format!("missing/unsupported weight {key}"));
    };
    if we.dtype != util::DT_BF16 {
        return Err(format!("missing/unsupported weight {key}"));
    }
    if we.nbytes < n as usize * k as usize * 2 {
        return Err(format!(
            "weight {key} too small ({} < {})",
            we.nbytes,
            n as usize * k as usize * 2
        ));
    }
    if w8 {
        let npad = (n + 127) & !127;
        unsafe { (*out).Npad = npad };
        let q = unsafe { rvs_buf_new(ctx, npad as usize * k as usize, 1) };
        let sc = unsafe { rvs_buf_new(ctx, npad as usize * 4, 1) };
        if q.mtl.is_null() || sc.mtl.is_null() {
            return Err(format!("alloc w8 weight {prefix} failed"));
        }
        unsafe {
            (*out).q = q;
            (*out).scales = sc;
            quant_rows(
                st.data(we) as *const u16,
                n as usize,
                k as usize,
                npad as usize,
                buf_ptr(q) as *mut i8,
                buf_ptr(sc) as *mut f32,
            );
        }
    } else {
        let npad = (n + 63) & !63;
        unsafe { (*out).Npad = npad };
        let wbf = unsafe { rvs_buf_new(ctx, npad as usize * k as usize * 2, 1) };
        if wbf.mtl.is_null() {
            return Err(format!("alloc bf16 weight {prefix} failed"));
        }
        unsafe {
            (*out).wbf = wbf;
            std::ptr::copy_nonoverlapping(
                st.data(we),
                buf_ptr(wbf),
                n as usize * k as usize * 2,
            );
        }
    }
    let key = format!("{prefix}.bias");
    let be = st.find(&key);
    let bias = unsafe { rvs_buf_new(ctx, if be.is_some() { n as usize * 2 } else { 16 }, 1) };
    if bias.mtl.is_null() {
        return Err(format!("alloc bias {prefix} failed"));
    }
    unsafe { (*out).bias = bias };
    if let Some(be) = be {
        if be.nbytes < n as usize * 2 {
            return Err(format!("bias {key} too small"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(st.data(be), buf_ptr(bias), n as usize * 2);
            (*out).has_bias = 1;
        }
    }
    Ok(())
}

/// Load a conv linear weight whose official remote layout is `[N, in, spatial]`
/// and whose engine layout is `[N, spatial, in]` (OHWI), quantizing or copying
/// into the target buffer exactly like `load_wlin`.
unsafe fn load_wlin_remote_conv(
    ctx: *mut rvs_ctx,
    st: &StFile,
    prefix: &str,
    n: u32,
    in_ch: usize,
    spatial: usize,
    w8: bool,
    out: *mut rvs_wlin,
) -> Result<(), String> {
    unsafe {
        *out = rvs_wlin::default();
        let k = in_ch * spatial;
        (*out).N = n;
        (*out).K = k as u32;
        (*out).convrot = 0;
        let key = format!("{prefix}.weight");
        let Some(we) = st.find(&key) else {
            return Err(format!("missing/unsupported weight {key}"));
        };
        if we.dtype != util::DT_BF16 || we.nbytes < n as usize * k * 2 {
            return Err(format!("missing/unsupported weight {key}"));
        }
        let src = st.data(we) as *const u16;
        let mut tmp = vec![0u16; n as usize * k];
        for row in 0..n as usize {
            for ci in 0..in_ch {
                for p in 0..spatial {
                    tmp[row * k + p * in_ch + ci] = *src.add(row * k + ci * spatial + p);
                }
            }
        }
        if w8 {
            let npad = (n + 127) & !127;
            (*out).Npad = npad;
            let q = rvs_buf_new(ctx, npad as usize * k, 1);
            let sc = rvs_buf_new(ctx, npad as usize * 4, 1);
            if q.mtl.is_null() || sc.mtl.is_null() {
                return Err(format!("alloc w8 weight {prefix} failed"));
            }
            (*out).q = q;
            (*out).scales = sc;
            quant_rows(
                tmp.as_ptr(),
                n as usize,
                k,
                npad as usize,
                buf_ptr(q) as *mut i8,
                buf_ptr(sc) as *mut f32,
            );
        } else {
            let npad = (n + 63) & !63;
            (*out).Npad = npad;
            let wbf = rvs_buf_new(ctx, npad as usize * k * 2, 1);
            if wbf.mtl.is_null() {
                return Err(format!("alloc bf16 weight {prefix} failed"));
            }
            (*out).wbf = wbf;
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr() as *const u8,
                buf_ptr(wbf),
                n as usize * k * 2,
            );
        }
        let key = format!("{prefix}.bias");
        let be = st.find(&key);
        let bias = rvs_buf_new(ctx, if be.is_some() { n as usize * 2 } else { 16 }, 1);
        if bias.mtl.is_null() {
            return Err(format!("alloc bias {prefix} failed"));
        }
        (*out).bias = bias;
        if let Some(be) = be {
            if be.nbytes < n as usize * 2 {
                return Err(format!("bias {key} too small"));
            }
            std::ptr::copy_nonoverlapping(st.data(be), buf_ptr(bias), n as usize * 2);
            (*out).has_bias = 1;
        }
        Ok(())
    }
}

unsafe fn load_bf16_copy_remote_conv(
    ctx: *mut rvs_ctx,
    st: &StFile,
    name: &str,
    n: usize,
    in_ch: usize,
    spatial: usize,
    out: *mut rvs_buf,
) -> Result<(), String> {
    let Some(e) = st.find(name) else {
        return Err(format!("missing bf16 tensor {name}"));
    };
    let elems = n * in_ch * spatial;
    if e.dtype != util::DT_BF16 || e.nbytes < elems * 2 {
        return Err(format!("missing bf16 tensor {name}"));
    }
    let b = unsafe { rvs_buf_new(ctx, elems * 2, 1) };
    if b.mtl.is_null() {
        return Err(format!("alloc {name} failed"));
    }
    unsafe {
        let src = st.data(e) as *const u16;
        let dst = buf_ptr(b) as *mut u16;
        for row in 0..n {
            for ci in 0..in_ch {
                for p in 0..spatial {
                    *dst.add(row * elems / n + p * in_ch + ci) =
                        *src.add(row * elems / n + ci * spatial + p);
                }
            }
        }
        *out = b;
    }
    Ok(())
}

unsafe fn load_bf16_copy(
    ctx: *mut rvs_ctx,
    st: &StFile,
    name: &str,
    elems: usize,
    out: *mut rvs_buf,
) -> Result<(), String> {
    let Some(e) = st.find(name) else {
        return Err(format!("missing bf16 tensor {name}"));
    };
    if e.dtype != util::DT_BF16 {
        return Err(format!("missing bf16 tensor {name}"));
    }
    if e.nbytes < elems * 2 {
        return Err(format!(
            "tensor {name} too small ({} < {})",
            e.nbytes,
            elems * 2
        ));
    }
    let b = unsafe { rvs_buf_new(ctx, elems * 2, 1) };
    if b.mtl.is_null() {
        return Err(format!("alloc {name} failed"));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(st.data(e), buf_ptr(b), elems * 2);
        *out = b;
    }
    Ok(())
}

// ---------------------------------------------------------------- w8 export

struct RawEntry {
    name: String,
    dtype: i32,
    ndim: i32,
    shape: [i64; 4],
    data: *const u8,
    nbytes: usize,
}

fn ent_add(
    list: &mut Vec<RawEntry>,
    name: String,
    dtype: i32,
    ndim: i32,
    shape: &[i64],
    data: *const u8,
    nbytes: usize,
) {
    let mut sh = [0i64; 4];
    for (i, v) in shape.iter().enumerate().take(4) {
        sh[i] = *v;
    }
    list.push(RawEntry {
        name,
        dtype,
        ndim,
        shape: sh,
        data,
        nbytes,
    });
}

fn ent_add_wlin(list: &mut Vec<RawEntry>, prefix: &str, w: &rvs_wlin) {
    let mut sh2 = [w.Npad as i64, w.K as i64];
    ent_add(
        list,
        format!("{prefix}.weight.i8"),
        util::DT_I8,
        2,
        &mut sh2,
        buf_ptr(w.q) as *const u8,
        w.Npad as usize * w.K as usize,
    );
    let sh1 = [w.Npad as i64];
    ent_add(
        list,
        format!("{prefix}.scales"),
        util::DT_F32,
        1,
        &sh1,
        buf_ptr(w.scales) as *const u8,
        w.Npad as usize * 4,
    );
    if w.has_bias != 0 {
        let shb = [w.N as i64];
        ent_add(
            list,
            format!("{prefix}.bias"),
            util::DT_BF16,
            1,
            &shb,
            buf_ptr(w.bias) as *const u8,
            w.N as usize * 2,
        );
    }
}

fn ent_add_bf16(list: &mut Vec<RawEntry>, name: String, data: *const u8, elems: usize) {
    let sh = [elems as i64];
    ent_add(list, name, util::DT_BF16, 1, &sh, data, elems * 2);
}

unsafe fn write_w8_file(gw: &rvs_gen_weights, st: &StFile, outpath: &Path) -> Result<(), String> {
    let mut l: Vec<RawEntry> = Vec::with_capacity(512);
    ent_add_wlin(&mut l, "condition_embedder.text_embedder.linear_1", &gw.text_l1);
    ent_add_wlin(&mut l, "condition_embedder.text_embedder.linear_2", &gw.text_l2);
    ent_add_wlin(&mut l, "condition_embedder.time_embedder.linear_1", &gw.time_l1);
    ent_add_wlin(&mut l, "condition_embedder.time_embedder.linear_2", &gw.time_l2);
    ent_add_wlin(&mut l, "condition_embedder.time_proj", &gw.time_proj);
    ent_add_wlin(&mut l, "lq_proj.conv1", &gw.lq_conv1);
    ent_add_wlin(&mut l, "lq_proj.conv2", &gw.lq_conv2);
    ent_add_wlin(&mut l, "lq_proj.out_proj", &gw.lq_out);
    ent_add_bf16(
        &mut l,
        "lq_proj.norm1.weight".into(),
        buf_ptr(gw.lq_norm1) as *const u8,
        768,
    );
    ent_add_bf16(
        &mut l,
        "lq_proj.norm2.weight".into(),
        buf_ptr(gw.lq_norm2) as *const u8,
        3072,
    );
    ent_add_bf16(
        &mut l,
        "patch_embedding.weight".into(),
        buf_ptr(gw.patch_w) as *const u8,
        3072 * 192,
    );
    ent_add_bf16(
        &mut l,
        "patch_embedding.bias".into(),
        buf_ptr(gw.patch_b) as *const u8,
        3072,
    );
    ent_add_bf16(
        &mut l,
        "proj_out.weight".into(),
        buf_ptr(gw.proj_w) as *const u8,
        192 * 3072,
    );
    ent_add_bf16(
        &mut l,
        "proj_out.bias".into(),
        buf_ptr(gw.proj_b) as *const u8,
        192,
    );
    {
        let Some(te) = st.find("scale_shift_table") else {
            return Err("scale_shift_table missing in source".into());
        };
        if te.nbytes < 2 * 3072 * 2 {
            return Err("scale_shift_table missing in source".into());
        }
        let sh = [2i64, 3072];
        ent_add(
            &mut l,
            "scale_shift_table".into(),
            util::DT_BF16,
            2,
            &sh,
            unsafe { st.data(te) },
            2 * 3072 * 2,
        );
    }
    const SUFFIXES: [&str; 10] = [
        "attn1.to_q",
        "attn1.to_k",
        "attn1.to_v",
        "attn1.to_out.0",
        "attn2.to_q",
        "attn2.to_k",
        "attn2.to_v",
        "attn2.to_out.0",
        "ffn.net.0.proj",
        "ffn.net.2",
    ];
    for i in 0..LAYERS {
        let b = &gw.blk[i];
        let ws: [&rvs_wlin; 10] = [
            &b.a1q, &b.a1k, &b.a1v, &b.a1o, &b.a2q, &b.a2k, &b.a2v, &b.a2o, &b.ff1, &b.ff2,
        ];
        for j in 0..10 {
            ent_add_wlin(&mut l, &format!("blocks.{i}.{}", SUFFIXES[j]), ws[j]);
        }
        ent_add_bf16(
            &mut l,
            format!("blocks.{i}.attn1.norm_q.weight"),
            buf_ptr(b.a1_nq) as *const u8,
            3072,
        );
        ent_add_bf16(
            &mut l,
            format!("blocks.{i}.attn1.norm_k.weight"),
            buf_ptr(b.a1_nk) as *const u8,
            3072,
        );
        ent_add_bf16(
            &mut l,
            format!("blocks.{i}.attn2.norm_q.weight"),
            buf_ptr(b.a2_nq) as *const u8,
            3072,
        );
        ent_add_bf16(
            &mut l,
            format!("blocks.{i}.attn2.norm_k.weight"),
            buf_ptr(b.a2_nk) as *const u8,
            3072,
        );
        ent_add_bf16(
            &mut l,
            format!("blocks.{i}.norm2.weight"),
            buf_ptr(b.norm2_w) as *const u8,
            3072,
        );
        ent_add_bf16(
            &mut l,
            format!("blocks.{i}.norm2.bias"),
            buf_ptr(b.norm2_b) as *const u8,
            3072,
        );
        let nm = format!("blocks.{i}.scale_shift_table");
        let Some(te) = st.find(&nm) else {
            return Err(format!("{nm} missing in source"));
        };
        if te.nbytes < 6 * 3072 * 2 {
            return Err(format!("{nm} missing in source"));
        }
        let sh = [6i64, 3072];
        ent_add(
            &mut l,
            nm,
            util::DT_BF16,
            2,
            &sh,
            unsafe { st.data(te) },
            6 * 3072 * 2,
        );
    }
    let entries: Vec<OutEntry> = l
        .iter()
        .map(|r| OutEntry {
            name: &r.name,
            dtype: r.dtype,
            ndim: r.ndim,
            shape: r.shape,
            data: r.data,
            nbytes: r.nbytes,
        })
        .collect();
    util::write_safetensors(outpath, &entries)
}

// ---------------------------------------------------------------- load + prepare

/// Resolve the int8 generator weight file inside a weights dir.
/// Prefers the legacy `generator_w8a8.safetensors`; otherwise picks the first
/// `*convrot*.safetensors` (official pre-rotated ConvRot weights, e.g.
/// `generator_x4_convrot.safetensors` / `generator_x2_convrot.safetensors`).
/// The `convrot` in the file name is also what auto-enables ConvRot in `load`.
pub fn default_w8_path(weights_dir: &Path) -> PathBuf {
    let legacy = weights_dir.join("generator_w8a8.safetensors");
    if legacy.is_file() {
        return legacy;
    }
    if let Ok(rd) = std::fs::read_dir(weights_dir) {
        let mut cands: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .map_or(false, |n| n.contains("convrot") && n.ends_with(".safetensors"))
            })
            .collect();
        cands.sort();
        if let Some(p) = cands.into_iter().next() {
            return p;
        }
    }
    legacy
}

/// Output upscale factor: 4 (official x4 model) or 2 (official x2_lightx2v model).
pub fn rvs_scale() -> u32 {
    match std::env::var("RVS_SCALE").as_deref() {
        Ok("2") => 2,
        _ => 4,
    }
}

pub unsafe fn load(
    ctx: *mut rvs_ctx,
    gw: *mut rvs_gen_weights,
    weights_dir: &Path,
    w8: bool,
) -> Result<(), String> {
    unsafe {
        *gw = rvs_gen_weights::default();
        (*gw).w8 = w8 as i32;
    }
    let w8_env = std::env::var_os("RVS_W8_FILE");
    let write_w8 = w8 && std::env::var_os("RVS_WRITE_W8").is_some();
    let w8path: PathBuf = match &w8_env {
        Some(v) => PathBuf::from(v),
        None => default_w8_path(weights_dir),
    };
    let from_w8file;
    let st = if w8 && !write_w8 && std::fs::File::open(&w8path).is_ok() {
        let st = StFile::open(&w8path).map_err(|e| format!("open {}: {e}", w8path.display()))?;
        from_w8file = true;
        eprintln!("[gen] loading int8-only weights: {}", w8path.display());
        // Auto-enable ConvRot for official pre-rotated weights (file name
        // carries "convrot"); the user can still force it off with
        // RVS_NO_CONVROT=1 or --no-convrot.
        if w8path.file_name().and_then(|n| n.to_str()).map_or(false, |n| n.contains("convrot")) {
            unsafe { std::env::set_var("RVS_CONVROT", "1"); }
        }
        st
    } else {
        if let Some(v) = &w8_env {
            return Err(format!("RVS_W8_FILE not readable: {}", v.to_string_lossy()));
        }
        let path = weights_dir.join("generator_bf16.safetensors");
        let st = StFile::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        from_w8file = false;
        st
    };
    let prompt_path = weights_dir.join("prompt_bf16.safetensors");
    // Official wan.safetensors carries prompt_embeds inline; local converted
    // weights keep it in prompt_bf16.safetensors. Prefer the dedicated file and
    // fall back to the generator file when downloading the official layout.
    let prompt_st = if prompt_path.is_file() {
        Some(
            StFile::open(&prompt_path)
                .map_err(|e| format!("open {}: {e}", prompt_path.display()))?,
        )
    } else {
        None
    };
    let pst = prompt_st.as_ref().unwrap_or(&st);
    // Official kopper/RelayVSR files carry metadata + OIHW conv layout;
    // locally converted files have no metadata + OHWI layout.
    let remote_layout = st.has_metadata();
    let t0 = rvs_seconds();

    unsafe {
        let g = &mut *gw;
        load_wlin(ctx, &st, "condition_embedder.text_embedder.linear_1", 3072, 4096, w8, from_w8file, &mut g.text_l1)?;
        load_wlin(ctx, &st, "condition_embedder.text_embedder.linear_2", 3072, 3072, w8, from_w8file, &mut g.text_l2)?;
        load_wlin(ctx, &st, "condition_embedder.time_embedder.linear_1", 3072, 256, w8, from_w8file, &mut g.time_l1)?;
        load_wlin(ctx, &st, "condition_embedder.time_embedder.linear_2", 3072, 3072, w8, from_w8file, &mut g.time_l2)?;
        load_wlin(ctx, &st, "condition_embedder.time_proj", 18432, 3072, w8, from_w8file, &mut g.time_proj)?;
        let lq_ch = if rvs_scale() == 2 { 192 } else { 768 };
        load_wlin(ctx, &st, "lq_proj.conv1", 768, lq_ch, w8, from_w8file, &mut g.lq_conv1)?;
        if remote_layout {
            load_wlin_remote_conv(ctx, &st, "lq_proj.conv2", 3072, 768, 9, w8, &mut g.lq_conv2)?;
        } else {
            load_wlin(ctx, &st, "lq_proj.conv2", 3072, 6912, w8, from_w8file, &mut g.lq_conv2)?;
        }
        load_wlin(ctx, &st, "lq_proj.out_proj", 3072, 3072, w8, from_w8file, &mut g.lq_out)?;
        load_bf16_copy(ctx, &st, "lq_proj.norm1.weight", 768, &mut g.lq_norm1)?;
        load_bf16_copy(ctx, &st, "lq_proj.norm2.weight", 3072, &mut g.lq_norm2)?;
        if remote_layout {
            load_bf16_copy_remote_conv(ctx, &st, "patch_embedding.weight", 3072, 48, 4, &mut g.patch_w)?;
        } else {
            load_bf16_copy(ctx, &st, "patch_embedding.weight", 3072 * 192, &mut g.patch_w)?;
        }
        load_bf16_copy(ctx, &st, "patch_embedding.bias", 3072, &mut g.patch_b)?;
        load_bf16_copy(ctx, &st, "proj_out.weight", 192 * 3072, &mut g.proj_w)?;
        load_bf16_copy(ctx, &st, "proj_out.bias", 192, &mut g.proj_b)?;
    }
    eprintln!(
        "[gen] loaded embed/lq/patch weights ({:.1}s), loading 30 blocks ({})...",
        rvs_seconds() - t0,
        if w8 { "W8A8" } else { "bf16" }
    );
    unsafe {
        let g = &mut *gw;
        for i in 0..LAYERS {
            let b = &mut g.blk[i];
            load_wlin(ctx, &st, &format!("blocks.{i}.attn1.to_q"), 3072, 3072, w8, from_w8file, &mut b.a1q)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn1.to_k"), 3072, 3072, w8, from_w8file, &mut b.a1k)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn1.to_v"), 3072, 3072, w8, from_w8file, &mut b.a1v)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn1.to_out.0"), 3072, 3072, w8, from_w8file, &mut b.a1o)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn2.to_q"), 3072, 3072, w8, from_w8file, &mut b.a2q)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn2.to_k"), 3072, 3072, w8, from_w8file, &mut b.a2k)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn2.to_v"), 3072, 3072, w8, from_w8file, &mut b.a2v)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.attn2.to_out.0"), 3072, 3072, w8, from_w8file, &mut b.a2o)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.ffn.net.0.proj"), 14336, 3072, w8, from_w8file, &mut b.ff1)?;
            load_wlin(ctx, &st, &format!("blocks.{i}.ffn.net.2"), 3072, 14336, w8, from_w8file, &mut b.ff2)?;
            load_bf16_copy(ctx, &st, &format!("blocks.{i}.attn1.norm_q.weight"), 3072, &mut b.a1_nq)?;
            load_bf16_copy(ctx, &st, &format!("blocks.{i}.attn1.norm_k.weight"), 3072, &mut b.a1_nk)?;
            load_bf16_copy(ctx, &st, &format!("blocks.{i}.attn2.norm_q.weight"), 3072, &mut b.a2_nq)?;
            load_bf16_copy(ctx, &st, &format!("blocks.{i}.attn2.norm_k.weight"), 3072, &mut b.a2_nk)?;
            load_bf16_copy(ctx, &st, &format!("blocks.{i}.norm2.weight"), 3072, &mut b.norm2_w)?;
            load_bf16_copy(ctx, &st, &format!("blocks.{i}.norm2.bias"), 3072, &mut b.norm2_b)?;
            if (i + 1) % 5 == 0 {
                eprintln!("[gen] block {}/30 loaded ({:.1}s)", i + 1, rvs_seconds() - t0);
            }
        }
    }

    // rope inverse frequencies
    unsafe {
        let rope = alloc_zero(ctx, 64 * 4, "gw->rope_inv")?;
        (*gw).rope_inv = rope;
        let inv = std::slice::from_raw_parts_mut(buf_ptr(rope) as *mut f32, 64);
        for (p, slot) in inv.iter_mut().enumerate() {
            let (q, dim) = if p < 22 {
                (p, 44)
            } else if p < 43 {
                (p - 22, 42)
            } else {
                (p - 43, 42)
            };
            *slot = 10000.0f64.powf(-2.0 * q as f64 / dim as f64) as f32;
        }
    }

    let qx = unsafe { alloc_zero(ctx, 512 * 4096, "qx")? };
    let xs = unsafe { alloc_zero(ctx, 512 * 4, "xs")? };
    let ta = unsafe { alloc_zero(ctx, 512 * 3072 * 2, "ta")? };
    let t_out = unsafe { alloc_zero(ctx, 18432 * 2, "t_out")? };
    let t_temb = unsafe { alloc_zero(ctx, 3072 * 2, "t_temb")? };
    let t_ts = unsafe { alloc_zero(ctx, 128 * 256 * 2, "t_ts")? };
    let prompt = unsafe { alloc_zero(ctx, 512 * 4096 * 2, "prompt")? };
    let ctxbuf = unsafe { alloc_zero(ctx, 512 * 3072 * 2, "ctxbuf")? };

    unsafe {
        let Some(pe) = pst.find("prompt_embeds") else {
            return Err("prompt_embeds missing/short".into());
        };
        if pe.nbytes < 512 * 4096 * 2 {
            return Err("prompt_embeds missing/short".into());
        }
        std::ptr::copy_nonoverlapping(pst.data(pe), buf_ptr(prompt), 512 * 4096 * 2);
    }

    // sinusoidal timestep embedding (double precision, cast to bf16)
    unsafe {
        let ts = std::slice::from_raw_parts_mut(buf_ptr(t_ts) as *mut u16, 256);
        for j in 0..128 {
            let a = 1000.0f64 * (-(10000.0f64).ln() * (j as f64) / 128.0).exp();
            ts[j] = util::f32_to_bf16(a.cos() as f32);
            ts[128 + j] = util::f32_to_bf16(a.sin() as f32);
        }
    }

    unsafe {
        if rvs_begin(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        let w8i = (*gw).w8;
        gen_linear(ctx, w8i, &(*gw).time_l1, t_ts, qx, xs, ta, 1, 128, 0)?;
        let n = 3072u32;
        dsp_val(ctx, "rvs_silu_bf16", [12, 1, 1], [256, 1, 1], &[ta, ta], &n)?;
        gen_linear(ctx, w8i, &(*gw).time_l2, ta, qx, xs, t_temb, 1, 128, 0)?;
        if rvs_submit(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        let mut temb = [0u16; 3072];
        std::ptr::copy_nonoverlapping(
            buf_ptr(t_temb) as *const u16,
            temb.as_mut_ptr(),
            3072,
        );
        let trow = std::slice::from_raw_parts_mut(buf_ptr(ta) as *mut u16, 3072);
        for i in 0..3072 {
            let v = util::bf16_to_f32(temb[i]);
            let s = v / (1.0f32 + (-v).exp());
            trow[i] = util::f32_to_bf16(s);
        }
        if rvs_begin(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        gen_linear(ctx, w8i, &(*gw).time_proj, ta, qx, xs, t_out, 1, 128, 0)?;
        if rvs_submit(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        let mut tproj = [0u16; 18432];
        std::ptr::copy_nonoverlapping(
            buf_ptr(t_out) as *const u16,
            tproj.as_mut_ptr(),
            18432,
        );
        let Some(te) = st.find("scale_shift_table") else {
            return Err("scale_shift_table missing".into());
        };
        if te.nbytes < 2 * 3072 * 2 {
            return Err("scale_shift_table missing".into());
        }
        let tab = std::slice::from_raw_parts(st.data(te) as *const u16, 2 * 3072);
        let osh_b = alloc_zero(ctx, 3072 * 4, "om_shift")?;
        let osc_b = alloc_zero(ctx, 3072 * 4, "om_scale")?;
        (*gw).om_shift = osh_b;
        (*gw).om_scale = osc_b;
        let osh = std::slice::from_raw_parts_mut(buf_ptr(osh_b) as *mut f32, 3072);
        let osc = std::slice::from_raw_parts_mut(buf_ptr(osc_b) as *mut f32, 3072);
        for c in 0..3072 {
            let sum = util::bf16_to_f32(tab[c]) + util::bf16_to_f32(temb[c]);
            osh[c] = util::bf16_to_f32(util::f32_to_bf16(sum));
            let sum2 = util::bf16_to_f32(tab[3072 + c]) + util::bf16_to_f32(temb[c]);
            osc[c] = util::bf16_to_f32(util::f32_to_bf16(sum2));
        }
        for i in 0..LAYERS {
            let k = format!("blocks.{i}.scale_shift_table");
            let Some(be) = st.find(&k) else {
                return Err(format!("{k} missing"));
            };
            if be.nbytes < 6 * 3072 * 2 {
                return Err(format!("{k} missing"));
            }
            let bt = std::slice::from_raw_parts(st.data(be) as *const u16, 6 * 3072);
            let mod_b = alloc_zero(ctx, 6 * 3072 * 4, "mod_f32")?;
            (*gw).blk[i].mod_f32 = mod_b;
            let md = std::slice::from_raw_parts_mut(buf_ptr(mod_b) as *mut f32, 6 * 3072);
            for e in 0..6 * 3072 {
                md[e] = util::bf16_to_f32(bt[e]) + util::bf16_to_f32(tproj[e]);
            }
        }
    }

    // text embedder
    unsafe {
        if rvs_begin(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        let w8i = (*gw).w8;
        gen_linear(ctx, w8i, &(*gw).text_l1, prompt, qx, xs, ta, 512, 512, 0)?;
        let n = 512u32 * 3072u32;
        dsp_val(ctx, "rvs_gelu_bf16", [(n + 255) / 256, 1, 1], [256, 1, 1], &[ta, ta], &n)?;
        gen_linear(ctx, w8i, &(*gw).text_l2, ta, qx, xs, ctxbuf, 512, 512, 0)?;
        if rvs_submit(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        (*gw).ctx = ctxbuf;
    }

    let cross_tc = std::env::var("RVS_GEN_CROSS").as_deref() == Ok("tc");
    unsafe {
        for i in 0..LAYERS {
            (*gw).cross[i].k = alloc_zero(ctx, 24 * 512 * 128 * 2, "cross.k")?;
            (*gw).cross[i].vt = alloc_zero(ctx, 24 * 128 * 512 * 2, "cross.vt")?;
            if cross_tc {
                (*gw).cross[i].v_tok = alloc_zero(ctx, 24 * 2 * 512 * 64 * 2, "cross.v_tok")?;
            }
        }
        if rvs_begin(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
        let w8i = (*gw).w8;
        for i in 0..LAYERS {
            let na = rvs_norm_args { eps: 1e-6, dim: 3072, rows: 512 };
            let ha = rvs_to_heads_args { n: 512, np: 512 };
            let va = rvs_vring_args { n: 512, nkpad: 512, slot: 0 };
            gen_linear(ctx, w8i, &(*gw).blk[i].a2k, ctxbuf, qx, xs, ta, 512, 512, 0)?;
            let a2_nk = (*gw).blk[i].a2_nk;
            dsp_val(
                ctx,
                "rvs_rmsnorm_bf16",
                [512u32.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[ta, a2_nk, ta],
                &na,
            )?;
            let ck = (*gw).cross[i].k;
            dsp_val(
                ctx,
                "rvs_tokens_to_heads_bf16",
                [(512 * 384 + 255) / 256, 1, 1],
                [256, 1, 1],
                &[ta, ck],
                &ha,
            )?;
            gen_linear(ctx, w8i, &(*gw).blk[i].a2v, ctxbuf, qx, xs, ta, 512, 512, 0)?;
            let cvt = (*gw).cross[i].vt;
            dsp_val(
                ctx,
                "rvs_gen_v_to_ring_bf16",
                [16, 96, 1],
                [32, 8, 1],
                &[ta, cvt],
                &va,
            )?;
            if cross_tc {
                let vp = rvs_vpack_args { n: 512, nk: 512 };
                let vtok = (*gw).cross[i].v_tok;
                dsp_val(
                    ctx,
                    "rvs_gen_v_pack_halves_bf16",
                    [(512 * 3072 + 255) / 256, 1, 1],
                    [256, 1, 1],
                    &[ta, vtok],
                    &vp,
                )?;
            }
        }
        if rvs_submit(ctx) == 0 {
            return Err(ctx_err(ctx));
        }
    }
    unsafe {
        rvs_buf_free(ctx, qx);
        rvs_buf_free(ctx, xs);
        rvs_buf_free(ctx, ta);
        rvs_buf_free(ctx, t_out);
        rvs_buf_free(ctx, t_temb);
        rvs_buf_free(ctx, t_ts);
        rvs_buf_free(ctx, prompt);
        (*gw).loaded_w8 = w8 as i32;
        (*gw).loaded_bf16 = (!w8) as i32;
    }

    if write_w8 {
        let outp = std::env::var_os("RVS_W8_OUTPUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| w8path.clone());
        if let Err(e) = unsafe { write_w8_file(&*gw, &st, &outp) } {
            eprintln!("[gen] write int8-only weights failed: {e}");
            return Err(e);
        }
        eprintln!(
            "[gen] wrote int8-only weights: {} ({:.1}s)",
            outp.display(),
            rvs_seconds() - t0
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- free

pub unsafe fn free(ctx: *mut rvs_ctx, gw: *mut rvs_gen_weights) {
    if gw.is_null() {
        return;
    }
    unsafe {
        let g = &*gw;
        let free_wlin = |w: &rvs_wlin| {
            rvs_buf_free(ctx, w.q);
            rvs_buf_free(ctx, w.scales);
            rvs_buf_free(ctx, w.wbf);
            rvs_buf_free(ctx, w.bias);
        };
        for w in [
            &g.text_l1, &g.text_l2, &g.time_l1, &g.time_l2, &g.time_proj, &g.lq_conv1,
            &g.lq_conv2, &g.lq_out,
        ] {
            free_wlin(w);
        }
        for b in [g.patch_w, g.patch_b, g.proj_w, g.proj_b, g.lq_norm1, g.lq_norm2] {
            rvs_buf_free(ctx, b);
        }
        for i in 0..LAYERS {
            let b = &g.blk[i];
            for w in [
                &b.a1q, &b.a1k, &b.a1v, &b.a1o, &b.a2q, &b.a2k, &b.a2v, &b.a2o, &b.ff1, &b.ff2,
            ] {
                free_wlin(w);
            }
            for buf in [
                b.a1_nq, b.a1_nk, b.a2_nq, b.a2_nk, b.norm2_w, b.norm2_b, b.mod_f32,
                b.k_ring, b.k_scale, b.v_ring, b.v_scale, g.cross[i].k, g.cross[i].vt,
                g.cross[i].v_tok,
            ] {
                rvs_buf_free(ctx, buf);
            }
        }
        for buf in [g.temb, g.om_scale, g.om_shift, g.ctx, g.rope_inv] {
            rvs_buf_free(ctx, buf);
        }
        drop(Box::from_raw(gw));
    }
}

// ---------------------------------------------------------------- state

pub unsafe fn state_new(
    ctx: *mut rvs_ctx,
    gw: *mut rvs_gen_weights,
    hp: i32,
    wp: i32,
) -> Result<*mut rvs_gen_state, String> {
    let mut s = Box::new(rvs_gen_state::default());
    s.Hp = hp;
    s.Wp = wp;
    // latent grid divisor: x4 -> 4 (H/4 grid), x2 -> 8 (H/8 grid, since official
    // latent_stride = 16 // upscale_factor and latent_size ~= H / latent_stride*...).
    let gscale = rvs_scale() as i32;
    let ldiv = if gscale == 2 { 8 } else { 4 };
    s.h = hp / ldiv;
    s.w = wp / ldiv;
    s.ph = s.h / 2;
    s.pw = s.w / 2;
    s.n = s.ph * s.pw;
    s.np = round_up(s.n, 256);
    s.nkpad = round_up(4 * s.n, 128);
    s.ntx = (s.pw + 15) / 16;
    s.nty = (s.ph + 7) / 8;
    s.qtiles = s.ntx * s.nty;
    let gen_has_mask = WIN_H < s.ph || WIN_W < s.pw;
    let tc_requested = std::env::var("RVS_GEN_ATTN").as_deref() != Ok("dense");
    s.tc_attn = (tc_requested && gen_has_mask) as i32;
    let kv = std::env::var("RVS_KV_I8").ok();
    s.kv_i8 = match kv.as_deref() {
        Some("0") => 0,
        Some(_) => 1,
        None => (s.n > 20000) as i32,
    };
    s.L1 = s.h * s.w;
    s.Mp1 = round_up(s.L1, 128);
    unsafe { rvs_make_upsample_args(&mut s.upa, hp, wp) };

    let n = s.n as usize;
    let np = s.np as usize;
    let nkpad = s.nkpad as usize;
    let hpz = hp as usize;
    let wpz = wp as usize;

    let a = |bytes: usize, what: &str| unsafe { alloc_zero(ctx, bytes, what) };
    s.lr_native = a(hpz * wpz * 3 * 4, "lr_native")?;
    s.noise = a(s.h as usize * s.w as usize * 48 * 4, "noise")?;
    s.z = a(s.h as usize * s.w as usize * 48 * 4, "z")?;
    let lq_in_ch = if gscale == 2 { 192 } else { 768 } as usize;
    s.up = a(if gscale == 2 { hpz * wpz } else { (4 * hpz) * (4 * wpz) } * 3 * 2, "up")?;
    s.lq_unshuf = a(s.Mp1 as usize * lq_in_ch * 2, "lq_unshuf")?;
    s.lq_c1 = a(s.Mp1 as usize * 768 * 2, "lq_c1")?;
    s.lq_c1n = a(s.L1 as usize * 768 * 2, "lq_c1n")?;
    s.lq_im2col = a(np * 6912 * 2, "lq_im2col")?;
    s.lq_c2 = a(np * 3072 * 2, "lq_c2")?;
    s.lq_c2n = a(np * 3072 * 2, "lq_c2n")?;
    s.lqt = a(np * 3072 * 2, "lqt")?;
    s.patch_x = a(np * 192 * 2, "patch_x")?;
    s.patch_o = a(np * 3072 * 2, "patch_o")?;
    s.x = a(np * 3072 * 2, "x")?;
    s.buf_a = a(np * 3072 * 2, "buf_a")?;
    s.buf_b = a(np * 3072 * 2, "buf_b")?;
    s.qn = a(np * 3072 * 2, "qn")?;
    s.kt = a(np * 3072 * 2, "kt")?;
    s.vt = a(np * 3072 * 2, "vt")?;
    s.sa = a(np * 3072 * 2, "sa")?;
    s.ffb = a(np * 14336 * 2, "ffb")?;
    {
        let qrows = (s.Mp1 as usize).max(np);
        let mut qbyte = qrows * 14336;
        let conv1 = s.Mp1 as usize * 768;
        if conv1 > qbyte {
            qbyte = conv1;
        }
        s.qx = a(qbyte, "qx")?;
        s.xs = a(qrows * 4, "xs")?;
    }
    let mut qslots = s.qtiles as usize * 128;
    if qslots < np {
        qslots = np;
    }
    s.q_rot = a(24 * qslots * 128 * 2, "q_rot")?;
    s.k_rot = a(24 * (nkpad + 64) * 128 * 2, "k_rot")?;
    {
        let nkmax = if s.tc_attn != 0 { 512 } else { nkpad.max(512) };
        if s.tc_attn != 0 {
            s.vt_compact = rvs_buf::default();
        } else {
            s.vt_compact = a(24 * 128 * nkpad * 2, "vt_compact")?;
        }
        s.scores = a(24 * 256 * nkmax * 4, "scores")?;
        s.P = a(24 * 256 * nkmax * 2, "P")?;
    }
    s.yproj = a(np * 192 * 2, "yproj")?;
    s.pred = a(s.h as usize * s.w as usize * 48 * 2, "pred")?;
    if s.kv_i8 != 0 && s.tc_attn != 0 {
        s.v_tmp = a(24 * (nkpad + 64) * 128 * 2, "v_tmp")?;
    }
    if std::env::var_os("RVS_DUMP").is_some() {
        s.dbg = 1;
        for k in 0..16 {
            let b = a(np * 3072 * 2, "dbg")?;
            s.dbgbuf[k] = b;
        }
    }
    let v_i8 = s.kv_i8 != 0 && s.tc_attn != 0;
    for i in 0..LAYERS {
        let k_ring = unsafe {
            rvs_buf_new(ctx, 4 * n * 3072 * if s.kv_i8 != 0 { 1 } else { 2 }, 0)
        };
        let k_scale = if s.kv_i8 != 0 {
            unsafe { rvs_buf_new(ctx, 4 * n * 4, 0) }
        } else {
            rvs_buf::default()
        };
        let v_ring = unsafe {
            rvs_buf_new(
                ctx,
                24 * (nkpad + 64) * 128 * if v_i8 { 1 } else { 2 },
                0,
            )
        };
        let v_scale = if v_i8 {
            unsafe { rvs_buf_new(ctx, 24 * nkpad * 4, 0) }
        } else {
            rvs_buf::default()
        };
        if k_ring.mtl.is_null()
            || v_ring.mtl.is_null()
            || (s.kv_i8 != 0 && k_scale.mtl.is_null())
            || (v_i8 && v_scale.mtl.is_null())
        {
            return Err(format!("alloc block {i} kv cache failed"));
        }
        unsafe {
            (*gw).blk[i].k_ring = k_ring;
            (*gw).blk[i].k_scale = k_scale;
            (*gw).blk[i].v_ring = v_ring;
            (*gw).blk[i].v_scale = v_scale;
        }
    }
    Ok(Box::into_raw(s))
}

pub unsafe fn state_free(ctx: *mut rvs_ctx, gw: *mut rvs_gen_weights, gs: *mut rvs_gen_state) {
    if gs.is_null() {
        return;
    }
    unsafe {
        let s = &*gs;
        for b in [
            s.lr_native, s.noise, s.z, s.up, s.lq_unshuf, s.lq_c1, s.lq_c1n, s.lq_im2col,
            s.lq_c2, s.lq_c2n, s.lqt, s.patch_x, s.patch_o, s.x, s.buf_a, s.buf_b, s.qn, s.kt,
            s.vt, s.sa, s.ffb, s.qx, s.xs, s.q_rot, s.k_rot, s.scores, s.P, s.yproj, s.pred,
            s.vt_compact, s.v_tmp,
        ] {
            rvs_buf_free(ctx, b);
        }
        for k in 0..16 {
            rvs_buf_free(ctx, s.dbgbuf[k]);
        }
        if !gw.is_null() {
            let g = &mut *gw;
            for i in 0..LAYERS {
                for b in [
                    g.blk[i].k_ring,
                    g.blk[i].k_scale,
                    g.blk[i].v_ring,
                    g.blk[i].v_scale,
                ] {
                    rvs_buf_free(ctx, b);
                }
                g.blk[i].k_ring = rvs_buf::default();
                g.blk[i].k_scale = rvs_buf::default();
                g.blk[i].v_ring = rvs_buf::default();
                g.blk[i].v_scale = rvs_buf::default();
            }
        }
        drop(Box::from_raw(gs));
    }
}

pub unsafe fn lr_ptr(gs: *mut rvs_gen_state) -> *mut f32 {
    unsafe { buf_ptr((*gs).lr_native) as *mut f32 }
}

pub unsafe fn noise_ptr(gs: *mut rvs_gen_state) -> *mut f32 {
    unsafe { buf_ptr((*gs).noise) as *mut f32 }
}

pub unsafe fn noise_floats(gs: *mut rvs_gen_state) -> usize {
    unsafe { (*gs).h as usize * (*gs).w as usize * 48 }
}
