use std::ffi::{CStr, c_char, c_int, c_void};

#[allow(non_camel_case_types)]
#[allow(non_snake_case)]
#[allow(non_upper_case_globals)]
#[allow(dead_code)]
pub mod bindgen {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}
pub use bindgen::*;

pub const ERR_CAP: usize = 2048;

pub type RvsCtx = rvs_ctx;
pub type GenWeights = rvs_gen_weights;
pub type DecWeights = rvs_dec_weights;
pub type GenState = rvs_gen_state;
pub type DecState = rvs_dec_state;

/// Host wrappers mirroring the old `rvs_metal_select.c` + `rvs_ops.c` ABI so the
/// Rust executor and loaders can call them without any compiled C objects.
pub unsafe fn rvs_ctx_new(shader: *const c_char, err: *mut c_char, err_size: usize) -> *mut rvs_ctx {
    let path = if shader.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(shader) }.to_string_lossy().into_owned()
    };
    match crate::metal::ctx_new(&path) {
        Ok(ctx) => ctx,
        Err(msg) => {
            store_err(err, err_size, &msg);
            std::ptr::null_mut()
        }
    }
}

pub unsafe fn rvs_ctx_free(ctx: *mut rvs_ctx) {
    unsafe { crate::metal::ctx_free(ctx) };
}

pub unsafe fn rvs_ctx_error(ctx: *mut rvs_ctx) -> *const c_char {
    unsafe { crate::metal::ctx_error_ptr(ctx) }
}

pub unsafe fn rvs_buf_new(ctx: *mut rvs_ctx, bytes: usize, zero: i32) -> rvs_buf {
    unsafe { crate::metal::buf_new(ctx, bytes, zero != 0) }
}

pub unsafe fn rvs_buf_from_bytes(ctx: *mut rvs_ctx, ptr: *const c_void, bytes: usize) -> rvs_buf {
    unsafe { crate::metal::buf_from_bytes(ctx, ptr as *const u8, bytes) }
}

pub unsafe fn rvs_buf_free(ctx: *mut rvs_ctx, b: rvs_buf) {
    unsafe { crate::metal::buf_free(ctx, b) };
}

pub unsafe fn rvs_buf_view(parent: rvs_buf, offset: usize, bytes: usize) -> rvs_buf {
    rvs_buf {
        offset: parent.offset + offset,
        bytes,
        own: 0,
        ..parent
    }
}

pub unsafe fn rvs_buf_ptr(b: rvs_buf) -> *mut c_void {
    (b.cpu as *mut u8).wrapping_add(b.offset) as *mut c_void
}

pub unsafe fn rvs_begin(ctx: *mut rvs_ctx) -> i32 {
    unsafe { crate::metal::begin(ctx) as i32 }
}

pub unsafe fn rvs_submit(ctx: *mut rvs_ctx) -> i32 {
    unsafe { crate::metal::submit(ctx) as i32 }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn rvs_dispatch(
    ctx: *mut rvs_ctx,
    kernel: *const c_char,
    gx: u32,
    gy: u32,
    gz: u32,
    tx: u32,
    ty: u32,
    tz: u32,
    bufs: *const rvs_buf,
    nbufs: c_int,
    params: *const c_void,
    params_size: usize,
) -> i32 {
    unsafe {
        crate::metal::dispatch(
            ctx, kernel, gx, gy, gz, tx, ty, tz, bufs, nbufs, params, params_size,
        ) as i32
    }
}

#[allow(dead_code)]
pub unsafe fn rvs_w8_linear(
    ctx: *mut rvs_ctx,
    wq: *const rvs_buf,
    wsc: *const rvs_buf,
    bias: *const rvs_buf,
    has_bias: c_int,
    n: u32,
    npad: u32,
    k: u32,
    x: rvs_buf,
    qx: rvs_buf,
    xs: rvs_buf,
    out: rvs_buf,
    m: u32,
    mp: u32,
    gelu: c_int,
    q_ready: c_int,
) -> c_int {
    unsafe {
        rvs_w8_linear_ex(
            ctx, wq, wsc, bias, has_bias, n, npad, k, x, qx, xs, out, m, mp, gelu, q_ready, 0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn rvs_w8_linear_ex(
    ctx: *mut rvs_ctx,
    wq: *const rvs_buf,
    wsc: *const rvs_buf,
    bias: *const rvs_buf,
    has_bias: c_int,
    n: u32,
    npad: u32,
    k: u32,
    x: rvs_buf,
    qx: rvs_buf,
    xs: rvs_buf,
    out: rvs_buf,
    m: u32,
    mp: u32,
    gelu: c_int,
    q_ready: c_int,
    convrot: c_int,
) -> c_int {
    unsafe {
        crate::ops::w8_linear(
            ctx, &*wq, &*wsc, &*bias, has_bias, n, npad, k, x, qx, xs, out, m, mp, gelu,
            q_ready != 0, convrot != 0,
        ) as c_int
    }
}

pub unsafe fn rvs_bf16_linear(
    ctx: *mut rvs_ctx,
    w: rvs_buf,
    bias: rvs_buf,
    has_bias: c_int,
    n: u32,
    npad: u32,
    k: u32,
    x: rvs_buf,
    out: rvs_buf,
    m: u32,
    mp: u32,
    gelu: c_int,
) -> c_int {
    unsafe {
        crate::ops::bf16_linear(ctx, w, bias, has_bias, n, npad, k, x, out, m, mp, gelu) as c_int
    }
}

pub unsafe fn rvs_f16_linear(
    ctx: *mut rvs_ctx,
    w: rvs_buf,
    bias: rvs_buf,
    has_bias: c_int,
    n: u32,
    npad: u32,
    k: u32,
    x: rvs_buf,
    out: rvs_buf,
    m: u32,
    mp: u32,
    gelu: c_int,
) -> c_int {
    unsafe {
        crate::ops::f16_linear(ctx, w, bias, has_bias, n, npad, k, x, out, m, mp, gelu) as c_int
    }
}

pub unsafe fn rvs_make_upsample_args(a: *mut rvs_upsample_args, h: i32, w: i32) {
    crate::ops::make_upsample_args(a, h, w);
}

pub fn rvs_seconds() -> f64 {
    crate::ops::seconds()
}

fn store_err(err: *mut c_char, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, err, n);
        *err.add(n) = 0;
    }
}

pub fn error_text(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

pub struct ErrorBuf(pub [c_char; ERR_CAP]);
impl ErrorBuf {
    pub fn new() -> Self {
        Self([0; ERR_CAP])
    }
    pub fn as_ptr(&mut self) -> *mut c_char {
        self.0.as_mut_ptr()
    }
    pub fn text(&self) -> String {
        if self.0[0] == 0 {
            "unknown Metal/model error".into()
        } else {
            error_text(&self.0)
        }
    }
}
