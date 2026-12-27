//! Metal host backend in Rust.
//!
//! Implements the same contract as the old Objective-C backend: one command
//! buffer/encoder per step, a shared pipeline cache, error text, and buffer
//! objects exposed to the rest of the engine as `rvs_buf`. Shaders stay in MSL.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::{self, NonNull};
use std::sync::{Mutex, Once, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSDictionary, NSObject, NSString};
use objc2_metal::{
    MTLCreateSystemDefaultDevice, MTLBarrierScope, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLMathMode,
    MTLResourceOptions, MTLSize,
};

use crate::ffi::{rvs_buf, rvs_ctx};

type Device = ProtocolObject<dyn MTLDevice>;
type Library = ProtocolObject<dyn MTLLibrary>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;
type Buffer = ProtocolObject<dyn MTLBuffer>;
type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

struct MetalCtx {
    device: Retained<Device>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<Library>,
    pipelines: RefCell<HashMap<String, Retained<Pipeline>>>,
    cmd: RefCell<Option<Retained<CommandBuffer>>>,
    enc: RefCell<Option<Retained<Encoder>>>,
    err: RefCell<CString>,
    // Read once at context creation: getenv + String allocation per dispatch
    // was measurable on 480p (~4000 dispatches/run).
    barrier: bool,
    kprof: bool,
}

struct KprofEnt {
    name: String,
    sec: f64,
    mn: f64,
    mx: f64,
    samp: Vec<f64>,
}

struct KprofState {
    ents: Vec<KprofEnt>,
    ovh: f64,
    calib: bool,
}

static KPROF: OnceLock<Mutex<KprofState>> = OnceLock::new();

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
}

extern "C" fn kprof_dump() {
    let Some(mu) = KPROF.get() else { return };
    let Ok(mut st) = mu.lock() else { return };
    let mut tot = 0.0f64;
    let mut totmed = 0.0f64;
    for e in &mut st.ents {
        tot += e.sec;
        if !e.samp.is_empty() {
            e.samp.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            totmed += e.samp[e.samp.len() / 2] * e.samp.len() as f64;
        }
    }
    st.ents.sort_by(|a, b| b.sec.partial_cmp(&a.sec).unwrap_or(std::cmp::Ordering::Equal));
    eprintln!(
        "[kprof] sum total {:.3}s (median-sum {:.3}s), submit overhead {:.0} us/call, {} kernels",
        tot, totmed, st.ovh * 1e6, st.ents.len()
    );
    for e in &st.ents {
        if e.sec < tot * 0.0004 { break; }
        let cnt = e.samp.len().max(1) as f64;
        let med = if e.samp.is_empty() { 0.0 } else { e.samp[e.samp.len() / 2] };
        let p90 = if e.samp.is_empty() { 0.0 } else { e.samp[(0.9 * (e.samp.len() - 1) as f64) as usize] };
        eprintln!(
            "[kprof] {:<34} {:8.1} ms {:5.1}%  n={:<7} avg {:8.1} med {:8.1} p90 {:8.1}  min {:7.1}  max {:8.1}",
            e.name,
            e.sec * 1e3,
            100.0 * e.sec / if tot > 0.0 { tot } else { 1.0 },
            e.samp.len(),
            e.sec * 1e6 / cnt,
            med * 1e6,
            p90 * 1e6,
            e.mn * 1e6,
            e.mx * 1e6
        );
    }
}

fn kprof_init(ctx: &MetalCtx) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        KPROF.set(Mutex::new(KprofState { ents: Vec::new(), ovh: 0.0, calib: false })).ok();
        unsafe { atexit(kprof_dump) };
    });
    let mut st = KPROF.get().unwrap().lock().unwrap();
    if !st.calib {
        let t0 = std::time::Instant::now();
        for _ in 0..16 {
            if let Some(cb) = ctx.queue.commandBuffer() {
                cb.commit();
                cb.waitUntilCompleted();
            }
        }
        st.ovh = t0.elapsed().as_secs_f64() / 16.0;
        st.calib = true;
    }
}

fn kprof_record(name: &str, t0: std::time::Instant) {
    if let Some(mu) = KPROF.get() {
        if let Ok(mut st) = mu.lock() {
            let dt = (t0.elapsed().as_secs_f64() - st.ovh).max(0.0);
            if let Some(e) = st.ents.iter_mut().find(|e| e.name == name) {
                e.sec += dt;
                e.samp.push(dt);
                if dt < e.mn { e.mn = dt; }
                if dt > e.mx { e.mx = dt; }
            } else if st.ents.len() < 512 {
                st.ents.push(KprofEnt { name: name.to_string(), sec: dt, mn: dt, mx: dt, samp: vec![dt] });
            }
        }
    }
}

impl MetalCtx {
    fn set_error(&self, msg: &str) {
        *self.err.borrow_mut() = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    }

    fn error_ptr(&self) -> *const c_char {
        self.err.borrow().as_ptr()
    }
}

const EMBEDDED_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/rvs_kernels_rust.metal"));

fn read_text(path: &str) -> Option<String> {
    if path == "@embedded@" {
        return Some(EMBEDDED_SHADER.to_string());
    }
    std::fs::read_to_string(path).ok()
}

#[derive(Clone, Copy)]
struct SharedRefs {
    device: usize,
    library: usize,
}

fn precreate_pipelines(ctx: &MetalCtx, labels: &[String]) -> Vec<(String, usize)> {
    let refs = SharedRefs {
        device: Retained::as_ptr(&ctx.device) as usize,
        library: Retained::as_ptr(&ctx.library) as usize,
    };
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .max(1);
    let chunk = labels.len().div_ceil(threads.max(1));
    if chunk == 0 {
        return Vec::new();
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for part in labels.chunks(chunk) {
            handles.push(scope.spawn(move || {
                // MTLDevice and MTLLibrary are documented as thread-safe.
                let device = unsafe { &*(refs.device as *const Device) };
                let library = unsafe { &*(refs.library as *const Library) };
                let mut made: Vec<(String, usize)> = Vec::with_capacity(part.len());
                for label in part {
                    let name = NSString::from_str(label);
                    let Some(function) = library.newFunctionWithName(&name) else {
                        continue;
                    };
                    if let Ok(pipeline) = device.newComputePipelineStateWithFunction_error(&function)
                    {
                        made.push((label.clone(), Retained::into_raw(pipeline) as usize));
                    }
                }
                made
            }));
        }
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

pub fn ctx_new(path: &str) -> Result<*mut rvs_ctx, String> {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        return Err("no Metal device".into());
    };
    let Some(queue) = device.newCommandQueue() else {
        return Err("no command queue".into());
    };
    let started = std::time::Instant::now();
    let Some(source) = read_text(path) else {
        return Err(format!("cannot read shader {path}"));
    };
    let options = MTLCompileOptions::new();
    // Safe math is mandatory: fast math broke RoPE and collapsed PSNR to ~10 dB.
    options.setMathMode(MTLMathMode::Safe);
    let key = NSString::from_str("RVS_TENSOR");
    let value = NSString::from_str("1");
    let value: Retained<NSObject> = unsafe { Retained::cast_unchecked(value) };
    let macros: Retained<NSDictionary<NSString, NSObject>> =
        NSDictionary::from_slices(&[&*key], &[&*value]);
    unsafe { options.setPreprocessorMacros(Some(&macros)) };
    let name = NSString::from_str(&source);
    let library = match device.newLibraryWithSource_options_error(&name, Some(&options)) {
        Ok(lib) => lib,
        Err(e) => {
            return Err(format!("shader compile failed: {}", e.localizedDescription()));
        }
    };
    // A cached library compiles in ~2 ms; only pay pipeline precreation when the
    // driver actually had to compile this source (cold cache).
    let cold_compile = started.elapsed().as_secs_f64() > 0.030;
    if std::env::var_os("RVS_PROF").is_some() {
        eprintln!("[rvs] metal host backend rust");
    }
    let ctx = Box::new(MetalCtx {
        device,
        queue,
        library,
        pipelines: RefCell::new(HashMap::new()),
        cmd: RefCell::new(None),
        enc: RefCell::new(None),
        err: RefCell::new(CString::new("").unwrap()),
        barrier: std::env::var_os("RVS_NO_BARRIER").is_none(),
        kprof: std::env::var_os("RVS_PROF_KERNELS").is_some(),
    });
    if ctx.kprof {
        kprof_init(&ctx);
    }
    if cold_compile {
        let t0 = std::time::Instant::now();
        let names: Retained<NSArray<NSString>> = ctx.library.functionNames();
        let labels: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        let made = precreate_pipelines(&ctx, &labels);
        {
            let mut cache = ctx.pipelines.borrow_mut();
            for (label, raw) in made {
                if let Some(p) = unsafe { Retained::from_raw(raw as *mut Pipeline) } {
                    cache.insert(label, p);
                }
            }
        }
        if std::env::var_os("RVS_PROF").is_some() {
            eprintln!(
                "[rvs] pipeline precreate {:.3}s ({} kernels, cold=1)",
                t0.elapsed().as_secs_f64(),
                labels.len()
            );
        }
    }
    Ok(Box::into_raw(ctx) as *mut rvs_ctx)
}

pub unsafe fn ctx_free(ctx: *mut rvs_ctx) {
    if ctx.is_null() {
        return;
    }
    let ctx = unsafe { Box::from_raw(ctx as *mut MetalCtx) };
    if let Some(enc) = ctx.enc.borrow_mut().take() {
        enc.endEncoding();
    }
    if let Some(cmd) = ctx.cmd.borrow_mut().take() {
        cmd.commit();
        cmd.waitUntilCompleted();
    }
    drop(ctx);
}

pub unsafe fn ctx_error_ptr(ctx: *mut rvs_ctx) -> *const c_char {
    if ctx.is_null() {
        return c"no context".as_ptr();
    }
    unsafe { &*(ctx as *const MetalCtx) }.error_ptr()
}

fn buffer_ptr(buf: &rvs_buf) -> Option<&Buffer> {
    if buf.mtl.is_null() {
        return None;
    }
    Some(unsafe { &*(buf.mtl as *const Buffer) })
}

pub unsafe fn buf_new(ctx: *mut rvs_ctx, bytes: usize, zero: bool) -> rvs_buf {
    let mut out = rvs_buf::default();
    if ctx.is_null() {
        return out;
    }
    let ctx = unsafe { &*(ctx as *const MetalCtx) };
    let len = ((if bytes == 0 { 16 } else { bytes }) + 255) & !255usize;
    let Some(buffer) =
        ctx.device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
    else {
        ctx.set_error(&format!("buffer allocation failed ({len} bytes)"));
        return out;
    };
    let cpu = buffer.contents().as_ptr();
    if zero {
        unsafe { ptr::write_bytes(cpu as *mut u8, 0, len) };
    }
    out.mtl = Retained::into_raw(buffer) as *mut c_void;
    out.cpu = cpu;
    out.bytes = len;
    out.offset = 0;
    out.own = 1;
    out
}

pub unsafe fn buf_from_bytes(ctx: *mut rvs_ctx, ptr_in: *const u8, bytes: usize) -> rvs_buf {
    if ptr_in.is_null() || bytes == 0 {
        return unsafe { buf_new(ctx, bytes, false) };
    }
    let out = unsafe { buf_new(ctx, bytes, false) };
    if !out.mtl.is_null() {
        unsafe { crate::util::parallel_copy(out.cpu as *mut u8, ptr_in, bytes) };
    }
    out
}

pub unsafe fn buf_free(ctx: *mut rvs_ctx, buf: rvs_buf) {
    let _ = ctx;
    if buf.mtl.is_null() || buf.own == 0 {
        return;
    }
    unsafe { drop(Retained::from_raw(buf.mtl as *mut Buffer)) };
}

fn pipeline(ctx: &MetalCtx, name: &str) -> Result<Retained<Pipeline>, String> {
    if let Some(found) = ctx.pipelines.borrow().get(name) {
        return Ok(found.clone());
    }
    // Cold path only: allocate the owned key once when first seen.
    let ns_name = NSString::from_str(name);
    let Some(function) = ctx.library.newFunctionWithName(&ns_name) else {
        return Err(format!("kernel not found: {name}"));
    };
    match ctx.device.newComputePipelineStateWithFunction_error(&function) {
        Ok(p) => {
            ctx.pipelines.borrow_mut().insert(name.to_string(), p.clone());
            Ok(p)
        }
        Err(e) => Err(format!("pipeline {name} failed: {}", e.localizedDescription())),
    }
}

pub unsafe fn begin(ctx: *mut rvs_ctx) -> bool {
    if ctx.is_null() {
        return false;
    }
    let ctx = unsafe { &*(ctx as *const MetalCtx) };
    if ctx.cmd.borrow().is_some() {
        ctx.set_error("rvs_begin while a command buffer is open");
        return false;
    }
    let Some(cmd) = ctx.queue.commandBuffer() else {
        ctx.set_error("command buffer allocation failed");
        return false;
    };
    *ctx.cmd.borrow_mut() = Some(cmd);
    *ctx.enc.borrow_mut() = None;
    true
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch(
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
) -> bool {
    if ctx.is_null() || kernel.is_null() {
        return false;
    }
    let ctx = unsafe { &*(ctx as *const MetalCtx) };
    if ctx.cmd.borrow().is_none() && !unsafe { begin(ctx as *const MetalCtx as *mut rvs_ctx) } {
        return false;
    }
    // Hot path: kernel names are ASCII, so borrow as &str with no allocation.
    // Only the first sight of a kernel allocates an owned String in `pipeline`.
    let name = match unsafe { CStr::from_ptr(kernel) }.to_str() {
        Ok(n) => n,
        Err(_) => {
            ctx.set_error("kernel name is not valid UTF-8");
            return false;
        }
    };
    let state = match pipeline(ctx, name) {
        Ok(p) => p,
        Err(msg) => {
            ctx.set_error(&msg);
            return false;
        }
    };
    let kprof_t0 = if ctx.kprof { Some(std::time::Instant::now()) } else { None };
    let ok = {
        if ctx.enc.borrow().is_none() {
            let cmd = ctx.cmd.borrow();
            let Some(cmd) = cmd.as_ref() else {
                ctx.set_error("no command buffer");
                return false;
            };
            let Some(enc) = cmd.computeCommandEncoder() else {
                ctx.set_error("encoder allocation failed");
                return false;
            };
            *ctx.enc.borrow_mut() = Some(enc);
        }
        let enc_guard = ctx.enc.borrow();
        let Some(enc) = enc_guard.as_ref() else {
            ctx.set_error("no encoder");
            return false;
        };
        enc.setComputePipelineState(&state);
        let mut bufs_ok = true;
        for i in 0..nbufs.max(0) as usize {
            let Some(buf) = buffer_ptr(unsafe { &*bufs.add(i) }) else {
                ctx.set_error("null Metal buffer in dispatch");
                bufs_ok = false;
                break;
            };
            unsafe { enc.setBuffer_offset_atIndex(Some(buf), (*(bufs.add(i))).offset, i) };
        }
        if !bufs_ok {
            false
        } else {
            if !params.is_null() && params_size > 0 {
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new_unchecked(params as *mut c_void),
                        params_size,
                        nbufs.max(0) as usize,
                    )
                };
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: gx as usize,
                    height: gy as usize,
                    depth: gz as usize,
                },
                MTLSize {
                    width: tx as usize,
                    height: ty as usize,
                    depth: tz as usize,
                },
            );
            // Dispatches inside one encoder may overlap, but every kernel consumes the
            // previous one's output, so publish buffer writes before continuing.
            if ctx.barrier {
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            true
        }
    };
    if !ok {
        return false;
    }
    if let Some(t0) = kprof_t0 {
        unsafe { submit(ctx as *const MetalCtx as *mut rvs_ctx) };
        kprof_record(name, t0);
    }
    true
}

pub unsafe fn submit(ctx: *mut rvs_ctx) -> bool {
    if ctx.is_null() {
        return false;
    }
    let ctx = unsafe { &*(ctx as *const MetalCtx) };
    if let Some(enc) = ctx.enc.borrow_mut().take() {
        enc.endEncoding();
    }
    let Some(cmd) = ctx.cmd.borrow_mut().take() else {
        return true;
    };
    cmd.commit();
    cmd.waitUntilCompleted();
    if cmd.status() != MTLCommandBufferStatus::Completed {
        let detail = match cmd.error() {
            Some(e) => e.localizedDescription().to_string(),
            None => "unknown".to_string(),
        };
        ctx.set_error(&format!("GPU command failed: {detail}"));
        return false;
    }
    true
}
